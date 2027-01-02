// SPDX-License-Identifier: AGPL-3.0-only

#![allow(unused_imports, dead_code)]

use crate::main_modules::model_host::CurrentModel;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive};
use axum::response::{IntoResponse, Json, Response, Sse};
use futures::StreamExt;
use std::sync::Arc;
use tokio_stream::wrappers::ReceiverStream;

use super::chat_stream::run_chat_stream;
use super::responses_stream::responses_endpoint_stream;
use super::responses_translate::{emit, find_frame_end, translate_chat_response_to_responses};
use super::stored::assistant_incoming_from_ir;
use crate::AppState;
use crate::openai::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, CompletionChunk,
    CompletionRequest, CompletionResponse, ModelInfo, ModelListResponse, Usage,
};
use crate::tool_parser;

// Sibling-cluster items hoisted from the original `api.rs`. These uses
// give every sub-file access to helpers that the un-split file took for
// granted via single-module visibility.
use super::chat::chat_completions_inner;
use super::compact::{compact_messages, openai_error_response, openai_error_response_with_param};
use super::completions::not_supported;
use super::inference_impl::{extract_thinking, strip_stop_sequences, tokenize_stop_sequences};
use super::inference_types::{
    GrammarSpec, InferenceRequest, InferenceResponse, StreamEvent, TokenLogprobs,
};
use super::sanitizer::{
    F7_STALL_REFUSE_THRESHOLD, F7_STALL_WARN_THRESHOLD, F7StallBuckets, ToolKind, classify_tool,
    extract_bash_final_action, primary_arg_for_tool, sanitize_content_chunk,
};
use super::strip::strip_thinking_tags;

// Re-export sibling helpers via crate::api::* for short paths.
use super::inference_types::*;
use super::sanitizer::*;

pub async fn responses_endpoint(
    CurrentModel(state): CurrentModel,
    headers: axum::http::HeaderMap,
    req: Result<Json<crate::openai::ResponsesRequest>, JsonRejection>,
) -> Response {
    let Json(r) = match req {
        Ok(r) => r,
        Err(e) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                format!("Invalid request JSON: {e}"),
            );
        }
    };
    let metadata = r.metadata.clone();
    let store_flag = r.store.unwrap_or(true); // Responses API defaults to store=true.
    let streaming = r.stream;
    let has_instructions = r.instructions.is_some();

    // Resolve `conversation` field (2026): either a string id or
    // `{"id": "..."}`. When set, pre-seed the turn with the stored
    // items AND append the new turn's items back after completion.
    let conversation_id: Option<String> = match &r.conversation {
        None => None,
        Some(serde_json::Value::String(s)) => Some(s.clone()),
        Some(serde_json::Value::Object(o)) => {
            o.get("id").and_then(|v| v.as_str()).map(|s| s.to_string())
        }
        Some(_) => {
            return openai_error_response_with_param(
                StatusCode::BAD_REQUEST,
                "`conversation` must be a string id or an object with an `id` field.".into(),
                Some("conversation"),
                None,
            );
        }
    };
    let conversation_prefix: Vec<crate::openai::IncomingMessage> = match &conversation_id {
        None => Vec::new(),
        Some(cid) => match state.conversation_store.get(cid) {
            Some(snap) => crate::openai::IncomingMessage::from_conversation_items(&snap.items),
            None => {
                return openai_error_response_with_param(
                    StatusCode::NOT_FOUND,
                    format!("Conversation '{cid}' not found."),
                    Some("conversation"),
                    Some("conversation_not_found"),
                );
            }
        },
    };

    // Resolve previous_response_id against the in-memory store. Wrapped in
    // a closure so lower_responses_to_chat can report a clean 400 when the
    // id is unknown without us leaking the store ref into openai.rs.
    let store = state.response_store.clone();
    let resolve = |prior_id: &str| -> Option<Vec<crate::openai::IncomingMessage>> {
        store
            .get(prior_id, crate::response_store::StoredKind::Response)
            .map(|e| e.messages)
    };

    let mut chat_req = match crate::openai::lower_responses_to_chat(r, resolve) {
        Ok(c) => c,
        Err(crate::openai::LowerResponsesError::BadRequest(m)) => {
            return openai_error_response(StatusCode::BAD_REQUEST, m);
        }
        Err(crate::openai::LowerResponsesError::PriorNotFound(m)) => {
            return openai_error_response_with_param(
                StatusCode::BAD_REQUEST,
                m,
                Some("previous_response_id"),
                Some("response_not_found"),
            );
        }
    };

    // Put the conversation items (if any) before the lowered input so the
    // turn sees the full prior history. `instructions` stay first: chat
    // templates reject or drop a system message further down.
    let conversation_prefix_len = conversation_prefix.len();
    let history_start = usize::from(has_instructions);
    chat_req
        .messages
        .splice(history_start..history_start, conversation_prefix);

    // Session key (#209): a header, else the stable `conversation` id, else
    // whatever the lowered body carries. Not `previous_response_id`: it names
    // the prior turn, so it changes every turn.
    let client_session = crate::session_key::from_headers(&headers).or_else(|| {
        crate::session_key::ClientSessionId::new(
            crate::session_key::SessionKeySource::Conversation,
            conversation_id.as_deref(),
        )
    });

    // Request-scoped instructions are not conversation history.
    let input_messages = chat_req.messages[history_start..].to_vec();
    if has_instructions {
        join_leading_system(&mut chat_req.messages);
    }

    if streaming {
        return responses_endpoint_stream(
            CurrentModel(state),
            chat_req,
            input_messages,
            metadata,
            store_flag,
            conversation_id.map(|cid| (cid, conversation_prefix_len)),
            client_session,
        )
        .await;
    }

    // Re-enter the blocking chat-completions handler with the lowered
    // request. Use the _inner variant because we already have a parsed
    // struct (no raw bytes available to dump at this layer; the Responses
    // handler dumps at its own entry point if --dump is enabled).
    let ir_req = crate::session_key::with_override(chat_req.into(), client_session);
    let resp = chat_completions_inner(state.clone(), None, ir_req, None).await;
    let conv_pair = conversation_id.map(|cid| {
        (
            state.conversation_store.clone(),
            cid,
            conversation_prefix_len,
        )
    });
    translate_chat_response_to_responses(
        resp,
        metadata,
        Some(state.response_store.clone()),
        input_messages,
        store_flag,
        conv_pair,
    )
    .await
}

/// Join `instructions` with a system message that opens the stored history,
/// so the prompt has the single leading system message templates accept.
fn join_leading_system(messages: &mut Vec<crate::openai::IncomingMessage>) {
    if messages.get(1).is_some_and(|m| m.role == "system") {
        let stored = messages.remove(1).content;
        let first = &mut messages[0].content;
        first.text = format!("{}\n\n{}", first.text, stored.text);
        first.media.extend(stored.media);
    }
}
