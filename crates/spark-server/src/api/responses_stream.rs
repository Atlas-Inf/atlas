// SPDX-License-Identifier: AGPL-3.0-only

#![allow(unused_imports, dead_code)]

use crate::main_modules::model_host::CurrentModel;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive};
use axum::response::{IntoResponse, Json, Response, Sse};
use std::sync::Arc;
use tokio_stream::wrappers::ReceiverStream;

use super::chat_stream::run_chat_stream;
use super::responses_stream_finalize::{
    FinalizeCtx, emit_responses_prologue, finalize_responses_stream,
};
use super::responses_translate::{emit, find_frame_end, translate_chat_response_to_responses};
use super::stored::assistant_incoming_from_ir;
use crate::AppState;
use crate::openai::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, CompletionChunk,
    CompletionRequest, CompletionResponse, ModelInfo, ModelListResponse, Usage,
};
use crate::tool_parser;
// Sibling-cluster items hoisted from the original `api.rs`.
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

#[path = "responses_stream/conv_items.rs"]
mod conv_items;
#[path = "responses_stream/items.rs"]
mod items;

use crate::ir::FinishReason;
use items::{End, StreamItems};

pub(super) async fn responses_endpoint_stream(
    CurrentModel(state): CurrentModel,
    mut chat_req: ChatCompletionRequest,
    input_messages: Vec<crate::openai::IncomingMessage>,
    metadata: Option<std::collections::HashMap<String, String>>,
    store_flag: bool,
    conversation: Option<(String, usize)>,
    client_session: Option<crate::session_key::ClientSessionId>,
) -> Response {
    use axum::response::sse::Event;
    use tokio::sync::mpsc;
    // Force streaming on the inner pipeline and disable the
    // stream_options usage sidecar — we want the `done_chunk` shape so
    // the transformer sees a single terminal `finish_reason` event.
    chat_req.stream = true;
    chat_req.stream_options = None;

    let model = chat_req.model.clone();
    let state_arc = state.clone();
    // Capture the conversation-linked user items (the new turn's user
    // input) before handing chat_req off. We use them to append back
    // to the conversation after the stream finishes.
    let conv_new_user_items: Vec<serde_json::Value> = conv_items::conv_new_user_items(
        conversation.as_ref().map(|(_, len)| *len),
        &input_messages,
    );
    let conversation_id = conversation.map(|(id, _)| id);

    // Run the chat-completions streaming handler (re-using the full
    // pipeline: scheduler, tool detection, thinking, logprobs, ...).
    let ir_req = crate::session_key::with_override(chat_req.into(), client_session);
    let deltas = match chat_completions_inner(state, None, ir_req, None).await {
        super::chat::ChatOutcome::Streaming(d) => d,
        // Error envelope — forward unchanged.
        super::chat::ChatOutcome::Http(r) => {
            return super::responses_translate::input_param(r).await;
        }
        // Unreachable by construction: this endpoint lowers with
        // stream=true, so a success is always Streaming.
        super::chat::ChatOutcome::Blocking(_) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal: expected streaming outcome".to_string(),
            );
        }
    };

    // Channel the transformer pushes Responses SSE events into. Sized to
    // match chat_stream/mod.rs (~30s decode buffer at 50 tok/s).
    let (tx, rx) = mpsc::channel::<Result<Event, std::convert::Infallible>>(1024);
    let created_at = crate::ids::unix_timestamp();
    let resp_id = format!("resp_{}", crate::ids::uuid_v4());
    let metadata_for_done = metadata.clone();

    tokio::spawn(async move {
        let seq = emit_responses_prologue(&tx, 0, &resp_id, created_at, &model, &metadata).await;
        let mut items = StreamItems::new(resp_id.clone(), seq);
        let mut events = Vec::new();
        let mut deltas = deltas;
        loop {
            let delta = match crate::ir::next_while_read(&mut deltas, &tx).await {
                Ok(Some(delta)) => delta,
                Ok(None) => break,
                // Closing the connection cancels the response: nothing is stored.
                Err(crate::ir::ClientGone) => return,
            };
            items.on_delta(delta, &mut events);
            for ev in events.drain(..) {
                emit(&tx, &ev).await;
            }
        }
        let (finish_reason, final_usage, error) = match items.end.take() {
            Some(End::Finished(reason, usage)) => {
                items.close(&mut events);
                (reason, Some(usage), None)
            }
            // An item the error cut short is not reported as done: a client
            // would run a half-written tool call.
            Some(End::Failed(message)) => (FinishReason::Error, None, Some(message)),
            None => {
                let message = "the reply ended before it was finished".to_string();
                (FinishReason::Error, None, Some(message))
            }
        };
        for ev in events.drain(..) {
            emit(&tx, &ev).await;
        }

        finalize_responses_stream(
            &tx,
            state_arc.clone(),
            FinalizeCtx {
                seq: items.seq,
                completed_items: items.done,
                final_usage,
                finish_reason,
                error,
                refusal_text: items.refusal,
                message_item_id: items.message.0,
                output_index: items.message.1,
                resp_id,
                created_at,
                model,
                metadata_for_done,
                store_flag,
                input_messages,
                conversation_id,
                conv_new_user_items,
            },
        )
        .await;
    });

    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}
