// SPDX-License-Identifier: AGPL-3.0-only

//! `/v1/completions` errors: streaming frames must be valid JSON whatever the
//! scheduler's error text contains, and the blocking status must be right.

use super::*;
use crate::api::inference_types::{InferenceRequest, StreamEvent};
use crate::main_modules::model_host::CurrentModel;
use serde_json::{Value, json};

/// Drive one streaming completion whose scheduler answers with `event`, and
/// return every SSE `data:` payload except the closing `[DONE]`.
async fn stream_payloads(event: StreamEvent) -> Vec<String> {
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let state = Arc::new(AppState {
        request_tx: tx,
        ..crate::api::test_app_state::app_state(super::spec_policy_tests::tokenizer())
    });
    let req: CompletionRequest = serde_json::from_value(json!({
        "model": "fixture", "prompt": [1], "max_tokens": 1, "stream": true
    }))
    .unwrap();
    let scheduler = tokio::spawn(async move {
        let Some(InferenceRequest::Streaming { token_tx, .. }) = rx.recv().await else {
            panic!("expected a streaming request");
        };
        token_tx.send(event).await.unwrap();
    });
    let response =
        crate::api::completions::completions(CurrentModel(state), Ok(axum::Json(req))).await;
    assert_eq!(response.status(), StatusCode::OK);
    scheduler.await.unwrap();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    String::from_utf8(body.to_vec())
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(str::to_owned)
        .collect()
}

#[tokio::test]
async fn stream_errors_are_openai_errors_whatever_their_text() {
    let msg = "CUDA error: \"illegal address\"\nat C:\\kernels\\moe.cu";
    let events = [
        (StreamEvent::Error(msg.into()), "server_error", 500),
        (
            StreamEvent::InvalidRequest(msg.into()),
            "invalid_request_error",
            400,
        ),
    ];
    for (event, kind, code) in events {
        let payloads = stream_payloads(event).await;
        assert_eq!(payloads.len(), 1, "{payloads:?}");
        let frame: Value = serde_json::from_str(&payloads[0])
            .unwrap_or_else(|e| panic!("malformed error frame {:?}: {e}", payloads[0]));
        assert_eq!(
            frame,
            json!({"error": {"message": msg, "type": kind, "code": code}})
        );
    }
}

/// The scheduler can die with a reply half sent. Its client must not read the
/// closing `[DONE]` as the end of a whole reply.
#[tokio::test]
async fn a_reply_the_scheduler_abandoned_ends_with_an_error() {
    let payloads = stream_payloads(StreamEvent::Token(0)).await;
    assert_eq!(payloads.len(), 2, "{payloads:?}");
    let last: Value = serde_json::from_str(&payloads[1]).unwrap();
    assert_eq!(last["error"]["type"], "server_error");
}

/// Nothing follows the event that ends a reply.
#[tokio::test]
async fn a_finished_reply_gets_no_second_ending() {
    let payloads = stream_payloads(StreamEvent::InvalidRequest("too long".into())).await;
    assert_eq!(payloads.len(), 1, "{payloads:?}");
}

/// A 500 is retried by SDKs; a request that can never be served must not be.
#[tokio::test]
async fn a_request_that_cannot_be_served_is_400_not_500() {
    for (error, status) in [
        (
            anyhow::Error::from(crate::api::InvalidRequestError("too long".into())),
            StatusCode::BAD_REQUEST,
        ),
        (anyhow::anyhow!("gpu"), StatusCode::INTERNAL_SERVER_ERROR),
    ] {
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        let state = Arc::new(AppState {
            request_tx: tx,
            ..crate::api::test_app_state::app_state(super::spec_policy_tests::tokenizer())
        });
        let req: CompletionRequest = serde_json::from_value(json!({
            "model": "fixture", "prompt": [1], "max_tokens": 1
        }))
        .unwrap();
        let scheduler = tokio::spawn(async move {
            let Some(InferenceRequest::Blocking { response_tx, .. }) = rx.recv().await else {
                panic!("expected a blocking request");
            };
            assert!(response_tx.send(Err(error)).is_ok());
        });
        let response =
            crate::api::completions::completions(CurrentModel(state), Ok(axum::Json(req))).await;
        scheduler.await.unwrap();
        assert_eq!(response.status(), status);
    }
}
