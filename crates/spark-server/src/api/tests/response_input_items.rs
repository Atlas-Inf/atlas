// SPDX-License-Identifier: AGPL-3.0-only

use std::sync::Arc;

use axum::{Router, body::Body, http::Request, routing::get};
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::main_modules::{model_host::ModelHost, serve_load::Carried};
use crate::response_store::{StoredEntry, StoredKind};

async fn page(app: &Router, query: &str) -> Value {
    let request = Request::builder()
        .uri(format!("/v1/responses/resp_1/input_items?{query}"))
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    serde_json::from_slice(&body).unwrap()
}

#[tokio::test]
async fn every_input_item_can_be_read_as_sent() {
    let mut messages: Vec<Value> = (0..22)
        .map(|i| json!({"role": "user", "content": i.to_string()}))
        .collect();
    messages.extend([
        json!({"role": "assistant", "tool_calls": [
            {"id": "call_1", "function": {"name": "f", "arguments": "{}"}}]}),
        json!({"role": "tool", "content": "42", "tool_call_id": "call_1"}),
        json!({"role": "assistant", "content": "the reply"}),
    ]);
    let carried = Carried::from_env();
    carried.response_store.insert(StoredEntry {
        id: "resp_1".into(),
        kind: StoredKind::Response,
        model: "fixture".into(),
        created_at: 0,
        messages: serde_json::from_value(messages.into()).unwrap(),
        body: json!({}),
        last_access: std::time::Instant::now(),
    });
    let host = Arc::new(ModelHost::empty());
    host.set_process(carried);
    let app = Router::new()
        .route(
            "/v1/responses/{id}/input_items",
            get(crate::api::list_response_input_items),
        )
        .with_state(host);

    let first = page(&app, "").await;
    assert_eq!(first["data"].as_array().unwrap().len(), 20);
    assert_eq!(first["has_more"], true);
    let rest = page(
        &app,
        &format!("after={}", first["last_id"].as_str().unwrap()),
    )
    .await;
    let rest_items = rest["data"].as_array().unwrap();
    assert_eq!(rest["has_more"], false);
    assert_eq!(rest_items.len(), 4, "the reply itself is not an input");
    assert_eq!(rest_items[0]["content"][0]["text"], "20");
    assert_eq!(rest_items[2]["type"], "function_call");
    assert_eq!(rest_items[2]["call_id"], "call_1");
    assert_eq!(rest_items[3]["type"], "function_call_output");
    assert_eq!(rest_items[3]["output"], "42");
}
