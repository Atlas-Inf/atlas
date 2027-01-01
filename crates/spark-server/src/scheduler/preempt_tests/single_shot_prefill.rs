// SPDX-License-Identifier: AGPL-3.0-only

//! The single-shot prefill (`--max-prefill-tokens 0`) must serve a request as
//! the chunked one does.

use super::super::prefill_request;
use super::super::sched_ctx::SchedCtx;
use super::super::test_support::test_request;
use super::*;
use crate::api::InferenceRequest;
use crate::api::inference_types::StreamEvent;

/// A seeded streaming request with the DRY settings `(0.8, 1.5, 7)`. It
/// samples: a greedy first token is a device argmax the stub lacks.
fn prefill(eos: &[u32]) -> (Option<ActiveSeq>, Vec<u32>) {
    let (token_tx, mut token_rx) = tokio::sync::mpsc::channel(8);
    let mut req = test_request!(Streaming, token_tx,
        cancel_flag: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),);
    if let InferenceRequest::Streaming {
        temperature,
        dry_multiplier,
        dry_base,
        dry_allowed_length,
        ..
    } = &mut req
    {
        *temperature = 0.5;
        (*dry_multiplier, *dry_base, *dry_allowed_length) = (0.8, 1.5, 7);
    }
    let model = PreemptStubModel::default();
    let sched = SchedCtx::for_test();
    let active = prefill_request(
        &sched, None, None, None, None, &model, req, eos, &mut None, 0, None,
    )
    .expect("prefill runs");
    let mut streamed = Vec::new();
    while let Ok(event) = token_rx.try_recv() {
        if let StreamEvent::Token(t) = event {
            streamed.push(t);
        }
    }
    (active, streamed)
}

#[test]
fn it_keeps_the_dry_settings() {
    let (active, _) = prefill(&[u32::MAX]);
    let a = active.expect("decodes on");
    let dry = (a.dry_multiplier, a.dry_base, a.dry_allowed_length);
    assert_eq!(dry, (0.8, 1.5, 7));
}

#[test]
fn it_never_streams_an_end_token() {
    let (active, first) = prefill(&[u32::MAX]);
    assert_eq!(first, active.expect("decodes on").output_tokens);
    // The same seeded first token, now an end token: the reply is over, and
    // the client never sees it.
    let (active, streamed) = prefill(&first);
    assert!(active.is_none());
    assert_eq!(streamed, Vec::<u32>::new());
}
