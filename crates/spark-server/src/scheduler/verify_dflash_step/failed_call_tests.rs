// SPDX-License-Identifier: AGPL-3.0-only

//! A verify step that fails part-way ends its request with an engine error.
//! Finishing it without one reads to the client as a complete answer and
//! publishes the half-advanced state to the prefix cache (`finish_sequence`).

use super::glm_owner::step_verify_glm_long_batched;
use super::step_verify_dflash;
use crate::scheduler::cancel_test_model::{SCRIPT, TestModel, VerifyScript};
use crate::scheduler::sched_ctx::SchedCtx;
use crate::scheduler::test_support::test_seq;
use crate::scheduler::types::ActiveSeq;
use std::sync::Arc;

fn model(picks: &[u32], owner_batch: bool, fail_call: Option<usize>) -> TestModel {
    SCRIPT.with(|s| *s.borrow_mut() = None);
    TestModel {
        tokens: vec![],
        host_logits: false,
        cancel_after_sampling: None,
        cancel_after_row_commit: None,
        verify: Some(Arc::new(VerifyScript {
            picks: picks.to_vec(),
            owner_batch,
            fail_call,
            ..Default::default()
        })),
    }
}

fn live(drafts: &[u32]) -> ActiveSeq {
    let (mut a, rx) = test_seq(vec![], 50, None, 8);
    std::mem::forget(rx);
    a.finished = false;
    a.min_tokens = 0;
    a.pending_drafts = drafts.to_vec();
    a
}

/// Whether the step failed the request, and the broadcasts it made.
fn single(fail_call: Option<usize>) -> (ActiveSeq, usize) {
    let model = model(&[41, 42, 43], false, fail_call);
    let sched = SchedCtx::for_test();
    let ctx = sched.verify_logits_ctx(None, None, None, None);
    let mut a = live(&[]);
    step_verify_dflash(&model, &mut a, &sched, &[41, 42], &[], 2, &ctx, true);
    let calls = model
        .verify
        .unwrap()
        .calls
        .load(std::sync::atomic::Ordering::Relaxed);
    (a, calls)
}

#[test]
fn a_failed_broadcast_is_an_engine_error() {
    let (a, calls) = single(None);
    assert!(!a.finished && a.engine_error.is_none(), "control");
    assert_eq!(a.output_tokens, [41, 42, 43]);
    assert_eq!(calls, 4, "command, width, tokens, accepted count");
    for n in 0..calls {
        let (a, _) = single(Some(n));
        assert!(a.finished && a.output_tokens.is_empty(), "call {n}");
        assert!(
            a.engine_error.is_some(),
            "call {n} finished without an error"
        );
    }
}

fn owners(fail_call: Option<usize>) -> (Vec<ActiveSeq>, Vec<String>) {
    let model = model(&[41, 43, 51, 53], true, fail_call);
    let sched = SchedCtx::for_test();
    let ctx = sched.verify_logits_ctx(None, None, None, None);
    let mut group = vec![live(&[41]), live(&[51])];
    let mut refs: Vec<&mut ActiveSeq> = group.iter_mut().collect();
    step_verify_glm_long_batched(&model, &mut refs, &sched, 1, &ctx, true, &[]);
    let log = model.verify.unwrap().log.lock().unwrap().clone();
    (group, log)
}

#[test]
fn a_failed_owner_batch_is_an_engine_error_for_every_unserved_owner() {
    let (group, log) = owners(None);
    assert!(
        group
            .iter()
            .all(|a| !a.finished && a.engine_error.is_none())
    );
    assert_eq!(group[0].output_tokens, [41, 43]);
    assert_eq!(group[1].output_tokens, [51, 53]);
    assert!(
        log[0].starts_with("owners ") && log[1] == "owner 0",
        "{log:?}"
    );
    let second = log.iter().position(|l| l == "owner 1").unwrap();
    for (n, served) in [(0, 0), (1, 0), (second, 1)] {
        let (group, _) = owners(Some(n));
        for (i, a) in group.iter().enumerate() {
            assert_eq!(a.finished, i >= served, "call {n} owner {i}");
            assert_eq!(a.engine_error.is_some(), i >= served, "call {n} owner {i}");
        }
    }
}
