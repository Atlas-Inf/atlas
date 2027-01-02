// SPDX-License-Identifier: AGPL-3.0-only

//! A paused request goes before a new one.

use super::super::admission::gate_admissions;
use super::super::types::{PendingQueue, PreemptedSeq};
use super::queue_first_chunk::request;
use super::*;
use parking_lot::Condvar;
use std::sync::Arc;

/// It needs more free blocks to come back than a short request reserves, so
/// admitting those kept it out for as long as they kept arriving.
#[test]
fn nothing_new_starts_while_a_request_is_paused() {
    let model = PreemptStubModel {
        total_blocks: 1024,
        ..Default::default()
    };
    let pending = Arc::new((
        parking_lot::Mutex::new(PendingQueue {
            requests: vec![request(40).0],
            closed: false,
            rotations: vec![],
            scores: vec![],
        }),
        Condvar::new(),
    ));
    let gate = |reqs, preempted: &[PreemptedSeq]| {
        gate_admissions(
            &model,
            &pending,
            reqs,
            &[],
            &[],
            &[],
            preempted,
            4096,
            4096,
            16,
        )
        .len()
    };
    let queued = || -> Vec<usize> {
        let q = pending.0.lock();
        q.requests.iter().map(|r| r.prompt_len()).collect()
    };
    let (running, _rx) = active_seq(0, 2);
    let paused = [preempt_requeue(&model, running)];
    assert_eq!(gate(vec![request(20).0, request(30).0], &paused), 0);
    assert_eq!(queued(), [20, 30, 40], "they wait in their order");
    assert_eq!(gate(vec![request(20).0, request(30).0], &[]), 2);
}
