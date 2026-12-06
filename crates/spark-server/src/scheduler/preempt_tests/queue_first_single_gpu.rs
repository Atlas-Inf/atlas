// SPDX-License-Identifier: AGPL-3.0-only

//! Single-GPU staggered C4 regression for `ATLAS_PREFILL_QUEUE_FIRST_CHUNK=1`
//! combined with `ATLAS_PREFILL_SRPT=1`.

use super::PreemptStubModel;
use super::queue_first_chunk::{Tick, request};

/// Regression (2026-12-01, 27B TP=1 staggered C4): on a single-GPU model
/// (`!model.is_ep()`), `ATLAS_PREFILL_QUEUE_FIRST_CHUNK=1` + `ATLAS_PREFILL_SRPT=1`
/// must queue new multi-chunk arrivals behind an in-flight prefill and finish
/// the shortest remaining prompt FIRST (promoting stream 0 to `active`) instead
/// of running all 4 streams' chunk-0 inline or in lockstep round-robin.
#[test]
fn single_gpu_staggered_c4_finishes_stream0_before_starting_queued_arrivals() {
    let model = PreemptStubModel::default(); // ep = false (single GPU, e.g. 27B TP=1)
    let mut t = Tick::new(&model, true, true);
    let (s0, _r0) = request(20); // 16-tok chunk 0 + 4-tok tail
    let (s1, _r1) = request(20);
    let (s2, _r2) = request(20);
    let (s3, _r3) = request(20);

    // Tick 0: s0 arrives alone and runs its 16-tok chunk 0 inline (4 tokens left).
    t.admit(vec![s0]);
    assert_eq!(t.queue(), vec![(20, 16, None)]);
    assert_eq!(t.active.len(), 0);

    // Tick 1: s1, s2, s3 arrive while s0 is in flight -> all three queue behind s0.
    t.admit(vec![s1, s2, s3]);
    assert_eq!(
        t.queue(),
        vec![
            (20, 16, None),
            (20, 0, Some(16)),
            (20, 0, Some(16)),
            (20, 0, Some(16)),
        ]
    );

    // Next continue step MUST finish s0's 4-token tail and promote s0 to active
    // rather than advancing s1..s3 in lockstep.
    t.step();
    assert_eq!(
        t.active.len(),
        1,
        "s0 must promote to active before s1..s3 prefill"
    );
    assert_eq!(
        t.queue(),
        vec![(20, 0, Some(16)), (20, 0, Some(16)), (20, 0, Some(16))],
        "s1..s3 remain queued until s0 completes its tail"
    );
}
