// SPDX-License-Identifier: AGPL-3.0-only

//! The mixed forward (a prefill chunk fused with the active sequences'
//! decode) against speculation, on the scripted model and the real continue
//! phase. The stub's `mixed_forward` is the trait default, a `decode_batch`
//! then the chunk, so `decode_calls` counts mixed steps.

use super::super::test_support::RespRx;
use super::queue_first_chunk::{Tick, chunks, request};
use super::*;

/// A 40-token prompt 16 tokens in, beside `n` decoding sequences.
fn mid_prefill<'a>(model: &'a PreemptStubModel, n: usize) -> (Tick<'a>, Vec<RespRx>) {
    let mut t = Tick::new(model, false, false);
    let (req, rx) = request(40);
    t.admit(vec![req]);
    assert_eq!(t.queue(), vec![(40, 16, None)]);
    let mut rxs = vec![rx];
    for slot in 1..=n {
        let (a, rx) = active_seq(slot, 3);
        t.active.push(a);
        rxs.push(rx);
    }
    (t, rxs)
}

/// A DFlash serve speculates at every width and its mixed forward leaves the
/// prefilling sequence without drafter context, so the chunk runs alone.
#[test]
fn a_dflash_serve_runs_the_chunk_alone_beside_two_decoders() {
    let model = PreemptStubModel::default();
    let (mut t, _rxs) = mid_prefill(&model, 2);
    t.step_spec(true, true);
    assert_eq!(model.decode_calls.load(Ordering::SeqCst), 0);
    assert_eq!(chunks(&model), vec![(0, 16), (16, 16)]);
    assert_eq!(t.queue(), vec![(40, 32, None)]);
    assert_eq!(t.active.len(), 2);
}

/// One decoder speculating on any lane takes its own step: no mixed step.
#[test]
fn a_lone_speculating_decoder_is_not_mixed() {
    let model = PreemptStubModel::default();
    let (mut t, _rxs) = mid_prefill(&model, 1);
    t.step_spec(true, false);
    assert_eq!(model.decode_calls.load(Ordering::SeqCst), 0);
    assert_eq!(chunks(&model), vec![(0, 16), (16, 16)]);
}

/// The single-sequence lanes decode plainly past one decoder, where the
/// mixed step still applies.
#[test]
fn two_decoders_on_a_single_sequence_lane_still_mix() {
    let model = PreemptStubModel::default();
    let (mut t, _rxs) = mid_prefill(&model, 2);
    t.step_spec(true, false);
    assert_eq!(model.decode_calls.load(Ordering::SeqCst), 1);
    assert_eq!(chunks(&model), vec![(0, 16), (16, 16)]);
}

/// The decoders' token ran before the chunk failed: only the prompt fails, and
/// the tick reports its decode step, or the same token would run again.
#[test]
fn a_failed_chunk_does_not_repeat_the_decoders_step() {
    let model = PreemptStubModel::default();
    let (mut t, _rxs) = mid_prefill(&model, 2);
    model.refuse_chunks.store(1, Ordering::SeqCst);
    assert!(t.step(), "the decode step was taken");
    assert_eq!(model.decode_calls.load(Ordering::SeqCst), 1);
    assert!(t.queue().is_empty(), "the prompt failed");
}

/// The same with two prompts loading, where the one that did not fail goes on.
#[test]
fn a_failed_prompt_of_a_group_fails_alone_and_repeats_no_step() {
    let model = PreemptStubModel::default();
    let mut t = Tick::new(&model, false, false);
    let ((first, _rx1), (second, _rx2)) = (request(40), request(39));
    t.admit(vec![first, second]);
    assert_eq!(t.queue(), vec![(40, 16, None), (39, 16, None)]);
    let (a, _rx3) = active_seq(2, 3);
    t.active.push(a);
    model.refuse_chunks.store(1, Ordering::SeqCst);
    assert!(t.step(), "the decode step was taken");
    assert_eq!(model.decode_calls.load(Ordering::SeqCst), 1);
    let left = t.queue();
    assert_eq!(left.len(), 1, "one prompt failed: {left:?}");
    assert!(
        left[0].0 == 39 && left[0].1 > 16,
        "the other went on: {left:?}"
    );
}
