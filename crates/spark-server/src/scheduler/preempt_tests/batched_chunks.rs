// SPDX-License-Identifier: AGPL-3.0-only

//! A prompt loading beside others is cut into the same chunks, and its
//! recurrent state clamped at the same places, as the prompt loading alone.

use super::queue_first_chunk::{Tick, request};
use super::*;

/// The `(start, len)` of every chunk, and every position the recurrent state
/// was clamped at, while `prompts` equal prompts load beside `decoding`
/// running requests.
fn load(prompts: usize, decoding: usize) -> (Vec<(usize, usize)>, Vec<usize>) {
    let model = PreemptStubModel {
        cut_grid: 12,
        ..Default::default()
    };
    let mut t = Tick::new(&model, false, false);
    let (reqs, _rx): (Vec<_>, Vec<_>) = (0..prompts).map(|_| request(40)).unzip();
    t.admit(reqs);
    let (running, _running_rx): (Vec<_>, Vec<_>) =
        (0..decoding).map(|i| active_seq(8 + i, 2)).unzip();
    t.active.extend(running);
    for _ in 0..8 {
        t.step();
    }
    assert!(t.prefilling.is_empty(), "every prompt finished loading");
    let chunks = model.chunk_calls.lock().unwrap().clone();
    let clamps = model.clamped_at.lock().unwrap().clone();
    (chunks, clamps)
}

/// What one of `n` equal prompts saw.
fn each<T: Copy + Ord + std::fmt::Debug>(mut all: Vec<T>, n: usize) -> Vec<T> {
    all.sort();
    let one: Vec<T> = all.iter().step_by(n).copied().collect();
    let back: Vec<T> = one.iter().flat_map(|&x| vec![x; n]).collect();
    assert_eq!(all, back, "equal prompts load alike");
    one
}

#[test]
fn prompts_loading_together_are_cut_like_one_alone() {
    let (alone, _) = load(1, 0);
    assert_eq!(alone, [(0, 12), (12, 12), (24, 16)]);
    assert_eq!(each(load(2, 0).0, 2), alone);
}

#[test]
fn prompts_loading_beside_a_decoder_are_cut_like_one_alone() {
    assert_eq!(each(load(2, 1).0, 2), load(1, 0).0);
}

#[test]
fn prompts_loading_together_are_clamped_like_one_alone() {
    let (_, alone) = load(1, 0);
    assert_eq!(alone, [24, 40]);
    assert_eq!(each(load(2, 0).1, 2), alone);
}

#[test]
fn prompts_loading_beside_a_decoder_are_clamped_like_one_alone() {
    assert_eq!(each(load(2, 1).1, 2), load(1, 0).1);
}

/// The first chunk used to be capped like any other model's, so the second
/// one answered without it.
#[test]
fn a_model_that_cannot_chunk_gets_the_whole_prompt_at_once() {
    for prompts in [1, 2] {
        let model = PreemptStubModel {
            one_chunk_mla: true,
            ..Default::default()
        };
        let mut t = Tick::new(&model, false, false);
        let (reqs, _rx): (Vec<_>, Vec<_>) = (0..prompts).map(|_| request(40)).unzip();
        t.admit(reqs);
        for _ in 0..4 {
            t.step();
        }
        assert!(t.prefilling.is_empty(), "every prompt finished loading");
        let chunks = model.chunk_calls.lock().unwrap().clone();
        assert_eq!(chunks, vec![(0, 40); prompts]);
    }
}

/// Prompts of different lengths that arrive together are held back whole, and
/// each used to load at the raw chunk limit instead of on the cut grid.
#[test]
fn a_prompt_held_back_whole_is_cut_like_one_alone() {
    let model = PreemptStubModel {
        cut_grid: 12,
        ..Default::default()
    };
    let mut t = Tick::new(&model, true, true);
    let (first, _rx1) = request(20);
    let (held, _rx2) = request(40);
    t.admit(vec![first, held]);
    let held = t.prefilling.iter_mut().find(|p| p.chunk_offset == 0);
    held.expect("the second prompt waits").queued_first_chunk = None;
    for _ in 0..8 {
        t.step();
    }
    assert!(t.prefilling.is_empty(), "every prompt finished loading");
    let chunks = model.chunk_calls.lock().unwrap().clone();
    let held = &chunks[chunks.len() - 3..];
    assert_eq!(held, load(1, 0).0);
}
