// SPDX-License-Identifier: AGPL-3.0-only

use super::SamplingParams;
use super::sample_impl::{
    argmax_first_wins_f32, argmax_last_wins_f32, sample_with_params_history,
    sample_with_params_seeded,
};

#[test]
fn top_n_sigma_with_masked_logits_full_row() {
    let mut params = SamplingParams::greedy(1);
    (params.temperature, params.top_n_sigma) = (4.0, 0.1);
    let mask = f32::NEG_INFINITY;
    for (row, expected) in [
        ([3.0, 0.0, 0.0, mask, -1.0], 0),
        ([mask; 5], 0),
        ([mask, 3.0, mask, mask, mask], 1),
    ] {
        let bytes: Vec<_> = row.into_iter().flat_map(f32::to_le_bytes).collect();
        let sample = |seed| sample_with_params_seeded(&bytes, &params, &[], Some(seed));
        (0..32).for_each(|seed| assert_eq!(sample(seed), expected));
    }
}

fn reference(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn agree(v: &[f32]) {
    assert_eq!(argmax_last_wins_f32(v), reference(v), "diverged on {v:?}");
}

#[test]
fn matches_max_by_reference() {
    agree(&[]);
    agree(&[1.0]);
    agree(&[1.0, 3.0, 2.0]);
    // Ties resolve to the LAST index — the opposite of the verify path.
    agree(&[1.0, 5.0, 5.0, 5.0, 2.0]);
    agree(&[5.0, 1.0, 5.0]);
    // Tie straddling the 8-lane boundary.
    agree(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 9.0]);
    agree(&[-5.0, -1.0, -3.0]);
    agree(&[-0.0, 0.0, -0.0]);
    agree(&[f32::NEG_INFINITY, f32::NEG_INFINITY]);
    agree(&[f32::INFINITY, 1.0, f32::INFINITY]);
    // NaN cases route to the verbatim fallback => trivially identical,
    // but assert anyway so the routing itself is covered.
    agree(&[f32::NAN, 1.0, 2.0]);
    agree(&[1.0, 2.0, f32::NAN]);
    agree(&[f32::NAN]);
}

fn params_temp0() -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        top_n_sigma: 0.0,
        min_p: 0.0,
        logit_bias: Vec::new(),
        repetition_penalty: 1.0,
        repetition_penalty_window: 0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        lz_penalty: 0.0,
        dry_multiplier: 0.0,
        dry_base: 1.75,
        dry_allowed_length: 0,
        dry_sequence_breakers: Vec::new(),
        max_tokens: 16,
        stop_token_ids: Vec::new(),
        seed: Some(0),
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn greedy_pick_is_first_index_wins_on_ties() {
    // Production contract (2026-10-11): the CPU greedy bypass must return
    // the LOWEST tied index — identical to the GPU argmax kernel, the CPU
    // verify argmax and torch.argmax/vLLM greedy. BF16 logits tie exactly
    // and the old last-wins rule made serial decode diverge from verify.
    let v = [1.0f32, 5.0, 5.0, 5.0, 2.0];
    assert_eq!(
        sample_with_params_history(&f32_bytes(&v), &params_temp0(), &[]),
        1
    );
    // Tie straddling the 8-lane boundary.
    let v2 = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 9.0];
    assert_eq!(
        sample_with_params_history(&f32_bytes(&v2), &params_temp0(), &[]),
        7
    );
    // argmax_first_wins_f32 directly.
    assert_eq!(argmax_first_wins_f32(&v), 1);
}

#[test]
fn greedy_pick_nan_is_deterministic() {
    // first-wins: NaN never wins — a NaN AFTER the max must not displace
    // it; all-NaN deterministically falls back to index 0.
    let v = [1.0f32, 5.0, 5.0, f32::NAN];
    assert_eq!(
        sample_with_params_history(&f32_bytes(&v), &params_temp0(), &[]),
        1
    );
    let v_nan = [f32::NAN, 2.0, 1.0];
    assert_eq!(
        sample_with_params_history(&f32_bytes(&v_nan), &params_temp0(), &[]),
        1
    );
    let v_all_nan = [f32::NAN; 4];
    assert_eq!(
        sample_with_params_history(&f32_bytes(&v_all_nan), &params_temp0(), &[]),
        0
    );
}

#[test]
fn vocab_sized_last_wins() {
    let mut v: Vec<f32> = (0..248_320)
        .map(|i| (((i * 2654435761u64 as usize) % 100_003) as f32) / 1000.0 - 50.0)
        .collect();
    v[100_000] = 999.0;
    v[200_000] = 999.0; // duplicate max — LAST must win here
    assert_eq!(argmax_last_wins_f32(&v), reference(&v));
    assert_eq!(argmax_last_wins_f32(&v), 200_000);
}
