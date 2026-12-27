// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use crate::sampler::sample_impl::draw;

fn gen_logits(seed: u64, n: usize, peaked: bool) -> Vec<f32> {
    let mut x = seed;
    let mut next = || {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((x >> 33) as f32) / (u32::MAX as f32)
    };
    let mut v: Vec<f32> = (0..n).map(|_| next() * 6.0 - 3.0).collect();
    if peaked {
        v[17] = 14.0;
        v[42] = 13.5;
        v[99] = 12.8;
        v[100] = 12.8; // exact tie
        v[200] = 11.2;
    }
    // Mask a slice to -inf like grammar / special-token masks do.
    for slot in v.iter_mut().skip(n / 2).take(n / 8) {
        *slot = f32::NEG_INFINITY;
    }
    v
}

fn reference_draw(raw: &[f32], params: &SamplingParams, seed: u64) -> u32 {
    let mut buf = raw.to_vec();
    apply_top_n_sigma_in_place(&mut buf, params.top_n_sigma);
    let logits: Vec<(u32, f32)> = buf
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i as u32, v))
        .collect();
    if logits.is_empty() {
        return argmax_first_wins_f32(&buf);
    }
    draw(logits, params, Some(seed), None).unwrap_or(0)
}

#[test]
fn pure_temp_matches_reference_exact() {
    let params = SamplingParams {
        temperature: 0.7,
        top_k: 0,
        top_p: 1.0,
        top_n_sigma: 1.0,
        min_p: 0.0,
        ..SamplingParams::greedy(16)
    };
    let raw = gen_logits(12345, 4096, true);
    for seed in 0..64u64 {
        let mut work = raw.clone();
        apply_top_n_sigma_in_place(&mut work, params.top_n_sigma);
        let fast = sample_unconstrained_or_nucleus(&mut work, &params, Some(seed)).unwrap();
        let ref_tok = reference_draw(&raw, &params, seed);
        assert_eq!(fast, ref_tok, "pure temp mismatch on seed {seed}");
    }
}

#[test]
fn top_p_and_min_p_match_reference_exact() {
    for &(top_p, min_p, top_n_sigma) in &[
        (0.95f32, 0.0f32, 1.0f32),
        (0.90, 0.0, 0.0),
        (1.0, 0.05, 1.0),
        (0.95, 0.02, 1.0),
    ] {
        let params = SamplingParams {
            temperature: 0.7,
            top_k: 0,
            top_p,
            top_n_sigma,
            min_p,
            ..SamplingParams::greedy(16)
        };
        let raw = gen_logits(9999, 4096, true);
        for seed in 0..64u64 {
            let mut work = raw.clone();
            apply_top_n_sigma_in_place(&mut work, params.top_n_sigma);
            let fast = sample_unconstrained_or_nucleus(&mut work, &params, Some(seed)).unwrap();
            let ref_tok = reference_draw(&raw, &params, seed);
            assert_eq!(
                fast, ref_tok,
                "mismatch for top_p={top_p} min_p={min_p} sigma={top_n_sigma} seed={seed}"
            );
        }
    }
}

#[test]
fn flat_top_p_falls_back_cleanly_and_in_place_matches() {
    // Completely flat distribution: `cand_sum` may still equal total_sum since
    // all weights are 1.0 >= 1e-5; verify both flat and tiny-temperature cases.
    let params = SamplingParams {
        temperature: 0.2,
        top_k: 0,
        top_p: 0.95,
        top_n_sigma: 0.0,
        min_p: 0.0,
        ..SamplingParams::greedy(16)
    };
    let raw = gen_logits(777, 2048, false);
    for seed in 0..32u64 {
        let mut work = raw.clone();
        let got = crate::sampler::sample_with_params_in_place(&mut work, &params, &[], Some(seed));
        let ref_tok = reference_draw(&raw, &params, seed);
        assert_eq!(got, ref_tok, "flat distribution mismatch on seed {seed}");
    }
}

#[test]
fn all_neg_inf_returns_zero_without_panic() {
    let params = SamplingParams {
        temperature: 0.7,
        top_k: 0,
        top_p: 0.95,
        top_n_sigma: 1.0,
        min_p: 0.0,
        ..SamplingParams::greedy(16)
    };
    let mut raw = vec![f32::NEG_INFINITY; 256];
    let got = crate::sampler::sample_with_params_in_place(&mut raw, &params, &[], Some(42));
    assert_eq!(got, 0);
}
