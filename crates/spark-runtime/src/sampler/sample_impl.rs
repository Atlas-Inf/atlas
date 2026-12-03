// SPDX-License-Identifier: AGPL-3.0-only
//
// Core sampling pipeline (`sample_with_params_history` + seeded
// implementation). Split out of `sampler.rs` to keep the parent file
// under the 500-line cap. The parent re-exports these via `pub use`.

use super::absent::Absent;
use super::{SamplingParams, apply_penalties_and_bias, argmax_first_wins_f32, record_entropy};

pub fn sample_with_params_history(
    data: &[u8],
    params: &SamplingParams,
    token_history: &[u32],
) -> u32 {
    sample_with_params_seeded(data, params, token_history, params.seed)
}

/// Core sampling pipeline with explicit seed control.
/// `seed` overrides the RNG for deterministic sampling. None = thread_rng.
pub fn sample_with_params_seeded(
    data: &[u8],
    params: &SamplingParams,
    token_history: &[u32],
    seed: Option<u64>,
) -> u32 {
    // A whole row always decides the pick.
    sample_core(data, params, token_history, seed).unwrap_or(0)
}

fn sample_core(
    data: &[u8],
    params: &SamplingParams,
    token_history: &[u32],
    seed: Option<u64>,
) -> Option<u32> {
    let n = data.len() / 4;
    let top_n_sigma = params.top_n_sigma;

    // Read raw logits into a mutable vec for in-place modifications.
    // Penalties (repetition / presence / frequency / LZ / DRY) and
    // logit_bias are applied to `raw_logits` BEFORE the greedy bypass
    // below, so they take effect even at `temperature == 0.0`. Atlas
    // previously short-circuited to `argmax(raw_logits)` for greedy,
    // silently dropping caller-configured penalties — the 2026-05-01
    // sweep showed this caused Gemma-4-31B's haiku to enter a
    // repetition loop ("la... la... laaaL!") even with the model's
    // configured `repetition_penalty=1.1` because the harness uses
    // `temperature=0`. HF Transformers, vLLM, and llama.cpp all run
    // LogitsProcessor (penalties + bias) before greedy argmax — Atlas
    // is the outlier here.
    // Chunked conversion instead of per-element indexed `read_f32`: the
    // indexed form does four bounds-checked byte reads per element through a
    // shared counter, which the compiler lowers poorly; `chunks_exact` is the
    // canonical vectorisable shape. Same bytes, same values.
    let mut raw_logits: Vec<f32> = data
        .chunks_exact(4)
        .take(n)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    // ── 0. Penalties (repetition / presence / frequency / LZ / DRY) +
    //       logit bias, applied in place via the shared SSOT helper.
    // Identical behavior to the previous inline block; the same helper is
    // now also invoked on the MTP verify + bootstrap paths so all three
    // emit/verify sites apply the same penalties+bias+history.
    apply_penalties_and_bias(&mut raw_logits, params, token_history);

    // ── Greedy bypass (post-penalty argmax) ──
    // At `temperature == 0.0` we return argmax of the penalty/bias-modified
    // logits. We bypass top_n_sigma, temperature scaling, top_k, top_p,
    // min_p — all of those either filter (set values to -inf) or apply
    // monotonic transforms, neither of which can re-order the maximum. Only
    // penalties + logit_bias actually re-order logits, so as long as those
    // ran first, this argmax is correct AND respects caller config.
    //
    // Exact ties resolve to the LOWEST index, as on every other greedy pick
    // in the engine (the GPU `argmax_bf16` kernels and the verify path):
    // quantized logits tie often, so one rule is what lets a speculative
    // verify commit exactly the tokens this pick would.
    if params.temperature <= 0.0 {
        return Some(argmax_first_wins_f32(&raw_logits));
    }
    let temperature = params.temperature;

    // ── Fast top-k (exact) ──
    // With no top-n-sigma filter and a small top_k, the draw below only ever
    // sees the k best scaled logits, sorted by `draw`'s total order (value
    // descending, then the lower id). Collecting all ~248K `(id, logit / T)`
    // pairs and quickselecting them cost ~2 ms a row (a K=3 verify samples
    // four rows every step). One pass keeping the best k builds the same
    // sorted vector `draw` would have truncated to, so the pick, the RNG
    // draw and the recorded entropy are unchanged. Taken only when more than
    // k logits are finite (otherwise `draw` keeps every one, unsorted).
    if top_n_sigma <= 0.0 && fast_top_k_enabled() {
        let k = params.top_k as usize;
        if k > 0 && k <= FAST_TOP_K_MAX && k < n {
            if let Some(logits) = top_k_scaled(&raw_logits, k, temperature) {
                return draw(logits, params, seed, None);
            }
        }
    }

    // ── 1. Top-n-sigma: filter noise in logit space (temperature-invariant) ──
    // Keep tokens with logit >= mean - n*sigma. Filters NVFP4 quantization noise.
    if top_n_sigma > 0.0 {
        let sum: f32 = raw_logits.iter().sum();
        let mean = sum / n as f32;
        let var: f32 = raw_logits.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n as f32;
        let sigma = var.sqrt();
        if sigma > 0.0 {
            let threshold = mean - top_n_sigma * sigma;
            for logit in raw_logits.iter_mut() {
                if *logit < threshold {
                    *logit = f32::NEG_INFINITY;
                }
            }
        }
    }

    // ── 2. Temperature scaling ──
    let logits: Vec<(u32, f32)> = raw_logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite()) // Skip -inf tokens from top-n-sigma
        .map(|(i, v)| (i as u32, v / temperature))
        .collect();

    if logits.is_empty() {
        // Fallback: if top-n-sigma filtered everything, use argmax of original
        return Some(argmax_first_wins_f32(&raw_logits));
    }
    draw(logits, params, seed, None)
}

/// Largest top_k the single-pass selection serves (its insertion is O(k)).
const FAST_TOP_K_MAX: usize = 1024;

/// `ATLAS_SAMPLER_FAST_TOPK=0` restores the full collect-and-select path.
fn fast_top_k_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_SAMPLER_FAST_TOPK").map_or(true, |v| v != "0"))
}

/// The `k` best finite `logit / temperature` values of `raw`, as `(id, value)`
/// sorted value-descending then id-ascending (`draw`'s order). `None` when at
/// most `k` are finite. Ids arrive ascending, so a later equal value never
/// displaces an earlier one, and it enters below every equal value already
/// kept: both match the total order's lower-id tie-break.
pub(super) fn top_k_scaled(raw: &[f32], k: usize, temperature: f32) -> Option<Vec<(u32, f32)>> {
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    let mut finite = 0usize;
    for (i, &v) in raw.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        finite += 1;
        let x = v / temperature;
        if top.len() == k {
            // Full: only a strictly greater value enters.
            if !(x > top[k - 1].1) {
                continue;
            }
            top.pop();
        }
        // First slot whose value is strictly below `x`.
        let at = top.partition_point(|&(_, y)| !(y < x));
        top.insert(at, (i as u32, x));
    }
    (finite > k).then_some(top)
}

/// Steps 3 on of the sampler over the scaled, finite `logits`. With
/// `absent` (and top-n-sigma's guaranteed keep, when its filter ran on the
/// full row), `None` when the present tokens do not decide the pick.
pub(super) fn draw(
    mut logits: Vec<(u32, f32)>,
    params: &SamplingParams,
    seed: Option<u64>,
    absent: Option<(Absent, Option<usize>)>,
) -> Option<u32> {
    let (top_k, top_p, min_p) = (params.top_k as usize, params.top_p, params.min_p);
    let sigma_kept = absent.and_then(|(_, kept)| kept);
    let absent = absent.map(|(a, _)| a);
    // Every absent token's scaled logit is at most `bound_scaled` (division
    // by a positive temperature is monotone; it keeps distinct BF16 logits
    // distinct, so the order is the raw one).
    let bound_scaled = absent.map(|a| a.bound / params.temperature);
    let beats_absent = |logit: f32, id: u32| {
        absent.is_none_or(|a| a.beaten_by(bound_scaled.unwrap_or(a.bound), logit, id))
    };

    // ── 3. Rank-dependent filtering (top-k / min-p / top-p) ──
    // These need descending order — but a full O(n·log n) sort of the whole
    // ~248K vocab every token is wasteful when top_k caps survivors at a small
    // k (the model default here is top_k=20; a full sort was ~2.3ms/tok). Use
    // an O(n) quickselect to isolate the top-k, then sort only those k. Pure
    // temperature sampling (no top_k/top_p/min_p) needs no ordering at all —
    // the multinomial draw below is order-independent — so skip sorting.
    //
    // The order is total: value descending, then the lower index, so exact
    // ties (frequent in BF16 logits) fall the same way on every run and on a
    // split verify head's candidates as on the full row.
    let cmp_desc = |a: &(u32, f32), b: &(u32, f32)| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    };
    // Whether absent tokens are still candidates (no top-k / min-p cut yet).
    let mut open = absent.is_some();
    let sorted = if top_k > 0 && top_k < logits.len() {
        // Quickselect the top-k into [0, top_k) (O(n)), drop the rest, then
        // sort just the k survivors (O(k·log k)). Identical result to
        // full-sort-then-truncate; min-p/top-p below run over these k.
        logits.select_nth_unstable_by(top_k, cmp_desc);
        logits.truncate(top_k);
        logits.sort_unstable_by(cmp_desc);
        // The k present survivors are the row's top k when the last beats
        // every absent token.
        let (id, logit) = logits[top_k - 1];
        if !beats_absent(logit, id) {
            return None;
        }
        open = false;
        true
    } else if open {
        // A top-k past the present tokens, or none with no min-p/top-p:
        // absent tokens stay in the draw.
        if top_k > 0 || (min_p <= 0.0 && top_p >= 1.0) {
            return None;
        }
        logits.sort_unstable_by(cmp_desc);
        true
    } else if min_p > 0.0 || top_p < 1.0 {
        // No top-k cap, but min-p/top-p still need full descending order.
        logits.sort_unstable_by(cmp_desc);
        true
    } else {
        false
    };

    // ── 4. Softmax ──
    // `sorted` ⇒ logits[0] is the max; otherwise reduce for it. min_p/top_p
    // below are only reachable when `sorted` is true, so their reliance on
    // descending order still holds.
    let max_val = if sorted {
        logits[0].1
    } else {
        logits
            .iter()
            .map(|&(_, v)| v)
            .fold(f32::NEG_INFINITY, f32::max)
    };
    let mut probs: Vec<(u32, f32)> = logits
        .iter()
        .map(|&(idx, logit)| (idx, (logit - max_val).exp()))
        .collect();
    // An absent token's probability is at most this.
    let absent_prob = bound_scaled.map(|b| (b - max_val).exp());

    // ── 4b. Entropy: H = -Σ p·ln(p) over the post-softmax distribution ──
    // (a row with absent tokens has no whole distribution to report)
    if absent.is_none() {
        let sum: f32 = probs.iter().map(|p| p.1).sum();
        if sum > 0.0 {
            let inv = 1.0 / sum;
            let h: f32 = probs
                .iter()
                .map(|&(_, w)| {
                    let p = w * inv;
                    if p > 1e-10 { -p * p.ln() } else { 0.0 }
                })
                .sum();
            record_entropy(h);
        }
    }

    // ── 5. Min-p: keep tokens with prob >= min_p * max_prob ──
    if min_p > 0.0 {
        let max_prob = probs[0].1; // Already sorted descending
        let threshold = min_p * max_prob;
        if open {
            // Every absent token must fall below the floor.
            if absent_prob.is_some_and(|p| p >= threshold) {
                return None;
            }
            open = false;
        }
        probs.retain(|p| p.1 >= threshold);
    }
    // The tokens the top-p cut and the draw see must all survive the full
    // row's top-n-sigma filter.
    if sigma_kept.is_some_and(|kept| open || probs.len() > kept) {
        return None;
    }

    // ── 6. Top-p (nucleus) ──
    if top_p < 1.0 {
        let tail = match absent {
            Some(a) if open => (a.log_mass - max_val).exp(),
            _ => 0.0,
        };
        let sum: f32 = probs.iter().map(|p| p.1).sum::<f32>() + tail;
        let mut cumsum = 0.0f32;
        let mut cutoff = probs.len();
        let mut cut = false;
        for (i, &(_, prob)) in probs.iter().enumerate() {
            cumsum += prob / sum;
            if cumsum >= top_p {
                cutoff = i + 1;
                cut = true;
                break;
            }
        }
        // With absent tokens still in, the nucleus must close on a present
        // token that beats every absent one (`probs` is a prefix of `logits`).
        if open && !(cut && beats_absent(logits[cutoff - 1].1, logits[cutoff - 1].0)) {
            return None;
        }
        probs.truncate(cutoff);
    }

    // Multinomial sample from the filtered distribution.
    let sum: f32 = probs.iter().map(|p| p.1).sum();
    let random_val: f32 = if let Some(s) = seed {
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(s);
        rng.r#gen::<f32>()
    } else {
        rand::random::<f32>()
    };
    let threshold = random_val * sum;
    let mut cumsum = 0.0f32;
    for &(idx, prob) in &probs {
        cumsum += prob;
        if cumsum >= threshold {
            return Some(idx);
        }
    }
    Some(probs.last().map_or(0, |p| p.0))
}

/// Greedy pick with `max_by(partial_cmp.unwrap_or(Equal))` semantics —
/// LAST-index-wins (Rust's `max_by` returns the last of several equal
/// maxima). Retained for reference/tests only: the production greedy bypass
/// now uses `argmax_first_wins` (2026-10-11) because BF16 logits tie exactly
/// and every other pick site — the GPU argmax kernel, the CPU verify argmax
/// and all fast-path picks — resolves to the lowest index. The mismatch made
/// spec decode emit divergent tokens at exact ties (lossy spec-off != gamma).
///
/// NaN is the reason for the guarded structure. `partial_cmp` with a NaN
/// returns `None`, mapped to `Equal` — and under `max_by`'s last-wins rule an
/// "equal" NaN DISPLACES the current maximum, so a NaN anywhere after the true
/// max changes the historical result. That quirk cannot be reproduced by a
/// max-then-find pass, so: pass 1 computes the max over 8 independent lanes
/// (vectorisable, no index dependency) while also detecting NaN; if ANY NaN is
/// present the original `max_by` expression runs verbatim (bit-identical by
/// construction); otherwise the answer is the LAST index equal to the max,
/// which is exactly what `max_by` returns on NaN-free input (including
/// -0.0/+0.0 ties, where `partial_cmp` says Equal and `==` agrees).
pub fn argmax_last_wins_f32(v: &[f32]) -> u32 {
    const LANES: usize = 8;
    let mut acc = [f32::NEG_INFINITY; LANES];
    let mut any_nan = false;
    let mut chunks = v.chunks_exact(LANES);
    for c in &mut chunks {
        for (a, &x) in acc.iter_mut().zip(c) {
            any_nan |= x.is_nan();
            if x > *a {
                *a = x;
            }
        }
    }
    let mut best = f32::NEG_INFINITY;
    for &a in acc.iter() {
        if a > best {
            best = a;
        }
    }
    for &x in chunks.remainder() {
        any_nan |= x.is_nan();
        if x > best {
            best = x;
        }
    }
    if any_nan {
        // Bit-identical fallback: the exact historical expression.
        return v
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }
    v.iter()
        .rposition(|&x| x == best)
        .unwrap_or(0)
        .try_into()
        .unwrap_or(0)
}

#[cfg(test)]
mod greedy_tests {
    use super::argmax_last_wins_f32;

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

    fn params_temp0() -> super::SamplingParams {
        super::SamplingParams {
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
            super::sample_with_params_history(&f32_bytes(&v), &params_temp0(), &[]),
            1
        );
        // Tie straddling the 8-lane boundary.
        let v2 = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 9.0];
        assert_eq!(
            super::sample_with_params_history(&f32_bytes(&v2), &params_temp0(), &[]),
            7
        );
        // argmax_first_wins_f32 directly.
        assert_eq!(super::argmax_first_wins_f32(&v), 1);
    }

    #[test]
    fn greedy_pick_nan_is_deterministic() {
        // first-wins: NaN never wins — a NaN AFTER the max must not displace
        // it; all-NaN deterministically falls back to index 0.
        let v = [1.0f32, 5.0, 5.0, f32::NAN];
        assert_eq!(
            super::sample_with_params_history(&f32_bytes(&v), &params_temp0(), &[]),
            1
        );
        let v_nan = [f32::NAN, 2.0, 1.0];
        assert_eq!(
            super::sample_with_params_history(&f32_bytes(&v_nan), &params_temp0(), &[]),
            1
        );
        let v_all_nan = [f32::NAN; 4];
        assert_eq!(
            super::sample_with_params_history(&f32_bytes(&v_all_nan), &params_temp0(), &[]),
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
}

#[cfg(test)]
mod fast_top_k_tests {
    use super::*;

    fn old_select(raw: &[f32], k: usize, t: f32) -> Vec<(u32, f32)> {
        let mut logits: Vec<(u32, f32)> = raw
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, v)| (i as u32, v / t))
            .collect();
        let cmp = |a: &(u32, f32), b: &(u32, f32)| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        };
        logits.select_nth_unstable_by(k, cmp);
        logits.truncate(k);
        logits.sort_unstable_by(cmp);
        logits
    }

    #[test]
    fn single_pass_matches_select_and_sort() {
        let mut s: u64 = 0x2545F4914F6CDD1D;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for trial in 0..300 {
            let n = 500 + (next() % 5000) as usize;
            // Coarse values force many exact ties (BF16-like); some -inf/NaN.
            let raw: Vec<f32> = (0..n)
                .map(|_| match next() % 50 {
                    0 => f32::NEG_INFINITY,
                    1 => f32::NAN,
                    _ => ((next() % 64) as f32 - 32.0) * 0.25,
                })
                .collect();
            let k = 1 + (next() % 64) as usize;
            let t = [0.3f32, 0.7, 1.0, 1.3][trial % 4];
            let fast = top_k_scaled(&raw, k, t).expect("more than k finite");
            let old = old_select(&raw, k, t);
            assert_eq!(fast.len(), old.len());
            for (a, b) in fast.iter().zip(&old) {
                assert_eq!(a.0, b.0, "trial {trial}");
                assert_eq!(a.1.to_bits(), b.1.to_bits(), "trial {trial}");
            }
        }
    }

    #[test]
    fn declines_when_at_most_k_finite() {
        let raw = [1.0f32, f32::NEG_INFINITY, 2.0, f32::NAN];
        assert!(top_k_scaled(&raw, 2, 0.7).is_none());
        assert!(top_k_scaled(&raw, 1, 0.7).is_some());
    }

    #[test]
    fn whole_pick_unchanged_with_seed() {
        // Same seed, same params: the fast path and the old path pick the same id.
        let mut s: u64 = 99;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let raw: Vec<f32> = (0..20000).map(|_| ((next() % 400) as f32) * 0.05 - 10.0).collect();
        let mut params = SamplingParams::greedy(16);
        params.temperature = 0.7;
        params.top_k = 20;
        params.top_p = 0.8;
        for seed in 0..200u64 {
            let fast = draw(top_k_scaled(&raw, 20, 0.7).unwrap(), &params, Some(seed), None);
            let all: Vec<(u32, f32)> = raw.iter().enumerate().map(|(i, v)| (i as u32, v / 0.7)).collect();
            let old = draw(all, &params, Some(seed), None);
            assert_eq!(fast, old, "seed {seed}");
        }
    }
}
