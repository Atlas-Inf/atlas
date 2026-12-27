// SPDX-License-Identifier: AGPL-3.0-only
//
// Core sampling pipeline (`sample_with_params_history` + seeded
// implementation). Split out of `sampler.rs` to keep the parent file
// under the 500-line cap. The parent re-exports these via `pub use`.

use std::cell::RefCell;

use super::absent::Absent;
use super::fast_nucleus::{apply_top_n_sigma_in_place, sample_unconstrained_or_nucleus};
use super::{SamplingParams, apply_penalties_and_bias, argmax_first_wins_f32, record_entropy};

thread_local! {
    /// Reused host f32 buffer for byte-slice callers (`sample_with_params_seeded`),
    /// preventing repeated >128 KB `mmap`/`munmap` churn per token.
    static RAW_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    /// Reused `(id, logit)` buffer for the rare full-sort fallback path.
    static LOGITS_SCRATCH: RefCell<Vec<(u32, f32)>> = const { RefCell::new(Vec::new()) };
}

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
    let n = data.len() / 4;
    let mut raw = RAW_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
    raw.clear();
    raw.reserve(n);
    raw.extend(
        data.chunks_exact(4)
            .take(n)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
    );
    let picked = sample_with_params_in_place(&mut raw, params, token_history, seed);
    RAW_SCRATCH.with(|s| *s.borrow_mut() = raw);
    picked
}

/// Core sampling pipeline operating directly on caller-owned mutable `f32`
/// logits (zero copy, zero heap allocation in the common paths).
pub fn sample_with_params_in_place(
    raw_logits: &mut [f32],
    params: &SamplingParams,
    token_history: &[u32],
    seed: Option<u64>,
) -> u32 {
    sample_core_in_place(raw_logits, params, token_history, seed).unwrap_or(0)
}

fn sample_core_in_place(
    raw_logits: &mut [f32],
    params: &SamplingParams,
    token_history: &[u32],
    seed: Option<u64>,
) -> Option<u32> {
    let n = raw_logits.len();
    let top_n_sigma = params.top_n_sigma;

    // ── 0. Penalties (repetition / presence / frequency / LZ / DRY) +
    //       logit bias, applied in place via the shared SSOT helper.
    apply_penalties_and_bias(raw_logits, params, token_history);

    // ── Greedy bypass (post-penalty argmax) ──
    if params.temperature <= 0.0 {
        return Some(argmax_first_wins_f32(raw_logits));
    }
    // ── Fast top-k (exact, unscaled) ──
    if top_n_sigma <= 0.0 && super::fast_top_k::fast_top_k_enabled() {
        let k = params.top_k as usize;
        if k > 0
            && k <= super::fast_top_k::FAST_TOP_K_MAX
            && k < n
            && let Some(logits) = super::fast_top_k::top_k_unscaled(raw_logits, k)
        {
            return draw(logits, params, seed, None);
        }
    }
    // ── 1. Top-n-sigma: filter noise in logit space (temperature-invariant) ──
    apply_top_n_sigma_in_place(raw_logits, top_n_sigma);

    // ── Fast zero-alloc path for top_k == 0 (pure temp, min_p, or top_p) ──
    if (params.top_k == 0 || params.top_k as usize >= n)
        && let Some(picked) = sample_unconstrained_or_nucleus(raw_logits, params, seed)
    {
        return Some(picked);
    }

    let mut logits = LOGITS_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()));
    logits.clear();
    logits.extend(
        raw_logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, &v)| (i as u32, v)),
    );

    if logits.is_empty() {
        LOGITS_SCRATCH.with(|s| *s.borrow_mut() = logits);
        return Some(argmax_first_wins_f32(raw_logits));
    }
    let res = draw_with_scratch(&mut logits, params, seed, None);
    LOGITS_SCRATCH.with(|s| *s.borrow_mut() = logits);
    res
}

#[inline]
pub(super) fn softmax_weight(logit: f32, max: f32, temperature: f32) -> f32 {
    let delta = logit - max;
    let scaled = if delta.is_finite() {
        delta / temperature
    } else {
        ((f64::from(logit) - f64::from(max)) / f64::from(temperature)) as f32
    };
    scaled.exp()
}

/// Rank and draw from finite, unscaled `logits`. With
/// `absent` (and top-n-sigma's guaranteed keep, when its filter ran on the
/// full row), `None` when the present tokens do not decide the pick.
pub(super) fn draw(
    mut logits: Vec<(u32, f32)>,
    params: &SamplingParams,
    seed: Option<u64>,
    absent: Option<(Absent, Option<usize>)>,
) -> Option<u32> {
    draw_with_scratch(&mut logits, params, seed, absent)
}

fn draw_with_scratch(
    logits: &mut Vec<(u32, f32)>,
    params: &SamplingParams,
    seed: Option<u64>,
    absent: Option<(Absent, Option<usize>)>,
) -> Option<u32> {
    let (top_k, top_p, min_p) = (params.top_k as usize, params.top_p, params.min_p);
    let sigma_kept = absent.and_then(|(_, kept)| kept);
    let absent = absent.map(|(a, _)| a);
    let temperature = params.temperature;
    let beats_absent = |logit: f32, id: u32| absent.is_none_or(|a| a.beaten_by(logit, id));

    // ── 2. Rank-dependent filtering (top-k / min-p / top-p) ──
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

    // ── 3. Temperature-scaled softmax ──
    // Center first so the largest logit always has weight 1, even when
    // dividing the original logits by a tiny temperature would overflow.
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
        .map(|&(idx, logit)| (idx, softmax_weight(logit, max_val, temperature)))
        .collect();

    // ── 3b. Entropy: H = -Σ p·ln(p) over the post-softmax distribution ──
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

    // ── 4. Min-p: keep tokens with prob >= min_p * max_prob ──
    if min_p > 0.0 {
        let max_prob = probs[0].1; // Already sorted descending
        let threshold = min_p * max_prob;
        if open {
            // Every absent token must fall below the floor.
            if absent.is_some_and(|a| softmax_weight(a.bound, max_val, temperature) >= threshold) {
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

    // ── 5. Top-p (nucleus) ──
    if top_p < 1.0 {
        let tail = match absent {
            Some(a) if open => {
                // The split summary uses an absolute log mass and is built
                // with an f32 reciprocal temperature. Require a whole row
                // when the summary or its scale cannot be trusted.
                let scaled_max = max_val / temperature;
                if temperature < f32::MIN_POSITIVE
                    || !scaled_max.is_finite()
                    || (a.log_mass != f32::NEG_INFINITY && !a.log_mass.is_finite())
                {
                    return None;
                }
                (a.log_mass - scaled_max).exp()
            }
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
        if prob > 0.0 && cumsum >= threshold {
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
