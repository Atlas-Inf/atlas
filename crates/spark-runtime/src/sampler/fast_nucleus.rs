// SPDX-License-Identifier: AGPL-3.0-only

//! Zero-allocation, sorting-free (or tiny-candidate-sort) CPU sampling fast path
//! for `top_k == 0` whole-row sampling (`temperature > 0`, `absent.is_none()`).
//!
//! Avoids the three >128 KB per-row `Vec` allocations (`raw_logits`, `logits`,
//! `probs` — 2.6 MB/row, causing 60k–75k/s `mmap`/`munmap` minor page faults
//! when `MALLOC_MMAP_THRESHOLD_=131072`), avoids the full O(V log V) vocab sort
//! for `top_p < 1.0` / `min_p > 0.0` by filtering candidates in one pass and
//! sorting only the tiny surviving set (falling back to full sort only when a
//! flat distribution's tail stays below `top_p`), and computes exact Shannon
//! entropy via `H = ln(Z) - (1/Z) * Σ w_i * ((v_i - max) / T)` with zero
//! per-token `ln()` calls.

use std::cell::RefCell;

use super::sample_impl::softmax_weight;
use super::{SamplingParams, argmax_first_wins_f32, record_entropy};

/// Candidate weight floor for the exact `top_p` pre-filter when `min_p == 0`.
/// Any token with unnormalized weight `exp((v - max) / T) >= 1e-5` enters the
/// candidate buffer; if the candidate mass already reaches `top_p * Z`, every
/// excluded token has strictly smaller weight and cannot enter the nucleus.
const TOP_P_CAND_CUT: f32 = 1e-5;

thread_local! {
    /// Reused candidate buffer `(token_id, logit, unnormalized_weight)`.
    static CAND_SCRATCH: RefCell<Vec<(u32, f32, f32)>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn draw_random(seed: Option<u64>) -> f32 {
    if let Some(s) = seed {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(s);
        rng.r#gen::<f32>()
    } else {
        rand::random::<f32>()
    }
}

/// Apply `top_n_sigma` in place on `raw_logits` without allocating.
pub(super) fn apply_top_n_sigma_in_place(raw_logits: &mut [f32], top_n_sigma: f32) {
    if top_n_sigma <= 0.0 {
        return;
    }
    let mut count = 0usize;
    let mut sum = 0.0f64;
    for &v in raw_logits.iter() {
        if v.is_finite() {
            count += 1;
            sum += f64::from(v);
        }
    }
    if count <= 1 {
        return;
    }
    let mean = sum / count as f64;
    let mut var_sum = 0.0f64;
    for &v in raw_logits.iter() {
        if v.is_finite() {
            let d = f64::from(v) - mean;
            var_sum += d * d;
        }
    }
    let sigma = (var_sum / count as f64).sqrt();
    if sigma > 0.0 {
        let threshold = mean - f64::from(top_n_sigma) * sigma;
        for logit in raw_logits.iter_mut() {
            if f64::from(*logit) < threshold {
                *logit = f32::NEG_INFINITY;
            }
        }
    }
}

/// Exact fast path for `top_k == 0` whole-row sampling (`temperature > 0`).
/// Mutates `raw_logits` in place (only for the `top_p >= 1.0 && min_p <= 0.0`
/// arm where logits are replaced by unnormalized weights).
///
/// Returns `Some(token)` when served, or `None` ONLY in the rare flat-tail
/// `top_p < 1.0` case where `cand_sum < top_p * total_sum` so the caller can
/// fall back to the full sorted path.
pub(super) fn sample_unconstrained_or_nucleus(
    raw_logits: &mut [f32],
    params: &SamplingParams,
    seed: Option<u64>,
) -> Option<u32> {
    let temperature = params.temperature;
    let top_p = params.top_p;
    let min_p = params.min_p;

    // Pass 1: find finite max_val (and detect empty/all-non-finite row).
    let mut max_val = f32::NEG_INFINITY;
    let mut any_finite = false;
    for &v in raw_logits.iter() {
        if v.is_finite() {
            any_finite = true;
            if v > max_val {
                max_val = v;
            }
        }
    }
    if !any_finite {
        return Some(argmax_first_wins_f32(raw_logits));
    }

    let inv_t = 1.0f32 / temperature;
    let use_fast_scale = inv_t.is_finite();

    // Arm A: pure temperature sampling (`top_p >= 1.0 && min_p <= 0.0`).
    // Overwrites `raw_logits` in place with unnormalized weights `w` — zero
    // extra memory, zero sorting, exact entropy without `ln()`, identical order
    // to the legacy multinomial loop.
    if min_p <= 0.0 && top_p >= 1.0 {
        let mut total_sum = 0.0f32;
        let mut sum_w_scaled = 0.0f64;
        let mut last_finite = 0u32;
        for (i, slot) in raw_logits.iter_mut().enumerate() {
            let v = *slot;
            if v.is_finite() {
                let w = softmax_weight(v, max_val, temperature);
                *slot = w;
                total_sum += w;
                if w > 1e-10 {
                    let scaled = if use_fast_scale {
                        (v - max_val) * inv_t
                    } else {
                        ((f64::from(v) - f64::from(max_val)) / f64::from(temperature)) as f32
                    };
                    sum_w_scaled += f64::from(w) * f64::from(scaled);
                }
                last_finite = i as u32;
            } else {
                *slot = 0.0;
            }
        }
        if total_sum > 0.0 {
            let h = (f64::from(total_sum).ln() - sum_w_scaled / f64::from(total_sum)).max(0.0);
            record_entropy(h as f32);
        }
        let threshold = draw_random(seed) * total_sum;
        let mut cumsum = 0.0f32;
        for (i, &w) in raw_logits.iter().enumerate() {
            cumsum += w;
            if w > 0.0 && cumsum >= threshold {
                return Some(i as u32);
            }
        }
        return Some(last_finite);
    }

    // Arm B: `min_p > 0.0` and/or `top_p < 1.0` with `top_k == 0`.
    // One pass over `raw_logits` computes total_sum + exact entropy and collects
    // ONLY tokens with `w >= cut` into thread-local `CAND_SCRATCH`.
    let cut = if min_p > 0.0 { min_p } else { TOP_P_CAND_CUT };
    let mut cand = CAND_SCRATCH.with(|c| std::mem::take(&mut *c.borrow_mut()));
    cand.clear();

    let mut total_sum = 0.0f32;
    let mut sum_w_scaled = 0.0f64;
    let mut cand_sum = 0.0f32;
    for (i, &v) in raw_logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let w = softmax_weight(v, max_val, temperature);
        total_sum += w;
        if w > 1e-10 {
            let scaled = if use_fast_scale {
                (v - max_val) * inv_t
            } else {
                ((f64::from(v) - f64::from(max_val)) / f64::from(temperature)) as f32
            };
            sum_w_scaled += f64::from(w) * f64::from(scaled);
        }
        if w >= cut {
            cand.push((i as u32, v, w));
            cand_sum += w;
        }
    }

    // Check exactness: if `min_p > 0`, every survivor was collected; otherwise
    // `cand` holds the exact nucleus iff `cand_sum >= top_p * total_sum` (since
    // every excluded token has `w < cut <= min_{c in cand} c.w`).
    let exact_ok = !cand.is_empty() && (min_p > 0.0 || cand_sum >= top_p * total_sum);
    if !exact_ok {
        CAND_SCRATCH.with(|c| *c.borrow_mut() = cand);
        return None;
    }

    if total_sum > 0.0 {
        let h = (f64::from(total_sum).ln() - sum_w_scaled / f64::from(total_sum)).max(0.0);
        record_entropy(h as f32);
    }

    // Sort only the tiny surviving candidate set: value descending, id ascending.
    cand.sort_unstable_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });

    if min_p > 0.0 {
        let thresh = min_p * cand[0].2;
        cand.retain(|c| c.2 >= thresh);
    }
    if top_p < 1.0 && !cand.is_empty() {
        // When `min_p > 0` filtered tokens before `top_p`, normalize by the
        // surviving `min_p` sum (matching `sample_impl::draw` step 5); otherwise
        // normalize by the full-vocab `total_sum` (identical to step 5 when
        // `min_p == 0`).
        let norm_sum: f32 = if min_p > 0.0 {
            cand.iter().map(|c| c.2).sum()
        } else {
            total_sum
        };
        let mut cumsum = 0.0f32;
        let mut cutoff = cand.len();
        for (idx, c) in cand.iter().enumerate() {
            cumsum += c.2 / norm_sum;
            if cumsum >= top_p {
                cutoff = idx + 1;
                break;
            }
        }
        cand.truncate(cutoff);
    }

    let final_sum: f32 = cand.iter().map(|c| c.2).sum();
    let threshold = draw_random(seed) * final_sum;
    let mut cumsum = 0.0f32;
    let mut picked = cand.last().map_or(0, |c| c.0);
    for &(id, _, w) in &cand {
        cumsum += w;
        if w > 0.0 && cumsum >= threshold {
            picked = id;
            break;
        }
    }
    CAND_SCRATCH.with(|c| *c.borrow_mut() = cand);
    Some(picked)
}

#[cfg(test)]
#[path = "fast_nucleus_tests.rs"]
mod tests;
