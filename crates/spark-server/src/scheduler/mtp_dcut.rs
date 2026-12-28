// SPDX-License-Identifier: AGPL-3.0-only

//! D-Cut: adaptive verification-depth pruning (arXiv 2607.14647).
//!
//! # What it does
//!
//! The drafter emits `k_drafts` tokens per sequence and each one costs a VERIFY
//! ROW. Rows are the verify step's price: the batched forward reads every weight
//! once for `R = Σ rows_i` rows, and R is capped at 128 by the row buffers
//! (`VERIFY_ROW_BUDGET`; 64 before the wave-11 depth-at-width widening, 32
//! before the 32:1 ladder rung). D-Cut spends that budget where it will be
//! accepted instead of spreading it evenly — but only in the <= 8-sequence
//! regime it was measured to win ([`dcut_width_cap`]).
//!
//! The drafter reports a per-position top-1 log-probability `ln c_{i,t}`
//! (`argmax_bf16_batch_lp`). A draft at depth `j` is only reachable if every
//! draft before it was accepted, so its SURVIVAL score is the prefix product
//! `s_{i,j} = Π_{t<=j} c_{i,t}` — in log space the prefix SUM. All prunable
//! positions across the WHOLE batch are ranked by that score and the top
//! `ratio` fraction is retained.
//!
//! ★ Because log-probabilities are <= 0, `s_{i,j}` is non-increasing in `j`, so
//! the retained set is automatically a per-sequence contiguous PREFIX — no tree,
//! no gaps, just a per-sequence draft count. That is the whole reason this needs
//! ragged row counts and nothing else.
//!
//! # v1 scope (deliberate)
//!
//! * Every sequence keeps AT LEAST ONE of its drafts. That holds `rows_i` in
//!   2..=4 (2..=8 on qwen4_exp's exact lane under `ATLAS_MTP_DYNAMIC_DEPTH`)
//!   for a sequence that drafted — the envelope `can_batch_verify`, the
//!   `gdn_decode_wy{2,3,4}` handles and the SSM intermediates pools were built
//!   and audited for. D-Cut never prunes a sequence to zero drafts; a
//!   sequence that arrives WITHOUT drafts (a decode row riding the verify,
//!   `mtp_step/one_forward.rs`) is planned at one row and is not prunable.
//! * A sequence may hold fewer drafts than the ladder depth (the drafter's
//!   confidence stop). Its drafts cap its depth: positions it did not draft
//!   are not rankable, and no assignment may deepen it past them.
//! * The budget is a FIXED ratio from the discrete bucket set, not a profiled
//!   cost table. `ATLAS_MTP_DCUT_RATIO` picks it; values snap to the nearest
//!   bucket so the search space stays the paper's four points.
//! * Pruning changes only the VERIFY width. The propose already ran at full
//!   width when this is called, so v1 banks the row saving, not a drafter
//!   saving.

use super::types::ActiveSeq;

/// Discrete retention buckets (`ATLAS_MTP_DCUT_RATIO` snaps to the nearest entry).
const BUCKETS: [f32; 8] = [0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 1.0];

/// Verify row-buffer capacity — the exact bound `can_batch_verify` enforces
/// as `Σ rows_i <= 128` (logits rows / meta gaps / bt staging, `sizes.rs`;
/// model twin: `VERIFY_ROW_CAP`, verify_e2.rs — keep in lock-step). 128
/// since the DFlash2 C=16 sweep (job 376): γ=8 → 8 rows/seq, n=16 ⇒ 128
/// rows hit the new budget dead on — at 96 it split 12+4 = two verify
/// passes per step (C16 measured 66.2 < C8's 69.2); at 128 one pass. 96 since wave 11 (depth at
/// width: 32:2 = n=32 × k=3 rows hits 96 dead on, 24:2 = 72); previously 64
/// (the 32:1 rung, n=32 × k=2), 32 before that. Raising the budget is
/// behavior-neutral for every shape that already fit: row totals ≤ 96
/// chunk and prune identically — only shapes with 97..=128 rows (32:2's
/// 96 still one chunk) or DFlash γ=8 at n≥12 change.
pub(super) const VERIFY_ROW_BUDGET: usize = 128;

/// Widest verify batch (SEQUENCES, not rows) D-Cut may prune —
/// the D-Cut-at-depth policy. Value-parsed from `ATLAS_MTP_DCUT_MAX_SEQS`
/// once per process (0 disables pruning entirely; `ATLAS_NO_MTP_DCUT` also
/// does).
///
/// Default 8, anchored to two measurements on the same binary class:
/// * D-Cut's win is a C=8 result — ratio 0.75 pooled 108.57 vs 105.56 off
///   (+2.6%, binary `296b9674`), measured at n<=8 where `ladder_nd = 3`.
/// * At depth-at-width (the 16:2 rung, n=16 × nd=2) pruning is NEGATIVE:
///   fixer r2 leg D read 176.6-179.4 at C=16 vs 194.4-196.0 for the same
///   ladder with pruning off (-9%) — ragged nd=2 pruning fragments the
///   contiguous GDN depth runs and sheds winning drafts. The wave-11 grid
///   confirmed the winner (195.0) with pruning off at n=16.
/// So pruning engages only at batch width <= 8 — exactly the regime it was
/// measured to win — and the 16:2 default rung always verifies the uniform
/// single-chunk `[3; n]` shape that measured +5.7%.
pub(super) fn dcut_width_cap() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("ATLAS_MTP_DCUT_MAX_SEQS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8)
    })
}

/// Narrowest verify batch (SEQUENCES) D-Cut may prune (`ATLAS_MTP_DCUT_MIN_SEQS`,
/// default `1` = preserve existing `<= 2 && total_rows <= 16` guard). Setting `5`
/// on DeepSeek-V4.1 keeps C=2..4 in uniform lockstep (`4:3` = `M=16`, eliminating
/// D-Cut straggler starvation) while applying D-Cut pruning at C=5..8.
pub(super) fn dcut_min_seqs() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("ATLAS_MTP_DCUT_MIN_SEQS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    })
}

/// Default ON, kill switch `ATLAS_NO_MTP_DCUT` — PRESENCE check (house
/// convention: `=0` is NOT off).
///
/// Measured at C=8 on binary `296b9674` (one fresh serve per leg, warmup
/// discarded, 5 scored reps): D-Cut off 105.56, ratio 1.0 (wiring live, zero
/// rows pruned) 105.80 — statistically identical, so the plumbing is inert
/// when it prunes nothing — and ratio 0.75 pools to 108.57 over two serves,
/// **+2.6%**. Pruning is additionally a no-op at `ladder_nd < 2` and above
/// [`dcut_width_cap`] sequences (the D-Cut-at-depth policy — see that fn:
/// pruning at the 16:2 rung's n=16 measured -9%).
pub(super) fn dcut_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ATLAS_NO_MTP_DCUT").is_none())
}

/// Retention ratio, VALUE-parsed once and snapped to the nearest
/// [`BUCKETS`] entry.
///
/// Default 0.75 — the ONLY bucket that wins. The whole bucket set was swept at
/// C=8 on binary `296b9674`, one fresh serve each: 1.0 (control) 105.80 ·
/// **0.75 108.57** · 0.5 107.43 · 0.25 101.56. Telemetry shows exactly why —
/// tok_step degrades monotonically as rows are pruned (2.52 / 2.54 / 2.43 /
/// 2.16) while kept_frac falls (1.000 / 0.876 / 0.750 / 0.626), and 0.75 is
/// the one point where the row saving outruns the token loss.
/// 1.0 remains the natural A/B control (wiring live, zero rows pruned).
pub(super) fn dcut_ratio() -> f32 {
    static R: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        let raw = std::env::var("ATLAS_MTP_DCUT_RATIO")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.75)
            .clamp(0.0, 1.0);
        *BUCKETS
            .iter()
            .min_by(|a, b| {
                (*a - raw)
                    .abs()
                    .partial_cmp(&(*b - raw).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .expect("BUCKETS is non-empty")
    })
}

/// Adaptive global marginal-throughput + dead-row pruning config
/// (`ATLAS_MTP_DCUT_ADAPTIVE=1`), replacing blind fixed-ratio pruning with
/// exact expected-tokens / physics step-cost maximization over the sorted batch
/// survival probabilities, snapped to compact drop-row buckets so multi-seq
/// CUDA graph caches never thrash (`< 64` graphs, `< 0.5 ms` launch overhead).
#[derive(Clone, Copy, Debug)]
pub(super) struct AdaptiveConfig {
    /// Minimum cumulative survival probability to keep a draft (`ATLAS_MTP_DCUT_TAU`, default `0.20`).
    pub tau: f32,
    /// Fixed per-step base latency in ms (first field of `ATLAS_MTP_DCUT_COST`).
    pub base_ms: f32,
    /// Per-unique-expert MoE bandwidth cost in ms (second field of `ATLAS_MTP_DCUT_COST`).
    pub moe_ms: f32,
    /// Extra transition cost in ms when crossing `M = 16 -> 17` into wide MoE.
    pub wide_cliff: f32,
    /// Row-total bucketing modulus for `M > 16` (`ATLAS_MTP_DCUT_BUCKET`, default `4`).
    pub bucket: usize,
    /// Optional hard row cap (`ATLAS_MTP_DCUT_MAX_ROWS`, default `0` = uncapped).
    pub max_rows: usize,
}

fn adaptive_config() -> Option<AdaptiveConfig> {
    static CFG: std::sync::OnceLock<Option<AdaptiveConfig>> = std::sync::OnceLock::new();
    *CFG.get_or_init(|| {
        if std::env::var("ATLAS_MTP_DCUT_ADAPTIVE").as_deref() != Ok("1") {
            return None;
        }
        let tau = std::env::var("ATLAS_MTP_DCUT_TAU")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&v| (0.0..=0.95).contains(&v))
            .unwrap_or(0.20);
        let (base_ms, moe_ms, wide_cliff) = std::env::var("ATLAS_MTP_DCUT_COST")
            .ok()
            .and_then(|raw| {
                let mut it = raw.split(',').map(|s| s.trim().parse::<f32>().ok());
                let b = it.next()??;
                let r = it.next()??;
                let c = it.next().flatten().unwrap_or(3.5);
                (b > 0.0 && r > 0.0 && c >= 0.0).then_some((b, r, c))
            })
            .unwrap_or((18.0, 0.34, 3.5));
        let bucket = std::env::var("ATLAS_MTP_DCUT_BUCKET")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, 8);
        let max_rows = std::env::var("ATLAS_MTP_DCUT_MAX_ROWS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        Some(AdaptiveConfig {
            tau,
            base_ms,
            moe_ms,
            wide_cliff,
            bucket,
            max_rows,
        })
    })
}

/// Global marginal-throughput + dead-row pruning over a batch's draft survival
/// probabilities (`confs[i][j]` is per-draft log-prob <= 0.0, or > 0.0 for
/// verified copy-drafts). Drops dead rows (`surv < cfg.tau`), maximizes
/// `E[tokens](M) / T_physics(M)`, and snaps `M` strictly to compact buckets
/// (`M <= 16`: even; `M > 16`: multiples of `cfg.bucket`) so `dsv41_multi_pieces`
/// CUDA graph caches never thrash on ragged totals.
pub(super) fn select_adaptive(
    confs: &[&[f32]],
    caps: &[usize],
    row_budget: usize,
    cfg: AdaptiveConfig,
) -> Vec<usize> {
    debug_assert_eq!(confs.len(), caps.len());
    const COPY_STEP_LP: f32 = -0.020202707; // ln(0.98)
    let mut retained: Vec<usize> = caps.iter().map(|&c| c.min(1)).collect();
    let committed: usize = retained.iter().map(|r| r + 1).sum();
    let eff_budget = if cfg.max_rows > 0 {
        row_budget.min(cfg.max_rows)
    } else {
        row_budget
    };
    let by_budget = eff_budget.saturating_sub(committed);
    if by_budget == 0 {
        return retained;
    }

    // Expected tokens from base rows + mandatory depth-1 drafts.
    let mut exp_base = 0.0f32;
    let mut ranked: Vec<(f32, f32, usize, usize)> = Vec::new();
    for (i, c) in confs.iter().enumerate() {
        exp_base += 1.0;
        let cap = caps[i];
        if cap == 0 {
            continue;
        }
        if c.len() != cap {
            // Unmeasured sequence: keep full depth at high priority.
            exp_base += 0.70;
            for j in 1..cap {
                let score = COPY_STEP_LP * (j as f32 + 1.0);
                ranked.push((score, 0.70, i, j));
            }
            continue;
        }
        let raw0 = c[0];
        let mut acc_lp = if raw0 > 0.0 { COPY_STEP_LP } else { raw0 };
        exp_base += acc_lp.exp();

        for (j, &raw_j) in c.iter().enumerate().take(cap).skip(1) {
            if raw_j > 0.0 {
                acc_lp += COPY_STEP_LP;
                ranked.push((acc_lp, acc_lp.exp(), i, j));
            } else {
                acc_lp += raw_j;
                let surv = acc_lp.exp();
                if surv < cfg.tau {
                    break;
                }
                ranked.push((acc_lp, surv, i, j));
            }
        }
    }
    if ranked.is_empty() {
        return retained;
    }

    // Descending by prefix-monotone log survival, deterministic tie-break.
    ranked.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
    });

    let step_cost = |m: usize| -> f32 {
        let mf = m as f32;
        let uniq_exp = 384.0 * (1.0 - (1.0f32 - 6.0 / 384.0).powf(0.80 * mf));
        let tile_cliff = if m > 16 {
            cfg.wide_cliff
        } else if m > 8 {
            cfg.wide_cliff * 0.5
        } else {
            0.0
        };
        cfg.base_ms + 0.22 * mf + tile_cliff + cfg.moe_ms * uniq_exp
    };
    let is_bucket_aligned = |m: usize| -> bool {
        if cfg.bucket <= 1 {
            true
        } else if m <= 16 {
            m.is_multiple_of(2)
        } else {
            m.is_multiple_of(cfg.bucket)
        }
    };
    let limit = ranked.len().min(by_budget);
    let mut best_k = 0usize;
    let mut best_rate = exp_base / step_cost(committed);
    let mut exp_tok = exp_base;
    for (idx, &(_, surv, _, _)) in ranked.iter().take(limit).enumerate() {
        exp_tok += surv;
        let k = idx + 1;
        let m = committed + k;
        if !is_bucket_aligned(m) {
            continue;
        }
        let rate = exp_tok / step_cost(m);
        if rate > best_rate {
            best_rate = rate;
            best_k = k;
        }
    }

    for &(_, _, i, j) in ranked.iter().take(best_k) {
        retained[i] = retained[i].max(j + 1);
    }
    retained
}

/// Retained draft count per sequence for one verify batch.
///
/// `confs[i]` is sequence i's per-draft top-1 LOG-probability, in draft order.
/// A short or empty row means "not measured": those positions score 0.0 (=
/// certainty) and therefore survive, so a drafter that cannot report confidence
/// is never pruned on a number nobody produced.
///
/// Returns `retained[i]` in `1..=k_drafts`. `row_budget` caps `Σ (retained+1)`
/// so the result can never exceed the verify row buffer.
pub(super) fn select(
    confs: &[&[f32]],
    k_drafts: usize,
    row_budget: usize,
    ratio: f32,
) -> Vec<usize> {
    select_capped(confs, &vec![k_drafts; confs.len()], row_budget, ratio)
}

/// [`select`] over sequences holding `caps[i]` drafts each (`caps[i] <=` the
/// ladder depth): `retained[i]` is in `1..=caps[i]`, and `0` for a sequence
/// with no drafts. With every cap equal this is [`select`] exactly.
pub(super) fn select_capped(
    confs: &[&[f32]],
    caps: &[usize],
    row_budget: usize,
    ratio: f32,
) -> Vec<usize> {
    debug_assert_eq!(confs.len(), caps.len());
    // Depth 1 is mandatory (see module docs), so only depths 2..=caps[i] are
    // rankable.
    let mut retained: Vec<usize> = caps.iter().map(|&c| c.min(1)).collect();
    let prunable: usize = caps.iter().map(|&c| c.saturating_sub(1)).sum();
    if prunable == 0 {
        return retained;
    }

    // Score every prunable position by its log survival (prefix sum).
    let mut ranked: Vec<(f32, usize, usize)> = Vec::with_capacity(prunable);
    for (i, c) in confs.iter().enumerate() {
        let mut acc = 0.0f32;
        for j in 0..caps[i] {
            // Missing measurement -> 0.0 (certain), which sorts to the top.
            acc += c.get(j).copied().unwrap_or(0.0);
            if j >= 1 {
                ranked.push((acc, i, j));
            }
        }
    }
    // Descending by score; ties break on (sequence, depth) so the selection is
    // a deterministic function of the batch — a graph key derived from the
    // resulting shape must not depend on sort instability.
    ranked.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
    });

    let by_ratio = ((prunable as f32) * ratio).round() as usize;
    // Rows already committed: one base row + the mandatory draft per sequence.
    let committed: usize = retained.iter().map(|r| r + 1).sum();
    let by_budget = row_budget.saturating_sub(committed);
    let keep = by_ratio.min(by_budget).min(prunable);

    for &(_, i, j) in ranked.iter().take(keep) {
        // Scores are non-increasing in depth, so the top-`keep` set is already
        // prefix-closed; `max` records the deepest retained position.
        retained[i] = retained[i].max(j + 1);
    }
    retained
}

/// [`select_capped`] with compact CUDA-graph bucket alignment (`bucket > 1`,
/// e.g. `4` on DeepSeek-V4.1): snaps `committed + keep` down/nearest to a
/// multiple of `bucket` (never exceeding `row_budget` or `prunable`) so
/// `dsv41_multi_pieces` caches only `{16, 20, 24, 28, 32, 36, 40}` instead of
/// capturing 250+ arbitrary integer `r_total` graphs during concurrency bursts.
pub(super) fn select_capped_bucketed(
    confs: &[&[f32]],
    caps: &[usize],
    row_budget: usize,
    ratio: f32,
    bucket: usize,
) -> Vec<usize> {
    if bucket <= 1 {
        return select_capped(confs, caps, row_budget, ratio);
    }
    debug_assert_eq!(confs.len(), caps.len());
    let mut retained: Vec<usize> = caps.iter().map(|&c| c.min(1)).collect();
    let prunable: usize = caps.iter().map(|&c| c.saturating_sub(1)).sum();
    if prunable == 0 {
        return retained;
    }
    let mut ranked: Vec<(f32, usize, usize)> = Vec::with_capacity(prunable);
    for (i, c) in confs.iter().enumerate() {
        let mut acc = 0.0f32;
        for j in 0..caps[i] {
            acc += c.get(j).copied().unwrap_or(0.0);
            if j >= 1 {
                ranked.push((acc, i, j));
            }
        }
    }
    ranked.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
    });
    let committed: usize = retained.iter().map(|r| r + 1).sum();
    let max_keep = row_budget.saturating_sub(committed).min(prunable);
    let raw_keep = ((prunable as f32) * ratio).round() as usize;
    let raw_total = committed + raw_keep.min(max_keep);
    let max_total = committed + max_keep;
    // Snap `r_total` to nearest multiple of `bucket` within `[committed, max_total]`,
    // preferring `16` over `17..=18` to stay inside the `M <= 16` L3 decode fast path.
    let lo = (raw_total / bucket) * bucket;
    let hi = lo + bucket;
    let snapped_total = if raw_total <= 18 && committed <= 16 && 16 <= max_total && raw_total >= 15
    {
        16
    } else if hi <= max_total && (hi - raw_total) < (raw_total - lo) {
        hi
    } else if lo >= committed {
        lo
    } else if hi <= max_total {
        hi
    } else {
        raw_total
    };
    let keep = snapped_total.saturating_sub(committed).min(max_keep);
    for &(_, i, j) in ranked.iter().take(keep) {
        retained[i] = retained[i].max(j + 1);
    }
    retained
}

/// Device-side DeadRows survival floor (`ATLAS_DSV41_DEAD_ROWS_TAU`,
/// default `0` = disabled; set in `(0, 0.95]` to opt in). Complements D-Cut
/// (`arXiv:2607.14647`): when enabled, rows past draft 0 whose calibrated
/// cumulative survival drops below `tau` are dropped before marginal-rate
/// optimization, and padded tail rows up to the compact graph bucket palette
/// `{8, 12, 16, 20, 24, 28, 32, ...}` are masked out of routed MoE (`live_mask == 0`).
pub(super) fn dead_rows_tau(batch_len: usize) -> Option<f32> {
    static BASE: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    let base = (*BASE.get_or_init(|| {
        match std::env::var("ATLAS_DSV41_DEAD_ROWS_TAU") {
            Ok(raw) => raw
                .trim()
                .parse::<f32>()
                .ok()
                .filter(|&v| v > 0.0 && v <= 0.95),
            Err(_) => None,
        }
    }))?;
    if batch_len < 2 {
        return None;
    }
    let scale = match batch_len {
        2 => 0.75,
        3..=4 => 0.90,
        _ => 1.0,
    };
    Some((base * scale).clamp(0.05, 0.95))
}

fn dead_rows_opt_enabled() -> bool {
    static OPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OPT.get_or_init(|| std::env::var("ATLAS_DSV41_DEAD_ROWS_MODE").as_deref() != Ok("tau"))
}

fn default_sparks() -> usize {
    std::env::var("SPARKSEEK_SPARKS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(4)
}

fn dead_rows_base_ms() -> f32 {
    static MS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("ATLAS_DSV41_DEAD_ROWS_BASE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&v| v.is_finite() && (2.0..=100.0).contains(&v))
            .unwrap_or_else(|| if default_sparks() == 3 { 16.0 } else { 12.5 })
    })
}

fn dead_rows_moe_ms() -> f32 {
    static MS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("ATLAS_DSV41_DEAD_ROWS_MOE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&v| v.is_finite() && (0.1..=3.0).contains(&v))
            .unwrap_or_else(|| if default_sparks() == 3 { 0.68 } else { 0.52 })
    })
}

fn dead_rows_alpha() -> f32 {
    static A: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *A.get_or_init(|| {
        std::env::var("ATLAS_DSV41_DEAD_ROWS_ALPHA")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&v| v.is_finite() && (0.1..=1.5).contains(&v))
            .unwrap_or(0.35)
    })
}

/// Optional straggler-fair survival floor for depth-2 drafts
/// (`ATLAS_DSV41_DEAD_ROWS_FAIR_FLOOR`, default `0.0` = pure throughput optimum).
fn dead_rows_fair_floor() -> f32 {
    static FLOOR: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("ATLAS_DSV41_DEAD_ROWS_FAIR_FLOOR")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&v| v.is_finite() && (0.0..=1.0).contains(&v))
            .unwrap_or(0.0)
    })
}

/// Compact CUDA-graph bucket palette for DeepSeek-V4.1 DeadRows:
/// `{8, 12, 16}` below the wide threshold (so `C=2` stays out of the `M=9..16`
/// half-tile cliff whenever `live_total <= 8`) and `{20, 24, 28, 32, ...}`
/// (multiples of 4) above 16 so padded dead-row waste stays minimal.
#[inline]
fn snap_dead_rows_bucket(live_total: usize, max_total: usize) -> usize {
    let target = if live_total <= 8 {
        8
    } else if live_total <= 12 {
        12
    } else if live_total <= 16 {
        16
    } else {
        live_total.div_ceil(4).saturating_mul(4)
    };
    target.min(max_total).max(live_total)
}

/// Physics-calibrated GB10 DeepSeek-V4.1-Flash step latency model (ms)
/// grounded in standalone 248 GB/s LPDDR5X L3 MoE measurements:
/// - Fixed non-routed base (`base_ms`: 17.5 ms TP=3 / 13.5 ms TP=4) + dense
///   bucket cost (`0.25 * m_bucket`) + half-tile/wide cliff.
/// - Coupon-collector routed MoE bandwidth (`384` experts, `top_k = 6`,
///   skew/correlation factor `alpha = 0.46`, `moe_ms_per_exp = 0.99 ms` TP=3
///   / `0.74 ms` TP=4 across 40 layers) over `m_live` live rows.
#[inline]
fn dsv41_step_cost_ms(
    m_bucket: usize,
    m_live: usize,
    base_ms: f32,
    moe_ms_per_exp: f32,
    alpha: f32,
) -> f32 {
    let ml = m_live as f32;
    let mb = m_bucket as f32;
    let uniq_exp = 384.0 * (1.0 - (1.0f32 - 6.0 / 384.0).powf(alpha * ml));
    let scale = (moe_ms_per_exp / 0.74).clamp(0.75, 2.0);
    let tile_cliff = if m_bucket > 16 {
        2.0 * scale
    } else if m_bucket > 8 {
        0.8 * scale
    } else {
        0.0
    };
    base_ms + 0.25 * mb + tile_cliff + moe_ms_per_exp * uniq_exp
}

/// Choose per-sequence `(ks_drafts, live_drafts)` for Physics-Optimized Bucket-Up DeadRows:
/// 1. Every sequence with drafts commits `>= 1` live draft (unmeasured seqs keep all `caps[i]`).
/// 2. Rank all surviving prunable drafts (`j >= 1`, `surv >= tau`) across the batch by
///    prefix-monotone log survival (verified copy/graft drafts decay gently by `ln(0.98)` so
///    they stay prefix-closed and sort above uncertain DSpark guesses).
/// 3. In `opt` mode (default), pick the prefix `k*` maximizing expected batch tokens per ms
///    `E_batch(k) / dsv41_step_cost_ms(bucket(m_live), m_live, ...)` over the measured GB10 MoE
///    coupon-collector curve. In `tau` mode, retain every draft with `surv >= tau`.
/// 4. Snap `r_total` up to `{8, 12, 16, 20, 24, 28, 32, ...}` (clamped to `max_total`), padding
///    only with already-proposed dead rows (`live_mask` bit = 0 -> 0 routed experts loaded).
pub(super) fn select_dead_rows(
    confs: &[&[f32]],
    caps: &[usize],
    tau: f32,
) -> (Vec<usize>, Vec<usize>) {
    select_dead_rows_physics(
        confs,
        caps,
        tau,
        dead_rows_opt_enabled(),
        dead_rows_base_ms(),
        dead_rows_moe_ms(),
        dead_rows_alpha(),
        dead_rows_fair_floor(),
    )
}

#[cfg(test)]
pub(super) fn select_dead_rows_with(
    confs: &[&[f32]],
    caps: &[usize],
    tau: f32,
    use_opt: bool,
    moe_ms_per_exp: f32,
) -> (Vec<usize>, Vec<usize>) {
    let base_ms = if moe_ms_per_exp > 0.85 { 17.5 } else { 13.5 };
    select_dead_rows_physics(confs, caps, tau, use_opt, base_ms, moe_ms_per_exp, 0.46, 0.0)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn select_dead_rows_physics(
    confs: &[&[f32]],
    caps: &[usize],
    tau: f32,
    use_opt: bool,
    base_ms: f32,
    moe_ms_per_exp: f32,
    alpha: f32,
    fair_floor: f32,
) -> (Vec<usize>, Vec<usize>) {
    debug_assert_eq!(confs.len(), caps.len());
    const COPY_STEP_LP: f32 = -0.020202707; // ln(0.98)
    let n = caps.len();
    let max_total: usize = caps.iter().map(|&c| c + 1).sum();
    let mut live = vec![0usize; n];
    let mut exp_base = 0.0f32;
    let mut ranked: Vec<(f32, f32, usize, usize)> = Vec::new();
    let floor_eff = if fair_floor > 0.0 {
        fair_floor.max(tau)
    } else {
        2.0
    };

    for i in 0..n {
        let cap = caps[i];
        exp_base += 1.0; // guaranteed bonus/target token from base row
        if cap == 0 {
            continue;
        }
        let c = confs[i];
        if c.len() != cap {
            // Unmeasured sequence: keep all drafts live.
            live[i] = cap;
            exp_base += cap as f32 * 0.70;
            continue;
        }
        live[i] = 1;
        let mut acc_lp = if c[0] > 0.0 { COPY_STEP_LP } else { c[0] };
        exp_base += acc_lp.exp();
        for (j, &raw) in c.iter().enumerate().take(cap).skip(1) {
            if raw > 0.0 {
                // Verified copy/graft draft: high survival, strictly decreasing in j
                // so the global descending sort is always prefix-closed per sequence.
                acc_lp += COPY_STEP_LP;
                let surv = acc_lp.exp();
                if use_opt && j == 1 && surv >= floor_eff {
                    live[i] = 2;
                    exp_base += surv;
                } else {
                    ranked.push((acc_lp, surv, i, j));
                }
            } else {
                acc_lp += raw;
                let surv = acc_lp.exp();
                if surv < tau {
                    break;
                }
                if use_opt && j == 1 && surv >= floor_eff {
                    // Straggler-fair floor: commit depth 2 whenever surv[1] >= floor_eff
                    // so concurrent streams with moderate confidence aren't starved to k=1.
                    live[i] = 2;
                    exp_base += surv;
                } else {
                    ranked.push((acc_lp, surv, i, j));
                }
            }
        }
    }

    if !ranked.is_empty() {
        ranked.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.2.cmp(&b.2))
                .then(a.3.cmp(&b.3))
        });
        let committed_live: usize = live.iter().map(|&l| l + 1).sum();
        let keep_count = if use_opt {
            let b0 = snap_dead_rows_bucket(committed_live, max_total);
            let mut best_k = 0usize;
            let mut best_rate =
                exp_base / dsv41_step_cost_ms(b0, committed_live, base_ms, moe_ms_per_exp, alpha);
            let mut exp_tok = exp_base;
            for (idx, &(_, surv, _, _)) in ranked.iter().enumerate() {
                exp_tok += surv;
                let k = idx + 1;
                let m_live = committed_live + k;
                let m_bucket = snap_dead_rows_bucket(m_live, max_total);
                let rate =
                    exp_tok / dsv41_step_cost_ms(m_bucket, m_live, base_ms, moe_ms_per_exp, alpha);
                if rate > best_rate {
                    best_rate = rate;
                    best_k = k;
                }
            }
            best_k
        } else {
            let mut keep = ranked.len();
            let total = committed_live + keep;
            // Avoid crossing the M=16 -> M=20 wide-GEMM cliff at n <= 4 for
            // just 1-2 mediocre tail drafts (surv < 0.55).
            if n <= 4 && (total == 17 || total == 18) {
                let drop_n = total - 16;
                if keep >= drop_n
                    && ranked[keep - drop_n..keep]
                        .iter()
                        .all(|&(_, surv, _, _)| surv < 0.55)
                {
                    keep -= drop_n;
                }
            }
            keep
        };
        for &(_, _, i, j) in ranked.iter().take(keep_count) {
            live[i] = live[i].max(j + 1);
        }
    }

    let live_total: usize = live.iter().map(|&l| l + 1).sum();
    let r_target = snap_dead_rows_bucket(live_total, max_total);
    let mut ks_drafts = live.clone();
    let mut cur_total = live_total;
    while cur_total < r_target {
        let mut progressed = false;
        for i in 0..n {
            if cur_total == r_target {
                break;
            }
            if ks_drafts[i] < caps[i] {
                ks_drafts[i] += 1;
                cur_total += 1;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    (ks_drafts, live)
}

/// Periodic 25-step DeadRows telemetry when `ATLAS_MTP_TIMING=1`.
fn log_dead_rows_stats(n: usize, max_rows: usize, r_out: usize, live_rows: usize, tau: f32) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("ATLAS_MTP_TIMING").as_deref() == Ok("1")) {
        return;
    }
    static STEPS: AtomicU64 = AtomicU64::new(0);
    static SUM_MAX: AtomicU64 = AtomicU64::new(0);
    static SUM_OUT: AtomicU64 = AtomicU64::new(0);
    static SUM_LIVE: AtomicU64 = AtomicU64::new(0);
    SUM_MAX.fetch_add(max_rows as u64, Ordering::Relaxed);
    SUM_OUT.fetch_add(r_out as u64, Ordering::Relaxed);
    SUM_LIVE.fetch_add(live_rows as u64, Ordering::Relaxed);
    let c = STEPS.fetch_add(1, Ordering::Relaxed) + 1;
    if c.is_multiple_of(25) {
        let sm = SUM_MAX.swap(0, Ordering::Relaxed) as f64 / 25.0;
        let so = SUM_OUT.swap(0, Ordering::Relaxed) as f64 / 25.0;
        let sl = SUM_LIVE.swap(0, Ordering::Relaxed) as f64 / 25.0;
        tracing::info!(
            "DeadRows [25 steps, n={n}, tau={tau:.2}]: avg_max={sm:.1} avg_r_total={so:.1} avg_live={sl:.1} avg_dead={:.1}",
            (so - sl).max(0.0),
        );
    }
}

/// One planned verify batch: per-sequence ROW counts in dispatch order, optional
/// per-sequence live-draft limits for GPU DeadRows masking, and whether the
/// depths were assigned canonically (the order `mtp_step` must re-apply per
/// chunk — see [`assign`]).
pub(super) struct Planned {
    pub ks: Vec<usize>,
    pub live_drafts: Option<Vec<usize>>,
    pub canonical: bool,
}

/// Plan one verify batch: choose the retained draft-count MULTISET from the
/// drafter's confidences, assign it to the batch's ssm slots in the canonical
/// order, truncate each sequence's drafts to its assigned prefix, and return
/// the resulting per-sequence ROW count (`retained + 1`) in dispatch order.
///
/// Each sequence's depth is capped by the drafts it holds (at most
/// `ladder_nd`; fewer after the drafter's confidence stop, none for a decode
/// row). With every sequence at the ladder depth this is the pre-cap plan
/// byte for byte.
///
/// ★ The depth→slot ASSIGNMENT is canonical (`verify_key::verify_batch_order`
/// — depths descending paired with slots ascending), not confidence-ordered,
/// AT BATCH WIDTHS >= `verify_key::CANONICAL_KEY_MIN_WIDTH` (8). D-Cut's row
/// saving comes from the multiset, which stays confidence-chosen; WHO gets
/// which depth was the half that multiplied the batched-verify CUDA-graph key
/// space (266 arrangements at n=8 against a 32-entry cache → 89% of steps
/// re-capturing, 23.2 ms/step). It also RECONCILES the batch's two ordering
/// demands — contiguous equal-depth runs and ascending consecutive ssm slots
/// — which the confidence-ordered arrangement put in direct conflict.
///
/// Below that width the key space is 2 (n=2) or 10 (n=4) keys against a
/// 32-entry cache — nothing to collapse — and the forced assignment measured
/// NET NEGATIVE there (-2.4% at C=2, -3.7% at C=4), so this falls back to the
/// pre-canonical assignment byte for byte. `verify_key::canonical_assignment`
/// is the single gate (threshold + `ATLAS_CANONICAL_KEY_MIN_WIDTH` override +
/// the `ATLAS_NO_CANONICAL_VERIFY_KEY` kill switch); see `verify_key`'s module
/// docs and `CANONICAL_KEY_MIN_WIDTH` for the A/B table.
///
/// With `ATLAS_NO_MTP_DCUT` set — or the batch wider than [`dcut_width_cap`]
/// sequences (the D-Cut-at-depth policy: pruning at the 16:2 rung's n=16
/// measured -9%, so depth-at-width always verifies the uniform shape that
/// won) — every sequence verifies all the drafts it holds and the batch order
/// is untouched: with uniform drafts the caller's downstream path is then
/// byte-identical to the pre-D-Cut one.
pub(super) fn plan(
    active: &mut [ActiveSeq],
    batchable: &mut Vec<usize>,
    ladder_nd: usize,
    dead_rows_supported: bool,
) -> Planned {
    let caps: Vec<usize> = batchable
        .iter()
        .map(|&i| active[i].pending_drafts.len().min(ladder_nd))
        .collect();
    let total_rows: usize = caps.iter().map(|c| c + 1).sum();
    let slots: Vec<usize> = batchable
        .iter()
        .map(|&idx| active[idx].seq.ssm_slot_idx().unwrap_or(usize::MAX))
        .collect();
    let has_ssm_slots = !dead_rows_supported && slots.iter().any(|&s| s != usize::MAX);
    // DeepSeek-V4.1 (`dead_rows_supported`, pointer-independent `dsv41_multi_pieces`
    // CUDA graphs) Bucket-Up DeadRows: keep all live high-confidence drafts (`>= tau`),
    // snap `r_total` up to `{16, 24, 32, 40, 48}` so multi-graph shapes stay tiny,
    // and mask padded dead rows out of routed MoE on GPU (`live_mask`).
    if dead_rows_supported
        && dcut_enabled()
        && ladder_nd >= 2
        && batchable.len() >= 2
        && batchable.len() <= dcut_width_cap()
        && total_rows <= 64
        && let Some(tau) = dead_rows_tau(batchable.len())
    {
        let confs: Vec<&[f32]> = batchable.iter().map(|&i| active[i].draft_conf()).collect();
        let (ks_drafts, live) = select_dead_rows(&confs, &caps, tau);
        let mut order: Vec<usize> = (0..batchable.len()).collect();
        order.sort_by(|&a, &b| ks_drafts[b].cmp(&ks_drafts[a]).then(a.cmp(&b)));
        let reordered: Vec<usize> = order.iter().map(|&p| batchable[p]).collect();
        let ks_out: Vec<usize> = order.iter().map(|&p| ks_drafts[p] + 1).collect();
        let live_out: Vec<usize> = order.iter().map(|&p| live[p]).collect();
        for (idx, &k) in reordered.iter().zip(&ks_out) {
            let a = &mut active[*idx];
            debug_assert!(
                k >= 1 && k - 1 <= a.pending_drafts.len(),
                "dead_rows depth {k} exceeds {} drafts",
                a.pending_drafts.len()
            );
            a.pending_drafts.truncate(k - 1);
            a.pending_draft_conf.truncate(k - 1);
        }
        let r_out: usize = ks_out.iter().sum();
        let live_rows: usize = live_out.iter().map(|l| l + 1).sum();
        record(total_rows, live_rows, &ks_out);
        log_dead_rows_stats(batchable.len(), total_rows, r_out, live_rows, tau);
        *batchable = reordered;
        return Planned {
            ks: ks_out,
            live_drafts: Some(live_out),
            canonical: false,
        };
    }
    let adaptive = adaptive_config();
    if !dcut_enabled()
        || ladder_nd < 2
        || batchable.is_empty()
        || batchable.len() < dcut_min_seqs()
        || batchable.len() > dcut_width_cap()
        || (adaptive.is_none() && batchable.len() <= 2 && total_rows <= 16)
    {
        // Ordered by `mtp_step` (deepest first): with uniform caps that is
        // the slot order either arm produces.
        return Planned {
            ks: caps.iter().map(|c| c + 1).collect(),
            live_drafts: None,
            canonical: false,
        };
    }
    // Length-matched or nothing: a stale or absent confidence vector must
    // read as "not measured" (full depth), never as a score.
    let confs: Vec<&[f32]> = batchable.iter().map(|&i| active[i].draft_conf()).collect();
    let retained = if let Some(cfg) = adaptive {
        select_adaptive(&confs, &caps, VERIFY_ROW_BUDGET, cfg)
    } else if dead_rows_supported {
        static DCUT_BUCKET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let bucket = *DCUT_BUCKET.get_or_init(|| {
            std::env::var("ATLAS_MTP_DCUT_BUCKET")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(4)
                .clamp(1, 8)
        });
        select_capped_bucketed(&confs, &caps, VERIFY_ROW_BUDGET, dcut_ratio(), bucket)
    } else {
        select_capped(&confs, &caps, VERIFY_ROW_BUDGET, dcut_ratio())
    };
    // Dispatch order + depth assignment, from the ONE ordering rule shared
    // with the graph key. This is the ONE place the assignment is decided, so
    // it is the ONE place the width gate is asked — `mtp_step` re-applies the
    // ORDER with the `canonical` this returns.
    // Non-SSM models (all slots == usize::MAX, e.g. DeepSeek-V4.1 whose
    // `dsv41_multi_pieces` CUDA graphs are pointer- and order-independent)
    // must keep each sequence's confidence-chosen depth rather than re-pairing
    // high depths onto low batch indices and starving tail sequences.
    let (order, ks_out, canonical) = assign(
        &slots,
        &caps,
        &retained,
        has_ssm_slots
            && spark_model::speculative::verify_key::canonical_assignment(batchable.len()),
    );
    // Truncate to the ASSIGNED depth — a prefix of what the drafter produced
    // by construction (`assign` never deepens a sequence past its cap).
    let reordered: Vec<usize> = order.iter().map(|&p| batchable[p]).collect();
    for (idx, &k) in reordered.iter().zip(&ks_out) {
        let a = &mut active[*idx];
        debug_assert!(
            k >= 1 && k - 1 <= a.pending_drafts.len(),
            "assigned depth {k} exceeds the {} drafts proposed",
            a.pending_drafts.len()
        );
        a.pending_drafts.truncate(k - 1);
        a.pending_draft_conf.truncate(k - 1);
    }
    record(
        caps.iter().map(|c| c + 1).sum(),
        ks_out.iter().sum(),
        &ks_out,
    );
    *batchable = reordered;
    Planned {
        ks: ks_out,
        live_drafts: None,
        canonical,
    }
}

/// Order a planned batch and pair its row counts (`retained + 1`) with it:
/// `(order, ks, canonical)`. Canonical when `canonical_allowed` and the
/// canonical pairing (depths descending onto slots ascending) gives no
/// sequence more rows than its `caps` (drafts held) + 1; otherwise each
/// sequence keeps its own depth, deepest first — the pre-canonical
/// arrangement, and the only one that is always a prefix of every
/// sequence's drafts.
pub(super) fn assign(
    slots: &[usize],
    caps: &[usize],
    retained: &[usize],
    canonical_allowed: bool,
) -> (Vec<usize>, Vec<usize>, bool) {
    use spark_model::speculative::verify_key::verify_batch_order;
    let ks: Vec<usize> = retained.iter().map(|r| r + 1).collect();
    if canonical_allowed {
        let (order, depths) = verify_batch_order(slots, &ks, true);
        if order.iter().zip(&depths).all(|(&p, &k)| k <= caps[p] + 1) {
            return (order, depths, true);
        }
    }
    let (order, depths) = verify_batch_order(slots, &ks, false);
    (order, depths, false)
}

/// Split a batch into verify chunks: `[lo, hi)` index ranges over `ks`.
///
/// ONE cap: the row-buffer bound (`VERIFY_ROW_BUDGET` = 128) — the audited
/// verify envelope (meta gaps / logits rows / bt staging, sizes.rs). The
/// sequence-count cap is DERIVED from it per chunk (`budget / widest rows`:
/// rows=4 → 32 seqs, rows=3 → 42, rows=2 → 64), and capped at `max_seqs`
/// (`Model::verify_batch_max_seqs`: 32 = `VERIFY_WY_TABLE_SEQS`, 64 for
/// DeepSeek-V4.1 — the 32:2 shape fits one chunk at 96 rows either way), no
/// longer a hardcoded 8 for the deep widths. The old 8 was stale from the
/// 32-row budget era and SILENTLY SERIALIZED any depth shape above n=8 into
/// 8-wide verify chunks (double weight reads per step): a 2026-07-30 fixer-r2
/// leg with `ATLAS_MTP_K_LADDER=..,16:2,..` measured 127-135 tok/s at C=16 vs
/// a 184-185 same-session 16:1 control, and its accept telemetry read
/// `n=8 k_drafts=2` — the chunk cap, not depth economics (the exact artifact
/// class the ladder history documents for "8:3 collapses" / "16:2 → 94.1").
/// Every default-ladder shape (`4:3,8:3,16:2,32:1` — widest totals 32/48/64
/// rows) is a SINGLE chunk under both the old 64 and this 96 budget, so the
/// widening only opens the explicit 24:2/32:2 env rungs (72/96 rows). With
/// uniform `ks` this still reproduces `chunks(budget/rows)` exactly, so
/// D-Cut-off stays byte-identical per chunk. `ks` is deepest-first, so the
/// widest row count is the chunk's first element and the cap never changes
/// mid-chunk.
pub(super) fn chunk_ranges(ks: &[usize], max_seqs: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut lo = 0usize;
    while lo < ks.len() {
        // Derived, not hardcoded: rows <= 8 (the exact lane's deep windows,
        // `mtp_deep_depth`; 4 elsewhere), so the division is >= 16.
        // Also at most the sequences one batched verify takes
        // (`can_batch_verify`): past that a chunk would verify one by one.
        let seq_cap = (VERIFY_ROW_BUDGET / ks[lo].max(1)).min(max_seqs.max(1));
        let mut hi = lo;
        let mut r = 0usize;
        while hi < ks.len() && hi - lo < seq_cap && r + ks[hi] <= VERIFY_ROW_BUDGET {
            r += ks[hi];
            hi += 1;
        }
        // A single sequence wider than the whole budget cannot happen (rows <=
        // 4), but never emit an empty range.
        if hi == lo {
            hi = lo + 1;
        }
        out.push((lo, hi));
        lo = hi;
    }
    out
}

/// Per-step retained-rows telemetry, under the existing
/// `ATLAS_MTP_ACCEPT_DEBUG` gate. Counters only; one line per `PERIOD` steps.
fn record(rows_full: usize, rows_kept: usize, ks: &[usize]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    const PERIOD: u64 = 200;
    static STEPS: AtomicU64 = AtomicU64::new(0);
    static FULL: AtomicU64 = AtomicU64::new(0);
    static KEPT: AtomicU64 = AtomicU64::new(0);
    if !spark_model::speculative::mtp_accept_debug() {
        return;
    }
    FULL.fetch_add(rows_full as u64, Ordering::Relaxed);
    KEPT.fetch_add(rows_kept as u64, Ordering::Relaxed);
    if STEPS.fetch_add(1, Ordering::Relaxed) + 1 >= PERIOD {
        let steps = STEPS.swap(0, Ordering::Relaxed).max(1);
        let full = FULL.swap(0, Ordering::Relaxed).max(1);
        let kept = KEPT.swap(0, Ordering::Relaxed);
        tracing::info!(
            "MTP D-Cut ratio={:.2} steps={steps} rows_full={full} rows_kept={kept} \
             kept_frac={:.3} last_ks={ks:?}",
            dcut_ratio(),
            kept as f64 / full as f64,
        );
    }
}
#[cfg(test)]
#[path = "mtp_dcut_tests.rs"]
mod tests;
