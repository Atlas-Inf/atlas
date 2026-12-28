// SPDX-License-Identifier: AGPL-3.0-only

//! GPU-side batched verify sampling (`sample_bf16_batch`) and overlapped
//! speculative XGrammar bitmask preparation.
//!
//! For eligible `temperature > 0` verify sequences (neutral penalties, no F2
//! watchdog, no forced think-end, optional XGrammar bitmask), all verify rows
//! across the batch are sampled directly on GPU in ONE kernel launch —
//! eliminating the `[R, vocab]` BF16 D2H copy (~258 KB/row), CPU dequant, and
//! CPU sampling.
//!
//! When grammar-constrained sequences (`response_format=json_object`/`json_schema`)
//! ride a verify step, their per-row speculative bitmasks depend ONLY on the
//! known `drafts[..r]` (any earlier rejection terminates the span). Preparing
//! those masks in parallel on rayon inside `std::thread::scope` overlaps
//! `xgrammar::fill_next_token_bitmask` with the GPU verify forward so grammar
//! bitmask generation costs ~0 ms on the critical path.
//!
//! Kill switch: `ATLAS_NO_GPU_SAMPLE` (presence check) disables GPU sampling.

use std::sync::OnceLock;

use rayon::prelude::*;
use spark_model::layers::ops::GpuSampleRow;

use super::{ActiveSeq, LogitsContext, Model};
use crate::grammar::GrammarState;
use crate::scheduler::mtp_timing::Phase;

/// Per-sequence speculative row bitmasks prepared ahead of sampling.
/// `Some(row_masks)` means sequence is grammar-ready with `row_masks.len() <= k`
/// rows (stopping early if a draft is grammar-disallowed, since the verify
/// prefix must stop there). `None` means grammar is absent or ineligible for GPU.
pub(in crate::scheduler) type SeqGrammarMasks = Option<Vec<Option<Vec<i32>>>>;

/// Whether on-GPU verify sampling is enabled (`ATLAS_NO_GPU_SAMPLE` unset).
pub(in crate::scheduler) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ATLAS_NO_GPU_SAMPLE").is_none())
}

/// Prepare speculative per-row XGrammar bitmasks for ONE sequence along
/// `drafts`, then roll the matcher back to its exact starting history depth.
pub(in crate::scheduler) fn prepare_seq_grammar_masks(
    gs_opt: &mut Option<GrammarState>,
    inside_thinking: bool,
    k: usize,
    drafts: &[u32],
) -> SeqGrammarMasks {
    if inside_thinking || k == 0 {
        return None;
    }
    let gs = gs_opt.as_mut()?;
    if gs.is_terminated() {
        return Some(vec![None; k]);
    }
    if gs.branch_pending() || gs.uses_auto_literal_dispatch() {
        return None;
    }
    let steps_before = gs.num_history_steps();
    let mut row_masks: Vec<Option<Vec<i32>>> = Vec::with_capacity(k);
    for r in 0..k {
        let constrained = !gs.is_terminated() && gs.fill_bitmask();
        if constrained {
            row_masks.push(Some(gs.bitmask_data().to_vec()));
        } else {
            row_masks.push(None);
        }
        if r + 1 < k {
            let Some(&d) = drafts.get(r) else {
                break;
            };
            if constrained && !gs.is_token_allowed(d) {
                // Row `r`'s mask forbids `d`, so `pick[r] != d` is guaranteed
                // and rows `> r` will never be emitted.
                break;
            }
            if !gs.accept_token(d) {
                break;
            }
        }
    }
    let advanced = gs.num_history_steps().saturating_sub(steps_before);
    if advanced > 0 {
        gs.rollback(advanced);
    }
    Some(row_masks)
}

/// Run `decode_verify_batched_masked` on the scheduler thread while computing
/// speculative per-row XGrammar bitmasks for all grammar-bearing members in
/// parallel on rayon (`std::thread::scope`, zero unsafe, disjoint field borrows).
#[allow(clippy::type_complexity)]
pub(in crate::scheduler) fn verify_batched_with_grammar_overlap(
    model: &dyn Model,
    tokens: &[u32],
    ks: &[usize],
    live_mask: u64,
    drafts_per_seq: &[Vec<u32>],
    batch: &mut [&mut ActiveSeq],
) -> (anyhow::Result<Vec<u32>>, Option<Vec<SeqGrammarMasks>>) {
    let n = batch.len();
    let overlap = enabled()
        && model.supports_gpu_sample_batch()
        && batch
            .iter()
            .any(|a| !a.inside_thinking && a.grammar_state.is_some());
    if !overlap {
        let mut seq_refs: Vec<&mut spark_model::traits::SequenceState> =
            batch.iter_mut().map(|a| &mut a.seq).collect();
        return (
            model.decode_verify_batched_masked(tokens, ks, live_mask, &mut seq_refs, 0),
            None,
        );
    }
    let mut seq_refs: Vec<&mut spark_model::traits::SequenceState> = Vec::with_capacity(n);
    let mut grammar_jobs: Vec<(&mut Option<GrammarState>, bool, usize, &[u32])> =
        Vec::with_capacity(n);
    for (i, a) in batch.iter_mut().enumerate() {
        seq_refs.push(&mut a.seq);
        grammar_jobs.push((
            &mut a.grammar_state,
            a.inside_thinking,
            ks[i],
            &drafts_per_seq[i],
        ));
    }
    std::thread::scope(|s| {
        let h = s.spawn(|| prepare_batch_grammar_masks(&mut grammar_jobs));
        let r = model.decode_verify_batched_masked(tokens, ks, live_mask, &mut seq_refs, 0);
        let m = h.join().ok();
        (r, m)
    })
}

/// Prepare speculative per-row grammar bitmasks in parallel for a batch while
/// the GPU executes `decode_verify_batched_masked`.
pub(in crate::scheduler) fn prepare_batch_grammar_masks(
    jobs: &mut [(&mut Option<GrammarState>, bool, usize, &[u32])],
) -> Vec<SeqGrammarMasks> {
    if jobs.len() <= 1 {
        jobs.iter_mut()
            .map(|(gs, thinking, k, drafts)| prepare_seq_grammar_masks(gs, *thinking, *k, drafts))
            .collect()
    } else {
        jobs.par_iter_mut()
            .map(|(gs, thinking, k, drafts)| prepare_seq_grammar_masks(gs, *thinking, *k, drafts))
            .collect()
    }
}

/// Whether `a` can be sampled directly on GPU for its `k`-row span.
fn seq_eligible(
    a: &mut ActiveSeq,
    ctx: &LogitsContext,
    k: usize,
    drafts: &[u32],
    pre_mask: Option<&SeqGrammarMasks>,
) -> bool {
    use crate::scheduler::fast_greedy::{PenaltyGate, fast_gate_over_rows, tool_pin_armed};
    if k == 0
        || !ctx.sampling.mtp_verify_sample
        || a.temperature <= 0.0
        || ctx.sampling.force_temp_zero
        || ctx.dumps.logits.is_some()
        || ctx.dumps.adadec.is_some()
        || a.top_logprobs.is_some()
    {
        return false;
    }
    if crate::scheduler::min_tokens_ban::eos_ban_active(a)
        || a.require_tool_call
        || tool_pin_armed(a)
        || a.suppress_tool_call
        || super::prepick::f2_may_run(a, ctx, k)
    {
        return false;
    }
    if a.loop_steers < a.loop_steer_max && crate::scheduler::loop_steer::span_may_steer(a, drafts) {
        return false;
    }
    if fast_gate_over_rows(a, drafts) != PenaltyGate::Neutral {
        return false;
    }
    let check_drafts = &drafts[..drafts.len().min(k.saturating_sub(1))];
    if a.inside_thinking {
        if a.force_end_thinking {
            return false;
        }
        if a.thinking_budget
            .is_some_and(|b| (a.thinking_tokens as usize).saturating_add(k) >= b as usize)
        {
            return false;
        }
        if crate::scheduler::emit_step::think_loop_may_fire(a, ctx, drafts) {
            return false;
        }
        // Any draft closing thinking would change row `r+1`'s thinking/grammar
        // state; let the CPU SpanShadow handle that rare boundary step.
        let closes = check_drafts.iter().any(|&t| {
            ctx.think_end_token == Some(t)
                || ctx.glm_tool_boundary == Some(t)
                || (ctx.watchdog.honor_eos_inside_thinking && a.eos_tokens.contains(&t))
        });
        if closes {
            return false;
        }
    } else {
        if a.grammar_state.is_some() && !matches!(pre_mask, Some(Some(_))) {
            return false;
        }
        // Avoid mid-span `<think>` re-entry when `think_ended` is not yet set.
        if !a.think_ended
            && let Some(start_tok) = a.think_start_token
            && check_drafts.contains(&start_tok)
        {
            return false;
        }
    }
    true
}

/// Special-token bans for row `r` (exact match to stages 2, 3, 4 of
/// `logit_processors`).
fn row_ban_ids(a: &ActiveSeq, ctx: &LogitsContext, prev_tok: Option<u32>) -> [u32; 4] {
    let mut bans = [u32::MAX; 4];
    let mut len = 0usize;
    let mut push = |id: u32| {
        if !bans[..len].contains(&id) && len < 4 {
            bans[len] = id;
            len += 1;
        }
    };

    // Stage 2: MidWordThinkEndMask
    if !ctx.sampling.disable_watchdogs
        && ctx.glm_tool_boundary.is_none()
        && ctx.limits.message_open.is_none()
        && a.inside_thinking
        && let Some(end_tok) = ctx.think_end_token
        && let Some(pt) = prev_tok
        && let Some(mask) = ctx.mid_word_mask.as_deref()
        && mask.get(pt as usize).copied().unwrap_or(false)
    {
        push(end_tok);
    }

    // Stage 3: PostCloseThinkMask
    if a.think_ended {
        if ctx.limits.message_open.is_some() {
            if a.think_force_closed
                && let Some(start_tok) = a.think_start_token
            {
                push(start_tok);
            }
        } else {
            if let Some(end_tok) = ctx.think_end_token {
                push(end_tok);
            }
            if let Some(start_tok) = a.think_start_token {
                push(start_tok);
            }
        }
    }

    // Stage 4: ToolCallDuringThinkingMask
    let native_boundary = a.tools_present
        && ctx.glm_tool_boundary.is_some()
        && ctx.glm_tool_boundary == ctx.tool_call_start_token;
    if a.inside_thinking
        && !native_boundary
        && let Some(tc_start) = ctx.tool_call_start_token
    {
        push(tc_start);
    }

    bans
}

#[inline]
fn next_unseeded_u64() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    static SALT: OnceLock<u64> = OnceLock::new();
    let salt = *SALT.get_or_init(|| {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(0x9E37_79B9_7F4A_7C15);
        h.finish()
    });
    let mut z = salt.wrapping_add(
        COUNTER
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn row_seed(a: &ActiveSeq, row_offset: usize) -> u64 {
    match a.seed {
        Some(s) => s.wrapping_add((a.output_tokens.len() + row_offset) as u64),
        None => next_unseeded_u64(),
    }
}

/// Sample all GPU-eligible members of a batched verify in ONE GPU launch.
/// Writes `Some(picks)` into `out_picks[i]` for every served member; leaves
/// `None` for any member that needs the CPU pipeline.
pub(in crate::scheduler) fn try_gpu_sample_batch(
    model: &dyn Model,
    off: &[usize],
    drafts_per_seq: Option<&[Vec<u32>]>,
    pre_masks: Option<&[SeqGrammarMasks]>,
    batch: &mut [&mut ActiveSeq],
    ctx: &LogitsContext,
    out_picks: &mut [Option<Vec<u32>>],
) {
    if !enabled() || !model.supports_gpu_sample_batch() {
        return;
    }
    if ctx.dumps.logits.is_some() || ctx.dumps.adadec.is_some() {
        return;
    }

    let mut reqs: Vec<GpuSampleRow<'_>> = Vec::new();
    // (member_idx, start_in_reqs, count)
    let mut ranges: Vec<(usize, usize, usize)> = Vec::new();

    for (i, a) in batch.iter_mut().enumerate() {
        if out_picks[i].is_some() {
            continue;
        }
        let k = off[i + 1] - off[i];
        let drafts: &[u32] = drafts_per_seq
            .and_then(|all| all.get(i))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let pm = pre_masks.and_then(|m| m.get(i));
        if !seq_eligible(a, ctx, k, drafts, pm) {
            continue;
        }
        let row_masks: Option<&[Option<Vec<i32>>]> = pm.and_then(|opt| opt.as_deref());
        let rows_to_sample = match row_masks {
            Some(ms) => ms.len().min(k),
            None => k,
        };
        if rows_to_sample == 0 {
            continue;
        }
        let start = reqs.len();
        let min_p = crate::scheduler::sample_step::effective_min_p(a.min_p, &ctx.sampling);
        for r in 0..rows_to_sample {
            let prev_tok = if r == 0 {
                a.output_tokens.last().copied()
            } else {
                drafts.get(r - 1).copied()
            };
            let bitmask = row_masks.and_then(|ms| ms[r].as_deref());
            reqs.push(GpuSampleRow {
                row_idx: off[i] + r,
                temperature: a.temperature,
                top_k: a.top_k,
                top_p: a.top_p,
                top_n_sigma: a.top_n_sigma,
                min_p,
                seed: row_seed(a, r),
                ban_ids: row_ban_ids(a, ctx, prev_tok),
                bitmask,
            });
        }
        ranges.push((i, start, rows_to_sample));
    }

    if reqs.is_empty() {
        return;
    }

    let t = std::time::Instant::now();
    let sampled = match model.sample_logits_batch(&reqs) {
        Ok(v) if v.len() == reqs.len() => v,
        Ok(_) => {
            tracing::warn!("gpu_sample_batch: output length mismatch; falling back to CPU");
            return;
        }
        Err(e) => {
            tracing::warn!("gpu_sample_batch failed ({e:#}); falling back to CPU");
            return;
        }
    };
    ctx.timing.record(Phase::Argmax, t);

    for (member_idx, start, count) in ranges {
        crate::scheduler::emit_step::PickEffects::clear(batch[member_idx]);
        let drafts: &[u32] = drafts_per_seq
            .and_then(|all| all.get(member_idx))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let mut seq_picks = Vec::with_capacity(count);
        for r in 0..count {
            let tok = sampled[start + r];
            seq_picks.push(tok);
            if !drafts.is_empty() && drafts.get(r) != Some(&tok) {
                break;
            }
        }
        out_picks[member_idx] = Some(seq_picks);
    }
}

/// Single-sequence GPU verify sampling (for `C=1` `step_verify_k4` / `select_span`).
pub(in crate::scheduler) fn try_gpu_sample_single(
    model: &dyn Model,
    k: usize,
    row_base: usize,
    drafts: Option<&[u32]>,
    pre_mask: Option<&SeqGrammarMasks>,
    a: &mut ActiveSeq,
    ctx: &LogitsContext,
) -> Option<Vec<u32>> {
    if !enabled() || !model.supports_gpu_sample_batch() {
        return None;
    }
    if ctx.dumps.logits.is_some() || ctx.dumps.adadec.is_some() {
        return None;
    }
    // Grammar-constrained multi-row GPU sampling requires `drafts` to advance
    // the matcher speculatively across rows 1..k; without them, fall back to
    // CPU span_picks so we never truncate to row 0.
    if !a.inside_thinking && a.grammar_state.is_some() && drafts.is_none() && k > 1 {
        return None;
    }
    let drafts_slice = drafts.unwrap_or(&[]);
    let computed_mask;
    let pm_ref = match pre_mask {
        Some(m) => Some(m),
        None if !a.inside_thinking && a.grammar_state.is_some() => {
            computed_mask =
                prepare_seq_grammar_masks(&mut a.grammar_state, a.inside_thinking, k, drafts_slice);
            Some(&computed_mask)
        }
        None => None,
    };
    if !seq_eligible(a, ctx, k, drafts_slice, pm_ref) {
        return None;
    }
    let row_masks: Option<&[Option<Vec<i32>>]> = pm_ref.and_then(|opt| opt.as_deref());
    let rows_to_sample = match row_masks {
        Some(ms) => ms.len().min(k),
        None => k,
    };
    if rows_to_sample == 0 {
        return None;
    }
    let min_p = crate::scheduler::sample_step::effective_min_p(a.min_p, &ctx.sampling);
    let mut reqs = Vec::with_capacity(rows_to_sample);
    for r in 0..rows_to_sample {
        let prev_tok = if r == 0 {
            a.output_tokens.last().copied()
        } else {
            drafts_slice.get(r - 1).copied()
        };
        reqs.push(GpuSampleRow {
            row_idx: row_base + r,
            temperature: a.temperature,
            top_k: a.top_k,
            top_p: a.top_p,
            top_n_sigma: a.top_n_sigma,
            min_p,
            seed: row_seed(a, r),
            ban_ids: row_ban_ids(a, ctx, prev_tok),
            bitmask: row_masks.and_then(|ms| ms[r].as_deref()),
        });
    }
    let t = std::time::Instant::now();
    let sampled = match model.sample_logits_batch(&reqs) {
        Ok(v) if v.len() == rows_to_sample => v,
        Ok(_) => return None,
        Err(e) => {
            tracing::warn!("gpu_sample_single failed ({e:#}); falling back to CPU");
            return None;
        }
    };
    ctx.timing.record(Phase::Argmax, t);
    crate::scheduler::emit_step::PickEffects::clear(a);
    let mut picks = Vec::with_capacity(rows_to_sample);
    for (r, &tok) in sampled.iter().enumerate() {
        picks.push(tok);
        if drafts.is_some_and(|d| d.get(r) != Some(&tok)) {
            break;
        }
    }
    Some(picks)
}
