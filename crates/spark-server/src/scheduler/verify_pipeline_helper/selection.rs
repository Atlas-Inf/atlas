// SPDX-License-Identifier: AGPL-3.0-only

//! One verify driver; explicit copy-failure policy, unchanged per-row pipeline.
use super::selection_io::CopyFailurePolicy;
use super::{ActiveSeq, LogitsContext, Model, fast_masked, verify_pick_with_pipeline};

pub(super) fn select(
    model: &dyn Model,
    argmax_ids: &[u32],
    a: &mut ActiveSeq,
    ctx: &LogitsContext,
    row_base: usize,
    policy: CopyFailurePolicy,
) -> anyhow::Result<Vec<u32>> {
    select_span(model, argmax_ids, None, a, ctx, row_base, policy)
}

/// [`select`], the host pipeline stopping after the first row whose pick is
/// not its draft when `drafts` is given (the step emits nothing past it).
pub(super) fn select_span(
    model: &dyn Model,
    argmax_ids: &[u32],
    drafts: Option<&[u32]>,
    a: &mut ActiveSeq,
    ctx: &LogitsContext,
    row_base: usize,
    policy: CopyFailurePolicy,
) -> anyhow::Result<Vec<u32>> {
    if let Some(picks) = fast(model, argmax_ids, a, ctx, row_base, policy)? {
        return Ok(picks);
    }
    let k = argmax_ids.len();
    if policy == CopyFailurePolicy::LegacyFallback
        && let Some(picks) =
            super::gpu_sample::try_gpu_sample_single(model, k, row_base, drafts, None, a, ctx)
    {
        return Ok(picks);
    }
    let vocab = model.vocab_size();
    let mut buf = super::HostRows::take(&ctx.scratch.host_bytes, k * vocab * 2);
    if let Err(error) = copy_rows(model, row_base, ctx, &mut buf) {
        return match policy {
            CopyFailurePolicy::LegacyFallback => Ok(argmax_ids.to_vec()),
            CopyFailurePolicy::Propagate => Err(error),
        };
    }
    Ok(slow(&buf, k, vocab, a, ctx, drafts))
}

/// D2H of a span's `[K, vocab]` BF16 rows starting at `row_base` into `buf`
/// (sized by the caller), timed as the D2h phase.
pub(super) fn copy_rows(
    model: &dyn Model,
    row_base: usize,
    ctx: &LogitsContext,
    buf: &mut [u8],
) -> anyhow::Result<()> {
    let vocab = model.vocab_size();
    let t_d2h = std::time::Instant::now();
    // BF16 always for verify path: `decode_verify_graphed_*` writes BF16
    // to `logits_buffer()`. The FP32-lm_head path (Gemma-4 dense) does
    // not go through verify (no MTP for dense Gemma).
    model.copy_logits_to_host(model.logits_buffer_ptr().offset(row_base * vocab * 2), buf)?;
    ctx.timing
        .record(crate::scheduler::mtp_timing::Phase::D2h, t_d2h);
    Ok(())
}

/// The GPU-argmax arms of [`select`]: `Some(picks)` where one serves the
/// span, `None` where the host pipeline must ([`slow`]).
pub(super) fn fast(
    model: &dyn Model,
    argmax_ids: &[u32],
    a: &mut ActiveSeq,
    ctx: &LogitsContext,
    row_base: usize,
    policy: CopyFailurePolicy,
) -> anyhow::Result<Option<Vec<u32>>> {
    anyhow::ensure!(
        policy == CopyFailurePolicy::LegacyFallback || a.grammar_state.is_none(),
        "checked verify selection requires a grammarless request"
    );
    use crate::scheduler::mtp_timing::Phase;
    // Forget an earlier span's picks: only this call's slow path records any.
    crate::scheduler::emit_step::PickEffects::clear(a);
    let k = argmax_ids.len();
    if k == 0 {
        return Ok(Some(Vec::new()));
    }
    // A content-loop steer (`loop_steer`) is the host pipeline's to apply,
    // row by row: a span one could touch takes it.
    if crate::scheduler::loop_steer::span_may_steer(a, argmax_ids) {
        return Ok(None);
    }
    // The min_tokens end-token ban (`min_tokens_ban`): the arms below read
    // each row's masked argmax. A span straddling the floor with a banned raw
    // argmax goes to the host pipeline, which counts the floor row by row.
    let fixed: Vec<u32>;
    let argmax_ids = if crate::scheduler::min_tokens_ban::banned_ids(a).is_some() {
        let mut picks = argmax_ids.to_vec();
        let rows = model
            .logits_buffer_ptr()
            .offset(row_base * model.vocab_size() * 2);
        let served =
            crate::scheduler::min_tokens_ban::fix_raw_picks(model, a, &mut picks, rows, false)
                .or_else(|e| match policy {
                    CopyFailurePolicy::Propagate => Err(e),
                    CopyFailurePolicy::LegacyFallback => Ok(false),
                })?;
        if !served {
            return Ok(None);
        }
        fixed = picks;
        &fixed[..]
    } else {
        argmax_ids
    };
    // Both GPU-argmax arms below see the span's starting state only, so they
    // also stand down where the pipeline would act outside `<think>`: the
    // one-shot tool-call pin, and any argmax the post-close / tool-loop masks
    // touch (a `<think>` there would also open a block mid-span).
    let raw_arms_ok = !crate::scheduler::fast_greedy::tool_pin_armed(a)
        && !argmax_ids
            .iter()
            .any(|&t| crate::scheduler::fast_greedy::raw_pick_masked(a, t));

    // ── CHAT FAST PATH (2026-07-08): masked-greedy == raw-argmax guard ──
    // See `fast_masked` module docs: for a grammarless request with no
    // forced/stateful stage armed and argmax-preserving penalties, the
    // pipeline provably cannot change any pick, so the raw argmax IS the
    // masked pick and the [K, vocab] D2H is skipped entirely. Any
    // ineligible position falls through to the slow path for the call.
    // Not under an exact verify (`Model::verify_bit_exact`): the masked fast
    // path reads its stateful gates (F2's 400-token floor, an armed or
    // ceiling-forced `</think>`) at the span's start only, so a span that
    // crosses one mid-block would skip a stage serial decode runs. The exact
    // verify takes MTP's arms, whose gates stand down inside `<think>`.
    let masked_verify = fast_masked::masked_verify_required(
        ctx.sampling.dflash_masked_verify,
        model.is_lightning_dspark_product(),
    ) && !model.verify_bit_exact();
    if let Some(picks) =
        fast_masked::try_chat_fast_path(model, argmax_ids, a, ctx, row_base, policy, masked_verify)?
    {
        return Ok(Some(picks));
    }

    // ── FAST PATH (#3, 2026-06-02): on-GPU greedy pick under grammar ──
    //
    // Culprit #3 (regression hunt): the slow path below D2H-copies the full
    // [K, vocab] logits, CPU-dequants 248k BF16→F32 per position, and runs the
    // 8-stage pipeline + argmax — ~1-3 ms/token of host/PCIe serialization on
    // the dominant MTP verify path, the structural reason vLLM (GPU sampling)
    // out-decodes Atlas on tool/grammar workloads.
    //
    // But when decoding is GREEDY (temp=0 or ATLAS_FORCE_TEMP_ZERO), penalties
    // are neutral, and we're not inside <think>, the masked-greedy pick at each
    // verify position is EXACTLY the GPU argmax (`argmax_ids[i]`, already
    // computed by decode_verify_graphed*) WHENEVER that argmax is grammar-
    // allowed — because the global max that is also in the allowed set is, by
    // definition, the max over the allowed set. So we can emit it directly with
    // NO D2H/dequant/pipeline. This fires for the bulk of content tokens (the
    // permissive value ladder allows almost everything). We fall back to the
    // slow pipeline per-call only when some position's argmax is grammar-
    // DISALLOWED (structural/forced positions — rare) or the regime isn't
    // pure-greedy. The speculative matcher advance + history-delta rollback
    // (BUG#3) are preserved identically to the slow path, so on fallback the
    // matcher is restored to its exact pre-call state.
    //
    // Skipped in this fast path: the WS/AM/think/forced quality nudges. Those
    // are either no-ops in the content/greedy/neutral regime or acceptable
    // speed-for-quality trades (we hold a measured accuracy margin over vLLM).
    // Kill-switch: ATLAS_DISABLE_FAST_GREEDY=1.
    //
    // #237 (fix 4a): the all-penalties-neutral requirement is relaxed to the
    // SSOT `fast_greedy` gate — reduce-only penalties (rep>=1.0, presence/
    // frequency>=0, LZ/DRY off, no bias) provably cannot flip an argmax whose
    // token is NOT in the scoped penalty history and whose raw logit is > 0
    // (see `fast_greedy` module docs for the proof). The membership test uses
    // the SAME scoped history the slow path hands to
    // `apply_penalties_and_bias` (`penalty_history_scope`), which is also
    // deliberately STALE across positions ≥ 1 exactly like the slow path
    // (output_tokens does not grow until `emit_token`, after this helper).
    // P1-3 (2026-07-09): this temp==0 gate is load-bearing for verify-time
    // sampling — at temperature > 0 the fast GPU-argmax shortcut must NOT
    // fire, so every position routes through the slow pipeline below where
    // the temp>0 sampling branch (step 4a in `verify_pick_with_pipeline`)
    // draws from the processed logits. Confirmed and kept as-is.
    let fast_penalty_gate = if raw_arms_ok
        && ctx.sampling.fast_greedy_grammar
        && a.grammar_state.is_some()
        && (!a.inside_thinking || thinking_rows_raw(a, ctx, argmax_ids))
        && (a.temperature == 0.0 || ctx.sampling.force_temp_zero)
    {
        // Per row, not once at block start: `penalty_params_for` reads
        // `inside_tool_body`, which the pick loop advances across the span —
        // a mid-block `</tool_call>` changes later rows' gates (#241, BFCL
        // parallel_multiple_78).
        crate::scheduler::fast_greedy::fast_gate_over_rows(a, argmax_ids)
    } else {
        crate::scheduler::fast_greedy::PenaltyGate::Blocked
    };
    if fast_penalty_gate != crate::scheduler::fast_greedy::PenaltyGate::Blocked {
        let t_fast = std::time::Instant::now();
        let vocab = model.vocab_size();
        let logits_base = model.logits_buffer_ptr();
        // Scoped history for the ReduceOnly immunity test — cloned before the
        // `&mut a.grammar_state` borrow below.
        let scoped_history: Vec<u32> =
            if fast_penalty_gate == crate::scheduler::fast_greedy::PenaltyGate::ReduceOnly {
                crate::scheduler::sample_step::penalty_history_scope(
                    &a.output_tokens,
                    ctx.tool_call_end_token,
                )
                .to_vec()
            } else {
                Vec::new()
            };
        let before = a.grammar_state.as_ref().map(|gs| gs.num_history_steps());
        let mut fast: Vec<u32> = Vec::with_capacity(k);
        let mut all_allowed = true;
        // Scoped block so `gs`'s mutable borrow ends before the post-loop
        // rollback re-borrows `a.grammar_state`. let-else (not `.expect()`)
        // keeps clippy happy — `is_some()` is gated in the `if` condition above.
        {
            // Inside `<think>` the grammar stages are no-ops anyway (bitmask
            // applies nothing, forced-token and shadow stand down), so skip
            // the speculative matcher advance entirely.
            let skip_grammar = a.inside_thinking;
            let Some(gs) = a.grammar_state.as_mut() else {
                unreachable!("grammar_state present (gated by is_some above)")
            };
            for (i, &tok) in argmax_ids.iter().enumerate() {
                // ReduceOnly regime: the argmax must be penalty-immune (not in
                // the scoped history + raw logit > 0) or we take the slow path.
                if fast_penalty_gate == crate::scheduler::fast_greedy::PenaltyGate::ReduceOnly
                    && !crate::scheduler::fast_greedy::argmax_immune(tok, &scoped_history, || {
                        crate::scheduler::fast_greedy::logit_is_positive(
                            model,
                            logits_base,
                            row_base + i,
                            vocab,
                            tok,
                        )
                    })
                {
                    all_allowed = false;
                    break;
                }
                let allowed = if skip_grammar || gs.is_terminated() {
                    true // no further constraint past grammar completion
                } else {
                    gs.fill_bitmask();
                    gs.is_token_allowed(tok)
                };
                if !allowed {
                    all_allowed = false;
                    break;
                }
                fast.push(tok);
                // Speculatively advance so position i+1's bitmask reflects the
                // post-emit state (mirrors the slow path). Skip after the last.
                if !skip_grammar && i + 1 < k && !gs.is_terminated() {
                    let _ = gs.accept_token(tok);
                }
            }
        }
        // Roll back the speculative advances to the exact pre-call state
        // (history delta — stop/terminated tokens don't advance; BUG#3).
        if let (Some(b), Some(gs)) = (before, a.grammar_state.as_mut()) {
            let adv = gs.num_history_steps().saturating_sub(b);
            if adv > 0 {
                gs.rollback(adv);
            }
        }
        ctx.timing.record(Phase::FastGreedy, t_fast);
        if all_allowed && fast.len() == k {
            return Ok(Some(fast)); // no D2H, no CPU pipeline — all positions GPU-greedy + grammar-legal
        }
        // else: fall through to the slow path (matcher restored above).
    }

    // ── GRAMMARLESS fast-greedy (2026-07-30): the same #237 gate, minus the
    // bitmask ──
    //
    // The fast path above required `grammar_state.is_some()`, so plain chat —
    // the EASIEST regime (no mask to consult at all) — unconditionally paid
    // the slow tail below: per SEQUENCE per STEP, a blocking D2H of its
    // [K+1, vocab] logits rows (2 x 248,077 x BF16 = 992,308 B on the 27B at
    // the 16:1 ladder). The C=16 profile (PROGRESS_LOG 6.12) measured 2,541
    // such copies = 2.5 GB per 16x300-token burst, ~16 stream-drain waits per
    // step — the single largest slice of the host-bound decode wall.
    //
    // Eligibility mirrors the grammar arm exactly: greedy (temp==0 or forced),
    // not inside thinking, penalties classified by the SSOT `fast_greedy`
    // gate (Neutral, or ReduceOnly with the per-token immunity proof — same
    // scoped history, same `logit_is_positive` 2-byte probe). When every
    // position qualifies, the GPU argmax IS the masked-greedy pick and the
    // [K,vocab] D2H is skipped entirely.
    //
    // The GPU argmax and the host scan break exact ties alike (lowest id), and
    // BF16 -> F32 is exact, so where the gate holds the picks are the slow
    // path's.
    // Kill switch: ATLAS_NO_FAST_GREEDY_CHAT=1 restores the slow path.
    let chat_fast_gate = if raw_arms_ok
        && !masked_verify
        && ctx.sampling.fast_greedy_chat
        && a.grammar_state.is_none()
        && (!a.inside_thinking || thinking_rows_raw(a, ctx, argmax_ids))
        && (a.temperature == 0.0 || ctx.sampling.force_temp_zero)
    {
        // Per row, not once at block start: `penalty_params_for` reads
        // `inside_tool_body`, which the pick loop advances across the span —
        // a mid-block `</tool_call>` changes later rows' gates (#241, BFCL
        // parallel_multiple_78).
        crate::scheduler::fast_greedy::fast_gate_over_rows(a, argmax_ids)
    } else {
        crate::scheduler::fast_greedy::PenaltyGate::Blocked
    };
    if chat_fast_gate != crate::scheduler::fast_greedy::PenaltyGate::Blocked {
        let t_fast = std::time::Instant::now();
        let vocab = model.vocab_size();
        let logits_base = model.logits_buffer_ptr();
        let scoped_history: Vec<u32> =
            if chat_fast_gate == crate::scheduler::fast_greedy::PenaltyGate::ReduceOnly {
                crate::scheduler::sample_step::penalty_history_scope(
                    &a.output_tokens,
                    ctx.tool_call_end_token,
                )
                .to_vec()
            } else {
                Vec::new()
            };
        let mut all_immune = true;
        for (i, &tok) in argmax_ids.iter().enumerate() {
            if chat_fast_gate != crate::scheduler::fast_greedy::PenaltyGate::Neutral
                && !policy.immune(tok, &scoped_history, || {
                    crate::scheduler::fast_greedy::logit_is_positive_checked(
                        model,
                        logits_base,
                        row_base + i,
                        vocab,
                        tok,
                    )
                })?
            {
                all_immune = false;
                break;
            }
        }
        ctx.timing.record(Phase::FastGreedy, t_fast);
        if all_immune {
            return Ok(Some(argmax_ids.to_vec())); // no D2H, no CPU pipeline
        }
        // else: some position needs the penalty-aware pipeline — slow path.
    }

    // ── GRAMMARLESS THINK-BUDGET / FORCED-`</think>` FAST PATH ──
    // When a greedy grammarless sequence inside `<think>` falls out of the arm
    // above ONLY because `force_end_thinking` is armed or `thinking_budget` is
    // within reach of the span (e.g. up to 64 tokens of sentence-boundary
    // deferral on C=4/C=8 batches), `ForcedThinkEndInjector` either injects
    // `</think>` unconditionally (overwriting all logits) or ticks
    // `sentence_defer_count` without touching logits. Replaying that exact
    // decision via `SpanShadow` keeps `HeadPick` active with zero logits D2H
    // and byte-exact parity with the slow pipeline.
    if raw_arms_ok
        && !masked_verify
        && ctx.sampling.fast_greedy_chat
        && a.grammar_state.is_none()
        && a.inside_thinking
        && a.temperature == 0.0
        && !ctx.sampling.force_temp_zero
        && !a.require_tool_call
        && ctx.think_end_token.is_some()
        && thinking_rows_budget_only(a, ctx, argmax_ids)
        && crate::scheduler::fast_greedy::fast_gate_over_rows(a, argmax_ids)
            == crate::scheduler::fast_greedy::PenaltyGate::Neutral
    {
        let t_fast = std::time::Instant::now();
        if let Some(picks) = fast_forced_think_span(argmax_ids, a, ctx) {
            ctx.timing.record(Phase::FastGreedy, t_fast);
            return Ok(Some(picks));
        }
        crate::scheduler::emit_step::PickEffects::clear(a);
    }

    Ok(None)
}

/// Whether `a` inside `<think>` has all non-budget stages clear (F2 off,
/// think-loop watchdog quiet, no non-final EOS close) so a greedy neutral span
/// can evaluate `ForcedThinkEndInjector` on GPU argmaxes without reading logits.
fn thinking_rows_budget_only(a: &ActiveSeq, ctx: &LogitsContext, argmax_ids: &[u32]) -> bool {
    let k = argmax_ids.len();
    let confidence_clear = ctx.sampling.disable_watchdogs || !ctx.watchdog.confidence_early_stop;
    let loop_clear = !crate::scheduler::emit_step::think_loop_may_fire(a, ctx, argmax_ids);
    let eos_closes = ctx.watchdog.honor_eos_inside_thinking
        && argmax_ids[..k.saturating_sub(1)]
            .iter()
            .any(|t| a.eos_tokens.contains(t));
    confidence_clear && loop_clear && !eos_closes
}

/// Replay `ForcedThinkEndInjector` + `SpanShadow` across a neutral greedy
/// grammarless span without reading logits. Returns `None` if any post-close
/// row would need the host pipeline (e.g. structural token or non-neutral bias).
fn fast_forced_think_span(
    argmax_ids: &[u32],
    a: &mut ActiveSeq,
    ctx: &LogitsContext,
) -> Option<Vec<u32>> {
    use crate::scheduler::confidence::{
        MAX_SENTENCE_DEFER_TOKENS, THINK_DEFER_ABS_CEILING, THINK_DEFER_BUDGET_FACTOR,
        should_inject_think_end,
    };
    let end_tok = ctx.think_end_token?;
    let k = argmax_ids.len();
    let span = crate::scheduler::emit_step::SpanShadow::begin(
        a,
        crate::scheduler::emit_step::CommitEnv::of_ctx(ctx),
        k,
    );
    let mut picks = Vec::with_capacity(k);
    let mut ok = true;
    for (i, &raw_tok) in argmax_ids.iter().enumerate() {
        let pick = if a.inside_thinking && a.force_end_thinking {
            let at_sentence_boundary = a
                .output_tokens
                .last()
                .copied()
                .and_then(|prev| {
                    ctx.boundary_mask
                        .as_deref()
                        .and_then(|m| m.get(prev as usize).copied())
                })
                .unwrap_or(false);
            let defer_hard_override = match a.thinking_budget {
                Some(b) => a.thinking_tokens >= b.saturating_mul(THINK_DEFER_BUDGET_FACTOR),
                None => a.thinking_tokens >= THINK_DEFER_ABS_CEILING,
            } || a.sentence_defer_count >= MAX_SENTENCE_DEFER_TOKENS;
            if should_inject_think_end(
                a.force_end_thinking,
                a.in_code_fence,
                at_sentence_boundary,
                defer_hard_override,
            ) {
                end_tok
            } else {
                a.sentence_defer_count = a.sentence_defer_count.saturating_add(1);
                if crate::scheduler::fast_greedy::raw_pick_masked(a, raw_tok) {
                    ok = false;
                    break;
                }
                raw_tok
            }
        } else {
            if crate::scheduler::fast_greedy::tool_pin_armed(a)
                || crate::scheduler::fast_greedy::raw_pick_masked(a, raw_tok)
            {
                ok = false;
                break;
            }
            raw_tok
        };
        picks.push(pick);
        if !span.pick(a, pick, i) {
            ok = false;
            break;
        }
    }
    span.end(a);
    ok.then_some(picks)
}

/// Whether no pipeline stage can act on a greedy, grammarless span of
/// `argmax_ids` inside `<think>`, so the GPU-argmax arm may serve it there
/// too. Inside `<think>` the stages that can move a pick other than the ids
/// `raw_pick_masked` already sends to the host are F2's confidence stop, the
/// forced-`</think>` injector (which acts only once `force_end_thinking` is
/// armed by the thinking budget at commit, F2, or the think-loop watchdog),
/// and an implicit mid-span close via `honor_eos_inside_thinking`. The exact
/// span replay advances `thinking_tokens` row by row, so the budget must stay
/// out of reach for the whole span, F2 must be off, the think-loop watchdog
/// must not fire on any non-final row `0..k-1`, and no non-final row may
/// implicitly close thinking via EOS.
pub(super) fn thinking_rows_raw(a: &ActiveSeq, ctx: &LogitsContext, argmax_ids: &[u32]) -> bool {
    let k = argmax_ids.len();
    let confidence_clear = ctx.sampling.disable_watchdogs || !ctx.watchdog.confidence_early_stop;
    let loop_clear = !crate::scheduler::emit_step::think_loop_may_fire(a, ctx, argmax_ids);
    let budget_clear = a
        .thinking_budget
        .is_none_or(|b| (a.thinking_tokens as usize).saturating_add(k) < b as usize);
    let eos_closes = ctx.watchdog.honor_eos_inside_thinking
        && argmax_ids[..k.saturating_sub(1)]
            .iter()
            .any(|t| a.eos_tokens.contains(t));
    !a.force_end_thinking && confidence_clear && loop_clear && budget_clear && !eos_closes
}

/// The host pipeline over a span's copied rows (`buf`: `[k, vocab]` BF16).
/// Reads and writes only `a` (and `ctx`'s shared counters).
pub(super) fn slow(
    buf: &[u8],
    k: usize,
    vocab: usize,
    a: &mut ActiveSeq,
    ctx: &LogitsContext,
    drafts: Option<&[u32]>,
) -> Vec<u32> {
    let elem_bytes = 2usize;
    // ATLAS_VERIFY_PICK_PAR: the rows' dequant and F2 sums up front, in
    // parallel (`prepick`); the loop below is unchanged either way.
    let mut pre = (super::prepick::enabled() && k > 1).then(|| {
        let t = std::time::Instant::now();
        let p =
            super::prepick::Prepicked::build(buf, k, vocab, super::prepick::f2_may_run(a, ctx, k));
        ctx.timing
            .record(crate::scheduler::mtp_timing::Phase::Dequant, t);
        p
    });
    span_picks(k, a, ctx, drafts, |i, a| {
        Ok(match pre.as_mut() {
            Some(p) => p.pick(i, vocab, a, ctx),
            None => {
                let slice = &buf[i * vocab * elem_bytes..(i + 1) * vocab * elem_bytes];
                verify_pick_with_pipeline(slice, false, vocab, a, ctx)
            }
        })
    })
    .unwrap_or_else(|never: std::convert::Infallible| match never {})
}

/// The span loop every host verify pick runs: `pick(i, a)` is row `i`'s
/// pick, made against serial decode's state at that row. With `drafts`, the
/// loop ends at the first pick that is not its row's draft: the step emits
/// nothing past it, and a sampled row costs a draw.
pub(super) fn span_picks<E>(
    k: usize,
    a: &mut ActiveSeq,
    ctx: &LogitsContext,
    drafts: Option<&[u32]>,
    mut pick: impl FnMut(usize, &mut ActiveSeq) -> Result<u32, E>,
) -> Result<Vec<u32>, E> {
    let mut picks: Vec<u32> = Vec::with_capacity(k);
    // Snapshot the matcher's history depth BEFORE speculative advances so we
    // roll back exactly the ACTUAL advances afterward. BUG#3 (2026-06-02):
    // stop/EOS and terminated tokens return true from `accept_token` WITHOUT
    // advancing the matcher, so a count of `accept_token`→true calls would
    // over-rewind. `emit_token` (run after this helper) re-advances from the
    // restored, clean state.
    let grammar_steps_before = a.grammar_state.as_ref().map(|gs| gs.num_history_steps());

    // Each pick is committed (think state, history, the grammar matcher —
    // DO NOT drop that advance: the bonus pick was once masked at position
    // 0's matcher state and desynced xgrammar on every accept) so the next
    // position is picked against serial decode's state; restored below.
    let span = crate::scheduler::emit_step::SpanShadow::begin(
        a,
        crate::scheduler::emit_step::CommitEnv::of_ctx(ctx),
        k,
    );
    let mut failed = None;
    for i in 0..k {
        let pick = match pick(i, a) {
            Ok(p) => p,
            Err(e) => {
                failed = Some(e);
                break;
            }
        };
        picks.push(pick);
        if !span.pick(a, pick, i) {
            // The pipeline masked with this matcher state, so a refusal means a
            // stale bitmask or a forced token that terminated the grammar.
            // Stop speculating; the real `accept_token` decides.
            tracing::debug!(
                pick,
                i,
                "verify_pick: grammar refused a pick; stopping here"
            );
            break;
        }
        if drafts.is_some_and(|d| d.get(i) != Some(&pick)) {
            break;
        }
    }
    span.end(a);

    // Roll back exactly the ACTUAL speculative advances (history delta) so the
    // matcher returns to its pre-call state; `emit_token` then re-advances it
    // normally. BUG#3: counting from accept_token→true calls over-rewinds when
    // a stop/EOS/terminated token (which returns true WITHOUT advancing) lands
    // in the verified span.
    if let (Some(before), Some(gs)) = (grammar_steps_before, a.grammar_state.as_mut()) {
        let advanced = gs.num_history_steps().saturating_sub(before);
        if advanced > 0 {
            gs.rollback(advanced);
        }
    }

    match failed {
        Some(e) => Err(e),
        None => Ok(picks),
    }
}
