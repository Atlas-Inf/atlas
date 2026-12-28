// SPDX-License-Identifier: AGPL-3.0-only

//! K=2 verify step.

use super::*;

// The AtomicU64 counters that lived here are now `SchedCtx::stats`
// (`scheduler::spec_stats::SpecStats`), so a run's acceptance rate describes
// the model that produced it rather than blending two across a swap.

// Periodic ACCEPT/REJECT summary counters (P4, 2026-05-24).
// Replaces the earlier `is_multiple_of(50)` per-step gate which hid
// accept events behind seq_len happenstance. We now log a single
// summary line every K2_SUMMARY_PERIOD verify steps and reset.
// Atomics are fine: scheduler runs on a single thread today, but
// future multi-scheduler builds remain race-free.
const K2_SUMMARY_PERIOD: u64 = 100;

#[inline]
fn k2_record_outcome(
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    accepted: bool,
    seq_len: usize,
) {
    let counter = if accepted {
        &sched.stats.k2_accepts
    } else {
        &sched.stats.k2_rejects
    };
    counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let total = sched
        .stats
        .k2_accepts
        .load(std::sync::atomic::Ordering::Relaxed)
        + sched
            .stats
            .k2_rejects
            .load(std::sync::atomic::Ordering::Relaxed);
    if total >= K2_SUMMARY_PERIOD {
        let accepts = sched
            .stats
            .k2_accepts
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let rejects = sched
            .stats
            .k2_rejects
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        let total = (accepts + rejects).max(1);
        let pct = 100.0 * (accepts as f64) / (total as f64);
        // A6 (2026-05-26): MTP K=2 acceptance rate as a free drift
        // gauge. The HF z-lab/Qwen3.6-27B-DFlash#2 report and our own
        // research3_spec_verify finding show that FP8 Qwen3.6 with
        // sustained <30% MTP accept indicates the target model's
        // logits have entered the "confidently wrong" attractor — the
        // exact failure mode driving the opencode multi-turn drift.
        // For now we just WARN to surface the signal in production
        // logs; a future Tier-B refinement adds per-sequence state +
        // `finish_reason="drift_detected"` to actually terminate the
        // response when the gauge trips.
        const DRIFT_THRESHOLD_PCT: f64 = 30.0;
        if pct < DRIFT_THRESHOLD_PCT && total >= K2_SUMMARY_PERIOD {
            tracing::warn!(
                "K2 drift gauge: accept rate {pct:.1}% < {DRIFT_THRESHOLD_PCT}% over last {total} steps (seq_len={seq_len}). Model logits likely in 'confidently wrong' attractor."
            );
        } else {
            tracing::info!(
                "K2 summary: {accepts} accept / {rejects} reject in last {total} steps ({pct:.1}% accept) seq_len={seq_len}"
            );
        }
    }
}

/// K=2 verify: [last_token, draft] → [v0, v1]. Two outcomes: ACCEPT or REJECT.
///
/// `verify_ctx` carries tokenizer special-token IDs the pre-sample
/// pipeline needs. Each verify position's logits are now copied D2H
/// and run through the same 8-stage processor pipeline used by the
/// non-MTP path — the fix for MTP-emitted tokens bypassing mid-word
/// defer, post-close mask, forced think-end, grammar bitmask, etc.
/// See `verify_pipeline_helper` for the root-cause writeup.
pub fn step_verify_k2(
    model: &dyn Model,
    a: &mut ActiveSeq,
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    drafts: &[u32],
    num_drafts: usize,
    verify_ctx: &crate::scheduler::logit_processors::LogitsContext,
    dflash_verify_raw_argmax: bool,
) {
    use crate::scheduler::mtp_timing::Phase;
    let native_mtp = model.native_mtp_enabled();
    let t_step = Instant::now();
    let t_sync = Instant::now();
    if let Err(e) = model.sync_secondary() {
        tracing::error!("sync_secondary: {e:#}");
        a.engine_error = Some(format!("{e:#}"));
        a.finished = true;
        return;
    }
    sched.timing.record(Phase::SyncSecondary, t_sync);
    let sync_us = t_sync.elapsed().as_micros();

    // EP: broadcast verify K=2 command + tokens so worker runs decode_verify_graphed in lockstep.
    let t_ep = Instant::now();
    let tokens_k2 = [a.last_token, drafts[0]];
    if let Err(e) = model.ep_broadcast_cmd_for_seq(a.seq.slot_idx as u32, 0xFFFFFFF2) {
        tracing::error!("EP broadcast verify_k2 cmd: {e:#}");
        a.engine_error = Some(format!("{e:#}"));
        a.finished = true;
        return;
    }
    for &t in &tokens_k2 {
        if let Err(e) = model.ep_broadcast_cmd(t) {
            tracing::error!("EP broadcast verify_k2 token: {e:#}");
            a.engine_error = Some(format!("{e:#}"));
            a.finished = true;
            return;
        }
    }

    sched.timing.record(Phase::EpBroadcast, t_ep);
    let ep_us = t_ep.elapsed().as_micros();

    let t_verify = Instant::now();
    // Fused single-sweep path: DFlash only AND single-rank only. Under EP
    // (multi-rank) the worker ranks dispatch `decode_verify_graphed` on the
    // broadcast cmd above, so the master MUST run the same method to stay in
    // NCCL lockstep — the fused forward is not EP-coherent. The MTP path
    // (non-raw-argmax) also stays on the legacy graphed verify unchanged.
    let result_vec: Vec<u32> = if dflash_verify_raw_argmax && !model.is_ep() {
        // Fused path: single M=2 forward, DFlash hidden captured at row 0.
        match model.decode_and_verify_fused(&tokens_k2, &mut a.seq, 0) {
            Ok(r) => r,
            Err(e) => {
                tracing::error!("decode_and_verify_fused (k2): {e:#}");
                a.engine_error = Some(format!("{e:#}"));
                a.finished = true;
                return;
            }
        }
    } else {
        match model.decode_verify_graphed(&tokens_k2, &mut a.seq, 0) {
            Ok(r) => r.to_vec(),
            Err(e) => {
                tracing::error!("decode_verify_graphed: {e:#}");
                a.engine_error = Some(format!("{e:#}"));
                a.finished = true;
                return;
            }
        }
    };
    sched.timing.record(Phase::VerifyForward, t_verify);
    let verify_us = t_verify.elapsed().as_micros();
    a.last_token_time = Instant::now();
    let (v0_argmax, v1_argmax) = (result_vec[0], result_vec[1]);

    let Ok(scored) =
        super::verify_pipeline_helper::scored::requested(model, 2, a, verify_ctx, 0, None)
    else {
        return;
    };
    let (v0, v1) = if let Some(s) = &scored {
        (
            s.tokens.first().copied().unwrap_or(v0_argmax),
            s.tokens.get(1).copied().unwrap_or(v1_argmax),
        )
    } else if crate::scheduler::helpers::dflash_seq_uses_raw_argmax(
        dflash_verify_raw_argmax,
        sched.levers.dflash_masked_verify,
        model,
        a,
        &[v0_argmax, v1_argmax],
    ) {
        // DFlash drafter proposes on raw argmax; verify on the SAME (GOLD) basis.
        (v0_argmax, v1_argmax)
    } else {
        // MTP path: full pre-sample pipeline (rep_pen + DRY) unchanged.
        // Phase C-2 (2026-05-24): apply the logits-processor pipeline to each
        // verify position so MTP-emitted tokens see the same masks as non-MTP.
        let processed = crate::scheduler::verify_pipeline_helper::verify_pick_prefix_with_pipeline(
            model,
            &[v0_argmax, v1_argmax],
            drafts,
            a,
            verify_ctx,
            0,
        );
        (
            processed.first().copied().unwrap_or(v0_argmax),
            processed.get(1).copied().unwrap_or(v1_argmax),
        )
    };
    let accepted = drafts[0] == v0;
    // A copy round (`copy_drafts::mtp`) says nothing about the head.
    let copied = crate::scheduler::copy_drafts::mtp::settle(a, 1, usize::from(accepted));
    if !dflash_verify_raw_argmax && !copied {
        a.mtp_acct
            .record_depth_verify(1, usize::from(accepted), num_drafts, sched.levers.depth());
    }
    // The next propose's depth (`ATLAS_MTP_SINGLE_DEPTH_ADAPT`); `num_drafts`
    // itself when the lever is off.
    let next_drafts = a.mtp_acct.depth_drafts(num_drafts, sched.levers.depth());

    let verify_lps = scored.map(|s| s.logprobs).unwrap_or_default();

    // EP: always broadcast accept/reject to worker (prevents deadlock on EOS).
    if let Err(e) = model.ep_broadcast_cmd(accepted as u32) {
        tracing::error!("EP broadcast verify_k2 result: {e:#}");
        a.engine_error = Some(format!("{e:#}"));
        a.finished = true;
        return;
    }

    // EASD scaffolding (A.2): track baseline accept rate to decide
    // whether activating entropy-aware-spec-decode (per-step D2H of
    // verify logits + entropy threshold per arXiv:2512.23765) is
    // worth its overhead. Baseline acceptance is the prerequisite
    // signal — high accept rate means EASD has little to gain.
    crate::metrics::SPEC_DECODE_VERIFY
        .with_label_values(&["2", if accepted { "accept" } else { "reject" }])
        .inc();

    if accepted {
        // ── ACCEPTED ──
        // Item #2 (STree-style in-place K=2 verify commit). Full accept
        // (num_accepted=k=2): the verify kernel already wrote the canonical
        // h_state, so the commit is a no-op, except with KDA records, where
        // it folds the rows in. Committed before emission for that case: an
        // emit that finishes the sequence returns (see `verify_dflash_tail`).
        let t_commit = Instant::now();
        if let Err(e) = model.commit_accepted_prefix(&mut a.seq, 2, 2) {
            // An SSM-state commit error means the recurrent state is no longer
            // trustworthy for this sequence. Continuing would emit
            // coherent-looking tokens from poisoned state; terminate instead.
            tracing::error!("commit_accepted_prefix (accept): {e:#}");
            a.engine_error = Some(format!("{e:#}"));
            a.finished = true;
            return;
        }
        sched.timing.record(Phase::Commit, t_commit);

        emit_span_row(a, drafts[0], verify_lps.first().cloned(), sched, 0, 2);
        if !a.finished {
            emit_span_row(a, v1, verify_lps.get(1).cloned(), sched, 1, 2);
        }
        if a.finished {
            return;
        }
        a.last_token = v1;

        // EAGLE-fix (ATLAS_DFLASH_EAGLE_FIX=1, K=2 accept only): append row 0 @ N
        // then row 1 @ N+1 BEFORE propose so forward_block conditions on row 1
        // (the hidden that generated bonus). This also sets the proposer's
        // skip-flag so propose does NOT re-append row 0.
        let eagle_fix =
            !native_mtp && std::env::var("ATLAS_DFLASH_EAGLE_FIX").ok().as_deref() == Some("1");
        if eagle_fix && let Err(e) = model.dflash_eagle_accept_append(&mut a.seq) {
            tracing::error!("dflash_eagle_accept_append: {e:#}");
        }
        let t_save = Instant::now();
        // Same row, the other input shape: a drafter reading the PRE-mixer
        // stream highway needs row 1 staged into row 0, or it proposes from
        // the first verify row instead of the accepted one.
        // Ported from Enntity/atlas 166e2b1 (AGPL-3.0-only).
        super::verify_k4_verdict::stage_absorb(model, a, 0, &drafts[..1]);
        if let Err(e) = model.select_mtp_stream_row(1) {
            tracing::error!("select_mtp_stream_row(1): {e:#}");
            if native_mtp {
                a.abort_on_engine_error(format_args!(
                    "native GLM MTP stream-row selection failed: {e:#}"
                ));
                return;
            }
        }
        if let Err(e) = model.save_hidden_for_mtp(1, 0) {
            tracing::error!("save_hidden_for_mtp(1): {e:#}");
            if native_mtp {
                a.abort_on_engine_error(format_args!(
                    "native GLM MTP hidden staging failed: {e:#}"
                ));
            }
            return;
        }
        sched.timing.record(Phase::SaveHidden, t_save);
        let t_trim = Instant::now();
        if let Err(e) = crate::scheduler::copy_drafts::mtp::trim_proposer(model, a, 1) {
            tracing::error!("trim_proposer_state: {e:#}");
            if native_mtp {
                a.abort_on_engine_error(format_args!(
                    "native GLM MTP private-state trim failed: {e:#}"
                ));
                return;
            }
        }
        sched.timing.record(Phase::TrimProposer, t_trim);
        // Native GLM keeps the row for the verified input pair, then repairs
        // the accepted-draft pair from verify row 0 before the next propose.
        // Other proposer families receive the trait's no-op default.
        if let Err(e) =
            model.repair_mtp_after_verify(drafts[0], a.seq.seq_len.saturating_sub(1), &mut a.seq, 0)
        {
            tracing::error!("repair_mtp_after_verify: {e:#}");
            a.engine_error = Some(format!("{e:#}"));
            a.finished = true;
            return;
        }
        let t_mask = Instant::now();
        let _mtp_grammar_mask = mtp_grammar_mask_for(a);
        sched.timing.record(Phase::ProposeMask, t_mask);
        let t_propose = Instant::now();
        // A copy (`ATLAS_QWEN_COPY_DRAFTS`) drafts in place of the head.
        if !crate::scheduler::copy_drafts::mtp::propose(model, sched, a, num_drafts) {
            match model.run_mtp_propose_multi(
                v1,
                a.seq.seq_len,
                crate::scheduler::spec_step::effective_drafts_under_grammar(a, next_drafts),
                &mut a.seq,
                0,
                _mtp_grammar_mask.as_deref(),
            ) {
                Ok(d) if !d.is_empty() => a.pending_drafts = d,
                Ok(_) => {
                    if native_mtp {
                        a.abort_on_engine_error("native GLM MTP re-propose returned no drafts");
                        return;
                    }
                }
                Err(e) => {
                    if native_mtp {
                        a.abort_on_engine_error(format_args!(
                            "native GLM MTP re-propose failed: {e:#}"
                        ));
                        return;
                    }
                    tracing::error!("run_mtp_propose_multi: {e:#}");
                }
            }
        }
        sched.timing.record(Phase::Propose, t_propose);
        let propose_us = t_propose.elapsed().as_micros();
        // Per-step ACCEPT trace at debug — fires every step during
        // spec-decode. Power-user diagnostics:
        // `RUST_LOG=spark::scheduler::verify_k2_step=debug`. The
        // summary line emitted by `k2_record_outcome` is the
        // production signal.
        tracing::debug!(
            "K2 ACCEPT: ep={ep_us}μs sync={sync_us}μs verify={verify_us}μs propose={propose_us}μs seq_len={}",
            a.seq.seq_len
        );
        k2_record_outcome(sched, true, a.seq.seq_len);
        // #155 iter3: block-aligned Marconi checkpoint (live SSM state is
        // canonical post-commit). Fires only at interval boundaries.
        let t_marconi = Instant::now();
        model.decode_marconi_checkpoint(&mut a.seq);
        sched.timing.record(Phase::MarconiCkpt, t_marconi);
        mtp_timing::step_done(&sched.timing, t_step, a.seq.seq_len);
    } else {
        // ── REJECTED ──
        a.seq.seq_len -= 1;
        a.seq.tokens.pop();

        let t_trim = Instant::now();
        if let Err(e) = crate::scheduler::copy_drafts::mtp::trim_proposer(model, a, 0) {
            tracing::error!("trim_proposer_state: {e:#}");
            if native_mtp {
                a.abort_on_engine_error(format_args!(
                    "native GLM MTP private-state trim failed: {e:#}"
                ));
                return;
            }
        }
        sched.timing.record(Phase::TrimProposer, t_trim);
        // Item #2 (STree-style in-place K=2 verify commit). K=2 reject means
        // num_accepted=1 (last_token is always accepted): the in-place
        // commit rewinds live h_state to intermediate[0] (state after the
        // accepted token). Verify draft state is discarded.
        let t_commit = Instant::now();
        if let Err(e) = model.commit_accepted_prefix(&mut a.seq, 1, 2) {
            tracing::error!("commit_accepted_prefix (reject): {e:#}");
            a.engine_error = Some(format!("{e:#}"));
            a.finished = true;
            return;
        }
        sched.timing.record(Phase::Commit, t_commit);

        emit_token(a, v0, verify_lps.first().cloned(), sched);
        if a.finished {
            return;
        }
        a.last_token = v0;

        let t_save = Instant::now();
        // Same row, the other input shape: a drafter reading the PRE-mixer
        // stream highway needs row 0 staged into row 0, or it proposes from
        // the first verify row instead of the accepted one.
        if let Err(e) = model.select_mtp_stream_row(0) {
            tracing::error!("select_mtp_stream_row(0): {e:#}");
            if native_mtp {
                a.abort_on_engine_error(format_args!(
                    "native GLM MTP stream-row selection failed: {e:#}"
                ));
                return;
            }
        }
        if let Err(e) = model.save_hidden_for_mtp(0, 0) {
            tracing::error!("save_hidden_for_mtp(0): {e:#}");
            if native_mtp {
                a.abort_on_engine_error(format_args!(
                    "native GLM MTP hidden staging failed: {e:#}"
                ));
            }
            return;
        }
        sched.timing.record(Phase::SaveHidden, t_save);
        let t_mask = Instant::now();
        let _mtp_grammar_mask = mtp_grammar_mask_for(a);
        sched.timing.record(Phase::ProposeMask, t_mask);
        let t_propose = Instant::now();
        // A copy (`ATLAS_QWEN_COPY_DRAFTS`) drafts in place of the head.
        if !crate::scheduler::copy_drafts::mtp::propose(model, sched, a, num_drafts) {
            match model.run_mtp_propose_multi(
                v0,
                a.seq.seq_len,
                crate::scheduler::spec_step::effective_drafts_under_grammar(a, next_drafts),
                &mut a.seq,
                0,
                _mtp_grammar_mask.as_deref(),
            ) {
                Ok(d) if !d.is_empty() => a.pending_drafts = d,
                Ok(_) => {
                    if native_mtp {
                        a.abort_on_engine_error("native GLM MTP re-propose returned no drafts");
                        return;
                    }
                }
                Err(e) => {
                    if native_mtp {
                        a.abort_on_engine_error(format_args!(
                            "native GLM MTP re-propose failed: {e:#}"
                        ));
                        return;
                    }
                    tracing::error!("run_mtp_propose_multi: {e:#}");
                }
            }
        }
        sched.timing.record(Phase::Propose, t_propose);
        let propose_us = t_propose.elapsed().as_micros();
        let new_draft = a.pending_drafts.first().copied().unwrap_or(0);
        // REJECT log demoted from `info!` to `debug!` to match the
        // ACCEPT path. Rejection is informative when investigating
        // draft quality but spams Docker logs at production load.
        // Periodic accept-rate summary lives in `k2_record_outcome`.
        tracing::debug!(
            "K2 REJECT: ep={ep_us}μs sync={sync_us}μs verify={verify_us}μs propose={propose_us}μs seq_len={} last_tok={} prev_draft={} v0_verified={} new_draft={}",
            a.seq.seq_len,
            a.last_token,
            drafts[0],
            v0,
            new_draft,
        );
        k2_record_outcome(sched, false, a.seq.seq_len);
        // #155 iter3: block-aligned Marconi checkpoint (live SSM state is
        // canonical post-commit). Fires only at interval boundaries.
        let t_marconi = Instant::now();
        model.decode_marconi_checkpoint(&mut a.seq);
        sched.timing.record(Phase::MarconiCkpt, t_marconi);
        mtp_timing::step_done(&sched.timing, t_step, a.seq.seq_len);
    }
}
