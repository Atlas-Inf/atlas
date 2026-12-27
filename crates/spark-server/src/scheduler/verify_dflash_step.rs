// SPDX-License-Identifier: AGPL-3.0-only

//! Width-generic drafted-token verification (DFlash, MTP K>=5, and repaired GLM K2/K3).

use super::*;

mod glm_owner;
mod native_mtp;
mod split_head;
mod stats;
mod think_end;
mod tree;
pub use glm_owner::{step_verify_glm_long_batched, step_verify_glm_long_with};
pub(super) use think_end::accept_with_forced_think_end;

pub(super) use glm_owner::step_verify_glm_long_strict;

/// Width-generic γ-token verify with accept-prefix. `draft_conf` is the
/// drafter's confidence in `drafts` (`ActiveSeq::take_drafts`; empty when
/// not measured).
///
/// Routes `[last_token, drafts...]` through Atlas's width-generic target
/// verifier and finds the first index where draft ≠ verified argmax. Tokens
/// before the first mismatch are accepted; the target token at the mismatch
/// becomes the bonus token and subsequent drafts are dropped.
///
/// Remaining DFlash-specific work: sliding-window state rollback for
/// sliding-attention layers (Gemma-4-style; not used by Qwen3.6 targets).
#[allow(clippy::too_many_arguments)]
pub fn step_verify_dflash(
    model: &dyn Model,
    a: &mut ActiveSeq,
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    drafts: &[u32],
    draft_conf: &[f32],
    num_drafts: usize,
    verify_ctx: &crate::scheduler::logit_processors::LogitsContext,
    dflash_verify_raw_argmax: bool,
) {
    if model.native_mtp_enabled() && dflash_verify_raw_argmax {
        a.abort_on_engine_error("native GLM MTP cannot use the DFlash raw-argmax verifier lane");
        return;
    }
    step_verify_dflash_inner(
        model,
        a,
        sched,
        drafts,
        draft_conf,
        num_drafts,
        verify_ctx,
        dflash_verify_raw_argmax,
    );
}

#[allow(clippy::too_many_arguments)]
fn step_verify_dflash_inner(
    model: &dyn Model,
    a: &mut ActiveSeq,
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    drafts: &[u32],
    draft_conf: &[f32],
    num_drafts: usize,
    verify_ctx: &crate::scheduler::logit_processors::LogitsContext,
    dflash_verify_raw_argmax: bool,
) {
    // ATLAS_DFLASH_TREE: a lone greedy sequence verifies a draft tree.
    if tree::try_step_verify_tree(
        model,
        a,
        sched,
        num_drafts,
        verify_ctx,
        dflash_verify_raw_argmax,
    ) {
        return;
    }
    // Reject an unsupported sampled request before any worker enters the
    // verify command and waits for its verdict.
    if let Err(e) = split_head::ensure_available(model, a) {
        return a.abort_on_engine_error(format_args!("split verify admission: {e:#}"));
    }
    let _step_timer = crate::scheduler::mtp_timing::StepTimer::new(&sched.timing, a.seq.seq_len);

    if let Err(e) = model.sync_secondary() {
        tracing::error!("sync_secondary: {e:#}");
        a.engine_error = Some(format!("{e:#}"));
        a.finished = true;
        return;
    }

    // Strict structured output (`strict_spec`): the argmax-only head masks
    // rows on device, so it walks the matcher for trimmed drafts and row
    // masks. A full-logits verify masks every row in the host pick pipeline
    // instead — no walk, no upload, no `MASKED_VERIFY` width flag.
    let strict = if model.verify_logits_argmax_only() {
        match super::strict_spec::prepare(a, drafts, model.vocab_size()) {
            Ok(s) => s,
            Err(e) => return a.abort_on_engine_error(format_args!("strict verify: {e:#}")),
        }
    } else {
        None
    };
    let (drafts, draft_conf) = super::strict_spec::verified_drafts(&strict, drafts, draft_conf);

    // tokens = [last_verified, draft_0, draft_1, ..., draft_{γ-1}]
    let mut tokens = Vec::with_capacity(drafts.len() + 1);
    tokens.push(a.last_token);
    tokens.extend_from_slice(drafts);

    // EP rank 1 must execute the same K-row target forward in NCCL lockstep.
    // F5 is width-generic: K, then K tokens, followed after verification by
    // the accepted-draft count. Fixed K=2/3/4 retain their established wire
    // commands, except repaired GLM K2/K3 which needs the explicit verdict hook.
    // Strict masks are validated and uploaded before anything is sent.
    if let Err(e) = super::strict_spec::upload(model, &strict) {
        return a.abort_on_engine_error(format_args!("strict verify: {e:#}"));
    }
    if let Err(e) = model.ep_broadcast_cmd_for_seq(a.seq.slot_idx as u32, 0xFFFFFFF5) {
        tracing::error!("EP broadcast generic verify cmd: {e:#}");
        a.finished = true;
        return;
    }
    let width = super::strict_spec::width_word(tokens.len(), &strict);
    if let Err(e) = model.ep_broadcast_cmd(width) {
        tracing::error!("EP broadcast generic verify width: {e:#}");
        a.finished = true;
        return;
    }
    if let Err(e) = model.ep_broadcast_tokens(&tokens) {
        tracing::error!("EP broadcast generic verify tokens: {e:#}");
        a.finished = true;
        return;
    }
    if let Err(e) = super::strict_spec::send(model, &strict) {
        return a.abort_on_engine_error(format_args!("strict verify: {e:#}"));
    }

    // STEP-TIMING (ATLAS_DFLASH_STEP_TIMING=1): split the ~0.88s/step into
    // verify (target M=1+γ forward) vs propose (drafter forward, tail below).
    // The ledger never had this split — it guessed "FFN + double sweep". This
    // measures it. Gated so the hot path pays nothing when the env is unset.
    // Native MTP and DFlash have separate timing switches.
    let timing_env = if model.native_mtp_enabled() {
        "ATLAS_MTP_TIMING"
    } else {
        "ATLAS_DFLASH_STEP_TIMING"
    };
    let step_timing = std::env::var(timing_env).ok().as_deref() == Some("1");
    let t_verify = std::time::Instant::now();
    let verified_argmax = match model.decode_verify_dflash(&tokens, &mut a.seq, 0) {
        Ok(v) => v,
        Err(e) => {
            tracing::error!("decode_verify_dflash: {e:#}");
            a.engine_error = Some(format!("{e:#}"));
            a.finished = true;
            return;
        }
    };
    sched
        .timing
        .record(crate::scheduler::mtp_timing::Phase::VerifyForward, t_verify);
    let verify_ms = if step_timing {
        t_verify.elapsed().as_secs_f64() * 1000.0
    } else {
        0.0
    };
    a.last_token_time = Instant::now();
    verify_dflash_tail(
        model,
        a,
        sched,
        drafts,
        draft_conf,
        num_drafts,
        verify_ctx,
        dflash_verify_raw_argmax,
        &tokens,
        verified_argmax,
        step_timing,
        verify_ms,
        false,
        strict.as_ref().is_none_or(|s| !s.dead),
    );
}

/// Everything after the target forward: verdict, EP verdict word, rollback,
/// repair record, emission, commit and re-propose for ONE sequence. Shared by
/// the per-sequence verify and each owner of the owner-batched GLM verify.
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_dflash_tail(
    model: &dyn Model,
    a: &mut ActiveSeq,
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    drafts: &[u32],
    draft_conf: &[f32],
    num_drafts: usize,
    verify_ctx: &crate::scheduler::logit_processors::LogitsContext,
    dflash_verify_raw_argmax: bool,
    tokens: &[u32],
    verified_argmax: Vec<u32>,
    step_timing: bool,
    verify_ms: f64,
    defer_propose: bool,
    // False for a strict verify carrying only a dead draft (`strict_spec`):
    // it says nothing about the drafter.
    record_stats: bool,
) -> Option<usize> {
    let native_mtp = model.native_mtp_enabled();
    let raw_trace = if std::env::var("ATLAS_LIGHTNING_VERIFY_TOKEN_TRACE").as_deref() == Ok("1") {
        Some(verified_argmax.clone())
    } else {
        None
    };

    // Score the same processed rows as serial decode when requested. Plain
    // requests retain the existing raw/masked selection paths.
    let Ok(scored) = super::verify_pipeline_helper::scored::requested(
        model,
        verified_argmax.len(),
        a,
        verify_ctx,
        0,
        Some(drafts),
    ) else {
        return None;
    };
    // An argmax-only split head that can sample picks every other sequence's
    // rows through its exchange (`split_rows`): a sampled row accepts its
    // draft only while it matches the sampled pick.
    let (raw, masked) = (dflash_verify_raw_argmax, sched.levers.dflash_masked_verify);
    let split_rows = scored.is_none()
        && crate::scheduler::helpers::dflash_seq_uses_split_rows(
            raw,
            masked,
            model,
            a,
            &verified_argmax,
        );
    // An exact verify (`Model::verify_bit_exact`, `ATLAS_EXACT_VERIFY`): the
    // rows are serial decode's logits, so each is picked through serial
    // decode's pipeline against the state serial decode would hold there
    // (`exact_picks`), never the raw argmax.
    let exact = scored.is_none() && !split_rows && exact_picks(raw, model.verify_bit_exact());
    // `ATLAS_VERIFY_CANDIDATES` (single-GPU head) under an exact verify: a
    // sampled row picked from the row's candidates, exactly as from the whole
    // row (the span ends at the first rejected draft, as `exact`'s does).
    let local = scored.is_none()
        && !split_rows
        && model.verify_local_candidates()
        && a.temperature > 0.0
        && !verify_ctx.sampling.force_temp_zero
        && exact;
    let mut verified = if let Some(scored) = &scored {
        scored.tokens.clone()
    } else if local {
        match crate::scheduler::verify_pipeline_helper::split_verify_picks(
            model,
            &verified_argmax,
            drafts,
            a,
            verify_ctx,
        ) {
            Ok(picks) => picks,
            Err(e) => {
                tracing::warn!("verify candidates: {e:#}; picking whole rows");
                crate::scheduler::verify_pipeline_helper::verify_pick_prefix_with_pipeline(
                    model,
                    &verified_argmax,
                    drafts,
                    a,
                    verify_ctx,
                    0,
                )
            }
        }
    } else if exact {
        crate::scheduler::verify_pipeline_helper::verify_pick_prefix_with_pipeline(
            model,
            &verified_argmax,
            drafts,
            a,
            verify_ctx,
            0,
        )
    } else if split_rows {
        match crate::scheduler::verify_pipeline_helper::split_verify_picks(
            model,
            &verified_argmax,
            drafts,
            a,
            verify_ctx,
        ) {
            Ok(picks) => picks,
            Err(e) => {
                split_head::abort_exchange(model, a, "sampled picks", &e);
                return None;
            }
        }
    } else if crate::scheduler::helpers::dflash_seq_uses_raw_argmax(
        raw,
        masked,
        model,
        a,
        &verified_argmax,
    ) {
        verified_argmax
    } else {
        crate::scheduler::verify_pipeline_helper::verify_pick_prefix_with_pipeline(
            model,
            &verified_argmax,
            drafts,
            a,
            verify_ctx,
            0,
        )
    };

    // `decode_verify` already advanced `seq.seq_len` by `tokens.len()` and
    // pushed all γ+1 tokens into `seq.tokens`. The accept-prefix logic below
    // determines how many to keep — the rest must be rolled back so the
    // KV cache, SSM state, and emitted token sequence stay consistent.

    // Accept-prefix: drafts[i] is "accepted" iff drafts[i] == verified[i].
    // verified[i] is the target's argmax at position i (i.e. its
    // prediction for what should follow `tokens[i]`). drafts[i] was the
    // proposer's guess for the same slot. First mismatch terminates the
    // accepted prefix; verified[first_mismatch] becomes the bonus token.
    // An exhausted thinking budget may end the step early at `</think>`.
    let num_accepted = if scored.is_some() || split_rows || exact {
        // The full pipeline already enforces thinking boundaries per position.
        // Split picks enforce them with each row's shadow state; replaying the
        // raw helper would use the restored pre-span fence.
        drafts
            .iter()
            .zip(&verified)
            .take_while(|(d, v)| d == v)
            .count()
            .min(verified.len().saturating_sub(1))
    } else {
        accept_with_forced_think_end(
            a,
            verify_ctx.think_end_token,
            verify_ctx.boundary_mask.as_deref(),
            drafts,
            &mut verified,
        )
    };
    if let Some(raw) = raw_trace {
        tracing::info!(
            "LIGHTNING VERIFY TOKEN TRACE slot={} last={} drafts={:?} raw={:?} processed={:?} accepted={}",
            a.seq.slot_idx,
            a.last_token,
            drafts,
            raw,
            verified,
            num_accepted
        );
    }
    if std::env::var("ATLAS_DFLASH_VERIFY_TRACE").ok().as_deref() == Some("1") {
        let n = drafts.len().min(verified.len()).min(4);
        tracing::info!(
            "DFLASH CMP last={} drafts[0..{n}]={:?} verified[0..{n}]={:?} accepted={}",
            a.last_token,
            &drafts[..n],
            &verified[..n],
            num_accepted,
        );
    }

    let verify_lps = scored.map(|s| s.logprobs).unwrap_or_default();

    if let Err(e) = model.ep_broadcast_cmd(num_accepted as u32) {
        tracing::error!("EP broadcast generic verify result: {e:#}");
        a.finished = true;
        return None;
    }
    if record_stats {
        stats::record(
            a,
            sched,
            (drafts, draft_conf),
            &verified,
            num_accepted,
            dflash_verify_raw_argmax,
        );
    }

    // Roll back the over-extended `seq_len` and `seq.tokens`. The verify
    // advanced both by `tokens.len() = γ+1` (all γ drafts + the prefix
    // bonus slot). We keep the original prefix + `num_accepted` drafts +
    // 1 bonus position. So the post-rollback target is
    // `pre_verify_len + num_accepted + 1` — note we do NOT push the bonus
    // again via emit_token's path (emit_token only updates the user-facing
    // output buffer, not seq.tokens), so the bonus stays in seq.tokens
    // exactly where decode_verify put it.
    let pre_verify_len = a.seq.seq_len.saturating_sub(tokens.len());
    let target_seq_len = pre_verify_len + num_accepted + 1;
    let to_drop = a.seq.seq_len.saturating_sub(target_seq_len);
    if to_drop > 0 {
        a.seq.seq_len = target_seq_len;
        let pop_n = to_drop.min(a.seq.tokens.len());
        for _ in 0..pop_n {
            a.seq.tokens.pop();
        }
    }

    // EAGLE-fix (ATLAS_DFLASH_EAGLE_FIX=1): append one ctx slot per committed
    // position (rows 0..=num_accepted at N..=N+num_accepted), with the bonus
    // generator (row num_accepted) freshest. Fixes the ctx-undercount (was 1
    // slot/step regardless of num_accepted) and the EAGLE conditioning shift.
    // Sets skip_next_decode_append so the propose below does NOT re-append row 0.
    // Unified ctx commit (ATLAS_DFLASH_UNIFIED_CTX=1): ONE unconditional
    // commit at the K=gamma point — rows 0..=num_accepted at RoPE base
    // pre_verify_len. Structural replacement for dflash_eagle_kgamma_append.
    if !native_mtp {
        if sched.levers.dflash_unified_ctx {
            if let Err(e) = model.commit_ctx(&mut a.seq, num_accepted + 1, pre_verify_len) {
                tracing::error!("commit_ctx (kgamma): {e:#}");
            }
        } else {
            let eagle_fix = std::env::var("ATLAS_DFLASH_EAGLE_FIX").ok().as_deref() == Some("1");
            if eagle_fix
                && let Err(e) =
                    model.dflash_eagle_kgamma_append(&mut a.seq, num_accepted, pre_verify_len)
            {
                tracing::error!("dflash_eagle_kgamma_append: {e:#}");
            }
        }
    }

    // Item #2 (STree-style in-place verify commit). h_state is canonical:
    //  - num_accepted == k_verify (full accept): no-op (h_state already correct)
    //  - 0 < num_accepted < k_verify (partial): intermediate[total_accepted-1] → h_state
    // No checkpoint write needed — the next start_checkpoint_async syncs.
    // k_verify counts the prefix bonus position, which is verified too.
    // Committed BEFORE emission: an emit below can finish the sequence and
    // return, and `finish_sequence` then caches `seq.tokens` with the live
    // recurrent state. The worker rank has already committed these rows (it
    // acts on the verdict word above), so a head that returned first kept a
    // state that matched neither `seq.tokens` nor the other rank.
    // The rows the target verified: an owner of a batch with dead rows
    // judges fewer drafts than it verified rows.
    let k_verify = tokens.len();
    let total_accepted = num_accepted + 1; // bonus is always "accepted"
    if let Err(e) = model.commit_accepted_prefix(&mut a.seq, total_accepted, k_verify) {
        tracing::error!("commit_accepted_prefix (dflash): {e:#}");
        a.engine_error = Some(format!("{e:#}"));
        a.finished = true;
        return None;
    }

    // Emit the accepted drafts, each row checked at its own position.
    for i in 0..num_accepted {
        let lp = verify_lps.get(i).cloned();
        emit_span_row(a, drafts[i], lp, sched, i, total_accepted);
        if a.finished {
            return None;
        }
    }

    // Bonus token = verified[num_accepted] (the one that "corrected" the draft
    // at the first mismatch, or the next-prediction past the full-accept case).
    let bonus_idx = num_accepted;
    if bonus_idx < verified.len() {
        let (bonus, lp) = (verified[bonus_idx], verify_lps.get(bonus_idx).cloned());
        emit_span_row(a, bonus, lp, sched, bonus_idx, total_accepted);
        if a.finished {
            return None;
        }
        a.last_token = bonus;
    }

    crate::metrics::SPEC_DECODE_VERIFY
        .with_label_values(&[
            if dflash_verify_raw_argmax {
                "dflash"
            } else {
                "mtp"
            },
            if num_accepted == drafts.len() {
                "accept_all"
            } else {
                "accept_partial"
            },
        ])
        .inc();

    tracing::debug!(
        "K=γ verify: γ={} accepted={}/{} ({:.0}%) seq_len={}",
        drafts.len(),
        num_accepted,
        drafts.len(),
        100.0 * (num_accepted as f64) / (drafts.len() as f64),
        a.seq.seq_len,
    );

    let bonus_token_idx = total_accepted.saturating_sub(1);
    if !native_mtp::save_and_repair(
        model,
        a,
        drafts,
        num_accepted,
        pre_verify_len,
        bonus_token_idx,
    ) {
        return None;
    }

    propose_after_verify(
        model,
        a,
        sched,
        num_drafts,
        dflash_verify_raw_argmax,
        defer_propose,
        bonus_token_idx,
        (step_timing, verify_ms, tokens.len(), num_accepted),
    )
}

/// The re-propose after a verify's commit and emission (shared by the chain
/// and the tree verify): the next drafts, or `Some(width)` for an
/// owner-batched caller that proposes every owner in one pass
/// (`defer_propose`). The last argument is the step-timing switch, the
/// verify's ms, its rows and its accepted drafts, for the STEP_TIMING line.
#[allow(clippy::too_many_arguments)]
pub(super) fn propose_after_verify(
    model: &dyn Model,
    a: &mut ActiveSeq,
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    num_drafts: usize,
    dflash_verify_raw_argmax: bool,
    defer_propose: bool,
    bonus_token_idx: usize,
    (step_timing, verify_ms, k_rows, num_accepted): (bool, f64, usize, usize),
) -> Option<usize> {
    let native_mtp = model.native_mtp_enabled();
    // Re-propose for next step — unless adaptive speculation just suspended
    // this seq (no drafts → the scheduler serial-decodes it via bootstrap).
    let _mtp_grammar_mask = mtp_grammar_mask_for(a);
    let t_propose = std::time::Instant::now();
    if crate::scheduler::adaptive_spec::spec_allowed(a, sched) {
        let next_num_drafts = if dflash_verify_raw_argmax {
            num_drafts
        } else {
            a.mtp_acct.depth_drafts(
                num_drafts,
                crate::scheduler::mtp_deep_depth::DepthLevers {
                    deep: false,
                    ..sched.levers.depth()
                },
            )
        };
        // Owner-batched callers propose every owner in one drafter pass.
        if defer_propose && _mtp_grammar_mask.is_none() {
            return Some(next_num_drafts);
        }
        // ATLAS_DFLASH_COPY_SKIP_PROPOSE=1: a prompt-lookup copy replaces
        // this round's propose entirely (the drafter never runs; the copy
        // carries COPY_CONF confidences so `settle` books it as a copy
        // round). Unified ctx is required: commit_ctx above keeps the ctx
        // tail fed while proposes are skipped.
        let copied = (dflash_verify_raw_argmax
            && !native_mtp
            && sched.levers.dflash_unified_ctx
            && _mtp_grammar_mask.is_none()
            && copy_drafts::skip::propose_dflash(a, 15))
            || (!dflash_verify_raw_argmax
                && !native_mtp
                && _mtp_grammar_mask.is_none()
                && copy_drafts::skip::propose_dsv41(model, a));
        let proposal: anyhow::Result<Vec<u32>> = if copied {
            Ok(Vec::new())
        } else if model.mtp_propose_batch_min() == 1 && _mtp_grammar_mask.is_none() {
            let one_token = [a.last_token];
            let one_position = [a.seq.seq_len];
            let one_stash = [bonus_token_idx];
            let mut one_seq = [&mut a.seq];
            match model.run_mtp_propose_batched(
                &one_token,
                &one_position,
                &one_stash,
                next_num_drafts,
                &mut one_seq,
                0,
                None,
                // B1 arm is entered only when this seq's mask is None.
                None,
            ) {
                Ok(Some(mut all)) if all.len() == 1 => Ok(all.remove(0)),
                Ok(Some(all)) => Err(anyhow::anyhow!(
                    "DFlash B1 parity proposer returned {} sequence rows",
                    all.len()
                )),
                Ok(None) => Err(anyhow::anyhow!("DFlash B1 parity proposer declined")),
                Err(error) => Err(error),
            }
        } else {
            model.run_mtp_propose_multi(
                a.last_token,
                a.seq.seq_len,
                next_num_drafts,
                &mut a.seq,
                0,
                _mtp_grammar_mask.as_deref(),
            )
        };
        match proposal {
            // A copy already installed this round's drafts (skip-propose);
            // its COPY_CONF confidences must survive to `settle`.
            Ok(_) if copied => {}
            Ok(mut d) if !d.is_empty() => {
                if !dflash_verify_raw_argmax && !native_mtp && _mtp_grammar_mask.is_none() {
                    copy_drafts::skip::graft_tail_dsv41(model, a, &mut d, next_num_drafts.min(15));
                }
                a.set_proposed_drafts(d);
            }
            Ok(_) => {
                if native_mtp {
                    a.abort_on_engine_error("native GLM MTP re-propose returned no drafts");
                    return None;
                }
                // Lightning product fail-closed boundary: an empty
                // re-propose is an admission violation, not a silent
                // serial-decode fallback on the next bootstrap.
                crate::scheduler::helpers::handle_dspark_repropose_failure(
                    model,
                    a,
                    crate::scheduler::helpers::ProposalOutcome::Empty,
                );
                if spark_model::speculative::glm_repair_policy::enabled() {
                    a.finished = true;
                }
            }
            Err(e) => {
                if native_mtp {
                    a.abort_on_engine_error(format_args!(
                        "native GLM MTP re-propose failed: {e:#}"
                    ));
                    return None;
                }
                tracing::error!("run_mtp_propose_multi (dflash): {e:#}");
                crate::scheduler::helpers::handle_dspark_repropose_failure(
                    model,
                    a,
                    crate::scheduler::helpers::ProposalOutcome::Error,
                );
                if spark_model::speculative::glm_repair_policy::enabled() {
                    a.finished = true;
                }
            }
        }
    }
    sched
        .timing
        .record(crate::scheduler::mtp_timing::Phase::Propose, t_propose);
    if step_timing {
        let propose_ms = t_propose.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            "{} STEP_TIMING: verify={:.1}ms propose={:.1}ms (K={}, accepted={})",
            if native_mtp { "MTP" } else { "DFLASH" },
            verify_ms,
            propose_ms,
            k_rows,
            num_accepted,
        );
    }
    None
}

/// Whether a DFlash verify (`raw_lane`: `--dflash`'s raw-argmax lane) picks
/// its rows through the per-position pipeline instead: under an exact verify
/// (`Model::verify_bit_exact`), whose rows are serial decode's logits.
///
/// The raw argmax skips every stateful stage serial decode runs per token.
/// [`accept_with_forced_think_end`] only honours a `</think>` armed before the
/// step, so a block crossing the thinking budget, completing F2's confidence
/// streak or tripping the think-loop watchdog accepted past the point serial
/// decode closes the reasoning. The pipeline picks row `i` against the state
/// after committing rows `0..i` (`emit_step::SpanShadow`, MTP's verify):
/// budget, F2, watchdog, sentence deferral, fences, penalties, bias, grammar,
/// the min_tokens ban, content-loop steers, and the request's sampling at
/// T>0 (each row drawn from its processed logits, seeded by position), with
/// each stage's effect applied once per committed token (`PickEffects`).
/// Off the exact verify the raw-argmax lane is unchanged.
pub(super) fn exact_picks(raw_lane: bool, verify_bit_exact: bool) -> bool {
    raw_lane && verify_bit_exact
}

#[cfg(test)]
mod exact_pick_tests;
#[cfg(test)]
mod masked_path_tests;
