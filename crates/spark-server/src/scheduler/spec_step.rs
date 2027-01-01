// SPDX-License-Identifier: AGPL-3.0-only

//! Self-speculative + NGram speculative decoding step + grammar helpers.

use super::*;

pub(in crate::scheduler) mod admission;

/// Self-speculative step: draft via layer-skipping, verify with full model.
/// Combines bootstrap + verify in one step (no pipeline).
///
/// `verify_ctx` is plumbed into the verify-time argmax replacement so
/// each verify position runs through the full 8-stage pre-sample
/// pipeline instead of falling through unmasked. See
/// `verify_pipeline_helper` for the rationale.
pub fn step_self_spec(
    model: &dyn Model,
    active: &mut [ActiveSeq],
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    num_drafts: usize,
    verify_ctx: &crate::scheduler::logit_processors::LogitsContext,
) {
    let a = &mut active[0];

    // 1. Full-model decode to get token_0
    if let Err(e) = model.ep_broadcast_cmd_for_seq(a.seq.slot_idx as u32, a.last_token) {
        tracing::error!("EP broadcast self-spec token: {e:#}");
        a.engine_error = Some(format!("{e:#}"));
        a.finished = true;
        return;
    }
    let logits = match model.decode(a.last_token, &mut a.seq, 0) {
        Ok(l) => l,
        Err(e) => {
            tracing::error!("self-spec decode error: {e:#}");
            a.engine_error = Some(format!("{e:#}"));
            a.finished = true;
            return;
        }
    };
    // Picked as plain decode picks it, with the request's sampling settings.
    let token_0 =
        match crate::scheduler::fast_greedy::pick_row_scored(model, logits, a, verify_ctx, None) {
            Ok((t, _)) => t,
            Err(e) => {
                tracing::error!("self-spec sample error: {e:#}");
                a.engine_error = Some(format!("{e:#}"));
                a.finished = true;
                return;
            }
        };

    // 2. Draft phase: layer-skipping for cheap predictions
    let seq_len_before_draft = a.seq.seq_len;
    let tokens_before_draft = a.seq.tokens.len();

    let mut draft_tokens = Vec::with_capacity(num_drafts);
    let mut draft_token = token_0;
    for _ in 0..num_drafts {
        let logits = match model.decode_draft(draft_token, &mut a.seq, 0) {
            Ok(l) => l,
            Err(e) => {
                tracing::error!("self-spec draft error: {e:#}");
                break;
            }
        };
        draft_token = match model.argmax_on_device(logits, 0) {
            Ok(t) => t,
            Err(e) => {
                tracing::error!("self-spec draft argmax error: {e:#}");
                break;
            }
        };
        draft_tokens.push(draft_token);
    }

    // 3. Rewind to pre-draft state (SSM unchanged since we skipped SSM layers)
    a.seq.seq_len = seq_len_before_draft;
    a.seq.tokens.truncate(tokens_before_draft);

    // Emitted before the verify, whose rows are picked after it.
    emit_token(a, token_0, None, sched);
    if a.finished {
        return;
    }
    if draft_tokens.is_empty() {
        a.last_token = token_0;
        return;
    }

    // 4. Checkpoint SSM states before verification
    if let Err(e) = model.checkpoint_ssm_states(&mut a.seq) {
        tracing::error!("self-spec checkpoint: {e:#}");
        a.engine_error = Some(format!("{e:#}"));
        a.finished = true;
        return;
    }
    let seq_len_before_verify = a.seq.seq_len;

    // 5. Verify: run full model on [token_0, d1, ..., dK]
    let mut verify_tokens = vec![token_0];
    verify_tokens.extend_from_slice(&draft_tokens);

    let verified_argmax = match model.decode_verify(&verify_tokens, &mut a.seq, 0) {
        Ok(v) => v,
        Err(e) => {
            tracing::error!("self-spec verify error: {e:#}");
            a.engine_error = Some(format!("{e:#}"));
            a.finished = true;
            return;
        }
    };

    // Phase C-2 (2026-05-24): replay the pre-sample
    // logits-processor pipeline per verify position. `decode_verify`
    // wrote `[verify_tokens.len(), vocab]` BF16 into `logits_buffer`;
    // the helper copies it D2H and applies the same 8-stage pipeline
    // used in the non-MTP path. Falls back to the raw argmax on D2H
    // failure (see helper).
    let verified = crate::scheduler::verify_pipeline_helper::verify_pick_all_with_pipeline(
        model,
        &verified_argmax,
        a,
        verify_ctx,
        0,
    );

    // 6. Compare draft vs verified, count acceptances
    let n_drafts = draft_tokens.len();
    let mut num_accepted = 0;

    for i in 0..n_drafts {
        if draft_tokens[i] == verified[i] {
            emit_accepted_token(a, draft_tokens[i], sched);
            if a.finished {
                return;
            }
            num_accepted += 1;
        } else {
            emit_token(a, verified[i], None, sched);
            if a.finished {
                return;
            }
            a.last_token = verified[i];
            break;
        }
    }

    if num_accepted == n_drafts && n_drafts > 0 {
        emit_token(a, verified[n_drafts], None, sched);
        if !a.finished {
            a.last_token = verified[n_drafts];
        }
    } else if num_accepted < n_drafts {
        // Already set a.last_token above in the break
    } else {
        a.last_token = token_0;
    }

    // 7. Rollback extra verify tokens
    // tokens_added = token_0 (always kept) + accepted drafts
    let tokens_added = 1 + num_accepted;
    let expected_seq_len = seq_len_before_verify + tokens_added;

    if a.seq.seq_len > expected_seq_len {
        let extra = a.seq.seq_len - expected_seq_len;
        for _ in 0..extra {
            a.seq.seq_len -= 1;
            a.seq.tokens.pop();
        }
        // +1 because token_0 is always accepted in the verify batch
        if let Err(e) = model.rollback_ssm_states(&mut a.seq, num_accepted + 1) {
            // The live state still holds the rejected drafts.
            tracing::error!("self-spec rollback: {e:#}");
            a.abort_on_engine_error(&e);
        }
    }
}

// The n-gram lane lives in its own file: it is ~275 lines and shares
// nothing with the self-speculative step above. Split for the file cap.
// Only the entry point is re-exported — `step_ngram_verify` is called by
// `step_ngram` and by nothing else.
#[path = "spec_step/ngram.rs"]
mod ngram;
#[cfg(test)]
#[path = "spec_step/self_spec_tests.rs"]
mod self_spec_tests;
pub use ngram::step_ngram;

/// Fill the XGrammar bitmask for the current matcher position and clone it
/// into an owned `Vec<i32>` the caller can pass into MTP draft sampling.
///
/// Returns `None` when grammar is inactive, the sequence is currently inside
/// a `<think>` span (matcher is paused), the grammar has already terminated,
/// or `fill_bitmask` reported no constraint. In all those cases MTP should
/// fall back to its unconstrained GPU-argmax path.
///
/// The owned copy is small (~ceil(vocab/32)*4 bytes, ~32KB for 100k vocab)
/// and is necessary because the matcher is borrowed mutably by the scheduler
/// between `fill_bitmask` and the subsequent `accept_token` calls inside
/// `emit_token`, while the MTP propose call borrows the model immutably —
/// cloning sidesteps the lifetime overlap.
pub fn mtp_grammar_mask_for(a: &mut ActiveSeq) -> Option<Vec<i32>> {
    // A strict grammar speculating (`strict_spec`) drafts unmasked: a drafter
    // mask would cost the propose its graph and its rank split, and the
    // verify trims any draft the grammar refuses.
    if a.inside_thinking || a.strict_grammar() {
        return None;
    }
    let gs = a.grammar_state.as_mut()?;
    if gs.is_terminated() {
        return None;
    }
    if !gs.fill_bitmask() {
        return None;
    }
    Some(gs.bitmask_data().to_vec())
}

/// Per-sequence pos+1 masks for a propose group (#102): same
/// `mtp_grammar_mask_for` semantics mapped over the given sequence indexes.
/// All-`None` is the grammarless fast path; callers pass it straight through
/// to `run_mtp_propose_batched`.
pub fn mtp_grammar_masks_for(
    batch: &mut [&mut crate::scheduler::ActiveSeq],
    idx: &[usize],
) -> Vec<Option<Vec<i32>>> {
    idx.iter()
        .map(|&i| mtp_grammar_mask_for(batch[i]))
        .collect()
}

/// BUG#4 clamp, complete fix (2026-07-09): when a grammar is active, propose
/// only ONE draft. `run_mtp_propose_multi` masks every draft position with
/// the SAME position-0 bitmask snapshot (`mtp_head` warns "mask held fixed
/// across draft positions"), so draft\[1..\] is drafted against a stale mask —
/// grammar-illegal continuations get proposed, truncated at the boundary
/// (`truncate_drafts_at_grammar_boundary`), and acceptance collapses. The
/// original BUG#4 fix (2026-06-02) applied this clamp only in the Phase-A
/// bootstrap (`mtp_step.rs`); the five verify-path re-propose sites
/// (`verify_k2_step`, `verify_k3_step`) kept passing raw `num_drafts`, which
/// is why the warning spammed on every step after the first during grammar-
/// constrained tool calls (live opencode 42.5k session, 2026-07-09). SSOT
/// for all six propose sites — semantics identical to the bootstrap clamp
/// (`grammar_state.is_some()`). No-op when grammar is inactive: full K kept.
pub fn effective_drafts_under_grammar(a: &ActiveSeq, num_drafts: usize) -> usize {
    // A strict grammar speculating (`strict_spec::enabled`, the only way it
    // reaches a propose) keeps full width: its verify masks every row.
    if a.grammar_state.is_some() && !a.strict_grammar() {
        1
    } else {
        num_drafts
    }
}

/// Truncate a draft list at the first token the grammar would
/// reject *if it were the next emitted token at that draft position*.
///
/// Required for K=3+ MTP paths where `run_mtp_propose_multi` uses a
/// SINGLE bitmask snapshot (taken at the start of propose) for all N
/// drafts. The mask correctly constrains `drafts[0]` but does not
/// reflect the post-`drafts[0]` grammar state — so `drafts[1]` may
/// cross a structural boundary (e.g. `drafts[0] = </function>`
/// closing a tool body, then `drafts[1] = <parameter=` which is
/// invalid in the outer free-text grammar state).
///
/// Without this guard, the spec verifier accepts the cross-boundary
/// span (the model's actual sample matches whatever the in-tool
/// distribution happened to produce), `emit_token` advances the
/// grammar past `</function>`, and the next `accept_token` for
/// `drafts[1]` returns false silently — the token is already in
/// `output_tokens`, but the grammar is desync'd from the output
/// stream. Subsequent bitmasks are wrong.
///
/// Reference: arXiv:2512.15834 ("Speculative Tool Calls"). The
/// canonical fix is to re-run the grammar mask from a fresh outer
/// state for each draft; we approximate cheaply by simulating
/// `accept_token` per draft and truncating at the first rejection,
/// rolling the state back when done. The verifier then accepts at
/// most the validated prefix.
///
/// Returns the number of drafts that pass grammar validation.
/// Mutates `gs` transiently but restores it via `rollback`. K=2
/// (num_drafts=1) callers can skip this — a single draft uses its
/// own up-to-date mask.
pub fn truncate_drafts_at_grammar_boundary(gs: &mut GrammarState, drafts: &[u32]) -> usize {
    if drafts.len() < 2 || gs.is_terminated() {
        return drafts.len();
    }
    // BUG#3 (2026-06-02): roll back ACTUAL matcher advances (history delta), not
    // the `accepted` tally. `accept_token` returns true for stop/EOS tokens and
    // in the terminated state WITHOUT advancing the matcher; counting rollback
    // from `accepted` over-rewinds when such a token is in the draft span
    // (corrupt state / rollback panic). `accepted` still drives truncation.
    let steps_before = gs.num_history_steps();
    let mut accepted = 0usize;
    for &tok in drafts {
        if !gs.accept_token(tok) {
            break;
        }
        accepted += 1;
    }
    let advanced = gs.num_history_steps().saturating_sub(steps_before);
    if advanced > 0 {
        gs.rollback(advanced);
    }
    if accepted < drafts.len() {
        tracing::warn!(
            kept = accepted,
            dropped = drafts.len() - accepted,
            "spec-decode boundary: truncated drafts crossing grammar transition"
        );
    }
    accepted
}
