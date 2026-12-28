// SPDX-License-Identifier: AGPL-3.0-only

//! The batched-verify plan of one MTP step: which sequences ride the ONE
//! batched forward, and at how many rows each.
//!
//! A step used to split the batch three ways. Sequences holding exactly the
//! ladder depth of drafts shared one batched verify; a sequence the drafter's
//! confidence stop left with fewer took a per-sequence verify forward of its
//! own; and a sequence holding none (just admitted, or its propose skipped)
//! took a separate bootstrap decode forward. At C=8 with the confidence stop
//! armed that is several weight passes a step, and the throughput gate,
//! measuring them against a single batched decode, parked the batch in serial
//! decode for most steps.
//!
//! Now every verify-ready sequence the batch can pick for
//! (`grammar_rides_batch`) rides the batched verify at its own depth
//! (`drafts + 1` rows, D-Cut prunes within it), and when the model verifies
//! decode rows (`Model::can_batch_verify` admits `k = 1`, qwen4_exp's exact
//! lane) every such draftless sequence rides it too at ONE row: the target
//! token at its position, the verify row a decode step would compute. Its
//! verdict emits that row's pick and its propose runs with the batch's,
//! exactly as the bootstrap's would. Anything the plan cannot carry (a strict
//! grammar outside `strict_spec::rides_batch`, DFlash's uniform-width
//! contract, a shape the model refuses) keeps its previous path.
//!
//! Kill switch `ATLAS_NO_MTP_ONE_FORWARD` (PRESENCE): draftless sequences
//! bootstrap in their own forward again.

use super::*;

/// Kill switch, PRESENCE check, read once per process.
fn decode_rows_disabled() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| std::env::var_os("ATLAS_NO_MTP_ONE_FORWARD").is_some())
}

/// `ATLAS_GRAMMAR_SERIAL_VERIFY=1` restores the pre-batch behaviour: every
/// grammar-bearing sequence verifies on the serial path. Read once, like the
/// neighbouring kill switches.
fn grammar_serial_verify() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| std::env::var_os("ATLAS_GRAMMAR_SERIAL_VERIFY").is_some())
}

/// Whether a sequence may ride the batched verify. Grammarless always; a
/// grammar sequence also, unless the kill switch is on — the batched pick
/// runs the same per-sequence fast/slow selection the serial path does, with
/// per-row masks keeping picks grammar-legal. A STRICT grammar only where
/// `strict_batch` (`strict_spec::rides_batch`); elsewhere it keeps the serial
/// path.
fn grammar_rides_batch(a: &ActiveSeq, serial_verify: bool, strict_batch: bool) -> bool {
    a.grammar_state.is_none() || (!serial_verify && (strict_batch || !a.strict_grammar()))
}

/// The batched verify of one step.
pub(super) struct VerifyPlan {
    /// Members in dispatch order (`active` indices).
    pub batch: Vec<usize>,
    /// Rows per member: drafts + 1, or 1 for a decode row.
    pub ks: Vec<usize>,
    /// Optional per-member live draft limit (`<= ks[i] - 1`) for GPU DeadRows.
    pub live_drafts: Option<Vec<usize>>,
    /// Whether depths were paired canonically (`mtp_dcut::assign`); the
    /// per-chunk re-ordering must use the same arm.
    pub canonical: bool,
    /// Verify-ready sequences the per-sequence loop serves.
    pub serial: Vec<usize>,
    /// Draftless sequences carried as decode rows; the caller must not
    /// bootstrap them.
    pub decode_rows: Vec<usize>,
}

/// Plan the batched verify over `verify_idxs` (sequences holding drafts)
/// plus, where admissible, `bootstrap_idxs` (sequences holding none) as
/// decode rows. Truncates drafts to the planned depth.
///
/// `deep_ceiling` (`ATLAS_MTP_DYNAMIC_DEPTH`, `mtp_deep_depth`): each
/// sequence verifies at most its own ceiling under it, the batch at most
/// `deep_depth::row_budget` rows, and a LONE sequence holding more drafts
/// than its own verify serves rides the batched verify as a batch of one
/// where the model admits it (qwen4_exp's exact lane, 5..8 rows).
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_verify(
    model: &dyn Model,
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    active: &mut [ActiveSeq],
    verify_idxs: &[usize],
    bootstrap_idxs: &[usize],
    ladder_nd: usize,
    deep_ceiling: Option<usize>,
    dflash_verify_raw_argmax: bool,
) -> VerifyPlan {
    let mut plan = VerifyPlan {
        batch: Vec::new(),
        ks: Vec::new(),
        live_drafts: None,
        canonical: false,
        serial: Vec::new(),
        decode_rows: Vec::new(),
    };
    // DSpark is included unless ATLAS_NO_DFLASH_BATCH_VERIFY (presence). MTP
    // still uses !dflash via the model self-gate (`dflash_hidden_save`).
    let dspark_batch_ok = !dflash_verify_raw_argmax || !dspark_batch_verify_disabled();
    if model.native_mtp_enabled()
        || spark_model::speculative::glm_repair_policy::enabled()
        || !spark_model::speculative::mtp_multi_seq_mode()
        || !dspark_batch_ok
        || batch_verify_disabled()
        || ladder_nd == 0
    {
        plan.serial = verify_idxs.to_vec();
        return plan;
    }
    // DSpark's release contract is a fixed width at every batch size, so
    // only owners holding the full ladder depth batch there. Everywhere else
    // a sequence verifies the drafts it holds, up to the ladder depth.
    let min_drafts = if dflash_verify_raw_argmax {
        ladder_nd
    } else {
        1
    };
    let strict_batch =
        crate::scheduler::strict_spec::rides_batch(&sched.levers, model, dflash_verify_raw_argmax);
    let rides = |a: &ActiveSeq| grammar_rides_batch(a, grammar_serial_verify(), strict_batch);
    for &idx in verify_idxs {
        let a = &active[idx];
        // Batched DFlash cannot report generated scores. Keep those requests
        // on the single-sequence scored path; native MTP batches can score.
        if rides(a)
            && a.pending_drafts.len() >= min_drafts
            && (!dflash_verify_raw_argmax || a.top_logprobs.is_none())
        {
            plan.batch.push(idx);
        } else {
            plan.serial.push(idx);
        }
    }
    if !plan.batch.is_empty()
        && !dflash_verify_raw_argmax
        && !decode_rows_disabled()
        && !crate::scheduler::mtp_bootstrap_step::dflash_ctx_serializes(sched)
        && !model.decode_logits_fp32()
    {
        plan.decode_rows = bootstrap_idxs
            .iter()
            .copied()
            .filter(|&i| rides(&active[i]))
            .collect();
        plan.batch.extend_from_slice(&plan.decode_rows);
    }
    if let Some(ceiling) = deep_ceiling {
        deep_truncate(model, sched, active, &plan.batch, ceiling, ladder_nd);
    }
    if let [lone] = plan.batch[..]
        && deep_ceiling.is_some()
        && !plan.decode_rows.contains(&lone)
        && model.can_batch_verify(&[active[lone].pending_drafts.len() + 1])
    {
        // A lone deep window: its own drafts, no D-Cut (the confidence stop
        // and the depth controller already chose them).
        plan.ks = vec![active[lone].pending_drafts.len() + 1];
        active[lone]
            .pending_draft_conf
            .truncate(active[lone].pending_drafts.len());
        plan.decode_rows.clear();
        return plan;
    }
    if plan.batch.len() < 2 {
        // A lone sequence verifies on the per-sequence path, as before.
        plan.serial.extend(
            plan.batch
                .drain(..)
                .filter(|i| !plan.decode_rows.contains(i)),
        );
        plan.decode_rows.clear();
        return plan;
    }
    // Surplus drafts past the ladder depth are not verified. Keep the
    // copy-draft metadata aligned for DFlash; MTP leaves confidences as
    // before so D-Cut reads a truncated sequence as unmeasured.
    let dead_rows_supported = model.verify_max_drafts().is_some_and(|m| m >= 32);
    for &idx in &plan.batch {
        let a = &mut active[idx];
        let conf_aligned = a.pending_draft_conf.len() == a.pending_drafts.len();
        a.pending_drafts.truncate(ladder_nd);
        if dflash_verify_raw_argmax {
            crate::scheduler::copy_drafts::cut_conf(a);
        } else if conf_aligned && dead_rows_supported {
            a.pending_draft_conf.truncate(ladder_nd);
        }
    }
    let rows = ladder_nd + 1;
    if dflash_verify_raw_argmax {
        plan.ks = vec![rows; plan.batch.len()];
        plan.canonical =
            spark_model::speculative::verify_key::canonical_assignment(plan.batch.len());
    } else {
        let planned = crate::scheduler::mtp_dcut::plan(
            active,
            &mut plan.batch,
            ladder_nd,
            dead_rows_supported,
        );
        plan.ks = planned.ks;
        plan.live_drafts = planned.live_drafts;
        plan.canonical = planned.canonical;
    }
    // Decode rows ride only a shape the model verifies in ONE forward;
    // otherwise they bootstrap as before. Dropping them keeps the drafted
    // members' order valid (a subsequence of a slot- or depth-ordered batch
    // is still ordered) and their truncated drafts are still prefixes.
    if !plan.decode_rows.is_empty()
        && (crate::scheduler::mtp_dcut::chunk_ranges(&plan.ks, model.verify_batch_max_seqs()).len()
            != 1
            || !model.can_batch_verify(&plan.ks))
    {
        let (batch, ks): (Vec<usize>, Vec<usize>) = plan
            .batch
            .iter()
            .zip(&plan.ks)
            .filter(|&(_, &k)| k > 1)
            .map(|(&i, &k)| (i, k))
            .unzip();
        if let Some(live) = plan.live_drafts.take() {
            plan.live_drafts = Some(
                live.into_iter()
                    .zip(&plan.ks)
                    .filter(|&(_, &k)| k > 1)
                    .map(|(l, _)| l)
                    .collect(),
            );
        }
        plan.batch = batch;
        plan.ks = ks;
        plan.decode_rows.clear();
    }
    plan
}

/// Cut each member's drafts to its own dynamic ceiling (at most the step's
/// `ladder_nd`; a lone copy, the step's `ceiling`: `copy_drafts::mtp`), then
/// the batch to the deep row budget, deepest first.
fn deep_truncate(
    model: &dyn Model,
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    active: &mut [ActiveSeq],
    members: &[usize],
    ceiling: usize,
    ladder_nd: usize,
) {
    use crate::scheduler::mtp_deep_depth::fit_row_budget;
    let lone = members.len() == 1;
    let mut caps: Vec<usize> = members
        .iter()
        .map(|&i| {
            let a = &active[i];
            let own = a
                .mtp_acct
                .depth_drafts(ceiling, sched.levers.depth())
                .min(ladder_nd);
            let cap =
                crate::scheduler::copy_drafts::mtp::deep_cap(model, sched, a, lone, own, ceiling);
            a.pending_drafts.len().min(cap)
        })
        .collect();
    let budget = spark_model::speculative::deep_depth::row_budget(
        members.len(),
        ceiling + 1,
        crate::scheduler::mtp_dcut::VERIFY_ROW_BUDGET,
    );
    fit_row_budget(&mut caps, budget);
    for (&i, &c) in members.iter().zip(&caps) {
        active[i].pending_drafts.truncate(c);
        active[i].pending_draft_conf.truncate(c);
    }
}

#[cfg(test)]
#[path = "one_forward_tests.rs"]
mod tests;
