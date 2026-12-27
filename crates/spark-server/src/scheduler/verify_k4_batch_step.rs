// SPDX-License-Identifier: AGPL-3.0-only

//! Batched multi-sequence K-row verify step (batched-MTP E10 + the
//! K-vs-batch ladder, task #35).
//!
//! Runs the n weight-reading verify forwards of a chunk of verify-ready
//! sequences as ONE R = Σ `ks[i]`-row forward (`decode_verify_batched`,
//! seq-major rows, RAGGED per sequence since D-Cut), then applies its verdict
//! with the EXISTING single-seq machinery (`k4_apply_verdict`, K-generic).
//! `k_drafts` (drafts per sequence this step) comes from the ladder —
//! `speculative::ladder::mtp_ladder_drafts(active.len())` — 3 at n<=4
//! (today's proven K=4 regime), 2 at n<=8, 1 at n<=16, keeping R <= 32.
//!
//! Phase ordering is load-bearing (shared-buffer clobber hazard,
//! `mtp_multi.rs:165`): every drafter propose writes the shared
//! `hidden_states` buffer and its lm_head writes the shared `logits`
//! buffer, so ALL row reads (pipeline picks + logprobs, Phase 1) and the
//! accepted-row hidden stash (Phase 2) MUST complete for every sequence
//! before ANY sequence's verdict/propose runs (Phase 3).
//!
//! A member with `ks[i] == 1` is a DECODE ROW (`mtp_step/one_forward.rs`):
//! no drafts, its one row is the target token at its position. Its verdict
//! emits that row's pick (`k4_apply_verdict` with no drafts: nothing to
//! reject, nothing to trim), and it proposes with the batch in Phase 4 under
//! the bootstrap's bookkeeping (`adaptive_spec`), so the step carries it
//! exactly as the bootstrap's own decode forward would have.
//!
//! Reachability: only via `step_mtp` Phase B when `ATLAS_MTP_MAX_SEQS > 1`
//! (default 16 with the ladder) puts >= 2 verify-ready grammarless
//! sequences holding drafts in one step AND the model says
//! `can_batch_verify(&ks)`. `ATLAS_MTP_MAX_SEQS=1` keeps this
//! path dead and the single-seq path byte-unchanged.

use super::*;

/// Kill switch `ATLAS_NO_MTP_BATCH_VERIFY` — PRESENCE check per the
/// house convention (`=0` is NOT off): any set value forces the
/// serialized per-seq verify loop at n > 1 for A/B against the batched
/// forward.
pub(super) fn batch_verify_disabled() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| std::env::var("ATLAS_NO_MTP_BATCH_VERIFY").is_ok())
}

/// Batched K-row verify for `batch.len() >= 2` sequences, or ONE sequence
/// verifying more rows than its own 4-row verify serves (the qwen4_exp exact
/// lane, up to 8 rows). Sequence `i` holds
/// exactly `ks[i] - 1` pending drafts — RAGGED since D-Cut and the confidence
/// stop, uniform without them, none for a decode row (`ks[i] == 1`). Caller
/// (Phase B in `mtp_step.rs`) guarantees: grammarless or a grammar
/// `one_forward` admits (it selects per row under its own masks), non-DFlash,
/// `pending_drafts.len() == ks[i]-1`, `Σ ks <= VERIFY_ROW_BUDGET` (128 since
/// the wave-11 depth-at-width envelope; 64 at the 32:1 rung), batch sorted
/// deepest-first then by ssm slot (canonical graph key), and
/// `model.can_batch_verify(ks)`.
///
/// `propose_nd` is the re-propose width (Phase 4) and is the LADDER width, not
/// the pruned one: D-Cut prunes what gets VERIFIED, and must be free to
/// re-expand a sequence next step, so the drafter always refills to the ladder
/// depth. The next step's Phase B truncates whatever it does not want.
/// `ceiling` is the step's configured draft ceiling, the dynamic depth's
/// bound (`mtp_deep_depth`).
#[allow(clippy::too_many_arguments)]
pub(super) fn step_verify_k4_batched(
    model: &dyn Model,
    batch: &mut [&mut ActiveSeq],
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    ks: &[usize],
    live_drafts: Option<&[usize]>,
    propose_nd: usize,
    ceiling: usize,
    verify_ctx: &crate::scheduler::logit_processors::LogitsContext,
) {
    let n = batch.len();
    debug_assert_eq!(ks.len(), n);
    // Row offset of each sequence in the flat seq-major layout (ragged: the
    // uniform `i*rows` is the special case where every `ks[i]` is equal).
    let mut off: Vec<usize> = Vec::with_capacity(n + 1);
    let mut acc = 0usize;
    for &k in ks {
        off.push(acc);
        acc += k;
    }
    let r_total = acc;
    off.push(r_total);
    debug_assert!(
        (1..=model.verify_batch_max_seqs()).contains(&n)
            && ks.iter().all(|k| (1..=8).contains(k))
            && r_total <= crate::scheduler::mtp_dcut::VERIFY_ROW_BUDGET
    );

    // ATLAS_MTP_TIMING step summary (same Drop-guard pattern as the
    // single-seq step; one timer for the whole batched step).
    let _step_timer =
        crate::scheduler::mtp_timing::StepTimer::new(&sched.timing, batch[0].seq.seq_len);

    // One secondary-stream sync for the whole batch: orders the previous
    // verify commits' async live-state restores before this forward reads
    // h_state/conv_state (same semantics as the per-seq entry sync).
    if let Err(e) = model.sync_secondary() {
        tracing::error!("batched-verify sync_secondary: {e:#}");
        for a in batch.iter_mut() {
            a.engine_error = Some(format!("{e:#}"));
            a.finished = true;
        }
        return;
    }

    // Per-seq verify rows [last_verified, d0, .., d_{k-1}], flat seq-major.
    // Drafts are taken here (not by the driver) so a batch-level bail
    // leaves no half-taken state behind.
    let is_dsv41_model = model.verify_max_drafts().is_some_and(|m| m >= 32);
    let mut drafts_per_seq: Vec<Vec<u32>> = Vec::with_capacity(n);
    let mut confs_per_seq: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut tokens: Vec<u32> = Vec::with_capacity(r_total);
    for (i, a) in batch.iter_mut().enumerate() {
        crate::scheduler::copy_drafts::mtp::begin_verify(model, sched, a);
        let d = std::mem::take(&mut a.pending_drafts);
        // Confidences describe the taken drafts — taken in lock-step so a
        // later step can never rank on a stale vector (SSOT, `mtp_dcut`), while
        // feeding the online Newton-IRLS acceptance calibrator after verify.
        let c = std::mem::take(&mut a.pending_draft_conf);
        debug_assert!(
            d.len() + 1 == ks[i],
            "batchable classification requires exactly {} drafts",
            ks[i] - 1
        );
        tokens.push(a.last_token);
        tokens.extend_from_slice(&d);
        drafts_per_seq.push(d);
        confs_per_seq.push(c);
    }

    // Build GPU DeadRows 64-bit live mask when Bucket-Up DeadRows planned this
    // step (`live_drafts.is_some()` and `r_total <= 64`): base row + `live_i`
    // draft rows are live (`bit = 1`), padded tail rows are dead (`bit = 0` ->
    // 0 routed MoE experts loaded) and clamped out of greedy acceptance below.
    let live_mask: u64 = match live_drafts {
        Some(live) if r_total <= 64 => {
            let mut m = 0u64;
            for i in 0..n {
                let lim = live[i].min(ks[i].saturating_sub(1));
                for r in 0..=lim {
                    m |= 1u64 << (off[i] + r);
                }
            }
            m
        }
        _ => u64::MAX,
    };

    // ── ONE batched verify forward: R = n*rows rows, weights read once ──
    // Contract (`decode_verify_batched`): on Ok every seq has tokens+=rows
    // and seq_len+=rows (verdict rewind below is caller arithmetic, same as
    // the per-seq path); on Err NO host seq state advanced.
    let t_verify = Instant::now();
    let (verify_res, pre_masks) =
        crate::scheduler::verify_pipeline_helper::gpu_sample::verify_batched_with_grammar_overlap(
            model,
            &tokens,
            ks,
            live_mask,
            &drafts_per_seq,
            batch,
        );
    let results: Vec<u32> = match verify_res {
        Ok(r) => r,
        Err(e) => {
            tracing::error!("decode_verify_batched (n={n} ks={ks:?}): {e:#}");
            for a in batch.iter_mut() {
                a.engine_error = Some(format!("{e:#}"));
                a.finished = true;
            }
            return;
        }
    };
    let verify_us = t_verify.elapsed().as_micros();
    sched
        .timing
        .record(crate::scheduler::mtp_timing::Phase::VerifyForward, t_verify);
    let t_phase1 = Instant::now();

    // ── Phase 1: consume every sequence's logits rows BEFORE any propose ──
    // Rows for seq i live at row_base = i*rows in the shared logits buffer.
    let mut verdicts: Vec<(Vec<u32>, usize, Vec<crate::api::TokenLogprobs>)> =
        Vec::with_capacity(n);
    // ATLAS_VERIFY_PICK_PAR: every member's picks first, the host-pipelined
    // ones in parallel; each is what the per-member call below returns.
    let mut batch_picks = (batch.iter().all(|a| a.top_logprobs.is_none())
        && crate::scheduler::verify_pipeline_helper::pick_batch_applies(verify_ctx, n))
    .then(|| {
        crate::scheduler::verify_pipeline_helper::verify_pick_batch_prefix(
            model,
            &results,
            &off,
            &drafts_per_seq,
            pre_masks.as_deref(),
            batch,
            verify_ctx,
        )
    });
    for (i, a) in batch.iter_mut().enumerate() {
        let rows = ks[i];
        let k_drafts = rows - 1;
        let r = &results[off[i]..off[i + 1]];
        // Full pre-sample pipeline per verify position, reading this
        // sequence's rows (row_base = i*rows) — same 8-stage semantics as
        // the single-seq MTP path.
        let Ok(scored) = super::verify_pipeline_helper::scored::requested(
            model, rows, a, verify_ctx, off[i], None,
        ) else {
            // Every member's forward already advanced its cache. Without a
            // verdict none may resume from that uncommitted state.
            let reason = a
                .engine_error
                .clone()
                .unwrap_or_else(|| format!("batched verify score read failed for member {i}"));
            for member in batch.iter_mut() {
                member.abort_on_engine_error(&reason);
            }
            return;
        };
        let processed = if let Some(s) = &scored {
            s.tokens.clone()
        } else {
            match batch_picks.as_mut() {
                Some(p) => std::mem::take(&mut p[i]),
                None if k_drafts > 0 => {
                    crate::scheduler::verify_pipeline_helper::verify_pick_prefix_with_pipeline(
                        model,
                        r,
                        &drafts_per_seq[i],
                        a,
                        verify_ctx,
                        off[i],
                    )
                }
                None => crate::scheduler::verify_pipeline_helper::verify_pick_all_with_pipeline(
                    model, r, a, verify_ctx, off[i],
                ),
            }
        };
        let v: Vec<u32> = (0..rows)
            .map(|j| processed.get(j).copied().unwrap_or(r[j]))
            .collect();
        let drafts = &drafts_per_seq[i];
        let live_limit = live_drafts.map_or(k_drafts, |lv| lv[i].min(k_drafts));
        let mut num_accepted = 0usize;
        while num_accepted < live_limit && drafts[num_accepted] == v[num_accepted] {
            num_accepted += 1;
        }
        if is_dsv41_model && !confs_per_seq[i].is_empty() {
            spark_model::layers::deepseek_v41::draft_head::record_batch_verify_lps(
                &confs_per_seq[i],
                live_limit,
                num_accepted,
            );
        }
        // Unconditional per-position draft match (same counters as the
        // single-seq step) — scored before the accept chain short-circuits.
        // The positional telemetry is K=4-shaped (p1/p2/p3); ladder steps
        // with fewer drafts record outcomes only (`k4_record_outcome`).
        if k_drafts == 3 {
            crate::scheduler::verify_k4_step::stats::k4_record_positional(
                sched,
                drafts[0] == v[0],
                drafts[1] == v[1],
                drafts[2] == v[2],
                a.seq.seq_len,
            );
        }
        // Width-attributed accept telemetry (ATLAS_MTP_ACCEPT_DEBUG). The
        // positional counters above are K=4-shaped and therefore SILENT at
        // the shipped n in [5,8] ladder step (k_drafts == 2); this one is not.
        if k_drafts > 0 {
            crate::scheduler::mtp_accept_debug::record(
                n,
                k_drafts,
                drafts[0] == v[0],
                num_accepted,
            );
            // Per-position acceptance and the dynamic depth; the n=1 ladders
            // (`enabled`) keep their single-sequence verifies.
            // A copy round (`copy_drafts::mtp`) says nothing about the head.
            if !crate::scheduler::copy_drafts::mtp::settle(a, k_drafts, num_accepted) {
                a.mtp_acct.record_depth_verify(
                    k_drafts,
                    num_accepted,
                    ceiling,
                    crate::scheduler::mtp_deep_depth::DepthLevers {
                        adapt: false,
                        ..sched.levers.depth()
                    },
                );
            }
        }
        let verify_lps = scored.map(|s| s.logprobs).unwrap_or_default();
        a.last_token_time = Instant::now();
        verdicts.push((v, num_accepted, verify_lps));
    }

    sched
        .timing
        .record(crate::scheduler::mtp_timing::Phase::PipelineProc, t_phase1);
    // Over a TP pair the worker ran the same forward and waits for these to
    // commit what Phase 3 commits (`ep_verify_batch.rs`). No-op single-rank.
    let accepted: Vec<u32> = verdicts.iter().map(|v| v.1 as u32).collect();
    if let Err(e) = model.ep_broadcast_verify_verdicts(&accepted) {
        tracing::error!("EP broadcast batched-verify verdicts: {e:#}");
        for a in batch.iter_mut() {
            a.engine_error = Some(format!("{e:#}"));
            a.finished = true;
        }
        return;
    }
    let t_stash = Instant::now();
    // ── Phase 2: stash the accepted-position hiddens before any propose ──
    // Absolute forward row i*rows + num_accepted_i → stash slot i; the
    // verdict proposes below overwrite the live rows, so
    // `save_hidden_for_mtp` must read from the stash instead.
    let stash_rows: Vec<usize> = verdicts
        .iter()
        .enumerate()
        .map(|(i, &(_, num_accepted, _))| off[i] + num_accepted)
        .collect();
    if let Err(e) = model.stash_verify_hidden_rows(&stash_rows, 0) {
        // Degraded, not fatal: verdicts still apply; each seq's
        // save-from-stash will fail and skip only its re-propose.
        tracing::error!("stash_verify_hidden_rows: {e:#}");
    }
    // The same live rows for the drafter's absorb (`ATLAS_QWEN4EXP_MTP_ABSORB`).
    // Ported from Enntity/atlas 166e2b1 (AGPL-3.0-only).
    for (i, (a, (_, na, _))) in batch.iter_mut().zip(&verdicts).enumerate() {
        super::verify_k4_verdict::stage_absorb(model, a, off[i], &drafts_per_seq[i][..*na]);
    }

    sched
        .timing
        .record(crate::scheduler::mtp_timing::Phase::SaveHidden, t_stash);
    let t_verdict = Instant::now();
    // ── Phase 3: per-seq verdict via the EXISTING single-seq machinery ──
    // (greedy accept + rewind arithmetic + emit + trim; propose is DEFERRED
    // so Phase 4 can batch it across sequences — the per-seq drafter forward
    // reads ~850 MB of BF16 drafter weights.)
    // A decode row whose sequence is adaptively suspended does not propose,
    // exactly as on the bootstrap path.
    let mut suspended = vec![false; n];
    for (i, (a, (v, num_accepted, verify_lps))) in
        batch.iter_mut().zip(verdicts.into_iter()).enumerate()
    {
        k4_apply_verdict(
            model,
            a,
            sched,
            &drafts_per_seq[i],
            &v,
            verify_lps,
            ks[i] - 1,
            num_accepted,
            K4Hidden::DeferPropose,
            verify_us,
        );
        if ks[i] == 1 && !a.finished {
            // The bootstrap's bookkeeping for its serially decoded token;
            // `spec_allowed` mutates re-probe state — evaluated exactly once.
            crate::scheduler::adaptive_spec::tick_serial(a, sched);
            suspended[i] = !crate::scheduler::adaptive_spec::spec_allowed(a, sched);
        }
    }

    // ── Phase 4: batched cross-sequence propose ──
    // Sequences still alive after their verdict need fresh drafts. The
    // batched propose reads each sequence's accepted-position hidden
    // straight from its stash slot. Groups are sized by the MODEL's declared
    // width (`mtp_propose_batch_max`, derived from the resolved LM-head
    // batch kernel + the arena row capacities) — NOT the old hardcoded 4,
    // which made an n=16 step run 4 drafter forwards per draft position,
    // each re-reading the whole BF16 drafter. Singles and unsupported groups
    // fall back per-seq (re-saving the stash slot into the single-slot MTP
    // input buffer immediately before each propose).
    sched
        .timing
        .record(crate::scheduler::mtp_timing::Phase::Commit, t_verdict);
    let t_propose = Instant::now();
    let mut pending: Vec<usize> = (0..n)
        .filter(|&i| !batch[i].finished && batch[i].pending_drafts.is_empty() && !suspended[i])
        .collect();
    // On DeepSeek-V4.1 (`n > 1`), replacing DSpark for a subset of sequences
    // fragments `draft_batch` and forces low-precision match=6 prompt copies
    // into `COPY_CONF`; keep full-replacement opt-in (`ATLAS_DSV41_BATCH_COPY=1`)
    // while ALWAYS running zero-downside `graft_tail_dsv41` after DSpark below.
    static DSV41_BATCH_COPY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let dsv41_batch_copy = is_dsv41_model
        && *DSV41_BATCH_COPY
            .get_or_init(|| std::env::var("ATLAS_DSV41_BATCH_COPY").as_deref() == Ok("1"));
    pending.retain(|&i| {
        if ks[i] == 1 {
            return true;
        }
        if n > 1 && dsv41_batch_copy {
            return !crate::scheduler::copy_drafts::skip::propose_dsv41_capped(
                model, batch[i], propose_nd,
            );
        }
        (n > 1 && !sched.levers.qwen_copy_drafts)
            || !crate::scheduler::copy_drafts::mtp::propose(model, sched, batch[i], ceiling)
    });
    if pending.is_empty() {
        // `_step_timer` records StepTotal on drop — no explicit `step_done`
        // here: the pre-existing pair (guard + explicit call) double-counted
        // STEPS, halving every per-step average the wave-10 attribution read.
        return;
    }
    let mut need_fallback: Vec<usize> = Vec::new();
    let mut groups_batched = 0usize;
    // D-Cut ranking key: only requested when the lever is armed, so the plain
    // batched argmax (and its narrower D2H) stays on the default path.
    let want_conf = crate::scheduler::mtp_dcut::dcut_enabled();
    let mut conf: Vec<Vec<f32>> = Vec::new();
    let group_cap = model.mtp_propose_batch_max().max(1);
    let group_min = model.mtp_propose_batch_min().max(1);
    if pending.len() >= group_min && group_cap >= group_min && !batch_propose_disabled() {
        for group in pending.chunks(group_cap) {
            if group.len() < group_min {
                need_fallback.extend_from_slice(group);
                continue;
            }
            let tokens: Vec<u32> = group.iter().map(|&i| batch[i].last_token).collect();
            let positions: Vec<usize> = group.iter().map(|&i| batch[i].seq.seq_len).collect();
            let stash_idx: Vec<usize> = group.to_vec();
            let grammar_masks = crate::scheduler::spec_step::mtp_grammar_masks_for(batch, group);
            let result = {
                let mut seq_refs: Vec<&mut SequenceState> = Vec::with_capacity(group.len());
                let mut it = batch.iter_mut();
                let mut prev = 0usize;
                for (j, &i) in group.iter().enumerate() {
                    let step = if j == 0 { i } else { i - prev - 1 };
                    let a = it.nth(step).expect("group index in batch");
                    seq_refs.push(&mut a.seq);
                    prev = i;
                }
                model.run_mtp_propose_batched(
                    &tokens,
                    &positions,
                    &stash_idx,
                    propose_nd,
                    &mut seq_refs,
                    0,
                    want_conf.then_some(&mut conf),
                    Some(&grammar_masks),
                )
            };
            match result {
                Ok(Some(all)) => {
                    for (j, &i) in group.iter().enumerate() {
                        if !all[j].is_empty() {
                            let mut d = all[j].clone();
                            let mut c = conf.get(j).cloned().unwrap_or_default();
                            if is_dsv41_model && d.len() < propose_nd {
                                let added = crate::scheduler::copy_drafts::skip::graft_tail_dsv41(
                                    model, batch[i], &mut d, propose_nd,
                                );
                                if added > 0 && c.len() + added == d.len() {
                                    c.extend(std::iter::repeat_n(
                                        crate::scheduler::dflash_conf_width::COPY_CONF,
                                        added,
                                    ));
                                }
                            }
                            batch[i].pending_drafts = d;
                            batch[i].pending_draft_conf = c;
                        }
                    }
                    groups_batched += 1;
                }
                Ok(None) => need_fallback.extend_from_slice(group),
                Err(e) => {
                    // Failed mid-chain: `last_num_drafted` tracks exactly the
                    // drafter rows written, so `after_verify` stays consistent
                    // — but a SECOND (fallback) propose on top would append
                    // more rows than the next trim accounts for. Skip
                    // proposing this group this step; the affected sequences
                    // decode serially next step. Meta-stride overflow logs at
                    // debug, everything else at ERROR (see
                    // `log_propose_batched_err` in mtp_bootstrap_step.rs).
                    log_propose_batched_err("run_mtp_propose_batched", &e);
                }
            }
        }
    } else {
        need_fallback = pending.clone();
    }
    for &i in &need_fallback {
        let a = &mut batch[i];
        if let Err(e) = model.save_hidden_for_mtp_from_stash(i, 0) {
            tracing::error!("save_hidden_for_mtp_from_stash({i}): {e:#}");
            continue;
        }
        let _mtp_grammar_mask = mtp_grammar_mask_for(a);
        match model.run_mtp_propose_multi(
            a.last_token,
            a.seq.seq_len,
            propose_nd,
            &mut a.seq,
            0,
            _mtp_grammar_mask.as_deref(),
        ) {
            // No confidences on the per-seq path: leave them empty so D-Cut
            // reads this sequence as "not measured" and keeps its full depth.
            Ok(d) if !d.is_empty() => a.pending_drafts = d,
            Ok(_) => {}
            Err(e) => {
                tracing::error!("run_mtp_propose_multi: {e:#}");
            }
        }
    }
    tracing::debug!(
        "K{propose_nd} batched propose: n={} cap={group_cap} groups_batched={groups_batched} \
         fallback={} propose={}μs",
        pending.len(),
        need_fallback.len(),
        t_propose.elapsed().as_micros()
    );
    sched
        .timing
        .record(crate::scheduler::mtp_timing::Phase::Propose, t_propose);
    // StepTotal is recorded by `_step_timer`'s Drop guard (every exit path).
}

/// Kill switch `ATLAS_NO_MTP_BATCH_PROPOSE` — PRESENCE check (`=0` is NOT
/// off): forces the per-seq propose fallback inside the batched verify step,
/// for A/B attribution of the propose-batching sub-lever.
fn batch_propose_disabled() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| std::env::var("ATLAS_NO_MTP_BATCH_PROPOSE").is_ok())
}
