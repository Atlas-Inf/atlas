// SPDX-License-Identifier: AGPL-3.0-only

//! Owner-batched GLM verify: one target traversal, then each owner's tail.

use super::*;

/// One owner-group target traversal: `(rows, tokens, seqs) -> verified`.
type OwnerTraverse<'a> =
    dyn FnMut(usize, &[u32], &mut [&mut SequenceState]) -> anyhow::Result<Vec<u32>> + 'a;

/// Owner-batched GLM verify (repaired K3 or DFlash block): one target
/// traversal for every owner, then each owner's ordinary tail in order, each
/// preceded by restoring that owner's verify rows on both ranks. Owner `o`
/// verifies its first `verified[o]` drafts (all when `verified` is empty);
/// its rows past them are dead (`glm_long_owner::DEAD_ROW`).
pub fn step_verify_glm_long_batched(
    model: &dyn Model,
    group: &mut [&mut ActiveSeq],
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    num_drafts: usize,
    verify_ctx: &crate::scheduler::logit_processors::LogitsContext,
    dflash_verify_raw_argmax: bool,
    verified: &[usize],
) {
    step_verify_glm_long_with(
        model,
        group,
        sched,
        num_drafts,
        verify_ctx,
        dflash_verify_raw_argmax,
        verified,
        &mut |rows, tokens, seqs| {
            let tokens = dead_marked(verified, rows, tokens);
            model.decode_verify_glm_long_owner_rows(rows, &tokens, seqs)
        },
    );
}

/// Owner-major `tokens` with each owner's rows past its `verified` drafts
/// marked dead (`glm_long_owner::DEAD_ROW`); as they are when every owner
/// verifies every draft (`verified` empty).
fn dead_marked<'a>(
    verified: &[usize],
    rows: usize,
    tokens: &'a [u32],
) -> std::borrow::Cow<'a, [u32]> {
    if verified.is_empty() {
        return tokens.into();
    }
    tokens
        .iter()
        .enumerate()
        .map(|(row, &t)| {
            let kept = verified.get(row / rows).map_or(rows, |&d| d + 1);
            if row % rows < kept {
                t
            } else {
                t | spark_model::layer::glm_long_owner::DEAD_ROW
            }
        })
        .collect::<Vec<u32>>()
        .into()
}

/// [`step_verify_glm_long_batched`] for a group that holds strict
/// structured-output owners (`ATLAS_GLM_STRICT_OWNER_BATCH`). `strict[o]` is
/// owner `o`'s walk (`strict_spec::prepare`), cut to the group's width, whose
/// drafts are the ones that owner holds; `None` for an owner that is not
/// strict. Every row of the one traversal is picked under a mask
/// (`strict_spec::owner_masks`), and each owner's tail then runs unchanged.
/// The walks are not repeated here: read again, a dead first draft could
/// pass as an ordinary one.
///
/// Dead rows (`verified`) compose with the masks row for row: a walk is cut
/// to the group's width, not to its owner's `verified` drafts, so a strict
/// owner's dead rows still carry the walk's own mask rows. Their picks are
/// never read (the verdict judges `verified[o]` drafts and takes its bonus
/// from the row after the last accepted one, which is live and masked by
/// the matcher state after exactly those drafts).
#[allow(clippy::too_many_arguments)]
pub(in crate::scheduler) fn step_verify_glm_long_strict(
    model: &dyn Model,
    group: &mut [&mut ActiveSeq],
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    num_drafts: usize,
    verify_ctx: &crate::scheduler::logit_processors::LogitsContext,
    dflash_verify_raw_argmax: bool,
    verified: &[usize],
    strict: &[Option<crate::scheduler::strict_spec::StrictVerify>],
) {
    let rows = group.first().map_or(0, |a| a.pending_drafts.len() + 1);
    let words = model.vocab_size().div_ceil(32);
    let built = if strict.len() == group.len() {
        crate::scheduler::strict_spec::owner_masks(strict, rows, words)
    } else {
        Err(anyhow::anyhow!(
            "{} walks for {} owners",
            strict.len(),
            group.len()
        ))
    };
    let masks = match built {
        Ok(masks) => masks,
        Err(e) => {
            // Nothing was sent: the group ends before any rank hears of it.
            for a in group.iter_mut() {
                a.abort_on_engine_error(format_args!("strict verify: {e:#}"));
            }
            return;
        }
    };
    // A dead draft says nothing about the drafter (`strict_spec`).
    let dead: Vec<bool> = strict
        .iter()
        .map(|walk| walk.as_ref().is_some_and(|walk| walk.dead))
        .collect();
    owner_step(
        model,
        group,
        sched,
        num_drafts,
        verify_ctx,
        dflash_verify_raw_argmax,
        verified,
        &dead,
        &mut |rows, tokens, seqs| {
            let tokens = dead_marked(verified, rows, tokens);
            model.decode_verify_glm_long_owner_rows_masked(rows, &tokens, seqs, &masks)
        },
    );
}

/// [`step_verify_glm_long_batched`] with the owners' target traversal
/// supplied: `traverse(rows, owner-major tokens, seqs)` must leave each owner
/// advanced by `rows` rows and its final rows staged for
/// `begin_glm_long_owner_tail`, returning the owner-major argmax IDs (as
/// `decode_verify_glm_long_owner_rows` does, or a prefill chunk carrying the
/// owners).
#[allow(clippy::too_many_arguments)]
pub fn step_verify_glm_long_with(
    model: &dyn Model,
    group: &mut [&mut ActiveSeq],
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    num_drafts: usize,
    verify_ctx: &crate::scheduler::logit_processors::LogitsContext,
    dflash_verify_raw_argmax: bool,
    verified: &[usize],
    traverse: &mut OwnerTraverse<'_>,
) {
    owner_step(
        model,
        group,
        sched,
        num_drafts,
        verify_ctx,
        dflash_verify_raw_argmax,
        verified,
        &[],
        traverse,
    );
}

/// [`step_verify_glm_long_with`], with the owners whose only draft is a
/// dead one (`dead[o]`; none when empty): such an owner's verdict feeds no
/// drafter statistics.
#[allow(clippy::too_many_arguments)]
fn owner_step(
    model: &dyn Model,
    group: &mut [&mut ActiveSeq],
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    num_drafts: usize,
    verify_ctx: &crate::scheduler::logit_processors::LogitsContext,
    dflash_verify_raw_argmax: bool,
    verified: &[usize],
    dead: &[bool],
    traverse: &mut OwnerTraverse<'_>,
) {
    // Admission precedes the traversal (including a fused prompt chunk),
    // so unsupported sampling never strands workers at an owner verdict.
    if let Some(error) = group
        .iter()
        .find_map(|a| super::split_head::ensure_available(model, a).err())
    {
        for a in group.iter_mut() {
            a.abort_on_engine_error(format_args!("split verify admission: {error:#}"));
        }
        return;
    }
    let fail_all = |group: &mut [&mut ActiveSeq], e: &anyhow::Error| {
        group.iter_mut().for_each(|a| a.abort_on_engine_error(e));
    };
    let t_step = Instant::now();
    if let Err(e) = model.sync_secondary() {
        tracing::error!("sync_secondary: {e:#}");
        fail_all(group, &e);
        return;
    }
    let sync_ms = t_step.elapsed().as_secs_f64() * 1000.0;
    let (drafts, confs): (Vec<Vec<u32>>, Vec<Vec<f32>>) =
        group.iter_mut().map(|a| a.take_drafts()).unzip();
    let rows = drafts[0].len() + 1;
    // The drafts each owner's verdict judges: a dead row's draft is none.
    let kept = |o: usize| verified.get(o).map_or(rows - 1, |&d| d.clamp(1, rows - 1));
    let tokens: Vec<Vec<u32>> = group
        .iter()
        .zip(&drafts)
        .map(|(a, d)| {
            std::iter::once(a.last_token)
                .chain(d.iter().copied())
                .collect()
        })
        .collect();
    let flat: Vec<u32> = tokens.concat();
    let positions: Vec<usize> = group.iter().map(|a| a.seq.seq_len).collect();
    let step_timing = std::env::var("ATLAS_DFLASH_STEP_TIMING").ok().as_deref() == Some("1");
    let t_verify = std::time::Instant::now();
    let verified = {
        let mut seqs: Vec<&mut SequenceState> = group.iter_mut().map(|a| &mut a.seq).collect();
        traverse(rows, &flat, &mut seqs)
    };
    let verified = match verified {
        Ok(v) => v,
        Err(e) => {
            tracing::error!("GLM owner traversal (n={} rows={rows}): {e:#}", group.len());
            fail_all(group, &e);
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
    // DFlash captures each owner's verify rows into its stable hidden-save
    // slot. A tail's commit_ctx reads the front slot, so each owner's region is
    // packed there first; slot 0 IS the front, so its owner runs last, after
    // the preserved front is restored.
    let n = group.len();
    let save_slots: Vec<Option<usize>> = group
        .iter()
        .map(|a| {
            dflash_verify_raw_argmax
                .then(|| a.seq.dflash_hidden_save_slot().ok())
                .flatten()
        })
        .collect();
    let front_owner = (0..n).find(|&o| save_slots[o] == Some(0));
    let order: Vec<usize> = (0..n)
        .filter(|&o| Some(o) != front_owner)
        .chain(front_owner)
        .collect();
    if front_owner.is_some()
        && let Err(e) = model.preserve_dflash_save_front(rows, 0)
    {
        tracing::error!("preserve_dflash_save_front: {e:#}");
        fail_all(group, &e);
        return;
    }
    let mut deferred: Vec<(usize, usize)> = Vec::new();
    for (done, &owner) in order.iter().enumerate() {
        let a = &mut *group[owner];
        let _step_timer =
            crate::scheduler::mtp_timing::StepTimer::new(&sched.timing, positions[owner]);
        let begun = model
            .begin_glm_long_owner_tail(a.seq.slot_idx as u32, owner, &tokens[owner])
            .and_then(|()| front_save_slot(model, save_slots[owner], rows));
        if let Err(e) = begun {
            tracing::error!("begin_glm_long_owner_tail (owner={owner}): {e:#}");
            for &o in &order[done..] {
                group[o].abort_on_engine_error(&e);
            }
            return;
        }
        a.last_token_time = Instant::now();
        if let Some(next) = verify_dflash_tail(
            model,
            a,
            sched,
            &drafts[owner][..kept(owner)],
            &confs[owner][..kept(owner).min(confs[owner].len())],
            num_drafts,
            verify_ctx,
            dflash_verify_raw_argmax,
            &tokens[owner],
            verified[owner * rows..(owner + 1) * rows].to_vec(),
            step_timing,
            verify_ms,
            dflash_verify_raw_argmax,
            !dead.get(owner).copied().unwrap_or(false),
        ) {
            deferred.push((owner, next));
        }
        // EP exchange errors terminate above. A non-EP backend/test can
        // return a request error: do not start another owner or proposal
        // after a tail failed, either.
        if let Some(error) = group[owner].engine_error.clone() {
            // A strict grammar refusing an emitted token ends that request
            // alone, as on the per-sequence path. Emission follows the
            // owner's verdict and commit, so the ranks are in step.
            if crate::scheduler::emit_step::is_strict_refusal(&error) {
                continue;
            }
            for a in group.iter_mut() {
                a.abort_on_engine_error(format_args!("GLM owner tail failed: {error}"));
            }
            return;
        }
    }
    propose_owner_batch(
        model,
        group,
        &deferred,
        &save_slots,
        rows,
        sched,
        step_timing,
    );
    if step_timing {
        tracing::info!(
            "GLM OWNER STEP_TIMING: owners={} rows={rows} sync={sync_ms:.1}ms verify={verify_ms:.1}ms total={:.1}ms",
            group.len(),
            t_step.elapsed().as_secs_f64() * 1000.0
        );
    }
}

/// Put `slot`'s hidden-save region at the front the DFlash commit and
/// per-sequence propose read (restoring the preserved front for slot 0).
fn front_save_slot(model: &dyn Model, slot: Option<usize>, rows: usize) -> anyhow::Result<()> {
    match slot {
        Some(0) => model.restore_dflash_save_front(rows, 0),
        Some(slot) => model.pack_dflash_save_seq(slot, rows, 0),
        None => Ok(()),
    }
}

/// One drafter pass for every owner whose tail deferred its re-propose
/// (`(owner, drafts)`), falling back to per-sequence proposals when the
/// proposer declines or the draft counts differ.
fn propose_owner_batch(
    model: &dyn Model,
    group: &mut [&mut ActiveSeq],
    deferred: &[(usize, usize)],
    save_slots: &[Option<usize>],
    rows: usize,
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    step_timing: bool,
) {
    if deferred.is_empty() {
        return;
    }
    let t_propose = Instant::now();
    let num_drafts = deferred[0].1;
    let mut owners: Vec<usize> = deferred.iter().map(|&(o, _)| o).collect();
    owners.sort_unstable();
    let batched = if owners.len() >= 2 && deferred.iter().all(|&(_, d)| d == num_drafts) {
        let tokens: Vec<u32> = owners.iter().map(|&o| group[o].last_token).collect();
        let positions: Vec<usize> = owners.iter().map(|&o| group[o].seq.seq_len).collect();
        let stash = vec![0usize; owners.len()];
        let mut seqs: Vec<&mut SequenceState> = group
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| owners.binary_search(i).is_ok())
            .map(|(_, a)| &mut a.seq)
            .collect();
        model.run_mtp_propose_batched(
            &tokens, &positions, &stash, num_drafts, &mut seqs, 0, None, None,
        )
    } else {
        Ok(None)
    };
    let fail = |a: &mut ActiveSeq, outcome| {
        crate::scheduler::helpers::handle_dspark_repropose_failure(model, a, outcome);
        if spark_model::speculative::glm_repair_policy::enabled() {
            a.abort_on_engine_error("re-propose returned no drafts or failed");
        }
    };
    match batched {
        Ok(Some(all)) if all.len() == owners.len() => {
            for (&o, d) in owners.iter().zip(all) {
                if d.is_empty() {
                    fail(group[o], crate::scheduler::helpers::ProposalOutcome::Empty);
                } else {
                    group[o].set_proposed_drafts(d);
                }
            }
        }
        other => {
            if let Err(e) = other {
                tracing::error!("run_mtp_propose_batched (owners={}): {e:#}", owners.len());
            }
            // Slot 0 last: its region is the (restored) front.
            let front = deferred.iter().position(|&(o, _)| save_slots[o] == Some(0));
            let order = (0..deferred.len())
                .filter(|&i| Some(i) != front)
                .chain(front);
            for i in order {
                let (o, drafts) = deferred[i];
                let a = &mut *group[o];
                let proposal = front_save_slot(model, save_slots[o], rows).and_then(|()| {
                    model.run_mtp_propose_multi(
                        a.last_token,
                        a.seq.seq_len,
                        drafts,
                        &mut a.seq,
                        0,
                        None,
                    )
                });
                match proposal {
                    Ok(d) if !d.is_empty() => a.set_proposed_drafts(d),
                    Ok(_) => fail(a, crate::scheduler::helpers::ProposalOutcome::Empty),
                    Err(e) => {
                        tracing::error!("run_mtp_propose_multi (owner {o}): {e:#}");
                        fail(a, crate::scheduler::helpers::ProposalOutcome::Error);
                    }
                }
            }
        }
    }
    sched
        .timing
        .record(crate::scheduler::mtp_timing::Phase::Propose, t_propose);
    if step_timing {
        tracing::info!(
            "GLM OWNER PROPOSE: owners={} {:.1}ms",
            deferred.len(),
            t_propose.elapsed().as_secs_f64() * 1000.0
        );
    }
}
