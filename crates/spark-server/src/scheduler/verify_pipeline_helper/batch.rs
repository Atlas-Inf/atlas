// SPDX-License-Identifier: AGPL-3.0-only

//! The batched verify's Phase-1 picks with the host-pipelined sequences
//! fanned out across the rayon pool (`ATLAS_VERIFY_PICK_PAR=1`).
//!
//! Serial Phase 1 runs `verify_pick_all_with_pipeline` per sequence: the GPU
//! argmax arms, else a D2H of the span's rows and the host pipeline over
//! them. At C8 with several sequences inside `<think>` that host work (~0.7
//! ms a row, F2's `exp` sum most of it) ran back to back, ~6.8 ms of a step
//! the GPU waits through. Here every sequence's GPU-side work (the argmax
//! arms' probes, the row copy) stays on the scheduler thread, in order, and
//! only the host pipeline over the copied rows runs in parallel.
//!
//! Each sequence's pipeline reads its own copied rows and its own
//! `ActiveSeq`, and writes only that `ActiveSeq` (plus the run's atomic
//! timing/stat counters): the same function on the same inputs as the
//! serial loop, so every pick is the serial loop's. Off while a logits or
//! AdaDec dump is active (their records would interleave).

use rayon::prelude::*;

use super::selection::{copy_rows, fast, slow};
use super::selection_io::CopyFailurePolicy;
use super::{ActiveSeq, LogitsContext, Model};
use crate::scheduler::sched_ctx::DecodeScratch;

thread_local! {
    /// Per-sequence row buffers, kept warm on the scheduler thread.
    static ROW_BUFS: std::cell::RefCell<Vec<Vec<u8>>> = const { std::cell::RefCell::new(Vec::new()) };
    /// A rayon worker's own scratch for the context it binds.
    static WORKER_SCRATCH: DecodeScratch = DecodeScratch::default();
}

/// Whether [`verify_pick_batch`] serves this step.
pub(in crate::scheduler) fn applies(ctx: &LogitsContext, n: usize) -> bool {
    n > 1 && super::prepick::enabled() && ctx.dumps.logits.is_none() && ctx.dumps.adadec.is_none()
}

/// `verify_pick_all_with_pipeline` for every member of a batched verify:
/// member `i`'s GPU argmax row ids are `results[off[i]..off[i + 1]]`, which
/// is also its row range in the logits buffer. Returns each member's picks.
#[cfg(test)]
pub(in crate::scheduler) fn verify_pick_batch(
    model: &dyn Model,
    results: &[u32],
    off: &[usize],
    batch: &mut [&mut ActiveSeq],
    ctx: &LogitsContext,
) -> Vec<Vec<u32>> {
    verify_pick_batch_inner(model, results, off, None, None, batch, ctx)
}

/// [`verify_pick_batch`] with per-member drafts (prefix-stop) and optional
/// overlapped precomputed grammar bitmasks for on-GPU batched sampling.
pub(in crate::scheduler) fn verify_pick_batch_prefix(
    model: &dyn Model,
    results: &[u32],
    off: &[usize],
    drafts_per_seq: &[Vec<u32>],
    pre_masks: Option<&[super::gpu_sample::SeqGrammarMasks]>,
    batch: &mut [&mut ActiveSeq],
    ctx: &LogitsContext,
) -> Vec<Vec<u32>> {
    verify_pick_batch_inner(
        model,
        results,
        off,
        Some(drafts_per_seq),
        pre_masks,
        batch,
        ctx,
    )
}

fn verify_pick_batch_inner(
    model: &dyn Model,
    results: &[u32],
    off: &[usize],
    drafts_per_seq: Option<&[Vec<u32>]>,
    pre_masks: Option<&[super::gpu_sample::SeqGrammarMasks]>,
    batch: &mut [&mut ActiveSeq],
    ctx: &LogitsContext,
) -> Vec<Vec<u32>> {
    let n = batch.len();
    let vocab = model.vocab_size();
    let mut done_picks: Vec<Option<Vec<u32>>> = vec![None; n];
    // 1. Greedy GPU-argmax fast paths (zero D2H, zero kernel launch).
    for (i, a) in batch.iter_mut().enumerate() {
        let ids = &results[off[i]..off[i + 1]];
        match fast(
            model,
            ids,
            a,
            ctx,
            off[i],
            CopyFailurePolicy::LegacyFallback,
        ) {
            Ok(Some(p)) => done_picks[i] = Some(p),
            Err(_) => done_picks[i] = Some(ids.to_vec()),
            Ok(None) => {}
        }
    }
    // 2. GPU batched BF16 sampling for all eligible `temp > 0` members (both
    //    unconstrained and grammar-constrained with precomputed masks) in ONE
    //    kernel launch — zero `[R, vocab]` D2H copy.
    super::gpu_sample::try_gpu_sample_batch(
        model,
        off,
        drafts_per_seq,
        pre_masks,
        batch,
        ctx,
        &mut done_picks,
    );
    // 3. Remaining members (non-neutral penalties, F2, boundary transitions)
    //    take the parallel zero-alloc CPU pipeline.
    let mut pool = ROW_BUFS.with(|b| std::mem::take(&mut *b.borrow_mut()));
    let mut jobs: Vec<(usize, Vec<u8>, &mut ActiveSeq)> = Vec::new();
    for (i, a) in batch.iter_mut().enumerate() {
        if done_picks[i].is_some() {
            continue;
        }
        let ids = &results[off[i]..off[i + 1]];
        let mut buf = pool.pop().unwrap_or_default();
        buf.resize(ids.len() * vocab * 2, 0);
        if copy_rows(model, off[i], ctx, &mut buf).is_ok() {
            jobs.push((i, buf, &mut **a));
        } else {
            done_picks[i] = Some(ids.to_vec());
            pool.push(buf);
        }
    }
    let run = |(i, buf, a): &mut (usize, Vec<u8>, &mut ActiveSeq), ctx: &LogitsContext| {
        let k = off[*i + 1] - off[*i];
        let drafts = drafts_per_seq
            .and_then(|all| all.get(*i))
            .map(Vec::as_slice)
            .filter(|d| !d.is_empty());
        (*i, slow(buf, k, vocab, a, ctx, drafts))
    };
    let done: Vec<(usize, Vec<u32>)> = if jobs.len() > 1 {
        let parts = ctx.parts();
        jobs.par_iter_mut()
            .map(|job| WORKER_SCRATCH.with(|scratch| run(job, &parts.bind(scratch))))
            .collect()
    } else {
        jobs.iter_mut().map(|job| run(job, ctx)).collect()
    };
    for (i, p) in done {
        done_picks[i] = Some(p);
    }
    pool.extend(jobs.into_iter().map(|(_, buf, _)| buf));
    ROW_BUFS.with(|b| *b.borrow_mut() = pool);
    done_picks
        .into_iter()
        .map(Option::unwrap_or_default)
        .collect()
}

#[cfg(test)]
#[path = "batch_tests.rs"]
mod tests;
