// SPDX-License-Identifier: AGPL-3.0-only

//! Q12 batched-prefill step: advance every prefilling stream by one chunk
//! in a single `model.prefill_batch_chunk` call. Records first-token sample
//! in `completed_indices` for any stream that just finished its last chunk.
//!
//! Phase 4a (default-impl wiring): the model's default `prefill_batch_chunk`
//! loops over single-stream `prefill_chunk`. No kernel batching yet — the
//! behavioural win is fairness (every stream advances per iteration vs the
//! FIFO `prefilling.first_mut()` starvation). Phase 2/3 replace the default
//! impl with batched kernel dispatch for true L2-amortised throughput.

use spark_model::traits::{Model, PrefillSlice};
use spark_runtime::gpu::DevicePtr;
use std::time::Instant;

use super::super::sample_prefill_token;
use super::super::types::PrefillInProgress;
use super::prefill_waves::{WaveGeom, plan_prefill_waves};

pub(super) fn run_batched_prefill_step(
    model: &dyn Model,
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    prefilling: &mut [PrefillInProgress],
    completed_indices: &mut Vec<(usize, Option<u32>)>,
    max_prefill_tokens: usize,
    max_batch_tokens: usize,
    prefill_stream: u64,
    prefill_event: u64,
) {
    // Per-chunk InnerQ finalize poll — see `phase_continue_prefills::poll_innerq`.
    super::poll_innerq(model);
    // Build per-stream chunk_len (capped at max_prefill_tokens) and
    // is_last_chunk flag, then construct PrefillSlice borrowing each
    // stream's prompt_tokens and seq.
    //
    // Capture per-stream chunk_len up-front so we can advance
    // `chunk_offset` after the model call (the slices borrow `&mut p.seq`
    // but not `&mut p.chunk_offset`, so post-call mutation is permitted
    // once the slices vec is dropped).
    let n = prefilling.len();
    let mut chunk_lens: Vec<usize> = Vec::with_capacity(n);
    let mut is_last_flags: Vec<bool> = Vec::with_capacity(n);
    // VARLEN batched prefill governs the wave planner below.
    let varlen = spark_model::layers::ops::prefill_varlen_enabled();
    for p in prefilling.iter() {
        let (chunk_len, is_last) = super::advance::chunk_of(model, p, max_prefill_tokens);
        chunk_lens.push(chunk_len);
        is_last_flags.push(is_last);
    }

    // Wave planning. VARLEN batched prefill (`--prefill-varlen-batch`) caps
    // the concatenated M of one forward at the prefill token budget (clamped
    // to the hidden-buffer arena) and groups streams by the model-side
    // admission geometry (shared chunk_start / is_last). Waves run
    // back-to-back within this tick, so every stream still advances one
    // chunk per tick. Flag OFF ⇒ exactly one wave holding every stream — the
    // pre-wave dispatch, byte-identical (pinned in prefill_waves tests).
    let wave_cap = max_prefill_tokens.min(max_batch_tokens).max(1);
    let geoms: Vec<WaveGeom> = prefilling
        .iter()
        .enumerate()
        .map(|(i, p)| WaveGeom {
            chunk_start: p.chunk_offset,
            chunk_len: chunk_lens[i],
            is_last: is_last_flags[i],
        })
        .collect();
    let waves = plan_prefill_waves(&geoms, varlen, wave_cap);
    let n_waves = waves.len();
    if varlen {
        // Engagement proof for serve-log diagnosis: one INFO line per tick
        // with the planned wave shapes. M per wave = Σ chunk_len of its
        // members — the row count every fused per-layer GEMM launches at
        // (assuming the model-side dispatch admits; it logs its own verdict
        // under target "atlas::q12").
        let wave_m: Vec<usize> = waves
            .iter()
            .map(|w| w.iter().map(|&i| chunk_lens[i]).sum())
            .collect();
        tracing::info!(
            "Varlen prefill waves: {n} streams -> {n_waves} wave(s), M per wave {wave_m:?} \
             (cap {wave_cap})"
        );
    }

    let t0_batch = Instant::now();
    for wave in waves {
        // Build PrefillSlice borrows for this wave's members. Each slice
        // borrows `&p.prompt_tokens` (immutable) and `&mut p.seq` from a
        // distinct `&mut PrefillInProgress`, which is sound because the
        // fields are disjoint; the filter keeps the borrows within the wave.
        let mut in_wave = vec![false; n];
        for &i in &wave {
            in_wave[i] = true;
        }
        let mut slices: Vec<PrefillSlice<'_>> = prefilling
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| in_wave[*i])
            .map(|(i, p)| PrefillSlice {
                prompt_tokens: &p.prompt_tokens,
                seq: &mut p.seq,
                chunk_start: p.chunk_offset,
                chunk_len: chunk_lens[i],
                is_last_chunk: is_last_flags[i],
            })
            .collect();

        let logits_per_stream = match model.prefill_batch_chunk(&mut slices, prefill_stream) {
            Ok(v) => v,
            Err(e) => {
                tracing::error!(
                    "Batched prefill error (wave of {} streams, {n} prefilling): {e:#}",
                    wave.len()
                );
                // Fail ONLY this wave's streams (freed in
                // `promote_completed_prefills`). Later waves are left
                // untouched — they have not advanced this tick and retry
                // next tick rather than dispatching after a failed forward.
                for &i in &wave {
                    completed_indices.push((i, None));
                }
                return;
            }
        };
        drop(slices); // release the &mut p.seq borrows so we can advance chunk_offset

        for (&i, logits) in wave.iter().zip(&logits_per_stream) {
            if logits.is_ok() {
                super::advance::end_chunk(model, &mut prefilling[i], chunk_lens[i], prefill_stream);
            }
        }

        // Sync prefill stream → default stream so subsequent decode sees
        // the prefill writes. Mirrors the existing single-stream path.
        let _ = model.record_event(prefill_event, prefill_stream);
        let _ = model.stream_wait_event(model.default_stream(), prefill_event);

        debug_assert_eq!(
            logits_per_stream.len(),
            wave.len(),
            "prefill_batch_chunk returned wrong logit count"
        );

        // Sample the first token where the prompt just completed — BEFORE the
        // next wave dispatches, because every wave reuses the same logits rows.
        for (&i, logits) in wave.iter().zip(logits_per_stream) {
            let p = &mut prefilling[i];
            let logits = match logits {
                Ok(logits) => logits,
                Err(e) => {
                    tracing::error!("Batched prefill[{i}/{n}] failed alone: {e:#}");
                    completed_indices.push((i, None));
                    continue;
                }
            };
            if !is_last_flags[i] {
                continue;
            }
            if logits == DevicePtr::NULL {
                tracing::error!(
                    "Batched prefill: stream {i} marked is_last but model returned NULL logits",
                );
                completed_indices.push((i, None));
                continue;
            }
            match sample_prefill_token(model, logits, p, &sched.levers.sampling()) {
                Ok(first) => {
                    tracing::info!(
                        "Batched prefill[{i}/{n}] first token: {first} (chunk_len={}, total_tokens={})",
                        chunk_lens[i],
                        p.prompt_tokens.len(),
                    );
                    completed_indices.push((i, Some(first)));
                }
                Err(e) => {
                    tracing::error!("Batched prefill[{i}] sampling: {e:#}");
                    completed_indices.push((i, None));
                }
            }
        }
    }

    let elapsed = t0_batch.elapsed().as_micros();
    if elapsed > 1000 {
        tracing::debug!("Batched prefill step: {n} streams, {n_waves} waves, {elapsed}µs total");
    }
}
