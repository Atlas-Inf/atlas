// SPDX-License-Identifier: AGPL-3.0-only

//! Single-stream chunked-prefill body.
//!
//! Tries `mixed_forward` first when an active decode lane is available
//! (fuses 1 prefill chunk + N decode in one pass). Otherwise falls back
//! to plain `prefill_chunk` + EP broadcast.

use spark_model::traits::{Model, SequenceState};
use std::time::Instant;

use super::super::decode_logits_step::process_decode_logits;
use super::super::sample_first_token;
use super::super::types::{ActiveSeq, PrefillInProgress};

#[allow(clippy::too_many_arguments)]
pub(super) fn run_standard_chunk_loop(
    model: &dyn Model,
    p: &mut PrefillInProgress,
    idx: usize,
    active: &mut Vec<ActiveSeq>,
    max_prefill_tokens: usize,
    slice_budget: usize,
    prefill_stream: u64,
    prefill_event: u64,
    use_mtp: bool,
    use_self_speculative: bool,
    use_ngram_speculative: bool,
    think_end_token: Option<u32>,
    think_start_token: Option<u32>,
    tool_call_start_token: Option<u32>,
    tool_call_end_token: Option<u32>,
    adaptive_sampling: bool,
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    completed_indices: &mut Vec<(usize, Option<u32>)>,
    did_mixed_step: &mut bool,
    max_batch_tokens: usize,
    spec: &super::SpecStep,
    rode: &mut Vec<usize>,
) {
    // TQ+ InnerQ: poll once per chunk to see if calibration has banked
    // enough K² stats to finalize scales. The driver itself is idempotent
    // (no-op after activation), so calling on every chunk is cheap.
    // Group size = 128 = Qwen3 head_dim (the only currently-supported shape).
    super::poll_innerq(model);
    // Single chunk per call — the outer scheduler loop re-enters this
    // function on the very next iteration to advance the next stream
    // or the next chunk. This yield keeps fairness across pending
    // requests (Q12: avoids back-to-back chunked prefill monopolising
    // the scheduler).
    let remaining = p.prompt_tokens.len() - p.chunk_offset;
    // MLA correctness gate: Atlas has no `prefill_attention_paged_mla_*`
    // kernel; the existing MLA prefill at qwen3_attention/prefill.rs:1723
    // only attends over the current chunk's K/V, so multi-chunk prefill
    // silently corrupts attention output. Force single-chunk until a
    // paged-MLA prefill kernel lands. Hurts cold TTFT on long MLA
    // prompts but preserves correctness.
    let force_single_chunk = model.is_mla() && !model.supports_chunked_mla();
    let effective_max = if force_single_chunk {
        remaining
    } else {
        max_prefill_tokens
    };
    // Step 2 (spec): cap the chunk to the policy's prefill slice budget so a
    // fused mixed step stays under the TBT target. With ATLAS_HOLO_ALWAYS_MIXED
    // OFF the caller passes slice_budget == max_prefill_tokens, so this `.min`
    // is a no-op and the chunk cap is unchanged (byte-identical resting path).
    // MLA keeps its forced full-remaining chunk (correctness gate above) — the
    // slice budget never applies there.
    let decode_chunk_cap = if p.paused.is_none() {
        super::decode_share::max_chunk_while_decoding_for(!active.is_empty(), remaining)
    } else {
        None
    };
    let cap = if force_single_chunk {
        effective_max
    } else {
        let c = effective_max.min(slice_budget);
        decode_chunk_cap.map_or(c, |m| c.min(m))
    };
    let mut chunk_len = remaining.min(cap);
    // Land a chunk boundary on `ssm_tail_boundary` so the SSM snapshot saved
    // there is exactly what the NEXT turn's block-floored `matched_tokens`
    // looks up — otherwise the warm restore falls back to the coarse
    // --ssm-checkpoint-interval grid and replays ~254 SSM tokens per turn.
    // Suppressed when mid-chunk capture is ON (it captures in-pass, no clamp
    // needed) and when the abandoned ATLAS_SSM_TAIL_CKPT is OFF (default).
    if spark_runtime::ssm_tail_ckpt_enabled()
        && !spark_runtime::ssm_tail_midchunk_enabled()
        && let Some(bs) = model.kv_block_size()
        && let Some(tb) = spark_runtime::ssm_tail_boundary(p.prompt_tokens.len(), bs)
        && p.chunk_offset < tb
        && p.chunk_offset + chunk_len > tb
    {
        chunk_len = tb - p.chunk_offset;
    }
    // R11 fix 5: end non-last chunks on the model's prefill cut grid.
    chunk_len = model.align_prefill_chunk(p.chunk_offset, chunk_len, p.prompt_tokens.len());
    let mut is_last = p.chunk_offset + chunk_len >= p.prompt_tokens.len();
    // Align intermediate chunks to GDN WY4 boundary (4 tokens;
    // ATLAS_QWEN4EXP_PREFILL_ROWINV: 64, the GDN chunk), and to the
    // sequence-parallel row multiple.
    let multiple = model.prefill_row_multiple();
    if !is_last {
        chunk_len = super::super::chunk_align(chunk_len, multiple);
    } else {
        (chunk_len, is_last) = super::super::sp_final_cut(chunk_len, multiple);
    }

    // ── Mixed forward: fuse prefill chunk + decode in one pass ──
    // ATLAS_BISECT_NO_MIX=1 forces this branch to false so we can
    // diagnose whether the chunked-prefill+concurrent CUDA-700 lives
    // inside `mixed_forward` (active+prefill fused) vs the pure
    // decode-batch path.
    let no_mix_bisect = std::env::var("ATLAS_BISECT_NO_MIX")
        .map(|v| v == "1" || v.to_lowercase() == "true")
        .unwrap_or(false);
    // The spec gate here used to be the process-GLOBAL flags (`!use_mtp && ...`),
    // which meant a `--speculative` serve could NEVER fuse prefill with decode —
    // at any concurrency. But speculative execution is per-STEP: the scheduler
    // only runs a single-sequence spec step when `active.len() == 1`; at C>=2
    // those lanes are on plain batched decode anyway, so fusing is exactly as
    // safe as it is for a non-speculative serve. The correct predicate is "a
    // spec step would run this tick" (`SpecStep::blocks_mixed`, which also
    // holds a DFlash serve out at every width).
    //
    // Without this, one 8K prefill chunk froze every active decoder for the
    // whole chunk (mixed_forward never fired in any --speculative production
    // config) — the single largest scheduler-level concurrency gap found by
    // the 2026-07-25 architecture map.
    let any_spec = use_mtp || use_self_speculative || use_ngram_speculative;
    let spec_step_this_tick = spec.blocks_mixed(active.len(), any_spec);
    // mHC highway models: mixed_forward's decode portion runs the batched
    // decode paths, which the highway refuses — decode stalls during a
    // prefill chunk instead (v1 of #753 item B).
    let can_mix = !no_mix_bisect
        && !active.is_empty()
        && !model.is_ep()
        && !spec_step_this_tick
        && model.hc_mult() == 0;

    if can_mix {
        // Entering the mixed step under a speculative serve at C>=2: mirror the
        // decode-only arm's MTP->decode transition (mod.rs:636-647) EXACTLY.
        // A sequence that ran solo MTP just before a second request arrived
        // still carries `pending_drafts` and an in-flight async live-state
        // restore on the secondary stream; decoding it here without the clear
        // + sync would later verify STALE drafts against desynced SSM state
        // when concurrency drops back to 1.
        if any_spec {
            let had_drafts = active.iter().any(|a| !a.pending_drafts.is_empty());
            for a in active.iter_mut() {
                a.pending_drafts.clear();
                a.pending_draft_conf.clear();
            }
            if had_drafts && let Err(e) = model.sync_secondary() {
                tracing::error!("mtp->mixed sync_secondary: {e:#}");
            }
        }
        // Sort by SSM pool slot before building the batch, exactly as
        // `decode_step.rs` does for pure-decode steps. Without it the batched
        // GDN recurrence declines: its precondition is that the n sequences sit
        // in CONSECUTIVE pool slots IN SLICE ORDER, and retire+compaction packs
        // the slot SET while scrambling the ORDER (a finishing sequence's slot
        // is backfilled by the highest-slot survivor, which stays last in the
        // vec). Pure-decode steps healed this and mixed steps did not, so every
        // step for the duration of a prefill fell back to the per-seq loop —
        // measured 853 us/layer vs 618 batched, a 28% penalty on ~30 ms/step.
        // Reordering whole ActiveSeq elements keeps the post-decode
        // position->seq mapping consistent (same argument as decode_step.rs).
        if active.len() > 1 {
            active.sort_by_key(|a| a.seq.ssm_slot_idx().unwrap_or(a.seq.slot_idx));
        }
        let decode_tokens: Vec<u32> = active.iter().map(|a| a.last_token).collect();
        let mut decode_refs: Vec<&mut SequenceState> =
            active.iter_mut().map(|a| &mut a.seq).collect();
        let t0_mixed = Instant::now();

        match model.mixed_forward(
            &decode_tokens,
            &mut decode_refs,
            &p.prompt_tokens,
            &mut p.seq,
            p.chunk_offset,
            chunk_len,
            is_last,
            prefill_stream,
        ) {
            Ok(result) => {
                p.chunk_offset += chunk_len;
                tracing::info!(
                    "Mixed forward: prefill {}/{} tokens + {} decode",
                    p.chunk_offset,
                    p.prompt_tokens.len(),
                    decode_tokens.len(),
                );

                // Process prefill logits (if last chunk).
                if is_last {
                    // NOTE: the SSM-state normalize for the mixed path is done
                    // INSIDE mixed_forward on default_stream (the stream the GDN
                    // recurrence wrote h_state on) — for EVERY chunk including
                    // this last one. Normalizing here on prefill_stream raced
                    // those writes (the B1 failure, 0/12 token-for-token), so it
                    // is gone. Do NOT re-add it.
                    let _ = model.record_event(prefill_event, prefill_stream);
                    let _ = model.stream_wait_event(model.default_stream(), prefill_event);
                    // #131: grammar-constrain the FIRST token (and advance the
                    // matcher); no-op without a grammar.
                    // P1-4 (2026-07-09): thread the resolved `min_p` —
                    // previously a hardcoded 0.0 inside the sampler.
                    // Kill-switch: ATLAS_NO_MTP_MINP=1.
                    match sample_first_token(
                        model,
                        result.prefill_logits,
                        p.temperature,
                        p.top_k,
                        p.top_p,
                        p.min_p,
                        &crate::scheduler::min_tokens_ban::first_token_suppress(
                            &p.eos_tokens,
                            p.min_tokens,
                        ),
                        p.grammar_state.as_mut(),
                        &sched.levers.sampling(),
                    ) {
                        Ok(first) => {
                            tracing::info!("Mixed prefill first token: {first}");
                            completed_indices.push((idx, Some(first)));
                        }
                        Err(e) => {
                            tracing::error!("Mixed prefill sampling: {e:#}");
                            completed_indices.push((idx, None));
                        }
                    }
                }

                // Process decode logits for active sequences.
                let _ = model.record_event(prefill_event, prefill_stream);
                let _ = model.stream_wait_event(model.default_stream(), prefill_event);
                process_decode_logits(
                    model,
                    active,
                    result.decode_logits,
                    t0_mixed,
                    think_end_token,
                    think_start_token,
                    tool_call_start_token,
                    tool_call_end_token,
                    adaptive_sampling,
                    sched,
                );
                *did_mixed_step = true;
            }
            Err(e) => {
                tracing::error!("Mixed forward error: {e:#}");
                completed_indices.push((idx, None));
            }
        }
        return;
    }

    // ── Fused: the active DFlash owners' verify rows ride this chunk ──
    let verify_ctx = sched.verify_logits_ctx(
        think_end_token,
        think_start_token,
        tool_call_start_token,
        tool_call_end_token,
    );
    if p.paused.is_none()
        && super::run_fused::try_fused_chunk(
            model,
            p,
            idx,
            active,
            chunk_len,
            max_batch_tokens,
            spec,
            &verify_ctx,
            sched,
            completed_indices,
            rode,
        )
    {
        return;
    }

    // ── Standard path: prefill chunk only, decode separately ──
    // EP: the chunk command is broadcast (and re-sent after each agreed KV
    // refusal, resuming at recorded progress) by `prefill_preempt`.
    let layers = super::layer_yield::slice(&sched.levers, model, !active.is_empty(), p.paused);
    let began = Instant::now();
    let chunk_res = super::super::prefill_preempt::prefill_chunk_with_preemption(
        model,
        &p.prompt_tokens,
        &mut p.seq,
        p.disable_mtp,
        p.chunk_offset,
        p.chunk_offset + chunk_len,
        is_last,
        prefill_stream,
        active,
        layers,
    );
    // Its pass paused: this tick's decode step runs, then the same chunk.
    let Some(chunk_res) = super::layer_yield::settle(&mut p.paused, began, chunk_res) else {
        return;
    };
    match chunk_res {
        Ok(logits) => {
            p.chunk_offset = p.seq.seq_len.max(p.chunk_offset + chunk_len);
            tracing::info!(
                "Prefill chunk {}/{} tokens",
                p.chunk_offset,
                p.prompt_tokens.len(),
            );
            // Normalize SSM states after every chunk to prevent state drift
            // (R11 fix 4: except chunks wholly below a restored anchor).
            if model.normalize_after_chunk(&p.seq, p.chunk_offset)
                && let Err(e) =
                    super::super::prefill_normalization::continuation(model, &p.seq, prefill_stream)
            {
                tracing::warn!("SSM state normalization failed: {e:#}");
            }
            if is_last {
                let _ = model.record_event(prefill_event, prefill_stream);
                let _ = model.stream_wait_event(model.default_stream(), prefill_event);
                // #131: grammar-constrain the FIRST token (and advance the
                // matcher); no-op without a grammar.
                // P1-4 (2026-07-09): thread the resolved `min_p` —
                // previously a hardcoded 0.0 inside the sampler.
                // Kill-switch: ATLAS_NO_MTP_MINP=1.
                match sample_first_token(
                    model,
                    logits,
                    p.temperature,
                    p.top_k,
                    p.top_p,
                    p.min_p,
                    &crate::scheduler::min_tokens_ban::first_token_suppress(
                        &p.eos_tokens,
                        p.min_tokens,
                    ),
                    p.grammar_state.as_mut(),
                    &sched.levers.sampling(),
                ) {
                    Ok(first) => {
                        tracing::info!("Prefill first token: {first}");
                        completed_indices.push((idx, Some(first)));
                    }
                    Err(e) => {
                        tracing::error!("Chunked prefill argmax: {e:#}");
                        completed_indices.push((idx, None));
                    }
                }
            }
        }
        Err(e) => {
            tracing::error!("Prefill chunk error: {e:#}");
            completed_indices.push((idx, None));
        }
    }
}
