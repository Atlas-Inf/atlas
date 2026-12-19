// SPDX-License-Identifier: AGPL-3.0-only

//! Prompt-token logprob collection for legacy `/v1/completions`
//! `echo` + `logprobs` (loglikelihood scoring — lm-eval et al.).
//!
//! During prefill the `hidden` buffer holds one row per processed chunk
//! position, but only the LAST row is normally projected to logits.
//! When `seq.collect_prompt_logprobs` is set, this helper projects EVERY
//! prompt position through final-norm + LM head in ≤32-row batches
//! (`buffers.logits()` holds only `min(m, 32)` rows — see
//! `spark-runtime/src/buffers/sizes.rs`), copies each batch D2H, and
//! extracts `log P(tokens[i+1] | tokens[..=i])` plus top-k alternatives.
//!
//! MUST run inside `prefill_chunk_dispatch` BEFORE `prefill_b_finalize_last`:
//! it clobbers `buffers.logits()` and `buffers.norm_output()`, both of
//! which `finalize_last` re-derives fresh for the first sampled token.
//! Collecting requests bypass the prefix cache (see `prefix_lookup.rs`)
//! so every position is guaranteed a live hidden row.

use anyhow::{Result, ensure};

use super::super::super::types::TransformerModel;
use crate::layers::ops;
use crate::traits::{SequenceState, extract_bf16};

/// Rows projected per LM-head batch. `buffers.logits()` is sized for
/// `min(m, 32)` rows; every real serve config has m ≥ 32.
const BATCH_ROWS: usize = 32;

impl TransformerModel {
    /// Collect prompt-token logprobs for one prefill chunk. No-op unless
    /// `seq.collect_prompt_logprobs` is set. Appends to
    /// `seq.prompt_logprobs` (one entry per position scoring the NEXT
    /// prompt token; the final prompt position — whose target is the
    /// first generated token — is excluded).
    pub(in crate::model) fn collect_prompt_logprobs_chunk(
        &self,
        tokens: &[u32],
        seq: &mut SequenceState,
        chunk_start: usize,
        proc_start: usize,
        proc_count: usize,
        stream: u64,
    ) -> Result<()> {
        let Some(k) = seq.collect_prompt_logprobs else {
            return Ok(());
        };
        // Prefix bypass guarantees the whole chunk was computed: hidden
        // row r ↔ absolute prompt position chunk_start + r. A partial
        // proc range would silently misalign rows — fail fast instead.
        ensure!(
            proc_start == chunk_start,
            "prompt-logprob collection requires a full-recompute chunk \
             (proc_start {proc_start} != chunk_start {chunk_start}); \
             prefix-cache bypass failed"
        );

        let h = self.config.hidden_size;
        let v = self.config.vocab_size;
        let elem = 2usize; // BF16 hidden rows (matches finalize_last)
        let hidden = self.buffers.hidden_states();

        // Score positions chunk_start..min(chunk_end, prompt_len-1):
        // position p's logits predict tokens[p+1]; the last prompt
        // position's target is the first GENERATED token → excluded.
        let last_scored_excl = tokens.len().saturating_sub(1);
        let rows_to_score = proc_count.min(last_scored_excl.saturating_sub(chunk_start));
        if rows_to_score == 0 {
            return Ok(());
        }

        let mut host = vec![0u8; BATCH_ROWS * v * 2];
        // ATLAS_GLM_DET_TRACE: one hash over every scored row's logits.
        let mut det = crate::det_trace::on().then(crate::det_trace::Hasher::new);
        let mut start = 0usize;
        while start < rows_to_score {
            let count = (rows_to_score - start).min(BATCH_ROWS);
            let batch_hidden = hidden.offset((start) * h * elem);
            let normed = self.buffers.norm_output();
            self.final_norm_rows(batch_hidden, normed, count as u32, stream)?;
            self.lm_head_batched(normed, count as u32, self.buffers.logits(), stream)?;
            self.gpu.synchronize(stream)?;
            let bytes = &mut host[..count * v * 2];
            self.gpu.copy_d2h(self.buffers.logits(), bytes)?;
            if let Some(det) = det.as_mut() {
                det.update(bytes);
            }
            if count >= 4 {
                let workers = std::thread::available_parallelism()
                    .map_or(4, |n| n.get())
                    .min(8)
                    .min(count);
                let chunk_sz = count.div_ceil(workers);
                let mut parts: Vec<Vec<crate::traits::PromptTokenLogprob>> =
                    (0..workers).map(|_| Vec::new()).collect();
                std::thread::scope(|scope| {
                    for (wi, out) in parts.iter_mut().enumerate() {
                        let lo = wi * chunk_sz;
                        let hi = ((wi + 1) * chunk_sz).min(count);
                        if lo >= hi {
                            continue;
                        }
                        let slice = &bytes[lo * v * 2..hi * v * 2];
                        let toks =
                            &tokens[chunk_start + start + lo + 1..chunk_start + start + hi + 1];
                        scope.spawn(move || {
                            out.reserve(hi - lo);
                            for (j, &target) in toks.iter().enumerate() {
                                let row = &slice[j * v * 2..(j + 1) * v * 2];
                                out.push(extract_bf16(row, target, k as usize, v));
                            }
                        });
                    }
                });
                for part in parts {
                    seq.prompt_logprobs.extend(part);
                }
            } else {
                for j in 0..count {
                    let target = tokens[chunk_start + start + j + 1];
                    let row = &bytes[j * v * 2..(j + 1) * v * 2];
                    seq.prompt_logprobs
                        .push(extract_bf16(row, target, k as usize, v));
                }
            }
            start += count;
        }
        if let Some(det) = det {
            let scored = (0, rows_to_score);
            crate::det_trace::tap_hashed("plogits", scored, rows_to_score * v * 2, det.finish());
        }
        Ok(())
    }

    /// Run `collect_prompt_logprobs_chunk` AFTER `prefill_b_finalize_last`,
    /// preserving the last-token logits row and post-norm hidden row so TP/EP
    /// collectives in `lm_head_tp` finish across ranks with zero skew.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::model) fn collect_prompt_logprobs_after_finalize(
        &self,
        out: spark_runtime::gpu::DevicePtr,
        tokens: &[u32],
        seq: &mut SequenceState,
        chunk_start: usize,
        proc_start: usize,
        proc_count: usize,
        stream: u64,
    ) -> Result<()> {
        if seq.collect_prompt_logprobs.is_none() {
            return Ok(());
        }
        let mut saved_logits = vec![0u8; self.config.vocab_size * 2];
        let mut saved_normed = vec![0u8; self.config.hidden_size * 2];
        self.gpu.synchronize(stream)?;
        self.gpu.copy_d2h(out, &mut saved_logits)?;
        self.gpu
            .copy_d2h(self.buffers.norm_output(), &mut saved_normed)?;
        self.collect_prompt_logprobs_chunk(
            tokens,
            seq,
            chunk_start,
            proc_start,
            proc_count,
            stream,
        )?;
        self.gpu.copy_h2d_async(&saved_logits, out, stream)?;
        self.gpu
            .copy_h2d_async(&saved_normed, self.buffers.norm_output(), stream)?;
        self.gpu.synchronize(stream)
    }
}
