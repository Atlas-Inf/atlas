// SPDX-License-Identifier: AGPL-3.0-only

//! Hot-vocab DFlash2 draft LM head (`ATLAS_DFLASH_HOT_VOCAB=<N>`, e.g. `49152`).
//!
//! Qwen4's BPE tokenizer orders merges by frequency (`0..49088` covers core
//! ASCII, English, code, and JSON) and places all 33 special/chat/tool tokens
//! at the very end of the vocabulary (`248044..248076`). Quantizing and
//! projecting only `[0..N-64) U [vocab-64..vocab)` shrinks the NVFP4 draft LM
//! head 5× (286 MB -> 56.6 MB) and cuts selector logit scan bandwidth 5× while
//! mapping every candidate back to its exact full-vocab ID before the bilinear
//! codebook walk. Target verification remains 100% full-vocab (KL = 0.000000).

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::{BlockDiffusionDraftHead, DflashScratch};
use crate::layers::ops;
use crate::weight_map::{DenseWeight, QuantizedWeight};

/// Tail rows reserved at the top of `vocab_size` to capture all added/special
/// tokens (`<|im_end|>`, `<tool_call>`, `<think>`, etc.).
const HOT_TAIL_ROWS: usize = 64;

/// Draft-only pruned NVFP4 LM head and its companion hot-vocab selector kernels.
pub struct HotVocabHead {
    pub q4: QuantizedWeight,
    pub hot_vocab: u32,
    pub hot_split: u32,
    pub tail_offset: u32,
    /// Local-index → global token-id table for the frequency-ranked 49K
    /// layout (`NULL` on the prefix+tail layout, where the selectors use
    /// `hot_split`/`tail_offset` instead).
    pub hot_ids_dev: DevicePtr,
    pub k_single_conf: KernelHandle,
    pub k_batched_conf: KernelHandle,
}

/// The fewest batched sequences for which `lm_head_hot` pays: at C=1..3 the
/// full-vocab head is faster (the `D3` ablation measured -11% at C=1 for a
/// ~+1% gain at C>=8), so the batched tail keeps the full head there.
pub(super) const HOT_VOCAB_MIN_BATCH: u32 = 4;

fn hot_vocab_serves_batch(batch_size: u32) -> bool {
    batch_size >= HOT_VOCAB_MIN_BATCH
}

fn requested_hot_vocab(full_vocab: usize) -> Option<usize> {
    let raw = std::env::var("ATLAS_DFLASH_HOT_VOCAB").ok()?;
    let n: usize = raw.trim().parse().ok()?;
    if n >= 256 && n < full_vocab && n.is_multiple_of(128) && n > HOT_TAIL_ROWS {
        Some(n)
    } else {
        None
    }
}

impl BlockDiffusionDraftHead {
    /// Install a hot-vocab NVFP4 draft LM head when `ATLAS_DFLASH_HOT_VOCAB=<N>`
    /// is set and the target-local `dflash2_selector_hot` kernels are present.
    pub(super) fn install_hot_vocab_head(&mut self, gpu: &dyn GpuBackend) -> Result<bool> {
        let Some(hot_n) = requested_hot_vocab(self.vocab_size) else {
            return Ok(false);
        };
        // Batch-gated pair with `lm_head_nvfp4`: both heads may be installed
        // (the batched tail picks hot only at `batch_size >=
        // HOT_VOCAB_MIN_BATCH`, C=1 keeps the full-vocab head).
        if self.lm_head_shared.0 == 0
            || self.candidate_selector.is_none()
            || !self.startup.diagnostics.draft_conf
        {
            return Ok(false);
        }
        let k_single = crate::layers::try_kernel(
            gpu,
            "dflash2_selector_hot",
            "dflash2_candidate_selector_hot_conf",
        );
        let k_batched = crate::layers::try_kernel(
            gpu,
            "dflash2_selector_hot",
            "dflash2_candidate_selector_batched_hot_conf",
        );
        if k_single.0 == 0 {
            tracing::warn!(
                "ATLAS_DFLASH_HOT_VOCAB={hot_n} requested, but dflash2_selector_hot kernel is absent"
            );
            return Ok(false);
        }
        let (vocab, h) = (self.vocab_size, self.hidden_size);
        // Frequency-ranked 49,152-row table (Alssndr0 hot49152_mix): a full
        // gather gives every request's draft the core-token ordering a
        // fixed prefix cannot, so it serves every batch width — C=1 included.
        if hot_n == super::hot_vocab_table::QWEN4_HOT49K_LEN
            && let Some(ids) = super::hot_vocab_table::decode_qwen4_hot49k(vocab)?
        {
            let stream = gpu.default_stream();
            let hot_ids_dev = gpu.alloc(hot_n * 4)?;
            let id_bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
            let res = (|| -> Result<QuantizedWeight> {
                gpu.copy_h2d(&id_bytes, hot_ids_dev)?;
                let tmp_bf16 = gpu.alloc(hot_n * h * 2)?;
                let gather = ops::batched_embed(
                    gpu,
                    self.kernels.batched_embed,
                    hot_ids_dev,
                    self.lm_head_shared,
                    tmp_bf16,
                    hot_n as u32,
                    h as u32,
                    stream,
                );
                let q4 = gather.and_then(|_| {
                    crate::weight_map::quantize_to_nvfp4(
                        &DenseWeight { weight: tmp_bf16 },
                        hot_n,
                        h,
                        gpu,
                        gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?,
                        gpu.kernel(
                            "quantize_nvfp4",
                            crate::weight_loader::glm5_mode::weight_quantizer()?,
                        )?,
                        stream,
                    )
                });
                let sync = gpu.synchronize(stream);
                let _ = gpu.free(tmp_bf16);
                sync?;
                q4
            })();
            let q4 = match res {
                Ok(q4) => q4,
                Err(e) => {
                    let _ = gpu.free(hot_ids_dev);
                    return Err(e);
                }
            };
            tracing::info!(
                "DFlash hot-vocab NVFP4 head active: {hot_n}/{vocab} frequency-ranked rows (Alssndr0 hot49152_mix, Apache-2.0), batched_kernel={}",
                k_batched.0 != 0
            );
            self.twins.lm_head_hot = Some(HotVocabHead {
                q4,
                hot_vocab: hot_n as u32,
                hot_split: 0,
                tail_offset: 0,
                hot_ids_dev,
                k_single_conf: k_single,
                k_batched_conf: k_batched,
            });
            return Ok(true);
        }
        let hot_split = hot_n - HOT_TAIL_ROWS;
        let tail_start = vocab - HOT_TAIL_ROWS;
        let tail_offset = vocab - hot_n;
        let row_bytes = h * 2;
        let tmp_bf16 = gpu.alloc(hot_n * row_bytes)?;
        let res = (|| -> Result<QuantizedWeight> {
            let stream = gpu.default_stream();
            gpu.copy_d2d_async(self.lm_head_shared, tmp_bf16, hot_split * row_bytes, stream)?;
            gpu.copy_d2d_async(
                self.lm_head_shared.offset(tail_start * row_bytes),
                tmp_bf16.offset(hot_split * row_bytes),
                HOT_TAIL_ROWS * row_bytes,
                stream,
            )?;
            let q4 = crate::weight_map::quantize_to_nvfp4(
                &DenseWeight { weight: tmp_bf16 },
                hot_n,
                h,
                gpu,
                gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?,
                gpu.kernel(
                    "quantize_nvfp4",
                    crate::weight_loader::glm5_mode::weight_quantizer()?,
                )?,
                stream,
            )?;
            gpu.synchronize(stream)?;
            Ok(q4)
        })();
        let _ = gpu.free(tmp_bf16);
        let q4 = res?;
        tracing::info!(
            "DFlash hot-vocab NVFP4 head active: {hot_n}/{vocab} rows ([0..{hot_split}) U [{tail_start}..{vocab}), batched_kernel={})",
            k_batched.0 != 0
        );
        self.twins.lm_head_hot = Some(HotVocabHead {
            q4,
            hot_vocab: hot_n as u32,
            hot_split: hot_split as u32,
            tail_offset: tail_offset as u32,
            hot_ids_dev: DevicePtr::NULL,
            k_single_conf: k_single,
            k_batched_conf: k_batched,
        });
        Ok(true)
    }

    /// Single-sequence hot-vocab projection + confidence selector walk.
    /// Returns `Ok(true)` if served; `Ok(false)` falls through to full-vocab.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_single_hot_vocab_tail(
        &self,
        last_token: u32,
        ban_depth: u32,
        norm_noise: DevicePtr,
        gpu: &dyn GpuBackend,
        stream: u64,
        scratch: &DflashScratch,
        has_grammar: bool,
    ) -> Result<bool> {
        let Some(hot) = self.twins.lm_head_hot.as_ref() else {
            return Ok(false);
        };
        let Some(selector) = self.candidate_selector.as_ref() else {
            return Ok(false);
        };
        // The prefix+tail head stays batch-gated to C>=4 (the D3 ablation's
        // C=1 loss); the frequency-ranked 49K table covers the tokens a
        // prefix cannot, so it serves C=1 against the full-vocab twins too.
        if hot.hot_ids_dev.0 == 0
            && (self.lm_head_nvfp4.is_some() || self.twins.lm_head_q4.is_some())
        {
            return Ok(false);
        }
        if has_grammar
            || !self.startup.diagnostics.draft_conf
            || self.startup.diagnostics.block_dump
            || self.inkling.is_some()
            || scratch.dspine.is_some()
        {
            return Ok(false);
        }
        let gamma = self.gamma as u32;
        let h = self.hidden_size as u32;
        if !self.nvfp4_rows(
            gpu,
            &hot.q4,
            norm_noise,
            scratch.logits,
            gamma,
            hot.hot_vocab,
            h,
            stream,
        )? {
            return Ok(false);
        }
        selector.project_hidden(
            norm_noise,
            scratch.dflash2_projected_hidden,
            self.gamma,
            &|src, w, dst, m, n, k| self.drafter_dense_gemm(gpu, src, w, dst, m, n, k, stream),
        )?;
        let anchor = Self::selector_anchor(last_token, ban_depth, scratch);
        let mut launch = KernelLaunch::new(gpu, hot.k_single_conf)
            .grid([ops::dflash2_selector_splits(gamma), gamma, 1])
            .block([ops::dflash2_selector_build(selector.top_k)?.threads, 1, 1])
            .arg_ptr(scratch.logits)
            .arg_ptr(scratch.dflash2_projected_hidden)
            .arg_ptr(selector.predecessor_codebook.weight)
            .arg_ptr(selector.successor_codebook.weight)
            .arg_ptr(scratch.draft_tokens_dev)
            .arg_ptr(anchor.token_dev)
            .arg_ptr(anchor.ban_depth_dev)
            .arg_u32(gamma)
            .arg_u32(self.vocab_size as u32)
            .arg_u32(hot.hot_vocab)
            .arg_u32(hot.hot_split)
            .arg_u32(hot.tail_offset)
            .arg_ptr(hot.hot_ids_dev)
            .arg_u32(selector.rank as u32)
            .arg_u32(selector.top_k as u32);
        for id in anchor.end_ids {
            launch = launch.arg_u32(id);
        }
        launch
            .arg_ptr(scratch.dflash2_selector_scratch)
            .launch(stream)?;
        Ok(true)
    }

    /// Batched hot-vocab head projection + confidence selector walk (works for
    /// both full `self.gamma` and compacted `eff_gamma < self.gamma`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_batched_hot_vocab_tail(
        &self,
        batch_size: u32,
        gamma: u32,
        norm_in: DevicePtr,
        last_tokens: &[u32],
        has_end_ban: bool,
        ctx: &crate::layer::ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        let Some(hot) = self.twins.lm_head_hot.as_ref() else {
            return Ok(false);
        };
        let Some(selector) = self.candidate_selector.as_ref() else {
            return Ok(false);
        };
        // Batch gate (`D3` ablation): below `HOT_VOCAB_MIN_BATCH` sequences
        // the full-vocab head is faster AND drafts at full acceptance — but
        // only for the prefix+tail layout; the frequency-ranked 49K table
        // serves C=2..3 too.
        if hot.hot_ids_dev.0 == 0 && !hot_vocab_serves_batch(batch_size) {
            return Ok(false);
        }
        if !self.startup.diagnostics.draft_conf
            || self.batch_dflash2_projected == DevicePtr::NULL
            || self.batch_dflash2_selector_scratch == DevicePtr::NULL
        {
            return Ok(false);
        }
        let total_rows = batch_size * gamma;
        let hidden = self.hidden_size as u32;
        if !self.nvfp4_rows(
            ctx.gpu,
            &hot.q4,
            norm_in,
            self.batch_logits,
            total_rows,
            hot.hot_vocab,
            hidden,
            stream,
        )? {
            return Ok(false);
        }
        let rank = selector.rank as u32;
        let seq_hidden_bytes = (gamma as usize) * self.hidden_size * 2;
        let seq_projected_bytes = (gamma as usize) * selector.rank * 2;
        let joint_proj = total_rows >= super::small_m_gemm::DRAFTER_CUBLAS_MIN_M
            && !self.startup.native_batch_authoritative;
        if !joint_proj && (self.kernels.small_m_gemv || self.drafter_cublas) {
            for sequence in 0..batch_size as usize {
                self.drafter_dense_gemm(
                    ctx.gpu,
                    norm_in.offset(sequence * seq_hidden_bytes),
                    &selector.hidden_projection,
                    self.batch_dflash2_projected
                        .offset(sequence * seq_projected_bytes),
                    gamma,
                    rank,
                    hidden,
                    stream,
                )?;
            }
        } else {
            self.drafter_dense_gemm(
                ctx.gpu,
                norm_in,
                &selector.hidden_projection,
                self.batch_dflash2_projected,
                total_rows,
                rank,
                hidden,
                stream,
            )?;
        }

        let prev_gamma = self
            .batch_selector_gamma
            .swap(gamma, std::sync::atomic::Ordering::Relaxed);
        if prev_gamma != 0 && prev_gamma != gamma {
            ctx.gpu.memset_zero_async(
                self.batch_dflash2_selector_scratch,
                ops::dflash2_selector_scratch_bytes(self.gamma),
                stream,
            )?;
        }

        let vocab = self.vocab_size as u32;
        if hot.k_batched_conf.0 != 0
            && (!has_end_ban || !ops::DFLASH2_SELECTOR_BANS_END_TOKENS)
            && batch_size >= 2
            && selector.top_k <= ops::DFLASH2_SELECTOR_MAX_TOP_K
        {
            let out_stride_words = (self.draft_record_bytes() / 4) as u32;
            let conf_gamma = self.gamma as u32;
            KernelLaunch::new(ctx.gpu, hot.k_batched_conf)
                .grid([batch_size, 1, 1])
                .block([ops::DFLASH2_SELECTOR_THREADS, 1, 1])
                .arg_ptr(self.batch_logits)
                .arg_ptr(self.batch_dflash2_projected)
                .arg_ptr(selector.predecessor_codebook.weight)
                .arg_ptr(selector.successor_codebook.weight)
                .arg_ptr(self.batch_tokens)
                .arg_ptr(self.batch_markov_prev)
                .arg_u32(gamma)
                .arg_u32(out_stride_words)
                .arg_u32(conf_gamma)
                .arg_u32(vocab)
                .arg_u32(hot.hot_vocab)
                .arg_u32(hot.hot_split)
                .arg_u32(hot.tail_offset)
                .arg_ptr(hot.hot_ids_dev)
                .arg_u32(rank)
                .arg_u32(selector.top_k as u32)
                .launch(stream)?;
            return Ok(true);
        }

        let _ = last_tokens;
        let seq_logits_bytes = (gamma as usize) * (hot.hot_vocab as usize) * 2;
        let seq_token_bytes = self.draft_record_bytes();
        let end_ids = crate::traits::EosBan::model_end_ids();
        let threads = ops::dflash2_selector_build(selector.top_k)?.threads;
        for sequence in 0..batch_size as usize {
            let mut launch = KernelLaunch::new(ctx.gpu, hot.k_single_conf)
                .grid([ops::dflash2_selector_splits(gamma), gamma, 1])
                .block([threads, 1, 1])
                .arg_ptr(self.batch_logits.offset(sequence * seq_logits_bytes))
                .arg_ptr(
                    self.batch_dflash2_projected
                        .offset(sequence * seq_projected_bytes),
                )
                .arg_ptr(selector.predecessor_codebook.weight)
                .arg_ptr(selector.successor_codebook.weight)
                .arg_ptr(self.batch_tokens.offset(sequence * seq_token_bytes))
                .arg_ptr(self.batch_markov_prev.offset(sequence * 4))
                .arg_ptr(self.batch_ban_depth().offset(sequence * 4))
                .arg_u32(gamma)
                .arg_u32(vocab)
                .arg_u32(hot.hot_vocab)
                .arg_u32(hot.hot_split)
                .arg_u32(hot.tail_offset)
                .arg_ptr(hot.hot_ids_dev)
                .arg_u32(rank)
                .arg_u32(selector.top_k as u32);
            for id in end_ids {
                launch = launch.arg_u32(id);
            }
            launch
                .arg_ptr(self.batch_dflash2_selector_scratch)
                .launch(stream)?;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hot_vocab_batch_gate_flips_at_four() {
        for n in 0..4 {
            assert!(!hot_vocab_serves_batch(n), "n={n} keeps the full head");
        }
        for n in 4..64 {
            assert!(hot_vocab_serves_batch(n), "n={n} uses the hot head");
        }
    }
}
