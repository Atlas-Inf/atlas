// SPDX-License-Identifier: AGPL-3.0-only

//! The staged B×gamma drafter tail: final norm, shared LM head and unbiased
//! per-row argmax (three pieces the rank-split batched propose puts its
//! swaps between), then the batch-wide DSpark Markov stage.

use anyhow::Result;

use super::BlockDiffusionDraftHead;

impl BlockDiffusionDraftHead {
    /// Stage final norm, shared LM head, and unbiased per-row argmax. The token
    /// buffer is consumed only by the forthcoming batch-wide Markov stage.
    pub(super) fn run_batched_tail_base(
        &self,
        batch_rows: u32,
        ctx: &crate::layer::ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.batched_final_norm(batch_rows, ctx, stream)?;
        self.batched_head_logits(batch_rows, ctx, stream)?;
        self.batched_argmax(batch_rows, ctx, stream)
    }

    /// The final norm of `batch_query_embed` into `batch_norm`.
    pub(super) fn batched_final_norm(
        &self,
        batch_rows: u32,
        ctx: &crate::layer::ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let hidden = u32::try_from(self.hidden_size)
            .map_err(|_| anyhow::anyhow!("DFlash hidden width exceeds u32"))?;
        crate::layers::ops::rms_norm(
            ctx.gpu,
            self.kernels.rms_norm,
            self.batch_query_embed,
            &self.norm,
            self.batch_norm,
            batch_rows,
            hidden,
            self.rms_norm_eps,
            stream,
        )
    }

    /// The shared LM head over `batch_norm` into `batch_logits`.
    pub(super) fn batched_head_logits(
        &self,
        batch_rows: u32,
        ctx: &crate::layer::ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.batched_head_logits_from(self.batch_norm, batch_rows, ctx, stream)
    }

    /// The shared LM head over `input` (`[batch_rows, hidden]` BF16) into `batch_logits`.
    pub(super) fn batched_head_logits_from(
        &self,
        input: spark_runtime::gpu::DevicePtr,
        batch_rows: u32,
        ctx: &crate::layer::ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let hidden = u32::try_from(self.hidden_size)
            .map_err(|_| anyhow::anyhow!("DFlash hidden width exceeds u32"))?;
        let vocab = u32::try_from(self.vocab_size)
            .map_err(|_| anyhow::anyhow!("DFlash vocab exceeds u32"))?;
        if let Some(fp8) = self
            .lm_head_shared_fp8
            .as_ref()
            .filter(|_| matches!(self.quant, super::DflashQuantization::Fp8Weights))
        {
            crate::layers::ops::fp8_gemm_n128_row_scaled(
                ctx.gpu,
                self.kernels.fp8_gemm_n128_row_scaled,
                input,
                fp8,
                self.batch_logits,
                batch_rows,
                vocab,
                hidden,
                stream,
            )?;
        } else if cfg!(atlas_hip)
            && !self.startup.native_batch_authoritative
            && batch_rows >= 32
            && self.lm_head_shared.0 != 0
        {
            // Wide batched propose on gfx1151 (32-64 rows): one hipBLASLt BF16
            // pass over the shared head (~4.8 ms) beats 4-8 waves of
            // w4a16_gemv_batch8 (~18 ms).
            spark_runtime::cublaslt::bf16_gemm_act_weight_t(
                input.0,
                self.lm_head_shared.0,
                self.batch_logits.0,
                batch_rows,
                vocab,
                hidden,
                stream,
            )?;
        } else if let Some(nvfp4) = self.lm_head_nvfp4.as_ref() {
            if !self.startup.native_batch_authoritative
                && batch_rows >= 32
                && ctx.buffers.max_batch_tokens() >= 128
                && let Some((head_sfb, in_scale)) = self.twins.lm_head_cutlass
                && !ctx.buffers.ffn_act_a().is_null()
                && !ctx.buffers.ffn_act_scale().is_null()
            {
                use spark_runtime::cutlass::{
                    Nvfp4Act, nvfp4_gemm_prequant, nvfp4_quant_act_scaled,
                };
                let a = Nvfp4Act {
                    packed: ctx.buffers.ffn_act_a().0,
                    sf: ctx.buffers.ffn_act_scale().0,
                };
                nvfp4_quant_act_scaled(input.0, a, batch_rows, hidden, in_scale, stream)?;
                nvfp4_gemm_prequant(
                    a,
                    head_sfb,
                    in_scale * nvfp4.weight_scale_2,
                    self.batch_logits.0,
                    batch_rows,
                    vocab,
                    hidden,
                    stream,
                )?;
                return Ok(());
            }
            if !self.startup.native_batch_authoritative
                && batch_rows >= 32
                && let Some((wt, ldb, kernel)) = self.twins.lm_head_nvfp4_t.as_ref()
            {
                crate::layers::ops::w4a16_gemm_n128_ldb(
                    ctx.gpu,
                    *kernel,
                    input,
                    wt,
                    self.batch_logits,
                    batch_rows,
                    vocab,
                    hidden,
                    *ldb,
                    stream,
                )?;
                return Ok(());
            }
            let kernel = super::batched_ctx::nvfp4_lm_head_wave_kernel(
                batch_rows,
                self.kernels.w4a16_gemv_batch4,
                self.kernels.w4a16_gemv_batch8,
                self.kernels.w4a16_gemv_batch16,
            );
            if kernel.0 != 0 {
                let wave = super::nvfp4::drafter_nvfp4_wave(
                    kernel,
                    batch_rows,
                    hidden,
                    self.startup.native_batch_authoritative,
                );
                let mut row = 0u32;
                while row < batch_rows {
                    let rows = (batch_rows - row).min(wave);
                    crate::layers::ops::w4a16_gemv_batchm(
                        ctx.gpu,
                        kernel,
                        input.offset(row as usize * hidden as usize * 2),
                        nvfp4,
                        self.batch_logits.offset(row as usize * vocab as usize * 2),
                        rows,
                        vocab,
                        hidden,
                        stream,
                    )?;
                    row += rows;
                }
            } else if self.startup.native_batch_authoritative {
                anyhow::bail!(
                    "Lightning DSpark exact NVFP4 LM-head batch kernel is unresolved for rows={batch_rows}; batch4/8/16 with <=16-row waves is mandatory"
                );
            } else {
                anyhow::ensure!(
                    self.kernels.w4a16_gemm.0 != 0,
                    "DFlash batched NVFP4 LM head kernel is unresolved"
                );
                crate::layers::ops::w4a16_gemm(
                    ctx.gpu,
                    self.kernels.w4a16_gemm,
                    input,
                    nvfp4,
                    self.batch_logits,
                    batch_rows,
                    vocab,
                    hidden,
                    stream,
                )?;
            }
        } else {
            // BF16 shared head (or its NVFP4/MXFP8 drafter twin) through the
            // same dispatch as the serial tail.
            self.project_head(ctx.gpu, input, self.batch_logits, batch_rows, stream)?;
        }
        Ok(())
    }

    /// Per-row argmax of `batch_logits` into `batch_tokens`.
    pub(super) fn batched_argmax(
        &self,
        batch_rows: u32,
        ctx: &crate::layer::ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let vocab = u32::try_from(self.vocab_size)
            .map_err(|_| anyhow::anyhow!("DFlash vocab exceeds u32"))?;
        crate::layers::ops::argmax_bf16_batch(
            ctx.gpu,
            self.kernels.argmax_batch,
            self.batch_logits,
            self.batch_tokens,
            vocab,
            batch_rows,
            vocab,
            stream,
        )
    }

    /// Apply DSpark Markov bias depth-serial and batch-wide. The draft rows
    /// (`draft_rows`) are overwritten in `batch_tokens`; an anchor row that is
    /// not a draft stays unbiased.
    pub(super) fn run_batched_markov(
        &self,
        batch_size: u32,
        ctx: &crate::layer::ForwardContext,
        stream: u64,
    ) -> Result<()> {
        if self.markov_rank == 0 {
            return Ok(());
        }
        let (w1, w2) = self
            .markov_w1
            .as_ref()
            .zip(self.markov_w2.as_ref())
            .ok_or_else(|| anyhow::anyhow!("DFlash batched Markov weights are missing"))?;
        anyhow::ensure!(
            !self.batch_markov_embed.is_null() && !self.batch_markov_bias.is_null(),
            "DFlash batched Markov scratch is null"
        );
        let rank = u32::try_from(self.markov_rank)
            .map_err(|_| anyhow::anyhow!("DFlash Markov rank exceeds u32"))?;
        let vocab = u32::try_from(self.vocab_size)
            .map_err(|_| anyhow::anyhow!("DFlash vocab exceeds u32"))?;
        let gamma =
            u32::try_from(self.gamma).map_err(|_| anyhow::anyhow!("DFlash gamma exceeds u32"))?;
        let row_stride = gamma
            .checked_mul(vocab)
            .ok_or_else(|| anyhow::anyhow!("DFlash Markov row stride overflow"))?;
        for depth in self.first_draft_row()..self.gamma {
            crate::layers::ops::batched_embed(
                ctx.gpu,
                self.kernels.batched_embed,
                self.batch_markov_prev,
                w1.weight,
                self.batch_markov_embed,
                batch_size,
                rank,
                stream,
            )?;
            crate::layers::ops::dense_gemv_batchm(
                ctx.gpu,
                self.kernels.dense_gemv_batchm,
                self.batch_markov_embed,
                w2,
                self.batch_markov_bias,
                batch_size,
                vocab,
                rank,
                vocab,
                stream,
            )?;
            crate::layers::ops::dflash_batch_add_depth_bias(
                ctx.gpu,
                self.kernels.batch_markov_add_bias,
                self.batch_logits,
                self.batch_markov_bias,
                batch_size,
                gamma,
                vocab,
                depth as u32,
                stream,
            )?;
            let logits_offset = depth
                .checked_mul(self.vocab_size)
                .and_then(|elements| elements.checked_mul(2))
                .ok_or_else(|| anyhow::anyhow!("DFlash Markov logits offset overflow"))?;
            crate::layers::ops::argmax_bf16_batch(
                ctx.gpu,
                self.kernels.argmax_batch,
                self.batch_logits.offset(logits_offset),
                self.batch_markov_prev,
                vocab,
                batch_size,
                row_stride,
                stream,
            )?;
            crate::layers::ops::dflash_batch_store_depth_tokens(
                ctx.gpu,
                self.kernels.batch_markov_store_tokens,
                self.batch_tokens,
                self.batch_markov_prev,
                batch_size,
                gamma,
                depth as u32,
                stream,
            )?;
        }
        Ok(())
    }
}
