// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

impl LingDecoderLayer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_kda_rows(
        &self,
        hidden: DevicePtr,
        residual: DevicePtr,
        num_tokens: usize,
        states: &[LingKdaState],
        verify_snapshots: &[(DevicePtr, DevicePtr)],
        ctx: &ForwardContext<'_>,
        stream: u64,
    ) -> Result<()> {
        self.run_kda_rows_ks(
            hidden,
            residual,
            num_tokens,
            states,
            None,
            verify_snapshots,
            ctx,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_kda_rows_ks(
        &self,
        hidden: DevicePtr,
        residual: DevicePtr,
        num_tokens: usize,
        states: &[LingKdaState],
        ks: Option<&[usize]>,
        verify_snapshots: &[(DevicePtr, DevicePtr)],
        ctx: &ForwardContext<'_>,
        stream: u64,
    ) -> Result<()> {
        let plane_bytes = num_tokens * LING_KDA_PROJECTION_SIZE * 2;
        let sizes = ctx.buffers.sizes();
        ensure!(
            4 * plane_bytes <= sizes.ssm_qkvz && 4 * plane_bytes <= sizes.ssm_deinterleaved,
            "Ling KDA prefill arena is too small for {num_tokens} rows"
        );
        ensure!(
            num_tokens * LING_KDA_HEADS * 2 <= sizes.ssm_ba,
            "Ling KDA beta arena is too small for {num_tokens} rows"
        );
        ensure!(
            num_tokens * self.hidden_size * 2 <= sizes.attn_output,
            "Ling KDA output arena is too small for {num_tokens} rows"
        );
        let scratch = LingKdaPrefillScratch {
            qkv_planes: ctx.buffers.ssm_qkvz(),
            qkv: ctx.buffers.ssm_qkvz(),
            conv_planes: ctx.buffers.ssm_deinterleaved(),
            raw_gate: ctx.buffers.ssm_qkvz().offset(3 * plane_bytes),
            raw_beta: ctx.buffers.ssm_ba(),
            gate: ctx.buffers.ssm_deinterleaved().offset(3 * plane_bytes),
            recurrent: ctx.buffers.ssm_deinterleaved(),
            gated: ctx.buffers.ssm_qkvz(),
            output: ctx.buffers.attn_output(),
        };
        let projection = LingProjectionScratch::new(
            ctx.buffers.fp8_act(),
            ctx.buffers.fp8_act_bytes(),
            ctx.buffers.fp8_act_scale(),
            sizes.fp8_act_scale,
        );
        let normed = ctx.buffers.norm_output();
        ops::rms_norm_residual(
            ctx.gpu,
            self.rms_norm_residual_k,
            hidden,
            &self.input_norm,
            normed,
            residual,
            num_tokens as u32,
            self.hidden_size as u32,
            ctx.config.rms_norm_eps as f32,
            stream,
        )?;
        // The A16 prompt path can retain KDA state in registers through a tile.
        // The original FP8 checkpoint keeps its scalar reduction order.
        let a16 = ctx
            .config
            .quantization_config
            .as_ref()
            .is_some_and(|q| q.quant_method != "fp8");
        let fp32_workspace = (a16
            && states.len() == 1
            && num_tokens >= 32
            && sizes.expert_down_out >= 4 * plane_bytes + num_tokens * LING_KDA_HEADS * 4)
            .then(|| ctx.buffers.expert_down_out());
        let attn = match &self.attention {
            LingAttention::Kda { layer, .. } => layer.forward_prefill_ks(
                ctx.gpu,
                normed,
                num_tokens,
                states,
                ks,
                verify_snapshots,
                fp32_workspace,
                scratch,
                projection,
                stream,
            )?,
            LingAttention::Mla { .. } => unreachable!("KDA prefill called on MLA layer"),
        };
        self.finish_prefill_ffn(hidden, residual, attn, num_tokens, ctx, stream)
    }

    pub(super) fn finish_prefill_ffn(
        &self,
        hidden: DevicePtr,
        residual: DevicePtr,
        attn: DevicePtr,
        num_tokens: usize,
        ctx: &ForwardContext<'_>,
        stream: u64,
    ) -> Result<()> {
        let h_bytes = self.hidden_size * 2;
        // The attention result is complete before the post-attention norm, so
        // the whole token matrix can be normalized in one launch.  This also
        // makes the arena's `norm_output` a stable input for the batched FFN.
        ops::residual_add_rms_norm(
            ctx.gpu,
            self.residual_add_rms_norm_k,
            hidden,
            attn,
            &self.post_attn_norm,
            ctx.buffers.norm_output(),
            residual,
            num_tokens as u32,
            self.hidden_size as u32,
            ctx.config.rms_norm_eps as f32,
            stream,
        )?;

        let batched = if let Some(ffn) = &self.dense_ffn {
            ffn.forward_batched(ctx.buffers.norm_output(), num_tokens, ctx, stream)?;
            true
        } else if let FfnComponent::LingMoe(ffn) = &self.ffn {
            if ffn.supports_batched_prefill() {
                self.ffn
                    .forward_batched(ctx.buffers.norm_output(), num_tokens, ctx, stream)?;
                true
            } else {
                false
            }
        } else {
            false
        };
        if batched {
            ops::residual_add(
                ctx.gpu,
                self.residual_add_k,
                hidden,
                ctx.buffers.moe_output(),
                (num_tokens * self.hidden_size) as u32,
                stream,
            )?;
            return Ok(());
        }

        // Strict FP8 dense and the original paged FP8 Ling path retain their
        // one-token ordering/host staging fallback, but consume the already
        // computed row from the matrix norm output.
        for token in 0..num_tokens {
            let hidden_t = hidden.offset(token * h_bytes);
            let ffn_input = ctx.buffers.norm_output().offset(token * h_bytes);
            let ffn_out = match &self.dense_ffn {
                Some(ffn) => ffn.forward(ffn_input, ctx, stream)?,
                None => self.routed_forward(ffn_input, ctx, stream)?,
            };
            ops::residual_add(
                ctx.gpu,
                self.residual_add_k,
                hidden_t,
                ffn_out,
                self.hidden_size as u32,
                stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn run_mla_prefill(
        &self,
        hidden: DevicePtr,
        residual: DevicePtr,
        num_tokens: usize,
        kv_cache: &mut PagedKvCache,
        seq_len_start: usize,
        kv_write_start: usize,
        ctx: &ForwardContext<'_>,
        stream: u64,
    ) -> Result<()> {
        let meta = ctx
            .attn_metadata
            .ok_or_else(|| anyhow::anyhow!("Ling MLA prefill requires AttnMetadataDev"))?;
        ensure!(meta.num_seqs == 1, "Ling MLA prefill expects one sequence");
        ensure!(
            kv_write_start <= num_tokens,
            "Ling MLA prefill write floor {kv_write_start} exceeds {num_tokens} rows"
        );
        let LingAttention::Mla {
            weights,
            config,
            kernels,
            scratch,
            ..
        } = &self.attention
        else {
            unreachable!("MLA prefill called on KDA layer");
        };
        let mut scratch = *scratch;
        scratch.projection = LingProjectionScratch::new(
            ctx.buffers.fp8_act(),
            ctx.buffers.fp8_act_bytes(),
            ctx.buffers.fp8_act_scale(),
            ctx.buffers.sizes().fp8_act_scale,
        );
        let normed = ctx.buffers.norm_output();
        let attn = ctx.buffers.attn_output();
        let h_bytes = self.hidden_size * 2;
        ensure!(
            num_tokens * h_bytes <= ctx.buffers.sizes().attn_output,
            "Ling MLA prefill exceeds attention arena"
        );
        ops::rms_norm_residual(
            ctx.gpu,
            self.rms_norm_residual_k,
            hidden,
            &self.input_norm,
            normed,
            residual,
            num_tokens as u32,
            self.hidden_size as u32,
            ctx.config.rms_norm_eps as f32,
            stream,
        )?;
        let (scratch, tile_rows) = scratch.prompt_tile(
            *config,
            ctx.buffers.expert_down_out(),
            ctx.buffers.sizes().expert_down_out,
            num_tokens,
        );
        for first in (0..num_tokens).step_by(tile_rows) {
            let rows = tile_rows.min(num_tokens - first);
            let metadata = AttnMetadataDev {
                positions: meta.positions.offset(first * 4),
                positions_h: meta.positions_h.offset(first * 4),
                positions_w: meta.positions_w.offset(first * 4),
                slot: meta.slot.offset(first * 8),
                ..meta
            };
            weights.forward_rows(
                *config,
                *kernels,
                ctx.gpu,
                kv_cache,
                self.attention_layer_idx.expect("Ling MLA needs a KV layer"),
                metadata,
                normed.offset(first * h_bytes),
                Some(attn.offset(first * h_bytes)),
                scratch,
                rows as u32,
                kv_write_start.saturating_sub(first).min(rows) as u32,
                Some((seq_len_start + first) as u32),
                stream,
            )?;
        }
        self.finish_prefill_ffn(hidden, residual, attn, num_tokens, ctx, stream)
    }
}
