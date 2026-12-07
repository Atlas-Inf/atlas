// SPDX-License-Identifier: AGPL-3.0-only

//! Last-layer (`L = num_layers - 1`) early token crop for prefill (`llama.cpp` #33734).
//!
//! Once the final layer's attention writes all `T` tokens into the KV cache
//! (and QSA indexer cache), no downstream layer reads rows `0..T-1` of the
//! final layer's attention output, mHC streams, FFN/MoE, or `hc_head`:
//! - On intermediate chunks (`!is_last_chunk`), ALL `T` post-KV rows are dead
//!   (`SkipAll`) when prompt logprobs / DFlash capture / MTP prompt priming are off.
//! - On the final chunk (`is_last_chunk`), ONLY row `T - 1` is read by
//!   `final_norm_rows` + `lm_head` (`LastRowOnly`).
//!
//! Bit-exact (`0.0000` KL) and prefix-cache-safe (100% of KV & QSA cache writes run).

use std::cell::Cell;

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::types_layer::Qwen3AttentionLayer;
use crate::layer::ForwardContext;
use crate::layers::ops;
use crate::layers::qwen3_attention::HcWeights;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CropMode {
    Off,
    SkipAll,
    LastRowOnly,
}

thread_local! {
    static CROP_MODE: Cell<CropMode> = const { Cell::new(CropMode::Off) };
}

pub(crate) struct CropGuard(CropMode);

impl Drop for CropGuard {
    fn drop(&mut self) {
        CROP_MODE.with(|c| c.set(self.0));
    }
}

/// Enter a scoped last-layer crop state for one `layer.prefill(...)` call.
pub(crate) fn enter(eligible: bool, is_last_chunk: bool) -> CropGuard {
    let next = if !eligible {
        CropMode::Off
    } else if is_last_chunk {
        CropMode::LastRowOnly
    } else {
        CropMode::SkipAll
    };
    let prev = CROP_MODE.with(|c| c.replace(next));
    CropGuard(prev)
}

#[inline]
pub(crate) fn skip_all() -> bool {
    CROP_MODE.with(|c| c.get() == CropMode::SkipAll)
}

#[inline]
pub(crate) fn last_row_only() -> bool {
    CROP_MODE.with(|c| c.get() == CropMode::LastRowOnly)
}

impl Qwen3AttentionLayer {
    /// Run layer `L-1`'s post-attention mHC + FFN/MoE + `hc_head` on ONLY row
    /// `num_tokens - 1`, writing bit-identically into `hidden[num_tokens - 1]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_last_layer_tail_row(
        &self,
        hc: &HcWeights,
        attn_out: DevicePtr,
        hc_streams: DevicePtr,
        post: DevicePtr,
        comb: DevicePtr,
        hidden: DevicePtr,
        num_tokens: usize,
        h: usize,
        hc_mult: u32,
        eps: f32,
        block_norm: bool,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let last = num_tokens - 1;
        let hc_m = hc_mult as usize;
        // Copy row `last` to row 0 so row-0 standard ops (`hc_pre_prefill_site`
        // reads `ctx.buffers.hc_streams()` at offset 0) run cleanly on `n = 1`.
        ctx.gpu
            .copy_d2d_async(attn_out.offset(last * h * 2), attn_out, h * 2, stream)?;
        ctx.gpu.copy_d2d_async(
            hc_streams.offset(last * hc_m * h * 4),
            hc_streams,
            hc_m * h * 4,
            stream,
        )?;
        ctx.gpu
            .copy_d2d_async(post.offset(last * hc_m * 4), post, hc_m * 4, stream)?;
        if !comb.is_null() {
            ctx.gpu.copy_d2d_async(
                comb.offset(last * hc_m * hc_m * 4),
                comb,
                hc_m * hc_m * 4,
                stream,
            )?;
        }

        ops::hc_post_site(
            ctx.gpu,
            self.hc_post_k,
            hc,
            attn_out,
            hc_streams,
            post,
            comb,
            hc_streams,
            1,
            h as u32,
            stream,
        )?;
        let normed2 = ctx.buffers.norm_output();
        let ffn_norm = block_norm
            .then(|| self.hc_prefill_norm(&self.post_attn_norm, normed2, ctx))
            .flatten();
        let ffn_normed = self.hc_pre_prefill_site(&hc.ffn, hc, hidden, 1, ffn_norm, ctx, stream)?;
        if block_norm && !ffn_normed {
            ops::rms_norm(
                ctx.gpu,
                self.rms_norm_w_k,
                hidden,
                &self.post_attn_norm,
                normed2,
                1,
                h as u32,
                eps,
                stream,
            )?;
        } else if !block_norm {
            ctx.gpu.copy_d2d_async(hidden, normed2, h * 2, stream)?;
        }
        self.ffn
            .forward_prefill(normed2, 1, ctx, stream)
            .map_err(|e| anyhow::anyhow!("ffn.forward_prefill (last-layer crop) failed: {e}"))?;
        let dense_out = ctx.buffers.moe_output();
        ops::hc_post_site(
            ctx.gpu,
            self.hc_post_k,
            hc,
            dense_out,
            hc_streams,
            post,
            comb,
            hc_streams,
            1,
            h as u32,
            stream,
        )?;
        if let Some(ref head) = hc.head {
            ops::hc_head_site(
                ctx.gpu,
                self.hc_head_k,
                hc_streams,
                head,
                hc,
                hidden.offset(last * h * 2),
                ctx.buffers.hc_lowrank_scratch(),
                1,
                h as u32,
                eps,
                stream,
            )?;
        } else if ctx.config.model_type == "glm5_next" {
            self.hc_contract_prefill(
                hc_streams,
                hidden.offset(last * h * 2),
                1,
                hc_mult,
                ctx,
                stream,
            )?;
        }
        Ok(())
    }
}
