// SPDX-License-Identifier: AGPL-3.0-only
//! Tail of `Qwen3SsmLayer::prefill_block_segs` — the step-10 output
//! projection GEMM and its TP/SP dispatch (`trait_prefill_block.rs` sibling,
//! split only for the 500 LoC cap).

use super::*;

impl Qwen3SsmLayer {
    /// `prefill_block_segs` step 10: `out_proj` the gated-norm output into
    /// `out_proj_buf` — piped reduce-scatter under SP, else the dispatch and
    /// the HeadParallel partial reduction.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_block_out_proj(
        &self,
        normed_out_buf: DevicePtr,
        out_proj_buf: DevicePtr,
        num_tokens: usize,
        value_dim: usize,
        h: usize,
        k: u32,
        ssm_layer_idx: usize,
        bf16: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        // ATLAS_QWEN4EXP_PREFILL_SP_RS_PIPE: under SP, out_proj by row
        // ranges, the peer's window first, its reduce-scatter on the wire
        // while the rest is projected (`layers::qwen4exp_sp_pipe`).
        if !self.out_proj_reduce_scatter_piped(
            ctx,
            normed_out_buf,
            out_proj_buf,
            [num_tokens, value_dim],
            stream,
        )? {
            self.prefill_out_proj_dispatch(
                ctx,
                normed_out_buf,
                out_proj_buf,
                k,
                h,
                value_dim,
                stream,
            )?;
            // GDN HeadParallel: reduce the row-parallel partial out_proj across TP
            // ranks (num_tokens × h BF16) before the residual add. No-op at tp=1.
            self.ssm_tp_all_reduce(out_proj_buf, num_tokens, ctx, stream)?;
        }
        // ATLAS_GDN_DUMP hook: SSM out_proj output — drift attribution.
        super::debug::maybe_dump_gdn_buf(
            ctx.gpu,
            out_proj_buf,
            (num_tokens - 1) * h * bf16,
            h,
            ssm_layer_idx,
            "out_proj",
            &super::debug::DUMP_GDN,
            stream,
        )?;
        Ok(())
    }
}
