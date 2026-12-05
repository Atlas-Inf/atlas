// SPDX-License-Identifier: AGPL-3.0-only

//! Output-projection GEMM dispatch for `Qwen3SsmLayer::prefill_inner`.
//!
//! Hoisted from `trait_prefill.rs` to keep that file under the 500 LoC cap.
//! The single helper `prefill_out_proj_dispatch` mirrors the original
//! Section 10 block 1:1: routes through dense / FP8 (with `n128_m128` fast
//! path for k>128) / NVFP4-transposed / NVFP4 paths based on which weight
//! variant is loaded.

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::Qwen3SsmLayer;
use crate::layer::ForwardContext;
use crate::layers::ops;

impl Qwen3SsmLayer {
    /// GDN HeadParallel tensor-parallel all-reduce of the row-parallel
    /// `out_proj` output.
    ///
    /// Each TP rank ran the GDN scan over its LOCAL value-head slice and
    /// projected with the row-parallel `out_proj` (columns = local value_dim),
    /// so its `[num_tokens, h]` BF16 buffer holds a PARTIAL sum over the full
    /// hidden dim. Summing across ranks reconstructs the complete SSM output,
    /// exactly mirroring attention's post-`o_proj` reduce
    /// (`qwen3_attention/trait_impl/decode_inner.rs`). Must run BEFORE the
    /// residual add / post-norm that consumes `out_proj_buf`.
    ///
    /// No-op when `tp_world_size == 1` or no communicator is present (single
    /// GPU, or a path that already holds the complete output).
    pub(super) fn ssm_tp_all_reduce(
        &self,
        out_proj_buf: DevicePtr,
        num_tokens: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        // Sequence-parallel prefill (`layers::glm_sp`, qwen4_exp): a
        // reduce-scatter into this rank's rows, at `sp.local(out_proj_buf)`.
        if let Some(sp) = crate::layers::glm_sp::current().filter(|sp| sp.total() == num_tokens) {
            return sp.reduce_scatter(out_proj_buf, ctx.config.hidden_size, ctx, stream);
        }
        if ctx.config.tp_world_size > 1
            && let Some(comm) = ctx.comm
        {
            // BF16 [num_tokens, hidden_size] — same byte count attention
            // reduces after o_proj.
            let bytes = num_tokens * ctx.config.hidden_size * 2;
            comm.all_reduce_async(out_proj_buf.0, bytes, stream)?;
        }
        Ok(())
    }

    /// Whether out_proj's prefill rows do not depend on the rows beside
    /// them: the dense BF16 arm (the tile kernel, or under the k-chain pin a
    /// cuBLASLt k-chain kernel with the same bytes per row at every row
    /// count), or native MXFP8 on W8A8 (`ATLAS_QWEN4EXP_PREFILL_W8A8`:
    /// per-row activation quant and in-order kernels). Native MXFP8 without
    /// it is not: a short range takes the GEMV tiers, a tall one the
    /// expansion and GEMM.
    pub(super) fn out_proj_rows_independent(&self) -> bool {
        match &self.mx8 {
            Some(mx8) => mx8.w8a8.is_some(),
            None => self.out_proj_dense.is_some(),
        }
    }

    /// The out_proj and the SP reduce-scatter of a qwen4_exp chunk, pipelined
    /// (`ATLAS_QWEN4EXP_PREFILL_SP_RS_PIPE`): the GEMM by row ranges, the
    /// window the peer needs first. Taken only where a range's rows are the
    /// whole pass's bytes ([`Self::out_proj_rows_independent`]), so every
    /// byte is the unsplit GEMM + reduce-scatter's.
    /// `Ok(false)`: not taken, nothing launched.
    pub(super) fn out_proj_reduce_scatter_piped(
        &self,
        ctx: &ForwardContext,
        normed_out_buf: DevicePtr,
        out_proj_buf: DevicePtr,
        [num_tokens, value_dim]: [usize; 2],
        stream: u64,
    ) -> Result<bool> {
        let h = ctx.config.hidden_size;
        let fp8_rowwise = std::env::var("ATLAS_FP8_ROWWISE").as_deref() == Ok("1")
            && self.out_proj_fp8w_rowwise.is_some();
        let Some(sp) = crate::layers::glm_sp::current().filter(|sp| sp.total() == num_tokens)
        else {
            return Ok(false);
        };
        if fp8_rowwise || ctx.dispatch.cutlass_nvfp4_ssm_out || !self.out_proj_rows_independent() {
            return Ok(false);
        }
        crate::layers::qwen4exp_sp_pipe::compute_and_reduce_scatter(
            sp,
            out_proj_buf,
            h,
            ctx,
            stream,
            |r0, n, s| {
                self.prefill_out_proj_dispatch(
                    ctx,
                    normed_out_buf.offset(r0 * value_dim * 2),
                    out_proj_buf.offset(r0 * h * 2),
                    n as u32,
                    h,
                    value_dim,
                    s,
                )
            },
            |_| Ok(()),
        )
    }

    pub(super) fn prefill_out_proj_dispatch(
        &self,
        ctx: &ForwardContext,
        normed_out_buf: DevicePtr,
        out_proj_buf: DevicePtr,
        k: u32,
        h: usize,
        value_dim: usize,
        stream: u64,
    ) -> Result<()> {
        // Native MXFP8 (FP4-Local): the layer's only out_proj.
        if let Some(mx8) = self.mx8.as_ref() {
            return self.mx8_out(
                mx8,
                ctx,
                normed_out_buf,
                out_proj_buf,
                k as usize,
                true,
                stream,
            );
        }
        let force_w8a8 = matches!(std::env::var("ATLAS_FP8_W8A8").ok().as_deref(), Some("1"));
        // PER-ROW FP8 from the checkpoint (`ATLAS_FP8_ROWWISE=1`), dequantised
        // once to BF16 — see the matching arm in `trait_prefill_proj.rs` for
        // why BF16 and not the row-wise FP8 GEMM. First because it is the only
        // arm that never re-quantises. Gated on the PREFILL opt-in env: the
        // field is also installed by ATLAS_GDN_FP8_DECODE for DECODE-only use,
        // where routing prefill through cuBLASLt would be wrong (and faults on
        // the HIP compat shim).
        let fp8_rowwise_prefill = matches!(
            std::env::var("ATLAS_FP8_ROWWISE").ok().as_deref(),
            Some("1")
        );
        if fp8_rowwise_prefill && let Some(ref fp8w) = self.out_proj_fp8w_rowwise {
            return ops::cublas_bf16_proj(
                ctx.gpu,
                ctx.derived,
                normed_out_buf,
                fp8w,
                out_proj_buf,
                k,
                h as u32,
                value_dim as u32,
                stream,
            );
        }
        if self.out_proj_dense.is_none()
            && self.try_bf16mma(
                super::prefill_bf16mma::OUT_PROJ,
                ctx,
                [normed_out_buf, out_proj_buf],
                k,
                stream,
            )?
        {
            return Ok(());
        }
        if ctx.dispatch.cutlass_nvfp4_ssm_out
            && let Some(ref nvfp4_t) = self.out_proj_nvfp4_t
            && !self.nvfp4_decode_only
        {
            ops::log_cutlass_nvfp4_route(ctx.gpu, "ssm_out_nvfp4", k, h as u32, value_dim as u32);
            ops::cutlass_nvfp4_proj(
                ctx,
                normed_out_buf,
                nvfp4_t,
                out_proj_buf,
                k,
                h as u32,
                value_dim as u32,
                stream,
            )
        } else if ctx.dispatch.cutlass_nvfp4_ssm_out
            && !self.fp8w_decode_only
            && let Some(ref fp8w) = self.out_proj_fp8w
        {
            ops::log_cutlass_nvfp4_route(ctx.gpu, "ssm_out_fp8pack", k, h as u32, value_dim as u32);
            ops::cutlass_nvfp4_proj_from_fp8(
                ctx,
                normed_out_buf,
                fp8w,
                out_proj_buf,
                k,
                h as u32,
                value_dim as u32,
                stream,
            )
        } else if let Some(ref dense_out) = self.out_proj_dense {
            // SSM out_proj is kept BF16 dense for accuracy (decode uses FP8
            // block-scaled, prefill stays BF16). On native HIP, hipBLASLt
            // first (2.3x faster than the tile kernel at the Flash-Next
            // 2560x6144 shape, 2026-10-04) with the tensor-core
            // dense_gemm_bf16_pipelined kernel (~40x vs the old scalar
            // dense_gemm, identical BF16 math, cosine=1.0) as fallback.
            #[cfg(atlas_hip)]
            return ops::hip_bf16_proj_or(
                "ssm_out_proj",
                normed_out_buf,
                dense_out.weight,
                out_proj_buf,
                k,
                h as u32,
                value_dim as u32,
                stream,
                || {
                    ops::dense_gemm_bf16_pipelined(
                        ctx.gpu,
                        self.dense_gemm_pipelined_k,
                        normed_out_buf,
                        dense_out,
                        out_proj_buf,
                        k,
                        h as u32,
                        value_dim as u32,
                        stream,
                    )
                },
            );
            #[cfg(not(atlas_hip))]
            {
                // ATLAS_LT_KCHAIN_PIN (qwen4_exp, >= 2048 rows): the tile kernel's
                // own in-order k-chain on a faster cuBLASLt kernel, byte for byte
                // (TP2, 16016 x 2560 x 3072: 4.24 -> 3.46 ms a layer).
                if ctx.config.model_type == "qwen4_exp"
                    && k >= 2048
                    && spark_runtime::cublaslt::bf16_gemm_act_weight_t_kchain(
                        normed_out_buf.0,
                        dense_out.weight.0,
                        out_proj_buf.0,
                        k,
                        h as u32,
                        value_dim as u32,
                        stream,
                    )?
                {
                    return Ok(());
                }
                ops::dense_gemm_bf16_pipelined(
                    ctx.gpu,
                    self.dense_gemm_pipelined_k,
                    normed_out_buf,
                    dense_out,
                    out_proj_buf,
                    k,
                    h as u32,
                    value_dim as u32,
                    stream,
                )
            }
        } else if force_w8a8
            && let Some(ref fp8w) = self.out_proj_fp8w
            && self.per_token_group_quant_fp8_k.0 != 0
            && self.fp8_gemm_t_blockscaled_k.0 != 0
        {
            tracing::debug!(
                "ssm prefill: out_proj via W8A8+FP32-epilogue (M={k} K={h} N={value_dim})"
            );
            let m = k as usize;
            let k_dim = h;
            // Persistent arena scratch (no per-projection alloc/sync/free).
            let a_fp8_buf = ctx.buffers.fp8_act();
            let a_scale_buf = ctx.buffers.fp8_act_scale();
            debug_assert!(m * k_dim <= ctx.buffers.fp8_act_bytes());
            ops::per_token_group_quant_fp8(
                ctx.gpu,
                self.per_token_group_quant_fp8_k,
                normed_out_buf,
                a_fp8_buf,
                a_scale_buf,
                k,
                k_dim as u32,
                stream,
            )?;
            ops::fp8_gemm_t_blockscaled(
                ctx.gpu,
                self.fp8_gemm_t_blockscaled_k,
                a_fp8_buf,
                a_scale_buf,
                fp8w.weight,
                fp8w.row_scale,
                out_proj_buf,
                k,
                value_dim as u32,
                h as u32,
                stream,
            )?;
            Ok(())
        } else if let Some(ref fp8w) = self.out_proj_fp8w
            && self.w8a16_gemm_pipelined_k.0 != 0
        {
            ops::w8a16_gemm_pipelined(
                ctx.gpu,
                self.w8a16_gemm_pipelined_k,
                normed_out_buf,
                fp8w.weight,
                fp8w.row_scale,
                out_proj_buf,
                k,
                h as u32,
                value_dim as u32,
                stream,
            )
        } else if let Some(ref fp8w) = self.out_proj_fp8w
            && fp8w.scale_format == crate::weight_map::WeightQuantFormat::Fp8BlockScaled
            && (k > 128 || self.out_proj_fp8w_t.is_none())
            && self.w8a16_gemm_n_m128_k.0 != 0
        {
            // NON-transposed FP8 m128 (gfx1151): reads native B[N,K] k-contiguous
            // + block_scale[N/128,K/128] directly — contiguous smem stores, no
            // strided bank-conflicting writes. Preferred over out_proj_fp8w_t.
            ops::w8a16_gemm_n_m128(
                ctx.gpu,
                self.w8a16_gemm_n_m128_k,
                normed_out_buf,
                fp8w.weight,
                fp8w.row_scale,
                out_proj_buf,
                k,
                h as u32,
                value_dim as u32,
                stream,
            )
        } else if let Some(ref fp8t) = self.out_proj_fp8w_t {
            // Coalesced transposed-FP8 path (native-FP8 GDN checkpoints) — same
            // argument as the QKVZ arm: `w8a16_gemm_t` reads B_t[K,N] coalesced,
            // replacing the strided `w8a16_gemm` below. Ordered after
            // `w8a16_gemm_pipelined` (NVIDIA cp.async) so that path still wins
            // where built; on gfx1151 it is absent and this arm takes over.
            // At M>128 the 128x128-tile `w8a16_gemm_t_m128` variant halves the
            // B re-read traffic vs the 64x64 base tile (same layout, bigger
            // CTA footprint) — identical to the QKVZ arm's selection rule.
            if k > 128 && self.w8a16_gemm_t_m128_k.0 != 0 {
                ops::w8a16_gemm_n128_m128(
                    ctx.gpu,
                    self.w8a16_gemm_t_m128_k,
                    normed_out_buf,
                    fp8t.weight_t,
                    fp8t.scale_t,
                    out_proj_buf,
                    k,
                    h as u32,
                    value_dim as u32,
                    stream,
                )
            } else {
                ops::w8a16_gemm_t(
                    ctx.gpu,
                    self.w8a16_gemm_t_k,
                    normed_out_buf,
                    fp8t.weight_t,
                    fp8t.scale_t,
                    out_proj_buf,
                    k,
                    h as u32,
                    value_dim as u32,
                    stream,
                )
            }
        } else if let Some(ref nvfp4_t) = self.out_proj_nvfp4_t
            && !self.nvfp4_decode_only
        {
            // Coalesced transposed-NVFP4 path — same provenance argument as the
            // QKVZ arm: `out_proj_nvfp4_t` exists only for native-NVFP4
            // checkpoints, so it is the native precision and reads half the
            // B-side bytes of the strided FP8 GEMM below. Ordered after
            // `w8a16_gemm_pipelined` so NVIDIA keeps its cp.async path; on
            // gfx1151 that kernel is absent and this arm takes over.
            ops::w4a16_gemm_n128(
                ctx.gpu,
                self.w4a16_gemm_t_k,
                normed_out_buf,
                nvfp4_t,
                out_proj_buf,
                k,
                h as u32,
                value_dim as u32,
                stream,
            )
        } else if let Some(ref fp8w) = self.out_proj_fp8w
            && self.w8a16_gemm_k.0 != 0
        {
            ops::w8a16_gemm(
                ctx.gpu,
                self.w8a16_gemm_k,
                normed_out_buf,
                fp8w.weight,
                fp8w.row_scale,
                out_proj_buf,
                k,
                h as u32,
                value_dim as u32,
                stream,
            )
        } else if let Some(fp8) = self.out_proj_fp8 {
            if k > 128 {
                ops::fp8_gemm_n128_m128(
                    ctx.gpu,
                    self.fp8_gemm_t_m128_k,
                    normed_out_buf,
                    fp8,
                    out_proj_buf,
                    k,
                    h as u32,
                    value_dim as u32,
                    stream,
                )
            } else {
                ops::fp8_gemm_n128(
                    ctx.gpu,
                    self.fp8_gemm_k,
                    normed_out_buf,
                    fp8,
                    out_proj_buf,
                    k,
                    h as u32,
                    value_dim as u32,
                    stream,
                )
            }
        } else {
            ops::w4a16_gemm(
                ctx.gpu,
                self.w4a16_gemm_k,
                normed_out_buf,
                &self.ssm.out_proj,
                out_proj_buf,
                k,
                h as u32,
                value_dim as u32,
                stream,
            )
        }
        .map_err(|e| anyhow::anyhow!("ssm prefill: out_proj GEMM failed: {e}"))
    }
}
impl Qwen3SsmLayer {
    /// Step 9 of `prefill_block_segs`: the batched gated RMSNorm launch and
    /// its `ATLAS_GDN_DUMP` hook (post-gnorm value-space dump; downstream
    /// `prefill_out_proj_dispatch` consumes `normed` as
    /// `[num_tokens, value_dim]` rows).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_gated_rms_norm(
        &self,
        gdn_out_buf: DevicePtr,
        z_base: DevicePtr,
        normed_out_buf: DevicePtr,
        num_tokens: usize,
        value_dim: usize,
        nv: usize,
        vd: usize,
        eps: f32,
        k: u32,
        qkvz_size: u32,
        ssm_layer_idx: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        ops::gated_rms_norm_prefill(
            ctx.gpu,
            [
                self.gated_rms_norm_prefill_k,
                self.gated_rms_norm_prefill_warp_k,
            ],
            gdn_out_buf,
            z_base,
            &self.ssm.norm,
            normed_out_buf,
            nv as u32,
            vd as u32,
            eps,
            k,
            value_dim as u32,
            qkvz_size,
            stream,
        )?;
        super::debug::maybe_dump_gdn_buf(
            ctx.gpu,
            normed_out_buf,
            (num_tokens - 1) * value_dim * 2,
            value_dim,
            ssm_layer_idx,
            "gnorm",
            &super::debug::DUMP_GNORM,
            stream,
        )
    }
}
