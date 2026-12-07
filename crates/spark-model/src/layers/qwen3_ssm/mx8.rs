// SPDX-License-Identifier: AGPL-3.0-only

//! Native MXFP8 GDN projections (nvidia/Qwen3.8-Flash-Next-FP4-Local).
//!
//! That checkpoint ships `in_proj_qkv`, `in_proj_z` and `out_proj` as MXFP8.
//! A layer built from them holds [`Mx8Gdn`] and nothing else for those two
//! projections: `ssm.in_proj_qkvz` is NULL and every BF16 / FP8 / NVFP4 copy
//! is `None`. Each dispatch site checks `self.mx8` first, so the bytes the
//! checkpoint ships are the bytes every forward reads; a site that forgot
//! the check would launch on a NULL weight and fault, not compute quietly
//! with another copy.

use anyhow::{Result, ensure};
use spark_runtime::gpu::DevicePtr;

use super::Qwen3SsmLayer;
use crate::layer::ForwardContext;
use crate::layers::ops::qwen4exp_w8a8::{self, MxPrefill};
use crate::layers::ops::{self, Mxfp8Proj, Mxfp8ProjKernels, Mxfp8Scratch};

/// The MXFP8 `[Q|K|V|Z]` input projection (rows of `in_proj_qkv` then
/// `in_proj_z`, sequential) and `out_proj`, with the kernels that read them,
/// the shared BF16 scratch prefill expands into and, under
/// `ATLAS_QWEN4EXP_PREFILL_W8A8=1`, the W8A8 GEMMs prefill runs instead.
#[derive(Debug, Clone, Copy)]
pub struct Mx8Gdn {
    pub qkvz: Mxfp8Proj,
    pub out: Mxfp8Proj,
    /// Optional chunk-tiled decode copies (`ATLAS_QWEN4EXP_MXFP8_TILED=1`).
    pub qkvz_dec: Option<Mxfp8Proj>,
    pub out_dec: Option<Mxfp8Proj>,
    pub kernels: Mxfp8ProjKernels,
    pub scratch: Mxfp8Scratch,
    pub w8a8: Option<MxPrefill<2>>,
}

impl Qwen3SsmLayer {
    /// Install the MXFP8 projections. Refused unless the layer carries no
    /// other copy of either projection and its QKVZ output is sequential,
    /// which is the layout `in_proj_qkv || in_proj_z` rows produce.
    pub fn set_mx8_projections(&mut self, mx8: Mx8Gdn) -> Result<()> {
        ensure!(
            self.sequential_qkvz,
            "MXFP8 GDN: the QKVZ projection must be sequential [Q|K|V|Z]"
        );
        ensure!(
            self.ssm.in_proj_qkvz.weight.is_null()
                && self.out_proj_dense.is_none()
                && self.qkvz_nvfp4.is_none()
                && self.qkvz_fp8w.is_none()
                && self.out_proj_fp8w.is_none()
                && self.qkvz_fp8w_rowwise.is_none()
                && self.out_proj_fp8w_rowwise.is_none()
                && self.qkvz_q2.is_none(),
            "MXFP8 GDN: the layer already holds another copy of its projections"
        );
        let largest = mx8.qkvz.bf16_bytes().max(mx8.out.bf16_bytes());
        ensure!(
            !mx8.scratch.ptr.is_null() && mx8.scratch.bytes >= largest,
            "MXFP8 GDN: prefill scratch {} B is smaller than the {largest} B expansion",
            mx8.scratch.bytes
        );
        self.mx8 = Some(mx8);
        Ok(())
    }

    /// `dst[m, qkvz] = act[m, hidden] @ W_qkvz^T`, sequential `[Q|K|V|Z]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mx8_qkvz(
        &self,
        mx8: &Mx8Gdn,
        ctx: &ForwardContext,
        act: DevicePtr,
        dst: DevicePtr,
        m: usize,
        prefill: bool,
        stream: u64,
    ) -> Result<()> {
        let proj = if !prefill {
            mx8.qkvz_dec.as_ref().unwrap_or(&mx8.qkvz)
        } else {
            &mx8.qkvz
        };
        Self::mx8_proj(mx8, proj, ctx, act, dst, m, prefill, stream)
    }

    /// `dst[m, hidden] = act[m, value_dim] @ W_out^T`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mx8_out(
        &self,
        mx8: &Mx8Gdn,
        ctx: &ForwardContext,
        act: DevicePtr,
        dst: DevicePtr,
        m: usize,
        prefill: bool,
        stream: u64,
    ) -> Result<()> {
        let proj = if !prefill {
            mx8.out_dec.as_ref().unwrap_or(&mx8.out)
        } else {
            &mx8.out
        };
        Self::mx8_proj(mx8, proj, ctx, act, dst, m, prefill, stream)
    }

    /// A prefill pass takes the W8A8 GEMM where it is installed; everything
    /// else `mxfp8_proj`.
    #[allow(clippy::too_many_arguments)]
    fn mx8_proj(
        mx8: &Mx8Gdn,
        proj: &Mxfp8Proj,
        ctx: &ForwardContext,
        act: DevicePtr,
        dst: DevicePtr,
        m: usize,
        prefill: bool,
        stream: u64,
    ) -> Result<()> {
        if prefill
            && let Some(w) = &mx8.w8a8
            && w.project(ctx.gpu, ctx.buffers, proj, act, dst, m, stream)?
        {
            return Ok(());
        }
        ops::mxfp8_proj(
            ctx.gpu,
            &mx8.kernels,
            proj,
            act,
            dst,
            m,
            mx8.scratch,
            stream,
        )
    }

    /// Arm the collapse that writes rows `[row0, row0 + rows)` of `x`
    /// (`[total, hidden]`, the W8A8 projections' input) to emit their MXFP8
    /// image too (`ops::qwen4exp_w8a8::Producer`). `None` without W8A8.
    pub(crate) fn w8a8_producer(
        &self,
        ctx: &ForwardContext,
        x: DevicePtr,
        total: usize,
        row0: usize,
        rows: usize,
    ) -> Result<Option<qwen4exp_w8a8::Producer>> {
        if self.mx8.as_ref().is_none_or(|m| m.w8a8.is_none()) {
            return Ok(None);
        }
        let h = ctx.config.hidden_size;
        qwen4exp_w8a8::Producer::arm(ctx.buffers, x, total, row0, rows, h)
    }

    /// The `prefill_block_segs` fused-arm early-out: wires `deinterleaved`'s
    /// z_base and the caller's buffers into [`Self::try_fused_gnorm_mx8_out_proj`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_fused_gnorm_out(
        &self,
        deinterleaved: DevicePtr,
        key_dim: usize,
        bf16: usize,
        gdn_out_buf: DevicePtr,
        out_proj_buf: DevicePtr,
        nv: u32,
        vd: u32,
        eps: f32,
        num_tokens: usize,
        value_dim: usize,
        qkvz_size: u32,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        let z_base = deinterleaved.offset((key_dim * 2 + value_dim) * bf16);
        self.try_fused_gnorm_mx8_out_proj(
            gdn_out_buf,
            z_base,
            out_proj_buf,
            nv,
            vd,
            eps,
            num_tokens,
            value_dim,
            qkvz_size,
            ctx,
            stream,
        )
    }

    /// Fused GDN sigmoid gated-RMSNorm (`head_dim == 128`) -> MXFP8 E4M3 +
    /// cuBLASLt tiled scales -> W8A8 `out_proj` GEMM, eliminating the
    /// intermediate `[T, value_dim]` BF16 write/read and `mxfp8_quant_act_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_fused_gnorm_mx8_out_proj(
        &self,
        gdn_out: DevicePtr,
        z_base: DevicePtr,
        out_proj_buf: DevicePtr,
        nv: u32,
        vd: u32,
        eps: f32,
        num_tokens: usize,
        value_dim: usize,
        qkvz_size: u32,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        if ctx.config.output_gate_type != "sigmoid"
            || vd != 128
            || num_tokens == 0
            || !value_dim.is_multiple_of(32)
            || crate::layers::glm_sp::current().is_some()
            || crate::layers::ple::dump::tapping()
            || std::env::var_os("ATLAS_GDN_DUMP").is_some()
        {
            return Ok(false);
        }
        let Some(mx8) = self.mx8.as_ref() else {
            return Ok(false);
        };
        let Some(out_op) = mx8.w8a8.as_ref().and_then(|w| w.find(&mx8.out)) else {
            return Ok(false);
        };
        let k = crate::layers::try_shipped_kernel(
            ctx.gpu,
            "mxfp8_fused_epilogue",
            "gated_rms_norm_prefill_warp_sigmoid_mx",
        );
        if k.0 == 0 {
            return Ok(false);
        }
        let Ok(act) = ops::mx_act_scratch(ctx.buffers, num_tokens, value_dim) else {
            return Ok(false);
        };
        let inner_pad = ops::mx_lt_inner_pad(value_dim) as u32;
        let items = (nv as u64) * (num_tokens as u64);
        spark_runtime::kernel_args::KernelLaunch::new(ctx.gpu, k)
            .grid([items.div_ceil(8) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(gdn_out)
            .arg_ptr(z_base)
            .arg_ptr(self.ssm.norm.weight)
            .arg_ptr(act.q)
            .arg_ptr(act.sf)
            .arg_u32(vd)
            .arg_f32(eps)
            .arg_u32(value_dim as u32)
            .arg_u32(qkvz_size)
            .arg_u32(nv)
            .arg_u32(num_tokens as u32)
            .arg_u32(inner_pad)
            .launch(stream)?;
        out_op.gemm(act, out_proj_buf, num_tokens, stream)?;
        self.ssm_tp_all_reduce(out_proj_buf, num_tokens, ctx, stream)?;
        Ok(true)
    }
}
