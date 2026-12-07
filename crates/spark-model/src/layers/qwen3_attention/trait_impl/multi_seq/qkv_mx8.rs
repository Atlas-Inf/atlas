// SPDX-License-Identifier: AGPL-3.0-only

//! Multi-sequence / verify Q, K, V on native MXFP8 weights (FP4-Local).
//!
//! The same shape as `qkv_fp8.rs`: each projection runs once over all `n`
//! rows into a contiguous scratch (one weight pass per eight rows, every row
//! bit-identical to single-token decode), the gated `[Q|gate]` rows are
//! split, then rows are copied into the per-sequence `qkv_buf` layout.

use anyhow::Result;

use super::ctx::MultiSeqCtx;
use crate::layers::ops;
use crate::layers::qwen3_attention::Qwen3AttentionLayer;

impl Qwen3AttentionLayer {
    /// `Ok(false)`, nothing launched, unless the layer's projections are MXFP8.
    pub(super) fn ms_qkv_batch_mx8(&self, c: &MultiSeqCtx<'_>) -> Result<bool> {
        if self.q_weight.as_ref().and_then(|w| w.as_mxfp8()).is_none() {
            return Ok(false);
        }
        let MultiSeqCtx {
            fwd,
            n,
            stream,
            nq,
            nkv,
            hd,
            bf16,
            q_proj_dim,
            q_proj_bytes,
            per_seq_qkv,
            normed,
            qkv_buf,
            ..
        } = *c;
        let q_scratch = fwd.buffers.ssm_qkvz();
        let kv_bytes = (nkv * hd) as usize * bf16;
        let k_scratch = fwd.buffers.attn_output();
        let v_scratch = k_scratch.offset(n * kv_bytes);
        let _w8a8_qkv_reuse = (n > ops::MXFP8_PROJ_MAX_GEMV_ROWS
            && ops::qwen4exp_w8a8::wide_fast())
        .then(ops::qwen4exp_w8a8::begin_quant_reuse);
        let mut fused_qkv = false;
        if n <= ops::MXFP8_PROJ_MAX_GEMV_ROWS
            && let (Some(q_p), Some(k_p), Some(v_p), Some(rt)) = (
                self.q_weight.as_ref().and_then(|w| w.as_mxfp8()),
                self.k_weight.as_ref().and_then(|w| w.as_mxfp8()),
                self.v_weight.as_ref().and_then(|w| w.as_mxfp8()),
                self.mx8_rt.as_ref(),
            )
            && rt.kernels.tc[0].0 != 0
        {
            let resolve = |p: &crate::weight_map::Mxfp8Proj| -> crate::weight_map::Mxfp8Proj {
                rt.decode_tiled
                    .as_ref()
                    .and_then(|pairs| pairs.iter().find(|(k, _)| *k == p.w.data).map(|(_, d)| *d))
                    .unwrap_or(*p)
            };
            let (qd, kd, vd) = (resolve(q_p), resolve(k_p), resolve(v_p));
            let nk = ops::native_kernels(fwd.gpu);
            if qd.w.tiled == kd.w.tiled
                && qd.w.tiled == vd.w.tiled
                && qd.k == kd.k
                && qd.k == vd.k
                && nk.mx_multi.complete(qd.w.tiled)
            {
                let parts = [
                    ops::MxPart::mx(&qd.w, q_scratch, qd.n as usize),
                    ops::MxPart::mx(&kd.w, k_scratch, kd.n as usize),
                    ops::MxPart::mx(&vd.w, v_scratch, vd.n as usize),
                ];
                ops::mx_multi_rows(
                    fwd.gpu,
                    &nk.mx_multi,
                    qd.w.tiled,
                    normed,
                    &parts,
                    n,
                    qd.k as usize,
                    stream,
                )?;
                fused_qkv = true;
            }
        }
        if !fused_qkv {
            for (w, out) in [
                (self.q_weight.as_ref(), q_scratch),
                (self.k_weight.as_ref(), k_scratch),
                (self.v_weight.as_ref(), v_scratch),
            ] {
                self.try_mx8(fwd, w, normed, out, n, true, stream)
                    .unwrap_or_else(|| anyhow::bail!("MXFP8 q_proj with a non-MXFP8 k/v_proj"))?;
            }
        }
        drop(_w8a8_qkv_reuse);
        let k_pack = if !self.q_lora_active()
            && hd.is_multiple_of(8)
            && q_proj_dim.is_multiple_of(8)
            && (nkv * hd).is_multiple_of(8)
            && (per_seq_qkv / bf16).is_multiple_of(8)
            && q_scratch != qkv_buf
            && k_scratch != qkv_buf
        {
            crate::layers::try_kernel(fwd.gpu, "qwen4_qkv_qsa_fast", "qkv_deinterleave_pack_rows")
        } else {
            spark_runtime::gpu::KernelHandle(0)
        };
        if k_pack.0 != 0 {
            spark_runtime::kernel_args::KernelLaunch::new(fwd.gpu, k_pack)
                .grid([n as u32, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(q_scratch)
                .arg_ptr(k_scratch)
                .arg_ptr(v_scratch)
                .arg_ptr(qkv_buf)
                .arg_u32(nq)
                .arg_u32(hd)
                .arg_u32(q_proj_dim)
                .arg_u32(nkv * hd)
                .arg_u32((per_seq_qkv / bf16) as u32)
                .arg_u32(u32::from(self.gated))
                .launch(stream)?;
            return Ok(true);
        }
        if self.gated && !self.q_lora_active() {
            ops::deinterleave_qg(
                fwd.gpu,
                self.deinterleave_qg_k,
                q_scratch,
                n as u32,
                nq,
                hd,
                q_proj_dim,
                stream,
            )?;
        }
        for row in 0..n {
            let q_out = qkv_buf.offset(row * per_seq_qkv);
            let k_out = q_out.offset(q_proj_bytes);
            let v_out = k_out.offset(kv_bytes);
            let copy = |src: spark_runtime::gpu::DevicePtr, dst, bytes| {
                fwd.gpu.copy_d2d_async(src, dst, bytes, stream)
            };
            copy(q_scratch.offset(row * q_proj_bytes), q_out, q_proj_bytes)?;
            copy(k_scratch.offset(row * kv_bytes), k_out, kv_bytes)?;
            copy(v_scratch.offset(row * kv_bytes), v_out, kv_bytes)?;
        }
        Ok(true)
    }
}
