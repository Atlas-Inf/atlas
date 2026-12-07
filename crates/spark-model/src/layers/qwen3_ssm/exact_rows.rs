// SPDX-License-Identifier: AGPL-3.0-only

//! `ATLAS_QWEN4EXP_BATCH_FAST` (`model/qwen4exp_batch_fast.rs`) and the dense
//! exact verify (`ATLAS_EXACT_VERIFY`, `model/exact_verify.rs`): the GDN
//! layer's two big projections over several rows with single-row decode's
//! arithmetic per row.
//!
//! `ssm_forward` (serial decode) projects one row with `w8a16_gemv` (FP8
//! block-scaled copy), `w4a16_gemv[_sw]` (NVFP4) or `dense_gemv_bf16` (BF16),
//! in that order of preference. Each has a batched GEMV whose rows are those
//! bytes — `w8a16_gemv_batch4/16`, the `w4a16_gemv_batchN` tiers,
//! `dense_gemv_bf16_batchm` and its 16/32-row twins (`ops::Qwen4ExpWideRows`)
//! — that reads the weight once per launch. The
//! multi-sequence decode and the batched verifies take cuBLASLt / tile GEMMs
//! at some widths instead, which are not; under the switch both come here.

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::Qwen3SsmLayer;
use crate::layer::ForwardContext;
use crate::layers::ops;

/// Which projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GdnProj {
    /// `in_proj_qkvz`: `[rows, hidden] -> [rows, qkvz]` (sequential layout).
    Qkvz,
    /// `out_proj`: `[rows, value_dim] -> [rows, hidden]`.
    Out,
}

impl Qwen3SsmLayer {
    /// `rows` rows of `input` through projection `proj` into `output` (rows
    /// contiguous at the projection's width), each row byte-identical to
    /// `ssm_forward`'s single-row GEMV. `Ok(false)`, nothing launched, when
    /// the switch is off or serial decode would take an arm this has no
    /// exact batched twin for (Q2, interleaved QKVZ, `ATLAS_GDN_FP8_DECODE`):
    /// the caller keeps its own dispatch.
    ///
    /// Native MXFP8 projections (`mx8`) are handled here whatever the switch
    /// says: they are the layer's only copy, and `mxfp8_proj_batchm` rows are
    /// the single-row kernel's bytes, so the exact path is the only path.
    pub(super) fn exact_rows_proj(
        &self,
        proj: GdnProj,
        input: DevicePtr,
        output: DevicePtr,
        rows: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        if let Some(mx8) = self.mx8.as_ref() {
            let p = match proj {
                GdnProj::Qkvz => &mx8.qkvz,
                GdnProj::Out => &mx8.out,
            };
            if rows > ops::MXFP8_PROJ_MAX_GEMV_ROWS
                && ops::qwen4exp_w8a8::wide_fast()
                && let Some(w) = &mx8.w8a8
                && w.project(ctx.gpu, ctx.buffers, p, input, output, rows, stream)?
            {
                return Ok(true);
            }
            let dec_p = match proj {
                GdnProj::Qkvz => mx8.qkvz_dec.as_ref().unwrap_or(p),
                GdnProj::Out => mx8.out_dec.as_ref().unwrap_or(p),
            };
            ops::mxfp8_proj_exact_rows(ctx.gpu, &mx8.kernels, dec_p, input, output, rows, stream)?;
            return Ok(true);
        }
        // The exact batching lane, or the dense exact verify (`ATLAS_EXACT_VERIFY`).
        if !(ctx.levers.qwen4exp_batch_fast || ctx.levers.dense_exact_verify())
            || rows == 0
            || !self.sequential_qkvz
            || self.qkvz_q2.is_some()
            || ctx.levers.gdn_fp8_decode
        {
            return Ok(false);
        }
        let h = ctx.config.hidden_size;
        let value_dim = ctx.config.linear_num_value_heads * ctx.config.linear_value_head_dim;
        let (n, k) = match proj {
            GdnProj::Qkvz => (ctx.config.ssm_qkvz_size(), h),
            GdnProj::Out => (h, value_dim),
        };
        let (in_row, out_row) = (k * 2, n * 2);
        let fp8 = match proj {
            GdnProj::Qkvz => self.qkvz_fp8w.as_ref(),
            GdnProj::Out => self.out_proj_fp8w.as_ref(),
        };
        if let Some(fp8) = fp8 {
            if fp8.scale_format != crate::weight_map::WeightQuantFormat::Fp8BlockScaled {
                return Ok(false);
            }
            // batch4 to 4 rows, the batch8/vl2/n2 tiers at 5..=8 — and on
            // HIP past that when the n2 twin linked (w8a16_gemv_batch16's
            // VGPR cost buys nothing on gfx1151) — batch16 otherwise: one
            // template, each row `w8a16_gemv`'s bytes. Past 4 rows one call
            // when the skinny kernels take it whole.
            if rows > 4
                && self.w8a16_gemv_batch16_k.0 != 0
                && ops::skinny_mma::serves_rows(
                    ops::skinny_mma::Family::W8a16,
                    rows as u32,
                    k as u32,
                )
            {
                ops::w8a16_gemv_batch4_div(
                    ctx.gpu,
                    self.w8a16_gemv_batch16_k,
                    input,
                    fp8.weight,
                    fp8.row_scale,
                    output,
                    rows as u32,
                    n as u32,
                    k as u32,
                    4,
                    stream,
                )?;
                return Ok(true);
            }
            let vl2 = ops::gemv_vl2_enabled();
            let tier = |m: usize| {
                ops::fp8_verify_gemv_tier(
                    m,
                    vl2,
                    self.w8a16_gemv_batch8_k,
                    self.w8a16_gemv_batch8_dyn_vl2_k,
                    self.w8a16_gemv_batch8_dyn_vl2_n2_k,
                    self.w8a16_gemv_batch16_k,
                )
            };
            // (first row, rows, kernel, output-columns-per-block divisor).
            let mut plan: Vec<(usize, usize, spark_runtime::gpu::KernelHandle, u32)> = Vec::new();
            if rows <= 4 {
                plan.push((0, rows, self.w8a16_gemv_batch4_k, 4));
            } else if (5..=8).contains(&rows)
                || (cfg!(atlas_hip) && self.w8a16_gemv_batch8_dyn_vl2_n2_k.0 != 0)
            {
                for first in (0..rows).step_by(8) {
                    let m = (rows - first).min(8);
                    plan.push(if m <= 4 && self.w8a16_gemv_batch4_k.0 != 0 {
                        (first, m, self.w8a16_gemv_batch4_k, 4)
                    } else {
                        let (kernel, div) = tier(m);
                        (first, m, kernel, div)
                    });
                }
            } else {
                let chunk = if self.w8a16_gemv_batch16_k.0 != 0 {
                    16
                } else {
                    4
                };
                for first in (0..rows).step_by(chunk) {
                    let k_ = if chunk == 16 {
                        self.w8a16_gemv_batch16_k
                    } else {
                        self.w8a16_gemv_batch4_k
                    };
                    plan.push((first, (rows - first).min(chunk), k_, 4));
                }
            }
            if plan.iter().any(|p| p.2.0 == 0) {
                return Ok(false);
            }
            for (first, m, kernel, div) in plan {
                ops::w8a16_gemv_batch4_div(
                    ctx.gpu,
                    kernel,
                    input.offset(first * in_row),
                    fp8.weight,
                    fp8.row_scale,
                    output.offset(first * out_row),
                    m as u32,
                    n as u32,
                    k as u32,
                    div,
                    stream,
                )?;
            }
            return Ok(true);
        }
        let nvfp4 = match proj {
            GdnProj::Qkvz => self.qkvz_nvfp4.as_ref(),
            GdnProj::Out => ((self.out_proj_dense.is_none() || self.nvfp4_decode_only)
                && !self.ssm.out_proj.weight.is_null())
            .then_some(&self.ssm.out_proj),
        };
        if let Some(w) = nvfp4 {
            if cfg!(atlas_hip)
                && !ctx.levers.qwen4exp_exact_verify
                && (3..=8).contains(&rows)
                && ops::dp4a_enabled()
                && k.is_multiple_of(16)
            {
                let k_q = crate::layers::try_shipped_kernel(
                    ctx.gpu,
                    "w4a16_gemv_dp4a",
                    "quantize_act_int8_g16_batch4_d4",
                );
                let g_name = match rows {
                    4 => "w4a16_gemv_dp4a_batch4_d4",
                    3 => "w4a16_gemv_dp4a_batch4_d4_dyn",
                    8 => "w4a16_gemv_dp4a_batch8_d4",
                    _ => "w4a16_gemv_dp4a_batch8_d4_dyn",
                };
                let k_g = crate::layers::try_shipped_kernel(ctx.gpu, "w4a16_gemv_dp4a", g_name);
                let q_bytes = (rows * k).next_multiple_of(256);
                let s_bytes = rows * (k / 16) * 4;
                let scratch = if !ctx.buffers.ffn_act_a().is_null()
                    && !ctx.buffers.ffn_act_scale().is_null()
                    && ctx.buffers.sizes().ffn_act_a >= rows * k
                    && ctx.buffers.sizes().ffn_act_scale >= s_bytes
                {
                    Some((ctx.buffers.ffn_act_a(), ctx.buffers.ffn_act_scale()))
                } else if !ctx.buffers.expert_gate_out().is_null()
                    && ctx.buffers.sizes().expert_gate_out >= q_bytes + s_bytes
                {
                    let base = ctx.buffers.expert_gate_out();
                    Some((base, base.offset(q_bytes)))
                } else {
                    None
                };
                if k_q.0 != 0
                    && k_g.0 != 0
                    && let Some((a_q, a_scale)) = scratch
                {
                    static LOGGED: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        tracing::info!(
                            "strix-hip: GDN batched NVFP4 DP4A (v_dot4) active (rows=3..=8)"
                        );
                    }
                    ops::quantize_act_int8_batch4(
                        ctx.gpu,
                        k_q,
                        input,
                        a_q,
                        a_scale,
                        rows as u32,
                        k as u32,
                        stream,
                    )?;
                    ops::w4a16_gemv_dp4a_batch4(
                        ctx.gpu,
                        k_g,
                        a_q,
                        a_scale,
                        w,
                        output,
                        rows as u32,
                        n as u32,
                        k as u32,
                        stream,
                    )?;
                    return Ok(true);
                }
            }
            if !self.w4a16_batchm.has_base() {
                return Ok(false);
            }
            let whole =
                self.w4a16_batchm
                    .exact_kernel(rows as u32, k as u32, self.w4a16_gemv_batch16_k);
            if rows > 16 && whole.0 != 0 {
                ops::w4a16_gemv_batchm(
                    ctx.gpu,
                    whole,
                    input,
                    w,
                    output,
                    rows as u32,
                    n as u32,
                    k as u32,
                    stream,
                )?;
                return Ok(true);
            }
            self.wide_rows.w4a16_rows(
                ctx.gpu,
                &self.w4a16_batchm,
                input,
                w,
                output,
                (rows as u32, n as u32, k as u32),
                stream,
            )?;
            return Ok(true);
        }
        let dense = match proj {
            GdnProj::Qkvz => {
                (!self.ssm.in_proj_qkvz.weight.is_null()).then_some(&self.ssm.in_proj_qkvz)
            }
            GdnProj::Out => self.out_proj_dense.as_ref(),
        };
        let Some(w) = dense else {
            return Ok(false);
        };
        if self.dense_gemv_batchm_k.0 == 0 {
            return Ok(false);
        }
        self.wide_rows.dense_rows(
            ctx.gpu,
            self.dense_gemv_batchm_k,
            input,
            w,
            output,
            (rows as u32, n as u32, k as u32, n as u32),
            stream,
        )?;
        Ok(true)
    }
}
