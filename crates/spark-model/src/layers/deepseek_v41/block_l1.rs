// SPDX-License-Identifier: AGPL-3.0-only

//! SM121 L1/L3 decode projection helpers on [`Block`] (`1 <= rows <= 16`).

use anyhow::{Context, Result};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::block::Block;
use super::l3::{self, GemvOutMode, L3_DECODE_MAX_M, L3_WIDE_L1_MAX_M};
use super::ops::HEAD_DIM;
use super::parts::{self, PARTS};
use super::profile;
use super::weights_l1::BlockL1;

impl Block {
    /// Returns this block's L1 decode/wide weights: `1..=64` on TP=4 BF16 AR
    /// (covering single-seq verify AND C=2/4/8 multi-seq verify without padded
    /// 128x128 cuBLASLt), or `1..=16` otherwise.
    pub(super) fn l1_for(&self, rows: usize) -> Option<&BlockL1> {
        let max_m = if self.shared.held.count == 1 && !l3::exact_f32_reduce() {
            L3_WIDE_L1_MAX_M
        } else {
            L3_DECODE_MAX_M
        };
        (1..=max_m)
            .contains(&rows)
            .then_some(self.weights.l1.as_ref())
            .flatten()
    }

    /// Compute `sc.q_low` + `sc.key` via L1 SM121 `mxf8f6f4` GEMV. When
    /// `pre_quantized` is true, `sc.l3.act_q/act_sf` was already filled by
    /// fused `dsv41_hc_site_finish`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_qk_l1(
        &self,
        gpu: &dyn GpuBackend,
        l1: &BlockL1,
        rows: usize,
        comm: Option<&dyn CommBackend>,
        pre_quantized: bool,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels.l3,
            &self.shared.scratch,
        );
        if !pre_quantized {
            l3::act_quant_mx(
                gpu,
                k,
                sc.normed,
                sc.l3.act_q,
                sc.l3.act_sf,
                rows,
                s.hidden,
                stream,
            )?;
        }
        if l1.tp_split && comm.is_some() {
            let qa_p = l1.wq_a_rows;
            let kv_p = l1.wkv_rows;
            let sum_p = qa_p + kv_p;
            let part_bytes = rows * sum_p * 2;
            let my_out = sc.l3.qk_parts.offset(self.shared.held.first * part_bytes);
            if rows <= L3_DECODE_MAX_M && (qa_p / 8 + kv_p / 8) <= 256 {
                l3::fp8_gemv_two_mx_ks3(
                    gpu,
                    k,
                    &sc.l3,
                    (l1.wq_a, my_out, qa_p, sum_p),
                    (l1.wkv, my_out.offset(qa_p * 2), kv_p, sum_p),
                    rows,
                    s.hidden,
                    stream,
                )?;
            } else {
                l3::fp8_gemv_two_mx(
                    gpu,
                    k,
                    sc.l3.act_q,
                    sc.l3.act_sf,
                    (l1.wq_a, my_out, qa_p, sum_p),
                    (l1.wkv, my_out.offset(qa_p * 2), kv_p, sum_p),
                    rows,
                    s.hidden,
                    stream,
                )?;
            }
            parts::gather(
                gpu,
                comm,
                self.shared.held,
                sc.l3.qk_parts,
                sc.gather_recv,
                part_bytes,
                part_bytes,
                stream,
            )?;
            l3::unpack_qk_parts(
                gpu,
                k,
                sc.l3.qk_parts,
                sc.q_low,
                sc.key,
                rows,
                qa_p,
                kv_p,
                stream,
            )
        } else {
            l3::fp8_gemv_two_mx(
                gpu,
                k,
                sc.l3.act_q,
                sc.l3.act_sf,
                (l1.wq_a, sc.q_low, s.q_rank, s.q_rank),
                (l1.wkv, sc.key, HEAD_DIM, HEAD_DIM),
                rows,
                s.hidden,
                stream,
            )
        }
    }

    /// Compute `wq_b` for held `part` from `sc.l3.act_q/act_sf` (already
    /// quantized by fused `dsv41_attn_front` when `quantize == false`).
    pub(super) fn project_wq_b_l1(
        &self,
        gpu: &dyn GpuBackend,
        l1: &BlockL1,
        part: usize,
        q_out: DevicePtr,
        rows: usize,
        quantize: bool,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels.l3,
            &self.shared.scratch,
        );
        if quantize {
            l3::act_quant_mx(
                gpu,
                k,
                sc.q_low_normed,
                sc.l3.act_q,
                sc.l3.act_sf,
                rows,
                s.q_rank,
                stream,
            )?;
        }
        let w = l1.wq_b[part].context("held L1 wq_b")?;
        let heads = s.heads / PARTS;
        l3::fp8_gemv_mx(
            gpu,
            k,
            sc.l3.act_q,
            sc.l3.act_sf,
            w,
            q_out,
            rows,
            heads * HEAD_DIM,
            s.q_rank,
            heads * HEAD_DIM,
            GemvOutMode::Bf16RowMajor,
            stream,
        )
    }

    /// Quantize `attended` (unless `pre_quantized` was fused into `sparse_attn_mx`)
    /// and compute block-diagonal `wo_a` into `o_low`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_wo_a_l1(
        &self,
        gpu: &dyn GpuBackend,
        l1: &BlockL1,
        part: usize,
        attended: DevicePtr,
        o_low: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        self.project_wo_a_l1_mx(gpu, l1, part, attended, o_low, rows, false, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_wo_a_l1_mx(
        &self,
        gpu: &dyn GpuBackend,
        l1: &BlockL1,
        part: usize,
        attended: DevicePtr,
        o_low: DevicePtr,
        rows: usize,
        pre_quantized: bool,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels.l3,
            &self.shared.scratch,
        );
        let groups = s.o_groups / PARTS;
        let group_in = s.heads / s.o_groups * HEAD_DIM;
        if !pre_quantized {
            l3::act_quant_mx(
                gpu,
                k,
                attended,
                sc.l3.act_q,
                sc.l3.act_sf,
                rows,
                groups * group_in,
                stream,
            )?;
        }
        let w = l1.wo_a[part].context("held L1 wo_a")?;
        if self.shared.held.count == 1 && !l3::exact_f32_reduce() {
            // K-split=4 fused `wo_a` -> MXFP8 across ALL 1..=64 rows (256 CTAs vs 64 CTAs
            // eliminates the 1.33-wave tail on 48 SMs: ~40 us vs ~81 us, 0-diff).
            if rows <= L3_WIDE_L1_MAX_M && group_in >= 512 && groups * (s.o_rank / 32) <= 64 {
                l3::fp8_gemv_groups_mx_q_ks4(
                    gpu,
                    k,
                    &sc.l3,
                    w,
                    sc.l3.o_low_q,
                    sc.l3.o_low_sf,
                    rows,
                    groups,
                    s.o_rank,
                    group_in,
                    stream,
                )
            } else {
                l3::fp8_gemv_groups_mx_q(
                    gpu,
                    k,
                    sc.l3.act_q,
                    sc.l3.act_sf,
                    w,
                    sc.l3.o_low_q,
                    sc.l3.o_low_sf,
                    rows,
                    groups,
                    s.o_rank,
                    group_in,
                    stream,
                )
            }
        } else {
            l3::fp8_gemv_groups_mx(
                gpu,
                k,
                sc.l3.act_q,
                sc.l3.act_sf,
                w,
                o_low,
                rows,
                groups,
                s.o_rank,
                group_in,
                stream,
            )
        }
    }

    /// Compute L1 `indexer.wq_b` for `count <= 16` queries starting at row
    /// `row_off` of `sc.q_low_normed` into `sc.index_q`. When `pre_quantized`
    /// is true, `sc.l3.act_q/act_sf` already holds quantized `sc.q_low_normed`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_index_wq_b_l1(
        &self,
        gpu: &dyn GpuBackend,
        l1: &BlockL1,
        row_off: usize,
        count: usize,
        comm: Option<&dyn CommBackend>,
        pre_quantized: bool,
        stream: u64,
    ) -> Result<bool> {
        let Some(w) = l1.index_wq_b else {
            return Ok(false);
        };
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels.l3,
            &self.shared.scratch,
        );
        let (act_q, act_sf) = if pre_quantized {
            (
                sc.l3.act_q.offset(row_off * s.q_rank),
                sc.l3.act_sf.offset(row_off * (s.q_rank / 32)),
            )
        } else {
            l3::act_quant_mx(
                gpu,
                k,
                sc.q_low_normed.offset(row_off * s.q_rank * 2),
                sc.l3.act_q,
                sc.l3.act_sf,
                count,
                s.q_rank,
                stream,
            )?;
            (sc.l3.act_q, sc.l3.act_sf)
        };
        let n_part = l1.index_wq_b_rows;
        if n_part < s.index_heads * super::index::INDEX_DIM {
            if comm.is_none() {
                return Ok(false);
            }
            let part_bytes = count * n_part * 2;
            let buf = if count == 1 { sc.index_q } else { sc.o_low };
            l3::fp8_gemv_mx(
                gpu,
                k,
                act_q,
                act_sf,
                w,
                buf.offset(self.shared.held.first * part_bytes),
                count,
                n_part,
                s.q_rank,
                n_part,
                GemvOutMode::Bf16RowMajor,
                stream,
            )?;
            parts::gather(
                gpu,
                comm,
                self.shared.held,
                buf,
                sc.gather_recv,
                part_bytes,
                part_bytes,
                stream,
            )?;
            if count > 1 {
                let total = (count * PARTS * n_part) as u32;
                KernelLaunch::new(gpu, k.parts_rows)
                    .grid([div_ceil(total, 256), 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(buf)
                    .arg_ptr(sc.index_q)
                    .arg_u32(count as u32)
                    .arg_u32(n_part as u32)
                    .arg_u32(PARTS as u32)
                    .launch(stream)?;
            }
        } else {
            l3::fp8_gemv_mx(
                gpu,
                k,
                act_q,
                act_sf,
                w,
                sc.index_q,
                count,
                n_part,
                s.q_rank,
                n_part,
                GemvOutMode::Bf16RowMajor,
                stream,
            )?;
        }
        Ok(true)
    }
}

impl Block {
    /// Whether this block can run the SM121 L3 MoE decode path (`1 <= rows <= 16`).
    pub(super) fn can_moe_l3(&self, rows: usize) -> bool {
        if !(1..=L3_DECODE_MAX_M).contains(&rows) {
            return false;
        }
        let Some(l1) = &self.weights.l1 else {
            return false;
        };
        self.shared.held.range().all(|part| {
            self.weights.moe.experts[part].is_some_and(|slab| slab.l3) && l1.shared[part].is_some()
        })
    }

    /// Run SM121 L3 MoE decode/verify (`1 <= rows <= 16`) with fused SwiGLU,
    /// ascending-expert FP32 sum, and BF16 `all_reduce_bf16` (or FP32
    /// gather+round when `ATLAS_DSV41_EXACT_F32_REDUCE=1` or single-rank).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_l3_decode(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        comm: Option<&dyn CommBackend>,
        pre_quantized: bool,
        shared_overlapped: bool,
        async_hc_ffn: Option<(DevicePtr, DevicePtr)>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.moe,
        );
        let l1 = self.weights.l1.as_ref().context("L1 weights for MoE L3")?;
        let held = self.shared.held;
        let use_bf16_ar = !l3::exact_f32_reduce() && held.count == 1;
        let began = profile::begin(gpu, stream)?;
        if !pre_quantized {
            l3::act_quant_mx(
                gpu,
                &k.l3,
                sc.normed,
                sc.l3.act_q,
                sc.l3.act_sf,
                rows,
                s.hidden,
                stream,
            )?;
        }
        if use_bf16_ar {
            let part = held.first;
            let slab = w.experts[part].context("held L3 expert slab")?;
            let shared = l1.shared[part].context("held L1 shared expert")?;
            let join = || sc.beside.brought(gpu, 2, stream);
            l3::moe_decode_mx_ready_split(
                gpu,
                &k.l3,
                &sc.l3,
                &slab,
                shared,
                sc.moe_out,
                rows,
                s,
                false,
                shared_overlapped.then_some(&join as &dyn Fn() -> Result<()>),
                stream,
            )?;
            profile::end(gpu, stream, "experts out", began)?;
            if let Some((streams, pre_out)) = async_hc_ffn {
                return profile::stage(gpu, stream, "allreduce", || {
                    self.overlap_ar_hc_ffn(gpu, rows, streams, pre_out, comm, stream)
                });
            }
            return profile::stage(gpu, stream, "allreduce", || {
                parts::all_reduce_bf16(comm, held, sc.moe_out, rows * s.hidden * 2, stream)
            });
        }
        let partial_bytes = rows * s.hidden * 4;
        for part in held.range() {
            let slab = w.experts[part].context("held L3 expert slab")?;
            let shared = l1.shared[part].context("held L1 shared expert")?;
            l3::moe_decode_mx_ready(
                gpu,
                &k.l3,
                &sc.l3,
                &slab,
                shared,
                sc.attn_partial.offset(part * partial_bytes),
                rows,
                s,
                true,
                stream,
            )?;
        }
        profile::end(gpu, stream, "experts out", began)?;
        profile::stage(gpu, stream, "gather", || {
            parts::gather(
                gpu,
                comm,
                held,
                sc.attn_partial,
                sc.gather_recv,
                partial_bytes,
                partial_bytes,
                stream,
            )
        })?;
        parts::round(
            gpu,
            k.parts.round,
            sc.attn_partial,
            sc.moe_out,
            rows * s.hidden,
            rows,
            s.hidden,
            0,
            rows,
            stream,
        )
    }
}
