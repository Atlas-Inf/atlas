// SPDX-License-Identifier: AGPL-3.0-only

//! SM121 L1/L3 decode projection helpers on [`Block`] (`1 <= rows <= 16`).

use anyhow::{Context, Result};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::block::Block;
use super::l3::{self, GemvOutMode, L3_DECODE_MAX_M, L3_WIDE_L1_MAX_M};
use super::ops::HEAD_DIM;
use super::parts;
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
        let use_tp_split = l1.tp_split
            && comm.is_some()
            && (rows <= L3_DECODE_MAX_M || l1.wq_a_full.is_none() || l1.wkv_full.is_none());
        if use_tp_split {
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
            self.gather_qk_l1(gpu, comm, rows, part_bytes, stream)?;
            l3::unpack_qk_parts(
                gpu,
                k,
                sc.l3.qk_parts,
                sc.q_low,
                sc.key,
                rows,
                qa_p,
                kv_p,
                self.shared.held.total,
                s.q_rank,
                HEAD_DIM,
                stream,
            )
        } else {
            let wq_a = l1.wq_a_full.unwrap_or(l1.wq_a);
            let wkv = l1.wkv_full.unwrap_or(l1.wkv);
            l3::fp8_gemv_two_mx(
                gpu,
                k,
                sc.l3.act_q,
                sc.l3.act_sf,
                (wq_a, sc.q_low, s.q_rank, s.q_rank),
                (wkv, sc.key, HEAD_DIM, HEAD_DIM),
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
        let heads = self
            .shared
            .held
            .heads_range(s.heads, s.o_groups, part)
            .len();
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

    /// TP=3 QTAIL-aware `wq_b` projection (crediting `knapcio/ds41-fast`
    /// `DS41_TP3_QTAIL_HEADS`): Rank 0 computes `qtail` stolen tail heads for
    /// EACH of Ranks 1 & 2, overlaps one-shot `broadcast_async(root=0)` on
    /// `sc.beside` (slot 7) with its own 16-head `wq_b`, while Ranks 1 & 2
    /// overlap the receive behind their reduced `(24 - qtail)`-head `wq_b`.
    /// Returns `Some((q_tail_ptr, q_local_heads))` on Ranks 1 & 2 for zero-copy
    /// direct consumption by our native 24-head `h24` attention kernels.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_wq_b_l1_qtail(
        &self,
        gpu: &dyn GpuBackend,
        l1: &BlockL1,
        part: usize,
        q_out: DevicePtr,
        rows: usize,
        quantize: bool,
        allow_qtail: bool,
        comm: Option<&dyn CommBackend>,
        stream: u64,
    ) -> Result<Option<(DevicePtr, usize)>> {
        const QTAIL_SLOT: usize = 7;
        let (s, k, sc, held) = (
            &self.shared.shape,
            &self.shared.kernels.l3,
            &self.shared.scratch,
            self.shared.held,
        );
        let qtail = l1.wq_b_qtail_heads;
        let slice_bytes = rows * qtail * HEAD_DIM * 2;
        let bcast_bytes = 2 * slice_bytes;
        let active = allow_qtail
            && qtail > 0
            && held.is_three()
            && held.count == 1
            && rows <= L3_WIDE_L1_MAX_M
            && !sc.l3.q_tail.is_null()
            && comm.is_some_and(|c| c.supports_gather_async(bcast_bytes));
        if !active {
            self.project_wq_b_l1(gpu, l1, part, q_out, rows, quantize, stream)?;
            return Ok(None);
        }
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
        let comm = comm.expect("checked comm");
        let w = l1.wq_b[part].context("held L1 wq_b")?;
        if held.first == 0 {
            let [r1_w, r2_w] = l1.wq_b_qtail.context("rank 0 L1 wq_b_qtail")?;
            let tail_n = qtail * HEAD_DIM;
            l3::fp8_gemv_mx(
                gpu,
                k,
                sc.l3.act_q,
                sc.l3.act_sf,
                r1_w,
                sc.l3.q_tail,
                rows,
                tail_n,
                s.q_rank,
                tail_n,
                GemvOutMode::Bf16RowMajor,
                stream,
            )?;
            l3::fp8_gemv_mx(
                gpu,
                k,
                sc.l3.act_q,
                sc.l3.act_sf,
                r2_w,
                sc.l3.q_tail.offset(slice_bytes),
                rows,
                tail_n,
                s.q_rank,
                tail_n,
                GemvOutMode::Bf16RowMajor,
                stream,
            )?;
            sc.beside.send(gpu, QTAIL_SLOT, stream, |bs| {
                anyhow::ensure!(
                    comm.broadcast_async(sc.l3.q_tail.0, bcast_bytes, 0, bs)?,
                    "deepseek_v41: TP=3 QTAIL broadcast_async refused"
                );
                Ok(())
            })?;
            let heads = held.heads_range(s.heads, s.o_groups, part).len();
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
            )?;
            sc.beside.brought(gpu, QTAIL_SLOT, stream)?;
            Ok(None)
        } else {
            let local_heads = held.heads_range(s.heads, s.o_groups, part).len() - qtail;
            sc.beside.send(gpu, QTAIL_SLOT, stream, |bs| {
                anyhow::ensure!(
                    comm.broadcast_async(sc.l3.q_tail.0, bcast_bytes, 0, bs)?,
                    "deepseek_v41: TP=3 QTAIL broadcast_async refused"
                );
                Ok(())
            })?;
            l3::fp8_gemv_mx(
                gpu,
                k,
                sc.l3.act_q,
                sc.l3.act_sf,
                w,
                q_out,
                rows,
                local_heads * HEAD_DIM,
                s.q_rank,
                local_heads * HEAD_DIM,
                GemvOutMode::Bf16RowMajor,
                stream,
            )?;
            sc.beside.brought(gpu, QTAIL_SLOT, stream)?;
            let q_tail_ptr = if held.first == 1 {
                sc.l3.q_tail
            } else {
                sc.l3.q_tail.offset(slice_bytes)
            };
            Ok(Some((q_tail_ptr, local_heads)))
        }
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
        let groups = self.shared.held.group_range(s.o_groups, part).len();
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
            // K-split=4 helps fill 48 SMs at tiny M <= 4 (`16..24` CTAs), and is
            // opt-in testable for wide `M > 16` via `ATLAS_DSV41_WIDE_WOA_KS4=1`.
            static WIDE_WOA_KS4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let wide_ks4 = *WIDE_WOA_KS4
                .get_or_init(|| std::env::var("ATLAS_DSV41_WIDE_WOA_KS4").as_deref() == Ok("1"));
            let want_ks4 = (rows <= 4 || (wide_ks4 && rows > L3_DECODE_MAX_M))
                && group_in >= 512
                && groups * (s.o_rank / 32) <= 64;
            if want_ks4 {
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
                let parts_n = self.shared.held.total;
                let total = (count * parts_n * n_part) as u32;
                KernelLaunch::new(gpu, k.parts_rows)
                    .grid([div_ceil(total, 256), 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(buf)
                    .arg_ptr(sc.index_q)
                    .arg_u32(count as u32)
                    .arg_u32(n_part as u32)
                    .arg_u32(parts_n as u32)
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
                shared_overlapped,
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
        parts::round_n(
            gpu,
            &k.parts,
            sc.attn_partial,
            sc.moe_out,
            rows * s.hidden,
            rows,
            s.hidden,
            0,
            rows,
            held.total,
            stream,
        )
    }
}
