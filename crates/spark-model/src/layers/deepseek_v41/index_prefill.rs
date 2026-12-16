// SPDX-License-Identifier: AGPL-3.0-only

//! Fast Blackwell `sm_121a` native MXFP4 fused prefill indexer
//! (`dsv41_prefill_index.cu`).
//!
//! Replaces the 256-iteration `score_rows = 32` BF16 `scores_f32` loop during
//! long-context prefill with single-shot query projection (`sc.q` reuse) and
//! fused 426-TFLOPS `m16n8k64` `kind::mxf4` scoring + in-SMEM Top-512 selection
//! (0 extra GPU VRAM; packed MXFP4 keys + `block_max` reuse `sc.attended`).

use std::ops::Range;

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::block::Block;
use super::cache_recipe::visible_groups;
use super::gemm::{GEMM_ROWS, Input};
use super::index::{Flags, INDEX_DIM, head_weight_scale};
use super::l3::L3_WIDE_L1_MAX_M;
use super::moe;
use super::ops::{self, HEAD_DIM};
use super::parts::{self, PARTS};
use super::weights::IndexerWeights;

const MODULE: &str = "dsv41_prefill_index";
const PI_HEADS: usize = 32;
const PI_TOPK: usize = 512;
const PI_Q_BLK: u32 = 4;
const PI_SHARED_BYTES: u32 = 27_648;
/// Per-query scratch bytes inside `sc.q`:
/// `iq_bf16 (8192) + iw_f32 (128) + iw_bf16 (64) + q_data (2048) + q_scales (128)`.
const BYTES_PER_QUERY: usize = 10_560;

fn disabled_by_env() -> bool {
    std::env::var("ATLAS_DSV41_NO_PREFILL_INDEX")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

const fn align256(n: usize) -> usize {
    (n + 255) & !255
}

#[derive(Clone, Copy)]
pub struct PrefillIndexKernels {
    pack_keys: KernelHandle,
    pack_q: KernelHandle,
    mxf4_prefill: KernelHandle,
    candidates_bmax: KernelHandle,
}

impl PrefillIndexKernels {
    pub fn try_load(gpu: &dyn GpuBackend) -> Result<Option<Self>> {
        if disabled_by_env() || !gpu.ships_kernel(MODULE, "dsv41_index_mxf4_prefill") {
            return Ok(None);
        }
        Ok(Some(Self {
            pack_keys: gpu.kernel(MODULE, "dsv41_pack_index_keys_fp4")?,
            pack_q: gpu.kernel(MODULE, "dsv41_pack_index_q_fp4")?,
            mxf4_prefill: gpu.kernel(MODULE, "dsv41_index_mxf4_prefill")?,
            candidates_bmax: gpu.kernel(MODULE, "dsv41_index_candidates_bmax")?,
        }))
    }

    fn pack_keys(
        self,
        gpu: &dyn GpuBackend,
        bf16_keys: DevicePtr,
        data_out: DevicePtr,
        scales_out: DevicePtr,
        groups: usize,
        stream: u64,
    ) -> Result<()> {
        KernelLaunch::new(gpu, self.pack_keys)
            .grid([div_ceil((groups * 4) as u32, 256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(bf16_keys)
            .arg_ptr(data_out)
            .arg_ptr(scales_out)
            .arg_u32(groups as u32)
            .arg_u32(0u32)
            .launch(stream)
    }

    fn pack_q(
        self,
        gpu: &dyn GpuBackend,
        q_bf16: DevicePtr,
        q_data: DevicePtr,
        q_scales: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        KernelLaunch::new(gpu, self.pack_q)
            .grid([rows as u32, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(q_bf16)
            .arg_ptr(q_data)
            .arg_ptr(q_scales)
            .arg_u32(rows as u32)
            .launch(stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn mxf4_prefill(
        self,
        gpu: &dyn GpuBackend,
        q_data: DevicePtr,
        q_scales: DevicePtr,
        keys_data: DevicePtr,
        keys_scales: DevicePtr,
        weights: DevicePtr,
        chosen_out: DevicePtr,
        block_max_out: DevicePtr,
        flags_in: DevicePtr,
        flag_cols: usize,
        weight_scale: f32,
        position: usize,
        ratio: usize,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        KernelLaunch::new(gpu, self.mxf4_prefill)
            .grid([div_ceil(rows as u32, PI_Q_BLK), 1, 1])
            .block([128, 1, 1])
            .shared_mem(PI_SHARED_BYTES)
            .arg_ptr(q_data)
            .arg_ptr(q_scales)
            .arg_ptr(keys_data)
            .arg_ptr(keys_scales)
            .arg_ptr(weights)
            .arg_ptr(chosen_out)
            .arg_ptr(block_max_out)
            .arg_ptr(flags_in)
            .arg_u32(flag_cols as u32)
            .arg_f32(weight_scale)
            .arg_u32(position as u32)
            .arg_u32(ratio as u32)
            .arg_u32(rows as u32)
            .launch(stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn candidates_bmax(
        self,
        gpu: &dyn GpuBackend,
        block_max: DevicePtr,
        flags: DevicePtr,
        bmax_cols: usize,
        flag_cols: usize,
        keep: usize,
        block: usize,
        position: usize,
        ratio: usize,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        KernelLaunch::new(gpu, self.candidates_bmax)
            .grid([1, rows as u32, 1])
            .block([256, 1, 1])
            .arg_ptr(block_max)
            .arg_ptr(flags)
            .arg_u32(bmax_cols as u32)
            .arg_u32(flag_cols as u32)
            .arg_u32(keep as u32)
            .arg_u32(block as u32)
            .arg_u32(position as u32)
            .arg_u32(ratio as u32)
            .launch(stream)
    }
}

impl Block {
    /// Run the fused MXFP4 prefill indexer over `mine` rows when applicable.
    ///
    /// Safe ONLY in single-sequence `attention_mx` (`single_seq == true`),
    /// where `sc.q` and `sc.attended` are dead until `attend_keys`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_prefill_index(
        &self,
        gpu: &dyn GpuBackend,
        w: &IndexerWeights,
        index_keys: DevicePtr,
        table: DevicePtr,
        src_row: usize,
        position: usize,
        mine: Range<usize>,
        source: Option<Flags>,
        among: Option<Flags>,
        single_seq: bool,
        precomputed_queries: bool,
        stream: u64,
    ) -> Result<bool> {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
        );
        let Some(pi) = k.index.prefill else {
            return Ok(false);
        };
        if !single_seq
            || precomputed_queries
            || mine.len() <= L3_WIDE_L1_MAX_M
            || s.index_heads != PI_HEADS
            || s.index_topk != PI_TOPK
            || source.is_some_and(|f| f.block != 8)
            || among.is_some_and(|f| f.block != 8)
        {
            return Ok(false);
        }
        let Some(wq) = self.gemm.as_ref().and_then(|g| g.index_wq_b.as_ref()) else {
            return Ok(false);
        };
        ensure!(
            w.wq_b.n == PI_HEADS * INDEX_DIM && w.wq_b.k == s.q_rank,
            "indexer wq_b [{}, {}]",
            w.wq_b.n,
            w.wq_b.k
        );

        let stride = visible_groups(position + mine.end - 1, self.ratio);
        ensure!(
            stride <= sc.max_groups,
            "layer {}: stride {stride} > {}",
            self.index,
            sc.max_groups
        );
        if stride == 0 {
            return Ok(false);
        }

        // `sc.q` and `sc.attended` both hold `sc.rows * held_heads * 512 * 2` bytes
        // (`512 MiB` on TP=4 at `rows=32768`) and are dead until `attend_keys`.
        let buf_bytes = sc.rows * (s.heads / PARTS * self.shared.held.count * HEAD_DIM) * 2;
        let kd_bytes = align256(stride * 64);
        let ks_bytes = align256(stride * 4);
        let keys_total = kd_bytes + ks_bytes;
        if keys_total + 4096 > buf_bytes {
            return Ok(false);
        }

        let bmax_cols = stride.div_ceil(8);
        let bmax_avail = buf_bytes - keys_total;
        let max_q_from_q = buf_bytes.saturating_sub(2048) / BYTES_PER_QUERY;
        let max_q_from_bmax = if source.is_some() {
            bmax_avail / (bmax_cols * 2).max(1)
        } else {
            usize::MAX
        };
        let chunk_max = max_q_from_q.min(max_q_from_bmax).min(sc.rows);
        if chunk_max < GEMM_ROWS {
            return Ok(false);
        }

        let keys_data = sc.attended;
        let keys_scales = sc.attended.offset(kd_bytes);
        let bmax_ptr = sc.attended.offset(keys_total);
        pi.pack_keys(gpu, index_keys, keys_data, keys_scales, stride, stream)?;

        let wscale = head_weight_scale(s.index_heads);
        for first in mine.clone().step_by(chunk_max) {
            let count = (mine.end - first).min(chunk_max);
            let iq_bf16 = sc.q;
            let off1 = align256(count * PI_HEADS * INDEX_DIM * 2);
            let iw_f32 = sc.q.offset(off1);
            let off2 = off1 + align256(count * PI_HEADS * 4);
            let iw_bf16 = sc.q.offset(off2);
            let off3 = off2 + align256(count * PI_HEADS * 2);
            let q_data = sc.q.offset(off3);
            let off4 = off3 + align256(count * PI_HEADS * 64);
            let q_scales = sc.q.offset(off4);
            debug_assert!(off4 + count * PI_HEADS * 4 <= buf_bytes);

            let q_low = sc.q_low_normed.offset((src_row + first) * s.q_rank * 2);
            if count >= GEMM_ROWS {
                sc.gemm.project(
                    gpu,
                    Input::rows(q_low, s.q_rank),
                    wq,
                    iq_bf16,
                    count,
                    stream,
                )?;
            } else {
                parts::project_rows(
                    gpu,
                    k.parts.fp8_q,
                    q_low,
                    w.wq_b.w.data,
                    w.wq_b.w.scales,
                    iq_bf16,
                    2,
                    w.wq_b.n,
                    count,
                    w.wq_b.n,
                    w.wq_b.k,
                    stream,
                )?;
            }
            ops::rotate(
                gpu,
                k.cache.rotate,
                iq_bf16,
                sc.positions.offset((position + first) * 4),
                self.freqs,
                count,
                s.index_heads,
                INDEX_DIM,
                s.rope,
                false,
                stream,
            )?;
            pi.pack_q(gpu, iq_bf16, q_data, q_scales, count, stream)?;
            self.project_f32(
                gpu,
                sc.normed.offset((src_row + first) * s.hidden * 2),
                w.head_weights,
                iw_f32,
                count,
                s.index_heads,
                s.hidden,
                stream,
            )?;
            moe::round_bf16(
                gpu,
                k.moe.round_bf16,
                iw_f32,
                iw_bf16,
                count * s.index_heads,
                stream,
            )?;

            let block_max_out = if source.is_some() {
                bmax_ptr
            } else {
                DevicePtr::NULL
            };
            let flags_in = among.map_or(DevicePtr::NULL, |f| f.from(first).flags);
            let flag_cols = if source.is_some() {
                bmax_cols
            } else {
                among.map_or(0, |f| f.cols)
            };
            pi.mxf4_prefill(
                gpu,
                q_data,
                q_scales,
                keys_data,
                keys_scales,
                iw_bf16,
                table.offset(first * PI_TOPK * 4),
                block_max_out,
                flags_in,
                flag_cols,
                wscale,
                position + first,
                self.ratio,
                count,
                stream,
            )?;
            if let Some(src_flags) = source {
                pi.candidates_bmax(
                    gpu,
                    bmax_ptr,
                    src_flags.from(first).flags,
                    bmax_cols,
                    src_flags.cols,
                    s.candidate_blocks,
                    src_flags.block,
                    position + first,
                    self.ratio,
                    count,
                    stream,
                )?;
            }
        }
        Ok(true)
    }
}
