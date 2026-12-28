// SPDX-License-Identifier: AGPL-3.0-only

//! SM121 L1-tiled (`8×64`) FP8 decode weight slices for a DeepSeek-V4.1 block.
//!
//! Built once at load time on GPU from the loaded row-major FP8 projections
//! (~22 MB per layer per rank = ~0.9 GB across 40 layers, < 4% of free VRAM),
//! keeping cuBLASLt prefill weights untouched while enabling 230 GB/s coalesced
//! `mxf8f6f4` decode GEMVs (`dsv41_l3.cu`) and TP-split `wq_a`/`wkv`/`indexer.wq_b`.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::index::INDEX_DIM;
use super::l3::{self, L3Kernels, alloc_l1_fp8, alloc_l1_fp8_groups, alloc_prefer_carveout};
use super::ops::HEAD_DIM;
use super::parts::{Held, PARTS};
use super::shape::Shape;
use super::weights::{AttentionWeights, IndexerWeights, MoeWeights, Parted, Slice, row_part_held};

/// L1-tiled FP8 decode weights for one block.
pub struct BlockL1 {
    /// Whether `wq_a` and `wkv` are TP-split across ranks (`held.count == 1`),
    /// using equal-stride 8-aligned padded rows on 3 ranks (`432/432/416` and
    /// `176/176/160`) and exact slices on 4 ranks (`320` and `128`).
    pub tp_split: bool,
    pub wq_a: Slice,
    pub wkv: Slice,
    /// Replicated full `wq_a`/`wkv` when `tp_split == true` so wide multi-seq
    /// batches (`17 <= M <= 64`, e.g. `C=8`) run `dsv41_fp8_gemm_two_mx_wide`
    /// with ZERO 2-hop `gather_qk_l1` RDMA gathers (~9.5 MB/layer), while
    /// `M <= 16` keeps TP-split QK + `l2pf`-hidden 1-shot gathers.
    pub wq_a_full: Option<Slice>,
    pub wkv_full: Option<Slice>,
    pub wq_a_rows: usize,
    pub wkv_rows: usize,
    pub wq_b: Parted,
    /// TP=3 QTAIL: heads stolen by Rank 0 from EACH of Ranks 1 & 2 (`0` when off).
    pub wq_b_qtail_heads: usize,
    /// Rank 0's L1-tiled stolen tail slices `[r1_tail, r2_tail]` (`None` on R1/R2 or when off).
    pub wq_b_qtail: Option<[Slice; 2]>,
    pub wo_a: Parted,
    pub wo_b_columns: Parted,
    pub index_wq_b: Option<Slice>,
    pub index_wq_b_rows: usize,
    /// `[w1, w3, w2]` in L1 per held part for the shared expert.
    pub shared: [Option<[Slice; 3]>; PARTS],
    /// 8×64-tiled BF16 MoE router gate (`[experts/8, hidden/64, 1024 B]`) for ~235 GB/s routing.
    pub gate_l2: Option<DevicePtr>,
}

impl BlockL1 {
    /// Tile all decode FP8 projections of a block into SM121 L1 (`8×64`) layout.
    /// Returns `None` if L3/L1 is disabled or dimensions are not multiples of 64.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        gpu: &dyn GpuBackend,
        k: &L3Kernels,
        shape: &Shape,
        held: Held,
        attn: &AttentionWeights,
        indexer: Option<&IndexerWeights>,
        moe: &MoeWeights,
        allow_tp_split: bool,
        wq_b_qtail_heads: usize,
        wq_b_qtail: Option<[Slice; 2]>,
        stream: u64,
    ) -> Result<Option<Self>> {
        let group_in = shape.heads / shape.o_groups * HEAD_DIM;
        let inter_part = held.part_even(shape.inter);
        let parts_ok = held.range().all(|part| {
            let h = held.heads_range(shape.heads, shape.o_groups, part);
            let g = held.group_range(shape.o_groups, part);
            (h.len() * HEAD_DIM).is_multiple_of(8) && (g.len() * shape.o_rank).is_multiple_of(64)
        });
        let eligible = l3::enabled()
            && shape.hidden.is_multiple_of(64)
            && shape.q_rank.is_multiple_of(64)
            && shape.o_rank.is_multiple_of(8)
            && group_in.is_multiple_of(64)
            && inter_part.is_multiple_of(64)
            && parts_ok;
        if !eligible {
            return Ok(None);
        }

        // TP-split `wq_a`/`wkv` on both 4 ranks (`320 + 128 = 448` rows) and
        // 3 ranks (`432 + 176 = 608` rows, rank 2 zero-padded by 16 rows) for
        // `M <= 16` (cuts QK DRAM reads 3-4x with `l2pf`-hidden 1-shot gathers),
        // while also keeping replicated `wq_a_full`/`wkv_full` so `M = 17..64`
        // (`C=8`) avoids 40 unhidden wide RDMA allgathers (~12 ms/step on TP=3).
        let tp_split = allow_tp_split
            && held.count == 1
            && shape.q_rank.is_multiple_of(8)
            && HEAD_DIM.is_multiple_of(8)
            && std::env::var("ATLAS_DSV41_NO_TP_SPLIT_QK").is_err();
        let (wq_a_rows, wkv_rows, wq_a, wkv, wq_a_full, wkv_full) = if tp_split {
            let qa_stride = held.padded_row_stride(shape.q_rank, 8);
            let kv_stride = held.padded_row_stride(HEAD_DIM, 8);
            let qa_rng = held.padded_row_range(shape.q_rank, 8, held.first);
            let kv_rng = held.padded_row_range(HEAD_DIM, 8, held.first);
            let wq_a = l3::alloc_l1_fp8_padded(
                gpu,
                k,
                attn.wq_a.rows_from(qa_rng.start),
                qa_rng.len(),
                qa_stride,
                shape.hidden,
                stream,
            )?;
            let wkv = l3::alloc_l1_fp8_padded(
                gpu,
                k,
                attn.wkv.rows_from(kv_rng.start),
                kv_rng.len(),
                kv_stride,
                shape.hidden,
                stream,
            )?;
            let wq_a_full = alloc_l1_fp8(
                gpu,
                k,
                attn.wq_a.rows_from(0),
                shape.q_rank,
                shape.hidden,
                stream,
            )?;
            let wkv_full = alloc_l1_fp8(
                gpu,
                k,
                attn.wkv.rows_from(0),
                HEAD_DIM,
                shape.hidden,
                stream,
            )?;
            (
                qa_stride,
                kv_stride,
                wq_a,
                wkv,
                Some(wq_a_full),
                Some(wkv_full),
            )
        } else {
            let wq_a = alloc_l1_fp8(gpu, k, attn.wq_a.rows_from(0), shape.q_rank, shape.hidden, stream)?;
            let wkv = alloc_l1_fp8(gpu, k, attn.wkv.rows_from(0), HEAD_DIM, shape.hidden, stream)?;
            (shape.q_rank, HEAD_DIM, wq_a, wkv, None, None)
        };

        let mut wq_b = [None; PARTS];
        let mut wo_a = [None; PARTS];
        let mut wo_b_columns = [None; PARTS];
        let mut shared = [None; PARTS];
        for part in held.range() {
            let h = held.heads_range(shape.heads, shape.o_groups, part);
            let g = held.group_range(shape.o_groups, part);
            let wo_b_k = g.len() * shape.o_rank;
            wq_b[part] = Some(alloc_l1_fp8(
                gpu,
                k,
                attn.wq_b.rows_from(h.start * HEAD_DIM),
                h.len() * HEAD_DIM,
                shape.q_rank,
                stream,
            )?);
            wo_a[part] = Some(alloc_l1_fp8_groups(
                gpu,
                k,
                attn.wo_a.rows_from(g.start * shape.o_rank),
                g.len(),
                shape.o_rank,
                group_in,
                stream,
            )?);
            if let Some(cols) = attn.wo_b_columns[part] {
                wo_b_columns[part] =
                    Some(alloc_l1_fp8(gpu, k, cols, shape.hidden, wo_b_k, stream)?);
            }
            if let Some(w2) = moe.shared_w2[part] {
                let w1 = alloc_l1_fp8(
                    gpu,
                    k,
                    row_part_held(&moe.shared_w1, held, part),
                    inter_part,
                    shape.hidden,
                    stream,
                )?;
                let w3 = alloc_l1_fp8(
                    gpu,
                    k,
                    row_part_held(&moe.shared_w3, held, part),
                    inter_part,
                    shape.hidden,
                    stream,
                )?;
                let w2_l1 = alloc_l1_fp8(gpu, k, w2, shape.hidden, inter_part, stream)?;
                shared[part] = Some([w1, w3, w2_l1]);
            }
        }

        // Keep `index_wq_b` replicated (`4096 × 1280` = 5.24 MB = ~21 us unsplit)
        // to eliminate an extra RDMA gather + unpack on every indexer layer.
        let index_total = shape.index_heads * INDEX_DIM;
        let (index_wq_b, index_wq_b_rows) = match indexer {
            Some(idx) if index_total.is_multiple_of(8) => (
                Some(alloc_l1_fp8(
                    gpu,
                    k,
                    idx.wq_b.rows_from(0),
                    index_total,
                    shape.q_rank,
                    stream,
                )?),
                index_total,
            ),
            _ => (None, 0),
        };
        let gate_l2 = if shape.experts.is_multiple_of(8) && shape.hidden.is_multiple_of(64) {
            let tile_gate = gpu.kernel("dsv41_moe", "dsv41_tile_bf16_8x64")?;
            let dst = alloc_prefer_carveout(gpu, shape.experts * shape.hidden * 2)?;
            KernelLaunch::new(gpu, tile_gate)
                .grid([(shape.experts / 8) as u32, (shape.hidden / 64) as u32, 1])
                .block([32, 1, 1])
                .arg_ptr(moe.gate)
                .arg_ptr(dst)
                .arg_u32(shape.experts as u32)
                .arg_u32(shape.hidden as u32)
                .launch(stream)?;
            Some(dst)
        } else {
            None
        };
        gpu.synchronize(stream)?;
        Ok(Some(Self {
            tp_split,
            wq_a,
            wkv,
            wq_a_full,
            wkv_full,
            wq_a_rows,
            wkv_rows,
            wq_b,
            wq_b_qtail_heads,
            wq_b_qtail,
            wo_a,
            wo_b_columns,
            index_wq_b,
            index_wq_b_rows,
            shared,
            gate_l2,
        }))
    }

    pub fn free(&self, gpu: &dyn GpuBackend) -> Result<()> {
        let free_slice = |s: Slice| -> Result<()> {
            gpu.free(s.data)?;
            gpu.free(s.scales)
        };
        free_slice(self.wq_a)?;
        free_slice(self.wkv)?;
        if let Some(s) = self.wq_a_full {
            free_slice(s)?;
        }
        if let Some(s) = self.wkv_full {
            free_slice(s)?;
        }
        for s in self.wq_b.iter().flatten() {
            free_slice(*s)?;
        }
        if let Some([r1, r2]) = self.wq_b_qtail {
            free_slice(r1)?;
            free_slice(r2)?;
        }
        for s in self.wo_a.iter().flatten() {
            free_slice(*s)?;
        }
        for s in self.wo_b_columns.iter().flatten() {
            free_slice(*s)?;
        }
        if let Some(s) = self.index_wq_b {
            free_slice(s)?;
        }
        for tri in self.shared.iter().flatten() {
            for s in tri {
                free_slice(*s)?;
            }
        }
        if let Some(g) = self.gate_l2 {
            gpu.free(g)?;
        }
        Ok(())
    }
}
