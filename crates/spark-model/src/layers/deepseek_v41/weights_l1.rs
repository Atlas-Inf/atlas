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
use super::l3::{self, L3Kernels, alloc_l1_fp8, alloc_l1_fp8_groups};
use super::ops::HEAD_DIM;
use super::parts::{Held, PARTS};
use super::shape::Shape;
use super::weights::{AttentionWeights, IndexerWeights, MoeWeights, Parted, Slice, row_part};

/// L1-tiled FP8 decode weights for one block.
pub struct BlockL1 {
    /// Whether `wq_a`, `wkv`, and `index_wq_b` are TP-split across 4 ranks
    /// (`held.count == 1`).
    pub tp_split: bool,
    pub wq_a: Slice,
    pub wkv: Slice,
    /// Replicated full `wq_a`/`wkv` when `tp_split == true` so wide multi-seq
    /// batches (`17 <= M <= 64`) use `dsv41_fp8_gemm_two_mx_wide` instead of
    /// padded 128x128 CUTLASS GEMMs (~9.5 MB/layer).
    pub wq_a_full: Option<Slice>,
    pub wkv_full: Option<Slice>,
    pub wq_a_rows: usize,
    pub wkv_rows: usize,
    pub wq_b: Parted,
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
        stream: u64,
    ) -> Result<Option<Self>> {
        let group_in = shape.heads / shape.o_groups * HEAD_DIM;
        let groups_part = shape.o_groups / PARTS;
        let heads_part = shape.heads / PARTS;
        let inter_part = shape.inter / PARTS;
        let wo_b_k = groups_part * shape.o_rank;
        let eligible = l3::enabled()
            && shape.hidden.is_multiple_of(64)
            && shape.q_rank.is_multiple_of(PARTS * 8)
            && shape.q_rank.is_multiple_of(64)
            && HEAD_DIM.is_multiple_of(PARTS * 8)
            && (heads_part * HEAD_DIM).is_multiple_of(8)
            && shape.o_rank.is_multiple_of(8)
            && group_in.is_multiple_of(64)
            && wo_b_k.is_multiple_of(64)
            && inter_part.is_multiple_of(64);
        if !eligible {
            return Ok(None);
        }

        // TP-split `wq_a`/`wkv` by default for M <= 16 (~30 us/layer vs ~39 us
        // replicated), and also keep replicated full slices for wide M = 17..64.
        let tp_split = allow_tp_split
            && held.count == 1
            && std::env::var("ATLAS_DSV41_NO_TP_SPLIT_QK").is_err();
        let (wq_a_rows, wkv_rows) = if tp_split {
            (shape.q_rank / PARTS, HEAD_DIM / PARTS)
        } else {
            (shape.q_rank, HEAD_DIM)
        };
        let wq_a_src = if tp_split {
            attn.wq_a.rows_from(held.first * wq_a_rows)
        } else {
            attn.wq_a.rows_from(0)
        };
        let wkv_src = if tp_split {
            attn.wkv.rows_from(held.first * wkv_rows)
        } else {
            attn.wkv.rows_from(0)
        };
        let wq_a = alloc_l1_fp8(gpu, k, wq_a_src, wq_a_rows, shape.hidden, stream)?;
        let wkv = alloc_l1_fp8(gpu, k, wkv_src, wkv_rows, shape.hidden, stream)?;
        let (wq_a_full, wkv_full) = if tp_split {
            (
                Some(alloc_l1_fp8(
                    gpu,
                    k,
                    attn.wq_a.rows_from(0),
                    shape.q_rank,
                    shape.hidden,
                    stream,
                )?),
                Some(alloc_l1_fp8(
                    gpu,
                    k,
                    attn.wkv.rows_from(0),
                    HEAD_DIM,
                    shape.hidden,
                    stream,
                )?),
            )
        } else {
            (None, None)
        };

        let mut wq_b = [None; PARTS];
        let mut wo_a = [None; PARTS];
        let mut wo_b_columns = [None; PARTS];
        let mut shared = [None; PARTS];
        for part in held.range() {
            wq_b[part] = Some(alloc_l1_fp8(
                gpu,
                k,
                attn.wq_b.rows_from(part * heads_part * HEAD_DIM),
                heads_part * HEAD_DIM,
                shape.q_rank,
                stream,
            )?);
            wo_a[part] = Some(alloc_l1_fp8_groups(
                gpu,
                k,
                attn.wo_a.rows_from(part * groups_part * shape.o_rank),
                groups_part,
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
                    row_part(&moe.shared_w1, part),
                    inter_part,
                    shape.hidden,
                    stream,
                )?;
                let w3 = alloc_l1_fp8(
                    gpu,
                    k,
                    row_part(&moe.shared_w3, part),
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
            let dst = gpu.alloc(shape.experts * shape.hidden * 2)?;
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
