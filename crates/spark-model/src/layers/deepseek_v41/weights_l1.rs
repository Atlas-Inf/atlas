// SPDX-License-Identifier: AGPL-3.0-only

//! SM121 L1-tiled (`8×64`) FP8 decode weight slices for a DeepSeek-V4.1 block.
//!
//! Built once at load time on GPU from the loaded row-major FP8 projections
//! (~22 MB per layer per rank = ~0.9 GB across 40 layers, < 4% of free VRAM),
//! keeping cuBLASLt prefill weights untouched while enabling 230 GB/s coalesced
//! `mxf8f6f4` decode GEMVs (`dsv41_l3.cu`) and TP-split `wq_a`/`wkv`/`indexer.wq_b`.

use anyhow::Result;
use spark_runtime::gpu::GpuBackend;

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
    pub wq_a_rows: usize,
    pub wkv_rows: usize,
    pub wq_b: Parted,
    pub wo_a: Parted,
    pub wo_b_columns: Parted,
    pub index_wq_b: Option<Slice>,
    pub index_wq_b_rows: usize,
    /// `[w1, w3, w2]` in L1 per held part for the shared expert.
    pub shared: [Option<[Slice; 3]>; PARTS],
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

        // TP-split wq_a/wkv/indexer.wq_b adds 48 RDMA gathers/step; only opt-in
        // when link RTT is under ~15 us. Replicated L1 at 238 GB/s is faster.
        let tp_split = held.count == 1 && std::env::var_os("ATLAS_DSV41_TP_SPLIT_QK").is_some();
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

        let index_total = shape.index_heads * INDEX_DIM;
        let (index_wq_b, index_wq_b_rows) = match indexer {
            Some(idx) if index_total.is_multiple_of(PARTS * 8) => {
                let rows = if tp_split {
                    index_total / PARTS
                } else {
                    index_total
                };
                let src = if tp_split {
                    idx.wq_b.rows_from(held.first * rows)
                } else {
                    idx.wq_b.rows_from(0)
                };
                (
                    Some(alloc_l1_fp8(gpu, k, src, rows, shape.q_rank, stream)?),
                    rows,
                )
            }
            _ => (None, 0),
        };
        gpu.synchronize(stream)?;
        Ok(Some(Self {
            tp_split,
            wq_a,
            wkv,
            wq_a_rows,
            wkv_rows,
            wq_b,
            wo_a,
            wo_b_columns,
            index_wq_b,
            index_wq_b_rows,
            shared,
        }))
    }

    pub fn free(&self, gpu: &dyn GpuBackend) -> Result<()> {
        let free_slice = |s: Slice| -> Result<()> {
            gpu.free(s.data)?;
            gpu.free(s.scales)
        };
        free_slice(self.wq_a)?;
        free_slice(self.wkv)?;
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
        Ok(())
    }
}
