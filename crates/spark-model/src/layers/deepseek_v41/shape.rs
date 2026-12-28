// SPDX-License-Identifier: AGPL-3.0-only

//! The dimensions, kernels and working buffers of a DeepSeek-V4.1 block.

use anyhow::{Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};

use super::beside::Beside;
use super::cache_recipe::WINDOW;
pub use super::cache_recipe::ladder;
use super::gemm::GemmScratch;
use super::hc::{HcKernels, HcShape};
use super::index::{INDEX_DIM, IndexKernels};
use super::l3::{L3Kernels, L3Scratch};
use super::moe::MoeKernels;
use super::moe_gemm::{ExpertGemm, expert_gemm_rows};
use super::moe_grouped::GroupedScratch;
use super::ops::{HEAD_DIM, Kernels, MAX_KEYS, attn_records};
use super::parts::{Held, PARTIAL_ROWS, PARTS, PartKernels};
use super::side::SideKernels;

/// The dimensions and constants of a block.
#[derive(Clone, Copy)]
pub struct Shape {
    pub hidden: usize,
    pub heads: usize,
    pub q_rank: usize,
    pub o_groups: usize,
    pub o_rank: usize,
    pub rope: usize,
    pub inter: usize,
    pub experts: usize,
    pub top_k: usize,
    pub route_scale: f32,
    pub swiglu_limit: f32,
    pub norm_eps: f32,
    pub index_topk: usize,
    pub index_heads: usize,
    /// The two-level top-k keeps this many blocks of this many compressed
    /// positions.
    pub candidate_blocks: usize,
    pub candidate_block_size: usize,
    /// Raw token ID for `<｜deepseek_image｜>` (0 when vision is absent).
    pub image_token_id: u32,
    pub hc: HcShape,
}

/// The reference clamps SwiGLU at 10; the release's config says so and the
/// shared parser does not carry it.
const SWIGLU_LIMIT: f32 = 10.0;

impl Shape {
    pub fn from_config(c: &ModelConfig) -> Result<Self> {
        ensure!(
            c.head_dim == HEAD_DIM && c.sliding_window as usize == WINDOW,
            "deepseek_v41: head_dim {} and window {} are not the 512 and 128 the kernels are built for",
            c.head_dim,
            c.sliding_window
        );
        ensure!(
            c.num_attention_heads.is_multiple_of(PARTS)
                && c.o_groups.is_multiple_of(PARTS)
                && c.moe_intermediate_size.is_multiple_of(PARTS * 32),
            "deepseek_v41: {} heads, {} output groups and {} expert rows do not split in {PARTS} parts",
            c.num_attention_heads,
            c.o_groups,
            c.moe_intermediate_size
        );
        ensure!(
            c.index_head_dim == INDEX_DIM,
            "deepseek_v41: index_head_dim {} is not the {INDEX_DIM} the kernels are built for",
            c.index_head_dim
        );
        // Below `index_topk` positions every one is chosen and no candidates
        // are looked at, which holds only if candidates cover that many.
        ensure!(
            c.candidate_source_layer_id.is_none()
                || c.candidate_topk_blocks * c.candidate_block_size >= c.index_topk,
            "deepseek_v41: {} candidate blocks of {} hold fewer than index_topk {}",
            c.candidate_topk_blocks,
            c.candidate_block_size,
            c.index_topk
        );
        Ok(Self {
            hidden: c.hidden_size,
            heads: c.num_attention_heads,
            q_rank: c.q_lora_rank,
            o_groups: c.o_groups,
            o_rank: c.o_lora_rank,
            rope: c.qk_rope_head_dim,
            inter: c.moe_intermediate_size,
            experts: c.num_experts,
            top_k: c.num_experts_per_tok,
            route_scale: c.routed_scaling_factor as f32,
            swiglu_limit: SWIGLU_LIMIT,
            norm_eps: c.rms_norm_eps as f32,
            index_topk: c.index_topk,
            index_heads: c.index_n_heads,
            candidate_blocks: c.candidate_topk_blocks,
            candidate_block_size: c.candidate_block_size,
            image_token_id: c.vision.as_ref().map_or(0, |v| v.image_pad_token_id),
            hc: HcShape {
                hidden: c.hidden_size,
                copies: c.hc_mult,
                sinkhorn_iters: c.hc_sinkhorn_iters,
                norm_eps: c.rms_norm_eps as f32,
                hc_eps: c.hc_eps,
            },
        })
    }
}

/// Every kernel a block launches.
#[derive(Clone, Copy)]
pub struct BlockKernels {
    pub cache: Kernels,
    pub cqsp64: Option<super::cqsp64::Cqsp64Kernels>,
    pub hc: HcKernels,
    pub index: IndexKernels,
    pub l3: L3Kernels,
    pub moe: MoeKernels,
    pub parts: PartKernels,
    pub side: SideKernels,
    pub rms_norm: KernelHandle,
}

impl BlockKernels {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        Ok(Self {
            cache: Kernels::load(gpu)?,
            cqsp64: super::cqsp64::Cqsp64Kernels::try_load(gpu)?,
            hc: HcKernels::load(gpu)?,
            index: IndexKernels::load(gpu)?,
            l3: L3Kernels::load(gpu)?,
            moe: MoeKernels::load(gpu)?,
            parts: PartKernels::load(gpu)?,
            side: SideKernels::load(gpu)?,
            rms_norm: gpu.kernel("rms_norm_vanilla", "rms_norm_vanilla")?,
        })
    }
}

/// Rows of a sequence a block runs together unless `ATLAS_DSV41_ROWS` says
/// otherwise: a decode step is one, a prefill chunk goes through in turns of
/// this many. The more rows, the more of them choose the same expert and
/// share one read of its weights: at 512 an expert has eight rows on average.
pub const ROWS: usize = 512;

/// The batch a model's blocks are given room for.
pub fn batch_rows() -> usize {
    std::env::var("ATLAS_DSV41_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&rows| rows > 0)
        .unwrap_or(ROWS)
}

/// The most tokens a compressor pools into one key that there is room for.
pub const MAX_RATIO: usize = 8;

/// Scores (query, compressed position) one launch of the indexer may leave:
/// the queries of a batch are scored this many at a time, a sixth of a
/// gigabyte of scratch.
const SCORES: usize = 1 << 25;

/// Working buffers for a batch of up to `ROWS` rows, shared by every block
/// of a model: blocks run one after another. Unless it says otherwise a
/// buffer is `[rows, ..]`, and those of the parts `[PARTS, rows, ..]`.
pub struct Scratch {
    /// Rows there is room for.
    pub(super) rows: usize,
    /// A device word for the ranks to agree on (`Layer::agree_on_rows`).
    pub(super) word: DevicePtr,
    /// The routed experts of a batch, grouped; and the shared expert's
    /// `[rows, 2, inter / PARTS]` gate and up rows.
    pub(super) grouped: GroupedScratch,
    pub(super) shared_gate_up: DevicePtr,
    /// A batch's activation as a GEMM reads it, and `[rows, hidden / PARTS]`
    /// BF16: one part of the shared expert's output from one.
    pub(super) gemm: GemmScratch,
    pub(super) shared_out: DevicePtr,
    /// The routed experts of a large batch as grouped GEMMs, where batches
    /// are that large.
    pub(super) expert_gemm: Option<ExpertGemm>,
    /// SM121 L1/L3 decode scratch buffers (`1 <= M <= 16`).
    pub(super) l3: L3Scratch,
    /// `[128 + rows, 512]` BF16: the window's keys in position order and
    /// then the batch's own, when a batch is more than one row.
    pub(super) chunk_keys: DevicePtr,
    /// `[64, 128, 512]` BF16 (`8 MiB` total, shared across layers): per-layer
    /// window ring captured in-pass at `tail_cut` without a 2nd prefill pass.
    pub(super) tail_windows: DevicePtr,
    pub(super) x: DevicePtr,
    pub(super) normed: DevicePtr,
    pub(super) quantized: DevicePtr,
    pub(super) q_low: DevicePtr,
    /// The low-rank query, normed: what the heads' projection and the
    /// indexer's read, rounding it to FP8 on the way in.
    pub(super) q_low_normed: DevicePtr,
    pub(super) q: DevicePtr,
    pub(super) q_bytes: usize,
    pub(super) key: DevicePtr,
    pub(super) idx: DevicePtr,
    /// `[max_positions]` u32, each its own index: the word a rotation reads
    /// for a position, with nothing to upload.
    pub(super) positions: DevicePtr,
    /// `[max_positions / 2]` u32 (`0, 2, 4, ...`): precomputed group positions
    /// for `ratio == 2` compressors so `compress_from` never needs H2D copies.
    pub(super) even_positions: DevicePtr,
    /// `[128]` u32 per-step row positions & `[4]` u32 `[pos, swa_floor, 0, 0]`
    /// uploaded once before graph replay so graphed kernels take no position scalar.
    pub(super) step_positions: DevicePtr,
    pub(super) step_meta: DevicePtr,
    /// Race-free per-layer metadata staging (`bank0` event-gated zero-copy for
    /// graphed multi-seq; `eager` stream-ordered H2D for eager/tree/draft calls).
    pub(super) multi_meta: super::seen::MultiMeta,
    pub(super) max_positions: usize,
    pub(super) attended: DevicePtr,
    /// What the attention keeps of one part's heads between its launches.
    pub(super) attn_records: DevicePtr,
    pub(super) o_low: DevicePtr,
    /// `[top_k + 1, 2, inter / PARTS]` BF16: one part's gate and up rows of
    /// each chosen expert, then of the shared expert.
    pub(super) gate_up: DevicePtr,
    /// `[PARTS, rows * (top_k + 1), inter / PARTS]` BF16: the parts of the
    /// experts' hidden activations, in FP8. A token alone has its chosen
    /// experts' and then the shared expert's; a batch has its (row, expert)
    /// pairs' in expert order and then every row's shared expert's. Like
    /// every buffer in parts, a part follows the last with no room between
    /// for the rows a batch does not have.
    pub(super) inner_parts: DevicePtr,
    /// `[rows, top_k + 1, hidden / PARTS]` BF16: one part of each expert's
    /// output.
    pub(super) slot_out: DevicePtr,
    /// `[PARTS, rows, hidden / PARTS]` BF16 each: the parts of the
    /// attention's output and of the MoE's.
    pub(super) attn_out: DevicePtr,
    pub(super) moe_out: DevicePtr,
    /// `[PARTS, rows, hidden]` FP32 for [`PARTIAL_ROWS`] rows at most: each
    /// part's partial of a few rows' attention output (`block_out.rs`).
    pub(super) attn_partial: DevicePtr,
    /// Scratch as large as the largest gather, for one that is not in place.
    /// The tiled scales of a batch's attention output in codes
    /// (`ops::Coded`): a group of heads [`Scratch::attn_scale_bytes`] after
    /// the last, for the groups of the parts held.
    pub(super) attn_scales: DevicePtr,
    pub(super) gather_recv: DevicePtr,
    /// A stream for the gathers a batch's launches can run beside.
    pub(super) beside: Beside,
    /// `[experts]` FP32: the routing score of every expert.
    pub(super) route_scores: DevicePtr,
    pub(super) chosen: DevicePtr,
    pub(super) weights: DevicePtr,
    /// `[rows + MAX_RATIO, 512]` FP32 each: a compressor's key and gate
    /// projections of the tokens a group was left open with and then of the
    /// batch's; `[rows, 512]` BF16, the keys pooled from them; and `[rows]`
    /// u32, the positions the groups are turned to.
    pub(super) pool_kv: DevicePtr,
    pub(super) pool_score: DevicePtr,
    pub(super) pooled: DevicePtr,
    pub(super) group_positions: DevicePtr,
    pub(super) site_pre: DevicePtr,
    /// The mix's partial sums, a block of the token each; and `[rows, 3 *
    /// mix rows]` FP32, a batch's from its GEMM.
    pub(super) hc_partials: DevicePtr,
    pub(super) hc_sums: DevicePtr,
    pub(super) post: DevicePtr,
    pub(super) comb: DevicePtr,
    /// The indexer's query heads and head weights, `[score_rows, ..]`, and
    /// the index keys of a batch's groups, `[rows, 128]`.
    pub(super) index_q: DevicePtr,
    pub(super) index_weights_f32: DevicePtr,
    pub(super) index_weights: DevicePtr,
    pub(super) index_key_f32: DevicePtr,
    pub(super) index_key: DevicePtr,
    /// `[score_rows, max_groups]`: a row the scores of one query.
    pub(super) scores_f32: DevicePtr,
    pub(super) scores: DevicePtr,
    /// The compressed positions a row of `scores` has room for, and the
    /// queries one launch scores.
    pub(super) max_groups: usize,
    pub(super) score_rows: usize,
}

impl Scratch {
    /// Bytes of one group of heads' tiled scales, for batches of `rows`.
    pub(super) fn attn_scale_bytes(s: &Shape, rows: usize) -> usize {
        crate::layers::ops::mx_lt_scale_bytes(rows, s.heads / s.o_groups * HEAD_DIM)
    }

    /// `max_positions` bounds a sequence, and so the compressed positions one
    /// query scores.
    pub fn alloc(gpu: &dyn GpuBackend, s: &Shape, max_positions: usize) -> Result<Self> {
        Self::alloc_rows(gpu, s, max_positions, ROWS, Held::ALL)
    }

    /// The same with room for batches of `rows` rows, on a rank that holds
    /// `held` of the parts.
    pub fn alloc_rows(
        gpu: &dyn GpuBackend,
        s: &Shape,
        max_positions: usize,
        rows: usize,
        held: Held,
    ) -> Result<Self> {
        Self::alloc_rows_inner(gpu, s, max_positions, rows, held, true)
    }

    /// Window-only scratch for draft stages (`ratio == 0`, no indexer or
    /// compressor): skips ~206 MiB of unused indexer score tables and
    /// compressor scratch while retaining full `positions` for RoPE.
    pub fn alloc_draft(
        gpu: &dyn GpuBackend,
        s: &Shape,
        max_positions: usize,
        rows: usize,
        held: Held,
    ) -> Result<Self> {
        Self::alloc_rows_inner(gpu, s, max_positions, rows, held, false)
    }

    fn alloc_rows_inner(
        gpu: &dyn GpuBackend,
        s: &Shape,
        max_positions: usize,
        rows: usize,
        held: Held,
        has_indexer: bool,
    ) -> Result<Self> {
        ensure!(rows > 0, "deepseek_v41: batches of no rows");
        // Align multi-rank prefill scratch to a multiple of `held.total * 16`
        // (48 on TP=3 -> 32768 rounds up to 32784 = 3 * PM_BAND_M; 64 on TP=4)
        // so `Layer::owned`, CQSP-64, pipelined AllGather, and ReduceScatter
        // stay active regardless of the requested `ATLAS_DSV41_ROWS`.
        let rows = if !held.is_whole() && rows >= 1024 {
            rows.next_multiple_of(held.total * 16)
        } else {
            rows
        };
        let max_groups = if has_indexer { max_positions.max(1) } else { 1 };
        let score_rows = if has_indexer {
            (SCORES / max_groups).clamp(1, rows)
        } else {
            1
        };
        let bf16 = |values: usize| gpu.alloc(values * 2);
        let f32s = |values: usize| gpu.alloc(values * 4);
        let copies = s.hc.copies;
        let held_heads = held.held_heads_range(s.heads, s.o_groups).len();
        let held_groups = held.held_group_range(s.o_groups).len();
        let inter_part = held.part_even(s.inter);
        // On 3-rank Rank 0 (`held_heads = 16`), CQSP-64 runs all 64 heads on
        // `rows / 3` owned rows (`21.33 * rows` head-rows > `16 * rows`); size
        // `q` to cover `s.heads.div_ceil(held.total)` = 22 heads when CQSP-64
        // is enabled. On 4-rank and Ranks 1-2 (`24 >= 22`), `q_heads == held_heads`.
        let q_heads = if held.is_three() && !super::cqsp64::disabled_by_env() {
            held_heads.max(s.heads.div_ceil(held.total))
        } else {
            held_heads
        };
        let q_bytes = rows * (q_heads * HEAD_DIM) * 2;
        let attended_bytes = rows * (held_heads * HEAD_DIM) * 2;
        let q = gpu.alloc(q_bytes)?;
        let attended = gpu.alloc(attended_bytes)?;
        let expert_gemm = match expert_gemm_rows() {
            from if from > 0 && rows >= from => Some(ExpertGemm::alloc_with_alias(
                gpu,
                s,
                rows,
                held,
                Some((q, q_bytes)),
            )?),
            _ => None,
        };
        let has_expert_gemm = expert_gemm.is_some();
        let gu_rows = expert_gemm
            .as_ref()
            .filter(|_| rows > ROWS)
            .map_or(rows, |b| {
                b.from.max(super::moe_grouped::DEVICE_ROWS).min(rows)
            });
        // MoE-only buffers (`inner_parts`, `shared_gate_up`) and Indexer-only
        // score buffers (`scores_f32`, `scores`) never overlap with Attention
        // (`attended`) or with each other; alias them into `attended` when
        // large enough (saves ~600-800 MiB at prefill sizes).
        // `route_scores` is NOT aliased into `attended` because `block_pipe`
        // writes `route_scores` during its 4-quarter loop while `attended`
        // still holds live CQSP-64 `(codes, sfs)` for later quarters.
        // When `has_expert_gemm` is active, large batches store FP8 codes+scales
        // (`Sent::new`, 1.03125 B/elem) rather than BF16 (2 B/elem), keeping
        // Rank 0's `moe_alias_need` (`270 MiB`) inside its `537 MiB` `attended`.
        let align256 = |n: usize| n.next_multiple_of(256);
        let inner_bytes = if has_expert_gemm {
            let sent_bytes =
                super::moe_gemm::Sent::new(rows * s.top_k, rows, inter_part).bytes * held.count;
            let small_bytes = gu_rows * (s.top_k + 1) * (inter_part * held.count) * 2;
            sent_bytes.max(small_bytes)
        } else {
            rows * (s.top_k + 1) * (inter_part * held.count) * 2
        };
        let shared_gu_bytes = rows * 2 * inter_part * 2;
        let route_bytes = rows * s.experts * 4;
        let moe_alias_need = align256(inner_bytes) + shared_gu_bytes;
        let (inner_parts, shared_gate_up) = if moe_alias_need <= attended_bytes {
            let off_gu = align256(inner_bytes);
            (attended, attended.offset(off_gu))
        } else {
            (gpu.alloc(inner_bytes)?, gpu.alloc(shared_gu_bytes)?)
        };
        let route_scores = gpu.alloc(route_bytes)?;
        let scores_f32_bytes = score_rows * max_groups * 4;
        let scores_bf16_bytes = score_rows * max_groups * 2;
        let (scores_f32, scores) = if align256(scores_f32_bytes) + scores_bf16_bytes
            <= attended_bytes
        {
            (attended, attended.offset(align256(scores_f32_bytes)))
        } else {
            (gpu.alloc(scores_f32_bytes)?, gpu.alloc(scores_bf16_bytes)?)
        };
        // `shared_out` (`[rows, hidden]` BF16) is only live during MoE (or
        // pre-attention batched compress), never overlapping with `q` or with
        // `ExpertGemm`'s `(codes, sf)` at the front of `q`.
        let eg_alias_used = if has_expert_gemm {
            let codes_bytes = rows.next_multiple_of(held.total) * s.hidden;
            let sf_bytes = rows * s.top_k * s.inter / 32;
            align256(codes_bytes) + align256(sf_bytes)
        } else {
            0
        };
        let shared_out_bytes = rows * s.hidden * 2;
        let shared_out = if eg_alias_used + shared_out_bytes <= q_bytes {
            q.offset(eg_alias_used)
        } else {
            gpu.alloc(shared_out_bytes)?
        };
        // When `held.count == 1`, `q` is dead before `wo_a` writes `o_low`,
        // and placing `o_low` after `(in_codes, in_scales, shared_out)` avoids
        // any overlap with `block_pipe`'s gathered MoE inputs or `wo_b_col`'s
        // `shared_out` staging.
        let o_low_bytes = rows * (s.o_groups * s.o_rank) * 2;
        let o_low_off = align256(eg_alias_used) + align256(shared_out_bytes);
        let o_low = if held.count == 1 && o_low_off + o_low_bytes <= q_bytes {
            q.offset(o_low_off)
        } else {
            gpu.alloc(o_low_bytes)?
        };
        // Large prefill (`rows > 4096`) uses fused MXFP8 site outputs and leaves
        // `quantized` null; smaller non-fused callers (`rows <= 4096`, `at == 0`)
        // touch at most ~67 MiB at the base of `attended` / MoE alias, disjoint
        // from the top of `attended`.
        let quant_bytes = rows * s.hidden * 2;
        let quantized = if has_expert_gemm
            && rows >= 8192
            && attended_bytes >= quant_bytes + (128 << 20)
        {
            attended.offset((attended_bytes - quant_bytes) & !255)
        } else {
            gpu.alloc(quant_bytes)?
        };
        // `attn_out` and `moe_out` have strictly disjoint live ranges across
        // attention -> FFN site -> MoE -> next-layer attention site.
        let attn_out = bf16(rows * s.hidden)?;
        let moe_out = attn_out;
        Ok(Self {
            rows,
            word: gpu.alloc(64)?,
            grouped: GroupedScratch::alloc(gpu, rows, gu_rows, s.top_k, s.experts, inter_part)?,
            shared_gate_up,
            gemm: GemmScratch::alloc(gpu, rows, s.hidden.max(s.o_groups * s.o_rank))?,
            shared_out,
            expert_gemm,
            l3: L3Scratch::alloc_for(gpu, s, held)?,
            chunk_keys: bf16((WINDOW + rows) * HEAD_DIM)?,
            tail_windows: if has_indexer {
                bf16(64 * WINDOW * HEAD_DIM)?
            } else {
                DevicePtr::NULL
            },
            x: bf16(rows * (s.hidden))?,
            normed: bf16(rows * (s.hidden))?,
            quantized,
            q_low: bf16(rows * (s.q_rank))?,
            q_low_normed: bf16(rows * (s.q_rank))?,
            // The heads of the parts held, the first of them first.
            q,
            q_bytes,
            key: bf16(rows * (HEAD_DIM))?,
            idx: f32s(rows * (MAX_KEYS))?,
            positions: {
                let table = f32s(max_positions.max(1))?;
                let words: Vec<u8> = (0..max_positions as u32)
                    .flat_map(u32::to_le_bytes)
                    .collect();
                gpu.copy_h2d(&words, table)?;
                table
            },
            even_positions: if has_indexer {
                let count = max_positions.div_ceil(2).max(1);
                let table = f32s(count)?;
                let words: Vec<u8> = (0..count as u32)
                    .flat_map(|g| (g * 2).to_le_bytes())
                    .collect();
                gpu.copy_h2d(&words, table)?;
                table
            } else {
                f32s(1)?
            },
            step_positions: f32s(128)?,
            step_meta: f32s(4)?,
            multi_meta: super::seen::MultiMeta::alloc(gpu)?,
            max_positions,
            attended,
            // Skip `attn_records` past 64 rows at prefill sizes (`dsv41_attn_batch_tc` ignores it).
            attn_records: gpu.alloc(attn_records(
                if rows >= 2048 { 64 } else { rows },
                held_heads,
            ))?,
            o_low,
            gate_up: bf16((s.top_k + 1) * 2 * inter_part)?,
            // Column-split `w2` computes only held parts' hidden activations (no
            // inter-rank `inner_parts` gather), saving 3/4 of this buffer on TP=4.
            inner_parts,
            // When `expert_gemm` handles large batches (`rows > DEVICE_ROWS`),
            // `slot_out` is only used by small-batch `moe_grouped` (`<= DEVICE_ROWS`).
            slot_out: {
                let slot_rows = if has_expert_gemm {
                    rows.min(super::moe_grouped::DEVICE_ROWS)
                } else {
                    rows
                };
                gpu.alloc(
                    (slot_rows * (s.top_k + 1) * (s.hidden / PARTS) * 2).max(
                        rows.min(super::moe_grouped::DEVICE_ROWS) * (s.top_k + 1) * s.hidden * 4,
                    ),
                )?
            },
            attn_out,
            moe_out,
            attn_partial: f32s(PARTS * rows.min(PARTIAL_ROWS) * s.hidden)?,
            attn_scales: gpu.alloc(held_groups * Self::attn_scale_bytes(s, rows))?,
            beside: Beside::alloc(gpu)?,
            gather_recv: {
                let flag_rows = if super::tail::ced_enabled() {
                    rows.min(WINDOW + 32)
                } else {
                    rows
                };
                let flags = (has_indexer && s.candidate_block_size > 0)
                    .then(|| flag_rows * max_groups.div_ceil(s.candidate_block_size))
                    .unwrap_or(0);
                let wide_part = if held.count == 1 && has_expert_gemm {
                    s.o_groups * s.o_rank
                } else {
                    ((s.top_k + 1) * s.inter).max(s.o_groups * s.o_rank)
                };
                let bytes = (rows * wide_part * 2)
                    .max(rows.min(PARTIAL_ROWS) * PARTS * s.hidden * 4)
                    .max(if has_indexer {
                        rows * s.index_topk * 4
                    } else {
                        0
                    })
                    .max(flags);
                gpu.alloc(bytes)?
            },
            route_scores,
            chosen: f32s(rows * (s.top_k))?,
            weights: f32s(rows * (s.top_k))?,
            pool_kv: f32s(if has_indexer {
                (rows + MAX_RATIO) * HEAD_DIM
            } else {
                1
            })?,
            pool_score: f32s(if has_indexer {
                (rows + MAX_RATIO) * HEAD_DIM
            } else {
                1
            })?,
            pooled: bf16(if has_indexer { rows * HEAD_DIM } else { 1 })?,
            group_positions: f32s(if has_indexer { rows } else { 1 })?,
            site_pre: f32s(rows * (copies))?,
            hc_partials: gpu.alloc(s.hc.partials(rows))?,
            hc_sums: f32s(rows * 3 * super::hc::mix_rows(copies))?,
            post: f32s(rows * (copies))?,
            comb: f32s(rows * (copies * copies))?,
            index_q: bf16(if has_indexer {
                score_rows * s.index_heads * INDEX_DIM
            } else {
                1
            })?,
            index_weights_f32: f32s(if has_indexer {
                score_rows * s.index_heads
            } else {
                1
            })?,
            index_weights: bf16(if has_indexer {
                score_rows * s.index_heads
            } else {
                1
            })?,
            index_key_f32: f32s(if has_indexer { rows * INDEX_DIM } else { 1 })?,
            index_key: bf16(if has_indexer { rows * INDEX_DIM } else { 1 })?,
            scores_f32,
            scores,
            max_groups,
            score_rows,
        })
    }

    /// Legacy hook retained for multi-seq step boundaries (`MultiMeta` uses
    /// event-gated bank 0 for graphs and stream-ordered H2D for eager calls).
    pub(super) fn flip_multi_meta_bank(&self) {}

    /// Fixed device pointer of bank-0 slot `(layer_idx % 48, sub_slot)`.
    pub(super) fn multi_meta_ptr(&self, bank: usize, layer: usize, sub: usize) -> DevicePtr {
        debug_assert_eq!(bank, 0, "multi_meta_ptr only addresses bank 0");
        self.multi_meta.ptr_bank0(layer, sub)
    }

    /// Stage `bytes` into an explicit bank/slot of `multi_meta`.
    pub(super) fn stage_multi_meta_bank(
        &self,
        gpu: &dyn GpuBackend,
        bank: usize,
        layer: usize,
        sub: usize,
        bytes: &[u8],
        stream: u64,
    ) -> Result<DevicePtr> {
        if bank == 0 {
            self.multi_meta.stage_bank0(gpu, layer, sub, bytes, stream)
        } else {
            self.multi_meta.stage_eager(gpu, layer, sub, bytes, stream)
        }
    }

    /// Per-layer 128-row BF16 window ring destination for in-pass `tail_cut` capture.
    pub(super) fn tail_window(&self, layer: usize) -> Option<DevicePtr> {
        (!self.tail_windows.is_null() && layer < 64)
            .then(|| self.tail_windows.offset(layer * WINDOW * HEAD_DIM * 2))
    }

    /// Stage `bytes` via stream-ordered H2D for eager/tree/draft callers.
    pub(super) fn stage_multi_meta(
        &self,
        gpu: &dyn GpuBackend,
        layer: usize,
        sub: usize,
        bytes: &[u8],
        stream: u64,
    ) -> Result<DevicePtr> {
        self.multi_meta.stage_eager(gpu, layer, sub, bytes, stream)
    }
}
