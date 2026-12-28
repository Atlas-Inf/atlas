// SPDX-License-Identifier: AGPL-3.0-only

//! Launchers for the draft head's own kernels (`dsv41_draft.cu`).

use std::ops::Range;

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::parts::{Held, PARTS};

/// Tokens a block of a Markov round takes (`DSV41_MARKOV_THREADS`).
pub(super) const MARKOV_THREADS: usize = 256;

#[derive(Clone, Copy)]
pub struct DraftKernels {
    parts_rows: KernelHandle,
    parts_rows_clip: KernelHandle,
    draft_idx: KernelHandle,
    pub(super) draft_idx_batch: KernelHandle,
    markov: KernelHandle,
    markov_fp8: KernelHandle,
    markov_fp8_top2: KernelHandle,
    pub(super) markov_fp8_batch: KernelHandle,
    pub(super) markov_fp8_batch_top2: KernelHandle,
    markov_reduce: KernelHandle,
    markov_reduce_top2: KernelHandle,
    markov_close_top2: KernelHandle,
    pub(super) markov_reduce_batch: KernelHandle,
    pub(super) markov_reduce_batch_top2: KernelHandle,
    pub(super) markov_close_batch: KernelHandle,
    pub(super) markov_close_batch_top2: KernelHandle,
    pub(super) markov_topk_local: KernelHandle,
    pub(super) markov_chain_local: KernelHandle,
    pub(super) markov_tree_fp8: KernelHandle,
    pub(super) markov_tree_local: KernelHandle,
    pub(super) markov_tree_reduce: KernelHandle,
    fp4_gemv_mx: KernelHandle,
    fp4_gemm_mx_wide: KernelHandle,
    fp6_gemv_mx: KernelHandle,
    fp6_gemm_mx_wide: KernelHandle,
    confidence: KernelHandle,
    pub(super) confidence_batch: KernelHandle,
}

impl DraftKernels {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        Ok(Self {
            parts_rows: gpu.kernel("dsv41_draft", "dsv41_parts_rows")?,
            parts_rows_clip: gpu.kernel("dsv41_draft", "dsv41_parts_rows_clip")?,
            draft_idx: gpu.kernel("dsv41_draft", "dsv41_draft_idx")?,
            draft_idx_batch: gpu.kernel("dsv41_draft", "dsv41_draft_idx_batch")?,
            markov: gpu.kernel("dsv41_draft", "dsv41_markov_round")?,
            markov_fp8: gpu.kernel("dsv41_draft", "dsv41_markov_round_fp8")?,
            markov_fp8_top2: gpu.kernel("dsv41_draft", "dsv41_markov_round_fp8_top2")?,
            markov_fp8_batch: gpu.kernel("dsv41_draft", "dsv41_markov_round_fp8_batch")?,
            markov_fp8_batch_top2: gpu.kernel("dsv41_draft", "dsv41_markov_round_fp8_batch_top2")?,
            markov_reduce: gpu.kernel("dsv41_draft", "dsv41_markov_reduce")?,
            markov_reduce_top2: gpu.kernel("dsv41_draft", "dsv41_markov_reduce_top2")?,
            markov_close_top2: gpu.kernel("dsv41_draft", "dsv41_markov_close_top2")?,
            markov_reduce_batch: gpu.kernel("dsv41_draft", "dsv41_markov_reduce_batch")?,
            markov_reduce_batch_top2: gpu.kernel("dsv41_draft", "dsv41_markov_reduce_batch_top2")?,
            markov_close_batch: gpu.kernel("dsv41_draft", "dsv41_markov_close_batch")?,
            markov_close_batch_top2: gpu.kernel("dsv41_draft", "dsv41_markov_close_batch_top2")?,
            markov_topk_local: gpu.kernel("dsv41_draft", "dsv41_markov_topk_local")?,
            markov_chain_local: gpu.kernel("dsv41_draft", "dsv41_markov_chain_local")?,
            markov_tree_fp8: gpu.kernel("dsv41_draft", "dsv41_markov_tree_fp8")?,
            markov_tree_local: gpu.kernel("dsv41_draft", "dsv41_markov_tree_local")?,
            markov_tree_reduce: gpu.kernel("dsv41_draft", "dsv41_markov_tree_reduce")?,
            fp4_gemv_mx: gpu.kernel("dsv41_l3", "dsv41_fp4_gemv_mx")?,
            fp4_gemm_mx_wide: gpu.kernel("dsv41_l3", "dsv41_fp4_gemm_mx_wide")?,
            fp6_gemv_mx: gpu.kernel("dsv41_head", "dsv41_fp6_gemv_mx")?,
            fp6_gemm_mx_wide: gpu.kernel("dsv41_head", "dsv41_fp6_gemm_mx_wide")?,
            confidence: gpu.kernel("dsv41_l3", "dsv41_draft_confidence")?,
            confidence_batch: gpu.kernel("dsv41_l3", "dsv41_draft_confidence_batch")?,
        })
    }
}

/// MXFP4 L3 GEMV/GEMM (`1 <= m <= 80`) outputting FP32 `[m, out_stride]`.
#[allow(clippy::too_many_arguments)]
pub fn fp4_gemv_mx(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    act_q: DevicePtr,
    act_sf: DevicePtr,
    w_l3: DevicePtr,
    s_l3: DevicePtr,
    out: DevicePtr,
    m: usize,
    n: usize,
    cols: usize,
    out_stride: usize,
    stream: u64,
) -> Result<()> {
    for start in (0..m).step_by(80) {
        let sub = (m - start).min(80);
        let kern = if sub > 16 {
            kernels.fp4_gemm_mx_wide
        } else {
            kernels.fp4_gemv_mx
        };
        KernelLaunch::new(gpu, kern)
            .grid([(n / 16) as u32, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(act_q.offset(start * cols))
            .arg_ptr(act_sf.offset(start * (cols / 32)))
            .arg_ptr(w_l3)
            .arg_ptr(s_l3)
            .arg_ptr(out.offset(start * out_stride * 4))
            .arg_u32(sub as u32)
            .arg_u32(n as u32)
            .arg_u32(cols as u32)
            .arg_u32(out_stride as u32)
            .launch(stream)?;
    }
    Ok(())
}

/// Shared MXFP6 E2M3 GEMV/GEMM (`1 <= m <= 80` per launch) outputting FP32 `[m, out_stride]`.
#[allow(clippy::too_many_arguments)]
pub fn fp6_gemv_mx(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    act_q: DevicePtr,
    act_sf: DevicePtr,
    w_lo: DevicePtr,
    w_hi: DevicePtr,
    w_sf: DevicePtr,
    out: DevicePtr,
    m: usize,
    n: usize,
    cols: usize,
    out_stride: usize,
    stream: u64,
) -> Result<()> {
    for start in (0..m).step_by(80) {
        let sub = (m - start).min(80);
        let kern = if sub > 16 {
            kernels.fp6_gemm_mx_wide
        } else {
            kernels.fp6_gemv_mx
        };
        KernelLaunch::new(gpu, kern)
            .grid([(n / 16) as u32, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(act_q.offset(start * cols))
            .arg_ptr(act_sf.offset(start * (cols / 32)))
            .arg_ptr(w_lo)
            .arg_ptr(w_hi)
            .arg_ptr(w_sf)
            .arg_ptr(out.offset(start * out_stride * 4))
            .arg_u32(sub as u32)
            .arg_u32(n as u32)
            .arg_u32(cols as u32)
            .arg_u32(out_stride as u32)
            .launch(stream)?;
    }
    Ok(())
}

/// Compute DSpark per-row confidence logits on GPU (`[rows]` f32).
#[allow(clippy::too_many_arguments)]
pub fn draft_confidence(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    x: DevicePtr,
    embed: DevicePtr,
    conf_w: DevicePtr,
    drafts: DevicePtr,
    out_conf: DevicePtr,
    rows: usize,
    first_token: u32,
    hidden: usize,
    rank: usize,
    vocab: usize,
    stream: u64,
) -> Result<()> {
    draft_confidence_ptr(
        gpu,
        kernels,
        x,
        embed,
        conf_w,
        drafts,
        out_conf,
        rows,
        first_token,
        DevicePtr::NULL,
        hidden,
        rank,
        vocab,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn draft_confidence_ptr(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    x: DevicePtr,
    embed: DevicePtr,
    conf_w: DevicePtr,
    drafts: DevicePtr,
    out_conf: DevicePtr,
    rows: usize,
    first_token: u32,
    token_ptr: DevicePtr,
    hidden: usize,
    rank: usize,
    vocab: usize,
    stream: u64,
) -> Result<()> {
    draft_confidence_ptr_margin(
        gpu,
        kernels,
        x,
        embed,
        conf_w,
        drafts,
        out_conf,
        rows,
        first_token,
        token_ptr,
        hidden,
        rank,
        vocab,
        DevicePtr::NULL,
        0.0,
        stream,
    )
}

/// Like [`draft_confidence_ptr`], optionally fusing `margin_gain * ln(1 + margins[r])`.
#[allow(clippy::too_many_arguments)]
pub fn draft_confidence_ptr_margin(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    x: DevicePtr,
    embed: DevicePtr,
    conf_w: DevicePtr,
    drafts: DevicePtr,
    out_conf: DevicePtr,
    rows: usize,
    first_token: u32,
    token_ptr: DevicePtr,
    hidden: usize,
    rank: usize,
    vocab: usize,
    margins: DevicePtr,
    margin_gain: f32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.confidence)
        .grid([rows as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(x)
        .arg_ptr(embed)
        .arg_ptr(conf_w)
        .arg_ptr(drafts)
        .arg_ptr(out_conf)
        .arg_u32(first_token)
        .arg_u32(hidden as u32)
        .arg_u32(rank as u32)
        .arg_u32(vocab as u32)
        .arg_ptr(token_ptr)
        .arg_ptr(margins)
        .arg_f32(margin_gain)
        .launch(stream)
}

/// Populate the draft block's `[rows, window + rows]` attention key index
/// table on GPU once per pass (eliminates per-stage host Vec + H2D copy).
#[allow(clippy::too_many_arguments)]
pub fn fill_draft_idx(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    idx: DevicePtr,
    rows: usize,
    seen_start: usize,
    seen_len: usize,
    window: usize,
    stream: u64,
) -> Result<()> {
    let total = (rows * (window + rows)) as u32;
    KernelLaunch::new(gpu, kernels.draft_idx)
        .grid([div_ceil(total, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(idx)
        .arg_u32(rows as u32)
        .arg_u32(seen_start as u32)
        .arg_u32(seen_len as u32)
        .arg_u32(window as u32)
        .launch(stream)
}

/// `out` (`[rows, 4 * part_n]` BF16) = a projection the ranks computed a
/// part each and gathered (`parts`, `[4, rows, part_n]`), a row at a time.
pub fn rows_of_parts(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    parts: DevicePtr,
    out: DevicePtr,
    rows: usize,
    part_n: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.parts_rows)
        .grid([div_ceil((rows * PARTS * part_n) as u32, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(parts)
        .arg_ptr(out)
        .arg_u32(rows as u32)
        .arg_u32(part_n as u32)
        .arg_u32(PARTS as u32)
        .launch(stream)
}

/// Like [`rows_of_parts`], unpacking `num_parts` padded shards `[num_parts,
/// rows, part_n]` into `[rows, out_n]` (`out_n <= num_parts * part_n`).
#[allow(clippy::too_many_arguments)]
pub fn rows_of_parts_clip(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    parts: DevicePtr,
    out: DevicePtr,
    rows: usize,
    part_n: usize,
    num_parts: usize,
    out_n: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.parts_rows_clip)
        .grid([div_ceil((rows * out_n) as u32, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(parts)
        .arg_ptr(out)
        .arg_u32(rows as u32)
        .arg_u32(part_n as u32)
        .arg_u32(num_parts as u32)
        .arg_u32(out_n as u32)
        .launch(stream)
}

/// The Markov head and the vocabulary it is over: `embed` (`[vocab, rank]`
/// BF16) whole, and `head` the same shape, of which a part reads its rows.
#[derive(Clone, Copy)]
pub struct Markov {
    pub embed: DevicePtr,
    pub head: DevicePtr,
    pub vocab: usize,
    pub rank: usize,
}

impl Markov {
    /// Tokens a part of the vocabulary holds, and the candidates it leaves
    /// of a row: a block's best each.
    pub fn share(&self) -> usize {
        self.vocab / PARTS
    }

    pub fn candidates(&self) -> usize {
        self.share().div_ceil(MARKOV_THREADS)
    }

    /// Bytes of one part's candidates of a row.
    pub fn bytes(&self) -> usize {
        self.candidates() * 8
    }

    /// Vocab token range of `part` under `held`.
    pub fn part_range(&self, held: Held, part: usize) -> Range<usize> {
        held.vocab_range(self.vocab, part)
    }

    /// Largest vocab shard length across all parts of `held`.
    pub fn max_share(&self, held: Held) -> usize {
        held.max_vocab_part(self.vocab)
    }

    /// Block candidate count for a shard of `share` tokens.
    pub fn candidates_for(&self, share: usize) -> usize {
        share.div_ceil(MARKOV_THREADS)
    }

    /// Max candidate bytes for one part under `held` (8-byte top-1 winners).
    pub fn max_bytes(&self, held: Held) -> usize {
        self.candidates_for(self.max_share(held)) * 8
    }

    /// Max candidate bytes for one part under `held` (16-byte top-2 winners).
    pub fn max_bytes_top2(&self, held: Held) -> usize {
        self.candidates_for(self.max_share(held)) * 16
    }
}

/// Part `part`'s round of one row of a draft block (`dsv41_markov_round`):
/// the row's `logits` (`[share]` FP32, this part's) with the Markov head's
/// gain after the token before, and the part's best of them into `mine`
/// ([`Markov::bytes`]). The token before is `token` on the first row, and
/// otherwise the best of `before`, every part's candidates of the row
/// before, which also goes to `chosen` (a u32) as that row's draft.
#[allow(clippy::too_many_arguments)]
pub fn markov_round(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    markov: &Markov,
    part: usize,
    logits: DevicePtr,
    before: DevicePtr,
    mine: DevicePtr,
    chosen: DevicePtr,
    token: u32,
    stream: u64,
) -> Result<()> {
    markov_round_count(
        gpu,
        kernels,
        markov,
        part,
        logits,
        before,
        mine,
        chosen,
        PARTS * markov.candidates(),
        token,
        stream,
    )
}

/// Like [`markov_round`] with an explicit candidate `count` in `before`.
#[allow(clippy::too_many_arguments)]
pub fn markov_round_count(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    markov: &Markov,
    part: usize,
    logits: DevicePtr,
    before: DevicePtr,
    mine: DevicePtr,
    chosen: DevicePtr,
    before_count: usize,
    token: u32,
    stream: u64,
) -> Result<()> {
    let share = markov.share();
    markov_round_count_range(
        gpu,
        kernels,
        markov,
        part * share..(part + 1) * share,
        logits,
        before,
        mine,
        chosen,
        before_count,
        token,
        stream,
    )
}

/// Like [`markov_round_count`] over an explicit vocab `range` (supporting uneven 3-rank shards).
#[allow(clippy::too_many_arguments)]
pub fn markov_round_count_range(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    markov: &Markov,
    range: Range<usize>,
    logits: DevicePtr,
    before: DevicePtr,
    mine: DevicePtr,
    chosen: DevicePtr,
    before_count: usize,
    token: u32,
    stream: u64,
) -> Result<()> {
    let (first, share, rank) = (range.start, range.len(), markov.rank);
    KernelLaunch::new(gpu, kernels.markov)
        .grid([markov.candidates_for(share) as u32, 1, 1])
        .block([MARKOV_THREADS as u32, 1, 1])
        .arg_ptr(logits)
        .arg_ptr(markov.head.offset(first * rank * 2))
        .arg_ptr(markov.embed)
        .arg_ptr(before)
        .arg_ptr(mine)
        .arg_ptr(chosen)
        .arg_u32(share as u32)
        .arg_u32(rank as u32)
        .arg_u32(first as u32)
        .arg_u32(before_count as u32)
        .arg_u32(token)
        .arg_u32(markov.vocab as u32)
        .arg_ptr(DevicePtr::NULL)
        .launch(stream)
}

/// FP8 L2-resident Markov head round (`dsv41_markov_round_fp8`).
#[allow(clippy::too_many_arguments)]
pub fn markov_round_fp8(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    markov: &Markov,
    part: usize,
    head_q: DevicePtr,
    head_sf: DevicePtr,
    logits: DevicePtr,
    before: DevicePtr,
    mine: DevicePtr,
    chosen: DevicePtr,
    before_count: usize,
    token: u32,
    stream: u64,
) -> Result<()> {
    let share = markov.share();
    markov_round_fp8_ptr_range(
        gpu,
        kernels,
        markov,
        part * share..(part + 1) * share,
        head_q,
        head_sf,
        logits,
        before,
        mine,
        chosen,
        before_count,
        token,
        DevicePtr::NULL,
        stream,
    )
}

/// Graph-capturable [`markov_round_fp8`] reading row-0 token from `token_ptr`.
#[allow(clippy::too_many_arguments)]
pub fn markov_round_fp8_ptr(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    markov: &Markov,
    part: usize,
    head_q: DevicePtr,
    head_sf: DevicePtr,
    logits: DevicePtr,
    before: DevicePtr,
    mine: DevicePtr,
    chosen: DevicePtr,
    before_count: usize,
    token: u32,
    token_ptr: DevicePtr,
    stream: u64,
) -> Result<()> {
    let share = markov.share();
    markov_round_fp8_ptr_range(
        gpu,
        kernels,
        markov,
        part * share..(part + 1) * share,
        head_q,
        head_sf,
        logits,
        before,
        mine,
        chosen,
        before_count,
        token,
        token_ptr,
        stream,
    )
}

/// Like [`markov_round_fp8_ptr`] over an explicit vocab `range`.
#[allow(clippy::too_many_arguments)]
pub fn markov_round_fp8_ptr_range(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    markov: &Markov,
    range: Range<usize>,
    head_q: DevicePtr,
    head_sf: DevicePtr,
    logits: DevicePtr,
    before: DevicePtr,
    mine: DevicePtr,
    chosen: DevicePtr,
    before_count: usize,
    token: u32,
    token_ptr: DevicePtr,
    stream: u64,
) -> Result<()> {
    let (first, share, rank) = (range.start, range.len(), markov.rank);
    KernelLaunch::new(gpu, kernels.markov_fp8)
        .grid([markov.candidates_for(share) as u32, 1, 1])
        .block([MARKOV_THREADS as u32, 1, 1])
        .arg_ptr(logits)
        .arg_ptr(head_q)
        .arg_ptr(head_sf)
        .arg_ptr(markov.embed)
        .arg_ptr(before)
        .arg_ptr(mine)
        .arg_ptr(chosen)
        .arg_u32(share as u32)
        .arg_u32(rank as u32)
        .arg_u32(first as u32)
        .arg_u32(before_count as u32)
        .arg_u32(token)
        .arg_u32(markov.vocab as u32)
        .arg_ptr(token_ptr)
        .launch(stream)
}

/// Reduce `count` per-block Markov candidates to 1 single 8-byte winner.
pub fn markov_reduce(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    candidates: DevicePtr,
    winner: DevicePtr,
    count: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.markov_reduce)
        .grid([1, 1, 1])
        .block([MARKOV_THREADS as u32, 1, 1])
        .arg_ptr(candidates)
        .arg_ptr(winner)
        .arg_u32(count as u32)
        .launch(stream)
}

/// The last row's draft into `chosen`, from every part's candidates of it:
/// the launch that ends a chain of [`markov_round`]s.
pub fn markov_close(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    markov: &Markov,
    before: DevicePtr,
    chosen: DevicePtr,
    stream: u64,
) -> Result<()> {
    markov_close_count(
        gpu,
        kernels,
        markov,
        before,
        PARTS * markov.candidates(),
        chosen,
        stream,
    )
}

/// Like [`markov_close`] with an explicit candidate `count` in `before`.
pub fn markov_close_count(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    markov: &Markov,
    before: DevicePtr,
    count: usize,
    chosen: DevicePtr,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.markov)
        .grid([1, 1, 1])
        .block([MARKOV_THREADS as u32, 1, 1])
        .arg_ptr(DevicePtr::NULL)
        .arg_ptr(DevicePtr::NULL)
        .arg_ptr(DevicePtr::NULL)
        .arg_ptr(before)
        .arg_ptr(DevicePtr::NULL)
        .arg_ptr(chosen)
        .arg_u32(0)
        .arg_u32(0)
        .arg_u32(0)
        .arg_u32(count as u32)
        .arg_u32(0)
        .arg_u32(markov.vocab as u32)
        .arg_ptr(DevicePtr::NULL)
        .launch(stream)
}

/// Single-seq FP8 L2-resident Markov round emitting 16-byte top-2 block winners
/// and writing `(chosen, margin_out)` for the preceding row from `before`.
#[allow(clippy::too_many_arguments)]
pub fn markov_round_fp8_top2_ptr_range(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    markov: &Markov,
    range: Range<usize>,
    head_q: DevicePtr,
    head_sf: DevicePtr,
    logits: DevicePtr,
    before: DevicePtr,
    mine: DevicePtr,
    chosen: DevicePtr,
    margin_out: DevicePtr,
    before_count: usize,
    token: u32,
    token_ptr: DevicePtr,
    stream: u64,
) -> Result<()> {
    let (first, share, rank) = (range.start, range.len(), markov.rank);
    KernelLaunch::new(gpu, kernels.markov_fp8_top2)
        .grid([markov.candidates_for(share) as u32, 1, 1])
        .block([MARKOV_THREADS as u32, 1, 1])
        .arg_ptr(logits)
        .arg_ptr(head_q)
        .arg_ptr(head_sf)
        .arg_ptr(markov.embed)
        .arg_ptr(before)
        .arg_ptr(mine)
        .arg_ptr(chosen)
        .arg_ptr(margin_out)
        .arg_u32(share as u32)
        .arg_u32(rank as u32)
        .arg_u32(first as u32)
        .arg_u32(before_count as u32)
        .arg_u32(token)
        .arg_u32(markov.vocab as u32)
        .arg_ptr(token_ptr)
        .launch(stream)
}

/// Dual-Exact BF16 Top-K rescore candidate count inside Markov reduction CTAs
/// (`ATLAS_DSV41_MARKOV_RESCORE`, default `0` = disabled; MXFP6 draft head
/// achieves exact-grade acceptance without per-step BF16 rescore overhead).
pub fn markov_rescore_k() -> usize {
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("ATLAS_DSV41_MARKOV_RESCORE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|k| k.min(16))
            .unwrap_or(0)
    })
}

/// Reduce `count` 16-byte per-block top-2 Markov winners into 1 16-byte rank winner,
/// optionally rescoring top-`rescore_k` candidates in exact BF16 against `bf16_head`
/// and `markov_head` inside the same reduction CTA.
#[allow(clippy::too_many_arguments)]
pub fn markov_reduce_top2(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    candidates: DevicePtr,
    winner: DevicePtr,
    count: usize,
    normed_row: DevicePtr,
    bf16_head: DevicePtr,
    markov_head: DevicePtr,
    markov_embed: DevicePtr,
    last_tok_ptr: DevicePtr,
    token: u32,
    range: Range<usize>,
    hidden: usize,
    rank: usize,
    vocab: usize,
    rescore_k: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.markov_reduce_top2)
        .grid([1, 1, 1])
        .block([MARKOV_THREADS as u32, 1, 1])
        .arg_ptr(candidates)
        .arg_ptr(winner)
        .arg_u32(count as u32)
        .arg_ptr(normed_row)
        .arg_ptr(bf16_head)
        .arg_ptr(markov_head)
        .arg_ptr(markov_embed)
        .arg_ptr(last_tok_ptr)
        .arg_u32(token)
        .arg_u32(range.start as u32)
        .arg_u32(range.len() as u32)
        .arg_u32(hidden as u32)
        .arg_u32(rank as u32)
        .arg_u32(vocab as u32)
        .arg_u32(rescore_k as u32)
        .launch(stream)
}

/// Close a single-seq 16-byte top-2 Markov chain: writes `*chosen` and `*margin_out`.
pub fn markov_close_top2(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    before: DevicePtr,
    count: usize,
    chosen: DevicePtr,
    margin_out: DevicePtr,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.markov_close_top2)
        .grid([1, 1, 1])
        .block([MARKOV_THREADS as u32, 1, 1])
        .arg_ptr(before)
        .arg_ptr(chosen)
        .arg_ptr(margin_out)
        .arg_u32(count as u32)
        .launch(stream)
}

#[cfg(test)]
#[path = "draft_test_gpu.rs"]
mod test_gpu;
