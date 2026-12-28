// SPDX-License-Identifier: AGPL-3.0-only

//! Launchers for batched DSpark propose kernels (`B = 2..=3` sequences in one
//! weight sweep across the draft stages, FP4 L3 head, and FP8 Markov head).

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::draft_ops::{DraftKernels, MARKOV_THREADS, Markov};
use super::parts::Held;

/// Populate the batched draft key index table `[B * rows, window + rows]` on GPU.
#[allow(clippy::too_many_arguments)]
pub fn fill_draft_idx_batch(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    idx: DevicePtr,
    seen_starts: DevicePtr,
    seen_lens: DevicePtr,
    batch: usize,
    rows: usize,
    window: usize,
    stream: u64,
) -> Result<()> {
    let total = (batch * rows * (window + rows)) as u32;
    KernelLaunch::new(gpu, kernels.draft_idx_batch)
        .grid([div_ceil(total, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(idx)
        .arg_ptr(seen_starts)
        .arg_ptr(seen_lens)
        .arg_u32(batch as u32)
        .arg_u32(rows as u32)
        .arg_u32(window as u32)
        .launch(stream)
}

/// Batched FP8 L2-resident Markov head round across `batch` sequences.
#[allow(clippy::too_many_arguments)]
pub fn markov_round_fp8_batch(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    markov: &Markov,
    held: Held,
    part: usize,
    head_q: DevicePtr,
    head_sf: DevicePtr,
    logits: DevicePtr,
    before: DevicePtr,
    mine: DevicePtr,
    chosen: DevicePtr,
    tokens_ptr: DevicePtr,
    batch: usize,
    rows: usize,
    row: usize,
    stream: u64,
) -> Result<()> {
    let range = markov.part_range(held, part);
    let (first, share, rank) = (range.start, range.len(), markov.rank);
    KernelLaunch::new(gpu, kernels.markov_fp8_batch)
        .grid([markov.candidates_for(share) as u32, batch as u32, 1])
        .block([MARKOV_THREADS as u32, 1, 1])
        .arg_ptr(logits)
        .arg_ptr(head_q)
        .arg_ptr(head_sf)
        .arg_ptr(markov.embed)
        .arg_ptr(before)
        .arg_ptr(mine)
        .arg_ptr(chosen)
        .arg_ptr(tokens_ptr)
        .arg_u32(share as u32)
        .arg_u32(rank as u32)
        .arg_u32(first as u32)
        .arg_u32(held.total as u32)
        .arg_u32(batch as u32)
        .arg_u32(rows as u32)
        .arg_u32(row as u32)
        .arg_u32(markov.vocab as u32)
        .launch(stream)
}

/// Reduce `count` per-block Markov candidates per sequence to `[batch]` 8-byte winners.
pub fn markov_reduce_batch(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    candidates: DevicePtr,
    winner: DevicePtr,
    batch: usize,
    count: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.markov_reduce_batch)
        .grid([1, batch as u32, 1])
        .block([MARKOV_THREADS as u32, 1, 1])
        .arg_ptr(candidates)
        .arg_ptr(winner)
        .arg_u32(count as u32)
        .launch(stream)
}

/// Close the batched Markov chain: write `drafts[b * rows + out_row]` for each `b`.
#[allow(clippy::too_many_arguments)]
pub fn markov_close_batch(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    before: DevicePtr,
    drafts: DevicePtr,
    parts_count: usize,
    batch: usize,
    rows: usize,
    out_row: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.markov_close_batch)
        .grid([1, batch as u32, 1])
        .block([MARKOV_THREADS as u32, 1, 1])
        .arg_ptr(before)
        .arg_ptr(drafts)
        .arg_u32(parts_count as u32)
        .arg_u32(batch as u32)
        .arg_u32(rows as u32)
        .arg_u32(out_row as u32)
        .launch(stream)
}

/// Batched FP8 L2-resident top-2 Markov head round across `batch` sequences,
/// emitting 16-byte `(v1, tok1, v2, 0)` block winners and writing `chosen` + `margins`.
#[allow(clippy::too_many_arguments)]
pub fn markov_round_fp8_batch_top2(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    markov: &Markov,
    held: Held,
    part: usize,
    head_q: DevicePtr,
    head_sf: DevicePtr,
    logits: DevicePtr,
    before: DevicePtr,
    mine: DevicePtr,
    chosen: DevicePtr,
    margins: DevicePtr,
    tokens_ptr: DevicePtr,
    batch: usize,
    rows: usize,
    row: usize,
    stream: u64,
) -> Result<()> {
    let range = markov.part_range(held, part);
    let (first, share, rank) = (range.start, range.len(), markov.rank);
    KernelLaunch::new(gpu, kernels.markov_fp8_batch_top2)
        .grid([
            markov.candidates_for(share) as u32,
            div_ceil(batch as u32, 8),
            1,
        ])
        .block([MARKOV_THREADS as u32, 1, 1])
        .arg_ptr(logits)
        .arg_ptr(head_q)
        .arg_ptr(head_sf)
        .arg_ptr(markov.embed)
        .arg_ptr(before)
        .arg_ptr(mine)
        .arg_ptr(chosen)
        .arg_ptr(margins)
        .arg_ptr(tokens_ptr)
        .arg_u32(share as u32)
        .arg_u32(rank as u32)
        .arg_u32(first as u32)
        .arg_u32(held.total as u32)
        .arg_u32(batch as u32)
        .arg_u32(rows as u32)
        .arg_u32(row as u32)
        .arg_u32(markov.vocab as u32)
        .launch(stream)
}

/// Reduce `count` 16-byte per-block top-2 Markov candidates per seq to `[batch]` 16-byte winners,
/// optionally rescoring top-`rescore_k` candidates in exact BF16 against `bf16_head` + `markov_head`.
#[allow(clippy::too_many_arguments)]
pub fn markov_reduce_batch_top2(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    candidates: DevicePtr,
    winner: DevicePtr,
    batch: usize,
    count: usize,
    normed: DevicePtr,
    bf16_head: DevicePtr,
    markov_head: DevicePtr,
    markov_embed: DevicePtr,
    drafts: DevicePtr,
    tokens_ptr: DevicePtr,
    rows: usize,
    row: usize,
    range: std::ops::Range<usize>,
    hidden: usize,
    rank: usize,
    vocab: usize,
    rescore_k: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.markov_reduce_batch_top2)
        .grid([1, batch as u32, 1])
        .block([MARKOV_THREADS as u32, 1, 1])
        .arg_ptr(candidates)
        .arg_ptr(winner)
        .arg_u32(count as u32)
        .arg_ptr(normed)
        .arg_ptr(bf16_head)
        .arg_ptr(markov_head)
        .arg_ptr(markov_embed)
        .arg_ptr(drafts)
        .arg_ptr(tokens_ptr)
        .arg_u32(rows as u32)
        .arg_u32(row as u32)
        .arg_u32(range.start as u32)
        .arg_u32(range.len() as u32)
        .arg_u32(hidden as u32)
        .arg_u32(rank as u32)
        .arg_u32(vocab as u32)
        .arg_u32(rescore_k as u32)
        .launch(stream)
}

/// Close the batched top-2 Markov chain: write `drafts` and `margins` for `out_row`.
#[allow(clippy::too_many_arguments)]
pub fn markov_close_batch_top2(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    before: DevicePtr,
    drafts: DevicePtr,
    margins: DevicePtr,
    parts_count: usize,
    batch: usize,
    rows: usize,
    out_row: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.markov_close_batch_top2)
        .grid([1, batch as u32, 1])
        .block([MARKOV_THREADS as u32, 1, 1])
        .arg_ptr(before)
        .arg_ptr(drafts)
        .arg_ptr(margins)
        .arg_u32(parts_count as u32)
        .arg_u32(batch as u32)
        .arg_u32(rows as u32)
        .arg_u32(out_row as u32)
        .launch(stream)
}

/// Batched DSpark confidence head (`[batch * rows]` f32, computing `0..active_rows`).
#[allow(clippy::too_many_arguments)]
pub fn draft_confidence_batch(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    x: DevicePtr,
    embed: DevicePtr,
    conf_w: DevicePtr,
    drafts: DevicePtr,
    out_conf: DevicePtr,
    tokens_ptr: DevicePtr,
    batch: usize,
    rows: usize,
    active_rows: usize,
    hidden: usize,
    rank: usize,
    vocab: usize,
    stream: u64,
) -> Result<()> {
    draft_confidence_batch_margin(
        gpu,
        kernels,
        x,
        embed,
        conf_w,
        drafts,
        out_conf,
        tokens_ptr,
        batch,
        rows,
        active_rows,
        hidden,
        rank,
        vocab,
        DevicePtr::NULL,
        0.0,
        stream,
    )
}

/// Like [`draft_confidence_batch`], optionally fusing `margin_gain * ln(1 + margins[rg])`.
#[allow(clippy::too_many_arguments)]
pub fn draft_confidence_batch_margin(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    x: DevicePtr,
    embed: DevicePtr,
    conf_w: DevicePtr,
    drafts: DevicePtr,
    out_conf: DevicePtr,
    tokens_ptr: DevicePtr,
    batch: usize,
    rows: usize,
    active_rows: usize,
    hidden: usize,
    rank: usize,
    vocab: usize,
    margins: DevicePtr,
    margin_gain: f32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.confidence_batch)
        .grid([active_rows as u32, batch as u32, 1])
        .block([256, 1, 1])
        .arg_ptr(x)
        .arg_ptr(embed)
        .arg_ptr(conf_w)
        .arg_ptr(drafts)
        .arg_ptr(out_conf)
        .arg_ptr(tokens_ptr)
        .arg_u32(rows as u32)
        .arg_u32(hidden as u32)
        .arg_u32(rank as u32)
        .arg_u32(vocab as u32)
        .arg_ptr(margins)
        .arg_f32(margin_gain)
        .launch(stream)
}

/// Top-K base-logit candidates extracted per rank per row for 1-gather local Markov.
pub const MARKOV_LOCAL_K: usize = 32;

/// Bytes of `dsv41_markov_tree_local` output (`4 + 64 * 4` u32 words = 1040 B, rounded up).
pub const TREE_LOCAL_OUT_BYTES: usize = 1536;

/// Whether 1-gather GPU-local Markov (`dsv41_markov_topk_local` + `markov_chain_local` /
/// `markov_tree_local`) is enabled (default OFF — top-32 base-logit prefiltering
/// hurts DSpark acceptance when Markov bigram shifts are large; opt in with `=1`).
pub(super) fn markov_local_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_DSV41_MARKOV_LOCAL").as_deref() == Ok("1"))
}

/// Extract top-32 `(val_bits, global_tok)` per row from a rank's `logits [total_rows, part_n]`.
#[allow(clippy::too_many_arguments)]
pub fn markov_topk_local(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    markov: &Markov,
    held: Held,
    part: usize,
    logits: DevicePtr,
    out_cands: DevicePtr,
    total_rows: usize,
    stream: u64,
) -> Result<()> {
    let range = markov.part_range(held, part);
    KernelLaunch::new(gpu, kernels.markov_topk_local)
        .grid([total_rows as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(logits)
        .arg_ptr(out_cands)
        .arg_u32(range.len() as u32)
        .arg_u32(range.start as u32)
        .arg_u32(total_rows as u32)
        .launch(stream)
}

/// Run the full `rows`-step Markov chain locally inside 1 CTA/seq from gathered
/// `[parts_count, B * rows, 32]` base-logit candidates (`96` TP=3 / `128` TP=4 cands/row).
#[allow(clippy::too_many_arguments)]
pub fn markov_chain_local(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    markov: &Markov,
    cands: DevicePtr,
    tokens_ptr: DevicePtr,
    drafts: DevicePtr,
    parts_count: usize,
    batch: usize,
    rows: usize,
    first_token: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.markov_chain_local)
        .grid([batch as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(cands)
        .arg_ptr(markov.head)
        .arg_ptr(markov.embed)
        .arg_ptr(tokens_ptr)
        .arg_ptr(drafts)
        .arg_u32(parts_count as u32)
        .arg_u32(batch as u32)
        .arg_u32(rows as u32)
        .arg_u32(markov.rank as u32)
        .arg_u32(markov.vocab as u32)
        .arg_u32(first_token)
        .launch(stream)
}

/// Run the full single-sequence Speculative Tree + Linear Escape inside 1 CTA
/// from ONE gathered `[parts_count, rows, 32]` candidate table (zero extra RDMA
/// gathers and zero intermediate host syncs).
#[allow(clippy::too_many_arguments)]
pub fn markov_tree_local(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    markov: &Markov,
    cands: DevicePtr,
    root_tok_ptr: DevicePtr,
    drafts: DevicePtr,
    tree_out: DevicePtr,
    parts_count: usize,
    rows: usize,
    escape_p0: f32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.markov_tree_local)
        .grid([1, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(cands)
        .arg_ptr(markov.head)
        .arg_ptr(markov.embed)
        .arg_ptr(root_tok_ptr)
        .arg_ptr(drafts)
        .arg_ptr(tree_out)
        .arg_u32(parts_count as u32)
        .arg_u32(rows as u32)
        .arg_u32(markov.rank as u32)
        .arg_u32(markov.vocab as u32)
        .arg_f32(escape_p0)
        .launch(stream)
}
