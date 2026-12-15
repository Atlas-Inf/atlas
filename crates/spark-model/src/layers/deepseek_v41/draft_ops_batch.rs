// SPDX-License-Identifier: AGPL-3.0-only

//! Launchers for batched DSpark propose kernels (`B = 2..=3` sequences in one
//! weight sweep across the draft stages, FP4 L3 head, and FP8 Markov head).

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::draft_ops::{DraftKernels, MARKOV_THREADS, Markov};
use super::parts::PARTS;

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
    let (share, rank) = (markov.share(), markov.rank);
    KernelLaunch::new(gpu, kernels.markov_fp8_batch)
        .grid([markov.candidates() as u32, batch as u32, 1])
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
        .arg_u32((part * share) as u32)
        .arg_u32(PARTS as u32)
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

/// Close the batched Markov chain: write `drafts[b * rows + rows - 1]` for each `b`.
pub fn markov_close_batch(
    gpu: &dyn GpuBackend,
    kernels: &DraftKernels,
    before: DevicePtr,
    drafts: DevicePtr,
    batch: usize,
    rows: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.markov_close_batch)
        .grid([1, batch as u32, 1])
        .block([MARKOV_THREADS as u32, 1, 1])
        .arg_ptr(before)
        .arg_ptr(drafts)
        .arg_u32(PARTS as u32)
        .arg_u32(batch as u32)
        .arg_u32(rows as u32)
        .launch(stream)
}

/// Batched DSpark confidence head (`[batch * rows]` f32).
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
    hidden: usize,
    rank: usize,
    vocab: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernels.confidence_batch)
        .grid([rows as u32, batch as u32, 1])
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
        .launch(stream)
}
