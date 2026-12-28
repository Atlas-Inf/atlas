// SPDX-License-Identifier: AGPL-3.0-only

//! The indexer's scoring kernel (`dsv41_index.cu`): what each compressed
//! position scores for one query.

use anyhow::{Result, ensure};
use atlas_core::numeric::f32_to_bf16;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

/// Values in one index key, and in one index head's query.
pub const INDEX_DIM: usize = 128;

const THREADS: u32 = 256;
const MAX_Q: usize = 4096;
const MAX_HEADS: usize = 64;

#[derive(Clone, Copy)]
pub struct IndexKernels {
    pub score: KernelHandle,
    /// The same for a batch on tensor cores, the choice among the scores,
    /// and a batch's index rows (`dsv41_choose.cu`).
    pub score_tc: KernelHandle,
    pub score_tc_dev: KernelHandle,
    pub score_tc_tree: KernelHandle,
    pub score_tc_tree_dev: KernelHandle,
    pub score_tree_mask: KernelHandle,
    pub score_tree_mask_dev: KernelHandle,
    pub choose: KernelHandle,
    pub choose_dev: KernelHandle,
    pub choose_tree: KernelHandle,
    pub choose_tree_dev: KernelHandle,
    pub candidates: KernelHandle,
    pub attn_index: KernelHandle,
    pub attn_index_dev: KernelHandle,
    pub attn_index_multi: KernelHandle,
    pub attn_index_tree: KernelHandle,
    pub prefill: Option<super::index_prefill::PrefillIndexKernels>,
}

impl IndexKernels {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        Ok(Self {
            score: gpu.kernel("dsv41_index", "dsv41_index_score")?,
            score_tc: gpu.kernel("dsv41_choose", "dsv41_index_score_tc")?,
            score_tc_dev: gpu.kernel("dsv41_choose", "dsv41_index_score_tc_dev")?,
            score_tc_tree: gpu.kernel("dsv41_choose", "dsv41_index_score_tc_tree")?,
            score_tc_tree_dev: gpu.kernel("dsv41_choose", "dsv41_index_score_tc_tree_dev")?,
            score_tree_mask: gpu.kernel("dsv41_choose", "dsv41_index_score_tree_mask")?,
            score_tree_mask_dev: gpu.kernel("dsv41_choose", "dsv41_index_score_tree_mask_dev")?,
            choose: gpu.kernel("dsv41_choose", "dsv41_index_choose")?,
            choose_dev: gpu.kernel("dsv41_choose", "dsv41_index_choose_dev")?,
            choose_tree: gpu.kernel("dsv41_choose", "dsv41_index_choose_tree")?,
            choose_tree_dev: gpu.kernel("dsv41_choose", "dsv41_index_choose_tree_dev")?,
            candidates: gpu.kernel("dsv41_choose", "dsv41_index_candidates")?,
            attn_index: gpu.kernel("dsv41_choose", "dsv41_attn_index")?,
            attn_index_dev: gpu.kernel("dsv41_choose", "dsv41_attn_index_dev")?,
            attn_index_multi: gpu.kernel("dsv41_choose", "dsv41_attn_index_multi")?,
            attn_index_tree: gpu.kernel("dsv41_choose", "dsv41_attn_index_tree")?,
            prefill: super::index_prefill::PrefillIndexKernels::try_load(gpu)?,
        })
    }
}

/// What the reference multiplies the head weights by: `128^-0.5 *
/// heads^-0.5`, as the BF16 scalar it becomes there.
pub fn head_weight_scale(heads: usize) -> f32 {
    let scale = ((INDEX_DIM * heads) as f64).powf(-0.5) as f32;
    f32::from_bits(u32::from(f32_to_bf16(scale)) << 16)
}

/// `partial` (`[groups]` FP32) = each index key's score for one query, summed
/// over `heads` heads and not yet rounded: with the heads split over ranks,
/// the ranks' parts are added first. `q` is `[heads, 128]` BF16, rotated and
/// FP4-rounded; `keys` `[groups, 128]` BF16; `weights` `[heads]` BF16, each
/// multiplied by `weight_scale` and rounded to BF16.
#[allow(clippy::too_many_arguments)]
pub fn score(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q: DevicePtr,
    keys_data: DevicePtr,
    keys_scales: DevicePtr,
    weights: DevicePtr,
    partial: DevicePtr,
    heads: usize,
    groups: usize,
    weight_scale: f32,
    stream: u64,
) -> Result<()> {
    if groups == 0 {
        return Ok(());
    }
    // One query that sees `groups` keys.
    let rows = Queries {
        count: 1,
        position: groups - 1,
        ratio: 1,
        stride: groups,
    };
    score_rows(
        gpu,
        kernel,
        q,
        keys_data,
        keys_scales,
        weights,
        partial,
        heads,
        rows,
        weight_scale,
        stream,
    )
}

/// The queries of one launch of [`score_rows`]: `count` tokens from
/// `position` on a layer of compression `ratio`, each seeing the keys of the
/// groups complete at its position; `stride` values of `partial` a query.
#[derive(Clone, Copy)]
pub struct Queries {
    pub count: usize,
    pub position: usize,
    pub ratio: usize,
    pub stride: usize,
}

/// [`score`] for a row of queries: `q` `[count, heads, 128]`, `weights`
/// `[count, heads]`, `partial` `[count, stride]`.
#[allow(clippy::too_many_arguments)]
pub fn score_rows(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q: DevicePtr,
    keys_data: DevicePtr,
    keys_scales: DevicePtr,
    weights: DevicePtr,
    partial: DevicePtr,
    heads: usize,
    rows: Queries,
    weight_scale: f32,
    stream: u64,
) -> Result<()> {
    ensure!(
        heads <= MAX_HEADS && heads * INDEX_DIM <= MAX_Q,
        "dsv41_index_score: {heads} heads"
    );
    if rows.count == 0 || rows.stride == 0 {
        return Ok(());
    }
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(rows.stride as u32, THREADS), rows.count as u32, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(q)
        .arg_ptr(keys_data)
        .arg_ptr(keys_scales)
        .arg_ptr(weights)
        .arg_ptr(partial)
        .arg_u32(heads as u32)
        .arg_u32(INDEX_DIM as u32)
        .arg_u32(rows.stride as u32)
        .arg_f32(weight_scale)
        .arg_u32(rows.position as u32)
        .arg_u32(rows.ratio as u32)
        .launch(stream)
}

/// [`score_rows`] on tensor cores: the same scores, each dot product an
/// FP32 sum. `heads` is even and at most 32.
#[allow(clippy::too_many_arguments)]
pub fn score_rows_tc(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q: DevicePtr,
    keys_data: DevicePtr,
    keys_scales: DevicePtr,
    weights: DevicePtr,
    partial: DevicePtr,
    heads: usize,
    rows: Queries,
    weight_scale: f32,
    stream: u64,
) -> Result<()> {
    ensure!(
        heads.is_multiple_of(2) && heads <= 32,
        "dsv41_index_score_tc: {heads} heads"
    );
    if rows.count == 0 || rows.stride == 0 {
        return Ok(());
    }
    KernelLaunch::new(gpu, kernel)
        .grid([
            div_ceil(rows.stride as u32, 128),
            div_ceil(rows.count as u32, 4),
            1,
        ])
        .block([THREADS, 1, 1])
        .arg_ptr(q)
        .arg_ptr(keys_data)
        .arg_ptr(keys_scales)
        .arg_ptr(weights)
        .arg_ptr(partial)
        .arg_u32(heads as u32)
        .arg_u32(rows.stride as u32)
        .arg_f32(weight_scale)
        .arg_u32(rows.position as u32)
        .arg_u32(rows.ratio as u32)
        .arg_u32(rows.count as u32)
        .launch(stream)
}

/// The blocks of compressed positions the index layers after the candidate
/// source may choose from, a byte a block: `[queries, cols]` on the device,
/// `block` positions a block.
#[derive(Clone, Copy)]
pub struct Flags {
    pub flags: DevicePtr,
    pub cols: usize,
    pub block: usize,
}

impl Flags {
    /// The same from query `first` on.
    pub fn from(self, first: usize) -> Self {
        Self {
            flags: self.flags.offset(first * self.cols),
            ..self
        }
    }
}

/// Level one of the two-level choice: `flags` = the `keep` best blocks of
/// each query's scores (`partial`, as [`choose_rows`] takes it), the block
/// of the newest position always among them; every block for a query with
/// no more than `keep`, which `partial` is not read for.
pub fn candidate_rows(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    partial: DevicePtr,
    flags: Flags,
    keep: usize,
    rows: Queries,
    stream: u64,
) -> Result<()> {
    if rows.count == 0 {
        return Ok(());
    }
    ensure!(
        keep > 0 && flags.block > 0 && flags.cols > 0,
        "dsv41_index_candidates: {keep} blocks of {}",
        flags.block
    );
    KernelLaunch::new(gpu, kernel)
        .grid([1, rows.count as u32, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(partial)
        .arg_ptr(flags.flags)
        .arg_u32(rows.stride as u32)
        .arg_u32(flags.cols as u32)
        .arg_u32(keep as u32)
        .arg_u32(flags.block as u32)
        .arg_u32(rows.position as u32)
        .arg_u32(rows.ratio as u32)
        .launch(stream)
}

/// `chosen` (`[count, topk]` i32) = the `topk` best compressed positions of
/// each query by `partial` (`[count, stride]` FP32, rounded to BF16 to
/// compare), ascending, the earliest among equals; every position, then -1,
/// for a query that sees no more than `topk`, which `partial` is not read
/// for. With `among`, only positions of flagged blocks are chosen.
#[allow(clippy::too_many_arguments)]
pub fn choose_rows(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    partial: DevicePtr,
    chosen: DevicePtr,
    topk: usize,
    rows: Queries,
    among: Option<Flags>,
    stream: u64,
) -> Result<()> {
    if rows.count == 0 {
        return Ok(());
    }
    let among = among.unwrap_or(Flags {
        flags: DevicePtr::NULL,
        cols: 0,
        block: 1,
    });
    KernelLaunch::new(gpu, kernel)
        .grid([1, rows.count as u32, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(partial)
        .arg_ptr(chosen)
        .arg_u32(rows.stride as u32)
        .arg_u32(topk as u32)
        .arg_u32(rows.position as u32)
        .arg_u32(rows.ratio as u32)
        .arg_ptr(among.flags)
        .arg_u32(among.cols as u32)
        .arg_u32(among.block as u32)
        .launch(stream)
}

/// `idx` (`[rows, keys]` i32) = the keys each query of a batch from
/// `position` attends to: its window, as entries of the batch's unrolled
/// window keys (or, for a query alone, with `ring`, as slots of the
/// window's ring), then its row of `chosen` (`[rows, topk]`, or null).
#[allow(clippy::too_many_arguments)]
pub fn attn_index(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    chosen: DevicePtr,
    idx: DevicePtr,
    keys: usize,
    topk: usize,
    position: usize,
    rows: usize,
    ring: bool,
    swa_floor: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        !ring || rows == 1,
        "dsv41_attn_index: {rows} rows on a ring"
    );
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil((rows * keys) as u32, THREADS), 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(chosen)
        .arg_ptr(idx)
        .arg_u32(keys as u32)
        .arg_u32(topk as u32)
        .arg_u32(position as u32)
        .arg_u32(rows as u32)
        .arg_u32(u32::from(ring))
        .arg_u32(swa_floor as u32)
        .launch(stream)
}

/// Graph-capturable [`attn_index`]: reads `[position, swa_floor]` from device `meta`.
#[allow(clippy::too_many_arguments)]
pub fn attn_index_dev(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    chosen: DevicePtr,
    idx: DevicePtr,
    keys: usize,
    topk: usize,
    meta: DevicePtr,
    rows: usize,
    ring: bool,
    stream: u64,
) -> Result<()> {
    ensure!(
        !ring || rows == 1,
        "dsv41_attn_index_dev: {rows} rows on a ring"
    );
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil((rows * keys) as u32, THREADS), 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(chosen)
        .arg_ptr(idx)
        .arg_u32(keys as u32)
        .arg_u32(topk as u32)
        .arg_ptr(meta)
        .arg_u32(rows as u32)
        .arg_u32(u32::from(ring))
        .launch(stream)
}

/// Graph-capturable [`score_rows_tc`]: reads `position = meta[0]` on device.
#[allow(clippy::too_many_arguments)]
pub fn score_rows_tc_dev(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q: DevicePtr,
    keys_data: DevicePtr,
    keys_scales: DevicePtr,
    weights: DevicePtr,
    partial: DevicePtr,
    heads: usize,
    count: usize,
    stride: usize,
    ratio: usize,
    meta: DevicePtr,
    weight_scale: f32,
    stream: u64,
) -> Result<()> {
    ensure!(
        heads.is_multiple_of(2) && heads <= 32,
        "dsv41_index_score_tc_dev: {heads} heads"
    );
    if count == 0 || stride == 0 {
        return Ok(());
    }
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(stride as u32, 128), div_ceil(count as u32, 4), 1])
        .block([THREADS, 1, 1])
        .arg_ptr(q)
        .arg_ptr(keys_data)
        .arg_ptr(keys_scales)
        .arg_ptr(weights)
        .arg_ptr(partial)
        .arg_u32(heads as u32)
        .arg_u32(stride as u32)
        .arg_f32(weight_scale)
        .arg_ptr(meta)
        .arg_u32(ratio as u32)
        .arg_u32(count as u32)
        .launch(stream)
}

/// Graph-capturable [`choose_rows`]: reads `position = meta[0]` on device.
#[allow(clippy::too_many_arguments)]
pub fn choose_rows_dev(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    partial: DevicePtr,
    chosen: DevicePtr,
    topk: usize,
    count: usize,
    stride: usize,
    ratio: usize,
    meta: DevicePtr,
    among: Option<Flags>,
    stream: u64,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let among = among.unwrap_or(Flags {
        flags: DevicePtr::NULL,
        cols: 0,
        block: 1,
    });
    KernelLaunch::new(gpu, kernel)
        .grid([1, count as u32, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(partial)
        .arg_ptr(chosen)
        .arg_u32(stride as u32)
        .arg_u32(topk as u32)
        .arg_ptr(meta)
        .arg_u32(ratio as u32)
        .arg_ptr(among.flags)
        .arg_u32(among.cols as u32)
        .arg_u32(among.block as u32)
        .launch(stream)
}

/// Multi-sequence batched `dsv41_attn_index`: builds `idx[r_total, max_keys]` in ONE launch.
#[allow(clippy::too_many_arguments)]
pub fn attn_index_multi(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    chosen_ptrs: DevicePtr,
    start_pos: DevicePtr,
    swa_floor: DevicePtr,
    row_seq: DevicePtr,
    row_local: DevicePtr,
    row_keys: DevicePtr,
    row_is_ring: DevicePtr,
    idx: DevicePtr,
    r_total: usize,
    max_keys: usize,
    topk: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil((r_total * max_keys) as u32, THREADS), 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(chosen_ptrs)
        .arg_ptr(start_pos)
        .arg_ptr(swa_floor)
        .arg_ptr(row_seq)
        .arg_ptr(row_local)
        .arg_ptr(row_keys)
        .arg_ptr(row_is_ring)
        .arg_ptr(idx)
        .arg_u32(r_total as u32)
        .arg_u32(max_keys as u32)
        .arg_u32(topk as u32)
        .launch(stream)
}

#[cfg(test)]
#[path = "index_test_gpu.rs"]
mod test_gpu;
