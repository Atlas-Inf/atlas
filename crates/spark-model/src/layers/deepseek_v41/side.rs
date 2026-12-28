// SPDX-License-Identifier: AGPL-3.0-only

//! The compressor and Engram in their plain forms (`dsv41_side.cu`): the two
//! paths the reference runs in FP32.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

const THREADS: u32 = 256;

#[derive(Clone, Copy)]
pub struct SideKernels {
    pub gemv_f32: KernelHandle,
    pub gemv_f32_tc: KernelHandle,
    pub compress_pool: KernelHandle,
    pub engram_rows: KernelHandle,
    pub engram_pack_fp8: KernelHandle,
    pub engram_unpack_fp8: KernelHandle,
    pub engram_unpack_fp8_strided: KernelHandle,
    pub engram_fetch_fp8: KernelHandle,
    pub engram_gate: KernelHandle,
    pub engram_partial_pack: KernelHandle,
    pub engram_gate_apply: KernelHandle,
}

impl SideKernels {
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        let kernel = |name: &str| gpu.kernel("dsv41_side", name);
        Ok(Self {
            gemv_f32: kernel("dsv41_gemv_f32")?,
            gemv_f32_tc: kernel("dsv41_gemv_f32_tc")?,
            compress_pool: kernel("dsv41_compress_pool")?,
            engram_rows: kernel("dsv41_engram_rows")?,
            engram_pack_fp8: kernel("dsv41_engram_pack_fp8")?,
            engram_unpack_fp8: kernel("dsv41_engram_unpack_fp8")?,
            engram_unpack_fp8_strided: kernel("dsv41_engram_unpack_fp8_strided")?,
            engram_fetch_fp8: kernel("dsv41_engram_fetch_fp8")?,
            engram_gate: kernel("dsv41_engram_gate")?,
            engram_partial_pack: kernel("dsv41_engram_partial_pack")?,
            engram_gate_apply: kernel("dsv41_engram_gate_apply")?,
        })
    }
}

/// `out` (`[rows, n]` FP32, not rounded) = `x` (`[rows, k]` BF16) through `w`
/// (`[n, k]` BF16): a compressor projection.
#[allow(clippy::too_many_arguments)]
pub fn gemv_f32_rows(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    w: DevicePtr,
    out: DevicePtr,
    rows: usize,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    let (gx, blk) = if n <= 64 && k >= 1024 && k.is_multiple_of(8) {
        (n as u32, 256u32)
    } else {
        (div_ceil(n as u32, 4), 128u32)
    };
    KernelLaunch::new(gpu, kernel)
        .grid([gx, div_ceil(rows as u32, 8), 1])
        .block([blk, 1, 1])
        .arg_ptr(x)
        .arg_ptr(w)
        .arg_ptr(out)
        .arg_u32(k as u32)
        .arg_u32(n as u32)
        .arg_u32(rows as u32)
        .launch(stream)
}

/// Dispatch `out = x @ w^T` (FP32) using zero-shuffle BF16 Tensor-Core GEMV
/// for wide compressor projections (`1..=16` rows, `n >= 128`, `k >= 1024`),
/// falling back to [`gemv_f32_rows`] otherwise.
#[allow(clippy::too_many_arguments)]
pub fn gemv_f32_dispatch(
    gpu: &dyn GpuBackend,
    kernels: &SideKernels,
    x: DevicePtr,
    w: DevicePtr,
    out: DevicePtr,
    rows: usize,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    if (1..=16).contains(&rows)
        && n >= 128
        && n.is_multiple_of(8)
        && k >= 1024
        && k.is_multiple_of(64)
    {
        return KernelLaunch::new(gpu, kernels.gemv_f32_tc)
            .grid([(n / 8) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(x)
            .arg_ptr(w)
            .arg_ptr(out)
            .arg_u32(k as u32)
            .arg_u32(n as u32)
            .arg_u32(rows as u32)
            .launch(stream);
    }
    gemv_f32_rows(gpu, kernels.gemv_f32, x, w, out, rows, n, k, stream)
}

/// [`gemv_f32_rows`] of one vector.
#[allow(clippy::too_many_arguments)]
pub fn gemv_f32(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    w: DevicePtr,
    out: DevicePtr,
    n: usize,
    k: usize,
    stream: u64,
) -> Result<()> {
    gemv_f32_rows(gpu, kernel, x, w, out, 1, n, k, stream)
}

/// Each of `groups` groups' pooled key (`[groups, dim]` BF16, before the
/// norm) from its `ratio` tokens' key and gate projections (`[groups, ratio,
/// dim]` FP32 each).
#[allow(clippy::too_many_arguments)]
pub fn compress_pool_groups(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    kv: DevicePtr,
    score: DevicePtr,
    pooled: DevicePtr,
    groups: usize,
    ratio: usize,
    dim: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(dim as u32, THREADS), groups as u32, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(kv)
        .arg_ptr(score)
        .arg_ptr(pooled)
        .arg_u32(ratio as u32)
        .arg_u32(dim as u32)
        .launch(stream)
}

/// [`compress_pool_groups`] of one group.
#[allow(clippy::too_many_arguments)]
pub fn compress_pool(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    kv: DevicePtr,
    score: DevicePtr,
    pooled: DevicePtr,
    ratio: usize,
    dim: usize,
    stream: u64,
) -> Result<()> {
    compress_pool_groups(gpu, kernel, kv, score, pooled, 1, ratio, dim, stream)
}

/// `out` (`[columns, 256]` BF16) = Engram table rows as the values a
/// lookup reads. Column `c` is row `row_slots[c]` of `rows` (256 FP8 E4M3
/// values a row, as stored) times row `scale_slots[c]` of `scales` (8 E8M0
/// scales a row, one per 32 values). The slots are `[columns]` u32.
#[allow(clippy::too_many_arguments)]
pub fn engram_rows(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    rows: DevicePtr,
    scales: DevicePtr,
    row_slots: DevicePtr,
    scale_slots: DevicePtr,
    out: DevicePtr,
    columns: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil((columns * 256) as u32, THREADS), 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(rows)
        .arg_ptr(scales)
        .arg_ptr(row_slots)
        .arg_ptr(scale_slots)
        .arg_ptr(out)
        .arg_u32(columns as u32)
        .launch(stream)
}

/// Pack `columns` Engram rows directly as raw 264-byte `(256 FP8 + 8 E8M0)` records.
#[allow(clippy::too_many_arguments)]
pub fn engram_pack_fp8(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    rows: DevicePtr,
    scales: DevicePtr,
    row_slots: DevicePtr,
    scale_slots: DevicePtr,
    out: DevicePtr,
    columns: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([columns as u32, 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(rows)
        .arg_ptr(scales)
        .arg_ptr(row_slots)
        .arg_ptr(scale_slots)
        .arg_ptr(out)
        .arg_u32(columns as u32)
        .launch(stream)
}

/// Unpack gathered raw-FP8 Engram records `[PARTS, tokens, per, 264]` into
/// contiguous `(act_q, act_sf)` for `wkv_l1`.
#[allow(clippy::too_many_arguments)]
pub fn engram_unpack_fp8(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    packed: DevicePtr,
    act_q: DevicePtr,
    act_sf: DevicePtr,
    tokens: usize,
    per: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([(tokens * 4 * per) as u32, 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(packed)
        .arg_ptr(act_q)
        .arg_ptr(act_sf)
        .arg_u32(tokens as u32)
        .arg_u32(per as u32)
        .launch(stream)
}

/// Unpack `count` rows starting at `row_offset` from `[n_parts, part_tokens, per, 264]`
/// raw-FP8 Engram records into contiguous `(act_q, act_sf)`.
#[allow(clippy::too_many_arguments)]
pub fn engram_unpack_fp8_strided(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    packed: DevicePtr,
    act_q: DevicePtr,
    act_sf: DevicePtr,
    count: usize,
    part_tokens: usize,
    row_offset: usize,
    n_parts: usize,
    per: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([(count * n_parts * per) as u32, 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(packed)
        .arg_ptr(act_q)
        .arg_ptr(act_sf)
        .arg_u32(count as u32)
        .arg_u32(part_tokens as u32)
        .arg_u32(row_offset as u32)
        .arg_u32(n_parts as u32)
        .arg_u32(per as u32)
        .launch(stream)
}

/// Fetch `columns` raw-FP8 Engram rows straight into contiguous `(act_q, act_sf)`
/// without packing or gathering (used for column-split 3-rank Engram).
#[allow(clippy::too_many_arguments)]
pub fn engram_fetch_fp8(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    rows: DevicePtr,
    scales: DevicePtr,
    row_slots: DevicePtr,
    scale_slots: DevicePtr,
    act_q: DevicePtr,
    act_sf: DevicePtr,
    columns: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([columns as u32, 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(rows)
        .arg_ptr(scales)
        .arg_ptr(row_slots)
        .arg_ptr(scale_slots)
        .arg_ptr(act_q)
        .arg_ptr(act_sf)
        .arg_u32(columns as u32)
        .launch(stream)
}

/// Add an Engram lookup into `stream` (`[tokens, copies, hidden]` BF16, in
/// place). `kv` (`[tokens, (copies + 1) * hidden]` BF16) is the lookup's
/// projection: a key per copy, then the value. `weight` (`[copies, hidden]`
/// FP32) is the layer's `q_weight * k_weight`.
#[allow(clippy::too_many_arguments)]
pub fn engram_gate(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    stream_buf: DevicePtr,
    kv: DevicePtr,
    weight: DevicePtr,
    token_ids: DevicePtr,
    image_token_id: u32,
    tokens: usize,
    hidden: usize,
    copies: usize,
    eps: f32,
    stream: u64,
) -> Result<()> {
    engram_gate_slice(
        gpu,
        kernel,
        stream_buf,
        kv,
        weight,
        token_ids,
        image_token_id,
        tokens,
        tokens,
        0,
        hidden,
        copies,
        eps,
        stream,
    )
}

/// Like [`engram_gate`], gating `tokens` rows of `stream_buf` against rows
/// `[kv_row_offset..kv_row_offset + tokens)` of a `kv_tokens`-row `kv` table.
#[allow(clippy::too_many_arguments)]
pub fn engram_gate_slice(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    stream_buf: DevicePtr,
    kv: DevicePtr,
    weight: DevicePtr,
    token_ids: DevicePtr,
    image_token_id: u32,
    tokens: usize,
    kv_tokens: usize,
    kv_row_offset: usize,
    hidden: usize,
    copies: usize,
    eps: f32,
    stream: u64,
) -> Result<()> {
    let (grid, blk) = if copies == 4
        && hidden.is_multiple_of(32)
        && (hidden / 8) <= 640
        && (hidden / 8).is_multiple_of(32)
    {
        ([tokens as u32, 1, 1], (hidden / 8) as u32)
    } else {
        ([tokens as u32, copies as u32, 1], THREADS)
    };
    KernelLaunch::new(gpu, kernel)
        .grid(grid)
        .block([blk, 1, 1])
        .arg_ptr(stream_buf)
        .arg_ptr(kv)
        .arg_ptr(weight)
        .arg_ptr(token_ids)
        .arg_u32(image_token_id)
        .arg_u32(hidden as u32)
        .arg_u32(copies as u32)
        .arg_f32(eps)
        .arg_u32(kv_tokens as u32)
        .arg_u32(kv_row_offset as u32)
        .launch(stream)
}

/// Distributed Engram Gate phase 1: compute local FP32 partial inner products
/// `(hh, kk, hk)` across `[d_start .. d_start + d_local)` and pack alongside
/// `V_local` (padded to `d_stride`) for a single 5× smaller gather.
#[allow(clippy::too_many_arguments)]
pub fn engram_partial_pack(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    stream_buf: DevicePtr,
    kv_local: DevicePtr,
    weight: DevicePtr,
    out_slot: DevicePtr,
    tokens: usize,
    hidden: usize,
    d_start: usize,
    d_local: usize,
    d_stride: usize,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([tokens as u32, 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(stream_buf)
        .arg_ptr(kv_local)
        .arg_ptr(weight)
        .arg_ptr(out_slot)
        .arg_u32(tokens as u32)
        .arg_u32(hidden as u32)
        .arg_u32(d_start as u32)
        .arg_u32(d_local as u32)
        .arg_u32(d_stride as u32)
        .launch(stream)
}

/// Distributed Engram Gate phase 2: reduce gathered per-rank `(hh, kk, hk)` in
/// deterministic rank order and apply `stream += gate * V` in place.
#[allow(clippy::too_many_arguments)]
pub fn engram_gate_apply(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    stream_buf: DevicePtr,
    gathered: DevicePtr,
    token_ids: DevicePtr,
    image_token_id: u32,
    tokens: usize,
    hidden: usize,
    d_stride: usize,
    n_parts: usize,
    eps: f32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([tokens as u32, 1, 1])
        .block([(hidden / 8) as u32, 1, 1])
        .arg_ptr(stream_buf)
        .arg_ptr(gathered)
        .arg_ptr(token_ids)
        .arg_u32(image_token_id)
        .arg_u32(tokens as u32)
        .arg_u32(hidden as u32)
        .arg_u32(d_stride as u32)
        .arg_u32(n_parts as u32)
        .arg_f32(eps)
        .launch(stream)
}

#[cfg(test)]
#[path = "side_test_gpu.rs"]
mod test_gpu;
