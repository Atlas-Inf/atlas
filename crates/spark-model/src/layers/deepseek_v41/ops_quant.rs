// SPDX-License-Identifier: AGPL-3.0-only

//! RoPE rotation and FP8/FP4 quant-dequant helpers for DeepSeek-V4.1 attention.

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::{ATTN_GROUP, HEAD_DIM, Kernels, THREADS, Turn, profile};

/// Single-pass Split-K Flash-Decoding launch for decode/verify (`1 <= queries <= 16`).
#[allow(clippy::too_many_arguments)]
pub fn launch_attn_splitk(
    gpu: &dyn GpuBackend,
    kernels: &Kernels,
    q: DevicePtr,
    q_tail: Option<(DevicePtr, usize)>,
    keys_a: DevicePtr,
    keys_b: DevicePtr,
    idx: DevicePtr,
    sink: DevicePtr,
    out: DevicePtr,
    mx_out: Option<(DevicePtr, DevicePtr)>,
    records: DevicePtr,
    queries: usize,
    heads: usize,
    keys: usize,
    split: usize,
    groups: u32,
    steps: u32,
    turn: &Turn,
    stream: u64,
) -> Result<()> {
    let block = [(ATTN_GROUP * ATTN_GROUP) as u32, 1, 1];
    let (out_q, out_sf) = mx_out.unwrap_or((DevicePtr::NULL, DevicePtr::NULL));
    let began = profile::begin(gpu, stream)?;
    if heads == 24 && (q_tail.is_some() || super::h24_enabled()) {
        let q32 = queries as u32;
        let splits = steps.max(1).min((48 / q32).max(1)).min(10);
        let (qt_ptr, q_local) = q_tail.unwrap_or((DevicePtr::NULL, 24));
        KernelLaunch::new(gpu, kernels.attn_splitk_h24)
            .grid([splits, q32, 1])
            .block(block)
            .arg_ptr(q)
            .arg_ptr(qt_ptr)
            .arg_u32(q_local as u32)
            .arg_ptr(keys_a)
            .arg_ptr(keys_b)
            .arg_ptr(idx)
            .arg_ptr(records)
            .arg_u32(keys as u32)
            .arg_u32(split as u32)
            .arg_f32((HEAD_DIM as f32).powf(-0.5))
            .arg_ptr(turn.positions)
            .arg_ptr(turn.freqs)
            .arg_u32(turn.rope as u32)
            .launch(stream)?;
        KernelLaunch::new(gpu, kernels.attn_splitk_combine_h24)
            .grid([16, q32, 1])
            .block(block)
            .arg_ptr(records)
            .arg_ptr(sink)
            .arg_ptr(out)
            .arg_ptr(out_q)
            .arg_ptr(out_sf)
            .arg_u32(splits)
            .arg_ptr(turn.positions)
            .arg_ptr(turn.freqs)
            .arg_u32(turn.rope as u32)
            .launch(stream)?;
        return profile::end(gpu, stream, "attention", began);
    }
    let splits = steps.max(1).min((48 / groups).max(1)).min(10);
    KernelLaunch::new(gpu, kernels.attn_splitk)
        .grid([splits, groups, 1])
        .block(block)
        .arg_ptr(q)
        .arg_ptr(keys_a)
        .arg_ptr(keys_b)
        .arg_ptr(idx)
        .arg_ptr(records)
        .arg_u32(heads as u32)
        .arg_u32(keys as u32)
        .arg_u32(split as u32)
        .arg_f32((HEAD_DIM as f32).powf(-0.5))
        .arg_ptr(turn.positions)
        .arg_ptr(turn.freqs)
        .arg_u32(turn.rope as u32)
        .launch(stream)?;
    KernelLaunch::new(gpu, kernels.attn_splitk_combine)
        .grid([16, groups, 1])
        .block(block)
        .arg_ptr(records)
        .arg_ptr(sink)
        .arg_ptr(out)
        .arg_ptr(out_q)
        .arg_ptr(out_sf)
        .arg_u32(heads as u32)
        .arg_u32(splits)
        .arg_ptr(turn.positions)
        .arg_ptr(turn.freqs)
        .arg_u32(turn.rope as u32)
        .launch(stream)?;
    profile::end(gpu, stream, "attention", began)
}

/// Rotate the last `rope` values of every vector of `x` (`[rows, vectors,
/// dim]` BF16) to its row's position (`positions`, `[rows]` u32), in place.
/// `freqs` is `[rope / 2]` FP32, radians per position. `inverse` undoes it.
#[allow(clippy::too_many_arguments)]
pub fn rotate(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    positions: DevicePtr,
    freqs: DevicePtr,
    rows: usize,
    vectors: usize,
    dim: usize,
    rope: usize,
    inverse: bool,
    stream: u64,
) -> Result<()> {
    ensure!(
        rope <= dim && rope.is_multiple_of(2),
        "dsv41_rotate: rope {rope} of {dim}"
    );
    let pairs = (rows * vectors * rope / 2) as u32;
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(pairs, THREADS), 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(x)
        .arg_ptr(positions)
        .arg_ptr(freqs)
        .arg_u32(rows as u32)
        .arg_u32(vectors as u32)
        .arg_u32(dim as u32)
        .arg_u32(rope as u32)
        .arg_u32(u32::from(inverse))
        .launch(stream)
}

/// FP8 under a power-of-two scale per 32 values, as BF16: `values` BF16
/// values of `src` into `dst`, which may be `src`.
pub fn fp8_quant_dequant(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    src: DevicePtr,
    dst: DevicePtr,
    values: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        values.is_multiple_of(32),
        "dsv41_fp8_quant_dequant: {values} values"
    );
    let blocks = (values / 32) as u32;
    // A thread two values.
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(blocks * 16, THREADS), 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(src)
        .arg_ptr(dst)
        .arg_u32(blocks)
        .launch(stream)
}

/// The scale an FP4 group is quantized under.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fp4Scale {
    /// A power of two per 32 values: index keys.
    PowerOfTwoPer32,
    /// An E4M3 value per 16 values: compressed keys.
    E4m3Per16,
}

/// FP4 under `scale`, back as BF16, over `values` BF16 values of `x` in place.
pub fn fp4_quant_dequant(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    x: DevicePtr,
    values: usize,
    scale: Fp4Scale,
    stream: u64,
) -> Result<()> {
    let width = match scale {
        Fp4Scale::PowerOfTwoPer32 => 32,
        Fp4Scale::E4m3Per16 => 16,
    };
    ensure!(
        values.is_multiple_of(width),
        "dsv41_fp4_quant_dequant: {values} values"
    );
    let groups = (values / width) as u32;
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(groups, THREADS), 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(x)
        .arg_u32(groups)
        .arg_u32(u32::from(scale == Fp4Scale::E4m3Per16))
        .launch(stream)
}

/// Pack `[groups, 512]` BF16 compressed keys into `[groups, 288]` NVFP4
/// (`256B` nibbles + `32B` E4M3 scales per 16).
pub fn pack_kv_fp4(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    keys_bf16: DevicePtr,
    keys_fp4_out: DevicePtr,
    groups: usize,
    stream: u64,
) -> Result<()> {
    if groups == 0 {
        return Ok(());
    }
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(groups as u32, 8), 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(keys_bf16)
        .arg_ptr(keys_fp4_out)
        .arg_u32(groups as u32)
        .launch(stream)
}

/// Pack `[groups, 128]` BF16 index keys into SoA MXFP4 (`data [groups, 64]` +
/// `scales [groups, 4]`).
pub fn pack_ik_mxfp4(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    keys_bf16: DevicePtr,
    data_out: DevicePtr,
    scales_out: DevicePtr,
    groups: usize,
    stream: u64,
) -> Result<()> {
    if groups == 0 {
        return Ok(());
    }
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil((groups * 4) as u32, THREADS), 1, 1])
        .block([THREADS, 1, 1])
        .arg_ptr(keys_bf16)
        .arg_ptr(data_out)
        .arg_ptr(scales_out)
        .arg_u32(groups as u32)
        .launch(stream)
}
