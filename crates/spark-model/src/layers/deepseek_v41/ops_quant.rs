// SPDX-License-Identifier: AGPL-3.0-only

//! RoPE rotation and FP8/FP4 quant-dequant helpers for DeepSeek-V4.1 attention.

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::THREADS;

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
