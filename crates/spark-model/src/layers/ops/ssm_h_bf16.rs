// SPDX-License-Identifier: AGPL-3.0-only

//! BF16 h-state launchers (qwen4_exp `h_is_bf16`). Extracted from
//! `ssm_gdn_a.rs` — same grid-stride launcher shape as the FP16 twins.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

/// One-shot FP32 -> BF16 narrowing of one layer's SSM h-state
/// (qwen4_exp `h_is_bf16`). `n` is the FP32 ELEMENT count of the source.
///
/// Kernel: `ssm_h_state_f32_to_bf16(src, dst, n)`. Grid-stride; `src` and
/// `dst` must not alias.
pub fn ssm_h_state_f32_to_bf16(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    src: DevicePtr,
    dst: DevicePtr,
    n: u64,
    stream: u64,
) -> Result<()> {
    const BLOCK: u32 = 256;
    let blocks = div_ceil(n as u32, BLOCK).clamp(1, 4096);
    KernelLaunch::new(gpu, kernel)
        .grid([blocks, 1, 1])
        .block([BLOCK, 1, 1])
        .arg_ptr(src)
        .arg_ptr(dst)
        .arg_u64(n)
        .launch(stream)
}

/// One-shot BF16 -> FP32 widening of one layer's SSM h-state
/// (qwen4_exp `h_is_bf16`). `n` is the FP32 ELEMENT count of the destination.
///
/// Kernel: `ssm_h_state_bf16_to_f32(src, dst, n)`. Grid-stride; `src` and
/// `dst` must not alias.
pub fn ssm_h_state_bf16_to_f32(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    src: DevicePtr,
    dst: DevicePtr,
    n: u64,
    stream: u64,
) -> Result<()> {
    const BLOCK: u32 = 256;
    let blocks = div_ceil(n as u32, BLOCK).clamp(1, 4096);
    KernelLaunch::new(gpu, kernel)
        .grid([blocks, 1, 1])
        .block([BLOCK, 1, 1])
        .arg_ptr(src)
        .arg_ptr(dst)
        .arg_u64(n)
        .launch(stream)
}
