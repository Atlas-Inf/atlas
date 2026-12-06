// SPDX-License-Identifier: AGPL-3.0-only

//! `ATLAS_FAST_ARGMAX` launchers.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

/// Sliced BF16 argmax (`ATLAS_FAST_ARGMAX`): `sliced` reduces the row in 16
/// contiguous slices into `partials` (16 `(f32, u32)` pairs, 128 B), then
/// `merge` writes the lowest-index argmax to `out`. Two ~5 us launches
/// instead of `argmax_bf16`'s ~35 us single-CTA sweep; bit-identical result.
pub fn argmax_bf16_sliced(
    gpu: &dyn GpuBackend,
    sliced: KernelHandle,
    merge: KernelHandle,
    logits: DevicePtr,
    partials: DevicePtr,
    out: DevicePtr,
    vocab_size: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, sliced)
        .grid([16, 1, 1])
        .block([1024, 1, 1])
        .arg_ptr(logits)
        .arg_ptr(partials)
        .arg_u32(vocab_size)
        .launch(stream)?;
    KernelLaunch::new(gpu, merge)
        .grid([1, 1, 1])
        .block([32, 1, 1])
        .arg_ptr(partials)
        .arg_ptr(out)
        .launch(stream)
}
