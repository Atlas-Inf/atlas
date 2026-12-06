// SPDX-License-Identifier: AGPL-3.0-only

//! FP8 block-scale grid inspection for dense prefill.

use anyhow::Result;
use spark_runtime::gpu::GpuBackend;

use crate::weight_map::{Fp8Weight, WeightQuantFormat};

use super::FP8_BLOCK;

/// Whether an FP8 weight's FP32 block-scale grid `[N/128, K/128]` is constant
/// along K (true for per-tensor and per-channel checkpoints), so the kernel
/// can apply it per output feature in the epilogue. Load time: one D2H copy.
pub fn fp8_scale_k_uniform(gpu: &dyn GpuBackend, w: &Fp8Weight) -> Result<bool> {
    if w.scale_format != WeightQuantFormat::Fp8BlockScaled
        || w.row_scale.is_null()
        || !w.n.is_multiple_of(FP8_BLOCK)
        || !w.k.is_multiple_of(FP8_BLOCK)
    {
        return Ok(false);
    }
    let (nb, kb) = ((w.n / FP8_BLOCK) as usize, (w.k / FP8_BLOCK) as usize);
    let mut bytes = vec![0u8; nb * kb * 4];
    gpu.copy_d2h(w.row_scale, &mut bytes)?;
    let grid: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok(grid
        .chunks_exact(kb)
        .all(|row| row.iter().all(|&s| s == row[0])))
}
