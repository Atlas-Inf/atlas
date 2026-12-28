// SPDX-License-Identifier: AGPL-3.0-only

//! Routed experts stored as per-row FP8 (`[N,1]` scales), loaded as NVFP4.
//!
//! The same FP8 -> BF16 -> NVFP4 conversion as `quantized_from_fp8`, with a
//! bounded footprint: one BF16 scratch serves every expert of a layer, and
//! each source is released once converted. The ROCm runtime returns freed
//! memory late, so a scratch per projection (1.5 GB a layer) piled up until
//! a 64 GB Strix Halo ran out during the load.

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};
use spark_runtime::weights::{WeightDtype, WeightStore};

use super::{DenseWeight, ExpertWeight, QuantizeCtx, QuantizedWeight, quantize_to_nvfp4};
use crate::weight_loader::qwen35_dense::proj_is_fp8_per_row;

/// Whether `{mlp}.experts.*` are per-row FP8, read off the first local expert.
pub(super) fn is_per_row(store: &WeightStore, mlp: &str, config: &ModelConfig) -> bool {
    let first = config.local_expert_range().0;
    proj_is_fp8_per_row(store, &format!("{mlp}.experts.{first}.gate_proj"))
}

/// Every expert of one layer; the ones other ranks own are null.
pub(super) fn load(
    store: &WeightStore,
    mlp: &str,
    num_experts: usize,
    gpu: &dyn GpuBackend,
    config: &ModelConfig,
    qctx: QuantizeCtx,
) -> Result<Vec<ExpertWeight>> {
    let (inter, h) = (config.moe_intermediate_size, config.hidden_size);
    let scratch = gpu.alloc(inter * h * 2)?;
    let convert = |e: usize, proj: &str, n: usize, k: usize| {
        let prefix = format!("{mlp}.experts.{e}.{proj}");
        to_nvfp4(store, &prefix, [n, k], scratch, gpu, qctx).with_context(|| prefix)
    };
    let experts = (0..num_experts)
        .map(|e| {
            if !config.is_local_expert(e) {
                return Ok(ExpertWeight::null());
            }
            Ok(ExpertWeight {
                gate_proj: convert(e, "gate_proj", inter, h)?,
                up_proj: convert(e, "up_proj", inter, h)?,
                down_proj: convert(e, "down_proj", h, inter)?,
            })
        })
        .collect::<Result<Vec<_>>>();
    gpu.free(scratch)?;
    experts
}

fn to_nvfp4(
    store: &WeightStore,
    prefix: &str,
    [n, k]: [usize; 2],
    scratch: DevicePtr,
    gpu: &dyn GpuBackend,
    qctx: QuantizeCtx,
) -> Result<QuantizedWeight> {
    let (weight, scale) = (format!("{prefix}.weight"), format!("{prefix}.weight_scale"));
    ensure!(proj_is_fp8_per_row(store, prefix), "not per-row FP8");
    let (w, s) = (store.get(&weight)?, store.get(&scale)?);
    ensure!(
        w.shape == [n, k],
        "shape {:?}, expected [{n}, {k}]",
        w.shape
    );
    ensure!(
        matches!(s.dtype, WeightDtype::BF16 | WeightDtype::FP32),
        "scale dtype {:?}",
        s.dtype
    );
    let kernel = gpu.kernel(
        "dequant_fp8_blockscaled_bf16",
        "dequant_fp8_blockscaled_bf16",
    )?;
    KernelLaunch::new(gpu, kernel)
        .grid([div_ceil(k as u32, 64), div_ceil(n as u32, 4), 1])
        .block([64, 4, 1])
        .arg_ptr(w.ptr)
        .arg_ptr(s.ptr)
        .arg_ptr(scratch)
        .arg_u32(n as u32)
        .arg_u32(k as u32)
        // One scale per row: blocks of 1 x k, one block column.
        .arg_u32(1)
        .arg_u32(k as u32)
        .arg_u32(1)
        .arg_u32((s.dtype == WeightDtype::FP32) as u32)
        .launch(qctx.stream)?;
    // Returns with the stream drained: scratch and source are free again.
    let bf16 = DenseWeight { weight: scratch };
    let quantized = quantize_to_nvfp4(
        &bf16,
        n,
        k,
        gpu,
        qctx.absmax_k,
        qctx.quantize_k,
        qctx.stream,
    )?;
    store.reclaim(gpu, &weight)?;
    store.reclaim(gpu, &scale)?;
    Ok(quantized)
}

#[cfg(test)]
#[path = "per_row_experts_tests.rs"]
mod tests;
