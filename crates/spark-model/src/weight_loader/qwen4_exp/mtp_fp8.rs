// SPDX-License-Identifier: AGPL-3.0-only

//! Native block-128 FP8 routed-expert installation for the Qwen4 MTP drafter.

use anyhow::{Context, Result};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::WeightStore;

use crate::layers::MoeLayer;
use crate::weight_map::{
    Fp8ExpertWeight, Fp8Weight, WeightQuantFormat, load_moe_qwen35_fp8_experts,
};

/// Whether the legacy FP8→NVFP4 drafter requant was explicitly requested.
pub(super) fn force_nvfp4() -> bool {
    std::env::var("ATLAS_FORCE_NVFP4_MOE").as_deref() == Ok("1")
}

/// Load the MTP block's per-expert FP8 weights without requantization.
pub(super) fn load_native(
    store: &WeightStore,
    num_experts: usize,
    gpu: &dyn GpuBackend,
    config: &ModelConfig,
) -> Result<Vec<Fp8ExpertWeight>> {
    load_moe_qwen35_fp8_experts(store, super::MTP_LAYER_PREFIX, num_experts, gpu, config)
        .context("qwen4_exp MTP: native FP8 routed experts")
}

/// Install the FP8 pointer tables over the null fused-NVFP4 expert slots. The
/// shared expert remains BF16-native separately, so its FP8 table is null.
pub(super) fn install(
    moe: &mut MoeLayer,
    experts: &[Fp8ExpertWeight],
    gpu: &dyn GpuBackend,
) -> Result<()> {
    let null_fw = Fp8Weight {
        weight: DevicePtr::NULL,
        row_scale: DevicePtr::NULL,
        n: 0,
        k: 0,
        scale_format: WeightQuantFormat::Fp8BlockScaled,
    };
    let null_shared = Fp8ExpertWeight {
        gate_proj: null_fw,
        up_proj: null_fw,
        down_proj: null_fw,
    };
    moe.set_fp8_experts(experts, null_shared, gpu)
        .context("qwen4_exp MTP: native FP8 expert pointer tables")?;
    tracing::info!("qwen4_exp MTP: routed experts preserved at checkpoint block-128 FP8");
    Ok(())
}
