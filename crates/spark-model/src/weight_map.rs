// SPDX-License-Identifier: AGPL-3.0-only

//! Weight name mapping from HuggingFace safetensors to typed layer structures.
//!
//! Maps the 72 unique weight patterns from Qwen3-Next-80B-A3B-Instruct-NVFP4
//! into structured per-layer weight references.
//!
//! Refactor wave 4a (2026-05-03): split into `weight_map/` sub-modules.

#[path = "weight_map/exl3/mod.rs"]
pub mod exl3;
#[path = "weight_map/expert.rs"]
mod expert;
#[path = "weight_map/fp8_block_load.rs"]
mod fp8_block_load;
#[path = "weight_map/fp8_dequant.rs"]
mod fp8_dequant;
#[path = "weight_map/fp8_lut.rs"]
mod fp8_lut;
#[path = "weight_map/loaders_fp8.rs"]
mod loaders_fp8;
#[path = "weight_map/loaders_moe.rs"]
mod loaders_moe;
#[path = "weight_map/loaders_mtp.rs"]
mod loaders_mtp;
#[path = "weight_map/model_a.rs"]
mod model_a;
#[path = "weight_map/model_b.rs"]
mod model_b;
#[path = "weight_map/modelopt_local.rs"]
pub mod modelopt_local;
pub mod modelopt_plan;
#[path = "weight_map/moe.rs"]
mod moe;
#[path = "weight_map/mxfp8.rs"]
mod mxfp8;
#[path = "weight_map/mxfp8_load.rs"]
mod mxfp8_load;
#[path = "weight_map/nemotron.rs"]
mod nemotron;
#[path = "weight_map/nvfp4_detect.rs"]
mod nvfp4_detect;
#[path = "weight_map/per_row_experts.rs"]
mod per_row_experts;
#[path = "weight_map/quant_helpers.rs"]
mod quant_helpers;
#[path = "weight_map/quantize_fns.rs"]
mod quantize_fns;
#[path = "weight_map/quantize_fp8_bs.rs"]
mod quantize_fp8_bs;
#[path = "weight_map/quantized.rs"]
mod quantized;
#[path = "weight_map/ssm_qwen35.rs"]
mod ssm_qwen35;
#[path = "weight_map/ssm_qwen35_more.rs"]
mod ssm_qwen35_more;

#[cfg(test)]
#[path = "weight_map/tests.rs"]
mod tests;

pub use expert::*;
#[cfg(test)]
#[allow(unused_imports)]
pub(crate) use fp8_block_load::fp8_block_gemm_host;
pub use fp8_block_load::{
    FP8_BLOCK, Fp8BlockWeight, RawFp8Block, fp8_block_bytes, fp8_block_twin, raw_fp8_block,
};
pub(crate) use fp8_dequant::*;
#[cfg(test)]
#[path = "weight_map/test_checkpoint.rs"]
pub(crate) mod test_checkpoint;

pub use loaders_fp8::*;
pub use loaders_mtp::*;
pub use model_a::*;
pub use moe::*;
#[cfg(test)]
pub(crate) use mxfp8::mxfp8_to_bf16_host;
pub use mxfp8::{Mxfp8Proj, Mxfp8Weight};
pub use mxfp8::{dequant_mxfp8_to_bf16, fp8_block_scales_to_rows};
pub use mxfp8_load::{
    RawMxfp8, mxfp8_cols_twin, mxfp8_geometry, mxfp8_row_range_twin, mxfp8_rows_twin, raw_mxfp8,
    release_raw_mxfp8,
};
pub use nemotron::*;
pub use nvfp4_detect::*;
pub use quantize_fns::*;
pub use quantize_fp8_bs::*;
pub use quantized::*;
pub use ssm_qwen35::*;

// Modules whose only exports are `pub(crate)` / `pub(super)` helpers.
#[allow(unused_imports)]
pub(crate) use {fp8_lut::*, loaders_moe::*, model_b::*, quant_helpers::*, ssm_qwen35_more::*};
