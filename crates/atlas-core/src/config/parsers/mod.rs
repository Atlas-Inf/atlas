// SPDX-License-Identifier: AGPL-3.0-only

//! Per-model-family JSON parsers, split out of `config.rs` for file-size
//! budget.

mod bailing_moe_v3_vl;
mod deepseek_v4;
mod deepseek_v41;
mod exl3;
mod gemma4;
mod glm5_next;
pub(crate) mod hy4;
mod inkling2;
mod inkling2_vision;
pub use inkling2_vision::{INKLING2_IMAGE_TOKEN, INKLING2_IMAGE_TOKEN_ID};
mod laguna;
mod longcat;
mod lora;
mod minicpmv;
pub use minicpmv::MINICPMV_MAX_SLICE_NUMS;
mod minimax;
mod mistral;
mod muse_glimmer;
mod nemochonk;
mod quantization;
mod qwen4_exp;
mod ricursive;
mod step3p7;
mod vision;

pub(crate) use bailing_moe_v3_vl::parse_bailing_moe_v3_vl;
pub(crate) use deepseek_v4::parse_deepseek_v4;
pub(crate) use deepseek_v41::parse_deepseek_v41;
pub use exl3::Exl3QuantConfig;
pub(crate) use gemma4::parse_gemma4_params;
pub(crate) use glm5_next::parse_glm5_next;
pub use inkling2::Inkling2Config;
pub(crate) use inkling2::parse_inkling2_loop;
pub(crate) use laguna::parse_laguna;
pub(crate) use longcat::parse_longcat_ngram;
pub use lora::{PEFT_SUPPORTED_TARGET_MODULES, PeftAdapterConfig, parse_peft_adapter_config};
pub(crate) use minicpmv::apply_minicpmv;
pub(crate) use minimax::parse_minimax_m2;
pub use mistral::parse_mistral_params;
pub(crate) use muse_glimmer::parse_muse_glimmer;
pub use quantization::parse_quantization_config;
pub(crate) use qwen4_exp::parse_qwen4_exp;
pub use ricursive::RICURSIVE_FFN_CLAMP;
pub(crate) use ricursive::parse_ricursive;
pub(crate) use step3p7::parse_step3p7;
pub(crate) use vision::{parse_glm5_vision_config, parse_vision_config};

#[cfg(test)]
mod nemochonk_tests;
