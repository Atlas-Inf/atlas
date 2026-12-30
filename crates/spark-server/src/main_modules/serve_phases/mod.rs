// SPDX-License-Identifier: AGPL-3.0-only

//! Helper functions extracted from `serve.rs` to keep that file under the
//! 500-LoC cap. Split across themed sub-files because the combined helper
//! body is larger than 500 LoC itself.

mod build;
mod config;
mod fp4_local_precision;
mod kernel_gate;
mod kv_cache;
mod preflight;
pub(crate) mod qwen4_defaults;
mod runtime;
mod tokenizer_prep;
mod tokenizer_runtime;
mod topology;
mod weight_sidecar;
mod weights;
mod weights_policy;

pub(super) use build::{
    build_high_speed_swap_config, build_model, build_prefix_cache, checked_dflash_num_drafts,
    maybe_run_ep_worker, self_spec_supported, validate_head_high_speed_swap,
};
pub(super) use config::{
    apply_model_default_dflash_gamma, apply_model_default_dflash_window,
    apply_model_default_num_drafts, cap_vocab_size_to_tokenizer, configure_attn_projection,
    drop_unreachable_ssm_slots, load_model_config, merge_sidecar_quant_config, resolve_model_dir,
    tokenizer_vocab_size,
};
pub(super) use fp4_local_precision::warn_if_native_precision_unset;
pub(super) use kernel_gate::audit_and_gate;
pub(super) use kv_cache::{
    KvCacheConfig, PrefillBudget, resolve_kv_cache_config, resolve_prefill_budget,
};
pub(super) use preflight::{
    ReservePreflight, init_gpu_backend, post_load_memory_audit, prepare_reserve,
    validate_hy4_speculation,
};
pub(super) use runtime::{
    SamplingDefaults, load_eos_tokens, load_sampling_defaults, log_behavior_audit,
    log_response_store_audit, open_dump_writer, resolve_model_name, resolve_tool_call_parser,
    server_default_preset,
};
pub(super) use tokenizer_prep::{TokenizerInputs, TokenizerPrep, run_tokenizer_phase};
pub(super) use tokenizer_runtime::{TokenizerRuntime, resolve_tokenizer_runtime};
pub(super) use topology::{Topology, init_nccl_comm, resolve_topology};
pub(super) use weights::{
    load_dflash_drafter, load_dflash_drafter_alt, load_lora_adapters, load_weight_store,
};
