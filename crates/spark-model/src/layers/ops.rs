// SPDX-License-Identifier: AGPL-3.0-only

//! Shared kernel dispatch operations.
//!
//! Freestanding functions wrapping CUDA kernel launches via `KernelLaunch`.
//! Layer implementations compose these to build forward passes.
//!
//! Each function's parameters exactly match the corresponding CUDA kernel
//! signature. Grid/block dimensions are computed from the problem size.
//!
//! Refactor wave 4a (2026-05-03): split into `ops/` sub-modules with thematic
//! groupings. All public functions remain available at this path via re-export.

#[path = "ops/activations.rs"]
mod activations;
#[path = "ops/bf16_gemm_cutlass.rs"]
mod bf16_gemm_cutlass;
#[path = "ops/dense_bf16mma.rs"]
mod dense_bf16mma;
#[path = "ops/dense_gemv_multi.rs"]
mod dense_gemv_multi;
#[path = "ops/derived_reserve.rs"]
mod derived_reserve;
#[path = "ops/derived_weights.rs"]
mod derived_weights;
#[path = "ops/dispatch_config.rs"]
mod dispatch_config;
#[path = "ops/dispatch_helpers.rs"]
mod dispatch_helpers;
#[path = "ops/dispatch_proj.rs"]
mod dispatch_proj;
#[path = "ops/fp8b.rs"]
mod fp8b;
#[cfg(test)]
#[path = "ops/hc_bf16_decode_test_gpu.rs"]
mod hc_bf16_decode_test_gpu;
#[path = "ops/mxfp8.rs"]
mod mxfp8;
#[path = "ops/mxfp8_act.rs"]
mod mxfp8_act;
#[path = "ops/mxfp8_proj.rs"]
mod mxfp8_proj;
#[cfg(test)]
#[path = "ops/mxfp8_proj32_tests.rs"]
mod mxfp8_proj32_tests;
#[cfg(test)]
#[path = "ops/mxfp8_proj_rowinv_tests.rs"]
mod mxfp8_proj_rowinv_tests;
#[cfg(test)]
#[path = "ops/mxfp8_proj_tc_tests.rs"]
mod mxfp8_proj_tc_tests;
#[path = "ops/mxfp8_w8a8.rs"]
mod mxfp8_w8a8;
#[cfg(test)]
#[path = "ops/mxfp8_w8a8_test_gpu.rs"]
mod mxfp8_w8a8_test_gpu;
#[path = "ops/qwen4exp_w8a8.rs"]
pub mod qwen4exp_w8a8;
#[path = "ops/rank_join.rs"]
mod rank_join;
// Row-wise FP8 routing, split out when it took dispatch_proj.rs over the cap.
#[path = "ops/dispatch_proj_rowwise.rs"]
mod dispatch_proj_rowwise;
#[path = "ops/dp4a.rs"]
mod dp4a;
#[path = "ops/embeddings.rs"]
mod embeddings;
#[path = "ops/fp8_gemv_batch.rs"]
mod fp8_gemv_batch;
#[path = "ops/fp8_gemv_rows.rs"]
mod fp8_gemv_rows;
#[path = "ops/fp8_moe.rs"]
mod fp8_moe;
#[path = "ops/fp8_moe_batch_a.rs"]
mod fp8_moe_batch_a;
#[path = "ops/fp8_moe_batch_b.rs"]
mod fp8_moe_batch_b;
#[path = "ops/fp8_moe_rows.rs"]
mod fp8_moe_rows;
#[path = "ops/gdn_flashinfer.rs"]
// The FlashInfer GDN bridge uses dlopen/dlsym, which do not exist on Windows.
// The absent variant is mounted at the SAME module path so both call sites
// (trait_prefill_recur, trait_prefill_gdn) need no cfg — they already gate on
// `available()`, which is simply always false there.
#[cfg(unix)]
pub mod gdn_flashinfer;
#[cfg(not(unix))]
#[path = "ops/gdn_flashinfer_absent.rs"]
pub mod gdn_flashinfer;
#[path = "ops/gemm_dense.rs"]
mod gemm_dense;
#[path = "ops/gemm_dense_int8.rs"]
mod gemm_dense_int8;
#[path = "ops/gemm_dense_router.rs"]
mod gemm_dense_router;
#[path = "ops/gemm_fp4.rs"]
mod gemm_fp4;
#[path = "ops/model_stats.rs"]
pub mod model_stats;
#[path = "ops/moe_gate_up_repack.rs"]
pub(crate) mod moe_gate_up_repack;
#[path = "ops/skinny_mma.rs"]
pub mod skinny_mma;
#[path = "ops/strix_f16.rs"]
mod strix_f16;
mod verify_rows;
#[path = "ops/w4a16_rowgemv.rs"]
mod w4a16_rowgemv;
#[path = "ops/yarn_mrope.rs"]
mod yarn_mrope;
pub use model_stats::ModelStats;

#[path = "ops/exl3_coopmk.rs"]
mod exl3_coopmk;
#[path = "ops/exl3_ops.rs"]
mod exl3_ops;
#[path = "ops/gemm_fp8_prefill.rs"]
mod gemm_fp8_prefill;
#[path = "ops/gemm_quant.rs"]
mod gemm_quant;
#[path = "ops/gemv_q2.rs"]
mod gemv_q2;
#[path = "ops/gemv_q2_vec.rs"]
mod gemv_q2_vec;
#[path = "ops/gemv_sw.rs"]
mod gemv_sw;
#[path = "ops/gemv_touch.rs"]
mod gemv_touch;
#[path = "ops/glm_decode_fuse.rs"]
pub mod glm_decode_fuse;
#[path = "ops/glm_hc_prefill.rs"]
mod glm_hc_prefill;
#[path = "ops/glm_indexer.rs"]
mod glm_indexer;
#[path = "ops/glm_indexer_dynamic.rs"]
mod glm_indexer_dynamic;
#[path = "ops/glm_kv_shard.rs"]
mod glm_kv_shard;
#[path = "ops/glm_mla_fuse.rs"]
mod glm_mla_fuse;
#[path = "ops/glm_router_bn4.rs"]
mod glm_router_bn4;
#[path = "ops/glm_sparse_canonical.rs"]
mod glm_sparse_canonical;
#[path = "ops/glm_sparse_native.rs"]
mod glm_sparse_native;
#[path = "ops/glm_sparse_prefill_tc.rs"]
mod glm_sparse_prefill_tc;
#[cfg(atlas_hip)]
#[path = "ops/hip_fp8_blas.rs"]
mod hip_fp8_blas;
#[cfg(atlas_scale)]
#[path = "ops/hip_w8a16_small_m.rs"]
mod hip_w8a16_small_m;
pub use glm_router_bn4::glm_router_bn4;
#[path = "ops/hyper_connection.rs"]
mod hyper_connection;
#[path = "ops/hyper_connection_dispatch.rs"]
mod hyper_connection_dispatch;
#[path = "ops/hyper_connection_lowrank.rs"]
mod hyper_connection_lowrank;
#[path = "ops/kda.rs"]
mod kda;
#[cfg(all(test, feature = "cuda"))]
#[path = "ops/kda_commit_tests.rs"]
mod kda_commit_tests;
#[path = "ops/kda_indexed.rs"]
mod kda_indexed;
#[path = "ops/ling.rs"]
mod ling;
// Raw-GEMM plumbing for the lowrank path, split for the 500-LoC cap.
#[path = "ops/hyper_connection_lowrank_gemm.rs"]
mod hyper_connection_lowrank_gemm;
pub(crate) use hyper_connection_lowrank_gemm::{fp8_mhc_enabled, hc_fast};
#[path = "ops/hyper_connection_lowrank_prefill.rs"]
mod hyper_connection_lowrank_prefill;
pub(crate) use hyper_connection_lowrank_prefill::HC_PREFILL_SLAB;
#[path = "ops/hyper_connection_lowrank_mma.rs"]
mod hyper_connection_lowrank_mma;
pub(crate) use hyper_connection_lowrank_mma::{hc_mma, hc_stage_fit};
#[cfg(all(test, feature = "cuda"))]
#[path = "ops/hyper_connection_lowrank_mma_tests.rs"]
mod hyper_connection_lowrank_mma_tests;
#[path = "ops/hyper_connection_lowrank_split.rs"]
mod hyper_connection_lowrank_split;
#[path = "ops/hyper_connection_lowrank_vec.rs"]
mod hyper_connection_lowrank_vec;
// GPU parity test, so it needs the cuda backend to compile at all. Gated on
// the feature and not just `test`, so `--features metal` can still build and
// RUN this crate's ordinary unit tests — which is the only way they get
// exercised on a machine without a GB10. The idiom is spark-runtime's
// (`weights/adapter.rs`).
#[cfg(all(test, feature = "cuda"))]
#[path = "ops/hyper_connection_lowrank_tests.rs"]
mod hyper_connection_lowrank_tests;
// The same kernels against the in-process CPU oracle instead of a
// checkpoint-backed fixture: weaker evidence (both sides read the same source
// document) but it runs from a clean checkout with no 126 GiB download.
#[path = "ops/kv_cache.rs"]
mod kv_cache;
#[path = "ops/kv_cache_fp8k.rs"]
mod kv_cache_fp8k;
#[path = "ops/kv_cache_glm.rs"]
mod kv_cache_glm;
#[path = "ops/kv_cache_turbok.rs"]
mod kv_cache_turbok;
#[path = "ops/lora_delta.rs"]
pub mod lora_delta;
#[path = "ops/marlin_nvfp4.rs"]
mod marlin_nvfp4;
#[path = "ops/marlin_nvfp4_pack.rs"]
mod marlin_nvfp4_pack;
#[path = "ops/model_levers.rs"]
mod model_levers;
#[path = "ops/moe_atomic_c4.rs"]
mod moe_atomic_c4;
#[path = "ops/moe_expert.rs"]
mod moe_expert;
#[path = "ops/moe_expert_more.rs"]
mod moe_expert_more;
#[path = "ops/moe_gate.rs"]
mod moe_gate;
#[path = "ops/moe_grouped_a.rs"]
mod moe_grouped_a;
#[path = "ops/moe_grouped_a2.rs"]
mod moe_grouped_a2;
#[path = "ops/moe_grouped_b.rs"]
mod moe_grouped_b;
#[path = "ops/moe_grouped_fp4.rs"]
mod moe_grouped_fp4;
#[path = "ops/moe_lora_grouped.rs"]
pub mod moe_lora_grouped;
#[path = "ops/moe_nvfp4_mmq.rs"]
mod moe_nvfp4_mmq;
#[path = "ops/moe_prefill.rs"]
mod moe_prefill;
#[path = "ops/norm.rs"]
mod norm;
mod nvfp4_mmq;
#[path = "ops/ple.rs"]
mod ple;
#[cfg(all(test, feature = "cuda"))]
#[path = "ops/ple_tests.rs"]
mod ple_tests;
#[path = "ops/prefill_attn_a.rs"]
mod prefill_attn_a;
#[path = "ops/prefill_attn_b.rs"]
mod prefill_attn_b;
#[path = "ops/prefill_attn_batched.rs"]
mod prefill_attn_batched;
#[path = "ops/prefill_attn_fp8k.rs"]
mod prefill_attn_fp8k;
#[path = "ops/prefill_attn_main_a.rs"]
mod prefill_attn_main_a;
#[path = "ops/prefill_attn_main_b.rs"]
mod prefill_attn_main_b;
#[path = "ops/prefill_attn_turbok.rs"]
mod prefill_attn_turbok;
mod q2_0_mmq;
mod q4k_mmq;
#[path = "ops/qsa.rs"]
mod qsa;
#[path = "ops/qsa_prefill_attn.rs"]
mod qsa_prefill_attn;
#[path = "ops/qsa_prefill_fast.rs"]
mod qsa_prefill_fast;
#[path = "ops/qsa_rows.rs"]
mod qsa_rows;
#[path = "ops/qsa_yarn.rs"]
mod qsa_yarn;
#[path = "ops/quant_dispatch.rs"]
mod quant_dispatch;
#[path = "ops/qwen38_decode_fuse.rs"]
pub mod qwen38_decode_fuse;
pub mod qwen4exp;
#[path = "ops/qwen4exp_decode_fuse.rs"]
pub mod qwen4exp_decode_fuse;
#[path = "ops/qwen4exp_gdn_defer.rs"]
pub mod qwen4exp_gdn_defer;
#[path = "ops/qwen4exp_gdn_rows.rs"]
pub mod qwen4exp_gdn_rows;
#[path = "ops/qwen4exp_moe.rs"]
mod qwen4exp_moe;
#[path = "ops/qwen4exp_moe_rows.rs"]
mod qwen4exp_moe_rows;
#[path = "ops/qwen4exp_moe_tc3.rs"]
mod qwen4exp_moe_tc3;
#[path = "ops/qwen4exp_prefill.rs"]
pub mod qwen4exp_prefill;
#[path = "ops/qwen4exp_prefill_hc.rs"]
pub mod qwen4exp_prefill_hc;
#[path = "ops/qwen4exp_prefill_seam.rs"]
pub mod qwen4exp_prefill_seam;
#[path = "ops/qwen4exp_qsa_lean.rs"]
pub mod qwen4exp_qsa_lean;
#[path = "ops/qwen4exp_rowinv.rs"]
pub mod qwen4exp_rowinv;
#[path = "ops/qwen4exp_w4_rows.rs"]
mod qwen4exp_w4_rows;
#[path = "ops/qwen4exp_w4_wide.rs"]
mod qwen4exp_w4_wide;
#[path = "ops/qwen4exp_wide_rows.rs"]
mod qwen4exp_wide_rows;
#[path = "ops/shared_scan.rs"]
mod shared_scan;
#[path = "ops/tree_verify.rs"]
mod tree_verify;
// Shared harness for the oracle-parity tests, split for the 500-LoC cap.
#[path = "ops/dflash2_selector_build.rs"]
mod dflash2_selector_build;
#[path = "ops/fast_argmax.rs"]
mod fast_argmax;
#[cfg(test)]
#[path = "ops/grammar_bitmask_tests.rs"]
mod grammar_bitmask_tests;
#[cfg(all(test, any(feature = "cuda", feature = "intel")))]
#[path = "ops/qwen4exp_oracle_common.rs"]
mod qwen4exp_oracle_common;
#[cfg(all(test, any(feature = "cuda", feature = "intel")))]
#[path = "ops/qwen4exp_oracle_tests.rs"]
mod qwen4exp_oracle_tests;
#[path = "ops/sampling.rs"]
mod sampling;
#[path = "ops/ssm_gdn_a.rs"]
mod ssm_gdn_a;
#[path = "ops/ssm_gdn_a2.rs"]
mod ssm_gdn_a2;
#[path = "ops/ssm_gdn_a3.rs"]
mod ssm_gdn_a3;
#[path = "ops/ssm_gdn_b.rs"]
mod ssm_gdn_b;
#[path = "ops/ssm_gdn_batched.rs"]
mod ssm_gdn_batched;
#[cfg(test)]
#[path = "ops/ssm_gdn_defer_tests.rs"]
mod ssm_gdn_defer_tests;
#[path = "ops/ssm_gdn_snap.rs"]
mod ssm_gdn_snap;
#[cfg(all(test, feature = "cuda"))]
#[path = "ops/ssm_gdn_wyn_table_tests.rs"]
mod ssm_gdn_wyn_table_tests;
#[path = "ops/ssm_h_bf16.rs"]
mod ssm_h_bf16;
#[path = "ops/ssm_mamba.rs"]
mod ssm_mamba;
#[path = "ops/ssm_mamba_snap.rs"]
mod ssm_mamba_snap;
#[path = "ops/ssm_preproc.rs"]
mod ssm_preproc;
#[path = "ops/ssm_ssd.rs"]
mod ssm_ssd;
#[path = "ops/strix_s64.rs"]
mod strix_s64;
pub mod token_overlay;
#[path = "ops/wide_gemv.rs"]
pub mod wide_gemv;
#[path = "ops/wide_prefill.rs"]
mod wide_prefill;

pub use activations::*;
pub use bf16_gemm_cutlass::*;
pub use dense_bf16mma::{DenseBf16mma, LowpArgs, LowpMix, fp8_scale_k_uniform};
pub use dense_gemv_multi::*;
pub use derived_reserve::{lazy_bf16_copy_bytes, lazy_bf16_reserve, lazy_bf16_reserve_enabled};
pub use derived_weights::{Derivation, DerivedWeights};
pub use dflash2_selector_build::*;
pub use dispatch_config::GemmDispatch;
pub use dispatch_helpers::*;
pub use dispatch_proj::*;
pub use dispatch_proj_rowwise::*;
pub use dp4a::*;
pub use embeddings::*;
pub use exl3_coopmk::*;
pub use exl3_ops::*;
pub use fast_argmax::*;
pub use fp8_gemv_batch::*;
pub use fp8_gemv_rows::*;
pub use fp8_moe::*;
pub use fp8_moe_batch_a::*;
pub use fp8_moe_batch_b::*;
pub use fp8_moe_rows::*;
pub use fp8b::*;
pub use gemm_dense::*;
pub use gemm_dense_int8::*;
pub use gemm_dense_router::*;
pub use gemm_fp4::*;
pub use gemm_fp8_prefill::*;
pub use gemm_quant::*;
pub use gemv_q2::*;
pub use gemv_q2_vec::*;
pub use gemv_sw::*;
pub use gemv_touch::{
    GemvTouch, Twin, gemv_touch, gemv_touch_resolve, mxfp8_tc_twin, native_touch, w4a16_pair_touch,
    w4a16_tc_twin, w4a16_verify_touch,
};
pub use glm_hc_prefill::*;
pub use glm_indexer::*;
pub use glm_indexer_dynamic::*;
pub use glm_kv_shard::*;
pub use glm_mla_fuse::*;
pub use glm_sparse_canonical::*;
pub use glm_sparse_native::*;
pub use glm_sparse_prefill_tc::*;
pub use hyper_connection::*;
pub use hyper_connection_dispatch::*;
pub use hyper_connection_lowrank::*;
pub use kda::*;
pub use kda_indexed::*;
pub use kv_cache::*;
pub use kv_cache_fp8k::*;
pub use kv_cache_glm::*;
pub use kv_cache_turbok::*;
pub(crate) use ling::{
    dense_gemv_bf16_fp32out, ling_fp8_gate_up_shared, ling_grouped_top8, ling_grouped_top8_rows,
    ling_silu_down_shared_fp8, ling_silu_mul_bf16, ling_silu_mul_quant_fp8, ling_weighted_sum,
};
pub use marlin_nvfp4::*;
pub use marlin_nvfp4_pack::marlin_pack_nvfp4;
pub use model_levers::{
    BISECT_ATTN_PROJ, BISECT_ATTN_ROWS, BISECT_GDN, BISECT_HC, BISECT_HEAD, BISECT_MOE_FORWARD,
    BISECT_MOE_ROWS, BISECT_MOE_T_ROWS, DENSE_NATIVE_FP8_ATTN, ModelLevers,
};
pub use moe_atomic_c4::*;
pub use moe_expert::*;
pub use moe_expert_more::*;
pub use moe_gate::*;
pub use moe_grouped_a::*;
pub use moe_grouped_a2::*;
#[allow(unused_imports)]
pub(crate) use moe_grouped_b::*;
pub use moe_grouped_fp4::*;
pub use moe_lora_grouped::*;
pub use moe_nvfp4_mmq::*;
pub use moe_prefill::*;
pub use mxfp8::*;
pub use mxfp8_act::*;
pub use mxfp8_proj::*;
pub use mxfp8_w8a8::*;
pub use norm::*;
pub use nvfp4_mmq::*;
pub use ple::*;
pub use prefill_attn_a::*;
pub use prefill_attn_b::*;
pub use prefill_attn_batched::*;
pub use prefill_attn_fp8k::*;
pub use prefill_attn_main_a::*;
pub use prefill_attn_main_b::*;
pub use prefill_attn_turbok::*;
pub use q2_0_mmq::*;
pub use q4k_mmq::*;
pub use qsa::*;
pub use qsa_prefill_attn::*;
pub use qsa_prefill_fast::*;
pub use qsa_rows::*;
pub use qsa_yarn::*;
pub use quant_dispatch::*;
pub use qwen4exp_moe::*;
pub use qwen4exp_moe_rows::*;
pub use qwen4exp_w4_rows::*;
pub use qwen4exp_w4_wide::*;
pub use qwen4exp_wide_rows::*;
pub use rank_join::{rank_join_bf16, rank_join_kernel};
pub use sampling::*;
pub use shared_scan::*;
pub use ssm_gdn_a::*;
pub use ssm_gdn_a2::*;
pub use ssm_gdn_a3::*;
pub use ssm_gdn_b::*;
pub use ssm_gdn_batched::*;
pub use ssm_gdn_snap::*;
pub use ssm_h_bf16::*;
pub use ssm_mamba::*;
pub use ssm_mamba_snap::*;
pub use ssm_preproc::*;
pub use ssm_ssd::*;
pub use strix_f16::*;
pub use strix_s64::*;
pub use tree_verify::*;
pub use verify_rows::*;
pub use w4a16_rowgemv::*;
pub use wide_prefill::*;
pub use yarn_mrope::*;
