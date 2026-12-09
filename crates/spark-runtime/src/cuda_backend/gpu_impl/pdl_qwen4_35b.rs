// SPDX-License-Identifier: AGPL-3.0-only
// Ported from Enntity/atlas 0d71e9941 (AGPL-3.0-only).

//! Qwen4-35B-A3B (`ATLAS_QWEN4_35B_PDL=1`): the `qwen4_exp` decode and verify
//! chain on GB10, including the target-local `bf16_gemv_m32` / `fp8_gemv_m32`
//! weight-touching GEMVs and the `ATLAS_SKINNY_MMA` kernels.

use super::{PdlSwitch, PdlTarget};

pub(super) const QWEN4_35B_PDL_TARGET: PdlTarget = PdlTarget {
    model: "qwen4-35b-a3b",
    switches: &[PdlSwitch {
        name: "ATLAS_QWEN4_35B_PDL",
        kernels: QWEN4_35B_PDL_KERNELS,
    }],
};

pub(super) const QWEN4_35B_PDL_KERNELS: &[&str] = &[
    // Inherited qwen4_exp PDL chain (QWEN4EXP_PDL_KERNELS).
    "quantize_bf16_to_nvfp4_weight_rne",
    "hc_pre_stage_vec",
    "hc_pre_down_vec",
    "hc_pre_down_vec8",
    "hc_pre_finish_vec",
    "hc_pre_finish_vec8",
    "hc_pre_down_vec_rows",
    "hc_pre_finish_vec_rows",
    "hc_pre_down_vec_wide",
    "hc_post_vec",
    "hc_post_stage_vec",
    "hc_mma_down",
    "hc_mma_down_rows",
    "hc_mma_finish",
    "hc_mma_finish_rows",
    "hc_mma_down_fp8",
    "hc_mma_down_fp8_rows",
    "hc_mma_finish_fp8",
    "hc_mma_finish_fp8_rows",
    "qkv_deinterleave_pack_rows",
    "qsa_stage_keys_rows",
    "dense_gemv_bf16",
    "dense_gemv_fp8w",
    "w4a16_gemv",
    "w4a16_gemv_sw",
    "mxfp8_gemv_tc8",
    "mxfp8_gemv_tc8_tiled",
    "mxfp8_gemv_tc8_multi",
    "mxfp8_gemv_tc16_multi",
    "mxfp8_gemv_tc32_multi",
    "mxfp8_gemv_tc8_multi_tiled",
    "mxfp8_gemv_tc16_multi_tiled",
    "mxfp8_gemv_tc32_multi_tiled",
    "dense_gemv_ba_gates",
    "causal_conv1d_update_l2norm_f32",
    "gated_delta_rule_decode_f32",
    "gated_rms_norm_f32_input_sigmoid",
    "qwen4exp_gdn_decode_fused",
    // Repeat-2 twin this target actually dispatches (`qwen4exp_decode_fuse.rs`
    // resolves `_r2` for head_repeat 2; the unsuffixed name above is the same
    // body at this overlay's `-DQDF_REPEAT=2` and stays listed for parity).
    "qwen4exp_gdn_decode_fused_r2",
    "qwen4exp_gdn_decode_fused_r2_bf16",
    "w4a16_gemv_qg",
    "w4a16_gemv_dual",
    "rms_norm",
    "rope_forward_mrope_interleaved",
    "rope_forward_mrope_interleaved_yarn",
    "reshape_and_cache_flash",
    "paged_decode_attn",
    "sigmoid_gate_mul",
    "moe_topk_softmax",
    "moe_weighted_sum_blend",
    "moe_batched_blend",
    "moe_blend_hc_post",
    "bf16_add_inplace",
    // Target-local L2-touching small-M / wide-batch BF16 / FP8 GEMVs.
    "bf16_gemv_m32",
    "fp8_gemv_m32",
    "fp8_gemv_m64",
    "fp8_gemv_m128",
    // Common skinny-MMA row-invariant GEMVs (DFlash2 drafter + FP8 GDN).
    "skinny_w4a16_t1",
    "skinny_w4a16_t2",
    "skinny_qg_t1",
    "skinny_qg_t2",
    "skinny_w8a16_t1",
    "skinny_w8a16_t2",
    "skinny_w4a16_w4",
    "skinny_w4a16_w8",
    "skinny_w4a16_w16",
    "skinny_w4a16_x8",
    "skinny_qg_w4",
    "skinny_qg_w8",
    "skinny_qg_w16",
    "skinny_qg_x8",
    "skinny_w8a16_w4",
    "skinny_w8a16_w8",
    "skinny_w8a16_w16",
];
