// SPDX-License-Identifier: AGPL-3.0-only

use anyhow::{Result, bail};

use crate::gpu::KernelHandle;

use super::ids::KernelId;
use super::register_trap;

pub(crate) fn resolve_kernel(module: &str, func_name: &str) -> Result<KernelHandle> {
    if let Some(id) = crate::intel_dispatch::vision::resolve(module, func_name) {
        return Ok(KernelHandle(id as u64));
    }
    let id = match (module, func_name) {
        // Wave 1
        ("norm" | "rms_norm", "rms_norm") => KernelId::RmsNorm,
        ("norm" | "rms_norm", "rms_norm_offset_warp_row") => KernelId::RmsNormWarpRow,
        ("w4a16_gemv", "w4a16_gemv" | "w4a16_gemv_logits") => KernelId::W4a16Gemv,
        ("gemm", "dense_gemm_bf16" | "dense_gemm_bf16_pipelined") => KernelId::DenseGemmBf16,
        ("ple", "ple_gate") => KernelId::PleGate,
        ("ple", "ple_conv") => KernelId::PleConv,
        ("ple", "ple_add_highway") => KernelId::PleAddHighway,
        ("qsa_indexer", "qsa_block_pool") => KernelId::QsaBlockPool,
        ("qsa_indexer", "qsa_qprep") => KernelId::QsaQprep,
        ("qsa_indexer", "qsa_score") => KernelId::QsaScore,
        ("hyper_connection", "hc_expand") => KernelId::HcExpand,
        ("hyper_connection", "hc_pre") => KernelId::HcPre,
        ("hyper_connection", "hc_head") => KernelId::HcHead,
        ("hyper_connection", "hc_post") => KernelId::HcPost,
        ("hyper_connection", "hc_pre_stage") => KernelId::HcPreStage,
        ("hyper_connection", "hc_pre_stage_bf16") => KernelId::HcPreStageBf16,
        ("hyper_connection", "hc_pre_down" | "hc_pre_down_tiled") => KernelId::HcPreDown,
        ("hyper_connection", "hc_pre_finish" | "hc_pre_finish_x4") => KernelId::HcPreFinish,
        ("hyper_connection", "hc_silu_scale") => KernelId::HcSiluScale,
        ("hyper_connection", "hc_pre_mix") => KernelId::HcPreMix,
        ("hyper_connection", "hc_transpose_bf16") => KernelId::HcTransposeBf16,
        // Wave 2
        ("causal_conv1d", "causal_conv1d_fwd") => KernelId::CausalConv1dFwd,
        ("causal_conv1d", "causal_conv1d_update") => KernelId::CausalConv1dUpdate,
        ("causal_conv1d", "causal_conv1d_update_f32") => KernelId::CausalConv1dUpdateF32,
        ("gated_delta_rule" | "gated_delta_rule_decode", "gated_delta_rule_decode") => {
            KernelId::GdnDecode
        }
        ("moe_topk", "moe_topk_softmax") => KernelId::MoeTopkSoftmax,
        ("moe_topk", "moe_topk_softmax_batched") => KernelId::MoeTopkSoftmaxBatched,
        ("moe_expert_gemv", "moe_expert_gemv") => KernelId::MoeExpertGemv,
        ("moe_expert_gemv", "moe_weighted_sum") => KernelId::MoeWeightedSum,
        ("argmax", "argmax_bf16") => KernelId::ArgmaxBf16,
        ("argmax", "argmax_bf16_batch") => KernelId::ArgmaxBf16Batch,
        ("bf16_add", "bf16_add_inplace") | ("residual_add", "bf16_residual_add") => {
            KernelId::Bf16AddInplace
        }
        ("embed_from_argmax", "batched_embed") => KernelId::BatchedEmbed,
        ("embed_from_argmax", "batched_embed_fp8_const") => KernelId::BatchedEmbedFp8Const,
        ("rope", "rope_forward_mrope_interleaved") => KernelId::RopeMropeInterleaved,
        ("reshape_and_cache", "reshape_and_cache_flash") => KernelId::ReshapeAndCacheFlash,
        ("paged_decode", "paged_decode_attn") => KernelId::PagedDecodeAttn,
        // Wave 3A
        ("norm", "rms_norm_f32") => KernelId::RmsNormF32,
        ("rms_norm_vanilla" | "norm", "rms_norm_vanilla") => KernelId::RmsNormVanilla,
        ("rms_norm_vanilla" | "norm", "rms_norm_vanilla_warp_row") => {
            KernelId::RmsNormVanillaWarpRow
        }
        ("norm", "rms_norm_grouped") => KernelId::RmsNormGrouped,
        ("norm", "rms_norm_residual") => KernelId::RmsNormResidual,
        ("norm", "rms_norm_residual_vanilla") => KernelId::RmsNormResidualVanilla,
        ("norm", "residual_add_rms_norm") => KernelId::ResidualAddRmsNorm,
        ("norm", "residual_add_rms_norm_vanilla") => KernelId::ResidualAddRmsNormVanilla,
        ("norm", "gated_rms_norm") => KernelId::GatedRmsNorm,
        ("norm", "gated_rms_norm_sigmoid") => KernelId::GatedRmsNormSigmoid,
        ("norm", "gated_rms_norm_prefill") => KernelId::GatedRmsNormPrefill,
        ("norm", "gated_rms_norm_prefill_sigmoid") => KernelId::GatedRmsNormPrefillSigmoid,
        ("norm", "l2_norm_bf16") => KernelId::L2NormBf16,
        ("norm", "f32_residual_add") => KernelId::F32ResidualAdd,
        ("residual_add", "bf16_scaled_add") => KernelId::Bf16ScaledAdd,
        ("embed_scale", "bf16_scale_inplace") => KernelId::Bf16ScaleInplace,
        ("residual_add", "sigmoid_gate_mul") => KernelId::SigmoidGateMul,
        ("residual_add", "sigmoid_gate_mul_batched") => KernelId::SigmoidGateMulBatched,
        ("moe_silu_mul", "moe_silu_mul") => KernelId::MoeSiluMul,
        ("metadata_fill", "fill_slots_from_block_table") => KernelId::FillSlotsFromBlockTable,
        ("logit_softcap", "logit_softcap_bf16") => KernelId::LogitSoftcapBf16,
        ("logit_softcap", "logit_softcap_fp32") => KernelId::LogitSoftcapFp32,
        ("embed_from_argmax", "batched_embed_fp8") => KernelId::BatchedEmbedFp8,
        ("ssm_preprocess", "deinterleave_qkvz") => KernelId::DeinterleaveQkvz,
        ("ssm_preprocess", "deinterleave_qg") => KernelId::DeinterleaveQg,
        ("ssm_preprocess", "deinterleave_qg_split") => KernelId::DeinterleaveQgSplit,
        ("ssm_preprocess", "deinterleave_qg_split_qnorm") => KernelId::DeinterleaveQgSplitQnorm,
        ("ssm_preprocess", "compute_gdn_gates") => KernelId::ComputeGdnGates,
        ("ssm_preprocess", "dense_gemv_ba_gates") => KernelId::DenseGemvBaGates,
        ("ssm_preprocess", "dense_gemm_ba_gates_prefill") => KernelId::DenseGemmBaGatesPrefill,
        ("gdn_helpers", "gdn_compute_gate") => KernelId::GdnComputeGate,
        ("gdn_helpers", "sigmoid_bf16_to_f32") => KernelId::SigmoidBf16ToF32,
        ("causal_conv1d" | "causal_conv1d_update_l2norm", "causal_conv1d_update_l2norm") => {
            KernelId::CausalConv1dUpdateL2norm
        }
        ("causal_conv1d", "causal_conv1d_update_prefill") => KernelId::CausalConv1dUpdatePrefill,
        ("quantize_nvfp4", "nvfp4_global_absmax") => KernelId::Nvfp4GlobalAbsmax,
        ("quantize_nvfp4", "quantize_bf16_to_nvfp4") => KernelId::QuantizeBf16ToNvfp4,
        ("dequant_nvfp4_bf16", "dequant_nvfp4_to_bf16") => KernelId::DequantNvfp4ToBf16,
        ("quantize_nvfp4", "f32_to_bf16_trunc") => KernelId::F32ToBf16Trunc,
        ("w4a16", "bf16_to_fp8") => KernelId::QuantizeBf16ToFp8,
        // Wave 3B
        ("gemv", "dense_gemv_bf16") => KernelId::DenseGemvBf16,
        ("gemv", "dense_gemv_bf16_fp32out") => KernelId::DenseGemvBf16Fp32Out,
        ("dense_gemv_bf16_batch2", "dense_gemv_bf16_batch2") => KernelId::DenseGemvBf16Batch2,
        ("dense_gemv_bf16_batchm", "dense_gemv_bf16_batchm") => KernelId::DenseGemvBf16Batchm,
        ("gemm", "dense_gemm_bf16_f32out") => KernelId::DenseGemmBf16F32Out,
        ("w4a16", "w4a16_gemm" | "w4a16_gemm_t" | "w4a16_gemm_t_k64" | "w4a16_gemm_t_m128") => {
            KernelId::W4a16Gemm
        }
        ("w4a16_gemv", "w4a16_gemv_batch2") => KernelId::W4a16GemvBatch2,
        ("w4a16_gemv", "w4a16_gemv_batch3") => KernelId::W4a16GemvBatch3,
        (
            "w4a16_gemv",
            "w4a16_gemv_batch4" | "w4a16_gemv_batch8" | "w4a16_gemv_batch16" | "w4a16_gemv_batch32",
        ) => KernelId::W4a16GemvBatchM,
        ("w4a16_gemv_fused", "w4a16_gemv_dual") => KernelId::W4a16GemvDual,
        ("w4a16_gemv_fused", "w4a16_gemv_silu_input") => KernelId::W4a16GemvSiluInput,
        ("w4a16_gemv", "w4a16_gemv_dual_batch2") => KernelId::W4a16GemvDualBatch2,
        ("w4a16_gemv", "w4a16_gemv_dual_batch3") => KernelId::W4a16GemvDualBatch3,
        ("w4a16_gemv", "w4a16_gemv_qkvz") => KernelId::W4a16GemvQkvz,
        ("w4a16_gemv", "w4a16_gemv_qg") => KernelId::W4a16GemvQg,
        ("w4a16_gemv", "w4a16_gemv_qg_batch2") => KernelId::W4a16GemvQgBatch2,
        ("w4a16_gemv", "w4a16_gemv_qg_batch3") => KernelId::W4a16GemvQgBatch3,
        ("moe_expert_gemv", "moe_weighted_sum_blend") => KernelId::MoeWeightedSumBlend,
        ("moe", "moe_batched_blend") => KernelId::MoeBatchedBlend,
        ("moe", "moe_sort_by_expert") => KernelId::MoeSortByExpert,
        ("moe", "moe_unpermute_reduce_indexed") => KernelId::MoeUnpermuteReduceIndexed,
        (
            "moe_w4a16",
            "moe_w4a16_grouped_gemm_ptrtable"
            | "moe_w4a16_grouped_gemm_ptrtable_t"
            | "moe_w4a16_grouped_gemm_ptrtable_t_k64",
        ) => KernelId::MoeW4a16GroupedGemmPtrtable,
        (
            "gated_delta_rule",
            "gated_delta_rule_prefill"
            | "gated_delta_rule_prefill_split"
            | "gated_delta_rule_prefill_split4",
        ) => KernelId::GdnPrefill,
        ("rope", "rope_forward" | "rope_forward_rows") => KernelId::RopeForward,
        (
            "inferspark_prefill" | "inferspark_prefill_h128",
            "inferspark_prefill" | "inferspark_prefill_64" | "inferspark_prefill_h128",
        ) => KernelId::InfersparkPrefill,
        (
            "prefill_paged"
            | "prefill_paged_sink"
            | "prefill_paged_sink_h128"
            | "prefill_paged_indirect_sink"
            | "prefill_paged_indirect_sink_h128",
            "inferspark_prefill_paged"
            | "inferspark_prefill_paged_64"
            | "inferspark_prefill_paged_sink"
            | "inferspark_prefill_paged_sink_h128"
            | "inferspark_prefill_paged_indirect_sink"
            | "inferspark_prefill_paged_indirect_sink_h128",
        ) => KernelId::InfersparkPrefillPaged,
        ("qsa_indexer", "qsa_select_topk_radix") => KernelId::QsaSelectTopkRadix,
        ("qsa_indexer", "qsa_gather") => KernelId::QsaGather,
        ("qsa_indexer", "qsa_qprep_rows") => KernelId::QsaQprepRows,
        ("qsa_indexer", "qsa_score_rows") => KernelId::QsaScoreRows,
        ("qsa_indexer", "qsa_score_rows_exact") => KernelId::QsaScoreRowsExact,
        ("qsa_indexer", "qsa_topk_rows") => KernelId::QsaTopkRows,
        ("qsa_indexer", "qsa_prefill_attn" | "qsa_prefill_attn_g") => KernelId::QsaPrefillAttn,
        ("qsa_decode_rows", "qsa_select_topk_radix_rows") => KernelId::QsaSelectTopkRadixRows,
        ("qsa_decode_rows", "qsa_sparse_decode_attn") => KernelId::QsaSparseDecodeAttn,
        ("argmax", "argmax_fp32") => KernelId::ArgmaxFp32,
        ("moe_shared_expert_fused", "moe_expert_gate_up_shared") => KernelId::MoeGateUpShared,
        ("moe_fused_batch2", "moe_expert_gate_up_shared_batch2") => KernelId::MoeGateUpSharedBatch2,
        ("moe_fused_batch3", "moe_expert_gate_up_shared_batch3") => KernelId::MoeGateUpSharedBatch3,
        ("moe_prefill", "moe_expert_gate_up_shared_prefill") => KernelId::MoeGateUpSharedPrefill,
        (
            "moe_shared_expert_fused",
            "moe_expert_silu_down_shared" | "moe_expert_silu_down_shared_noclamp",
        ) => KernelId::MoeSiluDownShared,
        ("moe_fused_batch2", "moe_expert_silu_down_shared_batch2") => {
            KernelId::MoeSiluDownSharedBatch2
        }
        ("moe_fused_batch3", "moe_expert_silu_down_shared_batch3") => {
            KernelId::MoeSiluDownSharedBatch3
        }
        ("moe_prefill", "moe_expert_silu_down_shared_prefill") => {
            KernelId::MoeSiluDownSharedPrefill
        }
        ("moe_fused_batch2", "moe_weighted_sum_blend_batch2") => {
            KernelId::MoeWeightedSumBlendBatch2
        }
        ("moe_fused_batch3", "moe_weighted_sum_blend_batch3") => {
            KernelId::MoeWeightedSumBlendBatch3
        }
        ("moe_prefill", "moe_weighted_sum_blend_prefill") => KernelId::MoeWeightedSumBlendPrefill,
        // Hard-required init-time probes for unused KV/FP8/WY variants (trap loudly if ever invoked!)
        ("w8a16_gemv", "w8a16_gemv") => KernelId::W8a16Gemv,
        (
            "w8a16_gemv"
            | "w8a16_gemv_batch4"
            | "w8a16_gemv_batch8"
            | "w8a16_gemm"
            | "w8a16_gemm_pipelined",
            "w8a16_gemv_batch4"
            | "w8a16_gemv_batch8"
            | "w8a16_gemv_batch16"
            | "w8a16_gemm"
            | "w8a16_gemm_pipelined",
        ) => KernelId::W8a16GemvBatchm,
        ("gemv_fp8w", "dense_gemv_fp8w") => KernelId::DenseGemvFp8w,
        ("dense_gemv_fp8w_batchm", "dense_gemv_fp8w_batchm")
        | ("w4a16", "fp8_gemm_t_row_scaled" | "fp8_gemm_t_row_scaled_m16") => {
            KernelId::DenseGemvFp8wBatchm
        }
        ("gdn_verify_fused_conv_kn", "gdn_verify_fused_conv_kn") => KernelId::GdnVerifyFusedConvKn,
        ("gated_delta_rule_wyn", "gated_delta_rule_commit") => KernelId::GdnCommit,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy5") => KernelId::GdnWy5,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy6") => KernelId::GdnWy6,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy7") => KernelId::GdnWy7,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy8") => KernelId::GdnWy8,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy9") => KernelId::GdnWy9,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy10") => KernelId::GdnWy10,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy11") => KernelId::GdnWy11,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy12") => KernelId::GdnWy12,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy13") => KernelId::GdnWy13,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy14") => KernelId::GdnWy14,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy15") => KernelId::GdnWy15,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy16") => KernelId::GdnWy16,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy5_defer") => KernelId::GdnWy5Defer,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy6_defer") => KernelId::GdnWy6Defer,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy7_defer") => KernelId::GdnWy7Defer,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy8_defer") => KernelId::GdnWy8Defer,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy9_defer") => KernelId::GdnWy9Defer,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy10_defer") => KernelId::GdnWy10Defer,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy11_defer") => KernelId::GdnWy11Defer,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy12_defer") => KernelId::GdnWy12Defer,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy13_defer") => KernelId::GdnWy13Defer,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy14_defer") => KernelId::GdnWy14Defer,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy15_defer") => KernelId::GdnWy15Defer,
        ("gated_delta_rule_wyn", "gated_delta_rule_wy16_defer") => KernelId::GdnWy16Defer,
        ("hyper_connection", "hc_contract_strided") => KernelId::HcContractStrided,
        ("rope", "rope_forward_yarn") => KernelId::RopeForwardYarn,
        ("dflash2_conv", "dflash2_grouped_dynamic_causal_conv") => KernelId::Dflash2Conv,
        ("dflash2_candidate_selector", "dflash2_candidate_selector")
        | ("dflash2_candidate_selector_k32", "dflash2_candidate_selector_k32") => {
            KernelId::Dflash2CandidateSelector
        }
        ("dflash_batch_anchor_add", "dflash_batch_anchor_add") => KernelId::DflashBatchAnchorAdd,
        ("dflash_batch_markov", "dflash_batch_add_depth_bias") => KernelId::DflashBatchAddDepthBias,
        ("dflash_batch_markov", "dflash_batch_store_depth_tokens") => {
            KernelId::DflashBatchStoreDepthTokens
        }
        ("transpose_u8", "transpose_u8") => KernelId::TransposeU8,
        ("moe_transpose_batched", "moe_transpose_u8_batched") => KernelId::MoeTransposeU8Batched,
        ("quantize_bf16_to_fp8_blockscaled", "quantize_bf16_to_fp8_blockscaled") => {
            KernelId::QuantizeBf16ToFp8Blockscaled
        }
        ("gemv_fp8w", "quantize_bf16_to_fp8") => KernelId::QuantizeBf16ToFp8Rowwise,
        ("w4a16", "fp8_gemm_t" | "fp8_fp8_gemm_t" | "fp8_gemm_t_m128" | "fp8_fp8_gemm_t_m128")
        | (
            "prefill_paged_fp8",
            "inferspark_prefill_paged_fp8" | "inferspark_prefill_paged_fp8_64",
        )
        | (
            "prefill_paged_nvfp4",
            "inferspark_prefill_paged_nvfp4" | "inferspark_prefill_paged_nvfp4_64",
        )
        | ("gated_delta_rule", "gated_delta_rule_chunk2" | "gated_delta_rule_chunk3")
        | ("causal_conv1d", "causal_conv1d_update_chunk2")
        | ("gated_delta_rule_wy", "gated_delta_rule_wy2")
        | ("gated_delta_rule_wy3", "gated_delta_rule_wy3")
        | ("gated_delta_rule_wy4", "gated_delta_rule_wy4")
        | ("glm_indexer", "glm_index_fill_causal_dev")
        | ("moe_sorted", "moe_sorted_gate_up" | "moe_sorted_silu_down")
        | (
            "moe_w4a16",
            "moe_w4a16_fused_gate_up_t"
            | "moe_w4a16_fused_gate_up_t_k64"
            | "moe_fp8_grouped_gemm_ptrtable_t",
        )
        | ("norm", "gated_rms_norm_f32_input" | "gated_rms_norm_f32_input_sigmoid")
        | ("paged_decode_fp8", "paged_decode_attn_splitk_fp8" | "paged_decode_attn_reduce_fp8")
        | (
            "paged_decode_nvfp4",
            "paged_decode_attn_splitk_nvfp4" | "paged_decode_attn_reduce_nvfp4",
        )
        | ("reshape_and_cache", "glm_latent_dequant_fp8g128" | "glm_latent_qdq_fp8g128")
        | (
            "moe_shared_expert_fused_t",
            "moe_expert_gate_up_shared_t" | "moe_expert_silu_down_shared_t",
        )
        | (
            "moe_shared_expert_fused_batch2_t",
            "moe_expert_gate_up_shared_batch2_t" | "moe_expert_silu_down_shared_batch2_t",
        )
        | (
            "moe_shared_expert_fused_batch3_t",
            "moe_expert_gate_up_shared_batch3_t" | "moe_expert_silu_down_shared_batch3_t",
        )
        | (
            "moe_shared_expert_fused_fp8",
            "moe_expert_gate_up_shared_fp8" | "moe_expert_silu_down_shared_fp8",
        )
        | (
            "moe_shared_expert_fused_fp8_batch2",
            "moe_expert_gate_up_shared_fp8_batch2"
            | "moe_expert_silu_down_shared_fp8_batch2"
            | "moe_weighted_sum_blend_fp8_batch2",
        )
        | (
            "moe_shared_expert_fused_fp8_batch3",
            "moe_expert_gate_up_shared_fp8_batch3"
            | "moe_expert_silu_down_shared_fp8_batch3"
            | "moe_weighted_sum_blend_fp8_batch3",
        )
        | (
            "moe_shared_expert_fused_fp8_t",
            "moe_expert_gate_up_shared_fp8_t" | "moe_expert_silu_down_shared_fp8_t",
        )
        | (
            "moe_shared_expert_fused_fp8_batch2_t",
            "moe_expert_gate_up_shared_fp8_batch2_t" | "moe_expert_silu_down_shared_fp8_batch2_t",
        )
        | (
            "moe_shared_expert_fused_fp8_batch3_t",
            "moe_expert_gate_up_shared_fp8_batch3_t" | "moe_expert_silu_down_shared_fp8_batch3_t",
        )
        | ("qsa_indexer", "qsa_score_rows_b" | "qsa_prefill_attn_l8")
        | ("qsa_decode_rows", "qsa_score_rows_dec")
        | ("reshape_and_cache", "reshape_and_cache_flash_fp8")
        | ("paged_decode_fp8", "paged_decode_attn_fp8")
        | ("residual_add", "bf16_concat")
        | ("w4a16", "predequant_nvfp4_to_fp8")
        | ("w8a16_gemm_t", "transpose_block_scale" | "transpose_fp8")
        | ("embed_from_argmax", "batched_embed_nvfp4")
        | ("gelu", "gelu_mul")
        | ("gemm", "dense_gemm_bf16_router_bn32")
        | ("mxfp8_gemv", "mxfp8_quantize_bf16")
        | ("rope_mrope_interleaved", "rope_forward_mrope_interleaved_yarn")
        | (
            "inferspark_prefill_paged_batched_sink" | "inferspark_prefill_paged_batched_sink_h128",
            "inferspark_prefill_paged_batched_sink" | "inferspark_prefill_paged_batched_sink_h128",
        ) => return Ok(register_trap(module, func_name)),
        _ => bail!("IntelGpuBackend::kernel({module}::{func_name}) not yet registered"),
    };
    Ok(KernelHandle(id as u64))
}
