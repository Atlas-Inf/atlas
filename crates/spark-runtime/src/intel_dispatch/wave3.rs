// SPDX-License-Identifier: AGPL-3.0-only

//! Wave 3 typed kernel dispatchers (norms, elementwise, SSM preprocess,
//! quantize/dequant, roofline BF16 GEMV, W4A16 GEMM, MoE prefill, GDN prefill,
//! RoPE, prefill FlashAttention, and complete QSA) for Intel Arc Pro B70.

use std::ffi::c_void;

use super::ffi_w3 as f3;
use super::{KernelId, p_f32, p_i32, p_u32, p_u64};

/// Dispatch a Wave 3 kernel ID. Returns `None` if `id` belongs to Wave 1 or 2.
pub(crate) unsafe fn dispatch_wave3(
    ctx: *mut c_void,
    id: KernelId,
    grid: [u32; 3],
    params: &[*mut c_void],
) -> Option<i32> {
    let rc = unsafe {
        match id {
            // ── Norms ──
            KernelId::RmsNormF32 => f3::atlas_intel_rms_norm_f32(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2),
                grid[0].max(1), p_u32(params, 3), p_f32(params, 4),
            ),
            KernelId::RmsNormVanilla => f3::atlas_intel_rms_norm_vanilla(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2),
                grid[0].max(1), p_u32(params, 3), p_f32(params, 4),
            ),
            KernelId::RmsNormWarpRow => super::ffi::atlas_intel_rms_norm_bf16(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2),
                p_u32(params, 3), p_u32(params, 4), p_f32(params, 5),
            ),
            KernelId::RmsNormVanillaWarpRow => f3::atlas_intel_rms_norm_vanilla(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2),
                p_u32(params, 3), p_u32(params, 4), p_f32(params, 5),
            ),
            KernelId::RmsNormGrouped => f3::atlas_intel_rms_norm_grouped(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2),
                grid[0].max(1), p_u32(params, 3), p_u32(params, 4), p_f32(params, 5),
            ),
            KernelId::RmsNormResidual => f3::atlas_intel_rms_norm_residual(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                grid[0].max(1), p_u32(params, 4), p_f32(params, 5), 0,
            ),
            KernelId::RmsNormResidualVanilla => f3::atlas_intel_rms_norm_residual(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                grid[0].max(1), p_u32(params, 4), p_f32(params, 5), 1,
            ),
            KernelId::ResidualAddRmsNorm => f3::atlas_intel_residual_add_rms_norm(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_u64(params, 4), grid[0].max(1), p_u32(params, 5), p_f32(params, 6), 0,
            ),
            KernelId::ResidualAddRmsNormVanilla => f3::atlas_intel_residual_add_rms_norm(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_u64(params, 4), grid[0].max(1), p_u32(params, 5), p_f32(params, 6), 1,
            ),
            KernelId::GatedRmsNorm => f3::atlas_intel_gated_rms_norm(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                grid[0].max(1), p_u32(params, 4), p_f32(params, 5),
                if params.len() > 6 { p_u32(params, 6) } else { p_u32(params, 4) },
                if params.len() > 7 { p_u32(params, 7) } else { p_u32(params, 4) }, 0,
            ),
            KernelId::GatedRmsNormSigmoid => f3::atlas_intel_gated_rms_norm(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                grid[0].max(1), p_u32(params, 4), p_f32(params, 5),
                if params.len() > 6 { p_u32(params, 6) } else { p_u32(params, 4) },
                if params.len() > 7 { p_u32(params, 7) } else { p_u32(params, 4) }, 1,
            ),
            KernelId::GatedRmsNormPrefill => f3::atlas_intel_gated_rms_norm_prefill(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                grid[0].max(1), grid[1].max(1), p_u32(params, 4), p_f32(params, 5),
                p_u32(params, 6), p_u32(params, 7), 0,
            ),
            KernelId::GatedRmsNormPrefillSigmoid => f3::atlas_intel_gated_rms_norm_prefill(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                grid[0].max(1), grid[1].max(1), p_u32(params, 4), p_f32(params, 5),
                p_u32(params, 6), p_u32(params, 7), 1,
            ),
            KernelId::L2NormBf16 => f3::atlas_intel_l2_norm_bf16(
                ctx, p_u64(params, 0), grid[0].max(1), grid[1].max(1),
                p_u32(params, 1), p_f32(params, 2), p_u32(params, 3),
            ),
            KernelId::F32ResidualAdd => f3::atlas_intel_f32_residual_add(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u32(params, 2),
            ),
            // ── Elementwise & Metadata ──
            KernelId::Bf16ScaledAdd => f3::atlas_intel_bf16_scaled_add(
                ctx, p_u64(params, 0), p_u64(params, 1), p_f32(params, 2), p_u32(params, 3),
            ),
            KernelId::Bf16ScaleInplace => f3::atlas_intel_bf16_scale_inplace(
                ctx, p_u64(params, 0), p_f32(params, 1), p_u32(params, 2),
            ),
            KernelId::SigmoidGateMul => f3::atlas_intel_sigmoid_gate_mul(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u32(params, 3),
            ),
            KernelId::SigmoidGateMulBatched => f3::atlas_intel_sigmoid_gate_mul_batched(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2),
                p_u32(params, 3), p_u32(params, 4), p_u32(params, 5),
            ),
            KernelId::MoeSiluMul => f3::atlas_intel_moe_silu_mul(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u32(params, 3),
            ),
            KernelId::LogitSoftcapBf16 => f3::atlas_intel_logit_softcap_bf16(
                ctx, p_u64(params, 0), p_u32(params, 1), p_f32(params, 2), p_f32(params, 3),
            ),
            KernelId::LogitSoftcapFp32 => f3::atlas_intel_logit_softcap_fp32(
                ctx, p_u64(params, 0), p_u32(params, 1), p_f32(params, 2), p_f32(params, 3),
            ),
            KernelId::FillSlotsFromBlockTable => f3::atlas_intel_fill_slots_from_block_table(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u32(params, 2), p_u32(params, 3), p_u32(params, 4),
            ),
            KernelId::BatchedEmbedFp8 => f3::atlas_intel_batched_embed_fp8(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                grid[0].max(1), p_u32(params, 4),
            ),
            // ── SSM Preprocess & Conv1D ──
            KernelId::DeinterleaveQkvz => f3::atlas_intel_deinterleave_qkvz(
                ctx, p_u64(params, 0), p_u64(params, 1), grid[0].max(1),
                p_u32(params, 2), p_u32(params, 3), p_u32(params, 4), p_u32(params, 5),
            ),
            KernelId::DeinterleaveQg => f3::atlas_intel_deinterleave_qg(
                ctx, p_u64(params, 0), grid[0].max(1), p_u32(params, 1), p_u32(params, 2), p_u32(params, 3),
            ),
            KernelId::DeinterleaveQgSplit => f3::atlas_intel_deinterleave_qg_split(
                ctx, p_u64(params, 0), p_u64(params, 1), 0, grid[0].max(1),
                p_u32(params, 2), p_u32(params, 3), p_u32(params, 4), 1e-6,
            ),
            KernelId::DeinterleaveQgSplitQnorm => f3::atlas_intel_deinterleave_qg_split(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), grid[0].max(1),
                p_u32(params, 3), p_u32(params, 4), p_u32(params, 5), p_f32(params, 6),
            ),
            KernelId::ComputeGdnGates => f3::atlas_intel_compute_gdn_gates(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3), p_u64(params, 4),
                grid[0].max(1), p_u32(params, 5), p_u32(params, 6), p_u32(params, 7), p_u32(params, 8),
            ),
            KernelId::DenseGemvBaGates => f3::atlas_intel_dense_gemv_ba_gates(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_u64(params, 4), p_u64(params, 5), p_u32(params, 6), p_u32(params, 7), p_u32(params, 8),
            ),
            KernelId::DenseGemmBaGatesPrefill => f3::atlas_intel_dense_gemm_ba_gates_prefill(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3), p_u64(params, 4),
                p_u32(params, 5), p_u32(params, 6), p_u32(params, 7), p_u32(params, 8),
                p_u32(params, 9), p_u32(params, 10), p_u32(params, 11),
            ),
            KernelId::GdnComputeGate => f3::atlas_intel_gdn_compute_gate(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_u32(params, 4), p_u32(params, 5),
            ),
            KernelId::SigmoidBf16ToF32 => f3::atlas_intel_sigmoid_bf16_to_f32(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u32(params, 2),
            ),
            KernelId::CausalConv1dUpdateL2norm => f3::atlas_intel_causal_conv1d_update_l2norm(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3), p_u64(params, 4),
                p_u32(params, 5), p_u32(params, 6), p_u32(params, 7), p_u32(params, 8), p_u32(params, 9), p_f32(params, 10),
            ),
            KernelId::CausalConv1dUpdatePrefill => f3::atlas_intel_causal_conv1d_update_prefill(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3), p_u64(params, 4),
                p_u32(params, 5), p_u32(params, 6), p_u32(params, 7), p_u32(params, 8), p_u32(params, 9),
            ),
            // ── Quantize / Dequant ──
            KernelId::Nvfp4GlobalAbsmax => f3::atlas_intel_nvfp4_global_absmax(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u32(params, 2),
            ),
            KernelId::QuantizeBf16ToNvfp4 => f3::atlas_intel_quantize_bf16_to_nvfp4(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_f32(params, 3), p_u32(params, 4), p_u32(params, 5),
            ),
            KernelId::DequantNvfp4ToBf16 => f3::atlas_intel_dequant_nvfp4_to_bf16(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_f32(params, 3), p_u32(params, 4), p_u32(params, 5),
            ),
            KernelId::F32ToBf16Trunc => f3::atlas_intel_f32_to_bf16_trunc(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u32(params, 2),
            ),
            KernelId::QuantizeBf16ToFp8 => f3::atlas_intel_quantize_bf16_to_fp8(
                ctx, p_u64(params, 0), p_u64(params, 1), p_f32(params, 2), p_u32(params, 3),
            ),
            // ── BF16 GEMV / W4A16 GEMM / MoE / GDN Prefill / RoPE / FlashAttn / QSA ──
            KernelId::DenseGemvBf16 => f3::atlas_intel_dense_gemv_bf16(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u32(params, 3), p_u32(params, 4),
            ),
            KernelId::DenseGemvBf16Fp32Out => f3::atlas_intel_dense_gemv_bf16_fp32out(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u32(params, 3), p_u32(params, 4),
            ),
            KernelId::DenseGemvBf16Batch2 => f3::atlas_intel_dense_gemv_bf16_batchm(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), 2, p_u32(params, 3), p_u32(params, 4), p_u32(params, 5),
            ),
            KernelId::DenseGemvBf16Batchm => f3::atlas_intel_dense_gemv_bf16_batchm(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2),
                p_u32(params, 3), p_u32(params, 4), p_u32(params, 5), p_u32(params, 6),
            ),
            KernelId::DenseGemmBf16F32Out => f3::atlas_intel_gemm_bf16_f32out(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2),
                p_u32(params, 3).into(), p_u32(params, 4).into(), p_u32(params, 5).into(),
            ),
            KernelId::W4a16Gemm => f3::atlas_intel_w4a16_gemm(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_f32(params, 3),
                p_u64(params, 4), p_u32(params, 5), p_u32(params, 6), p_u32(params, 7),
            ),
            KernelId::W4a16GemvBatch2 => f3::atlas_intel_w4a16_gemm(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_f32(params, 3),
                p_u64(params, 4), 2, p_u32(params, 5), p_u32(params, 6),
            ),
            KernelId::W4a16GemvBatch3 => f3::atlas_intel_w4a16_gemm(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_f32(params, 3),
                p_u64(params, 4), 3, p_u32(params, 5), p_u32(params, 6),
            ),
            KernelId::W4a16GemvBatchM => f3::atlas_intel_w4a16_gemm(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_f32(params, 3),
                p_u64(params, 4), p_u32(params, 5), p_u32(params, 6), p_u32(params, 7),
            ),
            KernelId::W4a16GemvSiluInput => f3::atlas_intel_w4a16_gemv_silu_input(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_f32(params, 4), p_u64(params, 5), p_u32(params, 6), p_u32(params, 7),
            ),
            KernelId::W4a16GemvDual => f3::atlas_intel_w4a16_gemv_dual(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_f32(params, 3), p_u64(params, 4),
                p_u64(params, 5), p_u64(params, 6), p_f32(params, 7), p_u64(params, 8),
                1, p_u32(params, 9), p_u32(params, 10),
            ),
            KernelId::W4a16GemvDualBatch2 => f3::atlas_intel_w4a16_gemv_dual(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_f32(params, 3), p_u64(params, 4),
                p_u64(params, 5), p_u64(params, 6), p_f32(params, 7), p_u64(params, 8),
                2, p_u32(params, 9), p_u32(params, 10),
            ),
            KernelId::W4a16GemvDualBatch3 => f3::atlas_intel_w4a16_gemv_dual(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_f32(params, 3), p_u64(params, 4),
                p_u64(params, 5), p_u64(params, 6), p_f32(params, 7), p_u64(params, 8),
                3, p_u32(params, 9), p_u32(params, 10),
            ),
            KernelId::W4a16GemvQkvz => f3::atlas_intel_w4a16_gemv_qkvz(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_f32(params, 3), p_u64(params, 4),
                p_u32(params, 5), p_u32(params, 6), p_u32(params, 7), p_u32(params, 8), p_u32(params, 9), p_u32(params, 10),
            ),
            KernelId::W4a16GemvQg => f3::atlas_intel_w4a16_gemv_qg(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_f32(params, 3), p_u64(params, 4),
                1, p_u32(params, 5), p_u32(params, 6), p_u32(params, 7), p_u32(params, 8),
            ),
            KernelId::W4a16GemvQgBatch2 => f3::atlas_intel_w4a16_gemv_qg(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_f32(params, 3), p_u64(params, 4),
                2, p_u32(params, 5), p_u32(params, 6), p_u32(params, 7), p_u32(params, 8),
            ),
            KernelId::W4a16GemvQgBatch3 => f3::atlas_intel_w4a16_gemv_qg(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_f32(params, 3), p_u64(params, 4),
                3, p_u32(params, 5), p_u32(params, 6), p_u32(params, 7), p_u32(params, 8),
            ),
            KernelId::MoeWeightedSumBlend => f3::atlas_intel_moe_weighted_sum_blend(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_u64(params, 4), p_u64(params, 5), p_u32(params, 6), p_u32(params, 7), p_u32(params, 8),
            ),
            KernelId::MoeBatchedBlend => f3::atlas_intel_moe_batched_blend(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_u32(params, 4), p_u32(params, 5),
            ),
            KernelId::MoeSortByExpert => f3::atlas_intel_moe_sort_by_expert(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3), p_u64(params, 4),
                p_u32(params, 5), p_u32(params, 6), p_u32(params, 7),
            ),
            KernelId::MoeUnpermuteReduceIndexed => f3::atlas_intel_moe_unpermute_reduce_indexed(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_u32(params, 4), p_u32(params, 5), p_u32(params, 6),
            ),
            KernelId::MoeW4a16GroupedGemmPtrtable => f3::atlas_intel_moe_w4a16_grouped_gemm_ptrtable(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3), p_u64(params, 4),
                p_u64(params, 5), p_u64(params, 6), p_u32(params, 7), p_u32(params, 8), p_u32(params, 9), 0,
            ),
            KernelId::GdnPrefill => f3::atlas_intel_gdn_prefill(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_u64(params, 4), p_u64(params, 5), p_u64(params, 6),
                p_u32(params, 7), p_u32(params, 8), p_u32(params, 9), p_u32(params, 10),
                p_u32(params, 11), p_u32(params, 12), p_u32(params, 13), p_u32(params, 14), p_u32(params, 15),
            ),
            KernelId::RopeForward => f3::atlas_intel_rope_forward(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2),
                p_u32(params, 3), p_u32(params, 4), p_u32(params, 5),
                p_u32(params, 6), p_u32(params, 7), p_f32(params, 8),
            ),
            KernelId::InfersparkPrefill => f3::atlas_intel_inferspark_prefill(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                grid[2].max(1), p_u32(params, 4), p_u32(params, 5), p_u32(params, 6),
                p_u32(params, 7), p_f32(params, 8), p_u32(params, 9),
                if params.len() > 10 { p_u32(params, 10) } else { 0 },
            ),
            KernelId::InfersparkPrefillPaged => {
                let (causal, inv_sqrt_d, kvl_ptr, qof_ptr, sinks_ptr) = if params.len() >= 19 {
                    (p_u32(params, 13), p_f32(params, 14), p_u64(params, 15), p_u64(params, 16), p_u64(params, 18))
                } else if params.len() >= 16 {
                    (p_u32(params, 13), p_f32(params, 14), 0u64, 0u64, p_u64(params, 15))
                } else if params.len() >= 15 {
                    (p_u32(params, 13), p_f32(params, 14), 0u64, 0u64, 0u64)
                } else {
                    (1u32, p_f32(params, 13), 0u64, 0u64, 0u64)
                };
                f3::atlas_intel_inferspark_prefill_paged(
                    ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3), p_u64(params, 4),
                    p_u32(params, 5), p_u32(params, 6), p_u32(params, 7), p_u32(params, 8), p_u32(params, 9),
                    p_u32(params, 10), p_u32(params, 11), p_u32(params, 12), causal, inv_sqrt_d,
                    kvl_ptr, qof_ptr, sinks_ptr,
                )
            }
            KernelId::QsaSelectTopkRadix => f3::atlas_intel_qsa_select_topk_radix(
                ctx, p_u64(params, 0), p_u64(params, 1), p_i32(params, 2), p_i32(params, 3),
                p_i32(params, 4), p_i32(params, 5), p_i32(params, 6),
            ),
            KernelId::QsaGather => f3::atlas_intel_qsa_gather(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_u64(params, 4), p_u64(params, 5), grid[0].max(1),
                p_u32(params, 6), p_u32(params, 7), p_u32(params, 8),
            ),
            KernelId::QsaQprepRows => f3::atlas_intel_qsa_qprep_rows(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), grid[0].max(1),
                p_u32(params, 3), p_u32(params, 4), p_u32(params, 5), p_u32(params, 6),
                p_u32(params, 7), p_f32(params, 8), p_f32(params, 9),
            ),
            KernelId::QsaScoreRows => f3::atlas_intel_qsa_score_rows(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), grid[0].max(1),
                p_u32(params, 3), p_u32(params, 4), p_u32(params, 5), p_u32(params, 6), p_u32(params, 7),
            ),
            KernelId::QsaScoreRowsExact => f3::atlas_intel_qsa_score_rows(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u32(params, 8),
                p_u32(params, 3), p_u32(params, 4), p_u32(params, 5), p_u32(params, 6), p_u32(params, 7),
            ),
            KernelId::QsaTopkRows => f3::atlas_intel_qsa_topk_rows(
                ctx, p_u64(params, 0), p_u64(params, 1), grid[0].max(1),
                p_u32(params, 2), p_u32(params, 3), p_u32(params, 4), p_u32(params, 5),
            ),
            KernelId::QsaPrefillAttn => f3::atlas_intel_qsa_prefill_attn(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_u64(params, 4), p_u64(params, 5), grid[0].max(1),
                p_u32(params, 6), p_u32(params, 7), p_u32(params, 8), p_u32(params, 9),
                p_u32(params, 10), p_u32(params, 11), p_u32(params, 12), p_f32(params, 13),
            ),
            KernelId::QsaSelectTopkRadixRows => f3::atlas_intel_qsa_select_topk_radix_rows(
                ctx, p_u64(params, 0), p_u64(params, 1), grid[0].max(1),
                p_u32(params, 2), p_u32(params, 3), p_u32(params, 4), p_i32(params, 5), p_i32(params, 6),
            ),
            KernelId::QsaSparseDecodeAttn => f3::atlas_intel_qsa_sparse_decode_attn(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_u64(params, 4), p_u64(params, 5), grid[0].max(1),
                p_u32(params, 6), p_u32(params, 7), p_i32(params, 8), p_i32(params, 9),
                p_u32(params, 10), p_u32(params, 11), p_u32(params, 12), p_u32(params, 13),
                p_f32(params, 14), p_u32(params, 15),
            ),
            KernelId::ArgmaxFp32 => f3::atlas_intel_argmax_fp32(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u32(params, 2),
            ),
            KernelId::MoeGateUpShared
            | KernelId::MoeGateUpSharedBatch2
            | KernelId::MoeGateUpSharedBatch3
            | KernelId::MoeGateUpSharedPrefill => {
                let nt = match id {
                    KernelId::MoeGateUpShared => 1,
                    KernelId::MoeGateUpSharedBatch2 => 2,
                    KernelId::MoeGateUpSharedBatch3 => 3,
                    _ => p_u32(params, 21),
                };
                f3::atlas_intel_moe_expert_gate_up_shared(
                    ctx, p_u64(params, 0),
                    p_u64(params, 1), p_u64(params, 2), p_u64(params, 3), p_u64(params, 4),
                    p_u64(params, 5), p_u64(params, 6), p_u64(params, 7), p_u64(params, 8),
                    p_u64(params, 9),
                    p_u64(params, 10), p_u64(params, 11), p_f32(params, 12), p_u64(params, 13),
                    p_u64(params, 14), p_u64(params, 15), p_f32(params, 16), p_u64(params, 17),
                    p_u32(params, 18), p_u32(params, 19), p_u32(params, 20), nt,
                )
            }
            KernelId::MoeSiluDownShared
            | KernelId::MoeSiluDownSharedBatch2
            | KernelId::MoeSiluDownSharedBatch3
            | KernelId::MoeSiluDownSharedPrefill => {
                let nt = match id {
                    KernelId::MoeSiluDownShared => 1,
                    KernelId::MoeSiluDownSharedBatch2 => 2,
                    KernelId::MoeSiluDownSharedBatch3 => 3,
                    _ => p_u32(params, 16),
                };
                f3::atlas_intel_moe_expert_silu_down_shared(
                    ctx, p_u64(params, 0), p_u64(params, 1),
                    p_u64(params, 2), p_u64(params, 3), p_u64(params, 4), p_u64(params, 5), p_u64(params, 6),
                    p_u64(params, 7), p_u64(params, 8),
                    p_u64(params, 9), p_u64(params, 10), p_f32(params, 11), p_u64(params, 12),
                    p_u32(params, 13), p_u32(params, 14), p_u32(params, 15), nt,
                )
            }
            KernelId::MoeWeightedSumBlendBatch2
            | KernelId::MoeWeightedSumBlendBatch3
            | KernelId::MoeWeightedSumBlendPrefill => {
                let nt = match id {
                    KernelId::MoeWeightedSumBlendBatch2 => 2,
                    KernelId::MoeWeightedSumBlendBatch3 => 3,
                    _ => p_u32(params, 9),
                };
                f3::atlas_intel_moe_weighted_sum_blend_batched(
                    ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2),
                    p_u64(params, 3), p_u64(params, 4), p_u64(params, 5),
                    p_u32(params, 6), p_u32(params, 7), p_u32(params, 8), nt,
                )
            }
            KernelId::W8a16Gemv => f3::atlas_intel_w8a16_gemv_batchm(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                1, p_u32(params, 4), p_u32(params, 5),
            ),
            KernelId::W8a16GemvBatchm => f3::atlas_intel_w8a16_gemv_batchm(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_u32(params, 4), p_u32(params, 5), p_u32(params, 6),
            ),
            KernelId::DenseGemvFp8w => f3::atlas_intel_dense_gemv_fp8w(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_u32(params, 4), p_u32(params, 5),
            ),
            KernelId::DenseGemvFp8wBatchm => {
                let n = p_u32(params, 5);
                let out_stride = if params.len() >= 8 { p_u32(params, 7) } else { n };
                f3::atlas_intel_dense_gemv_fp8w_batchm(
                    ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                    p_u32(params, 4), n, p_u32(params, 6), out_stride,
                )
            }
            KernelId::HcContractStrided => f3::atlas_intel_hc_contract_strided(
                ctx, p_u64(params, 0), p_u64(params, 1), grid[0].max(1),
                p_u32(params, 2), p_u32(params, 3), p_u32(params, 4),
            ),
            KernelId::RopeForwardYarn => f3::atlas_intel_rope_forward_yarn(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2),
                p_u32(params, 3), p_u32(params, 4), p_u32(params, 5),
                p_u32(params, 6), p_u32(params, 7), p_u64(params, 8), p_f32(params, 9),
            ),
            KernelId::Dflash2Conv => f3::atlas_intel_dflash2_grouped_dynamic_causal_conv(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                grid[1].max(1), p_u32(params, 4), p_u32(params, 5), p_u32(params, 6),
                p_u32(params, 7), p_u32(params, 8),
            ),
            KernelId::DflashBatchAnchorAdd => f3::atlas_intel_dflash_batch_anchor_add(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u32(params, 2), p_u32(params, 3), p_u32(params, 4),
            ),
            KernelId::DflashBatchAddDepthBias => f3::atlas_intel_dflash_batch_add_depth_bias(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u32(params, 2), p_u32(params, 3),
                p_u32(params, 4), p_u32(params, 5),
            ),
            KernelId::DflashBatchStoreDepthTokens => f3::atlas_intel_dflash_batch_store_depth_tokens(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u32(params, 2), p_u32(params, 3), p_u32(params, 4),
            ),
            KernelId::TransposeU8 => f3::atlas_intel_transpose_u8(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u32(params, 2), p_u32(params, 3),
            ),
            KernelId::MoeTransposeU8Batched => f3::atlas_intel_moe_transpose_u8_batched(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u32(params, 2), p_u32(params, 3), grid[2],
            ),
            KernelId::QuantizeBf16ToFp8Blockscaled => f3::atlas_intel_quantize_bf16_to_fp8_blockscaled(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u32(params, 3), p_u32(params, 4),
            ),
            KernelId::QuantizeBf16ToFp8Rowwise => f3::atlas_intel_quantize_bf16_to_fp8_rowwise(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u32(params, 3), p_u32(params, 4),
            ),
            KernelId::Dflash2CandidateSelector => f3::atlas_intel_dflash2_candidate_selector(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                p_u64(params, 4), p_u64(params, 5), p_u64(params, 6), grid[0],
                p_u32(params, 7), p_u32(params, 8), p_u32(params, 9), p_u32(params, 10),
                p_u32(params, 11), p_u32(params, 12), p_u32(params, 13), p_u32(params, 14),
                p_u64(params, 15),
            ),
            KernelId::GdnVerifyFusedConvKn => f3::atlas_intel_gdn_verify_fused_conv_kn(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3), p_u64(params, 4),
                p_u32(params, 5), p_u32(params, 6), p_u32(params, 7), p_u32(params, 8), p_u32(params, 9),
                p_u32(params, 10), p_u32(params, 11), p_u32(params, 12), p_f32(params, 13),
            ),
            KernelId::GdnCommit => f3::atlas_intel_gdn_decode_wyn(
                ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3), p_u64(params, 4), p_u64(params, 5),
                0u64, 0u64, 0u32, p_u32(params, 6), 2u32, 1u32,
                p_u32(params, 7), p_u32(params, 8), p_u32(params, 9), p_u32(params, 10),
                p_u32(params, 11), p_u32(params, 12), p_u32(params, 13), 0u32,
            ),
            KernelId::GdnWy5 | KernelId::GdnWy6 | KernelId::GdnWy7 | KernelId::GdnWy8
            | KernelId::GdnWy9 | KernelId::GdnWy10 | KernelId::GdnWy11 | KernelId::GdnWy12
            | KernelId::GdnWy13 | KernelId::GdnWy14 | KernelId::GdnWy15 | KernelId::GdnWy16
            | KernelId::GdnWy5Defer | KernelId::GdnWy6Defer | KernelId::GdnWy7Defer | KernelId::GdnWy8Defer
            | KernelId::GdnWy9Defer | KernelId::GdnWy10Defer | KernelId::GdnWy11Defer | KernelId::GdnWy12Defer
            | KernelId::GdnWy13Defer | KernelId::GdnWy14Defer | KernelId::GdnWy15Defer | KernelId::GdnWy16Defer => {
                let raw_id = id as u32;
                let (n_tok, mode) = if raw_id >= 225 { (raw_id - 220, 1u32) } else { (raw_id - 200, 0u32) };
                f3::atlas_intel_gdn_decode_wyn(
                    ctx, p_u64(params, 0), p_u64(params, 1), p_u64(params, 2), p_u64(params, 3),
                    p_u64(params, 4), p_u64(params, 5), p_u64(params, 6), p_u64(params, 7), p_u32(params, 8),
                    n_tok, mode, p_u32(params, 9), p_u32(params, 10), p_u32(params, 11), p_u32(params, 12),
                    p_u32(params, 13), p_u32(params, 14), p_u32(params, 15), p_u32(params, 16), p_u32(params, 17),
                )
            }
            _ => return None,
        }
    };
    Some(rc)
}
