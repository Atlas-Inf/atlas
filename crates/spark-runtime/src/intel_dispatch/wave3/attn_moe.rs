// SPDX-License-Identifier: AGPL-3.0-only

use std::ffi::c_void;

use crate::intel_dispatch::ffi_w3 as f3;
use crate::intel_dispatch::{KernelId, p_f32, p_i32, p_u32, p_u64};

pub(super) unsafe fn dispatch_attn_moe(
    ctx: *mut c_void,
    id: KernelId,
    grid: [u32; 3],
    params: &[*mut c_void],
) -> Option<i32> {
    let rc = unsafe {
        match id {
            KernelId::MoeWeightedSumBlend => f3::atlas_intel_moe_weighted_sum_blend(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u64(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
                p_u32(params, 8),
            ),
            KernelId::MoeBatchedBlend => f3::atlas_intel_moe_batched_blend(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
            ),
            KernelId::MoeSortByExpert => f3::atlas_intel_moe_sort_by_expert(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
            ),
            KernelId::MoeUnpermuteReduceIndexed => f3::atlas_intel_moe_unpermute_reduce_indexed(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
            ),
            KernelId::MoeW4a16GroupedGemmPtrtable => {
                f3::atlas_intel_moe_w4a16_grouped_gemm_ptrtable(
                    ctx,
                    p_u64(params, 0),
                    p_u64(params, 1),
                    p_u64(params, 2),
                    p_u64(params, 3),
                    p_u64(params, 4),
                    p_u64(params, 5),
                    p_u64(params, 6),
                    p_u32(params, 7),
                    p_u32(params, 8),
                    p_u32(params, 9),
                    0,
                )
            }
            KernelId::GdnPrefill => f3::atlas_intel_gdn_prefill(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u64(params, 5),
                p_u64(params, 6),
                p_u32(params, 7),
                p_u32(params, 8),
                p_u32(params, 9),
                p_u32(params, 10),
                p_u32(params, 11),
                p_u32(params, 12),
                p_u32(params, 13),
                p_u32(params, 14),
                p_u32(params, 15),
            ),
            KernelId::RopeForward => f3::atlas_intel_rope_forward(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u32(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
                p_f32(params, 8),
            ),
            KernelId::InfersparkPrefill => f3::atlas_intel_inferspark_prefill(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                grid[2].max(1),
                p_u32(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
                p_f32(params, 8),
                p_u32(params, 9),
                if params.len() > 10 {
                    p_u32(params, 10)
                } else {
                    0
                },
            ),
            KernelId::InfersparkPrefillPaged => {
                let (causal, inv_sqrt_d, kvl_ptr, qof_ptr, sinks_ptr) = if params.len() >= 19 {
                    (
                        p_u32(params, 13),
                        p_f32(params, 14),
                        p_u64(params, 15),
                        p_u64(params, 16),
                        p_u64(params, 18),
                    )
                } else if params.len() >= 16 {
                    (
                        p_u32(params, 13),
                        p_f32(params, 14),
                        0u64,
                        0u64,
                        p_u64(params, 15),
                    )
                } else if params.len() >= 15 {
                    (p_u32(params, 13), p_f32(params, 14), 0u64, 0u64, 0u64)
                } else {
                    (1u32, p_f32(params, 13), 0u64, 0u64, 0u64)
                };
                f3::atlas_intel_inferspark_prefill_paged(
                    ctx,
                    p_u64(params, 0),
                    p_u64(params, 1),
                    p_u64(params, 2),
                    p_u64(params, 3),
                    p_u64(params, 4),
                    p_u32(params, 5),
                    p_u32(params, 6),
                    p_u32(params, 7),
                    p_u32(params, 8),
                    p_u32(params, 9),
                    p_u32(params, 10),
                    p_u32(params, 11),
                    p_u32(params, 12),
                    causal,
                    inv_sqrt_d,
                    kvl_ptr,
                    qof_ptr,
                    sinks_ptr,
                )
            }
            KernelId::QsaSelectTopkRadix => f3::atlas_intel_qsa_select_topk_radix(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_i32(params, 2),
                p_i32(params, 3),
                p_i32(params, 4),
                p_i32(params, 5),
                p_i32(params, 6),
            ),
            KernelId::QsaGather => f3::atlas_intel_qsa_gather(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u64(params, 5),
                grid[0].max(1),
                p_u32(params, 6),
                p_u32(params, 7),
                p_u32(params, 8),
            ),
            KernelId::QsaQprepRows => f3::atlas_intel_qsa_qprep_rows(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                grid[0].max(1),
                p_u32(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
                p_f32(params, 8),
                p_f32(params, 9),
            ),
            KernelId::QsaScoreRows => f3::atlas_intel_qsa_score_rows(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                grid[0].max(1),
                p_u32(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
            ),
            KernelId::QsaScoreRowsExact => f3::atlas_intel_qsa_score_rows(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u32(params, 8),
                p_u32(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
            ),
            KernelId::QsaTopkRows => f3::atlas_intel_qsa_topk_rows(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                grid[0].max(1),
                p_u32(params, 2),
                p_u32(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
            ),
            KernelId::QsaPrefillAttn => f3::atlas_intel_qsa_prefill_attn(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u64(params, 5),
                grid[0].max(1),
                p_u32(params, 6),
                p_u32(params, 7),
                p_u32(params, 8),
                p_u32(params, 9),
                p_u32(params, 10),
                p_u32(params, 11),
                p_u32(params, 12),
                p_f32(params, 13),
            ),
            KernelId::QsaSelectTopkRadixRows => f3::atlas_intel_qsa_select_topk_radix_rows(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                grid[0].max(1),
                p_u32(params, 2),
                p_u32(params, 3),
                p_u32(params, 4),
                p_i32(params, 5),
                p_i32(params, 6),
            ),
            KernelId::QsaSparseDecodeAttn => f3::atlas_intel_qsa_sparse_decode_attn(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u64(params, 5),
                grid[0].max(1),
                p_u32(params, 6),
                p_u32(params, 7),
                p_i32(params, 8),
                p_i32(params, 9),
                p_u32(params, 10),
                p_u32(params, 11),
                p_u32(params, 12),
                p_u32(params, 13),
                p_f32(params, 14),
                p_u32(params, 15),
            ),
            KernelId::ArgmaxFp32 => f3::atlas_intel_argmax_fp32(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u32(params, 2),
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
                    ctx,
                    p_u64(params, 0),
                    p_u64(params, 1),
                    p_u64(params, 2),
                    p_u64(params, 3),
                    p_u64(params, 4),
                    p_u64(params, 5),
                    p_u64(params, 6),
                    p_u64(params, 7),
                    p_u64(params, 8),
                    p_u64(params, 9),
                    p_u64(params, 10),
                    p_u64(params, 11),
                    p_f32(params, 12),
                    p_u64(params, 13),
                    p_u64(params, 14),
                    p_u64(params, 15),
                    p_f32(params, 16),
                    p_u64(params, 17),
                    p_u32(params, 18),
                    p_u32(params, 19),
                    p_u32(params, 20),
                    nt,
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
                    ctx,
                    p_u64(params, 0),
                    p_u64(params, 1),
                    p_u64(params, 2),
                    p_u64(params, 3),
                    p_u64(params, 4),
                    p_u64(params, 5),
                    p_u64(params, 6),
                    p_u64(params, 7),
                    p_u64(params, 8),
                    p_u64(params, 9),
                    p_u64(params, 10),
                    p_f32(params, 11),
                    p_u64(params, 12),
                    p_u32(params, 13),
                    p_u32(params, 14),
                    p_u32(params, 15),
                    nt,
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
                    ctx,
                    p_u64(params, 0),
                    p_u64(params, 1),
                    p_u64(params, 2),
                    p_u64(params, 3),
                    p_u64(params, 4),
                    p_u64(params, 5),
                    p_u32(params, 6),
                    p_u32(params, 7),
                    p_u32(params, 8),
                    nt,
                )
            }
            _ => return None,
        }
    };
    Some(rc)
}
