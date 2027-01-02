// SPDX-License-Identifier: AGPL-3.0-only

//! Wave 2 typed kernel dispatchers (GDN, MoE, Attention, Misc) for Intel B70.

use std::ffi::c_void;

use super::ffi;
use super::{KernelId, p_f32, p_u32, p_u64};

/// Dispatch a Wave 2 kernel ID. Returns `None` if `id` belongs to Wave 1.
pub(crate) unsafe fn dispatch_wave2(
    ctx: *mut c_void,
    id: KernelId,
    grid: [u32; 3],
    params: &[*mut c_void],
) -> Option<i32> {
    let rc = unsafe {
        match id {
            KernelId::CausalConv1dFwd => ffi::atlas_intel_causal_conv1d_fwd(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
            ),
            KernelId::CausalConv1dUpdate => ffi::atlas_intel_causal_conv1d_update(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
                0,
            ),
            KernelId::CausalConv1dUpdateF32 => ffi::atlas_intel_causal_conv1d_update(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
                1,
            ),
            KernelId::GdnDecode => ffi::atlas_intel_gdn_decode(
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
            ),
            KernelId::MoeTopkSoftmax => ffi::atlas_intel_moe_topk_softmax_rows(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                1,
                p_u32(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
            ),
            KernelId::MoeTopkSoftmaxBatched => ffi::atlas_intel_moe_topk_softmax_rows(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                grid[0].max(1),
                p_u32(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
            ),
            KernelId::MoeExpertGemv => ffi::atlas_intel_moe_expert_gemv(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u64(params, 5),
                grid[2].max(1),
                p_u32(params, 6),
                p_u32(params, 7),
                p_u32(params, 8),
                p_u32(params, 9),
            ),
            KernelId::MoeWeightedSum => ffi::atlas_intel_moe_weighted_sum(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u32(params, 3),
                p_u32(params, 4),
            ),
            KernelId::ArgmaxBf16 => ffi::atlas_intel_argmax_bf16_batch(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                1,
                p_u32(params, 2),
                p_u32(params, 2),
            ),
            KernelId::ArgmaxBf16Batch => ffi::atlas_intel_argmax_bf16_batch(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                grid[0].max(1),
                p_u32(params, 2),
                p_u32(params, 3),
            ),
            KernelId::Bf16AddInplace => ffi::atlas_intel_bf16_add_inplace(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u32(params, 2),
            ),
            KernelId::BatchedEmbed => ffi::atlas_intel_batched_embed(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                grid[0].max(1),
                p_u32(params, 3),
            ),
            KernelId::BatchedEmbedFp8Const => ffi::atlas_intel_batched_embed_fp8_const(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_f32(params, 2),
                p_u64(params, 3),
                grid[0].max(1),
                p_u32(params, 4),
            ),
            KernelId::RopeMropeInterleaved => ffi::atlas_intel_rope_mrope_interleaved(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                grid[2].max(1),
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
                p_u32(params, 8),
                p_u32(params, 9),
                p_f32(params, 10),
            ),
            KernelId::ReshapeAndCacheFlash => ffi::atlas_intel_reshape_and_cache_flash(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                grid[0].max(1),
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
                p_u32(params, 8),
                p_u32(params, 9),
            ),
            KernelId::PagedDecodeAttn => {
                let sw = if params.len() > 13 {
                    p_u32(params, 13)
                } else {
                    0
                };
                ffi::atlas_intel_paged_decode_attn(
                    ctx,
                    p_u64(params, 0),
                    p_u64(params, 1),
                    p_u64(params, 2),
                    p_u64(params, 3),
                    p_u64(params, 4),
                    p_u64(params, 5),
                    grid[1].max(1),
                    p_u32(params, 6),
                    p_u32(params, 7),
                    p_u32(params, 8),
                    p_u32(params, 9),
                    p_u32(params, 10),
                    p_f32(params, 11),
                    p_u32(params, 12),
                    sw,
                )
            }
            _ => return None,
        }
    };
    Some(rc)
}
