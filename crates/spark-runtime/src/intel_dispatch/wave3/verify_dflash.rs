// SPDX-License-Identifier: AGPL-3.0-only

use std::ffi::c_void;

use crate::intel_dispatch::ffi_w3 as f3;
use crate::intel_dispatch::{KernelId, p_f32, p_u32, p_u64};

pub(super) unsafe fn dispatch_verify_dflash(
    ctx: *mut c_void,
    id: KernelId,
    grid: [u32; 3],
    params: &[*mut c_void],
) -> Option<i32> {
    let rc = unsafe {
        match id {
            KernelId::W8a16Gemv => f3::atlas_intel_w8a16_gemv_batchm(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                1,
                p_u32(params, 4),
                p_u32(params, 5),
            ),
            KernelId::W8a16GemvBatchm => f3::atlas_intel_w8a16_gemv_batchm(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
            ),
            KernelId::DenseGemvFp8w => f3::atlas_intel_dense_gemv_fp8w(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
            ),
            KernelId::DenseGemvFp8wBatchm => {
                let n = p_u32(params, 5);
                let out_stride = if params.len() >= 8 {
                    p_u32(params, 7)
                } else {
                    n
                };
                f3::atlas_intel_dense_gemv_fp8w_batchm(
                    ctx,
                    p_u64(params, 0),
                    p_u64(params, 1),
                    p_u64(params, 2),
                    p_u64(params, 3),
                    p_u32(params, 4),
                    n,
                    p_u32(params, 6),
                    out_stride,
                )
            }
            KernelId::HcContractStrided => f3::atlas_intel_hc_contract_strided(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                grid[0].max(1),
                p_u32(params, 2),
                p_u32(params, 3),
                p_u32(params, 4),
            ),
            KernelId::RopeForwardYarn => f3::atlas_intel_rope_forward_yarn(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u32(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
                p_u64(params, 8),
                p_f32(params, 9),
            ),
            KernelId::Dflash2Conv => f3::atlas_intel_dflash2_grouped_dynamic_causal_conv(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                grid[1].max(1),
                p_u32(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
                p_u32(params, 8),
            ),
            KernelId::DflashBatchAnchorAdd => f3::atlas_intel_dflash_batch_anchor_add(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u32(params, 2),
                p_u32(params, 3),
                p_u32(params, 4),
            ),
            KernelId::DflashBatchAddDepthBias => f3::atlas_intel_dflash_batch_add_depth_bias(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u32(params, 2),
                p_u32(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
            ),
            KernelId::DflashBatchStoreDepthTokens => {
                f3::atlas_intel_dflash_batch_store_depth_tokens(
                    ctx,
                    p_u64(params, 0),
                    p_u64(params, 1),
                    p_u32(params, 2),
                    p_u32(params, 3),
                    p_u32(params, 4),
                )
            }
            KernelId::TransposeU8 => f3::atlas_intel_transpose_u8(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u32(params, 2),
                p_u32(params, 3),
            ),
            KernelId::MoeTransposeU8Batched => f3::atlas_intel_moe_transpose_u8_batched(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u32(params, 2),
                p_u32(params, 3),
                grid[2],
            ),
            KernelId::QuantizeBf16ToFp8Blockscaled => {
                f3::atlas_intel_quantize_bf16_to_fp8_blockscaled(
                    ctx,
                    p_u64(params, 0),
                    p_u64(params, 1),
                    p_u64(params, 2),
                    p_u32(params, 3),
                    p_u32(params, 4),
                )
            }
            KernelId::QuantizeBf16ToFp8Rowwise => f3::atlas_intel_quantize_bf16_to_fp8_rowwise(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u32(params, 3),
                p_u32(params, 4),
            ),
            KernelId::Dflash2CandidateSelector => f3::atlas_intel_dflash2_candidate_selector(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u64(params, 5),
                p_u64(params, 6),
                grid[0],
                p_u32(params, 7),
                p_u32(params, 8),
                p_u32(params, 9),
                p_u32(params, 10),
                p_u32(params, 11),
                p_u32(params, 12),
                p_u32(params, 13),
                p_u32(params, 14),
                p_u64(params, 15),
            ),
            KernelId::GdnVerifyFusedConvKn => f3::atlas_intel_gdn_verify_fused_conv_kn(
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
                p_f32(params, 13),
            ),
            KernelId::GdnCommit => f3::atlas_intel_gdn_decode_wyn(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u64(params, 5),
                0u64,
                0u64,
                0u32,
                p_u32(params, 6),
                2u32,
                1u32,
                p_u32(params, 7),
                p_u32(params, 8),
                p_u32(params, 9),
                p_u32(params, 10),
                p_u32(params, 11),
                p_u32(params, 12),
                p_u32(params, 13),
                0u32,
            ),
            KernelId::GdnWy5
            | KernelId::GdnWy6
            | KernelId::GdnWy7
            | KernelId::GdnWy8
            | KernelId::GdnWy9
            | KernelId::GdnWy10
            | KernelId::GdnWy11
            | KernelId::GdnWy12
            | KernelId::GdnWy13
            | KernelId::GdnWy14
            | KernelId::GdnWy15
            | KernelId::GdnWy16
            | KernelId::GdnWy5Defer
            | KernelId::GdnWy6Defer
            | KernelId::GdnWy7Defer
            | KernelId::GdnWy8Defer
            | KernelId::GdnWy9Defer
            | KernelId::GdnWy10Defer
            | KernelId::GdnWy11Defer
            | KernelId::GdnWy12Defer
            | KernelId::GdnWy13Defer
            | KernelId::GdnWy14Defer
            | KernelId::GdnWy15Defer
            | KernelId::GdnWy16Defer => {
                let raw_id = id as u32;
                let (n_tok, mode) = if raw_id >= 225 {
                    (raw_id - 220, 1u32)
                } else {
                    (raw_id - 200, 0u32)
                };
                f3::atlas_intel_gdn_decode_wyn(
                    ctx,
                    p_u64(params, 0),
                    p_u64(params, 1),
                    p_u64(params, 2),
                    p_u64(params, 3),
                    p_u64(params, 4),
                    p_u64(params, 5),
                    p_u64(params, 6),
                    p_u64(params, 7),
                    p_u32(params, 8),
                    n_tok,
                    mode,
                    p_u32(params, 9),
                    p_u32(params, 10),
                    p_u32(params, 11),
                    p_u32(params, 12),
                    p_u32(params, 13),
                    p_u32(params, 14),
                    p_u32(params, 15),
                    p_u32(params, 16),
                    p_u32(params, 17),
                )
            }
            _ => return None,
        }
    };
    Some(rc)
}
