// SPDX-License-Identifier: AGPL-3.0-only

//! Vision tower kernels (`intel_vision.cpp`): names, C ABI and dispatch.

use std::ffi::c_void;

use super::{KernelId, p_f32, p_u32, p_u64};

unsafe extern "C" {
    fn atlas_intel_vision_add_bias(ctx: *mut c_void, c: u64, bias: u64, m: u32, n: u32) -> i32;
    fn atlas_intel_vision_gelu(ctx: *mut c_void, x: u64, n: u32, erf: u32) -> i32;
    fn atlas_intel_vision_layer_norm(
        ctx: *mut c_void,
        src: u64,
        dst: u64,
        w: u64,
        b: u64,
        rows: u32,
        width: u32,
        eps: f32,
    ) -> i32;
    fn atlas_intel_vit_rope_deinterleave(
        ctx: *mut c_void,
        qkv: u64,
        q: u64,
        k: u64,
        vt: u64,
        cos: u64,
        sin: u64,
        seq: u32,
        heads: u32,
        head_dim: u32,
    ) -> i32;
    fn atlas_intel_vit_attention_d72(
        ctx: *mut c_void,
        q: u64,
        k: u64,
        qkv: u64,
        out: u64,
        seq: u32,
        heads: u32,
    ) -> i32;
    fn atlas_intel_vision_spatial_merge(
        ctx: *mut c_void,
        src: u64,
        dst: u64,
        grid_h: u32,
        grid_w: u32,
        width: u32,
        merge: u32,
    ) -> i32;
    fn atlas_intel_minicpmv_window_attention(
        ctx: *mut c_void,
        qkv: u64,
        out: u64,
        windows: u32,
        heads: u32,
        head_dim: u32,
    ) -> i32;
    fn atlas_intel_minicpmv_window_mean(
        ctx: *mut c_void,
        src: u64,
        dst: u64,
        windows: u32,
        width: u32,
    ) -> i32;
}

/// The kernel behind a vision `(module, func_name)`.
pub(super) fn resolve(module: &str, func_name: &str) -> Option<KernelId> {
    Some(match (module, func_name) {
        ("vision_encoder", "vision_add_inplace") => KernelId::Bf16AddInplace,
        ("vision_encoder", "vision_add_bias") => KernelId::VisionAddBias,
        ("vision_encoder", "vision_gelu") => KernelId::VisionGelu,
        ("vision_encoder", "vision_layer_norm_to") => KernelId::VisionLayerNormTo,
        ("vision_encoder", "vit_rope_deinterleave") => KernelId::VitRopeDeinterleave,
        ("vision_encoder", "vit_flash_attention_d72") => KernelId::VitAttentionD72,
        ("vision_encoder", "vision_spatial_merge") => KernelId::VisionSpatialMerge,
        ("minicpmv_vision", "minicpmv_gelu_erf") => KernelId::VisionGeluErf,
        ("minicpmv_vision", "minicpmv_window_attention") => KernelId::MiniCpmWindowAttention,
        ("minicpmv_vision", "minicpmv_window_mean") => KernelId::MiniCpmWindowMean,
        _ => return None,
    })
}

/// Dispatch a vision kernel. Returns `None` if `id` is not one.
pub(super) unsafe fn dispatch(
    ctx: *mut c_void,
    id: KernelId,
    params: &[*mut c_void],
) -> Option<i32> {
    let ptr = |i| unsafe { p_u64(params, i) };
    let int = |i| unsafe { p_u32(params, i) };
    Some(unsafe {
        match id {
            KernelId::VisionAddBias => {
                atlas_intel_vision_add_bias(ctx, ptr(0), ptr(1), int(2), int(3))
            }
            KernelId::VisionGelu => atlas_intel_vision_gelu(ctx, ptr(0), int(1), 0),
            KernelId::VisionGeluErf => atlas_intel_vision_gelu(ctx, ptr(0), int(1), 1),
            KernelId::VisionLayerNormTo => atlas_intel_vision_layer_norm(
                ctx,
                ptr(0),
                ptr(1),
                ptr(2),
                ptr(3),
                int(4),
                int(5),
                p_f32(params, 6),
            ),
            KernelId::VitRopeDeinterleave => atlas_intel_vit_rope_deinterleave(
                ctx,
                ptr(0),
                ptr(1),
                ptr(2),
                ptr(3),
                ptr(4),
                ptr(5),
                int(6),
                int(7),
                int(8),
            ),
            KernelId::VitAttentionD72 => {
                atlas_intel_vit_attention_d72(ctx, ptr(0), ptr(1), ptr(2), ptr(3), int(4), int(5))
            }
            KernelId::VisionSpatialMerge => atlas_intel_vision_spatial_merge(
                ctx,
                ptr(0),
                ptr(1),
                int(2),
                int(3),
                int(4),
                int(5),
            ),
            KernelId::MiniCpmWindowAttention => {
                atlas_intel_minicpmv_window_attention(ctx, ptr(0), ptr(1), int(2), int(3), int(4))
            }
            KernelId::MiniCpmWindowMean => {
                atlas_intel_minicpmv_window_mean(ctx, ptr(0), ptr(1), int(2), int(3))
            }
            _ => return None,
        }
    })
}
