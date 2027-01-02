// SPDX-License-Identifier: AGPL-3.0-only

//! Wave 3 typed kernel dispatchers for Intel Arc Pro B70.

use std::ffi::c_void;

use super::KernelId;

mod attn_moe;
mod math_ops;
mod quant_gemm;
mod verify_dflash;

/// Dispatch a Wave 3 kernel ID. Returns `None` if `id` belongs to Wave 1 or 2.
pub(crate) unsafe fn dispatch_wave3(
    ctx: *mut c_void,
    id: KernelId,
    grid: [u32; 3],
    params: &[*mut c_void],
) -> Option<i32> {
    if let Some(rc) = unsafe { math_ops::dispatch_math_ops(ctx, id, grid, params) } {
        return Some(rc);
    }
    if let Some(rc) = unsafe { quant_gemm::dispatch_quant_gemm(ctx, id, grid, params) } {
        return Some(rc);
    }
    if let Some(rc) = unsafe { attn_moe::dispatch_attn_moe(ctx, id, grid, params) } {
        return Some(rc);
    }
    unsafe { verify_dflash::dispatch_verify_dflash(ctx, id, grid, params) }
}
