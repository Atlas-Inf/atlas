// SPDX-License-Identifier: AGPL-3.0-only

//! Stream-scoped L2 persisting cache window via the CUDA driver API.
//!
//! Raises `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` monotonically on the context (only
//! outside graph capture) and attaches or clears `CUaccessPolicyWindow` on the
//! given stream. Best-effort: hardware or driver shims without L2 persistence
//! leave the call as a no-op so model execution never fails on unsupported GPUs.

#[cfg(not(atlas_scale))]
use std::ffi::c_void;
#[cfg(not(atlas_scale))]
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::gpu::DevicePtr;

/// `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` (CUDA 11+ driver API).
#[cfg(not(atlas_scale))]
const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: u32 = 6;
/// `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`.
#[cfg(not(atlas_scale))]
const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: u32 = 1;
/// `CU_ACCESS_PROPERTY_NORMAL` / `CU_ACCESS_PROPERTY_PERSISTING`.
/// Misses MUST stay `NORMAL` (not `STREAMING`) so non-pinned weight tiles
/// (`W2` across M-tiles) keep sharing the remaining normal L2 partition.
#[cfg(not(atlas_scale))]
const CU_ACCESS_PROPERTY_NORMAL: u32 = 0;
#[cfg(not(atlas_scale))]
const CU_ACCESS_PROPERTY_PERSISTING: u32 = 2;
/// GB10 safe persisting L2 partition ceiling (13 MiB; >=14 MiB hits a 3.6x L2 cliff
/// across non-persisting kernels in the same CUDA context).
#[cfg(not(atlas_scale))]
const MAX_PERSIST_BYTES: usize = 13 * 1024 * 1024;

#[cfg(not(atlas_scale))]
static CURRENT_LIMIT: AtomicUsize = AtomicUsize::new(0);

#[cfg(not(atlas_scale))]
#[repr(C)]
struct CuStreamAttrAccessPolicy {
    base_ptr: *mut c_void,
    num_bytes: usize,
    hit_ratio: f32,
    hit_prop: u32,
    miss_prop: u32,
    _pad: [u32; 9],
}

#[cfg(not(atlas_scale))]
unsafe extern "C" {
    fn cuCtxSetLimit(limit: u32, value: usize) -> i32;
    fn cuStreamSetAttribute(hStream: u64, attr: u32, value: *const c_void) -> i32;
}

/// Set (when `bytes > 0`) or clear (when `bytes == 0`) a persisting L2 window
/// on `stream`. Ignored while `capturing` is true.
pub(super) fn set_window(stream: u64, ptr: DevicePtr, bytes: usize, capturing: bool) {
    #[cfg(atlas_scale)]
    {
        let _ = (stream, ptr, bytes, capturing);
    }
    #[cfg(not(atlas_scale))]
    {
        if capturing {
            return;
        }
        let want = bytes.min(MAX_PERSIST_BYTES);
        if want > 0 {
            let cur = CURRENT_LIMIT.load(Ordering::Relaxed);
            if want > cur {
                // Best-effort: driver returns non-zero on GPUs without L2 pinning.
                let rc = unsafe { cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, want) };
                if rc != 0 {
                    return;
                }
                CURRENT_LIMIT.fetch_max(want, Ordering::Relaxed);
            }
        }
        let win_bytes = bytes.min(18 * 1024 * 1024);
        let attr = CuStreamAttrAccessPolicy {
            base_ptr: if want > 0 {
                ptr.0 as *mut c_void
            } else {
                std::ptr::null_mut()
            },
            num_bytes: win_bytes,
            hit_ratio: if want > 0 && win_bytes > 0 {
                (want as f32 / win_bytes as f32).min(1.0)
            } else {
                0.0
            },
            hit_prop: CU_ACCESS_PROPERTY_PERSISTING,
            miss_prop: CU_ACCESS_PROPERTY_NORMAL,
            _pad: [0u32; 9],
        };
        unsafe {
            let _ = cuStreamSetAttribute(
                stream,
                CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                (&attr as *const CuStreamAttrAccessPolicy).cast::<c_void>(),
            );
        }
    }
}
