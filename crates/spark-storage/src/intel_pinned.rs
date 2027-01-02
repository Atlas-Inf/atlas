// SPDX-License-Identifier: AGPL-3.0-only

//! Zero-copy page-locked USM host buffer (`sycl::aligned_alloc_host(4096, ...)`)
//! for Intel Arc Pro B70. Host VA equals GPU VA so `NgramRowCache` / `ExpertArena`
//! can land POSIX `pread` rows straight into GPU-readable memory with zero bounce.

use std::ffi::c_void;

use anyhow::{Result, bail};

unsafe extern "C" {
    fn atlas_intel_malloc_host(bytes: usize) -> *mut c_void;
    fn atlas_intel_free_host(ptr: *mut c_void);
}

pub struct PinnedBuffer {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

// SAFETY: USM host allocation is a flat process-wide virtual address range.
unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    pub fn new(bytes: usize) -> Result<Self> {
        let ptr = unsafe { atlas_intel_malloc_host(bytes) };
        if ptr.is_null() {
            bail!(
                "atlas_intel_malloc_host({bytes}) returned null (is IntelGpuBackend initialized?)"
            );
        }
        Ok(Self { ptr, bytes })
    }

    pub fn device_ptr(&self) -> Result<u64> {
        Ok(self.ptr as u64)
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { atlas_intel_free_host(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
