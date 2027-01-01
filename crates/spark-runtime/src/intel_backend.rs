// SPDX-License-Identifier: AGPL-3.0-only

//! Intel oneAPI / Level Zero GPU backend for Atlas (Arc Pro B70 / Xe2).
//!
//! Links zero `libcuda` / `libnccl`. Talks to the B70 via `libatlas_intel.so`
//! (AOT `bmg-g31` SYCL + oneMKL kernels over Intel Unified Runtime Level-Zero V2).

use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

use anyhow::{Result, bail};

use crate::gpu::{DevicePtr, GpuBackend, GraphHandle, KernelHandle};
use crate::op_cache::OpCache;

unsafe extern "C" {
    fn atlas_intel_init(
        name_buf: *mut std::ffi::c_char,
        name_cap: usize,
        total_mem_out: *mut u64,
        sm_out: *mut u32,
    ) -> *mut std::ffi::c_void;
    fn atlas_intel_destroy(ctx: *mut std::ffi::c_void);
    fn atlas_intel_register_default_ctx(ctx: *mut std::ffi::c_void);
    fn atlas_intel_alloc(ctx: *mut std::ffi::c_void, bytes: usize) -> u64;
    fn atlas_intel_free(ctx: *mut std::ffi::c_void, ptr: u64);
    fn atlas_intel_h2d(ctx: *mut std::ffi::c_void, src: *const u8, dst: u64, bytes: usize) -> i32;
    fn atlas_intel_d2h(ctx: *mut std::ffi::c_void, src: u64, dst: *mut u8, bytes: usize) -> i32;
    fn atlas_intel_d2d(ctx: *mut std::ffi::c_void, src: u64, dst: u64, bytes: usize) -> i32;
    fn atlas_intel_memset(
        ctx: *mut std::ffi::c_void,
        dst: u64,
        val: u8,
        bytes: usize,
        sync: i32,
    ) -> i32;
    pub(crate) fn atlas_intel_sync(ctx: *mut std::ffi::c_void) -> i32;
    fn atlas_intel_rms_norm_bf16(
        ctx: *mut std::ffi::c_void,
        x_ptr: u64,
        w_ptr: u64,
        out_ptr: u64,
        rows: u32,
        hidden: u32,
        eps: f32,
    ) -> i32;
    fn atlas_intel_w4a16_gemv(
        ctx: *mut std::ffi::c_void,
        a_ptr: u64,
        bp_ptr: u64,
        bs_ptr: u64,
        out_ptr: u64,
        n: u32,
        k: u32,
        scale2: f32,
    ) -> i32;
    fn atlas_intel_gemm_bf16(
        ctx: *mut std::ffi::c_void,
        a_ptr: u64,
        b_ptr: u64,
        c_ptr: u64,
        m: i64,
        n: i64,
        k: i64,
    ) -> i32;
}

/// Production Intel Arc Pro B70 backend implementing [`GpuBackend`].

static GLOBAL_INTEL_CTX: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

/// Whether an [`IntelGpuBackend`] has been initialized in this process.
pub fn is_initialized() -> bool {
    !GLOBAL_INTEL_CTX.load(Ordering::Acquire).is_null()
}

/// Dispatch BF16 GEMM (`C[M,N] = A[M,K] * B[N,K]^T`) via Intel oneMKL XMX.
pub fn global_gemm_bf16(act: u64, weight: u64, out: u64, m: u32, n: u32, k: u32) -> Result<()> {
    let raw = GLOBAL_INTEL_CTX.load(Ordering::Acquire);
    if raw.is_null() {
        bail!("IntelGpuBackend not initialized for oneMKL GEMM");
    }
    let rc = unsafe { atlas_intel_gemm_bf16(raw, act, weight, out, m.into(), n.into(), k.into()) };
    if rc != 0 {
        bail!("atlas_intel_gemm_bf16 failed ({rc}) for M={m} N={n} K={k}");
    }
    Ok(())
}

/// Dispatch non-transposed BF16 GEMM (`C[M,N] = A[M,K] * B[K,N]`) via Intel oneMKL XMX.
pub fn global_gemm_bf16_n(act: u64, weight: u64, out: u64, m: u32, n: u32, k: u32) -> Result<()> {
    let raw = GLOBAL_INTEL_CTX.load(Ordering::Acquire);
    if raw.is_null() {
        bail!("IntelGpuBackend not initialized for oneMKL GEMM");
    }
    let rc = unsafe {
        crate::intel_dispatch::atlas_intel_gemm_bf16_n(
            raw,
            act,
            weight,
            out,
            m.into(),
            n.into(),
            k.into(),
        )
    };
    if rc != 0 {
        bail!("atlas_intel_gemm_bf16_n failed ({rc}) for M={m} N={n} K={k}");
    }
    Ok(())
}

pub struct IntelGpuBackend {
    ctx: *mut std::ffi::c_void,
    device_name: String,
    total_mem: usize,
    xe_cores: u32,
    allocated: AtomicUsize,
    alloc_sizes: std::sync::Mutex<std::collections::HashMap<u64, usize>>,
    op_cache: OpCache,
}

// SAFETY: `AtlasIntelCtx` owns an in-order SYCL Level-Zero V2 queue; operations are
// thread-safe when synchronized via `synchronize()`.
unsafe impl Send for IntelGpuBackend {}
unsafe impl Sync for IntelGpuBackend {}

impl Drop for IntelGpuBackend {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: `self.ctx` was created by `atlas_intel_init` and is dropped once.
            unsafe { atlas_intel_destroy(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}

impl IntelGpuBackend {
    /// Initialize the Intel Level-Zero backend, preferring an Arc Pro B70 (`0xe223`).
    pub fn new() -> Result<Self> {
        let mut name_buf = [0 as std::ffi::c_char; 256];
        let mut total_mem = 0u64;
        let mut sm_count = 0u32;
        // SAFETY: Valid buffers passed to C init shim.
        let ctx = unsafe {
            atlas_intel_init(
                name_buf.as_mut_ptr(),
                name_buf.len(),
                &mut total_mem,
                &mut sm_count,
            )
        };
        if ctx.is_null() {
            bail!("atlas_intel_init failed: no Intel Level-Zero GPU device found");
        }
        // SAFETY: `atlas_intel_init` NUL-terminates `name_buf`.
        let device_name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        GLOBAL_INTEL_CTX.store(ctx, Ordering::Release);
        unsafe { atlas_intel_register_default_ctx(ctx) };
        Ok(Self {
            ctx,
            device_name,
            total_mem: total_mem as usize,
            xe_cores: sm_count,
            allocated: AtomicUsize::new(0),
            alloc_sizes: std::sync::Mutex::new(std::collections::HashMap::new()),
            op_cache: OpCache::new(),
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Launch Atlas offset RMSNorm (`w_eff = 1 + w`) on the B70.
    pub fn rms_norm_bf16(
        &self,
        x: DevicePtr,
        w: DevicePtr,
        out: DevicePtr,
        rows: u32,
        hidden: u32,
        eps: f32,
    ) -> Result<()> {
        // SAFETY: Valid context and device pointers owned by caller.
        let rc = unsafe { atlas_intel_rms_norm_bf16(self.ctx, x.0, w.0, out.0, rows, hidden, eps) };
        if rc != 0 {
            bail!("atlas_intel_rms_norm_bf16 failed: {rc}");
        }
        Ok(())
    }

    /// Launch Atlas NVFP4 W4A16 decode GEMV (`v7`, SLM `s_A`+`s_lut`, 16B loads) on the B70.
    #[allow(clippy::too_many_arguments)]
    pub fn w4a16_gemv(
        &self,
        a: DevicePtr,
        b_packed: DevicePtr,
        b_scale: DevicePtr,
        out: DevicePtr,
        n: u32,
        k: u32,
        scale2: f32,
    ) -> Result<()> {
        // SAFETY: Valid context and device pointers owned by caller.
        let rc = unsafe {
            atlas_intel_w4a16_gemv(self.ctx, a.0, b_packed.0, b_scale.0, out.0, n, k, scale2)
        };
        if rc != 0 {
            bail!("atlas_intel_w4a16_gemv failed: {rc}");
        }
        Ok(())
    }

    /// Launch oneMKL BF16 XMX GEMM (`C[M,N] = A[M,K] * B[K,N]`) on the B70.
    pub fn gemm_bf16(
        &self,
        a: DevicePtr,
        b: DevicePtr,
        c: DevicePtr,
        m: i64,
        n: i64,
        k: i64,
    ) -> Result<()> {
        // SAFETY: Valid context and device pointers owned by caller.
        let rc = unsafe { atlas_intel_gemm_bf16(self.ctx, a.0, b.0, c.0, m, n, k) };
        if rc != 0 {
            bail!("atlas_intel_gemm_bf16 failed: {rc}");
        }
        Ok(())
    }
}

impl GpuBackend for IntelGpuBackend {
    fn alloc(&self, bytes: usize) -> Result<DevicePtr> {
        // SAFETY: Valid context.
        let p = unsafe { atlas_intel_alloc(self.ctx, bytes) };
        if p == 0 {
            bail!("atlas_intel_alloc({bytes}) returned null");
        }
        self.allocated.fetch_add(bytes, Ordering::Relaxed);
        if let Ok(mut sizes) = self.alloc_sizes.lock() {
            sizes.insert(p, bytes);
        }
        Ok(DevicePtr(p))
    }

    fn alloc_managed(&self, bytes: usize) -> Result<DevicePtr> {
        self.alloc(bytes)
    }

    fn free(&self, ptr: DevicePtr) -> Result<()> {
        let bytes = self
            .alloc_sizes
            .lock()
            .ok()
            .and_then(|mut s| s.remove(&ptr.0))
            .unwrap_or(0);
        // SAFETY: Valid pointer allocated by this backend.
        unsafe { atlas_intel_free(self.ctx, ptr.0) };
        self.allocated.fetch_sub(bytes, Ordering::Relaxed);
        Ok(())
    }

    fn copy_h2d(&self, src: &[u8], dst: DevicePtr) -> Result<()> {
        // SAFETY: `src` is valid for `src.len()` bytes; `dst` is device memory.
        let rc = unsafe { atlas_intel_h2d(self.ctx, src.as_ptr(), dst.0, src.len()) };
        if rc == -900 {
            bail!("atlas_intel_h2d STREAM_CAPTURE_UNSUPPORTED (-900)");
        }
        if rc != 0 {
            bail!("atlas_intel_h2d failed: {rc}");
        }
        Ok(())
    }

    fn copy_d2h(&self, src: DevicePtr, dst: &mut [u8]) -> Result<()> {
        // SAFETY: `dst` is valid for `dst.len()` bytes; `src` is device memory.
        let rc = unsafe { atlas_intel_d2h(self.ctx, src.0, dst.as_mut_ptr(), dst.len()) };
        if rc == -900 {
            bail!("atlas_intel_d2h STREAM_CAPTURE_UNSUPPORTED (-900)");
        }
        if rc != 0 {
            bail!("atlas_intel_d2h failed: {rc}");
        }
        Ok(())
    }

    fn copy_d2d(&self, src: DevicePtr, dst: DevicePtr, bytes: usize) -> Result<()> {
        // SAFETY: Valid device pointers.
        let rc = unsafe { atlas_intel_d2d(self.ctx, src.0, dst.0, bytes) };
        if rc != 0 {
            bail!("atlas_intel_d2d failed: {rc}");
        }
        Ok(())
    }

    fn launch(
        &self,
        func: KernelHandle,
        grid: [u32; 3],
        _block: [u32; 3],
        _shared_mem: u32,
        _stream: u64,
        params: &mut [*mut std::ffi::c_void],
    ) -> Result<()> {
        crate::intel_dispatch::dispatch_launch(self.ctx, func, grid, params)
    }

    fn synchronize(&self, _stream: u64) -> Result<()> {
        // SAFETY: Valid context.
        let rc = unsafe { atlas_intel_sync(self.ctx) };
        if rc == -900 {
            bail!("atlas_intel_sync STREAM_CAPTURE_UNSUPPORTED (-900)");
        }
        if rc != 0 {
            bail!("atlas_intel_sync failed: {rc}");
        }
        Ok(())
    }

    fn default_stream(&self) -> u64 {
        0
    }

    #[track_caller]
    fn kernel(&self, module: &str, func_name: &str) -> Result<KernelHandle> {
        let site = std::panic::Location::caller();
        match crate::intel_dispatch::resolve_kernel(module, func_name) {
            Ok(h) => {
                crate::kernel_audit::record(module, func_name, true, site);
                Ok(h)
            }
            Err(e) => {
                crate::kernel_audit::record(module, func_name, false, site);
                Err(e)
            }
        }
    }

    fn op_cache(&self) -> &OpCache {
        &self.op_cache
    }

    fn memset(&self, ptr: DevicePtr, value: u8, bytes: usize) -> Result<()> {
        // SAFETY: Valid device pointer.
        let rc = unsafe { atlas_intel_memset(self.ctx, ptr.0, value, bytes, 1) };
        if rc != 0 {
            bail!("atlas_intel_memset failed: {rc}");
        }
        Ok(())
    }

    fn memset_async(&self, ptr: DevicePtr, value: u8, bytes: usize, _stream: u64) -> Result<()> {
        // SAFETY: Valid device pointer.
        let rc = unsafe { atlas_intel_memset(self.ctx, ptr.0, value, bytes, 0) };
        if rc != 0 {
            bail!("atlas_intel_memset_async failed: {rc}");
        }
        Ok(())
    }

    fn total_memory(&self) -> Result<usize> {
        Ok(self.total_mem)
    }

    fn free_memory(&self) -> Result<usize> {
        Ok(self
            .total_mem
            .saturating_sub(self.allocated.load(Ordering::Relaxed)))
    }

    fn sm_count(&self) -> Result<u32> {
        Ok(self.xe_cores)
    }

    fn begin_capture(&self, _stream: u64) -> Result<()> {
        crate::intel_dispatch::graph_begin_capture(self.ctx)
    }
    fn end_capture(&self, _stream: u64) -> Result<GraphHandle> {
        crate::intel_dispatch::graph_end_capture(self.ctx)
    }
    fn abort_capture_if_active(&self, _stream: u64) {
        crate::intel_dispatch::graph_abort_capture(self.ctx);
    }
    fn launch_graph(&self, graph: GraphHandle, _stream: u64) -> Result<()> {
        crate::intel_dispatch::graph_launch(self.ctx, graph)
    }
    fn destroy_graph(&self, graph: GraphHandle) -> Result<()> {
        crate::intel_dispatch::graph_destroy(graph)
    }
}

#[cfg(test)]
mod tests;
