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
mod tests {
    use super::*;
    use half::bf16;
    use std::time::Instant;

    fn as_bytes<T>(s: &[T]) -> &[u8] {
        // SAFETY: POD slice cast for H2D copy.
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
    }
    fn as_bytes_mut<T>(s: &mut [T]) -> &mut [u8] {
        // SAFETY: POD slice cast for D2H copy.
        unsafe {
            std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(s))
        }
    }

    #[test]
    fn intel_b70_rms_norm_and_w4a16_gemv_parity() -> Result<()> {
        let gpu = IntelGpuBackend::new()?;
        println!(
            "Atlas IntelGpuBackend initialized: {} ({:.2} GiB, {} CUs)",
            gpu.device_name(),
            gpu.total_memory()? as f64 / (1024.0 * 1024.0 * 1024.0),
            gpu.sm_count()?
        );

        // 1. RMSNorm parity (Qwen4 H=2048, 8 rows)
        let (rows, hidden, eps) = (8usize, 2048usize, 1e-6f32);
        let hx: Vec<bf16> = (0..rows * hidden)
            .map(|i| bf16::from_f32((i as f32 * 0.013).sin() * 1.5))
            .collect();
        let hw: Vec<bf16> = (0..hidden)
            .map(|i| bf16::from_f32((i as f32 * 0.021).cos() * 0.2))
            .collect();
        let mut hout = vec![bf16::ZERO; rows * hidden];

        let dx = gpu.alloc(rows * hidden * 2)?;
        let dw = gpu.alloc(hidden * 2)?;
        let dout = gpu.alloc(rows * hidden * 2)?;
        gpu.copy_h2d(as_bytes(&hx), dx)?;
        gpu.copy_h2d(as_bytes(&hw), dw)?;
        gpu.rms_norm_bf16(dx, dw, dout, rows as u32, hidden as u32, eps)?;
        gpu.synchronize(0)?;
        gpu.copy_d2h(dout, as_bytes_mut(&mut hout))?;

        let mut max_ulp = 0i32;
        for r in 0..rows {
            let ss: f64 = (0..hidden)
                .map(|i| {
                    let v = hx[r * hidden + i].to_f32() as f64;
                    v * v
                })
                .sum();
            let inv = 1.0f32 / ((ss / hidden as f64) as f32 + eps).sqrt();
            for i in 0..hidden {
                let ref_b =
                    bf16::from_f32(hx[r * hidden + i].to_f32() * inv * (1.0 + hw[i].to_f32()));
                let ulp = (hout[r * hidden + i].to_bits() as i32 - ref_b.to_bits() as i32).abs();
                max_ulp = max_ulp.max(ulp);
            }
        }
        println!("Rust IntelGpuBackend RMSNorm (8x2048): max_bf16_ulp={max_ulp}");
        assert!(max_ulp <= 2, "RMSNorm parity failed: max_ulp={max_ulp}");
        gpu.free(dx)?;
        gpu.free(dw)?;
        gpu.free(dout)?;

        // 2. NVFP4 W4A16 GEMV parity + bandwidth (Qwen4 QKVZ 8192x2048 & LM_HEAD 248320x2048)
        const LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for &(label, n, k, iters) in &[
            ("QKVZ 8192x2048", 8192usize, 2048usize, 200usize),
            ("LM_HEAD 248320x2048", 248320usize, 2048usize, 40usize),
        ] {
            let ha: Vec<bf16> = (0..k)
                .map(|i| bf16::from_f32((i as f32 * 0.017).sin() * 0.5))
                .collect();
            let hbp: Vec<u8> = (0..n * (k / 2))
                .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) & 0xFF) as u8)
                .collect();
            let hbs = vec![0x38u8; n * (k / 16)]; // FP8 E4M3 1.0
            let scale2 = 0.25f32;

            let da = gpu.alloc(k * 2)?;
            let dbp = gpu.alloc(hbp.len())?;
            let dbs = gpu.alloc(hbs.len())?;
            let do_buf = gpu.alloc(n * 2)?;
            gpu.copy_h2d(as_bytes(&ha), da)?;
            gpu.copy_h2d(&hbp, dbp)?;
            gpu.copy_h2d(&hbs, dbs)?;

            for _ in 0..5 {
                gpu.w4a16_gemv(da, dbp, dbs, do_buf, n as u32, k as u32, scale2)?;
            }
            gpu.synchronize(0)?;
            let t0 = Instant::now();
            for _ in 0..iters {
                gpu.w4a16_gemv(da, dbp, dbs, do_buf, n as u32, k as u32, scale2)?;
            }
            gpu.synchronize(0)?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let bytes = (hbp.len() + hbs.len() + k * 2 + n * 2) as f64;
            let gbps = bytes / (us * 1e3);

            let mut gout = vec![bf16::ZERO; 16];
            gpu.copy_d2h(do_buf, as_bytes_mut(&mut gout))?;
            let mut g_ulp = 0i32;
            for r in 0..16 {
                let mut acc = 0.0f64;
                for g in 0..(k / 16) {
                    let mut gs = 0.0f64;
                    for j in 0..8 {
                        let b = hbp[r * (k / 2) + g * 8 + j];
                        gs += ha[g * 16 + 2 * j].to_f32() as f64 * LUT[(b & 15) as usize] as f64;
                        gs +=
                            ha[g * 16 + 2 * j + 1].to_f32() as f64 * LUT[(b >> 4) as usize] as f64;
                    }
                    acc += gs * scale2 as f64;
                }
                let ref_b = bf16::from_f32(acc as f32);
                g_ulp = g_ulp.max((gout[r].to_bits() as i32 - ref_b.to_bits() as i32).abs());
            }
            println!(
                "Rust IntelGpuBackend W4A16 {label}: {us:.1} us | {gbps:.1} GB/s ({:.0}% of 608) | max_ulp={g_ulp}",
                100.0 * gbps / 608.0
            );
            assert!(g_ulp <= 2, "W4A16 GEMV parity failed: max_ulp={g_ulp}");
            gpu.free(da)?;
            gpu.free(dbp)?;
            gpu.free(dbs)?;
            gpu.free(do_buf)?;
        }
        Ok(())
    }
}
