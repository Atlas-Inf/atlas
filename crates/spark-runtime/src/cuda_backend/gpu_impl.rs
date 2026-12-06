// SPDX-License-Identifier: AGPL-3.0-only

//! `impl GpuBackend for AtlasCudaBackend` — production CUDA backend trait body.
//!
//! ## Safety contract for the `unsafe { cu*(...) }` calls below
//!
//! Every unsafe block in this file wraps a single CUDA Driver API call.
//! The invariants the driver requires are uniform:
//!
//! - **Context bound**: a CUDA primary context for the device is current
//!   on the calling thread. `AtlasCudaBackend::new` binds it once via
//!   `cuCtxSetCurrent`, and we never run on a thread that hasn't been
//!   bound.
//! - **Pointer provenance**: every `DevicePtr` came from a prior
//!   successful `cuMemAlloc_v2` / `cuMemAllocHost_v2` /
//!   `cuMemAllocManaged` and has not yet been freed. `DevicePtr(0)` is
//!   treated as "not allocated" by callers.
//! - **Sizes in bytes**: every `bytes: usize` argument is the exact
//!   byte count of the allocation (callers compute it from typed
//!   sizes); the driver does no bounds-checking.
//! - **Stream / event lifetimes**: handles are owned by `Self` and
//!   freed in `Drop` after `cuStreamSynchronize`, so they outlive every
//!   in-flight launch that captured them.
//! - **`extern "C"` ABI**: matches the cudarc-generated bindings used
//!   in `super::*` imports; see `cudarc` for the full ABI surface.
//!
//! Per-site `// SAFETY:` comments are omitted because the contract is
//! identical for every call. Anything that *deviates* from this
//! contract gets a per-site `// SAFETY:` comment explaining the
//! exception.

use std::ffi::c_void;
use std::sync::OnceLock;

use anyhow::{Result, bail};
use atlas_core::registry::{RawCudaFunc, cuda_error_text};
use cudarc::driver::LaunchConfig;

use super::{
    AtlasCudaBackend, cuMemAlloc_v2, cuMemAllocManaged, cuMemFree_v2, cuMemGetInfo_v2,
    cuMemcpyDtoDAsync_v2, cuMemcpyDtoHAsync_v2, cuStreamSynchronize,
};
use crate::gpu::{DevicePtr, GpuBackend, GraphHandle, HostPitched, KernelHandle};

// The host-side copy helpers live beside this file — see its module doc for
// why they could not stay (a trait `impl` cannot be split, so only the code
// OUTSIDE the block can move, and the PR's merge with main needed it).
use super::host_staging::{d2h_trace_tick, h2d_enqueue, warn_pinned_transient_source};

mod pdl;
use pdl::pdl_kernel;
pub use pdl::{configure_pdl, pdl_enabled};

impl GpuBackend for AtlasCudaBackend {
    fn alloc(&self, bytes: usize) -> Result<DevicePtr> {
        let mut dptr: u64 = 0;
        let status = unsafe { cuMemAlloc_v2(&mut dptr, bytes) };
        if status != 0 {
            let mut free: usize = 0;
            let mut total: usize = 0;
            unsafe { cuMemGetInfo_v2(&mut free, &mut total) };
            bail!(
                "cuMemAlloc_v2 failed: status {status}, requested {bytes} bytes \
                 (device reports {:.1} MB free / {:.1} GB total)",
                free as f64 / (1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        self.record_alloc(DevicePtr(dptr), bytes);
        Ok(DevicePtr(dptr))
    }

    fn alloc_managed(&self, bytes: usize) -> Result<DevicePtr> {
        let mut dptr: u64 = 0;
        const CU_MEM_ATTACH_GLOBAL: u32 = 0x1;
        let status = unsafe { cuMemAllocManaged(&mut dptr, bytes, CU_MEM_ATTACH_GLOBAL) };
        if status != 0 {
            bail!(
                "cuMemAllocManaged failed: status {status}, requested {bytes} bytes. \
                 Check system swap space: swapon --show"
            );
        }
        // Zero bytes: managed memory can sit in swap, so it is owned for the
        // sweep but is not part of the footprint the ledger vouches for.
        self.record_alloc(DevicePtr(dptr), 0);
        Ok(DevicePtr(dptr))
    }

    fn register_slab(&self, base: DevicePtr, bytes: usize) {
        self.slab_regions.lock().push((base.0, bytes as u64));
    }

    fn is_slab_interior(&self, ptr: DevicePtr) -> bool {
        AtlasCudaBackend::is_slab_interior(self, ptr.0)
    }

    fn free(&self, ptr: DevicePtr) -> Result<()> {
        if ptr.is_null() || super::display_carveout::free(ptr) {
            return Ok(());
        }
        // Slab interior: the packing loader carved this pointer out of one
        // shard-level cuMemAlloc, so there is nothing to free here. The slab
        // base is in the ledger and is reclaimed by teardown/sweep.
        if self.is_slab_interior(ptr.0) {
            return Ok(());
        }
        // A real free: if this pointer is a slab base, its region must go —
        // otherwise a later cuMemAlloc inside the stale extent would see its
        // frees silently no-oped.
        self.drop_slab_region(ptr.0);
        // Off the ledger BEFORE the free: an entry that survives a successful
        // free would be double-freed at teardown. On a real failure, restore
        // ownership to the backend ledger so `sweep_unreleased` is the final
        // cleanup backstop even if the sequence-local state is dropped.
        let bytes = self.forget_alloc(ptr);
        let status = unsafe { cuMemFree_v2(ptr.0) };
        // A context that is already being destroyed reports every free as
        // failing, and at process exit that is the normal case, not an error:
        // the driver has reclaimed the allocation by definition. Two other
        // free paths in this crate already consult `is_teardown_noop`; this one
        // did not, so wiring `Model::teardown` into shutdown turned a benign
        // status 4 into `ERROR model teardown reported a failure` on every
        // clean exit — the exact species of false alarm this work set out to
        // remove.
        if status != 0 && !atlas_core::registry::is_teardown_noop(status) {
            self.record_alloc(ptr, bytes.unwrap_or(0));
            bail!(
                "cuMemFree_v2 failed: status {status}, ptr {ptr}; \
                 pointer restored to backend cleanup ledger"
            );
        }
        Ok(())
    }

    fn sweep_unreleased(&self) -> usize {
        AtlasCudaBackend::sweep_unreleased(self)
    }

    fn carveout_capacity(&self) -> usize {
        super::display_carveout::capacity()
    }
    fn alloc_carveout(&self, bytes: usize) -> Result<DevicePtr> {
        super::display_carveout::alloc(bytes)
    }

    fn own_footprint(&self) -> Option<crate::own_footprint::OwnFootprint> {
        // AMD unified memory (SCALE, HIP shim) runs this backend too, but what
        // the counters mean there (device memory outside RSS, pinned host
        // memory in RssShmem) was measured on the NVIDIA GB10 driver only.
        // Until it is measured on AMD, sizing there uses free memory alone.
        if cfg!(atlas_scale) {
            return None;
        }
        Some(AtlasCudaBackend::own_footprint(self))
    }

    fn copy_h2d(&self, src: &[u8], dst: DevicePtr) -> Result<()> {
        AtlasCudaBackend::copy_h2d_impl(self, src, dst)
    }

    fn copy_d2h(&self, src: DevicePtr, dst: &mut [u8]) -> Result<()> {
        d2h_trace_tick();
        AtlasCudaBackend::copy_d2h_impl(self, src, dst)
    }

    fn copy_d2h_on_stream(&self, src: DevicePtr, dst: &mut [u8], stream: u64) -> Result<()> {
        d2h_trace_tick();
        AtlasCudaBackend::copy_d2h_on_stream_impl(self, src, dst, stream)
    }

    fn copy_d2h_async(&self, src: DevicePtr, dst: &mut [u8], stream: u64) -> Result<()> {
        // Deliberately NO cuStreamSynchronize — that is the entire point.
        // `copy_d2h`/`copy_d2h_on_stream` drain the stream inside every call,
        // so a multi-chunk gather pays one full drain per chunk (the SSM spill's
        // 60 chunks × 66 MB measured ~400 ms = ~165 MB/s, vs ~28 ms for the
        // async H2D scatter of the same bytes). The caller MUST issue exactly
        // one `synchronize(stream)` before touching `dst`.
        d2h_trace_tick();
        let status = unsafe {
            cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, src.0, dst.len(), stream)
        };
        if status != 0 {
            bail!("cuMemcpyDtoHAsync_v2 (async) failed: status {status}");
        }
        Ok(())
    }

    fn copy_d2d(&self, src: DevicePtr, dst: DevicePtr, bytes: usize) -> Result<()> {
        AtlasCudaBackend::copy_d2d_impl(self, src, dst, bytes)
    }

    fn launch(
        &self,
        func: KernelHandle,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
        stream: u64,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let raw_func = RawCudaFunc(func.0 as *mut c_void);
        let cfg = LaunchConfig {
            grid_dim: (grid[0], grid[1], grid[2]),
            block_dim: (block[0], block[1], block[2]),
            shared_mem_bytes: shared_mem,
        };
        let registry = self.registry();
        unsafe { registry.launch_on_stream(raw_func, cfg, stream, params) }.map_err(|e| {
            // A launch failure may have destroyed the CUDA context. Probe and
            // latch before the error is flattened into a string and bubbled —
            // see `fault_probe`. This does not change control flow: the caller
            // still receives its error either way.
            super::fault_probe::note_failure("kernel launch", &e.to_string());
            // Name the kernel: under CUDA_LAUNCH_BLOCKING=1 this is the kernel
            // that faulted, and grid/block alone do not identify it.
            anyhow::anyhow!("Kernel launch failed ({}): {e}", kernel_name(raw_func.0))
        })
    }

    fn stream_is_capturing(&self, stream: u64) -> bool {
        // SCALE's libcuda does not export cuStreamIsCapturing; report
        // not-capturing there (gfx1151 telemetry taps then sample eagerly —
        // acceptable for a default-off measurement knob).
        #[cfg(atlas_scale)]
        {
            let _ = stream;
            false
        }
        #[cfg(not(atlas_scale))]
        {
            let mut status: u32 = 0;
            // CU_STREAM_CAPTURE_STATUS_NONE = 0; treat query failure as
            // capturing (conservative: the tap skips its sample).
            let rc = unsafe { super::cuStreamIsCapturing(stream, &mut status) };
            rc != 0 || status != 0
        }
    }

    fn synchronize(&self, stream: u64) -> Result<()> {
        let status = unsafe { cuStreamSynchronize(stream) };
        if status != 0 {
            bail!("cuStreamSynchronize failed: {}", cuda_error_text(status));
        }
        Ok(())
    }

    fn synchronize_device(&self) -> Result<()> {
        let status = unsafe { super::cuCtxSynchronize() };
        if status != 0 {
            bail!("cuCtxSynchronize failed: {}", cuda_error_text(status));
        }
        Ok(())
    }

    fn default_stream(&self) -> u64 {
        self.default_stream
    }

    fn op_cache(&self) -> &crate::op_cache::OpCache {
        &self.op_cache
    }

    fn debug_sync_kernels(&self) -> bool {
        AtlasCudaBackend::debug_sync_kernels(self)
    }

    fn kernel_registry(&self) -> Option<std::sync::Arc<atlas_core::registry::AtlasRegistry>> {
        Some(self.registry().clone())
    }

    #[track_caller]
    fn kernel(&self, module: &str, func_name: &str) -> Result<KernelHandle> {
        // The DISPATCH SITE, not this line: `#[track_caller]` here and on the
        // trait declaration carries the `.kernel(…)` / `try_kernel(…)` caller's
        // `file:line` through, which is the only part of an unresolved-lookup
        // report an operator can act on.
        let site = std::panic::Location::caller();
        // Ephemeral OnceLock — no cross-call caching, but kernel() is only
        // called at model init time. Layers store the returned KernelHandle.
        let cache: OnceLock<RawCudaFunc> = OnceLock::new();
        let registry = self.registry();
        match registry.raw_function_cached(&cache, module, func_name) {
            Ok(raw) => {
                crate::kernel_audit::record(module, func_name, true, site);
                if pdl_kernel(func_name) {
                    atlas_core::registry::mark_pdl(raw);
                }
                Ok(KernelHandle(raw.0 as u64))
            }
            Err(e) => {
                // Optional kernels (try_kernel) land here and fall back silently;
                // the audit makes that visible in the startup kernel table.
                crate::kernel_audit::record(module, func_name, false, site);
                Err(anyhow::anyhow!("Kernel lookup {module}::{func_name}: {e}"))
            }
        }
    }

    fn ships_kernel(&self, module: &str, func_name: &str) -> bool {
        self.registry()
            .raw_function_cached(&OnceLock::new(), module, func_name)
            .is_ok()
    }

    fn copy_h2d_async(&self, src: &[u8], dst: DevicePtr, stream: u64) -> Result<()> {
        h2d_enqueue(src, dst, stream)?;
        // The trait promises the caller may drop `src` right now. From PAGEABLE
        // memory the driver already made that true by staging the bytes before
        // returning. From PAGE-LOCKED memory it did not — the DMA engine reads
        // these pages after the enqueue — so buy the same guarantee with an
        // explicit wait rather than let ~90 call sites that drop their source
        // immediately turn into use-after-frees the day a buffer gets pinned.
        //
        // Costs nothing on the path everything takes today: no Atlas call site
        // reaches here with a pinned source (the ones that own pinned staging
        // use `copy_h2d_async_retained`), so `is_pinned` is a lock-free-ish read
        // of a three-entry table that says "no".
        if crate::pinned_hosts::is_pinned(src) {
            warn_pinned_transient_source();
            let sync = unsafe { cuStreamSynchronize(stream) };
            if sync != 0 {
                bail!(
                    "cuStreamSynchronize after pinned-source H2D failed: {}",
                    cuda_error_text(sync)
                );
            }
        }
        Ok(())
    }

    fn copy_h2d_async_retained(&self, src: &[u8], dst: DevicePtr, stream: u64) -> Result<()> {
        // The caller has promised `src` outlives the next sync on `stream`, so
        // no implicit ordering is added — that is the whole reason this variant
        // exists (a 60-chunk pinned scatter must not pay 60 stream drains).
        h2d_enqueue(src, dst, stream)
    }

    fn host_pitched(&self) -> Option<&dyn HostPitched> {
        Some(self)
    }

    fn copy_d2d_async(
        &self,
        src: DevicePtr,
        dst: DevicePtr,
        bytes: usize,
        stream: u64,
    ) -> Result<()> {
        let status = unsafe { cuMemcpyDtoDAsync_v2(dst.0, src.0, bytes, stream) };
        if status != 0 {
            // See copy_d2d_impl: on 901 the backtrace names the reporter,
            // which bounds where the capture-poisoning op ran.
            tracing::error!(
                "copy_d2d_async failed (status {status}) at:\n{}",
                std::backtrace::Backtrace::force_capture()
            );
            bail!("cuMemcpyDtoDAsync_v2 (copy_d2d_async) failed: status {status}");
        }
        Ok(())
    }

    fn copy_d2d_2d_async(
        &self,
        src: DevicePtr,
        src_pitch: usize,
        dst: DevicePtr,
        dst_pitch: usize,
        width_bytes: usize,
        height: usize,
        stream: u64,
    ) -> Result<()> {
        // NVIDIA and native HIP (strix-hip): one pitched copy
        // (cudaMemcpyDeviceToDevice = 3) on the caller's stream via the cudart
        // runtime — on HIP the cudart→HIP shim maps this to hipMemcpy2DAsync —
        // replacing a per-row copy_d2d_async loop.
        #[cfg(any(not(atlas_scale), atlas_hip))]
        {
            unsafe extern "C" {
                fn cudaMemcpy2DAsync(
                    dst: *mut c_void,
                    dpitch: usize,
                    src: *const c_void,
                    spitch: usize,
                    width: usize,
                    height: usize,
                    kind: i32,
                    stream: u64,
                ) -> i32;
            }
            let status = unsafe {
                cudaMemcpy2DAsync(
                    dst.0 as *mut c_void,
                    dst_pitch,
                    src.0 as *const c_void,
                    src_pitch,
                    width_bytes,
                    height,
                    3,
                    stream,
                )
            };
            if status != 0 {
                bail!("cudaMemcpy2DAsync failed: status {status}");
            }
            Ok(())
        }
        // strix/SCALE (not strix-hip): no cudart runtime linked (SCALE's
        // libcuda is driver-only). Fall back to the per-row driver-API loop
        // this pitched copy replaced — `copy_d2d_async` uses
        // `cuMemcpyDtoDAsync`, which SCALE provides.
        #[cfg(all(atlas_scale, not(atlas_hip)))]
        {
            for row in 0..height {
                let s = DevicePtr(src.0 + (row * src_pitch) as u64);
                let d = DevicePtr(dst.0 + (row * dst_pitch) as u64);
                self.copy_d2d_async(s, d, width_bytes, stream)?;
            }
            Ok(())
        }
    }

    fn begin_capture(&self, stream: u64) -> Result<()> {
        self.begin_capture_cu(stream)
    }
    fn end_capture(&self, stream: u64) -> Result<GraphHandle> {
        self.end_capture_cu(stream)
    }

    fn abort_capture_if_active(&self, stream: u64) {
        self.abort_capture_if_active_cu(stream)
    }

    fn launch_graph(&self, graph: GraphHandle, stream: u64) -> Result<()> {
        self.launch_graph_cu(graph, stream)
    }
    fn destroy_graph(&self, graph: GraphHandle) -> Result<()> {
        self.destroy_graph_cu(graph)
    }
    fn memset(&self, ptr: DevicePtr, value: u8, bytes: usize) -> Result<()> {
        self.memset_cu(ptr, value, bytes)
    }
    fn memset_async(&self, ptr: DevicePtr, value: u8, bytes: usize, stream: u64) -> Result<()> {
        self.memset_async_cu(ptr, value, bytes, stream)
    }
    fn memset_2d_async(
        &self,
        dst: DevicePtr,
        pitch: usize,
        value: u8,
        width: usize,
        height: usize,
        stream: u64,
    ) -> Result<()> {
        self.memset_2d_async_cu(dst, pitch, value, width, height, stream)
    }
    fn memset_32_async(&self, dst: DevicePtr, value: u32, n: usize, stream: u64) -> Result<()> {
        self.memset_32_async_cu(dst, value, n, stream)
    }
    fn total_memory(&self) -> Result<usize> {
        self.total_memory_cu()
    }
    fn free_memory(&self) -> Result<usize> {
        self.free_memory_cu()
    }
    fn sm_count(&self) -> Result<u32> {
        self.sm_count_cu()
    }
    fn create_stream(&self) -> Result<u64> {
        self.create_stream_cu()
    }
    fn create_stream_ahead(&self) -> Result<u64> {
        self.create_stream_ahead_cu()
    }
    fn destroy_stream(&self, stream: u64) -> Result<()> {
        self.destroy_stream_cu(stream)
    }
    fn bind_to_thread(&self) -> Result<()> {
        self.bind_to_thread_cu()
    }
    fn create_event(&self) -> Result<u64> {
        self.create_event_cu()
    }
    fn record_event(&self, event: u64, stream: u64) -> Result<()> {
        self.record_event_cu(event, stream)
    }
    fn stream_wait_event(&self, stream: u64, event: u64) -> Result<()> {
        self.stream_wait_event_cu(stream, event)
    }
    fn event_synchronize(&self, event: u64) -> Result<()> {
        self.event_synchronize_cu(event)
    }
    fn destroy_event(&self, event: u64) -> Result<()> {
        self.destroy_event_cu(event)
    }
    fn event_create(&self) -> Result<u64> {
        self.create_event_cu()
    }
    fn event_record(&self, event: u64, stream: u64) -> Result<()> {
        self.record_event_cu(event, stream)
    }
    fn event_synchronize_on_stream(&self, event: u64, stream: u64) -> Result<()> {
        // Handle 0 = no event (create failed or unsupported): fall back to the
        // full stream sync, which is the behaviour callers had before events.
        if event == 0 {
            let status = unsafe { cuStreamSynchronize(stream) };
            if status != 0 {
                bail!("cuStreamSynchronize failed: {}", cuda_error_text(status));
            }
            return Ok(());
        }
        self.event_synchronize_cu(event)
    }
    fn event_destroy(&self, event: u64) -> Result<()> {
        self.destroy_event_cu(event)
    }
    fn host_ptr_to_device(&self, host: *mut u8) -> Result<DevicePtr> {
        let mut dptr: u64 = 0;
        let status =
            unsafe { super::cuMemHostGetDevicePointer_v2(&mut dptr, host as *mut c_void, 0) };
        if status != 0 {
            bail!("cuMemHostGetDevicePointer_v2 failed: status {status}");
        }
        Ok(DevicePtr(dptr))
    }

    fn pageable_memory_access_uses_host_page_tables(&self) -> Result<bool> {
        // CUDA's CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
        // is stable at 100.  Keep the query here, next to the pointer alias,
        // so every caller gets the backend's actual device capability rather
        // than assuming that a UMA board implies pageable kernel reads.
        let mut device = 0;
        let status = unsafe { super::cuCtxGetDevice(&mut device) };
        if status != 0 {
            bail!("cuCtxGetDevice failed while checking pageable access: status {status}");
        }
        let mut supported = 0;
        let status = unsafe { super::cuDeviceGetAttribute(&mut supported, 100, device) };
        if status != 0 {
            bail!(
                "cuDeviceGetAttribute(PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES) failed: status {status}"
            );
        }
        Ok(supported != 0)
    }

    fn alloc_host_pinned(&self, bytes: usize) -> Result<*mut u8> {
        self.alloc_host_pinned_cu(bytes)
    }
    fn free_host_pinned(&self, ptr: *mut u8, _bytes: usize) -> Result<()> {
        self.free_host_pinned_cu(ptr, _bytes)
    }
}

#[path = "gpu_impl/kernel_name.rs"]
mod kernel_name;
use kernel_name::kernel_name;
