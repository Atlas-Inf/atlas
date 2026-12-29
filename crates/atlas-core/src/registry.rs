// SPDX-License-Identifier: AGPL-3.0-only

//! Model-scoped CUDA kernel registry — loads kernel blobs once into the
//! process context and caches raw `CUmodule` / `CUfunction` handles.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaStream};
use cudarc::nvrtc::Ptx;

pub use crate::cuda_host::{CudaHost, host, release};
use crate::error::{AtlasError, Result};

mod launch;
pub use launch::mark_pdl;

// Raw CUDA driver API
unsafe extern "C" {
    fn cuModuleLoadData(module: *mut *mut c_void, image: *const c_void) -> i32;
    fn cuModuleUnload(hmod: *mut c_void) -> i32;
    fn cuModuleGetFunction(hfunc: *mut *mut c_void, hmod: *mut c_void, name: *const i8) -> i32;
    fn cuLaunchKernel(
        f: *mut c_void,
        gridDimX: u32,
        gridDimY: u32,
        gridDimZ: u32,
        blockDimX: u32,
        blockDimY: u32,
        blockDimZ: u32,
        sharedMemBytes: u32,
        hStream: *mut c_void,
        kernelParams: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> i32;
    fn cuFuncSetAttribute(hfunc: *mut c_void, attrib: i32, value: i32) -> i32;
    fn cuGetErrorName(error: i32, pStr: *mut *const i8) -> i32;
    fn cuGetErrorString(error: i32, pStr: *mut *const i8) -> i32;
    // Resolve a `__device__` symbol in a loaded CUmodule into a device pointer
    // + size in bytes. Used by drivers that need to read/write device globals
    // (e.g. InnerQ calibration state) without round-tripping through a kernel.
    fn cuModuleGetGlobal_v2(
        dptr: *mut u64,
        bytes: *mut usize,
        hmod: *mut c_void,
        name: *const i8,
    ) -> i32;
    fn cuMemcpyHtoDAsync_v2(dst: u64, src: *const c_void, bytes: usize, stream: u64) -> i32;
    fn cuMemcpyDtoHAsync_v2(dst: *mut c_void, src: u64, bytes: usize, stream: u64) -> i32;
    fn cuStreamSynchronize(stream: u64) -> i32;
}

/// Resolve a CUresult status code into `"<NAME>: <description>"` via
/// cuGetErrorName + cuGetErrorString. Returns "CUDA_UNKNOWN" / "(no message)"
/// if the driver doesn't recognize the code.
pub fn cuda_error_text(status: i32) -> String {
    use std::ffi::CStr;
    let mut name_ptr: *const i8 = std::ptr::null();
    let mut msg_ptr: *const i8 = std::ptr::null();
    let name = unsafe {
        if cuGetErrorName(status, &mut name_ptr) == 0 && !name_ptr.is_null() {
            CStr::from_ptr(name_ptr as *const std::os::raw::c_char)
                .to_string_lossy()
                .into_owned()
        } else {
            "CUDA_UNKNOWN".to_string()
        }
    };
    let msg = unsafe {
        if cuGetErrorString(status, &mut msg_ptr) == 0 && !msg_ptr.is_null() {
            CStr::from_ptr(msg_ptr as *const std::os::raw::c_char)
                .to_string_lossy()
                .into_owned()
        } else {
            "(no message)".to_string()
        }
    };
    format!("{name} ({status}): {msg}")
}

/// `CUDA_ERROR_DEINITIALIZED` — driver `atexit` already tore down the context.
pub const CUDA_ERROR_DEINITIALIZED: i32 = 4;

/// Whether a CUresult means the CUDA context is already gone (4, 201, or 709).
pub fn is_teardown_noop(status: i32) -> bool {
    matches!(status, CUDA_ERROR_DEINITIALIZED | 201 | 709)
}

/// Wrapper for raw CUfunction handle (Send+Sync safe — handles are context-wide).
#[derive(Clone, Copy)]
pub struct RawCudaFunc(pub *mut c_void);
// SAFETY: CUfunction handles remain valid for the lifetime of the owning
// CUcontext; launches synchronize via caller-supplied streams.
unsafe impl Send for RawCudaFunc {}
unsafe impl Sync for RawCudaFunc {}

/// The kernel modules for **one** loaded model (`AtlasRegistry::load`).
/// Dropping the last `Arc` unloads every module.
pub struct AtlasRegistry {
    host: Arc<CudaHost>,
    /// Retained blobs for lazy cudarc `CudaModule` creation when `function()`
    /// is called; production launches use `raw_modules` directly.
    blobs: HashMap<&'static str, Cow<'static, [u8]>>,
    modules: Mutex<HashMap<&'static str, Arc<CudaModule>>>,
    /// Raw CUmodule handles for direct cuLaunchKernel access.
    raw_modules: HashMap<&'static str, *mut c_void>,
}

impl Drop for AtlasRegistry {
    /// Unloads this model's modules. Reached when the last `Arc` handle goes,
    /// which — because there is no global accessor — happens exactly when the
    /// owning run ends.
    fn drop(&mut self) {
        let failures = self.unload_raw();
        if !failures.is_empty() {
            // No `tracing` in atlas-core's dependency budget, and a `Drop` has
            // nowhere to return an error to. `release` below is the path that
            // reports properly; this is the backstop.
            eprintln!(
                "atlas: {} module(s) failed to unload: {}",
                failures.len(),
                failures.join("; ")
            );
        }
    }
}

/// Threads loading kernel modules at registry init.
const MODULE_LOAD_THREADS: usize = 8;

/// One loaded raw `CUmodule` (as a `usize` so it crosses the loader threads).
type LoadedRawBlob = (&'static str, Cow<'static, [u8]>, usize);

fn is_binary_blob(blob: &[u8]) -> bool {
    blob.starts_with(b"\x7fELF")
        || blob.starts_with(b"\x50\xed\x55\xba")
        || blob.starts_with(b"__CLANG_OFFLOAD_BUNDLE__")
        || std::str::from_utf8(&blob[..blob.len().min(64)]).is_err()
}

/// Load one kernel blob through the raw CUDA driver API (`cuModuleLoadData`).
/// Caller must have bound the target context to the current thread.
fn load_raw_blob(name: &'static str, blob: &[u8]) -> Result<*mut c_void> {
    let mut raw_mod: *mut c_void = std::ptr::null_mut();
    let status = if is_binary_blob(blob) {
        // Self-describing binary object (fatbin / ELF / offload bundle).
        unsafe { cuModuleLoadData(&mut raw_mod, blob.as_ptr() as *const c_void) }
    } else {
        // ASCII PTX must arrive NUL-terminated for the driver JIT parser.
        let src_nul = CString::new(blob)
            .map_err(|e| AtlasError::ModuleLoad(format!("{name}: CString: {e}")))?;
        unsafe { cuModuleLoadData(&mut raw_mod, src_nul.as_ptr() as *const c_void) }
    };
    if status != 0 {
        return Err(AtlasError::ModuleLoad(format!(
            "{name}: cuModuleLoadData failed: {}",
            cuda_error_text(status)
        )));
    }
    Ok(raw_mod)
}

/// Lazily load a cudarc `CudaModule` for callers of [`AtlasRegistry::function`].
fn load_cudarc_module(ctx: &Arc<CudaContext>, name: &str, blob: &[u8]) -> Result<Arc<CudaModule>> {
    let ptx = if is_binary_blob(blob) {
        Ptx::from_binary(blob.to_vec())
    } else {
        let src = std::str::from_utf8(blob)
            .map_err(|e| AtlasError::ModuleLoad(format!("{name}: PTX not valid UTF-8: {e}")))?;
        Ptx::from_src(src)
    };
    ctx.load_module(ptx)
        .map_err(|e| AtlasError::ModuleLoad(format!("{name}: {e}")))
}

// SAFETY: Same rationale as `RawCudaFunc`: the `raw_modules` map holds
// CUmodule handles obtained at startup from a single CUcontext. The map is
// populated once during registry init and is read-only from that point on,
// so concurrent reads are race-free at the Rust level. CUDA itself
// serializes kernel launches via the stream the caller supplies — this impl
// only asserts that the *handle metadata* is shareable across threads.
unsafe impl Send for AtlasRegistry {}
unsafe impl Sync for AtlasRegistry {}

impl AtlasRegistry {
    /// Load this model's kernel modules into the process CUDA context.
    ///
    /// Each call produces a fresh, independent module set; nothing is shared
    /// with a previously loaded model except the context and stream.
    pub fn load(
        ordinal: usize,
        kernel_blobs: &[(&'static str, &'static [u8])],
    ) -> Result<Arc<Self>> {
        let blobs: Vec<_> = kernel_blobs
            .iter()
            .map(|(name, blob)| (*name, Cow::Borrowed(*blob)))
            .collect();
        Self::load_cow(ordinal, &blobs)
    }

    /// Load kernel modules from borrowed or owned blobs.
    pub fn load_cow(
        ordinal: usize,
        kernel_blobs: &[(&'static str, Cow<'static, [u8]>)],
    ) -> Result<Arc<Self>> {
        Ok(Arc::new(Self::init(host(ordinal)?, kernel_blobs)?))
    }

    /// The process CUDA context this registry's modules live in.
    pub fn host(&self) -> &Arc<CudaHost> {
        &self.host
    }

    pub fn ctx(&self) -> &Arc<CudaContext> {
        &self.host.ctx
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.host.stream
    }

    /// Module names this registry loaded, for diagnostics.
    pub fn module_names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.raw_modules.keys().copied()
    }

    fn init(
        host: Arc<CudaHost>,
        kernel_blobs: &[(&'static str, Cow<'static, [u8]>)],
    ) -> Result<AtlasRegistry> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let ctx = &host.ctx;
        // Keep the context current on the calling thread (`AtlasCudaBackend::new`
        // reads it back after `init` returns).
        ctx.bind_to_thread()
            .map_err(|e| AtlasError::ModuleLoad(format!("bind context: {e}")))?;

        // Load each blob once via `cuModuleLoadData` across worker threads;
        // cudarc `CudaModule` wrappers are created lazily only if `function()`
        // is called, avoiding duplicate loads and per-blob `Vec<u8>` copies.
        let next = AtomicUsize::new(0);
        let threads = MODULE_LOAD_THREADS.min(kernel_blobs.len()).max(1);
        let mut loaded: Vec<(usize, Result<LoadedRawBlob>)> = std::thread::scope(|s| {
            let workers: Vec<_> = (0..threads)
                .map(|_| {
                    s.spawn(|| {
                        let mut out = Vec::new();
                        if let Err(e) = ctx.bind_to_thread() {
                            next.store(kernel_blobs.len(), Ordering::Relaxed);
                            out.push((
                                0,
                                Err(AtlasError::ModuleLoad(format!("bind context: {e}"))),
                            ));
                            return out;
                        }
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some((name, blob)) = kernel_blobs.get(i) else {
                                break;
                            };
                            let name = *name;
                            let blob = blob.clone();
                            let r = load_raw_blob(name, blob.as_ref());
                            if r.is_err() {
                                next.store(kernel_blobs.len(), Ordering::Relaxed);
                            }
                            out.push((i, r.map(|raw| (name, blob, raw as usize))));
                        }
                        out
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|w| {
                    w.join().unwrap_or_else(|_| {
                        vec![(
                            0,
                            Err(AtlasError::ModuleLoad("module load thread panicked".into())),
                        )]
                    })
                })
                .collect()
        });
        loaded.sort_by_key(|(i, _)| *i);

        let mut blobs = HashMap::with_capacity(kernel_blobs.len());
        let mut raw_modules = HashMap::with_capacity(kernel_blobs.len());
        let mut first_err: Option<AtlasError> = None;
        for (_, item) in loaded {
            match item {
                Ok((name, blob, raw)) => {
                    blobs.insert(name, blob);
                    raw_modules.insert(name, raw as *mut c_void);
                }
                Err(e) if first_err.is_none() => first_err = Some(e),
                Err(_) => {}
            }
        }
        let registry = AtlasRegistry {
            host,
            blobs,
            modules: Mutex::new(HashMap::new()),
            raw_modules,
        };
        if let Some(err) = first_err {
            drop(registry);
            return Err(err);
        }
        Ok(registry)
    }

    /// Look up a cached function handle (cudarc safe API).
    pub fn function(&self, module_name: &str, func_name: &str) -> Result<CudaFunction> {
        let mut guard = self
            .modules
            .lock()
            .map_err(|_| AtlasError::ModuleLoad("module map lock poisoned".into()))?;
        let module = if let Some(m) = guard.get(module_name) {
            m.clone()
        } else {
            let (&key, blob) = self.blobs.get_key_value(module_name).ok_or_else(|| {
                AtlasError::ModuleLoad(format!("Module '{module_name}' not loaded"))
            })?;
            let m = load_cudarc_module(&self.host.ctx, module_name, blob.as_ref())?;
            guard.insert(key, m.clone());
            m
        };
        drop(guard);
        module
            .load_function(func_name)
            .map_err(|e| AtlasError::ModuleLoad(format!("{module_name}::{func_name}: {e}")))
    }

    /// Look up a function handle with OnceLock caching (cudarc safe API).
    pub fn function_cached(
        &self,
        cache: &OnceLock<CudaFunction>,
        module_name: &str,
        func_name: &str,
    ) -> Result<CudaFunction> {
        if let Some(f) = cache.get() {
            return Ok(f.clone());
        }
        let func = self.function(module_name, func_name)?;
        let _ = cache.set(func.clone());
        Ok(func)
    }

    /// Look up a raw CUfunction handle with OnceLock caching.
    /// Uses the raw CUDA driver API — no cudarc struct layout dependency.
    pub fn raw_function_cached(
        &self,
        cache: &OnceLock<RawCudaFunc>,
        module_name: &str,
        func_name: &str,
    ) -> Result<RawCudaFunc> {
        if let Some(f) = cache.get() {
            return Ok(*f);
        }
        let raw_mod = self
            .raw_modules
            .get(module_name)
            .ok_or_else(|| AtlasError::ModuleLoad(format!("Module '{module_name}' not loaded")))?;
        let c_name = CString::new(func_name).map_err(|e| {
            AtlasError::ModuleLoad(format!("{module_name}::{func_name}: CString: {e}"))
        })?;
        let mut func: *mut c_void = std::ptr::null_mut();
        let status =
            // SAFETY: pointer cast handles the platform difference between
            // `c_char = i8` (x86_64) and `c_char = u8` (aarch64); we use
            // `.cast()` rather than `as *const i8` so clippy's
            // `unnecessary_cast` is satisfied on x86_64 builds while the
            // call still type-checks on aarch64 (Atlas's actual GB10 target).
            unsafe { cuModuleGetFunction(&mut func, *raw_mod, c_name.as_ptr().cast()) };
        if status != 0 {
            return Err(AtlasError::ModuleLoad(format!(
                "{module_name}::{func_name}: cuModuleGetFunction failed: {}",
                cuda_error_text(status)
            )));
        }
        let raw = RawCudaFunc(func);
        let _ = cache.set(raw);
        Ok(raw)
    }

    /// Unload every raw module. Idempotent; `Drop` calls it.
    ///
    /// The cudarc-owned `modules` map unloads itself when its `Arc<CudaModule>`s
    /// drop; only the handles obtained through the raw driver API need this.
    pub(crate) fn unload_raw(&mut self) -> Vec<String> {
        let mut failures = Vec::new();
        for (name, raw) in self.raw_modules.drain() {
            // SAFETY: `raw` came from `cuModuleLoadData` in `init` on this
            // process's context, has not been unloaded (the map is drained), and
            // no launch can be in flight — the caller guarantees quiescence.
            let status = unsafe { cuModuleUnload(raw) };
            // A context that is already gone took its modules with it.
            if status != 0 && !is_teardown_noop(status) {
                failures.push(format!("{name}: {}", cuda_error_text(status)));
            }
        }
        failures
    }

    /// Get the raw CUstream handle for Atlas's own stream.
    pub fn raw_stream(&self) -> u64 {
        self.host.stream.cu_stream() as u64
    }

    /// Resolve a `__device__` symbol in a loaded PTX module to its device
    /// pointer + byte length. Required for drivers that read/write device
    /// globals without launching a kernel (e.g. InnerQ calibration state).
    /// `symbol` must be the linker-visible name — C++ namespace symbols are
    /// Itanium-mangled (`_ZN7tq_plus14d_innerq_scaleE`).
    pub fn device_symbol(&self, module_name: &str, symbol: &str) -> Result<(u64, usize)> {
        let raw_mod = self
            .raw_modules
            .get(module_name)
            .ok_or_else(|| AtlasError::ModuleLoad(format!("Module '{module_name}' not loaded")))?;
        let c_sym = CString::new(symbol).map_err(|e| {
            AtlasError::ModuleLoad(format!("{module_name}::{symbol}: CString: {e}"))
        })?;
        let mut dptr: u64 = 0;
        let mut bytes: usize = 0;
        let status =
            unsafe { cuModuleGetGlobal_v2(&mut dptr, &mut bytes, *raw_mod, c_sym.as_ptr().cast()) };
        if status != 0 {
            return Err(AtlasError::ModuleLoad(format!(
                "{module_name}::{symbol}: cuModuleGetGlobal_v2 failed: {}",
                cuda_error_text(status)
            )));
        }
        Ok((dptr, bytes))
    }

    /// Async H2D copy into a previously-resolved device pointer.
    ///
    /// # Safety
    /// Caller must ensure `dst` is a valid device pointer and the bytes
    /// pointed to by `src` outlive the copy (host buffers must persist
    /// until the next sync on `stream`).
    pub unsafe fn copy_h2d_async(
        &self,
        dst: u64,
        src: *const c_void,
        bytes: usize,
        stream: u64,
    ) -> Result<()> {
        let status = unsafe { cuMemcpyHtoDAsync_v2(dst, src, bytes, stream) };
        if status != 0 {
            return Err(AtlasError::KernelLaunch(format!(
                "cuMemcpyHtoDAsync_v2 failed: {}",
                cuda_error_text(status)
            )));
        }
        Ok(())
    }

    /// Async D2H copy from a device pointer. Same lifetime caveats as the
    /// H2D variant.
    ///
    /// # Safety
    /// Caller must keep `dst` alive until `stream` is synchronised.
    pub unsafe fn copy_d2h_async(
        &self,
        dst: *mut c_void,
        src: u64,
        bytes: usize,
        stream: u64,
    ) -> Result<()> {
        let status = unsafe { cuMemcpyDtoHAsync_v2(dst, src, bytes, stream) };
        if status != 0 {
            return Err(AtlasError::KernelLaunch(format!(
                "cuMemcpyDtoHAsync_v2 failed: {}",
                cuda_error_text(status)
            )));
        }
        Ok(())
    }

    /// Block the calling thread until all prior work on `stream` completes.
    pub fn stream_synchronize(&self, stream: u64) -> Result<()> {
        let status = unsafe { cuStreamSynchronize(stream) };
        if status != 0 {
            return Err(AtlasError::KernelLaunch(format!(
                "cuStreamSynchronize failed: {}",
                cuda_error_text(status)
            )));
        }
        Ok(())
    }
}
