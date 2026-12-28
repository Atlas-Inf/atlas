// SPDX-License-Identifier: AGPL-3.0-only

//! The GB10 display carveout as device memory (see `crate::gpu::carveout`).
//!
//! `spark display-carveout` passes an RM object fd in
//! [`carveout::FD_ENV`]. The first [`alloc`] imports it with the CUDA VMM
//! API, maps it once for the life of the process, and zeroes it (it still
//! holds whatever the previous borrower wrote). That happens at KV
//! allocation, after the KV budget is measured, so the mapping never counts
//! as this process's footprint in that measurement.
//!
//! The launcher allocates it GPU-cacheable, so it behaves like `cuMemAlloc`
//! memory: on spark03 a 4 MiB region re-read runs at 1,759 against
//! 1,762 GB/s and a dependent load takes 156 against 156 ns. (The earlier
//! memory-list export was L2-uncached: 266 GB/s and 408 ns.)

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;
use parking_lot::Mutex;

use crate::gpu::DevicePtr;
use crate::gpu::carveout::{self, CarveoutArena};

static ARENA: Mutex<Option<CarveoutArena>> = Mutex::new(None);
/// Bytes by which NVML's per-process device memory counter jumped when the
/// display carveout was imported and mapped (0 if NVML excludes it).
static NVML_MAPPED_BYTES: AtomicUsize = AtomicUsize::new(0);

/// The fd and size from the environment, checked once: `None` without a
/// carveout, or when the fd is not open in this process (a child that only
/// inherited the environment).
fn exported() -> Option<(i32, usize)> {
    static EXPORTED: OnceLock<Option<(i32, usize)>> = OnceLock::new();
    *EXPORTED.get_or_init(|| match carveout::from_env() {
        Ok(Some((fd, size))) if fd_open(fd) => Some((fd, size)),
        Ok(Some((fd, _))) => {
            tracing::warn!(
                "{} names fd {fd}, which is not open; no carveout",
                carveout::FD_ENV
            );
            None
        }
        Ok(None) => None,
        Err(e) => {
            tracing::error!("display carveout environment: {e:#}; no carveout");
            None
        }
    })
}

/// Whether `fd` is open in this process. The carveout is a GB10 (Linux RM)
/// object, so on other platforms no fd ever names one.
#[cfg(unix)]
fn fd_open(fd: i32) -> bool {
    unsafe { libc::fcntl(fd, libc::F_GETFD) >= 0 }
}

#[cfg(not(unix))]
fn fd_open(_fd: i32) -> bool {
    false
}

pub(super) fn capacity() -> usize {
    if cfg!(atlas_scale) {
        return 0;
    }
    let total = exported().map_or(0, |(_, size)| size);
    if total == 0 {
        return 0;
    }
    let used = ARENA.lock().as_ref().map_or(0, CarveoutArena::used);
    total.saturating_sub(used)
}

/// Driver-accounted bytes added by mapping the display carveout, so
/// [`super::AtlasCudaBackend::own_footprint`] does not charge it against the
/// system-RAM budget when weight buffers use the carveout before KV sizing.
pub(super) fn nvml_mapped_bytes() -> usize {
    NVML_MAPPED_BYTES.load(Ordering::Relaxed)
}

pub(super) fn alloc(bytes: usize) -> Result<DevicePtr> {
    let mut arena = ARENA.lock();
    if arena.is_none() {
        *arena = Some(map()?);
    }
    let arena = arena.as_mut().expect("mapped above");
    Ok(DevicePtr(arena.alloc(bytes)?))
}

/// Releases `ptr` if it is a carveout piece.
pub(super) fn free(ptr: DevicePtr) -> bool {
    ARENA.lock().as_mut().is_some_and(|a| a.free(ptr.0))
}

#[cfg(atlas_scale)]
fn map() -> Result<CarveoutArena> {
    anyhow::bail!("the display carveout is GB10-only")
}

#[cfg(not(atlas_scale))]
fn map() -> Result<CarveoutArena> {
    use anyhow::{Context, bail};
    use std::ffi::c_void;

    const HANDLE_TYPE_POSIX_FD: u32 = 1;
    const LOCATION_DEVICE: u32 = 1;
    const ACCESS_READ_WRITE: u32 = 3;
    /// `CUmemAccessDesc`.
    #[repr(C)]
    struct AccessDesc {
        location_type: u32,
        location_id: i32,
        flags: u32,
    }
    unsafe extern "C" {
        fn cuMemImportFromShareableHandle(handle: *mut u64, os: *mut c_void, kind: u32) -> i32;
        fn cuMemAddressReserve(ptr: *mut u64, size: usize, align: usize, addr: u64, f: u64) -> i32;
        fn cuMemMap(ptr: u64, size: usize, offset: usize, handle: u64, flags: u64) -> i32;
        fn cuMemRelease(handle: u64) -> i32;
        fn cuMemSetAccess(ptr: u64, size: usize, desc: *const AccessDesc, count: usize) -> i32;
    }
    let check = |status: i32, what: &str| -> Result<()> {
        if status != 0 {
            bail!(
                "display carveout {what}: {}",
                atlas_core::registry::cuda_error_text(status)
            );
        }
        Ok(())
    };

    let (fd, size) = exported().context("no display carveout was exported to this process")?;
    #[cfg(unix)]
    let nvml_before = super::nvml::process_device_bytes();
    let mut device = 0i32;
    check(unsafe { super::cuCtxGetDevice(&mut device) }, "device")?;
    let mut handle = 0u64;
    // The fd is a plain integer handle for this call, not a pointer.
    let os_handle = fd as isize as *mut c_void;
    check(
        unsafe { cuMemImportFromShareableHandle(&mut handle, os_handle, HANDLE_TYPE_POSIX_FD) },
        "import",
    )?;
    // The import holds its own reference; the fd is no longer needed.
    #[cfg(unix)]
    unsafe {
        libc::close(fd)
    };
    let mut va = 0u64;
    check(
        unsafe { cuMemAddressReserve(&mut va, size, 2 << 20, 0, 0) },
        "address reserve",
    )?;
    check(unsafe { cuMemMap(va, size, 0, handle, 0) }, "map")?;
    // The mapping keeps the memory alive; drop the handle's reference.
    check(unsafe { cuMemRelease(handle) }, "release handle")?;
    let access = AccessDesc {
        location_type: LOCATION_DEVICE,
        location_id: device,
        flags: ACCESS_READ_WRITE,
    };
    check(
        unsafe { cuMemSetAccess(va, size, &access, 1) },
        "set access",
    )?;
    check(unsafe { super::cuMemsetD8Async(va, 0, size, 0) }, "zero")?;
    check(unsafe { super::cuStreamSynchronize(0) }, "zero sync")?;
    #[cfg(unix)]
    let nvml_delta = {
        let after = super::nvml::process_device_bytes();
        let delta = after
            .zip(nvml_before)
            .map_or(0, |(a, b)| a.saturating_sub(b).min(size));
        NVML_MAPPED_BYTES.store(delta, Ordering::Relaxed);
        delta
    };
    #[cfg(not(unix))]
    let nvml_delta = 0usize;
    tracing::info!(
        "Display carveout: {} MiB mapped at 0x{va:x} (driver accounting +{} MiB)",
        size >> 20,
        nvml_delta >> 20,
    );
    Ok(CarveoutArena::new(va, size))
}
