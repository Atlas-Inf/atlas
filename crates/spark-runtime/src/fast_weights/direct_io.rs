// SPDX-License-Identifier: AGPL-3.0-only

//! Page-aligned O_DIRECT I/O primitives for [`super::FastSafetensorsLoader`].

use anyhow::{Result, bail};
use std::alloc::{Layout, alloc, dealloc};
use std::fs::File;
use std::path::Path;

/// O_DIRECT requires offsets, sizes, and buffers to be aligned to the
/// filesystem block size. 4 KiB is the upper bound on every Linux arch we
/// target and satisfies every fs we've seen.
pub(super) const O_DIRECT_ALIGN: usize = 4096;

/// Heap buffer aligned to [`O_DIRECT_ALIGN`]. `Send` so it can cross a channel
/// from the reader thread to the copier thread.
///
/// `cap` is the allocation; `init` is how much of it has actually been written.
/// The two differ on every short read — the `pread` window is rounded UP to a
/// 4 KiB boundary, so a tensor at the tail of a file routinely leaves the last
/// fragment untouched. Only `init` bytes may ever be observed: a `&[u8]` over
/// uninitialised heap is undefined behaviour in Rust the moment it is formed,
/// regardless of whether anything reads it.
pub(super) struct AlignedBuffer {
    ptr: *mut u8,
    cap: usize,
    /// Bytes written so far, starting at `ptr`. Invariant: `init <= cap`.
    init: usize,
    layout: Layout,
}

// SAFETY: `AlignedBuffer` owns the allocation pointed to by `ptr`; the
// pointer is created by `std::alloc::alloc` with the recorded `layout` and
// is freed in `Drop` with the matching layout. The struct holds no shared
// references and exposes no `&self` API that aliases the buffer, so moving
// it between threads only moves the unique owner of the allocation. We do
// not implement `Sync`: concurrent `&AlignedBuffer` readers are not a
// pattern Atlas uses (each shard is owned by a single reader thread).
unsafe impl Send for AlignedBuffer {}

impl AlignedBuffer {
    pub(super) fn new(cap_bytes: usize) -> Self {
        let cap = cap_bytes.max(1).div_ceil(O_DIRECT_ALIGN) * O_DIRECT_ALIGN;
        let layout = Layout::from_size_align(cap, O_DIRECT_ALIGN).expect("valid layout");
        // SAFETY: `layout` has non-zero size (`cap_bytes.max(1)` rounded up to
        // a 4 KiB multiple), which is `alloc`'s only precondition. The null
        // return is handled immediately below.
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self {
            ptr,
            cap,
            init: 0,
            layout,
        }
    }

    /// The bytes that have actually been written, and only those.
    pub(super) fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is the live allocation from `new` and stays valid for
        // `&self`. The length is `init`, not `cap`: `mark_initialised` only
        // ever advances it over bytes a completed `pread` wrote, so every byte
        // in the returned slice is initialised. `init <= cap` is asserted
        // there, so the slice stays inside the allocation.
        unsafe { std::slice::from_raw_parts(self.ptr, self.init) }
    }

    /// Spare capacity to `pread` into: `[init, cap)`.
    ///
    /// Returns a raw pointer rather than a `&mut [u8]` precisely because the
    /// bytes are uninitialised — handing out a slice would be the same UB this
    /// type exists to avoid.
    pub(super) fn spare_ptr(&mut self) -> *mut u8 {
        // SAFETY: `init <= cap` (invariant), so the offset is in-bounds of the
        // allocation, or one-past-the-end when the buffer is full.
        unsafe { self.ptr.add(self.init) }
    }

    pub(super) fn spare_len(&self) -> usize {
        self.cap - self.init
    }

    /// Record that `n` more bytes at the front of the spare region are now
    /// initialised. Callers must have actually written them.
    pub(super) fn mark_initialised(&mut self, n: usize) {
        self.init += n;
        assert!(
            self.init <= self.cap,
            "AlignedBuffer: read reported {} bytes into a {}-byte allocation",
            self.init,
            self.cap
        );
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `alloc(self.layout)` in `new`, is non-null,
        // and `Drop` runs once — so this is the single matching `dealloc`.
        unsafe { dealloc(self.ptr, self.layout) }
    }
}

#[cfg(target_os = "linux")]
pub(super) fn open_direct(path: &Path) -> std::io::Result<File> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::FromRawFd;
    let cstr = CString::new(path.as_os_str().as_bytes())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    let flags = libc::O_RDONLY | libc::O_DIRECT | libc::O_CLOEXEC;
    // SAFETY: `cstr` is a NUL-terminated C string that outlives the call
    // (`open` copies the path), and `flags` contains no `O_CREAT`, so the
    // variadic `mode` argument is not consulted.
    let fd = unsafe { libc::open(cstr.as_ptr(), flags) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` is a fresh, valid, owned descriptor (the `< 0` case
    // returned above) that nothing else holds, so `File` may take ownership.
    Ok(unsafe { File::from_raw_fd(fd) })
}

#[cfg(not(target_os = "linux"))]
pub(super) fn open_direct(_path: &Path) -> std::io::Result<File> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "O_DIRECT only supported on Linux",
    ))
}

/// The read window for `len` bytes at `abs_offset`: `(window_start,
/// window_len, slice_off)`. With `using_direct` it is widened to the
/// [`O_DIRECT_ALIGN`] boundaries O_DIRECT requires; the bytes asked for start
/// `slice_off` into it.
pub(super) fn aligned_window(
    abs_offset: u64,
    len: usize,
    using_direct: bool,
) -> (u64, usize, usize) {
    if using_direct {
        let ws = abs_offset - (abs_offset % O_DIRECT_ALIGN as u64);
        let unaligned_end = abs_offset + len as u64;
        let aligned_end = unaligned_end.div_ceil(O_DIRECT_ALIGN as u64) * O_DIRECT_ALIGN as u64;
        let wl = (aligned_end - ws) as usize;
        (ws, wl, (abs_offset - ws) as usize)
    } else {
        (abs_offset, len, 0usize)
    }
}

/// `pread` up to `window_len` bytes at `window_start` into `dst`, and return
/// how many arrived. Fewer than `window_len` is accepted at end-of-file (an
/// aligned window rounded past it) as long as the first `need` bytes did.
/// (Linux >= 2.6 delivers that trailing fragment under O_DIRECT on mainstream
/// filesystems.)
///
/// # Safety
/// `dst` must be valid for `window_len` bytes of writes, and `fd` open.
pub(super) unsafe fn pread_window(
    fd: std::os::unix::io::RawFd,
    dst: *mut u8,
    window_start: u64,
    window_len: usize,
    need: usize,
) -> Result<usize> {
    let mut filled = 0usize;
    while filled < window_len {
        // SAFETY: the caller made `dst` valid for `window_len` bytes and
        // `filled < window_len`, so the kernel writes only inside it.
        let ret = unsafe {
            libc::pread(
                fd,
                dst.add(filled) as *mut libc::c_void,
                window_len - filled,
                (window_start + filled as u64) as libc::off_t,
            )
        };
        if ret < 0 {
            let err = std::io::Error::last_os_error();
            // On O_DIRECT, a non-aligned tail at EOF may return EINVAL on
            // some filesystems. Accept the short read as long as we've
            // already covered the tensor's exact range.
            if filled >= need {
                break;
            }
            bail!(
                "pread failed at offset {}: {err}",
                window_start + filled as u64
            );
        }
        if ret == 0 {
            break; // EOF
        }
        filled += ret as usize;
    }
    if filled < need {
        bail!(
            "short read: got {} bytes, need at least {} (window starts at offset {})",
            filled,
            need,
            window_start,
        );
    }
    Ok(filled)
}
