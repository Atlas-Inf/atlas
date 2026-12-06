// SPDX-License-Identifier: AGPL-3.0-only

//! Bounded, read-only paging views for the original Ling FP8 checkpoint.
//!
//! This module owns host-side `MAP_PRIVATE` mappings of the shards named by
//! [`super::DeferredTensor`]. It intentionally exposes immutable byte slices
//! only. No CUDA pointer or lifetime promise is exposed here. A future GPU
//! consumer must retain [`LingPage`] as its explicit mapping owner until the
//! GPU work has completed. The checkpoint files must not be modified or
//! truncated while any returned page is alive.

use super::{DeferredTensor, WeightDtype};
use anyhow::{Context, Result, bail};
#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
use memmap2::{Mmap as ShardMapping, MmapOptions};
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The on-disk byte kind accepted by the Ling paging reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LingPageKind {
    /// Original Ling expert weights, stored as IEEE E4M3 bytes.
    E4M3Weight,
    PackedByte,
    E8M0Scale,
    /// Block scales stored as BF16 bytes.
    Bf16Scale,
    /// Block scales stored as F32 bytes.
    F32Scale,
}

impl LingPageKind {
    fn from_dtype(dtype: WeightDtype) -> Result<Self> {
        match dtype {
            WeightDtype::FP8E4M3 => Ok(Self::E4M3Weight),
            WeightDtype::UInt8 => Ok(Self::PackedByte),
            WeightDtype::FP8E8M0 => Ok(Self::E8M0Scale),
            WeightDtype::BF16 => Ok(Self::Bf16Scale),
            WeightDtype::FP32 => Ok(Self::F32Scale),
            other => {
                bail!("Ling paging accepts only FP8 E4M3 weights or BF16/F32 scales, got {other:?}")
            }
        }
    }

    /// Bytes per element in the original file representation.
    pub fn element_bytes(self) -> usize {
        match self {
            Self::E4M3Weight | Self::PackedByte | Self::E8M0Scale => 1,
            Self::Bf16Scale => 2,
            Self::F32Scale => 4,
        }
    }
}

/// An immutable host view over one validated tensor range.
///
/// The backing shard mapping is deliberately retained via `Arc` by each page.
/// This makes the mapping lifetime explicit for callers that later hand
/// `bytes()` to a GPU operation. This type does not expose a raw pointer or
/// claim that a CUDA operation may outlive the page. The source shard must
/// remain unchanged while this page is alive.
#[derive(Clone)]
pub struct LingPage {
    mapping: Arc<ShardMapping>,
    range: Range<usize>,
    path: Arc<PathBuf>,
    kind: LingPageKind,
}

impl LingPage {
    /// Immutable bytes exactly covering the deferred tensor.
    pub fn bytes(&self) -> &[u8] {
        &self.mapping[self.range.clone()]
    }

    /// Raw address of [`Self::bytes`], valid while this page is retained.
    ///
    /// This is intentionally a host address.  A GPU backend that advertises
    /// pageable host-page-table access may turn it into a device address for
    /// read-only kernels; other backends must reject that operation and use
    /// the ordered staging fallback instead.
    pub fn host_ptr(&self) -> *mut u8 {
        self.bytes().as_ptr() as *mut u8
    }

    /// The validated on-disk representation of this page.
    pub fn kind(&self) -> LingPageKind {
        self.kind
    }

    /// The source shard. The path is retained for diagnostics and ownership
    /// accounting, not as a promise that the file remains externally mutable.
    pub fn path(&self) -> &Path {
        self.path.as_path()
    }

    /// Number of bytes in the page.
    pub fn len(&self) -> usize {
        self.range.len()
    }

    /// Whether the page contains no bytes. Valid Ling tensors are non-empty,
    /// so this is mainly useful to generic callers.
    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }
}

/// A bounded cache of read-only shard mappings for original Ling weights.
///
/// A shard is mapped at most once for the lifetime of the reader. The bound is
/// on the number of whole-shard virtual mappings, rather than on resident
/// pages. Linux still faults only the requested ranges into memory, while the
/// explicit bound prevents an accidental unbounded mapping cache.
///
/// The caller must keep the checkpoint shards immutable for the lifetime of
/// this reader and all [`LingPage`] values it returns.
pub struct LingPagingReader {
    max_mapped_shards: usize,
    mappings: HashMap<PathBuf, Arc<ShardMapping>>,
}

impl LingPagingReader {
    /// Create a reader with a hard cap on distinct shard mappings.
    pub fn new(max_mapped_shards: usize) -> Result<Self> {
        if max_mapped_shards == 0 {
            bail!("Ling paging requires a non-zero shard mapping bound")
        }
        Ok(Self {
            max_mapped_shards,
            mappings: HashMap::new(),
        })
    }

    /// Number of distinct shards mapped so far.
    pub fn mapped_shards(&self) -> usize {
        self.mappings.len()
    }

    /// Maximum number of distinct shard mappings this reader may retain.
    pub fn max_mapped_shards(&self) -> usize {
        self.max_mapped_shards
    }

    /// Validate and expose one deferred Ling tensor as immutable bytes.
    pub fn page(&mut self, tensor: &DeferredTensor) -> Result<LingPage> {
        let kind = LingPageKind::from_dtype(tensor.dtype)?;
        let path = std::fs::canonicalize(&tensor.path)
            .with_context(|| format!("canonicalize Ling shard {}", tensor.path.display()))?;
        let mapping = if let Some(mapping) = self.mappings.get(&path) {
            Arc::clone(mapping)
        } else {
            if self.mappings.len() >= self.max_mapped_shards {
                bail!(
                    "Ling paging shard mapping bound {} reached at {}",
                    self.max_mapped_shards,
                    path.display()
                );
            }
            let mapping = Arc::new(map_private_read_only(&path)?);
            // Validate before caching a newly touched shard. An invalid
            // request must not consume one of the bounded mapping slots.
            let range = checked_range(&mapping, tensor, kind)?;
            self.mappings.insert(path.clone(), Arc::clone(&mapping));
            return Ok(LingPage {
                mapping,
                range,
                path: Arc::new(path),
                kind,
            });
        };
        let range = checked_range(&mapping, tensor, kind)?;
        Ok(LingPage {
            mapping,
            range,
            path: Arc::new(path),
            kind,
        })
    }

    /// Read an original E4M3 expert weight, rejecting scale or other dtypes.
    pub fn e4m3_weight(&mut self, tensor: &DeferredTensor) -> Result<LingPage> {
        let page = self.page(tensor)?;
        if page.kind != LingPageKind::E4M3Weight {
            bail!("Ling tensor is not an original E4M3 expert weight")
        }
        Ok(page)
    }

    /// Read a BF16 block scale, rejecting weights and F32 scales.
    pub fn bf16_scale(&mut self, tensor: &DeferredTensor) -> Result<LingPage> {
        let page = self.page(tensor)?;
        if page.kind != LingPageKind::Bf16Scale {
            bail!("Ling tensor is not a BF16 block scale")
        }
        Ok(page)
    }

    /// Read an F32 block scale, rejecting weights and BF16 scales.
    pub fn f32_scale(&mut self, tensor: &DeferredTensor) -> Result<LingPage> {
        let page = self.page(tensor)?;
        if page.kind != LingPageKind::F32Scale {
            bail!("Ling tensor is not an F32 block scale")
        }
        Ok(page)
    }
}

fn map_private_read_only(path: &Path) -> Result<ShardMapping> {
    let file =
        std::fs::File::open(path).with_context(|| format!("open Ling shard {}", path.display()))?;
    let file_len = file
        .metadata()
        .with_context(|| format!("stat Ling shard {}", path.display()))?
        .len();
    if file_len == 0 {
        bail!("Ling shard {} is empty", path.display())
    }
    let map_len = usize::try_from(file_len).map_err(|_| {
        anyhow::anyhow!(
            "Ling shard {} is too large for this process",
            path.display()
        )
    })?;
    map_shard_file(&file, map_len, path)
}

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
fn map_shard_file(file: &std::fs::File, map_len: usize, path: &Path) -> Result<ShardMapping> {
    // SAFETY: `LingPagingReader`'s public contract requires the checkpoint
    // shards to remain unchanged and untruncated for the lifetime of every
    // returned page. `file` is opened read-only and remains alive for the
    // mapping call. `map_copy_read_only` creates a private, read-only mapping;
    // the returned mapping owns it after this function returns.
    unsafe {
        MmapOptions::new()
            .len(map_len)
            .map_copy_read_only(file)
            .with_context(|| format!("MAP_PRIVATE Ling shard {}", path.display()))
    }
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
struct ShardMapping {
    ptr: *const u8,
    len: usize,
}

// SAFETY: `ShardMapping` owns an immutable read-only `MAP_PRIVATE` mapping of a
// shard that the caller keeps unchanged for the mapping's lifetime.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
unsafe impl Send for ShardMapping {}
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
unsafe impl Sync for ShardMapping {}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
impl std::ops::Deref for ShardMapping {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to a live read-only mapping of `self.len` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
impl Drop for ShardMapping {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` came from a successful `mmap`.
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

#[cfg(any(test, all(target_os = "linux", target_arch = "aarch64")))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ShiftedReservePlan {
    align: usize,
    mapped_len: usize,
    reserve_len: usize,
}

#[cfg(any(test, all(target_os = "linux", target_arch = "aarch64")))]
fn contpte_reserve_plan(map_len: usize, page_size: usize) -> Result<ShiftedReservePlan> {
    if page_size == 0 || !page_size.is_power_of_two() {
        bail!("invalid system page size {page_size}");
    }
    // 2 MiB is a multiple of ARM64 CONT_PTES * page_size across 4 KiB (64 KiB),
    // 16 KiB (2 MiB), and 64 KiB (2 MiB) kernels, and matches 2 MiB PMD THPs.
    let min_align = page_size
        .checked_mul(32)
        .ok_or_else(|| anyhow::anyhow!("contiguous-PTE alignment overflow"))?;
    let align = (2 * 1024 * 1024).max(min_align);
    let mapped_len = map_len
        .checked_add(page_size - 1)
        .map(|n| n & !(page_size - 1))
        .ok_or_else(|| anyhow::anyhow!("Ling shard page rounding overflow"))?;
    let reserve_len = mapped_len
        .checked_add(align)
        .ok_or_else(|| anyhow::anyhow!("Ling shard reserve size overflow"))?;
    Ok(ShiftedReservePlan {
        align,
        mapped_len,
        reserve_len,
    })
}

#[cfg(any(test, all(target_os = "linux", target_arch = "aarch64")))]
fn contpte_shifted_target(guard_addr: usize, align: usize, page_size: usize) -> usize {
    let aligned = (guard_addr + align - 1) & !(align - 1);
    aligned + page_size
}

/// Map a shard `MAP_PRIVATE` with its base shifted by one base page off ARM64
/// contiguous-PTE (`PTE_CONT`) and 2 MiB PMD boundaries.
///
/// On Linux aarch64 with `CONFIG_ARM64_CONTPTE=y` and GB10 hardware ATS,
/// folding 16 contiguous 4 KiB PTEs of a large file folio into a 64 KiB
/// `PTE_CONT` entry lets concurrent GPU ATS faults on subpages `1..15` silently
/// read subpage `0`. Placing `va_base % align == page_size` breaks the
/// `(va >> PAGE_SHIFT) % CONT_PTES == pfn % CONT_PTES` condition for buddy
/// large folios while keeping 4 KiB tensor alignment and zero-copy ATS access.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn map_shard_file(file: &std::fs::File, map_len: usize, path: &Path) -> Result<ShardMapping> {
    use std::os::unix::io::AsRawFd;

    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
    let page_size_raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size = usize::try_from(page_size_raw)
        .map_err(|_| anyhow::anyhow!("invalid system page size {page_size_raw}"))?;
    let plan = contpte_reserve_plan(map_len, page_size)
        .with_context(|| format!("compute shifted VA span for Ling shard {}", path.display()))?;
    // SAFETY: Reserve a private `PROT_NONE` VA span, overlay `[target, target +
    // mapped_len)` strictly inside it with `MAP_FIXED`, and unmap the unused
    // prefix and suffix. `file` is read-only and stays open during `mmap`.
    unsafe {
        let guard = libc::mmap(
            std::ptr::null_mut(),
            plan.reserve_len,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        if guard == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error())
                .with_context(|| format!("reserve VA space for Ling shard {}", path.display()));
        }
        let guard_addr = guard as usize;
        let target = contpte_shifted_target(guard_addr, plan.align, page_size);
        let mapped = libc::mmap(
            target as *mut libc::c_void,
            map_len,
            libc::PROT_READ,
            libc::MAP_PRIVATE | libc::MAP_FIXED,
            file.as_raw_fd(),
            0,
        );
        if mapped == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            libc::munmap(guard, plan.reserve_len);
            return Err(err).with_context(|| format!("MAP_PRIVATE Ling shard {}", path.display()));
        }
        let prefix = target - guard_addr;
        if prefix > 0 {
            libc::munmap(guard, prefix);
        }
        let mapped_end = target + plan.mapped_len;
        let reserve_end = guard_addr + plan.reserve_len;
        if reserve_end > mapped_end {
            libc::munmap(mapped_end as *mut libc::c_void, reserve_end - mapped_end);
        }
        Ok(ShardMapping {
            ptr: mapped as *const u8,
            len: map_len,
        })
    }
}

fn checked_range(
    mapping: &ShardMapping,
    tensor: &DeferredTensor,
    kind: LingPageKind,
) -> Result<Range<usize>> {
    let elements = tensor.shape.iter().try_fold(1usize, |total, dimension| {
        total
            .checked_mul(*dimension)
            .ok_or_else(|| anyhow::anyhow!("Ling tensor shape overflows usize"))
    })?;
    let bytes = elements
        .checked_mul(kind.element_bytes())
        .ok_or_else(|| anyhow::anyhow!("Ling tensor byte length overflows usize"))?;
    let start = usize::try_from(tensor.offset)
        .map_err(|_| anyhow::anyhow!("Ling tensor offset does not fit usize"))?;
    let end = start
        .checked_add(bytes)
        .ok_or_else(|| anyhow::anyhow!("Ling tensor range overflows usize"))?;
    if start > mapping.len() || end > mapping.len() {
        bail!(
            "Ling tensor range {}..{} exceeds shard mapping length {}",
            start,
            end,
            mapping.len()
        )
    }
    Ok(start..end)
}

#[cfg(test)]
#[path = "ling_paging_tests.rs"]
mod tests;
