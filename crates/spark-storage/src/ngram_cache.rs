// SPDX-License-Identifier: AGPL-3.0-only

//! NVMe-backed row cache for the n-gram embedding tables.
//!
//! The n-gram tables of the LongCat / Qwen3.8-Flash-Next family are the
//! model's largest tensors by far (31.4 B params on LongCat-Flash-Lite,
//! ~51 B announced for Flash-Next) and simultaneously its *least*
//! bandwidth-hungry: a token touches exactly one row per table — 12 rows,
//! ~3 KB — regardless of sequence length. Pure capacity, near-zero
//! bandwidth, which makes them the best demotion candidate in the model.
//!
//! Design, and why it needs no CUDA kernel change:
//!
//! * The cache is a flat PINNED arena of `slots × row_stride` bytes. On
//!   GB10 pinned host memory is GPU-addressable at the SAME virtual address
//!   ([`ExpertArena`] asserts this), so the arena *is* a
//!   `[slots, dim]` device-side table.
//! * The n-gram row ids are computed HOST-side (they are a pure function of
//!   token ids), so a lookup resolves `row_id -> slot` on the host and hands
//!   the gather kernel the SLOT INDEX in place of the row id. `batched_embed`
//!   / `batched_embed_fp8` then run verbatim against the arena base.
//! * A miss reads the row straight off NVMe into its pinned slot — no
//!   `cuMemcpyHtoD` anywhere on the path.
//!
//! Eviction is CLOCK (second-chance): O(1), no per-hit bookkeeping, and it
//! approximates LRU well for the power-law access pattern these tables have.
//! Rows touched by the CURRENT batch are pinned so a large prefill can never
//! evict a row it is still about to read.
//!
//! O_DIRECT requires 4 KiB-aligned reads, while a row is typically 256 B
//! (FP8, dim 256). Reads are therefore issued as the containing 4 KiB block
//! into a bounce buffer and the row copied out — the block is the disk's
//! minimum transfer anyway, so this costs no extra I/O, only a 256 B host
//! memcpy. Cache capacity stays row-granular, which matters because the
//! hash scatters ids: neighbouring rows in a table are unrelated.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::expert_arena::ExpertArena;

/// O_DIRECT transfer granularity (also `ExpertArena`'s stride requirement).
const BLOCK: usize = 4096;

#[path = "ngram_cache_fault.rs"]
mod fault;

mod aio;
pub use aio::pin_prefetch_core;
mod fault_pool;
mod keepalive;
pub use keepalive::keepalive_from_env;

/// One table's on-NVMe backing file plus its resident row cache.
pub struct NgramRowCache {
    /// Flat pinned, GPU-addressable `[slots, row_stride]` region.
    arena: ExpertArena,
    /// Backing file: row `i` at byte offset `base_offset + i * row_stride`.
    /// `base_offset` lets the cache read STRAIGHT OUT OF A SAFETENSORS SHARD
    /// — a table is already a contiguous row-major blob there, so no repack
    /// or re-save is needed. Because that offset is only 8-byte aligned, a
    /// row may straddle a 4 KiB O_DIRECT block; `fetch_into` handles the seam.
    file: File,
    base_offset: u64,
    /// SEGMENTED tables: one base offset per equal-sized shard.
    ///
    /// LongCat ships each n-gram table as ONE contiguous safetensors tensor,
    /// so `base_offset` alone locates every row. Qwen3.8-Flash-Next splits its
    /// single 320M-row table across 128 shard tensors which are NOT laid out
    /// consecutively in the file — the shards interleave with other weights,
    /// so a global row id needs its shard's own base. `None` keeps the
    /// original single-offset behaviour byte for byte.
    segments: Option<Segments>,
    /// Per-row scale file mirror (FP8 tables), `None` for BF16 tables.
    scales: Option<ScaleCache>,
    row_stride: usize,
    slots: usize,
    rows_total: u64,
    /// row_id -> slot (row ids are < 2^32, enforced at open).
    map: HashMap<u32, u32>,
    /// slot -> resident row id (`u32::MAX` = empty).
    slot_row: Vec<u32>,
    /// CLOCK reference bits.
    refbit: Vec<bool>,
    /// Slots pinned for the batch in flight (never evicted).
    pinned: Vec<bool>,
    /// The pinned slots of the batch in flight, so `end_batch` is O(pins),
    /// never O(slots).
    pinned_list: Vec<u32>,
    hand: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// `ATLAS_PLE_NVME_KEEPALIVE_MS` ticker, `None` when off. See `keepalive`.
    keepalive: Option<keepalive::KeepAlive>,
    /// `ATLAS_PLE_FAULT_POOL=1` workers, built on the first multi-row fault.
    fault_pool: Option<fault_pool::FaultPool>,
    /// Single-thread Linux native AIO reader (used before `fault_pool` when
    /// available so decode/prefill faults spawn zero extra OS threads).
    aio: Option<aio::AioReader>,
    aio_tried: bool,
    /// Cumulative wall time of the fault passes (pass 2 of `resolve_inner`).
    pub fault_us: u64,
    /// Throttle for the periodic residency line (item: observability).
    last_stats_log: std::time::Instant,
}

/// A table split across equal-sized shards at scattered file offsets, which
/// may live in DIFFERENT files.
struct Segments {
    /// Byte offset of each shard's first row, indexed by shard.
    bases: Vec<u64>,
    /// Rows per shard. Every shard but conceivably the last holds exactly
    /// this many; `open_segmented` requires them all equal so the mapping is
    /// a divide rather than a search.
    rows_per: u64,
    /// The distinct backing files, in first-use order. A sharded table is NOT
    /// necessarily confined to one file: the RadixArk NVFP4 conversion of
    /// Qwen3.8-Flash-Next spreads its 128 PLE shards over 10
    /// `model-plefp8-*.safetensors` files, and interleaved rather than in
    /// order (shards 0 and 1 in the first file, shard 2 in the fourth).
    files: Vec<File>,
    /// `shard_file[i]` indexes `files` for shard `i`.
    shard_file: Vec<u32>,
}

/// Dequant scales for an FP8 table, mirrored into a device-visible `[slots]`
/// f32 array indexed by SLOT (parallel to the arena), which is what
/// `batched_embed_fp8` reads.
///
/// `file` is `Some` for a PER-ROW scale file, whose entry for a row is
/// refreshed into the row's slot on every fault. It is `None` for a single
/// PER-TENSOR scale: RadixArk's NVFP4 conversion of Qwen3.8-Flash-Next stores
/// its FP8 PLE table's scale as one BF16 scalar
/// (`ngram_embedding.weight_scale`, shape `[1]`), so every slot holds the same
/// value, written once at open and never touched again.
struct ScaleCache {
    arena: ExpertArena,
    /// Bytes of scale payload per slot (4 for f32, `dim/group` E4M3 for NVFP4).
    stride: usize,
    src: ScaleSrc,
    /// `ATLAS_PLE_SCALES_RESIDENT`: the whole scale table resident in host
    /// RAM, concatenated in shard order. Set only for a segmented src; a
    /// fault memcpys `arena[id * stride..]` instead of a second disk read.
    resident: Option<std::sync::Arc<Vec<u8>>>,
}

/// Where a scale row comes from on a fault.
enum ScaleSrc {
    /// Per-tensor constant, written once (no fault refresh).
    Constant,
    /// One f32 per row in a single file at `id * stride`.
    PerRowFile(File),
    /// Per-shard block-scale rows at scattered offsets — the NVFP4 PLE table's
    /// sibling `shard_i.weight_scale` tensors, mapped by the same
    /// `rows_per`/dedupe logic as the weight shards.
    Segmented(Segments),
}

/// A 4 KiB-aligned host buffer for O_DIRECT reads.
struct AlignedBlock {
    buf: Vec<u8>,
    off: usize,
}

impl AlignedBlock {
    /// Two blocks: a row whose base offset is not 4 KiB-aligned (every row of
    /// a table read in place from a safetensors shard) can straddle one
    /// boundary, and two blocks always cover it since `row_stride <= BLOCK`.
    fn new() -> Self {
        // Over-allocate and take an aligned window (portable, no libc::memalign).
        let buf = vec![0u8; BLOCK * 3];
        let addr = buf.as_ptr() as usize;
        let off = (BLOCK - (addr % BLOCK)) % BLOCK;
        Self { buf, off }
    }
    /// `n` whole blocks of aligned scratch (`n <= 2`).
    fn blocks(&mut self, n: usize) -> &mut [u8] {
        &mut self.buf[self.off..self.off + n * BLOCK]
    }
}

impl NgramRowCache {
    /// Open `path` as the backing store for a table of `rows_total` rows of
    /// `row_stride` bytes, caching `slots` of them in pinned GPU-addressable
    /// memory. `scale_path` supplies the per-row f32 scales of an FP8 table.
    pub fn open(
        path: &Path,
        scale_path: Option<&Path>,
        rows_total: u64,
        row_stride: usize,
        slots: usize,
    ) -> Result<Self> {
        Self::open_at(path, 0, scale_path, rows_total, row_stride, slots)
    }

    /// As [`Self::open`], but the table starts at `base_offset` inside the
    /// file — the safetensors-shard case (`data_offsets[0]` + the header
    /// length), which needs no re-save of the checkpoint.
    #[allow(clippy::too_many_arguments)]
    pub fn open_at(
        path: &Path,
        base_offset: u64,
        scale_path: Option<&Path>,
        rows_total: u64,
        row_stride: usize,
        slots: usize,
    ) -> Result<Self> {
        anyhow::ensure!(
            rows_total <= u32::MAX as u64,
            "NgramRowCache: {rows_total} rows exceed the u32 bookkeeping limit"
        );
        if row_stride == 0 || slots == 0 {
            bail!("NgramRowCache: zero geometry (row_stride={row_stride}, slots={slots})");
        }
        if row_stride > BLOCK {
            bail!(
                "NgramRowCache: row_stride {row_stride} exceeds the {BLOCK}-byte \
                 O_DIRECT block; a row would span more than the two blocks the \
                 seam-handling fetch reads"
            );
        }
        // One flat pinned region: `slots * row_stride` bytes, rounded up to the
        // arena's 4 KiB stride requirement.
        let bytes = slots * row_stride;
        let blocks = bytes.div_ceil(BLOCK);
        let arena =
            ExpertArena::new(1, blocks as u32, BLOCK).context("NgramRowCache: pinned arena")?;
        let file = open_direct(path)?;
        let scales = match scale_path {
            Some(sp) => {
                let sbytes = slots * 4;
                let sblocks = sbytes.div_ceil(BLOCK);
                Some(ScaleCache {
                    arena: ExpertArena::new(1, sblocks as u32, BLOCK)
                        .context("NgramRowCache: scale arena")?,
                    stride: 4,
                    src: ScaleSrc::PerRowFile(open_direct(sp)?),
                    resident: None,
                })
            }
            None => None,
        };
        Ok(Self {
            arena,
            file,
            base_offset,
            segments: None,
            scales,
            row_stride,
            slots,
            rows_total,
            map: HashMap::with_capacity(slots),
            slot_row: vec![u32::MAX; slots],
            refbit: vec![false; slots],
            pinned: vec![false; slots],
            pinned_list: Vec::new(),
            hand: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            keepalive: None,
            fault_pool: None,
            aio: None,
            aio_tried: false,
            fault_us: 0,
            last_stats_log: std::time::Instant::now(),
        })
    }

    /// Start the NVMe keep-awake ticker (see `keepalive`): one 4 KiB read of
    /// a backing file every `period` while a resolve happened within `idle`.
    /// Never touches the cache's rows. Replaces a running ticker.
    pub fn start_keepalive(
        &mut self,
        period: std::time::Duration,
        idle: std::time::Duration,
    ) -> Result<()> {
        let file = match &self.segments {
            Some(seg) => &seg.files[0],
            None => &self.file,
        };
        let file = file
            .try_clone()
            .context("NgramRowCache keepalive: dup backing file")?;
        self.keepalive = Some(keepalive::KeepAlive::spawn(file, period, idle)?);
        Ok(())
    }

    /// Keepalive reads issued so far (0 when the ticker is off).
    pub fn keepalive_reads(&self) -> u64 {
        self.keepalive.as_ref().map_or(0, |k| k.reads())
    }

    /// Device VA of the cache's row table — the `embed_table` argument of the
    /// gather kernels, which then index it by SLOT.
    /// Bytes per row, i.e. `head_dim * element_size`.
    ///
    /// Exposed so a caller can CHECK that the gather kernel it is about to
    /// pick matches the element type the cache was opened for. Those two
    /// facts living apart is what let an F8_E4M3 table be gathered by the
    /// BF16 kernel: silently wrong rows, no error anywhere.
    pub fn row_stride(&self) -> usize {
        self.row_stride
    }

    /// Copy one resident slot's raw bytes. The arena is pinned host memory
    /// that is also GPU-addressable, so this is the row the gather kernel
    /// would read. Used by the EXL3 n-gram trellis host dequant.
    pub fn copy_slot(&self, slot: u32) -> Result<Vec<u8>> {
        // SAFETY: slot < self.slots (checked) and the arena holds
        // slots * row_stride bytes starting at slab 0 slot 0.
        unsafe {
            let base = self.arena.slot_host_ptr(0, 0)?;
            anyhow::ensure!((slot as usize) < self.slots, "slot {slot} out of range");
            Ok(std::slice::from_raw_parts(
                base.add(slot as usize * self.row_stride),
                self.row_stride,
            )
            .to_vec())
        }
    }

    /// A resident slot's raw bytes, for tests that verify the gather returned
    /// the row it claimed. The arena is pinned host memory that is ALSO
    /// GPU-addressable, so a host read here sees exactly what the kernel does.
    #[cfg(test)]
    pub(crate) fn slot_bytes(&self, slot: u32) -> Result<&[u8]> {
        // SAFETY: slot < self.slots (checked) and the arena holds
        // slots * row_stride bytes.
        unsafe {
            let base = self.arena.slot_host_ptr(0, 0)?;
            anyhow::ensure!((slot as usize) < self.slots, "slot {slot} out of range");
            Ok(std::slice::from_raw_parts(
                base.add(slot as usize * self.row_stride),
                self.row_stride,
            ))
        }
    }

    /// The backing file of a flat (non-segmented) table, so a caller can
    /// check it is the file it validated (`ngram_pack::PackedTable`).
    pub(crate) fn backing_file(&self) -> &File {
        &self.file
    }

    pub fn table_dev_va(&self) -> Result<u64> {
        self.arena.slot_dev_va(0, 0)
    }

    /// Device VA of the `[slots]` f32 scale array (FP8 tables only).
    pub fn scale_dev_va(&self) -> Result<Option<u64>> {
        match &self.scales {
            Some(s) => Ok(Some(s.arena.slot_dev_va(0, 0)?)),
            None => Ok(None),
        }
    }

    pub fn stats(&self) -> (u64, u64, u64) {
        (self.hits, self.misses, self.evictions)
    }

    /// Resident slots (map size) and total slots — the "n/N" of the log line.
    pub fn occupancy(&self) -> (usize, usize) {
        (self.map.len(), self.slots)
    }

    /// The periodic observability line: at most once per 30 s while the
    /// cache is being resolved against. Callers: `resolve`/`prefetch`.
    pub(crate) fn maybe_log_stats(&mut self) {
        let dt = self.last_stats_log.elapsed();
        if dt < std::time::Duration::from_secs(30) {
            return;
        }
        self.last_stats_log = std::time::Instant::now();
        let total = self.hits + self.misses;
        let rate = if total > 0 {
            self.hits as f64 * 100.0 / total as f64
        } else {
            0.0
        };
        tracing::info!(
            "NgramRowCache: {}/{} slots resident, {} hits / {} misses ({:.1}% hit),              {} evictions, fault wall {:.1}s cumulative",
            self.map.len(),
            self.slots,
            self.hits,
            self.misses,
            rate,
            self.evictions,
            self.fault_us as f64 / 1e6
        );
    }
}

#[cfg(feature = "cuda")]
pub mod resident;
/// The decide+fault cluster (`resolve`, `prefetch`, `resolve_inner`,
/// `drop_reservations`, `fetch_many`, `end_batch`, `victim`) — split out for
/// the ≤500 LoC cap.
mod resolve;

#[cfg(all(unix, not(target_os = "macos")))]
fn open_direct(path: &Path) -> Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .with_context(|| format!("NgramRowCache: open {} (O_DIRECT)", path.display()))
}

/// macOS has no `O_DIRECT`; `F_NOCACHE` is the nearest equivalent and is set
/// AFTER the open, so this arm opens normally and then asks the kernel not to
/// keep the pages. Best-effort by design: if the fcntl fails the reads are
/// still correct, just cached — and this tier is Linux-only in production, so
/// the arm exists to let the workspace build on an Apple-silicon dev box.
#[cfg(target_os = "macos")]
fn open_direct(path: &Path) -> Result<File> {
    use std::os::unix::io::AsRawFd;
    let file = File::open(path)
        .with_context(|| format!("NgramRowCache: open {} (F_NOCACHE)", path.display()))?;
    unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
    Ok(file)
}

#[cfg(not(unix))]
fn open_direct(path: &Path) -> Result<File> {
    File::open(path).with_context(|| format!("NgramRowCache: open {}", path.display()))
}

/// Segmented (multi-shard, multi-file) tables and per-tensor FP8 scales.
mod segmented;

#[cfg(test)]
#[path = "ngram_cache/scale_tests.rs"]
mod scale_tests;
#[cfg(test)]
mod tests;

impl Drop for NgramRowCache {
    /// One shutdown line: the same stats the periodic line prints.
    fn drop(&mut self) {
        if self.hits + self.misses > 0 {
            tracing::info!(
                "NgramRowCache closed: {} hits / {} misses, {} evictions, fault wall {:.1}s",
                self.hits,
                self.misses,
                self.evictions,
                self.fault_us as f64 / 1e6
            );
        }
    }
}
