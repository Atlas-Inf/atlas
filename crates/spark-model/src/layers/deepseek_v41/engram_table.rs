// SPDX-License-Identifier: AGPL-3.0-only

//! An Engram layer's table where it sits, on disk: 384 million rows, of
//! which a token reads 24. The rows a token's n-grams hash to are faulted
//! into a pinned row cache, whose memory the GPU reads in place, and the
//! lookup is handed their slots.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{SyncSender, TryRecvError, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use atlas_core::config::DeepseekV41Engram;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::{WeightDtype, WeightStore};
use spark_storage::NgramRowCache;

use super::engram::{ENGRAM_DIM, ENGRAM_PREFILL_ROWS, ENGRAM_SCALE_GROUP};
use super::seen::Seen;

/// Default rows of a table kept in memory: 256 MiB of values per Engram layer
/// (1.05M rows/layer, >8x observed working set across full benchmarks; scales
/// stay resident per TP rank; override via `ATLAS_DSV41_ENGRAM_CACHE_ROWS`).
const DEFAULT_CACHED_ROWS: usize = 1 << 20;

fn cached_rows() -> usize {
    std::env::var("ATLAS_DSV41_ENGRAM_CACHE_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 4096)
        .unwrap_or(DEFAULT_CACHED_ROWS)
}
/// One small read of the table's drive this often, for this long after the
/// last lookup (`NgramRowCache::start_keepalive`).
const KEEPALIVE_PERIOD: Duration = Duration::from_millis(5);
const KEEPALIVE_IDLE: Duration = Duration::from_secs(2);
/// Spin window for Engram prefetch threads after completing a job (keeps the
/// dedicated prefetch core awake across consecutive decode steps while staying
/// idle between requests).
const PREFETCH_SPIN: Duration = Duration::from_millis(10);

/// Sentinel stored in `SeqState::history` for image-span tokens (`NgramHashState.DEAD`).
/// Lookback stops at a dead token so n-grams never cross an image span.
pub const ENGRAM_DEAD: u32 = u32::MAX;

/// How one Engram layer hashes the n-grams ending at a token into table
/// rows (`NgramHashState` in the release's `inference/engram.py`, and
/// `DeepseekV41Engram::row_ids`, which this is held to).
pub struct EngramHash {
    primes: Vec<u64>,
    offsets: Vec<u64>,
    multipliers: Vec<u64>,
    pad: u32,
    heads: usize,
}

impl EngramHash {
    /// Engram layer `index` of `geometry`.
    pub fn new(geometry: &DeepseekV41Engram, index: usize) -> Self {
        Self {
            primes: geometry.primes(index),
            offsets: geometry.offsets(index),
            multipliers: geometry.multipliers(index),
            pad: geometry.pad_id,
            heads: geometry.n_heads,
        }
    }

    /// Tokens an n-gram can reach back over, the hashed one included.
    pub fn reach(&self) -> usize {
        self.multipliers.len()
    }

    /// Rows a token reads.
    pub fn columns(&self) -> usize {
        self.primes.len()
    }

    /// The rows of the n-grams ending at the last of `tokens`, n-gram size
    /// major. `tokens` are compressed ids: the last `reach()` of the
    /// sequence, or all of it while it is shorter. Shifts past its start
    /// take the pad.
    pub fn rows(&self, tokens: &[u32]) -> Vec<u64> {
        let mut rows = Vec::with_capacity(self.columns());
        let mut recent = tokens.iter().rev();
        let mut rolling = 0u64;
        let mut blocked = false;
        for (shift, multiplier) in self.multipliers.iter().enumerate() {
            // Stop lookback at sequence start or at any DEAD (image-span) token.
            let token = match recent.next().copied() {
                Some(t) if !blocked && t != ENGRAM_DEAD => t,
                _ => {
                    blocked = true;
                    self.pad
                }
            };
            let product = u64::from(token) * multiplier;
            if shift == 0 {
                rolling = product;
                continue;
            }
            rolling ^= product;
            for head in 0..self.heads {
                let column = (shift - 1) * self.heads + head;
                rows.push(rolling % self.primes[column] + self.offsets[column]);
            }
        }
        rows
    }
}

/// Where a token's rows are, for the kernel that reads them.
pub struct Found {
    pub rows: DevicePtr,
    pub scales: DevicePtr,
    pub row_slots: DevicePtr,
    pub scale_slots: DevicePtr,
}

enum ScaleStore {
    Cached(Mutex<NgramRowCache>),
    Resident {
        dev: DevicePtr,
        row_lo: u64,
        row_hi: u64,
    },
}

pub struct EngramTable {
    pub hash: EngramHash,
    /// Value rows and scale rows locked apart so faults & prefetches run in parallel.
    rows: Mutex<NgramRowCache>,
    scales: ScaleStore,
    pending_done: [AtomicBool; 2],
    /// Double-buffered `[2, 2, ENGRAM_ROWS * columns]` u32 in zero-copy pinned
    /// device-mapped memory so consecutive prefill chunks overlap without syncs.
    slots: Seen,
    /// Per-bank events recorded right after `engram_rows`/`engram_pack_fp8`
    /// consumes pinned cache slots so unpinning overlaps with compute.
    read_done: [u64; 2],
    bank: AtomicUsize,
}

impl EngramTable {
    /// Load this rank's contiguous scale slice `[row_lo..row_hi)` directly into
    /// GPU/unified RAM when TP-sharded (eliminates all scale NVMe faults).
    fn try_open_resident_scales(
        store: &WeightStore,
        gpu: &dyn GpuBackend,
        layer: usize,
        hash: &EngramHash,
        rows_total: u64,
        held_columns: &Range<usize>,
    ) -> Result<Option<ScaleStore>> {
        if held_columns.is_empty()
            || held_columns.len() >= hash.columns()
            || std::env::var_os("ATLAS_DSV41_ENGRAM_NO_RESIDENT_SCALES").is_some()
        {
            return Ok(None);
        }
        let row_lo = held_columns
            .clone()
            .map(|c| hash.offsets[c])
            .min()
            .unwrap_or(0);
        let row_hi = held_columns
            .clone()
            .map(|c| hash.offsets[c] + hash.primes[c])
            .max()
            .unwrap_or(0);
        let stride = ENGRAM_DIM / ENGRAM_SCALE_GROUP;
        let bytes = (row_hi.saturating_sub(row_lo) as usize) * stride;
        // Keep resident scale slices on TP=4 (732 MiB/layer); on TP=3 (977 MiB/layer,
        // 1.95 GiB across 2 Engram layers) leave scales in the NVMe row cache to preserve
        // multi-million KV headroom on 384 GB clusters.
        if row_hi > rows_total || bytes == 0 || bytes > (800 << 20) {
            return Ok(None);
        }
        let name = format!("layers.{layer}.engram.embed.scale");
        let d = store
            .deferred(&name)
            .with_context(|| format!("{name}: not left on disk by the loader"))?;
        ensure!(
            d.dtype == WeightDtype::FP8E8M0 && d.shape == [rows_total as usize, stride],
            "{name}: {:?} {:?}, expected FP8E8M0 [{rows_total}, {stride}]",
            d.dtype,
            d.shape
        );
        let dev = gpu.alloc(bytes)?;
        let mut f = File::open(&d.path).with_context(|| format!("{name}: open"))?;
        f.seek(SeekFrom::Start(d.offset + row_lo * stride as u64))
            .with_context(|| format!("{name}: seek"))?;
        let mut buf = vec![0u8; 16 << 20];
        let mut copied = 0usize;
        while copied < bytes {
            let chunk = (bytes - copied).min(buf.len());
            f.read_exact(&mut buf[..chunk])
                .with_context(|| format!("{name}: read"))?;
            gpu.copy_h2d(&buf[..chunk], dev.offset(copied))?;
            copied += chunk;
        }
        tracing::info!(
            "Engram layer {layer}: resident scale slice rows [{row_lo}..{row_hi}) ({:.1} MiB)",
            bytes as f64 / (1024.0 * 1024.0)
        );
        Ok(Some(ScaleStore::Resident {
            dev,
            row_lo,
            row_hi,
        }))
    }

    /// The table of decoder layer `layer`, which the loader left on disk.
    pub fn open(
        store: &WeightStore,
        gpu: &dyn GpuBackend,
        layer: usize,
        hash: EngramHash,
        rows_total: u64,
        held_columns: Range<usize>,
    ) -> Result<Self> {
        let open = |part: &str, dtype: WeightDtype, width: usize| -> Result<NgramRowCache> {
            let name = format!("layers.{layer}.engram.embed.{part}");
            let d = store
                .deferred(&name)
                .with_context(|| format!("{name}: not left on disk by the loader"))?;
            ensure!(
                d.dtype == dtype && d.shape == [rows_total as usize, width],
                "{name}: {:?} {:?}, expected {dtype:?} [{rows_total}, {width}]",
                d.dtype,
                d.shape
            );
            NgramRowCache::open_at(&d.path, d.offset, None, rows_total, width, cached_rows())
                .with_context(|| name)
        };
        let mut rows = open("weight", WeightDtype::FP8E4M3, ENGRAM_DIM)?;
        let scales = match Self::try_open_resident_scales(
            store,
            gpu,
            layer,
            &hash,
            rows_total,
            &held_columns,
        )? {
            Some(res) => res,
            None => ScaleStore::Cached(Mutex::new(open(
                "scale",
                WeightDtype::FP8E8M0,
                ENGRAM_DIM / ENGRAM_SCALE_GROUP,
            )?)),
        };
        // A drive left alone for a token's time answers its next read in
        // half a millisecond more: keep it awake while tokens are arriving.
        rows.start_keepalive(KEEPALIVE_PERIOD, KEEPALIVE_IDLE)
            .context("Engram table: NVMe keepalive")?;
        Ok(Self {
            slots: Seen::alloc(gpu, 4 * ENGRAM_PREFILL_ROWS * hash.columns() * 4)?,
            read_done: [gpu.create_event()?, gpu.create_event()?],
            hash,
            rows: Mutex::new(rows),
            scales,
            pending_done: [AtomicBool::new(false), AtomicBool::new(false)],
            bank: AtomicUsize::new(0),
        })
    }

    /// Bring columns `held` of each token's `rows` into memory and say where
    /// they are: a part of the projection reads `per` columns, and the slots
    /// are `[tokens, per]` for each part of `held`, one part after another.
    /// They stay there until [`Self::done`], which the caller calls once the
    /// kernels that read them have run.
    pub fn find(
        &self,
        gpu: &dyn GpuBackend,
        rows: &[Vec<u64>],
        held: Range<usize>,
        per: usize,
        stream: u64,
    ) -> Result<Found> {
        ensure!(
            rows.len() <= ENGRAM_PREFILL_ROWS && per > 0,
            "Engram table: {} tokens at once",
            rows.len()
        );
        let ids: Vec<u64> = held
            .step_by(per)
            .flat_map(|part| rows.iter().flat_map(move |of| of[part..part + per].iter()))
            .copied()
            .collect();
        let bank = self.bank.fetch_xor(1, Ordering::AcqRel);
        if self.pending_done[bank].swap(false, Ordering::AcqRel) {
            gpu.event_synchronize(self.read_done[bank])?;
            self.rows.lock().expect("engram rows").end_batch();
            if let ScaleStore::Cached(sc) = &self.scales {
                sc.lock().expect("engram scales").end_batch();
            }
        }
        let ((row_slots, rows_va), (scale_slots, scales_va)) = match &self.scales {
            ScaleStore::Resident {
                dev,
                row_lo,
                row_hi,
            } => {
                let mut out = Vec::with_capacity(ids.len());
                let rows_va = {
                    let mut cache = self.rows.lock().expect("engram rows");
                    cache.resolve(&ids, &mut out)?;
                    cache.table_dev_va()?
                };
                let mut scale_out = Vec::with_capacity(ids.len());
                for &id in &ids {
                    ensure!(
                        id >= *row_lo && id < *row_hi,
                        "Engram resident scale id {id} outside [{row_lo}..{row_hi})"
                    );
                    scale_out.push((id - *row_lo) as u32);
                }
                ((out, rows_va), (scale_out, dev.0))
            }
            ScaleStore::Cached(sc) if ids.len() <= 256 => {
                let mut out = Vec::with_capacity(ids.len());
                let rows_va = {
                    let mut cache = self.rows.lock().expect("engram rows");
                    cache.resolve(&ids, &mut out)?;
                    cache.table_dev_va()?
                };
                let mut scale_out = Vec::with_capacity(ids.len());
                let scales_va = {
                    let mut cache = sc.lock().expect("engram scales");
                    cache.resolve(&ids, &mut scale_out)?;
                    cache.table_dev_va()?
                };
                ((out, rows_va), (scale_out, scales_va))
            }
            ScaleStore::Cached(sc) => {
                std::thread::scope(|s| -> Result<((Vec<u32>, u64), (Vec<u32>, u64))> {
                    let h = s.spawn(|| -> Result<(Vec<u32>, u64)> {
                        let mut out = Vec::with_capacity(ids.len());
                        let mut cache = self.rows.lock().expect("engram rows");
                        cache.resolve(&ids, &mut out)?;
                        Ok((out, cache.table_dev_va()?))
                    });
                    let mut scale_out = Vec::with_capacity(ids.len());
                    let scales_va = {
                        let mut cache = sc.lock().expect("engram scales");
                        cache.resolve(&ids, &mut scale_out)?;
                        cache.table_dev_va()?
                    };
                    let rows_res = h.join().expect("engram rows resolve thread")?;
                    Ok((rows_res, (scale_out, scales_va)))
                })?
            }
        };
        let bank_bytes = 2 * ENGRAM_PREFILL_ROWS * self.hash.columns() * 4;
        let bank_off = bank * bank_bytes;
        let scale_off = ENGRAM_PREFILL_ROWS * self.hash.columns() * 4;
        for (slots, off) in [(&row_slots, bank_off), (&scale_slots, bank_off + scale_off)] {
            let bytes: Vec<u8> = slots.iter().flat_map(|slot| slot.to_le_bytes()).collect();
            self.slots.write(gpu, off, &bytes, stream)?;
        }
        Ok(Found {
            rows: DevicePtr(rows_va),
            scales: DevicePtr(scales_va),
            row_slots: self.slots.at.offset(bank_off),
            scale_slots: self.slots.at.offset(bank_off + scale_off),
        })
    }

    /// Bring `rows` into memory ahead of the [`Self::find`] that will ask
    /// for them, without holding them there.
    fn prefetch(&self, rows: &[u64]) -> Result<()> {
        match &self.scales {
            ScaleStore::Resident { .. } => {
                self.rows.lock().expect("engram rows").prefetch(rows)?;
                Ok(())
            }
            ScaleStore::Cached(sc) if rows.len() <= 256 => {
                self.rows.lock().expect("engram rows").prefetch(rows)?;
                sc.lock().expect("engram scales").prefetch(rows)?;
                Ok(())
            }
            ScaleStore::Cached(sc) => std::thread::scope(|s| -> Result<()> {
                let h = s.spawn(|| self.rows.lock().expect("engram rows").prefetch(rows));
                sc.lock().expect("engram scales").prefetch(rows)?;
                h.join().expect("engram rows prefetch thread")?;
                Ok(())
            }),
        }
    }

    /// Event handle recorded right after `engram_rows`/`engram_pack_fp8` consumes
    /// the most recently allocated [`Found`] bank.
    pub fn read_done_event(&self) -> u64 {
        self.read_done[self.bank.load(Ordering::Acquire) ^ 1]
    }

    /// Defer unpinning the last [`Self::find`] until its bank's [`Self::read_done_event`]
    /// has completed (checked two chunks later when the bank is reused).
    pub fn defer_done(&self) {
        let cur = self.bank.load(Ordering::Acquire) ^ 1;
        self.pending_done[cur].store(true, Ordering::Release);
    }

    /// Let the rows of all pending [`Self::find`] banks be evicted again.
    pub fn done(&self) {
        for flag in &self.pending_done {
            if flag.swap(false, Ordering::AcqRel) {
                self.rows.lock().expect("engram rows").end_batch();
                if let ScaleStore::Cached(sc) = &self.scales {
                    sc.lock().expect("engram scales").end_batch();
                }
            }
        }
    }
}

/// Fetches the rows a later Engram layer of the same token will read, off
/// the thread that launches kernels: two workers let Engram layers 1 and 14
/// fault NVMe blocks concurrently instead of queuing behind each other.
pub struct Prefetcher {
    jobs: [SyncSender<(Arc<EngramTable>, Vec<u64>)>; 2],
    next: AtomicUsize,
}

impl Prefetcher {
    /// Requests kept waiting per worker; more are dropped and fetched on demand.
    const BACKLOG: usize = 64;

    pub fn start() -> Result<Self> {
        let spawn = |idx: usize| -> Result<SyncSender<(Arc<EngramTable>, Vec<u64>)>> {
            let (jobs, asked) = sync_channel::<(Arc<EngramTable>, Vec<u64>)>(Self::BACKLOG);
            std::thread::Builder::new()
                .name(format!("engram-prefetch-{idx}"))
                .spawn(move || {
                    spark_storage::pin_prefetch_core(idx);
                    let mut last_work: Option<Instant> = None;
                    loop {
                        let job = match asked.try_recv() {
                            Ok(j) => Some(j),
                            Err(TryRecvError::Disconnected) => break,
                            Err(TryRecvError::Empty) => {
                                if last_work.is_some_and(|t| t.elapsed() < PREFETCH_SPIN) {
                                    std::hint::spin_loop();
                                    continue;
                                }
                                match asked.recv() {
                                    Ok(j) => Some(j),
                                    Err(_) => break,
                                }
                            }
                        };
                        if let Some((table, rows)) = job {
                            if let Err(e) = table.prefetch(&rows) {
                                tracing::warn!("Engram prefetch: {e:#}");
                            }
                            last_work = Some(Instant::now());
                        }
                    }
                })
                .context("the Engram prefetch thread")?;
            Ok(jobs)
        };
        Ok(Self {
            jobs: [spawn(0)?, spawn(1)?],
            next: AtomicUsize::new(0),
        })
    }

    /// Fetch `rows` of `table` in the background.
    pub fn ask(&self, table: &Arc<EngramTable>, rows: Vec<u64>) {
        // A full backlog only means the rows are fetched when they are read.
        let slot = self.next.fetch_add(1, Ordering::Relaxed) & 1;
        let _ = self.jobs[slot].try_send((table.clone(), rows));
    }
}

#[cfg(test)]
#[path = "engram_table_tests.rs"]
mod tests;
