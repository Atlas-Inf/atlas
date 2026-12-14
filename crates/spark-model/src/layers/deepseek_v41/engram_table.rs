// SPDX-License-Identifier: AGPL-3.0-only

//! An Engram layer's table where it sits, on disk: 384 million rows, of
//! which a token reads 24. The rows a token's n-grams hash to are faulted
//! into a pinned row cache, whose memory the GPU reads in place, and the
//! lookup is handed their slots.

use std::ops::Range;
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use atlas_core::config::DeepseekV41Engram;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::{WeightDtype, WeightStore};
use spark_storage::NgramRowCache;

use super::engram::{ENGRAM_DIM, ENGRAM_ROWS, ENGRAM_SCALE_GROUP};

/// Default rows of a table kept in memory: 512 MiB of values and 16 MiB of
/// scales per Engram layer (override via `ATLAS_DSV41_ENGRAM_CACHE_ROWS`).
const DEFAULT_CACHED_ROWS: usize = 1 << 21;

fn cached_rows() -> usize {
    std::env::var("ATLAS_DSV41_ENGRAM_CACHE_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 4096)
        .unwrap_or(DEFAULT_CACHED_ROWS)
}
/// One small read of the table's drive this often, for this long after the
/// last lookup (`NgramRowCache::start_keepalive`).
const KEEPALIVE_PERIOD: Duration = Duration::from_millis(10);
const KEEPALIVE_IDLE: Duration = Duration::from_secs(2);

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

/// The value rows and their scale rows, cached apart: they are two tensors
/// of the checkpoint.
struct Caches {
    rows: NgramRowCache,
    scales: NgramRowCache,
    pending_done: bool,
}

pub struct EngramTable {
    pub hash: EngramHash,
    caches: Mutex<Caches>,
    /// `[2, ENGRAM_ROWS * columns]` u32: the value rows' slots, then the
    /// scale rows'.
    slots: DevicePtr,
    /// Event recorded on the compute stream right after `engram_rows` finishes
    /// reading the pinned cache slots so unpinning overlaps with compute.
    read_done: u64,
}

impl EngramTable {
    /// The table of decoder layer `layer`, which the loader left on disk.
    pub fn open(
        store: &WeightStore,
        gpu: &dyn GpuBackend,
        layer: usize,
        hash: EngramHash,
        rows_total: u64,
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
        let mut caches = Caches {
            rows: open("weight", WeightDtype::FP8E4M3, ENGRAM_DIM)?,
            scales: open(
                "scale",
                WeightDtype::FP8E8M0,
                ENGRAM_DIM / ENGRAM_SCALE_GROUP,
            )?,
            pending_done: false,
        };
        // A drive left alone for a token's time answers its next read in
        // half a millisecond more: keep it awake while tokens are arriving.
        caches
            .rows
            .start_keepalive(KEEPALIVE_PERIOD, KEEPALIVE_IDLE)
            .context("Engram table: NVMe keepalive")?;
        Ok(Self {
            slots: gpu.alloc(2 * ENGRAM_ROWS * hash.columns() * 4)?,
            read_done: gpu.create_event()?,
            hash,
            caches: Mutex::new(caches),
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
            rows.len() <= ENGRAM_ROWS && per > 0,
            "Engram table: {} tokens at once",
            rows.len()
        );
        let ids: Vec<u64> = held
            .step_by(per)
            .flat_map(|part| rows.iter().flat_map(move |of| of[part..part + per].iter()))
            .copied()
            .collect();
        let mut caches = self.caches.lock().expect("engram table");
        if caches.pending_done {
            gpu.event_synchronize(self.read_done)?;
            caches.rows.end_batch();
            caches.scales.end_batch();
            caches.pending_done = false;
        }
        let (mut row_slots, mut scale_slots) = (Vec::new(), Vec::new());
        caches.rows.resolve(&ids, &mut row_slots)?;
        caches.scales.resolve(&ids, &mut scale_slots)?;
        // In stream order, behind the last lookup, which reads them.
        let scale_at = self.slots.offset(ENGRAM_ROWS * self.hash.columns() * 4);
        for (slots, at) in [(&row_slots, self.slots), (&scale_slots, scale_at)] {
            let bytes: Vec<u8> = slots.iter().flat_map(|slot| slot.to_le_bytes()).collect();
            gpu.copy_h2d_async(&bytes, at, stream)?;
        }
        Ok(Found {
            rows: DevicePtr(caches.rows.table_dev_va()?),
            scales: DevicePtr(caches.scales.table_dev_va()?),
            row_slots: self.slots,
            scale_slots: scale_at,
        })
    }

    /// Bring `rows` into memory ahead of the [`Self::find`] that will ask
    /// for them, without holding them there.
    fn prefetch(&self, rows: &[u64]) -> Result<()> {
        let mut caches = self.caches.lock().expect("engram table");
        caches.rows.prefetch(rows)?;
        caches.scales.prefetch(rows)?;
        Ok(())
    }

    /// Event handle recorded right after `engram_rows` consumes `Found`.
    pub fn read_done_event(&self) -> u64 {
        self.read_done
    }

    /// Defer unpinning the last [`Self::find`] until [`Self::read_done_event`]
    /// has completed (checked at the start of the next [`Self::find`]),
    /// avoiding a mid-step `gpu.synchronize(stream)` stall.
    pub fn defer_done(&self) {
        let mut caches = self.caches.lock().expect("engram table");
        caches.pending_done = true;
    }

    /// Let the rows of the last [`Self::find`] be evicted again.
    pub fn done(&self) {
        let mut caches = self.caches.lock().expect("engram table");
        caches.rows.end_batch();
        caches.scales.end_batch();
        caches.pending_done = false;
    }
}

/// Fetches the rows a later Engram layer of the same token will read, off
/// the thread that launches kernels: a row comes off the disk in about the
/// time a layer takes, and the layers between are that time.
pub struct Prefetcher {
    jobs: SyncSender<(Arc<EngramTable>, Vec<u64>)>,
}

impl Prefetcher {
    /// Requests kept waiting; more are dropped, and their rows are fetched
    /// when they are asked for.
    const BACKLOG: usize = 64;

    pub fn start() -> Result<Self> {
        let (jobs, asked) = sync_channel::<(Arc<EngramTable>, Vec<u64>)>(Self::BACKLOG);
        std::thread::Builder::new()
            .name("engram-prefetch".into())
            .spawn(move || {
                for (table, rows) in asked {
                    if let Err(e) = table.prefetch(&rows) {
                        tracing::warn!("Engram prefetch: {e:#}");
                    }
                }
            })
            .context("the Engram prefetch thread")?;
        Ok(Self { jobs })
    }

    /// Fetch `rows` of `table` in the background.
    pub fn ask(&self, table: &Arc<EngramTable>, rows: Vec<u64>) {
        // A full backlog only means the rows are fetched when they are read.
        let _ = self.jobs.try_send((table.clone(), rows));
    }
}

#[cfg(test)]
#[path = "engram_table_tests.rs"]
mod tests;
