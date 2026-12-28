// SPDX-License-Identifier: AGPL-3.0-only

//! Device memory the host reads without a copy.
//!
//! A copy from the device into ordinary host memory takes one to three
//! milliseconds on this hardware, whatever its size, with the GPU idle: a
//! verify step paid for three of them around every draft pass. Where the
//! backend can, such a buffer is page-locked host memory that the device
//! writes straight into, and the host reads it once the stream's work is
//! done. Elsewhere it is the device's own and is copied as before.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

/// `bytes` bytes that kernels write at `at` and the host reads.
#[derive(Clone, Copy)]
pub(super) struct Seen {
    pub at: DevicePtr,
    /// The address of the host memory `at` is an alias of.
    host: Option<usize>,
    bytes: usize,
}

impl Seen {
    pub fn alloc(gpu: &dyn GpuBackend, bytes: usize) -> Result<Self> {
        let host = gpu.alloc_host_pinned(bytes)?;
        match gpu.host_ptr_to_device(host) {
            Ok(at) => Ok(Self {
                at,
                host: Some(host as usize),
                bytes,
            }),
            // A backend that maps nothing: the device's own memory.
            Err(_) => {
                gpu.free_host_pinned(host, bytes)?;
                Ok(Self {
                    at: gpu.alloc(bytes)?,
                    host: None,
                    bytes,
                })
            }
        }
    }

    /// Write `bytes` at `offset` (zero-copy into pinned memory when mapped).
    pub fn write(
        &self,
        gpu: &dyn GpuBackend,
        offset: usize,
        bytes: &[u8],
        stream: u64,
    ) -> Result<()> {
        anyhow::ensure!(
            offset + bytes.len() <= self.bytes,
            "Seen::write out of bounds ({} + {} > {})",
            offset,
            bytes.len(),
            self.bytes
        );
        match self.host {
            // SAFETY: `host` is page-locked for `self.bytes` bytes and the
            // caller has synchronized prior GPU reads before overwriting.
            Some(host) => unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    (host + offset) as *mut u8,
                    bytes.len(),
                );
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                Ok(())
            },
            None => gpu.copy_h2d_async(bytes, self.at.offset(offset), stream),
        }
    }

    /// The bytes, once everything `stream` was given has run.
    pub fn read(&self, gpu: &dyn GpuBackend, stream: u64) -> Result<Vec<u8>> {
        gpu.synchronize(stream)?;
        match self.host {
            // SAFETY: `host` is the page-locked region `alloc` got with
            // `bytes` bytes, zeroed, and never frees. Only kernels write
            // it, through its device alias `at`, and the `synchronize`
            // above put their writes before this read.
            Some(host) => {
                Ok(unsafe { std::slice::from_raw_parts(host as *const u8, self.bytes) }.to_vec())
            }
            None => {
                let mut bytes = vec![0u8; self.bytes];
                gpu.copy_d2h(self.at, &mut bytes)?;
                Ok(bytes)
            }
        }
    }
}

/// Number of per-layer slots and sub-slots in [`MultiMeta`].
const MULTI_META_LAYERS: usize = 48;
const MULTI_META_SUBSLOTS: usize = 3;
const MULTI_META_SLOT_BYTES: usize = 8192;
const MULTI_META_BANK_BYTES: usize =
    MULTI_META_LAYERS * MULTI_META_SUBSLOTS * MULTI_META_SLOT_BYTES;

/// Race-free staging for multi-sequence & tree metadata (`ka_ptrs`, `kb_ptrs`,
/// `slot_ptrs`, per-row positions).
///
/// - **Bank 0** (`bank0: Seen`): fixed device addresses baked into
///   pointer-independent `dsv41_multi_pieces` CUDA graphs. Before overwriting
///   any layer slot still marked in-flight on GPU, [`Self::prepare_bank0`] waits
///   once on `bank0_done` (recorded right after graph launch on `stream`). On
///   rank 0 the stream already synced at token pick (<1 us no-op); on worker
///   ranks 1..3 this prevents step `T+1` CPU writes from clobbering step `T`
///   device pointers while step `T`'s graph is still executing.
/// - **Eager bank** (`eager: DevicePtr`): device memory written via
///   stream-ordered `copy_h2d_async` for eager multi-seq layers, draft batches,
///   and tree verify (`stage_tree_meta`). Strictly ordered on `stream` with zero
///   CPU/GPU write-read races and stable device pointers for tree CUDA graphs.
pub(super) struct MultiMeta {
    bank0: Seen,
    bank0_done: u64,
    bank0_recorded: AtomicBool,
    bank0_in_flight: AtomicU64,
    eager: DevicePtr,
}

impl MultiMeta {
    pub fn alloc(gpu: &dyn GpuBackend) -> Result<Self> {
        let bank0 = Seen::alloc(gpu, MULTI_META_BANK_BYTES)?;
        let eager = gpu.alloc(MULTI_META_BANK_BYTES)?;
        let bank0_done = gpu.create_event()?;
        Ok(Self {
            bank0,
            bank0_done,
            bank0_recorded: AtomicBool::new(false),
            bank0_in_flight: AtomicU64::new(0),
            eager,
        })
    }

    fn slot_offset(layer_idx: usize, sub_slot: usize) -> usize {
        ((layer_idx % MULTI_META_LAYERS) * MULTI_META_SUBSLOTS + sub_slot) * MULTI_META_SLOT_BYTES
    }

    fn range_mask(layers: Range<usize>) -> u64 {
        let mut mask = 0u64;
        for li in layers {
            mask |= 1u64 << (li % MULTI_META_LAYERS);
        }
        mask
    }

    pub fn ptr_bank0(&self, layer_idx: usize, sub_slot: usize) -> DevicePtr {
        self.bank0.at.offset(Self::slot_offset(layer_idx, sub_slot))
    }

    /// Synchronize the last bank-0 graph launch if any layer in `layers` was
    /// written since the last wait, preventing cross-step overwrite races on
    /// worker ranks that do not sync at token pick.
    pub fn prepare_bank0(
        &self,
        gpu: &dyn GpuBackend,
        layers: Range<usize>,
        stream: u64,
    ) -> Result<()> {
        let mask = Self::range_mask(layers);
        if (self.bank0_in_flight.load(Ordering::Acquire) & mask) != 0 {
            if self.bank0_recorded.load(Ordering::Acquire) {
                gpu.event_synchronize_on_stream(self.bank0_done, stream)?;
            } else {
                gpu.synchronize(stream)?;
            }
            self.bank0_in_flight.store(0, Ordering::Release);
        }
        Ok(())
    }

    pub fn stage_bank0(
        &self,
        gpu: &dyn GpuBackend,
        layer_idx: usize,
        sub_slot: usize,
        bytes: &[u8],
        stream: u64,
    ) -> Result<DevicePtr> {
        anyhow::ensure!(
            sub_slot < MULTI_META_SUBSLOTS && bytes.len() <= MULTI_META_SLOT_BYTES,
            "MultiMeta bank0 write out of bounds (slot {sub_slot}, {} B)",
            bytes.len()
        );
        let off = Self::slot_offset(layer_idx, sub_slot);
        self.bank0.write(gpu, off, bytes, stream)?;
        self.bank0_in_flight
            .fetch_or(1u64 << (layer_idx % MULTI_META_LAYERS), Ordering::Release);
        Ok(self.bank0.at.offset(off))
    }

    pub fn mark_bank0_launched(&self, gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
        gpu.record_event(self.bank0_done, stream)?;
        self.bank0_recorded.store(true, Ordering::Release);
        Ok(())
    }

    pub fn stage_eager(
        &self,
        gpu: &dyn GpuBackend,
        layer_idx: usize,
        sub_slot: usize,
        bytes: &[u8],
        stream: u64,
    ) -> Result<DevicePtr> {
        anyhow::ensure!(
            sub_slot < MULTI_META_SUBSLOTS && bytes.len() <= MULTI_META_SLOT_BYTES,
            "MultiMeta eager write out of bounds (slot {sub_slot}, {} B)",
            bytes.len()
        );
        let dst = self.eager.offset(Self::slot_offset(layer_idx, sub_slot));
        gpu.copy_h2d_async(bytes, dst, stream)?;
        Ok(dst)
    }
}

/// Fixed byte offsets inside bank 0 of `MultiMeta` for one graphed multi-seq layer.
#[derive(Clone, Copy)]
pub(super) struct MultiMetaLayout {
    pub r_total: usize,
    pub n: usize,
}

impl MultiMetaLayout {
    pub fn front_pos_off(self) -> usize {
        self.r_total * 8
    }
    pub fn unroll_run_off(self) -> usize {
        self.n * 8
    }
    pub fn unroll_kept_off(self) -> usize {
        self.n * 16
    }
    pub fn unroll_ro_off(self) -> usize {
        self.n * 24
    }
    pub fn unroll_pos_off(self) -> usize {
        self.n * 28
    }
    pub fn unroll_kr_off(self) -> usize {
        self.n * 32
    }
    pub fn unroll_kp_off(self) -> usize {
        self.n * 36
    }
    pub fn attn_kb_off(self) -> usize {
        self.r_total * 8
    }
    pub fn attn_ch_off(self) -> usize {
        self.r_total * 16
    }
    pub fn attn_rk_off(self) -> usize {
        self.r_total * 16 + self.n * 8
    }
    pub fn attn_pos_off(self) -> usize {
        self.r_total * 20 + self.n * 8
    }
    pub fn attn_sp_off(self) -> usize {
        self.r_total * 24 + self.n * 8
    }
    pub fn attn_fl_off(self) -> usize {
        self.r_total * 24 + self.n * 12
    }
    pub fn attn_rs_off(self) -> usize {
        self.r_total * 24 + self.n * 16
    }
    pub fn attn_rl_off(self) -> usize {
        self.r_total * 28 + self.n * 16
    }
    pub fn attn_rr_off(self) -> usize {
        self.r_total * 32 + self.n * 16
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spark_runtime::gpu::mock::MockGpuBackend;

    #[test]
    fn multi_meta_tracks_in_flight_bank0_and_stages_eager() {
        let gpu = MockGpuBackend::new();
        let meta = MultiMeta::alloc(&gpu).unwrap();
        let p0 = meta.stage_bank0(&gpu, 3, 0, &[1, 2, 3, 4], 0).unwrap();
        assert_eq!(p0, meta.ptr_bank0(3, 0));
        assert_ne!(
            meta.bank0_in_flight.load(Ordering::Acquire) & (1u64 << 3),
            0
        );
        meta.mark_bank0_launched(&gpu, 0).unwrap();
        // Disjoint layers do not clear in-flight bit 3.
        meta.prepare_bank0(&gpu, 9..14, 0).unwrap();
        assert_ne!(
            meta.bank0_in_flight.load(Ordering::Acquire) & (1u64 << 3),
            0
        );
        // Overlapping range syncs and clears in-flight bits.
        meta.prepare_bank0(&gpu, 3..8, 0).unwrap();
        assert_eq!(meta.bank0_in_flight.load(Ordering::Acquire), 0);
        let pe = meta.stage_eager(&gpu, 47, 0, &[5, 6, 7, 8], 0).unwrap();
        assert_ne!(pe, p0);
    }
}
