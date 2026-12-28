// SPDX-License-Identifier: AGPL-3.0-only

//! One sequence's DeepSeek-V4.1 attention cache on one layer, and what
//! source layers hand to the layers after them within a pass.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::cache_recipe::WINDOW;
use super::draft_seq::{DraftSeq, tap};
use super::ops::{FP4_KV_BYTES, HEAD_DIM, IK_DATA_BYTES, IK_SCALE_BYTES};
use super::owned::Owned;
use super::shape::MAX_RATIO;
use crate::layer::LayerState;

/// The most rows of a batch whose effect on a sequence can be taken back
/// ([`SeqState::roll_back`]): a verify of that many tokens less one draft.
pub const KEPT_ROWS: usize = 128;

static FREED_STATE_GEN: AtomicU64 = AtomicU64::new(0);

/// Monotonic counter incremented whenever a `SeqState` actually frees GPU buffers
/// (rather than being recycled into `Layer::state_pool`).
pub(crate) fn freed_state_generation() -> u64 {
    FREED_STATE_GEN.load(Ordering::Acquire)
}

/// A source layer's compressed keys for one sequence, their index keys, and
/// the group its compressor is filling.
pub struct CompressedKeys {
    /// `[capacity, 288]` packed NVFP4 E4M3-per-16 compressed keys (256B nibbles + 32B scales).
    pub keys_fp4: DevicePtr,
    /// `[capacity, 64]` packed MXFP4 index-key nibbles.
    pub index_keys_data: DevicePtr,
    /// `[capacity, 4]` UE8M0 index-key scales (1 per 32 dims).
    pub index_keys_scales: DevicePtr,
    pub capacity: usize,
    /// Minimum group capacity to jump to on first growth from a lazy slot.
    warm_groups: usize,
    /// Buffers these outgrew. A row of a pass that was handed one still
    /// reads it, and every group it may read is in it, so they are kept
    /// until the sequence ends.
    retired: Vec<DevicePtr>,
    /// `[ratio, 512]` FP32: the key and gate projections of the group being
    /// filled.
    pub(super) kv_state: DevicePtr,
    pub(super) score_state: DevicePtr,
    /// `[MAX_RATIO + KEPT_ROWS, 512]` FP32 each: the same projections of the
    /// group that was open before the last small batch and of the batch's
    /// tokens, from which the open group of any of its positions is put back.
    pub(super) kept_kv: DevicePtr,
    pub(super) kept_score: DevicePtr,
}

/// Maximum geometric jump when growing compressed key buffers (groups per
/// growth step). Doubles up to 32K groups, then grows in 32K-group chunks so
/// 256K–1M contexts don't over-allocate 2× capacity.
const MAX_GROW_STEP: usize = 32_768;

/// Next capacity for `CompressedKeys` when `groups` exceeds `current`.
pub(super) fn next_compressed_capacity(current: usize, groups: usize) -> usize {
    let doubled = current.saturating_mul(2);
    let stepped = current.saturating_add(MAX_GROW_STEP);
    groups.max(doubled.min(stepped))
}

impl CompressedKeys {
    /// Room for `groups` groups, keeping the ones held.
    pub(super) fn reserve(
        &mut self,
        gpu: &dyn GpuBackend,
        groups: usize,
        stream: u64,
    ) -> Result<()> {
        if groups <= self.capacity {
            return Ok(());
        }
        // Kernels still running may be writing the buffers being copied.
        gpu.synchronize(stream)?;
        let capacity = next_compressed_capacity(self.capacity, groups).max(self.warm_groups);
        for (buffer, stride) in [
            (&mut self.keys_fp4, FP4_KV_BYTES),
            (&mut self.index_keys_data, IK_DATA_BYTES),
            (&mut self.index_keys_scales, IK_SCALE_BYTES),
        ] {
            let grown = gpu.alloc(capacity * stride)?;
            gpu.copy_d2d(*buffer, grown, self.capacity * stride)?;
            self.retired.push(std::mem::replace(buffer, grown));
        }
        self.capacity = capacity;
        Ok(())
    }
}

/// One sequence's attention cache on one layer.
pub struct SeqState {
    /// `[128, 512]` BF16 ring: slot `position % 128` holds that position's key.
    pub window: DevicePtr,
    pub compressed: Option<CompressedKeys>,
    /// `[KEPT_ROWS, 512]` BF16: the window keys the last small batch
    /// displaced from the ring, in the order of its rows; and that batch's
    /// first position and rows, while it can still be taken back.
    pub(super) kept_window: DevicePtr,
    pub(super) kept: Option<(usize, usize)>,
    /// A batch whose refused rows' keys the ring has yet to get back
    /// ([`SeqState::restore_window`]): its first position, the rows
    /// accepted, and its rows.
    pub(super) taken_back: Option<(usize, usize, usize)>,
    /// Number of tokens processed into this layer's state so far (used by
    /// Marconi prefix-cache snapshots to serialize only live compressed keys).
    pub len: usize,
    /// Earliest prompt position whose sliding-window key is valid in `window`
    /// (non-zero during CED Decoder SWA Bounded Replay; 0 once full window is
    /// populated or in exact prefill).
    pub swa_floor: usize,
    /// On an Engram layer: the compressed id of the token at every position
    /// so far, which the n-grams ending at the next ones are hashed from.
    pub history: Vec<u32>,
    /// On the first layer the draft head reads: the sequence's side of the
    /// head, which that layer and the ones after it fill.
    pub(super) draft: Option<Arc<Mutex<DraftSeq>>>,
}

impl SeqState {
    /// Allocate lazily: 1 placeholder group until first grow (`warm / ratio`).
    pub fn alloc_lazy(gpu: &dyn GpuBackend, ratio: usize, warm_positions: usize) -> Result<Self> {
        Self::alloc_with(gpu, ratio, 0, warm_positions)
    }

    /// `ratio` is the layer's compression ratio when it produces compressed
    /// keys itself, else 0. There is room for `positions` positions to start
    /// with, and it grows.
    pub fn alloc(gpu: &dyn GpuBackend, ratio: usize, positions: usize) -> Result<Self> {
        Self::alloc_with(gpu, ratio, positions, positions)
    }

    fn alloc_with(
        gpu: &dyn GpuBackend,
        ratio: usize,
        positions: usize,
        warm: usize,
    ) -> Result<Self> {
        let window = gpu.alloc(WINDOW * HEAD_DIM * 2)?;
        gpu.memset(window, 0, WINDOW * HEAD_DIM * 2)?;
        let compressed = match ratio {
            0 => None,
            ratio => {
                let capacity = (positions / ratio).max(1);
                let warm_groups = (warm / ratio).max(capacity);
                Some(CompressedKeys {
                    keys_fp4: gpu.alloc(capacity * FP4_KV_BYTES)?,
                    index_keys_data: gpu.alloc(capacity * IK_DATA_BYTES)?,
                    index_keys_scales: gpu.alloc(capacity * IK_SCALE_BYTES)?,
                    capacity,
                    warm_groups,
                    retired: Vec::new(),
                    kv_state: gpu.alloc(ratio * HEAD_DIM * 4)?,
                    score_state: gpu.alloc(ratio * HEAD_DIM * 4)?,
                    kept_kv: gpu.alloc((MAX_RATIO + KEPT_ROWS) * HEAD_DIM * 4)?,
                    kept_score: gpu.alloc((MAX_RATIO + KEPT_ROWS) * HEAD_DIM * 4)?,
                })
            }
        };
        Ok(Self {
            window,
            compressed,
            kept_window: gpu.alloc(KEPT_ROWS * HEAD_DIM * 2)?,
            kept: None,
            taken_back: None,
            len: 0,
            swa_floor: 0,
            history: Vec::new(),
            draft: None,
        })
    }

    /// Take back all but the first `accepted` of the `rows` tokens the last
    /// batch ran: a verify whose later drafts were refused. The ring gets
    /// back the keys those rows displaced when the layer next runs
    /// ([`SeqState::restore_window`]), a compressor the group that was
    /// open at the last accepted token, and an Engram's history ends there.
    /// Keys of groups the refused rows completed stay where they are: no
    /// query sees them before the tokens that complete those groups again
    /// have written them.
    pub fn roll_back(
        &mut self,
        gpu: &dyn GpuBackend,
        ratio: usize,
        accepted: usize,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        if accepted >= rows {
            return Ok(());
        }
        let Some((first, kept)) = self.kept else {
            anyhow::bail!(
                "deepseek_v41: {accepted} of {rows} rows accepted, and the batch was not kept"
            );
        };
        anyhow::ensure!(
            kept == rows,
            "deepseek_v41: a verify of {rows} rows after a batch of {kept}"
        );
        self.taken_back = Some((first, accepted, rows));
        let end = first + accepted;
        if let Some(c) = self.compressed.as_mut().filter(|_| ratio > 1) {
            // The pools start at the group that was open before the batch.
            let (start, open) = (first - first % ratio, end % ratio);
            let (at, bytes) = ((end - open - start) * HEAD_DIM * 4, open * HEAD_DIM * 4);
            if bytes > 0 {
                gpu.copy_d2d_async(c.kept_kv.offset(at), c.kv_state, bytes, stream)?;
                gpu.copy_d2d_async(c.kept_score.offset(at), c.score_state, bytes, stream)?;
            }
        }
        self.history.truncate(end);
        self.len = end;
        self.kept = None;
        Ok(())
    }

    /// The ring gets back the keys a taken-back batch's refused rows
    /// displaced (`dsv41_window_restore`), ahead of whatever next reads or
    /// writes it: the layer's next run. A launch in each of forty layers
    /// between a verify and the draft pass behind it was 90 us with nothing
    /// else on the GPU; among a layer's own launches it is 3 to 6 us beside
    /// the layer's first projection, which waits for the site before it.
    pub fn restore_window(
        &mut self,
        gpu: &dyn GpuBackend,
        restore: KernelHandle,
        stream: u64,
    ) -> Result<()> {
        let Some((first, accepted, rows)) = self.taken_back.take() else {
            return Ok(());
        };
        KernelLaunch::new(gpu, restore)
            .grid([
                div_ceil(((rows - accepted) * HEAD_DIM / 8) as u32, 256),
                1,
                1,
            ])
            .block([256, 1, 1])
            .arg_ptr(self.kept_window)
            .arg_ptr(self.window)
            .arg_u32(first as u32)
            .arg_u32(accepted as u32)
            .arg_u32(rows as u32)
            .launch(stream)
    }

    /// Empty placeholder left behind after recycling a `SeqState` into a pool.
    pub(super) fn empty() -> Self {
        Self {
            window: DevicePtr::NULL,
            compressed: None,
            kept_window: DevicePtr::NULL,
            kept: None,
            taken_back: None,
            len: 0,
            swa_floor: 0,
            history: Vec::new(),
            draft: None,
        }
    }

    /// Free retired compressed-key buffers from prior passes once no `RowHandoff`
    /// in flight can still reference them. Fast-path O(1) when empty.
    pub(super) fn drain_retired(&mut self, gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
        let Some(c) = &mut self.compressed else {
            return Ok(());
        };
        if c.retired.is_empty() {
            return Ok(());
        }
        gpu.synchronize(stream)?;
        FREED_STATE_GEN.fetch_add(1, Ordering::Release);
        for p in c.retired.drain(..) {
            gpu.free(p)?;
        }
        Ok(())
    }

    /// Clear per-sequence state while keeping GPU buffers and `seq_id` alive
    /// so captured piecewise CUDA graphs and draft graphs replay without re-capture.
    pub(super) fn reset_for_reuse(&mut self, gpu: &dyn GpuBackend) -> Result<()> {
        if self.window.is_null() {
            return Ok(());
        }
        gpu.memset(self.window, 0, WINDOW * HEAD_DIM * 2)?;
        self.kept = None;
        self.taken_back = None;
        self.len = 0;
        self.swa_floor = 0;
        self.history.clear();
        if self.history.capacity() > 16_384 {
            self.history.shrink_to(0);
        }
        if let Some(c) = &mut self.compressed {
            if !c.retired.is_empty() {
                FREED_STATE_GEN.fetch_add(1, Ordering::Release);
                for p in c.retired.drain(..) {
                    gpu.free(p)?;
                }
            }
        }
        if let Some(draft) = &self.draft {
            tap().forget(draft);
            draft.lock().expect("draft seq").reset_for_reuse(gpu)?;
        }
        Ok(())
    }

    pub fn free(&mut self, gpu: &dyn GpuBackend) -> Result<()> {
        if self.window.is_null() {
            return Ok(());
        }
        FREED_STATE_GEN.fetch_add(1, Ordering::Release);
        gpu.free(self.window)?;
        gpu.free(self.kept_window)?;
        if let Some(draft) = self.draft.take() {
            tap().forget(&draft);
            draft.lock().expect("draft sequence").free(gpu)?;
        }
        if let Some(c) = self.compressed.take() {
            let kept = [c.kept_kv, c.kept_score];
            for p in [
                c.keys_fp4,
                c.index_keys_data,
                c.index_keys_scales,
                c.kv_state,
                c.score_state,
            ]
            .into_iter()
            .chain(kept)
            {
                gpu.free(p)?;
            }
            for p in c.retired {
                gpu.free(p)?;
            }
        }
        Ok(())
    }
}

impl LayerState for SeqState {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// What source layers hand down the stack for one row of a pass. Layers run
/// in order, so a source has written before its readers ask.
#[derive(Clone)]
pub(super) struct RowHandoff {
    /// The latest key source's 288B NVFP4 compressed keys and SoA MXFP4 index keys.
    pub(super) compressed: DevicePtr,
    pub(super) index_keys_data: DevicePtr,
    pub(super) index_keys_scales: DevicePtr,
    /// The compressed positions the latest index source chose for the row's
    /// query, in ascending order.
    pub(super) chosen: Vec<i32>,
    /// One flag per compressed position, from the candidate source: the
    /// positions the index sources after it may choose from.
    pub(super) candidates: Vec<bool>,
}

impl Default for RowHandoff {
    fn default() -> Self {
        Self {
            compressed: DevicePtr::NULL,
            index_keys_data: DevicePtr::NULL,
            index_keys_scales: DevicePtr::NULL,
            chosen: Vec::new(),
            candidates: Vec::new(),
        }
    }
}

/// Deferred `expand_parts` from a prefill layer's MoE output (`sc.moe_out`,
/// `sc.post`, `sc.comb`), folded into the next layer's `hc_attn` `site_rows`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct PendingExpand {
    pub(super) rows: usize,
    pub(super) streams: DevicePtr,
    pub(super) own: Option<Owned>,
}

/// What source layers hand down the stack within one pass, per row.
pub struct Handoff {
    pub(super) rows: Vec<RowHandoff>,
    /// `[table_rows, index_topk]` i32: for the rows of a pass that went in
    /// batches, the compressed positions the latest index source chose.
    table: DevicePtr,
    table_rows: usize,
    /// `[flag_rows, flag_cols]` bytes: for the same rows, the blocks of
    /// compressed positions the candidate source left to choose from.
    flags: DevicePtr,
    flag_rows: usize,
    /// First row index covered by `flags` in the current pass (`usize::MAX`
    /// until `Candidates::Source` runs), so CED tail passes at high `row`
    /// offsets index `flags` from 0 instead of allocating 4–8 GiB of dead rows.
    pub(super) flag_base: usize,
    /// Whether the pass reads every row of the last layer, and how many prompt
    /// tokens follow this chunk, as rank 0 said at its first layer (`tail.rs`).
    pub(super) whole: bool,
    pub(super) after: usize,
    pub(super) inpass_cut: Option<usize>,
    pub(super) pending_expand: Option<PendingExpand>,
}

impl Default for Handoff {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            table: DevicePtr::NULL,
            table_rows: 0,
            flags: DevicePtr::NULL,
            flag_rows: 0,
            flag_base: usize::MAX,
            whole: true,
            after: 0,
            inpass_cut: None,
            pending_expand: None,
        }
    }
}

/// `buffer`, which holds `held` rows of `width` bytes, with room for `rows`:
/// grown, keeping what it holds, when it has less.
fn grown(
    gpu: &dyn GpuBackend,
    buffer: &mut DevicePtr,
    held: &mut usize,
    rows: usize,
    width: usize,
    stream: u64,
) -> Result<DevicePtr> {
    if rows > *held {
        // Kernels still running may be writing the buffer being copied.
        gpu.synchronize(stream)?;
        let room = rows.max(2 * *held);
        let larger = gpu.alloc(room * width)?;
        if *held > 0 {
            gpu.copy_d2d(*buffer, larger, *held * width)?;
            gpu.free(*buffer)?;
        }
        (*buffer, *held) = (larger, room);
    }
    Ok(*buffer)
}

impl Handoff {
    /// The table of chosen positions, with room for `rows` rows of `topk`.
    pub(super) fn table(
        &mut self,
        gpu: &dyn GpuBackend,
        rows: usize,
        topk: usize,
        stream: u64,
    ) -> Result<DevicePtr> {
        let (table, held) = (&mut self.table, &mut self.table_rows);
        grown(gpu, table, held, rows, topk * 4, stream)
    }

    /// Current chosen-positions table pointer (non-null once an index source ran).
    pub(super) fn table_ptr(&self) -> DevicePtr {
        self.table
    }

    /// Current candidate-block flags pointer (non-null once a candidate source ran).
    pub(super) fn flags_ptr(&self) -> DevicePtr {
        self.flags
    }

    /// The candidate blocks' flags, with room for `rows` rows of `cols`.
    pub(super) fn flags(
        &mut self,
        gpu: &dyn GpuBackend,
        rows: usize,
        cols: usize,
        stream: u64,
    ) -> Result<DevicePtr> {
        let (flags, held) = (&mut self.flags, &mut self.flag_rows);
        grown(gpu, flags, held, rows, cols, stream)
    }
}

#[cfg(test)]
#[path = "state_test_gpu.rs"]
mod test_gpu;
