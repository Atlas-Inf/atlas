// SPDX-License-Identifier: AGPL-3.0-only

//! A layer the draft head reads (`draft_seq.rs`): what it hands the head of
//! each sequence it runs.

use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};

use super::super::block::{SeqState, Shape};
use super::super::draft_seq::{self, DraftSeq};

/// Which of the layers the head reads this is, and of how many, for a head
/// of `stages` stages.
pub(in super::super) struct Target {
    pub(super) index: usize,
    pub(super) of: usize,
    pub(super) stages: usize,
    pub(super) mean: KernelHandle,
    pub(super) mean_ring: KernelHandle,
}

impl Target {
    /// A new sequence's side of the head, on the first of the layers.
    pub(super) fn sequence(
        &self,
        gpu: &dyn GpuBackend,
        hidden: usize,
    ) -> Result<Option<Arc<Mutex<DraftSeq>>>> {
        if self.index > 0 {
            return Ok(None);
        }
        let seq = DraftSeq::alloc(gpu, hidden, self.of, self.stages)?;
        Ok(Some(Arc::new(Mutex::new(seq))))
    }

    /// Device bytes allocated by [`Self::sequence`].
    pub(super) fn sequence_bytes(&self, hidden: usize) -> usize {
        if self.index == 0 {
            DraftSeq::bytes(hidden, self.of, self.stages)
        } else {
            0
        }
    }

    /// The layer is about to run `rows` tokens of `state`'s sequence from
    /// `position`: the head reads their stream (`[rows, copies, hidden]`
    /// BF16) as the layer's attention does. The first of the layers says
    /// whose sequence the others' rows are.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn take(
        &self,
        gpu: &dyn GpuBackend,
        shape: &Shape,
        streams: DevicePtr,
        rows: usize,
        state: &SeqState,
        position: usize,
        stream: u64,
    ) -> Result<()> {
        let tap = draft_seq::tap();
        let seq = match &state.draft {
            Some(seq) => {
                tap.set(seq);
                seq.clone()
            }
            None => tap
                .current()
                .context("deepseek_v41: a draft target layer ran before the first of them")?,
        };
        let (hidden, copies) = (shape.hidden, shape.hc.copies);
        seq.lock().expect("draft sequence").take(
            gpu, self.mean, self.index, streams, rows, position, hidden, copies, stream,
        )
    }

    /// Resolve `(tree_means_base, wide)` for a sequence's draft target without
    /// launching a kernel (used ahead of CUDA-graph capture).
    pub(super) fn tree_means_ptr(
        &self,
        shape: &Shape,
        state: &SeqState,
    ) -> Result<(DevicePtr, usize)> {
        let tap = draft_seq::tap();
        let seq = match &state.draft {
            Some(seq) => {
                tap.set(seq);
                seq.clone()
            }
            None => tap
                .current()
                .context("deepseek_v41: a draft target layer ran before the first of them")?,
        };
        let guard = seq.lock().expect("draft sequence");
        Ok((guard.tree_means, guard.num_targets() * shape.hidden))
    }

    /// Pure-GPU launch of `dsv41_stream_mean` into `tree_means` (graph-safe).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn take_tree_raw(
        &self,
        gpu: &dyn GpuBackend,
        shape: &Shape,
        streams: DevicePtr,
        tree_means: DevicePtr,
        wide: usize,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        let (hidden, copies) = (shape.hidden, shape.hc.copies);
        spark_runtime::kernel_args::KernelLaunch::new(gpu, self.mean)
            .grid([
                spark_runtime::kernel_args::div_ceil((rows * hidden) as u32, 256),
                1,
                1,
            ])
            .block([256, 1, 1])
            .arg_ptr(streams)
            .arg_ptr(tree_means.offset(self.index * hidden * 2))
            .arg_u32(hidden as u32)
            .arg_u32(copies as u32)
            .arg_u32(wide as u32)
            .arg_u32(rows as u32)
            .launch(stream)
    }

    /// Tree-verify counterpart of [`Self::take`]: saves tree row means to
    /// `DraftSeq::tree_means` without mutating the committed ring.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn take_tree(
        &self,
        gpu: &dyn GpuBackend,
        shape: &Shape,
        streams: DevicePtr,
        rows: usize,
        state: &SeqState,
        stream: u64,
    ) -> Result<()> {
        let (tree_means, wide) = self.tree_means_ptr(shape, state)?;
        self.take_tree_raw(gpu, shape, streams, tree_means, wide, rows, stream)
    }

    /// Commit accepted tree path's stream means into `DraftSeq::means`.
    pub(super) fn commit_tree(
        &self,
        gpu: &dyn GpuBackend,
        shape: &Shape,
        state: &SeqState,
        position: usize,
        path: &[usize],
        stream: u64,
    ) -> Result<()> {
        let tap = draft_seq::tap();
        let seq = match &state.draft {
            Some(seq) => {
                tap.set(seq);
                seq.clone()
            }
            None => tap
                .current()
                .context("deepseek_v41: commit_tree target missing draft seq")?,
        };
        let mut guard = seq.lock().expect("draft sequence");
        let (hidden, wide) = (shape.hidden, guard.num_targets() * shape.hidden);
        let bytes = hidden * 2;
        for (d, &row) in path.iter().enumerate() {
            let slot = (position + d) % super::super::cache_recipe::WINDOW;
            let src = guard
                .tree_means
                .offset((row * wide + self.index * hidden) * 2);
            let dst = guard.means.offset((slot * wide + self.index * hidden) * 2);
            gpu.copy_d2d_async(src, dst, bytes, stream)?;
        }
        guard.wrote(self.index, position, path.len());
        Ok(())
    }

    /// Host-side bookkeeping for [`Self::take_dev`] (runs on every step, even
    /// when GPU launches are replayed from a CUDA graph).
    pub(super) fn bookkeep(&self, state: &SeqState, rows: usize, position: usize) -> Result<()> {
        let tap = draft_seq::tap();
        let seq = match &state.draft {
            Some(seq) => {
                tap.set(seq);
                seq.clone()
            }
            None => tap
                .current()
                .context("deepseek_v41: a draft target layer ran before the first of them")?,
        };
        let done = rows.saturating_sub(super::super::cache_recipe::WINDOW);
        seq.lock()
            .expect("draft sequence")
            .wrote(self.index, position + done, rows - done);
        Ok(())
    }

    /// Graph-capturable device half of [`Self::take`]: reads positions from `pos_ptr`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn take_dev(
        &self,
        gpu: &dyn GpuBackend,
        shape: &Shape,
        streams: DevicePtr,
        pos_ptr: DevicePtr,
        rows: usize,
        state: &SeqState,
        stream: u64,
    ) -> Result<()> {
        let seq = match &state.draft {
            Some(seq) => seq.clone(),
            None => draft_seq::tap()
                .current()
                .context("deepseek_v41: a draft target layer ran before the first of them")?,
        };
        let (hidden, copies) = (shape.hidden, shape.hc.copies);
        seq.lock().expect("draft sequence").take_dev(
            gpu,
            self.mean_ring,
            self.index,
            streams,
            pos_ptr,
            rows,
            hidden,
            copies,
            stream,
        )
    }

    /// Multi-sequence variant of [`Self::take`]: records each active sequence's
    /// target-layer stream mean into its own `DraftSeq`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn take_multi(
        &self,
        gpu: &dyn GpuBackend,
        shape: &Shape,
        streams: DevicePtr,
        states: &[&mut SeqState],
        positions: &[usize],
        stream: u64,
    ) -> Result<()> {
        let tap = draft_seq::tap();
        let (hidden, copies) = (shape.hidden, shape.hc.copies);
        let stride = copies * hidden * 2;
        if self.index == 0 {
            let mut batch = Vec::with_capacity(states.len());
            for (i, st) in states.iter().enumerate() {
                let seq = st
                    .draft
                    .as_ref()
                    .context("deepseek_v41: multi_seq draft state missing on first target layer")?
                    .clone();
                seq.lock().expect("draft sequence").take(
                    gpu,
                    self.mean,
                    self.index,
                    streams.offset(i * stride),
                    1,
                    positions[i],
                    hidden,
                    copies,
                    stream,
                )?;
                batch.push(seq);
            }
            tap.set_batch(batch);
        } else {
            for (i, &pos) in positions.iter().enumerate() {
                let seq = tap
                    .batch_at(i)
                    .context("deepseek_v41: multi_seq draft tap missing sequence")?;
                seq.lock().expect("draft sequence").take(
                    gpu,
                    self.mean,
                    self.index,
                    streams.offset(i * stride),
                    1,
                    pos,
                    hidden,
                    copies,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Multi-sequence ragged-row variant of [`Self::take`]: records each active
    /// sequence's `ks[i]` target-layer stream means into its own `DraftSeq` and
    /// publishes the batch on `tap()` so workers agree on each sequence's index.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn take_multi_rows(
        &self,
        gpu: &dyn GpuBackend,
        shape: &Shape,
        streams: DevicePtr,
        states: &[&mut SeqState],
        ks: &[usize],
        start_positions: &[usize],
        stream: u64,
    ) -> Result<()> {
        let tap = draft_seq::tap();
        let (hidden, copies) = (shape.hidden, shape.hc.copies);
        let stride = copies * hidden * 2;
        let mut row0 = 0usize;
        if self.index == 0 {
            let mut batch = Vec::with_capacity(states.len());
            for (i, st) in states.iter().enumerate() {
                let seq = st
                    .draft
                    .as_ref()
                    .context("deepseek_v41: multi_rows draft state missing on first target layer")?
                    .clone();
                seq.lock().expect("draft sequence").take(
                    gpu,
                    self.mean,
                    self.index,
                    streams.offset(row0 * stride),
                    ks[i],
                    start_positions[i],
                    hidden,
                    copies,
                    stream,
                )?;
                row0 += ks[i];
                batch.push(seq);
            }
            tap.set_batch(batch);
        } else {
            for (i, (&k, &pos)) in ks.iter().zip(start_positions).enumerate() {
                let seq = tap
                    .batch_at(i)
                    .context("deepseek_v41: multi_rows draft tap missing sequence")?;
                seq.lock().expect("draft sequence").take(
                    gpu,
                    self.mean,
                    self.index,
                    streams.offset(row0 * stride),
                    k,
                    pos,
                    hidden,
                    copies,
                    stream,
                )?;
                row0 += k;
            }
        }
        Ok(())
    }
}
