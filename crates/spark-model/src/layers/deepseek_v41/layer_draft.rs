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
