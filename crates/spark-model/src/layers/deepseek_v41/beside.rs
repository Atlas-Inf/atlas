// SPDX-License-Identifier: AGPL-3.0-only

//! A second stream for the collectives a batch's own work can run beside,
//! and the events that order the two; and an event for the host to read
//! what a stream has made while the stream goes on.
//!
//! A gather waits on the wire, and the stream it is on waits with it. Where
//! a batch has work that does not read what is being gathered, the gather
//! goes here and the batch's stream goes on: it stops only where it reads
//! what was brought ([`Beside::brought`]). The ranks' collectives keep one
//! order, for a gather here starts after everything the batch's stream had
//! queued when it was sent ([`Beside::send`]), collectives included, and
//! the batch's stream queues its next collective only after waiting for
//! the last one sent.

use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, ensure};
use spark_runtime::gpu::GpuBackend;

/// The sends one batch may have in flight or unread at a time (20 W2 sub-stripes + 2 aux).
pub const SENDS: usize = 24;

pub struct Beside {
    /// High-priority stream for latency-critical collectives (`all_reduce_bf16`).
    stream: u64,
    /// High-priority background stream for paced stop-on-arrival L2 prefetch (`dsv41_l2pf`).
    bg_stream: u64,
    /// True whenever `send_bg_async` has queued unjoined work on `bg_stream`.
    bg_dirty: AtomicBool,
    /// True whenever `send_idx` has queued unjoined window/index work on `stream`.
    idx_dirty: AtomicBool,
    /// Recorded on the batch's stream when a send's bytes are ready.
    ready: [u64; SENDS],
    /// Recorded on the auxiliary stream when a send's work is done.
    done: [u64; SENDS],
    /// Recorded on the batch's stream where the host reads what it has made
    /// so far ([`Beside::made`]).
    made: u64,
    /// Recorded on this stream once host-planned buffers have finished H2D copy.
    uploaded: u64,
}

impl Beside {
    pub fn alloc(gpu: &dyn GpuBackend) -> Result<Self> {
        let events = || -> Result<[u64; SENDS]> {
            let mut events = [0u64; SENDS];
            for event in &mut events {
                *event = gpu.create_event()?;
            }
            Ok(events)
        };
        Ok(Self {
            // Ahead of the batch's stream: a gather's launches are short,
            // and behind a long launch's waiting blocks they start as it
            // ends.
            stream: gpu.create_stream_ahead()?,
            bg_stream: gpu.create_stream_ahead()?,
            bg_dirty: AtomicBool::new(false),
            idx_dirty: AtomicBool::new(false),
            ready: events()?,
            done: events()?,
            made: gpu.create_event()?,
            uploaded: gpu.create_event()?,
        })
    }

    /// Fork fire-and-forget work (e.g. `dsv41_l2pf`) onto `bg_stream` at slot `at`
    /// without stalling `stream`; rejoined once via [`Self::join_bg_if_dirty`]
    /// before any CUDA graph boundary or step end.
    pub fn send_bg_async(
        &self,
        gpu: &dyn GpuBackend,
        at: usize,
        stream: u64,
        work: impl FnOnce(u64) -> Result<()>,
    ) -> Result<()> {
        ensure!(at < SENDS, "deepseek_v41: bg async send {at} of {SENDS}");
        gpu.record_event(self.ready[at], stream)?;
        gpu.stream_wait_event(self.bg_stream, self.ready[at])?;
        work(self.bg_stream)?;
        self.bg_dirty.store(true, Ordering::Release);
        Ok(())
    }

    /// Fork window-unroll + attention-index work onto `self.stream` (slot `SENDS - 2`)
    /// so it overlaps with `wq_b` on `stream`; joined right before `sparse_attn_mx`
    /// via [`Self::join_idx_if_dirty`].
    pub fn send_idx(
        &self,
        gpu: &dyn GpuBackend,
        stream: u64,
        work: impl FnOnce(u64) -> Result<()>,
    ) -> Result<()> {
        let slot = SENDS - 2;
        gpu.record_event(self.ready[slot], stream)?;
        gpu.stream_wait_event(self.stream, self.ready[slot])?;
        work(self.stream)?;
        gpu.record_event(self.done[slot], self.stream)?;
        self.idx_dirty.store(true, Ordering::Release);
        Ok(())
    }

    /// Join any unjoined [`Self::send_idx`] work back into `stream` (no-op if none).
    pub fn join_idx_if_dirty(&self, gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
        if self.idx_dirty.swap(false, Ordering::AcqRel) {
            gpu.stream_wait_event(stream, self.done[SENDS - 2])?;
        }
        Ok(())
    }

    /// Join any unjoined `bg_stream` work back into `stream` (no-op if none was
    /// forked since the last join, so CUDA graph capture never touches an
    /// uncaptured stream).
    pub fn join_bg_if_dirty(&self, gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
        if self.bg_dirty.swap(false, Ordering::AcqRel) {
            let slot = SENDS - 1;
            gpu.record_event(self.done[slot], self.bg_stream)?;
            gpu.stream_wait_event(stream, self.done[slot])?;
        }
        Ok(())
    }

    /// Launch a fused producer on `stream` and its concurrent collective on
    /// `self.stream` from the exact same `ready[at]` ordering point.
    pub fn send_fused(
        &self,
        gpu: &dyn GpuBackend,
        at: usize,
        stream: u64,
        produce: impl FnOnce() -> Result<()>,
        collect: impl FnOnce(u64) -> Result<()>,
    ) -> Result<()> {
        ensure!(at < SENDS, "deepseek_v41: fused send {at} of {SENDS}");
        gpu.record_event(self.ready[at], stream)?;
        gpu.stream_wait_event(self.stream, self.ready[at])?;
        produce()?;
        let res = collect(self.stream);
        gpu.record_event(self.done[at], self.stream)?;
        res
    }

    /// The auxiliary high-priority stream for overlapped collectives and copies.
    pub fn stream(&self) -> u64 {
        self.stream
    }

    /// Order `stream` after H2D copies queued on [`Self::stream`].
    pub fn uploaded(&self, gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
        gpu.record_event(self.uploaded, self.stream)?;
        gpu.stream_wait_event(stream, self.uploaded)
    }

    /// Send `at`: what `stream` has queued so far leaves bytes to gather.
    /// `gathers` queues their gathers on the stream it is given, and they run
    /// beside what `stream` queues next.
    #[allow(dead_code)]
    pub fn send(
        &self,
        gpu: &dyn GpuBackend,
        at: usize,
        stream: u64,
        gathers: impl FnOnce(u64) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            at < SENDS,
            "deepseek_v41: send {at} of {SENDS} beside a batch"
        );
        gpu.record_event(self.ready[at], stream)?;
        gpu.stream_wait_event(self.stream, self.ready[at])?;
        gathers(self.stream)?;
        gpu.record_event(self.done[at], self.stream)
    }

    /// The host is to read what `stream` has queued so far
    /// ([`Self::read`]), and not wait for what it queues next: nothing
    /// queued after this may write what the host reads or what it then
    /// writes.
    pub fn made(&self, gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
        gpu.record_event(self.made, stream)
    }

    /// Wait, on the host, for what the stream had queued at the last
    /// [`Self::made`].
    pub fn read(&self, gpu: &dyn GpuBackend) -> Result<()> {
        gpu.event_synchronize(self.made)
    }

    /// What `stream` queues next reads what send `at` brought.
    #[allow(dead_code)]
    pub fn brought(&self, gpu: &dyn GpuBackend, at: usize, stream: u64) -> Result<()> {
        ensure!(
            at < SENDS,
            "deepseek_v41: send {at} of {SENDS} beside a batch"
        );
        gpu.stream_wait_event(stream, self.done[at])
    }
}
