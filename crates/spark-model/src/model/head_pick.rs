// SPDX-License-Identifier: AGPL-3.0-only
//! A step's largest logit without its logits, for a model whose ranks
//! project the head in shares (`head_shares`) and hold an FP8 copy of their
//! share (DeepSeek-V4.1 with its draft head; `ATLAS_DSV41_HEAD_PICK=0` for the
//! head in shares at every step).
//!
//! A greedy step asks its logits for their argmax and nothing else, and the
//! pick (`layers::deepseek_v41::head`) gives exactly that token for half
//! the head's bytes. So where the ranks pick, a decode step or a verify
//! leaves the token of each row and no logits, and marks the rows of the
//! logits buffer so: the argmax of a marked row is its token, and whoever
//! reads a marked row's bytes (a sampled request, logprobs, a penalty, a
//! masked pick) first has the head run on the rows of that step, here, on
//! the rank that serves the request. That is the whole head on one rank,
//! four times what a share costs, so a step whose logits are read is a
//! reason to stop picking for a while: the ranks then run the head in
//! shares as before, and try picking again after a number of steps that
//! doubles each time the try is read again. A request that samples costs a
//! whole head a few times in thousands of steps; a greedy one whose logits
//! are read once (a banned first token, the end of thinking) costs one.
//!
//! Whether the ranks pick is every rank's, since a pick and a head in
//! shares are different collectives: the rank that serves requests says so
//! before the next command it starts ([`EP_CMD_HEAD_PICK`]), which is the
//! one point every rank is known to be between steps.
//!
//! Exactness: the pick is `argmax_bf16` of the row the head in shares would
//! have left (`dsv41_head.cu`), and the head run for a reader is
//! `head_project`'s GEMV over the whole vocabulary, whose columns are the
//! shares' bytes.
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

use anyhow::{Result, ensure};
use parking_lot::Mutex;
use spark_runtime::gpu::DevicePtr;

use super::qwen4exp_lmhead_split::HeadArith;
use super::types::TransformerModel;
use crate::layers::deepseek_v41::head::{HeadPick, Mark, ROWS};

/// Head -> worker: whether the ranks pick from here on (a u32 follows, 0 or
/// 1).
pub(in crate::model) const EP_CMD_HEAD_PICK: u32 = 0xFFFF_FFE4;

/// Steps without picking after a step whose logits were read, the first
/// time and at most; and the picks in a row after which the count starts
/// over.
const HOLD_FIRST: u32 = 8;
const HOLD_MOST: u32 = 4096;
const SETTLED: u32 = 64;

/// Unless `ATLAS_DSV41_HEAD_PICK=0`. Every rank must say the same
/// (`startup_parity`): a pick and a head in shares are different
/// collectives.
pub fn allowed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_DSV41_HEAD_PICK").as_deref() != Ok("0"))
}

/// When the rank that serves requests would have the ranks pick.
#[derive(Debug)]
struct Hold {
    want: bool,
    /// Steps left before it would pick again.
    left: u32,
    /// The hold the next read costs, and the picks since the last read.
    next: u32,
    unread: u32,
    /// True after one isolated read (e.g. a single `</think>` transition on a
    /// greedy request); a second read before `ISOLATED_CLEAR` unread picks
    /// triggers the exponential hold-off for sampled requests.
    warned: bool,
}

const ISOLATED_CLEAR: u32 = 4;

impl Default for Hold {
    fn default() -> Self {
        Self {
            want: true,
            left: 0,
            next: HOLD_FIRST,
            unread: 0,
            warned: false,
        }
    }
}

impl Hold {
    /// A step that ran the head in shares: one fewer to hold for.
    fn held_a_step(&mut self) {
        self.left = self.left.saturating_sub(1);
        self.want = self.left == 0;
    }

    /// A step that picked.
    fn picked_a_step(&mut self) {
        self.unread += 1;
        if self.unread >= ISOLATED_CLEAR {
            self.warned = false;
        }
        if self.unread >= SETTLED {
            self.next = HOLD_FIRST;
        }
    }

    /// A picked step's logits were read: tolerate isolated reads (such as
    /// one-shot `</think>` masks or a single sampled stream in a multi-seq
    /// greedy batch), and back off exponentially when reads repeat.
    fn was_read(&mut self) {
        if !self.warned {
            self.warned = true;
            self.unread = 0;
            return;
        }
        self.left = self.next;
        self.next = (self.next * 2).min(HOLD_MOST);
        self.unread = 0;
        self.want = false;
    }
}

/// `ATLAS_DSV41_HEAD_PICK_CHECK=1`: every pick beside the head in shares,
/// on every rank, and an error where the head's argmax is another token.
/// The step then has its logits too, and costs both.
pub fn check_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_DSV41_HEAD_PICK_CHECK").as_deref() == Ok("1"))
}

/// Per-step materialized-row accumulator for `HeadPicks`: decides when a
/// picked step's logits were read substantially enough (`total_rows <= 4` or at
/// least half of `total_rows` across all sequences in the step) to trigger
/// `Hold::was_read`, at most once per step.
pub(crate) struct StepReadTracker {
    step_read_rows: AtomicUsize,
    last_read_step: AtomicU32,
}

impl StepReadTracker {
    pub(crate) fn new() -> Self {
        Self {
            step_read_rows: AtomicUsize::new(0),
            last_read_step: AtomicU32::new(0),
        }
    }

    pub(crate) fn reset(&self) {
        self.step_read_rows.store(0, Relaxed);
    }

    pub(crate) fn read_rows(&self) -> usize {
        self.step_read_rows.load(Relaxed)
    }

    pub(crate) fn record(&self, step: u32, run_rows: usize, total_rows: usize) -> bool {
        let acc = self.step_read_rows.fetch_add(run_rows, Relaxed) + run_rows;
        let substantial = total_rows <= 4 || acc.saturating_mul(2) >= total_rows;
        substantial && self.last_read_step.swap(step, Relaxed) != step
    }
}

pub struct HeadPicks {
    pick: HeadPick,
    /// Whether the ranks pick: the same on every rank at every step.
    on: AtomicBool,
    hold: Mutex<Hold>,
    /// The last pick: its step, its rows, the hidden rows it read, and
    /// per-row bitmask of rows still marked (`0..64` in `marked_mask`, `>=64`
    /// in `marked_hi`). `reads` tracks materialized rows per step so C >= 3
    /// sampled batches trigger hold-off cleanly.
    step: AtomicU32,
    rows: AtomicUsize,
    normed: AtomicU64,
    marked_mask: AtomicU64,
    marked_hi: AtomicBool,
    reads: StepReadTracker,
}

impl HeadPicks {
    pub fn new(pick: HeadPick) -> Self {
        Self {
            pick,
            on: AtomicBool::new(true),
            hold: Mutex::default(),
            step: AtomicU32::new(0),
            rows: AtomicUsize::new(0),
            normed: AtomicU64::new(0),
            marked_mask: AtomicU64::new(0),
            marked_hi: AtomicBool::new(false),
            reads: StepReadTracker::new(),
        }
    }

    #[inline]
    fn row_marked(&self, row: usize) -> bool {
        if row < 64 {
            (self.marked_mask.load(Relaxed) & (1u64 << row)) != 0
        } else {
            self.marked_hi.load(Relaxed)
        }
    }

    #[inline]
    fn clear_rows(&self, start: usize, end: usize) {
        let lo_end = end.min(64);
        if start < lo_end {
            let bits = if lo_end - start >= 64 {
                u64::MAX
            } else {
                ((1u64 << (lo_end - start)) - 1) << start
            };
            self.marked_mask.fetch_and(!bits, Relaxed);
        }
        if end > 64 {
            self.marked_hi.store(false, Relaxed);
        }
    }
}

impl TransformerModel {
    /// Install the pick: every rank's, built from its share of the head.
    pub fn set_head_pick(&mut self, pick: HeadPick) {
        self.head_pick = Some(HeadPicks::new(pick));
    }

    /// The tokens of the largest logits of the first `rows` rows of
    /// `normed`, in place of their logits: `[rows]` u32 on the device, and
    /// the rows of `self.buffers.logits()` marked. `None`, nothing launched:
    /// the caller runs the head, as every rank's does.
    pub(in crate::model) fn head_pick_rows(
        &self,
        normed: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<Option<DevicePtr>> {
        let Some(picks) = self.head_pick.as_ref() else {
            return Ok(None);
        };
        if !picks.on.load(Relaxed) || rows > ROWS {
            picks.hold.lock().held_a_step();
            return Ok(None);
        }
        let step = picks.step.load(Relaxed).wrapping_add(1);
        let mark = Mark {
            logits: self.buffers.logits(),
            vocab: self.config.vocab_size,
            step,
        };
        let comm = self.comm_ref();
        let picked = picks
            .pick
            .pick(self.gpu.as_ref(), comm, normed, rows, Some(mark), stream)?;
        if check_requested() {
            self.head_pick_check(picks, normed, rows, picked, stream)?;
        }
        picks.step.store(step, Relaxed);
        picks.rows.store(rows, Relaxed);
        picks.normed.store(normed.0, Relaxed);
        picks.reads.reset();
        let mask = if rows >= 64 {
            u64::MAX
        } else {
            (1u64 << rows) - 1
        };
        picks.marked_mask.store(mask, Relaxed);
        picks.marked_hi.store(rows > 64, Relaxed);
        picks.hold.lock().picked_a_step();
        Ok(Some(picked))
    }

    /// [`check_requested`]: the head in shares over the rows just picked
    /// from, and its argmax of each against the pick.
    fn head_pick_check(
        &self,
        picks: &HeadPicks,
        normed: DevicePtr,
        rows: usize,
        picked: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let mut bytes = vec![0u8; rows * 4];
        self.gpu.copy_d2h(picked, &mut bytes)?;
        let picked: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let kept = picks.pick.kept(self.gpu.as_ref(), rows)?;
        ensure!(
            self.head_rows_in_shares(normed, rows, stream)?,
            "deepseek_v41: the head in shares declined beside a pick"
        );
        // The rows are logits now, so this is the head's own argmax.
        let whole = crate::traits::Model::argmax_batch(self, self.buffers.logits(), rows, stream)?;
        ensure!(
            whole == picked,
            "deepseek_v41: picked {picked:?} where the head's argmax is {whole:?} (kept {kept:?} of this rank's tokens)"
        );
        static CHECKED: AtomicU64 = AtomicU64::new(0);
        static KEPT: AtomicU64 = AtomicU64::new(0);
        static MOST: AtomicU32 = AtomicU32::new(0);
        let checked = CHECKED.fetch_add(rows as u64, Relaxed) + rows as u64;
        let total = KEPT.fetch_add(kept.iter().map(|&k| u64::from(k)).sum(), Relaxed);
        let most = MOST.fetch_max(kept.iter().copied().max().unwrap_or(0), Relaxed);
        if checked / 256 != (checked - rows as u64) / 256 {
            tracing::info!(
                "deepseek_v41 pick check: {checked} rows equal the head's argmax; this rank kept {total} tokens of them in all, {most} of one row at most"
            );
        }
        Ok(())
    }

    /// The last pick's row that `logits_ptr` lies in and what its mark
    /// says, if that row may still be marked: `(row, token)`.
    fn head_marked_row(&self, logits_ptr: DevicePtr) -> Result<Option<(usize, u32)>> {
        let Some(picks) = self.head_pick.as_ref() else {
            return Ok(None);
        };
        let row_bytes = self.config.vocab_size * 2;
        let Some(offset) = logits_ptr.0.checked_sub(self.buffers.logits().0) else {
            return Ok(None);
        };
        let row = offset as usize / row_bytes;
        if row >= picks.rows.load(Relaxed) || !picks.row_marked(row) {
            return Ok(None);
        }
        let mut bytes = [0u8; Mark::BYTES];
        self.gpu
            .copy_d2h(self.buffers.logits().offset(row * row_bytes), &mut bytes)?;
        let token = Mark::read(&bytes, picks.step.load(Relaxed));
        if token.is_none() {
            // A head has run over the row since.
            picks.clear_rows(row, row + 1);
        }
        Ok(token.map(|token| (row, token)))
    }

    /// The argmax of each of the `n` rows of logits at `logits_ptr`, where
    /// every one of them is a row the last pick marked. `None`: they are
    /// logits, and the caller's argmax reads them; rows of which only some
    /// are marked are made logits first.
    pub(in crate::model) fn head_picked(
        &self,
        logits_ptr: DevicePtr,
        n: usize,
    ) -> Result<Option<Vec<u32>>> {
        if n == 0 {
            return Ok(Some(Vec::new()));
        }
        let Some((row0, tok0)) = self.head_marked_row(logits_ptr)? else {
            return Ok(None);
        };
        if n == 1 {
            return Ok(Some(vec![tok0]));
        }
        let picks = self.head_pick.as_ref().expect("a marked row");
        if row0 + n <= picks.rows.load(Relaxed) {
            let mut bytes = vec![0u8; n * 4];
            self.gpu
                .copy_d2h(picks.pick.picked().offset(row0 * 4), &mut bytes)?;
            let picked = bytes
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            return Ok(Some(picked));
        }
        self.head_whole_for_read(logits_ptr, n * self.config.vocab_size * 2)?;
        Ok(None)
    }

    /// Before `read_bytes` at `logits_ptr` are read: if they overlap rows the
    /// last pick marked, materialize ONLY the requested `[row0..row1)` rows on
    /// this rank (instead of the whole batch) and clear only their mark bits.
    pub(in crate::model) fn head_whole_for_read(
        &self,
        logits_ptr: DevicePtr,
        read_bytes: usize,
    ) -> Result<()> {
        let Some(picks) = self.head_pick.as_ref() else {
            return Ok(());
        };
        let total_rows = picks.rows.load(Relaxed);
        if total_rows == 0 || read_bytes == 0 {
            return Ok(());
        }
        let vocab = self.config.vocab_size;
        let row_bytes = vocab * 2;
        let Some(offset) = logits_ptr.0.checked_sub(self.buffers.logits().0) else {
            return Ok(());
        };
        let row0 = offset as usize / row_bytes;
        if row0 >= total_rows {
            return Ok(());
        }
        let end_off = (offset as usize).saturating_add(read_bytes);
        let row1 = end_off.div_ceil(row_bytes).min(total_rows);
        // Find the minimal marked sub-range `[first_m..last_m)` inside `[row0..row1)`.
        let mut first_m = None;
        let mut last_m = 0usize;
        for r in row0..row1 {
            if picks.row_marked(r) {
                if first_m.is_none() {
                    first_m = Some(r);
                }
                last_m = r + 1;
            }
        }
        let Some(first_m) = first_m else {
            return Ok(());
        };
        // Verify on-device mark of the first candidate row in case another path overwrote logits.
        let mut bytes = [0u8; Mark::BYTES];
        self.gpu.copy_d2h(
            self.buffers.logits().offset(first_m * row_bytes),
            &mut bytes,
        )?;
        let step = picks.step.load(Relaxed);
        if Mark::read(&bytes, step).is_none() {
            picks.clear_rows(0, total_rows);
            return Ok(());
        }
        // If an earlier sequence in this same step already forced a full-head
        // materialization, this is a multi-sequence sampled batch: materialize
        // every remaining marked row in ONE batched GEMV sweep instead of
        // re-reading the 1.32 GB BF16 head C separate times on rank 0.
        if picks.reads.read_rows() > 0 {
            let scan_start = last_m;
            for r in scan_start..total_rows {
                if picks.row_marked(r) {
                    last_m = r + 1;
                }
            }
        }
        let run_rows = last_m - first_m;
        let hidden = self.config.hidden_size;
        self.head_project(
            HeadArith::Gemv,
            DevicePtr(picks.normed.load(Relaxed)).offset(first_m * hidden * 2),
            0,
            vocab,
            run_rows,
            self.buffers.logits().offset(first_m * row_bytes),
            vocab,
            self.gpu.default_stream(),
        )?;
        picks.clear_rows(first_m, last_m);
        // Accumulate materialized rows across sequences in this step so C >= 3
        // sampled batches (reading 4 rows per sequence) properly trigger
        // HeadPick hold-off, while a single isolated read in a greedy batch
        // keeps HeadPick active.
        if picks.reads.record(step, run_rows, total_rows) {
            let mut hold = picks.hold.lock();
            hold.was_read();
            tracing::debug!(
                run_rows,
                total_rows,
                hold = hold.left,
                "deepseek_v41: a picked step's logits were read; the head in shares for a while"
            );
        }
        Ok(())
    }

    /// Head, before a command it starts: tell the ranks if whether they
    /// pick changes, and change with them. A command of its own, with the
    /// preamble the workers' idle receive expects.
    pub(super) fn head_pick_agree(&self) -> Result<()> {
        let Some(picks) = self.head_pick.as_ref() else {
            return Ok(());
        };
        let want = picks.hold.lock().want;
        if want == picks.on.load(Relaxed) {
            return Ok(());
        }
        if self.ep_protocol_v2 {
            self.ep_broadcast_u32(0)?;
        }
        self.ep_broadcast_u32(EP_CMD_HEAD_PICK)?;
        self.ep_broadcast_u32(u32::from(want))?;
        picks.on.store(want, Relaxed);
        Ok(())
    }

    /// Worker side of [`EP_CMD_HEAD_PICK`].
    pub(super) fn head_pick_receive(&self) -> Result<()> {
        let on = self.ep_broadcast_u32(0)? != 0;
        let picks = self.head_pick.as_ref();
        let picks = picks.ok_or_else(|| {
            anyhow::anyhow!("the head said whether the ranks pick, and this rank holds no pick")
        })?;
        picks.on.store(on, Relaxed);
        Ok(())
    }
}

#[cfg(test)]
#[path = "head_pick_tests.rs"]
mod tests;
