// SPDX-License-Identifier: AGPL-3.0-only

//! The release's draft head (DSpark: `mtp.*`, `forward_spec` in its
//! `inference/model.py`), on every rank of the model.
//!
//! After the model has chosen a token, a pass proposes the five after it:
//! a block of rows (the token, then noise tokens) goes through three stages,
//! each a block of the model's kind that attends over the main model's last
//! 128 positions and over the block itself, and the stages' output through
//! the model's own head and a Markov head that chains the rows. The model
//! then verifies the proposals, so a pass decides nothing: it only has to
//! be cheap and often right.
//!
//! A pass costs what a block costs, which is reading weights, so the ranks
//! split it as they split a layer: each holds its parts of the stages
//! (`BlockWeights`), a quarter of the rows of the projection in front, and
//! a quarter of the head. The rank that serves the request starts a pass
//! and tells the others (`draft_propose.rs`); all then run `Draft::pass`.

use anyhow::{Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::{Block, BlockKernels, Shape};
use super::draft_ops::{self, DraftKernels, Markov};
use super::draft_seq::{DraftSeq, Plan};
use super::hc;
use super::l3;
use super::parts::{self, Held, PARTS};
use super::seen::Seen;
use super::weights::{Fp8Proj, Parted, Slice};
use crate::layers::ops::rms_norm;
use crate::model::verify_pieces::Pieces;
use crate::weight_map::{DenseWeight, Mxfp8Weight};

/// Rows a stage's scratch has room for: up to `MAX_BATCH * 5 = 15 <= 16`.
pub(super) const BLOCK_ROOM: usize = 16;
/// Maximum sequences proposed in one batched DSpark pass (`3 * 5 = 15 <= L3_DECODE_MAX_M`).
pub(super) const MAX_BATCH: usize = 3;
/// Bytes of the agreement buffer the ranks exchange pass metadata with.
pub(super) const WORD: usize = 64;

/// The buffers of a pass.
pub(super) struct Buffers {
    /// What the rank that serves the request tells the others of a pass.
    pub(super) word: Seen,
    /// `[1]` u32 device word holding the current pass's anchor token for graph replay.
    pub(super) step_token: DevicePtr,
    /// `[MAX_BATCH]` u32 anchor tokens for batched DSpark propose.
    pub(super) batch_tokens: DevicePtr,
    /// `[2 * MAX_BATCH]` u32 `(seen_starts, seen_lens)` for `dsv41_draft_idx_batch`.
    pub(super) batch_idx_meta: DevicePtr,
    /// For the positions a pass makes keys for, up to a window of them: the
    /// target layers' means in FP8 (`[128, targets * hidden]` BF16), the
    /// projection of them in parts and in rows, its norm, and a stage's keys
    /// before and after theirs.
    pub(super) means: DevicePtr,
    pub(super) means_q: DevicePtr,
    pub(super) means_sf: DevicePtr,
    pub(super) projected: DevicePtr,
    pub(super) main: DevicePtr,
    pub(super) main_normed: DevicePtr,
    pub(super) keys: DevicePtr,
    pub(super) keys_normed: DevicePtr,
    pub(super) recv: DevicePtr,
    /// The block: its rows' embeddings, stream and mix, what the stages
    /// leave of them, the norm of that, the logits of the parts held (`[rows,
    /// vocab / 4]` FP32 each), every part's candidates of every row
    /// (`[rows, 4]` of [`Markov::bytes`]) and the rows' drafts (`[rows]`
    /// u32).
    pub(super) embeds: DevicePtr,
    pub(super) streams: DevicePtr,
    pub(super) pre: DevicePtr,
    pub(super) x: DevicePtr,
    pub(super) normed: DevicePtr,
    pub(super) logits: DevicePtr,
    pub(super) found: DevicePtr,
    pub(super) winners: DevicePtr,
    pub(super) drafts: DevicePtr,
    pub(super) conf: DevicePtr,
    /// `drafts` (`rows * 4`) + `conf` (`rows * 4`) = 40 B GPU->CPU readback.
    pub(super) read: Seen,
}

impl Buffers {
    /// Bytes of `drafts` and `conf` in `read`.
    fn read_layout(rows: usize) -> (usize, usize) {
        (rows * 4, rows * 4)
    }
}

pub struct Draft {
    pub(super) shape: Shape,
    pub(super) held: Held,
    pub(super) kernels: BlockKernels,
    pub(super) own: DraftKernels,
    pub(super) stages: Vec<Block>,
    /// `[hidden, targets * hidden]`: the target layers' means into one row.
    pub(super) main_proj: Fp8Proj,
    pub(super) main_proj_l1: Parted,
    pub(super) main_norm: DevicePtr,
    pub(super) norm: DevicePtr,
    /// The model's embedding table, `[vocab, hidden]` BF16; and the parts of
    /// its head this rank holds, in FP8: a draft is checked, not kept, and
    /// the head is a third of what a pass reads.
    pub(super) embed: DevicePtr,
    head: Mxfp8Weight,
    /// MXFP4 L3 copy of this rank's rows of `head` (84 MB vs 168 MB FP8 -> 2x faster DSpark head).
    pub(super) head_fp4_l3: Option<Slice>,
    /// GPU copy of confidence head projection `[hidden + rank]` BF16 (rank 0).
    pub(super) conf_w: Option<DevicePtr>,
    pub(super) markov: Markov,
    /// L2-resident FP8 copy of this rank's rows of `markov.head` (8.5 MB/rank).
    pub(super) markov_head_fp8: Option<Mxfp8Weight>,
    /// Rows of a block.
    pub(super) rows: usize,
    pub(super) targets: usize,
    pub(super) buffers: Buffers,
    /// Per-sequence CUDA graph cache for the post-ingest draft body.
    pub(super) graphs: Pieces<(u64, usize)>,
}

impl Draft {
    /// The parts this rank holds, and the FP8 copy of its rows of the
    /// model's head, which the pick of a step's largest logit reads too
    /// (`head.rs`).
    pub fn head_copy(&self) -> (Held, Mxfp8Weight) {
        (self.held, self.head)
    }

    /// Whether `token` is one of the model's.
    pub(super) fn holds(&self, token: u32) -> bool {
        (token as usize) < self.markov.vocab
    }

    pub(super) fn norm(
        &self,
        gpu: &dyn GpuBackend,
        x: DevicePtr,
        weight: DevicePtr,
        out: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        let (kernel, weight) = (self.kernels.rms_norm, DenseWeight { weight });
        let (rows, hidden) = (rows as u32, self.shape.hidden as u32);
        rms_norm(
            gpu,
            kernel,
            x,
            &weight,
            out,
            rows,
            hidden,
            self.shape.norm_eps,
            stream,
        )
    }

    /// The word of a pass, which the rank that serves the request says and
    /// the others hear: the token the block starts from, the sequence's
    /// length, and optional batch index (`go == 1` -> `current()`,
    /// `go >= 2` -> `batch_at(go - 2)`), or that there is no pass (`go == 0`).
    pub(super) fn agree(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        said: Option<Option<(u32, usize, Option<usize>)>>,
        stream: u64,
    ) -> Result<Option<(u32, usize, Option<usize>)>> {
        let Some(comm) = comm.filter(|_| self.held.count < PARTS) else {
            return Ok(said.flatten());
        };
        let encode = |v: Option<(u32, usize, Option<usize>)>| -> [u32; 3] {
            match v {
                Some((token, len, None)) => [1u32, token, len as u32],
                Some((token, len, Some(idx))) => [2u32 + idx as u32, token, len as u32],
                None => [0, 0, 0],
            }
        };
        let decode = |w: [u32; 3]| -> Option<(u32, usize, Option<usize>)> {
            match w[0] {
                0 => None,
                1 => Some((w[1], w[2] as usize, None)),
                go => Some((w[1], w[2] as usize, Some((go - 2) as usize))),
            }
        };
        if comm.command_words_max() >= 3 {
            let mut words = [0u32; 3];
            if let Some(said) = said {
                words = encode(said);
                comm.send_command_words(&words)?;
            } else {
                comm.recv_command_words(&mut words)?;
            }
            return Ok(decode(words));
        }
        let word = self.buffers.word.at;
        let mut bytes = [0u8; WORD];
        gpu.synchronize(stream)?;
        if let Some(said) = said {
            for (at, value) in encode(said).into_iter().enumerate() {
                bytes[at * 4..at * 4 + 4].copy_from_slice(&value.to_le_bytes());
            }
            gpu.copy_h2d(&bytes, word)?;
        }
        comm.broadcast(word.0, bytes.len(), 0)?;
        let bytes = self.buffers.word.read(gpu, stream)?;
        let value = |at: usize| u32::from_le_bytes([0, 1, 2, 3].map(|b| bytes[at * 4 + b]));
        Ok(decode([value(0), value(1), value(2)]))
    }

    /// This rank's part of a pass for a sequence of `len` tokens whose next
    /// is `token`: the keys the stages lack, the block through the stages,
    /// and the Markov chain over this rank's parts of the head, a row's
    /// candidates gathered before the next row.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pass(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        token: u32,
        len: usize,
        seq: &mut DraftSeq,
        plan: &Plan,
        stream: u64,
    ) -> Result<()> {
        let (b, k, s) = (&self.buffers, &self.kernels, &self.shape);
        let (rows, hidden) = (self.rows, s.hidden);
        ensure!(
            self.holds(token) && seq.windows.len() == self.stages.len(),
            "deepseek_v41: a draft from token {token} over {} windows",
            seq.windows.len()
        );
        self.ingest(gpu, comm, seq, plan, stream)?;
        // The block: row 0 is the chosen token; rows 1..rows hold pre-filled noise.
        let from = self.embed.offset(token as usize * hidden * 2);
        gpu.copy_d2d_async(from, b.embeds, hidden * 2, stream)?;
        draft_ops::fill_draft_idx(
            gpu,
            &self.own,
            self.stages[0].shared.scratch.idx,
            rows,
            plan.seen.start,
            plan.seen.len(),
            super::cache_recipe::WINDOW,
            stream,
        )?;
        if self.can_graph_body() {
            seq.ran(plan);
            return self.pass_body_graphed(gpu, comm, token, len, seq, stream);
        }
        hc::start(gpu, &k.hc, &s.hc, b.embeds, b.streams, b.pre, rows, stream)?;
        for (stage, window) in self.stages.iter().zip(&seq.windows) {
            stage
                .forward_drafts_prepared(gpu, rows, b.streams, b.pre, *window, len, comm, stream)?;
        }
        seq.ran(plan);
        hc::collapse(
            gpu,
            k.hc.collapse,
            &s.hc,
            b.streams,
            b.pre,
            b.x,
            rows,
            stream,
        )?;
        self.norm(gpu, b.x, self.norm, b.normed, rows, stream)?;
        // The head: the logits of the parts held, then the Markov chain a
        // row at a time, each part's best of a row gathered before the next
        // row reads which token the ranks chose.
        let (m, part_n, bytes) = (&self.markov, self.markov.share(), self.markov.bytes());
        let logits = |part: usize| {
            b.logits
                .offset((part - self.held.first) * rows * part_n * 4)
        };
        if self.head_fp4_l3.is_some() {
            let sc = &self.stages[0].shared.scratch.l3;
            l3::act_quant_mx(
                gpu,
                &self.kernels.l3,
                b.normed,
                sc.act_q,
                sc.act_sf,
                rows,
                hidden,
                stream,
            )?;
        }
        for part in self.held.range() {
            let at = (part - self.held.first) * part_n * hidden;
            if let Some(hl3) = self.head_fp4_l3 {
                let sc = &self.stages[0].shared.scratch.l3;
                draft_ops::fp4_gemv_mx(
                    gpu,
                    &self.own,
                    sc.act_q,
                    sc.act_sf,
                    hl3.data.offset(at / 2),
                    hl3.scales.offset(at / 32),
                    logits(part),
                    rows,
                    part_n,
                    hidden,
                    part_n,
                    stream,
                )?;
            } else {
                let (weights, scales) =
                    (self.head.data.offset(at), self.head.scales.offset(at / 32));
                parts::project_rows(
                    gpu,
                    k.parts.fp8_f32_staged,
                    b.normed,
                    weights,
                    scales,
                    logits(part),
                    4,
                    part_n,
                    rows,
                    part_n,
                    hidden,
                    stream,
                )?;
            }
        }
        let winner = |row: usize| b.winners.offset(row * PARTS * 8);
        let none = DevicePtr::NULL;
        for row in 0..rows {
            let (before, chosen, before_count) = match row {
                0 => (none, none, 0),
                _ => (winner(row - 1), b.drafts.offset((row - 1) * 4), PARTS),
            };
            for (i, part) in self.held.range().enumerate() {
                let (of_row, mine) = (
                    logits(part).offset(row * part_n * 4),
                    b.found.offset(i * bytes),
                );
                if let Some(m_fp8) = self.markov_head_fp8 {
                    let at = i * part_n * m.rank;
                    draft_ops::markov_round_fp8(
                        gpu,
                        &self.own,
                        m,
                        part,
                        m_fp8.data.offset(at),
                        m_fp8.scales.offset(at / 32),
                        of_row,
                        before,
                        mine,
                        chosen,
                        before_count,
                        token,
                        stream,
                    )?;
                } else {
                    draft_ops::markov_round_count(
                        gpu,
                        &self.own,
                        m,
                        part,
                        of_row,
                        before,
                        mine,
                        chosen,
                        before_count,
                        token,
                        stream,
                    )?;
                }
                draft_ops::markov_reduce(
                    gpu,
                    &self.own,
                    mine,
                    winner(row).offset(part * 8),
                    m.candidates(),
                    stream,
                )?;
            }
            parts::gather(gpu, comm, self.held, winner(row), b.recv, 8, 8, stream)?;
        }
        let last = b.drafts.offset((rows - 1) * 4);
        draft_ops::markov_close_count(gpu, &self.own, m, winner(rows - 1), PARTS, last, stream)?;
        if let Some(conf_w) = self.conf_w {
            draft_ops::draft_confidence(
                gpu, &self.own, b.x, m.embed, conf_w, b.drafts, b.conf, rows, token, hidden,
                m.rank, m.vocab, stream,
            )?;
        }
        Ok(())
    }

    /// What a pass left for the host: the rows' drafts and GPU-computed
    /// confidence logits (40 bytes total instead of 51.2 KB).
    pub(super) fn read(&self, gpu: &dyn GpuBackend, stream: u64) -> Result<(Vec<u32>, Vec<f32>)> {
        let (max_draft_b, _) = Buffers::read_layout(MAX_BATCH * self.rows);
        let draft_b = self.rows * 4;
        let read = self.buffers.read.read(gpu, stream)?;
        let drafts = read[..draft_b]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let conf = read[max_draft_b..max_draft_b + draft_b]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((drafts, conf))
    }
}

#[path = "draft_batch.rs"]
mod batch;
#[path = "draft_batch_prep.rs"]
mod batch_prep;
#[path = "draft_graph.rs"]
pub(crate) mod graph;
#[path = "draft_ingest.rs"]
mod ingest;
#[path = "draft_load.rs"]
mod load;
