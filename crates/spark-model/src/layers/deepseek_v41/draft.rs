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
use super::head::HeadFp6;
use super::l3;
use super::parts::{self, Held};
use super::seen::Seen;
use super::weights::{Fp8Proj, Parted, Slice};
use crate::layers::ops::rms_norm;
use crate::model::verify_pieces::Pieces;
use crate::weight_map::{DenseWeight, Mxfp8Weight};

/// Rows a stage's scratch has room for: matches `WINDOW = 128` for batched ingest & `MAX_BATCH * 5`.
pub(super) const BLOCK_ROOM: usize = 128;
/// Maximum sequences proposed in one batched DSpark pass (`16 * 5 = 80`).
pub(super) const MAX_BATCH: usize = 16;
/// Maximum rows proposed in a dynamic single-sequence draft pass (up to 3
/// chained in-distribution 5-row passes: 5 -> 10 -> 15, keeping verify M <= 16
/// inside CUDA-graphed L3 decode).
pub(super) const MAX_SINGLE_ROWS: usize = 15;
/// Maximum rows proposed per sequence in a small-batch (`B <= 3`) draft pass.
pub(super) const MAX_BATCH_WIDE_ROWS: usize = 7;
/// Bytes of the agreement buffer the ranks exchange pass metadata with (`1 + 3*16 = 49` u32s).
pub(super) const WORD: usize = 256;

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
    /// Dedicated `[MAX_BATCH * MAX_SINGLE_ROWS, hidden]` BF16 buffer with noise
    /// pre-filled at stride `MAX_SINGLE_ROWS` for `blk7` batched DSpark propose.
    pub(super) embeds_batch7: DevicePtr,
    /// Dedicated `[MAX_SINGLE_ROWS, hidden]` BF16 buffer for single-seq `blk5/blk7`
    /// with rows `1..MAX_SINGLE_ROWS` pre-filled with noise (isolated from `embeds`).
    pub(super) embeds_single: DevicePtr,
    pub(super) streams: DevicePtr,
    pub(super) pre: DevicePtr,
    pub(super) x: DevicePtr,
    pub(super) normed: DevicePtr,
    pub(super) logits: DevicePtr,
    pub(super) found: DevicePtr,
    pub(super) winners: DevicePtr,
    /// `[max_rows]` f32 exact full-vocab top-2 Markov logit margins (`top1 - top2`).
    pub(super) margins: DevicePtr,
    pub(super) drafts: DevicePtr,
    pub(super) conf: DevicePtr,
    /// Scratch buffers (`21 KiB` total) for exact full-vocab DSpark tree Markov.
    pub(super) tree_found: DevicePtr,
    pub(super) tree_winners: Seen,
    pub(super) tree_parents: DevicePtr,
    /// `[held.total, max_rows, 32]` `(f32_bits, tok)` gathered candidates for 1-gather local Markov.
    pub(super) local_cands: DevicePtr,
    /// `1.5 KiB` readback buffer for 1-CTA GPU-resident `dsv41_markov_tree_local`.
    pub(super) tree_local_out: Seen,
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
    /// Full `[vocab, hidden]` BF16 LM head on GPU (used for exact Top-16 draft rescore).
    pub(super) head_bf16: DevicePtr,
    head: Mxfp8Weight,
    /// Shared MXFP6 E2M3 LM head (`131 MB/rank`, passed to lossless `HeadPick`).
    pub(super) head_fp6: Option<HeadFp6>,
    /// Shared 0-ULP certified MXFP4 E2M1 LM head (`110 MB` TP=3 / `83 MB` TP=4).
    pub(super) head_fp4_cert: Option<super::head::HeadFp4>,
    /// Fast MXFP4 E2M1 draft LM head (`84 MB/rank`, shared with `head_fp4_cert`).
    pub(super) head_fp4: Option<Slice>,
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
    /// Per-sequence CUDA graph cache for the pre-Markov tree head body.
    pub(super) tree_head_graphs: Pieces<(u64, usize)>,
    /// Per-`rows` CUDA graph cache for the fast linear Markov tail (`p0 >= escape`).
    pub(super) tree_tail_graphs: Pieces<usize>,
    /// Per-`(start_row, total_rows)` CUDA graph cache for chained Pass #2/#3 Markov tails.
    pub(super) chain_tail_graphs: Pieces<(usize, usize)>,
    /// Pointer-independent `(batch, rows, m_rounds)` CUDA graph cache for batched `pass_batch`.
    pub(super) batch_graphs: Pieces<(usize, usize, usize)>,
    /// Stashed dynamic speculative tree from the last single-sequence `propose()`.
    pub(super) last_tree: std::sync::Mutex<Option<crate::speculative::draft_tree::DraftTree>>,
    /// Stashed raw confidence features from the last single-sequence linear tail (for online IRLS).
    pub(super) last_linear_feats: std::sync::Mutex<Vec<f32>>,
}

impl Draft {
    /// The parts this rank holds, and the FP8 copy of its rows of the
    /// model's head, which the pick of a step's largest logit reads too
    /// (`head.rs`).
    pub fn head_copy(&self) -> (Held, Mxfp8Weight) {
        (self.held, self.head)
    }

    /// Shared MXFP6 E2M3 LM head table (if built), reused by `HeadPick` without duplicating VRAM.
    pub fn head_fp6(&self) -> Option<HeadFp6> {
        self.head_fp6
    }

    /// Shared 0-ULP certified MXFP4 E2M1 LM head table (if built), reused by `HeadPick`.
    pub fn head_fp4_cert(&self) -> Option<super::head::HeadFp4> {
        self.head_fp4_cert
    }

    /// Whether `token` is one of the model's.
    pub(super) fn holds(&self, token: u32) -> bool {
        (token as usize) < self.markov.vocab
    }

    /// Token offset of `part` within this rank's contiguous held vocab buffers.
    pub(super) fn part_vocab_offset(&self, part: usize) -> usize {
        self.held.vocab_range(self.markov.vocab, part).start
            - self.held.held_vocab_range(self.markov.vocab).start
    }

    /// Device slice of `b.logits` for `part` over `rows` rows.
    pub(super) fn part_logits(&self, part: usize, rows: usize) -> DevicePtr {
        self.buffers
            .logits
            .offset(self.part_vocab_offset(part) * rows * 4)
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
    /// the others hear: `(token, len, batch_idx, pass1_rows, max_total_rows, max_passes)`.
    pub(super) fn agree(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        said: Option<Option<(u32, usize, Option<usize>, usize, usize, usize)>>,
        stream: u64,
    ) -> Result<Option<(u32, usize, Option<usize>, usize, usize, usize)>> {
        let Some(comm) = comm.filter(|_| !self.held.is_whole()) else {
            return Ok(said.flatten());
        };
        let pack_meta = |rows: usize, max_total: usize, max_passes: usize| -> u32 {
            (rows as u32 & 0xFF)
                | ((max_total as u32 & 0xFF) << 8)
                | ((max_passes as u32 & 0xFF) << 16)
        };
        let encode = |v: Option<(u32, usize, Option<usize>, usize, usize, usize)>| -> [u32; 4] {
            match v {
                Some((token, len, None, rows, max_total, max_passes)) => {
                    [1u32, token, len as u32, pack_meta(rows, max_total, max_passes)]
                }
                Some((token, len, Some(idx), rows, max_total, max_passes)) => [
                    2u32 + idx as u32,
                    token,
                    len as u32,
                    pack_meta(rows, max_total, max_passes),
                ],
                None => [0, 0, 0, 0],
            }
        };
        let decode = |w: [u32; 4]| -> Option<(u32, usize, Option<usize>, usize, usize, usize)> {
            let rows = (w[3] & 0xFF) as usize;
            let mt = ((w[3] >> 8) & 0xFF) as usize;
            let max_passes = ((w[3] >> 16) & 0xFF) as usize;
            let max_total = if mt == 0 { rows } else { mt };
            match w[0] {
                0 => None,
                1 => Some((w[1], w[2] as usize, None, rows, max_total, max_passes)),
                go => Some((
                    w[1],
                    w[2] as usize,
                    Some((go - 2) as usize),
                    rows,
                    max_total,
                    max_passes,
                )),
            }
        };
        if comm.command_words_max() >= 4 {
            let mut words = [0u32; 4];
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
        Ok(decode([value(0), value(1), value(2), value(3)]))
    }

    /// Lockstep agreement across all ranks for a chained in-distribution pass:
    /// leader sends `Some(Some((rows_next, prefix)))` to run or `Some(None)` to stop.
    pub(super) fn agree_chain(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        said: Option<Option<(usize, &[u32])>>,
        stream: u64,
    ) -> Result<Option<(usize, Vec<u32>)>> {
        let Some(comm) = comm.filter(|_| !self.held.is_whole()) else {
            return Ok(said.flatten().map(|(r, p)| (r, p.to_vec())));
        };
        const CHAIN_WORDS: usize = 16; // [k, rows_next, prefix[0..14]]
        let encode = |v: Option<(usize, &[u32])>| -> [u32; CHAIN_WORDS] {
            let mut w = [0u32; CHAIN_WORDS];
            if let Some((rows_next, prefix)) = v {
                let k = prefix.len().min(CHAIN_WORDS - 2);
                w[0] = k as u32;
                w[1] = rows_next as u32;
                for (i, &tok) in prefix[..k].iter().enumerate() {
                    w[2 + i] = tok;
                }
            }
            w
        };
        let decode = |w: [u32; CHAIN_WORDS]| -> Option<(usize, Vec<u32>)> {
            let k = w[0] as usize;
            if k == 0 || k > CHAIN_WORDS - 2 {
                return None;
            }
            let rows_next = w[1] as usize;
            Some((rows_next, w[2..2 + k].to_vec()))
        };
        if comm.command_words_max() >= CHAIN_WORDS {
            let mut words = [0u32; CHAIN_WORDS];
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
        let mut words = [0u32; CHAIN_WORDS];
        for (at, slot) in words.iter_mut().enumerate() {
            *slot = u32::from_le_bytes([0, 1, 2, 3].map(|b| bytes[at * 4 + b]));
        }
        Ok(decode(words))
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
        active_rows: usize,
        seq: &mut DraftSeq,
        plan: &Plan,
        stream: u64,
    ) -> Result<()> {
        let (b, k, s) = (&self.buffers, &self.kernels, &self.shape);
        let (rows, hidden) = (active_rows, s.hidden);
        ensure!(
            self.holds(token)
                && (1..=MAX_SINGLE_ROWS).contains(&rows)
                && seq.windows.len() == self.stages.len(),
            "deepseek_v41: a draft of {rows} rows from token {token} over {} windows",
            seq.windows.len()
        );
        self.ingest(gpu, comm, seq, plan, stream)?;
        // The block: row 0 is the chosen token; rows 1..MAX_SINGLE_ROWS hold pre-filled noise.
        let from = self.embed.offset(token as usize * hidden * 2);
        gpu.copy_d2d_async(from, b.embeds_single, hidden * 2, stream)?;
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
        if self.can_graph_body(rows) {
            seq.ran(plan);
            return self.pass_body_graphed(gpu, comm, token, len, rows, seq, stream);
        }
        hc::start(
            gpu,
            &k.hc,
            &s.hc,
            b.embeds_single,
            b.streams,
            b.pre,
            rows,
            stream,
        )?;
        let can_fuse = self.stages.iter().all(|st| st.can_async_hc(rows, None));
        let last_stage = self.stages.len().saturating_sub(1);
        for (i, (stage, window)) in self.stages.iter().zip(&seq.windows).enumerate() {
            stage.forward_drafts_prepared_fused(
                gpu,
                rows,
                b.streams,
                b.pre,
                *window,
                len,
                can_fuse && i > 0,
                can_fuse && i < last_stage,
                comm,
                stream,
            )?;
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
        // The head: MXFP4/FP6 logits, then full-vocab Markov chain across held parts.
        let (m, bytes) = (&self.markov, self.markov.max_bytes(self.held));
        let logits = |part: usize| self.part_logits(part, rows);
        if self.has_fast_head() {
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
            self.project_head_l3(gpu, rows, logits, stream)?;
        } else {
            for part in self.held.range() {
                let range = m.part_range(self.held, part);
                let part_n = range.len();
                let at = self.part_vocab_offset(part) * hidden;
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
        let total_parts = self.held.total;
        let use_top2 = self.markov_head_fp8.is_some();
        let rec_b = if use_top2 { 16 } else { 8 };
        let m_bytes = if use_top2 {
            m.max_bytes_top2(self.held)
        } else {
            bytes
        };
        let winner = |row: usize| b.winners.offset(row * total_parts * rec_b);
        let none = DevicePtr::NULL;
        for row in 0..rows {
            let (before, chosen, margin_out, before_count) = match row {
                0 => (none, none, none, 0),
                _ => (
                    winner(row - 1),
                    b.drafts.offset((row - 1) * 4),
                    b.margins.offset((row - 1) * 4),
                    total_parts,
                ),
            };
            for (i, part) in self.held.range().enumerate() {
                let range = m.part_range(self.held, part);
                let part_n = range.len();
                let (of_row, mine) = (
                    logits(part).offset(row * part_n * 4),
                    b.found.offset(i * m_bytes),
                );
                if let Some(m_fp8) = self.markov_head_fp8 {
                    let at = self.part_vocab_offset(part) * m.rank;
                    draft_ops::markov_round_fp8_top2_ptr_range(
                        gpu,
                        &self.own,
                        m,
                        range.clone(),
                        m_fp8.data.offset(at),
                        m_fp8.scales.offset(at / 32),
                        of_row,
                        before,
                        mine,
                        chosen,
                        margin_out,
                        before_count,
                        token,
                        DevicePtr::NULL,
                        stream,
                    )?;
                    let last_tok_ptr = if row == 0 {
                        DevicePtr::NULL
                    } else {
                        b.drafts.offset((row - 1) * 4)
                    };
                    draft_ops::markov_reduce_top2(
                        gpu,
                        &self.own,
                        mine,
                        winner(row).offset(part * 16),
                        m.candidates_for(part_n),
                        b.normed.offset(row * hidden * 2),
                        self.head_bf16.offset(range.start * hidden * 2),
                        m.head.offset(range.start * m.rank * 2),
                        m.embed,
                        last_tok_ptr,
                        token,
                        range,
                        hidden,
                        m.rank,
                        m.vocab,
                        draft_ops::markov_rescore_k(),
                        stream,
                    )?;
                } else {
                    draft_ops::markov_round_count_range(
                        gpu,
                        &self.own,
                        m,
                        range,
                        of_row,
                        before,
                        mine,
                        chosen,
                        before_count,
                        token,
                        stream,
                    )?;
                    draft_ops::markov_reduce(
                        gpu,
                        &self.own,
                        mine,
                        winner(row).offset(part * 8),
                        m.candidates_for(part_n),
                        stream,
                    )?;
                }
            }
            parts::gather(
                gpu,
                comm,
                self.held,
                winner(row),
                b.recv,
                rec_b,
                rec_b,
                stream,
            )?;
        }
        let last = b.drafts.offset((rows - 1) * 4);
        if use_top2 {
            draft_ops::markov_close_top2(
                gpu,
                &self.own,
                winner(rows - 1),
                total_parts,
                last,
                b.margins.offset((rows - 1) * 4),
                stream,
            )?;
        } else {
            draft_ops::markov_close_count(
                gpu,
                &self.own,
                m,
                winner(rows - 1),
                total_parts,
                last,
                stream,
            )?;
        }
        if let Some(conf_w) = self.conf_w {
            let (m_ptr, m_gain) = if use_top2 {
                (b.margins, super::draft_head::margin_gain())
            } else {
                (DevicePtr::NULL, 0.0)
            };
            draft_ops::draft_confidence_ptr_margin(
                gpu,
                &self.own,
                b.x,
                m.embed,
                conf_w,
                b.drafts,
                b.conf,
                rows,
                token,
                DevicePtr::NULL,
                hidden,
                m.rank,
                m.vocab,
                m_ptr,
                m_gain,
                stream,
            )?;
        }
        Ok(())
    }

    /// Whether the fast SM121 MXFP4/MXFP6 draft LM-head projection is available.
    pub(super) fn has_fast_head(&self) -> bool {
        self.head_fp4.is_some() || self.head_fp6.is_some()
    }

    /// What a pass left for the host: `rows` drafts and GPU-computed confidence logits.
    pub(super) fn read(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        stream: u64,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let max_rows = (MAX_BATCH * self.rows)
            .max(MAX_BATCH * MAX_BATCH_WIDE_ROWS)
            .max(MAX_SINGLE_ROWS);
        let (max_draft_b, _) = Buffers::read_layout(max_rows);
        let draft_b = rows * 4;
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
