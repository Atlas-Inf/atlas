// SPDX-License-Identifier: AGPL-3.0-only

//! Batched cross-sequence DSpark propose (`B = 2..=3`, `B * 5 <= 15` rows):
//! reads `main_proj`, all 3 DSpark stages, the 84 MB MXFP4 L3 head, and the
//! L2-resident FP8 Markov head ONCE across up to 3 sequences, and collapses
//! the 5×B Markov RDMA gathers into 5 tiny (`B * 8`-byte) gathers.

use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::super::cache_recipe::WINDOW;
use super::super::draft_head::worth;
use super::super::draft_ops;
use super::super::draft_ops_batch;
use super::super::draft_seq::{DraftSeq, Plan, tap};
use super::super::hc;
use super::super::l3;
use super::super::parts::{self, PARTS};
use super::batch_prep::BatchItem;
use super::{Buffers, Draft, MAX_BATCH};

impl Draft {
    /// Whether this draft head can run the batched propose path (`B = 2..=3`).
    pub(in super::super) fn can_propose_batch(&self) -> bool {
        self.rows > 0
            && self.rows * MAX_BATCH <= l3::L3_DECODE_MAX_M
            && self.head_fp4_l3.is_some()
            && self.markov_head_fp8.is_some()
    }

    /// Run one batched DSpark pass for `B = 2..=MAX_BATCH` sequences in lockstep
    /// across all ranks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pass_batch(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        tokens: &[u32],
        lens: &[usize],
        seqs: &mut [&mut DraftSeq],
        plans: &[Plan],
        stream: u64,
    ) -> Result<()> {
        let batch = seqs.len();
        let rows = self.rows;
        let total_rows = batch * rows;
        let (b, k, s) = (&self.buffers, &self.kernels, &self.shape);
        let hidden = s.hidden;
        ensure!(
            (2..=MAX_BATCH).contains(&batch)
                && tokens.len() == batch
                && lens.len() == batch
                && plans.len() == batch,
            "deepseek_v41: draft pass_batch invalid batch={batch}"
        );
        let seq_refs: Vec<&DraftSeq> = seqs.iter().map(|s| &**s).collect();
        self.ingest_batch(gpu, comm, &seq_refs, plans, stream)?;

        // Anchor token embeddings into row `i * rows` (noise rows already pre-filled).
        let mut tok_bytes = Vec::with_capacity(batch * 4);
        let mut pos_host = Vec::with_capacity(total_rows);
        let mut pos_bytes = Vec::with_capacity(total_rows * 4);
        let mut idx_meta = Vec::with_capacity(batch * 8);
        for i in 0..batch {
            let tok = tokens[i];
            tok_bytes.extend_from_slice(&tok.to_le_bytes());
            let from = self.embed.offset(tok as usize * hidden * 2);
            let dst = b.embeds.offset(i * rows * hidden * 2);
            gpu.copy_d2d_async(from, dst, hidden * 2, stream)?;
            for r in 0..rows {
                let p = (lens[i] + r) as u32;
                pos_host.push(p);
                pos_bytes.extend_from_slice(&p.to_le_bytes());
            }
            idx_meta.extend_from_slice(&(plans[i].seen.start as u32).to_le_bytes());
        }
        for plan in plans {
            idx_meta.extend_from_slice(&(plan.seen.len() as u32).to_le_bytes());
        }
        gpu.copy_h2d_async(&tok_bytes, b.batch_tokens, stream)?;
        gpu.copy_h2d_async(
            &pos_bytes,
            self.stages[0].shared.scratch.step_positions,
            stream,
        )?;
        gpu.copy_h2d_async(&idx_meta, b.batch_idx_meta, stream)?;
        draft_ops_batch::fill_draft_idx_batch(
            gpu,
            &self.own,
            self.stages[0].shared.scratch.idx,
            b.batch_idx_meta,
            b.batch_idx_meta.offset(batch * 4),
            batch,
            rows,
            WINDOW,
            stream,
        )?;

        // 3 DSpark stages, reading every weight ONCE across all `B` sequences.
        hc::start(
            gpu, &k.hc, &s.hc, b.embeds, b.streams, b.pre, total_rows, stream,
        )?;
        let mut stage_wins = Vec::with_capacity(batch);
        for (stage_idx, stage) in self.stages.iter().enumerate() {
            stage_wins.clear();
            for seq in seqs.iter() {
                stage_wins.push(seq.windows[stage_idx]);
            }
            stage.forward_drafts_batch(
                gpu,
                rows,
                &stage_wins,
                &pos_host,
                b.streams,
                b.pre,
                comm,
                stream,
            )?;
        }
        for (seq, plan) in seqs.iter_mut().zip(plans) {
            seq.ran(plan);
        }
        hc::collapse(
            gpu,
            k.hc.collapse,
            &s.hc,
            b.streams,
            b.pre,
            b.x,
            total_rows,
            stream,
        )?;
        self.norm(gpu, b.x, self.norm, b.normed, total_rows, stream)?;

        // MXFP4 L3 head: reads the 84 MB head ONCE for all `B * rows <= 15` rows!
        let (m, part_n, bytes) = (&self.markov, self.markov.share(), self.markov.bytes());
        let hl3 = self
            .head_fp4_l3
            .context("batched draft requires head_fp4_l3")?;
        let m_fp8 = self
            .markov_head_fp8
            .context("batched draft requires markov_head_fp8")?;
        let logits = |part: usize| {
            b.logits
                .offset((part - self.held.first) * total_rows * part_n * 4)
        };
        let sc = &self.stages[0].shared.scratch.l3;
        l3::act_quant_mx(
            gpu,
            &self.kernels.l3,
            b.normed,
            sc.act_q,
            sc.act_sf,
            total_rows,
            hidden,
            stream,
        )?;
        for part in self.held.range() {
            let at = (part - self.held.first) * part_n * hidden;
            draft_ops::fp4_gemv_mx(
                gpu,
                &self.own,
                sc.act_q,
                sc.act_sf,
                hl3.data.offset(at / 2),
                hl3.scales.offset(at / 32),
                logits(part),
                total_rows,
                part_n,
                hidden,
                part_n,
                stream,
            )?;
        }

        // Batched 5-round Markov chain: 5 gathers of `B * 8` B instead of `5 * B`.
        let winner_row = |row: usize| b.winners.offset(row * PARTS * batch * 8);
        let none = DevicePtr::NULL;
        for row in 0..rows {
            let (before, chosen, tok_ptr) = match row {
                0 => (none, none, b.batch_tokens),
                _ => (winner_row(row - 1), b.drafts, none),
            };
            for (i, part) in self.held.range().enumerate() {
                let mine = b.found.offset(i * batch * bytes);
                let at = i * part_n * m.rank;
                draft_ops_batch::markov_round_fp8_batch(
                    gpu,
                    &self.own,
                    m,
                    part,
                    m_fp8.data.offset(at),
                    m_fp8.scales.offset(at / 32),
                    logits(part),
                    before,
                    mine,
                    chosen,
                    tok_ptr,
                    batch,
                    rows,
                    row,
                    stream,
                )?;
                draft_ops_batch::markov_reduce_batch(
                    gpu,
                    &self.own,
                    mine,
                    winner_row(row).offset(part * batch * 8),
                    batch,
                    m.candidates(),
                    stream,
                )?;
            }
            let g_bytes = batch * 8;
            parts::gather(
                gpu,
                comm,
                self.held,
                winner_row(row),
                b.recv,
                g_bytes,
                g_bytes,
                stream,
            )?;
        }
        draft_ops_batch::markov_close_batch(
            gpu,
            &self.own,
            winner_row(rows - 1),
            b.drafts,
            batch,
            rows,
            stream,
        )?;
        if let Some(conf_w) = self.conf_w {
            draft_ops_batch::draft_confidence_batch(
                gpu,
                &self.own,
                b.x,
                m.embed,
                conf_w,
                b.drafts,
                b.conf,
                b.batch_tokens,
                batch,
                rows,
                hidden,
                m.rank,
                m.vocab,
                stream,
            )?;
        }
        Ok(())
    }

    fn read_batch(
        &self,
        gpu: &dyn GpuBackend,
        batch: usize,
        stream: u64,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let (max_draft_b, _) = Buffers::read_layout(MAX_BATCH * self.rows);
        let take_b = batch * self.rows * 4;
        let read = self.buffers.read.read(gpu, stream)?;
        let drafts = read[..take_b]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let conf = read[max_draft_b..max_draft_b + take_b]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((drafts, conf))
    }

    /// Head-rank entry point for [`DraftProposer::propose_batch`].
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn propose_batch_impl(
        &self,
        last_tokens: &[u32],
        positions: &[usize],
        num_drafts: usize,
        floor_val: f32,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        stream: u64,
        out_conf: Option<&mut Vec<Vec<f32>>>,
        grammar_bitmasks: Option<&[Option<Vec<i32>>]>,
    ) -> Result<Option<Vec<Vec<u32>>>> {
        let batch = last_tokens.len();
        let indices = tap().take_selected_batch();
        let has_grammar = grammar_bitmasks.is_some_and(|m| m.iter().any(Option::is_some));
        let ready = self.can_propose_batch()
            && (2..=MAX_BATCH).contains(&batch)
            && !has_grammar
            && (self.held.count == PARTS || comm.is_some())
            && last_tokens.iter().all(|&t| self.holds(t));

        let prepared: Option<(Vec<BatchItem>, Vec<Arc<Mutex<DraftSeq>>>, Vec<Plan>)> = if ready
            && let Some(idxs) = indices
            && idxs.len() == batch
        {
            let mut seqs: Vec<Arc<Mutex<DraftSeq>>> = Vec::with_capacity(batch);
            let mut plans = Vec::with_capacity(batch);
            let mut meta = Vec::with_capacity(batch);
            let mut ok = true;
            for i in 0..batch {
                let Some(seq) = tap().batch_at(idxs[i]) else {
                    ok = false;
                    break;
                };
                if seqs.iter().any(|prev| Arc::ptr_eq(prev, &seq)) {
                    ok = false;
                    break;
                }
                let Some(plan) = seq.lock().expect("draft sequence").plan(positions[i]) else {
                    ok = false;
                    break;
                };
                meta.push((idxs[i], last_tokens[i], positions[i]));
                seqs.push(seq);
                plans.push(plan);
            }
            ok.then_some((meta, seqs, plans))
        } else {
            None
        };

        let said = prepared.as_ref().map(|(m, _, _)| m.as_slice());
        self.agree_batch(gpu, comm, Some(said), stream)?;
        let Some((_, seq_arcs, plans)) = prepared else {
            return Ok(None);
        };
        {
            let mut guards: Vec<_> = seq_arcs
                .iter()
                .map(|a| a.lock().expect("draft sequence"))
                .collect();
            let mut refs: Vec<&mut DraftSeq> = guards.iter_mut().map(|g| &mut **g).collect();
            self.pass_batch(gpu, comm, last_tokens, positions, &mut refs, &plans, stream)?;
        }
        let (all_drafts, all_conf) = self.read_batch(gpu, batch, stream)?;
        let most = num_drafts.min(self.rows);
        let mut results = Vec::with_capacity(batch);
        let mut confs_out = Vec::with_capacity(batch);
        for i in 0..batch {
            let base = i * self.rows;
            let mut d: Vec<u32> = all_drafts[base..base + self.rows]
                .iter()
                .copied()
                .take_while(|&t| self.holds(t))
                .collect();
            let mut c: Vec<f32> = all_conf[base..base + d.len()].to_vec();
            let keep = worth(&c, floor_val, most);
            d.truncate(keep);
            c.truncate(keep);
            results.push(d);
            confs_out.push(c);
        }
        if let Some(oc) = out_conf {
            *oc = confs_out;
        }
        Ok(Some(results))
    }

    /// Worker-rank counterpart of [`Self::propose_batch_impl`].
    pub(in super::super) fn serve_batch(
        &self,
        gpu: &dyn GpuBackend,
        comm: &dyn CommBackend,
        stream: u64,
    ) -> Result<()> {
        let Some(items) = self.agree_batch(gpu, Some(comm), None, stream)? else {
            return Ok(());
        };
        let mut seq_arcs = Vec::with_capacity(items.len());
        let mut tokens = Vec::with_capacity(items.len());
        let mut lens = Vec::with_capacity(items.len());
        for (idx, tok, len) in items {
            let seq = tap().batch_at(idx).with_context(|| {
                format!("deepseek_v41: batched draft pass missing batch seq {idx}")
            })?;
            seq_arcs.push(seq);
            tokens.push(tok);
            lens.push(len);
        }
        let mut guards: Vec<_> = seq_arcs
            .iter()
            .map(|a| a.lock().expect("draft sequence"))
            .collect();
        let mut plans = Vec::with_capacity(guards.len());
        for (g, &len) in guards.iter().zip(&lens) {
            let plan = g.plan(len).with_context(|| {
                format!("deepseek_v41: batched draft pass after {len} tokens not run on worker")
            })?;
            plans.push(plan);
        }
        let mut refs: Vec<&mut DraftSeq> = guards.iter_mut().map(|g| &mut **g).collect();
        self.pass_batch(gpu, Some(comm), &tokens, &lens, &mut refs, &plans, stream)
    }
}
