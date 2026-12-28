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
use super::super::draft_head::gate_choice;
use super::super::draft_ops_batch;
use super::super::draft_seq::{DraftSeq, Plan, tap};
use super::super::hc;
use super::super::l3;
use super::super::parts;
use super::batch_prep::BatchItem;
use super::{BLOCK_ROOM, Buffers, Draft, MAX_BATCH, MAX_BATCH_WIDE_ROWS, MAX_SINGLE_ROWS};

impl Draft {
    /// Whether this draft head can run the batched propose path (`B = 2..=16`).
    pub(in super::super) fn can_propose_batch(&self) -> bool {
        self.rows > 0
            && self.rows * MAX_BATCH <= BLOCK_ROOM
            && self.has_fast_head()
            && self.markov_head_fp8.is_some()
    }

    /// Run one batched DSpark pass for `B = 2..=MAX_BATCH` sequences in lockstep
    /// across all ranks (`rows` is `self.rows` or `MAX_SINGLE_ROWS`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pass_batch(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        rows: usize,
        active_markov: usize,
        tokens: &[u32],
        lens: &[usize],
        seqs: &mut [&mut DraftSeq],
        plans: &[Plan],
        stream: u64,
    ) -> Result<()> {
        let batch = seqs.len();
        let total_rows = batch * rows;
        let (b, k, s) = (&self.buffers, &self.kernels, &self.shape);
        let hidden = s.hidden;
        let embeds = if rows == MAX_BATCH_WIDE_ROWS {
            b.embeds_batch7
        } else {
            b.embeds
        };
        ensure!(
            (2..=MAX_BATCH).contains(&batch)
                && (rows == self.rows || rows == MAX_BATCH_WIDE_ROWS)
                && total_rows <= BLOCK_ROOM
                && tokens.len() == batch
                && lens.len() == batch
                && plans.len() == batch,
            "deepseek_v41: draft pass_batch invalid batch={batch} rows={rows}"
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
            let dst = embeds.offset(i * rows * hidden * 2);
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

        // 3 DSpark stages + head + batched Markov + confidence, CUDA-graphed
        // pointer-independently per `(batch, rows, m_rounds)` via bank-0 `multi_meta`.
        let m_rounds = active_markov.clamp(1, rows);
        let sc = &self.stages[0].shared.scratch;
        let use_graph = !super::graph::graphs_disabled()
            && !super::super::profile::active()
            && total_rows <= l3::L3_WIDE_L1_MAX_M;
        let mut stage_wins = Vec::with_capacity(batch);
        if use_graph {
            sc.multi_meta
                .prepare_bank0(gpu, 0..self.stages.len(), stream)?;
            for (stage_idx, stage) in self.stages.iter().enumerate() {
                stage_wins.clear();
                for seq in seqs.iter() {
                    stage_wins.push(seq.windows[stage_idx]);
                }
                stage.stage_draft_batch_meta(gpu, rows, &stage_wins, &pos_host, stream)?;
            }
            sc.beside.join_bg_if_dirty(gpu, stream)?;
            self.batch_graphs
                .run_with((batch, rows, m_rounds), gpu, comm, stream, |c| {
                    self.pass_batch_body_dev(gpu, c, batch, rows, m_rounds, embeds, stream)
                })?;
            sc.multi_meta.mark_bank0_launched(gpu, stream)?;
            for (seq, plan) in seqs.iter_mut().zip(plans) {
                seq.ran(plan);
            }
            return Ok(());
        }

        sc.flip_multi_meta_bank();
        hc::start(
            gpu, &k.hc, &s.hc, embeds, b.streams, b.pre, total_rows, stream,
        )?;
        let can_fuse = self
            .stages
            .iter()
            .all(|st| st.can_async_hc(total_rows, None));
        let last_stage = self.stages.len().saturating_sub(1);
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
                can_fuse && stage_idx > 0,
                can_fuse && stage_idx < last_stage,
                comm,
                stream,
            )?;
        }
        for (seq, plan) in seqs.iter_mut().zip(plans) {
            seq.ran(plan);
        }
        self.pass_batch_tail_dev(gpu, comm, batch, rows, m_rounds, stream)
    }

    /// Graph-capturable body of [`Self::pass_batch`]: all 3 stages (reading
    /// pre-staged bank-0 `multi_meta`) + collapse + norm + L3 head + batched
    /// Markov + confidence with ZERO host copies or host syncs.
    #[allow(clippy::too_many_arguments)]
    fn pass_batch_body_dev(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        batch: usize,
        rows: usize,
        m_rounds: usize,
        embeds: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let total_rows = batch * rows;
        let (b, k, s) = (&self.buffers, &self.kernels, &self.shape);
        let sc = &self.stages[0].shared.scratch;
        hc::start(
            gpu, &k.hc, &s.hc, embeds, b.streams, b.pre, total_rows, stream,
        )?;
        let can_fuse = self
            .stages
            .iter()
            .all(|st| st.can_async_hc(total_rows, None));
        let last_stage = self.stages.len().saturating_sub(1);
        for (stage_idx, stage) in self.stages.iter().enumerate() {
            let m_dev = sc.multi_meta_ptr(0, stage.index, 2);
            stage.forward_drafts_batch_staged(
                gpu,
                rows,
                batch,
                m_dev,
                b.streams,
                b.pre,
                can_fuse && stage_idx > 0,
                can_fuse && stage_idx < last_stage,
                comm,
                stream,
            )?;
        }
        sc.beside.join_bg_if_dirty(gpu, stream)?;
        self.pass_batch_tail_dev(gpu, comm, batch, rows, m_rounds, stream)
    }

    /// Post-stage collapse, norm, L3 head, batched FP8 Markov chain, and confidence.
    #[allow(clippy::too_many_arguments)]
    fn pass_batch_tail_dev(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        batch: usize,
        rows: usize,
        m_rounds: usize,
        stream: u64,
    ) -> Result<()> {
        let total_rows = batch * rows;
        let (b, k, s) = (&self.buffers, &self.kernels, &self.shape);
        let hidden = s.hidden;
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

        // Fast L3/L1 head + exact batched full-vocab FP8 top-2 Markov chain across all `B` sequences.
        let use_local = draft_ops_batch::markov_local_enabled();
        let (m, bytes) = (
            &self.markov,
            if use_local {
                self.markov.max_bytes(self.held)
            } else {
                self.markov.max_bytes_top2(self.held)
            },
        );
        let logits = |part: usize| self.part_logits(part, total_rows);
        let m_fp8 = self
            .markov_head_fp8
            .context("batched draft requires markov_head_fp8")?;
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
        self.project_head_l3(gpu, total_rows, logits, stream)?;
        let total_parts = self.held.total;
        if use_local {
            let cand_stride = total_rows * draft_ops_batch::MARKOV_LOCAL_K * 8;
            for part in self.held.range() {
                draft_ops_batch::markov_topk_local(
                    gpu,
                    &self.own,
                    m,
                    self.held,
                    part,
                    logits(part),
                    b.local_cands.offset(part * cand_stride),
                    total_rows,
                    stream,
                )?;
            }
            parts::gather(
                gpu,
                comm,
                self.held,
                b.local_cands,
                b.recv,
                cand_stride,
                cand_stride,
                stream,
            )?;
            draft_ops_batch::markov_chain_local(
                gpu,
                &self.own,
                m,
                b.local_cands,
                b.batch_tokens,
                b.drafts,
                total_parts,
                batch,
                rows,
                0,
                stream,
            )?;
        } else {
            let winner_row = |row: usize| b.winners.offset(row * total_parts * batch * 16);
            let none = DevicePtr::NULL;
            for row in 0..m_rounds {
                let (before, chosen, margins, tok_ptr) = match row {
                    0 => (none, none, none, b.batch_tokens),
                    _ => (winner_row(row - 1), b.drafts, b.margins, none),
                };
                for (i, part) in self.held.range().enumerate() {
                    let range = m.part_range(self.held, part);
                    let part_n = range.len();
                    let mine = b.found.offset(i * batch * bytes);
                    let at = self.part_vocab_offset(part) * m.rank;
                    draft_ops_batch::markov_round_fp8_batch_top2(
                        gpu,
                        &self.own,
                        m,
                        self.held,
                        part,
                        m_fp8.data.offset(at),
                        m_fp8.scales.offset(at / 32),
                        logits(part),
                        before,
                        mine,
                        chosen,
                        margins,
                        tok_ptr,
                        batch,
                        rows,
                        row,
                        stream,
                    )?;
                    draft_ops_batch::markov_reduce_batch_top2(
                        gpu,
                        &self.own,
                        mine,
                        winner_row(row).offset(part * batch * 16),
                        batch,
                        m.candidates_for(part_n),
                        b.normed,
                        self.head_bf16.offset(range.start * hidden * 2),
                        m.head.offset(range.start * m.rank * 2),
                        m.embed,
                        b.drafts,
                        b.batch_tokens,
                        rows,
                        row,
                        range,
                        hidden,
                        m.rank,
                        m.vocab,
                        super::super::draft_ops::markov_rescore_k(),
                        stream,
                    )?;
                }
                let g_bytes = batch * 16;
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
            draft_ops_batch::markov_close_batch_top2(
                gpu,
                &self.own,
                winner_row(m_rounds - 1),
                b.drafts,
                b.margins,
                total_parts,
                batch,
                rows,
                m_rounds - 1,
                stream,
            )?;
        }
        if let Some(conf_w) = self.conf_w {
            let (m_ptr, m_gain) = if use_local {
                (DevicePtr::NULL, 0.0)
            } else {
                (b.margins, super::super::draft_head::margin_gain())
            };
            draft_ops_batch::draft_confidence_batch_margin(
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
                m_rounds,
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

    fn read_batch(
        &self,
        gpu: &dyn GpuBackend,
        batch: usize,
        rows: usize,
        stream: u64,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let max_rows = (MAX_BATCH * self.rows)
            .max(MAX_BATCH * MAX_BATCH_WIDE_ROWS)
            .max(MAX_SINGLE_ROWS);
        let (max_draft_b, _) = Buffers::read_layout(max_rows);
        let take_b = batch * rows * 4;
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
            && (self.held.is_whole() || comm.is_some())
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

        let batch_rows = if num_drafts > self.rows
            && batch * MAX_BATCH_WIDE_ROWS <= l3::L3_WIDE_L1_MAX_M
        {
            MAX_BATCH_WIDE_ROWS
        } else {
            self.rows
        };
        let active_markov = num_drafts.clamp(1, batch_rows);
        let said = prepared
            .as_ref()
            .map(|(m, _, _)| (batch_rows, active_markov, m.as_slice()));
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
            self.pass_batch(
                gpu,
                comm,
                batch_rows,
                active_markov,
                last_tokens,
                positions,
                &mut refs,
                &plans,
                stream,
            )?;
        }
        let (all_drafts, all_conf) = self.read_batch(gpu, batch, batch_rows, stream)?;
        let most = active_markov;
        let mut results = Vec::with_capacity(batch);
        let mut confs_out = Vec::with_capacity(batch);
        // When `out_conf.is_some()` and `DeadRows` (default ON) or `DCUT_ADAPTIVE`
        // handles multi-seq pruning, pass ALL `active_markov` drafts with their
        // calibrated per-position log-probabilities up to `mtp_dcut` so DeadRows
        // masks dead rows in routed MoE without graph churn or double-pruning!
        static DEAD_ROWS_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dead_rows_on = *DEAD_ROWS_ON.get_or_init(|| {
            std::env::var("ATLAS_DSV41_DEAD_ROWS_TAU")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .map_or(false, |t| t > 0.0)
                || std::env::var("ATLAS_MTP_DCUT_ADAPTIVE").as_deref() == Ok("1")
        });
        static DCUT_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dcut_on = *DCUT_ON.get_or_init(|| std::env::var_os("ATLAS_NO_MTP_DCUT").is_none());
        static DCUT_MIN_SEQS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let dcut_min_seqs = *DCUT_MIN_SEQS.get_or_init(|| {
            std::env::var("ATLAS_MTP_DCUT_MIN_SEQS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(1)
        });
        // Defer batch pruning to `mtp_dcut` whenever `out_conf.is_some()` and
        // `mtp_dcut` will actually prune this batch (`batch >= max(3, dcut_min_seqs)`
        // under D-Cut, or `batch >= 2` when DeadRows / Adaptive handles `C=2`),
        // eliminating both double-pruning and unpruned gaps (when `batch < dcut_min_seqs`).
        let dcut_handles_batch = out_conf.is_some()
            && ((dead_rows_on && batch >= 2) || (dcut_on && batch >= dcut_min_seqs.max(3)));
        for i in 0..batch {
            let base = i * batch_rows;
            let mut d: Vec<u32> = all_drafts[base..base + active_markov]
                .iter()
                .copied()
                .take_while(|&t| self.holds(t))
                .collect();
            let c: Vec<f32> = all_conf[base..base + d.len()].to_vec();
            let keep = if dcut_handles_batch {
                d.len().min(most)
            } else {
                gate_choice(&c, most, batch)
            };
            d.truncate(keep);
            // Convert calibrated DSpark confidence logits into log-probabilities
            // (<= 0.0) so `mtp_dcut` / `DeadRows` rank true conditional survival
            // probabilities and positive logits never collide with `COPY_CONF`.
            let lp: Vec<f32> = c[..keep]
                .iter()
                .enumerate()
                .map(|(j, &raw_z)| {
                    let z = super::super::draft_head::calibrate_conf_logit(j, raw_z);
                    if z >= 0.0 {
                        -(-z).exp().ln_1p()
                    } else {
                        z - z.exp().ln_1p()
                    }
                })
                .collect();
            results.push(d);
            confs_out.push(lp);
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
        let Some((batch_rows, active_markov, items)) =
            self.agree_batch(gpu, Some(comm), None, stream)?
        else {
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
        self.pass_batch(
            gpu,
            Some(comm),
            batch_rows,
            active_markov,
            &tokens,
            &lens,
            &mut refs,
            &plans,
            stream,
        )
    }
}
