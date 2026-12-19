// SPDX-License-Identifier: AGPL-3.0-only

//! Dynamic confidence-guided exact full-vocab Speculative Tree builder for
//! DeepSeek-V4.1-Flash DSpark (`dsv41_markov_tree_fp8` + `dsv41_markov_tree_reduce`).
//!
//! After DSpark's 3 stages + `head_fp4` produce `b.logits [rows, vocab / 4]`,
//! expands up to `MAX_PARENTS = 4` frontier parents per depth in ONE batched
//! full-vocab FP8 Markov launch + 1 tiny `P * 40 B` RDMA gather per depth.
//! Every rank sees identical gathered records, so all ranks run the exact same
//! deterministic frontier expansion with ZERO extra cross-rank broadcasts.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use anyhow::{Context, Result};
use spark_comm::CommBackend;
use spark_runtime::gpu::GpuBackend;
use spark_runtime::kernel_args::KernelLaunch;

use super::draft::Draft;
use super::draft_head::gate_choice;
use super::draft_ops::{self, MARKOV_THREADS};
use super::draft_seq::{DraftSeq, Plan};
use super::hc;
use super::l3;
use super::parts::{self, PARTS};
use crate::speculative::draft_tree::{DraftTree, MAX_ROWS as TREE_MAX_ROWS, rows_lever};
use spark_runtime::gpu::DevicePtr;

/// Maximum frontier parents expanded in parallel at one tree depth.
pub(super) const TREE_MAX_PARENTS: usize = 4;
/// Top-K candidates returned per (parent, rank).
const TREE_K: usize = 4;
/// Words (`u32`) per `(parent, block/rank)` record: 4 * (val, tok) + (max, sum_exp).
pub(super) const TREE_REC_U32: usize = 10;
/// Bytes per `(parent, rank)` record (`40 B`).
pub(super) const TREE_REC_BYTES: usize = TREE_REC_U32 * 4;
const NO_TOKEN: u32 = u32::MAX;

#[derive(Clone, Debug)]
struct LatticeNode {
    depth: usize,
    token: u32,
    path_prob: f64,
    children: Vec<usize>,
}

#[derive(Clone, Copy)]
struct HeapItem {
    prob: f64,
    node: usize,
    depth: usize,
    token: u32,
}

impl PartialEq for HeapItem {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, o: &Self) -> Ordering {
        self.prob
            .total_cmp(&o.prob)
            .then_with(|| o.depth.cmp(&self.depth))
            .then_with(|| o.token.cmp(&self.token))
    }
}

/// Merge `PARTS` rank records (`[PARTS, P, 10]` u32) for parent `p` into
/// exact global top-`TREE_K` `(token, probability)` pairs using exact full-vocab
/// log-sum-exp softmax across all ranks.
#[cfg(test)]
pub(super) fn merge_parent_records(
    words: &[u32],
    p: usize,
    num_parents: usize,
    vocab: u32,
    temp: f64,
) -> Vec<(u32, f64)> {
    merge_parent_records_n(words, PARTS, p, num_parents, vocab, temp)
}

/// Like [`merge_parent_records`] over `num_parts` rank records (`3` or `4`).
pub(super) fn merge_parent_records_n(
    words: &[u32],
    num_parts: usize,
    p: usize,
    num_parents: usize,
    vocab: u32,
    temp: f64,
) -> Vec<(u32, f64)> {
    let mut cands: Vec<(f32, u32)> = Vec::with_capacity(num_parts * TREE_K);
    let mut g_max = f64::NEG_INFINITY;
    let mut rank_ms = [(f64::NEG_INFINITY, 0.0f64); PARTS];
    for (rank, slot) in rank_ms.iter_mut().enumerate().take(num_parts) {
        let base = (rank * num_parents + p) * TREE_REC_U32;
        for k in 0..TREE_K {
            let v = f32::from_bits(words[base + 2 * k]);
            let tok = words[base + 2 * k + 1];
            if tok != NO_TOKEN && tok < vocab && v.is_finite() {
                cands.push((v, tok));
            }
        }
        let rm = f32::from_bits(words[base + 8]) as f64;
        let rs = f32::from_bits(words[base + 9]) as f64;
        if rm.is_finite() && rs > 0.0 {
            *slot = (rm, rs);
            if rm > g_max {
                g_max = rm;
            }
        }
    }
    if cands.is_empty() || !g_max.is_finite() {
        return Vec::new();
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    cands.dedup_by_key(|x| x.1);
    cands.truncate(TREE_K);

    let mut z = 0.0f64;
    for &(rm, rs) in &rank_ms[..num_parts] {
        if rs > 0.0 {
            z += rs * (rm - g_max).exp();
        }
    }
    if !(z > 0.0 && z.is_finite()) {
        return vec![(cands[0].1, 1.0)];
    }
    // Calibrate softmax sharpness (`temp` = 1.0 exact, > 1.0 slightly more conservative).
    let inv_t = 1.0 / temp.max(0.1);
    let raw: Vec<(u32, f64)> = cands
        .iter()
        .map(|&(v, tok)| {
            let p_exact = (((v as f64) - g_max).exp() / z).clamp(0.0, 1.0);
            let p_cal = if (inv_t - 1.0).abs() < 1e-6 {
                p_exact
            } else {
                p_exact.powf(inv_t)
            };
            (tok, p_cal)
        })
        .collect();
    let sum_p: f64 = raw.iter().map(|&(_, p)| p).sum();
    if sum_p > 1.0 {
        raw.into_iter().map(|(t, p)| (t, p / sum_p)).collect()
    } else {
        raw
    }
}

/// Calibrated GB10 L3 tree step cost `(base_ms, new_depth_ms, sibling_ms, hi8_ms)`.
/// Override via `ATLAS_DFLASH_TREE_COST=base,depth,sib[,hi8]` for rapid A/B sweeps.
fn tree_cost_model() -> (f64, f64, f64, f64) {
    static COST: std::sync::OnceLock<(f64, f64, f64, f64)> = std::sync::OnceLock::new();
    *COST.get_or_init(|| {
        let def = (20.0, 2.8, 2.2, 3.2);
        let Ok(raw) = std::env::var("ATLAS_DFLASH_TREE_COST") else {
            return def;
        };
        let vals: Vec<f64> = raw
            .split(',')
            .filter_map(|p| p.trim().parse::<f64>().ok())
            .collect();
        match vals.as_slice() {
            [b, d, s] if *b > 0.0 => (*b, *d, *s, def.3),
            [b, d, s, h] if *b > 0.0 => (*b, *d, *s, *h),
            _ => def,
        }
    })
}

/// Select the throughput-optimal subset of up to `max_rows` nodes in DFS pre-order.
fn select_optimal_tree(lattice: &[LatticeNode], max_rows: usize) -> DraftTree {
    let cap = max_rows.clamp(2, TREE_MAX_ROWS).min(lattice.len());
    let mut heap = BinaryHeap::new();
    for &c in &lattice[0].children {
        let n = &lattice[c];
        heap.push(HeapItem {
            prob: n.path_prob,
            node: c,
            depth: n.depth,
            token: n.token,
        });
    }
    let (base_ms, depth_ms, sib_ms, hi8_ms) = tree_cost_model();
    let mut order = Vec::with_capacity(cap);
    order.push(0usize);
    let (mut exp_tok, mut best_len, mut best_rate, mut cur_ms) =
        (1.0f64, 1usize, 1.0f64 / base_ms, base_ms);
    let mut depth_counts = [0usize; 16];
    depth_counts[0] = 1;
    while order.len() < cap {
        let Some(top) = heap.pop() else { break };
        order.push(top.node);
        exp_tok += top.prob;
        // Crossing M=9 enables the second 8-row half-tile and grows unique experts.
        if order.len() == 9 {
            cur_ms += hi8_ms;
        }
        cur_ms += if depth_counts[top.depth] == 0 {
            depth_ms
        } else {
            sib_ms
        };
        depth_counts[top.depth] += 1;
        let rate = exp_tok / cur_ms;
        if rate > best_rate {
            best_rate = rate;
            best_len = order.len();
        }
        for &c in &lattice[top.node].children {
            let n = &lattice[c];
            heap.push(HeapItem {
                prob: n.path_prob,
                node: c,
                depth: n.depth,
                token: n.token,
            });
        }
    }
    let keep_len = best_len.max(2.min(order.len()));
    let mut is_kept = vec![false; lattice.len()];
    for &idx in &order[..keep_len] {
        is_kept[idx] = true;
    }
    let (mut tokens, mut parent, mut depth) = (
        Vec::with_capacity(keep_len),
        Vec::with_capacity(keep_len),
        Vec::with_capacity(keep_len),
    );
    fn dfs(
        u: usize,
        p_out: i32,
        lat: &[LatticeNode],
        kept: &[bool],
        tok: &mut Vec<u32>,
        par: &mut Vec<i32>,
        dep: &mut Vec<u8>,
    ) {
        let my_row = tok.len() as i32;
        tok.push(lat[u].token);
        par.push(p_out);
        dep.push(lat[u].depth as u8);
        let mut kids: Vec<usize> = lat[u]
            .children
            .iter()
            .copied()
            .filter(|&c| kept[c])
            .collect();
        kids.sort_by(|&a, &b| {
            lat[b]
                .path_prob
                .total_cmp(&lat[a].path_prob)
                .then_with(|| lat[a].token.cmp(&lat[b].token))
        });
        for c in kids {
            dfs(c, my_row, lat, kept, tok, par, dep);
        }
    }
    dfs(
        0,
        -1,
        lattice,
        &is_kept,
        &mut tokens,
        &mut parent,
        &mut depth,
    );
    DraftTree {
        tokens,
        parent,
        depth,
    }
}

impl Draft {
    /// Whether DSpark single-seq tree expansion is active.
    pub(super) fn tree_enabled(&self) -> bool {
        rows_lever() >= 2 && self.has_fast_head() && self.markov_head_fp8.is_some()
    }

    /// Return the stashed `DraftTree` from the last `propose()` if it is a
    /// genuine branching tree (`!is_chain()`). Pure chains return `None` so
    /// the caller stays on the CUDA-graphed linear verify fast path.
    pub fn take_last_tree(&self, max_rows: usize) -> Option<DraftTree> {
        let tree = self.last_tree.lock().expect("dsv41 last_tree").take()?;
        if tree.rows() < 2 || tree.rows() > max_rows || tree.is_chain() {
            return None;
        }
        Some(tree)
    }

    /// Run DSpark stages 0..2 + `head_fp4` (CUDA-graphed per `(seq_id, rows)`)
    /// followed by exact full-vocab FP8 Markov best-first tree expansion.
    /// Populates `self.last_tree` and returns the primary greedy chain drafts.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pass_tree(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        token: u32,
        len: usize,
        rows: usize,
        seq: &mut DraftSeq,
        plan: &Plan,
        stream: u64,
    ) -> Result<Vec<u32>> {
        let (b, s) = (&self.buffers, &self.shape);
        let hidden = s.hidden;
        self.ingest(gpu, comm, seq, plan, stream)?;
        let from = self.embed.offset(token as usize * hidden * 2);
        gpu.copy_d2d_async(from, b.embeds_single, hidden * 2, stream)?;
        let idx = self.stages[0].shared.scratch.idx;
        super::draft_ops::fill_draft_idx(
            gpu,
            &self.own,
            idx,
            rows,
            plan.seen.start,
            plan.seen.len(),
            super::cache_recipe::WINDOW,
            stream,
        )?;
        // Run stages 0..2 + collapse + norm + act_quant_mx + project_head_l3
        // inside a per-(seq_id, rows) CUDA graph!
        self.run_head_body_graphed(gpu, comm, len, rows, seq, stream)?;
        seq.ran(plan);

        let m = &self.markov;
        let max_cands = m.candidates_for(m.max_share(self.held));
        let m_fp8 = self
            .markov_head_fp8
            .context("dsv41 tree requires markov_head_fp8")?;
        let logits = |part: usize| self.part_logits(part, rows);
        let vocab = m.vocab as u32;
        let max_tree = rows_lever().clamp(2, TREE_MAX_ROWS);

        let mut lattice = vec![LatticeNode {
            depth: 0,
            token,
            path_prob: 1.0,
            children: Vec::new(),
        }];
        let mut frontier: Vec<usize> = vec![0];

        let total_parts = self.held.total;
        let max_tree_depth = rows.min(5);
        for d in 0..max_tree_depth {
            if frontier.is_empty() {
                break;
            }
            let p_cnt = frontier.len().min(TREE_MAX_PARENTS);
            let active_parents = &frontier[..p_cnt];
            let mut p_bytes = [0u8; TREE_MAX_PARENTS * 4];
            for (i, &node_idx) in active_parents.iter().enumerate() {
                p_bytes[i * 4..i * 4 + 4].copy_from_slice(&lattice[node_idx].token.to_le_bytes());
            }
            gpu.copy_h2d_async(&p_bytes[..p_cnt * 4], b.tree_parents, stream)?;
            for (i, part) in self.held.range().enumerate() {
                let range = m.part_range(self.held, part);
                let part_n = range.len();
                let blocks = m.candidates_for(part_n) as u32;
                let of_row = logits(part).offset(d * part_n * 4);
                let mine = b
                    .tree_found
                    .offset(i * TREE_MAX_PARENTS * max_cands * TREE_REC_BYTES);
                let at = self.part_vocab_offset(part) * m.rank;
                KernelLaunch::new(gpu, self.own.markov_tree_fp8)
                    .grid([blocks, p_cnt as u32, 1])
                    .block([MARKOV_THREADS as u32, 1, 1])
                    .arg_ptr(of_row)
                    .arg_ptr(m_fp8.data.offset(at))
                    .arg_ptr(m_fp8.scales.offset(at / 32))
                    .arg_ptr(m.embed)
                    .arg_ptr(b.tree_parents)
                    .arg_ptr(mine)
                    .arg_u32(part_n as u32)
                    .arg_u32(m.rank as u32)
                    .arg_u32(range.start as u32)
                    .arg_u32(vocab)
                    .launch(stream)?;
                KernelLaunch::new(gpu, self.own.markov_tree_reduce)
                    .grid([1, p_cnt as u32, 1])
                    .block([MARKOV_THREADS as u32, 1, 1])
                    .arg_ptr(mine)
                    .arg_ptr(b.tree_winners.at.offset(part * p_cnt * TREE_REC_BYTES))
                    .arg_u32(blocks)
                    .launch(stream)?;
            }
            let g_bytes = p_cnt * TREE_REC_BYTES;
            parts::gather(
                gpu,
                comm,
                self.held,
                b.tree_winners.at,
                b.recv,
                g_bytes,
                g_bytes,
                stream,
            )?;
            let raw = b.tree_winners.read(gpu, stream)?;
            let words: Vec<u32> = raw[..total_parts * g_bytes]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            // Hybrid fast linear escape: when depth-0 top1 >= 0.85 (STRUCT & locked
            // CODE streaks) escape straight to 0-sync linear tail; let uncertain CODE & PROSE
            // branch into CUDA-graphed trees up to `max_tree` rows!
            if d == 0 {
                let top0 = merge_parent_records_n(&words, total_parts, 0, 1, vocab, 1.0);
                if let Some(&(d0_tok, p0)) = top0.first()
                    && p0 >= 0.85
                {
                    *self.last_tree.lock().expect("dsv41 last_tree") = None;
                    if rows <= 1 {
                        return Ok(vec![d0_tok]);
                    }
                    return self.run_linear_tail(gpu, comm, token, d0_tok, rows, m_fp8, stream);
                }
            }

            let mut next_cands: Vec<(f64, usize)> = Vec::new();
            for (pi, &parent_idx) in active_parents.iter().enumerate() {
                let p_prob = lattice[parent_idx].path_prob;
                let top = merge_parent_records_n(&words, total_parts, pi, p_cnt, vocab, 1.0);
                for (rank_k, (child_tok, step_p)) in top.into_iter().enumerate() {
                    let c_prob = p_prob * step_p;
                    if rank_k == 0 || c_prob >= 0.05 {
                        let c_idx = lattice.len();
                        lattice.push(LatticeNode {
                            depth: d + 1,
                            token: child_tok,
                            path_prob: c_prob,
                            children: Vec::new(),
                        });
                        lattice[parent_idx].children.push(c_idx);
                        if c_prob >= 0.07 || (pi == 0 && rank_k == 0 && c_prob >= 0.04) {
                            next_cands.push((c_prob, c_idx));
                        }
                    }
                }
            }
            next_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let expand = if next_cands.len() >= 2
                && next_cands[0].0 < 0.85 * lattice[active_parents[0]].path_prob
            {
                TREE_MAX_PARENTS
            } else if next_cands.len() >= 2 && next_cands[1].0 >= 0.12 {
                2
            } else {
                1
            };
            frontier = next_cands
                .into_iter()
                .take(expand)
                .map(|(_, idx)| idx)
                .collect();
            if d >= 1
                && frontier
                    .first()
                    .is_none_or(|&i| lattice[i].path_prob < 0.14)
            {
                break;
            }
        }

        let tree = select_optimal_tree(&lattice, max_tree);
        // Extract primary greedy chain for fallback / non-tree callers.
        let mut chain = Vec::with_capacity(rows);
        let mut cur = 0usize;
        while let Some(&first_kid) = lattice[cur].children.first() {
            chain.push(lattice[first_kid].token);
            cur = first_kid;
        }
        *self.last_tree.lock().expect("dsv41 last_tree") = Some(tree);
        Ok(chain)
    }

    /// Graph-captured fast linear Markov tail (`row 1..rows` + close + confidence)
    /// when depth-0 `p0 >= 0.85`.
    fn run_linear_tail(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        token: u32,
        d0_tok: u32,
        rows: usize,
        m_fp8: crate::weight_map::Mxfp8Weight,
        stream: u64,
    ) -> Result<Vec<u32>> {
        let (b, m, hidden) = (&self.buffers, &self.markov, self.shape.hidden);
        let m_bytes = m.max_bytes(self.held);
        let total_parts = self.held.total;
        let logits = |p: usize| self.part_logits(p, rows);
        let winner = |r: usize| b.winners.offset(r * total_parts * 8);
        b.read.write(gpu, 0, &d0_tok.to_le_bytes(), stream)?;
        gpu.copy_h2d_async(&token.to_le_bytes(), b.step_token, stream)?;
        self.tree_tail_graphs
            .run_with(rows, gpu, comm, stream, |c| {
                for row in 1..rows {
                    let (before, chosen, cnt, tok_ptr) = if row == 1 {
                        (DevicePtr::NULL, DevicePtr::NULL, 0, b.drafts)
                    } else {
                        (
                            winner(row - 1),
                            b.drafts.offset((row - 1) * 4),
                            total_parts,
                            DevicePtr::NULL,
                        )
                    };
                    for (i, part) in self.held.range().enumerate() {
                        let range = m.part_range(self.held, part);
                        let part_n = range.len();
                        let (of_row, mine, at) = (
                            logits(part).offset(row * part_n * 4),
                            b.found.offset(i * m_bytes),
                            self.part_vocab_offset(part) * m.rank,
                        );
                        draft_ops::markov_round_fp8_ptr_range(
                            gpu,
                            &self.own,
                            m,
                            range,
                            m_fp8.data.offset(at),
                            m_fp8.scales.offset(at / 32),
                            of_row,
                            before,
                            mine,
                            chosen,
                            cnt,
                            0,
                            tok_ptr,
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
                    parts::gather(gpu, c, self.held, winner(row), b.recv, 8, 8, stream)?;
                }
                let last = b.drafts.offset((rows - 1) * 4);
                draft_ops::markov_close_count(
                    gpu,
                    &self.own,
                    m,
                    winner(rows - 1),
                    total_parts,
                    last,
                    stream,
                )?;
                if let Some(conf_w) = self.conf_w {
                    draft_ops::draft_confidence_ptr(
                        gpu,
                        &self.own,
                        b.x,
                        m.embed,
                        conf_w,
                        b.drafts,
                        b.conf,
                        rows,
                        0,
                        b.step_token,
                        hidden,
                        m.rank,
                        m.vocab,
                        stream,
                    )?;
                }
                Ok(())
            })?;
        if self.conf_w.is_none() {
            return Ok(Vec::new());
        }
        let (drafts, mut conf) = self.read(gpu, rows, stream)?;
        let mut drafts: Vec<u32> = drafts.into_iter().take_while(|&t| self.holds(t)).collect();
        conf.truncate(drafts.len());
        drafts.truncate(gate_choice(&conf, rows, 1));
        Ok(drafts)
    }

    fn run_head_body_graphed(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        len: usize,
        rows: usize,
        seq: &DraftSeq,
        stream: u64,
    ) -> Result<()> {
        let forgotten = super::draft_seq::drain_forgotten_ids();
        if !forgotten.is_empty() {
            self.graphs.evict(gpu, |&(id, _)| forgotten.contains(&id));
            self.tree_head_graphs
                .evict(gpu, |&(id, _)| forgotten.contains(&id));
        }
        let mut pos_bytes = [0u8; 64];
        for r in 0..rows {
            pos_bytes[r * 4..r * 4 + 4].copy_from_slice(&((len + r) as u32).to_le_bytes());
        }
        gpu.copy_h2d_async(
            &pos_bytes[..rows * 4],
            self.stages[0].shared.scratch.step_positions,
            stream,
        )?;
        self.stages[0]
            .shared
            .scratch
            .beside
            .join_bg_if_dirty(gpu, stream)?;
        self.tree_head_graphs
            .run_with((seq.seq_id, rows), gpu, comm, stream, |c| {
                let (b, k, s) = (&self.buffers, &self.kernels, &self.shape);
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
                    stage.forward_drafts_prepared_dev(
                        gpu,
                        rows,
                        b.streams,
                        b.pre,
                        *window,
                        can_fuse && i > 0,
                        can_fuse && i < last_stage,
                        c,
                        stream,
                    )?;
                }
                self.stages[0]
                    .shared
                    .scratch
                    .beside
                    .join_bg_if_dirty(gpu, stream)?;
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
                let logits = |part: usize| self.part_logits(part, rows);
                let sc = &self.stages[0].shared.scratch.l3;
                l3::act_quant_mx(
                    gpu,
                    &self.kernels.l3,
                    b.normed,
                    sc.act_q,
                    sc.act_sf,
                    rows,
                    s.hidden,
                    stream,
                )?;
                self.project_head_l3(gpu, rows, logits, stream)
            })
    }
}
