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
use super::draft_head::{chain_prefix_stats, gate_choice, gate_suffix_choice};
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

/// Exact full-vocab top-2 logit margin (`clamp(top1 - top2, 0, 64)`) for parent
/// `p` from gathered `[num_parts, num_parents, 10]` tree records.
fn parent_top2_margin_n(words: &[u32], num_parts: usize, p: usize, num_parents: usize, vocab: u32) -> f32 {
    let mut cands: Vec<(f32, u32)> = Vec::with_capacity(num_parts * TREE_K);
    for rank in 0..num_parts {
        let base = (rank * num_parents + p) * TREE_REC_U32;
        for k in 0..TREE_K {
            let v = f32::from_bits(words[base + 2 * k]);
            let tok = words[base + 2 * k + 1];
            if tok != NO_TOKEN && tok < vocab && v.is_finite() {
                cands.push((v, tok));
            }
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    cands.dedup_by_key(|x| x.1);
    if cands.len() >= 2 {
        (cands[0].0 - cands[1].0).clamp(0.0, 64.0)
    } else {
        0.0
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

fn tree_escape_p0() -> f64 {
    static P0: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *P0.get_or_init(|| {
        std::env::var("ATLAS_DSV41_TREE_ESCAPE_P")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|&v| (0.5..=1.01).contains(&v))
            .unwrap_or(0.85)
    })
}

fn chain_min_surv() -> f32 {
    static MIN_S: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *MIN_S.get_or_init(|| {
        std::env::var("ATLAS_DSV41_CHAIN_MIN_SURV")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&v| (0.05..=0.99).contains(&v))
            .unwrap_or(0.40)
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
    /// followed by exact full-vocab FP8 Markov best-first tree expansion, and
    /// optionally chain 1..2 additional in-distribution `block_size=5` passes
    /// (`5 -> 10 -> 15` drafts) in lockstep across all ranks when Pass #1 is hot.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pass_tree(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        token: u32,
        len: usize,
        rows: usize,
        max_total_rows: usize,
        max_passes: usize,
        is_leader: bool,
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
        // Fast 1-gather GPU-resident tree + linear escape path (`max_passes == 1`
        // and `ATLAS_DSV41_MARKOV_LOCAL != 0`): captures stages 0..2 + head_fp4 +
        // topk_local + 1 RDMA gather + 1-CTA tree/linear + confidence in ONE CUDA
        // graph with ZERO intermediate stream syncs and ZERO worker readbacks.
        if max_passes == 1 && super::draft_ops_batch::markov_local_enabled() {
            gpu.copy_h2d_async(&token.to_le_bytes(), b.step_token, stream)?;
            self.run_head_and_tree_local_graphed(gpu, comm, len, rows, seq, stream)?;
            seq.ran(plan);
            if !is_leader || self.conf_w.is_none() {
                return Ok(Vec::new());
            }
            let raw = b.tree_local_out.read(gpu, stream)?;
            let word = |idx: usize| -> u32 {
                let off = idx * 4;
                u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
            };
            let is_linear = word(0) != 0;
            if is_linear {
                *self.last_tree.lock().expect("dsv41 last_tree") = None;
                let (drafts, mut conf) = self.read(gpu, rows, stream)?;
                let mut drafts: Vec<u32> =
                    drafts.into_iter().take_while(|&t| self.holds(t)).collect();
                conf.truncate(drafts.len());
                let keep = gate_choice(&conf, rows, 1);
                drafts.truncate(keep);
                return Ok(drafts);
            }
            let node_cnt = (word(1) as usize).clamp(1, 64);
            let mut lattice = Vec::with_capacity(node_cnt);
            for i in 0..node_cnt {
                let base = 4 + i * 4;
                let tok = word(base);
                let par = word(base + 1) as i32;
                let dep = word(base + 2) as usize;
                let prob = f32::from_bits(word(base + 3)) as f64;
                lattice.push(LatticeNode {
                    depth: dep,
                    token: tok,
                    path_prob: prob,
                    children: Vec::new(),
                });
                if i > 0 && par >= 0 && (par as usize) < i {
                    lattice[par as usize].children.push(i);
                }
            }
            let max_tree = rows_lever().clamp(2, TREE_MAX_ROWS);
            let tree = select_optimal_tree(&lattice, max_tree);
            let mut chain = Vec::with_capacity(rows);
            let mut cur = 0usize;
            while let Some(&first_kid) = lattice[cur].children.first() {
                chain.push(lattice[first_kid].token);
                cur = first_kid;
            }
            *self.last_tree.lock().expect("dsv41 last_tree") = Some(tree);
            return Ok(chain);
        }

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
        let max_tree_depth = rows.min(9);
        let mut linear_pass1: Option<(Vec<u32>, f32, f32)> = None;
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
                    .arg_ptr(b.normed.offset(d * hidden * 2))
                    .arg_ptr(self.head_bf16.offset(range.start * hidden * 2))
                    .arg_ptr(m.head.offset(range.start * m.rank * 2))
                    .arg_ptr(m.embed)
                    .arg_ptr(b.tree_parents)
                    .arg_u32(range.start as u32)
                    .arg_u32(part_n as u32)
                    .arg_u32(hidden as u32)
                    .arg_u32(m.rank as u32)
                    .arg_u32(vocab)
                    .arg_u32(draft_ops::markov_rescore_k() as u32)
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

            // Hybrid fast linear escape: only escape when depth-0 top1 >= 0.94
            // (truly locked streaks); keep 0.85..0.94 code/JSON in tree mode so
            // uncertain d>=1 branches survive.
            if d == 0 {
                let top0 = merge_parent_records_n(&words, total_parts, 0, 1, vocab, 1.0);
                if let Some(&(d0_tok, p0)) = top0.first()
                    && p0 >= tree_escape_p0()
                {
                    let d0_margin = parent_top2_margin_n(&words, total_parts, 0, 1, vocab);
                    *self.last_tree.lock().expect("dsv41 last_tree") = None;
                    if rows <= 1 {
                        self.last_linear_feats.lock().expect("dsv41 linear feats").clear();
                        linear_pass1 = Some((vec![d0_tok], (1.0 + p0) as f32, p0 as f32));
                    } else {
                        linear_pass1 = Some(self.run_linear_tail(
                            gpu, comm, token, d0_tok, d0_margin, rows, m_fp8, stream,
                        )?);
                    }
                    break;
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
                        if c_prob >= 0.04 || (pi == 0 && rank_k == 0 && c_prob >= 0.025) {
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
            } else if next_cands.len() >= 2 && next_cands[1].0 >= 0.06 {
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
                    .is_none_or(|&i| lattice[i].path_prob < 0.05)
            {
                break;
            }
        }

        let min_surv = chain_min_surv();
        let (mut cur_drafts, mut cur_exp, mut cur_surv, mut can_chain) =
            if let Some((drafts, exp_tok, cum_surv)) = linear_pass1 {
                let ok = is_leader
                    && drafts.len() == rows
                    && cum_surv >= min_surv
                    && drafts.iter().all(|&t| self.holds(t));
                (drafts, exp_tok, cum_surv, ok)
            } else {
                let tree = select_optimal_tree(&lattice, max_tree);
                // Extract primary greedy chain + cumulative survival stats.
                let mut chain = Vec::with_capacity(rows);
                let mut exp_tok = 1.0f32;
                let mut tip_prob = 1.0f32;
                let mut cur = 0usize;
                while let Some(&first_kid) = lattice[cur].children.first() {
                    chain.push(lattice[first_kid].token);
                    tip_prob = lattice[first_kid].path_prob as f32;
                    exp_tok += tip_prob;
                    cur = first_kid;
                }
                let ok = is_leader
                    && chain.len() == rows
                    && tip_prob >= min_surv.max(0.35)
                    && (tree.is_chain() || tip_prob >= 0.45)
                    && chain.iter().all(|&t| self.holds(t));
                *self.last_tree.lock().expect("dsv41 last_tree") = Some(tree);
                self.last_linear_feats.lock().expect("dsv41 linear feats").clear();
                (chain, exp_tok, tip_prob, ok)
            };

        // Lockstep chained in-distribution `block_size=5` extension passes
        // (`5 -> 10 -> 15`) when Pass #1's chain has strong survival.
        if max_passes >= 2 && max_total_rows > rows {
            for _pass in 1..max_passes {
                let proposal = if is_leader {
                    let next_rows = (cur_drafts.len() + self.rows).min(max_total_rows);
                    if can_chain && next_rows > cur_drafts.len() {
                        Some(Some((next_rows, cur_drafts.as_slice())))
                    } else {
                        Some(None)
                    }
                } else {
                    None
                };
                let Some((rows_next, prefix)) =
                    self.agree_chain(gpu, comm, proposal, stream)?
                else {
                    break;
                };
                let k_prev = prefix.len();
                let anchor = prefix[k_prev - 1];
                let step_rows = rows_next - k_prev;
                // Single-anchor 5-row in-distribution block `[embed[anchor], NOISE×4]`
                // at positions `len + k_prev .. len + rows_next` (1 real embed + noise,
                // reusing `b.embeds_single` & `tree_head_graphs (seq_id, step_rows)`!).
                gpu.copy_d2d_async(
                    self.embed.offset(anchor as usize * hidden * 2),
                    b.embeds_single,
                    hidden * 2,
                    stream,
                )?;
                super::draft_ops::fill_draft_idx(
                    gpu,
                    &self.own,
                    idx,
                    step_rows,
                    plan.seen.start,
                    plan.seen.len(),
                    super::cache_recipe::WINDOW,
                    stream,
                )?;
                self.run_head_body_graphed(
                    gpu,
                    comm,
                    len + k_prev,
                    step_rows,
                    seq,
                    stream,
                )?;
                let (ext_drafts, ext_conf) = self.run_linear_tail_slice(
                    gpu,
                    comm,
                    anchor,
                    0,
                    step_rows,
                    m_fp8,
                    stream,
                )?;
                if is_leader {
                    let valid_ext: Vec<u32> = ext_drafts
                        .into_iter()
                        .take_while(|&t| self.holds(t))
                        .collect();
                    let valid_conf = &ext_conf[..valid_ext.len().min(ext_conf.len())];
                    let want_extra = rows_next - k_prev;
                    let (keep_extra, new_exp, new_surv) = gate_suffix_choice(
                        cur_exp,
                        cur_surv,
                        k_prev,
                        valid_conf,
                        want_extra,
                    );
                    if keep_extra > 0 {
                        *self.last_tree.lock().expect("dsv41 last_tree") = None;
                        cur_drafts.extend_from_slice(&valid_ext[..keep_extra]);
                        cur_exp = new_exp;
                        cur_surv = new_surv;
                    }
                    can_chain = keep_extra == want_extra
                        && cur_drafts.len() < max_total_rows
                        && cur_surv >= min_surv
                        && cur_drafts.iter().all(|&t| self.holds(t));
                }
            }
        }

        Ok(cur_drafts)
    }

    /// Graph-captured fast linear Markov tail (`row 1..rows` + close + confidence)
    /// when depth-0 `p0 >= escape`. Returns `(gated_drafts, exp_tok, cum_surv)`.
    #[allow(clippy::too_many_arguments)]
    fn run_linear_tail(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        token: u32,
        d0_tok: u32,
        d0_margin: f32,
        rows: usize,
        m_fp8: crate::weight_map::Mxfp8Weight,
        stream: u64,
    ) -> Result<(Vec<u32>, f32, f32)> {
        let (b, m, hidden) = (&self.buffers, &self.markov, self.shape.hidden);
        let m_bytes = m.max_bytes_top2(self.held);
        let total_parts = self.held.total;
        let logits = |p: usize| self.part_logits(p, rows);
        let winner = |r: usize| b.winners.offset(r * total_parts * 16);
        b.read.write(gpu, 0, &d0_tok.to_le_bytes(), stream)?;
        gpu.copy_h2d_async(&token.to_le_bytes(), b.step_token, stream)?;
        gpu.copy_h2d_async(&d0_margin.to_le_bytes(), b.margins, stream)?;
        self.tree_tail_graphs
            .run_with(rows, gpu, comm, stream, |c| {
                for row in 1..rows {
                    let (before, chosen, margin_out, cnt, tok_ptr) = if row == 1 {
                        (
                            DevicePtr::NULL,
                            DevicePtr::NULL,
                            DevicePtr::NULL,
                            0,
                            b.drafts,
                        )
                    } else {
                        (
                            winner(row - 1),
                            b.drafts.offset((row - 1) * 4),
                            b.margins.offset((row - 1) * 4),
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
                            cnt,
                            0,
                            tok_ptr,
                            stream,
                        )?;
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
                            b.drafts.offset((row - 1) * 4),
                            0,
                            range,
                            hidden,
                            m.rank,
                            m.vocab,
                            draft_ops::markov_rescore_k(),
                            stream,
                        )?;
                    }
                    parts::gather(gpu, c, self.held, winner(row), b.recv, 16, 16, stream)?;
                }
                let last = b.drafts.offset((rows - 1) * 4);
                draft_ops::markov_close_top2(
                    gpu,
                    &self.own,
                    winner(rows - 1),
                    total_parts,
                    last,
                    b.margins.offset((rows - 1) * 4),
                    stream,
                )?;
                if let Some(conf_w) = self.conf_w {
                    draft_ops::draft_confidence_ptr_margin(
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
                        b.margins,
                        super::draft_head::margin_gain(),
                        stream,
                    )?;
                }
                Ok(())
            })?;
        if self.conf_w.is_none() {
            return Ok((Vec::new(), 1.0, 0.0));
        }
        let (drafts, mut conf) = self.read(gpu, rows, stream)?;
        let mut drafts: Vec<u32> = drafts.into_iter().take_while(|&t| self.holds(t)).collect();
        conf.truncate(drafts.len());
        let keep = gate_choice(&conf, rows, 1);
        drafts.truncate(keep);
        *self.last_linear_feats.lock().expect("dsv41 linear feats") = conf[..keep].to_vec();
        let cal: Vec<f32> = conf[..keep]
            .iter()
            .enumerate()
            .map(|(j, &z)| super::draft_head::calibrate_conf_logit(j, z))
            .collect();
        let (exp_tok, cum_surv) = chain_prefix_stats(&cal, keep);
        Ok((drafts, exp_tok, cum_surv))
    }

    /// Graph-captured linear Markov tail over slice `start_row..total_rows`
    /// anchored on `anchor_tok` (the last token from the previous chain pass).
    #[allow(clippy::too_many_arguments)]
    fn run_linear_tail_slice(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        anchor_tok: u32,
        start_row: usize,
        total_rows: usize,
        m_fp8: crate::weight_map::Mxfp8Weight,
        stream: u64,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let count = total_rows.saturating_sub(start_row);
        if count == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let (b, m, hidden) = (&self.buffers, &self.markov, self.shape.hidden);
        let m_bytes = m.max_bytes_top2(self.held);
        let total_parts = self.held.total;
        let logits = |p: usize| self.part_logits(p, total_rows);
        let winner = |local_r: usize| b.winners.offset(local_r * total_parts * 16);
        gpu.copy_h2d_async(&anchor_tok.to_le_bytes(), b.step_token, stream)?;
        self.chain_tail_graphs
            .run_with((start_row, total_rows), gpu, comm, stream, |c| {
                for local_r in 0..count {
                    let row = start_row + local_r;
                    let (before, chosen, margin_out, cnt, tok_ptr) = if local_r == 0 {
                        (
                            DevicePtr::NULL,
                            DevicePtr::NULL,
                            DevicePtr::NULL,
                            0,
                            b.step_token,
                        )
                    } else {
                        (
                            winner(local_r - 1),
                            b.drafts.offset((local_r - 1) * 4),
                            b.margins.offset((local_r - 1) * 4),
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
                            cnt,
                            0,
                            tok_ptr,
                            stream,
                        )?;
                        let last_tok_ptr = if local_r == 0 {
                            b.step_token
                        } else {
                            b.drafts.offset((local_r - 1) * 4)
                        };
                        draft_ops::markov_reduce_top2(
                            gpu,
                            &self.own,
                            mine,
                            winner(local_r).offset(part * 16),
                            m.candidates_for(part_n),
                            b.normed.offset(row * hidden * 2),
                            self.head_bf16.offset(range.start * hidden * 2),
                            m.head.offset(range.start * m.rank * 2),
                            m.embed,
                            last_tok_ptr,
                            0,
                            range,
                            hidden,
                            m.rank,
                            m.vocab,
                            draft_ops::markov_rescore_k(),
                            stream,
                        )?;
                    }
                    parts::gather(gpu, c, self.held, winner(local_r), b.recv, 16, 16, stream)?;
                }
                let last = b.drafts.offset((count - 1) * 4);
                draft_ops::markov_close_top2(
                    gpu,
                    &self.own,
                    winner(count - 1),
                    total_parts,
                    last,
                    b.margins.offset((count - 1) * 4),
                    stream,
                )?;
                if let Some(conf_w) = self.conf_w {
                    draft_ops::draft_confidence_ptr_margin(
                        gpu,
                        &self.own,
                        b.x.offset(start_row * hidden * 2),
                        m.embed,
                        conf_w,
                        b.drafts,
                        b.conf,
                        count,
                        0,
                        b.step_token,
                        hidden,
                        m.rank,
                        m.vocab,
                        b.margins,
                        super::draft_head::margin_gain(),
                        stream,
                    )?;
                }
                Ok(())
            })?;
        if self.conf_w.is_none() {
            return Ok((Vec::new(), Vec::new()));
        }
        self.read(gpu, count, stream)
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
                self.project_head_l3_mode(gpu, rows, true, logits, stream)
            })
    }

    /// Graph-captured single-sequence DSpark body + 1-gather GPU-resident tree
    /// + confidence (`ATLAS_DSV41_MARKOV_LOCAL=1`, `max_passes == 1`): ONE graph
    /// launch and ONE RDMA gather per step instead of 5..11 serial gathers/syncs.
    #[allow(clippy::too_many_arguments)]
    fn run_head_and_tree_local_graphed(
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
        let escape_p0 = tree_escape_p0() as f32;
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
                self.project_head_l3_mode(gpu, rows, true, logits, stream)?;
                let cand_stride = rows * super::draft_ops_batch::MARKOV_LOCAL_K * 8;
                for part in self.held.range() {
                    super::draft_ops_batch::markov_topk_local(
                        gpu,
                        &self.own,
                        &self.markov,
                        self.held,
                        part,
                        logits(part),
                        b.local_cands.offset(part * cand_stride),
                        rows,
                        stream,
                    )?;
                }
                parts::gather(
                    gpu,
                    c,
                    self.held,
                    b.local_cands,
                    b.recv,
                    cand_stride,
                    cand_stride,
                    stream,
                )?;
                super::draft_ops_batch::markov_tree_local(
                    gpu,
                    &self.own,
                    &self.markov,
                    b.local_cands,
                    b.step_token,
                    b.drafts,
                    b.tree_local_out.at,
                    self.held.total,
                    rows,
                    escape_p0,
                    stream,
                )?;
                if let Some(conf_w) = self.conf_w {
                    draft_ops::draft_confidence_ptr(
                        gpu,
                        &self.own,
                        b.x,
                        self.markov.embed,
                        conf_w,
                        b.drafts,
                        b.conf,
                        rows,
                        0,
                        b.step_token,
                        s.hidden,
                        self.markov.rank,
                        self.markov.vocab,
                        stream,
                    )?;
                }
                Ok(())
            })
    }
}
