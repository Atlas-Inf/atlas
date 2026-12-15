// SPDX-License-Identifier: AGPL-3.0-only

//! Multi-sequence ragged-row batched verify/decode for a DeepSeek-V4.1 block
//! (`C = 2..=16`, `R = sum(ks) <= 128`).
//!
//! Batches every weight-bound projection (`hc_attn`, `wq_a/wkv`, `wq_b`,
//! `wo_a`, `wo_b`, `hc_ffn`, `route_fast`, `MoE`, `hc_expand`) across all `R`
//! rows in ONE weight sweep (L1/L3 SM121 for `R <= 16`; cuBLASLt MXFP8 +
//! `dsv41_mxg_l3` for `R >= 17`), while looping per-sequence only over the
//! small per-sequence cache operations (`restore_window`, `front_mx`,
//! `unroll_window`, `compress_from`, `compressed_rows_at`, `sparse_attn`).

use anyhow::{Context, Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::Block;
use super::block_index::Chosen;
use super::cache_recipe::{WINDOW, visible_groups, window_row, window_slot};
use super::gemm::{GEMM_ROWS, Input};
use super::index;
use super::ops::{self, HEAD_DIM, MAX_KEYS, Turn};
use super::parts::{self, PARTS};
use super::profile;
use super::state::{KEPT_ROWS, SeqState};

impl Block {
    /// Run `states.len()` independent sequences with ragged row counts `ks[i]`
    /// starting at `start_positions[i]` (`r_total = sum(ks)`, seq-major) in
    /// ONE batched weight sweep across this block.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_multi_seq_rows(
        &self,
        gpu: &dyn GpuBackend,
        r_total: usize,
        streams: DevicePtr,
        pre: DevicePtr,
        states: &mut [&mut SeqState],
        ks: &[usize],
        start_positions: &[usize],
        comm: Option<&dyn CommBackend>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights,
        );
        let held = self.shared.held;
        let n = states.len();
        ensure!(
            (1..=sc.rows).contains(&r_total)
                && n >= 1
                && ks.len() == n
                && start_positions.len() == n
                && ks.iter().sum::<usize>() == r_total,
            "deepseek_v41 multi_seq_rows: n={n} r_total={r_total} max={}",
            sc.rows
        );
        let mut off = Vec::with_capacity(n + 1);
        let mut acc = 0usize;
        for &k_rows in ks {
            off.push(acc);
            acc += k_rows;
        }
        off.push(acc);

        // 1. Batched attention Hyper-Connection site across all `r_total` rows.
        self.site(
            gpu,
            &w.hc_attn,
            None,
            r_total,
            streams,
            pre,
            sc.site_pre,
            w.attn.norm,
            None,
            stream,
        )?;

        // 2. Batched wq_a + wkv across all `r_total` rows.
        let gemm = self.gemm.as_ref().filter(|_| r_total >= GEMM_ROWS);
        let use_l1 = gemm.is_none() && self.l1_for(r_total).is_some();
        match gemm {
            Some(g) => {
                let x = Input::rows(sc.quantized, s.hidden);
                let act = sc.gemm.quantize(gpu, x, r_total, s.hidden, stream)?;
                g.wq_a.gemm(act, sc.q_low, r_total, stream)?;
                g.wkv.gemm(act, sc.key, r_total, stream)?;
            }
            None => match self.l1_for(r_total) {
                Some(l1) => self.project_qk_l1(gpu, l1, r_total, comm, true, stream)?,
                None => parts::project_two(
                    gpu,
                    k.parts.fp8_two,
                    sc.quantized,
                    (w.attn.wq_a.rows_from(0), w.attn.wq_a.n, sc.q_low),
                    (w.attn.wkv.rows_from(0), w.attn.wkv.n, sc.key),
                    s.hidden,
                    r_total,
                    stream,
                )?,
            },
        }

        // 3. Per-sequence window restore + front (in-place on sc.key for k > 1).
        for i in 0..n {
            let (k_rows, row0, pos) = (ks[i], off[i], start_positions[i]);
            states[i].restore_window(gpu, k.cache.window_restore, stream)?;
            self.at(pos + k_rows - 1)?;
            let turn = Turn {
                positions: self.at(pos)?,
                freqs: self.freqs,
                rope: s.rope,
            };
            let slot = if k_rows == 1 {
                states[i].window.offset(window_slot(pos) * HEAD_DIM * 2)
            } else {
                // `dsv41_attn_front` stages each key into shared memory before
                // rotating, so writing back in place (`slot == key`) is safe.
                sc.key.offset(row0 * HEAD_DIM * 2)
            };
            let mx_out = use_l1.then_some((
                sc.l3.act_q.offset(row0 * s.q_rank),
                sc.l3.act_sf.offset(row0 * (s.q_rank / 32)),
            ));
            ops::front_mx(
                gpu,
                k.cache.front,
                sc.q_low.offset(row0 * s.q_rank * 2),
                w.attn.q_norm,
                sc.q_low_normed.offset(row0 * s.q_rank * 2),
                sc.key.offset(row0 * HEAD_DIM * 2),
                w.attn.kv_norm,
                slot,
                turn,
                s.q_rank,
                k_rows,
                s.norm_eps,
                mx_out,
                stream,
            )?;
        }

        // 4. Batched wq_b projection across all `r_total` rows per held part.
        let heads = s.heads / PARTS;
        for part in held.range() {
            let of_held = (part - held.first) * sc.rows * heads * HEAD_DIM * 2;
            let q = sc.q.offset(of_held);
            match gemm {
                Some(g) => sc.gemm.project(
                    gpu,
                    Input::rows(sc.q_low_normed, s.q_rank),
                    g.wq_b[part].as_ref().context("a held part of wq_b")?,
                    q,
                    r_total,
                    stream,
                )?,
                None => match self.l1_for(r_total) {
                    Some(l1) => self.project_wq_b_l1(gpu, l1, part, q, r_total, false, stream)?,
                    None => {
                        let wq = w.attn.wq_b.rows_from(part * heads * HEAD_DIM);
                        parts::project_rows(
                            gpu,
                            k.parts.fp8,
                            sc.q_low_normed,
                            wq.data,
                            wq.scales,
                            q,
                            2,
                            heads * HEAD_DIM,
                            r_total,
                            heads * HEAD_DIM,
                            w.attn.wq_b.k,
                            stream,
                        )?;
                    }
                },
            }
        }

        // 5. Window unroll, compress, indexer, and sparse attention.
        // When `self.tensor_cores` is active and scratch holds all `n` unrolled
        // windows simultaneously, execute ALL `r_total` queries in ONE launch
        // of `dsv41_attn_batch_multi_tc` instead of `n * 3` serial launches!
        let k_max = ks.iter().copied().max().unwrap_or(1);
        let slot_stride = WINDOW + k_max;
        let use_multi_attn = self.tensor_cores
            && n >= 2
            && (4..=128).contains(&r_total)
            && n * slot_stride <= WINDOW + sc.rows;
        if use_multi_attn {
            let max_keys = (0..n)
                .map(|i| {
                    let most = match self.ratio {
                        0 => 0,
                        ratio => {
                            visible_groups(start_positions[i] + ks[i] - 1, ratio).min(s.index_topk)
                        }
                    };
                    WINDOW + most
                })
                .max()
                .unwrap_or(WINDOW);
            ensure!(
                max_keys <= MAX_KEYS,
                "layer {}: {max_keys} keys",
                self.index
            );
            let mut ka_ptrs = vec![0u64; r_total];
            let mut kb_ptrs = vec![0u64; r_total];
            let mut row_keys = vec![0u32; r_total];
            let mut row_pos = vec![0u32; r_total];
            for i in 0..n {
                let (k_rows, row0, pos) = (ks[i], off[i], start_positions[i]);
                let window = if k_rows == 1 {
                    states[i].kept = None;
                    states[i].window
                } else {
                    let win_i = sc.chunk_keys.offset(i * slot_stride * HEAD_DIM * 2);
                    gpu.copy_d2d_async(
                        sc.key.offset(row0 * HEAD_DIM * 2),
                        win_i.offset(WINDOW * HEAD_DIM * 2),
                        k_rows * HEAD_DIM * 2,
                        stream,
                    )?;
                    self.unroll_window_into(gpu, states[i], win_i, pos, k_rows, stream)?;
                    states[i].kept = (k_rows <= KEPT_ROWS).then_some((pos, k_rows));
                    win_i
                };
                let mut compressed = states[i].window;
                let mut chosen = match k_rows {
                    1 => Chosen::Host(Vec::new()),
                    _ => Chosen::Table(DevicePtr::NULL),
                };
                if self.ratio > 0 {
                    if self.weights.compressor.is_some() {
                        self.compress_from(gpu, states[i], row0, pos, k_rows, stream)?;
                    }
                    (compressed, chosen) = self.compressed_rows_at(
                        gpu, row0, row0, k_rows, use_l1, states[i], pos, comm, None, stream,
                    )?;
                }
                let idx_dst = sc.idx.offset(row0 * max_keys * 4);
                let keys_i = match chosen {
                    Chosen::Host(positions_c)
                        if positions_c
                            .iter()
                            .enumerate()
                            .all(|(idx, &p)| p == idx as i32) =>
                    {
                        let keys = WINDOW + positions_c.len();
                        index::attn_index(
                            gpu,
                            k.index.attn_index,
                            DevicePtr::NULL,
                            idx_dst,
                            keys,
                            0,
                            pos,
                            1,
                            true,
                            states[i].swa_floor,
                            stream,
                        )?;
                        keys
                    }
                    Chosen::Host(positions_c) => {
                        let mut idx = window_row(pos);
                        idx.extend(positions_c);
                        let bytes: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
                        gpu.copy_h2d_async(&bytes, idx_dst, stream)?;
                        idx.len()
                    }
                    Chosen::Table(table) => {
                        let most = match self.ratio {
                            0 => 0,
                            ratio => visible_groups(pos + k_rows - 1, ratio).min(s.index_topk),
                        };
                        let keys = WINDOW + most;
                        let stride_keys = if table.is_null() { keys } else { max_keys };
                        index::attn_index(
                            gpu,
                            k.index.attn_index,
                            table,
                            idx_dst,
                            stride_keys,
                            s.index_topk,
                            pos,
                            k_rows,
                            k_rows == 1,
                            states[i].swa_floor,
                            stream,
                        )?;
                        keys
                    }
                };
                for r in 0..k_rows {
                    ka_ptrs[row0 + r] = window.0;
                    kb_ptrs[row0 + r] = compressed.0;
                    row_keys[row0 + r] = keys_i as u32;
                    row_pos[row0 + r] = (pos + r) as u32;
                }
            }
            let mut meta = Vec::with_capacity(r_total * 24);
            for &p in &ka_ptrs {
                meta.extend_from_slice(&p.to_le_bytes());
            }
            let kb_off = meta.len();
            for &p in &kb_ptrs {
                meta.extend_from_slice(&p.to_le_bytes());
            }
            let rk_off = meta.len();
            for &rk in &row_keys {
                meta.extend_from_slice(&rk.to_le_bytes());
            }
            let pos_off = meta.len();
            for &rp in &row_pos {
                meta.extend_from_slice(&rp.to_le_bytes());
            }
            gpu.copy_h2d_async(&meta, sc.multi_attn_meta, stream)?;
            let ka_dev = sc.multi_attn_meta;
            let kb_dev = sc.multi_attn_meta.offset(kb_off);
            let rk_dev = sc.multi_attn_meta.offset(rk_off);
            let pos_dev = sc.multi_attn_meta.offset(pos_off);
            let groups_attn = (r_total * heads / 16) as u32;
            let scale = (HEAD_DIM as f32).powf(-0.5);
            for part in held.range() {
                let of_held = (part - held.first) * sc.rows * heads * HEAD_DIM * 2;
                profile::stage(gpu, stream, "attention", || {
                    spark_runtime::kernel_args::KernelLaunch::new(gpu, k.cache.attn_batch_multi)
                        .grid([1, groups_attn, 1])
                        .block([256, 1, 1])
                        .arg_ptr(sc.q.offset(of_held))
                        .arg_ptr(ka_dev)
                        .arg_ptr(kb_dev)
                        .arg_ptr(sc.idx)
                        .arg_ptr(w.attn.sink.offset(part * heads * 4))
                        .arg_ptr(sc.attended.offset(of_held))
                        .arg_u32(heads as u32)
                        .arg_ptr(rk_dev)
                        .arg_u32(max_keys as u32)
                        .arg_u32(WINDOW as u32)
                        .arg_f32(scale)
                        .arg_ptr(pos_dev)
                        .arg_ptr(self.freqs)
                        .arg_u32(s.rope as u32)
                        .launch(stream)
                })?;
            }
        } else {
            for i in 0..n {
                let (k_rows, row0, pos) = (ks[i], off[i], start_positions[i]);
                let window = if k_rows == 1 {
                    states[i].kept = None;
                    states[i].window
                } else {
                    gpu.copy_d2d_async(
                        sc.key.offset(row0 * HEAD_DIM * 2),
                        sc.chunk_keys.offset(WINDOW * HEAD_DIM * 2),
                        k_rows * HEAD_DIM * 2,
                        stream,
                    )?;
                    self.unroll_window(gpu, states[i], pos, k_rows, stream)?;
                    states[i].kept = (k_rows <= KEPT_ROWS).then_some((pos, k_rows));
                    sc.chunk_keys
                };
                let mut compressed = states[i].window;
                let mut chosen = match k_rows {
                    1 => Chosen::Host(Vec::new()),
                    _ => Chosen::Table(DevicePtr::NULL),
                };
                if self.ratio > 0 {
                    if self.weights.compressor.is_some() {
                        self.compress_from(gpu, states[i], row0, pos, k_rows, stream)?;
                    }
                    (compressed, chosen) = self.compressed_rows_at(
                        gpu, row0, row0, k_rows, use_l1, states[i], pos, comm, None, stream,
                    )?;
                }
                let keys = match chosen {
                    Chosen::Host(positions_c)
                        if positions_c
                            .iter()
                            .enumerate()
                            .all(|(idx, &p)| p == idx as i32) =>
                    {
                        let keys = WINDOW + positions_c.len();
                        index::attn_index(
                            gpu,
                            k.index.attn_index,
                            DevicePtr::NULL,
                            sc.idx,
                            keys,
                            0,
                            pos,
                            1,
                            true,
                            states[i].swa_floor,
                            stream,
                        )?;
                        keys
                    }
                    Chosen::Host(positions_c) => {
                        let mut idx = window_row(pos);
                        idx.extend(positions_c);
                        let bytes: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
                        gpu.copy_h2d_async(&bytes, sc.idx, stream)?;
                        idx.len()
                    }
                    Chosen::Table(table) => {
                        let most = match self.ratio {
                            0 => 0,
                            ratio => visible_groups(pos + k_rows - 1, ratio).min(s.index_topk),
                        };
                        let (keys, topk) = (WINDOW + most, s.index_topk);
                        index::attn_index(
                            gpu,
                            k.index.attn_index,
                            table,
                            sc.idx,
                            keys,
                            topk,
                            pos,
                            k_rows,
                            k_rows == 1,
                            states[i].swa_floor,
                            stream,
                        )?;
                        keys
                    }
                };
                ensure!(keys <= MAX_KEYS, "layer {}: {keys} keys", self.index);
                let turn = Turn {
                    positions: self.at(pos)?,
                    freqs: self.freqs,
                    rope: s.rope,
                };
                for part in held.range() {
                    let of_held = (part - held.first) * sc.rows * heads * HEAD_DIM * 2;
                    let row_off = row0 * heads * HEAD_DIM * 2;
                    ops::sparse_attn(
                        gpu,
                        &k.cache,
                        sc.q.offset(of_held + row_off),
                        window,
                        compressed,
                        sc.idx,
                        w.attn.sink.offset(part * heads * 4),
                        sc.attended.offset(of_held + row_off),
                        sc.attn_records,
                        k_rows,
                        heads,
                        keys,
                        WINDOW,
                        Some(turn),
                        self.tensor_cores,
                        None,
                        stream,
                    )?;
                }
            }
        }

        // 6. Batched wo_a + wo_b output projections across all `r_total` rows.
        self.output_multi_rows(gpu, gemm, r_total, comm, stream)?;

        // 7. Batched FFN HC site + MoE (L3 decode for R<=16; Wide L3 for 17<=R<=128) + HC expand.
        self.finish(gpu, r_total, streams, pre, None, comm, None, stream)
    }
}
