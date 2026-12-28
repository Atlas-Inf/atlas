// SPDX-License-Identifier: AGPL-3.0-only

//! Multi-sequence ragged-row batched verify/decode for a DeepSeek-V4.1 block
//! (`C = 2..=16`, `R = sum(ks) <= 128`). Batches every weight-bound projection
//! across all `R` rows in one weight sweep while running per-sequence cache ops.

use anyhow::{Context, Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::Block;
use super::block_index::Chosen;
use super::cache_recipe::{WINDOW, visible_groups, window_row, window_slot};
use super::gemm::{GEMM_ROWS, Input};
use super::index;
use super::l3::L3_WIDE_L1_MAX_M;
use super::ops::{self, HEAD_DIM, MAX_KEYS, Turn};
use super::parts;
use super::state::{KEPT_ROWS, PendingExpand, SeqState};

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
        defer_expand: bool,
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
        off.push(0);
        for &k_rows in ks {
            off.push(off[off.len() - 1] + k_rows);
        }
        let pending = self
            .shared
            .handoff
            .lock()
            .expect("handoff")
            .pending_expand
            .take();
        let async_hc = self.can_async_hc(r_total, None);
        let mut attn_site_fused_mx = false;
        if async_hc {
            let before = match pending {
                Some(p) if p.rows == r_total && p.streams == streams && p.own.is_none() => {
                    Some(self.moe_parts(r_total))
                }
                Some(p) => {
                    self.run_expand_parts(gpu, p.rows, p.streams, p.own, stream)?;
                    None
                }
                None => None,
            };
            self.site_prep_mx(gpu, before, r_total, streams, pre, w.attn.norm, stream)?;
        } else {
            let before = match pending {
                Some(p)
                    if p.rows == r_total
                        && p.streams == streams
                        && p.own.is_none()
                        && self.gemm.is_some()
                        && r_total >= GEMM_ROWS =>
                {
                    Some(self.moe_parts(r_total))
                }
                Some(p) => {
                    self.run_expand_parts(gpu, p.rows, p.streams, p.own, stream)?;
                    None
                }
                None => None,
            };
            attn_site_fused_mx = self.site_for(
                gpu,
                &w.hc_attn,
                false,
                r_total > L3_WIDE_L1_MAX_M,
                before,
                r_total,
                streams,
                pre,
                sc.site_pre,
                w.attn.norm,
                None,
                stream,
            )?;
        }

        // 2. Batched wq_a + wkv across all `r_total` rows (TP-split L1/L1-wide for <= 64,
        // cuBLASLt > 64).
        let gemm = self.gemm.as_ref().filter(|_| r_total > L3_WIDE_L1_MAX_M);
        let use_l1 = gemm.is_none() && self.l1_for(r_total).is_some();
        let qk_gemm = gemm;
        match qk_gemm {
            Some(g) => {
                let act = if async_hc {
                    sc.gemm
                        .coded(gpu, sc.l3.act_q, sc.l3.act_sf, r_total, s.hidden, stream)?
                } else if attn_site_fused_mx {
                    sc.gemm.act()
                } else {
                    let x = Input::rows(sc.quantized, s.hidden);
                    sc.gemm.quantize(gpu, x, r_total, s.hidden, stream)?
                };
                g.wq_a.gemm(act, sc.q_low, r_total, stream)?;
                g.wkv.gemm(act, sc.key, r_total, stream)?;
            }
            None => match self.l1_for(r_total) {
                Some(l1) => self.project_qk_l1(
                    gpu,
                    l1,
                    r_total,
                    comm,
                    async_hc || r_total < GEMM_ROWS,
                    stream,
                )?,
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

        // 3. Batched front + window restore (`r_total <= 128` 1-launch; `> 128` per-seq).
        let row_pos_dev = if r_total <= 128 {
            Some(self.front_multi_rows(
                gpu,
                states,
                ks,
                &off,
                start_positions,
                r_total,
                use_l1,
                stream,
            )?)
        } else {
            for i in 0..n {
                let (k_rows, row0, pos) = (ks[i], off[i], start_positions[i]);
                states[i].restore_window(gpu, k.cache.window_restore, stream)?;
                self.at(pos + k_rows - 1)?;
                let slot = if k_rows == 1 {
                    states[i].window.offset(window_slot(pos) * HEAD_DIM * 2)
                } else {
                    sc.key.offset(row0 * HEAD_DIM * 2)
                };
                let turn = Turn {
                    positions: self.at(pos)?,
                    freqs: self.freqs,
                    rope: s.rope,
                };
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
                    None,
                    stream,
                )?;
            }
            None
        };

        // 4. Batched wq_b projection across all `r_total` rows per held part.
        let k_max = ks.iter().copied().max().unwrap_or(1);
        let slot_stride = WINDOW + k_max;
        let use_multi_attn = self.tensor_cores
            && n >= 2
            && k_max <= KEPT_ROWS
            && (4..=128).contains(&r_total)
            && n * slot_stride <= WINDOW + sc.rows;
        let base_h = held.held_heads_range(s.heads, s.o_groups).start;
        let mut q_tail: Option<(DevicePtr, usize)> = None;
        for part in held.range() {
            let h_range = held.heads_range(s.heads, s.o_groups, part);
            let heads = h_range.len();
            let of_held = (h_range.start - base_h) * sc.rows * HEAD_DIM * 2;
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
                    Some(l1) => {
                        q_tail = self.project_wq_b_l1_qtail(
                            gpu,
                            l1,
                            part,
                            q,
                            r_total,
                            false,
                            use_multi_attn,
                            comm,
                            stream,
                        )?;
                    }
                    None => {
                        let wq = w.attn.wq_b.rows_from(h_range.start * HEAD_DIM);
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
        let pre_compress = if self.ratio > 0 && n >= 2 {
            self.precompute_compress_multi(gpu, r_total, stream)?
        } else {
            None
        };
        let pre_index_q = if let Some(pos_dev) = row_pos_dev
            && self.ratio > 0
            && n >= 2
        {
            self.precompute_index_queries_multi(
                gpu,
                r_total,
                pos_dev,
                ks,
                start_positions,
                comm,
                use_l1,
                stream,
            )?
        } else {
            false
        };
        let mut attn_pre_quantized = false;
        // Pre-reserve `handoff.table` across all `r_total` rows so earlier
        // sequences' `Chosen::Table` pointers cannot dangle if a later sequence grows it.
        if self.ratio > 0 && (r_total > 1 || self.gemm.is_some()) {
            self.shared.handoff.lock().expect("handoff").table(
                gpu,
                r_total,
                s.index_topk,
                stream,
            )?;
        }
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
            self.unroll_windows_multi(gpu, states, ks, &off, start_positions, slot_stride, stream)?;
            let mut ka_ptrs = vec![0u64; r_total];
            let mut kb_ptrs = vec![0u64; r_total];
            let mut chosen_ptrs = vec![0u64; n];
            let mut row_keys = vec![0u32; r_total];
            let mut row_pos = vec![0u32; r_total];
            let mut row_seq = vec![0u32; r_total];
            let mut row_local = vec![0u32; r_total];
            let mut row_is_ring = vec![0u32; r_total];
            let mut host_uploads: Vec<(usize, Vec<i32>)> = Vec::new();
            for i in 0..n {
                let (k_rows, row0, pos) = (ks[i], off[i], start_positions[i]);
                let window = if k_rows == 1 {
                    states[i].window
                } else {
                    sc.chunk_keys.offset(i * slot_stride * HEAD_DIM * 2)
                };
                let mut compressed = states[i].window;
                let mut chosen = match k_rows {
                    1 => Chosen::Host(Vec::new()),
                    _ => Chosen::Table(DevicePtr::NULL),
                };
                if self.ratio > 0 {
                    if self.weights.compressor.is_some() {
                        self.compress_from_precomputed(
                            gpu,
                            states[i],
                            row0,
                            pos,
                            k_rows,
                            pre_compress,
                            stream,
                        )?;
                    }
                    (compressed, chosen) = self.compressed_rows_at(
                        gpu,
                        row0,
                        row0,
                        k_rows,
                        use_l1,
                        pre_index_q,
                        states[i],
                        pos,
                        comm,
                        None,
                        stream,
                    )?;
                }
                let keys_i = match chosen {
                    Chosen::Host(positions_c)
                        if positions_c
                            .iter()
                            .enumerate()
                            .all(|(idx, &p)| p == idx as i32) =>
                    {
                        chosen_ptrs[i] = 0;
                        WINDOW + positions_c.len()
                    }
                    Chosen::Host(positions_c) => {
                        let mut idx = window_row(pos);
                        idx.extend(positions_c);
                        let len = idx.len();
                        host_uploads.push((row0, idx));
                        chosen_ptrs[i] = 0;
                        len
                    }
                    Chosen::Table(table) => {
                        let most = match self.ratio {
                            0 => 0,
                            ratio => visible_groups(pos + k_rows - 1, ratio).min(s.index_topk),
                        };
                        chosen_ptrs[i] = table.0;
                        WINDOW + most
                    }
                };
                for r in 0..k_rows {
                    ka_ptrs[row0 + r] = window.0;
                    kb_ptrs[row0 + r] = compressed.0;
                    row_keys[row0 + r] = keys_i as u32;
                    row_pos[row0 + r] = (pos + r) as u32;
                    row_seq[row0 + r] = i as u32;
                    row_local[row0 + r] = r as u32;
                    row_is_ring[row0 + r] = u32::from(k_rows == 1);
                }
            }
            let mut meta = Vec::with_capacity((r_total * 2 + n) * 8 + (r_total * 5 + n * 2) * 4);
            meta.extend(ka_ptrs.iter().flat_map(|p| p.to_le_bytes()));
            let kb_off = meta.len();
            meta.extend(kb_ptrs.iter().flat_map(|p| p.to_le_bytes()));
            let ch_off = meta.len();
            meta.extend(chosen_ptrs.iter().flat_map(|p| p.to_le_bytes()));
            let rk_off = meta.len();
            meta.extend(row_keys.iter().flat_map(|rk| rk.to_le_bytes()));
            let pos_off = meta.len();
            meta.extend(row_pos.iter().flat_map(|rp| rp.to_le_bytes()));
            let sp_off = meta.len();
            meta.extend(
                start_positions
                    .iter()
                    .flat_map(|&p| (p as u32).to_le_bytes()),
            );
            let fl_off = meta.len();
            meta.extend(
                states
                    .iter()
                    .flat_map(|st| (st.swa_floor as u32).to_le_bytes()),
            );
            let rs_off = meta.len();
            meta.extend(row_seq.iter().flat_map(|v| v.to_le_bytes()));
            let rl_off = meta.len();
            meta.extend(row_local.iter().flat_map(|v| v.to_le_bytes()));
            let rr_off = meta.len();
            meta.extend(row_is_ring.iter().flat_map(|v| v.to_le_bytes()));
            let m = sc.stage_multi_meta(gpu, self.index, 2, &meta, stream)?;
            index::attn_index_multi(
                gpu,
                k.index.attn_index_multi,
                m.offset(ch_off),
                m.offset(sp_off),
                m.offset(fl_off),
                m.offset(rs_off),
                m.offset(rl_off),
                m.offset(rk_off),
                m.offset(rr_off),
                sc.idx,
                r_total,
                max_keys,
                s.index_topk,
                stream,
            )?;
            for (row0, idx) in host_uploads {
                let bytes: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
                gpu.copy_h2d_async(&bytes, sc.idx.offset(row0 * max_keys * 4), stream)?;
            }
            let fuse_mx = gemm.is_none() && self.l1_for(r_total).is_some();
            attn_pre_quantized = self.launch_multi_attn(
                gpu,
                r_total,
                max_keys,
                m,
                m.offset(kb_off),
                m.offset(rk_off),
                m.offset(pos_off),
                fuse_mx,
                q_tail,
                stream,
            )?;
        } else {
            // Pass 1: run all compress + indexer selections before any sequence
            // writes `sc.attended`, because `sc.scores_f32` aliases `sc.attended`.
            let mut per_seq: Vec<(DevicePtr, Chosen)> = Vec::with_capacity(n);
            for i in 0..n {
                let (k_rows, row0, pos) = (ks[i], off[i], start_positions[i]);
                let mut compressed = states[i].window;
                let mut chosen = match k_rows {
                    1 => Chosen::Host(Vec::new()),
                    _ => Chosen::Table(DevicePtr::NULL),
                };
                if self.ratio > 0 {
                    if self.weights.compressor.is_some() {
                        self.compress_from_precomputed(
                            gpu,
                            states[i],
                            row0,
                            pos,
                            k_rows,
                            pre_compress,
                            stream,
                        )?;
                    }
                    (compressed, chosen) = self.compressed_rows_at(
                        gpu,
                        row0,
                        row0,
                        k_rows,
                        use_l1,
                        pre_index_q,
                        states[i],
                        pos,
                        comm,
                        None,
                        stream,
                    )?;
                }
                per_seq.push((compressed, chosen));
            }
            // Pass 2: unroll windows, build `sc.idx`, and write `sc.attended`.
            for (i, (compressed, chosen)) in per_seq.into_iter().enumerate() {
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
                    let h_range = held.heads_range(s.heads, s.o_groups, part);
                    let heads = h_range.len();
                    let of_held = (h_range.start - base_h) * sc.rows * HEAD_DIM * 2;
                    let row_off = row0 * heads * HEAD_DIM * 2;
                    ops::sparse_attn(
                        gpu,
                        &k.cache,
                        sc.q.offset(of_held + row_off),
                        window,
                        compressed,
                        sc.idx,
                        w.attn.sink.offset(h_range.start * 4),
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
        self.output_multi_rows(
            gpu,
            gemm,
            r_total,
            comm,
            async_hc.then_some(streams),
            attn_pre_quantized,
            stream,
        )?;

        // 7. Batched FFN HC site + MoE (L3 decode for R<=16; Wide L3 for 17<=R<=128) + HC expand.
        if async_hc {
            self.finish_overlapped_with_defer(
                gpu,
                r_total,
                streams,
                pre,
                None,
                comm,
                defer_expand,
                stream,
            )?;
            if defer_expand {
                self.shared.handoff.lock().expect("handoff").pending_expand = Some(PendingExpand {
                    rows: r_total,
                    streams,
                    own: None,
                });
            }
            Ok(())
        } else {
            self.finish_with_defer(
                gpu,
                r_total,
                streams,
                pre,
                None,
                comm,
                None,
                defer_expand,
                stream,
            )
        }
    }
}
