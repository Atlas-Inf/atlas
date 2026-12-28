// SPDX-License-Identifier: AGPL-3.0-only

//! Multi-sequence batched decode for a DeepSeek-V4.1 block (`C = 2..=N`).
//!
//! Batches every weight-bound projection (`hc_attn`, `wq_a/wkv`, `wq_b`,
//! `wo_a`, `wo_b`, `hc_ffn`, `route_fast`, `MoE` + single collective,
//! `hc_expand`) across all `N` active sequences in ONE weight sweep, while
//! looping per-sequence ONLY over the tiny state operations (`restore_window`,
//! `front`, `compress`, `indexer`, `sparse_attn`).

use anyhow::{Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::Block;
use super::block_index::Chosen;
use super::cache_recipe::{WINDOW, visible_groups, window_row, window_slot};
use super::index;
use super::ops::{self, HEAD_DIM, MAX_KEYS, Turn};
use super::parts;
use super::profile;
use super::state::SeqState;

impl Block {
    /// Run `active` independent single-token sequences (`states[0..active]` at
    /// `positions[0..active]`) through this block in one weight sweep.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_multi_seq(
        &self,
        gpu: &dyn GpuBackend,
        active: usize,
        streams: DevicePtr,
        pre: DevicePtr,
        states: &mut [&mut SeqState],
        positions: &[usize],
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
        ensure!(
            (1..=sc.rows).contains(&active) && states.len() == active && positions.len() == active,
            "deepseek_v41 multi_seq: active={active}, max={}",
            sc.rows
        );

        // 1. Batched attention Hyper-Connection site for all `active` sequences.
        self.site(
            gpu,
            &w.hc_attn,
            None,
            active,
            streams,
            pre,
            sc.site_pre,
            w.attn.norm,
            None,
            stream,
        )?;

        // 2. Batched wq_a and wkv (reads weights ONCE for all N sequences).
        if let Some(l1) = self.l1_for(active) {
            self.project_qk_l1(gpu, l1, active, comm, true, stream)?;
        } else {
            parts::project_two(
                gpu,
                k.parts.fp8_two,
                sc.quantized,
                (w.attn.wq_a.rows_from(0), w.attn.wq_a.n, sc.q_low),
                (w.attn.wkv.rows_from(0), w.attn.wkv.n, sc.key),
                s.hidden,
                active,
                stream,
            )?;
        }

        // 3. Per-sequence window restore + front (q_norm, kv_norm, RoPE, window write).
        let use_l1 = self.l1_for(active).is_some();
        for i in 0..active {
            let pos = positions[i];
            states[i].restore_window(gpu, k.cache.window_restore, stream)?;
            let slot = states[i].window.offset(window_slot(pos) * HEAD_DIM * 2);
            let turn = Turn {
                positions: self.at(pos)?,
                freqs: self.freqs,
                rope: s.rope,
            };
            let mx_out = use_l1.then_some((
                sc.l3.act_q.offset(i * s.q_rank),
                sc.l3.act_sf.offset(i * (s.q_rank / 32)),
            ));
            ops::front_mx(
                gpu,
                k.cache.front,
                sc.q_low.offset(i * s.q_rank * 2),
                w.attn.q_norm,
                sc.q_low_normed.offset(i * s.q_rank * 2),
                sc.key.offset(i * HEAD_DIM * 2),
                w.attn.kv_norm,
                slot,
                turn,
                s.q_rank,
                1,
                s.norm_eps,
                mx_out,
                stream,
            )?;
            states[i].kept = None;
        }

        // 4. Batched wq_b projection per held part (reads wq_b ONCE for all N sequences).
        let group_in = s.heads / s.o_groups * HEAD_DIM;
        let base_h = held.held_heads_range(s.heads, s.o_groups).start;
        for part in held.range() {
            let h_range = held.heads_range(s.heads, s.o_groups, part);
            let heads = h_range.len();
            let of_held = (h_range.start - base_h) * sc.rows * HEAD_DIM * 2;
            let q = sc.q.offset(of_held);
            if let Some(l1) = self.l1_for(active) {
                self.project_wq_b_l1(gpu, l1, part, q, active, false, stream)?;
            } else {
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
                    active,
                    heads * HEAD_DIM,
                    w.attn.wq_b.k,
                    stream,
                )?;
            }
        }

        // 5. Per-sequence compress, indexer selection, and sparse attention.
        // When `self.tensor_cores` is active for `active >= 4`, execute ALL
        // `active` sequences' attention in ONE launch of `dsv41_attn_batch_multi_tc`
        // instead of `active * 3` serial launches!
        let use_multi_attn = self.tensor_cores && (4..=128).contains(&active);
        // Pre-reserve `handoff.table` across all `active` rows so earlier
        // sequences' `Chosen::Table` pointers cannot dangle if a later row grows it.
        if self.ratio > 0 && self.gemm.is_some() {
            self.shared.handoff.lock().expect("handoff").table(
                gpu,
                active,
                s.index_topk,
                stream,
            )?;
        }
        if use_multi_attn {
            let max_keys = (0..active)
                .map(|i| {
                    let most = match self.ratio {
                        0 => 0,
                        ratio => visible_groups(positions[i], ratio).min(s.index_topk),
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
            let mut ka_ptrs = vec![0u64; active];
            let mut kb_ptrs = vec![0u64; active];
            let mut row_keys = vec![0u32; active];
            let mut row_pos = vec![0u32; active];
            for i in 0..active {
                let pos = positions[i];
                let mut compressed = states[i].window;
                let mut chosen = Chosen::Host(Vec::new());
                if self.ratio > 0 {
                    if self.weights.compressor.is_some() {
                        self.compress_from(gpu, states[i], i, pos, 1, stream)?;
                    }
                    (compressed, chosen) = self.compressed_rows_at(
                        gpu, i, i, 1, use_l1, false, states[i], pos, comm, None, stream,
                    )?;
                }
                let idx_dst = sc.idx.offset(i * max_keys * 4);
                let keys_i = match chosen {
                    Chosen::Host(positions_c)
                        if positions_c
                            .iter()
                            .enumerate()
                            .all(|(k_i, &p)| p == k_i as i32) =>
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
                            ratio => visible_groups(pos, ratio).min(s.index_topk),
                        };
                        let keys = WINDOW + most;
                        index::attn_index(
                            gpu,
                            k.index.attn_index,
                            table,
                            idx_dst,
                            keys,
                            s.index_topk,
                            pos,
                            1,
                            true,
                            states[i].swa_floor,
                            stream,
                        )?;
                        keys
                    }
                };
                ka_ptrs[i] = states[i].window.0;
                kb_ptrs[i] = compressed.0;
                row_keys[i] = keys_i as u32;
                row_pos[i] = pos as u32;
            }
            let mut meta = Vec::with_capacity(active * 24);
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
            let m = sc.stage_multi_meta(gpu, self.index, 2, &meta, stream)?;
            let ka_dev = m;
            let kb_dev = m.offset(kb_off);
            let rk_dev = m.offset(rk_off);
            let pos_dev = m.offset(pos_off);
            let scale = (HEAD_DIM as f32).powf(-0.5);
            for part in held.range() {
                let h_range = held.heads_range(s.heads, s.o_groups, part);
                let heads = h_range.len();
                let groups_attn = (active * heads.div_ceil(16)) as u32;
                let of_held = (h_range.start - base_h) * sc.rows * HEAD_DIM * 2;
                profile::stage(gpu, stream, "attention", || {
                    spark_runtime::kernel_args::KernelLaunch::new(gpu, k.cache.attn_batch_multi)
                        .grid([1, groups_attn, 1])
                        .block([256, 1, 1])
                        .arg_ptr(sc.q.offset(of_held))
                        .arg_ptr(ka_dev)
                        .arg_ptr(kb_dev)
                        .arg_ptr(sc.idx)
                        .arg_ptr(w.attn.sink.offset(h_range.start * 4))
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
            // Pass 1: run all compress + indexer selections before any sequence
            // writes `sc.attended`, because `sc.scores_f32` aliases `sc.attended`.
            let mut per_seq: Vec<(DevicePtr, Chosen)> = Vec::with_capacity(active);
            for i in 0..active {
                let pos = positions[i];
                let mut compressed = states[i].window;
                let mut chosen = Chosen::Host(Vec::new());
                if self.ratio > 0 {
                    if self.weights.compressor.is_some() {
                        self.compress_from(gpu, states[i], i, pos, 1, stream)?;
                    }
                    (compressed, chosen) = self.compressed_rows_at(
                        gpu, i, i, 1, use_l1, false, states[i], pos, comm, None, stream,
                    )?;
                }
                per_seq.push((compressed, chosen));
            }
            // Pass 2: build `sc.idx` and write each sequence's slice of `sc.attended`.
            for (i, (compressed, chosen)) in per_seq.into_iter().enumerate() {
                let pos = positions[i];
                let keys = match chosen {
                    Chosen::Host(positions_c)
                        if positions_c.iter().enumerate().all(|(k, &p)| p == k as i32) =>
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
                            ratio => visible_groups(pos, ratio).min(s.index_topk),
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
                            1,
                            true,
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
                    let row_off = i * heads * HEAD_DIM * 2;
                    let q_row = sc.q.offset(of_held + row_off);
                    let att_row = sc.attended.offset(of_held + row_off);
                    ops::sparse_attn(
                        gpu,
                        &k.cache,
                        q_row,
                        states[i].window,
                        compressed,
                        sc.idx,
                        w.attn.sink.offset(h_range.start * 4),
                        att_row,
                        sc.attn_records,
                        1,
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

        // 6. Batched wo_a + wo_b output projections (reads weights ONCE + ONE gather).
        for part in held.range() {
            let h_range = held.heads_range(s.heads, s.o_groups, part);
            let g_range = held.group_range(s.o_groups, part);
            let groups = g_range.len();
            let of_held = (h_range.start - base_h) * sc.rows * HEAD_DIM * 2;
            let attended = sc.attended.offset(of_held);
            let low = g_range.start * s.o_rank;
            let o_low = sc.o_low.offset(g_range.start * active * s.o_rank * 2);
            if let Some(l1) = self.l1_for(active) {
                self.project_wo_a_l1(gpu, l1, part, attended, o_low, active, stream)?;
            } else {
                let quant = k.cache.fp8_quant_dequant;
                ops::fp8_quant_dequant(
                    gpu,
                    quant,
                    attended,
                    attended,
                    active * groups * group_in,
                    stream,
                )?;
                parts::project_groups(
                    gpu,
                    k.parts.fp8_groups,
                    attended,
                    w.attn.wo_a.rows_from(low),
                    o_low,
                    active,
                    groups,
                    s.o_rank,
                    group_in,
                    stream,
                )?;
            }
        }
        profile::stage(gpu, stream, "output_few multi", || {
            self.output_few(gpu, active, comm, stream)
        })?;

        // 7. Batched FFN HC site + MoE (ONE weight sweep + ONE AllReduce) + HC expand.
        self.finish(gpu, active, streams, pre, None, comm, None, stream)
    }
}
