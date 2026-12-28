// SPDX-License-Identifier: AGPL-3.0-only

//! Pointer-independent piecewise CUDA-graph capture for multi-sequence ragged
//! DeepSeek-V4.1 verify (`C = 2..=64`, `4 <= R <= 64`).
//!
//! All per-step pointers (`window`, `kept_window`, `compressed`, `table`) and
//! per-step positions (`start_positions`, `swa_floor`, `row_keys`) are staged
//! into bank 0 of coherent page-locked [`Scratch::multi_meta`] on CPU before
//! graph replay, so captured graphs key ONLY on `(layer_run, r_total, n,
//! max_keys_bucket, any_k_gt_1, first_has_pending)` and hit across arbitrary
//! sequence churn with zero host launch bubbles.

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::super::cache_recipe::{WINDOW, visible_groups, window_slot};
use super::super::index;
use super::super::l3::L3_WIDE_L1_MAX_M;
use super::super::ops::{HEAD_DIM, MAX_KEYS};
use super::super::seen::MultiMetaLayout;
use super::super::state::{KEPT_ROWS, SeqState};
use super::Layer;
use crate::layer::{ForwardContext, LayerState};

/// Max rows in a graphed multi-seq verify; also bounds sequences (each has >= 1 row).
const ROWS: usize = L3_WIDE_L1_MAX_M;

impl Layer {
    /// Whether this layer can participate in a multi-sequence piecewise CUDA
    /// graph for `n` sequences (`r_total = sum(ks)` rows, `4 <= r_total <= 64`).
    pub(crate) fn is_multi_graph_capturable(
        &self,
        r_total: usize,
        ks: &[usize],
        start_positions: &[usize],
    ) -> bool {
        let n = ks.len();
        if self.first
            || self.last
            || self.ahead.is_some()
            || self.lookup.is_some()
            || self.target.is_some()
            || self.block.weights.compressor.is_some()
            || self.block.ratio == 0
            || !self.block.tensor_cores
            || n < 2
            || !(4..=L3_WIDE_L1_MAX_M).contains(&r_total)
        {
            return false;
        }
        let (s, sc) = (&self.block.shared.shape, &self.block.shared.scratch);
        let k_max = ks.iter().copied().max().unwrap_or(1);
        let slot_stride = WINDOW + k_max;
        if n * slot_stride > WINDOW + sc.rows || !self.block.can_async_hc(r_total, None) {
            return false;
        }
        if self.block.l1_for(r_total).is_none() {
            return false;
        }
        if !(self.block.can_moe_l3(r_total) || self.block.can_moe_l3_wide(r_total)) {
            return false;
        }
        if self.block.weights.indexer.is_some() {
            // Passthrough indexer layers (visible <= index_topk for every seq) stay in the graph.
            let all_passthrough = (0..n).all(|i| {
                visible_groups(start_positions[i] + ks[i] - 1, self.block.ratio) <= s.index_topk
            });
            if !all_passthrough {
                return false;
            }
        }
        true
    }

    /// Take and match any deferred MoE `expand_parts` left by the previous eager layer.
    pub(crate) fn take_pending_expand_for_multi(
        &self,
        gpu: &dyn GpuBackend,
        r_total: usize,
        streams: DevicePtr,
        stream: u64,
    ) -> Result<bool> {
        let pending = self
            .block
            .shared
            .handoff
            .lock()
            .expect("handoff")
            .pending_expand
            .take();
        match pending {
            Some(p) if p.rows == r_total && p.streams == streams && p.own.is_none() => Ok(true),
            Some(p) => {
                self.block
                    .run_expand_parts(gpu, p.rows, p.streams, p.own, stream)?;
                Ok(false)
            }
            None => Ok(false),
        }
    }

    /// Max keys bucket (`256` or `MAX_KEYS = 640`) covering all `n` sequences.
    pub(crate) fn multi_keys_bucket(
        &self,
        ks: &[usize],
        start_positions: &[usize],
    ) -> Result<usize> {
        let s = &self.block.shared.shape;
        let max_keys = (0..ks.len())
            .map(|i| {
                let most = match self.block.ratio {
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
            "layer {}: {max_keys} keys > {MAX_KEYS}",
            self.block.index
        );
        Ok(if max_keys <= 256 { 256 } else { MAX_KEYS })
    }

    /// Verify `shared.handoff` holds valid compressed keys for every sequence before
    /// mutating any layer state in a multi-seq graphed run.
    pub(crate) fn has_multi_handoff(&self, r_total: usize, ks: &[usize], off: &[usize]) -> bool {
        let handoff = self.block.shared.handoff.lock().expect("handoff");
        handoff.rows.len() >= r_total
            && (0..ks.len()).all(|i| !handoff.rows[off[i] + ks[i] - 1].compressed.is_null())
    }

    /// Synchronize prior bank-0 graph execution before overwriting `layers`' slots.
    pub(crate) fn prepare_multi_graph_meta(
        &self,
        gpu: &dyn GpuBackend,
        layers: std::ops::Range<usize>,
        stream: u64,
    ) -> Result<()> {
        self.block
            .shared
            .scratch
            .multi_meta
            .prepare_bank0(gpu, layers, stream)
    }

    /// Record completion of a bank-0 graphed run on `stream`.
    pub(crate) fn mark_multi_graph_meta_launched(
        &self,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        self.block
            .shared
            .scratch
            .multi_meta
            .mark_bank0_launched(gpu, stream)
    }

    /// Pre-graph host prep for one multi-seq graphed layer: restore rolled-back
    /// windows, write zero-copy bank-0 `multi_meta` slots 0/1/2, update `kept`/`len`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prep_multi_graphed(
        &self,
        gpu: &dyn GpuBackend,
        states: &mut [&mut (dyn LayerState + 'static)],
        ks: &[usize],
        off: &[usize],
        start_positions: &[usize],
        r_total: usize,
        slot_stride: usize,
        stream: u64,
    ) -> Result<bool> {
        let (s, k, sc) = (
            &self.block.shared.shape,
            &self.block.shared.kernels,
            &self.block.shared.scratch,
        );
        let n = states.len();
        ensure!(
            n <= r_total && r_total <= ROWS,
            "deepseek_v41: multi_graph stack bounds n={n} r_total={r_total}"
        );
        let mut seq_states: Vec<&mut SeqState> = Vec::with_capacity(n);
        for st in states.iter_mut() {
            seq_states.push(
                st.as_any_mut()
                    .downcast_mut::<SeqState>()
                    .context("deepseek_v41: multi_graph state type mismatch")?,
            );
        }

        // Check handoff compressed keys & table ptrs left by the preceding key/index source.
        let mut compressed_ptrs = [0u64; ROWS];
        let table_base = {
            let handoff = self.block.shared.handoff.lock().expect("handoff");
            if handoff.rows.len() < r_total {
                return Ok(false);
            }
            for i in 0..n {
                let ptr = handoff.rows[off[i] + ks[i] - 1].compressed;
                if ptr.is_null() {
                    return Ok(false);
                }
                compressed_ptrs[i] = ptr.0;
            }
            handoff.table_ptr()
        };

        // Slot 0: front_multi_rows (`slot_ptrs[r_total]`, `row_pos[r_total]`).
        let mut front_buf = [0u8; ROWS * 12];
        let mut row_pos = [0u32; ROWS];
        let mut f_pos = 0usize;
        for i in 0..n {
            let (k_rows, row0, pos) = (ks[i], off[i], start_positions[i]);
            seq_states[i].restore_window(gpu, k.cache.window_restore, stream)?;
            self.block.at(pos + k_rows - 1)?;
            for r in 0..k_rows {
                let slot = if k_rows == 1 {
                    seq_states[i].window.offset(window_slot(pos) * HEAD_DIM * 2)
                } else {
                    sc.key.offset((row0 + r) * HEAD_DIM * 2)
                };
                front_buf[f_pos..f_pos + 8].copy_from_slice(&slot.0.to_le_bytes());
                f_pos += 8;
                row_pos[row0 + r] = (pos + r) as u32;
            }
        }
        for &rp in &row_pos[..r_total] {
            front_buf[f_pos..f_pos + 4].copy_from_slice(&rp.to_le_bytes());
            f_pos += 4;
        }
        sc.stage_multi_meta_bank(gpu, 0, self.block.index, 0, &front_buf[..f_pos], stream)?;

        // Slot 1: unroll_windows_multi (always populated when any k > 1).
        if ks.iter().any(|&kr| kr > 1) {
            let mut u_buf = [0u8; ROWS * 40];
            let mut u_pos = 0usize;
            for st in &seq_states {
                u_buf[u_pos..u_pos + 8].copy_from_slice(&st.window.0.to_le_bytes());
                u_pos += 8;
            }
            for i in 0..n {
                let ptr = sc.chunk_keys.offset(i * slot_stride * HEAD_DIM * 2).0;
                u_buf[u_pos..u_pos + 8].copy_from_slice(&ptr.to_le_bytes());
                u_pos += 8;
            }
            for st in &seq_states {
                u_buf[u_pos..u_pos + 8].copy_from_slice(&st.kept_window.0.to_le_bytes());
                u_pos += 8;
            }
            for &r0 in &off[..n] {
                u_buf[u_pos..u_pos + 4].copy_from_slice(&(r0 as u32).to_le_bytes());
                u_pos += 4;
            }
            for &p in start_positions {
                u_buf[u_pos..u_pos + 4].copy_from_slice(&(p as u32).to_le_bytes());
                u_pos += 4;
            }
            for &kr in ks {
                u_buf[u_pos..u_pos + 4].copy_from_slice(&(kr as u32).to_le_bytes());
                u_pos += 4;
            }
            for &kr in ks {
                let kp = if kr <= KEPT_ROWS { kr } else { 0 } as u32;
                u_buf[u_pos..u_pos + 4].copy_from_slice(&kp.to_le_bytes());
                u_pos += 4;
            }
            sc.stage_multi_meta_bank(gpu, 0, self.block.index, 1, &u_buf[..u_pos], stream)?;
        }

        // Slot 2: attn_index_multi + launch_multi_attn.
        let mut ka_ptrs = [0u64; ROWS];
        let mut kb_ptrs = [0u64; ROWS];
        let mut chosen_ptrs = [0u64; ROWS];
        let mut row_keys = [0u32; ROWS];
        let mut row_seq = [0u32; ROWS];
        let mut row_local = [0u32; ROWS];
        let mut row_is_ring = [0u32; ROWS];
        for i in 0..n {
            let (k_rows, row0, pos) = (ks[i], off[i], start_positions[i]);
            let window = if k_rows == 1 {
                seq_states[i].window
            } else {
                sc.chunk_keys.offset(i * slot_stride * HEAD_DIM * 2)
            };
            let visible = visible_groups(pos + k_rows - 1, self.block.ratio);
            chosen_ptrs[i] = if visible > s.index_topk && !table_base.is_null() {
                table_base.offset(row0 * s.index_topk * 4).0
            } else {
                0
            };
            for r in 0..k_rows {
                let vis_r = visible_groups(pos + r, self.block.ratio).min(s.index_topk);
                ka_ptrs[row0 + r] = window.0;
                kb_ptrs[row0 + r] = compressed_ptrs[i];
                row_keys[row0 + r] = (WINDOW + vis_r) as u32;
                row_seq[row0 + r] = i as u32;
                row_local[row0 + r] = r as u32;
                row_is_ring[row0 + r] = u32::from(k_rows == 1);
            }
            seq_states[i].kept = (k_rows > 1 && k_rows <= KEPT_ROWS).then_some((pos, k_rows));
            seq_states[i].len = pos + k_rows;
        }
        let mut a_buf = [0u8; ROWS * 3 * 8 + ROWS * 7 * 4];
        let mut a_pos = 0usize;
        for &p in &ka_ptrs[..r_total] {
            a_buf[a_pos..a_pos + 8].copy_from_slice(&p.to_le_bytes());
            a_pos += 8;
        }
        for &p in &kb_ptrs[..r_total] {
            a_buf[a_pos..a_pos + 8].copy_from_slice(&p.to_le_bytes());
            a_pos += 8;
        }
        for &p in &chosen_ptrs[..n] {
            a_buf[a_pos..a_pos + 8].copy_from_slice(&p.to_le_bytes());
            a_pos += 8;
        }
        for &v in &row_keys[..r_total] {
            a_buf[a_pos..a_pos + 4].copy_from_slice(&v.to_le_bytes());
            a_pos += 4;
        }
        for &v in &row_pos[..r_total] {
            a_buf[a_pos..a_pos + 4].copy_from_slice(&v.to_le_bytes());
            a_pos += 4;
        }
        for &p in start_positions {
            a_buf[a_pos..a_pos + 4].copy_from_slice(&(p as u32).to_le_bytes());
            a_pos += 4;
        }
        for st in &seq_states {
            a_buf[a_pos..a_pos + 4].copy_from_slice(&(st.swa_floor as u32).to_le_bytes());
            a_pos += 4;
        }
        for &v in &row_seq[..r_total] {
            a_buf[a_pos..a_pos + 4].copy_from_slice(&v.to_le_bytes());
            a_pos += 4;
        }
        for &v in &row_local[..r_total] {
            a_buf[a_pos..a_pos + 4].copy_from_slice(&v.to_le_bytes());
            a_pos += 4;
        }
        for &v in &row_is_ring[..r_total] {
            a_buf[a_pos..a_pos + 4].copy_from_slice(&v.to_le_bytes());
            a_pos += 4;
        }
        sc.stage_multi_meta_bank(gpu, 0, self.block.index, 2, &a_buf[..a_pos], stream)?;
        Ok(true)
    }

    /// Pure-GPU graph-capturable multi-seq forward for one layer: reads all
    /// per-step metadata from fixed bank-0 `sc.multi_meta` pointers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_multi_graphed(
        &self,
        r_total: usize,
        n: usize,
        max_keys_bucket: usize,
        any_k_gt_1: bool,
        prev_moe_expand: bool,
        defer_expand: bool,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        let (gpu, shared) = (ctx.gpu, &self.block.shared);
        let (s, k, sc, w) = (
            &shared.shape,
            &shared.kernels,
            &shared.scratch,
            &self.block.weights,
        );
        let streams = ctx.buffers.hc_streams();
        let pre = ctx.buffers.hc_post();
        let comm = ctx.comm.filter(|_| ctx.config.ep_world_size > 1);
        let lay = MultiMetaLayout { r_total, n };

        let before = prev_moe_expand.then(|| self.block.moe_parts(r_total));
        self.block
            .site_prep_mx(gpu, before, r_total, streams, pre, w.attn.norm, stream)?;
        let l1 = self
            .block
            .l1_for(r_total)
            .context("dsv41 multi graph: L1 weights required")?;
        self.block
            .project_qk_l1(gpu, l1, r_total, comm, true, stream)?;

        let m0 = sc.multi_meta_ptr(0, self.block.index, 0);
        KernelLaunch::new(gpu, k.cache.front_multi)
            .grid([r_total as u32, 1, 1])
            .block([1024, 1, 1])
            .arg_ptr(sc.q_low)
            .arg_ptr(w.attn.q_norm)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(sc.key)
            .arg_ptr(w.attn.kv_norm)
            .arg_ptr(m0)
            .arg_ptr(m0.offset(lay.front_pos_off()))
            .arg_ptr(self.block.freqs)
            .arg_u32(s.q_rank as u32)
            .arg_u32(s.rope as u32)
            .arg_f32(s.norm_eps)
            .arg_ptr(sc.l3.act_q)
            .arg_ptr(sc.l3.act_sf)
            .launch(stream)?;

        let base_h = shared.held.held_heads_range(s.heads, s.o_groups).start;
        let mut q_tail: Option<(DevicePtr, usize)> = None;
        for part in shared.held.range() {
            let h_range = shared.held.heads_range(s.heads, s.o_groups, part);
            let of_held = (h_range.start - base_h) * sc.rows * HEAD_DIM * 2;
            q_tail = self.block.project_wq_b_l1_qtail(
                gpu,
                l1,
                part,
                sc.q.offset(of_held),
                r_total,
                false,
                true,
                comm,
                stream,
            )?;
        }

        if any_k_gt_1 {
            let m1 = sc.multi_meta_ptr(0, self.block.index, 1);
            KernelLaunch::new(gpu, k.cache.window_unroll_multi)
                .grid([(WINDOW * HEAD_DIM / 8).div_ceil(256) as u32, n as u32, 1])
                .block([256, 1, 1])
                .arg_ptr(m1)
                .arg_ptr(m1.offset(lay.unroll_run_off()))
                .arg_ptr(m1.offset(lay.unroll_kept_off()))
                .arg_ptr(sc.key)
                .arg_ptr(m1.offset(lay.unroll_ro_off()))
                .arg_ptr(m1.offset(lay.unroll_pos_off()))
                .arg_ptr(m1.offset(lay.unroll_kr_off()))
                .arg_ptr(m1.offset(lay.unroll_kp_off()))
                .launch(stream)?;
        }

        let m2 = sc.multi_meta_ptr(0, self.block.index, 2);
        index::attn_index_multi(
            gpu,
            k.index.attn_index_multi,
            m2.offset(lay.attn_ch_off()),
            m2.offset(lay.attn_sp_off()),
            m2.offset(lay.attn_fl_off()),
            m2.offset(lay.attn_rs_off()),
            m2.offset(lay.attn_rl_off()),
            m2.offset(lay.attn_rk_off()),
            m2.offset(lay.attn_rr_off()),
            sc.idx,
            r_total,
            max_keys_bucket,
            s.index_topk,
            stream,
        )?;
        let attn_pre_quantized = self.block.launch_multi_attn(
            gpu,
            r_total,
            max_keys_bucket,
            m2,
            m2.offset(lay.attn_kb_off()),
            m2.offset(lay.attn_rk_off()),
            m2.offset(lay.attn_pos_off()),
            true,
            q_tail,
            stream,
        )?;
        self.block.output_multi_rows(
            gpu,
            None,
            r_total,
            comm,
            Some(streams),
            attn_pre_quantized,
            stream,
        )?;
        self.block.finish_overlapped_with_defer(
            gpu,
            r_total,
            streams,
            pre,
            None,
            comm,
            defer_expand,
            stream,
        )?;
        Ok(defer_expand)
    }
}
