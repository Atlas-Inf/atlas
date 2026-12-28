// SPDX-License-Identifier: AGPL-3.0-only

//! Batched multi-sequence draft-stage execution on [`Block`] (`total_rows = B * rows <= 16`).

use anyhow::{Context, Result};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::Block;
use super::cache_recipe::WINDOW;
use super::draft_seq::slot_runs;
use super::gemm::{GEMM_ROWS, Input};
use super::l3::L3_WIDE_L1_MAX_M;
use super::ops::{self, HEAD_DIM, Turn};
use super::parts;

impl Block {
    /// Batched [`Self::main_keys`] across multiple sequences (`total_rows <= 16`):
    /// runs `wkv` and `kv_norm` ONCE across all sequences, then rotates and
    /// writes each sequence's slice into its own ring `window`.
    #[allow(clippy::too_many_arguments)]
    pub fn main_keys_batch(
        &self,
        gpu: &dyn GpuBackend,
        x: DevicePtr,
        total_rows: usize,
        spans: &[(DevicePtr, usize, usize)], // (window, start_pos, count)
        keys: DevicePtr,
        normed: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        self.main_keys_batch_mx(gpu, x, total_rows, spans, keys, normed, false, stream)
    }

    /// Like [`Self::main_keys_batch`], skipping redundant `act_quant_mx` when
    /// `x` is already quantized into `sc.l3.act_q/act_sf`.
    #[allow(clippy::too_many_arguments)]
    pub fn main_keys_batch_mx(
        &self,
        gpu: &dyn GpuBackend,
        x: DevicePtr,
        total_rows: usize,
        spans: &[(DevicePtr, usize, usize)], // (window, start_pos, count)
        keys: DevicePtr,
        normed: DevicePtr,
        pre_quantized: bool,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.attn,
        );
        if let Some(g) = self.gemm.as_ref().filter(|_| total_rows > L3_WIDE_L1_MAX_M) {
            sc.gemm.project(
                gpu,
                Input::rows(x, s.hidden),
                &g.wkv,
                keys,
                total_rows,
                stream,
            )?;
        } else if let Some(l1) = self.l1_for(total_rows) {
            if !pre_quantized {
                super::l3::act_quant_mx(
                    gpu,
                    &k.l3,
                    x,
                    sc.l3.act_q,
                    sc.l3.act_sf,
                    total_rows,
                    s.hidden,
                    stream,
                )?;
            }
            let wkv = l1.wkv_full.unwrap_or(l1.wkv);
            super::l3::fp8_gemv_mx(
                gpu,
                &k.l3,
                sc.l3.act_q,
                sc.l3.act_sf,
                wkv,
                keys,
                total_rows,
                HEAD_DIM,
                s.hidden,
                HEAD_DIM,
                super::l3::GemvOutMode::Bf16RowMajor,
                stream,
            )?;
        } else {
            let wkv = w.wkv.rows_from(0);
            parts::project_rows(
                gpu,
                k.parts.fp8,
                x,
                wkv.data,
                wkv.scales,
                keys,
                2,
                HEAD_DIM,
                total_rows,
                HEAD_DIM,
                s.hidden,
                stream,
            )?;
        }
        self.norm(gpu, keys, w.kv_norm, normed, total_rows, HEAD_DIM, stream)?;
        let (rotate, rope) = (k.cache.rotate, s.rope);
        let mut row0 = 0usize;
        for &(window, position, count) in spans {
            if count == 0 {
                continue;
            }
            self.at(position + count - 1)?;
            let positions = self.at(position)?;
            let seg = normed.offset(row0 * HEAD_DIM * 2);
            ops::rotate(
                gpu, rotate, seg, positions, self.freqs, count, 1, HEAD_DIM, rope, false, stream,
            )?;
            let mut done = 0;
            for (slot, run) in slot_runs(&(position..position + count)) {
                ops::fp8_quant_dequant(
                    gpu,
                    k.cache.fp8_quant_dequant,
                    seg.offset(done * HEAD_DIM * 2),
                    window.offset(slot * HEAD_DIM * 2),
                    run * HEAD_DIM,
                    stream,
                )?;
                done += run;
            }
            row0 += count;
        }
        Ok(())
    }

    /// Pack `[ka, kb, rk, pos]` metadata for [`Self::forward_drafts_batch_staged`].
    fn build_draft_batch_meta(
        &self,
        rows_per_seq: usize,
        windows: &[DevicePtr],
        positions_host: &[u32],
    ) -> Vec<u8> {
        let total_rows = windows.len() * rows_per_seq;
        let own = self.shared.scratch.chunk_keys;
        let keys = WINDOW + rows_per_seq;
        let mut meta = Vec::with_capacity(total_rows * 24);
        for &win in windows {
            for _ in 0..rows_per_seq {
                meta.extend_from_slice(&win.0.to_le_bytes());
            }
        }
        for _ in 0..total_rows {
            meta.extend_from_slice(&own.0.to_le_bytes());
        }
        for _ in 0..total_rows {
            meta.extend_from_slice(&(keys as u32).to_le_bytes());
        }
        for &pos in positions_host {
            meta.extend_from_slice(&pos.to_le_bytes());
        }
        meta
    }

    /// Stage this draft stage's batched attention metadata into event-gated
    /// `multi_meta` bank 0 before entering a CUDA graph.
    pub fn stage_draft_batch_meta(
        &self,
        gpu: &dyn GpuBackend,
        rows_per_seq: usize,
        windows: &[DevicePtr],
        positions_host: &[u32],
        stream: u64,
    ) -> Result<DevicePtr> {
        let meta = self.build_draft_batch_meta(rows_per_seq, windows, positions_host);
        self.shared
            .scratch
            .stage_multi_meta_bank(gpu, 0, self.index, 2, &meta, stream)
    }

    /// Batched draft stage across `windows.len()` sequences (`total_rows = B * rows`):
    /// reads every weight ONCE (`site`, `wq_a/wkv`, `wq_b`, `wo_a`, `wo_b`, `MoE`)
    /// and executes all `B` draft windows in ONE launch of `dsv41_attn_batch_multi_tc`.
    /// Caller populates `scratch.idx [total_rows, WINDOW + rows]` and
    /// `scratch.step_positions [total_rows]` beforehand.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_drafts_batch(
        &self,
        gpu: &dyn GpuBackend,
        rows_per_seq: usize,
        windows: &[DevicePtr],
        positions_host: &[u32],
        streams: DevicePtr,
        pre: DevicePtr,
        prev_moe_expand: bool,
        defer_expand: bool,
        comm: Option<&dyn CommBackend>,
        stream: u64,
    ) -> Result<()> {
        let batch = windows.len();
        let total_rows = batch * rows_per_seq;
        anyhow::ensure!(
            positions_host.len() == total_rows,
            "draft stage {} batch: positions_host={} != total_rows={total_rows}",
            self.index,
            positions_host.len(),
        );
        let meta = self.build_draft_batch_meta(rows_per_seq, windows, positions_host);
        let m_dev = self
            .shared
            .scratch
            .stage_multi_meta(gpu, self.index, 2, &meta, stream)?;
        self.forward_drafts_batch_staged(
            gpu,
            rows_per_seq,
            batch,
            m_dev,
            streams,
            pre,
            prev_moe_expand,
            defer_expand,
            comm,
            stream,
        )
    }

    /// Graph-capturable core of [`Self::forward_drafts_batch`]: reads `[ka, kb, rk, pos]`
    /// from pre-staged `m_dev` with zero host copies or host syncs.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_drafts_batch_staged(
        &self,
        gpu: &dyn GpuBackend,
        rows_per_seq: usize,
        batch: usize,
        m_dev: DevicePtr,
        streams: DevicePtr,
        pre: DevicePtr,
        prev_moe_expand: bool,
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
        let total_rows = batch * rows_per_seq;
        anyhow::ensure!(
            (1..=sc.rows).contains(&total_rows),
            "draft stage {} batch: total_rows={total_rows} max={}",
            self.index,
            sc.rows,
        );
        let async_hc = self.can_async_hc(total_rows, None);
        if async_hc {
            let before = prev_moe_expand.then(|| self.moe_parts(total_rows));
            self.site_prep_mx(gpu, before, total_rows, streams, pre, w.attn.norm, stream)?;
        } else {
            self.site(
                gpu,
                &w.hc_attn,
                None,
                total_rows,
                streams,
                pre,
                sc.site_pre,
                w.attn.norm,
                None,
                stream,
            )?;
        }
        let gemm = self.gemm.as_ref().filter(|_| total_rows > L3_WIDE_L1_MAX_M);
        match gemm {
            Some(g) => {
                let x = Input::rows(sc.quantized, s.hidden);
                let act = sc.gemm.quantize(gpu, x, total_rows, s.hidden, stream)?;
                g.wq_a.gemm(act, sc.q_low, total_rows, stream)?;
                g.wkv.gemm(act, sc.key, total_rows, stream)?;
            }
            None => match self.l1_for(total_rows) {
                Some(l1) => self.project_qk_l1(
                    gpu,
                    l1,
                    total_rows,
                    comm,
                    async_hc || total_rows < GEMM_ROWS,
                    stream,
                )?,
                None => parts::project_two(
                    gpu,
                    k.parts.fp8_two,
                    sc.quantized,
                    (w.attn.wq_a.rows_from(0), w.attn.wq_a.n, sc.q_low),
                    (w.attn.wkv.rows_from(0), w.attn.wkv.n, sc.key),
                    s.hidden,
                    total_rows,
                    stream,
                )?,
            },
        }
        let turn = Turn {
            positions: sc.step_positions,
            freqs: self.freqs,
            rope: s.rope,
        };
        let own = sc.chunk_keys;
        let mx_out = self
            .l1_for(total_rows)
            .is_some()
            .then_some((sc.l3.act_q, sc.l3.act_sf));
        ops::front_mx(
            gpu,
            k.cache.front,
            sc.q_low,
            w.attn.q_norm,
            if gemm.is_none() && mx_out.is_some() {
                DevicePtr::NULL
            } else {
                sc.q_low_normed
            },
            sc.key,
            w.attn.kv_norm,
            own,
            turn,
            s.q_rank,
            total_rows,
            s.norm_eps,
            mx_out,
            stream,
        )?;
        let keys = WINDOW + rows_per_seq;
        let ka_dev = m_dev;
        let kb_dev = m_dev.offset(total_rows * 8);
        let rk_dev = m_dev.offset(total_rows * 16);
        let pos_dev = m_dev.offset(total_rows * 20);
        let scale = (HEAD_DIM as f32).powf(-0.5);
        let base_h = held.held_heads_range(s.heads, s.o_groups).start;
        for part in held.range() {
            let h_range = held.heads_range(s.heads, s.o_groups, part);
            let heads = h_range.len();
            let groups_attn = (total_rows * heads.div_ceil(16)) as u32;
            let of_held = (h_range.start - base_h) * sc.rows * HEAD_DIM * 2;
            let q = sc.q.offset(of_held);
            let attended = sc.attended.offset(of_held);
            let mut q_tail: Option<(DevicePtr, usize)> = None;
            match gemm {
                Some(g) => sc.gemm.project(
                    gpu,
                    Input::rows(sc.q_low_normed, s.q_rank),
                    g.wq_b[part].as_ref().context("a held part of wq_b")?,
                    q,
                    total_rows,
                    stream,
                )?,
                None => match self.l1_for(total_rows) {
                    Some(l1) => {
                        q_tail = self.project_wq_b_l1_qtail(
                            gpu,
                            l1,
                            part,
                            q,
                            total_rows,
                            false,
                            true,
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
                            total_rows,
                            heads * HEAD_DIM,
                            w.attn.wq_b.k,
                            stream,
                        )?;
                    }
                },
            }
            if heads == 24 && (q_tail.is_some() || ops::h24_enabled()) {
                let (qt_ptr, q_local) = q_tail.unwrap_or((DevicePtr::NULL, 24));
                spark_runtime::kernel_args::KernelLaunch::new(gpu, k.cache.attn_batch_multi_h24)
                    .grid([1, total_rows as u32, 1])
                    .block([256, 1, 1])
                    .arg_ptr(q)
                    .arg_ptr(qt_ptr)
                    .arg_u32(q_local as u32)
                    .arg_ptr(ka_dev)
                    .arg_ptr(kb_dev)
                    .arg_ptr(sc.idx)
                    .arg_ptr(w.attn.sink.offset(h_range.start * 4))
                    .arg_ptr(attended)
                    .arg_ptr(rk_dev)
                    .arg_u32(keys as u32)
                    .arg_u32((WINDOW | ops::SPLIT_BF16_BIT) as u32)
                    .arg_f32(scale)
                    .arg_ptr(pos_dev)
                    .arg_ptr(self.freqs)
                    .arg_u32(s.rope as u32)
                    .launch(stream)?;
            } else {
                spark_runtime::kernel_args::KernelLaunch::new(gpu, k.cache.attn_batch_multi)
                    .grid([1, groups_attn, 1])
                    .block([256, 1, 1])
                    .arg_ptr(q)
                    .arg_ptr(ka_dev)
                    .arg_ptr(kb_dev)
                    .arg_ptr(sc.idx)
                    .arg_ptr(w.attn.sink.offset(h_range.start * 4))
                    .arg_ptr(attended)
                    .arg_u32(heads as u32)
                    .arg_ptr(rk_dev)
                    .arg_u32(keys as u32)
                    .arg_u32((WINDOW | ops::SPLIT_BF16_BIT) as u32)
                    .arg_f32(scale)
                    .arg_ptr(pos_dev)
                    .arg_ptr(self.freqs)
                    .arg_u32(s.rope as u32)
                    .launch(stream)?;
            }
        }
        self.output_multi_rows(
            gpu,
            gemm,
            total_rows,
            comm,
            async_hc.then_some(streams),
            false,
            stream,
        )?;
        if async_hc {
            self.finish_overlapped_with_defer(
                gpu,
                total_rows,
                streams,
                pre,
                None,
                comm,
                defer_expand,
                stream,
            )
        } else {
            self.finish(gpu, total_rows, streams, pre, None, comm, None, stream)
        }
    }
}
