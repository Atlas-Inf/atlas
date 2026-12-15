// SPDX-License-Identifier: AGPL-3.0-only

//! Batched multi-sequence draft-stage execution on [`Block`] (`total_rows = B * rows <= 16`).

use anyhow::Result;
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::Block;
use super::cache_recipe::WINDOW;
use super::draft_seq::slot_runs;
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
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.attn,
        );
        if let Some(l1) = self.l1_for(total_rows).filter(|l1| !l1.tp_split) {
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
            super::l3::fp8_gemv_mx(
                gpu,
                &k.l3,
                sc.l3.act_q,
                sc.l3.act_sf,
                l1.wkv,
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

    /// Batched draft stage across `windows.len()` sequences (`total_rows = B * rows <= 16`):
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
        let batch = windows.len();
        let total_rows = batch * rows_per_seq;
        anyhow::ensure!(
            (1..=sc.rows).contains(&total_rows) && positions_host.len() == total_rows,
            "draft stage {} batch: total_rows={total_rows} max={}",
            self.index,
            sc.rows,
        );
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
        if let Some(l1) = self.l1_for(total_rows) {
            self.project_qk_l1(gpu, l1, total_rows, comm, true, stream)?;
        } else {
            parts::project_two(
                gpu,
                k.parts.fp8_two,
                sc.quantized,
                (w.attn.wq_a.rows_from(0), w.attn.wq_a.n, sc.q_low),
                (w.attn.wkv.rows_from(0), w.attn.wkv.n, sc.key),
                s.hidden,
                total_rows,
                stream,
            )?;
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
            sc.q_low_normed,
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
        let (heads, groups) = (
            s.heads / super::parts::PARTS,
            s.o_groups / super::parts::PARTS,
        );
        let group_in = s.heads / s.o_groups * HEAD_DIM;
        let keys = WINDOW + rows_per_seq;
        let mut meta = Vec::with_capacity(total_rows * 24);
        for &win in windows {
            for _ in 0..rows_per_seq {
                meta.extend_from_slice(&win.0.to_le_bytes());
            }
        }
        let kb_off = meta.len();
        for _ in 0..total_rows {
            meta.extend_from_slice(&own.0.to_le_bytes());
        }
        let rk_off = meta.len();
        for _ in 0..total_rows {
            meta.extend_from_slice(&(keys as u32).to_le_bytes());
        }
        let pos_off = meta.len();
        for &pos in positions_host {
            meta.extend_from_slice(&pos.to_le_bytes());
        }
        gpu.copy_h2d_async(&meta, sc.multi_attn_meta, stream)?;
        let ka_dev = sc.multi_attn_meta;
        let kb_dev = sc.multi_attn_meta.offset(kb_off);
        let rk_dev = sc.multi_attn_meta.offset(rk_off);
        let pos_dev = sc.multi_attn_meta.offset(pos_off);
        let groups_attn = (total_rows * heads / 16) as u32;
        let scale = (HEAD_DIM as f32).powf(-0.5);
        for part in held.range() {
            let of_held = (part - held.first) * sc.rows * heads * HEAD_DIM * 2;
            let q = sc.q.offset(of_held);
            let attended = sc.attended.offset(of_held);
            if let Some(l1) = self.l1_for(total_rows) {
                self.project_wq_b_l1(gpu, l1, part, q, total_rows, false, stream)?;
            } else {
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
                    total_rows,
                    heads * HEAD_DIM,
                    w.attn.wq_b.k,
                    stream,
                )?;
            }
            spark_runtime::kernel_args::KernelLaunch::new(gpu, k.cache.attn_batch_multi)
                .grid([1, groups_attn, 1])
                .block([256, 1, 1])
                .arg_ptr(q)
                .arg_ptr(ka_dev)
                .arg_ptr(kb_dev)
                .arg_ptr(sc.idx)
                .arg_ptr(w.attn.sink.offset(part * heads * 4))
                .arg_ptr(attended)
                .arg_u32(heads as u32)
                .arg_ptr(rk_dev)
                .arg_u32(keys as u32)
                .arg_u32(WINDOW as u32)
                .arg_f32(scale)
                .arg_ptr(pos_dev)
                .arg_ptr(self.freqs)
                .arg_u32(s.rope as u32)
                .launch(stream)?;
            let (low, width) = (part * groups * s.o_rank, groups * s.o_rank);
            let o_low = sc.o_low.offset(part * total_rows * width * 2);
            if let Some(l1) = self.l1_for(total_rows) {
                self.project_wo_a_l1(gpu, l1, part, attended, o_low, total_rows, stream)?;
            } else {
                let quant = k.cache.fp8_quant_dequant;
                ops::fp8_quant_dequant(
                    gpu,
                    quant,
                    attended,
                    attended,
                    total_rows * groups * group_in,
                    stream,
                )?;
                parts::project_groups(
                    gpu,
                    k.parts.fp8_groups,
                    attended,
                    w.attn.wo_a.rows_from(low),
                    o_low,
                    total_rows,
                    groups,
                    s.o_rank,
                    group_in,
                    stream,
                )?;
            }
        }
        self.output_few(gpu, total_rows, comm, stream)?;
        self.finish(gpu, total_rows, streams, pre, None, comm, None, stream)
    }
}
