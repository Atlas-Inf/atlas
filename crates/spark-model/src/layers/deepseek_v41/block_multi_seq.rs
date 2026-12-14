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
use super::parts::{self, PARTS};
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

        // 3. Per-sequence window restore + front (q_norm, kv_norm, RoPE, window write).
        for i in 0..active {
            let pos = positions[i];
            states[i].restore_window(gpu, k.cache.window_restore, stream)?;
            let slot = states[i].window.offset(window_slot(pos) * HEAD_DIM * 2);
            let turn = Turn {
                positions: self.at(pos)?,
                freqs: self.freqs,
                rope: s.rope,
            };
            ops::front(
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
                stream,
            )?;
            states[i].kept = None;
        }

        // 4. Batched wq_b projection per held part (reads wq_b ONCE for all N sequences).
        let (heads, groups) = (s.heads / PARTS, s.o_groups / PARTS);
        let group_in = s.heads / s.o_groups * HEAD_DIM;
        for part in held.range() {
            let of_held = (part - held.first) * sc.rows * heads * HEAD_DIM * 2;
            let q = sc.q.offset(of_held);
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
                active,
                heads * HEAD_DIM,
                w.attn.wq_b.k,
                stream,
            )?;
        }

        // 5. Per-sequence compress, indexer selection, and sparse attention.
        for i in 0..active {
            let pos = positions[i];
            let mut compressed = states[i].window;
            let mut chosen = Chosen::Host(Vec::new());
            if self.ratio > 0 {
                if self.weights.compressor.is_some() {
                    self.compress_from(gpu, states[i], i, pos, 1, stream)?;
                }
                (compressed, chosen) =
                    self.compressed_rows_at(gpu, i, i, 1, states[i], pos, comm, None, stream)?;
            }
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
                    w.attn.sink.offset(part * heads * 4),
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

        // 6. Batched wo_a + wo_b output projections (reads weights ONCE + ONE gather).
        for part in held.range() {
            let of_held = (part - held.first) * sc.rows * heads * HEAD_DIM * 2;
            let attended = sc.attended.offset(of_held);
            let (low, width) = (part * groups * s.o_rank, groups * s.o_rank);
            let o_low = sc.o_low.offset(part * active * width * 2);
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
        profile::stage(gpu, stream, "output_few multi", || {
            self.output_few(gpu, active, comm, stream)
        })?;

        // 7. Batched FFN HC site + MoE (ONE weight sweep + ONE AllReduce) + HC expand.
        self.finish(gpu, active, streams, pre, None, comm, None, stream)
    }
}
