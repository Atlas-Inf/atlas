// SPDX-License-Identifier: AGPL-3.0-only

//! The attention sublayer of a DeepSeek-V4.1 block on one token.

use anyhow::{Context, Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::Block;
use super::block_index::Chosen;
use super::cache_recipe::{WINDOW, visible_groups, window_row, window_slot};
use super::gemm::{GEMM_ROWS, Input, Sent};
use super::index;
use super::l3::{L3_DECODE_MAX_M, L3_WIDE_L1_MAX_M};
use super::ops::{self, Coded, HEAD_DIM, MAX_KEYS, Turn};
use super::owned::{self, Owned};
use super::parts::{self, PARTS};
use super::profile;
use super::shape::Scratch;
use super::state::{KEPT_ROWS, SeqState};

impl Block {
    /// The device word holding `position`, for a rotation to read.
    pub(super) fn at(&self, position: usize) -> Result<DevicePtr> {
        let sc = &self.shared.scratch;
        ensure!(
            position < sc.max_groups,
            "layer {}: position {position} of at most {}",
            self.index,
            sc.max_groups
        );
        Ok(sc.positions.offset(position * 4))
    }

    /// Attention of the `rows` inputs in `scratch.normed`, and in FP8 in
    /// `scratch.quantized`, into the parts of [`Block::attention_parts`].
    /// The heads, and the output projections behind them, are in four parts;
    /// `comm` reaches the ranks that hold the others.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention(
        &self,
        gpu: &dyn GpuBackend,
        row: usize,
        rows: usize,
        state: &mut SeqState,
        position: usize,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        skip_compress: bool,
        stream: u64,
    ) -> Result<()> {
        self.attention_mx(
            gpu,
            row,
            rows,
            state,
            position,
            comm,
            own,
            skip_compress,
            false,
            None,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_mx(
        &self,
        gpu: &dyn GpuBackend,
        row: usize,
        rows: usize,
        state: &mut SeqState,
        position: usize,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        skip_compress: bool,
        pre_quantized: bool,
        async_streams: Option<DevicePtr>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.attn,
        );
        let began = profile::begin(gpu, stream)?;
        // Before the ring is written or read: the keys a verify's refused
        // rows displaced.
        state.restore_window(gpu, k.cache.window_restore, stream)?;
        // Low-rank query + window key from FP8 input; norm + rotate into window.
        let use_gemm = own.is_some()
            || rows > L3_WIDE_L1_MAX_M
            || (rows >= GEMM_ROWS && self.l1_for(rows).is_none());
        let gemm = self.gemm.as_ref().filter(|_| use_gemm);
        match gemm {
            Some(g) => {
                // Of the rows whose input is here: every row's, or the rows
                // this rank keeps, which the ranks then gather.
                let (at, kept) = own.map_or((0, rows), |own| (own.first, own.count));
                if kept > 0 {
                    let act = if pre_quantized {
                        sc.gemm.act()
                    } else {
                        let x = Input::rows(sc.quantized.offset(at * s.hidden * 2), s.hidden);
                        sc.gemm.quantize(gpu, x, kept, s.hidden, stream)?
                    };
                    g.wq_a
                        .gemm(act, sc.q_low.offset(at * s.q_rank * 2), kept, stream)?;
                    g.wkv
                        .gemm(act, sc.key.offset(at * HEAD_DIM * 2), kept, stream)?;
                }
                // The query and the key are gathered as the launch below
                // leaves them. A key source and an indexer read every row's
                // input.
                let reads_input =
                    self.weights.compressor.is_some() || self.weights.indexer.is_some();
                if let Some(own) = own.filter(|_| reads_input) {
                    let (held, recv, bytes) = (self.shared.held, sc.gather_recv, s.hidden * 2);
                    owned::gather_rows(gpu, comm, held, own, sc.normed, recv, bytes, stream)?;
                }
            }
            None => match self.l1_for(rows) {
                Some(l1) => self.project_qk_l1(gpu, l1, rows, comm, pre_quantized, stream)?,
                None => parts::project_two(
                    gpu,
                    k.parts.fp8_two,
                    sc.quantized,
                    (w.wq_a.rows_from(0), w.wq_a.n, sc.q_low),
                    (w.wkv.rows_from(0), w.wkv.n, sc.key),
                    s.hidden,
                    rows,
                    stream,
                )?,
            },
        }
        self.at(position + rows - 1)?;
        let turn = Turn {
            positions: self.at(position)?,
            freqs: self.freqs,
            rope: s.rope,
        };
        // One row writes its key into the ring; more unroll the window.
        let (window, slot) = match rows {
            1 => (
                state.window,
                state.window.offset(window_slot(position) * HEAD_DIM * 2),
            ),
            _ => (sc.chunk_keys, sc.chunk_keys.offset(WINDOW * HEAD_DIM * 2)),
        };
        // Normed query and rotated key for this rank's rows, then gather.
        let (at, kept) = own.map_or((0, rows), |own| (own.first, own.count));
        if kept > 0 {
            let turn = Turn {
                positions: self.at(position + at)?,
                ..turn
            };
            let mx_out = (own.is_none() && self.l1_for(rows).is_some())
                .then_some((sc.l3.act_q, sc.l3.act_sf));
            let skip_q_bf16 = mx_out.is_some()
                && gemm.is_none()
                && (self.weights.indexer.is_none()
                    || (rows < GEMM_ROWS
                        && self.l1_for(rows).is_some_and(|l1| l1.index_wq_b.is_some())));
            ops::front_mx(
                gpu,
                k.cache.front,
                sc.q_low.offset(at * s.q_rank * 2),
                w.q_norm,
                if skip_q_bf16 {
                    DevicePtr::NULL
                } else {
                    sc.q_low_normed.offset(at * s.q_rank * 2)
                },
                sc.key.offset(at * HEAD_DIM * 2),
                w.kv_norm,
                slot.offset(at * HEAD_DIM * 2),
                turn,
                s.q_rank,
                kept,
                s.norm_eps,
                mx_out,
                stream,
            )?;
        }
        self.gather_q_and_key(gpu, comm, own, gemm.is_some(), at, kept, slot, stream)?;
        if rows > 1 {
            self.unroll_window(gpu, state, position, rows, stream)?;
        }
        state.kept = (rows > 1 && rows <= KEPT_ROWS).then_some((position, rows));
        profile::end(gpu, stream, "query and window key", began)?;
        let began = profile::begin(gpu, stream)?;
        // Compressed keys: a source writes its own and chooses which a query
        // reads; the layers after it read the same keys at the same choice.
        let mut compressed = state.window;
        let mut chosen = match rows {
            1 => Chosen::Host(Vec::new()),
            _ => Chosen::Table(DevicePtr::NULL),
        };
        if self.ratio > 0 {
            if !skip_compress && self.weights.compressor.is_some() {
                self.compress(gpu, state, position, rows, stream)?;
            }
            (compressed, chosen) =
                self.compressed_rows(gpu, row, rows, state, position, comm, own, stream)?;
        }
        // The keys each query reads: its window, then its chosen.
        let keys = match chosen {
            // Sequential host list (0..m, including empty window-only layers):
            // build the ring + sequential compressed index on GPU with zero H2D copy.
            Chosen::Host(positions)
                if positions.iter().enumerate().all(|(i, &p)| p == i as i32) =>
            {
                let keys = WINDOW + positions.len();
                index::attn_index(
                    gpu,
                    k.index.attn_index,
                    DevicePtr::NULL,
                    sc.idx,
                    keys,
                    0,
                    position,
                    1,
                    true,
                    state.swa_floor,
                    stream,
                )?;
                keys
            }
            // Non-sequential host list (tests): upload directly.
            Chosen::Host(positions) => {
                let mut idx = window_row(position);
                idx.extend(positions);
                let bytes: Vec<u8> = idx.iter().flat_map(|i| i.to_le_bytes()).collect();
                gpu.copy_h2d_async(&bytes, sc.idx, stream)?;
                idx.len()
            }
            // A batch reads the window unrolled, and the shorter rows end in
            // none; a row alone whose choice stayed on the device, the ring.
            Chosen::Table(table) => {
                let most = match self.ratio {
                    0 => 0,
                    ratio => visible_groups(position + rows - 1, ratio).min(s.index_topk),
                };
                let (keys, topk) = (WINDOW + most, s.index_topk);
                index::attn_index(
                    gpu,
                    k.index.attn_index,
                    table,
                    sc.idx,
                    keys,
                    topk,
                    position,
                    rows,
                    rows == 1,
                    state.swa_floor,
                    stream,
                )?;
                keys
            }
        };
        profile::end(gpu, stream, "compress and choose", began)?;
        self.attend_keys(
            gpu,
            rows,
            window,
            compressed,
            keys,
            turn,
            comm,
            own,
            async_streams,
            stream,
        )
    }

    /// The rest of the attention, from the keys: each of the `rows` queries
    /// in `scratch.q_low_normed` reads the `keys` keys its row of
    /// `scratch.idx` names, the window's of `window` and then those of
    /// `others`, and the heads' output goes through the output projections
    /// into the parts of [`Block::attention_parts`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_keys(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        window: DevicePtr,
        others: DevicePtr,
        keys: usize,
        turn: Turn,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        async_streams: Option<DevicePtr>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.attn,
        );
        let held = self.shared.held;
        let use_gemm = own.is_some()
            || rows > L3_WIDE_L1_MAX_M
            || (rows >= GEMM_ROWS && self.l1_for(rows).is_none());
        let gemm = self.gemm.as_ref().filter(|_| use_gemm);
        ensure!(
            keys <= MAX_KEYS,
            "layer {}: {keys} keys for one query",
            self.index
        );
        let (heads, groups) = (s.heads / PARTS, s.o_groups / PARTS);
        let group_in = s.heads / s.o_groups * HEAD_DIM;
        ensure!(
            w.wo_a.k == group_in
                && w.wo_a.n == s.o_groups * s.o_rank
                && w.wq_b.n == s.heads * HEAD_DIM,
            "wo_a [{}, {}], wq_b [{}, {}]",
            w.wo_a.n,
            w.wo_a.k,
            w.wq_b.n,
            w.wq_b.k
        );
        let mut g0_sent = false;
        for part in held.range() {
            let began = profile::begin(gpu, stream)?;
            // This part's heads: projected from the query's FP8 form, and
            // attended, turned to the position and back inside the kernel.
            let of_held = (part - held.first) * sc.rows * heads * HEAD_DIM * 2;
            let (q, attended) = (sc.q.offset(of_held), sc.attended.offset(of_held));
            match gemm {
                Some(g) => {
                    let wq_b = g.wq_b[part].as_ref().context("a held part of wq_b")?;
                    match self.q_low_coded(own, true) {
                        Some((_, codes, scales)) => {
                            let act = sc.gemm.coded(gpu, codes, scales, rows, s.q_rank, stream)?;
                            wq_b.gemm(act, q, rows, stream)?;
                        }
                        None => sc.gemm.project(
                            gpu,
                            Input::rows(sc.q_low_normed, s.q_rank),
                            wq_b,
                            q,
                            rows,
                            stream,
                        )?,
                    }
                }
                None => match self.l1_for(rows) {
                    Some(l1) => self.project_wq_b_l1(gpu, l1, part, q, rows, false, stream)?,
                    None => {
                        let wq = w.wq_b.rows_from(part * heads * HEAD_DIM);
                        parts::project_rows(
                            gpu,
                            k.parts.fp8,
                            sc.q_low_normed,
                            wq.data,
                            wq.scales,
                            q,
                            2,
                            heads * HEAD_DIM,
                            rows,
                            heads * HEAD_DIM,
                            w.wq_b.k,
                            stream,
                        )?
                    }
                },
            }
            // A batch's heads leave the attention in the codes wo_a reads,
            // a group of heads an operand, where the values were.
            let of_scales = (part - held.first) * groups * Scratch::attn_scale_bytes(s, sc.rows);
            let coded = gemm
                .filter(|_| ops::in_one_launch(rows, self.tensor_cores))
                .map(|_| Coded {
                    codes: attended,
                    code_stride: rows * group_in,
                    scales: sc.attn_scales.offset(of_scales),
                    scale_stride: Scratch::attn_scale_bytes(s, sc.rows),
                    group_heads: s.heads / s.o_groups,
                });
            let fuse_wo_a_mx = gemm.is_none()
                && rows <= L3_DECODE_MAX_M
                && self.tensor_cores
                && self.l1_for(rows).is_some()
                && coded.is_none();
            ops::sparse_attn_mx(
                gpu,
                &k.cache,
                q,
                window,
                others,
                sc.idx,
                w.sink.offset(part * heads * 4),
                attended,
                fuse_wo_a_mx.then_some((sc.l3.act_q, sc.l3.act_sf)),
                sc.attn_records,
                rows,
                heads,
                keys,
                WINDOW,
                Some(turn),
                self.tensor_cores,
                coded,
                stream,
            )?;
            profile::end(gpu, stream, "sparse attention", began)?;
            let began = profile::begin(gpu, stream)?;
            // Project out, rounding the input to FP8: this part's groups of
            // heads through their blocks of wo_a. A part of the low-rank
            // output follows the last, with the batch's rows and no more.
            let (low, width) = (part * groups * s.o_rank, groups * s.o_rank);
            let o_low = sc.o_low.offset(part * rows * width * 2);
            match gemm {
                // A group a GEMM, and a group's rows together: left as the
                // codes wo_b reads, which are half the bytes to gather.
                Some(g) => {
                    let sent = Sent::new(rows, groups, s.o_rank);
                    let (to, values) = (sc.o_low.offset(part * sent.bytes), sc.gather_recv);
                    let overlap_g0 = groups == 2
                        && comm.is_some()
                        && own.is_some_and(|o| {
                            g.wo_b.iter().all(Option::is_some)
                                && held.count == 1
                                && o.each * PARTS == rows
                        });
                    for group in 0..groups {
                        let block = g.wo_a[part * groups + group]
                            .as_ref()
                            .context("a held group of wo_a")?;
                        match coded {
                            Some(coded) => {
                                block.gemm(coded.operand(group), values, rows, stream)?
                            }
                            None => {
                                let x = attended.offset(group * group_in * 2);
                                let x = Input::rows(x, groups * group_in);
                                sc.gemm.project(gpu, x, block, values, rows, stream)?
                            }
                        }
                        let at = group * rows * s.o_rank;
                        let scales = to.offset(sent.scales + at / 32);
                        sc.gemm.codes(
                            gpu,
                            values,
                            to.offset(at),
                            scales,
                            rows,
                            s.o_rank,
                            stream,
                        )?;
                        if group == 0 && overlap_g0 {
                            let o = own.expect("overlap_g0 requires own");
                            sc.beside.send(gpu, 0, stream, |bs| {
                                g0_sent = self.codes_home_group(comm, o, sent, rows, 0, bs)?;
                                Ok(())
                            })?;
                        }
                    }
                }
                None => match self.l1_for(rows) {
                    Some(l1) => self.project_wo_a_l1_mx(
                        gpu,
                        l1,
                        part,
                        attended,
                        o_low,
                        rows,
                        fuse_wo_a_mx,
                        stream,
                    )?,
                    None => {
                        let (quant, values) = (k.cache.fp8_quant_dequant, rows * groups * group_in);
                        ops::fp8_quant_dequant(gpu, quant, attended, attended, values, stream)?;
                        parts::project_groups(
                            gpu,
                            k.parts.fp8_groups,
                            attended,
                            w.wo_a.rows_from(low),
                            o_low,
                            rows,
                            groups,
                            s.o_rank,
                            group_in,
                            stream,
                        )?
                    }
                },
            }
            profile::end(gpu, stream, "output projections", began)?;
        }
        // A few rows: each part straight on through its columns of wo_b.
        match gemm {
            Some(g) => self.output_wide_gemm(gpu, g, rows, comm, own, g0_sent, stream),
            None => self.output_few_async(gpu, rows, comm, async_streams, stream),
        }
    }
}
