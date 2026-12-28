// SPDX-License-Identifier: AGPL-3.0-only

//! Which compressed positions the queries of a batch attend to: the
//! indexer's scores and the choice among them. A row alone is chosen for on
//! the host (`index_recipe.rs`); a batch on the device (`dsv41_choose.cu`).

use anyhow::{Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::{Block, Candidates};
use super::cache_recipe::{bf16_to_f32, visible_groups};
use super::gemm::{GEMM_ROWS, Input};
use super::index::{self, Flags, INDEX_DIM, Queries, head_weight_scale};
use super::index_recipe::{candidate_blocks, keep_candidates, top_positions};
use super::moe;
use super::ops::{self, Fp4Scale};
use super::owned::{self, Owned};
use super::parts;
use super::state::SeqState;
use super::weights::IndexerWeights;

/// The compressed positions the queries of a batch read.
pub(super) enum Chosen {
    /// One query's, on the host, ascending.
    Host(Vec<i32>),
    /// On the device: `[rows, index_topk]` i32, a row ascending and then
    /// -1. Null on a layer that attends over its window only.
    Table(DevicePtr),
}

impl Block {
    /// Compute indexer queries + head weights for `count` rows from `first`
    /// with device rotary positions `pos_dev` (`[count]` u32) into `sc.index_q` / `index_weights`.
    #[allow(clippy::too_many_arguments)]
    fn index_queries_with_pos(
        &self,
        gpu: &dyn GpuBackend,
        w: &IndexerWeights,
        first: usize,
        count: usize,
        pos_dev: DevicePtr,
        comm: Option<&dyn CommBackend>,
        pre_quantized: bool,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
        );
        ensure!(
            count <= sc.score_rows,
            "layer {}: {count} index queries > {}",
            self.index,
            sc.score_rows
        );
        ensure!(
            w.wq_b.n == s.index_heads * INDEX_DIM && w.wq_b.k == s.q_rank,
            "indexer wq_b [{}, {}]",
            w.wq_b.n,
            w.wq_b.k
        );
        let q_low = sc.q_low_normed.offset(first * s.q_rank * 2);
        let done = match self.l1_for(count) {
            Some(l1) => {
                self.project_index_wq_b_l1(gpu, l1, first, count, comm, pre_quantized, stream)?
            }
            None => false,
        };
        if !done {
            let gemm = self.gemm.as_ref().filter(|_| count >= GEMM_ROWS);
            match gemm.and_then(|g| g.index_wq_b.as_ref()) {
                Some(wq) => sc.gemm.project(
                    gpu,
                    Input::rows(q_low, s.q_rank),
                    wq,
                    sc.index_q,
                    count,
                    stream,
                )?,
                None => parts::project_rows(
                    gpu,
                    k.parts.fp8_q,
                    q_low,
                    w.wq_b.w.data,
                    w.wq_b.w.scales,
                    sc.index_q,
                    2,
                    w.wq_b.n,
                    count,
                    w.wq_b.n,
                    w.wq_b.k,
                    stream,
                )?,
            }
        }
        ops::rotate(
            gpu,
            k.cache.rotate,
            sc.index_q,
            pos_dev,
            self.freqs,
            count,
            s.index_heads,
            INDEX_DIM,
            s.rope,
            false,
            stream,
        )?;
        ops::fp4_quant_dequant(
            gpu,
            k.cache.fp4_quant_dequant,
            sc.index_q,
            count * s.index_heads * INDEX_DIM,
            Fp4Scale::PowerOfTwoPer32,
            stream,
        )?;
        self.project_f32(
            gpu,
            sc.normed.offset(first * s.hidden * 2),
            w.head_weights,
            sc.index_weights_f32,
            count,
            s.index_heads,
            s.hidden,
            stream,
        )?;
        moe::round_bf16(
            gpu,
            k.moe.round_bf16,
            sc.index_weights_f32,
            sc.index_weights,
            count * s.index_heads,
            stream,
        )
    }

    /// Precompute indexer queries + head weights ONCE across all `r_total` ragged
    /// multi-seq rows using `pos_dev` staged by `front_multi_rows`, eliminating
    /// `(n - 1)` redundant `index_wq_b` sweeps and RDMA gathers per indexer layer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn precompute_index_queries_multi(
        &self,
        gpu: &dyn GpuBackend,
        r_total: usize,
        pos_dev: DevicePtr,
        ks: &[usize],
        start_positions: &[usize],
        comm: Option<&dyn CommBackend>,
        pre_quantized: bool,
        stream: u64,
    ) -> Result<bool> {
        let Some(w) = self.weights.indexer.as_ref() else {
            return Ok(false);
        };
        let (s, sc) = (&self.shared.shape, &self.shared.scratch);
        if self.gemm.is_none() || r_total > sc.score_rows || ks.len() < 2 {
            return Ok(false);
        }
        if !(0..ks.len())
            .any(|i| visible_groups(start_positions[i] + ks[i] - 1, self.ratio) > s.index_topk)
        {
            return Ok(false);
        }
        self.index_queries_with_pos(gpu, w, 0, r_total, pos_dev, comm, pre_quantized, stream)?;
        Ok(true)
    }

    /// Indexer queries for `count` contiguous rows from `first` at `position`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn index_queries(
        &self,
        gpu: &dyn GpuBackend,
        w: &IndexerWeights,
        first: usize,
        count: usize,
        position: usize,
        comm: Option<&dyn CommBackend>,
        pre_quantized: bool,
        stream: u64,
    ) -> Result<Queries> {
        let sc = &self.shared.scratch;
        let stride = visible_groups(position + count - 1, self.ratio);
        ensure!(
            stride <= sc.max_groups && count <= sc.score_rows,
            "layer {}: {count} queries over {stride} compressed positions, room for {} over {}",
            self.index,
            sc.score_rows,
            sc.max_groups
        );
        self.index_queries_with_pos(
            gpu,
            w,
            first,
            count,
            sc.positions.offset(position * 4),
            comm,
            pre_quantized,
            stream,
        )?;
        Ok(Queries {
            count,
            position,
            ratio: self.ratio,
            stride,
        })
    }

    /// What the index keys score for each of `count` tokens of the batch,
    /// from its row `first` at `position`, read back: a row of `stride`
    /// scores a token, of which the token's visible groups are meaningful.
    #[allow(clippy::too_many_arguments)]
    fn index_scores(
        &self,
        gpu: &dyn GpuBackend,
        w: &IndexerWeights,
        keys_data: DevicePtr,
        keys_scales: DevicePtr,
        first: usize,
        count: usize,
        position: usize,
        stream: u64,
    ) -> Result<(Vec<f32>, usize)> {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
        );
        let queries = self.index_queries(gpu, w, first, count, position, None, false, stream)?;
        let stride = queries.stride;
        index::score_rows(
            gpu,
            k.index.score,
            sc.index_q,
            keys_data,
            keys_scales,
            sc.index_weights,
            sc.scores_f32,
            s.index_heads,
            queries,
            head_weight_scale(s.index_heads),
            stream,
        )?;
        moe::round_bf16(
            gpu,
            k.moe.round_bf16,
            sc.scores_f32,
            sc.scores,
            count * stride,
            stream,
        )?;
        gpu.synchronize(stream)?;
        let mut bytes = vec![0u8; count * stride * 2];
        gpu.copy_d2h(sc.scores, &mut bytes)?;
        let scores = bytes
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        Ok((scores, stride))
    }

    /// The compressed positions, of `visible`, that an index source's query
    /// attends to from its `scores`, in ascending order. The candidate source
    /// also leaves the positions the index sources after it may choose from.
    fn choose(&self, scores: &mut [f32], candidates: &mut Vec<bool>) -> Result<Vec<i32>> {
        let s = &self.shared.shape;
        match self.candidates {
            Candidates::None => {}
            Candidates::Source => {
                *candidates = candidate_blocks(scores, s.candidate_blocks, s.candidate_block_size);
            }
            Candidates::Reader => {
                ensure!(
                    candidates.len() == scores.len(),
                    "layer {}: {} candidate flags for {} compressed positions",
                    self.index,
                    candidates.len(),
                    scores.len()
                );
                keep_candidates(scores, candidates);
            }
        }
        Ok(top_positions(scores, s.index_topk))
    }

    /// The compressed keys the queries of `rows` rows from row `row` at
    /// `position` read, and the positions among them each attends to. A
    /// source layer publishes its own for the layers after it; the others
    /// read what the latest source published.
    ///
    /// With `own`, an index source scores the rows this rank keeps, a
    /// quarter of the scoring, and the ranks gather each other's choices
    /// (`comm`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compressed_rows(
        &self,
        gpu: &dyn GpuBackend,
        row: usize,
        rows: usize,
        state: &SeqState,
        position: usize,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        stream: u64,
    ) -> Result<(DevicePtr, Chosen)> {
        let q_pre_quantized = own.is_none() && self.l1_for(rows).is_some();
        self.compressed_rows_impl(
            gpu,
            row,
            0,
            rows,
            true,
            q_pre_quantized,
            false,
            state,
            position,
            comm,
            own,
            stream,
        )
    }

    /// Like [`Self::compressed_rows`], reading queries/normed activations from
    /// scratch rows starting at `src_row` (non-zero in multi-sequence decode).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compressed_rows_at(
        &self,
        gpu: &dyn GpuBackend,
        row: usize,
        src_row: usize,
        rows: usize,
        q_pre_quantized: bool,
        precomputed_queries: bool,
        state: &SeqState,
        position: usize,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        stream: u64,
    ) -> Result<(DevicePtr, Chosen)> {
        self.compressed_rows_impl(
            gpu,
            row,
            src_row,
            rows,
            false,
            q_pre_quantized,
            precomputed_queries,
            state,
            position,
            comm,
            own,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn compressed_rows_impl(
        &self,
        gpu: &dyn GpuBackend,
        row: usize,
        src_row: usize,
        rows: usize,
        single_seq: bool,
        q_pre_quantized: bool,
        precomputed_queries: bool,
        state: &SeqState,
        position: usize,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        stream: u64,
    ) -> Result<(DevicePtr, Chosen)> {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
        );
        let topk = s.index_topk;
        let visible = |r: usize| visible_groups(position + r, self.ratio);
        let mut handoff = self.shared.handoff.lock().expect("handoff");
        if handoff.rows.len() < row + rows {
            handoff.rows.resize_with(row + rows, Default::default);
        }
        // Device choices stay on device; single-row non-GEMM unit tests stay on host.
        let on_device = rows > 1 || self.gemm.is_some();
        let room = row + own.map_or(rows, |own| rows.max(own.each * self.shared.held.total));
        let table = match on_device {
            false => DevicePtr::NULL,
            true => handoff
                .table(gpu, room, topk, stream)?
                .offset(row * topk * 4),
        };
        // Candidate blocks for subsequent index layers (rebased at `flag_base`
        // so CED tail passes at high `row` use `rows` rows, not `row + rows`).
        let flags = match (self.candidates, s.candidate_block_size) {
            (Candidates::None, _) | (_, 0) => None,
            _ if !on_device => None,
            (cand, block) => {
                if cand == Candidates::Source {
                    handoff.flag_base = handoff.flag_base.min(row);
                }
                let base = if handoff.flag_base == usize::MAX {
                    0
                } else {
                    handoff.flag_base
                };
                let flag_row = row.saturating_sub(base);
                let flag_room =
                    flag_row + own.map_or(rows, |o| rows.max(o.each * self.shared.held.total));
                let cols = sc.max_groups.div_ceil(block);
                let flags = handoff
                    .flags(gpu, flag_room, cols, stream)?
                    .offset(flag_row * cols);
                Some(Flags { flags, cols, block })
            }
        };
        if let Some(held) = &state.compressed {
            let start = if single_seq { 0 } else { row };
            for mine in &mut handoff.rows[start..row + rows] {
                mine.compressed = held.keys_fp4;
                mine.index_keys_data = held.index_keys_data;
                mine.index_keys_scales = held.index_keys_scales;
            }
        }
        let batch = &mut handoff.rows[row..row + rows];
        let (keys, index_keys_data, index_keys_scales) = (
            batch[rows - 1].compressed,
            batch[rows - 1].index_keys_data,
            batch[rows - 1].index_keys_scales,
        );
        ensure!(
            !keys.is_null(),
            "layer {}: no source layer has run for row {row}",
            self.index
        );
        let Some(w) = &self.weights.indexer else {
            // The latest index source chose for these rows.
            return Ok(match on_device {
                false => {
                    ensure!(
                        batch[0].chosen.len() == visible(0).min(topk),
                        "layer {}: row {row} was handed {} compressed positions, and its query sees {}",
                        self.index,
                        batch[0].chosen.len(),
                        visible(0)
                    );
                    (keys, Chosen::Host(batch[0].chosen.clone()))
                }
                true => (keys, Chosen::Table(table)),
            });
        };
        ensure!(
            !index_keys_data.is_null() && !index_keys_scales.is_null(),
            "layer {}: no index keys for row {row}",
            self.index
        );
        // Below `index_topk` positions there is nothing to choose: every
        // position is read, and all are candidates (`Shape::from_config`
        // checks that they would be). The rows that see more come last.
        let scored = (0..rows).find(|&r| visible(r) > topk).unwrap_or(rows);
        if !on_device {
            let mine = &mut batch[0];
            mine.chosen = match scored {
                0 => {
                    let (mut scores, _) = self.index_scores(
                        gpu,
                        w,
                        index_keys_data,
                        index_keys_scales,
                        src_row,
                        1,
                        position,
                        stream,
                    )?;
                    self.choose(&mut scores, &mut mine.candidates)?
                }
                _ => {
                    if self.candidates == Candidates::Source {
                        mine.candidates = vec![true; visible(0)];
                    }
                    (0..visible(0) as i32).collect()
                }
            };
            return Ok((keys, Chosen::Host(mine.chosen.clone())));
        }
        // The candidate source flags blocks from its scores, and the index
        // layers after it choose among the flagged.
        let (source, among) = match self.candidates {
            Candidates::Source => (flags, None),
            Candidates::Reader => (None, flags),
            Candidates::None => (None, None),
        };
        if scored > 0 {
            let all = Queries {
                count: scored,
                position,
                ratio: self.ratio,
                stride: 0,
            };
            let none = DevicePtr::NULL;
            if let Some(flags) = source {
                let (kernel, keep) = (k.index.candidates, s.candidate_blocks);
                index::candidate_rows(gpu, kernel, none, flags, keep, all, stream)?;
            }
            index::choose_rows(gpu, k.index.choose, none, table, topk, all, None, stream)?;
        }
        // The rows to score: every one, or with the rows shared out this
        // rank's. A part's flags are gathered in whole words.
        let own = own.filter(|own| {
            on_device && source.is_none_or(|flags| (own.each * flags.cols).is_multiple_of(2))
        });
        let mine = match own {
            Some(own) => own.first.max(scored)..(own.first + own.count).max(scored),
            None => scored..rows,
        };
        let idx_comm = comm.filter(|_| own.is_none());
        let prefill_done = self.try_prefill_index(
            gpu,
            w,
            index_keys_data,
            index_keys_scales,
            table,
            src_row,
            position,
            mine.clone(),
            source,
            among,
            single_seq,
            precomputed_queries,
            super::l3::L3_WIDE_L1_MAX_M + 1,
            stream,
        )?;
        for first in if prefill_done { 0..0 } else { mine.clone() }.step_by(sc.score_rows) {
            let count = (mine.end - first).min(sc.score_rows);
            let (queries, q_ptr, w_ptr) = if precomputed_queries {
                let stride = visible_groups(position + first + count - 1, self.ratio);
                ensure!(
                    stride <= sc.max_groups,
                    "layer {}: stride {stride} > {}",
                    self.index,
                    sc.max_groups
                );
                (
                    Queries {
                        count,
                        position: position + first,
                        ratio: self.ratio,
                        stride,
                    },
                    sc.index_q
                        .offset((src_row + first) * s.index_heads * INDEX_DIM * 2),
                    sc.index_weights
                        .offset((src_row + first) * s.index_heads * 2),
                )
            } else {
                let queries = self.index_queries(
                    gpu,
                    w,
                    src_row + first,
                    count,
                    position + first,
                    idx_comm,
                    q_pre_quantized,
                    stream,
                )?;
                (queries, sc.index_q, sc.index_weights)
            };
            index::score_rows_tc(
                gpu,
                k.index.score_tc,
                q_ptr,
                index_keys_data,
                index_keys_scales,
                w_ptr,
                sc.scores_f32,
                s.index_heads,
                queries,
                head_weight_scale(s.index_heads),
                stream,
            )?;
            if let Some(flags) = source {
                index::candidate_rows(
                    gpu,
                    k.index.candidates,
                    sc.scores_f32,
                    flags.from(first),
                    s.candidate_blocks,
                    queries,
                    stream,
                )?;
            }
            index::choose_rows(
                gpu,
                k.index.choose,
                sc.scores_f32,
                table.offset(first * topk * 4),
                topk,
                queries,
                among.map(|flags| flags.from(first)),
                stream,
            )?;
        }
        if let Some(own) = own {
            let (held, recv) = (self.shared.held, sc.gather_recv);
            owned::gather_rows(gpu, comm, held, own, table, recv, topk * 4, stream)?;
            if let Some(flags) = source {
                owned::gather_rows(gpu, comm, held, own, flags.flags, recv, flags.cols, stream)?;
            }
        }
        Ok((keys, Chosen::Table(table)))
    }
}

#[cfg(test)]
#[path = "block_index_test_gpu.rs"]
mod test_gpu;
