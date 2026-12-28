// SPDX-License-Identifier: AGPL-3.0-only

//! The Engram lookups in front of a DeepSeek-V4.1 layer: the tokens of a
//! batch into the sequence's history, their table rows fetched ahead, and
//! the lookups added into their streams.

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::DevicePtr;

use super::super::block::SeqState;
use super::super::engram::{
    ENGRAM_DIM, ENGRAM_PREFILL_ROWS, ENGRAM_ROWS, ENGRAM_SCALE_GROUP, EngramBufs,
};
use super::super::engram_table::{ENGRAM_DEAD, EngramTable};
use super::super::ops::HEAD_DIM;
use super::super::owned::Owned;
use super::super::profile;
use super::{Ahead, Layer, Lookup};
use crate::layer::ForwardContext;

impl Layer {
    /// The tokens of `rows` rows from `row`, as the engine staged them.
    fn tokens(
        &self,
        row: usize,
        rows: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<Vec<u32>> {
        // What the host was handed is read from the host: reading the ids
        // back from the device waits for the pass's stream, and a decode
        // step's host was held there until the layers before had run, with
        // the GPU idle while it then looked the rows up.
        if let Some(ids) = ctx.host_token_ids.and_then(|ids| ids.get(row..row + rows)) {
            return Ok(ids.to_vec());
        }
        let ids = ctx
            .token_ids
            .with_context(|| format!("deepseek_v41: no token ids for {rows} rows from {row}"))?;
        ctx.gpu.synchronize(stream)?;
        let mut words = vec![0u8; rows * 4];
        ctx.gpu.copy_d2h(ids.offset(row * 4), &mut words)?;
        Ok(words
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect())
    }

    /// Add the tokens of `rows` rows from `row`, at `position` on, to the
    /// sequence's history, as the ids the Engram hashes.
    #[allow(clippy::too_many_arguments)]
    fn remember(
        &self,
        token_map: &[u32],
        row: usize,
        rows: usize,
        state: &mut SeqState,
        position: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let tokens = self.tokens(row, rows, ctx, stream)?;
        // A sequence that was rolled back hashes its new tokens over the
        // ones kept.
        state.history.truncate(position);
        ensure!(
            state.history.len() == position,
            "deepseek_v41: Engram at position {position} of a sequence it has seen {} tokens of",
            state.history.len()
        );
        let image_token_id = self.block.shared.shape.image_token_id;
        for token in tokens {
            if image_token_id != 0 && token == image_token_id {
                state.history.push(ENGRAM_DEAD);
                continue;
            }
            let compressed = *token_map
                .get(token as usize)
                .with_context(|| format!("token {token} is outside the Engram token map"))?;
            state.history.push(compressed);
        }
        Ok(())
    }

    /// The rows `table` holds for the token at `position` of `state`'s
    /// history.
    fn ids(table: &EngramTable, state: &SeqState, position: usize) -> Vec<u64> {
        let from = (position + 1).saturating_sub(table.hash.reach());
        table.hash.rows(&state.history[from..=position])
    }

    /// Start fetching what the Engram layers will read for these tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn look_ahead(
        &self,
        ahead: &Ahead,
        row: usize,
        rows: usize,
        state: &mut SeqState,
        position: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.remember(&ahead.token_map, row, rows, state, position, ctx, stream)?;
        for table in &ahead.tables {
            // Chunk large prefills into `ENGRAM_ROWS` jobs so the prefetcher
            // releases `rows.lock()` after each chunk instead of blocking chunk 0
            // behind a 32K-token NVMe fault batch.
            for first in (0..rows).step_by(ENGRAM_ROWS) {
                let end = (first + ENGRAM_ROWS).min(rows);
                let ids = (position + first..position + end)
                    .flat_map(|at| Self::ids(table, state, at)[ahead.columns.clone()].to_vec())
                    .collect();
                ahead.prefetcher.ask(table, ids);
            }
        }
        Ok(())
    }

    /// Add the Engram lookups of the `rows` tokens from `position` into
    /// their streams, [`ENGRAM_ROWS`] at a time.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn look_up(
        &self,
        lookup: &Lookup,
        row: usize,
        rows: usize,
        streams: DevicePtr,
        state: &mut SeqState,
        position: usize,
        own: Option<Owned>,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        // The first layer keeps its own history when it is also an Engram.
        if self.ahead.is_none() {
            self.remember(&lookup.token_map, row, rows, state, position, ctx, stream)?;
        }
        let shape = &self.block.shared.shape;
        let (held, per) = (lookup.engram.columns(), lookup.engram.per_part());
        let comm = ctx.comm.filter(|_| ctx.config.ep_world_size > 1);
        let engram_held = lookup.engram.held();
        let total_parts = engram_held.total;
        if let Some(o) = own.filter(|o| {
            comm.is_some()
                && engram_held.count == 1
                && rows.is_multiple_of(total_parts)
                && o.each * total_parts == rows
        }) {
            let sc = &self.block.shared.scratch;
            let w = &lookup.engram.weights;
            let held_heads = self
                .block
                .shared
                .held
                .held_heads_range(shape.heads, shape.o_groups)
                .len();
            let q_cap = sc.q_bytes;
            let att_cap = sc.rows * held_heads * HEAD_DIM * 2;
            let a256 = |n: usize| (n + 255) & !255;
            let rec_b = ENGRAM_DIM + ENGRAM_DIM / ENGRAM_SCALE_GROUP;
            let kv_need = ENGRAM_PREFILL_ROWS * w.rows * 2;
            let (chunk_rows, ext) = if w.gemm_whole.is_some() {
                let max_take = (ENGRAM_PREFILL_ROWS / total_parts) & !7;
                let raw_all = (max_take * total_parts) * w.columns * rec_b;
                let act_q_b = max_take * w.k;
                let act_sf_b = max_take * (w.k / 32);
                let kv_need_owned = max_take * w.rows * 2;
                let q_need = a256(raw_all) + a256(act_q_b) + a256(act_sf_b) + raw_all;
                let use_big = rows > ENGRAM_ROWS
                    && w.gemm_whole.is_some()
                    && q_need <= q_cap
                    && kv_need_owned <= att_cap;
                if use_big {
                    let b_values = sc.q;
                    let b_act_q = b_values.offset(a256(raw_all));
                    let b_act_sf = b_act_q.offset(a256(act_q_b));
                    let b_recv = b_act_sf.offset(a256(act_sf_b));
                    (
                        ENGRAM_PREFILL_ROWS,
                        Some(EngramBufs {
                            values: b_values,
                            kv: sc.attended,
                            gather_recv: b_recv,
                            act_q: b_act_q,
                            act_sf: b_act_sf,
                        }),
                    )
                } else {
                    (ENGRAM_ROWS, None)
                }
            } else {
                let raw_all = ENGRAM_PREFILL_ROWS * w.columns * rec_b;
                let act_q_b = ENGRAM_PREFILL_ROWS * w.k;
                let act_sf_b = ENGRAM_PREFILL_ROWS * (w.k / 32);
                let q_need = a256(raw_all) + a256(act_q_b) + a256(act_sf_b) + raw_all;
                let use_big = rows > ENGRAM_ROWS
                    && w.gemm[engram_held.first].is_some()
                    && q_need <= q_cap
                    && kv_need <= att_cap
                    && comm.is_some_and(|c| c.supports_gather_async(raw_all / total_parts));
                if use_big {
                    let b_values = sc.q;
                    let b_act_q = b_values.offset(a256(raw_all));
                    let b_act_sf = b_act_q.offset(a256(act_q_b));
                    let b_recv = b_act_sf.offset(a256(act_sf_b));
                    (
                        ENGRAM_PREFILL_ROWS,
                        Some(EngramBufs {
                            values: b_values,
                            kv: sc.attended,
                            gather_recv: b_recv,
                            act_q: b_act_q,
                            act_sf: b_act_sf,
                        }),
                    )
                } else {
                    (ENGRAM_ROWS, None)
                }
            };
            let raw_per_rank = chunk_rows / total_parts;
            let per_rank = if raw_per_rank >= 8 {
                raw_per_rank & !7
            } else {
                raw_per_rank
            };
            for c in (0..o.each).step_by(per_rank) {
                let take = (o.each - c).min(per_rank);
                let batch_tokens = take * total_parts;
                let mut ids = Vec::with_capacity(batch_tokens);
                for p in 0..total_parts {
                    let base = p * o.each + c;
                    for r in 0..take {
                        ids.push(Self::ids(&lookup.table, state, position + base + r));
                    }
                }
                let found = profile::stage(ctx.gpu, stream, "engram rows", || {
                    lookup.table.find(ctx.gpu, &ids, held.clone(), per, stream)
                })?;
                let oc = Owned {
                    first: engram_held.first * take,
                    count: take,
                    each: take,
                };
                let chunk_token_ids = ctx.token_ids.map(|p| p.offset((row + o.first + c) * 4));
                let ev = lookup.table.read_done_event();
                profile::stage(ctx.gpu, stream, "engram", || {
                    lookup.engram.apply_owned_with_event(
                        ctx.gpu,
                        &self.block.shared.scratch.gemm,
                        found.rows,
                        found.scales,
                        found.row_slots,
                        found.scale_slots,
                        streams.offset((o.first + c) * shape.hc.copies * shape.hidden * 2),
                        chunk_token_ids,
                        batch_tokens,
                        Some(oc),
                        ext,
                        comm,
                        Some(ev),
                        stream,
                    )
                })?;
                lookup.table.defer_done();
            }
            return Ok(());
        }
        for first in (0..rows).step_by(ENGRAM_ROWS) {
            let tokens = (rows - first).min(ENGRAM_ROWS);
            let ids: Vec<Vec<u64>> = (first..first + tokens)
                .map(|r| Self::ids(&lookup.table, state, position + r))
                .collect();
            let found = profile::stage(ctx.gpu, stream, "engram rows", || {
                lookup.table.find(ctx.gpu, &ids, held.clone(), per, stream)
            })?;
            let chunk_token_ids = ctx.token_ids.map(|p| p.offset((row + first) * 4));
            let ev = lookup.table.read_done_event();
            profile::stage(ctx.gpu, stream, "engram", || {
                lookup.engram.apply_with_event(
                    ctx.gpu,
                    &self.block.shared.scratch.gemm,
                    found.rows,
                    found.scales,
                    found.row_slots,
                    found.scale_slots,
                    streams.offset(first * shape.hc.copies * shape.hidden * 2),
                    chunk_token_ids,
                    tokens,
                    comm,
                    Some(ev),
                    stream,
                )
            })?;
            lookup.table.defer_done();
        }
        Ok(())
    }

    /// Multi-sequence batched Engram look-ahead: remember 1 token per active
    /// sequence and prefetch all active sequences' table rows together.
    pub(super) fn look_ahead_multi(
        &self,
        ahead: &Ahead,
        states: &mut [&mut SeqState],
        positions: &[usize],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let tokens = self.tokens(0, states.len(), ctx, stream)?;
        for (i, state) in states.iter_mut().enumerate() {
            let pos = positions[i];
            state.history.truncate(pos);
            ensure!(
                state.history.len() == pos,
                "deepseek_v41: Engram multi at pos {pos} vs history {}",
                state.history.len()
            );
            let c = *ahead
                .token_map
                .get(tokens[i] as usize)
                .with_context(|| format!("token {} outside Engram token map", tokens[i]))?;
            state.history.push(c);
        }
        for table in &ahead.tables {
            let ids = states
                .iter()
                .enumerate()
                .flat_map(|(i, st)| {
                    Self::ids(table, st, positions[i])[ahead.columns.clone()].to_vec()
                })
                .collect();
            ahead.prefetcher.ask(table, ids);
        }
        Ok(())
    }

    /// Multi-sequence batched Engram lookup: resolves all active sequences'
    /// rows and runs ONE batched `engram.apply` (one weight read, one gather).
    pub(super) fn look_up_multi(
        &self,
        lookup: &Lookup,
        streams: DevicePtr,
        states: &mut [&mut SeqState],
        positions: &[usize],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        if self.ahead.is_none() {
            let tokens = self.tokens(0, states.len(), ctx, stream)?;
            for (i, state) in states.iter_mut().enumerate() {
                let pos = positions[i];
                state.history.truncate(pos);
                ensure!(
                    state.history.len() == pos,
                    "deepseek_v41: Engram multi at pos {pos} vs history {}",
                    state.history.len()
                );
                let c = *lookup
                    .token_map
                    .get(tokens[i] as usize)
                    .with_context(|| format!("token {} outside Engram token map", tokens[i]))?;
                state.history.push(c);
            }
        }
        let n = states.len();
        ensure!(n <= ENGRAM_ROWS, "Engram multi: {n} > {ENGRAM_ROWS}");
        let (held, per) = (lookup.engram.columns(), lookup.engram.per_part());
        let comm = ctx.comm.filter(|_| ctx.config.ep_world_size > 1);
        let ids: Vec<Vec<u64>> = states
            .iter()
            .enumerate()
            .map(|(i, st)| Self::ids(&lookup.table, st, positions[i]))
            .collect();
        let found = profile::stage(ctx.gpu, stream, "engram rows", || {
            lookup.table.find(ctx.gpu, &ids, held, per, stream)
        })?;
        let ev = lookup.table.read_done_event();
        profile::stage(ctx.gpu, stream, "engram", || {
            lookup.engram.apply_with_event(
                ctx.gpu,
                &self.block.shared.scratch.gemm,
                found.rows,
                found.scales,
                found.row_slots,
                found.scale_slots,
                streams,
                None,
                n,
                comm,
                Some(ev),
                stream,
            )
        })?;
        lookup.table.defer_done();
        Ok(())
    }

    /// Multi-sequence ragged-row Engram look-ahead (`r_total = sum(ks)`).
    pub(super) fn look_ahead_multi_rows(
        &self,
        ahead: &Ahead,
        states: &mut [&mut SeqState],
        ks: &[usize],
        start_positions: &[usize],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let r_total: usize = ks.iter().sum();
        let tokens = self.tokens(0, r_total, ctx, stream)?;
        let image_token_id = self.block.shared.shape.image_token_id;
        let mut row0 = 0usize;
        for (i, state) in states.iter_mut().enumerate() {
            let (pos, k) = (start_positions[i], ks[i]);
            state.history.truncate(pos);
            ensure!(
                state.history.len() == pos,
                "deepseek_v41: Engram multi_rows at pos {pos} vs history {}",
                state.history.len()
            );
            for &tok in &tokens[row0..row0 + k] {
                if image_token_id != 0 && tok == image_token_id {
                    state.history.push(ENGRAM_DEAD);
                } else {
                    let c = *ahead
                        .token_map
                        .get(tok as usize)
                        .with_context(|| format!("token {tok} outside Engram token map"))?;
                    state.history.push(c);
                }
            }
            row0 += k;
        }
        for table in &ahead.tables {
            let cols = ahead.columns.len();
            let mut all_ids = Vec::with_capacity(r_total * cols);
            for (i, st) in states.iter().enumerate() {
                for j in 0..ks[i] {
                    all_ids.extend_from_slice(
                        &Self::ids(table, st, start_positions[i] + j)[ahead.columns.clone()],
                    );
                }
            }
            for chunk in all_ids.chunks(ENGRAM_ROWS * cols) {
                ahead.prefetcher.ask(table, chunk.to_vec());
            }
        }
        Ok(())
    }

    /// Multi-sequence ragged-row Engram lookup (`r_total = sum(ks) <= ENGRAM_ROWS`).
    pub(super) fn look_up_multi_rows(
        &self,
        lookup: &Lookup,
        streams: DevicePtr,
        states: &mut [&mut SeqState],
        ks: &[usize],
        start_positions: &[usize],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let r_total: usize = ks.iter().sum();
        if self.ahead.is_none() {
            let tokens = self.tokens(0, r_total, ctx, stream)?;
            let image_token_id = self.block.shared.shape.image_token_id;
            let mut row0 = 0usize;
            for (i, state) in states.iter_mut().enumerate() {
                let (pos, k) = (start_positions[i], ks[i]);
                state.history.truncate(pos);
                ensure!(
                    state.history.len() == pos,
                    "deepseek_v41: Engram multi_rows at pos {pos} vs history {}",
                    state.history.len()
                );
                for &tok in &tokens[row0..row0 + k] {
                    if image_token_id != 0 && tok == image_token_id {
                        state.history.push(ENGRAM_DEAD);
                    } else {
                        let c = *lookup
                            .token_map
                            .get(tok as usize)
                            .with_context(|| format!("token {tok} outside Engram token map"))?;
                        state.history.push(c);
                    }
                }
                row0 += k;
            }
        }
        let (held, per) = (lookup.engram.columns(), lookup.engram.per_part());
        let comm = ctx.comm.filter(|_| ctx.config.ep_world_size > 1);
        let mut ids = Vec::with_capacity(r_total);
        for (i, st) in states.iter().enumerate() {
            for j in 0..ks[i] {
                ids.push(Self::ids(&lookup.table, st, start_positions[i] + j));
            }
        }
        let s = &self.block.shared.shape;
        let row_bytes = s.hc.copies * s.hidden * 2;
        for first in (0..r_total).step_by(ENGRAM_ROWS) {
            let count = (r_total - first).min(ENGRAM_ROWS);
            let found = profile::stage(ctx.gpu, stream, "engram rows", || {
                lookup.table.find(
                    ctx.gpu,
                    &ids[first..first + count],
                    held.clone(),
                    per,
                    stream,
                )
            })?;
            let ev = lookup.table.read_done_event();
            profile::stage(ctx.gpu, stream, "engram", || {
                lookup.engram.apply_with_event(
                    ctx.gpu,
                    &self.block.shared.scratch.gemm,
                    found.rows,
                    found.scales,
                    found.row_slots,
                    found.scale_slots,
                    streams.offset(first * row_bytes),
                    None,
                    count,
                    comm,
                    Some(ev),
                    stream,
                )
            })?;
            lookup.table.defer_done();
        }
        Ok(())
    }
}
