// SPDX-License-Identifier: AGPL-3.0-only

//! A DeepSeek-V4.1 block as the engine's `TransformerLayer`.

use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::PagedKvCache;

use super::block::{Block, SeqState};
use super::engram::Engram;
use super::engram_table::{EngramTable, Prefetcher};
use super::hc;
use super::index::INDEX_DIM;
use super::ops::HEAD_DIM;
use super::profile;
use super::state::KEPT_ROWS;
use super::tail;
use crate::layer::{ForwardContext, LayerState, TransformerLayer};

/// Positions a new sequence's compressed keys have room for; they grow.
const FIRST_POSITIONS: usize = 8192;

/// An Engram in front of a block.
pub(super) struct Lookup {
    pub(super) engram: Engram,
    pub(super) table: Arc<EngramTable>,
    pub(super) token_map: Arc<Vec<u32>>,
}

/// What the first layer does for the Engram layers: prefetch rows ahead.
pub(super) struct Ahead {
    pub(super) tables: Vec<Arc<EngramTable>>,
    pub(super) prefetcher: Prefetcher,
    pub(super) token_map: Arc<Vec<u32>>,
    pub(super) columns: std::ops::Range<usize>,
}

pub struct Layer {
    pub(super) block: Block,
    pub(super) lookup: Option<Lookup>,
    pub(super) ahead: Option<Ahead>,
    pub(super) compresses: usize,
    pub(super) first: bool,
    pub(super) last: bool,
    pub(super) tail: Option<usize>,
    pub(super) ced_kv: bool,
    pub(super) owns: bool,
    pub(super) replicates: bool,
    pub(super) target: Option<Target>,
    /// Recycled sequence states (up to 16) keeping GPU buffers & CUDA graphs warm.
    pub(super) state_pool: Mutex<Vec<SeqState>>,
}

impl Layer {
    fn row(&self, hidden: DevicePtr, ctx: &ForwardContext) -> Result<usize> {
        let width = (self.block.shared.shape.hidden * 2) as u64;
        let base = ctx.buffers.hidden_states().0;
        let offset = hidden
            .0
            .checked_sub(base)
            .context("a row before the arena's")?;
        let row = (offset / width) as usize;
        ensure!(
            offset % width == 0 && row < ctx.buffers.max_batch_tokens(),
            "deepseek_v41: a row that is not one of the arena's {}",
            ctx.buffers.max_batch_tokens()
        );
        Ok(row)
    }

    fn run(
        &self,
        hidden: DevicePtr,
        rows: usize,
        state: &mut dyn LayerState,
        position: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.run_with(hidden, rows, state, position, false, false, ctx, stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with(
        &self,
        hidden: DevicePtr,
        rows: usize,
        state: &mut dyn LayerState,
        position: usize,
        skip_compress: bool,
        defer_expand: bool,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let (gpu, shared) = (ctx.gpu, &self.block.shared);
        let (hidden_bytes, copies) = (shared.shape.hidden * 2, shared.shape.hc.copies);
        let state = state
            .as_any_mut()
            .downcast_mut::<SeqState>()
            .context("deepseek_v41: a layer state that is not this layer's")?;
        let row = self.row(hidden, ctx)?;
        let streams = ctx.buffers.hc_streams().offset(row * copies * hidden_bytes);
        let pre = ctx.buffers.hc_post().offset(row * copies * 4);
        if self.first {
            let mut h = shared.handoff.lock().expect("handoff");
            h.flag_base = usize::MAX;
            h.pending_expand = None;
            drop(h);
            profile::pass_begins();
            let (kernels, shape) = (&shared.kernels.hc, &shared.shape.hc);
            hc::start(gpu, kernels, shape, hidden, streams, pre, rows, stream)?;
        }
        if let Some(ahead) = &self.ahead {
            self.look_ahead(ahead, row, rows, state, position, ctx, stream)?;
        }
        let comm = ctx.comm.filter(|_| ctx.config.ep_world_size > 1);
        let own = self.owned(rows, ctx).filter(|_| self.owns);
        if self.lookup.is_some() || self.target.is_some() {
            self.block.flush_pending_expand(gpu, stream)?;
        }
        if let Some(lookup) = &self.lookup {
            self.look_up(
                lookup, row, rows, streams, state, position, own, ctx, stream,
            )?;
        }
        if let Some(target) = &self.target {
            target.take(gpu, &shared.shape, streams, rows, state, position, stream)?;
        }
        let token_ids = ctx.token_ids.map(|p| p.offset(row * 4));
        self.block.forward_rows_with(
            gpu,
            row,
            rows,
            streams,
            pre,
            state,
            position,
            token_ids,
            comm,
            own,
            skip_compress,
            defer_expand,
            stream,
        )?;
        state.len = position + rows;
        if self.last {
            self.block.flush_pending_expand(gpu, stream)?;
            hc::collapse(
                gpu,
                shared.kernels.hc.collapse,
                &shared.shape.hc,
                streams,
                pre,
                hidden,
                rows,
                stream,
            )?;
            (0..rows).for_each(|_| profile::token_done());
            profile::pass_ends(gpu, stream)?;
        }
        Ok(())
    }
}

impl TransformerLayer for Layer {
    fn decode(
        &self,
        hidden: DevicePtr,
        _residual: DevicePtr,
        state: &mut dyn LayerState,
        _kv_cache: &mut PagedKvCache,
        seq_len: usize,
        _block_table: &mut Vec<u32>,
        _disk_block_ids: &mut Vec<u32>,
        _disk_last_offloaded_per_layer: &mut Vec<u32>,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.drain_retired(state, ctx.gpu, stream)?;
        self.run(hidden, 1, state, seq_len, ctx, stream)
    }

    fn decode_batched(
        &self,
        hidden: DevicePtr,
        _residual: DevicePtr,
        num_tokens: usize,
        state: &mut dyn LayerState,
        _kv_cache: &mut PagedKvCache,
        seq_len: usize,
        _block_table: &mut Vec<u32>,
        _disk_block_ids: &mut Vec<u32>,
        _disk_last_offloaded_per_layer: &mut Vec<u32>,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.drain_retired(state, ctx.gpu, stream)?;
        self.run(hidden, num_tokens, state, seq_len, ctx, stream)
    }

    fn decode_batched_is_native(&self) -> bool {
        true
    }

    fn verify_max_drafts(&self) -> Option<usize> {
        Some(KEPT_ROWS - 1)
    }

    fn rollback_aux_verify(
        &self,
        state: &mut dyn LayerState,
        num_accepted: usize,
        k: usize,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        let state = state
            .as_any_mut()
            .downcast_mut::<SeqState>()
            .context("deepseek_v41: a layer state that is not this layer's")?;
        state.roll_back(gpu, self.compresses, num_accepted, k, stream)?;
        state.restore_window(gpu, self.block.shared.kernels.cache.window_restore, stream)
    }

    fn prefill(
        &self,
        hidden: DevicePtr,
        _residual: DevicePtr,
        num_tokens: usize,
        state: &mut dyn LayerState,
        _kv_cache: &mut PagedKvCache,
        seq_len_start: usize,
        _block_table: &mut Vec<u32>,
        _disk_block_ids: &mut Vec<u32>,
        _disk_last_offloaded_per_layer: &mut Vec<u32>,
        _kv_write_start: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.drain_retired(state, ctx.gpu, stream)?;
        let width = self.block.shared.shape.hidden * 2;
        let batch = self.block.shared.scratch.rows;
        if self.first {
            let mut h = self.block.shared.handoff.lock().expect("handoff");
            h.flag_base = usize::MAX;
            h.pending_expand = None;
            drop(h);
            self.agree_on_rows(ctx, stream)?;
        }
        let (whole, after) = {
            let h = self.block.shared.handoff.lock().expect("handoff");
            (h.whole, h.after)
        };
        let from = tail::first_row_after(self.tail, num_tokens, whole, after);
        let align = self.aligns_owned(ctx);
        if (self.ced_kv && from > 0) || (self.replicates && from < num_tokens) {
            self.block.flush_pending_expand(ctx.gpu, stream)?;
        }
        if self.ced_kv && from > 0 {
            let shared = &self.block.shared;
            let copies = shared.shape.hc.copies;
            let comm = ctx.comm.filter(|_| ctx.config.ep_world_size > 1);
            let seq_state = state
                .as_any_mut()
                .downcast_mut::<SeqState>()
                .context("deepseek_v41: a layer state that is not this layer's")?;
            for (first, rows) in rows::prefill_chunks(0, num_tokens, batch, align) {
                let row = self.row(hidden.offset(first * width), ctx)?;
                let streams = ctx.buffers.hc_streams().offset(row * copies * width);
                let pre = ctx.buffers.hc_post().offset(row * copies * 4);
                let own = self.owned(rows, ctx);
                self.block.forward_ced_kv_prefix(
                    ctx.gpu,
                    rows,
                    streams,
                    pre,
                    seq_state,
                    seq_len_start + first,
                    comm,
                    own,
                    stream,
                )?;
            }
            seq_state.len = seq_len_start + num_tokens;
        }
        if from > 0 {
            let seq_state = state
                .as_any_mut()
                .downcast_mut::<SeqState>()
                .context("deepseek_v41: a layer state that is not this layer's")?;
            seq_state.swa_floor = seq_len_start + from;
        }
        if self.replicates && from < num_tokens {
            self.replicate(hidden, num_tokens, from, ctx, stream)?;
        }
        let skip_compress = self.ced_kv && from > 0;
        let chunks = rows::prefill_chunks(from, num_tokens, batch, align && self.owns);
        if chunks.is_empty() {
            self.block.flush_pending_expand(ctx.gpu, stream)?;
        }
        let defer = !self.last && chunks.len() == 1;
        for (first, rows) in chunks {
            let at = hidden.offset(first * width);
            self.run_with(
                at,
                rows,
                state,
                seq_len_start + first,
                skip_compress,
                defer,
                ctx,
                stream,
            )?;
        }
        Ok(())
    }

    fn alloc_state(&self, gpu: &dyn GpuBackend) -> Result<Box<dyn LayerState>> {
        if let Some(state) = self.state_pool.lock().expect("state pool").pop() {
            return Ok(Box::new(state));
        }
        let mut state = SeqState::alloc(gpu, self.compresses, FIRST_POSITIONS)?;
        if let Some(target) = &self.target {
            state.draft = target.sequence(gpu, self.block.shared.shape.hidden)?;
        }
        Ok(Box::new(state))
    }

    fn free_state(&self, gpu: &dyn GpuBackend, state: &mut dyn LayerState) -> Result<()> {
        const MAX_POOL: usize = 8;
        const MAX_REUSE_GROUPS: usize = 8192;
        match state.as_any_mut().downcast_mut::<SeqState>() {
            Some(state) => {
                let small_enough = state
                    .compressed
                    .as_ref()
                    .is_none_or(|c| c.capacity <= MAX_REUSE_GROUPS);
                if !state.window.is_null() && small_enough {
                    let mut pool = self.state_pool.lock().expect("state pool");
                    if pool.len() < MAX_POOL {
                        state.reset_for_reuse(gpu)?;
                        pool.push(std::mem::replace(state, SeqState::empty()));
                        return Ok(());
                    }
                }
                state.free(gpu)
            }
            None => Ok(()),
        }
    }

    fn decode_graph_unsupported(&self) -> bool {
        true
    }

    fn has_aux_state(&self) -> bool {
        true
    }

    fn snapshot_aux_into(
        &self,
        state: &dyn LayerState,
        buf: &mut Vec<u8>,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<bool> {
        self.snapshot_aux_inner(state, buf, gpu, stream)
    }

    fn restore_aux(
        &self,
        state: &mut dyn LayerState,
        blob: &[u8],
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        self.restore_aux_inner(state, blob, gpu, stream)
    }

    fn decode_multi_seq<'a, 'b: 'a>(
        &self,
        hidden: DevicePtr,
        _residual: DevicePtr,
        _num_seqs: usize,
        active_seqs: usize,
        states: &'a mut [&'b mut (dyn LayerState + 'static)],
        _kv_cache: &mut PagedKvCache,
        seq_lens: &[usize],
        _block_tables: &[Vec<u32>],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        if active_seqs == 0 {
            return Ok(());
        }
        self.drain_retired_slice(&mut states[..active_seqs], ctx.gpu, stream)?;
        if active_seqs == 1 {
            return self.run(hidden, 1, states[0], seq_lens[0], ctx, stream);
        }
        let max_batch = self.block.shared.scratch.rows;
        let width = self.block.shared.shape.hidden * 2;
        if active_seqs <= max_batch {
            return self.run_multi_seq(hidden, active_seqs, states, seq_lens, ctx, stream);
        }
        for i in 0..active_seqs {
            self.run(
                hidden.offset(i * width),
                1,
                states[i],
                seq_lens[i],
                ctx,
                stream,
            )?;
        }
        Ok(())
    }

    fn decode_multi_seq_rows<'a, 'b: 'a>(
        &self,
        hidden: DevicePtr,
        _residual: DevicePtr,
        num_rows: usize,
        seq_states: &'a mut [&'b mut (dyn LayerState + 'static)],
        row_owner: &[usize],
        _kv_cache: &mut PagedKvCache,
        seq_lens: &[usize],
        _block_tables: &[Vec<u32>],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        if num_rows == 0 || seq_states.is_empty() {
            return Ok(());
        }
        self.drain_retired_slice(seq_states, ctx.gpu, stream)?;
        if seq_states.len() == 1 {
            return self.run(hidden, num_rows, seq_states[0], seq_lens[0], ctx, stream);
        }
        self.run_multi_seq_rows(
            hidden, num_rows, seq_states, row_owner, seq_lens, ctx, stream,
        )
    }

    fn prefill_multi(&self, pass: &mut crate::layer::MultiPass<'_, '_>) -> Result<()> {
        self.run_prefill_multi(pass)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn aux_bytes_per_token(&self) -> usize {
        let kv = match self.compresses {
            0 => 0,
            ratio => (HEAD_DIM + INDEX_DIM) * 2 / ratio,
        };
        kv + usize::from(self.lookup.is_some()) * 4
    }
}

#[path = "layer_draft.rs"]
mod draft;
use draft::Target;

#[path = "layer_rows.rs"]
mod rows;

#[path = "layer_lookup.rs"]
mod lookup;

#[path = "layer_aux.rs"]
mod aux;

#[path = "layer_multi_seq.rs"]
mod multi_seq;

#[path = "layer_multi_graph.rs"]
mod multi_graph;

#[path = "layer_graph.rs"]
mod graph;

#[path = "layer_tree.rs"]
mod tree;
#[path = "layer_tree_graph.rs"]
mod tree_graph;
#[path = "layer_tree_ops.rs"]
mod tree_ops;
pub(crate) use tree::Dsv41TreePlan;

#[path = "layer_load.rs"]
mod load;
pub use load::load_layers;
