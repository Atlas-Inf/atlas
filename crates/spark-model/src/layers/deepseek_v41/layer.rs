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
use super::ops;
use super::profile;
use super::state::KEPT_ROWS;
use super::tail;
use crate::layer::{ForwardContext, LayerState, TransformerLayer};

/// Positions a new sequence's compressed keys have room for; they grow.
/// 32,768 covers decode, 16K C=4, and 32K prompts without reallocating or
/// bumping `FREED_STATE_GEN` (which evicts `dsv41_pieces` CUDA graphs).
const FIRST_POSITIONS: usize = 32_768;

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
            self.block.join_l2pf_bg(gpu, stream)?;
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

    /// Update the shared GPU-resident 64-bit live-row mask used by routed MoE
    /// (`dsv41_moe_union*`, `dsv41_moe_pick_union`) to skip DeadRows inside
    /// captured multi-seq CUDA graphs (`u64::MAX` = all rows live).
    pub(crate) fn set_live_mask(&self, gpu: &dyn GpuBackend, mask: u64, stream: u64) -> Result<()> {
        self.block.shared.scratch.l3.set_live_mask(gpu, mask, stream)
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
        let (whole, after, inpass_cut) = {
            let h = self.block.shared.handoff.lock().expect("handoff");
            (h.whole, h.after, h.inpass_cut)
        };
        let extra = inpass_cut
            .filter(|&c| c > seq_len_start && c < seq_len_start + num_tokens)
            .map_or(0, |c| (seq_len_start + num_tokens) - c);
        let eff_tail = self.tail.map(|t| t + extra);
        let from = tail::first_row_after(eff_tail, num_tokens, whole, after);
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
        let chunks = rows::prefill_chunks(from, num_tokens, batch, align.filter(|_| self.owns));
        if chunks.is_empty() {
            self.block.flush_pending_expand(ctx.gpu, stream)?;
        }
        // When an owned prefill prompt isn't aligned to `world * 8` (e.g. 31,544 ->
        // [(0, 31536), (31536, 8)]), keep Chunk 0's `defer_expand` active across
        // tiny Chunk 1 (`rem <= 32`, `can_async_hc == true`) by spilling only the
        // `<= 330 KiB` prefix of `sc.moe_out`/`sc.post`/`sc.comb` into idle
        // `sc.attn_partial` (`5 MiB`) for Chunk 1's duration (~2 us vs -75..83 ms saved!).
        let preserve_tail = !self.last
            && chunks.len() == 2
            && chunks[1].1 <= 32
            && self.owned(chunks[0].1, ctx).is_some()
            && self.owned(chunks[1].1, ctx).is_none()
            && self.block.can_async_hc(chunks[1].1, None);
        let defer_first = !self.last && (chunks.len() == 1 || preserve_tail);
        for (ci, &(first, rows)) in chunks.iter().enumerate() {
            let at = hidden.offset(first * width);
            if ci == 1 && preserve_tail {
                let shared = &self.block.shared;
                let (s, sc) = (&shared.shape, &shared.scratch);
                let saved = shared
                    .handoff
                    .lock()
                    .expect("handoff")
                    .pending_expand
                    .take();
                let (out_b, post_off, post_b, comb_off, comb_b) = {
                    let ob = rows * s.hidden * 2;
                    let po = (ob + 255) & !255;
                    let pb = rows * s.hc.copies * 4;
                    let co = (po + pb + 255) & !255;
                    let cb = rows * s.hc.copies * s.hc.copies * 4;
                    (ob, po, pb, co, cb)
                };
                if saved.is_some() {
                    ctx.gpu
                        .copy_d2d_async(sc.moe_out, sc.attn_partial, out_b, stream)?;
                    ctx.gpu.copy_d2d_async(
                        sc.post,
                        sc.attn_partial.offset(post_off),
                        post_b,
                        stream,
                    )?;
                    ctx.gpu.copy_d2d_async(
                        sc.comb,
                        sc.attn_partial.offset(comb_off),
                        comb_b,
                        stream,
                    )?;
                }
                self.run_with(
                    at,
                    rows,
                    state,
                    seq_len_start + first,
                    skip_compress,
                    false,
                    ctx,
                    stream,
                )?;
                if let Some(p) = saved {
                    ctx.gpu
                        .copy_d2d_async(sc.attn_partial, sc.moe_out, out_b, stream)?;
                    ctx.gpu.copy_d2d_async(
                        sc.attn_partial.offset(post_off),
                        sc.post,
                        post_b,
                        stream,
                    )?;
                    ctx.gpu.copy_d2d_async(
                        sc.attn_partial.offset(comb_off),
                        sc.comb,
                        comb_b,
                        stream,
                    )?;
                    shared.handoff.lock().expect("handoff").pending_expand = Some(p);
                }
                continue;
            }
            self.run_with(
                at,
                rows,
                state,
                seq_len_start + first,
                skip_compress,
                ci == 0 && defer_first,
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
        let mut state = SeqState::alloc_lazy(gpu, self.compresses, FIRST_POSITIONS)?;
        if let Some(target) = &self.target {
            state.draft = target.sequence(gpu, self.block.shared.shape.hidden)?;
        }
        Ok(Box::new(state))
    }

    fn padding_state(&self, _gpu: &dyn GpuBackend) -> Result<Box<dyn LayerState>> {
        Ok(Box::new(SeqState::empty()))
    }

    fn free_state(&self, gpu: &dyn GpuBackend, state: &mut dyn LayerState) -> Result<()> {
        self.recycle_or_free_state(gpu, state)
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

    fn snapshot_inpass_tail_window_into(
        &self,
        buf: &mut Vec<u8>,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<bool> {
        let Some(ptr) = self.block.shared.scratch.tail_window(self.block.index) else {
            return Ok(false);
        };
        let bytes = super::cache_recipe::WINDOW * super::ops::HEAD_DIM * 2;
        buf.clear();
        if buf.capacity() < bytes {
            buf.reserve_exact(bytes);
        }
        crate::layers::aux_d2h::copy_pinned_append(gpu, ptr, bytes, buf, stream)?;
        Ok(true)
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
            ratio => (ops::FP4_KV_BYTES + ops::IK_DATA_BYTES + ops::IK_SCALE_BYTES) / ratio,
        };
        kv + usize::from(self.lookup.is_some()) * 4
    }

    fn aux_bytes_per_sequence(&self) -> usize {
        let hidden = self.block.shared.shape.hidden;
        self.fixed_seq_bytes() + self.target.as_ref().map_or(0, |t| t.sequence_bytes(hidden))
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
pub use aux::slice_aux_to_cut;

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
