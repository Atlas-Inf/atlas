// SPDX-License-Identifier: AGPL-3.0-only

//! Piecewise CUDA-graph support for pure-GPU DeepSeek-V4.1 layers (layers with
//! no Engram lookup, no key compressor, and no indexer: 30 of 40 layers in
//! DeepSeek-V4.1-Flash-1214).

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::super::cache_recipe::{WINDOW, visible_groups};
use super::super::hc;
use super::super::index;
use super::super::ops::{self, HEAD_DIM, Turn};
use super::super::state::{KEPT_ROWS, SeqState};
use super::Layer;
use crate::layer::{ForwardContext, LayerState};

impl Layer {
    /// Whether this layer can participate in a piecewise CUDA graph for `rows`.
    pub(crate) fn is_graph_capturable(&self, rows: usize) -> bool {
        !self.first
            && self.ahead.is_none()
            && self.lookup.is_none()
            && self.block.weights.compressor.is_none()
            && self.block.weights.indexer.is_none()
            && self.block.ratio > 0
            && self.block.gemm.is_some()
            && self.block.l1_for(rows).is_some()
            && self.block.can_moe_l3(rows)
    }

    /// Unique allocation ID of `state`'s `SeqState` (for graph keys / eviction).
    pub(crate) fn seq_id_of(state: &dyn LayerState) -> Option<u64> {
        state.as_any().downcast_ref::<SeqState>().map(|s| s.seq_id)
    }

    /// Current `swa_floor` of `state`'s `SeqState`.
    pub(crate) fn swa_floor_of(state: &dyn LayerState) -> Option<usize> {
        state
            .as_any()
            .downcast_ref::<SeqState>()
            .map(|s| s.swa_floor)
    }

    /// Upload `[position, position+1, ..., position+rows-1]` into shared
    /// `step_positions` (when `upload_positions`) and `[position, swa_floor]`
    /// into shared `step_meta` ahead of a graphed run.
    pub(crate) fn upload_step_meta(
        &self,
        gpu: &dyn GpuBackend,
        position: usize,
        rows: usize,
        swa_floor: usize,
        upload_positions: bool,
        stream: u64,
    ) -> Result<()> {
        let sc = &self.block.shared.scratch;
        if upload_positions {
            let mut pos_bytes = [0u8; 64];
            ensure!(rows <= 16, "dsv41 graph upload_step_meta: rows {rows} > 16");
            for r in 0..rows {
                pos_bytes[r * 4..r * 4 + 4].copy_from_slice(&((position + r) as u32).to_le_bytes());
            }
            gpu.copy_h2d_async(&pos_bytes[..rows * 4], sc.step_positions, stream)?;
        }
        let mut meta = [0u8; 8];
        meta[0..4].copy_from_slice(&(position as u32).to_le_bytes());
        meta[4..8].copy_from_slice(&(swa_floor as u32).to_le_bytes());
        gpu.copy_h2d_async(&meta, sc.step_meta, stream)
    }

    /// Pointers and 64-key-bucket width that define a graphed run starting at
    /// this layer: `(compressed_ptr, table_ptr, keys_bucket)`.
    pub(crate) fn graph_run_params(
        &self,
        position: usize,
        rows: usize,
    ) -> Option<(DevicePtr, DevicePtr, usize)> {
        let s = &self.block.shared.shape;
        let handoff = self.block.shared.handoff.lock().expect("handoff");
        if handoff.rows.len() < rows {
            return None;
        }
        let compressed = handoff.rows[rows - 1].compressed;
        let table = handoff.table_ptr();
        if compressed.is_null() || table.is_null() {
            return None;
        }
        let most = visible_groups(position + rows - 1, self.block.ratio).min(s.index_topk);
        let keys_bucket = (WINDOW + most).next_multiple_of(512).min(ops::MAX_KEYS);
        Some((compressed, table, keys_bucket))
    }

    /// Host-side per-step bookkeeping for one graphed layer (runs on every step,
    /// including CUDA-graph replays).
    pub(crate) fn bookkeep_graphed(
        &self,
        state: &mut dyn LayerState,
        position: usize,
        rows: usize,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        let state = state
            .as_any_mut()
            .downcast_mut::<SeqState>()
            .context("deepseek_v41: a layer state that is not this layer's")?;
        // Defensive: `rollback_aux_verify` already restored the window.
        state.restore_window(gpu, self.block.shared.kernels.cache.window_restore, stream)?;
        state.kept = (rows > 1 && rows <= KEPT_ROWS).then_some((position, rows));
        state.len = position + rows;
        if let Some(target) = &self.target {
            target.bookkeep(state, rows, position)?;
        }
        Ok(())
    }

    /// Pure-GPU forward for one capturable layer: ZERO host scalars (`position`
    /// and `swa_floor` come from `sc.step_positions`/`sc.step_meta`), ZERO host
    /// syncs or mutations.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_graphed(
        &self,
        hidden: DevicePtr,
        rows: usize,
        keys_bucket: usize,
        state: &dyn LayerState,
        compressed: DevicePtr,
        table: DevicePtr,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let (gpu, shared) = (ctx.gpu, &self.block.shared);
        let (s, k, sc, w) = (
            &shared.shape,
            &shared.kernels,
            &shared.scratch,
            &self.block.weights,
        );
        let state = state
            .as_any()
            .downcast_ref::<SeqState>()
            .context("deepseek_v41: a layer state that is not this layer's")?;
        let streams = ctx.buffers.hc_streams();
        let pre = ctx.buffers.hc_post();
        let comm = ctx.comm.filter(|_| ctx.config.ep_world_size > 1);

        if let Some(target) = &self.target {
            target.take_dev(gpu, s, streams, sc.step_positions, rows, state, stream)?;
        }
        self.block.site(
            gpu,
            &w.hc_attn,
            None,
            rows,
            streams,
            pre,
            sc.site_pre,
            w.attn.norm,
            None,
            stream,
        )?;
        let l1 = self
            .block
            .l1_for(rows)
            .context("dsv41 graph: L1 weights required")?;
        self.block
            .project_qk_l1(gpu, l1, rows, comm, true, stream)?;
        let turn = Turn {
            positions: sc.step_positions,
            freqs: self.block.freqs,
            rope: s.rope,
        };
        let (window, slot, window_ring) = match rows {
            1 => (state.window, state.window, WINDOW),
            _ => (
                sc.chunk_keys,
                sc.chunk_keys.offset(WINDOW * HEAD_DIM * 2),
                0,
            ),
        };
        ops::front_mx_ring(
            gpu,
            k.cache.front,
            sc.q_low,
            w.attn.q_norm,
            sc.q_low_normed,
            sc.key,
            w.attn.kv_norm,
            slot,
            turn,
            s.q_rank,
            rows,
            s.norm_eps,
            Some((sc.l3.act_q, sc.l3.act_sf)),
            window_ring,
            stream,
        )?;
        if rows > 1 {
            let keep = if rows <= KEPT_ROWS { rows } else { 0 };
            KernelLaunch::new(gpu, k.cache.window_unroll_dev)
                .grid([(WINDOW * HEAD_DIM / 8).div_ceil(256) as u32, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(state.window)
                .arg_ptr(sc.chunk_keys)
                .arg_ptr(state.kept_window)
                .arg_ptr(sc.step_positions)
                .arg_u32(rows as u32)
                .arg_u32(keep as u32)
                .launch(stream)?;
        }
        index::attn_index_dev(
            gpu,
            k.index.attn_index_dev,
            table,
            sc.idx,
            keys_bucket,
            s.index_topk,
            sc.step_meta,
            rows,
            rows == 1,
            stream,
        )?;
        self.block.attend_keys(
            gpu,
            rows,
            window,
            compressed,
            keys_bucket,
            turn,
            comm,
            None,
            stream,
        )?;
        self.block
            .finish(gpu, rows, streams, pre, None, comm, None, stream)?;
        if self.last {
            hc::collapse(
                gpu,
                k.hc.collapse,
                &s.hc,
                streams,
                pre,
                hidden,
                rows,
                stream,
            )?;
        }
        Ok(())
    }
}
