// SPDX-License-Identifier: AGPL-3.0-only

//! Piecewise CUDA-graph support for pure-GPU DeepSeek-V4.1 layers (layers with
//! no Engram lookup, no key compressor, and no indexer: 30 of 40 layers in
//! DeepSeek-V4.1-Flash-1214).

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::super::block::Candidates;
use super::super::cache_recipe::{WINDOW, visible_groups};
use super::super::hc;
use super::super::index;
use super::super::moe;
use super::super::ops::{self, Fp4Scale, HEAD_DIM, Turn};
use super::super::state::{KEPT_ROWS, SeqState};
use super::Layer;
use crate::layer::{ForwardContext, LayerState};

/// Device pointers and bucket widths defining a piecewise CUDA-graph run.
#[derive(Clone, Copy)]
pub(crate) struct GraphRunParams {
    pub(crate) compressed: DevicePtr,
    pub(crate) index_keys_data: DevicePtr,
    pub(crate) index_keys_scales: DevicePtr,
    pub(crate) table: DevicePtr,
    pub(crate) flags: DevicePtr,
    pub(crate) keys_bucket: usize,
    pub(crate) stride_bucket: usize,
}

impl Layer {
    /// Join any unjoined side-stream L2 prefetch work into `stream`.
    pub(crate) fn join_l2pf_bg(&self, gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
        self.block.join_l2pf_bg(gpu, stream)
    }

    /// Compression ratio of this layer (`0` for window-only layers).
    pub(crate) fn ratio(&self) -> usize {
        self.block.ratio
    }

    /// Whether this layer carries an indexer (`24, 28, 32, 36` in 1214).
    pub(crate) fn has_indexer(&self) -> bool {
        self.block.weights.indexer.is_some()
    }

    /// Whether this layer can fold the previous layer's deferred MoE
    /// `expand_parts` into its own `site_prep_mx`.
    pub(crate) fn can_accept_deferred_expand(&self, rows: usize) -> bool {
        self.target.is_none() && self.block.can_async_hc(rows, None)
    }

    /// Whether this layer can participate in a piecewise CUDA graph for `rows`
    /// at `position`. Indexer-only layers (`24, 28, 32, 36`) stay inside the
    /// `[21..40)` 19-layer graph at ALL context lengths (passthrough when
    /// `visible <= index_topk`, device-meta `score_tc_dev` + `choose_dev` past it).
    pub(crate) fn is_graph_capturable(&self, rows: usize, position: usize) -> bool {
        if self.block.ratio == 0 {
            return false;
        }
        let (s, sc) = (&self.block.shared.shape, &self.block.shared.scratch);
        let visible = visible_groups(position + rows.saturating_sub(1), self.block.ratio);
        let indexer_ok = self.block.weights.indexer.is_none()
            || (self.block.candidates != Candidates::Source
                && (visible <= s.index_topk
                    || (rows <= sc.score_rows
                        && visible <= sc.max_groups
                        && s.index_heads.is_multiple_of(2)
                        && s.index_heads <= 32
                        && self
                            .block
                            .weights
                            .l1
                            .as_ref()
                            .is_some_and(|l1| l1.index_wq_b.is_some()))));
        !self.first
            && self.ahead.is_none()
            && self.lookup.is_none()
            && self.block.weights.compressor.is_none()
            && indexer_ok
            && self.block.ratio > 0
            && self.block.gemm.is_some()
            && self.block.l1_for(rows).is_some()
            && self.block.can_moe_l3(rows)
    }

    /// Window device pointer of `state`'s `SeqState` (for graph pointer-identity hashing).
    pub(crate) fn window_ptr_of(state: &dyn LayerState) -> Option<u64> {
        state
            .as_any()
            .downcast_ref::<SeqState>()
            .map(|s| s.window.0)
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

    /// Pointers and bucket widths that define a graphed run starting at this layer.
    pub(crate) fn graph_run_params(
        &self,
        position: usize,
        rows: usize,
        has_reader_indexer: bool,
    ) -> Option<GraphRunParams> {
        let handoff = self.block.shared.handoff.lock().expect("handoff");
        if handoff.rows.len() < rows {
            return None;
        }
        let compressed = handoff.rows[rows - 1].compressed;
        let index_keys_data = handoff.rows[rows - 1].index_keys_data;
        let index_keys_scales = handoff.rows[rows - 1].index_keys_scales;
        let table = handoff.table_ptr();
        let flags = handoff.flags_ptr();
        if compressed.is_null() || table.is_null() {
            return None;
        }
        let (s, sc) = (&self.block.shared.shape, &self.block.shared.scratch);
        let visible = visible_groups(position + rows - 1, self.block.ratio);
        let most = visible.min(s.index_topk);
        let keys = WINDOW + most;
        // Two-bucket strategy (256 for short prompts/concurrency, 640 past 256 keys):
        // halves Split-K combine work on short requests with at most 1 extra capture.
        let keys_bucket = if keys <= 256 { 256 } else { ops::MAX_KEYS };
        let stride_bucket = if has_reader_indexer && visible > s.index_topk {
            if index_keys_data.is_null()
                || index_keys_scales.is_null()
                || (s.candidate_block_size > 0 && (flags.is_null() || handoff.flag_base != 0))
            {
                return None;
            }
            visible.next_power_of_two().max(1024).min(sc.max_groups)
        } else {
            0
        };
        Some(GraphRunParams {
            compressed,
            index_keys_data,
            index_keys_scales,
            table,
            flags,
            keys_bucket,
            stride_bucket,
        })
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
    /// syncs or mutations. Returns whether MoE `expand_parts` was deferred to
    /// the next layer's `site_prep_mx`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_graphed(
        &self,
        hidden: DevicePtr,
        rows: usize,
        run: GraphRunParams,
        prev_moe_expand: bool,
        defer_expand: bool,
        state: &dyn LayerState,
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
        let async_hc = self.block.can_async_hc(rows, None);
        if async_hc {
            let before = prev_moe_expand.then(|| self.block.moe_parts(rows));
            self.block
                .site_prep_mx(gpu, before, rows, streams, pre, w.attn.norm, stream)?;
        } else {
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
        }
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
            DevicePtr::NULL,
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
        let keep = if rows <= KEPT_ROWS { rows } else { 0 };
        let launch_unroll = |st: u64| -> Result<()> {
            if rows > 1 {
                KernelLaunch::new(gpu, k.cache.window_unroll_dev)
                    .grid([(WINDOW * HEAD_DIM / 8).div_ceil(256) as u32, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(state.window)
                    .arg_ptr(sc.chunk_keys)
                    .arg_ptr(state.kept_window)
                    .arg_ptr(sc.step_positions)
                    .arg_u32(rows as u32)
                    .arg_u32(keep as u32)
                    .launch(st)?;
            }
            Ok(())
        };
        let launch_idx = |st: u64| -> Result<()> {
            index::attn_index_dev(
                gpu,
                k.index.attn_index_dev,
                run.table,
                sc.idx,
                run.keys_bucket,
                s.index_topk,
                sc.step_meta,
                rows,
                rows == 1,
                st,
            )
        };
        if let Some(iw) = &w.indexer
            && run.stride_bucket > 0
        {
            launch_unroll(stream)?;
            self.block
                .project_index_wq_b_l1(gpu, l1, 0, rows, comm, true, stream)?;
            ops::rotate(
                gpu,
                k.cache.rotate,
                sc.index_q,
                sc.step_positions,
                self.block.freqs,
                rows,
                s.index_heads,
                index::INDEX_DIM,
                s.rope,
                false,
                stream,
            )?;
            ops::fp4_quant_dequant(
                gpu,
                k.cache.fp4_quant_dequant,
                sc.index_q,
                rows * s.index_heads * index::INDEX_DIM,
                Fp4Scale::PowerOfTwoPer32,
                stream,
            )?;
            self.block.project_f32(
                gpu,
                sc.normed,
                iw.head_weights,
                sc.index_weights_f32,
                rows,
                s.index_heads,
                s.hidden,
                stream,
            )?;
            moe::round_bf16(
                gpu,
                k.moe.round_bf16,
                sc.index_weights_f32,
                sc.index_weights,
                rows * s.index_heads,
                stream,
            )?;
            index::score_rows_tc_dev(
                gpu,
                k.index.score_tc_dev,
                sc.index_q,
                run.index_keys_data,
                run.index_keys_scales,
                sc.index_weights,
                sc.scores_f32,
                s.index_heads,
                rows,
                run.stride_bucket,
                self.block.ratio,
                sc.step_meta,
                index::head_weight_scale(s.index_heads),
                stream,
            )?;
            let among = (self.block.candidates == Candidates::Reader && s.candidate_block_size > 0)
                .then(|| index::Flags {
                    flags: run.flags,
                    cols: sc.max_groups.div_ceil(s.candidate_block_size),
                    block: s.candidate_block_size,
                });
            index::choose_rows_dev(
                gpu,
                k.index.choose_dev,
                sc.scores_f32,
                run.table,
                s.index_topk,
                rows,
                run.stride_bucket,
                self.block.ratio,
                sc.step_meta,
                among,
                stream,
            )?;
            sc.beside.send_idx(gpu, stream, launch_idx)?;
        } else {
            sc.beside.send_idx(gpu, stream, |bs| {
                launch_unroll(bs)?;
                launch_idx(bs)
            })?;
        }
        self.block.attend_keys(
            gpu,
            rows,
            window,
            run.compressed,
            run.keys_bucket,
            turn,
            comm,
            None,
            async_hc.then_some(streams),
            stream,
        )?;
        let deferred = async_hc && defer_expand && !self.last;
        if async_hc {
            self.block.finish_overlapped_with_defer(
                gpu, rows, streams, pre, None, comm, deferred, stream,
            )?;
        } else {
            self.block
                .finish(gpu, rows, streams, pre, None, comm, None, stream)?;
        }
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
        Ok(deferred)
    }
}
