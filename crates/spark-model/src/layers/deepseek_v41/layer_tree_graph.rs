// SPDX-License-Identifier: AGPL-3.0-only

//! Piecewise CUDA-graph capture for DeepSeek-V4.1 speculative tree verification
//! (`33 / 40` pure-GPU layers captured across 4 contiguous runs: `[3..8)`,
//! `[9..14)`, `[15..20)`, `[21..39)`).

use anyhow::{Context, Result};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::super::cache_recipe::WINDOW;
use super::super::ops::{self, HEAD_DIM, MAX_KEYS, Turn};
use super::super::state::SeqState;
use super::Layer;
use super::tree::{
    Dsv41TreePlan, OFF_DEPTHS, OFF_PATH_TABLE, OFF_R1_MASK, OFF_R1_SLOTS, OFF_R2_MASK,
    OFF_R2_SLOTS, OFF_SCALARS,
};
use crate::layer::{ForwardContext, LayerState};
use crate::speculative::draft_tree::MAX_ROWS as TREE_MAX_ROWS;

/// Graph-invariant pointers & key bucket for one tree-verify piecewise run.
#[derive(Clone, Copy)]
pub(crate) struct TreeGraphRun {
    pub(crate) compressed: DevicePtr,
    pub(crate) table: DevicePtr,
    pub(crate) keys_bucket: usize,
}

impl Layer {
    /// Whether this layer can join a CUDA-graphed tree-verify run for `plan`.
    pub(crate) fn is_tree_graph_capturable(&self, plan: &Dsv41TreePlan) -> bool {
        if self.first
            || self.last
            || self.ahead.is_some()
            || self.lookup.is_some()
            || self.block.weights.compressor.is_some()
            || self.block.ratio == 0
            || self.block.gemm.is_none()
            || self.block.l1_for(plan.rows).is_none()
            || !self.block.can_moe_l3(plan.rows)
        {
            return false;
        }
        let s = &self.block.shared.shape;
        let total_visible = if self.block.ratio == 1 {
            plan.r1_prefix + plan.rows
        } else {
            plan.r2_prefix + plan.r2_groups.len()
        };
        // Passthrough indexer layers (`total_visible <= index_topk`) stay in the graph;
        // past `index_topk`, indexer layers run eager while non-indexer layers stay graphed.
        self.block.weights.indexer.is_none() || total_visible <= s.index_topk
    }

    /// Resolve graph-invariant run parameters from the upstream compressor/indexer handoff.
    pub(crate) fn tree_graph_run_params(&self, plan: &Dsv41TreePlan) -> Option<TreeGraphRun> {
        let s = &self.block.shared.shape;
        let total_visible = if self.block.ratio == 1 {
            plan.r1_prefix + plan.rows
        } else {
            plan.r2_prefix + plan.r2_groups.len()
        };
        let handoff = self.block.shared.handoff.lock().expect("handoff");
        if handoff.rows.len() < plan.rows {
            return None;
        }
        let compressed = handoff.rows[plan.rows - 1].compressed;
        if compressed.is_null() {
            return None;
        }
        let table = if total_visible <= s.index_topk {
            DevicePtr::NULL
        } else {
            let t = handoff.table_ptr();
            if t.is_null() {
                return None;
            }
            t
        };
        let keys = (WINDOW + total_visible.min(s.index_topk)).min(MAX_KEYS);
        let keys_bucket = if keys <= 256 { 256 } else { MAX_KEYS };
        Some(TreeGraphRun {
            compressed,
            table,
            keys_bucket,
        })
    }

    /// Pre-graph host prep for one tree-graphed layer: defensive restore of any
    /// pending linear rollback + resolve `tree_means` pointer if this is a draft target.
    pub(crate) fn prep_tree_graphed(
        &self,
        state: &mut dyn LayerState,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<Option<(DevicePtr, usize)>> {
        let state = state
            .as_any_mut()
            .downcast_mut::<SeqState>()
            .context("deepseek_v41 tree graph: layer state mismatch")?;
        state.restore_window(gpu, self.block.shared.kernels.cache.window_restore, stream)?;
        match &self.target {
            Some(t) => Ok(Some(t.tree_means_ptr(&self.block.shared.shape, state)?)),
            None => Ok(None),
        }
    }

    /// Pure-GPU forward for one CUDA-graphed tree-verify layer: ZERO host
    /// scalars, ZERO mutex locks, ZERO state mutations.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_tree_graphed(
        &self,
        rows: usize,
        run: TreeGraphRun,
        meta_dev: DevicePtr,
        tree_means: Option<(DevicePtr, usize)>,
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
            .context("deepseek_v41 tree graph: layer state mismatch")?;
        let streams = ctx.buffers.hc_streams();
        let pre = ctx.buffers.hc_post();
        let comm = ctx.comm.filter(|_| ctx.config.ep_world_size > 1);

        if let (Some(target), Some((tm_ptr, wide))) = (&self.target, tree_means) {
            target.take_tree_raw(gpu, s, streams, tm_ptr, wide, rows, stream)?;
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
            .context("dsv41 tree graph: L1 weights required")?;
        self.block
            .project_qk_l1(gpu, l1, rows, comm, true, stream)?;
        let turn = Turn {
            positions: sc.step_positions,
            freqs: self.block.freqs,
            rope: s.rope,
        };
        let window = sc.chunk_keys;
        let slot = sc.chunk_keys.offset(WINDOW * HEAD_DIM * 2);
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
            0,
            stream,
        )?;
        KernelLaunch::new(gpu, k.cache.window_unroll_tree)
            .grid([(WINDOW * HEAD_DIM / 8).div_ceil(256) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(state.window)
            .arg_ptr(sc.chunk_keys)
            .arg_ptr(state.kept_window)
            .arg_ptr(sc.step_positions)
            .arg_u32(rows as u32)
            .launch(stream)?;

        let is_r1 = u32::from(self.block.ratio == 1);
        let (tg_slots_off, tg_mask_off) = if self.block.ratio == 1 {
            (OFF_R1_SLOTS, OFF_R1_MASK)
        } else {
            (OFF_R2_SLOTS, OFF_R2_MASK)
        };
        let tg_slots_ptr = if run.table.is_null() {
            meta_dev.offset(tg_slots_off)
        } else {
            DevicePtr::NULL
        };
        KernelLaunch::new(gpu, k.index.attn_index_tree)
            .grid([div_ceil((rows * run.keys_bucket) as u32, 256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(run.table)
            .arg_ptr(sc.idx)
            .arg_ptr(meta_dev.offset(OFF_DEPTHS))
            .arg_ptr(meta_dev.offset(OFF_PATH_TABLE))
            .arg_ptr(tg_slots_ptr)
            .arg_ptr(meta_dev.offset(tg_mask_off))
            .arg_ptr(meta_dev.offset(OFF_SCALARS))
            .arg_u32(run.keys_bucket as u32)
            .arg_u32(s.index_topk as u32)
            .arg_u32(rows as u32)
            .arg_u32(is_r1)
            .arg_u32(TREE_MAX_ROWS as u32)
            .launch(stream)?;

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
        let deferred = async_hc && defer_expand;
        if async_hc {
            self.block.finish_overlapped_with_defer(
                gpu, rows, streams, pre, None, comm, deferred, stream,
            )?;
        } else {
            self.block
                .finish(gpu, rows, streams, pre, None, comm, None, stream)?;
        }
        Ok(deferred)
    }
}
