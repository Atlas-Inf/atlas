// SPDX-License-Identifier: AGPL-3.0-only

//! Piecewise CUDA-graph capture for DeepSeek-V4.1 speculative tree verification
//! (`33 / 40` pure-GPU layers captured across 4 contiguous runs: `[3..8)`,
//! `[9..14)`, `[15..20)`, `[21..39)`).

use anyhow::{Context, Result};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::super::block::Candidates;
use super::super::cache_recipe::WINDOW;
use super::super::index::{self, INDEX_DIM};
use super::super::moe;
use super::super::ops::{self, Fp4Scale, HEAD_DIM, MAX_KEYS, Turn};
use super::super::state::SeqState;
use super::Layer;
use super::tree::{
    Dsv41TreePlan, OFF_DEPTHS, OFF_PATH_TABLE, OFF_R1_MASK, OFF_R1_SLOTS, OFF_R2_MASK,
    OFF_R2_SLOTS, OFF_SCALARS,
};
use crate::layer::{ForwardContext, LayerState};
use crate::speculative::draft_tree::MAX_ROWS as TREE_MAX_ROWS;

/// Graph-invariant pointers & buckets for one tree-verify piecewise run.
#[derive(Clone, Copy)]
pub(crate) struct TreeGraphRun {
    pub(crate) compressed: DevicePtr,
    pub(crate) index_keys_data: DevicePtr,
    pub(crate) index_keys_scales: DevicePtr,
    pub(crate) table: DevicePtr,
    pub(crate) flags: DevicePtr,
    pub(crate) keys_bucket: usize,
    pub(crate) stride_bucket: usize,
}

impl Layer {
    /// Whether this layer can join a CUDA-graphed tree-verify run for `plan`.
    pub(crate) fn is_tree_graph_capturable(&self, plan: &Dsv41TreePlan) -> bool {
        let Some(l1) = self.block.l1_for(plan.rows) else {
            return false;
        };
        if self.first
            || self.last
            || self.ahead.is_some()
            || self.lookup.is_some()
            || self.block.weights.compressor.is_some()
            || self.block.ratio == 0
            || self.block.gemm.is_none()
            || !self.block.can_moe_l3(plan.rows)
        {
            return false;
        }
        let (s, sc) = (&self.block.shared.shape, &self.block.shared.scratch);
        let total_visible = if self.block.ratio == 1 {
            plan.r1_prefix + plan.rows
        } else {
            plan.r2_prefix + plan.r2_groups.len()
        };
        if self.block.weights.indexer.is_some() && total_visible > s.index_topk {
            self.block.candidates != Candidates::Source
                && l1.index_wq_b.is_some()
                && total_visible <= sc.max_groups
        } else {
            true
        }
    }

    /// Resolve graph-invariant run parameters from the upstream compressor/indexer handoff.
    pub(crate) fn tree_graph_run_params(
        &self,
        plan: &Dsv41TreePlan,
        has_reader_indexer: bool,
    ) -> Option<TreeGraphRun> {
        let (s, sc) = (&self.block.shared.shape, &self.block.shared.scratch);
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
        let index_keys_data = handoff.rows[plan.rows - 1].index_keys_data;
        let index_keys_scales = handoff.rows[plan.rows - 1].index_keys_scales;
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
        let use_flags =
            s.candidate_block_size > 0 && handoff.flag_base == 0 && !handoff.flags_ptr().is_null();
        let flags = if use_flags {
            handoff.flags_ptr()
        } else {
            DevicePtr::NULL
        };
        let keys = (WINDOW + total_visible.min(s.index_topk)).min(MAX_KEYS);
        let keys_bucket = if keys <= 256 { 256 } else { MAX_KEYS };
        let stride_bucket = if has_reader_indexer && total_visible > s.index_topk {
            if index_keys_data.is_null() || index_keys_scales.is_null() {
                return None;
            }
            total_visible
                .next_power_of_two()
                .max(1024)
                .min(sc.max_groups)
        } else {
            0
        };
        Some(TreeGraphRun {
            compressed,
            index_keys_data,
            index_keys_scales,
            table,
            flags,
            keys_bucket,
            stride_bucket,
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
        let launch_unroll = |st: u64| -> Result<()> {
            KernelLaunch::new(gpu, k.cache.window_unroll_tree)
                .grid([(WINDOW * HEAD_DIM / 8).div_ceil(256) as u32, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(state.window)
                .arg_ptr(sc.chunk_keys)
                .arg_ptr(state.kept_window)
                .arg_ptr(sc.step_positions)
                .arg_u32(rows as u32)
                .launch(st)
        };
        let launch_idx = |st: u64| -> Result<()> {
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
                .launch(st)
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
                INDEX_DIM,
                s.rope,
                false,
                stream,
            )?;
            ops::fp4_quant_dequant(
                gpu,
                k.cache.fp4_quant_dequant,
                sc.index_q,
                rows * s.index_heads * INDEX_DIM,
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
            let scalars = meta_dev.offset(OFF_SCALARS);
            KernelLaunch::new(gpu, k.index.score_tc_tree_dev)
                .grid([
                    div_ceil(run.stride_bucket as u32, 128),
                    div_ceil(rows as u32, 4),
                    1,
                ])
                .block([256, 1, 1])
                .arg_ptr(sc.index_q)
                .arg_ptr(run.index_keys_data)
                .arg_ptr(run.index_keys_scales)
                .arg_ptr(sc.index_weights)
                .arg_ptr(sc.scores_f32)
                .arg_u32(s.index_heads as u32)
                .arg_u32(run.stride_bucket as u32)
                .arg_f32(index::head_weight_scale(s.index_heads))
                .arg_ptr(scalars)
                .arg_u32(is_r1)
                .arg_u32(rows as u32)
                .launch(stream)?;
            KernelLaunch::new(gpu, k.index.score_tree_mask_dev)
                .grid([1, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(sc.scores_f32)
                .arg_ptr(meta_dev.offset(tg_mask_off))
                .arg_ptr(scalars)
                .arg_u32(run.stride_bucket as u32)
                .arg_u32(rows as u32)
                .arg_u32(is_r1)
                .launch(stream)?;
            let use_flags = self.block.candidates == Candidates::Reader
                && s.candidate_block_size > 0
                && !run.flags.is_null();
            let flag_cols = if use_flags {
                sc.max_groups.div_ceil(s.candidate_block_size) as u32
            } else {
                0
            };
            KernelLaunch::new(gpu, k.index.choose_tree_dev)
                .grid([1, rows as u32, 1])
                .block([256, 1, 1])
                .arg_ptr(sc.scores_f32)
                .arg_ptr(run.table)
                .arg_u32(run.stride_bucket as u32)
                .arg_u32(s.index_topk as u32)
                .arg_ptr(scalars)
                .arg_u32(is_r1)
                .arg_u32(rows as u32)
                .arg_ptr(if use_flags {
                    run.flags
                } else {
                    DevicePtr::NULL
                })
                .arg_u32(flag_cols)
                .arg_u32(if use_flags {
                    s.candidate_block_size as u32
                } else {
                    0
                })
                .launch(stream)?;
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
