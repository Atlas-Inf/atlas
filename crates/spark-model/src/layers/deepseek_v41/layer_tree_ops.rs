// SPDX-License-Identifier: AGPL-3.0-only

//! Compression, 1M-context tree indexer resolution, and accepted-path commit
//! for DeepSeek-V4.1 speculative tree verification (`M <= 16`).

use anyhow::{Context, Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::super::block::Candidates;
use super::super::cache_recipe::WINDOW;
use super::super::index::{self, INDEX_DIM};
use super::super::moe;
use super::super::ops::{
    self, FP4_KV_BYTES, Fp4Scale, HEAD_DIM, IK_DATA_BYTES, IK_SCALE_BYTES, MAX_KEYS,
};
use super::super::side;
use super::super::state::SeqState;
use super::Layer;
use super::tree::{Dsv41TreePlan, OFF_R1_MASK, OFF_R1_SLOTS, OFF_R2_MASK, OFF_R2_SLOTS};
use crate::layer::LayerState;

impl Layer {
    pub(super) fn compress_tree(
        &self,
        gpu: &dyn GpuBackend,
        state: &mut SeqState,
        plan: &Dsv41TreePlan,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc) = (
            &self.block.shared.shape,
            &self.block.shared.kernels,
            &self.block.shared.scratch,
        );
        let cw = self
            .block
            .weights
            .compressor
            .as_ref()
            .context("tree compress: missing compressor")?;
        let held = state
            .compressed
            .as_mut()
            .context("tree compress: missing compressed keys")?;
        let rows = plan.rows;
        let token_b = HEAD_DIM * 4;
        if cw.ratio == 1 {
            let first = plan.r1_prefix;
            held.reserve(gpu, first + rows, stream)?;
            self.block.project_f32(
                gpu, sc.normed, cw.wkv, sc.pool_kv, rows, HEAD_DIM, s.hidden, stream,
            )?;
            moe::round_bf16(
                gpu,
                k.moe.round_bf16,
                sc.pool_kv,
                sc.pooled,
                rows * HEAD_DIM,
                stream,
            )?;
            let latents = sc.pool_kv;
            self.block
                .norm(gpu, sc.pooled, cw.norm, latents, rows, HEAD_DIM, stream)?;
            if let Some(ik) = self
                .block
                .weights
                .indexer
                .as_ref()
                .and_then(|i| i.key.as_ref())
            {
                let ik_data = held.index_keys_data.offset(first * IK_DATA_BYTES);
                let ik_scales = held.index_keys_scales.offset(first * IK_SCALE_BYTES);
                self.block.index_keys(
                    gpu,
                    ik,
                    latents,
                    ik_data,
                    ik_scales,
                    sc.step_positions,
                    rows,
                    stream,
                )?;
            }
            ops::rotate(
                gpu,
                k.cache.rotate,
                latents,
                sc.step_positions,
                self.block.freqs,
                rows,
                1,
                HEAD_DIM,
                s.rope,
                false,
                stream,
            )?;
            return ops::pack_kv_fp4(
                gpu,
                k.cache.pack_kv_fp4,
                latents,
                held.keys_fp4.offset(first * FP4_KV_BYTES),
                rows,
                stream,
            );
        }
        ensure!(
            cw.ratio == 2,
            "dsv41 tree compress: unsupported ratio {}",
            cw.ratio
        );
        let carried = plan.position % 2;
        let first = plan.r2_prefix;
        let groups = plan.r2_groups.len();
        held.reserve(gpu, first + groups, stream)?;
        // Save carried token at slot 0 and tree projections at slots 1..1+rows inside kept_kv/score
        // without touching `held.kv_state` / `held.score_state` until `commit_tree`.
        if carried > 0 {
            gpu.copy_d2d_async(held.kv_state, held.kept_kv, token_b, stream)?;
            if cw.wgate.is_some() {
                gpu.copy_d2d_async(held.score_state, held.kept_score, token_b, stream)?;
            }
        }
        self.block.project_f32(
            gpu,
            sc.normed,
            cw.wkv,
            held.kept_kv.offset(token_b),
            rows,
            HEAD_DIM,
            s.hidden,
            stream,
        )?;
        if let Some(wg) = cw.wgate {
            self.block.project_f32(
                gpu,
                sc.normed,
                wg,
                held.kept_score.offset(token_b),
                rows,
                HEAD_DIM,
                s.hidden,
                stream,
            )?;
        }
        if groups == 0 {
            return Ok(());
        }
        let mut gpos_bytes = Vec::with_capacity(groups * 4);
        for (gi, &(partner, r, gpos)) in plan.r2_groups.iter().enumerate() {
            let (p_slot, r_slot) = (partner.map_or(0, |pr| 1 + pr), 1 + r);
            gpu.copy_d2d_async(
                held.kept_kv.offset(p_slot * token_b),
                sc.pool_kv.offset(2 * gi * token_b),
                token_b,
                stream,
            )?;
            gpu.copy_d2d_async(
                held.kept_kv.offset(r_slot * token_b),
                sc.pool_kv.offset((2 * gi + 1) * token_b),
                token_b,
                stream,
            )?;
            if cw.wgate.is_some() {
                gpu.copy_d2d_async(
                    held.kept_score.offset(p_slot * token_b),
                    sc.pool_score.offset(2 * gi * token_b),
                    token_b,
                    stream,
                )?;
                gpu.copy_d2d_async(
                    held.kept_score.offset(r_slot * token_b),
                    sc.pool_score.offset((2 * gi + 1) * token_b),
                    token_b,
                    stream,
                )?;
            }
            gpos_bytes.extend_from_slice(&(gpos as u32).to_le_bytes());
        }
        side::compress_pool_groups(
            gpu,
            k.side.compress_pool,
            sc.pool_kv,
            sc.pool_score,
            sc.pooled,
            groups,
            2,
            HEAD_DIM,
            stream,
        )?;
        let latents = sc.pool_kv;
        self.block
            .norm(gpu, sc.pooled, cw.norm, latents, groups, HEAD_DIM, stream)?;
        gpu.copy_h2d_async(&gpos_bytes, sc.group_positions, stream)?;
        if let Some(ik) = self
            .block
            .weights
            .indexer
            .as_ref()
            .and_then(|i| i.key.as_ref())
        {
            let ik_data = held.index_keys_data.offset(first * IK_DATA_BYTES);
            let ik_scales = held.index_keys_scales.offset(first * IK_SCALE_BYTES);
            self.block.index_keys(
                gpu,
                ik,
                latents,
                ik_data,
                ik_scales,
                sc.group_positions,
                groups,
                stream,
            )?;
        }
        ops::rotate(
            gpu,
            k.cache.rotate,
            latents,
            sc.group_positions,
            self.block.freqs,
            groups,
            1,
            HEAD_DIM,
            s.rope,
            false,
            stream,
        )?;
        ops::pack_kv_fp4(
            gpu,
            k.cache.pack_kv_fp4,
            latents,
            held.keys_fp4.offset(first * FP4_KV_BYTES),
            groups,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_compressed_tree(
        &self,
        gpu: &dyn GpuBackend,
        l1: &super::super::weights_l1::BlockL1,
        state: &SeqState,
        plan: &Dsv41TreePlan,
        meta_dev: DevicePtr,
        comm: Option<&dyn CommBackend>,
        stream: u64,
    ) -> Result<(DevicePtr, DevicePtr, usize, usize, DevicePtr)> {
        let (s, k, sc, w) = (
            &self.block.shared.shape,
            &self.block.shared.kernels,
            &self.block.shared.scratch,
            &self.block.weights,
        );
        let rows = plan.rows;
        let (prefix_groups, total_tg, tg_slots_off, tg_mask_off) = if self.block.ratio == 1 {
            (plan.r1_prefix, rows, OFF_R1_SLOTS, OFF_R1_MASK)
        } else {
            (
                plan.r2_prefix,
                plan.r2_groups.len(),
                OFF_R2_SLOTS,
                OFF_R2_MASK,
            )
        };
        let total_visible = prefix_groups + total_tg;
        let mut h = self.block.shared.handoff.lock().expect("handoff");
        if let Some(held) = &state.compressed {
            h.rows
                .resize(rows, super::super::state::RowHandoff::default());
            for r in &mut h.rows[..rows] {
                r.compressed = held.keys_fp4;
                r.index_keys_data = held.index_keys_data;
                r.index_keys_scales = held.index_keys_scales;
            }
        }
        let compressed = h.rows[rows - 1].compressed;
        let index_keys_data = h.rows[rows - 1].index_keys_data;
        let index_keys_scales = h.rows[rows - 1].index_keys_scales;
        let flag_base = h.flag_base;
        drop(h);

        let keys = (WINDOW + total_visible.min(s.index_topk)).min(MAX_KEYS);
        if total_visible <= s.index_topk {
            return Ok((
                compressed,
                DevicePtr::NULL,
                keys,
                prefix_groups,
                meta_dev.offset(tg_slots_off),
            ));
        }

        if let Some(iw) = &w.indexer {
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
            let stride = total_visible;
            KernelLaunch::new(gpu, k.index.score_tc_tree)
                .grid([div_ceil(stride as u32, 128), div_ceil(rows as u32, 4), 1])
                .block([256, 1, 1])
                .arg_ptr(sc.index_q)
                .arg_ptr(index_keys_data)
                .arg_ptr(index_keys_scales)
                .arg_ptr(sc.index_weights)
                .arg_ptr(sc.scores_f32)
                .arg_u32(s.index_heads as u32)
                .arg_u32(stride as u32)
                .arg_f32(index::head_weight_scale(s.index_heads))
                .arg_u32(total_visible as u32)
                .arg_u32(rows as u32)
                .launch(stream)?;
            if total_tg > 0 {
                KernelLaunch::new(gpu, k.index.score_tree_mask)
                    .grid([1, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(sc.scores_f32)
                    .arg_ptr(meta_dev.offset(tg_mask_off))
                    .arg_u32(stride as u32)
                    .arg_u32(rows as u32)
                    .arg_u32(prefix_groups as u32)
                    .arg_u32(total_tg as u32)
                    .launch(stream)?;
            }
            let block = s.candidate_block_size;
            let flag_cols = if block > 0 {
                sc.max_groups.div_ceil(block)
            } else {
                0
            };
            let (table_buf, flags_buf) = {
                let mut h = self.block.shared.handoff.lock().expect("handoff");
                let tb = h.table(gpu, rows, s.index_topk, stream)?;
                let fb = if self.block.candidates == Candidates::Source
                    && block > 0
                    && total_visible > s.candidate_blocks * block
                {
                    let f = h.flags(gpu, rows, flag_cols, stream)?;
                    h.flag_base = 0;
                    f
                } else {
                    if self.block.candidates == Candidates::Source {
                        h.flag_base = usize::MAX;
                    }
                    h.flags_ptr()
                };
                (tb, fb)
            };
            if self.block.candidates == Candidates::Source
                && block > 0
                && total_visible > s.candidate_blocks * block
            {
                KernelLaunch::new(gpu, k.index.candidates)
                    .grid([1, rows as u32, 1])
                    .block([256, 1, 1])
                    .arg_ptr(sc.scores_f32)
                    .arg_ptr(flags_buf)
                    .arg_u32(stride as u32)
                    .arg_u32(flag_cols as u32)
                    .arg_u32(s.candidate_blocks as u32)
                    .arg_u32(block as u32)
                    .arg_u32((total_visible - 1) as u32)
                    .arg_u32(1)
                    .launch(stream)?;
            }
            let use_flags = self.block.candidates == Candidates::Reader
                && block > 0
                && flag_base == 0
                && !flags_buf.is_null();
            KernelLaunch::new(gpu, k.index.choose_tree)
                .grid([1, rows as u32, 1])
                .block([256, 1, 1])
                .arg_ptr(sc.scores_f32)
                .arg_ptr(table_buf)
                .arg_u32(stride as u32)
                .arg_u32(s.index_topk as u32)
                .arg_u32(total_visible as u32)
                .arg_ptr(if use_flags {
                    flags_buf
                } else {
                    DevicePtr::NULL
                })
                .arg_u32(if use_flags { flag_cols as u32 } else { 0 })
                .arg_u32(if use_flags { block as u32 } else { 0 })
                .launch(stream)?;
            return Ok((compressed, table_buf, keys, prefix_groups, DevicePtr::NULL));
        }

        let table_buf = self
            .block
            .shared
            .handoff
            .lock()
            .expect("handoff")
            .table_ptr();
        let has_table = !table_buf.is_null();
        Ok((
            compressed,
            if has_table {
                table_buf
            } else {
                DevicePtr::NULL
            },
            keys,
            prefix_groups,
            if has_table {
                DevicePtr::NULL
            } else {
                meta_dev.offset(tg_slots_off)
            },
        ))
    }

    /// Commit the accepted tree window rows across all `states` in one 40-CTA wave.
    pub(crate) fn commit_tree_windows_batch(
        &self,
        gpu: &dyn GpuBackend,
        states: &[Box<dyn LayerState>],
        path_dev: DevicePtr,
        position: usize,
        path_len: usize,
        stream: u64,
    ) -> Result<()> {
        let (k, sc) = (&self.block.shared.kernels, &self.block.shared.scratch);
        let n = states.len();
        let mut buf = Vec::with_capacity(n * 16);
        for (i, st) in states.iter().enumerate() {
            let s = st
                .as_any()
                .downcast_ref::<SeqState>()
                .with_context(|| format!("dsv41 commit_tree_windows_batch: layer {i} mismatch"))?;
            buf.extend_from_slice(&s.window.0.to_le_bytes());
        }
        for (i, st) in states.iter().enumerate() {
            let s = st
                .as_any()
                .downcast_ref::<SeqState>()
                .with_context(|| format!("dsv41 commit_tree_windows_batch: layer {i} mismatch"))?;
            buf.extend_from_slice(&s.kept_window.0.to_le_bytes());
        }
        let ptrs_dev = sc.stage_multi_meta(gpu, 47, 1, &buf, stream)?;
        KernelLaunch::new(gpu, k.cache.window_commit_tree_batch)
            .grid([n as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(ptrs_dev)
            .arg_ptr(path_dev)
            .arg_u32(position as u32)
            .arg_u32(path_len as u32)
            .arg_u32(n as u32)
            .launch(stream)
    }

    /// Commit strictly the accepted path `path[0..L]` of a tree verify step on this layer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_tree(
        &self,
        plan: &Dsv41TreePlan,
        path: &[usize],
        path_dev: DevicePtr,
        commit_window: bool,
        state: &mut dyn LayerState,
        gpu: &dyn GpuBackend,
        stream: u64,
    ) -> Result<()> {
        let state = state
            .as_any_mut()
            .downcast_mut::<SeqState>()
            .context("deepseek_v41 commit_tree: layer state mismatch")?;
        let (s, k, sc) = (
            &self.block.shared.shape,
            &self.block.shared.kernels,
            &self.block.shared.scratch,
        );
        let path_len = path.len();
        ensure!(
            path_len >= 1 && path_len <= plan.rows,
            "dsv41 commit_tree: bad path_len {path_len}"
        );
        if commit_window {
            KernelLaunch::new(gpu, k.cache.window_commit_tree)
                .grid([div_ceil((path_len * (HEAD_DIM / 8)) as u32, 256), 1, 1])
                .block([256, 1, 1])
                .arg_ptr(state.window)
                .arg_ptr(state.kept_window)
                .arg_ptr(path_dev)
                .arg_u32(plan.position as u32)
                .arg_u32(path_len as u32)
                .launch(stream)?;
        }
        state.kept = None;
        state.taken_back = None;
        state.len = plan.position + path_len;

        if let Some(ahead) = &self.ahead {
            state.history.truncate(plan.position);
            for &row in path {
                state
                    .history
                    .push(self.compress_token_id(&ahead.token_map, plan.tokens[row])?);
            }
        } else if let Some(lookup) = &self.lookup {
            state.history.truncate(plan.position);
            for &row in path {
                state
                    .history
                    .push(self.compress_token_id(&lookup.token_map, plan.tokens[row])?);
            }
        }

        if let Some(cw) = &self.block.weights.compressor
            && let Some(held) = &state.compressed
        {
            if cw.ratio == 1 {
                for (d, &row) in path.iter().enumerate() {
                    if row != d {
                        gpu.copy_d2d_async(
                            held.keys_fp4.offset((plan.r1_prefix + row) * FP4_KV_BYTES),
                            held.keys_fp4.offset((plan.r1_prefix + d) * FP4_KV_BYTES),
                            FP4_KV_BYTES,
                            stream,
                        )?;
                        gpu.copy_d2d_async(
                            held.index_keys_data
                                .offset((plan.r1_prefix + row) * IK_DATA_BYTES),
                            held.index_keys_data
                                .offset((plan.r1_prefix + d) * IK_DATA_BYTES),
                            IK_DATA_BYTES,
                            stream,
                        )?;
                        gpu.copy_d2d_async(
                            held.index_keys_scales
                                .offset((plan.r1_prefix + row) * IK_SCALE_BYTES),
                            held.index_keys_scales
                                .offset((plan.r1_prefix + d) * IK_SCALE_BYTES),
                            IK_SCALE_BYTES,
                            stream,
                        )?;
                    }
                }
            } else if cw.ratio == 2 {
                let mut accepted_gs = Vec::new();
                for (d, &row) in path.iter().enumerate() {
                    if (plan.position + d) % 2 == 1 {
                        let gs = plan.r2_row_to_gslot[row]
                            .context("dsv41 commit_tree: odd path pos missing r2 group")?;
                        accepted_gs.push(gs);
                    }
                }
                for (oi, &gs) in accepted_gs.iter().enumerate() {
                    gpu.copy_d2d_async(
                        held.keys_fp4.offset((plan.r2_prefix + gs) * FP4_KV_BYTES),
                        sc.pooled.offset(oi * FP4_KV_BYTES),
                        FP4_KV_BYTES,
                        stream,
                    )?;
                    gpu.copy_d2d_async(
                        held.index_keys_data
                            .offset((plan.r2_prefix + gs) * IK_DATA_BYTES),
                        sc.index_key.offset(oi * IK_DATA_BYTES),
                        IK_DATA_BYTES,
                        stream,
                    )?;
                    gpu.copy_d2d_async(
                        held.index_keys_scales
                            .offset((plan.r2_prefix + gs) * IK_SCALE_BYTES),
                        sc.index_key_f32.offset(oi * IK_SCALE_BYTES),
                        IK_SCALE_BYTES,
                        stream,
                    )?;
                }
                if !accepted_gs.is_empty() {
                    gpu.copy_d2d_async(
                        sc.pooled,
                        held.keys_fp4.offset(plan.r2_prefix * FP4_KV_BYTES),
                        accepted_gs.len() * FP4_KV_BYTES,
                        stream,
                    )?;
                    gpu.copy_d2d_async(
                        sc.index_key,
                        held.index_keys_data.offset(plan.r2_prefix * IK_DATA_BYTES),
                        accepted_gs.len() * IK_DATA_BYTES,
                        stream,
                    )?;
                    gpu.copy_d2d_async(
                        sc.index_key_f32,
                        held.index_keys_scales
                            .offset(plan.r2_prefix * IK_SCALE_BYTES),
                        accepted_gs.len() * IK_SCALE_BYTES,
                        stream,
                    )?;
                }
                if (plan.position + path_len) % 2 == 1 {
                    let last_row = path[path_len - 1];
                    let token_b = HEAD_DIM * 4;
                    gpu.copy_d2d_async(
                        held.kept_kv.offset((1 + last_row) * token_b),
                        held.kv_state,
                        token_b,
                        stream,
                    )?;
                    if cw.wgate.is_some() {
                        gpu.copy_d2d_async(
                            held.kept_score.offset((1 + last_row) * token_b),
                            held.score_state,
                            token_b,
                            stream,
                        )?;
                    }
                }
            }
        }

        if let Some(target) = &self.target {
            target.commit_tree(gpu, s, state, plan.position, path, stream)?;
        }
        Ok(())
    }
}
