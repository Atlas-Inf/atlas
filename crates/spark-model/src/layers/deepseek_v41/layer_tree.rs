// SPDX-License-Identifier: AGPL-3.0-only

//! 100% Bit-Exact Speculative Tree Verification (`M <= 16`) for DeepSeek-V4.1.
//!
//! Runs a pre-order [`DraftTree`] through all 40 layers (Engram, sliding window,
//! `ratio=2` and `ratio=1` compressors, 1M-context indexer, Split-K attention,
//! SM121 L1/L3 MoE, and DSpark target-mean capture) WITHOUT mutating any
//! committed sequence state (`window`, `kv_state`, `history`, `DraftSeq::means`).
//! Once the target head picks the accepted path `path[0..L]`, [`Layer::commit_tree`]
//! commits strictly that path's window keys, compressed keys, open carry, Engram
//! history, and DSpark means so subsequent steps are bit-identical to serial decode.

use anyhow::{Context, Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::super::cache_recipe::WINDOW;
use super::super::engram::ENGRAM_ROWS;
use super::super::engram_table::ENGRAM_DEAD;
use super::super::hc;
use super::super::ops::{self, HEAD_DIM, Turn};
use super::super::profile;
use super::super::state::SeqState;
use super::Layer;
use crate::layer::{ForwardContext, LayerState};
use crate::speculative::draft_tree::{DraftTree, MAX_ROWS as TREE_MAX_ROWS};

/// Byte offsets of tree metadata staged once per step in `sc.multi_meta` slot `(0, 0)`.
pub(super) const OFF_DEPTHS: usize = 0; // 16 * 4 = 64 B
pub(super) const OFF_PATH_TABLE: usize = 64; // 16 * 16 * 4 = 1024 B
pub(super) const OFF_R2_SLOTS: usize = 1088; // 16 * 16 * 4 = 1024 B
pub(super) const OFF_R2_MASK: usize = 2112; // 16 * 4 = 64 B
pub(super) const OFF_R1_SLOTS: usize = 2176; // 16 * 16 * 4 = 1024 B
pub(super) const OFF_R1_MASK: usize = 3200; // 16 * 4 = 64 B
pub(super) const OFF_SCALARS: usize = 3264; // 5 * 4 = 20 B [pos, swa_floor, r2_pfx, r1_pfx, r2_tg]
const META_TOTAL: usize = 3284;

/// Precomputed per-step plan for one DeepSeek-V4.1 tree verify forward + commit.
#[derive(Clone, Debug)]
pub(crate) struct Dsv41TreePlan {
    pub(crate) rows: usize,
    pub(crate) position: usize,
    pub(crate) tokens: Vec<u32>,
    pub(crate) depths: [u32; TREE_MAX_ROWS],
    pub(crate) step_positions: [u32; TREE_MAX_ROWS],
    pub(crate) path_table: [u32; TREE_MAX_ROWS * TREE_MAX_ROWS],
    pub(crate) paths: Vec<Vec<usize>>,
    /// `ratio = 2` prefix groups (`position / 2`) and completed tree groups:
    /// `(partner_row_or_none_for_carry, node_row, even_group_pos)`.
    pub(crate) r2_prefix: usize,
    pub(crate) r2_groups: Vec<(Option<usize>, usize, usize)>,
    pub(crate) r2_row_to_gslot: [Option<usize>; TREE_MAX_ROWS],
    pub(crate) r2_row_tg_slots: [i32; TREE_MAX_ROWS * TREE_MAX_ROWS],
    pub(crate) r2_row_tg_mask: [u32; TREE_MAX_ROWS],
    /// `ratio = 1` prefix groups (`position`); row `r` writes slot `position + r`.
    pub(crate) r1_prefix: usize,
    pub(crate) r1_row_tg_slots: [i32; TREE_MAX_ROWS * TREE_MAX_ROWS],
    pub(crate) r1_row_tg_mask: [u32; TREE_MAX_ROWS],
}

impl Dsv41TreePlan {
    pub(crate) fn build(tree: &DraftTree, position: usize) -> Result<Self> {
        tree.validate()?;
        let rows = tree.rows();
        ensure!(
            (2..=TREE_MAX_ROWS).contains(&rows),
            "dsv41 tree verify: rows={rows} not in 2..={TREE_MAX_ROWS}"
        );
        let mut depths = [0u32; TREE_MAX_ROWS];
        let mut step_positions = [0u32; TREE_MAX_ROWS];
        let mut path_table = [0u32; TREE_MAX_ROWS * TREE_MAX_ROWS];
        let mut paths = Vec::with_capacity(rows);
        for r in 0..rows {
            let d = tree.depth[r] as usize;
            depths[r] = d as u32;
            step_positions[r] = (position + d) as u32;
            let p = tree.path_to(r);
            for (di, &anc) in p.iter().enumerate() {
                path_table[r * TREE_MAX_ROWS + di] = anc as u32;
            }
            paths.push(p);
        }

        // Ratio = 2: every odd-positioned node completes 1 compressed pair
        // `(position + depth - 1, position + depth)` with either `carry` (if depth == 0)
        // or its unique parent node `parent[r]` (if depth >= 1).
        let r2_prefix = position / 2;
        let mut r2_groups = Vec::new();
        let mut r2_row_to_gslot = [None; TREE_MAX_ROWS];
        for r in 0..rows {
            let p_r = position + tree.depth[r] as usize;
            if p_r % 2 == 1 {
                let partner = if tree.depth[r] == 0 {
                    None
                } else {
                    Some(tree.parent[r] as usize)
                };
                let gslot = r2_groups.len();
                r2_row_to_gslot[r] = Some(gslot);
                r2_groups.push((partner, r, p_r - 1));
            }
        }
        let mut r2_row_tg_slots = [-1i32; TREE_MAX_ROWS * TREE_MAX_ROWS];
        let mut r2_row_tg_mask = [0u32; TREE_MAX_ROWS];
        let mut r1_row_tg_slots = [-1i32; TREE_MAX_ROWS * TREE_MAX_ROWS];
        let mut r1_row_tg_mask = [0u32; TREE_MAX_ROWS];
        let r1_prefix = position;
        for r in 0..rows {
            let mut r2_c = 0usize;
            for (ci, &anc) in paths[r].iter().enumerate() {
                r1_row_tg_slots[r * TREE_MAX_ROWS + ci] = (r1_prefix + anc) as i32;
                r1_row_tg_mask[r] |= 1u32 << anc;
                if let Some(gs) = r2_row_to_gslot[anc] {
                    r2_row_tg_slots[r * TREE_MAX_ROWS + r2_c] = (r2_prefix + gs) as i32;
                    r2_row_tg_mask[r] |= 1u32 << gs;
                    r2_c += 1;
                }
            }
        }
        Ok(Self {
            rows,
            position,
            tokens: tree.tokens.clone(),
            depths,
            step_positions,
            path_table,
            paths,
            r2_prefix,
            r2_groups,
            r2_row_to_gslot,
            r2_row_tg_slots,
            r2_row_tg_mask,
            r1_prefix,
            r1_row_tg_slots,
            r1_row_tg_mask,
        })
    }

    fn meta_bytes(&self, swa_floor: usize) -> Vec<u8> {
        let mut buf = Vec::with_capacity(META_TOTAL);
        for &v in &self.depths {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.path_table {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.r2_row_tg_slots {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.r2_row_tg_mask {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.r1_row_tg_slots {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.r1_row_tg_mask {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for v in [
            self.position as u32,
            swa_floor as u32,
            self.r2_prefix as u32,
            self.r1_prefix as u32,
            self.r2_groups.len() as u32,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        debug_assert_eq!(buf.len(), META_TOTAL);
        buf
    }
}

impl Layer {
    /// Stage tree positions and metadata once per step (call on layer 0 before looping).
    pub(crate) fn stage_tree_meta(
        &self,
        gpu: &dyn GpuBackend,
        plan: &Dsv41TreePlan,
        swa_floor: usize,
        stream: u64,
    ) -> Result<DevicePtr> {
        let sc = &self.block.shared.scratch;
        let mut pos_bytes = [0u8; TREE_MAX_ROWS * 4];
        for r in 0..plan.rows {
            pos_bytes[r * 4..r * 4 + 4].copy_from_slice(&plan.step_positions[r].to_le_bytes());
        }
        gpu.copy_h2d_async(&pos_bytes[..plan.rows * 4], sc.step_positions, stream)?;
        let bytes = plan.meta_bytes(swa_floor);
        sc.stage_multi_meta(gpu, 47, 0, &bytes, stream)
    }

    /// Stage accepted pre-order row indices `path[0..L]` into `sc.step_positions`.
    pub(crate) fn stage_tree_commit_path(
        &self,
        gpu: &dyn GpuBackend,
        path: &[usize],
        stream: u64,
    ) -> Result<DevicePtr> {
        ensure!(
            !path.is_empty() && path.len() <= TREE_MAX_ROWS,
            "dsv41 commit_tree: path len {} out of 1..={TREE_MAX_ROWS}",
            path.len()
        );
        let mut bytes = [0u8; TREE_MAX_ROWS * 4];
        for (i, &r) in path.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&(r as u32).to_le_bytes());
        }
        let dst = self.block.shared.scratch.step_positions;
        gpu.copy_h2d_async(&bytes[..path.len() * 4], dst, stream)?;
        Ok(dst)
    }

    pub(super) fn compress_token_id(&self, token_map: &[u32], token: u32) -> Result<u32> {
        let img = self.block.shared.shape.image_token_id;
        if img != 0 && token == img {
            return Ok(ENGRAM_DEAD);
        }
        token_map
            .get(token as usize)
            .copied()
            .with_context(|| format!("dsv41 tree: token {token} outside Engram map"))
    }

    fn tree_engram_ids(
        &self,
        table: &super::super::engram_table::EngramTable,
        token_map: &[u32],
        state: &SeqState,
        plan: &Dsv41TreePlan,
    ) -> Result<Vec<Vec<u64>>> {
        let reach = table.hash.reach();
        let pos = plan.position;
        ensure!(
            state.history.len() >= pos,
            "dsv41 tree Engram: history len {} < pos {pos}",
            state.history.len()
        );
        let mut out = Vec::with_capacity(plan.rows);
        for r in 0..plan.rows {
            let p = &plan.paths[r];
            let total_len = pos + p.len();
            let from = total_len.saturating_sub(reach);
            let mut win = Vec::with_capacity(total_len - from);
            for at in from..total_len {
                if at < pos {
                    win.push(state.history[at]);
                } else {
                    let node = p[at - pos];
                    win.push(self.compress_token_id(token_map, plan.tokens[node])?);
                }
            }
            out.push(table.hash.rows(&win));
        }
        Ok(out)
    }

    /// Run one DeepSeek-V4.1 layer over a pre-order speculative tree (`2..=16` rows).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_tree(
        &self,
        hidden: DevicePtr,
        plan: &Dsv41TreePlan,
        meta_dev: DevicePtr,
        defer_expand: bool,
        state: &mut dyn LayerState,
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
            .as_any_mut()
            .downcast_mut::<SeqState>()
            .context("deepseek_v41 tree: layer state mismatch")?;
        let rows = plan.rows;
        let streams = ctx.buffers.hc_streams();
        let pre = ctx.buffers.hc_post();
        let comm = ctx.comm.filter(|_| ctx.config.ep_world_size > 1);

        if self.first {
            let mut h = shared.handoff.lock().expect("handoff");
            h.flag_base = usize::MAX;
            h.pending_expand = None;
            drop(h);
            profile::pass_begins();
            hc::start(gpu, &k.hc, &s.hc, hidden, streams, pre, rows, stream)?;
        }
        if let Some(ahead) = &self.ahead {
            for table in &ahead.tables {
                let all_ids = self.tree_engram_ids(table, &ahead.token_map, state, plan)?;
                let flat: Vec<u64> = all_ids
                    .into_iter()
                    .flat_map(|row_ids| row_ids[ahead.columns.clone()].to_vec())
                    .collect();
                ahead.prefetcher.ask(table, flat);
            }
        }
        if self.lookup.is_some() || self.target.is_some() {
            self.block.flush_pending_expand(gpu, stream)?;
        }
        if let Some(lookup) = &self.lookup {
            let ids = self.tree_engram_ids(&lookup.table, &lookup.token_map, state, plan)?;
            let (held, per) = (lookup.engram.columns(), lookup.engram.per_part());
            ensure!(rows <= ENGRAM_ROWS, "dsv41 tree rows {rows} > ENGRAM_ROWS");
            let found = lookup.table.find(gpu, &ids, held, per, stream)?;
            let ev = lookup.table.read_done_event();
            lookup.engram.apply_with_event(
                gpu,
                &sc.gemm,
                found.rows,
                found.scales,
                found.row_slots,
                found.scale_slots,
                streams,
                ctx.token_ids,
                rows,
                comm,
                Some(ev),
                stream,
            )?;
            lookup.table.defer_done();
        }
        if let Some(target) = &self.target {
            target.take_tree(gpu, s, streams, rows, state, stream)?;
        }

        // Defensive restore of any pending linear rollback before reading window.
        state.restore_window(gpu, k.cache.window_restore, stream)?;

        let async_hc = self.block.can_async_hc(rows, None);
        if async_hc {
            let before = shared
                .handoff
                .lock()
                .expect("handoff")
                .pending_expand
                .take()
                .map(|p| self.block.moe_parts(p.rows));
            self.block
                .site_prep_mx(gpu, before, rows, streams, pre, w.attn.norm, stream)?;
        } else {
            self.block.flush_pending_expand(gpu, stream)?;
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
            .context("dsv41 tree: L1 weights required")?;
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
            if w.indexer.is_some() {
                sc.q_low_normed
            } else {
                DevicePtr::NULL
            },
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
        // Unroll window WITHOUT mutating `state.window`; save new tree keys in `kept_window`.
        KernelLaunch::new(gpu, k.cache.window_unroll_tree)
            .grid([(WINDOW * HEAD_DIM / 8).div_ceil(256) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(state.window)
            .arg_ptr(sc.chunk_keys)
            .arg_ptr(state.kept_window)
            .arg_ptr(sc.step_positions)
            .arg_u32(rows as u32)
            .launch(stream)?;

        // Compressor (`layers 2, 8, 14` ratio=2; `layer 20` ratio=1) without mutating carry.
        if w.compressor.is_some() {
            self.compress_tree(gpu, state, plan, stream)?;
        }

        // Compressed keys + optional tree indexer (`visible > topk`).
        let (compressed, table, keys, _prefix_groups, tg_slots_ptr) = if self.block.ratio == 0 {
            (
                DevicePtr::NULL,
                DevicePtr::NULL,
                WINDOW,
                0usize,
                DevicePtr::NULL,
            )
        } else {
            self.resolve_compressed_tree(gpu, l1, state, plan, meta_dev, comm, stream)?
        };
        let is_r1 = u32::from(self.block.ratio == 1);
        let tg_mask_ptr = if self.block.ratio == 0 {
            DevicePtr::NULL
        } else if self.block.ratio == 1 {
            meta_dev.offset(OFF_R1_MASK)
        } else {
            meta_dev.offset(OFF_R2_MASK)
        };

        // Build causal tree attention index `sc.idx [rows, keys]`.
        KernelLaunch::new(gpu, k.index.attn_index_tree)
            .grid([div_ceil((rows * keys) as u32, 256), 1, 1])
            .block([256, 1, 1])
            .arg_ptr(table)
            .arg_ptr(sc.idx)
            .arg_ptr(meta_dev.offset(OFF_DEPTHS))
            .arg_ptr(meta_dev.offset(OFF_PATH_TABLE))
            .arg_ptr(tg_slots_ptr)
            .arg_ptr(tg_mask_ptr)
            .arg_ptr(meta_dev.offset(OFF_SCALARS))
            .arg_u32(keys as u32)
            .arg_u32(s.index_topk as u32)
            .arg_u32(rows as u32)
            .arg_u32(is_r1)
            .arg_u32(TREE_MAX_ROWS as u32)
            .launch(stream)?;

        self.block.attend_keys(
            gpu,
            rows,
            window,
            compressed,
            keys,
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
            if deferred {
                shared.handoff.lock().expect("handoff").pending_expand =
                    Some(super::super::state::PendingExpand {
                        rows,
                        streams,
                        own: None,
                    });
            }
        } else {
            self.block
                .finish(gpu, rows, streams, pre, None, comm, None, stream)?;
        }
        if self.last {
            self.block.join_l2pf_bg(gpu, stream)?;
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
