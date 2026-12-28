// SPDX-License-Identifier: AGPL-3.0-only

//! The compressor of a DeepSeek-V4.1 key source over a batch of rows: the
//! keys, and the index keys, of the groups the batch completes.

use anyhow::{Context, Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::Block;
use super::cache_recipe::{group_position, window_slot};
use super::hc;
use super::index::INDEX_DIM;
use super::moe;
use super::ops::{self, FP4_KV_BYTES, HEAD_DIM, IK_DATA_BYTES, IK_SCALE_BYTES};
use super::owned::{self, Owned};
use super::profile;
use super::shape::MAX_RATIO;
use super::side;
use super::state::{KEPT_ROWS, SeqState};
use super::weights::IndexKeyWeights;

impl Block {
    /// CED encoder-decoder split (layer 20): collapse + norm `streams` and
    /// populate `state.compressed` (`keys` and `index_keys`) for all `rows` of
    /// a prefill chunk without running attention or MoE. Uses the exact same
    /// `Owned` row partition left by the previous encoder layer.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_ced_kv_prefix(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        streams: DevicePtr,
        pre: DevicePtr,
        state: &mut SeqState,
        position: usize,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights,
        );
        let (at, kept) = own.map_or((0, rows), |o| (o.first, o.count));
        if kept > 0 {
            let (row_b, mix_b) = (at * s.hidden * 2, at * s.hc.copies * 4);
            let x = sc.x.offset(row_b);
            let normed = sc.normed.offset(row_b);
            profile::stage(gpu, stream, "site", || {
                hc::collapse(
                    gpu,
                    k.hc.collapse,
                    &s.hc,
                    streams.offset(row_b * s.hc.copies),
                    pre.offset(mix_b),
                    x,
                    kept,
                    stream,
                )?;
                self.norm(gpu, x, w.attn.norm, normed, kept, s.hidden, stream)
            })?;
        }
        profile::stage(gpu, stream, "compress and choose", || {
            if self.ratio == 1
                && let Some(o) = own
            {
                let held = state
                    .compressed
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("CED split layer has no compressed keys"))?;
                held.reserve(gpu, position + o.each * self.shared.held.total, stream)?;
                if o.count > 0 {
                    self.compress_from(gpu, state, o.first, position + o.first, o.count, stream)?;
                }
                let held = state.compressed.as_ref().expect("compressed keys");
                let (h, recv) = (self.shared.held, sc.gather_recv);
                owned::gather_rows(
                    gpu,
                    comm,
                    h,
                    o,
                    held.keys_fp4.offset(position * FP4_KV_BYTES),
                    recv,
                    FP4_KV_BYTES,
                    stream,
                )?;
                owned::gather_rows(
                    gpu,
                    comm,
                    h,
                    o,
                    held.index_keys_data.offset(position * IK_DATA_BYTES),
                    recv,
                    IK_DATA_BYTES,
                    stream,
                )?;
                owned::gather_rows(
                    gpu,
                    comm,
                    h,
                    o,
                    held.index_keys_scales.offset(position * IK_SCALE_BYTES),
                    recv,
                    IK_SCALE_BYTES,
                    stream,
                )
            } else {
                if let Some(o) = own {
                    owned::gather_rows(
                        gpu,
                        comm,
                        self.shared.held,
                        o,
                        sc.normed,
                        sc.gather_recv,
                        s.hidden * 2,
                        stream,
                    )?;
                }
                self.compress(gpu, state, position, rows, stream)
            }
        })
    }

    /// The compressor over `rows` tokens from `position`, whose attention
    /// inputs are `scratch.normed`: project each, pool every group the batch
    /// completes into its key and, on a layer that makes them, its index
    /// key; and keep the tokens of a group it leaves open.
    pub(super) fn compress(
        &self,
        gpu: &dyn GpuBackend,
        state: &mut SeqState,
        position: usize,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        self.compress_from(gpu, state, 0, position, rows, stream)
    }

    pub(super) fn compress_from(
        &self,
        gpu: &dyn GpuBackend,
        state: &mut SeqState,
        row_base: usize,
        position: usize,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        self.compress_from_precomputed(gpu, state, row_base, position, rows, None, stream)
    }

    /// Batched `dsv41_attn_front_multi` across all `r_total` rows of `states`
    /// in ONE launch (eliminating `n - 1` serial front launches per layer).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn front_multi_rows(
        &self,
        gpu: &dyn GpuBackend,
        states: &mut [&mut SeqState],
        ks: &[usize],
        off: &[usize],
        start_positions: &[usize],
        r_total: usize,
        use_l1: bool,
        stream: u64,
    ) -> Result<DevicePtr> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights,
        );
        ensure!(
            r_total <= 128 && s.q_rank.is_multiple_of(64) && s.q_rank <= 2048,
            "dsv41_attn_front_multi: r_total={r_total} q_rank={}",
            s.q_rank
        );
        let mut slot_ptrs = Vec::with_capacity(r_total);
        let mut row_pos = Vec::with_capacity(r_total);
        for i in 0..states.len() {
            let (k_rows, row0, pos) = (ks[i], off[i], start_positions[i]);
            states[i].restore_window(gpu, k.cache.window_restore, stream)?;
            self.at(pos + k_rows - 1)?;
            for r in 0..k_rows {
                let slot = if k_rows == 1 {
                    states[i].window.offset(window_slot(pos) * HEAD_DIM * 2)
                } else {
                    sc.key.offset((row0 + r) * HEAD_DIM * 2)
                };
                slot_ptrs.push(slot.0);
                row_pos.push((pos + r) as u32);
            }
        }
        let mut meta = Vec::with_capacity(r_total * 12);
        for &p in &slot_ptrs {
            meta.extend_from_slice(&p.to_le_bytes());
        }
        let pos_off = meta.len();
        for &rp in &row_pos {
            meta.extend_from_slice(&rp.to_le_bytes());
        }
        let m = sc.stage_multi_meta(gpu, self.index, 0, &meta, stream)?;
        let (q_codes, q_scales) = if use_l1 {
            (sc.l3.act_q, sc.l3.act_sf)
        } else {
            (DevicePtr::NULL, DevicePtr::NULL)
        };
        let skip_q_bf16 = use_l1
            && (w.indexer.is_none()
                || (r_total < super::gemm::GEMM_ROWS
                    && self
                        .l1_for(r_total)
                        .is_some_and(|l1| l1.index_wq_b.is_some())));
        spark_runtime::kernel_args::KernelLaunch::new(gpu, k.cache.front_multi)
            .grid([r_total as u32, 1, 1])
            .block([1024, 1, 1])
            .arg_ptr(sc.q_low)
            .arg_ptr(w.attn.q_norm)
            .arg_ptr(if skip_q_bf16 {
                DevicePtr::NULL
            } else {
                sc.q_low_normed
            })
            .arg_ptr(sc.key)
            .arg_ptr(w.attn.kv_norm)
            .arg_ptr(m)
            .arg_ptr(m.offset(pos_off))
            .arg_ptr(self.freqs)
            .arg_u32(s.q_rank as u32)
            .arg_u32(s.rope as u32)
            .arg_f32(s.norm_eps)
            .arg_ptr(q_codes)
            .arg_ptr(q_scales)
            .launch(stream)?;
        Ok(m.offset(pos_off))
    }

    /// Precompute compressor `wkv` (and optional `wgate`) FP32 projections ONCE
    /// across all `r_total` rows into `sc.shared_out` (unused during attention),
    /// eliminating `n - 1` redundant 10.5 MB weight sweeps per compressor layer!
    pub(super) fn precompute_compress_multi(
        &self,
        gpu: &dyn GpuBackend,
        r_total: usize,
        stream: u64,
    ) -> Result<Option<(DevicePtr, Option<DevicePtr>)>> {
        let Some(w) = self.weights.compressor.as_ref() else {
            return Ok(None);
        };
        let (s, sc) = (&self.shared.shape, &self.shared.scratch);
        let kv_bytes = r_total * HEAD_DIM * 4;
        let held_heads = self
            .shared
            .held
            .held_heads_range(s.heads, s.o_groups)
            .len();
        let q_live_end = sc.q.0 + (r_total * held_heads * HEAD_DIM * 2) as u64;
        if 2 * kv_bytes > sc.rows * s.hidden * 2
            || (sc.shared_out.0 >= sc.q.0 && sc.shared_out.0 < q_live_end)
        {
            return Ok(None);
        }
        let kv_buf = sc.shared_out;
        self.project_f32(
            gpu, sc.normed, w.wkv, kv_buf, r_total, HEAD_DIM, s.hidden, stream,
        )?;
        let gate_buf = match w.wgate {
            Some(wg) => {
                let buf = kv_buf.offset(kv_bytes);
                self.project_f32(gpu, sc.normed, wg, buf, r_total, HEAD_DIM, s.hidden, stream)?;
                Some(buf)
            }
            None => None,
        };
        Ok(Some((kv_buf, gate_buf)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn compress_from_precomputed(
        &self,
        gpu: &dyn GpuBackend,
        state: &mut SeqState,
        row_base: usize,
        position: usize,
        rows: usize,
        precomputed: Option<(DevicePtr, Option<DevicePtr>)>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
        );
        let w = self
            .weights
            .compressor
            .as_ref()
            .context("a source layer has a compressor")?;
        let held = state
            .compressed
            .as_mut()
            .context("a source layer holds compressed keys")?;
        // Tokens of a group the batch before left open come first.
        let (ratio, token) = (w.ratio, HEAD_DIM * 4);
        ensure!(
            ratio <= MAX_RATIO && rows <= sc.rows,
            "layer {}: {rows} rows at {ratio} tokens a key",
            self.index
        );
        let carried = position % ratio;
        let (first, groups) = (position / ratio, (carried + rows) / ratio);
        let open = carried + rows - groups * ratio;
        held.reserve(gpu, first + groups, stream)?;
        let held = &*held;
        let projections = [
            (
                Some(w.wkv),
                precomputed.map(|(kv, _)| kv),
                held.kv_state,
                sc.pool_kv,
                held.kept_kv,
            ),
            (
                w.wgate,
                precomputed.and_then(|(_, g)| g),
                held.score_state,
                sc.pool_score,
                held.kept_score,
            ),
        ];
        for (weights, pre_buf, kept, pool, saved) in projections {
            let Some(weights) = weights else { continue };
            if carried > 0 {
                gpu.copy_d2d_async(kept, pool, carried * token, stream)?;
            }
            if let Some(src) = pre_buf {
                gpu.copy_d2d_async(
                    src.offset(row_base * token),
                    pool.offset(carried * token),
                    rows * token,
                    stream,
                )?;
            } else {
                self.project_f32(
                    gpu,
                    sc.normed.offset(row_base * s.hidden * 2),
                    weights,
                    pool.offset(carried * token),
                    rows,
                    HEAD_DIM,
                    s.hidden,
                    stream,
                )?;
            }
            if open > 0 {
                let from = pool.offset(groups * ratio * token);
                gpu.copy_d2d_async(from, kept, open * token, stream)?;
            }
            // A small batch may be a verify whose rows are taken back.
            if rows <= KEPT_ROWS {
                gpu.copy_d2d_async(pool, saved, (carried + rows) * token, stream)?;
            }
        }
        if groups == 0 {
            return Ok(());
        }
        match w.wgate {
            Some(_) => side::compress_pool_groups(
                gpu,
                k.side.compress_pool,
                sc.pool_kv,
                sc.pool_score,
                sc.pooled,
                groups,
                ratio,
                HEAD_DIM,
                stream,
            )?,
            // One token a group: nothing to pool, the projection is the key.
            None => moe::round_bf16(
                gpu,
                k.moe.round_bf16,
                sc.pool_kv,
                sc.pooled,
                groups * HEAD_DIM,
                stream,
            )?,
        }
        // Reuse `sc.pool_kv` (FP32, dead after pooling/rounding) as temporary
        // `[groups, 512]` BF16 latents before packing straight into 288B NVFP4.
        let latents = sc.pool_kv;
        self.norm(gpu, sc.pooled, w.norm, latents, groups, HEAD_DIM, stream)?;
        // A group is turned to its first token's position (`group * ratio`).
        // Avoid per-step pageable H2D copies by indexing precomputed tables.
        let group_positions = if ratio == 1 && first + groups <= sc.max_positions {
            sc.positions.offset(first * 4)
        } else if ratio == 2 && groups == 1 && first * 2 < sc.max_positions {
            sc.positions.offset(first * 2 * 4)
        } else if ratio == 2 && (first + groups) * 2 <= sc.max_positions + 1 {
            sc.even_positions.offset(first * 4)
        } else {
            let at: Vec<u8> = (first..first + groups)
                .flat_map(|group| (group_position(group, ratio) as u32).to_le_bytes())
                .collect();
            gpu.copy_h2d_async(&at, sc.group_positions, stream)?;
            sc.group_positions
        };
        // The index key comes from the key as it is before its rotation.
        if let Some(index) = self.weights.indexer.as_ref().and_then(|i| i.key.as_ref()) {
            let idx_data = held.index_keys_data.offset(first * IK_DATA_BYTES);
            let idx_scales = held.index_keys_scales.offset(first * IK_SCALE_BYTES);
            self.index_keys(
                gpu,
                index,
                latents,
                idx_data,
                idx_scales,
                group_positions,
                groups,
                stream,
            )?;
        }
        ops::rotate(
            gpu,
            k.cache.rotate,
            latents,
            group_positions,
            self.freqs,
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

    /// Pack SoA MXFP4 index keys (`idx_data [groups, 64]`, `idx_scales [groups, 4]`)
    /// from unrotated normed compressed keys `latents` (`[groups, 512]` BF16).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn index_keys(
        &self,
        gpu: &dyn GpuBackend,
        w: &IndexKeyWeights,
        latents: DevicePtr,
        idx_data: DevicePtr,
        idx_scales: DevicePtr,
        group_positions: DevicePtr,
        groups: usize,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
        );
        self.project_f32(
            gpu,
            latents,
            w.wk,
            sc.index_key_f32,
            groups,
            INDEX_DIM,
            HEAD_DIM,
            stream,
        )?;
        moe::round_bf16(
            gpu,
            k.moe.round_bf16,
            sc.index_key_f32,
            sc.index_key,
            groups * INDEX_DIM,
            stream,
        )?;
        // Reuse `sc.index_key_f32` (dead after round_bf16) for normed+rotated BF16.
        let ik_bf16 = sc.index_key_f32;
        self.norm(gpu, sc.index_key, w.norm, ik_bf16, groups, INDEX_DIM, stream)?;
        ops::rotate(
            gpu,
            k.cache.rotate,
            ik_bf16,
            group_positions,
            self.freqs,
            groups,
            1,
            INDEX_DIM,
            s.rope,
            false,
            stream,
        )?;
        ops::pack_ik_mxfp4(
            gpu,
            k.cache.pack_ik_mxfp4,
            ik_bf16,
            idx_data,
            idx_scales,
            groups,
            stream,
        )
    }
}
