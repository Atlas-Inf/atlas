// SPDX-License-Identifier: AGPL-3.0-only

//! Hyper-Connection site and deferred sublayer expansion for a DeepSeek-V4.1 block.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::block::Block;
use super::cache_recipe::WINDOW;
use super::gemm::GEMM_ROWS;
use super::hc::{self, HcSite, SiteOut, SublayerParts};
use super::l3::L3_WIDE_L1_MAX_M;
use super::moe_grouped;
use super::ops::HEAD_DIM;
use super::owned::Owned;
use super::parts::PARTS;
use super::profile;
use super::state::{KEPT_ROWS, SeqState};
use crate::layers::ops::mx_lt_inner_pad;

impl Block {
    /// Compatibility wrapper for callers (`block_draft`, `block_multi_seq`,
    /// `block_multi_rows`, `layer_graph`) that read BF16 `sc.normed` / `sc.quantized`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn site(
        &self,
        gpu: &dyn GpuBackend,
        weights: &HcSite,
        before: Option<SublayerParts>,
        rows: usize,
        streams: DevicePtr,
        pre_in: DevicePtr,
        pre_out: DevicePtr,
        norm_weight: DevicePtr,
        own: Option<Owned>,
        stream: u64,
    ) -> Result<()> {
        self.site_for(
            gpu,
            weights,
            before.is_some(),
            false,
            before,
            rows,
            streams,
            pre_in,
            pre_out,
            norm_weight,
            own,
            stream,
        )?;
        Ok(())
    }

    /// One Hyper-Connection site of `rows` tokens (`hc::site`). When
    /// `allow_fuse_mx` is true and `site_rows` runs, emits MXFP8 operands
    /// directly (skipping `quantized` and dead `normed` writes) and returns `true`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn site_for(
        &self,
        gpu: &dyn GpuBackend,
        weights: &HcSite,
        is_ffn: bool,
        allow_fuse_mx: bool,
        before: Option<SublayerParts>,
        rows: usize,
        streams: DevicePtr,
        pre_in: DevicePtr,
        pre_out: DevicePtr,
        norm_weight: DevicePtr,
        own: Option<Owned>,
        stream: u64,
    ) -> Result<bool> {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
        );
        let total_rows = rows;
        let (at, rows) = own.map_or((0, rows), |own| (own.first, own.count));
        if rows == 0 {
            return Ok(false);
        }
        let (row, mix) = (at * s.hidden * 2, at * s.hc.copies * 4);
        let (streams, pre_in, pre_out) = (
            streams.offset(row * s.hc.copies),
            pre_in.offset(mix),
            pre_out.offset(mix),
        );
        let (post, comb) = (sc.post.offset(mix), sc.comb.offset(mix * s.hc.copies));
        let before = before.map(|b| SublayerParts {
            parts: if b.rows == 0 {
                b.parts
            } else {
                b.parts.offset(row / PARTS)
            },
            rows: b.rows,
        });
        let split = self
            .gemm
            .as_ref()
            .filter(|_| rows >= GEMM_ROWS)
            .map(|g| g.hc[usize::from(is_ffn)]);
        let fast_rows = s.hc.copies == 4
            && s.hc.hidden.is_multiple_of(32)
            && (s.hc.hidden / 8) <= 640
            && (s.hc.hidden / 8).is_multiple_of(32);
        let site_mx = if allow_fuse_mx && split.is_some() && fast_rows {
            if !is_ffn {
                let use_gemm = own.is_some()
                    || total_rows > L3_WIDE_L1_MAX_M
                    || self.l1_for(total_rows).is_none();
                use_gemm.then(|| {
                    let (q, sf) = sc.gemm.act_ptrs();
                    (q, sf, DevicePtr::NULL, mx_lt_inner_pad(s.hidden))
                })
            } else {
                let l3_small = own.is_none()
                    && (self.can_moe_l3(total_rows) || self.can_moe_l3_wide(total_rows));
                let has_l3 = self
                    .shared
                    .held
                    .range()
                    .all(|p| self.weights.moe.experts[p].is_some_and(|sl| sl.l3));
                sc.expert_gemm
                    .as_ref()
                    .filter(|big| {
                        !l3_small
                            && total_rows >= big.from
                            && (has_l3 || total_rows > moe_grouped::DEVICE_ROWS)
                    })
                    .map(|big| {
                        let (c, sf) = big.input();
                        (
                            c.offset(at * s.hidden),
                            DevicePtr::NULL,
                            sf.offset(at * s.hidden / 32),
                            0,
                        )
                    })
            }
        } else {
            None
        };
        let fused_mx = site_mx.is_some();
        let need_collapsed =
            split.is_none() || !fast_rows || (!is_ffn && self.weights.compressor.is_some());
        let need_normed = is_ffn
            || !fused_mx
            || self.weights.compressor.is_some()
            || self.weights.indexer.is_some();
        let out = SiteOut {
            collapsed: if need_collapsed {
                sc.x.offset(row)
            } else {
                DevicePtr::NULL
            },
            normed: if need_normed {
                sc.normed.offset(row)
            } else {
                DevicePtr::NULL
            },
            quantized: if fused_mx {
                DevicePtr::NULL
            } else {
                sc.quantized.offset(row)
            },
            partials: sc.hc_partials,
        };
        profile::stage(gpu, stream, "site", || match split {
            Some(split) if s.hc.copies == 4 && s.hc.hidden.is_multiple_of(64) => {
                // `sc.x` is unused whenever `out.collapsed` is null (all non-compressor
                // prefill layers and FFN sites), giving full 96-CTA (2 blocks/SM) scratch
                // instead of `sc.hc_sums`'s 57-CTA (48+9 wave tail) cap.
                let (x_scratch, x_scratch_bytes) = (sc.x, sc.rows * s.hc.hidden * 2);
                hc::site_rows_fused(
                    gpu,
                    &k.hc,
                    &s.hc,
                    weights,
                    split,
                    before,
                    streams,
                    pre_in,
                    pre_out,
                    post,
                    comb,
                    norm_weight,
                    out,
                    x_scratch,
                    x_scratch_bytes,
                    site_mx,
                    rows,
                    stream,
                )
            }
            Some(split) => hc::site_rows(
                gpu,
                &k.hc,
                &s.hc,
                weights,
                split,
                before,
                streams,
                pre_in,
                pre_out,
                post,
                comb,
                norm_weight,
                out,
                sc.hc_sums,
                site_mx,
                rows,
                stream,
            ),
            None => {
                let mx_out = (own.is_none() && self.l1_for(rows).is_some())
                    .then_some((sc.l3.act_q, sc.l3.act_sf));
                hc::site_mx(
                    gpu,
                    &k.hc,
                    &s.hc,
                    weights,
                    before,
                    streams,
                    pre_in,
                    pre_out,
                    post,
                    comb,
                    norm_weight,
                    out,
                    mx_out,
                    rows,
                    stream,
                )
            }
        })?;
        Ok(fused_mx)
    }

    pub(super) fn flush_pending_expand(&self, gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
        let pending = self
            .shared
            .handoff
            .lock()
            .expect("handoff")
            .pending_expand
            .take();
        if let Some(p) = pending {
            self.run_expand_parts(gpu, p.rows, p.streams, p.own, stream)?;
        }
        Ok(())
    }

    pub(super) fn run_expand_parts(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        streams: DevicePtr,
        own: Option<Owned>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
        );
        let (at, kept) = own.map_or((0, rows), |own| (own.first, own.count));
        if kept == 0 {
            return Ok(());
        }
        let (row, mix) = (at * s.hidden * 2, at * s.hc.copies * 4);
        let parts = self.moe_parts(rows);
        profile::stage(gpu, stream, "expand", || {
            hc::expand_parts(
                gpu,
                k.hc.expand_parts,
                &s.hc,
                SublayerParts {
                    parts: parts.parts.offset(row / PARTS),
                    rows: parts.rows,
                },
                streams.offset(row * s.hc.copies),
                sc.post.offset(mix),
                sc.comb.offset(mix * s.hc.copies),
                kept,
                stream,
            )
        })
    }

    /// Launch multi-sequence attention (Split-K Flash-Decoding for `r_total <= 24`
    /// with optional fused MXFP8 quant for `wo_a`, or single-launch `attn_batch_multi`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_multi_attn(
        &self,
        gpu: &dyn GpuBackend,
        r_total: usize,
        max_keys: usize,
        ka_dev: DevicePtr,
        kb_dev: DevicePtr,
        rk_dev: DevicePtr,
        pos_dev: DevicePtr,
        fuse_mx: bool,
        q_tail: Option<(DevicePtr, usize)>,
        stream: u64,
    ) -> Result<bool> {
        let (s, k, sc, w, held) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights,
            self.shared.held,
        );
        let scale = (super::ops::HEAD_DIM as f32).powf(-0.5);
        let use_splitk = held.count == 1 && r_total <= 64 && max_keys > 64;
        if use_splitk {
            let max_splits = if r_total <= 24 {
                5
            } else if r_total <= 40 {
                4
            } else {
                2
            };
            let splits = max_keys.div_ceil(64).min(max_splits) as u32;
            let part = held.first;
            let h_range = held.heads_range(s.heads, s.o_groups, part);
            let heads = h_range.len();
            let (out_q, out_sf) = if fuse_mx {
                (sc.l3.act_q, sc.l3.act_sf)
            } else {
                (DevicePtr::NULL, DevicePtr::NULL)
            };
            if heads == 24 && (q_tail.is_some() || super::ops::h24_enabled()) {
                let q32 = r_total as u32;
                let (qt_ptr, q_local) = q_tail.unwrap_or((DevicePtr::NULL, 24));
                profile::stage(gpu, stream, "attention", || {
                    spark_runtime::kernel_args::KernelLaunch::new(
                        gpu,
                        k.cache.attn_splitk_multi_h24,
                    )
                    .grid([splits, q32, 1])
                    .block([256, 1, 1])
                    .arg_ptr(sc.q)
                    .arg_ptr(qt_ptr)
                    .arg_u32(q_local as u32)
                    .arg_ptr(ka_dev)
                    .arg_ptr(kb_dev)
                    .arg_ptr(sc.idx)
                    .arg_ptr(sc.attn_records)
                    .arg_ptr(rk_dev)
                    .arg_u32(max_keys as u32)
                    .arg_u32(super::cache_recipe::WINDOW as u32)
                    .arg_f32(scale)
                    .arg_ptr(pos_dev)
                    .arg_ptr(self.freqs)
                    .arg_u32(s.rope as u32)
                    .launch(stream)?;
                    spark_runtime::kernel_args::KernelLaunch::new(
                        gpu,
                        k.cache.attn_splitk_combine_h24,
                    )
                    .grid([16, q32, 1])
                    .block([256, 1, 1])
                    .arg_ptr(sc.attn_records)
                    .arg_ptr(w.attn.sink.offset(h_range.start * 4))
                    .arg_ptr(sc.attended)
                    .arg_ptr(out_q)
                    .arg_ptr(out_sf)
                    .arg_u32(splits)
                    .arg_ptr(pos_dev)
                    .arg_ptr(self.freqs)
                    .arg_u32(s.rope as u32)
                    .launch(stream)
                })?;
                return Ok(fuse_mx);
            }
            let groups_attn = (r_total * heads.div_ceil(16)) as u32;
            profile::stage(gpu, stream, "attention", || {
                spark_runtime::kernel_args::KernelLaunch::new(gpu, k.cache.attn_splitk_multi)
                    .grid([splits, groups_attn, 1])
                    .block([256, 1, 1])
                    .arg_ptr(sc.q)
                    .arg_ptr(ka_dev)
                    .arg_ptr(kb_dev)
                    .arg_ptr(sc.idx)
                    .arg_ptr(sc.attn_records)
                    .arg_u32(heads as u32)
                    .arg_ptr(rk_dev)
                    .arg_u32(max_keys as u32)
                    .arg_u32(super::cache_recipe::WINDOW as u32)
                    .arg_f32(scale)
                    .arg_ptr(pos_dev)
                    .arg_ptr(self.freqs)
                    .arg_u32(s.rope as u32)
                    .launch(stream)?;
                spark_runtime::kernel_args::KernelLaunch::new(gpu, k.cache.attn_splitk_combine)
                    .grid([16, groups_attn, 1])
                    .block([256, 1, 1])
                    .arg_ptr(sc.attn_records)
                    .arg_ptr(w.attn.sink.offset(h_range.start * 4))
                    .arg_ptr(sc.attended)
                    .arg_ptr(out_q)
                    .arg_ptr(out_sf)
                    .arg_u32(heads as u32)
                    .arg_u32(splits)
                    .arg_ptr(pos_dev)
                    .arg_ptr(self.freqs)
                    .arg_u32(s.rope as u32)
                    .launch(stream)
            })?;
            return Ok(fuse_mx);
        }
        let base_h = held.held_heads_range(s.heads, s.o_groups).start;
        for part in held.range() {
            let h_range = held.heads_range(s.heads, s.o_groups, part);
            let heads = h_range.len();
            let of_held = (h_range.start - base_h) * sc.rows * super::ops::HEAD_DIM * 2;
            if heads == 24 && (q_tail.is_some() || super::ops::h24_enabled()) {
                let (qt_ptr, q_local) = q_tail.unwrap_or((DevicePtr::NULL, 24));
                profile::stage(gpu, stream, "attention", || {
                    spark_runtime::kernel_args::KernelLaunch::new(
                        gpu,
                        k.cache.attn_batch_multi_h24,
                    )
                    .grid([1, r_total as u32, 1])
                    .block([256, 1, 1])
                    .arg_ptr(sc.q.offset(of_held))
                    .arg_ptr(qt_ptr)
                    .arg_u32(q_local as u32)
                    .arg_ptr(ka_dev)
                    .arg_ptr(kb_dev)
                    .arg_ptr(sc.idx)
                    .arg_ptr(w.attn.sink.offset(h_range.start * 4))
                    .arg_ptr(sc.attended.offset(of_held))
                    .arg_ptr(rk_dev)
                    .arg_u32(max_keys as u32)
                    .arg_u32(super::cache_recipe::WINDOW as u32)
                    .arg_f32(scale)
                    .arg_ptr(pos_dev)
                    .arg_ptr(self.freqs)
                    .arg_u32(s.rope as u32)
                    .launch(stream)
                })?;
                continue;
            }
            let groups_attn = (r_total * heads.div_ceil(16)) as u32;
            profile::stage(gpu, stream, "attention", || {
                spark_runtime::kernel_args::KernelLaunch::new(gpu, k.cache.attn_batch_multi)
                    .grid([1, groups_attn, 1])
                    .block([256, 1, 1])
                    .arg_ptr(sc.q.offset(of_held))
                    .arg_ptr(ka_dev)
                    .arg_ptr(kb_dev)
                    .arg_ptr(sc.idx)
                    .arg_ptr(w.attn.sink.offset(h_range.start * 4))
                    .arg_ptr(sc.attended.offset(of_held))
                    .arg_u32(heads as u32)
                    .arg_ptr(rk_dev)
                    .arg_u32(max_keys as u32)
                    .arg_u32(super::cache_recipe::WINDOW as u32)
                    .arg_f32(scale)
                    .arg_ptr(pos_dev)
                    .arg_ptr(self.freqs)
                    .arg_u32(s.rope as u32)
                    .launch(stream)
            })?;
        }
        Ok(false)
    }

    /// Unroll sliding-window ring keys into `scratch.chunk_keys`.
    pub(super) fn unroll_window(
        &self,
        gpu: &dyn GpuBackend,
        state: &SeqState,
        position: usize,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        let k = &self.shared.kernels.cache;
        let keep = if rows <= KEPT_ROWS { rows } else { 0 };
        KernelLaunch::new(gpu, k.window_unroll)
            .grid([(WINDOW * HEAD_DIM / 8).div_ceil(256) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(state.window)
            .arg_ptr(self.shared.scratch.chunk_keys)
            .arg_ptr(state.kept_window)
            .arg_u32(position as u32)
            .arg_u32(rows as u32)
            .arg_u32(keep as u32)
            .launch(stream)
    }

    /// Fused key copy + window unroll for all `n` sequences in ONE launch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn unroll_windows_multi(
        &self,
        gpu: &dyn GpuBackend,
        states: &mut [&mut SeqState],
        ks: &[usize],
        off: &[usize],
        start_positions: &[usize],
        slot_stride: usize,
        stream: u64,
    ) -> Result<()> {
        let (k, sc, n) = (
            &self.shared.kernels.cache,
            &self.shared.scratch,
            states.len(),
        );
        for i in 0..n {
            states[i].kept =
                (ks[i] > 1 && ks[i] <= KEPT_ROWS).then_some((start_positions[i], ks[i]));
        }
        if !ks.iter().any(|&kr| kr > 1) {
            return Ok(());
        }
        let mut meta = Vec::with_capacity(n * 40);
        meta.extend(states.iter().flat_map(|st| st.window.0.to_le_bytes()));
        let run_off = meta.len();
        meta.extend((0..n).flat_map(|i| {
            sc.chunk_keys
                .offset(i * slot_stride * HEAD_DIM * 2)
                .0
                .to_le_bytes()
        }));
        let kept_off = meta.len();
        meta.extend(states.iter().flat_map(|st| st.kept_window.0.to_le_bytes()));
        let ro_off = meta.len();
        meta.extend(off[..n].iter().flat_map(|&r0| (r0 as u32).to_le_bytes()));
        let pos_off = meta.len();
        meta.extend(
            start_positions
                .iter()
                .flat_map(|&p| (p as u32).to_le_bytes()),
        );
        let kr_off = meta.len();
        meta.extend(ks.iter().flat_map(|&kr| (kr as u32).to_le_bytes()));
        let kp_off = meta.len();
        meta.extend(
            ks.iter()
                .flat_map(|&kr| (if kr <= KEPT_ROWS { kr } else { 0 } as u32).to_le_bytes()),
        );
        let m = sc.stage_multi_meta(gpu, self.index, 1, &meta, stream)?;
        KernelLaunch::new(gpu, k.window_unroll_multi)
            .grid([(WINDOW * HEAD_DIM / 8).div_ceil(256) as u32, n as u32, 1])
            .block([256, 1, 1])
            .arg_ptr(m)
            .arg_ptr(m.offset(run_off))
            .arg_ptr(m.offset(kept_off))
            .arg_ptr(sc.key)
            .arg_ptr(m.offset(ro_off))
            .arg_ptr(m.offset(pos_off))
            .arg_ptr(m.offset(kr_off))
            .arg_ptr(m.offset(kp_off))
            .launch(stream)
    }
}
