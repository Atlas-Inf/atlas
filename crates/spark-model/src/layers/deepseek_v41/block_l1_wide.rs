// SPDX-License-Identifier: AGPL-3.0-only

//! Wide SM121 L3 MoE dispatch (`17 <= rows <= 128`) on [`Block`].

use anyhow::{Context, Result};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::block::Block;
use super::cache_recipe::WINDOW;
use super::hc::{self, SiteOut, SublayerParts};
use super::l3::{self, GemvOutMode, L3_DECODE_MAX_M, L3_WIDE_L1_MAX_M};
use super::ops::HEAD_DIM;
use super::owned::Owned;
use super::parts::{self, PARTS};
use super::profile;
use super::state::{KEPT_ROWS, SeqState};

impl Block {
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
    /// Whether this block can run off-critical-path `hc_mix_fast` + `l2pf`
    /// overlapped with attention and MoE RDMA `all_reduce_bf16`.
    pub(super) fn can_async_hc(&self, rows: usize, own: Option<Owned>) -> bool {
        let s = &self.shared.shape;
        own.is_none()
            && self.l1_for(rows).is_some()
            && self.shared.held.count == 1
            && !l3::exact_f32_reduce()
            && s.hc.copies == 4
            && s.hidden.is_multiple_of(128)
    }

    /// Critical-path HC prep (ZERO `hc_fn` reads): expand + collapse + norm + MXFP8.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn site_prep_mx(
        &self,
        gpu: &dyn GpuBackend,
        before: Option<SublayerParts>,
        rows: usize,
        streams: DevicePtr,
        pre_in: DevicePtr,
        norm_weight: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
        );
        let out = SiteOut {
            collapsed: if s.hidden > 6144 {
                sc.x
            } else {
                DevicePtr::NULL
            },
            normed: sc.normed,
            quantized: sc.quantized,
            partials: sc.hc_partials,
        };
        profile::stage(gpu, stream, "site", || {
            hc::prep_mx(
                gpu,
                &k.hc,
                &s.hc,
                before,
                streams,
                pre_in,
                sc.post,
                sc.comb,
                norm_weight,
                out,
                Some((sc.l3.act_q, sc.l3.act_sf)),
                rows,
                stream,
            )
        })
    }

    /// Overlap attention `all_reduce_bf16` on high-priority `sc.beside.stream`
    /// (slot 0) first, then run `hc::mix_fast` on normal-priority `stream`.
    pub(super) fn overlap_ar_hc_attn(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        streams: DevicePtr,
        comm: Option<&dyn CommBackend>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w, held) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights,
            self.shared.held,
        );
        sc.beside.send(gpu, 0, stream, |bs| {
            parts::all_reduce_bf16(comm, held, sc.attn_out, rows * s.hidden * 2, bs)
        })?;
        hc::mix_fast(
            gpu,
            &k.hc,
            &s.hc,
            &w.hc_attn,
            streams,
            sc.hc_partials,
            sc.site_pre,
            sc.post,
            sc.comb,
            rows,
            stream,
        )
    }

    /// Overlap MoE `all_reduce_bf16` on high-priority `sc.beside.stream` (slot 1)
    /// first, then run `hc::mix_fast` on normal-priority `stream`.
    pub(super) fn overlap_ar_hc_ffn(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        streams: DevicePtr,
        pre_out: DevicePtr,
        comm: Option<&dyn CommBackend>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w, held) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights,
            self.shared.held,
        );
        sc.beside.send(gpu, 1, stream, |bs| {
            parts::all_reduce_bf16(comm, held, sc.moe_out, rows * s.hidden * 2, bs)
        })?;
        hc::mix_fast(
            gpu,
            &k.hc,
            &s.hc,
            &w.hc_ffn,
            streams,
            sc.hc_partials,
            pre_out,
            sc.post,
            sc.comb,
            rows,
            stream,
        )
    }

    /// Overlapped FFN finish: joins `hc_attn` (slot 0), runs fast `site_prep_mx`,
    /// runs MoE with `hc_ffn`+`next_l2pf` hidden inside MoE `all_reduce_bf16`
    /// (slot 1), joins slot 1, and expands `moe_out`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_overlapped(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        streams: DevicePtr,
        pre: DevicePtr,
        token_ids: Option<DevicePtr>,
        comm: Option<&dyn CommBackend>,
        stream: u64,
    ) -> Result<()> {
        self.finish_overlapped_with_defer(gpu, rows, streams, pre, token_ids, comm, false, stream)
    }

    /// Same as [`Self::finish_overlapped`], optionally deferring MoE
    /// `expand_parts` to be fused into the next layer's `site_prep_mx`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_overlapped_with_defer(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        streams: DevicePtr,
        pre: DevicePtr,
        token_ids: Option<DevicePtr>,
        comm: Option<&dyn CommBackend>,
        defer_expand: bool,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights,
        );
        sc.beside.brought(gpu, 0, stream)?;
        self.site_prep_mx(
            gpu,
            Some(self.attention_parts(rows)),
            rows,
            streams,
            sc.site_pre,
            w.moe.norm,
            stream,
        )?;
        self.moe_with_mx_async(
            gpu,
            rows,
            token_ids,
            comm,
            None,
            true,
            Some((streams, pre)),
            stream,
        )?;
        sc.beside.brought(gpu, 1, stream)?;
        if !defer_expand {
            let parts = self.moe_parts(rows);
            profile::stage(gpu, stream, "expand", || {
                hc::expand_parts(
                    gpu,
                    k.hc.expand_parts,
                    &s.hc,
                    parts,
                    streams,
                    sc.post,
                    sc.comb,
                    rows,
                    stream,
                )
            })?;
        }
        Ok(())
    }

    /// Full SM121 L3 MoE decode/verify step (`1 <= rows <= 16`): overlaps
    /// shared expert `w1/w3` on `bg_stream` with router `scores + pick_union`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_l3_step(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        row_token_ids: DevicePtr,
        comm: Option<&dyn CommBackend>,
        pre_quantized: bool,
        async_hc_ffn: Option<(DevicePtr, DevicePtr)>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w, held) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.moe,
            self.shared.held,
        );
        let l1 = self.weights.l1.as_ref();
        // Keep shared expert fused inside `dsv41_moe_up_mx` (blockIdx.y == 0):
        // running it on a separate `bg_stream` caused DRAM/L2 contention at
        // M=1..6 and tail spill past routed experts at M=7..8.
        let overlap_shared = false;
        if overlap_shared {
            let shared = l1
                .and_then(|l| l.shared[held.first])
                .context("held L1 shared expert")?;
            sc.beside.send_bg(gpu, 2, stream, |bg| {
                l3::moe_shared_up_mx(gpu, &k.l3, &sc.l3, shared, rows, s, bg)
            })?;
        }
        let bias_vl = w.bias_vl.unwrap_or(DevicePtr::NULL);
        let gate_l2 = l1.and_then(|l| l.gate_l2);
        profile::stage(gpu, stream, "route", || {
            l3::route_and_union_l3(
                gpu,
                &k.moe,
                &k.l3,
                &sc.l3,
                sc.normed,
                w.gate,
                gate_l2,
                w.bias,
                bias_vl,
                row_token_ids,
                sc.route_scores,
                rows,
                s,
                stream,
            )
        })?;
        self.moe_l3_decode(
            gpu,
            rows,
            comm,
            pre_quantized,
            overlap_shared,
            async_hc_ffn,
            stream,
        )
    }

    /// Whether this block can run the 100% GPU-resident Wide SM121 L3 MoE path
    /// (`17 <= rows <= 128`, zero host sync, single `all_reduce_bf16`).
    pub(super) fn can_moe_l3_wide(&self, rows: usize) -> bool {
        let s = &self.shared.shape;
        let held = self.shared.held;
        super::l3_wide::wide_enabled()
            && !l3::exact_f32_reduce()
            && held.count == 1
            && (L3_DECODE_MAX_M + 1..=super::l3_wide::L3_WIDE_MAX_M).contains(&rows)
            && rows * s.top_k <= super::l3_wide::L3_WIDE_MAX_PAIRS
            && s.experts <= super::l3_wide::L3_WIDE_MAX_EXPERTS
            && self.weights.moe.experts[held.first].is_some_and(|slab| slab.l3)
            && self
                .gemm
                .as_ref()
                .is_some_and(|g| g.shared[held.first].is_some())
    }

    /// Run 100% GPU-resident Wide SM121 L3 MoE (`17 <= rows <= 128`): L1 wide
    /// (for `rows <= 64`) or cuBLASLt shared expert + GPU CSR union +
    /// register-pipelined L3 routed experts + `pairs_sum_parts` + ONE `all_reduce_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_l3_wide(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        comm: Option<&dyn CommBackend>,
        pre_quantized: bool,
        async_hc_ffn: Option<(DevicePtr, DevicePtr)>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.moe,
        );
        let held = self.shared.held;
        let part = held.first;
        let part_rows = s.inter / PARTS;
        let slab = w.experts[part].context("held L3 expert slab")?;
        let began = profile::begin(gpu, stream)?;
        // 1. Quantize normed activations once for L3 routed + L1 shared experts.
        if !pre_quantized {
            l3::act_quant_mx(
                gpu,
                &k.l3,
                sc.normed,
                sc.l3.act_q,
                sc.l3.act_sf,
                rows,
                s.hidden,
                stream,
            )?;
        }
        if rows <= L3_WIDE_L1_MAX_M
            && part_rows == 576
            && let Some(shared_l1) = self.weights.l1.as_ref().and_then(|l1| l1.shared[part])
        {
            super::l3_wide::moe_wide_fused_mx(
                gpu, &k.l3, &sc.l3, &slab, shared_l1, sc.chosen, sc.weights, sc.moe_out, rows, s,
                stream,
            )?;
        } else {
            let gate_up = super::moe_grouped::GateUp {
                base: sc.shared_gate_up,
                up_offset: rows * part_rows,
                row_stride: part_rows,
            };
            let up = sc.shared_gate_up.offset(rows * part_rows * 2);
            if rows <= L3_WIDE_L1_MAX_M
                && let Some([sw1_l1, sw3_l1, sw2_l1]) =
                    self.weights.l1.as_ref().and_then(|l1| l1.shared[part])
            {
                l3::fp8_gemv_two_mx(
                    gpu,
                    &k.l3,
                    sc.l3.act_q,
                    sc.l3.act_sf,
                    (sw1_l1, sc.shared_gate_up, part_rows, part_rows),
                    (sw3_l1, up, part_rows, part_rows),
                    rows,
                    s.hidden,
                    stream,
                )?;
                super::moe_grouped::activate_codes(
                    gpu,
                    &k.moe,
                    gate_up,
                    DevicePtr::NULL,
                    sc.l3.shared_q,
                    sc.l3.shared_sf,
                    rows,
                    part_rows,
                    s.swiglu_limit,
                    stream,
                )?;
                l3::fp8_gemv_mx(
                    gpu,
                    &k.l3,
                    sc.l3.shared_q,
                    sc.l3.shared_sf,
                    sw2_l1,
                    sc.shared_out,
                    rows,
                    s.hidden,
                    part_rows,
                    s.hidden,
                    GemvOutMode::Bf16RowMajor,
                    stream,
                )?;
            } else {
                let [sw1, sw3, sw2] = self
                    .gemm
                    .as_ref()
                    .and_then(|g| g.shared[part].as_ref())
                    .context("held GEMM shared expert")?;
                let act_in =
                    sc.gemm
                        .coded(gpu, sc.l3.act_q, sc.l3.act_sf, rows, s.hidden, stream)?;
                sw1.gemm(act_in, sc.shared_gate_up, rows, stream)?;
                sw3.gemm(act_in, up, rows, stream)?;
                let sh_codes = sc.inner_parts;
                let sh_scales = sh_codes.offset(rows * part_rows);
                super::moe_grouped::activate_codes(
                    gpu,
                    &k.moe,
                    gate_up,
                    DevicePtr::NULL,
                    sh_codes,
                    sh_scales,
                    rows,
                    part_rows,
                    s.swiglu_limit,
                    stream,
                )?;
                let sh_act = sc
                    .gemm
                    .coded(gpu, sh_codes, sh_scales, rows, part_rows, stream)?;
                sw2.gemm(sh_act, sc.shared_out, rows, stream)?;
            }
            super::l3_wide::moe_wide_mx(
                gpu,
                &k.l3,
                &sc.l3,
                &slab,
                sc.chosen,
                sc.weights,
                sc.shared_out,
                sc.moe_out,
                rows,
                s,
                stream,
            )?;
        }
        profile::end(gpu, stream, "experts out", began)?;
        if let Some((streams, pre_out)) = async_hc_ffn {
            return profile::stage(gpu, stream, "allreduce", || {
                self.overlap_ar_hc_ffn(gpu, rows, streams, pre_out, comm, stream)
            });
        }
        profile::stage(gpu, stream, "allreduce", || {
            parts::all_reduce_bf16(comm, held, sc.moe_out, rows * s.hidden * 2, stream)
        })
    }
}
