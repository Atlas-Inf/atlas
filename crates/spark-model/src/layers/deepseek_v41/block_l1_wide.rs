// SPDX-License-Identifier: AGPL-3.0-only

//! Wide SM121 L3 MoE dispatch (`17 <= rows <= 128`) on [`Block`].

use anyhow::{Context, Result};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::Block;
use super::hc::{self, SiteOut, SublayerParts};
use super::l3::{self, GemvOutMode, L3_WIDE_L1_MAX_M};
use super::owned::Owned;
use super::parts;
use super::profile;

impl Block {
    /// Whether this block can run off-critical-path `hc_mix_fast` + `l2pf`
    /// overlapped with attention and MoE RDMA `all_reduce_bf16`.
    pub(super) fn can_async_hc(&self, rows: usize, own: Option<Owned>) -> bool {
        let s = &self.shared.shape;
        own.is_none()
            && self.l1_for(rows).is_some()
            && (self.can_moe_l3(rows) || self.can_moe_l3_wide(rows))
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

    /// Full SM121 L3 MoE decode/verify step (`1 <= rows <= 16`): TP-splits the
    /// router gate (1/4 bytes/rank) and hides `gather(scores) + moe_pick_union`
    /// on `sc.beside.stream` behind uncontended `moe_shared_up_mx` on `stream`.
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
        static SPLIT_ROUTE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let (s, k, sc, w, held) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.moe,
            self.shared.held,
        );
        let l1 = self.weights.l1.as_ref();
        let bias_vl = w.bias_vl.unwrap_or(DevicePtr::NULL);
        let gate_l2 = l1.and_then(|l| l.gate_l2);
        let part_e = s.experts / held.total;
        let part_bytes = rows * part_e * 4;
        let split_shared = *SPLIT_ROUTE
            .get_or_init(|| std::env::var_os("ATLAS_DSV41_NO_SPLIT_ROUTE").is_none())
            && held.count == 1
            && !l3::exact_f32_reduce()
            && s.experts.is_multiple_of(held.total * 8)
            && comm.is_some_and(|c| c.supports_gather_async(part_bytes))
            && l1.and_then(|l| l.shared[held.first]).is_some();
        let mut act_ready = pre_quantized;
        if split_shared {
            let part = held.first;
            let shared = l1.and_then(|l| l.shared[part]).context("L1 shared")?;
            if !act_ready {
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
                act_ready = true;
            }
            let gate_off = part * part_e * s.hidden * 2;
            let my_scores = sc.route_scores.offset(part * part_bytes);
            profile::stage(gpu, stream, "route", || {
                l3::route_scores_l3(
                    gpu,
                    &k.moe,
                    sc.normed,
                    w.gate.offset(gate_off),
                    gate_l2.map(|g| g.offset(gate_off)),
                    my_scores,
                    rows,
                    part_e,
                    s.hidden,
                    stream,
                )?;
                sc.beside.send(gpu, 2, stream, |bs| {
                    parts::gather(
                        gpu,
                        comm,
                        held,
                        sc.route_scores,
                        sc.gather_recv,
                        part_bytes,
                        part_bytes,
                        bs,
                    )?;
                    l3::moe_pick_union(
                        gpu,
                        &k.l3,
                        &sc.l3,
                        sc.route_scores,
                        w.bias,
                        bias_vl,
                        row_token_ids,
                        s.image_token_id,
                        rows,
                        part_e,
                        s,
                        bs,
                    )
                })?;
                l3::moe_shared_up_mx(
                    gpu,
                    &k.l3,
                    &sc.l3,
                    shared,
                    rows,
                    held.part_even(s.inter),
                    s,
                    stream,
                )?;
                sc.beside.brought(gpu, 2, stream)
            })?;
        } else {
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
        }
        self.moe_l3_decode(
            gpu,
            rows,
            comm,
            act_ready,
            split_shared,
            async_hc_ffn,
            stream,
        )
    }

    /// Whether this block can run the 100% GPU-resident Wide SM121 L3 MoE path
    /// (`wide_moe_min_m() <= rows <= L3_WIDE_MAX_M`, zero host sync, single `all_reduce_bf16`).
    pub(super) fn can_moe_l3_wide(&self, rows: usize) -> bool {
        let s = &self.shared.shape;
        let held = self.shared.held;
        super::l3_wide::wide_enabled()
            && !l3::exact_f32_reduce()
            && held.count == 1
            && (super::l3_wide::wide_moe_min_m()..=super::l3_wide::L3_WIDE_MAX_M).contains(&rows)
            && rows * s.top_k <= super::l3_wide::L3_WIDE_MAX_PAIRS
            && s.experts <= super::l3_wide::L3_WIDE_MAX_EXPERTS
            && self.weights.moe.experts[held.first].is_some_and(|slab| slab.l3)
            && self
                .gemm
                .as_ref()
                .is_some_and(|g| g.shared[held.first].is_some())
    }

    /// Run 100% GPU-resident Wide SM121 L3 MoE (`17 <= rows <= 640`):
    /// - For `17 <= rows <= 64` with multi-rank `comm`, TP-splits the router gate
    ///   (`part_e = 384 / world`) and hides `gather(route_scores) + moe_pick_union_wide`
    ///   on `sc.beside` (slot 2) behind `moe_shared_up_wide_mx + shared_w2` on `stream`
    ///   (-1.5..-2.0 ms/step on C=4/C=8).
    /// - Otherwise runs unsplit `moe::route_fast` + `moe_wide_mx`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_l3_wide(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        row_token_ids: DevicePtr,
        comm: Option<&dyn CommBackend>,
        pre_quantized: bool,
        async_hc_ffn: Option<(DevicePtr, DevicePtr)>,
        stream: u64,
    ) -> Result<()> {
        static SPLIT_ROUTE_WIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.moe,
        );
        let held = self.shared.held;
        let part = held.first;
        let part_rows = held.part_even(s.inter);
        let slab = w.experts[part].context("held L3 expert slab")?;
        let l1 = self.weights.l1.as_ref();
        let bias_vl = w.bias_vl.unwrap_or(DevicePtr::NULL);
        let gate_l2 = l1.and_then(|l| l.gate_l2);
        let shared_l1_opt = l1.and_then(|l| l.shared[part]);
        let part_e = s.experts / held.total;
        let part_bytes = rows * part_e * 4;
        let use_fused = rows <= L3_WIDE_L1_MAX_M
            && rows < super::l3_wide::wide_em_min_m()
            && matches!(part_rows, 576 | 768)
            && shared_l1_opt.is_some();
        let split_wide = *SPLIT_ROUTE_WIDE
            .get_or_init(|| std::env::var_os("ATLAS_DSV41_NO_SPLIT_ROUTE").is_none())
            && rows <= L3_WIDE_L1_MAX_M
            && held.count == 1
            && !l3::exact_f32_reduce()
            && s.experts.is_multiple_of(held.total * 8)
            && comm.is_some_and(|c| c.supports_gather_async(part_bytes))
            && gate_l2.is_some()
            && shared_l1_opt.is_some();

        if split_wide {
            let shared_l1 = shared_l1_opt.expect("checked shared_l1");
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
            let gate_off = part * part_e * s.hidden * 2;
            let my_scores = sc.route_scores.offset(part * part_bytes);
            let row_pair_ptr = if use_fused {
                sc.l3.wide_row_pair
            } else {
                DevicePtr::NULL
            };
            profile::stage(gpu, stream, "route", || {
                l3::route_scores_l3(
                    gpu,
                    &k.moe,
                    sc.normed,
                    w.gate.offset(gate_off),
                    gate_l2.map(|g| g.offset(gate_off)),
                    my_scores,
                    rows,
                    part_e,
                    s.hidden,
                    stream,
                )?;
                sc.beside.send(gpu, 2, stream, |bs| {
                    parts::gather(
                        gpu,
                        comm,
                        held,
                        sc.route_scores,
                        sc.gather_recv,
                        part_bytes,
                        part_bytes,
                        bs,
                    )?;
                    super::l3_wide::moe_pick_union_wide(
                        gpu,
                        &k.l3,
                        &sc.l3,
                        sc.route_scores,
                        w.bias,
                        bias_vl,
                        row_token_ids,
                        s.image_token_id,
                        row_pair_ptr,
                        rows,
                        part_e,
                        s,
                        bs,
                    )
                })?;
                super::l3_wide::moe_shared_up_wide_mx(
                    gpu, &k.l3, &sc.l3, shared_l1, rows, part_rows, s, stream,
                )?;
                if !use_fused {
                    l3::fp8_gemv_mx(
                        gpu,
                        &k.l3,
                        sc.l3.shared_q,
                        sc.l3.shared_sf,
                        shared_l1[2],
                        sc.shared_out,
                        rows,
                        s.hidden,
                        part_rows,
                        s.hidden,
                        GemvOutMode::Bf16RowMajor,
                        stream,
                    )?;
                }
                sc.beside.brought(gpu, 2, stream)
            })?;
            let began = profile::begin(gpu, stream)?;
            if use_fused {
                super::l3_wide::moe_wide_fused_routed_mx(
                    gpu, &k.l3, &sc.l3, &slab, shared_l1, sc.moe_out, rows, s, stream,
                )?;
            } else {
                super::l3_wide::moe_wide_routed_mx(
                    gpu,
                    &k.l3,
                    &sc.l3,
                    &slab,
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
            return profile::stage(gpu, stream, "allreduce", || {
                parts::all_reduce_bf16(comm, held, sc.moe_out, rows * s.hidden * 2, stream)
            });
        }

        profile::stage(gpu, stream, "route", || {
            super::moe::route_fast(
                gpu,
                &k.moe,
                sc.normed,
                super::moe::GateWeight {
                    row_major: w.gate,
                    l2: gate_l2,
                },
                w.bias,
                bias_vl,
                row_token_ids,
                s.image_token_id,
                sc.route_scores,
                sc.chosen,
                sc.weights,
                rows,
                s.hidden,
                s.experts,
                s.top_k,
                s.route_scale,
                true,
                self.gemm.is_some() && rows >= super::gemm::GEMM_ROWS,
                stream,
            )
        })?;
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
        if use_fused {
            let shared_l1 = shared_l1_opt.expect("checked shared_l1");
            super::l3_wide::moe_wide_fused_mx(
                gpu, &k.l3, &sc.l3, &slab, shared_l1, sc.chosen, sc.weights, sc.moe_out, rows, s,
                stream,
            )?;
        } else {
            if rows <= L3_WIDE_L1_MAX_M
                && let Some(shared_l1) = shared_l1_opt
            {
                super::l3_wide::moe_shared_up_wide_mx(
                    gpu, &k.l3, &sc.l3, shared_l1, rows, part_rows, s, stream,
                )?;
                l3::fp8_gemv_mx(
                    gpu,
                    &k.l3,
                    sc.l3.shared_q,
                    sc.l3.shared_sf,
                    shared_l1[2],
                    sc.shared_out,
                    rows,
                    s.hidden,
                    part_rows,
                    s.hidden,
                    GemvOutMode::Bf16RowMajor,
                    stream,
                )?;
            } else {
                let gate_up = super::moe_grouped::GateUp {
                    base: sc.shared_gate_up,
                    up_offset: rows * part_rows,
                    row_stride: part_rows,
                };
                let up = sc.shared_gate_up.offset(rows * part_rows * 2);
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
