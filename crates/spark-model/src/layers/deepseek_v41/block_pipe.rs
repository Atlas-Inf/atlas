// SPDX-License-Identifier: AGPL-3.0-only

//! Wave 5B: 4-quarter pipelined CQSP-64 output projections + FFN site + route
//! overlapped with async MoE input AllGather (`codes`, `scales`, `chosen`, `weights`)
//! on `sc.beside` (hides 75% of MoE input RoCE traffic with zero extra VRAM).

use anyhow::{Context, Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::Block;
use super::cqsp64::{CQ_GROUP_HEADS, CQ_GROUPS};
use super::gemm::{GEMM_ROWS, Input};
use super::hc::SublayerParts;
use super::moe;
use super::ops::HEAD_DIM;
use super::owned::Owned;
use super::parts::{self, PARTS};
use super::profile;
use super::state::PendingExpand;
use crate::layers::ops::{MxAct, mx_lt_scale_bytes};

const fn align256(n: usize) -> usize {
    (n + 255) & !255
}

/// Slice count for pipelined CQSP-64 output + FFN site + MoE input AllGather.
/// Always 4 quarters (`q_rows = 2048` at 32K TP=4, `1024` at 16K/C4): halves
/// `wo_a`/`wo_b`/site/route launch & cold-weight overhead and halves RDMA
/// gather collectives from 32 to 16 per layer while hiding 75% of wire time.
fn pipe_slices(_each: usize) -> usize {
    4
}

/// Rows per leading slice (multiple of 128). Rounds UP when all remaining rows
/// still leave at least `GEMM_ROWS` in the final slice — preventing Marconi's
/// `8184`-row chunk from dumping `1912` rows (`> 8 MiB` oneshot!) into slice 7.
fn pipe_slice_rows(each: usize, slices: usize) -> usize {
    let up = each.div_ceil(slices).div_ceil(128) * 128;
    if (slices - 1) * up + GEMM_ROWS <= each {
        up
    } else {
        (each / slices) & !127
    }
}

impl Block {
    /// Whether this encoder block can pipeline `wo_a -> wo_b -> site(ffn) -> route`
    /// in slices overlapped with async MoE input AllGather on `sc.beside`.
    pub(super) fn can_pipe_cqsp64_moe(
        &self,
        rows: usize,
        own: Option<Owned>,
        comm: Option<&dyn CommBackend>,
    ) -> bool {
        let Some(o) = own else {
            return false;
        };
        if o.count != o.each
            || o.each < 1024
            || !o.each.is_multiple_of(2)
            || !self.can_enc_cqsp64(rows, own)
            || !self.can_fast_prefill_moe(rows)
            || (self.shared.held.is_three()
                && self.gemm.as_ref().is_none_or(|g| g.wo_b_whole.is_none()))
        {
            return false;
        }
        let slices = pipe_slices(o.each);
        let q0 = pipe_slice_rows(o.each, slices);
        let q_last = o.each.saturating_sub((slices - 1) * q0);
        if q0 < GEMM_ROWS || q_last < GEMM_ROWS || !q_last.is_multiple_of(2) {
            return false;
        }
        comm.is_some_and(|c| {
            c.supports_gather_async(q0 * self.shared.shape.hidden)
                && c.supports_gather_async(q_last * self.shared.shape.hidden)
        })
    }

    /// Execute `wo_a -> wo_b -> site(hc_ffn) -> route` in overlapped slices, launching
    /// each slice's in-place AllGather (`codes`, `scales`, `chosen`, `weights`)
    /// on `sc.beside` immediately, then run `experts_prefill_fast`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_cqsp64_pipelined(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        streams: DevicePtr,
        pre: DevicePtr,
        token_ids: Option<DevicePtr>,
        comm: Option<&dyn CommBackend>,
        own: Owned,
        defer_expand: bool,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights,
        );
        let held = self.shared.held;
        let g = self.gemm.as_ref().context("pipe cqsp64 gemm")?;
        let big = sc.expert_gemm.as_ref().context("pipe cqsp64 expert_gemm")?;
        let (in_codes, in_scales) = big.input();
        let kept = own.count;
        let slices = pipe_slices(own.each);
        let q0 = pipe_slice_rows(own.each, slices);
        let group_in = CQ_GROUP_HEADS * HEAD_DIM;
        let code_stride = kept * group_in;
        let sf_stride = mx_lt_scale_bytes(kept, group_in);
        let codes_base = sc.attended;
        let sfs_base = sc.attended.offset(align256(CQ_GROUPS * code_stride));
        let part_n = s.hidden / PARTS;
        let bias_vl = w.moe.bias_vl.unwrap_or(DevicePtr::NULL);
        let gate_l2 = w.l1.as_ref().and_then(|l1| l1.gate_l2);
        static WO_A_CUBLAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let force_wo_a_cublas = *WO_A_CUBLAS
            .get_or_init(|| std::env::var("ATLAS_DSV41_WO_A_CUBLAS").as_deref() == Ok("1"));
        let can_wo_a_grouped = !force_wo_a_cublas
            && k.cqsp64.is_some()
            && s.o_groups == CQ_GROUPS
            && s.o_rank > 0
            && s.o_rank.is_multiple_of(128)
            && group_in == 4096;
        let use_wo_b_whole =
            g.wo_b_whole.is_some() && s.hc.copies == 4 && s.hidden.is_multiple_of(64);

        for q in 0..slices {
            let q_local = q * q0;
            let q_rows = if q + 1 == slices {
                own.each - (slices - 1) * q0
            } else {
                q0
            };
            let q_global = own.first + q_local;
            let sf_off = mx_lt_scale_bytes(q_local, group_in);

            let began = profile::begin(gpu, stream)?;
            let act = if can_wo_a_grouped && q_local.is_multiple_of(128) {
                let cq = k.cqsp64.expect("checked cqsp64");
                let (act_q, act_sf) = sc.gemm.act_ptrs();
                cq.wo_a_grouped(
                    gpu,
                    codes_base,
                    sfs_base,
                    w.attn.wo_a.w.data,
                    w.attn.wo_a.w.scales,
                    act_q,
                    act_sf,
                    q_local,
                    q_rows,
                    code_stride,
                    sf_stride,
                    s.o_rank,
                    stream,
                )?;
                MxAct {
                    q: act_q,
                    sf: act_sf,
                }
            } else {
                for group in 0..CQ_GROUPS {
                    let block = g.wo_a[group].as_ref().context("pipe wo_a group")?;
                    let act = MxAct {
                        q: codes_base.offset(group * code_stride + q_local * group_in),
                        sf: sfs_base.offset(group * sf_stride + sf_off),
                    };
                    block.gemm(
                        act,
                        sc.o_low.offset(group * q_rows * s.o_rank * 2),
                        q_rows,
                        stream,
                    )?;
                }
                let low_in = Input {
                    x: sc.o_low,
                    stride: s.o_rank,
                    piece: s.o_rank,
                    piece_stride: q_rows * s.o_rank,
                };
                sc.gemm
                    .quantize(gpu, low_in, q_rows, CQ_GROUPS * s.o_rank, stream)?
            };
            let ffn_before = if use_wo_b_whole {
                let wb = g.wo_b_whole.as_ref().expect("checked wo_b_whole");
                wb.gemm(act, sc.attn_out, q_rows, stream)?;
                SublayerParts {
                    parts: sc.attn_out,
                    rows: 0,
                }
            } else {
                for (part, block) in g.wo_b.iter().flatten().enumerate() {
                    let out = sc.attn_out.offset((part * rows + q_global) * part_n * 2);
                    block.gemm(act, out, q_rows, stream)?;
                }
                self.attention_parts(rows)
            };
            profile::end(gpu, stream, "output projections", began)?;

            let own_q = Owned {
                first: q_global,
                count: q_rows,
                each: own.each,
            };
            let fused_mx = self.site_for(
                gpu,
                &w.hc_ffn,
                true,
                true,
                Some(ffn_before),
                rows,
                streams,
                sc.site_pre,
                pre,
                w.moe.norm,
                Some(own_q),
                stream,
            )?;
            ensure!(
                fused_mx,
                "layer {}: pipe site_for must fuse MXFP8",
                self.index
            );

            let row_token_ids = token_ids.map_or(DevicePtr::NULL, |p| p.offset(q_global * 4));
            let routed = q_global * s.top_k * 4;
            profile::stage(gpu, stream, "route", || {
                moe::route_fast(
                    gpu,
                    &k.moe,
                    sc.normed.offset(q_global * s.hidden * 2),
                    moe::GateWeight {
                        row_major: w.moe.gate,
                        l2: gate_l2,
                    },
                    w.moe.bias,
                    bias_vl,
                    row_token_ids,
                    s.image_token_id,
                    sc.route_scores,
                    sc.chosen.offset(routed),
                    sc.weights.offset(routed),
                    q_rows,
                    s.hidden,
                    s.experts,
                    s.top_k,
                    s.route_scale,
                    true,
                    q_rows >= GEMM_ROWS,
                    stream,
                )
            })?;

            let targets = [
                (in_codes, s.hidden),
                (in_scales, s.hidden / 32),
                (sc.chosen, s.top_k * 4),
                (sc.weights, s.top_k * 4),
            ];
            sc.beside.send(gpu, q, stream, |bs| {
                for (base, rb) in targets {
                    parts::gather(
                        gpu,
                        comm,
                        held,
                        base.offset(q_local * rb),
                        sc.gather_recv,
                        own.each * rb,
                        q_rows * rb,
                        bs,
                    )?;
                }
                Ok(())
            })?;
        }

        sc.beside.brought(gpu, slices - 1, stream)?;
        self.experts_prefill_fast(gpu, big, rows, comm, Some(own), stream)?;
        if defer_expand && self.gemm.is_some() && own.count >= GEMM_ROWS {
            self.shared.handoff.lock().expect("handoff").pending_expand = Some(PendingExpand {
                rows,
                streams,
                own: Some(own),
            });
            return Ok(());
        }
        self.run_expand_parts(gpu, rows, streams, Some(own), stream)
    }
}
