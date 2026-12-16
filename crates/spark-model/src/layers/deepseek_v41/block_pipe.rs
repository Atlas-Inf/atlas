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

const PIPE_QUARTERS: usize = 4;

impl Block {
    /// Whether this encoder block can pipeline `wo_a -> wo_b -> site(ffn) -> route`
    /// in 4 quarters overlapped with async MoE input AllGather on `sc.beside`.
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
        {
            return false;
        }
        let q0 = (o.each / PIPE_QUARTERS) & !127;
        let q3 = o.each.saturating_sub(3 * q0);
        if q0 < GEMM_ROWS || q3 < GEMM_ROWS || !q3.is_multiple_of(2) {
            return false;
        }
        comm.is_some_and(|c| {
            c.supports_gather_async(q0 * self.shared.shape.hidden)
                && c.supports_gather_async(q3 * self.shared.shape.hidden)
        })
    }

    /// Execute `wo_a -> wo_b -> site(hc_ffn) -> route` in 4 quarters, launching
    /// each quarter's in-place AllGather (`codes`, `scales`, `chosen`, `weights`)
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
        let q0 = (own.each / PIPE_QUARTERS) & !127;
        let group_in = CQ_GROUP_HEADS * HEAD_DIM;
        let code_stride = kept * group_in;
        let sf_stride = mx_lt_scale_bytes(kept, group_in);
        let codes_base = sc.attended;
        let sfs_base = sc.attended.offset(align256(CQ_GROUPS * code_stride));
        let part_n = s.hidden / PARTS;
        let bias_vl = w.moe.bias_vl.unwrap_or(DevicePtr::NULL);
        let gate_l2 = w.l1.as_ref().and_then(|l1| l1.gate_l2);

        for q in 0..PIPE_QUARTERS {
            let q_local = q * q0;
            let q_rows = if q + 1 == PIPE_QUARTERS {
                own.each - 3 * q0
            } else {
                q0
            };
            let q_global = own.first + q_local;
            let sf_off = mx_lt_scale_bytes(q_local, group_in);

            let began = profile::begin(gpu, stream)?;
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
            let act = sc
                .gemm
                .quantize(gpu, low_in, q_rows, CQ_GROUPS * s.o_rank, stream)?;
            for (part, block) in g.wo_b.iter().flatten().enumerate() {
                let out = sc.attn_out.offset((part * rows + q_global) * part_n * 2);
                block.gemm(act, out, q_rows, stream)?;
            }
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
                Some(self.attention_parts(rows)),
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

        sc.beside.brought(gpu, PIPE_QUARTERS - 1, stream)?;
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
