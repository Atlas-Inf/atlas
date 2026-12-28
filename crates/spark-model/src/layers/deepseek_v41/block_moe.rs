// SPDX-License-Identifier: AGPL-3.0-only

//! The MoE sublayer of a DeepSeek-V4.1 block on one token.

use anyhow::{Context, Result};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::Block;
use super::gemm::{GEMM_ROWS, Input};
use super::hc::SublayerParts;
use super::moe::{self, ExpertPart};
use super::moe_gemm::{ExpertGemm, Runs};
use super::moe_grouped::{self, GateUp, Plan};
use super::owned::{self, Owned};
use super::parts::{self, PARTS};
use super::profile;
use super::weights::row_part_held;

impl Block {
    /// The MoE's output for a batch of `rows`, as the parts [`Block::moe`]
    /// leaves.
    pub(super) fn moe_parts(&self, rows: usize) -> SublayerParts {
        SublayerParts {
            parts: self.shared.scratch.moe_out,
            rows,
        }
    }

    /// The MoE of the `rows` tokens whose input is in `scratch.normed`, and in
    /// FP8 in `scratch.quantized`, into the parts of [`Block::moe_parts`].
    ///
    /// Every expert is in four parts: a quarter of its hidden rows, and a
    /// quarter of the rows of its down projection. A rank computes the hidden
    /// activations of the parts it holds, for the six chosen experts and the
    /// shared one; the ranks gather each other's (`comm`); a rank computes
    /// its quarter of every expert's output from all of them and adds the
    /// experts; and the ranks gather the quarters.
    #[cfg(test)]
    pub(super) fn moe(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        token_ids: Option<DevicePtr>,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        stream: u64,
    ) -> Result<()> {
        self.moe_with_mx(gpu, rows, token_ids, comm, own, false, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_with_mx(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        token_ids: Option<DevicePtr>,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        pre_quantized: bool,
        stream: u64,
    ) -> Result<()> {
        self.moe_with_mx_async(gpu, rows, token_ids, comm, own, pre_quantized, None, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_with_mx_async(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        token_ids: Option<DevicePtr>,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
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
        // The chosen in expert order: the reference adds their outputs so.
        // Of the rows whose input is here: every row's, or the rows this
        // rank keeps. The ranks then gather each other's routing, and the
        // input in FP8, which every rank's part of the experts reads.
        let (at, kept) = own.map_or((0, rows), |own| (own.first, own.count));
        let routed = at * s.top_k * 4;
        let bias_vl = w.bias_vl.unwrap_or(DevicePtr::NULL);
        let row_token_ids = token_ids.map_or(DevicePtr::NULL, |p| p.offset(at * 4));
        let gate_l2 = self.weights.l1.as_ref().and_then(|l1| l1.gate_l2);
        // Fast 100% GPU-resident Wide SM121 L3 MoE path (`wide_moe_min_m() <= rows <= 256`,
        // zero host sync, expert-major 271.5 GB/s W2 + overlapped SPLIT_ROUTE & `shared_w2`).
        if own.is_none() && self.can_moe_l3_wide(rows) {
            return self.moe_l3_wide(
                gpu,
                rows,
                row_token_ids,
                comm,
                pre_quantized,
                async_hc_ffn,
                stream,
            );
        }
        // Fast SM121 L3 decode/verify path (1 <= rows < wide_moe_min_m(), zero host sync):
        // fuses router pick + CSR union into 1 CTA (zero chosen/weights DRAM round-trip).
        if own.is_none() && self.can_moe_l3(rows) {
            return self.moe_l3_step(
                gpu,
                rows,
                row_token_ids,
                comm,
                pre_quantized,
                async_hc_ffn,
                stream,
            );
        }
        profile::stage(gpu, stream, "route", || {
            if kept == 0 {
                return Ok(());
            }
            moe::route_fast(
                gpu,
                &k.moe,
                sc.normed.offset(at * s.hidden * 2),
                moe::GateWeight {
                    row_major: w.gate,
                    l2: gate_l2,
                },
                w.bias,
                bias_vl,
                row_token_ids,
                s.image_token_id,
                sc.route_scores,
                sc.chosen.offset(routed),
                sc.weights.offset(routed),
                kept,
                s.hidden,
                s.experts,
                s.top_k,
                s.route_scale,
                true,
                self.gemm.is_some() && kept >= GEMM_ROWS,
                stream,
            )
        })?;
        // A large batch's experts go to the block-scaled tensor cores, which
        // read the input in codes: the rows here rounded once, for the routed
        // experts and the shared one. When slabs are L3-tiled, any batch > 16
        // rows takes `dsv41_mxg_l3` directly.
        let has_l3 = held
            .range()
            .all(|part| w.experts[part].is_some_and(|slab| slab.l3));
        let coded = sc.expert_gemm.as_ref().filter(|big| {
            self.gemm.is_some() && rows >= big.from && (has_l3 || rows > moe_grouped::DEVICE_ROWS)
        });
        let fast_prefill = has_l3
            && coded.is_some_and(|big| big.prefill.as_ref().is_some_and(|p| p.supports_rows(rows)));
        if let Some(big) = coded.filter(|_| !pre_quantized) {
            let x = sc.quantized.offset(at * s.hidden * 2);
            big.round_rows(gpu, x, at, kept, s.hidden, stream)?;
        }
        if let Some(own) = own {
            let rows_of = |base: DevicePtr, row_bytes: usize| {
                let recv = sc.gather_recv;
                owned::gather_rows(gpu, comm, held, own, base, recv, row_bytes, stream)
            };
            rows_of(sc.chosen, s.top_k * 4)?;
            rows_of(sc.weights, s.top_k * 4)?;
            // The host plans a batch from its routing, and reads that from
            // here, while the stream brings the input.
            if !fast_prefill {
                sc.beside.made(gpu, stream)?;
            }
            match coded.map(ExpertGemm::input) {
                // Half the bytes of the values.
                Some((codes, scales)) => {
                    rows_of(codes, s.hidden)?;
                    rows_of(scales, s.hidden / 32)?;
                }
                None => rows_of(sc.quantized, s.hidden * 2)?,
            }
        }
        if fast_prefill {
            let big = coded.expect("fast_prefill implies coded");
            return self.experts_prefill_fast(gpu, big, rows, comm, own, stream);
        }
        // One slot per chosen expert, then the shared expert's.
        let slots = s.top_k + 1;
        let began = profile::begin(gpu, stream)?;
        let part_rows = held.part_even(s.inter);
        // More than one row: the rows that chose an expert share its weights.
        // A few rows' pairs are sorted by expert on the device, a batch's on
        // the host — overlapped on `sc.beside` while `stream` gathers inputs.
        let mut runs = None;
        let plan = if coded.is_none() && rows <= moe_grouped::DEVICE_ROWS {
            None
        } else {
            let beside = sc.beside.stream();
            match own {
                Some(_) => sc.beside.read(gpu)?,
                None => gpu.synchronize(stream)?,
            }
            let mut chosen = vec![0u8; rows * s.top_k * 4];
            let mut weights = vec![0u8; rows * s.top_k * 4];
            gpu.copy_d2h_async(sc.chosen, &mut chosen, beside)?;
            gpu.copy_d2h_async(sc.weights, &mut weights, beside)?;
            gpu.synchronize(beside)?;
            let word = |c: &[u8]| [c[0], c[1], c[2], c[3]];
            let chosen: Vec<u32> = chosen
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(word(c)))
                .collect();
            let weights: Vec<f32> = weights
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(word(c)))
                .collect();
            let plan = Plan::new(&chosen, &weights, s.top_k, slots, s.experts);
            sc.grouped
                .upload_async(gpu, &plan, coded.is_some(), beside)?;
            if let Some(big) = coded {
                let r = Runs::new(&plan, rows, s.top_k, slots);
                big.upload_async(gpu, &r, beside)?;
                runs = Some(r);
            }
            sc.beside.uploaded(gpu, stream)?;
            Some(plan)
        };
        // A few rows take the shared expert in the routed experts' launches.
        let fused = plan.is_none() && rows > 1;
        let grouped = match (rows, &plan) {
            (_, Some(plan)) => Some(plan.counts()),
            (1, None) => None,
            (_, None) => Some(moe_grouped::plan_on_device(
                gpu,
                &k.moe,
                &sc.grouped,
                sc.chosen,
                sc.weights,
                rows,
                s.top_k,
                slots,
                stream,
            )?),
        };
        // The tensor cores take an expert's pairs in tiles.
        if let (Some(runs), Some(big)) = (runs.as_ref(), coded) {
            return self.experts_big(gpu, big, runs, rows, comm, own, stream);
        }
        // Column-split w2 and shared_w2: each rank computes its local
        // intermediate slice and projects directly to full output width,
        // eliminating the inter-rank inner_parts gather completely.
        let (part_n, room) = (s.hidden / PARTS, rows * slots * part_rows);
        let gemm = self.gemm.as_ref().filter(|_| rows >= GEMM_ROWS);
        let part_of = |part: usize| -> Result<ExpertPart> {
            Ok(ExpertPart {
                slab: w.experts[part].context("a held part of the routed experts")?,
                shared: [
                    row_part_held(&w.shared_w1, held, part),
                    row_part_held(&w.shared_w3, held, part),
                    w.shared_w2[part].context("a held part of shared_w2 columns")?,
                ],
            })
        };
        let part_bytes = room * 2;
        for part in held.range() {
            let of = part_of(part)?;
            let inner = sc.inner_parts.offset((part - held.first) * part_bytes);
            let Some(grouped) = grouped else {
                moe::experts_in(
                    gpu,
                    &k.moe,
                    &of,
                    sc.quantized,
                    sc.chosen,
                    sc.weights,
                    sc.gate_up,
                    inner,
                    s.top_k,
                    part_rows,
                    s.hidden,
                    s.swiglu_limit,
                    stream,
                )?;
                continue;
            };
            moe_grouped::experts_in(
                gpu,
                &k.moe,
                &of.slab,
                grouped,
                &sc.grouped,
                sc.quantized,
                inner,
                part_rows,
                s.hidden,
                s.swiglu_limit,
                fused.then_some(([of.shared[0], of.shared[1]], rows)),
                stream,
            )?;
            if fused {
                continue;
            }
            // The shared expert, every row through the same weights.
            let gate_up = match gemm.and_then(|g| g.shared[part].as_ref()) {
                Some([w1, w3, _]) => {
                    let x = Input::rows(sc.quantized, s.hidden);
                    let act = sc.gemm.quantize(gpu, x, rows, s.hidden, stream)?;
                    let up = sc.shared_gate_up.offset(rows * part_rows * 2);
                    w1.gemm(act, sc.shared_gate_up, rows, stream)?;
                    w3.gemm(act, up, rows, stream)?;
                    GateUp {
                        base: sc.shared_gate_up,
                        up_offset: rows * part_rows,
                        row_stride: part_rows,
                    }
                }
                None => {
                    let [w1, w3, _] = of.shared;
                    for (weights, at) in [(w1, 0), (w3, part_rows)] {
                        parts::project_rows(
                            gpu,
                            k.parts.fp8,
                            sc.quantized,
                            weights.data,
                            weights.scales,
                            sc.shared_gate_up.offset(at * 2),
                            2,
                            2 * part_rows,
                            rows,
                            part_rows,
                            s.hidden,
                            stream,
                        )?;
                    }
                    GateUp::paired(sc.shared_gate_up, part_rows)
                }
            };
            moe_grouped::activate(
                gpu,
                &k.moe,
                gate_up,
                DevicePtr::NULL,
                inner.offset(grouped.pairs * part_rows * 2),
                rows,
                part_rows,
                s.swiglu_limit,
                stream,
            )?;
        }
        profile::end(gpu, stream, "experts in", began)?;

        // Way out (decode / verify / multi-seq: rows <= DEVICE_ROWS):
        // FP32 partials [PARTS, rows, hidden] -> ONE gather + deterministic round.
        if plan.is_none() {
            let partial_bytes = rows * s.hidden * 4;
            let began = profile::begin(gpu, stream)?;
            for part in held.range() {
                let of = part_of(part)?;
                let inner = sc.inner_parts.offset((part - held.first) * part_bytes);
                match grouped {
                    None => moe::experts_out(
                        gpu,
                        &k.moe,
                        &of,
                        sc.chosen,
                        inner,
                        sc.slot_out,
                        s.top_k,
                        part_rows,
                        s.hidden,
                        stream,
                    )?,
                    Some(grouped) => moe_grouped::experts_out_f32(
                        gpu,
                        &k.moe,
                        &of.slab,
                        grouped,
                        &sc.grouped,
                        inner,
                        sc.slot_out,
                        part_rows,
                        s.hidden,
                        Some((of.shared[2], rows)),
                        stream,
                    )?,
                }
                parts::slots_sum_f32(
                    gpu,
                    k.parts.slots_sum_f32,
                    sc.slot_out,
                    sc.attn_partial.offset(part * partial_bytes),
                    rows,
                    slots,
                    s.hidden,
                    stream,
                )?;
            }
            profile::end(gpu, stream, "experts out", began)?;
            profile::stage(gpu, stream, "gather", || {
                parts::gather(
                    gpu,
                    comm,
                    held,
                    sc.attn_partial,
                    sc.gather_recv,
                    partial_bytes,
                    partial_bytes,
                    stream,
                )
            })?;
            return parts::round_n(
                gpu,
                &k.parts,
                sc.attn_partial,
                sc.moe_out,
                rows * s.hidden,
                rows,
                s.hidden,
                0,
                rows,
                held.total,
                stream,
            );
        }

        // Way out (medium batch: DEVICE_ROWS < rows < expert_gemm_rows):
        // Striped BF16 output across 4 output stripes + ONE BF16 AllReduce.
        let grouped = grouped.context("medium batch requires grouped plan")?;
        let began = profile::begin(gpu, stream)?;
        for part in held.range() {
            let of = part_of(part)?;
            let inner = sc.inner_parts.offset((part - held.first) * part_bytes);
            let shared_x = inner.offset(grouped.pairs * part_rows * 2);
            match gemm.and_then(|g| g.shared[part].as_ref()) {
                Some([_, _, w2]) => {
                    sc.gemm.project(
                        gpu,
                        Input::rows(shared_x, part_rows),
                        w2,
                        sc.shared_out,
                        rows,
                        stream,
                    )?;
                }
                None => parts::project_rows(
                    gpu,
                    k.parts.fp8,
                    shared_x,
                    of.shared[2].data,
                    of.shared[2].scales,
                    sc.shared_out,
                    2,
                    s.hidden,
                    rows,
                    s.hidden,
                    part_rows,
                    stream,
                )?,
            }
            let accumulate = part > held.first;
            for stripe in 0..PARTS {
                moe_grouped::experts_out(
                    gpu,
                    &k.moe,
                    &of.slab,
                    grouped,
                    &sc.grouped,
                    inner,
                    sc.slot_out,
                    part_rows,
                    part_n,
                    stripe * part_n,
                    stream,
                )?;
                let y = sc.moe_out.offset(stripe * rows * part_n * 2);
                parts::slots_sum(
                    gpu,
                    k.parts.slots_sum,
                    sc.slot_out,
                    sc.shared_out,
                    s.hidden,
                    stripe * part_n,
                    y,
                    rows,
                    slots,
                    part_n,
                    accumulate,
                    stream,
                )?;
            }
        }
        profile::end(gpu, stream, "experts out", began)?;
        profile::stage(gpu, stream, "allreduce", || {
            parts::all_reduce_bf16(comm, held, sc.moe_out, rows * s.hidden * 2, stream)
        })
    }
}

#[cfg(test)]
#[path = "block_moe_test_gpu.rs"]
mod test_gpu;
