// SPDX-License-Identifier: AGPL-3.0-only

//! A large batch's experts on the block-scaled tensor cores (`moe_gemm.rs`),
//! with column-split `w2` and `shared_w2` eliminating the inter-rank gather
//! of hidden activations (`inner_parts`). Each rank computes its local column
//! contribution across all 4 output stripes and reduces once via BF16 AllReduce.

use anyhow::{Context, Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::block::Block;
use super::moe_gemm::{Act, ExpertGemm, Runs, Sent};
use super::moe_grouped::{self, GateUp};
use super::owned::Owned;
use super::parts::{self, PARTS};
use super::profile;

impl Block {
    /// The routed experts of `runs` and the shared expert, of the `rows`
    /// rows whose input is in codes in `big` ([`ExpertGemm::round_rows`]),
    /// reduced into [`Block::moe_parts`] via per-stripe overlapped collectives
    /// (lossless `reduce_scatter` when `own` is set, else `all_reduce`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn experts_big(
        &self,
        gpu: &dyn GpuBackend,
        big: &ExpertGemm,
        runs: &Runs,
        rows: usize,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.moe,
        );
        let held = self.shared.held;
        let (part_rows, part_n, pairs) = (held.part_even(s.inter), s.hidden / PARTS, runs.pairs());
        let sent = Sent::new(pairs, rows, part_rows);
        let slab = |part: usize| w.experts[part].context("a held part of the routed experts");
        let gemm = self.gemm.as_ref().context("the GEMM operands")?;
        let shared = |part: usize| {
            gemm.shared[part]
                .as_ref()
                .context("a held part of the shared expert")
        };
        let inner = |part: usize| sc.inner_parts.offset((part - held.first) * sent.bytes);
        let whole = runs.whole();

        // 1. Way in: compute each held part's local hidden activations (no gather!).
        let began = profile::begin(gpu, stream)?;
        for part in held.range() {
            let act = Act {
                codes: inner(part),
                scales: inner(part).offset(sent.scales),
                weights: sc.grouped.weights,
                limit: s.swiglu_limit,
            };
            big.project_in(
                gpu,
                &slab(part)?,
                runs,
                whole.tiles.clone(),
                sc.grouped.row_of,
                sc.grouped.gate_up,
                Some(act),
                part_rows,
                s.hidden,
                stream,
            )?;
            let [w1, w3, _] = shared(part)?;
            let (codes, scales) = big.input();
            let act = sc.gemm.coded(gpu, codes, scales, rows, s.hidden, stream)?;
            let up = sc.shared_gate_up.offset(rows * part_rows * 2);
            w1.gemm(act, sc.shared_gate_up, rows, stream)?;
            w3.gemm(act, up, rows, stream)?;
            let gate_up = GateUp {
                base: sc.shared_gate_up,
                up_offset: rows * part_rows,
                row_stride: part_rows,
            };
            let to = inner(part).offset(sent.shared);
            moe_grouped::activate_codes(
                gpu,
                &k.moe,
                gate_up,
                spark_runtime::gpu::DevicePtr::NULL,
                to,
                to.offset(rows * part_rows),
                rows,
                part_rows,
                s.swiglu_limit,
                stream,
            )?;
        }
        profile::end(gpu, stream, "experts in", began)?;

        // 2. Way out: column-split w2 and shared_w2 from local activations only.
        // Overlap each output stripe's collective on `sc.beside` while computing
        // the next stripe. When `own` is set, only this rank's quarter of each
        // stripe is needed by `expand_parts`, so lossless ReduceScatter halves
        // wire traffic compared to AllReduce.
        let stripe_bytes = rows * part_n * 2;
        let can_overlap = comm.is_some() && !held.is_whole();
        let slice_bytes = stripe_bytes / held.total;
        let use_rs = can_overlap
            && own.is_some_and(|o| {
                held.count == 1 && rows.is_multiple_of(held.total) && o.each * held.total == rows
            })
            && comm.is_some_and(|c| c.supports_reduce_scatter_async(slice_bytes));
        let last_part = held.first + held.count - 1;
        let began = profile::begin(gpu, stream)?;
        for part in held.range() {
            let slab = slab(part)?;
            let [_, _, w2] = shared(part)?;
            let shared_codes = inner(part).offset(sent.shared);
            let shared_scales = shared_codes.offset(rows * part_rows);
            let shared_act =
                sc.gemm
                    .coded(gpu, shared_codes, shared_scales, rows, part_rows, stream)?;
            w2.gemm(shared_act, sc.shared_out, rows, stream)?;
            let accumulate = part > held.first;
            let row_bytes = part_n * 2;
            for stripe in 0..PARTS {
                let y = sc.moe_out.offset(stripe * stripe_bytes);
                big.project_out(
                    gpu,
                    &slab,
                    &whole,
                    inner(part),
                    sent,
                    part_rows,
                    s.hidden,
                    stripe,
                    stream,
                )?;
                let fused = if can_overlap && part == last_part && use_rs && !accumulate {
                    // Channel 0 fused producer must be stream-ordered after prior
                    // collectives; `project_out` above overlapped with `stripe - 1`.
                    if stripe > 0 {
                        sc.beside.brought(gpu, stripe - 1, stream)?;
                    }
                    comm.expect("comm").rs_fused_begin(
                        y.0,
                        slice_bytes as i64,
                        slice_bytes,
                        row_bytes,
                    )?
                } else {
                    None
                };
                if let Some(fused) = fused {
                    ensure!(
                        fused.piece_bytes.is_multiple_of(row_bytes),
                        "dsv41_pairs_sum_rs_fused: piece {} not multiple of row {row_bytes}",
                        fused.piece_bytes
                    );
                    let plan_words = fused.plan.words();
                    let comm_ref = comm.expect("comm");
                    sc.beside.send_fused(
                        gpu,
                        stripe,
                        stream,
                        || {
                            KernelLaunch::new(gpu, big.pairs_sum_rs_fused)
                                .grid([96, 1, 1])
                                .block([256, 1, 1])
                                .arg_ptr(big.pair_out)
                                .arg_ptr(big.pair_of)
                                .arg_ptr(sc.shared_out)
                                .arg_ptr(y)
                                .arg_u32(s.top_k as u32)
                                .arg_u32(part_n as u32)
                                .arg_u32(s.hidden as u32)
                                .arg_u32((stripe * part_n) as u32)
                                .arg_words(plan_words)
                                .launch(stream)
                        },
                        |s| {
                            ensure!(
                                comm_ref.reduce_scatter_fused_async(&fused, s)?,
                                "deepseek_v41: reduce_scatter_fused_async refused after begin"
                            );
                            Ok(())
                        },
                    )?;
                    continue;
                }
                big.sum(
                    gpu,
                    sc.shared_out,
                    s.hidden,
                    stripe * part_n,
                    y,
                    rows,
                    s.top_k,
                    part_n,
                    accumulate,
                    stream,
                )?;
                if can_overlap && part == last_part {
                    sc.beside.send(gpu, stripe, stream, |s| {
                        if use_rs {
                            let ok = comm.expect("comm").reduce_scatter_async(
                                y.0,
                                slice_bytes as i64,
                                slice_bytes,
                                s,
                            )?;
                            ensure!(
                                ok,
                                "deepseek_v41: reduce_scatter_async refused after supports check"
                            );
                            Ok(())
                        } else {
                            parts::all_reduce_bf16(comm, held, y, stripe_bytes, s)
                        }
                    })?;
                }
            }
        }
        profile::end(gpu, stream, "experts out", began)?;

        // 3. Wait for the overlapped per-stripe collectives to finish.
        if can_overlap {
            return profile::stage(gpu, stream, "allreduce", || {
                sc.beside.brought(gpu, PARTS - 1, stream)
            });
        }
        Ok(())
    }

    /// Whether this block can run the 100% GPU-planned L2-banded fast prefill MoE.
    pub(super) fn can_fast_prefill_moe(&self, rows: usize) -> bool {
        let sc = &self.shared.scratch;
        let has_l3 = self
            .shared
            .held
            .range()
            .all(|part| self.weights.moe.experts[part].is_some_and(|slab| slab.l3));
        has_l3
            && self.gemm.is_some()
            && sc.expert_gemm.as_ref().is_some_and(|big| {
                rows >= big.from && big.prefill.as_ref().is_some_and(|p| p.supports_rows(rows))
            })
    }

    /// Fast GPU-planned, banded L2-resident prefill MoE on L3 slabs:
    /// zero CPU planning/D2H sync, 96x192x128 W1W3, and 10.67 MiB L2-pinned W2
    /// (eliminates the 504 MiB `pair_out` intermediate round-trip).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn experts_prefill_fast(
        &self,
        gpu: &dyn GpuBackend,
        big: &ExpertGemm,
        rows: usize,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.moe,
        );
        let prefill = big.prefill.as_ref().context("fast prefill MoE buffers")?;
        let held = self.shared.held;
        let (part_rows, part_n, pairs) =
            (held.part_even(s.inter), s.hidden / PARTS, rows * s.top_k);
        let sent = Sent::new(pairs, rows, part_rows);
        let slab = |part: usize| w.experts[part].context("a held part of the routed experts");
        let gemm = self.gemm.as_ref().context("the GEMM operands")?;
        let shared = |part: usize| {
            gemm.shared[part]
                .as_ref()
                .context("a held part of the shared expert")
        };
        let inner = |part: usize| sc.inner_parts.offset((part - held.first) * sent.bytes);

        // 1. 100% GPU multi-band expert plan + W1W3 + shared expert gate/up.
        let began = profile::begin(gpu, stream)?;
        prefill.plan(
            gpu, sc.chosen, sc.weights, rows, s.top_k, s.experts, part_rows, stream,
        )?;
        let (codes, scales) = big.input();
        for part in held.range() {
            prefill.w1w3(
                gpu,
                &slab(part)?,
                codes,
                scales,
                inner(part),
                inner(part).offset(sent.scales),
                rows,
                s.top_k,
                s.experts,
                part_rows,
                s.hidden,
                s.swiglu_limit,
                stream,
            )?;
            let to = inner(part).offset(sent.shared);
            if prefill.can_shared_w1w3(part_rows, s.hidden) {
                let sw1 = super::weights::row_part_held(&w.shared_w1, held, part);
                let sw3 = super::weights::row_part_held(&w.shared_w3, held, part);
                prefill.shared_w1w3_swiglu_mx(
                    gpu,
                    codes,
                    scales,
                    sw1,
                    sw3,
                    to,
                    to.offset(rows * part_rows),
                    rows,
                    part_rows,
                    s.hidden,
                    s.swiglu_limit,
                    stream,
                )?;
            } else {
                let [w1, w3, _] = shared(part)?;
                let act = sc.gemm.coded(gpu, codes, scales, rows, s.hidden, stream)?;
                let up = sc.shared_gate_up.offset(rows * part_rows * 2);
                w1.gemm(act, sc.shared_gate_up, rows, stream)?;
                w3.gemm(act, up, rows, stream)?;
                let gate_up = GateUp {
                    base: sc.shared_gate_up,
                    up_offset: rows * part_rows,
                    row_stride: part_rows,
                };
                moe_grouped::activate_codes(
                    gpu,
                    &k.moe,
                    gate_up,
                    spark_runtime::gpu::DevicePtr::NULL,
                    to,
                    to.offset(rows * part_rows),
                    rows,
                    part_rows,
                    s.swiglu_limit,
                    stream,
                )?;
            }
        }
        profile::end(gpu, stream, "experts in", began)?;

        // 2. Banded L2-resident W2 per output stripe with overlapped collectives.
        let stripe_bytes = rows * part_n * 2;
        let can_overlap = comm.is_some() && !held.is_whole();
        let slice_bytes = stripe_bytes / held.total;
        let use_rs = can_overlap
            && own.is_some_and(|o| {
                held.count == 1 && rows.is_multiple_of(held.total) && o.each * held.total == rows
            })
            && comm.is_some_and(|c| c.supports_reduce_scatter_async(slice_bytes));
        let last_part = held.first + held.count - 1;

        let began = profile::begin(gpu, stream)?;
        let use_direct = std::env::var_os("ATLAS_DSV41_W2_FP32").is_none()
            && held.count == 1
            && s.hidden == 5120
            && part_n == 1280
            && w.shared_w2[held.first].is_some();
        let use_sub20 = use_direct
            && std::env::var("ATLAS_DSV41_W2_SUB20").as_deref() == Ok("1")
            && gemm.shared_w2_256[held.first].is_some();
        let sub_bytes_256 = rows * 256 * 2;
        let send_rs = |slot: usize, buf: DevicePtr, qbytes: usize, st_bytes: usize, rs: bool| -> Result<()> {
            sc.beside.send(gpu, slot, stream, |s| {
                if rs {
                    let ok = comm.expect("comm").reduce_scatter_async(
                        buf.0,
                        qbytes as i64,
                        qbytes,
                        s,
                    )?;
                    ensure!(
                        ok,
                        "deepseek_v41: reduce_scatter_async refused after supports check"
                    );
                    Ok(())
                } else {
                    parts::all_reduce_bf16(comm, held, buf, st_bytes, s)
                }
            })
        };
        let use_pin512 = use_direct
            && !use_sub20
            && rows > 4096
            && std::env::var_os("ATLAS_DSV41_W2_PIN").is_some();
        let (pin_ptr, pin_bytes) = if use_sub20 {
            (sc.shared_out, sub_bytes_256)
        } else if use_pin512 {
            (
                sc.shared_out,
                rows.min(super::moe_prefill::PM_BAND_M) * 512 * 2,
            )
        } else if !use_direct {
            (prefill.band_ptr(), prefill.band_pin_bytes(rows))
        } else {
            (DevicePtr::NULL, 0)
        };
        if pin_bytes > 0 {
            gpu.set_l2_persist_window(stream, pin_ptr, pin_bytes)?;
        }
        let w2_res = (|| -> Result<()> {
            if use_direct && !use_sub20 {
                // Direct L2-banded BF16 W2:
                // - `rows > 4096`: L2-pinned contiguous `[band_rows, 512]` at `sc.shared_out`
                //   (`<= 16.1 MiB`, `missProp = NORMAL` so W2 weights share remaining normal L2)
                //   with 1-barrier BF16 epilogue + `scatter_band_ef` into `y_stripe` (-110..125 ms!).
                // - `rows <= 4096`: `[rows, 1280]` (`<= 10 MiB`) fits directly in L2 (`NT=5`).
                let part = held.first;
                let slab = slab(part)?;
                let sh_w2 = w.shared_w2[part].context("held shared_w2")?;
                let sh_codes = inner(part).offset(sent.shared);
                let sh_scales = sh_codes.offset(rows * part_rows);
                for stripe in 0..PARTS {
                    let y_stripe = sc.moe_out.offset(stripe * stripe_bytes);
                    if use_pin512 {
                        prefill.w2_sub_stripe_pinned(
                            gpu,
                            &slab,
                            inner(part),
                            inner(part).offset(sent.scales),
                            sh_codes,
                            sh_scales,
                            sh_w2,
                            sc.shared_out,
                            y_stripe,
                            rows,
                            s.top_k,
                            stripe * part_n,
                            part_n / 256,
                            part_n,
                            stream,
                        )?;
                    } else {
                        prefill.w2_sub_stripe_fused(
                            gpu,
                            &slab,
                            inner(part),
                            inner(part).offset(sent.scales),
                            sh_codes,
                            sh_scales,
                            sh_w2,
                            y_stripe,
                            rows,
                            s.top_k,
                            stripe * part_n,
                            part_n / 256,
                            part_n,
                            stripe,
                            stream,
                        )?;
                    }
                    if can_overlap {
                        send_rs(stripe, y_stripe, slice_bytes, stripe_bytes, use_rs)?;
                    }
                }
                return Ok(());
            }
            if use_sub20 {
                let part = held.first;
                let slab = slab(part)?;
                let sh_w2_256 = gemm.shared_w2_256[part]
                    .as_ref()
                    .context("held shared_w2_256")?;
                let sh_codes = inner(part).offset(sent.shared);
                let sh_scales = sh_codes.offset(rows * part_rows);
                let sh_act = sc
                    .gemm
                    .coded(gpu, sh_codes, sh_scales, rows, part_rows, stream)?;
                // Single L2-pinned `[rows, 256]` BF16 staging buffer (`<= 16 MiB`)
                // reused across all 20 sub-stripes, scattered with `evict_first`
                // into the 4 `[rows, 1280]` output stripes -> only 4 collectives/layer.
                let y256 = sc.shared_out;
                for stripe in 0..PARTS {
                    let y_stripe = sc.moe_out.offset(stripe * stripe_bytes);
                    for j in 0..5 {
                        let c = stripe * 5 + j;
                        sh_w2_256[c].gemm(sh_act, y256, rows, stream)?;
                        prefill.w2_sub256_direct(
                            gpu,
                            &slab,
                            inner(part),
                            inner(part).offset(sent.scales),
                            y256,
                            rows,
                            s.top_k,
                            c * 256,
                            stream,
                        )?;
                        prefill.scatter_sub256_ef(gpu, y256, y_stripe, rows, j, stream)?;
                    }
                    if can_overlap {
                        send_rs(stripe, y_stripe, slice_bytes, stripe_bytes, use_rs)?;
                    }
                }
                return Ok(());
            }
            for part in held.range() {
                if part > held.first {
                    prefill.reset_w2_counters(gpu, stream)?;
                }
                let slab = slab(part)?;
                let [_, _, w2] = shared(part)?;
                let shared_codes = inner(part).offset(sent.shared);
                let shared_scales = shared_codes.offset(rows * part_rows);
                let shared_act =
                    sc.gemm
                        .coded(gpu, shared_codes, shared_scales, rows, part_rows, stream)?;
                w2.gemm(shared_act, sc.shared_out, rows, stream)?;
                let accumulate = part > held.first;
                for stripe in 0..PARTS {
                    let y = sc.moe_out.offset(stripe * stripe_bytes);
                    prefill.w2_stripe(
                        gpu,
                        &slab,
                        inner(part),
                        inner(part).offset(sent.scales),
                        sc.shared_out,
                        y,
                        rows,
                        s.top_k,
                        s.hidden,
                        stripe,
                        accumulate,
                        stream,
                    )?;
                    if can_overlap && part == last_part {
                        send_rs(stripe, y, slice_bytes, stripe_bytes, use_rs)?;
                    }
                }
            }
            Ok(())
        })();
        if pin_bytes > 0 {
            let _ = gpu.set_l2_persist_window(stream, spark_runtime::gpu::DevicePtr::NULL, 0);
        }
        w2_res?;
        profile::end(gpu, stream, "experts out", began)?;

        // 3. Wait for overlapped per-stripe collectives.
        if can_overlap {
            return profile::stage(gpu, stream, "allreduce", || {
                sc.beside.brought(gpu, PARTS - 1, stream)
            });
        }
        Ok(())
    }
}
