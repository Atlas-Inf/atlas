// SPDX-License-Identifier: AGPL-3.0-only

//! The attention's last projection for a few rows.
//!
//! wo_b reads the low-rank output of every group, and the groups are the
//! parts': cut by its rows, as a batch's is, it waits for a gather of that
//! output, and its own output is gathered again. A decode step paid for
//! both in every layer. Cut by its columns, a part multiplies the low-rank
//! output it has just computed by its quarter of every row, which is the
//! same weight bytes, and leaves an FP32 partial of every output value. The
//! ranks gather the partials once, and each adds them in part order and
//! rounds: `BF16(((p0 + p1) + p2) + p3)`, whichever Spark computed them.

use anyhow::{Context, Result, ensure};
use spark_comm::CommBackend;
use spark_runtime::gpu::GpuBackend;

use super::block::Block;
use super::gemm::{GemmWeights, Input, Sent};
use super::l3::{self, GemvOutMode};
use super::ops::{self, HEAD_DIM};
use super::owned::{self, Owned};
use super::parts::{self, PARTIAL_ROWS, PARTS};
use super::profile;

impl Block {
    /// wo_b of `rows` rows whose low-rank output the parts held have left in
    /// the scratch, into the attention's output in its four parts.
    pub(super) fn output_few(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        comm: Option<&dyn CommBackend>,
        stream: u64,
    ) -> Result<()> {
        self.output_few_async(gpu, rows, comm, None, stream)
    }

    pub(super) fn output_few_async(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        comm: Option<&dyn CommBackend>,
        async_streams: Option<spark_runtime::gpu::DevicePtr>,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.attn,
        );
        let held = self.shared.held;
        ensure!(
            w.wo_b.n == s.hidden && w.wo_b.k == s.o_groups * s.o_rank,
            "wo_b [{}, {}]",
            w.wo_b.n,
            w.wo_b.k
        );
        if let Some(l1) = self.l1_for(rows) {
            let use_bf16_ar = !l3::exact_f32_reduce() && held.count == 1;
            let began = profile::begin(gpu, stream)?;
            if use_bf16_ar {
                let part = held.first;
                let width = held.group_range(s.o_groups, part).len() * s.o_rank;
                let cols = l1.wo_b_columns[part].context("held L1 wo_b columns")?;
                l3::fp8_gemv_mx(
                    gpu,
                    &k.l3,
                    sc.l3.o_low_q,
                    sc.l3.o_low_sf,
                    cols,
                    sc.attn_out,
                    rows,
                    s.hidden,
                    width,
                    s.hidden,
                    GemvOutMode::Bf16SublayerParts,
                    stream,
                )?;
                profile::end(gpu, stream, "output projections", began)?;
                if let Some(streams) = async_streams {
                    return profile::stage(gpu, stream, "allreduce", || {
                        self.overlap_ar_hc_attn(gpu, rows, streams, comm, stream)
                    });
                }
                return profile::stage(gpu, stream, "allreduce", || {
                    parts::all_reduce_bf16(comm, held, sc.attn_out, rows * s.hidden * 2, stream)
                });
            }
            let partial = rows * s.hidden * 4;
            for part in held.range() {
                let g_range = held.group_range(s.o_groups, part);
                let width = g_range.len() * s.o_rank;
                let low = sc.o_low.offset(g_range.start * rows * s.o_rank * 2);
                l3::act_quant_mx(
                    gpu,
                    &k.l3,
                    low,
                    sc.l3.act_q,
                    sc.l3.act_sf,
                    rows,
                    width,
                    stream,
                )?;
                let cols = l1.wo_b_columns[part].context("held L1 wo_b columns")?;
                l3::fp8_gemv_mx(
                    gpu,
                    &k.l3,
                    sc.l3.act_q,
                    sc.l3.act_sf,
                    cols,
                    sc.attn_partial.offset(part * partial),
                    rows,
                    s.hidden,
                    width,
                    s.hidden,
                    GemvOutMode::F32RowMajor,
                    stream,
                )?;
            }
            profile::end(gpu, stream, "output projections", began)?;
            profile::stage(gpu, stream, "gather", || {
                parts::gather(
                    gpu,
                    comm,
                    held,
                    sc.attn_partial,
                    sc.gather_recv,
                    partial,
                    partial,
                    stream,
                )
            })?;
            return parts::round_n(
                gpu,
                &k.parts,
                sc.attn_partial,
                sc.attn_out,
                rows * s.hidden,
                rows,
                s.hidden,
                0,
                rows,
                held.total,
                stream,
            );
        }
        for first in (0..rows).step_by(PARTIAL_ROWS) {
            let turn = (rows - first).min(PARTIAL_ROWS);
            let partial = turn * s.hidden * 4;
            let began = profile::begin(gpu, stream)?;
            for part in held.range() {
                let g_range = held.group_range(s.o_groups, part);
                let width = g_range.len() * s.o_rank;
                // The part's own output rounded to FP8 once, where it lies:
                // a scale block is 32 values of one part.
                let low = sc
                    .o_low
                    .offset((g_range.start * rows + first * g_range.len()) * s.o_rank * 2);
                let quant = k.cache.fp8_quant_dequant;
                ops::fp8_quant_dequant(gpu, quant, low, low, turn * width, stream)?;
                let columns = w.wo_b_columns[part].context("a held part of wo_b's columns")?;
                parts::project_rows(
                    gpu,
                    k.parts.fp8_f32,
                    low,
                    columns.data,
                    columns.scales,
                    sc.attn_partial.offset(part * partial),
                    4,
                    s.hidden,
                    turn,
                    s.hidden,
                    width,
                    stream,
                )?;
            }
            profile::end(gpu, stream, "output projections", began)?;
            profile::stage(gpu, stream, "gather", || {
                let recv = sc.gather_recv;
                parts::gather(
                    gpu,
                    comm,
                    held,
                    sc.attn_partial,
                    recv,
                    partial,
                    partial,
                    stream,
                )
            })?;
            parts::round_n(
                gpu,
                &k.parts,
                sc.attn_partial,
                sc.attn_out,
                turn * s.hidden,
                turn,
                s.hidden,
                first,
                rows,
                held.total,
                stream,
            )?;
        }
        Ok(())
    }

    /// Gather low-rank `wo_a` codes and run `wo_b` GEMM (with CED owned-row
    /// `codes_home` / `owned::to_owners` when applicable).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn output_wide_gemm(
        &self,
        gpu: &dyn GpuBackend,
        g: &GemmWeights,
        rows: usize,
        comm: Option<&dyn CommBackend>,
        own: Option<Owned>,
        g0_sent: bool,
        wo_a_fused: bool,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w, held) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights.attn,
            self.shared.held,
        );
        if held.is_three() || wo_a_fused {
            let part = held.first;
            let groups = held.group_range(s.o_groups, part).len();
            let width = groups * s.o_rank;
            let part_n = s.hidden / PARTS;
            let stripe_bytes = rows * part_n * 2;
            let can_overlap = comm.is_some() && !held.is_whole();
            let slice_bytes = stripe_bytes / held.total;
            let use_rs = can_overlap
                && own.is_some_and(|o| {
                    held.count == 1
                        && rows.is_multiple_of(held.total)
                        && o.each * held.total == rows
                })
                && comm.is_some_and(|c| c.supports_reduce_scatter_async(slice_bytes));
            static NO_WOB_STRIPES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let allow_stripes = rows >= 256
                && !*NO_WOB_STRIPES.get_or_init(|| {
                    std::env::var("ATLAS_DSV41_NO_WOB_STRIPES").as_deref() == Ok("1")
                });
            let began = profile::begin(gpu, stream)?;
            let act = if wo_a_fused {
                sc.gemm.act()
            } else {
                let low_in = Input {
                    x: sc.o_low,
                    stride: s.o_rank,
                    piece: s.o_rank,
                    piece_stride: rows * s.o_rank,
                };
                sc.gemm.quantize(gpu, low_in, rows, width, stream)?
            };
            if allow_stripes
                && let Some(stripes) = g.wo_b_col_stripes[part].as_ref()
            {
                for (stripe, block) in stripes.iter().enumerate() {
                    let y = sc.attn_out.offset(stripe * stripe_bytes);
                    block.gemm(act, y, rows, stream)?;
                    if can_overlap {
                        sc.beside.send(gpu, stripe, stream, |bs| {
                            if use_rs {
                                ensure!(
                                    comm.expect("comm").reduce_scatter_async(
                                        y.0,
                                        slice_bytes as i64,
                                        slice_bytes,
                                        bs,
                                    )?,
                                    "deepseek_v41: attn reduce_scatter_async refused"
                                );
                                Ok(())
                            } else {
                                parts::all_reduce_bf16(comm, held, y, stripe_bytes, bs)
                            }
                        })?;
                    }
                }
                profile::end(gpu, stream, "output projections", began)?;
                if can_overlap {
                    return profile::stage(gpu, stream, "allreduce", || {
                        sc.beside.brought(gpu, PARTS - 1, stream)
                    });
                }
                return Ok(());
            }
            let wo_b_col = g.wo_b_columns[part]
                .as_ref()
                .context("column-split wo_b_columns")?;
            wo_b_col.gemm(act, sc.shared_out, rows, stream)?;
            l3::rows_to_parts(
                gpu,
                &k.l3,
                sc.shared_out,
                sc.attn_out,
                rows,
                s.hidden,
                stream,
            )?;
            profile::end(gpu, stream, "output projections", began)?;
            return profile::stage(gpu, stream, "allreduce", || {
                if use_rs {
                    let comm = comm.expect("comm");
                    for stripe in 0..PARTS {
                        let y = sc.attn_out.offset(stripe * stripe_bytes);
                        ensure!(
                            comm.reduce_scatter_async(
                                y.0,
                                slice_bytes as i64,
                                slice_bytes,
                                stream,
                            )?,
                            "deepseek_v41: attn reduce_scatter_async refused"
                        );
                    }
                    Ok(())
                } else {
                    parts::all_reduce_bf16(comm, held, sc.attn_out, rows * s.hidden * 2, stream)
                }
            });
        }
        let groups = s.o_groups / PARTS;
        let (width, part_n) = (groups * s.o_rank, s.hidden / PARTS);
        ensure!(
            w.wo_b.n == s.hidden && w.wo_b.k == PARTS * width,
            "wo_b [{}, {}]",
            w.wo_b.n,
            w.wo_b.k
        );
        let sent = Sent::new(rows, groups, s.o_rank);
        let whole = g.wo_b.iter().all(Option::is_some);
        if let Some(own) = own.filter(|own| whole && held.count == 1 && own.each * PARTS == rows) {
            let sent_ok = if g0_sent {
                sc.beside.send(gpu, 1, stream, |bs| {
                    ensure!(
                        self.codes_home_group(comm, own, sent, rows, 1, bs)?,
                        "layer {}: overlapped all-to-all declined group 1",
                        self.index
                    );
                    Ok(())
                })?;
                sc.beside.brought(gpu, 1, stream)?;
                true
            } else {
                self.codes_home(comm, own, sent, rows, stream)?
            };
            if sent_ok {
                let began = profile::begin(gpu, stream)?;
                let mine = own.first..own.first + own.count;
                let act = sc
                    .gemm
                    .gathered_rows(gpu, sc.o_low, sent, rows, mine, stream)?;
                for (part, block) in g.wo_b.iter().flatten().enumerate() {
                    let out = sc.attn_out.offset((part * rows + own.first) * part_n * 2);
                    block.gemm(act, out, own.count, stream)?;
                }
                return profile::end(gpu, stream, "output projections", began);
            }
        }
        profile::stage(gpu, stream, "gather", || {
            let recv = sc.gather_recv;
            parts::gather(
                gpu, comm, held, sc.o_low, recv, sent.bytes, sent.bytes, stream,
            )
        })?;
        let began = profile::begin(gpu, stream)?;
        for part in held.range() {
            let out = sc.attn_out.offset(part * rows * part_n * 2);
            let act = sc.gemm.gathered(gpu, sc.o_low, sent, rows, stream)?;
            let block = g.wo_b[part].as_ref().context("a held part of wo_b")?;
            block.gemm(act, out, rows, stream)?;
        }
        profile::end(gpu, stream, "output projections", began)?;
        profile::stage(gpu, stream, "gather", || {
            let (recv, bytes) = (sc.gather_recv, part_n * 2);
            match own {
                Some(own) => {
                    owned::to_owners(gpu, comm, held, own, sc.attn_out, recv, rows, bytes, stream)
                }
                None => parts::gather(
                    gpu,
                    comm,
                    held,
                    sc.attn_out,
                    recv,
                    rows * bytes,
                    rows * bytes,
                    stream,
                ),
            }
        })
    }

    /// Batched `wo_a` + `wo_b` output projections for ragged multi-seq verify.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn output_multi_rows(
        &self,
        gpu: &dyn GpuBackend,
        gemm: Option<&GemmWeights>,
        r_total: usize,
        comm: Option<&dyn CommBackend>,
        async_streams: Option<spark_runtime::gpu::DevicePtr>,
        attn_pre_quantized: bool,
        stream: u64,
    ) -> Result<()> {
        let (s, k, sc, w, held) = (
            &self.shared.shape,
            &self.shared.kernels,
            &self.shared.scratch,
            &self.weights,
            self.shared.held,
        );
        let group_in = s.heads / s.o_groups * HEAD_DIM;
        let base_h = held.held_heads_range(s.heads, s.o_groups).start;
        // Fast single-AllReduce path for `R >= 17` on TP=3/4 (`held.count == 1`):
        // local `wo_a` -> single-pass quantize -> `wo_b_columns` GEMM -> `rows_to_parts` -> 1 BF16 AR.
        // Eliminates 40 RDMA gathers/step compared to gather(o_low) + row-split wo_b + gather(attn_out).
        if let Some(g) = gemm
            && held.count == 1
            && !l3::exact_f32_reduce()
            && let Some(wo_b_col) = g.wo_b_columns[held.first].as_ref()
        {
            let part = held.first;
            let g_range = held.group_range(s.o_groups, part);
            let groups = g_range.len();
            let attended = sc.attended;
            let width = groups * s.o_rank;
            let began = profile::begin(gpu, stream)?;
            for group in 0..groups {
                let block = g.wo_a[g_range.start + group]
                    .as_ref()
                    .context("a held group of wo_a")?;
                let x = Input::rows(attended.offset(group * group_in * 2), groups * group_in);
                let out = sc.o_low.offset(group * r_total * s.o_rank * 2);
                sc.gemm.project(gpu, x, block, out, r_total, stream)?;
            }
            let low_in = Input {
                x: sc.o_low,
                stride: s.o_rank,
                piece: s.o_rank,
                piece_stride: r_total * s.o_rank,
            };
            let act = sc.gemm.quantize(gpu, low_in, r_total, width, stream)?;
            wo_b_col.gemm(act, sc.shared_out, r_total, stream)?;
            l3::rows_to_parts(
                gpu,
                &k.l3,
                sc.shared_out,
                sc.attn_out,
                r_total,
                s.hidden,
                stream,
            )?;
            profile::end(gpu, stream, "output projections", began)?;
            return profile::stage(gpu, stream, "allreduce", || {
                parts::all_reduce_bf16(comm, held, sc.attn_out, r_total * s.hidden * 2, stream)
            });
        }
        for part in held.range() {
            let h_range = held.heads_range(s.heads, s.o_groups, part);
            let g_range = held.group_range(s.o_groups, part);
            let groups = g_range.len();
            let of_held = (h_range.start - base_h) * sc.rows * HEAD_DIM * 2;
            let attended = sc.attended.offset(of_held);
            let low = g_range.start * s.o_rank;
            let o_low = sc.o_low.offset(g_range.start * r_total * s.o_rank * 2);
            match gemm {
                Some(g) if held.is_three() => {
                    for group in 0..groups {
                        let block = g.wo_a[g_range.start + group]
                            .as_ref()
                            .context("a held group of wo_a")?;
                        let x =
                            Input::rows(attended.offset(group * group_in * 2), groups * group_in);
                        let out = sc.o_low.offset(group * r_total * s.o_rank * 2);
                        sc.gemm.project(gpu, x, block, out, r_total, stream)?;
                    }
                }
                Some(g) => {
                    let sent = Sent::new(r_total, groups, s.o_rank);
                    let (to, values) = (sc.o_low.offset(part * sent.bytes), sc.gather_recv);
                    for group in 0..groups {
                        let block = g.wo_a[g_range.start + group]
                            .as_ref()
                            .context("a held group of wo_a")?;
                        let x =
                            Input::rows(attended.offset(group * group_in * 2), groups * group_in);
                        sc.gemm.project(gpu, x, block, values, r_total, stream)?;
                        let at = group * r_total * s.o_rank;
                        let scales = to.offset(sent.scales + at / 32);
                        sc.gemm.codes(
                            gpu,
                            values,
                            to.offset(at),
                            scales,
                            r_total,
                            s.o_rank,
                            stream,
                        )?;
                    }
                }
                None => match self.l1_for(r_total) {
                    Some(l1) => self.project_wo_a_l1_mx(
                        gpu,
                        l1,
                        part,
                        attended,
                        o_low,
                        r_total,
                        attn_pre_quantized,
                        stream,
                    )?,
                    None => {
                        let quant = k.cache.fp8_quant_dequant;
                        ops::fp8_quant_dequant(
                            gpu,
                            quant,
                            attended,
                            attended,
                            r_total * groups * group_in,
                            stream,
                        )?;
                        parts::project_groups(
                            gpu,
                            k.parts.fp8_groups,
                            attended,
                            w.attn.wo_a.rows_from(low),
                            o_low,
                            r_total,
                            groups,
                            s.o_rank,
                            group_in,
                            stream,
                        )?;
                    }
                },
            }
        }
        match gemm {
            Some(g) if held.is_three() => {
                self.output_wide_gemm(gpu, g, r_total, comm, None, false, false, stream)
            }
            Some(g) => {
                let groups = s.o_groups / PARTS;
                let part_n = s.hidden / PARTS;
                let sent = Sent::new(r_total, groups, s.o_rank);
                profile::stage(gpu, stream, "gather", || {
                    parts::gather(
                        gpu,
                        comm,
                        held,
                        sc.o_low,
                        sc.gather_recv,
                        sent.bytes,
                        sent.bytes,
                        stream,
                    )
                })?;
                for part in held.range() {
                    let out = sc.attn_out.offset(part * r_total * part_n * 2);
                    let act = sc.gemm.gathered(gpu, sc.o_low, sent, r_total, stream)?;
                    let block = g.wo_b[part].as_ref().context("a held part of wo_b")?;
                    block.gemm(act, out, r_total, stream)?;
                }
                profile::stage(gpu, stream, "gather", || {
                    let bytes = r_total * part_n * 2;
                    parts::gather(
                        gpu,
                        comm,
                        held,
                        sc.attn_out,
                        sc.gather_recv,
                        bytes,
                        bytes,
                        stream,
                    )
                })
            }
            None => profile::stage(gpu, stream, "output_few multi_rows", || {
                self.output_few_async(gpu, r_total, comm, async_streams, stream)
            }),
        }
    }
}
