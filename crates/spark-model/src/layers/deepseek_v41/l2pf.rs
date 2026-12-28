// SPDX-License-Identifier: AGPL-3.0-only

//! Side-stream paced L2 weight prefetch (`dsv41_l2pf`) overlapped with RDMA
//! collectives and sparse attention during DeepSeek-V4.1 decode/verify steps
//! (`1 <= rows <= 16`).
//!
//! Forks 1 warp of paced `cp.async.bulk.prefetch.L2.global` onto
//! `sc.beside.bg_stream` without blocking the main compute stream, harvesting
//! idle LPDDR5X bandwidth during `qk_gather`, `sparse_attn`, `attn_ar`, and
//! `ffn_ar` with zero critical-path overrun. Rejoined once per graph boundary.

use std::sync::OnceLock;

use anyhow::Result;
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::block::Block;
use super::hc;
use super::l3::{L3_DECODE_MAX_M, L3_WIDE_L1_MAX_M};
use super::parts;

/// Byte offset inside `sc.l3.ks_counters` (1024 B) reserved for `hc_mix_fused`.
const HC_MIX_COUNTER_OFF: usize = 512;

/// Per-window L2PF budgets (8 KiB chunks) and chunk pacing (`ns_chunk`).
#[derive(Clone, Copy)]
struct L2pfCfg {
    qk_gather: u32,
    sparse_attn: u32,
    attn_ar: u32,
    ffn_ar: u32,
    ns_chunk: u32,
}

fn l2pf_cfg() -> L2pfCfg {
    static CFG: OnceLock<L2pfCfg> = OnceLock::new();
    *CFG.get_or_init(|| {
        let def = L2pfCfg {
            qk_gather: 1024,
            sparse_attn: 0,
            attn_ar: 1024,
            ffn_ar: 1024,
            ns_chunk: 28,
        };
        let raw = std::env::var("ATLAS_DSV41_L2PF").ok();
        match raw.as_deref().map(str::trim) {
            Some("0" | "off" | "false") => L2pfCfg {
                qk_gather: 0,
                sparse_attn: 0,
                attn_ar: 0,
                ffn_ar: 0,
                ns_chunk: 41,
            },
            Some(s) if !s.is_empty() => {
                let vals: Vec<u32> = s
                    .split(',')
                    .filter_map(|p| p.trim().parse::<u32>().ok())
                    .collect();
                match vals.as_slice() {
                    [a] => L2pfCfg {
                        qk_gather: *a,
                        sparse_attn: *a,
                        attn_ar: *a,
                        ffn_ar: *a,
                        ns_chunk: 41,
                    },
                    [a, b, c] => L2pfCfg {
                        qk_gather: *a,
                        sparse_attn: 0,
                        attn_ar: *b,
                        ffn_ar: *c,
                        ns_chunk: 41,
                    },
                    [a, b, c, d] => L2pfCfg {
                        qk_gather: *a,
                        sparse_attn: *b,
                        attn_ar: *c,
                        ffn_ar: *d,
                        ns_chunk: 41,
                    },
                    [a, b, c, d, ns] => L2pfCfg {
                        qk_gather: *a,
                        sparse_attn: *b,
                        attn_ar: *c,
                        ffn_ar: *d,
                        ns_chunk: (*ns).max(1),
                    },
                    _ => def,
                }
            }
            _ => def,
        }
    })
}

impl Block {
    #[allow(clippy::too_many_arguments)]
    fn launch_l2pf(
        &self,
        gpu: &dyn GpuBackend,
        ranges: [(DevicePtr, usize); 4],
        budget: u32,
        ns_chunk: u32,
        arrived: DevicePtr,
        started: DevicePtr,
        wait_started: bool,
        stream: u64,
    ) -> Result<()> {
        if budget == 0 || ranges.iter().all(|&(p, n)| p.is_null() || n < 16) {
            return Ok(());
        }
        KernelLaunch::new(gpu, self.shared.kernels.l3.l2pf)
            .grid([1, 1, 1])
            .block([32, 1, 1])
            .arg_ptr(ranges[0].0)
            .arg_u32(ranges[0].1 as u32)
            .arg_ptr(ranges[1].0)
            .arg_u32(ranges[1].1 as u32)
            .arg_ptr(ranges[2].0)
            .arg_u32(ranges[2].1 as u32)
            .arg_ptr(ranges[3].0)
            .arg_u32(ranges[3].1 as u32)
            .arg_u32(budget)
            .arg_u32(ns_chunk)
            .arg_ptr(arrived)
            .arg_ptr(started)
            .arg_u32(u32::from(wait_started))
            .launch(stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn fork_l2pf_bg(
        &self,
        gpu: &dyn GpuBackend,
        slot: usize,
        ranges: [(DevicePtr, usize); 4],
        budget: u32,
        ns_chunk: u32,
        arrived: DevicePtr,
        started: DevicePtr,
        wait_started: bool,
        stream: u64,
    ) -> Result<()> {
        if budget == 0 || ranges.iter().all(|&(p, n)| p.is_null() || n < 16) {
            return Ok(());
        }
        self.shared
            .scratch
            .beside
            .send_bg_async(gpu, slot, stream, |bg| {
                self.launch_l2pf(
                    gpu,
                    ranges,
                    budget,
                    ns_chunk,
                    arrived,
                    started,
                    wait_started,
                    bg,
                )
            })
    }

    /// Join any unjoined side-stream L2 prefetch work into `stream`.
    pub(super) fn join_l2pf_bg(&self, gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
        self.shared.scratch.beside.join_bg_if_dirty(gpu, stream)
    }

    /// Prefetch `wo_b` (or `wo_a` + `wo_b` at M=1) into L2 on `bg_stream` during `sparse_attn`.
    pub(super) fn prefetch_attn_out(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        stream: u64,
    ) -> Result<()> {
        let cfg = l2pf_cfg();
        if rows <= L3_WIDE_L1_MAX_M && cfg.sparse_attn > 0 && !self.attn_l2pf[2].0.is_null() {
            let ranges = if rows == 1 {
                [
                    self.attn_l2pf[1],
                    self.attn_l2pf[2],
                    (DevicePtr::NULL, 0),
                    (DevicePtr::NULL, 0),
                ]
            } else {
                [
                    self.attn_l2pf[2],
                    (DevicePtr::NULL, 0),
                    (DevicePtr::NULL, 0),
                    (DevicePtr::NULL, 0),
                ]
            };
            self.fork_l2pf_bg(
                gpu,
                4,
                ranges,
                cfg.sparse_attn,
                cfg.ns_chunk,
                DevicePtr::NULL,
                DevicePtr::NULL,
                false,
                stream,
            )?;
        }
        Ok(())
    }

    /// Gather TP-split `qk_parts`, forking stop-on-arrival `dsv41_l2pf(attn_l2pf)`
    /// onto `bg_stream` during decode/verify (`rows <= 16`).
    pub(super) fn gather_qk_l1(
        &self,
        gpu: &dyn GpuBackend,
        comm: Option<&dyn CommBackend>,
        rows: usize,
        part_bytes: usize,
        stream: u64,
    ) -> Result<()> {
        let (sc, held) = (&self.shared.scratch, self.shared.held);
        let cfg = l2pf_cfg();
        if rows <= L3_DECODE_MAX_M
            && cfg.qk_gather > 0
            && !self.attn_l2pf[0].0.is_null()
            && let Some((finished, arrived)) = comm.and_then(|c| c.collective_progress_ptrs())
        {
            let ranges = if rows == 1 {
                self.attn_l2pf
            } else {
                [
                    self.attn_l2pf[1],
                    self.attn_l2pf[2],
                    self.attn_l2pf[0],
                    (DevicePtr::NULL, 0),
                ]
            };
            self.fork_l2pf_bg(
                gpu,
                3,
                ranges,
                cfg.qk_gather,
                cfg.ns_chunk,
                DevicePtr(arrived),
                DevicePtr(finished),
                true,
                stream,
            )?;
        }
        parts::gather(
            gpu,
            comm,
            held,
            sc.l3.qk_parts,
            sc.gather_recv,
            part_bytes,
            part_bytes,
            stream,
        )
    }

    /// Overlap attention `all_reduce_bf16` on high-priority `sc.beside.stream`
    /// (slot 0) with fused `hc::mix_fused` on `stream`, then stop-on-arrival
    /// `dsv41_l2pf(router + shared)` on `bg_stream` for any remaining AR tail.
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
        let cfg = l2pf_cfg();
        if rows <= L3_WIDE_L1_MAX_M
            && cfg.attn_ar > 0
            && let Some((finished, arrived)) = comm.and_then(|c| c.collective_progress_ptrs())
        {
            let mut ranges = self.ffn_l2pf;
            let gate_base = if rows <= 6 {
                w.moe.gate
            } else {
                w.l1.as_ref().and_then(|l| l.gate_l2).unwrap_or(w.moe.gate)
            };
            if held.count == 1 && s.experts.is_multiple_of(held.total) {
                let part_bytes = (s.experts / held.total) * s.hidden * 2;
                ranges[0] = (gate_base.offset(held.first * part_bytes), part_bytes);
            } else {
                ranges[0].0 = gate_base;
            }
            self.fork_l2pf_bg(
                gpu,
                5,
                ranges,
                cfg.attn_ar,
                cfg.ns_chunk,
                DevicePtr(arrived),
                DevicePtr(finished),
                true,
                stream,
            )?;
        }
        if rows <= L3_WIDE_L1_MAX_M {
            hc::mix_fused(
                gpu,
                &k.hc,
                &s.hc,
                &w.hc_attn,
                streams,
                sc.hc_partials,
                sc.l3.ks_counters.offset(HC_MIX_COUNTER_OFF),
                sc.site_pre,
                sc.post,
                sc.comb,
                rows,
                stream,
            )?;
        } else {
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
            )?;
        }
        Ok(())
    }

    /// Overlap MoE `all_reduce_bf16` on high-priority `sc.beside.stream` (slot 1)
    /// with fused `hc::mix_fused` on `stream`, then stop-on-arrival
    /// `dsv41_l2pf(next_layer wq_a/wkv/wq_b)` on `bg_stream` for any remaining AR tail.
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
        let cfg = l2pf_cfg();
        if rows <= L3_WIDE_L1_MAX_M
            && cfg.ffn_ar > 0
            && let Some((finished, arrived)) = comm.and_then(|c| c.collective_progress_ptrs())
        {
            self.fork_l2pf_bg(
                gpu,
                6,
                self.next_l2pf,
                cfg.ffn_ar,
                cfg.ns_chunk,
                DevicePtr(arrived),
                DevicePtr(finished),
                true,
                stream,
            )?;
        }
        if rows <= L3_WIDE_L1_MAX_M {
            hc::mix_fused(
                gpu,
                &k.hc,
                &s.hc,
                &w.hc_ffn,
                streams,
                sc.hc_partials,
                sc.l3.ks_counters.offset(HC_MIX_COUNTER_OFF),
                pre_out,
                sc.post,
                sc.comb,
                rows,
                stream,
            )?;
        } else {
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
            )?;
        }
        Ok(())
    }
}
