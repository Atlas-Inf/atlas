// SPDX-License-Identifier: AGPL-3.0-only

//! In-window paced L2 weight prefetch (`dsv41_l2pf`) overlapped with RDMA
//! collectives during DeepSeek-V4.1 decode/verify steps (`1 <= rows <= 16`).
//!
//! Launches 1 warp of paced `cp.async.bulk.prefetch.L2.global` on the main
//! stream *between* launching an RDMA collective on `sc.beside` and joining
//! `sc.beside.brought`, so prefetches harvest idle LPDDR5X bandwidth during
//! collective waits and are guaranteed finished before the next GEMV starts.

use std::sync::OnceLock;

use anyhow::Result;
use spark_comm::CommBackend;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;

use super::block::Block;
use super::hc;
use super::l3::L3_DECODE_MAX_M;
use super::parts;

/// Per-window L2PF budgets (8 KiB chunks) and chunk pacing (`ns_chunk`).
#[derive(Clone, Copy)]
struct L2pfCfg {
    qk_gather: u32,
    attn_ar: u32,
    ffn_ar: u32,
    ns_chunk: u32,
}

fn l2pf_cfg() -> L2pfCfg {
    static CFG: OnceLock<L2pfCfg> = OnceLock::new();
    *CFG.get_or_init(|| {
        let raw = std::env::var("ATLAS_DSV41_L2PF").ok();
        match raw.as_deref().map(str::trim) {
            Some("0" | "off" | "false") => L2pfCfg {
                qk_gather: 0,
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
                        attn_ar: *a,
                        ffn_ar: *a,
                        ns_chunk: 41,
                    },
                    [a, b, c] => L2pfCfg {
                        qk_gather: *a,
                        attn_ar: *b,
                        ffn_ar: *c,
                        ns_chunk: 41,
                    },
                    [a, b, c, ns] => L2pfCfg {
                        qk_gather: *a,
                        attn_ar: *b,
                        ffn_ar: *c,
                        ns_chunk: (*ns).max(1),
                    },
                    _ => L2pfCfg {
                        qk_gather: 256,
                        attn_ar: 256,
                        ffn_ar: 320,
                        ns_chunk: 41,
                    },
                }
            }
            _ => L2pfCfg {
                qk_gather: 256,
                attn_ar: 256,
                ffn_ar: 320,
                ns_chunk: 41,
            },
        }
    })
}

impl Block {
    fn launch_l2pf(
        &self,
        gpu: &dyn GpuBackend,
        ranges: [(DevicePtr, usize); 4],
        budget: u32,
        ns_chunk: u32,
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
            .launch(stream)
    }

    /// Gather TP-split `qk_parts`, overlapping `dsv41_l2pf(attn_l2pf)` on the
    /// main stream during decode/verify (`rows <= 16`).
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
            && comm.is_some()
            && cfg.qk_gather > 0
            && !self.attn_l2pf[0].0.is_null()
        {
            sc.beside.send(gpu, 2, stream, |bs| {
                parts::gather(
                    gpu,
                    comm,
                    held,
                    sc.l3.qk_parts,
                    sc.gather_recv,
                    part_bytes,
                    part_bytes,
                    bs,
                )
            })?;
            self.launch_l2pf(gpu, self.attn_l2pf, cfg.qk_gather, cfg.ns_chunk, stream)?;
            return sc.beside.brought(gpu, 2, stream);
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
    /// (slot 0) with `hc::mix_fast` + paced `dsv41_l2pf(router + shared)` on
    /// `stream`.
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
        )?;
        let cfg = l2pf_cfg();
        if rows <= L3_DECODE_MAX_M && cfg.attn_ar > 0 {
            let mut ranges = self.ffn_l2pf;
            if rows <= 6 {
                ranges[0].0 = w.moe.gate;
            }
            self.launch_l2pf(gpu, ranges, cfg.attn_ar, cfg.ns_chunk, stream)?;
        }
        Ok(())
    }

    /// Overlap MoE `all_reduce_bf16` on high-priority `sc.beside.stream` (slot 1)
    /// with `hc::mix_fast` + paced `dsv41_l2pf(next_layer wq_a/wkv/wq_b)` on
    /// `stream`.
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
        )?;
        let cfg = l2pf_cfg();
        if rows <= L3_DECODE_MAX_M && cfg.ffn_ar > 0 {
            self.launch_l2pf(gpu, self.next_l2pf, cfg.ffn_ar, cfg.ns_chunk, stream)?;
        }
        Ok(())
    }
}
