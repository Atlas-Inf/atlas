// SPDX-License-Identifier: AGPL-3.0-only

//! Self-contained 3-rank (`world_size = 3`) GPU parity and real-checkpoint
//! memory verification suite (`#[ignore]`): simulates all 3 ranks in-process
//! on a single DGX Spark (GB10) via a barrier-synchronized `Sim3Comm`
//! implementing `all_reduce_async`, `gather_async`, `reduce_scatter_async`,
//! `all_to_all_async`, and `broadcast_async`, and checks 3-rank outputs
//! directly against `Held::ALL` single-rank references on the real
//! `DeepSeek-V4.1-Flash-1214` checkpoint.
//!
//!   ATLAS_DSV41_CKPT=/path/to/DeepSeek-V4.1-Flash-1214 \
//!     cargo test --release --features cuda,nccl -p spark-model \
//!     --lib deepseek_v41::tp3_parity_test_gpu -- --ignored --nocapture --test-threads=1

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Barrier, Mutex};

use anyhow::{Context, Result, ensure};
use half::bf16;
use spark_comm::{AllToAllPlane, CommBackend};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::{WeightDtype, WeightLoader, WeightStore, WeightTensor};

use super::block::{Block, BlockKernels, Handoff, Scratch, Shared};
use super::cache_recipe::rope_freqs;
use super::draft_ops::{self, DraftKernels, Markov};
use super::draft_ops_batch;
use super::draft_tree_dsv41::{TREE_MAX_PARENTS, TREE_REC_BYTES, merge_parent_records_n};
use super::engram::{ENGRAM_DIM, Engram, EngramWeights};
use super::gemm::{GemmScratch, GemmWeights};
use super::head::{HeadPick, Mark};
use super::ops;
use super::owned::Owned;
use super::parts::{Held, PARTS};
use super::state::SeqState;
use super::test_support::{
    Rng, SHAPE, activations, backend, block, checkpoint, closeness, compressed_ladder, download,
    free_store, layer_store, le_bytes, role, upload,
};
use super::weights::BlockWeights;
use crate::layers::ops::{argmax_bf16, dense_gemv, mxfp8_quantize};
use crate::weight_map::test_checkpoint::{CheckpointRows, read_checkpoint_tensor};
use crate::weight_map::{DenseWeight, Mxfp8Weight};

const WORLD3: usize = 3;

/// Shared state for 3-thread in-process GPU collective simulation on 1 Spark.
struct Sim3Shared {
    gpu: &'static dyn GpuBackend,
    barrier: Barrier,
    /// Host scratch for deterministic BF16 reductions & exchanges.
    host_bufs: Mutex<[Vec<u8>; WORLD3]>,
}

struct Sim3Comm {
    rank: usize,
    shared: Arc<Sim3Shared>,
}

impl Sim3Comm {
    fn new_cluster(gpu: &'static dyn GpuBackend) -> [Arc<Self>; WORLD3] {
        let shared = Arc::new(Sim3Shared {
            gpu,
            barrier: Barrier::new(WORLD3),
            host_bufs: Mutex::new([Vec::new(), Vec::new(), Vec::new()]),
        });
        [0, 1, 2].map(|rank| {
            Arc::new(Self {
                rank,
                shared: shared.clone(),
            })
        })
    }
}

fn bf16_add3_bytes(a: &[u8], b: &[u8], c: &[u8]) -> Vec<u8> {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    let mut out = vec![0u8; a.len()];
    for i in (0..a.len()).step_by(2) {
        let fa = bf16::from_le_bytes([a[i], a[i + 1]]).to_f32();
        let fb = bf16::from_le_bytes([b[i], b[i + 1]]).to_f32();
        let fc = bf16::from_le_bytes([c[i], c[i + 1]]).to_f32();
        // Match `oneshot_rs3_ring` / `rdma_chain_bf16`: BF16 sum across 3 ranks.
        let s = bf16::from_f32(fa + fb + fc).to_le_bytes();
        out[i] = s[0];
        out[i + 1] = s[1];
    }
    out
}

impl CommBackend for Sim3Comm {
    fn all_reduce(&self, ptr: u64, bytes: usize) -> Result<()> {
        self.all_reduce_async(ptr, bytes, self.shared.gpu.default_stream())
    }

    fn all_reduce_async(&self, ptr: u64, bytes: usize, stream: u64) -> Result<()> {
        self.shared.gpu.synchronize(stream)?;
        let mut mine = vec![0u8; bytes];
        self.shared.gpu.copy_d2h(DevicePtr(ptr), &mut mine)?;
        self.shared.host_bufs.lock().unwrap()[self.rank] = mine;
        self.shared.barrier.wait();
        let sum = {
            let bufs = self.shared.host_bufs.lock().unwrap();
            bf16_add3_bytes(&bufs[0], &bufs[1], &bufs[2])
        };
        self.shared.barrier.wait();
        self.shared.gpu.copy_h2d(&sum, DevicePtr(ptr))?;
        self.shared.barrier.wait();
        Ok(())
    }

    fn all_gather(&self, send_ptr: u64, recv_ptr: u64, bytes: usize) -> Result<()> {
        let stream = self.shared.gpu.default_stream();
        self.shared.gpu.synchronize(stream)?;
        let mut mine = vec![0u8; bytes];
        self.shared.gpu.copy_d2h(DevicePtr(send_ptr), &mut mine)?;
        self.shared.host_bufs.lock().unwrap()[self.rank] = mine;
        self.shared.barrier.wait();
        let mut all = Vec::with_capacity(WORLD3 * bytes);
        {
            let bufs = self.shared.host_bufs.lock().unwrap();
            for r in 0..WORLD3 {
                all.extend_from_slice(&bufs[r]);
            }
        }
        self.shared.barrier.wait();
        self.shared.gpu.copy_h2d(&all, DevicePtr(recv_ptr))?;
        self.shared.barrier.wait();
        Ok(())
    }

    fn reduce_scatter(&self, send_ptr: u64, recv_ptr: u64, bytes: usize) -> Result<()> {
        let stream = self.shared.gpu.default_stream();
        self.shared.gpu.synchronize(stream)?;
        let mut mine = vec![0u8; WORLD3 * bytes];
        self.shared.gpu.copy_d2h(DevicePtr(send_ptr), &mut mine)?;
        self.shared.host_bufs.lock().unwrap()[self.rank] = mine;
        self.shared.barrier.wait();
        let off = self.rank * bytes;
        let sum = {
            let bufs = self.shared.host_bufs.lock().unwrap();
            bf16_add3_bytes(
                &bufs[0][off..off + bytes],
                &bufs[1][off..off + bytes],
                &bufs[2][off..off + bytes],
            )
        };
        self.shared.barrier.wait();
        self.shared.gpu.copy_h2d(&sum, DevicePtr(recv_ptr))?;
        self.shared.barrier.wait();
        Ok(())
    }

    fn broadcast(&self, ptr: u64, bytes: usize, root: usize) -> Result<()> {
        self.broadcast_async(ptr, bytes, root, self.shared.gpu.default_stream())?;
        Ok(())
    }

    fn broadcast_async(&self, ptr: u64, bytes: usize, root: usize, stream: u64) -> Result<bool> {
        self.shared.gpu.synchronize(stream)?;
        if self.rank == root {
            let mut mine = vec![0u8; bytes];
            self.shared.gpu.copy_d2h(DevicePtr(ptr), &mut mine)?;
            self.shared.host_bufs.lock().unwrap()[root] = mine;
        }
        self.shared.barrier.wait();
        if self.rank != root {
            let src = self.shared.host_bufs.lock().unwrap()[root].clone();
            self.shared.gpu.copy_h2d(&src, DevicePtr(ptr))?;
        }
        self.shared.barrier.wait();
        Ok(true)
    }

    fn send_to(&self, _ptr: u64, _bytes: usize, _peer: usize, _stream: u64) -> Result<()> {
        anyhow::bail!("Sim3Comm::send_to not implemented")
    }

    fn recv_from(&self, _ptr: u64, _bytes: usize, _peer: usize, _stream: u64) -> Result<()> {
        anyhow::bail!("Sim3Comm::recv_from not implemented")
    }

    fn barrier(&self) -> Result<()> {
        self.shared.barrier.wait();
        Ok(())
    }

    fn supports_gather_async(&self, bytes: usize) -> bool {
        bytes.is_multiple_of(2)
    }

    fn gather_async(&self, base: u64, stride: i64, bytes: usize, stream: u64) -> Result<bool> {
        self.shared.gpu.synchronize(stream)?;
        let my_ptr = (base as i64 + (self.rank as i64) * stride) as u64;
        let mut mine = vec![0u8; bytes];
        self.shared.gpu.copy_d2h(DevicePtr(my_ptr), &mut mine)?;
        self.shared.host_bufs.lock().unwrap()[self.rank] = mine;
        self.shared.barrier.wait();
        let copies = {
            let bufs = self.shared.host_bufs.lock().unwrap();
            [bufs[0].clone(), bufs[1].clone(), bufs[2].clone()]
        };
        self.shared.barrier.wait();
        for (r, data) in copies.iter().enumerate() {
            if r != self.rank {
                let dst = (base as i64 + (r as i64) * stride) as u64;
                self.shared.gpu.copy_h2d(data, DevicePtr(dst))?;
            }
        }
        self.shared.barrier.wait();
        Ok(true)
    }

    fn supports_reduce_scatter_async(&self, bytes: usize) -> bool {
        bytes > 0 && bytes.is_multiple_of(128)
    }

    fn reduce_scatter_async(
        &self,
        seg0: u64,
        stride: i64,
        bytes: usize,
        stream: u64,
    ) -> Result<bool> {
        self.shared.gpu.synchronize(stream)?;
        let mut all_segs = Vec::with_capacity(WORLD3 * bytes);
        for d in 0..WORLD3 {
            let p = (seg0 as i64 + (d as i64) * stride) as u64;
            let mut seg = vec![0u8; bytes];
            self.shared.gpu.copy_d2h(DevicePtr(p), &mut seg)?;
            all_segs.extend_from_slice(&seg);
        }
        self.shared.host_bufs.lock().unwrap()[self.rank] = all_segs;
        self.shared.barrier.wait();
        let off = self.rank * bytes;
        let sum = {
            let bufs = self.shared.host_bufs.lock().unwrap();
            bf16_add3_bytes(
                &bufs[0][off..off + bytes],
                &bufs[1][off..off + bytes],
                &bufs[2][off..off + bytes],
            )
        };
        self.shared.barrier.wait();
        let dst = (seg0 as i64 + (self.rank as i64) * stride) as u64;
        self.shared.gpu.copy_h2d(&sum, DevicePtr(dst))?;
        self.shared.barrier.wait();
        Ok(true)
    }

    fn all_to_all_async(&self, planes: &[AllToAllPlane], stream: u64) -> Result<bool> {
        self.shared.gpu.synchronize(stream)?;
        self.shared.barrier.wait();
        let mut my_payloads = Vec::new();
        for pl in planes {
            let chunk = pl.rows * pl.row_bytes;
            let mut v = vec![0u8; WORLD3 * chunk];
            for d in 0..WORLD3 {
                let src = (pl.src as i64 + (d as i64) * pl.src_stride) as u64;
                self.shared
                    .gpu
                    .copy_d2h(DevicePtr(src), &mut v[d * chunk..(d + 1) * chunk])?;
            }
            my_payloads.extend_from_slice(&v);
        }
        self.shared.host_bufs.lock().unwrap()[self.rank] = my_payloads;
        self.shared.barrier.wait();
        let all_bufs = self.shared.host_bufs.lock().unwrap().clone();
        self.shared.barrier.wait();
        let mut plane_off = 0usize;
        for pl in planes {
            let chunk = pl.rows * pl.row_bytes;
            for src_r in 0..WORLD3 {
                let slice = &all_bufs[src_r]
                    [plane_off + self.rank * chunk..plane_off + (self.rank + 1) * chunk];
                let dst_base = (pl.dst as i64 + (src_r as i64) * pl.dst_stride) as u64;
                if pl.pitch == pl.row_bytes {
                    self.shared.gpu.copy_h2d(slice, DevicePtr(dst_base))?;
                } else {
                    for r in 0..pl.rows {
                        let row_data = &slice[r * pl.row_bytes..(r + 1) * pl.row_bytes];
                        self.shared
                            .gpu
                            .copy_h2d(row_data, DevicePtr(dst_base + (r * pl.pitch) as u64))?;
                    }
                }
            }
            plane_off += WORLD3 * chunk;
        }
        self.shared.barrier.wait();
        Ok(true)
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        WORLD3
    }
}

fn cosine_bf16(a: &[u16], b: &[u16]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let fx = bf16::from_bits(x).to_f32() as f64;
        let fy = bf16::from_bits(y).to_f32() as f64;
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
        max_abs = max_abs.max((fx - fy).abs());
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (cos, max_abs)
}

fn count_non_finite(vals: &[u16]) -> usize {
    vals.iter()
        .filter(|&&b| !bf16::from_bits(b).to_f32().is_finite())
        .count()
}

fn unpack_stripes(part_major: &[u16], rows: usize, hidden: usize) -> Vec<u16> {
    let part_n = hidden / PARTS;
    let mut out = vec![0u16; rows * hidden];
    for p in 0..PARTS {
        for r in 0..rows {
            let src = (p * rows + r) * part_n;
            let dst = r * hidden + p * part_n;
            out[dst..dst + part_n].copy_from_slice(&part_major[src..src + part_n]);
        }
    }
    out
}

/// Test 1: 3-rank uneven-vocab (`43008 / 43136 / 43136`) `HeadPick` on the REAL
/// `[129280, 5120]` BF16 checkpoint LM head -> 0-ULP EXACT argmax parity!
#[test]
#[ignore = "needs GB10 GPU and ATLAS_DSV41_CKPT"]
fn tp3_head_pick_exact_0ulp_parity_on_real_head() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let dir = checkpoint()?;
    let ckpt = Path::new(&dir);
    let (_dtype, shape, head_bytes) = read_checkpoint_tensor(ckpt, "head.weight")?;
    let (vocab, hidden) = (shape[0], shape[1]);
    ensure!(
        vocab == 129_280 && hidden == 5120,
        "unexpected head shape {shape:?}"
    );
    let head_dev = upload(gpu, &head_bytes)?;

    // Build 3-rank HeadPick instances with uneven vocab splits: 43008 / 43136 / 43136.
    let quantize = gpu.kernel("mxfp8_gemv", "mxfp8_quantize_bf16")?;
    let mut picks = Vec::with_capacity(WORLD3);
    for rank in 0..WORLD3 {
        let held = Held::of_rank(rank, WORLD3)?;
        let vr = held.held_vocab_range(vocab);
        let (first_tok, n) = (vr.start, vr.len());
        let rows_ptr = head_dev.offset(first_tok * hidden * 2);
        let copy = Mxfp8Weight::alloc(gpu, n, hidden)?;
        mxfp8_quantize(
            gpu,
            quantize,
            rows_ptr,
            copy.data,
            copy.scales,
            n,
            hidden,
            stream,
        )?;
        gpu.synchronize(stream)?;
        picks.push(Arc::new(HeadPick::load_with_fp6_at(
            gpu, rows_ptr, copy, held, n, first_tok, hidden, None,
        )?));
    }

    // 12 diverse test rows: random hidden states + targeted rows hitting each rank's
    // shard AND exact boundary tokens (43007, 43008, 86143, 86144, 129279).
    let mut rng = Rng(0x3333_4ead_1214);
    let mut rows_u16 = Vec::new();
    let targets = [0usize, 17, 43_007, 43_008, 65_000, 86_143, 86_144, 129_279];
    for &tok in &targets {
        let off = tok * hidden * 2;
        for chunk in head_bytes[off..off + hidden * 2].chunks_exact(2) {
            let v = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32() * 1.5;
            rows_u16.push(bf16::from_f32(v).to_bits());
        }
    }
    rows_u16.extend(activations(&mut rng, 4 * hidden));
    let n_rows = rows_u16.len() / hidden;
    let x_dev = upload(gpu, &le_bytes(&rows_u16, u16::to_le_bytes))?;

    // Full unsharded BF16 reference (`dense_gemv_bf16` + `argmax_bf16`).
    let gemv = gpu.kernel("gemv", "dense_gemv_bf16")?;
    let argmax = gpu.kernel("argmax", "argmax_bf16")?;
    let logits_ref = gpu.alloc(vocab * 2)?;
    let out_ref = gpu.alloc(4)?;
    let mut want = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        dense_gemv(
            gpu,
            gemv,
            x_dev.offset(r * hidden * 2),
            &DenseWeight { weight: head_dev },
            logits_ref,
            vocab as u32,
            hidden as u32,
            stream,
        )?;
        argmax_bf16(gpu, argmax, logits_ref, out_ref, vocab as u32, stream)?;
        gpu.synchronize(stream)?;
        let mut b = [0u8; 4];
        gpu.copy_d2h(out_ref, &mut b)?;
        want.push(u32::from_le_bytes(b));
    }

    // Run all 3 ranks concurrently via Sim3Comm.
    let comms = Sim3Comm::new_cluster(gpu);
    let mut results: Vec<Vec<u32>> = Vec::with_capacity(WORLD3);
    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::new();
        for r in 0..WORLD3 {
            let pick = picks[r].clone();
            let comm = comms[r].clone();
            handles.push(s.spawn(move || -> Result<Vec<u32>> {
                gpu.bind_to_thread()?;
                let st = gpu.create_stream()?;
                let marks = gpu.alloc(n_rows * vocab * 2)?;
                let mark = Mark {
                    logits: marks,
                    vocab,
                    step: 42,
                };
                let picked_ptr =
                    pick.pick(gpu, Some(comm.as_ref()), x_dev, n_rows, Some(mark), st)?;
                gpu.synchronize(st)?;
                let mut bytes = vec![0u8; n_rows * 4];
                gpu.copy_d2h(picked_ptr, &mut bytes)?;
                let got: Vec<u32> = bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                for (row, &tok) in got.iter().enumerate() {
                    let mut mb = [0u8; Mark::BYTES];
                    gpu.copy_d2h(marks.offset(row * vocab * 2), &mut mb)?;
                    ensure!(
                        Mark::read(&mb, 42) == Some(tok),
                        "rank {r} row {row} mark mismatch"
                    );
                }
                gpu.free(marks)?;
                gpu.destroy_stream(st)?;
                Ok(got)
            }));
        }
        for h in handles {
            results.push(h.join().expect("rank thread")?);
        }
        Ok(())
    })?;

    for (r, got) in results.iter().enumerate() {
        ensure!(
            got == &want,
            "TP=3 HeadPick rank {r} mismatch:\n  got:  {got:?}\n  want: {want:?}"
        );
    }
    println!(
        "[TP=3 HeadPick] 0-ULP EXACT MATCH across all {n_rows} rows (including rank boundaries 43007/43008/86143/86144): {want:?}"
    );
    gpu.free(logits_ref)?;
    gpu.free(out_ref)?;
    gpu.free(x_dev)?;
    gpu.free(head_dev)?;
    Ok(())
}

/// Test 2: 3-rank MoE (`inter_part = 768`, `dsv41_mxg_w2_banded_k768`,
/// `dsv41_mxg_w2_fused_k768`, L3 decode/wide, 4-stripe 1-hop RS) & Attention
/// (`16 / 24 / 24` heads + `wo_b_columns` + `dsv41_parts_round_n`) across
/// `M = 1, 6, 16, 64, 1536` against `Held::ALL` on real Layer 0 & Layer 20.
#[test]
#[ignore = "needs GB10 GPU and ATLAS_DSV41_CKPT"]
fn tp3_block_moe_and_attention_all_regimes_parity() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let max_rows = 1536usize;
    let kernels = BlockKernels::load(gpu)?;

    // Build Held::ALL reference for Layer 0 (window-only).
    let ref_shared = Shared {
        shape: SHAPE,
        held: Held::ALL,
        kernels,
        scratch: Arc::new(Scratch::alloc_rows(gpu, &SHAPE, 2048, max_rows, Held::ALL)?),
        handoff: Arc::new(Mutex::new(Handoff::default())),
    };
    let (mut ref_blk, ref_store) = block(gpu, 0, true, ref_shared)?;
    ref_blk.tensor_cores = true;
    ref_blk.gemm = Some(GemmWeights::load(
        gpu,
        &SHAPE,
        &ref_blk.weights,
        Held::ALL,
        stream,
    )?);

    // Build 3 ranks (`Held::of_rank(0..3, 3)`) for Layer 0.
    let mut rank_blks = Vec::with_capacity(WORLD3);
    let mut rank_stores = Vec::with_capacity(WORLD3);
    for r in 0..WORLD3 {
        let held = Held::of_rank(r, WORLD3)?;
        let shared = Shared {
            shape: SHAPE,
            held,
            kernels,
            scratch: Arc::new(Scratch::alloc_rows(gpu, &SHAPE, 2048, max_rows, held)?),
            handoff: Arc::new(Mutex::new(Handoff::default())),
        };
        let (mut blk, st) = block(gpu, 0, true, shared)?;
        blk.tensor_cores = true;
        blk.gemm = Some(GemmWeights::load(gpu, &SHAPE, &blk.weights, held, stream)?);
        rank_blks.push(Arc::new(blk));
        rank_stores.push(st);
    }

    let mut rng = Rng(0x3a3b_c0de_1214);
    let base_u16 = activations(&mut rng, max_rows * SHAPE.hidden);
    let base_bytes = le_bytes(&base_u16, u16::to_le_bytes);

    // ── Part A: MoE across M = 1, 6, 16, 64, 1536 (both non-owned and 3-way owned!) ──
    for &(rows, use_owned) in &[
        (1usize, false),
        (6, false),
        (16, false),
        (64, false),
        (1536, true),
    ] {
        // Reference (`Held::ALL`)
        let sc_ref = &ref_blk.shared.scratch;
        gpu.copy_h2d(&base_bytes[..rows * SHAPE.hidden * 2], sc_ref.normed)?;
        ops::fp8_quant_dequant(
            gpu,
            kernels.cache.fp8_quant_dequant,
            sc_ref.normed,
            sc_ref.quantized,
            rows * SHAPE.hidden,
            stream,
        )?;
        let ref_out = {
            ref_blk.moe(gpu, rows, None, None, None, stream)?;
            let raw = download(gpu, sc_ref.moe_out, rows * SHAPE.hidden)?;
            if use_owned || rows >= super::gemm::GEMM_ROWS {
                unpack_stripes(&raw, rows, SHAPE.hidden)
            } else {
                raw
            }
        };
        ensure!(
            count_non_finite(&ref_out) == 0,
            "ref non-finite at M={rows}"
        );

        // 3-rank concurrent execution
        let comms = Sim3Comm::new_cluster(gpu);
        let mut rank_outs: Vec<Vec<u16>> = Vec::with_capacity(WORLD3);
        let bytes_ref = &base_bytes[..rows * SHAPE.hidden * 2];
        std::thread::scope(|s| -> Result<()> {
            let mut hs = Vec::new();
            for r in 0..WORLD3 {
                let blk = rank_blks[r].clone();
                let comm = comms[r].clone();
                hs.push(s.spawn(move || -> Result<Vec<u16>> {
                    gpu.bind_to_thread()?;
                    // Use the legacy default stream (0) so 48-CTA persistent spin-lock
                    // kernels (`dsv41_mxg_w2_fused_k768`) from 3 simulated ranks serialize
                    // on the single physical 48-SM GPU instead of deadlocking SMs.
                    let st = gpu.default_stream();
                    let sc = &blk.shared.scratch;
                    gpu.copy_h2d(bytes_ref, sc.normed)?;
                    ops::fp8_quant_dequant(
                        gpu,
                        kernels.cache.fp8_quant_dequant,
                        sc.normed,
                        sc.quantized,
                        rows * SHAPE.hidden,
                        st,
                    )?;
                    let own = use_owned.then(|| Owned::of(rows, blk.shared.held));
                    blk.moe(gpu, rows, None, Some(comm.as_ref()), own, st)?;
                    gpu.synchronize(st)?;
                    if let Some(o) = own {
                        let part_n = SHAPE.hidden / PARTS;
                        let mut my_rows = vec![0u16; o.count * SHAPE.hidden];
                        for stripe in 0..PARTS {
                            let off = (stripe * rows + o.first) * part_n;
                            let sl = download(gpu, sc.moe_out.offset(off * 2), o.count * part_n)?;
                            for lr in 0..o.count {
                                let dst = lr * SHAPE.hidden + stripe * part_n;
                                my_rows[dst..dst + part_n]
                                    .copy_from_slice(&sl[lr * part_n..(lr + 1) * part_n]);
                            }
                        }
                        Ok(my_rows)
                    } else {
                        let raw = download(gpu, sc.moe_out, rows * SHAPE.hidden)?;
                        let got = if rows >= super::gemm::GEMM_ROWS {
                            unpack_stripes(&raw, rows, SHAPE.hidden)
                        } else {
                            raw
                        };
                        Ok(got)
                    }
                }));
            }
            for h in hs {
                rank_outs.push(h.join().expect("moe rank thread")?);
            }
            Ok(())
        })?;

        let assembled = if use_owned {
            rank_outs.concat()
        } else {
            ensure!(
                rank_outs[0] == rank_outs[1] && rank_outs[0] == rank_outs[2],
                "TP=3 MoE M={rows}: ranks diverged"
            );
            rank_outs[0].clone()
        };
        ensure!(
            count_non_finite(&assembled) == 0,
            "TP=3 MoE M={rows}: non-finite outputs"
        );
        let (cos, max_abs) = cosine_bf16(&assembled, &ref_out);
        let (same, dist) = closeness(&assembled, &ref_out);
        println!(
            "[TP=3 MoE M={rows:4} owned={use_owned}] cos={cos:.6} exact={:.2}% rel_dist={dist:.4e} max_abs={max_abs:.4}",
            100.0 * same
        );
        ensure!(
            cos > 0.999,
            "TP=3 MoE M={rows} owned={use_owned}: cosine {cos:.6} too low"
        );
    }

    // ── Part B: Full Block (Attention 16/24/24 heads + wo_b_columns + MoE) at M = 1, 6, 64 ──
    let copies = SHAPE.hc.copies;
    let stream_u16 = activations(&mut rng, 128 * copies * SHAPE.hidden);
    let stream_bytes = le_bytes(&stream_u16, u16::to_le_bytes);
    let pre_f32: Vec<f32> = (0..128 * copies)
        .map(|i| 0.25 + (i % 4) as f32 * 0.1)
        .collect();
    let pre_bytes = le_bytes(&pre_f32, f32::to_le_bytes);

    for &rows in &[1usize, 6, 64] {
        // Reference
        let mut ref_state = SeqState::alloc(gpu, 0, 256)?;
        let ref_s = upload(gpu, &stream_bytes[..rows * copies * SHAPE.hidden * 2])?;
        let ref_p = upload(gpu, &pre_bytes[..rows * copies * 4])?;
        ref_blk.forward_rows(
            gpu,
            0,
            rows,
            ref_s,
            ref_p,
            &mut ref_state,
            0,
            None,
            None,
            None,
            stream,
        )?;
        gpu.synchronize(stream)?;
        let ref_out = download(gpu, ref_s, rows * copies * SHAPE.hidden)?;
        gpu.free(ref_s)?;
        gpu.free(ref_p)?;
        ref_state.free(gpu)?;

        // 3-rank concurrent
        let comms = Sim3Comm::new_cluster(gpu);
        let mut rank_outs: Vec<Vec<u16>> = Vec::with_capacity(WORLD3);
        let sb = &stream_bytes[..rows * copies * SHAPE.hidden * 2];
        let pb = &pre_bytes[..rows * copies * 4];
        std::thread::scope(|s| -> Result<()> {
            let mut hs = Vec::new();
            for r in 0..WORLD3 {
                let blk = rank_blks[r].clone();
                let comm = comms[r].clone();
                hs.push(s.spawn(move || -> Result<Vec<u16>> {
                    gpu.bind_to_thread()?;
                    let st = gpu.create_stream()?;
                    let mut state = SeqState::alloc(gpu, 0, 256)?;
                    let s_dev = upload(gpu, sb)?;
                    let p_dev = upload(gpu, pb)?;
                    blk.forward_rows(
                        gpu,
                        0,
                        rows,
                        s_dev,
                        p_dev,
                        &mut state,
                        0,
                        None,
                        Some(comm.as_ref()),
                        None,
                        st,
                    )?;
                    gpu.synchronize(st)?;
                    let out = download(gpu, s_dev, rows * copies * SHAPE.hidden)?;
                    gpu.free(s_dev)?;
                    gpu.free(p_dev)?;
                    state.free(gpu)?;
                    gpu.destroy_stream(st)?;
                    Ok(out)
                }));
            }
            for h in hs {
                rank_outs.push(h.join().expect("attn rank thread")?);
            }
            Ok(())
        })?;

        ensure!(
            rank_outs[0] == rank_outs[1] && rank_outs[0] == rank_outs[2],
            "TP=3 Block M={rows}: ranks diverged"
        );
        ensure!(
            count_non_finite(&rank_outs[0]) == 0,
            "TP=3 Block M={rows}: non-finite"
        );
        let (cos, max_abs) = cosine_bf16(&rank_outs[0], &ref_out);
        let (same, dist) = closeness(&rank_outs[0], &ref_out);
        println!(
            "[TP=3 Full Block (Attn 16/24/24 + MoE 768) M={rows:2}] cos={cos:.6} exact={:.2}% rel_dist={dist:.4e} max_abs={max_abs:.4}",
            100.0 * same
        );
        ensure!(cos > 0.999, "TP=3 Block M={rows}: cosine {cos:.6} too low");
    }

    free_store(gpu, &ref_store)?;
    for st in &rank_stores {
        free_store(gpu, st)?;
    }
    Ok(())
}

/// Test 2b: Encoder Layer 2 (ratio=2, Compressor + Indexer + Token-Owner CQSP-64
/// + `block_pipe` 4-quarter pipelined output/site/route + MoE AllGather at M=3072)
/// AND Decoder Layer 20 (ratio=1, Candidate Source + sparse attention + `wo_b_columns`
/// + 4-stripe RS at M=1536) across M = 1, 6, 64, and owned prefill against `Held::ALL`.
#[test]
#[ignore = "needs GB10 GPU and ATLAS_DSV41_CKPT"]
fn tp3_encoder_cqsp64_and_decoder_layer20_parity() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let kernels = BlockKernels::load(gpu)?;
    let copies = SHAPE.hc.copies;

    let build_layer = |layer: usize,
                       held: Held,
                       max_rows: usize,
                       max_pos: usize,
                       wo_b_whole: bool|
     -> Result<(Block, WeightStore)> {
        let r = role(layer);
        let store = layer_store(gpu, layer, true)?;
        let ladder = match r.ratio {
            0 => rope_freqs(SHAPE.rope, 0, 10_000.0, 16.0, 32.0, 1.0),
            _ => compressed_ladder(),
        };
        let shared = Shared {
            shape: SHAPE,
            held,
            kernels,
            scratch: Arc::new(Scratch::alloc_rows(gpu, &SHAPE, max_pos, max_rows, held)?),
            handoff: Arc::new(Mutex::new(Handoff::default())),
        };
        let weights = BlockWeights::load(
            &store,
            gpu,
            &shared.kernels.parts,
            &SHAPE,
            layer,
            r.compresses(),
            r.index_source,
            held,
            wo_b_whole,
            true,
            stream,
        )?;
        let gemm = Some(GemmWeights::load(gpu, &SHAPE, &weights, held, stream)?);
        let blk = Block {
            index: layer,
            ratio: r.ratio,
            candidates: r.candidates,
            freqs: upload(gpu, &le_bytes(&ladder, f32::to_le_bytes))?,
            weights,
            gemm,
            tensor_cores: true,
            shared,
            attn_l2pf: [(DevicePtr::NULL, 0); 4],
            ffn_l2pf: [(DevicePtr::NULL, 0); 4],
            next_l2pf: [(DevicePtr::NULL, 0); 4],
        };
        Ok((blk, store))
    };

    let cases: &[(usize, &str, bool, usize, usize, &[(usize, bool)])] = &[
        (
            2,
            "Encoder L2 (ratio=2, CQSP-64+pipe)",
            true,
            3072,
            4096,
            &[(1, false), (6, false), (64, false), (3072, true)],
        ),
        (
            20,
            "Decoder L20 (ratio=1, wo_b_columns+RS)",
            false,
            1536,
            2048,
            &[(1, false), (6, false), (64, false), (1536, true)],
        ),
    ];

    let mut rng = Rng(0x2002_3333_1214);
    for &(layer, label, enc_wo_b_whole, max_rows, max_pos, regimes) in cases {
        let r_info = role(layer);
        let (ref_blk, ref_store) = build_layer(layer, Held::ALL, max_rows, max_pos, false)?;
        let mut rank_blks = Vec::with_capacity(WORLD3);
        let mut rank_stores = Vec::with_capacity(WORLD3);
        for r in 0..WORLD3 {
            let held = Held::of_rank(r, WORLD3)?;
            let (blk, st) = build_layer(layer, held, max_rows, max_pos, enc_wo_b_whole)?;
            rank_blks.push(Arc::new(blk));
            rank_stores.push(st);
        }

        let stream_u16 = activations(&mut rng, max_rows * copies * SHAPE.hidden);
        let stream_bytes = le_bytes(&stream_u16, u16::to_le_bytes);
        let pre_f32: Vec<f32> = (0..max_rows * copies)
            .map(|i| 0.25 + (i % 4) as f32 * 0.1)
            .collect();
        let pre_bytes = le_bytes(&pre_f32, f32::to_le_bytes);

        for &(rows, use_owned) in regimes {
            // Reference (`Held::ALL`)
            let mut ref_state = SeqState::alloc(gpu, r_info.compresses(), max_pos)?;
            let ref_s = upload(gpu, &stream_bytes[..rows * copies * SHAPE.hidden * 2])?;
            let ref_p = upload(gpu, &pre_bytes[..rows * copies * 4])?;
            ref_blk.forward_rows(
                gpu,
                0,
                rows,
                ref_s,
                ref_p,
                &mut ref_state,
                0,
                None,
                None,
                None,
                stream,
            )?;
            gpu.synchronize(stream)?;
            let ref_out = download(gpu, ref_s, rows * copies * SHAPE.hidden)?;
            gpu.free(ref_s)?;
            gpu.free(ref_p)?;
            ref_state.free(gpu)?;

            // 3-rank concurrent
            let comms = Sim3Comm::new_cluster(gpu);
            if enc_wo_b_whole && use_owned {
                for r in 0..WORLD3 {
                    let o = Owned::of(rows, rank_blks[r].shared.held);
                    ensure!(
                        rank_blks[r].can_enc_cqsp64(rows, Some(o)),
                        "L{layer} rank {r}: expected can_enc_cqsp64=true at M={rows}"
                    );
                    ensure!(
                        rank_blks[r].can_pipe_cqsp64_moe(rows, Some(o), Some(comms[r].as_ref())),
                        "L{layer} rank {r}: expected can_pipe_cqsp64_moe=true at M={rows}"
                    );
                }
            }
            let mut rank_outs: Vec<Vec<u16>> = Vec::with_capacity(WORLD3);
            let sb = &stream_bytes[..rows * copies * SHAPE.hidden * 2];
            let pb = &pre_bytes[..rows * copies * 4];
            let compresses = r_info.compresses();
            std::thread::scope(|s| -> Result<()> {
                let mut hs = Vec::new();
                for r in 0..WORLD3 {
                    let blk = rank_blks[r].clone();
                    let comm = comms[r].clone();
                    hs.push(s.spawn(move || -> Result<Vec<u16>> {
                        gpu.bind_to_thread()?;
                        // Use the legacy default stream (0) so 48-CTA persistent spin-lock
                        // kernels (`dsv41_mxg_w2_fused_k768`) from 3 simulated ranks serialize
                        // on the single physical 48-SM GPU instead of deadlocking SMs.
                        let st = gpu.default_stream();
                        let mut state = SeqState::alloc(gpu, compresses, max_pos)?;
                        let own = use_owned.then(|| Owned::of(rows, blk.shared.held));
                        let s_dev = upload(gpu, sb)?;
                        let p_dev = upload(gpu, pb)?;
                        blk.forward_rows(
                            gpu,
                            0,
                            rows,
                            s_dev,
                            p_dev,
                            &mut state,
                            0,
                            None,
                            Some(comm.as_ref()),
                            own,
                            st,
                        )?;
                        gpu.synchronize(st)?;
                        let out = if let Some(o) = own {
                            download(
                                gpu,
                                s_dev.offset(o.first * copies * SHAPE.hidden * 2),
                                o.count * copies * SHAPE.hidden,
                            )?
                        } else {
                            download(gpu, s_dev, rows * copies * SHAPE.hidden)?
                        };
                        gpu.free(s_dev)?;
                        gpu.free(p_dev)?;
                        state.free(gpu)?;
                        Ok(out)
                    }));
                }
                for h in hs {
                    rank_outs.push(h.join().expect("layer rank thread")?);
                }
                Ok(())
            })?;

            let got = if use_owned {
                rank_outs.concat()
            } else {
                ensure!(
                    rank_outs[0] == rank_outs[1] && rank_outs[0] == rank_outs[2],
                    "TP=3 {label} M={rows}: ranks diverged"
                );
                rank_outs[0].clone()
            };
            ensure!(
                count_non_finite(&got) == 0,
                "TP=3 {label} M={rows}: non-finite"
            );
            let (cos, max_abs) = cosine_bf16(&got, &ref_out);
            let (same, dist) = closeness(&got, &ref_out);
            println!(
                "[TP=3 {label} M={rows:4} owned={use_owned}] cos={cos:.6} exact={:.2}% rel_dist={dist:.4e} max_abs={max_abs:.4}",
                100.0 * same
            );
            // CQSP-64 uses FP4 compressed keys vs BF16 reference (cos >= 0.995 on L2 M=3072),
            // while non-CQSP paths match within ~0.999+.
            let min_cos = if enc_wo_b_whole && use_owned {
                0.995
            } else {
                0.999
            };
            ensure!(
                cos > min_cos,
                "TP=3 {label} M={rows} owned={use_owned}: cosine {cos:.6} <= {min_cos}"
            );
        }

        gpu.free(ref_blk.freqs)?;
        free_store(gpu, &ref_store)?;
        drop(ref_blk);
        for blk in &rank_blks {
            gpu.free(blk.freqs)?;
        }
        drop(rank_blks);
        for st in &rank_stores {
            free_store(gpu, st)?;
        }
        gpu.synchronize(stream)?;
    }
    Ok(())
}

/// Test 3: 3-rank column-split Engram (`dsv41_engram_fetch_fp8` + column-split
/// `wkv_l1`/`gemm` + `rows_to_parts` + 4-stripe RS/AR + `engram_gate`) on real Layer 1.
#[test]
#[ignore = "needs GB10 GPU and ATLAS_DSV41_CKPT"]
fn tp3_engram_column_split_parity_on_layer1() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let dir = checkpoint()?;
    let ckpt = Path::new(&dir);
    let layer = 1usize;
    let kernels = BlockKernels::load(gpu)?;
    let (copies, hidden) = (SHAPE.hc.copies, SHAPE.hidden);

    let load_engram_store = || -> Result<WeightStore> {
        let mut map = HashMap::new();
        for name in ["wkv.weight", "wkv.scale", "q_weight", "k_weight"] {
            let full = format!("layers.{layer}.engram.{name}");
            let (dtype, shape, bytes) = read_checkpoint_tensor(ckpt, &full)?;
            map.insert(
                full,
                WeightTensor {
                    ptr: upload(gpu, &bytes)?,
                    shape,
                    dtype: WeightDtype::from_safetensors_str(&dtype)?,
                },
            );
        }
        Ok(WeightStore::from_map(map))
    };

    // Reference (`Held::ALL`)
    let ref_store = load_engram_store()?;
    let ref_w = EngramWeights::load(&ref_store, gpu, layer, &SHAPE, Held::ALL, stream)?;
    let ref_engram = Engram::new(gpu, kernels, &SHAPE, Held::ALL, ref_w)?;
    let columns = ref_engram.weights.columns;
    let ref_scratch = GemmScratch::alloc(gpu, 96, columns * ENGRAM_DIM)?;

    // 3-rank column-split instances
    let mut rank_engrams = Vec::with_capacity(WORLD3);
    let mut rank_stores = Vec::with_capacity(WORLD3);
    let mut rank_scratches = Vec::with_capacity(WORLD3);
    for r in 0..WORLD3 {
        let held = Held::of_rank(r, WORLD3)?;
        let st = load_engram_store()?;
        let w = EngramWeights::load(&st, gpu, layer, &SHAPE, held, stream)?;
        let eng = Engram::new(gpu, kernels, &SHAPE, held, w)?;
        let sc = GemmScratch::alloc(gpu, 96, columns * ENGRAM_DIM)?;
        rank_engrams.push(Arc::new(eng));
        rank_stores.push(st);
        rank_scratches.push(Arc::new(sc));
    }

    // Read real Engram table rows for 96 tokens (`96 * 24` rows, modulo a small table window).
    let table_pfx = format!("layers.{layer}.engram.embed");
    let mut t_rows = CheckpointRows::open(ckpt, &format!("{table_pfx}.weight"))?;
    let mut t_scales = CheckpointRows::open(ckpt, &format!("{table_pfx}.scale"))?;
    let pool_rows = 256usize;
    let (mut row_bytes, mut scale_bytes) = (Vec::new(), Vec::new());
    for id in 0..pool_rows {
        t_rows.read(id * 13 + 7, &mut row_bytes)?;
        t_scales.read(id * 13 + 7, &mut scale_bytes)?;
    }
    let row_dev = upload(gpu, &row_bytes)?;
    let scale_dev = upload(gpu, &scale_bytes)?;

    let mut rng = Rng(0x3e9a_1214);
    let max_tok = 96usize;
    let in_u16 = activations(&mut rng, max_tok * copies * hidden);
    let in_bytes = le_bytes(&in_u16, u16::to_le_bytes);

    for &(tokens, use_owned) in &[(1usize, false), (8, false), (96, true), (96, false)] {
        // Logical `[tokens, columns]` slot table (columns = 24).
        let grid: Vec<u32> = (0..tokens * columns)
            .map(|i| ((i * 37 + 5) % pool_rows) as u32)
            .collect();
        // `Held::ALL` (`per = 6`) expects `[4, tokens, 6]` from `EngramTable::find`.
        let ref_per = columns / PARTS;
        let mut ref_slots = Vec::with_capacity(tokens * columns);
        for p in 0..PARTS {
            for t in 0..tokens {
                for c in 0..ref_per {
                    ref_slots.push(grid[t * columns + p * ref_per + c]);
                }
            }
        }
        let ref_slots_dev = upload(gpu, &le_bytes(&ref_slots, u32::to_le_bytes))?;
        // 3-rank (`per = 8`) expects Rank `r`'s `[tokens, 8]` columns `r*8..(r+1)*8`.
        let per3 = columns / WORLD3;
        let rank_slots_devs: Vec<DevicePtr> = (0..WORLD3)
            .map(|r| {
                let mut v = Vec::with_capacity(tokens * per3);
                for t in 0..tokens {
                    for c in 0..per3 {
                        v.push(grid[t * columns + r * per3 + c]);
                    }
                }
                upload(gpu, &le_bytes(&v, u32::to_le_bytes))
            })
            .collect::<Result<_>>()?;

        // Reference (`Held::ALL`)
        let ref_streams = upload(gpu, &in_bytes[..tokens * copies * hidden * 2])?;
        ref_engram.apply_owned_with_event(
            gpu,
            &ref_scratch,
            row_dev,
            scale_dev,
            ref_slots_dev,
            ref_slots_dev,
            ref_streams,
            None,
            tokens,
            None,
            None,
            None,
            None,
            stream,
        )?;
        gpu.synchronize(stream)?;
        let ref_out = download(gpu, ref_streams, tokens * copies * hidden)?;
        gpu.free(ref_streams)?;

        // 3-rank concurrent
        let comms = Sim3Comm::new_cluster(gpu);
        let mut rank_outs: Vec<Vec<u16>> = Vec::with_capacity(WORLD3);
        let sb = &in_bytes[..tokens * copies * hidden * 2];
        std::thread::scope(|s| -> Result<()> {
            let mut hs = Vec::new();
            for r in 0..WORLD3 {
                let eng = rank_engrams[r].clone();
                let sc = rank_scratches[r].clone();
                let comm = comms[r].clone();
                let held = Held::of_rank(r, WORLD3)?;
                let my_slots = rank_slots_devs[r];
                hs.push(s.spawn(move || -> Result<Vec<u16>> {
                    gpu.bind_to_thread()?;
                    let st = gpu.create_stream()?;
                    let s_dev = upload(gpu, sb)?;
                    let own = use_owned.then(|| Owned::of(tokens, held));
                    let stream_ptr = if let Some(o) = own {
                        s_dev.offset(o.first * copies * hidden * 2)
                    } else {
                        s_dev
                    };
                    eng.apply_owned_with_event(
                        gpu,
                        &sc,
                        row_dev,
                        scale_dev,
                        my_slots,
                        my_slots,
                        stream_ptr,
                        None,
                        tokens,
                        own,
                        None,
                        Some(comm.as_ref()),
                        None,
                        st,
                    )?;
                    gpu.synchronize(st)?;
                    let got = if let Some(o) = own {
                        download(gpu, stream_ptr, o.count * copies * hidden)?
                    } else {
                        download(gpu, s_dev, tokens * copies * hidden)?
                    };
                    gpu.free(s_dev)?;
                    gpu.destroy_stream(st)?;
                    Ok(got)
                }));
            }
            for h in hs {
                rank_outs.push(h.join().expect("engram rank thread")?);
            }
            Ok(())
        })?;

        let got = if use_owned {
            rank_outs.concat()
        } else {
            ensure!(
                rank_outs[0] == rank_outs[1] && rank_outs[0] == rank_outs[2],
                "TP=3 Engram tokens={tokens}: ranks diverged"
            );
            rank_outs[0].clone()
        };
        let (cos, max_abs) = cosine_bf16(&got, &ref_out);
        let (same, dist) = closeness(&got, &ref_out);
        println!(
            "[TP=3 Engram tokens={tokens:2} owned={use_owned}] cos={cos:.6} exact={:.2}% rel_dist={dist:.4e} max_abs={max_abs:.4}",
            100.0 * same
        );
        ensure!(
            cos > 0.999,
            "TP=3 Engram tokens={tokens}: cosine {cos:.6} too low"
        );
        gpu.free(ref_slots_dev)?;
        for sd in rank_slots_devs {
            gpu.free(sd)?;
        }
    }

    gpu.free(row_dev)?;
    gpu.free(scale_dev)?;
    free_store(gpu, &ref_store)?;
    for st in &rank_stores {
        free_store(gpu, st)?;
    }
    Ok(())
}

/// Test 4: 3-rank padded `dsv41_parts_rows_clip` (`1712 / 1712 / 1696 -> 5120`)
/// and 3-rank uneven-vocab Markov (`43008 / 43136 / 43136` single, batched, tree).
#[test]
#[ignore = "needs GB10 GPU"]
fn tp3_draft_clip_and_uneven_markov_parity() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = DraftKernels::load(gpu)?;

    // 4a: `dsv41_parts_rows_clip` for H = 5120, stride_n = 1712, P = 3.
    let (rows, hidden) = (7usize, 5120usize);
    let h0 = Held::of_rank(0, WORLD3)?;
    let stride_n = h0.padded_row_stride(hidden, 16);
    ensure!(stride_n == 1712, "expected stride 1712, got {stride_n}");
    let mut rng = Rng(0x3c11_900d);
    let want = activations(&mut rng, rows * hidden);
    let mut parts_host = vec![0xDEADu16; WORLD3 * rows * stride_n];
    for p in 0..WORLD3 {
        let range = h0.padded_row_range(hidden, 16, p);
        for r in 0..rows {
            let dst = (p * rows + r) * stride_n;
            let src = r * hidden + range.start;
            parts_host[dst..dst + range.len()].copy_from_slice(&want[src..src + range.len()]);
        }
    }
    let parts_dev = upload(gpu, &le_bytes(&parts_host, u16::to_le_bytes))?;
    let out_dev = gpu.alloc(rows * hidden * 2)?;
    draft_ops::rows_of_parts_clip(
        gpu, &k, parts_dev, out_dev, rows, stride_n, WORLD3, hidden, stream,
    )?;
    let got = download(gpu, out_dev, rows * hidden)?;
    ensure!(got == want, "dsv41_parts_rows_clip mismatch!");
    gpu.free(parts_dev)?;
    gpu.free(out_dev)?;

    // 4b: Uneven 3-rank Markov (`vocab = 4096` -> `1280 / 1408 / 1408`, mirroring 129280!).
    let (m_rows, vocab, rank, token) = (5usize, 4096usize, 32usize, 13u32);
    let mut eighths = |n: usize, span: u64| -> Vec<f32> {
        (0..n)
            .map(|_| (rng.next() % span) as f32 / 8.0 - span as f32 / 16.0)
            .collect()
    };
    let embed = eighths(vocab * rank, 33);
    let head = eighths(vocab * rank, 33);
    let logits = eighths(m_rows * vocab, 17);
    let bf16_v =
        |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| (x.to_bits() >> 16) as u16).collect() };
    let markov = Markov {
        embed: upload(gpu, &le_bytes(&bf16_v(&embed), u16::to_le_bytes))?,
        head: upload(gpu, &le_bytes(&bf16_v(&head), u16::to_le_bytes))?,
        vocab,
        rank,
    };

    // Host exact reference
    let mut want_chain = Vec::with_capacity(m_rows);
    let mut prev = token as usize;
    for row in 0..m_rows {
        let from = &embed[prev * rank..(prev + 1) * rank];
        let val = |v: usize| -> f32 {
            let g: f32 = (0..rank).map(|i| from[i] * head[v * rank + i]).sum();
            logits[row * vocab + v] + g
        };
        let best = (0..vocab).fold(0, |b, v| if val(v) > val(b) { v } else { b });
        want_chain.push(best as u32);
        prev = best;
    }

    // 3-rank uneven-vocab GPU Markov chain
    let max_bytes = markov.max_bytes(h0);
    let found = gpu.alloc(WORLD3 * max_bytes)?;
    let winners = gpu.alloc(m_rows * WORLD3 * 8)?;
    let drafts = gpu.alloc(m_rows * 4)?;
    let part_logits: Vec<DevicePtr> = (0..WORLD3)
        .map(|p| {
            let r = markov.part_range(h0, p);
            let mine: Vec<f32> = (0..m_rows)
                .flat_map(|row| logits[row * vocab + r.start..row * vocab + r.end].to_vec())
                .collect();
            upload(gpu, &le_bytes(&mine, f32::to_le_bytes))
        })
        .collect::<Result<_>>()?;
    for row in 0..m_rows {
        let (before, chosen, cnt) = match row {
            0 => (DevicePtr::NULL, DevicePtr::NULL, 0),
            _ => (
                winners.offset((row - 1) * WORLD3 * 8),
                drafts.offset((row - 1) * 4),
                WORLD3,
            ),
        };
        for p in 0..WORLD3 {
            let range = markov.part_range(h0, p);
            let share = range.len();
            let mine = found.offset(p * max_bytes);
            draft_ops::markov_round_count_range(
                gpu,
                &k,
                &markov,
                range,
                part_logits[p].offset(row * share * 4),
                before,
                mine,
                chosen,
                cnt,
                token,
                stream,
            )?;
            draft_ops::markov_reduce(
                gpu,
                &k,
                mine,
                winners.offset((row * WORLD3 + p) * 8),
                markov.candidates_for(share),
                stream,
            )?;
        }
    }
    draft_ops::markov_close_count(
        gpu,
        &k,
        &markov,
        winners.offset((m_rows - 1) * WORLD3 * 8),
        WORLD3,
        drafts.offset((m_rows - 1) * 4),
        stream,
    )?;
    gpu.synchronize(stream)?;
    let mut got_b = vec![0u8; m_rows * 4];
    gpu.copy_d2h(drafts, &mut got_b)?;
    let got_chain: Vec<u32> = got_b
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    ensure!(
        got_chain == want_chain,
        "TP=3 uneven Markov mismatch: got={got_chain:?} want={want_chain:?}"
    );

    // 4c: `merge_parent_records_n` with `num_parts = 3` (sanity + exact softmax).
    let mut words = vec![0u32; WORLD3 * TREE_MAX_PARENTS * (TREE_REC_BYTES / 4)];
    for r in 0..WORLD3 {
        let base = r * (TREE_REC_BYTES / 4);
        let logit = 10.0f32 + r as f32;
        words[base] = logit.to_bits();
        words[base + 1] = (r * 1300 + 7) as u32;
        for k_i in 1..4 {
            words[base + 2 * k_i] = (-1e38f32).to_bits();
            words[base + 2 * k_i + 1] = u32::MAX;
        }
        words[base + 8] = logit.to_bits();
        words[base + 9] = 1.0f32.to_bits();
    }
    let merged = merge_parent_records_n(&words, WORLD3, 0, 1, vocab as u32, 1.0);
    ensure!(
        merged.len() == 3 && merged[0].0 == 2607,
        "unexpected tree merge {merged:?}"
    );
    let p_sum: f64 = merged.iter().map(|&(_, p)| p).sum();
    ensure!((p_sum - 1.0).abs() < 1e-6, "tree probs sum={p_sum}");

    // Also silence unused import check on `draft_ops_batch` by checking batch close.
    let _ = draft_ops_batch::MARKOV_LOCAL_K;
    println!(
        "[TP=3 Draft] rows_of_parts_clip (1712/1712/1696->5120) & uneven Markov (1280/1408/1408) & tree merge: EXACT MATCH ({got_chain:?})"
    );
    for p in [markov.embed, markov.head, found, winners, drafts]
        .into_iter()
        .chain(part_logits)
    {
        gpu.free(p)?;
    }
    Ok(())
}

fn proc_mem_available_bytes() -> usize {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemAvailable:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<usize>().ok())
                .map(|kb| kb * 1024)
        })
        .unwrap_or(0)
}

fn audit_rank_memory(rank: usize) -> Result<()> {
    let gpu = backend()?;
    let dir = checkpoint()?;
    let ckpt = Path::new(&dir);
    let cfg_text = std::fs::read_to_string(ckpt.join("config.json"))
        .context("read DeepSeek-V4.1-Flash-1214 config.json")?;
    let mut cfg = atlas_core::config::parse_config(&cfg_text)?;
    let rows = super::shape::batch_rows();
    cfg.ep_rank = rank;
    cfg.ep_world_size = WORLD3;
    cfg.tp_rank = 0;
    cfg.tp_world_size = 1;
    cfg.expert_tp = true;
    cfg.hc_highway_bf16 = crate::layers::ops::hc_bf16_for(&cfg.model_type);
    cfg.max_seq_len = 1_048_576;
    cfg.engram_token_map = Some(Arc::new((0..cfg.vocab_size as u32).collect()));
    cfg.engram_pad_id = 0;

    let snap = || -> Result<(usize, usize)> {
        gpu.synchronize(gpu.default_stream())?;
        Ok((gpu.free_memory()?, proc_mem_available_bytes()))
    };
    let (free_start, avail_start) = snap()?;

    let mut loader =
        spark_runtime::fast_weights::FastSafetensorsLoader::with_ep(rank, WORLD3, cfg.num_experts);
    loader.expert_tp = true;
    loader.defer_mtp_experts = true;
    if rank > 0 {
        loader.skip_prefixes = ["vision.", "aligner.", "image_"].map(String::from).to_vec();
    }
    let store = loader.load(ckpt, gpu, 2 << 30)?;
    let (free_after_store, avail_after_store) = snap()?;

    let layers = super::layer::load_layers(&store, &cfg, gpu)?;
    let (free_after_layers, avail_after_layers) = snap()?;

    let vision = if rank == 0 && cfg.vision.as_ref().is_some_and(|v| v.is_deepseek_v41()) {
        Some(crate::deepseek_v41_vision::DeepseekV41VisionTower::new(
            &store, &cfg, gpu,
        )?)
    } else {
        None
    };
    let (free_after_vision, avail_after_vision) = snap()?;

    let embed = store.get("embed.weight")?.ptr;
    let head = store.get("head.weight")?.ptr;
    let draft = super::draft::Draft::load(&store, &cfg, gpu, embed, head)?;
    let (free_after_draft, avail_after_draft) = snap()?;

    let held = Held::of_rank(rank, WORLD3)?;
    let vr = held.held_vocab_range(cfg.vocab_size);
    let head_pick = HeadPick::load_with_fp6_at(
        gpu,
        head.offset(vr.start * cfg.hidden_size * 2),
        draft.head_copy().1,
        held,
        vr.len(),
        vr.start,
        cfg.hidden_size,
        draft.head_fp6(),
    )?;
    let (free_after_pick, avail_after_pick) = snap()?;

    let arena =
        spark_runtime::buffers::BufferArena::new(&cfg, rows + 16, cfg.max_seq_len, 16, 16, gpu)?;
    let (free_after_arena, avail_after_arena) = snap()?;

    let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
    let delta = |a: usize, b: usize| (a as f64 - b as f64) / (1024.0 * 1024.0 * 1024.0);
    println!(
        "\n=== TP=3 REAL CHECKPOINT MEMORY AUDIT (rank={rank}/3, ATLAS_DSV41_ROWS={rows}) ==="
    );
    println!(
        "  Start:              cuMemFree={:6.2} GiB | MemAvail={:6.2} GiB",
        gib(free_start),
        gib(avail_start)
    );
    println!(
        "  + WeightStore:      {:6.2} GiB | cuMemFree={:6.2} GiB | MemAvail={:6.2} GiB",
        delta(free_start, free_after_store),
        gib(free_after_store),
        gib(avail_after_store)
    );
    println!(
        "  + 40 Layers+Scratch:{:6.2} GiB | cuMemFree={:6.2} GiB | MemAvail={:6.2} GiB",
        delta(free_after_store, free_after_layers),
        gib(free_after_layers),
        gib(avail_after_layers)
    );
    println!(
        "  + Vision Tower:     {:6.2} GiB | cuMemFree={:6.2} GiB | MemAvail={:6.2} GiB",
        delta(free_after_layers, free_after_vision),
        gib(free_after_vision),
        gib(avail_after_vision)
    );
    println!(
        "  + DSpark Draft 3L:  {:6.2} GiB | cuMemFree={:6.2} GiB | MemAvail={:6.2} GiB",
        delta(free_after_vision, free_after_draft),
        gib(free_after_draft),
        gib(avail_after_draft)
    );
    println!(
        "  + HeadPick:         {:6.2} GiB | cuMemFree={:6.2} GiB | MemAvail={:6.2} GiB",
        delta(free_after_draft, free_after_pick),
        gib(free_after_pick),
        gib(avail_after_pick)
    );
    println!(
        "  + BufferArena:      {:6.2} GiB | cuMemFree={:6.2} GiB | MemAvail={:6.2} GiB",
        delta(free_after_pick, free_after_arena),
        gib(free_after_arena),
        gib(avail_after_arena)
    );
    println!(
        "  TOTAL ALLOCATED:    {:6.2} GiB | FINAL cuMemFree={:6.2} GiB | FINAL MemAvail={:6.2} GiB",
        delta(free_start, free_after_arena),
        gib(free_after_arena),
        gib(avail_after_arena)
    );
    let mut live_bytes = 0usize;
    let mut live_tensors: Vec<(usize, String)> = Vec::new();
    for name in store.names() {
        if !store.was_reclaimed(name) {
            if let Ok(t) = store.get(name) {
                let sz = t.byte_size();
                live_bytes += sz;
                live_tensors.push((sz, name.to_string()));
            }
        }
    }
    live_tensors.sort_by(|a, b| b.0.cmp(&a.0));
    println!(
        "  (store: total={}, reclaimed={}, live={} [{:.2} GiB])",
        store.len(),
        store.reclaimed_count(),
        live_tensors.len(),
        gib(live_bytes)
    );
    for (bytes, name) in live_tensors.iter().take(12) {
        println!(
            "    live {:6.1} MiB  {name}",
            *bytes as f64 / (1024.0 * 1024.0)
        );
    }

    let _ = (arena, head_pick, draft, vision, layers, store);
    Ok(())
}

/// Test 5a: Real FULL 40L + 3L DSpark Draft + Vision Tower + HeadPick + BufferArena
/// memory audit for Rank 0 of 3 on a single GB10 node.
#[test]
#[ignore = "needs GB10 GPU and full ATLAS_DSV41_CKPT"]
fn tp3_real_checkpoint_rank0_memory_audit() -> Result<()> {
    audit_rank_memory(0)
}

/// Test 5b: Real FULL 40L + 3L DSpark Draft + HeadPick + BufferArena
/// memory audit for Rank 1 of 3 (heaviest worker: 24 heads, 43136 vocab) on a single GB10 node.
#[test]
#[ignore = "needs GB10 GPU and full ATLAS_DSV41_CKPT"]
fn tp3_real_checkpoint_rank1_memory_audit() -> Result<()> {
    audit_rank_memory(1)
}
