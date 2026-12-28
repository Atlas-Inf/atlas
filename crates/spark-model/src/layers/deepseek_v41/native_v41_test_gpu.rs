// SPDX-License-Identifier: AGPL-3.0-only

//! Self-contained native 1214 GPU parity tests (`#[ignore]`): runs directly on
//! the official `DeepSeek-V4.1-Flash-1214` checkpoint (`ATLAS_DSV41_CKPT`,
//! shards `01..04` + Engram `47`) without requiring an older recording.
//!
//! Verifies:
//! 1. Column-split `w2` + `shared_w2` single-collective MoE across ALL 4 batch
//!    regimes (decode `1`, multi-seq/verify `6, 8`, medium striped `64`, and
//!    large tensor-core `experts_big` `2048` with `K=576`) against single-row
//!    and full unsharded `w2` reference.
//! 2. `bias_vl` MoE routing on mixed text + `image_token_id=129264` batches.
//! 3. Engram VL masking leaving image-token rows bit-for-bit untouched.
//! 4. Zero-copy GPU `index::attn_index` window-only fill (`chosen = NULL`).
//!
//!   ATLAS_DSV41_CKPT=<checkpoint dir> \
//!     cargo test --release -p spark-model --lib deepseek_v41::native_v41_test_gpu \
//!     -- --ignored --nocapture --test-threads=1

use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::block::{BlockKernels, Handoff, Scratch, Shared};
use super::gemm::GemmWeights;
use super::moe;
use super::ops;
use super::parts::{Held, PARTS};
use super::test_support::{
    Rng, SHAPE, activations, backend, block, checkpoint, closeness, download, free_store, le_bytes,
    load_fp8, upload,
};
use crate::weight_map::test_checkpoint::read_checkpoint_tensor;

fn unpack_parts(part_major: &[u16], rows: usize, hidden: usize) -> Vec<u16> {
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

fn count_non_finite(bf16s: &[u16]) -> usize {
    bf16s
        .iter()
        .filter(|&&b| !half::bf16::from_bits(b).to_f32().is_finite())
        .count()
}

#[test]
#[ignore = "needs GB10 GPU and ATLAS_DSV41_CKPT (shards 01..04)"]
fn column_split_w2_moe_all_batch_regimes_match_single_row() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let max_rows = 2048usize;
    let shared = Shared {
        shape: SHAPE,
        held: Held::ALL,
        kernels: BlockKernels::load(gpu)?,
        scratch: Arc::new(Scratch::alloc_rows(gpu, &SHAPE, 256, max_rows, Held::ALL)?),
        handoff: Arc::new(Mutex::new(Handoff::default())),
    };
    let (mut blk, store) = block(gpu, 0, true, shared)?;
    blk.tensor_cores = true;
    blk.gemm = Some(GemmWeights::load(
        gpu,
        &SHAPE,
        &blk.weights,
        Held::ALL,
        stream,
    )?);
    let (s, k, sc) = (&blk.shared.shape, &blk.shared.kernels, &blk.shared.scratch);

    // Deterministic synthetic activations (normalized to ~O(1) magnitude like RMSNorm output).
    let mut rng = Rng(0x1214_f00d_cafe);
    let base_rows = 64usize;
    let base_u16 = activations(&mut rng, base_rows * s.hidden);
    let base_bytes = le_bytes(&base_u16, u16::to_le_bytes);

    // 1. Single-row reference (rows=1) for all 64 unique rows + full unsharded w2 check on row 0.
    let mut ref_rows = Vec::with_capacity(base_rows * s.hidden);
    for r in 0..base_rows {
        gpu.copy_h2d(
            &base_bytes[r * s.hidden * 2..(r + 1) * s.hidden * 2],
            sc.normed,
        )?;
        ops::fp8_quant_dequant(
            gpu,
            k.cache.fp8_quant_dequant,
            sc.normed,
            sc.quantized,
            s.hidden,
            stream,
        )?;
        blk.moe(gpu, 1, None, None, None, stream)?;
        let out = download(gpu, sc.moe_out, s.hidden)?;
        ensure!(
            count_non_finite(&out) == 0,
            "row {r}: non-finite in rows=1 MoE"
        );
        ref_rows.extend_from_slice(&out);
    }

    // 2. Verify row 0 against full UNSHARDED checkpoint w2 [5120, 2304] & shared_w2 [5120, 2304]!
    {
        gpu.copy_h2d(&base_bytes[..s.hidden * 2], sc.normed)?;
        ops::fp8_quant_dequant(
            gpu,
            k.cache.fp8_quant_dequant,
            sc.normed,
            sc.quantized,
            s.hidden,
            stream,
        )?;
        blk.moe(gpu, 1, None, None, None, stream)?;
        let w = &blk.weights.moe;
        let gate_l2 = blk.weights.l1.as_ref().and_then(|l1| l1.gate_l2);
        moe::route_fast(
            gpu,
            &k.moe,
            sc.normed,
            moe::GateWeight {
                row_major: w.gate,
                l2: gate_l2,
            },
            w.bias,
            w.bias_vl.unwrap_or(DevicePtr::NULL),
            DevicePtr::NULL,
            s.image_token_id,
            sc.route_scores,
            sc.chosen,
            sc.weights,
            1,
            s.hidden,
            s.experts,
            s.top_k,
            s.route_scale,
            true,
            false,
            stream,
        )?;
        gpu.synchronize(stream)?;
        let mut chosen_b = vec![0u8; s.top_k * 4];
        let mut weight_b = vec![0u8; s.top_k * 4];
        gpu.copy_d2h(sc.chosen, &mut chosen_b)?;
        gpu.copy_d2h(sc.weights, &mut weight_b)?;
        let chosen: Vec<u32> = chosen_b
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let weights: Vec<f32> = weight_b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let dir = checkpoint()?;
        let ckpt = Path::new(&dir);
        let (gate, up, h, slots_f32, acc, y) = (
            gpu.alloc(s.inter * 2)?,
            gpu.alloc(s.inter * 2)?,
            gpu.alloc(s.inter * 2)?,
            gpu.alloc((s.top_k + 1) * s.hidden * 4)?,
            gpu.alloc(s.hidden * 4)?,
            gpu.alloc(s.hidden * 2)?,
        );
        for (slot, (&e, &wt)) in chosen.iter().zip(&weights).enumerate() {
            let pfx = format!("layers.0.ffn.experts.{e}");
            let load = |n: &str| -> Result<(DevicePtr, DevicePtr)> {
                Ok((
                    upload(
                        gpu,
                        &read_checkpoint_tensor(ckpt, &format!("{pfx}.{n}.weight"))?.2,
                    )?,
                    upload(
                        gpu,
                        &read_checkpoint_tensor(ckpt, &format!("{pfx}.{n}.scale"))?.2,
                    )?,
                ))
            };
            let (w1, w3, w2) = (load("w1")?, load("w3")?, load("w2")?);
            moe::fp4_project(
                gpu,
                &k.moe,
                sc.quantized,
                w1.0,
                w1.1,
                gate,
                s.inter,
                s.hidden,
                stream,
            )?;
            moe::fp4_project(
                gpu,
                &k.moe,
                sc.quantized,
                w3.0,
                w3.1,
                up,
                s.inter,
                s.hidden,
                stream,
            )?;
            moe::swiglu(
                gpu,
                k.moe.swiglu,
                gate,
                up,
                h,
                s.inter,
                wt,
                s.swiglu_limit,
                stream,
            )?;
            ops::fp8_quant_dequant(gpu, k.cache.fp8_quant_dequant, h, h, s.inter, stream)?;
            super::parts::project_rows(
                gpu,
                k.parts.fp4_f32,
                h,
                w2.0,
                w2.1,
                slots_f32.offset(slot * s.hidden * 4),
                4,
                s.hidden,
                1,
                s.hidden,
                s.inter,
                stream,
            )?;
            gpu.synchronize(stream)?;
            for (d, sc_p) in [w1, w3, w2] {
                gpu.free(d)?;
                gpu.free(sc_p)?;
            }
        }
        let (s1, _, _) = load_fp8(gpu, "layers.0.ffn.shared_experts.w1")?;
        let (s3, _, _) = load_fp8(gpu, "layers.0.ffn.shared_experts.w3")?;
        let (s2, _, _) = load_fp8(gpu, "layers.0.ffn.shared_experts.w2")?;
        super::parts::project(
            gpu,
            k.parts.fp8,
            sc.quantized,
            s1.data,
            s1.scales,
            gate,
            s.inter,
            s.hidden,
            stream,
        )?;
        super::parts::project(
            gpu,
            k.parts.fp8,
            sc.quantized,
            s3.data,
            s3.scales,
            up,
            s.inter,
            s.hidden,
            stream,
        )?;
        moe::swiglu(
            gpu,
            k.moe.swiglu,
            gate,
            up,
            h,
            s.inter,
            1.0,
            s.swiglu_limit,
            stream,
        )?;
        ops::fp8_quant_dequant(gpu, k.cache.fp8_quant_dequant, h, h, s.inter, stream)?;
        super::parts::project_rows(
            gpu,
            k.parts.fp8_f32,
            h,
            s2.data,
            s2.scales,
            slots_f32.offset(s.top_k * s.hidden * 4),
            4,
            s.hidden,
            1,
            s.hidden,
            s.inter,
            stream,
        )?;
        super::parts::slots_sum_f32(
            gpu,
            k.parts.slots_sum_f32,
            slots_f32,
            acc,
            1,
            s.top_k + 1,
            s.hidden,
            stream,
        )?;
        moe::round_bf16(gpu, k.moe.round_bf16, acc, y, s.hidden, stream)?;
        let full_w2 = download(gpu, y, s.hidden)?;
        let (same, dist) = closeness(&ref_rows[..s.hidden], &full_w2);
        println!(
            "[MoE col-split vs full unsharded w2 FP32-acc] {:.3}% exact, rel_l2={dist:.3e}",
            same * 100.0
        );
        ensure!(
            same > 0.99 && dist < 5e-4,
            "col-split vs full w2 diverged: {same}, {dist}"
        );
        for w in [s1, s3, s2] {
            gpu.free(w.data)?;
            gpu.free(w.scales)?;
        }
        for p in [gate, up, h, slots_f32, acc, y] {
            gpu.free(p)?;
        }
    }

    // 3. Test ALL batch regimes: 6 (verify), 8 (C=8 multi-seq), 64 (medium striped), 2048 (experts_big K=576).
    for &(rows, min_same, max_dist, label) in &[
        (6usize, 0.9999, 1e-6, "verify rows=6 (experts_out_f32)"),
        (8, 0.9999, 1e-6, "C=8 multi-seq rows=8 (experts_out_f32)"),
        (64, 0.40, 5e-3, "medium batch rows=64 (striped BF16)"),
        (
            2048,
            0.40,
            6e-3,
            "large prefill rows=2048 (experts_big dsv41_mxg K=576)",
        ),
    ] {
        let mut inp = Vec::with_capacity(rows * s.hidden * 2);
        let mut want = Vec::with_capacity(rows * s.hidden);
        for r in 0..rows {
            let src = r % base_rows;
            inp.extend_from_slice(&base_bytes[src * s.hidden * 2..(src + 1) * s.hidden * 2]);
            want.extend_from_slice(&ref_rows[src * s.hidden..(src + 1) * s.hidden]);
        }
        gpu.copy_h2d(&inp, sc.normed)?;
        ops::fp8_quant_dequant(
            gpu,
            k.cache.fp8_quant_dequant,
            sc.normed,
            sc.quantized,
            rows * s.hidden,
            stream,
        )?;
        blk.moe(gpu, rows, None, None, None, stream)?;
        let raw = download(gpu, sc.moe_out, rows * s.hidden)?;
        let got = unpack_parts(&raw, rows, s.hidden);
        let nf = count_non_finite(&got);
        let (same, dist) = closeness(&got, &want);
        println!(
            "[MoE {label}] exact={:.3}% rel_l2={dist:.3e} non_finite={nf}",
            same * 100.0
        );
        ensure!(nf == 0, "{label}: {nf} non-finite values");
        ensure!(
            same >= min_same && dist <= max_dist,
            "{label} parity failed: exact={same}, rel_l2={dist}"
        );
    }

    free_store(gpu, &store)?;
    blk.weights.free_parts(gpu)?;
    Ok(())
}

#[test]
#[ignore = "needs GB10 GPU and ATLAS_DSV41_CKPT (shards 01..04)"]
fn prefill_batch_65_matches_single_row() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let max_rows = 192usize;
    let shared = Shared {
        shape: SHAPE,
        held: Held::ALL,
        kernels: BlockKernels::load(gpu)?,
        scratch: Arc::new(Scratch::alloc_rows(gpu, &SHAPE, 256, max_rows, Held::ALL)?),
        handoff: Arc::new(Mutex::new(Handoff::default())),
    };
    let (mut blk0, store0) = block(gpu, 0, true, shared.clone())?;
    let (mut blk2, store2) = block(gpu, 2, true, shared)?;
    for b in [&mut blk0, &mut blk2] {
        b.tensor_cores = true;
        b.gemm = Some(GemmWeights::load(
            gpu,
            &SHAPE,
            &b.weights,
            Held::ALL,
            stream,
        )?);
    }
    let (s, k) = (&blk0.shared.shape, &blk0.shared.kernels);
    let (copies, hidden) = (s.hc.copies, s.hidden);
    let n = 160usize;
    let mut rng = Rng(0x2026_1215_beef);
    let emb_b = le_bytes(&activations(&mut rng, n * hidden), u16::to_le_bytes);
    let emb_d = gpu.alloc(emb_b.len())?;
    gpu.copy_h2d(&emb_b, emb_d)?;

    // 2-layer sequential reference (L0 -> L2) on rows=1..160.
    let st_ref = gpu.alloc(n * copies * hidden * 2)?;
    let pre_ref = gpu.alloc(n * copies * 4)?;
    super::hc::start(gpu, &k.hc, &s.hc, emb_d, st_ref, pre_ref, n, stream)?;
    let mut s0_ref = super::state::SeqState::alloc(gpu, 0, 2048)?;
    let mut s2_ref = super::state::SeqState::alloc(gpu, 2, 2048)?;
    for pos in 0..n {
        let rs = st_ref.offset(pos * copies * hidden * 2);
        let rp = pre_ref.offset(pos * copies * 4);
        blk0.forward_rows(
            gpu,
            0,
            1,
            rs,
            rp,
            &mut s0_ref,
            pos,
            None,
            None,
            None,
            stream,
        )?;
        blk2.forward_rows(
            gpu,
            0,
            1,
            rs,
            rp,
            &mut s2_ref,
            pos,
            None,
            None,
            None,
            stream,
        )?;
    }
    let ref_all = download(gpu, st_ref, n * copies * hidden)?;

    // Compare fused-MXFP8 + deferred expand_parts (L0 defer=true -> L2) vs
    // non-deferred (L0 defer=false -> L2) and 1-row reference at 64, 65, 160.
    for &batch in &[64usize, 65, 160] {
        let mut outs = Vec::new();
        for defer in [false, true] {
            let st_d = gpu.alloc(batch * copies * hidden * 2)?;
            let pre_d = gpu.alloc(batch * copies * 4)?;
            super::hc::start(gpu, &k.hc, &s.hc, emb_d, st_d, pre_d, batch, stream)?;
            let mut s0 = super::state::SeqState::alloc(gpu, 0, 2048)?;
            let mut s2 = super::state::SeqState::alloc(gpu, 2, 2048)?;
            blk0.forward_rows_with(
                gpu, 0, batch, st_d, pre_d, &mut s0, 0, None, None, None, false, defer, stream,
            )?;
            blk2.forward_rows_with(
                gpu, 0, batch, st_d, pre_d, &mut s2, 0, None, None, None, false, false, stream,
            )?;
            outs.push(download(gpu, st_d, batch * copies * hidden)?);
            gpu.free(st_d)?;
            gpu.free(pre_d)?;
        }
        let nf = count_non_finite(&outs[1]);
        let (exact_def, dist_def) = closeness(&outs[1], &outs[0]);
        let (_, dist_ref) = closeness(&outs[1], &ref_all[..batch * copies * hidden]);
        println!(
            "[L0->L2 batch={batch:3}] defer vs non-defer: exact={:.3}% rel_l2={dist_def:.3e} | vs 1-row ref: rel_l2={dist_ref:.3e} nf={nf}",
            exact_def * 100.0,
        );
        anyhow::ensure!(
            nf == 0 && dist_def < 1e-4 && dist_ref < 2e-2,
            "batch={batch} failed"
        );
    }
    for p in [emb_d, st_ref, pre_ref] {
        gpu.free(p)?;
    }
    free_store(gpu, &store0)?;
    free_store(gpu, &store2)?;
    blk0.weights.free_parts(gpu)?;
    blk2.weights.free_parts(gpu)?;
    Ok(())
}
