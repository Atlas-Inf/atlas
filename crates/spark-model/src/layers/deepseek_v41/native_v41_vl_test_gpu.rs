// SPDX-License-Identifier: AGPL-3.0-only

//! Self-contained native 1214 VL & indexing GPU parity tests (`#[ignore]`):
//! runs directly on the official `DeepSeek-V4.1-Flash-1214` checkpoint
//! (`ATLAS_DSV41_CKPT`, shards `03..04` + Engram `47`).
//!
//! Verifies:
//! 1. `bias_vl` MoE routing on mixed text + `image_token_id=129264` batches.
//! 2. Engram VL masking leaving image-token rows bit-for-bit untouched.
//! 3. Zero-copy GPU `index::attn_index` window-only fill (`chosen = NULL`).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::{WeightDtype, WeightStore, WeightTensor};

use super::block::BlockKernels;
use super::cache_recipe::WINDOW;
use super::engram::{ENGRAM_DIM, ENGRAM_SCALE_GROUP, Engram, EngramWeights};
use super::gemm::GemmScratch;
use super::index;
use super::moe::{self, MoeKernels};
use super::parts::Held;
use super::test_support::{
    Rng, SHAPE, activations, backend, checkpoint, download, free_store, le_bytes, upload,
};
use crate::weight_map::test_checkpoint::{CheckpointRows, read_checkpoint_tensor};

const IMAGE_TOKEN_ID: u32 = 129_264;

#[test]
#[ignore = "needs GB10 GPU and ATLAS_DSV41_CKPT (shard 03)"]
fn bias_vl_routing_selects_vl_bias_for_image_tokens() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = MoeKernels::load(gpu)?;
    let dir = checkpoint()?;
    let ckpt = Path::new(&dir);
    let gate = upload(
        gpu,
        &read_checkpoint_tensor(ckpt, "layers.0.ffn.gate.weight")?.2,
    )?;
    let bias = upload(
        gpu,
        &read_checkpoint_tensor(ckpt, "layers.0.ffn.gate.bias")?.2,
    )?;
    let bias_vl = upload(
        gpu,
        &read_checkpoint_tensor(ckpt, "layers.0.ffn.gate.bias_vl")?.2,
    )?;

    let rows = 8usize;
    let mut rng = Rng(0xbbbb_1214);
    let x = upload(
        gpu,
        &le_bytes(
            &activations(&mut rng, rows * SHAPE.hidden),
            u16::to_le_bytes,
        ),
    )?;
    let tids_host: Vec<u32> = (0..rows)
        .map(|r| {
            if r % 2 == 1 {
                IMAGE_TOKEN_ID
            } else {
                42 + r as u32
            }
        })
        .collect();
    let tids_dev = upload(gpu, &le_bytes(&tids_host, u32::to_le_bytes))?;
    let scores = gpu.alloc(rows * SHAPE.experts * 4)?;
    let chosen = gpu.alloc(rows * SHAPE.top_k * 4)?;
    let weights = gpu.alloc(rows * SHAPE.top_k * 4)?;

    let run = |b: DevicePtr, bvl: DevicePtr, tids: DevicePtr| -> Result<(Vec<u8>, Vec<u8>)> {
        moe::route_fast(
            gpu,
            &k,
            x,
            gate,
            b,
            bvl,
            tids,
            IMAGE_TOKEN_ID,
            scores,
            chosen,
            weights,
            rows,
            SHAPE.hidden,
            SHAPE.experts,
            SHAPE.top_k,
            SHAPE.route_scale,
            true,
            false,
            stream,
        )?;
        gpu.synchronize(stream)?;
        let (mut c, mut w) = (
            vec![0u8; rows * SHAPE.top_k * 4],
            vec![0u8; rows * SHAPE.top_k * 4],
        );
        gpu.copy_d2h(chosen, &mut c)?;
        gpu.copy_d2h(weights, &mut w)?;
        Ok((c, w))
    };

    let (text_c, text_w) = run(bias, DevicePtr::NULL, DevicePtr::NULL)?;
    let (vl_c, vl_w) = run(bias_vl, DevicePtr::NULL, DevicePtr::NULL)?;
    let (mix_c, mix_w) = run(bias, bias_vl, tids_dev)?;

    let row_b = SHAPE.top_k * 4;
    let mut diff_rows = 0usize;
    for r in 0..rows {
        let sl = r * row_b..(r + 1) * row_b;
        if tids_host[r] == IMAGE_TOKEN_ID {
            ensure!(
                mix_c[sl.clone()] == vl_c[sl.clone()] && mix_w[sl.clone()] == vl_w[sl.clone()],
                "row {r}: image token did not use bias_vl"
            );
            if text_c[sl.clone()] != vl_c[sl] {
                diff_rows += 1;
            }
        } else {
            ensure!(
                mix_c[sl.clone()] == text_c[sl.clone()] && mix_w[sl.clone()] == text_w[sl],
                "row {r}: text token did not use bias"
            );
        }
    }
    println!(
        "[bias_vl routing] 8/8 mixed text+image rows bit-exact ({diff_rows}/4 image rows routed differently from text bias)"
    );
    ensure!(
        diff_rows > 0,
        "expected bias_vl to differ from bias on real 1214 weights"
    );
    for p in [gate, bias, bias_vl, x, tids_dev, scores, chosen, weights] {
        gpu.free(p)?;
    }
    Ok(())
}

#[test]
#[ignore = "needs GB10 GPU and ATLAS_DSV41_CKPT (shard 04 + Engram 47)"]
fn engram_vl_masking_leaves_image_rows_bit_identical() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let dir = checkpoint()?;
    let ckpt = Path::new(&dir);
    let mut shape = SHAPE;
    shape.image_token_id = IMAGE_TOKEN_ID;

    let mut map = HashMap::new();
    for suffix in ["wkv.weight", "wkv.scale", "q_weight", "k_weight"] {
        let name = format!("layers.1.engram.{suffix}");
        let (dtype, dims, bytes) = read_checkpoint_tensor(ckpt, &name)?;
        map.insert(
            name,
            WeightTensor {
                ptr: upload(gpu, &bytes)?,
                shape: dims,
                dtype: WeightDtype::from_safetensors_str(&dtype)?,
            },
        );
    }
    let store = WeightStore::from_map(map);
    let kernels = BlockKernels::load(gpu)?;
    let weights = EngramWeights::load(&store, gpu, 1, &shape, Held::ALL, stream)?;
    let engram = Engram::new(gpu, kernels, &shape, Held::ALL, weights)?;
    let cols = engram.weights.columns;
    let tokens = 4usize;
    let scratch = GemmScratch::alloc(gpu, tokens, cols * ENGRAM_DIM)?;

    let mut rows_reader = CheckpointRows::open(ckpt, "layers.1.engram.embed.weight")?;
    let mut scales_reader = CheckpointRows::open(ckpt, "layers.1.engram.embed.scale")?;
    let (mut r_bytes, mut s_bytes) = (Vec::new(), Vec::new());
    for i in 0..(tokens * cols) {
        rows_reader.read(100 + i * 7, &mut r_bytes)?;
        scales_reader.read(100 + i * 7, &mut s_bytes)?;
    }
    ensure!(
        rows_reader.row_bytes == ENGRAM_DIM
            && scales_reader.row_bytes == ENGRAM_DIM / ENGRAM_SCALE_GROUP
    );
    let row_dev = upload(gpu, &r_bytes)?;
    let scale_dev = upload(gpu, &s_bytes)?;
    let slots_u32: Vec<u32> = (0..(tokens * cols) as u32).collect();
    let slots = upload(gpu, &le_bytes(&slots_u32, u32::to_le_bytes))?;

    let mut rng = Rng(0xee12_1400);
    let row_elems = shape.hc.copies * shape.hidden;
    let init_u16 = activations(&mut rng, tokens * row_elems);
    let streams = upload(gpu, &le_bytes(&init_u16, u16::to_le_bytes))?;
    let tids = [100u32, IMAGE_TOKEN_ID, 200u32, IMAGE_TOKEN_ID];
    let tids_dev = upload(gpu, &le_bytes(&tids, u32::to_le_bytes))?;

    engram.apply(
        gpu,
        &scratch,
        row_dev,
        scale_dev,
        slots,
        slots,
        streams,
        Some(tids_dev),
        tokens,
        None,
        stream,
    )?;
    let after = download(gpu, streams, tokens * row_elems)?;
    for t in 0..tokens {
        let sl = t * row_elems..(t + 1) * row_elems;
        let changed = init_u16[sl.clone()]
            .iter()
            .zip(&after[sl])
            .filter(|(a, b)| a != b)
            .count();
        if tids[t] == IMAGE_TOKEN_ID {
            ensure!(
                changed == 0,
                "token {t} (image): Engram modified {changed} values!"
            );
        } else {
            ensure!(
                changed > row_elems / 10,
                "token {t} (text): Engram only changed {changed} values"
            );
        }
    }
    println!(
        "[Engram VL masking] image tokens 0 values modified (bit-exact); text tokens updated cleanly"
    );
    free_store(gpu, &store)?;
    for p in [row_dev, scale_dev, slots, streams, tids_dev] {
        gpu.free(p)?;
    }
    Ok(())
}

#[test]
#[ignore = "needs GB10 GPU"]
fn zero_copy_gpu_attn_index_matches_window_positions() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = BlockKernels::load(gpu)?;
    for &(start_pos, rows, groups, ring) in &[
        (0usize, 8usize, 0usize, false),
        (124, 10, 37, false),
        (500, 1, 64, true),
        (500, 8, 64, false),
    ] {
        let keys = WINDOW + groups;
        let idx = gpu.alloc(rows * keys * 4)?;
        index::attn_index(
            gpu,
            k.index.attn_index,
            DevicePtr::NULL,
            idx,
            keys,
            0,
            start_pos,
            rows,
            ring,
            0,
            stream,
        )?;
        gpu.synchronize(stream)?;
        let mut got_b = vec![0u8; rows * keys * 4];
        gpu.copy_d2h(idx, &mut got_b)?;
        let got: Vec<i32> = got_b
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for r in 0..rows {
            let at = start_pos + r;
            let first = (at + 1).saturating_sub(WINDOW);
            for j in 0..keys {
                let want = if j < WINDOW {
                    if first + j <= at {
                        if ring {
                            ((first + j) % WINDOW) as i32
                        } else {
                            (first + j + WINDOW - start_pos) as i32
                        }
                    } else {
                        -1
                    }
                } else {
                    (j - WINDOW) as i32
                };
                ensure!(
                    got[r * keys + j] == want,
                    "start={start_pos} row={r} j={j} ring={ring}: got {}, want {want}",
                    got[r * keys + j]
                );
            }
        }
        gpu.free(idx)?;
    }
    println!("[zero-copy GPU attn_index] window + sequential compressed fill bit-exact");
    Ok(())
}
