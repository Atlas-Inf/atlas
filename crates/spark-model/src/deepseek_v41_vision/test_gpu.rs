// SPDX-License-Identifier: AGPL-3.0-only

//! GPU parity test (`#[ignore]`): DeepSeek-V4.1-1214 Vision Tower against the
//! official PyTorch reference (`inference/vision.py` + `inference/image_processor.py`)
//! on real native 1214 weights and real images (`carrots.jpeg`, `corn.jpeg`).
//!
//!   ATLAS_DSV41_CKPT=<checkpoint dir> ATLAS_DSV41_VIS_REF=<ref dump dir> \
//!     cargo test --release -p spark-model --lib deepseek_v41_vision::test_gpu \
//!     -- --ignored --nocapture --test-threads=1

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use atlas_core::config::parse_config;
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::GpuBackend;
use spark_runtime::weights::{WeightDtype, WeightStore, WeightTensor};

use super::DeepseekV41VisionTower;
use crate::vision_preprocess::preprocess_image;

fn encode_base64(input: &[u8]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            LUT[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            LUT[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn load_vision_store(gpu: &dyn GpuBackend, dir: &Path) -> Result<WeightStore> {
    let idx: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
    let wm = idx["weight_map"].as_object().context("weight_map")?;
    let mut by_shard: HashMap<String, Vec<String>> = HashMap::new();
    for (name, shard) in wm {
        if name.starts_with("vision.")
            || name.starts_with("aligner.")
            || matches!(name.as_str(), "image_start" | "image_newline" | "image_end")
        {
            by_shard
                .entry(shard.as_str().context("shard str")?.to_owned())
                .or_default()
                .push(name.clone());
        }
    }
    let mut map = HashMap::new();
    for (shard, names) in by_shard {
        let mut f = File::open(dir.join(&shard)).with_context(|| shard.clone())?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let hdr_len = u64::from_le_bytes(len_buf);
        let mut hdr_bytes = vec![0u8; hdr_len as usize];
        f.read_exact(&mut hdr_bytes)?;
        let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)?;
        for name in names {
            let t = hdr
                .get(&name)
                .with_context(|| format!("{name} in {shard}"))?;
            let [lo, hi]: [u64; 2] = serde_json::from_value(t["data_offsets"].clone())?;
            let shape: Vec<usize> = serde_json::from_value(t["shape"].clone())?;
            let dtype = WeightDtype::from_safetensors_str(t["dtype"].as_str().unwrap_or(""))?;
            f.seek(SeekFrom::Start(8 + hdr_len + lo))?;
            let mut raw = vec![0u8; (hi - lo) as usize];
            f.read_exact(&mut raw)?;
            let ptr = gpu.alloc(raw.len().max(1))?;
            gpu.copy_h2d(&raw, ptr)?;
            map.insert(name, WeightTensor { ptr, shape, dtype });
        }
    }
    Ok(WeightStore::from_map(map))
}

fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect()
}

fn metrics(got: &[f32], want: &[f32]) -> (f64, f64, f64, usize) {
    assert_eq!(got.len(), want.len());
    let (mut dot, mut ng, mut nw, mut diff2, mut max_abs) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut non_finite = 0usize;
    for (&a, &b) in got.iter().zip(want) {
        if !a.is_finite() {
            non_finite += 1;
            continue;
        }
        let (af, bf) = (f64::from(a), f64::from(b));
        dot += af * bf;
        ng += af * af;
        nw += bf * bf;
        let d = (af - bf).abs();
        diff2 += d * d;
        if d > max_abs {
            max_abs = d;
        }
    }
    let cos = dot / (ng.sqrt() * nw.sqrt()).max(1e-30);
    let rel_l2 = (diff2 / nw.max(1e-30)).sqrt();
    (cos, rel_l2, max_abs, non_finite)
}

#[test]
#[ignore = "needs GB10 GPU, ATLAS_DSV41_CKPT, and ATLAS_DSV41_VIS_REF from inference/vision.py"]
fn vision_tower_matches_pytorch_reference_on_native_1214() -> Result<()> {
    let ckpt = std::env::var("ATLAS_DSV41_CKPT").context("ATLAS_DSV41_CKPT")?;
    let ref_dir = std::env::var("ATLAS_DSV41_VIS_REF").context("ATLAS_DSV41_VIS_REF")?;
    let ckpt_path = Path::new(&ckpt);
    let ref_path = Path::new(&ref_dir);

    let cfg = parse_config(&std::fs::read_to_string(ckpt_path.join("config.json"))?)?;
    let vcfg = cfg.vision.as_ref().context("vision config")?;
    let gpu = AtlasCudaBackend::new(0, &atlas_kernels::ptx_modules()).context("CUDA backend")?;
    gpu.bind_to_thread()?;
    let stream = gpu.default_stream();

    let t0 = Instant::now();
    let store = load_vision_store(&gpu, ckpt_path)?;
    let tower = DeepseekV41VisionTower::new(&store, &cfg, &gpu)?;
    println!(
        "Loaded native 1214 Vision Tower in {:.1} ms",
        t0.elapsed().as_secs_f64() * 1e3
    );

    for name in ["carrots", "corn"] {
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(ref_path.join(format!("{name}.json")))?)?;
        let n_vit_h = meta["n_vit_h"].as_u64().context("n_vit_h")? as usize;
        let n_vit_w = meta["n_vit_w"].as_u64().context("n_vit_w")? as usize;
        let total_tokens = meta["total_tokens"].as_u64().context("total_tokens")? as usize;
        let py_patches = bf16_bytes_to_f32(&std::fs::read(
            ref_path.join(format!("{name}_patches.bf16")),
        )?);
        let py_out = bf16_bytes_to_f32(&std::fs::read(ref_path.join(format!("{name}_out.bf16")))?);

        // 1. Exact PyTorch patches -> CUDA Vision Tower kernel parity + warm timing
        let grids = tower.forward_batched(&[(&py_patches, n_vit_h, n_vit_w)], &gpu, stream)?;
        gpu.synchronize(stream)?;
        assert_eq!(grids, vec![(1, total_tokens, total_tokens)]);

        let t_enc = Instant::now();
        let iters = 5;
        for _ in 0..iters {
            tower.forward_batched(&[(&py_patches, n_vit_h, n_vit_w)], &gpu, stream)?;
        }
        gpu.synchronize(stream)?;
        let ms = t_enc.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let mut out_bytes = vec![0u8; total_tokens * tower.out_hidden_size * 2];
        gpu.copy_d2h(tower.buf_out, &mut out_bytes)?;
        let cuda_out = bf16_bytes_to_f32(&out_bytes);
        let (cos, rel_l2, max_abs, non_finite) = metrics(&cuda_out, &py_out);
        println!(
            "[{name} py-patches] grid={n_vit_h}x{n_vit_w} tokens={total_tokens} encode={ms:.2}ms \
             cos={cos:.6} rel_l2={rel_l2:.4e} max_abs={max_abs:.4e} non_finite={non_finite}"
        );
        ensure!(
            non_finite == 0,
            "{name}: non-finite values in vision output"
        );
        ensure!(
            cos > 0.999 && rel_l2 < 0.05,
            "{name} kernel parity failed: cos={cos}, rel_l2={rel_l2}"
        );

        // 2. End-to-end Rust preprocess_image + CUDA Vision Tower parity
        let img_bytes = std::fs::read(ref_path.join(format!("{name}.jpeg")))?;
        let data_uri = format!("data:image/jpeg;base64,{}", encode_base64(&img_bytes));
        let (rs_patches, gh, gw) = preprocess_image(&data_uri, vcfg)?;
        ensure!(
            (gh, gw) == (n_vit_h, n_vit_w),
            "{name}: Rust preprocess grid {gh}x{gw} != PyTorch {n_vit_h}x{n_vit_w}"
        );
        let (p_cos, p_rel, p_max, _) = metrics(&rs_patches, &py_patches);
        tower.forward_batched(&[(&rs_patches, gh, gw)], &gpu, stream)?;
        gpu.synchronize(stream)?;
        gpu.copy_d2h(tower.buf_out, &mut out_bytes)?;
        let e2e_out = bf16_bytes_to_f32(&out_bytes);
        let (e_cos, e_rel, e_max, e_nf) = metrics(&e2e_out, &py_out);
        println!(
            "[{name} rust-e2e  ] patches(cos={p_cos:.6} rel={p_rel:.4e} max={p_max:.4e}) \
             out(cos={e_cos:.6} rel={e_rel:.4e} max={e_max:.4e} nf={e_nf})"
        );
        ensure!(
            e_nf == 0 && e_cos > 0.99,
            "{name} e2e parity failed: cos={e_cos}"
        );
    }
    Ok(())
}
