// SPDX-License-Identifier: AGPL-3.0-only

//! The tower against transformers, image file to image tokens.
//!
//! `ATLAS_MINICPMV_ORACLE` names a directory holding the checkpoint's
//! `config.json`, its vision tensors (`vision_weights.safetensors`), the
//! images `small.png` and `big.png`, and `golden.safetensors`: per image the
//! reference's `[tokens, 2048]` f32 embeddings under the image's name.

use std::path::Path;

use atlas_core::config::parse_config;
use spark_runtime::cuda_backend::AtlasCudaBackend;
use spark_runtime::gpu::GpuBackend;
use spark_runtime::weights::SafetensorsLoader;

use crate::minicpmv_vision::MiniCpmVisionTower;
use crate::vision_preprocess::{fixtures, probe_slices};

const TARGET: &str = "minicpm-v-4.7-35b-a3b";

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot =
        |x: &[f32], y: &[f32]| -> f64 { x.iter().zip(y).map(|(&x, &y)| x as f64 * y as f64).sum() };
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

#[test]
#[ignore = "needs a GPU, a real kernel build and ATLAS_MINICPMV_ORACLE"]
fn embeddings_match_transformers() {
    let dir = std::env::var("ATLAS_MINICPMV_ORACLE").expect("ATLAS_MINICPMV_ORACLE");
    let dir = Path::new(&dir);
    let kernels = atlas_kernels::ptx_for_exact_target(TARGET, "nvfp4").expect("target kernels");
    let gpu = AtlasCudaBackend::new(0, &kernels.modules).unwrap();
    let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let config = parse_config(&text).unwrap();
    let vision = config.vision.as_ref().unwrap();
    let load = |file: &str| {
        SafetensorsLoader::new()
            .load_file(&dir.join(file), &gpu, 0)
            .unwrap()
    };
    let weights = load("vision_weights.safetensors");
    let golden = load("golden.safetensors");
    let tower = MiniCpmVisionTower::new(&weights, &config, &gpu).unwrap();
    let hidden = tower.out_hidden_size;

    for name in ["small", "big"] {
        let png = std::fs::read(dir.join(format!("{name}.png"))).unwrap();
        let crops = probe_slices(&fixtures::data_uri("image/png", &png), vision)
            .unwrap()
            .preprocess(vision)
            .unwrap();
        let crops: Vec<_> = crops
            .iter()
            .map(|(p, h, w)| (p.as_slice(), *h, *w))
            .collect();
        let stream = gpu.default_stream();
        let encode = || {
            let start = std::time::Instant::now();
            let shapes = tower.forward_batched(&crops, &gpu, stream).unwrap();
            gpu.synchronize(stream).unwrap();
            (start.elapsed(), shapes)
        };
        encode();
        let (took, shapes) = (0..5).map(|_| encode()).min_by_key(|r| r.0).unwrap();
        let rows: usize = shapes.iter().map(|s| s.2).sum();

        let want = golden.get(name).unwrap();
        assert_eq!(want.shape, [rows, hidden], "{name}");
        let mut bytes = vec![0u8; rows * hidden * 4];
        gpu.copy_d2h(want.ptr, &mut bytes).unwrap();
        let want: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let mut bytes = vec![0u8; rows * hidden * 2];
        gpu.copy_d2h(tower.buf_out, &mut bytes).unwrap();
        let got: Vec<f32> = bytes
            .chunks_exact(2)
            .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect();

        let per_row: Vec<f64> = got
            .chunks_exact(hidden)
            .zip(want.chunks_exact(hidden))
            .map(|(g, w)| cosine(g, w))
            .collect();
        let worst = per_row.iter().copied().fold(1.0, f64::min);
        let mean = per_row.iter().sum::<f64>() / rows as f64;
        eprintln!(
            "{name}: {} crops, {rows} tokens, {took:.1?}, cosine mean {mean:.6} worst {worst:.6}",
            crops.len()
        );
        assert!(
            mean > 0.999 && worst > 0.99,
            "{name}: mean {mean} worst {worst}"
        );
    }
}
