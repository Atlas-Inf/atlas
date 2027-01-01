// SPDX-License-Identifier: AGPL-3.0-only

//! MiniCPM-V 4.7's vision tower on the Intel backend against transformers,
//! image file to image tokens. Same oracle as `minicpmv_vision/gpu_tests.rs`:
//! `target/minicpmv-oracle` at the repo root.
//!
//! `ATLAS_INTEL_DEVICE=cpu` with an `INTEL_LIB_DEVICE=cpu` library runs it
//! without the GPU.

#![cfg(all(feature = "intel", not(feature = "cuda")))]

use std::path::Path;

use atlas_core::config::parse_config;
use base64::Engine;
use spark_model::minicpmv_vision::MiniCpmVisionTower;
use spark_model::vision_preprocess::probe_slices;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::intel_backend::IntelGpuBackend;
use spark_runtime::weights::SafetensorsLoader;

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot =
        |x: &[f32], y: &[f32]| -> f64 { x.iter().zip(y).map(|(&x, &y)| x as f64 * y as f64).sum() };
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

fn read(gpu: &dyn GpuBackend, ptr: DevicePtr, bytes: usize) -> Vec<u8> {
    let mut out = vec![0u8; bytes];
    gpu.copy_d2h(ptr, &mut out).unwrap();
    out
}

#[test]
#[ignore = "needs target/minicpmv-oracle and an Intel device"]
fn embeddings_match_transformers() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/minicpmv-oracle");
    let gpu = IntelGpuBackend::new().unwrap();
    let config = parse_config(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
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

    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| {
            Some(
                e.unwrap()
                    .file_name()
                    .to_str()?
                    .strip_suffix(".png")?
                    .to_owned(),
            )
        })
        .collect();
    names.sort();
    assert!(!names.is_empty(), "no images in {}", dir.display());
    let mut failed = Vec::new();
    for name in &names {
        let png = std::fs::read(dir.join(format!("{name}.png"))).unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(png);
        let crops = probe_slices(&format!("data:image/png;base64,{b64}"), vision)
            .unwrap()
            .preprocess(vision)
            .unwrap();
        let crops: Vec<_> = crops
            .iter()
            .map(|(p, h, w)| (p.as_slice(), *h, *w))
            .collect();
        let start = std::time::Instant::now();
        let shapes = tower.forward_batched(&crops, &gpu, 0).unwrap();
        gpu.synchronize(0).unwrap();
        let took = start.elapsed();
        let rows: usize = shapes.iter().map(|s| s.2).sum();

        let want = golden.get(name).unwrap();
        assert_eq!(want.shape, [rows, hidden], "{name}");
        let want: Vec<f32> = read(&gpu, want.ptr, rows * hidden * 4)
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let got: Vec<f32> = read(&gpu, tower.buf_out, rows * hidden * 2)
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
        // In BF16 a token or two per image lands at 0.97 to 0.99 on every backend, and
        // often the same one, so the bound is on how many do.
        let low = per_row.iter().filter(|&&c| c < 0.99).count();
        eprintln!("  {low} tokens below 0.99");
        if mean <= 0.999 || worst <= 0.95 || low * 100 > rows {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}
