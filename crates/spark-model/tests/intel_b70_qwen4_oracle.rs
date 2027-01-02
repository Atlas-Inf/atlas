// SPDX-License-Identifier: AGPL-3.0-only

//! Persistent Intel Arc Pro B70 parity gate for Qwen4-35B-A3B (`qwen4_exp`)
//! kernels against Atlas's HuggingFace-verified FP32 CPU reference
//! (`atlas_core::qwen4exp_reference`).

#![cfg(all(feature = "intel", not(feature = "cuda")))]

#[rustfmt::skip]
mod oracle {

use atlas_core::qwen4exp_reference as ref_cpu;
use spark_model::layers::ops;
use spark_model::layers::qwen3_attention::HcLowRank;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::intel_backend::IntelGpuBackend;

const HC: usize = 4;
const HIDDEN: usize = 2048;
const RANK: usize = 256;
const EPS: f32 = 1e-6;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn signed(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (u * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.signed(scale)).collect()
    }
}

fn bf16_round(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|&v| half::bf16::from_f32(v).to_f32())
        .collect()
}

fn transpose(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; v.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = v[r * cols + c];
        }
    }
    out
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn upload(g: &dyn GpuBackend, bytes: &[u8]) -> DevicePtr {
    let p = g.alloc(bytes.len()).expect("alloc");
    g.copy_h2d(bytes, p).expect("h2d");
    p
}

fn download_bf16(g: &dyn GpuBackend, p: DevicePtr, n: usize) -> Vec<f32> {
    let mut buf = vec![0u8; n * 2];
    g.copy_d2h(p, &mut buf).expect("d2h");
    buf.chunks_exact(2)
        .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

fn download_f32(g: &dyn GpuBackend, p: DevicePtr, n: usize) -> Vec<f32> {
    let mut buf = vec![0u8; n * 4];
    g.copy_d2h(p, &mut buf).expect("d2h");
    buf.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn metrics(got: &[f32], want: &[f32]) -> (f32, f64) {
    assert_eq!(got.len(), want.len());
    let mut max_abs = 0.0f32;
    let (mut dot, mut ng, mut nw) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in got.iter().zip(want.iter()) {
        assert!(a.is_finite(), "non-finite GPU output");
        max_abs = max_abs.max((a - b).abs());
        dot += (a as f64) * (b as f64);
        ng += (a as f64) * (a as f64);
        nw += (b as f64) * (b as f64);
    }
    let cos = if ng > 0.0 && nw > 0.0 {
        dot / (ng.sqrt() * nw.sqrt())
    } else {
        1.0
    };
    (max_abs, cos)
}

fn check_parity(label: &str, got: &[f32], want: &[f32], max_tol: f32) {
    let (max_abs, cos) = metrics(got, want);
    println!("  [PARITY] {label:32} max_abs={max_abs:.6e} (tol={max_tol:.1e}) cos={cos:.8}");
    assert!(
        max_abs <= max_tol && cos >= 0.9999,
        "PARITY FAIL {label}: max_abs={max_abs} > {max_tol} or cos={cos}"
    );
}

#[path = "intel_b70_qwen4_oracle/mhc.rs"]
mod mhc;
#[path = "intel_b70_qwen4_oracle/ple.rs"]
mod ple;
#[path = "intel_b70_qwen4_oracle/qsa.rs"]
mod qsa;

#[test]
fn intel_b70_qwen4_ple_qsa_hc_oracle_parity() {
    let gpu = IntelGpuBackend::new().expect("Intel Arc Pro B70 backend");
    println!(
        "=== Intel B70 Qwen4-35B-A3B Oracle Parity Gate ({}) ===",
        gpu.device_name()
    );
    ple::run(&gpu);
    qsa::run(&gpu);
    mhc::run(&gpu);
    println!("=== ALL INTEL B70 QWEN4-35B-A3B ORACLE PARITY GATES PASSED! ===");
}
}
