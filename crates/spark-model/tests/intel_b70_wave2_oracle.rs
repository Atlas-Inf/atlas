// SPDX-License-Identifier: AGPL-3.0-only

//! Wave 2 Intel Arc Pro B70 SYCL kernel parity + roofline gate.
//!
//! Verifies GDN (`causal_conv1d_update`, `gated_delta_rule_decode`),
//! MoE (`moe_topk_softmax`, `moe_expert_gemv`, `moe_weighted_sum`),
//! Paged Attention (`reshape_and_cache_flash`, `paged_decode_attn`),
//! and Misc (`argmax_bf16_batch`, `bf16_add_inplace`, `batched_embed`,
//! `batched_embed_fp8_const`) against exact FP32 CPU references on live B70.

#![cfg(feature = "intel")]

#[rustfmt::skip]
mod oracle {

use std::ffi::c_void;
use std::time::Instant;

use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::intel_backend::IntelGpuBackend;

fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    let round = ((b >> 16) & 1).wrapping_add(0x7FFF);
    (b.wrapping_add(round) >> 16) as u16
}
fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}
fn det(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}
fn to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
    }
    out
}
fn upload<T>(gpu: &IntelGpuBackend, data: &[T]) -> DevicePtr {
    let bytes = std::mem::size_of_val(data);
    let ptr = gpu.alloc(bytes.max(16)).unwrap();
    let slice = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes) };
    gpu.copy_h2d(slice, ptr).unwrap();
    ptr
}
fn read_bf16(gpu: &IntelGpuBackend, ptr: DevicePtr, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 2];
    gpu.copy_d2h(ptr, &mut raw).unwrap();
    raw.chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}
fn read_f32(gpu: &IntelGpuBackend, ptr: DevicePtr, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 4];
    gpu.copy_d2h(ptr, &mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn read_u32(gpu: &IntelGpuBackend, ptr: DevicePtr, n: usize) -> Vec<u32> {
    let mut raw = vec![0u8; n * 4];
    gpu.copy_d2h(ptr, &mut raw).unwrap();
    raw.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn check(tag: &str, got: &[f32], ref_v: &[f32], max_abs_tol: f32, min_cos: f64) {
    assert_eq!(got.len(), ref_v.len(), "{tag}: len mismatch");
    let mut max_abs = 0.0f32;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&g, &r) in got.iter().zip(ref_v.iter()) {
        assert!(g.is_finite(), "{tag}: non-finite GPU output {g}");
        max_abs = max_abs.max((g - r).abs());
        dot += (g as f64) * (r as f64);
        na += (g as f64) * (g as f64);
        nb += (r as f64) * (r as f64);
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    eprintln!("  [ORACLE-W2] {tag:34} max_abs={max_abs:.3e} cos={cos:.8}");
    assert!(
        max_abs <= max_abs_tol && cos >= min_cos,
        "{tag} FAILED: max_abs={max_abs} cos={cos}"
    );
}
fn launch(gpu: &IntelGpuBackend, k: KernelHandle, grid: [u32; 3], params: &mut [*mut c_void]) {
    gpu.launch(k, grid, [1, 1, 1], 0, 0, params).unwrap();
}

fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let s = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let e = ((b >> 3) & 0x0F) as i32;
    let m = (b & 0x07) as i32;
    if e == 0 {
        s * (m as f32) * (2.0f32).powi(-9)
    } else if e == 15 && m == 7 {
        0.0
    } else {
        s * (1.0 + (m as f32) / 8.0) * (2.0f32).powi(e - 7)
    }
}

#[path = "intel_b70_wave2_oracle/gdn.rs"]
mod gdn;
#[path = "intel_b70_wave2_oracle/misc.rs"]
mod misc;
#[path = "intel_b70_wave2_oracle/moe.rs"]
mod moe;
#[path = "intel_b70_wave2_oracle/paged_attention.rs"]
mod paged_attention;

#[test]
fn intel_b70_wave2_gdn_moe_attn_misc_oracle() {
    let gpu = IntelGpuBackend::new().expect("Intel Arc Pro B70 backend");
    gdn::run(&gpu);
    moe::run(&gpu);
    paged_attention::run(&gpu);
    misc::run(&gpu);
    eprintln!("[ORACLE-W2] ALL WAVE 2 INTEL B70 KERNELS VERIFIED!");
}
}
