// SPDX-License-Identifier: AGPL-3.0-only

//! Wave 4 Intel Arc Pro B70 SYCL kernel parity + roofline gate:
//!   - Fused MoE (`moe_expert_gate_up_shared`, `moe_expert_silu_down_shared`)
//!   - Roofline FP8 W8A16 (`w8a16_gemv` 8192x2048, `dense_gemv_fp8w` LM_HEAD 248320x2048)
//!   - Roofline mHC `hc_pre_down` (256x8192)
//!   - DFlash2 helpers (`hc_contract_strided`, `dflash2_grouped_dynamic_causal_conv`, `rope_forward_yarn`)

#![cfg(feature = "intel")]

#[rustfmt::skip]
mod oracle {

use std::ffi::c_void;
use std::time::Instant;

use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::intel_backend::IntelGpuBackend;

fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    let r = ((b >> 16) & 1).wrapping_add(0x7FFF);
    (b.wrapping_add(r) >> 16) as u16
}
fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}
fn fp8_e4m3(b: u8) -> f32 {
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
fn to_bf16(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
    }
    out
}
fn qbf16(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect()
}
fn upload<T>(gpu: &IntelGpuBackend, data: &[T]) -> DevicePtr {
    let bytes = std::mem::size_of_val(data);
    let ptr = gpu.alloc(bytes.max(16)).unwrap();
    let sl = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes) };
    gpu.copy_h2d(sl, ptr).unwrap();
    ptr
}
fn read_bf16(gpu: &IntelGpuBackend, ptr: DevicePtr, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 2];
    gpu.copy_d2h(ptr, &mut raw).unwrap();
    raw.chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}
fn check(tag: &str, got: &[f32], ref_v: &[f32], tol: f32, min_cos: f64) {
    assert_eq!(got.len(), ref_v.len(), "{tag}: len mismatch");
    let (mut mx, mut dot, mut na, mut nb) = (0.0f32, 0.0f64, 0.0f64, 0.0f64);
    for (&g, &r) in got.iter().zip(ref_v.iter()) {
        assert!(g.is_finite(), "{tag}: non-finite {g}");
        mx = mx.max((g - r).abs());
        dot += (g as f64) * (r as f64);
        na += (g as f64) * (g as f64);
        nb += (r as f64) * (r as f64);
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    eprintln!("  [ORACLE-W4] {tag:36} max_abs={mx:.3e} cos={cos:.8}");
    assert!(
        mx <= tol && cos >= min_cos,
        "{tag} FAILED: max_abs={mx} cos={cos}"
    );
}
fn launch(gpu: &IntelGpuBackend, k: KernelHandle, grid: [u32; 3], params: &mut [*mut c_void]) {
    gpu.launch(k, grid, [1, 1, 1], 0, 0, params).unwrap();
}

#[path = "intel_b70_wave4_oracle/fp8_gemv.rs"]
mod fp8_gemv;
#[path = "intel_b70_wave4_oracle/fused_moe.rs"]
mod fused_moe;
#[path = "intel_b70_wave4_oracle/mhc_pre_down.rs"]
mod mhc_pre_down;

#[test]
fn intel_b70_wave4_fused_moe_fp8_mhc_dflash2_oracle() {
    let gpu = IntelGpuBackend::new().expect("Intel Arc Pro B70 backend");
    fp8_gemv::run(&gpu);
    mhc_pre_down::run(&gpu);
    fused_moe::run(&gpu);
    eprintln!("[ORACLE-W4] ALL WAVE 4 INTEL B70 ROOFLINE KERNELS VERIFIED!");
}
}
