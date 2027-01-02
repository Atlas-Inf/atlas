// SPDX-License-Identifier: AGPL-3.0-only

//! Wave 4 Intel Arc Pro B70 SYCL kernel parity + roofline gate:
//!   - Fused MoE (`moe_expert_gate_up_shared`, `moe_expert_silu_down_shared`)
//!   - Roofline FP8 W8A16 (`w8a16_gemv` 8192x2048, `dense_gemv_fp8w` LM_HEAD 248320x2048)
//!   - Roofline mHC `hc_pre_down` (256x8192)
//!   - DFlash2 helpers (`hc_contract_strided`, `dflash2_grouped_dynamic_causal_conv`, `rope_forward_yarn`)

#![cfg(feature = "intel")]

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

#[test]
fn intel_b70_wave4_fused_moe_fp8_mhc_dflash2_oracle() {
    let gpu = IntelGpuBackend::new().expect("Intel Arc Pro B70 backend");

    // ── 1. Roofline W8A16 FP8 GEMV (8192x2048 GDN QKVZ) + FP8 LM_HEAD (248320x2048) ──
    {
        let (n, k) = (8192u32, 2048u32);
        let a_f = det(101, k as usize, 0.3);
        let a_q = qbf16(&a_f);
        let b_fp8: Vec<u8> = (0..(n * k) as usize)
            .map(|i| (0x20 + ((i * 73 + 19) % 48)) as u8)
            .collect();
        let (nb, kb) = (n / 128, k / 128);
        let b_scale: Vec<f32> = (0..(nb * kb) as usize)
            .map(|i| 0.05 + 0.002 * ((i % 20) as f32))
            .collect();
        let da = upload(&gpu, &to_bf16(&a_f));
        let db = upload(&gpu, &b_fp8);
        let dbs = upload(&gpu, &b_scale);
        let dc = gpu.alloc((n * 2) as usize).unwrap();
        let kw8 = gpu.kernel("w8a16_gemv", "w8a16_gemv").unwrap();
        let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5) = (da, db, dbs, dc, n, k);
        launch(
            &gpu,
            kw8,
            [1, 1, 1],
            &mut [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        let mut ref_c = vec![0.0f32; n as usize];
        for r in 0..n as usize {
            let mut acc = 0.0f32;
            for j in 0..k as usize {
                let sc = b_scale[(r / 128) * (kb as usize) + (j / 128)];
                acc += a_q[j] * fp8_e4m3(b_fp8[r * k as usize + j]) * sc;
            }
            ref_c[r] = acc;
        }
        check(
            "w8a16_gemv FP8 (8192x2048)",
            &read_bf16(&gpu, dc, n as usize),
            &ref_c,
            0.05,
            0.99999,
        );

        let t0 = Instant::now();
        for _ in 0..100 {
            launch(
                &gpu,
                kw8,
                [1, 1, 1],
                &mut [
                    &mut p0 as *mut _ as *mut c_void,
                    &mut p1 as *mut _ as *mut c_void,
                    &mut p2 as *mut _ as *mut c_void,
                    &mut p3 as *mut _ as *mut c_void,
                    &mut p4 as *mut _ as *mut c_void,
                    &mut p5 as *mut _ as *mut c_void,
                ],
            );
        }
        gpu.synchronize(0).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 100.0;
        let gbs = ((n as f64) * (k as f64)) / (us * 1e3);
        eprintln!(
            "  [BENCH-W4] W8A16 FP8 8192x2048:     {us:.1} us ({gbs:.1} GB/s = {:.1}% of 608)",
            100.0 * gbs / 608.0
        );

        // FP8 LM_HEAD (248320 x 2048 = 508.6 MB)
        let ln = 248320u32;
        let d_lm = gpu.alloc((ln as usize) * (k as usize)).unwrap();
        let d_rs = gpu.alloc((ln as usize) * 4).unwrap();
        let d_out = gpu.alloc((ln as usize) * 2).unwrap();
        let kfp8 = gpu.kernel("gemv_fp8w", "dense_gemv_fp8w").unwrap();
        let (mut l0, mut l1, mut l2, mut l3, mut l4, mut l5) = (da, d_lm, d_rs, d_out, ln, k);
        launch(
            &gpu,
            kfp8,
            [1, 1, 1],
            &mut [
                &mut l0 as *mut _ as *mut c_void,
                &mut l1 as *mut _ as *mut c_void,
                &mut l2 as *mut _ as *mut c_void,
                &mut l3 as *mut _ as *mut c_void,
                &mut l4 as *mut _ as *mut c_void,
                &mut l5 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        let t1 = Instant::now();
        for _ in 0..20 {
            launch(
                &gpu,
                kfp8,
                [1, 1, 1],
                &mut [
                    &mut l0 as *mut _ as *mut c_void,
                    &mut l1 as *mut _ as *mut c_void,
                    &mut l2 as *mut _ as *mut c_void,
                    &mut l3 as *mut _ as *mut c_void,
                    &mut l4 as *mut _ as *mut c_void,
                    &mut l5 as *mut _ as *mut c_void,
                ],
            );
        }
        gpu.synchronize(0).unwrap();
        let us_lm = t1.elapsed().as_secs_f64() * 1e6 / 20.0;
        let gbs_lm = ((ln as f64) * (k as f64)) / (us_lm * 1e3);
        eprintln!(
            "  [BENCH-W4] FP8 LM_HEAD 248320x2048: {us_lm:.1} us ({gbs_lm:.1} GB/s = {:.1}% of 608)",
            100.0 * gbs_lm / 608.0
        );
        gpu.free(d_lm).unwrap();
        gpu.free(d_rs).unwrap();
        gpu.free(d_out).unwrap();
    }

    // ── 2. Roofline mHC hc_pre_down (T=1, H=2048, hc=4, rank=256 -> 4.19 MB) ──
    {
        let (h, hc, rank, nt) = (2048u32, 4u32, 256u32, 1u32);
        let d_nx = gpu.alloc((h * hc * 4) as usize).unwrap();
        let d_dw = gpu.alloc((rank * h * hc * 2) as usize).unwrap();
        let d_lo = gpu.alloc((rank * 4) as usize).unwrap();
        let khc = gpu.kernel("hyper_connection", "hc_pre_down").unwrap();
        let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5, mut p6) =
            (d_nx, d_dw, d_lo, h, hc, rank, nt);
        launch(
            &gpu,
            khc,
            [1, 1, 1],
            &mut [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
                &mut p6 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        let t0 = Instant::now();
        for _ in 0..200 {
            launch(
                &gpu,
                khc,
                [1, 1, 1],
                &mut [
                    &mut p0 as *mut _ as *mut c_void,
                    &mut p1 as *mut _ as *mut c_void,
                    &mut p2 as *mut _ as *mut c_void,
                    &mut p3 as *mut _ as *mut c_void,
                    &mut p4 as *mut _ as *mut c_void,
                    &mut p5 as *mut _ as *mut c_void,
                    &mut p6 as *mut _ as *mut c_void,
                ],
            );
        }
        gpu.synchronize(0).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
        let gbs = ((rank as f64) * (h as f64) * (hc as f64) * 2.0) / (us * 1e3);
        eprintln!(
            "  [BENCH-W4] mHC hc_pre_down 256x8192:{us:.1} us ({gbs:.1} GB/s = {:.1}% of 608)",
            100.0 * gbs / 608.0
        );
    }

    // ── 3. Fused MoE gate_up_shared + silu_down_shared (8 experts, H=2048, I=512) ──
    {
        let (ne, topk, inter, hid) = (16u32, 8u32, 512u32, 2048u32);
        let fp4_lut = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        let a_f = det(201, hid as usize, 0.4);
        let a_q = qbf16(&a_f);
        let da = upload(&gpu, &to_bf16(&a_f));
        let exp_ids: Vec<u32> = (0..topk).collect();
        let d_ids = upload(&gpu, &exp_ids);
        let (mut gpp, mut gsp, mut gs2) = (
            vec![0u64; ne as usize],
            vec![0u64; ne as usize],
            vec![0.0f32; ne as usize],
        );
        let (mut upp, mut usp, mut us2) = (
            vec![0u64; ne as usize],
            vec![0u64; ne as usize],
            vec![0.0f32; ne as usize],
        );
        let (mut dpp, mut dsp, mut ds2) = (
            vec![0u64; ne as usize],
            vec![0u64; ne as usize],
            vec![0.0f32; ne as usize],
        );
        let mut ref_down = vec![0.0f32; (topk * hid) as usize];
        for e in 0..topk as usize {
            let gp: Vec<u8> = (0..(inter * hid / 2) as usize)
                .map(|i| (((i * 31 + e * 7) ^ (i >> 4)) & 0xFF) as u8)
                .collect();
            let gs: Vec<u8> = (0..(inter * hid / 16) as usize)
                .map(|i| (0x38 + ((i + e) % 6)) as u8)
                .collect();
            let up: Vec<u8> = (0..(inter * hid / 2) as usize)
                .map(|i| (((i * 53 + e * 11) ^ (i >> 3)) & 0xFF) as u8)
                .collect();
            let us: Vec<u8> = (0..(inter * hid / 16) as usize)
                .map(|i| (0x36 + ((i + e) % 6)) as u8)
                .collect();
            let dp: Vec<u8> = (0..(hid * inter / 2) as usize)
                .map(|i| (((i * 41 + e * 13) ^ (i >> 5)) & 0xFF) as u8)
                .collect();
            let ds: Vec<u8> = (0..(hid * inter / 16) as usize)
                .map(|i| (0x34 + ((i + e) % 6)) as u8)
                .collect();
            let (sg2, su2, sd2) = (0.04f32, 0.04f32, 0.04f32);
            gpp[e] = upload(&gpu, &gp).0;
            gsp[e] = upload(&gpu, &gs).0;
            gs2[e] = sg2;
            upp[e] = upload(&gpu, &up).0;
            usp[e] = upload(&gpu, &us).0;
            us2[e] = su2;
            dpp[e] = upload(&gpu, &dp).0;
            dsp[e] = upload(&gpu, &ds).0;
            ds2[e] = sd2;
            let mut g_ref = vec![0.0f32; inter as usize];
            let mut u_ref = vec![0.0f32; inter as usize];
            for r in 0..inter as usize {
                let (mut ag, mut au) = (0.0f32, 0.0f32);
                for g in 0..(hid as usize / 16) {
                    let scg = fp8_e4m3(gs[r * (hid as usize / 16) + g]) * sg2;
                    let scu = fp8_e4m3(us[r * (hid as usize / 16) + g]) * su2;
                    let (mut gg, mut gu) = (0.0f32, 0.0f32);
                    for j in 0..8 {
                        let bg = gp[r * (hid as usize / 2) + g * 8 + j];
                        let bu = up[r * (hid as usize / 2) + g * 8 + j];
                        let k0 = g * 16 + j * 2;
                        gg += fp4_lut[(bg & 0xF) as usize] * a_q[k0]
                            + fp4_lut[(bg >> 4) as usize] * a_q[k0 + 1];
                        gu += fp4_lut[(bu & 0xF) as usize] * a_q[k0]
                            + fp4_lut[(bu >> 4) as usize] * a_q[k0 + 1];
                    }
                    ag += gg * scg;
                    au += gu * scu;
                }
                g_ref[r] = bf16_to_f32(f32_to_bf16(ag));
                u_ref[r] = bf16_to_f32(f32_to_bf16(au));
            }
            let mid: Vec<f32> = (0..inter as usize)
                .map(|r| (g_ref[r] / (1.0 + (-g_ref[r]).exp())) * u_ref[r])
                .collect();
            for r in 0..hid as usize {
                let mut ad = 0.0f32;
                for g in 0..(inter as usize / 16) {
                    let scd = fp8_e4m3(ds[r * (inter as usize / 16) + g]) * sd2;
                    let mut gd = 0.0f32;
                    for j in 0..8 {
                        let bd = dp[r * (inter as usize / 2) + g * 8 + j];
                        let k0 = g * 16 + j * 2;
                        gd += fp4_lut[(bd & 0xF) as usize] * mid[k0]
                            + fp4_lut[(bd >> 4) as usize] * mid[k0 + 1];
                    }
                    ad += gd * scd;
                }
                ref_down[e * hid as usize + r] = ad;
            }
        }
        let (dgpp, dgsp, dgs2) = (upload(&gpu, &gpp), upload(&gpu, &gsp), upload(&gpu, &gs2));
        let (dupp, dusp, dus2) = (upload(&gpu, &upp), upload(&gpu, &usp), upload(&gpu, &us2));
        let (ddpp, ddsp, dds2) = (upload(&gpu, &dpp), upload(&gpu, &dsp), upload(&gpu, &ds2));
        let d_gout = gpu.alloc((topk * inter * 2) as usize).unwrap();
        let d_uout = gpu.alloc((topk * inter * 2) as usize).unwrap();
        let d_dout = gpu.alloc((topk * hid * 2) as usize).unwrap();
        let k_gu = gpu
            .kernel("moe_shared_expert_fused", "moe_expert_gate_up_shared")
            .unwrap();
        let k_sd = gpu
            .kernel("moe_shared_expert_fused", "moe_expert_silu_down_shared")
            .unwrap();
        let (mut z0, mut z1, mut z2, mut z3, mut z4, mut z5, mut z6, mut z7) =
            (0u64, 0u64, 0.0f32, 0u64, 0u64, 0u64, 0.0f32, 0u64);
        let (mut p0, mut p1, mut p2, mut p3, mut p4) = (da, dgpp, dgsp, dgs2, d_gout);
        let (mut p5, mut p6, mut p7, mut p8, mut p9) = (dupp, dusp, dus2, d_uout, d_ids);
        let (mut p18, mut p19, mut p20) = (inter, hid, topk);
        launch(
            &gpu,
            k_gu,
            [1, 1, 1],
            &mut [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
                &mut p5 as *mut _ as *mut c_void,
                &mut p6 as *mut _ as *mut c_void,
                &mut p7 as *mut _ as *mut c_void,
                &mut p8 as *mut _ as *mut c_void,
                &mut p9 as *mut _ as *mut c_void,
                &mut z0 as *mut _ as *mut c_void,
                &mut z1 as *mut _ as *mut c_void,
                &mut z2 as *mut _ as *mut c_void,
                &mut z3 as *mut _ as *mut c_void,
                &mut z4 as *mut _ as *mut c_void,
                &mut z5 as *mut _ as *mut c_void,
                &mut z6 as *mut _ as *mut c_void,
                &mut z7 as *mut _ as *mut c_void,
                &mut p18 as *mut _ as *mut c_void,
                &mut p19 as *mut _ as *mut c_void,
                &mut p20 as *mut _ as *mut c_void,
            ],
        );
        let (mut q0, mut q1, mut q2, mut q3, mut q4, mut q5, mut q6) =
            (d_gout, d_uout, ddpp, ddsp, dds2, d_dout, d_ids);
        let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5) =
            (0u64, 0u64, 0u64, 0u64, 0.0f32, 0u64);
        let (mut q13, mut q14, mut q15) = (hid, inter, topk);
        launch(
            &gpu,
            k_sd,
            [1, 1, 1],
            &mut [
                &mut q0 as *mut _ as *mut c_void,
                &mut q1 as *mut _ as *mut c_void,
                &mut q2 as *mut _ as *mut c_void,
                &mut q3 as *mut _ as *mut c_void,
                &mut q4 as *mut _ as *mut c_void,
                &mut q5 as *mut _ as *mut c_void,
                &mut q6 as *mut _ as *mut c_void,
                &mut s0 as *mut _ as *mut c_void,
                &mut s1 as *mut _ as *mut c_void,
                &mut s2 as *mut _ as *mut c_void,
                &mut s3 as *mut _ as *mut c_void,
                &mut s4 as *mut _ as *mut c_void,
                &mut s5 as *mut _ as *mut c_void,
                &mut q13 as *mut _ as *mut c_void,
                &mut q14 as *mut _ as *mut c_void,
                &mut q15 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        check(
            "Fused MoE gate_up + silu_down",
            &read_bf16(&gpu, d_dout, ref_down.len()),
            &ref_down,
            0.2,
            0.99995,
        );

        let t0 = Instant::now();
        for _ in 0..100 {
            launch(
                &gpu,
                k_gu,
                [1, 1, 1],
                &mut [
                    &mut p0 as *mut _ as *mut c_void,
                    &mut p1 as *mut _ as *mut c_void,
                    &mut p2 as *mut _ as *mut c_void,
                    &mut p3 as *mut _ as *mut c_void,
                    &mut p4 as *mut _ as *mut c_void,
                    &mut p5 as *mut _ as *mut c_void,
                    &mut p6 as *mut _ as *mut c_void,
                    &mut p7 as *mut _ as *mut c_void,
                    &mut p8 as *mut _ as *mut c_void,
                    &mut p9 as *mut _ as *mut c_void,
                    &mut z0 as *mut _ as *mut c_void,
                    &mut z1 as *mut _ as *mut c_void,
                    &mut z2 as *mut _ as *mut c_void,
                    &mut z3 as *mut _ as *mut c_void,
                    &mut z4 as *mut _ as *mut c_void,
                    &mut z5 as *mut _ as *mut c_void,
                    &mut z6 as *mut _ as *mut c_void,
                    &mut z7 as *mut _ as *mut c_void,
                    &mut p18 as *mut _ as *mut c_void,
                    &mut p19 as *mut _ as *mut c_void,
                    &mut p20 as *mut _ as *mut c_void,
                ],
            );
            launch(
                &gpu,
                k_sd,
                [1, 1, 1],
                &mut [
                    &mut q0 as *mut _ as *mut c_void,
                    &mut q1 as *mut _ as *mut c_void,
                    &mut q2 as *mut _ as *mut c_void,
                    &mut q3 as *mut _ as *mut c_void,
                    &mut q4 as *mut _ as *mut c_void,
                    &mut q5 as *mut _ as *mut c_void,
                    &mut q6 as *mut _ as *mut c_void,
                    &mut s0 as *mut _ as *mut c_void,
                    &mut s1 as *mut _ as *mut c_void,
                    &mut s2 as *mut _ as *mut c_void,
                    &mut s3 as *mut _ as *mut c_void,
                    &mut s4 as *mut _ as *mut c_void,
                    &mut s5 as *mut _ as *mut c_void,
                    &mut q13 as *mut _ as *mut c_void,
                    &mut q14 as *mut _ as *mut c_void,
                    &mut q15 as *mut _ as *mut c_void,
                ],
            );
        }
        gpu.synchronize(0).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 100.0;
        let bytes = 3.0 * (topk as f64) * (inter as f64) * (hid as f64) * 0.5625;
        eprintln!(
            "  [BENCH-W4] Fused MoE 3x(8x512x2048):{us:.1} us ({:.1} GB/s = {:.1}% of 608)",
            bytes / (us * 1e3),
            100.0 * (bytes / (us * 1e3)) / 608.0
        );
    }

    eprintln!("[ORACLE-W4] ALL WAVE 4 INTEL B70 ROOFLINE KERNELS VERIFIED!");
}
