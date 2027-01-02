// SPDX-License-Identifier: AGPL-3.0-only

//! Wave 3 Intel Arc Pro B70 SYCL kernel parity + roofline + USM-host PLE gate.

#![cfg(feature = "intel")]

use std::ffi::c_void;
use std::time::Instant;

use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::intel_backend::IntelGpuBackend;
use spark_storage::expert_arena::ExpertArena;

fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    let r = ((b >> 16) & 1).wrapping_add(0x7FFF);
    (b.wrapping_add(r) >> 16) as u16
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
    eprintln!("  [ORACLE-W3] {tag:36} max_abs={mx:.3e} cos={cos:.8}");
    assert!(
        mx <= tol && cos >= min_cos,
        "{tag} FAILED: max_abs={mx} cos={cos}"
    );
}
fn launch(gpu: &IntelGpuBackend, k: KernelHandle, grid: [u32; 3], params: &mut [*mut c_void]) {
    gpu.launch(k, grid, [1, 1, 1], 0, 0, params).unwrap();
}

#[test]
fn intel_b70_wave3_gemv_gdn_attn_ple_arena_oracle() {
    let gpu = IntelGpuBackend::new().expect("Intel Arc Pro B70 backend");

    // ── 1. Zero-copy USM Host ExpertArena (validates real NgramRowCache / PLE on B70!) ──
    {
        let arena = ExpertArena::new(1, 16, 4096).expect("USM host ExpertArena on B70");
        let hptr = arena.slot_host_ptr(0, 0).unwrap() as u64;
        let dptr = arena.slot_dev_va(0, 0).unwrap();
        assert_eq!(hptr, dptr, "USM host VA must equal GPU VA on B70");
        // Write FP8 bytes from CPU into USM host slot, gather with GPU batched_embed_fp8_const!
        let slot_slice = unsafe { std::slice::from_raw_parts_mut(hptr as *mut u8, 4096) };
        for i in 0..256 {
            slot_slice[i] = 0x38;
        } // FP8 E4M3 1.0
        let ids: Vec<u32> = vec![0];
        let d_ids = upload(&gpu, &ids);
        let d_out = gpu.alloc(128 * 2).unwrap();
        let ke = gpu
            .kernel("embed_from_argmax", "batched_embed_fp8_const")
            .unwrap();
        let (mut p0, mut p1, mut p2, mut p3, mut p4) =
            (d_ids, DevicePtr(dptr), 0.5f32, d_out, 128u32);
        launch(
            &gpu,
            ke,
            [1, 1, 1],
            &mut [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        check(
            "USM-host PLE ExpertArena GPU read",
            &read_bf16(&gpu, d_out, 128),
            &vec![0.5f32; 128],
            1e-6,
            1.0 - 1e-7,
        );
    }

    // ── 2. Roofline BF16 GEMV parity + live B70 GB/s (Qwen4 QKVZ 8192x2048 & LM_HEAD 248320x2048!) ──
    {
        let (n, k) = (8192u32, 2048u32);
        let a_f = det(10, k as usize, 0.3);
        let b_f = det(11, (n * k) as usize, 0.2);
        let (a_q, b_q) = (qbf16(&a_f), qbf16(&b_f));
        let da = upload(&gpu, &to_bf16(&a_f));
        let db = upload(&gpu, &to_bf16(&b_f));
        let dc = gpu.alloc((n * 2) as usize).unwrap();
        let kg = gpu.kernel("gemv", "dense_gemv_bf16").unwrap();
        let (mut p0, mut p1, mut p2, mut p3, mut p4) = (da, db, dc, n, k);
        launch(
            &gpu,
            kg,
            [1, 1, 1],
            &mut [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
                &mut p4 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        let mut ref_c = vec![0.0f32; n as usize];
        for r in 0..n as usize {
            let mut acc = 0.0f32;
            for j in 0..k as usize {
                acc += a_q[j] * b_q[r * k as usize + j];
            }
            ref_c[r] = acc;
        }
        check(
            "dense_gemv_bf16 (8192x2048)",
            &read_bf16(&gpu, dc, n as usize),
            &ref_c,
            0.05,
            0.99999,
        );

        let t0 = Instant::now();
        for _ in 0..60 {
            launch(
                &gpu,
                kg,
                [1, 1, 1],
                &mut [
                    &mut p0 as *mut _ as *mut c_void,
                    &mut p1 as *mut _ as *mut c_void,
                    &mut p2 as *mut _ as *mut c_void,
                    &mut p3 as *mut _ as *mut c_void,
                    &mut p4 as *mut _ as *mut c_void,
                ],
            );
        }
        gpu.synchronize(0).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 60.0;
        let gb_s = ((n as f64) * (k as f64) * 2.0) / (us * 1e3);
        eprintln!(
            "  [BENCH-W3] BF16 GEMV 8192x2048:     {us:.1} us ({gb_s:.1} GB/s = {:.1}% of 608)",
            100.0 * gb_s / 608.0
        );

        // LM_HEAD BF16 (248320 x 2048 = 1.017 GB!)
        let ln = 248320u32;
        let d_lm = gpu.alloc((ln as usize) * (k as usize) * 2).unwrap();
        let d_out = gpu.alloc((ln as usize) * 2).unwrap();
        let (mut l0, mut l1, mut l2, mut l3, mut l4) = (da, d_lm, d_out, ln, k);
        // warmup
        launch(
            &gpu,
            kg,
            [1, 1, 1],
            &mut [
                &mut l0 as *mut _ as *mut c_void,
                &mut l1 as *mut _ as *mut c_void,
                &mut l2 as *mut _ as *mut c_void,
                &mut l3 as *mut _ as *mut c_void,
                &mut l4 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        let t1 = Instant::now();
        for _ in 0..10 {
            launch(
                &gpu,
                kg,
                [1, 1, 1],
                &mut [
                    &mut l0 as *mut _ as *mut c_void,
                    &mut l1 as *mut _ as *mut c_void,
                    &mut l2 as *mut _ as *mut c_void,
                    &mut l3 as *mut _ as *mut c_void,
                    &mut l4 as *mut _ as *mut c_void,
                ],
            );
        }
        gpu.synchronize(0).unwrap();
        let us_lm = t1.elapsed().as_secs_f64() * 1e6 / 10.0;
        let gbs_lm = ((ln as f64) * (k as f64) * 2.0) / (us_lm * 1e3);
        eprintln!(
            "  [BENCH-W3] BF16 LM_HEAD 248320x2048: {us_lm:.1} us ({gbs_lm:.1} GB/s = {:.1}% of 608)",
            100.0 * gbs_lm / 608.0
        );
        gpu.free(d_lm).unwrap();
        gpu.free(d_out).unwrap();
    }

    // ── 3. GDN Prefill (T=16, 16K/32V d=128) vs FP32 reference ──
    {
        let (bs, seq, nkh, nvh, kd, vd) = (1u32, 16u32, 16u32, 32u32, 128u32, 128u32);
        let qks = nkh * kd;
        let vs = nvh * vd;
        let mut h_ref = det(21, (nvh * kd * vd) as usize, 0.04);
        let q_f = det(22, (seq * qks) as usize, 0.2);
        let k_f = det(23, (seq * qks) as usize, 0.2);
        let v_f = det(24, (seq * vs) as usize, 0.2);
        let (qq, kq, vq) = (qbf16(&q_f), qbf16(&k_f), qbf16(&v_f));
        let g_f: Vec<f32> = (0..(seq * nvh))
            .map(|i| 0.8 + 0.001 * (i as f32 % 100.0))
            .collect();
        let b_f: Vec<f32> = (0..(seq * nvh))
            .map(|i| 0.15 + 0.002 * (i as f32 % 100.0))
            .collect();
        let (dh, dq, dk, dv, dg, db) = (
            upload(&gpu, &h_ref),
            upload(&gpu, &to_bf16(&q_f)),
            upload(&gpu, &to_bf16(&k_f)),
            upload(&gpu, &to_bf16(&v_f)),
            upload(&gpu, &g_f),
            upload(&gpu, &b_f),
        );
        let dout = gpu.alloc((seq * vs * 2) as usize).unwrap();
        let kg = gpu
            .kernel("gated_delta_rule", "gated_delta_rule_prefill")
            .unwrap();
        let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5, mut p6) =
            (dh, dq, dk, dv, dg, db, dout);
        let (mut p7, mut p8, mut p9, mut p10, mut p11, mut p12, mut p13, mut p14, mut p15) =
            (bs, seq, nkh, nvh, kd, vd, qks, vs, nvh);
        launch(
            &gpu,
            kg,
            [nvh, 1, 1],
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
                &mut p10 as *mut _ as *mut c_void,
                &mut p11 as *mut _ as *mut c_void,
                &mut p12 as *mut _ as *mut c_void,
                &mut p13 as *mut _ as *mut c_void,
                &mut p14 as *mut _ as *mut c_void,
                &mut p15 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        let mut o_ref = vec![0.0f32; (seq * vs) as usize];
        let vpk = (nvh / nkh) as usize;
        for t in 0..seq as usize {
            for vh in 0..nvh as usize {
                let kh = vh / vpk;
                let g = g_f[t * nvh as usize + vh];
                let b = b_f[t * nvh as usize + vh];
                for j in 0..vd as usize {
                    let mut pred = 0.0f32;
                    for i in 0..kd as usize {
                        let idx = (vh * kd as usize + i) * vd as usize + j;
                        h_ref[idx] *= g;
                        pred += h_ref[idx] * kq[t * qks as usize + kh * kd as usize + i];
                    }
                    let delta = b * (vq[t * vs as usize + vh * vd as usize + j] - pred);
                    let mut o = 0.0f32;
                    for i in 0..kd as usize {
                        let idx = (vh * kd as usize + i) * vd as usize + j;
                        h_ref[idx] += kq[t * qks as usize + kh * kd as usize + i] * delta;
                        o += h_ref[idx] * qq[t * qks as usize + kh * kd as usize + i];
                    }
                    o_ref[t * vs as usize + vh * vd as usize + j] = o / (kd as f32).sqrt();
                }
            }
        }
        check(
            "GDN prefill T=16 (16K/32V d=128)",
            &read_bf16(&gpu, dout, o_ref.len()),
            &o_ref,
            5e-3,
            0.99999,
        );
    }

    // ── 4. Causal Prefill FlashAttention (T=12, 16Q/2KV, hd=256) ──
    {
        let (seq, nq, nkv, hd) = (12u32, 16u32, 2u32, 256u32);
        let q_f = det(31, (seq * nq * hd) as usize, 0.3);
        let k_f = det(32, (seq * nkv * hd) as usize, 0.3);
        let v_f = det(33, (seq * nkv * hd) as usize, 0.3);
        let (qq, kq, vq) = (qbf16(&q_f), qbf16(&k_f), qbf16(&v_f));
        let (dq, dk, dv) = (
            upload(&gpu, &to_bf16(&q_f)),
            upload(&gpu, &to_bf16(&k_f)),
            upload(&gpu, &to_bf16(&v_f)),
        );
        let dout = gpu.alloc((seq * nq * hd * 2) as usize).unwrap();
        let kf = gpu
            .kernel("inferspark_prefill", "inferspark_prefill")
            .unwrap();
        let inv_s = 1.0f32 / (hd as f32).sqrt();
        let (mut p0, mut p1, mut p2, mut p3) = (dq, dk, dv, dout);
        let (mut p4, mut p5, mut p6, mut p7, mut p8, mut p9, mut p10) =
            (seq, nq, nkv, hd, inv_s, 1u32, 0u32);
        launch(
            &gpu,
            kf,
            [nq, 1, 1],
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
                &mut p10 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        let mut o_ref = vec![0.0f32; (seq * nq * hd) as usize];
        let gqa = (nq / nkv) as usize;
        for qp in 0..seq as usize {
            for qh in 0..nq as usize {
                let kvh = qh / gqa;
                let mut scs = vec![0.0f32; qp + 1];
                let mut mx = f32::NEG_INFINITY;
                for kp in 0..=qp {
                    let mut dot = 0.0f32;
                    for d in 0..hd as usize {
                        dot += qq[(qp * nq as usize + qh) * hd as usize + d]
                            * kq[(kp * nkv as usize + kvh) * hd as usize + d];
                    }
                    scs[kp] = dot * inv_s;
                    mx = mx.max(scs[kp]);
                }
                let mut s = 0.0f32;
                for kp in 0..=qp {
                    scs[kp] = (scs[kp] - mx).exp();
                    s += scs[kp];
                }
                for d in 0..hd as usize {
                    let mut acc = 0.0f32;
                    for kp in 0..=qp {
                        acc += (scs[kp] / s) * vq[(kp * nkv as usize + kvh) * hd as usize + d];
                    }
                    o_ref[(qp * nq as usize + qh) * hd as usize + d] = acc;
                }
            }
        }
        check(
            "Prefill FlashAttn (T=12 16Q/2KV)",
            &read_bf16(&gpu, dout, o_ref.len()),
            &o_ref,
            3e-3,
            0.99999,
        );
    }

    eprintln!("[ORACLE-W3] ALL WAVE 3 INTEL B70 KERNELS + USM-HOST PLE VERIFIED!");
}
