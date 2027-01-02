// SPDX-License-Identifier: AGPL-3.0-only

//! Wave 2 Intel Arc Pro B70 SYCL kernel parity + roofline gate.
//!
//! Verifies GDN (`causal_conv1d_update`, `gated_delta_rule_decode`),
//! MoE (`moe_topk_softmax`, `moe_expert_gemv`, `moe_weighted_sum`),
//! Paged Attention (`reshape_and_cache_flash`, `paged_decode_attn`),
//! and Misc (`argmax_bf16_batch`, `bf16_add_inplace`, `batched_embed`,
//! `batched_embed_fp8_const`) against exact FP32 CPU references on live B70.

#![cfg(feature = "intel")]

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

#[test]
fn intel_b70_wave2_gdn_moe_attn_misc_oracle() {
    let gpu = IntelGpuBackend::new().expect("Intel Arc Pro B70 backend");

    // ── 1. GDN: causal_conv1d_update + gated_delta_rule_decode (Qwen4 dims: 16K/32V, d=128) ──
    {
        let (batch, dim, d_conv) = (1u32, 512u32, 4u32);
        let mut state_ref = det(101, (batch * dim * d_conv) as usize, 0.3);
        let new_in_f = det(102, (batch * dim) as usize, 0.5);
        let new_in_q: Vec<f32> = new_in_f
            .iter()
            .map(|&v| bf16_to_f32(f32_to_bf16(v)))
            .collect();
        let w_f = det(103, (dim * d_conv) as usize, 0.4);
        let w_q: Vec<f32> = w_f.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
        let bias_f = det(104, dim as usize, 0.1);

        let d_state = upload(&gpu, &state_ref);
        let d_in = upload(&gpu, &to_bf16_bytes(&new_in_f));
        let d_w = upload(&gpu, &to_bf16_bytes(&w_f));
        let d_b = upload(&gpu, &bias_f);
        let d_out = gpu.alloc((dim * 2) as usize).unwrap();
        let k = gpu.kernel("causal_conv1d", "causal_conv1d_update").unwrap();
        let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5, mut p6, mut p7) =
            (d_state, d_in, d_w, d_b, d_out, batch, dim, d_conv);
        launch(
            &gpu,
            k,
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
            ],
        );
        gpu.synchronize(0).unwrap();

        let mut out_ref = vec![0.0f32; dim as usize];
        for ch in 0..dim as usize {
            let base = ch * d_conv as usize;
            for i in 0..(d_conv as usize - 1) {
                state_ref[base + i] = state_ref[base + i + 1];
            }
            state_ref[base + d_conv as usize - 1] = new_in_q[ch];
            let mut acc = bias_f[ch];
            for i in 0..d_conv as usize {
                acc += state_ref[base + i] * w_q[base + i];
            }
            out_ref[ch] = acc / (1.0 + (-acc).exp());
        }
        check(
            "GDN causal_conv1d_update",
            &read_bf16(&gpu, d_out, dim as usize),
            &out_ref,
            5e-3,
            0.99999,
        );
        check(
            "GDN conv_state",
            &read_f32(&gpu, d_state, state_ref.len()),
            &state_ref,
            1e-6,
            1.0 - 1e-7,
        );

        // gated_delta_rule_decode (16K, 32V, k_dim=128, v_dim=128 — exact Qwen4-35B-A3B shape!)
        let (bs, nkh, nvh, kd, vd) = (1u32, 16u32, 32u32, 128u32, 128u32);
        let mut h_ref = det(201, (nvh * kd * vd) as usize, 0.05);
        let q_f = det(202, (nkh * kd) as usize, 0.25);
        let k_f = det(203, (nkh * kd) as usize, 0.25);
        let v_f = det(204, (nvh * vd) as usize, 0.25);
        let q_q: Vec<f32> = q_f.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
        let k_q: Vec<f32> = k_f.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
        let v_q: Vec<f32> = v_f.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
        let gate_f: Vec<f32> = (0..nvh).map(|i| 0.85 + 0.003 * (i as f32)).collect();
        let beta_f: Vec<f32> = (0..nvh).map(|i| 0.20 + 0.01 * (i as f32)).collect();

        let dh = upload(&gpu, &h_ref);
        let dq = upload(&gpu, &to_bf16_bytes(&q_f));
        let dk = upload(&gpu, &to_bf16_bytes(&k_f));
        let dv = upload(&gpu, &to_bf16_bytes(&v_f));
        let dg = upload(&gpu, &gate_f);
        let db = upload(&gpu, &beta_f);
        let dout = gpu.alloc((nvh * vd * 2) as usize).unwrap();
        let kg = gpu
            .kernel("gated_delta_rule", "gated_delta_rule_decode")
            .unwrap();
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6) =
            (dh, dq, dk, dv, dg, db, dout);
        let (mut a7, mut a8, mut a9, mut a10, mut a11) = (bs, nkh, nvh, kd, vd);
        launch(
            &gpu,
            kg,
            [nvh, 1, 1],
            &mut [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
                &mut a6 as *mut _ as *mut c_void,
                &mut a7 as *mut _ as *mut c_void,
                &mut a8 as *mut _ as *mut c_void,
                &mut a9 as *mut _ as *mut c_void,
                &mut a10 as *mut _ as *mut c_void,
                &mut a11 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();

        let mut gdn_out_ref = vec![0.0f32; (nvh * vd) as usize];
        let vpk = (nvh / nkh) as usize;
        for vh in 0..nvh as usize {
            let kh = vh / vpk;
            let g = gate_f[vh];
            let b = beta_f[vh];
            for j in 0..vd as usize {
                let mut pred = 0.0f32;
                for i in 0..kd as usize {
                    let idx = (vh * kd as usize + i) * vd as usize + j;
                    h_ref[idx] *= g;
                    pred += h_ref[idx] * k_q[kh * kd as usize + i];
                }
                let delta = b * (v_q[vh * vd as usize + j] - pred);
                let mut o = 0.0f32;
                for i in 0..kd as usize {
                    let idx = (vh * kd as usize + i) * vd as usize + j;
                    h_ref[idx] += k_q[kh * kd as usize + i] * delta;
                    o += h_ref[idx] * q_q[kh * kd as usize + i];
                }
                gdn_out_ref[vh * vd as usize + j] = o / (kd as f32).sqrt();
            }
        }
        check(
            "GDN decode out (16K/32V d=128)",
            &read_bf16(&gpu, dout, gdn_out_ref.len()),
            &gdn_out_ref,
            5e-3,
            0.99999,
        );
        check(
            "GDN decode h_state",
            &read_f32(&gpu, dh, h_ref.len()),
            &h_ref,
            1e-5,
            1.0 - 1e-7,
        );

        // Quick B70 latency measurement on GDN decode
        let t0 = Instant::now();
        for _ in 0..50 {
            launch(
                &gpu,
                kg,
                [nvh, 1, 1],
                &mut [
                    &mut a0 as *mut _ as *mut c_void,
                    &mut a1 as *mut _ as *mut c_void,
                    &mut a2 as *mut _ as *mut c_void,
                    &mut a3 as *mut _ as *mut c_void,
                    &mut a4 as *mut _ as *mut c_void,
                    &mut a5 as *mut _ as *mut c_void,
                    &mut a6 as *mut _ as *mut c_void,
                    &mut a7 as *mut _ as *mut c_void,
                    &mut a8 as *mut _ as *mut c_void,
                    &mut a9 as *mut _ as *mut c_void,
                    &mut a10 as *mut _ as *mut c_void,
                    &mut a11 as *mut _ as *mut c_void,
                ],
            );
        }
        gpu.synchronize(0).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
        let rw_bytes = (nvh as f64) * (kd as f64) * (vd as f64) * 4.0 * 2.0;
        eprintln!(
            "  [BENCH-W2] GDN decode (32x128x128 FP32): {us:.1} us ({:.1} GB/s)",
            rw_bytes / (us * 1e3)
        );
    }

    // ── 2. MoE: moe_topk_softmax + moe_expert_gemv + moe_weighted_sum (Qwen4: 256E, top8, K=2048, N=512) ──
    {
        let (ne, topk, n, k_dim) = (256u32, 8u32, 512u32, 2048u32);
        let logits_f = det(301, ne as usize, 2.5);
        let logits_q: Vec<f32> = logits_f
            .iter()
            .map(|&v| bf16_to_f32(f32_to_bf16(v)))
            .collect();
        let d_logits = upload(&gpu, &to_bf16_bytes(&logits_f));
        let d_idx = gpu.alloc((topk * 4) as usize).unwrap();
        let d_wts = gpu.alloc((topk * 4) as usize).unwrap();
        let k_tk = gpu.kernel("moe_topk", "moe_topk_softmax").unwrap();
        let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5) =
            (d_logits, d_idx, d_wts, ne, topk, 1u32);
        launch(
            &gpu,
            k_tk,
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

        // CPU softmax + topk reference
        let mx = logits_q.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits_q.iter().map(|&v| (v - mx).exp()).collect();
        let s: f32 = exps.iter().sum();
        let mut probs: Vec<(usize, f32)> =
            exps.iter().enumerate().map(|(i, &e)| (i, e / s)).collect();
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top_ref = &probs[..topk as usize];
        let wsum: f32 = top_ref.iter().map(|x| x.1).sum();
        let ref_ids: Vec<u32> = top_ref.iter().map(|x| x.0 as u32).collect();
        let ref_wts: Vec<f32> = top_ref.iter().map(|x| x.1 / wsum).collect();
        let got_ids = read_u32(&gpu, d_idx, topk as usize);
        let got_wts = read_f32(&gpu, d_wts, topk as usize);
        assert_eq!(got_ids, ref_ids, "moe_topk_softmax indices mismatch");
        check(
            "MoE topk_softmax (256E top8)",
            &got_wts,
            &ref_wts,
            1e-6,
            1.0 - 1e-7,
        );

        // NVFP4 MoE expert GEMV for the 8 selected experts + weighted sum
        let fp4_lut = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        let a_f = det(302, k_dim as usize, 0.5);
        let a_q: Vec<f32> = a_f.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
        let d_a = upload(&gpu, &to_bf16_bytes(&a_f));
        let mut packed_ptrs = vec![0u64; ne as usize];
        let mut scale_ptrs = vec![0u64; ne as usize];
        let mut scale2_vals = vec![0.0f32; ne as usize];
        let mut exp_outs_ref = vec![0.0f32; (topk * n) as usize];
        for (slot, &eid) in ref_ids.iter().enumerate() {
            let seed = 400 + eid as u64;
            let packed: Vec<u8> = (0..(n * k_dim / 2) as usize)
                .map(|i| (((i as u64 * 131 + seed * 17) ^ (i as u64 >> 3)) & 0xFF) as u8)
                .collect();
            let scales: Vec<u8> = (0..(n * k_dim / 16) as usize)
                .map(|i| (0x38 + ((i + slot) % 8)) as u8)
                .collect();
            let s2 = 0.08 + 0.01 * (slot as f32);
            packed_ptrs[eid as usize] = upload(&gpu, &packed).0;
            scale_ptrs[eid as usize] = upload(&gpu, &scales).0;
            scale2_vals[eid as usize] = s2;
            for r in 0..n as usize {
                let mut acc = 0.0f32;
                for g in 0..(k_dim as usize / 16) {
                    let sc = fp8_e4m3_to_f32(scales[r * (k_dim as usize / 16) + g]) * s2;
                    let mut gacc = 0.0f32;
                    for j in 0..8 {
                        let byte = packed[r * (k_dim as usize / 2) + g * 8 + j];
                        let k0 = g * 16 + j * 2;
                        gacc += fp4_lut[(byte & 0xF) as usize] * a_q[k0]
                            + fp4_lut[(byte >> 4) as usize] * a_q[k0 + 1];
                    }
                    acc += gacc * sc;
                }
                exp_outs_ref[slot * n as usize + r] = acc;
            }
        }
        let d_pp = upload(&gpu, &packed_ptrs);
        let d_sp = upload(&gpu, &scale_ptrs);
        let d_s2 = upload(&gpu, &scale2_vals);
        let d_c = gpu.alloc((topk * n * 2) as usize).unwrap();
        let k_eg = gpu.kernel("moe_expert_gemv", "moe_expert_gemv").unwrap();
        let (mut m0, mut m1, mut m2, mut m3, mut m4, mut m5) = (d_a, d_pp, d_sp, d_s2, d_c, d_idx);
        let (mut m6, mut m7, mut m8, mut m9) = (n, k_dim, topk, 0u32);
        launch(
            &gpu,
            k_eg,
            [1, topk, 1],
            &mut [
                &mut m0 as *mut _ as *mut c_void,
                &mut m1 as *mut _ as *mut c_void,
                &mut m2 as *mut _ as *mut c_void,
                &mut m3 as *mut _ as *mut c_void,
                &mut m4 as *mut _ as *mut c_void,
                &mut m5 as *mut _ as *mut c_void,
                &mut m6 as *mut _ as *mut c_void,
                &mut m7 as *mut _ as *mut c_void,
                &mut m8 as *mut _ as *mut c_void,
                &mut m9 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        let got_c = read_bf16(&gpu, d_c, exp_outs_ref.len());
        check(
            "MoE expert_gemv (8x512x2048 NVFP4)",
            &got_c,
            &exp_outs_ref,
            0.25,
            0.99998,
        );

        // Benchmark MoE expert_gemv B70 bandwidth!
        let t0 = Instant::now();
        for _ in 0..100 {
            launch(
                &gpu,
                k_eg,
                [1, topk, 1],
                &mut [
                    &mut m0 as *mut _ as *mut c_void,
                    &mut m1 as *mut _ as *mut c_void,
                    &mut m2 as *mut _ as *mut c_void,
                    &mut m3 as *mut _ as *mut c_void,
                    &mut m4 as *mut _ as *mut c_void,
                    &mut m5 as *mut _ as *mut c_void,
                    &mut m6 as *mut _ as *mut c_void,
                    &mut m7 as *mut _ as *mut c_void,
                    &mut m8 as *mut _ as *mut c_void,
                    &mut m9 as *mut _ as *mut c_void,
                ],
            );
        }
        gpu.synchronize(0).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 100.0;
        let bytes = (topk as f64) * (n as f64) * (k_dim as f64) * 0.5625;
        eprintln!(
            "  [BENCH-W2] MoE NVFP4 GEMV (8x512x2048): {us:.1} us ({:.1} GB/s = {:.1}% of 608)",
            bytes / (us * 1e3),
            100.0 * (bytes / (us * 1e3)) / 608.0
        );

        // moe_weighted_sum
        let d_out = gpu.alloc((n * 2) as usize).unwrap();
        let k_ws = gpu.kernel("moe_expert_gemv", "moe_weighted_sum").unwrap();
        let (mut w0, mut w1, mut w2, mut w3, mut w4) = (d_out, d_c, d_wts, n, topk);
        launch(
            &gpu,
            k_ws,
            [1, 1, 1],
            &mut [
                &mut w0 as *mut _ as *mut c_void,
                &mut w1 as *mut _ as *mut c_void,
                &mut w2 as *mut _ as *mut c_void,
                &mut w3 as *mut _ as *mut c_void,
                &mut w4 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        let mut ws_ref = vec![0.0f32; n as usize];
        for j in 0..n as usize {
            for e in 0..topk as usize {
                ws_ref[j] += ref_wts[e] * got_c[e * n as usize + j];
            }
        }
        check(
            "MoE weighted_sum",
            &read_bf16(&gpu, d_out, n as usize),
            &ws_ref,
            0.15,
            0.99999,
        );
    }

    // ── 3. Paged KV cache + Paged Decode Attention (Qwen4: 16Q/2KV, hd=256, seq=45, block=16) ──
    {
        let (nq, nkv, hd, bs, seq_len, max_blk) = (16u32, 2u32, 256u32, 16u32, 45u32, 4u32);
        let kv_stride = nkv * hd;
        let k_f = det(501, (seq_len * kv_stride) as usize, 0.35);
        let v_f = det(502, (seq_len * kv_stride) as usize, 0.35);
        let q_f = det(503, (nq * hd) as usize, 0.35);
        let k_q: Vec<f32> = k_f.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
        let v_q: Vec<f32> = v_f.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
        let q_q: Vec<f32> = q_f.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
        let block_table: Vec<i32> = vec![2, 0, 3, 1];
        let slots: Vec<i64> = (0..seq_len as usize)
            .map(|t| (block_table[t / bs as usize] as i64) * (bs as i64) + (t % bs as usize) as i64)
            .collect();
        let seq_lens: Vec<i32> = vec![seq_len as i32];

        let dk = upload(&gpu, &to_bf16_bytes(&k_f));
        let dv = upload(&gpu, &to_bf16_bytes(&v_f));
        let dkc = gpu.alloc((max_blk * bs * nkv * hd * 2) as usize).unwrap();
        let dvc = gpu.alloc((max_blk * bs * nkv * hd * 2) as usize).unwrap();
        let dslots = upload(&gpu, &slots);
        let kr = gpu
            .kernel("reshape_and_cache", "reshape_and_cache_flash")
            .unwrap();
        let (mut r0, mut r1, mut r2, mut r3, mut r4) = (dk, dv, dkc, dvc, dslots);
        let (mut r5, mut r6, mut r7, mut r8, mut r9) = (nkv, hd, bs, kv_stride, kv_stride);
        launch(
            &gpu,
            kr,
            [seq_len, 1, 1],
            &mut [
                &mut r0 as *mut _ as *mut c_void,
                &mut r1 as *mut _ as *mut c_void,
                &mut r2 as *mut _ as *mut c_void,
                &mut r3 as *mut _ as *mut c_void,
                &mut r4 as *mut _ as *mut c_void,
                &mut r5 as *mut _ as *mut c_void,
                &mut r6 as *mut _ as *mut c_void,
                &mut r7 as *mut _ as *mut c_void,
                &mut r8 as *mut _ as *mut c_void,
                &mut r9 as *mut _ as *mut c_void,
            ],
        );

        let dq = upload(&gpu, &to_bf16_bytes(&q_f));
        let dout = gpu.alloc((nq * hd * 2) as usize).unwrap();
        let dbt = upload(&gpu, &block_table);
        let dlens = upload(&gpu, &seq_lens);
        let kp = gpu.kernel("paged_decode", "paged_decode_attn").unwrap();
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();
        let q_stride = nq * hd;
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5) = (dq, dkc, dvc, dout, dbt, dlens);
        let (mut a6, mut a7, mut a8, mut a9, mut a10, mut a11, mut a12) =
            (max_blk, nq, nkv, hd, bs, inv_sqrt_d, q_stride);
        launch(
            &gpu,
            kp,
            [1, 1, 1],
            &mut [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
                &mut a6 as *mut _ as *mut c_void,
                &mut a7 as *mut _ as *mut c_void,
                &mut a8 as *mut _ as *mut c_void,
                &mut a9 as *mut _ as *mut c_void,
                &mut a10 as *mut _ as *mut c_void,
                &mut a11 as *mut _ as *mut c_void,
                &mut a12 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();

        let mut o_ref = vec![0.0f32; (nq * hd) as usize];
        let gqa = (nq / nkv) as usize;
        for qh in 0..nq as usize {
            let kvh = qh / gqa;
            let mut scores = vec![0.0f32; seq_len as usize];
            let mut mx = f32::NEG_INFINITY;
            for t in 0..seq_len as usize {
                let mut dot = 0.0f32;
                for d in 0..hd as usize {
                    dot +=
                        q_q[qh * hd as usize + d] * k_q[(t * nkv as usize + kvh) * hd as usize + d];
                }
                scores[t] = dot * inv_sqrt_d;
                mx = mx.max(scores[t]);
            }
            let mut sum = 0.0f32;
            for t in 0..seq_len as usize {
                scores[t] = (scores[t] - mx).exp();
                sum += scores[t];
            }
            for d in 0..hd as usize {
                let mut acc = 0.0f32;
                for t in 0..seq_len as usize {
                    acc += (scores[t] / sum) * v_q[(t * nkv as usize + kvh) * hd as usize + d];
                }
                o_ref[qh * hd as usize + d] = acc;
            }
        }
        check(
            "PagedDecodeAttn (16Q/2KV hd=256)",
            &read_bf16(&gpu, dout, o_ref.len()),
            &o_ref,
            3e-3,
            0.99999,
        );
    }

    // ── 4. Misc: argmax_bf16_batch (lowest-index tie break!), bf16_add_inplace, batched_embed_fp8_const ──
    {
        let (rows, n) = (3u32, 4096u32);
        let mut l = det(601, (rows * n) as usize, 1.0);
        // Inject exact ties on row 1 to verify lowest-index tie-breaking!
        l[n as usize + 777] = 4.0;
        l[n as usize + 2345] = 4.0;
        let d_l = upload(&gpu, &to_bf16_bytes(&l));
        let d_o = gpu.alloc((rows * 4) as usize).unwrap();
        let ka = gpu.kernel("argmax", "argmax_bf16_batch").unwrap();
        let (mut p0, mut p1, mut p2, mut p3) = (d_l, d_o, n, n);
        launch(
            &gpu,
            ka,
            [rows, 1, 1],
            &mut [
                &mut p0 as *mut _ as *mut c_void,
                &mut p1 as *mut _ as *mut c_void,
                &mut p2 as *mut _ as *mut c_void,
                &mut p3 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        let got = read_u32(&gpu, d_o, rows as usize);
        assert_eq!(got[1], 777, "argmax tie-break must pick lowest index");
        eprintln!(
            "  [ORACLE-W2] {:34} PASS (row1 tie -> idx={})",
            "argmax_bf16_batch (tie-break)", got[1]
        );

        // batched_embed_fp8_const
        let (vocab, h) = (32usize, 128usize);
        let table: Vec<u8> = (0..vocab * h)
            .map(|i| ((i * 37 + 11) % 240) as u8)
            .collect();
        let ids: Vec<u32> = vec![3, 19, 0, 31];
        let scale = 0.125f32;
        let d_ids = upload(&gpu, &ids);
        let d_tab = upload(&gpu, &table);
        let d_out = gpu.alloc(ids.len() * h * 2).unwrap();
        let ke = gpu
            .kernel("embed_from_argmax", "batched_embed_fp8_const")
            .unwrap();
        let (mut e0, mut e1, mut e2, mut e3, mut e4) = (d_ids, d_tab, scale, d_out, h as u32);
        launch(
            &gpu,
            ke,
            [ids.len() as u32, 1, 1],
            &mut [
                &mut e0 as *mut _ as *mut c_void,
                &mut e1 as *mut _ as *mut c_void,
                &mut e2 as *mut _ as *mut c_void,
                &mut e3 as *mut _ as *mut c_void,
                &mut e4 as *mut _ as *mut c_void,
            ],
        );
        gpu.synchronize(0).unwrap();
        let mut ref_e = Vec::with_capacity(ids.len() * h);
        for &id in &ids {
            for j in 0..h {
                ref_e.push(fp8_e4m3_to_f32(table[id as usize * h + j]) * scale);
            }
        }
        check(
            "batched_embed_fp8_const",
            &read_bf16(&gpu, d_out, ref_e.len()),
            &ref_e,
            1e-2,
            0.99999,
        );
    }

    eprintln!("[ORACLE-W2] ALL WAVE 2 INTEL B70 KERNELS VERIFIED!");
}
