// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

pub(super) fn run(gpu: &IntelGpuBackend) {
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
}
