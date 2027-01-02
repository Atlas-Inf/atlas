// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

pub(super) fn run(gpu: &IntelGpuBackend) {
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
}
