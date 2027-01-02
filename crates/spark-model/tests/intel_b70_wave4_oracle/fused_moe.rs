// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

pub(super) fn run(gpu: &IntelGpuBackend) {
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
}
