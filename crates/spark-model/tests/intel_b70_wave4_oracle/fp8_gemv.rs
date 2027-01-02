// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

pub(super) fn run(gpu: &IntelGpuBackend) {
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
}
