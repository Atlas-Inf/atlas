// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

pub(super) fn run(gpu: &IntelGpuBackend) {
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
}
