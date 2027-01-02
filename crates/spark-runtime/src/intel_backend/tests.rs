// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use half::bf16;
use std::time::Instant;

fn as_bytes<T>(s: &[T]) -> &[u8] {
    // SAFETY: POD slice cast for H2D copy.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}
fn as_bytes_mut<T>(s: &mut [T]) -> &mut [u8] {
    // SAFETY: POD slice cast for D2H copy.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

#[test]
fn intel_b70_rms_norm_and_w4a16_gemv_parity() -> Result<()> {
    let gpu = IntelGpuBackend::new()?;
    println!(
        "Atlas IntelGpuBackend initialized: {} ({:.2} GiB, {} CUs)",
        gpu.device_name(),
        gpu.total_memory()? as f64 / (1024.0 * 1024.0 * 1024.0),
        gpu.sm_count()?
    );

    // 1. RMSNorm parity (Qwen4 H=2048, 8 rows)
    let (rows, hidden, eps) = (8usize, 2048usize, 1e-6f32);
    let hx: Vec<bf16> = (0..rows * hidden)
        .map(|i| bf16::from_f32((i as f32 * 0.013).sin() * 1.5))
        .collect();
    let hw: Vec<bf16> = (0..hidden)
        .map(|i| bf16::from_f32((i as f32 * 0.021).cos() * 0.2))
        .collect();
    let mut hout = vec![bf16::ZERO; rows * hidden];

    let dx = gpu.alloc(rows * hidden * 2)?;
    let dw = gpu.alloc(hidden * 2)?;
    let dout = gpu.alloc(rows * hidden * 2)?;
    gpu.copy_h2d(as_bytes(&hx), dx)?;
    gpu.copy_h2d(as_bytes(&hw), dw)?;
    gpu.rms_norm_bf16(dx, dw, dout, rows as u32, hidden as u32, eps)?;
    gpu.synchronize(0)?;
    gpu.copy_d2h(dout, as_bytes_mut(&mut hout))?;

    let mut max_ulp = 0i32;
    for r in 0..rows {
        let ss: f64 = (0..hidden)
            .map(|i| {
                let v = hx[r * hidden + i].to_f32() as f64;
                v * v
            })
            .sum();
        let inv = 1.0f32 / ((ss / hidden as f64) as f32 + eps).sqrt();
        for i in 0..hidden {
            let ref_b = bf16::from_f32(hx[r * hidden + i].to_f32() * inv * (1.0 + hw[i].to_f32()));
            let ulp = (hout[r * hidden + i].to_bits() as i32 - ref_b.to_bits() as i32).abs();
            max_ulp = max_ulp.max(ulp);
        }
    }
    println!("Rust IntelGpuBackend RMSNorm (8x2048): max_bf16_ulp={max_ulp}");
    assert!(max_ulp <= 2, "RMSNorm parity failed: max_ulp={max_ulp}");
    gpu.free(dx)?;
    gpu.free(dw)?;
    gpu.free(dout)?;

    // 2. NVFP4 W4A16 GEMV parity + bandwidth (Qwen4 and Muse decode shapes)
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    for &(label, n, k, iters) in &[
        ("QKVZ 8192x2048", 8192usize, 2048usize, 200usize),
        ("LM_HEAD 248320x2048", 248320usize, 2048usize, 40usize),
        ("MUSE_QG 8192x6656", 8192usize, 6656usize, 100usize),
        ("MUSE_MLP_GU 19968x6656", 19968usize, 6656usize, 60usize),
        ("MUSE_MLP_DOWN 6656x19968", 6656usize, 19968usize, 60usize),
        ("MUSE_LM_HEAD 202048x6656", 202048usize, 6656usize, 20usize),
    ] {
        let ha: Vec<bf16> = (0..k)
            .map(|i| bf16::from_f32((i as f32 * 0.017).sin() * 0.5))
            .collect();
        let hbp: Vec<u8> = (0..n * (k / 2))
            .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) & 0xFF) as u8)
            .collect();
        let hbs = vec![0x38u8; n * (k / 16)]; // FP8 E4M3 1.0
        let scale2 = 0.25f32;

        let da = gpu.alloc(k * 2)?;
        let dbp = gpu.alloc(hbp.len())?;
        let dbs = gpu.alloc(hbs.len())?;
        let do_buf = gpu.alloc(n * 2)?;
        gpu.copy_h2d(as_bytes(&ha), da)?;
        gpu.copy_h2d(&hbp, dbp)?;
        gpu.copy_h2d(&hbs, dbs)?;

        for _ in 0..5 {
            gpu.w4a16_gemv(da, dbp, dbs, do_buf, n as u32, k as u32, scale2)?;
        }
        gpu.synchronize(0)?;
        let t0 = Instant::now();
        for _ in 0..iters {
            gpu.w4a16_gemv(da, dbp, dbs, do_buf, n as u32, k as u32, scale2)?;
        }
        gpu.synchronize(0)?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bytes = (hbp.len() + hbs.len() + k * 2 + n * 2) as f64;
        let gbps = bytes / (us * 1e3);

        let mut gout = vec![bf16::ZERO; 16];
        gpu.copy_d2h(do_buf, as_bytes_mut(&mut gout))?;
        let mut g_ulp = 0i32;
        for r in 0..16 {
            let mut acc = 0.0f64;
            for g in 0..(k / 16) {
                let mut gs = 0.0f64;
                for j in 0..8 {
                    let b = hbp[r * (k / 2) + g * 8 + j];
                    gs += ha[g * 16 + 2 * j].to_f32() as f64 * LUT[(b & 15) as usize] as f64;
                    gs += ha[g * 16 + 2 * j + 1].to_f32() as f64 * LUT[(b >> 4) as usize] as f64;
                }
                acc += gs * scale2 as f64;
            }
            let ref_b = bf16::from_f32(acc as f32);
            g_ulp = g_ulp.max((gout[r].to_bits() as i32 - ref_b.to_bits() as i32).abs());
        }
        println!(
            "Rust IntelGpuBackend W4A16 {label}: {us:.1} us | {gbps:.1} GB/s ({:.0}% of 608) | max_ulp={g_ulp}",
            100.0 * gbps / 608.0
        );
        assert!(g_ulp <= 2, "W4A16 GEMV parity failed: max_ulp={g_ulp}");
        gpu.free(da)?;
        gpu.free(dbp)?;
        gpu.free(dbs)?;
        gpu.free(do_buf)?;
    }
    Ok(())
}
