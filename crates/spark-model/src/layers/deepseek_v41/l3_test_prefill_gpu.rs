// SPDX-License-Identifier: AGPL-3.0-only

//! GB10 GPU parity & bandwidth microbench tests for `dsv41_mxg_l3` prefill.

use anyhow::Result;
use spark_runtime::gpu::GpuBackend;

use super::*;
use crate::layers::deepseek_v41::test_support::backend;

fn f32_to_bf16(v: f32) -> u16 {
    atlas_core::numeric::f32_to_bf16(v)
}

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed
}

#[test]
#[ignore = "needs GB10 GPU"]
fn l3_mxg_prefill_matches_row_major_mxg() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = L3Kernels::load(gpu)?;
    let mxg_orig = gpu.kernel("dsv41_mxg", "dsv41_mxg")?;
    let (rows, inter_part, hidden, experts) = (96usize, 128usize, 256usize, 4usize);
    let data_b = inter_part * hidden / 2;
    let scales_b = inter_part * hidden / 32;
    let stride = 3 * (data_b + scales_b);
    let mut seed = 0xabcd_ef01_2345_6789u64;

    let slab_rm = gpu.alloc(experts * stride)?;
    let slab_l3 = gpu.alloc(experts * stride)?;
    for e in 0..experts {
        for p in 0..3 {
            let (nr, nc) = if p < 2 {
                (inter_part, hidden)
            } else {
                (hidden, inter_part)
            };
            let mut d = vec![0u8; nr * nc / 2];
            for b in &mut d {
                *b = (lcg(&mut seed) >> 56) as u8;
            }
            let mut s = vec![0u8; nr * nc / 32];
            for b in &mut s {
                *b = 124 + ((lcg(&mut seed) >> 60) as u8 % 5);
            }
            let at = e * stride + p * (data_b + scales_b);
            gpu.copy_h2d(&d, slab_rm.offset(at))?;
            gpu.copy_h2d(&s, slab_rm.offset(at + data_b))?;
            tile_fp4(
                gpu,
                &k,
                slab_rm.offset(at),
                slab_rm.offset(at + data_b),
                slab_l3.offset(at),
                slab_l3.offset(at + data_b),
                nr,
                nc,
                stream,
            )?;
        }
    }

    // Synthetic quantized activations [rows, hidden] + scales.
    let mut x_bf16 = vec![0u16; rows * hidden];
    for v in &mut x_bf16 {
        let f = (((lcg(&mut seed) >> 48) as i32 % 120) as f32 - 60.0) * 0.015;
        *v = f32_to_bf16(f);
    }
    let x_b: Vec<u8> = x_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x_dev = gpu.alloc(x_b.len())?;
    let codes = gpu.alloc(rows * hidden)?;
    let sfa = gpu.alloc(rows * (hidden / 32))?;
    gpu.copy_h2d(&x_b, x_dev)?;
    act_quant_mx(gpu, &k, x_dev, codes, sfa, rows, hidden, stream)?;

    // 2 tiles: expert 1 (0..48), expert 3 (48..96).
    let tiles_h: Vec<u32> = vec![1, 0, 48, 3, 48, 48];
    let tiles_b: Vec<u8> = tiles_h.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tiles_dev = gpu.alloc(tiles_b.len())?;
    gpu.copy_h2d(&tiles_b, tiles_dev)?;
    let wts_h = vec![0.5f32; rows];
    let wts_b: Vec<u8> = wts_h.iter().flat_map(|v| v.to_le_bytes()).collect();
    let wts_dev = gpu.alloc(wts_b.len())?;
    gpu.copy_h2d(&wts_b, wts_dev)?;

    // 1. Test fused gate+up -> act_codes + act_sf
    let act_c_rm = gpu.alloc(rows * inter_part)?;
    let act_s_rm = gpu.alloc(rows * (inter_part / 32))?;
    let act_c_l3 = gpu.alloc(rows * inter_part)?;
    let act_s_l3 = gpu.alloc(rows * (inter_part / 32))?;
    for (kern, blk, shm, slab_p, ac, as_, is_l3) in [
        (mxg_orig, 128u32, 49_664u32, slab_rm, act_c_rm, act_s_rm, false),
        (k.mxg_l3, 256u32, MXG_L3_SHARED, slab_l3, act_c_l3, act_s_l3, true),
    ] {
        let mut l = KernelLaunch::new(gpu, kern)
            .grid([(inter_part / 64) as u32, 2, 1])
            .block([blk, 1, 1])
            .shared_mem(shm)
            .arg_ptr(codes)
            .arg_ptr(sfa)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(slab_p)
            .arg_ptr(tiles_dev)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_u64(stride as u64)
            .arg_u32(0)
            .arg_u32((data_b + scales_b) as u32)
            .arg_u32(data_b as u32)
            .arg_u32((data_b + scales_b + data_b) as u32)
            .arg_u32(64)
            .arg_u32(0)
            .arg_u32(hidden as u32)
            .arg_u32(inter_part as u32)
            .arg_u32(0)
            .arg_u64(0)
            .arg_ptr(ac)
            .arg_ptr(as_)
            .arg_ptr(wts_dev)
            .arg_f32(10.0)
            .arg_u32(inter_part as u32);
        if is_l3 {
            l = l
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(DevicePtr::NULL)
                .arg_u32(0)
                .arg_u32(0)
                .arg_u32(1)
                .arg_u32(0)
                .arg_u32(data_b as u32);
        }
        l.launch(stream)?;
    }

    // 2. Test w2 -> coalesced BF16 output
    let out_rm = gpu.alloc(rows * hidden * 2)?;
    let out_l3 = gpu.alloc(rows * hidden * 2)?;
    let w2_off = (2 * (data_b + scales_b)) as u32;
    for (kern, blk, shm, slab_p, ac, as_, out_p, is_l3) in [
        (
            mxg_orig, 128u32, 49_664u32, slab_rm, act_c_rm, act_s_rm, out_rm, false,
        ),
        (
            k.mxg_l3,
            256u32,
            MXG_L3_SHARED,
            slab_l3,
            act_c_l3,
            act_s_l3,
            out_l3,
            true,
        ),
    ] {
        let mut l = KernelLaunch::new(gpu, kern)
            .grid([(hidden / 128) as u32, 2, 1])
            .block([blk, 1, 1])
            .shared_mem(shm)
            .arg_ptr(ac)
            .arg_ptr(as_)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(slab_p)
            .arg_ptr(tiles_dev)
            .arg_ptr(out_p)
            .arg_ptr(out_p)
            .arg_u64(stride as u64)
            .arg_u32(w2_off)
            .arg_u32(w2_off)
            .arg_u32(w2_off + data_b as u32)
            .arg_u32(w2_off + data_b as u32)
            .arg_u32(128)
            .arg_u32(64)
            .arg_u32(inter_part as u32)
            .arg_u32(hidden as u32)
            .arg_u32(0)
            .arg_u64(0)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_f32(0.0)
            .arg_u32(hidden as u32);
        if is_l3 {
            l = l
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(DevicePtr::NULL)
                .arg_u32(0)
                .arg_u32(2)
                .arg_u32(2)
                .arg_u32(0)
                .arg_u32(data_b as u32);
        }
        l.launch(stream)?;
    }
    gpu.synchronize(stream)?;

    let mut c_rm = vec![0u8; rows * inter_part];
    let mut c_l3 = vec![0u8; rows * inter_part];
    let mut s_rm = vec![0u8; rows * (inter_part / 32)];
    let mut s_l3 = vec![0u8; rows * (inter_part / 32)];
    gpu.copy_d2h(act_c_rm, &mut c_rm)?;
    gpu.copy_d2h(act_c_l3, &mut c_l3)?;
    gpu.copy_d2h(act_s_rm, &mut s_rm)?;
    gpu.copy_d2h(act_s_l3, &mut s_l3)?;
    assert_eq!(
        c_rm, c_l3,
        "dsv41_mxg_l3 act_codes must match dsv41_mxg bit-exact!"
    );
    assert_eq!(
        s_rm, s_l3,
        "dsv41_mxg_l3 act_sf must match dsv41_mxg bit-exact!"
    );

    let mut o_rm = vec![0u8; rows * hidden * 2];
    let mut o_l3 = vec![0u8; rows * hidden * 2];
    gpu.copy_d2h(out_rm, &mut o_rm)?;
    gpu.copy_d2h(out_l3, &mut o_l3)?;
    assert_eq!(
        o_rm, o_l3,
        "dsv41_mxg_l3 BF16 w2 output must match dsv41_mxg bit-exact!"
    );
    eprintln!(
        "[L3 dsv41_mxg_l3 prefill] act_codes + act_sf + w2 BF16 BIT-EXACT match vs dsv41_mxg!"
    );
    Ok(())
}

#[test]
#[ignore = "needs GB10 GPU"]
fn wave3_wo_a_grouped_128x128_matches_64x128_bit_exact() -> Result<()> {
    use crate::layers::deepseek_v41::cqsp64::CQ_GROUPS;
    use crate::layers::ops::mx_lt_scale_bytes;
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k64 = gpu.kernel("dsv41_prefill_cqsp64", "dsv41_cqsp64_wo_a_grouped")?;
    let k128 = gpu.kernel("dsv41_prefill_cqsp64", "dsv41_cqsp64_wo_a_grouped_128x128")?;

    let (kept, q_local, q_rows, o_rank, group_in) = (512usize, 128usize, 300usize, 1024usize, 4096usize);
    let code_stride = kept * group_in;
    let sf_stride = mx_lt_scale_bytes(kept, group_in);
    let out_w = CQ_GROUPS * o_rank;
    let out_sf_bytes = mx_lt_scale_bytes(q_rows, out_w);

    let mut seed = 0x1357_9bdf_2468_ace0u64;
    let mut a_q = vec![0u8; CQ_GROUPS * code_stride];
    for b in &mut a_q {
        let v = (lcg(&mut seed) >> 56) as u8;
        *b = (v & 0x80) | ((10 + (v % 4)) << 3) | (v & 7);
    }
    let mut a_sf = vec![0u8; CQ_GROUPS * sf_stride];
    for b in &mut a_sf {
        *b = 125 + ((lcg(&mut seed) >> 60) as u8 % 4);
    }
    let mut w_q = vec![0u8; out_w * group_in];
    for b in &mut w_q {
        let v = (lcg(&mut seed) >> 56) as u8;
        *b = (v & 0x80) | ((11 + (v % 3)) << 3) | (v & 7);
    }
    let mut w_sf = vec![0u8; out_w * (group_in / 32)];
    for b in &mut w_sf {
        *b = 124 + ((lcg(&mut seed) >> 60) as u8 % 5);
    }

    let d_aq = gpu.alloc(a_q.len())?;
    let d_asf = gpu.alloc(a_sf.len())?;
    let d_wq = gpu.alloc(w_q.len())?;
    let d_wsf = gpu.alloc(w_sf.len())?;
    gpu.copy_h2d(&a_q, d_aq)?;
    gpu.copy_h2d(&a_sf, d_asf)?;
    gpu.copy_h2d(&w_q, d_wq)?;
    gpu.copy_h2d(&w_sf, d_wsf)?;

    let out_q64 = gpu.alloc(q_rows * out_w)?;
    let out_sf64 = gpu.alloc(out_sf_bytes)?;
    let out_q128 = gpu.alloc(q_rows * out_w)?;
    let out_sf128 = gpu.alloc(out_sf_bytes)?;
    gpu.memset(out_sf64, 0xAA, out_sf_bytes)?;
    gpu.memset(out_sf128, 0xAA, out_sf_bytes)?;

    KernelLaunch::new(gpu, k64)
        .grid([(o_rank / 128) as u32, div_ceil(q_rows as u32, 128) * 2, CQ_GROUPS as u32])
        .block([256, 1, 1])
        .shared_mem(50_688)
        .arg_ptr(d_aq)
        .arg_ptr(d_asf)
        .arg_ptr(d_wq)
        .arg_ptr(d_wsf)
        .arg_ptr(out_q64)
        .arg_ptr(out_sf64)
        .arg_u32(q_local as u32)
        .arg_u32(q_rows as u32)
        .arg_u64(code_stride as u64)
        .arg_u64(sf_stride as u64)
        .arg_u32(o_rank as u32)
        .launch(stream)?;

    KernelLaunch::new(gpu, k128)
        .grid([(o_rank / 128) as u32, div_ceil(q_rows as u32, 128), CQ_GROUPS as u32])
        .block([512, 1, 1])
        .shared_mem(67_584)
        .arg_ptr(d_aq)
        .arg_ptr(d_asf)
        .arg_ptr(d_wq)
        .arg_ptr(d_wsf)
        .arg_ptr(out_q128)
        .arg_ptr(out_sf128)
        .arg_u32(q_local as u32)
        .arg_u32(q_rows as u32)
        .arg_u64(code_stride as u64)
        .arg_u64(sf_stride as u64)
        .arg_u32(o_rank as u32)
        .launch(stream)?;
    gpu.synchronize(stream)?;

    let (mut hq64, mut hq128) = (vec![0u8; q_rows * out_w], vec![0u8; q_rows * out_w]);
    let (mut hs64, mut hs128) = (vec![0u8; out_sf_bytes], vec![0u8; out_sf_bytes]);
    gpu.copy_d2h(out_q64, &mut hq64)?;
    gpu.copy_d2h(out_q128, &mut hq128)?;
    gpu.copy_d2h(out_sf64, &mut hs64)?;
    gpu.copy_d2h(out_sf128, &mut hs128)?;
    assert_eq!(hq64, hq128, "wo_a_grouped_128x128 out_q must match 64x128 bit-exact!");
    assert_eq!(hs64, hs128, "wo_a_grouped_128x128 out_sf (incl pad zeros) must match 64x128 bit-exact!");
    eprintln!("[Wave 3 wo_a_grouped_128x128] q_rows={q_rows} o_rank={o_rank} BIT-EXACT match!");
    Ok(())
}

#[test]
#[ignore = "needs GB10 GPU"]
fn wave3_shared_w1w3_swiglu_mx_matches_cpu_ref() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let kern = gpu.kernel("dsv41_prefill_moe", "dsv41_mxg_shared_w1w3_swiglu_mx")?;

    // Test TP=4 tail shape (part_rows = 576, non-128-multiple) & non-128-multiple rows = 150!
    let (rows, part_rows, hidden) = (150usize, 576usize, 512usize);
    let sb_k = hidden / 32;
    let mut seed = 0xfeed_face_caf0_babeu64;

    let fp8_e4m3_to_f32 = |b: u8| -> f32 {
        let s = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let e = ((b >> 3) & 0xF) as i32;
        let m = (b & 0x7) as f32;
        let v = if e == 0 {
            (m / 8.0) * 2.0f32.powi(-6)
        } else {
            (1.0 + m / 8.0) * 2.0f32.powi(e - 7)
        };
        s * v
    };
    let e8m0_to_f32 = |b: u8| -> f32 { f32::from_bits((b as u32) << 23) };
    let rand_fp8 = |seed: &mut u64| -> u8 {
        let v = (lcg(seed) >> 56) as u8;
        (v & 0x80) | ((5 + (v % 4)) << 3) | (v & 7)
    };

    let mut a_q = vec![0u8; rows * hidden];
    for b in &mut a_q { *b = rand_fp8(&mut seed); }
    let mut a_sf = vec![0u8; rows * sb_k];
    for b in &mut a_sf { *b = 125 + ((lcg(&mut seed) >> 60) as u8 % 4); }
    let mut w1_q = vec![0u8; part_rows * hidden];
    let mut w3_q = vec![0u8; part_rows * hidden];
    for b in &mut w1_q { *b = rand_fp8(&mut seed); }
    for b in &mut w3_q { *b = rand_fp8(&mut seed); }
    // 32x32 block scales expanded to per-row [part_rows, sb_k] matching fp8_block_scales_to_rows.
    let mut w1_sf = vec![0u8; part_rows * sb_k];
    let mut w3_sf = vec![0u8; part_rows * sb_k];
    for nb in 0..(part_rows / 32) {
        for kb in 0..sb_k {
            let s1 = 125 + ((lcg(&mut seed) >> 60) as u8 % 4);
            let s3 = 125 + ((lcg(&mut seed) >> 60) as u8 % 4);
            for r in 0..32 {
                w1_sf[(nb * 32 + r) * sb_k + kb] = s1;
                w3_sf[(nb * 32 + r) * sb_k + kb] = s3;
            }
        }
    }

    let d_aq = gpu.alloc(a_q.len())?;
    let d_asf = gpu.alloc(a_sf.len())?;
    let d_w1q = gpu.alloc(w1_q.len())?;
    let d_w1sf = gpu.alloc(w1_sf.len())?;
    let d_w3q = gpu.alloc(w3_q.len())?;
    let d_w3sf = gpu.alloc(w3_sf.len())?;
    let d_oc = gpu.alloc(rows * part_rows)?;
    let d_osf = gpu.alloc(rows * (part_rows / 32))?;
    gpu.copy_h2d(&a_q, d_aq)?;
    gpu.copy_h2d(&a_sf, d_asf)?;
    gpu.copy_h2d(&w1_q, d_w1q)?;
    gpu.copy_h2d(&w1_sf, d_w1sf)?;
    gpu.copy_h2d(&w3_q, d_w3q)?;
    gpu.copy_h2d(&w3_sf, d_w3sf)?;

    KernelLaunch::new(gpu, kern)
        .grid([div_ceil(part_rows as u32, 128), div_ceil(rows as u32, 128), 1])
        .block([512, 1, 1])
        .shared_mem(99_392)
        .arg_ptr(d_aq)
        .arg_ptr(d_asf)
        .arg_ptr(d_w1q)
        .arg_ptr(d_w1sf)
        .arg_ptr(d_w3q)
        .arg_ptr(d_w3sf)
        .arg_ptr(d_oc)
        .arg_ptr(d_osf)
        .arg_u32(rows as u32)
        .arg_u32(part_rows as u32)
        .arg_u32(hidden as u32)
        .arg_f32(10.0)
        .launch(stream)?;
    gpu.synchronize(stream)?;

    let mut h_oc = vec![0u8; rows * part_rows];
    let mut h_osf = vec![0u8; rows * (part_rows / 32)];
    gpu.copy_d2h(d_oc, &mut h_oc)?;
    gpu.copy_d2h(d_osf, &mut h_osf)?;

    let bf16 = |x: f32| f32::from_bits((f32_to_bf16(x) as u32) << 16);
    let mut max_rel = 0.0f32;
    let mut max_abs = 0.0f32;
    for r in [0usize, 17, 127, 128, 149] {
        for n in [0usize, 31, 63, 127, 255, 512, 543, 575] {
            let mut g_acc = 0.0f32;
            let mut u_acc = 0.0f32;
            for kb in 0..sb_k {
                let sa = e8m0_to_f32(a_sf[r * sb_k + kb]);
                let s1 = e8m0_to_f32(w1_sf[n * sb_k + kb]);
                let s3 = e8m0_to_f32(w3_sf[n * sb_k + kb]);
                let mut dg = 0.0f32;
                let mut du = 0.0f32;
                for j in 0..32 {
                    let av = fp8_e4m3_to_f32(a_q[r * hidden + kb * 32 + j]);
                    dg += av * fp8_e4m3_to_f32(w1_q[n * hidden + kb * 32 + j]);
                    du += av * fp8_e4m3_to_f32(w3_q[n * hidden + kb * 32 + j]);
                }
                g_acc += dg * sa * s1;
                u_acc += du * sa * s3;
            }
            let gv = bf16(g_acc).min(10.0);
            let uv = bf16(u_acc).clamp(-10.0, 10.0);
            let ref_v = bf16((gv / (1.0 + (-gv).exp())) * uv);
            let got_v = fp8_e4m3_to_f32(h_oc[r * part_rows + n])
                * e8m0_to_f32(h_osf[r * (part_rows / 32) + (n / 32)]);
            let diff = (ref_v - got_v).abs();
            max_abs = max_abs.max(diff);
            max_rel = max_rel.max(diff / ref_v.abs().max(1e-2));
        }
    }
    eprintln!(
        "[Wave 3 shared_w1w3_swiglu_mx] rows={rows} part_rows={part_rows} max_abs={max_abs:.5} max_rel={max_rel:.5}"
    );
    assert!(
        max_rel < 0.08,
        "shared_w1w3_swiglu_mx mismatch: max_rel={max_rel} max_abs={max_abs}"
    );
    Ok(())
}
