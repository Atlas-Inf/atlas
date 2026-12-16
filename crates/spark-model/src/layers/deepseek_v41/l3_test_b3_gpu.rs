// SPDX-License-Identifier: AGPL-3.0-only

//! Self-contained GB10 GPU parity & microbench tests for Wave B3 kernels:
//! - `dsv41_fp8_gemv_groups_mx_q` (fused `wo_a` -> MXFP8)
//! - `dsv41_fp8_gemv_bf16_l1` (`HeadPick` unquantized-BF16 × L1 FP8)
//! - `dsv41_moe_down_mx` (`block=192`, `inter_part=576`, `n_kp=9`)
//! - `dsv41_mxg_l3` (2-kp double-buffered prefill on odd `n_kp=9`)
//! - `dsv41_hc_site_sums_warp` + fused MXFP8 `dsv41_hc_site_finish`
//! - `dsv41_markov_round_fp8` + `dsv41_markov_reduce`

use anyhow::Result;
use spark_runtime::gpu::GpuBackend;

use super::*;
use crate::layers::deepseek_v41::hc::HcShape;
use crate::layers::deepseek_v41::test_support::{Rng, backend, le_bytes, upload};
use crate::layers::deepseek_v41::weights::ExpertSlab;

#[test]
#[ignore = "needs GB10 GPU"]
fn wave_b3_groups_q_and_bf16_l1_parity() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = L3Kernels::load(gpu)?;
    let tc_f32 = gpu.kernel("dsv41_tc", "dsv41_fp8_gemv_tc8_f32_staged")?;
    let mut rng = Rng(0xB301_1214);

    // 1. dsv41_fp8_gemv_groups_mx_q vs dsv41_fp8_gemv_groups_mx + act_quant_mx
    let (groups, n_per, k_per) = (2usize, 1024usize, 4096usize);
    let mut w_raw = vec![0u8; groups * n_per * k_per];
    let mut s_raw = vec![0u8; groups * n_per * (k_per / 32)];
    for b in &mut w_raw {
        *b = ((rng.next() % 0x70) as u8) | (((rng.next() & 1) as u8) << 7);
    }
    for s in &mut s_raw {
        *s = (124 + (rng.next() % 5)) as u8;
    }
    let w_d = upload(gpu, &w_raw)?;
    let s_d = upload(gpu, &s_raw)?;
    let w_l1 = alloc_l1_fp8(
        gpu,
        &k,
        Slice {
            data: w_d,
            scales: s_d,
        },
        groups * n_per,
        k_per,
        stream,
    )?;

    let x_u16: Vec<u16> = (0..6 * groups * k_per)
        .map(|_| atlas_core::numeric::f32_to_bf16(((rng.next() % 2001) as f32 - 1000.0) * 0.002))
        .collect();
    let x_d = upload(gpu, &le_bytes(&x_u16, u16::to_le_bytes))?;
    let aq = gpu.alloc(6 * groups * k_per)?;
    let asf = gpu.alloc(6 * groups * k_per / 32)?;
    let out_bf16 = gpu.alloc(6 * groups * n_per * 2)?;
    let ref_q = gpu.alloc(6 * groups * n_per)?;
    let ref_sf = gpu.alloc(6 * groups * n_per / 32)?;
    let got_q = gpu.alloc(6 * groups * n_per)?;
    let got_sf = gpu.alloc(6 * groups * n_per / 32)?;

    for &m in &[1usize, 6] {
        act_quant_mx(gpu, &k, x_d, aq, asf, m, groups * k_per, stream)?;
        fp8_gemv_groups_mx(
            gpu, &k, aq, asf, w_l1, out_bf16, m, groups, n_per, k_per, stream,
        )?;
        act_quant_mx(gpu, &k, out_bf16, ref_q, ref_sf, m, groups * n_per, stream)?;
        fp8_gemv_groups_mx_q(
            gpu, &k, aq, asf, w_l1, got_q, got_sf, m, groups, n_per, k_per, stream,
        )?;
        gpu.synchronize(stream)?;
        let (mut rq, mut gq) = (vec![0u8; m * groups * n_per], vec![0u8; m * groups * n_per]);
        let (mut rs, mut gs) = (
            vec![0u8; m * groups * n_per / 32],
            vec![0u8; m * groups * n_per / 32],
        );
        gpu.copy_d2h(ref_q, &mut rq)?;
        gpu.copy_d2h(got_q, &mut gq)?;
        gpu.copy_d2h(ref_sf, &mut rs)?;
        gpu.copy_d2h(got_sf, &mut gs)?;
        assert_eq!(rs, gs, "groups_mx_q scales mismatch at M={m}");
        assert_eq!(rq, gq, "groups_mx_q codes mismatch at M={m}");
    }
    eprintln!("[Wave B3 groups_mx_q] M=1 & M=6 BIT-EXACT match vs groups_mx + act_quant_mx!");

    // 2. dsv41_fp8_gemv_bf16_l1 vs dsv41_fp8_gemv_tc8_f32_staged (unquantized BF16 x)
    let (n_h, k_h) = (1024usize, 5120usize);
    let mut wh = vec![0u8; n_h * k_h];
    let mut sh = vec![0u8; n_h * (k_h / 32)];
    for b in &mut wh {
        *b = ((rng.next() % 0x68) as u8) | (((rng.next() & 1) as u8) << 7);
    }
    for s in &mut sh {
        *s = (124 + (rng.next() % 5)) as u8;
    }
    let wh_d = upload(gpu, &wh)?;
    let sh_d = upload(gpu, &sh)?;
    let wh_l1 = alloc_l1_fp8(
        gpu,
        &k,
        Slice {
            data: wh_d,
            scales: sh_d,
        },
        n_h,
        k_h,
        stream,
    )?;
    let xh_u16: Vec<u16> = (0..6 * k_h)
        .map(|_| atlas_core::numeric::f32_to_bf16(((rng.next() % 2001) as f32 - 1000.0) * 0.002))
        .collect();
    let xh_d = upload(gpu, &le_bytes(&xh_u16, u16::to_le_bytes))?;
    let y_ref = gpu.alloc(6 * n_h * 4)?;
    let y_l1 = gpu.alloc(6 * n_h * 4)?;
    for &m in &[1usize, 6] {
        KernelLaunch::new(gpu, tc_f32)
            .grid([(n_h / 16) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(xh_d)
            .arg_ptr(wh_d)
            .arg_ptr(sh_d)
            .arg_ptr(y_ref)
            .arg_u32(m as u32)
            .arg_u32(n_h as u32)
            .arg_u32(k_h as u32)
            .arg_u32(n_h as u32)
            .launch(stream)?;
        KernelLaunch::new(gpu, k.fp8_gemv_bf16_l1)
            .grid([(n_h.div_ceil(16)) as u32, 1, 1])
            .block([128, 1, 1])
            .arg_ptr(xh_d)
            .arg_ptr(wh_l1.data)
            .arg_ptr(wh_l1.scales)
            .arg_ptr(y_l1)
            .arg_u32(m as u32)
            .arg_u32(n_h as u32)
            .arg_u32(k_h as u32)
            .arg_u32(n_h as u32)
            .launch(stream)?;
        gpu.synchronize(stream)?;
        let (mut rb, mut lb) = (vec![0u8; m * n_h * 4], vec![0u8; m * n_h * 4]);
        gpu.copy_d2h(y_ref, &mut rb)?;
        gpu.copy_d2h(y_l1, &mut lb)?;
        let mut max_abs = 0.0f32;
        let mut max_ref = 1e-6f32;
        for (rc, lc) in rb.chunks_exact(4).zip(lb.chunks_exact(4)) {
            let rv = f32::from_le_bytes([rc[0], rc[1], rc[2], rc[3]]);
            let lv = f32::from_le_bytes([lc[0], lc[1], lc[2], lc[3]]);
            max_abs = max_abs.max((rv - lv).abs());
            max_ref = max_ref.max(rv.abs());
        }
        let max_rel = max_abs / max_ref;
        eprintln!(
            "[Wave B3 fp8_gemv_bf16_l1 M={m}] max_abs={max_abs:.2e} max_ref={max_ref:.2e} rel={max_rel:.2e}"
        );
        assert!(
            max_rel < 1e-5,
            "fp8_gemv_bf16_l1 rel drift {max_rel} at M={m}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs GB10 GPU"]
fn wave_b3_mxg_l3_and_moe_down_576_parity() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = L3Kernels::load(gpu)?;
    let mxg_orig = gpu.kernel("dsv41_mxg", "dsv41_mxg")?;
    let mut rng = Rng(0xB302_5769);

    // Real DeepSeek-V4.1-Flash-1214 dimensions: inter_part = 576 (n_kp = 9, ODD!)
    let (hidden, inter_part, experts, top_k) = (5120usize, 576usize, 4usize, 2usize);
    let data_b = inter_part * hidden / 2;
    let scales_b = inter_part * hidden / 32;
    let stride = 3 * (data_b + scales_b);
    let mut slab_h = vec![0u8; experts * stride];
    for e in 0..experts {
        for m in 0..3 {
            let d_off = e * stride + m * (data_b + scales_b);
            let s_off = d_off + data_b;
            for b in &mut slab_h[d_off..d_off + data_b] {
                *b = ((rng.next() % 16) as u8) | (((rng.next() % 16) as u8) << 4);
            }
            for s in &mut slab_h[s_off..s_off + scales_b] {
                *s = (125 + (rng.next() % 3)) as u8;
            }
        }
    }
    let slab_rm = upload(gpu, &slab_h)?;
    let slab_l3 = gpu.alloc(experts * stride)?;
    for e in 0..experts {
        let base_rm = slab_rm.offset(e * stride);
        let base_l3 = slab_l3.offset(e * stride);
        for (m, (r, c)) in [
            (inter_part, hidden),
            (inter_part, hidden),
            (hidden, inter_part),
        ]
        .into_iter()
        .enumerate()
        {
            let off = m * (data_b + scales_b);
            tile_fp4(
                gpu,
                &k,
                base_rm.offset(off),
                base_rm.offset(off + data_b),
                base_l3.offset(off),
                base_l3.offset(off + data_b),
                r,
                c,
                stream,
            )?;
        }
    }
    gpu.synchronize(stream)?;

    // 1. Test dsv41_mxg_l3 (2-kp double-buffered, odd n_kp = 9!) BIT-EXACT vs dsv41_mxg
    let rows = 128usize;
    let mut c_in = vec![0u8; rows * hidden];
    let mut s_in = vec![0u8; rows * (hidden / 32)];
    for b in &mut c_in {
        *b = ((rng.next() % 0x60) as u8) | (((rng.next() & 1) as u8) << 7);
    }
    for s in &mut s_in {
        *s = (125 + (rng.next() % 3)) as u8;
    }
    let codes_d = upload(gpu, &c_in)?;
    let sfa_d = upload(gpu, &s_in)?;
    let tiles_d = upload(gpu, &le_bytes(&[0u32, 0, 64, 1, 64, 64], u32::to_le_bytes))?;
    let wts_d = upload(gpu, &le_bytes(&vec![0.5f32; rows], f32::to_le_bytes))?;
    let (ac_rm, as_rm) = (
        gpu.alloc(rows * inter_part)?,
        gpu.alloc(rows * inter_part / 32)?,
    );
    let (ac_l3, as_l3) = (
        gpu.alloc(rows * inter_part)?,
        gpu.alloc(rows * inter_part / 32)?,
    );
    let (o_rm, o_l3) = (gpu.alloc(rows * hidden * 2)?, gpu.alloc(rows * hidden * 2)?);
    let w2_off = (2 * (data_b + scales_b)) as u32;
    for (kern, blk, shm, sl, ac, as_, op) in [
        (mxg_orig, 128u32, 49_664u32, slab_rm, ac_rm, as_rm, o_rm),
        (k.mxg_l3, 256u32, MXG_L3_SHARED, slab_l3, ac_l3, as_l3, o_l3),
    ] {
        KernelLaunch::new(gpu, kern)
            .grid([(inter_part / 64) as u32, 2, 1])
            .block([blk, 1, 1])
            .shared_mem(shm)
            .arg_ptr(codes_d)
            .arg_ptr(sfa_d)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(sl)
            .arg_ptr(tiles_d)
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
            .arg_ptr(wts_d)
            .arg_f32(10.0)
            .arg_u32(inter_part as u32)
            .launch(stream)?;
        KernelLaunch::new(gpu, kern)
            .grid([(hidden / 128) as u32, 2, 1])
            .block([blk, 1, 1])
            .shared_mem(shm)
            .arg_ptr(ac)
            .arg_ptr(as_)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(sl)
            .arg_ptr(tiles_d)
            .arg_ptr(op)
            .arg_ptr(op)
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
            .arg_u32(hidden as u32)
            .launch(stream)?;
    }
    gpu.synchronize(stream)?;
    let (mut ob_rm, mut ob_l3) = (vec![0u8; rows * hidden * 2], vec![0u8; rows * hidden * 2]);
    gpu.copy_d2h(o_rm, &mut ob_rm)?;
    gpu.copy_d2h(o_l3, &mut ob_l3)?;
    assert_eq!(
        ob_rm, ob_l3,
        "dsv41_mxg_l3 inter_part=576 (n_kp=9) must be BIT-EXACT vs dsv41_mxg!"
    );
    eprintln!("[Wave B3 dsv41_mxg_l3 inter_part=576 n_kp=9] BIT-EXACT match vs dsv41_mxg!");

    // 2. Test dsv41_moe_down_mx (block=192, n_kp=9) smoke + non-NaN check via moe_decode_mx
    let sw1 = Slice {
        data: gpu.alloc(inter_part * hidden)?,
        scales: gpu.alloc(inter_part * hidden / 32)?,
    };
    let sw3 = Slice {
        data: gpu.alloc(inter_part * hidden)?,
        scales: gpu.alloc(inter_part * hidden / 32)?,
    };
    let sw2 = Slice {
        data: gpu.alloc(hidden * inter_part)?,
        scales: gpu.alloc(hidden * inter_part / 32)?,
    };
    for sl in [sw1, sw3, sw2] {
        gpu.memset(sl.data, 0x38, inter_part * hidden)?;
        gpu.memset(sl.scales, 127, inter_part * hidden / 32)?;
    }
    let shape = Shape {
        hidden,
        heads: 64,
        q_rank: 1280,
        o_groups: 8,
        o_rank: 1024,
        rope: 64,
        inter: inter_part * PARTS,
        experts,
        top_k,
        route_scale: 1.0,
        swiglu_limit: 10.0,
        norm_eps: 1e-6,
        index_topk: 512,
        index_heads: 32,
        candidate_blocks: 64,
        candidate_block_size: 16,
        image_token_id: 0,
        hc: HcShape {
            hidden,
            copies: 4,
            sinkhorn_iters: 20,
            norm_eps: 1e-6,
            hc_eps: 1e-4,
        },
    };
    let sc = L3Scratch::alloc(gpu, &shape)?;
    gpu.memset(sc.act_q, 0x38, 6 * hidden)?;
    gpu.memset(sc.act_sf, 127, 6 * hidden / 32)?;
    let ch_d = upload(
        gpu,
        &le_bytes(&[0u32, 1, 2, 3, 0, 2, 1, 3, 0, 1, 2, 3], u32::to_le_bytes),
    )?;
    let wt_d = upload(gpu, &le_bytes(&[0.5f32; 12], f32::to_le_bytes))?;
    let out_d = gpu.alloc(6 * hidden * 4)?;
    let slab_raw = ExpertSlab {
        base: slab_l3,
        data: data_b,
        scales: scales_b,
        l3: true,
        scale_code: DevicePtr::NULL,
        code_mat_stride: 0,
    };
    let (sc_ptr, sc_mat_stride) = build_scale_code(gpu, &k, &slab_raw, experts, stream)?;
    gpu.synchronize(stream)?;
    let slab_sc = ExpertSlab {
        scale_code: sc_ptr,
        code_mat_stride: sc_mat_stride,
        ..slab_raw
    };
    let out_sc = gpu.alloc(6 * hidden * 4)?;
    for &m in &[1usize, 6] {
        moe_decode_mx(
            gpu,
            &k,
            &sc,
            &slab_raw,
            [sw1, sw3, sw2],
            ch_d,
            wt_d,
            out_d,
            m,
            &shape,
            true,
            stream,
        )?;
        moe_decode_mx(
            gpu,
            &k,
            &sc,
            &slab_sc,
            [sw1, sw3, sw2],
            ch_d,
            wt_d,
            out_sc,
            m,
            &shape,
            true,
            stream,
        )?;
        gpu.synchronize(stream)?;
        let mut out_b = vec![0u8; m * hidden * 4];
        let mut out_sc_b = vec![0u8; m * hidden * 4];
        gpu.copy_d2h(out_d, &mut out_b)?;
        gpu.copy_d2h(out_sc, &mut out_sc_b)?;
        assert_eq!(
            out_b, out_sc_b,
            "1-bit scale_code MoE output must be bit-identical to raw scales at M={m}"
        );
        let mut nz = 0usize;
        for c in out_b.chunks_exact(4) {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            assert!(v.is_finite(), "non-finite MoE down output at M={m}");
            if v.abs() > 1e-6 {
                nz += 1;
            }
        }
        assert!(
            nz > m * hidden / 2,
            "MoE down output unexpectedly zero at M={m}"
        );
    }
    gpu.free(out_sc)?;
    gpu.free(sc_ptr)?;
    eprintln!(
        "[Wave B3 dsv41_moe_down_mx inter_part=576 n_kp=9] M=1 & M=6 verified finite, non-zero & bit-exact scale_code parity!"
    );
    Ok(())
}
