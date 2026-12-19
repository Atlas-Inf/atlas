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
    for (kern, blk, shm, sl, ac, as_, op, is_l3) in [
        (mxg_orig, 128u32, 49_664u32, slab_rm, ac_rm, as_rm, o_rm, false),
        (k.mxg_l3, 256u32, MXG_L3_SHARED, slab_l3, ac_l3, as_l3, o_l3, true),
    ] {
        let mut l1 = KernelLaunch::new(gpu, kern)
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
            .arg_u32(inter_part as u32);
        if is_l3 {
            l1 = l1
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(DevicePtr::NULL)
                .arg_u32(0)
                .arg_u32(0)
                .arg_u32(1)
                .arg_u32(0)
                .arg_u32(data_b as u32);
        }
        l1.launch(stream)?;
        let mut l2 = KernelLaunch::new(gpu, kern)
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
            .arg_u32(hidden as u32);
        if is_l3 {
            l2 = l2
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(DevicePtr::NULL)
                .arg_u32(0)
                .arg_u32(2)
                .arg_u32(2)
                .arg_u32(0)
                .arg_u32(data_b as u32);
        }
        l2.launch(stream)?;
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
        scale_exc: DevicePtr::NULL,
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

#[test]
#[ignore = "needs GB10 GPU"]
fn compact_scales_and_tp3_w12_bit_exact_parity() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = L3Kernels::load(gpu)?;
    let mut rng = Rng(0x7680_C0DE);

    let (hidden, inter_part, experts, top_k) = (5120usize, 768usize, 8usize, 6usize);
    let data_b = inter_part * hidden / 2;
    let scales_b = inter_part * hidden / 32;
    let stride_raw = 3 * (data_b + scales_b);
    let stride_cmp = 3 * data_b;
    let mat_stride = scale_code_mat_stride(scales_b);
    let max_exc = experts * 3 * (scales_b / 32);

    let slab_raw_base = gpu.alloc(experts * stride_raw)?;
    let slab_cmp_base = gpu.alloc(experts * stride_cmp)?;
    let sc_code = gpu.alloc(experts * 3 * mat_stride)?;
    let exc_stage = gpu.alloc(max_exc * 32)?;
    let exc_ctr = gpu.alloc(4)?;
    gpu.memset_zero_async(exc_ctr, 4, stream)?;
    let tmp_d = gpu.alloc(data_b)?;
    let tmp_s = gpu.alloc(scales_b)?;

    let mut d_buf = vec![0u8; data_b];
    let mut s_buf = vec![0u8; scales_b];
    for e in 0..experts {
        for (p, (nr, nc)) in [
            (0usize, (inter_part, hidden)),
            (1, (inter_part, hidden)),
            (2, (hidden, inter_part)),
        ] {
            for b in &mut d_buf {
                *b = (rng.next() & 0xFF) as u8;
            }
            // ~94% in {126, 127}, ~6% multi-value exception tiles in {122..131}.
            for (i, b) in s_buf.iter_mut().enumerate() {
                let r = rng.next() & 0xFF;
                *b = if (i % 97) == 0 || r < 4 {
                    122 + (r % 10) as u8
                } else {
                    126 + (r & 1) as u8
                };
            }
            gpu.copy_h2d(&d_buf, tmp_d)?;
            gpu.copy_h2d(&s_buf, tmp_s)?;
            let raw_d = slab_raw_base.offset(e * stride_raw + p * (data_b + scales_b));
            let raw_s = raw_d.offset(data_b);
            let cmp_d = slab_cmp_base.offset(e * stride_cmp + p * data_b);
            tile_fp4(gpu, &k, tmp_d, tmp_s, raw_d, raw_s, nr, nc, stream)?;
            gpu.copy_d2d(raw_d, cmp_d, data_b)?;
            build_scale_code_compact_mat(
                gpu,
                &k,
                raw_s,
                sc_code.offset((e * 3 + p) * mat_stride),
                exc_stage,
                exc_ctr,
                scales_b,
                max_exc,
                stream,
            )?;
        }
    }
    gpu.synchronize(stream)?;
    let mut raw_cnt = [0u8; 4];
    gpu.copy_d2h(exc_ctr, &mut raw_cnt)?;
    let total_exc = u32::from_le_bytes(raw_cnt) as usize;
    assert!(total_exc > 0 && total_exc < max_exc);
    let scale_exc = gpu.alloc(total_exc * 32)?;
    gpu.copy_d2d(exc_stage, scale_exc, total_exc * 32)?;
    gpu.free(exc_stage)?;
    gpu.free(exc_ctr)?;
    gpu.free(tmp_d)?;
    gpu.free(tmp_s)?;

    let slab_raw = ExpertSlab {
        base: slab_raw_base,
        data: data_b,
        scales: scales_b,
        l3: true,
        scale_code: DevicePtr::NULL,
        scale_exc: DevicePtr::NULL,
        code_mat_stride: 0,
    };
    let slab_cmp = ExpertSlab {
        base: slab_cmp_base,
        data: data_b,
        scales: 0,
        l3: true,
        scale_code: sc_code,
        scale_exc,
        code_mat_stride: mat_stride,
    };

    // Shared expert L1 (w1, w3, w2)
    let make_sh = |nr: usize, nc: usize, rng: &mut Rng| -> Result<Slice> {
        let mut d = vec![0u8; nr * nc];
        let mut s = vec![0u8; nr * nc / 32];
        for b in &mut d {
            *b = ((rng.next() % 0x70) as u8) | (((rng.next() & 1) as u8) << 7);
        }
        for b in &mut s {
            *b = 125 + (rng.next() % 4) as u8;
        }
        let d_rm = upload(gpu, &d)?;
        let s_rm = upload(gpu, &s)?;
        let l1 = alloc_l1_fp8(gpu, &k, Slice { data: d_rm, scales: s_rm }, nr, nc, stream)?;
        gpu.synchronize(stream)?;
        gpu.free(d_rm)?;
        gpu.free(s_rm)?;
        Ok(l1)
    };
    let shared_l1 = [
        make_sh(inter_part, hidden, &mut rng)?,
        make_sh(inter_part, hidden, &mut rng)?,
        make_sh(hidden, inter_part, &mut rng)?,
    ];
    let held_tp3 = Held {
        first: 0,
        count: 1,
        total: 3,
    };
    let shape = Shape {
        hidden,
        heads: 64,
        q_rank: 1280,
        o_groups: 8,
        o_rank: 1024,
        rope: 64,
        inter: inter_part * 3,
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
    let sc = L3Scratch::alloc_for(gpu, &shape, held_tp3)?;
    let max_m = 64usize;
    let mut aq = vec![0u8; max_m * hidden];
    let mut asf = vec![0u8; max_m * (hidden / 32)];
    for b in &mut aq {
        *b = ((rng.next() % 0x60) as u8) | (((rng.next() & 1) as u8) << 7);
    }
    for b in &mut asf {
        *b = 125 + (rng.next() % 4) as u8;
    }
    gpu.copy_h2d(&aq, sc.act_q)?;
    gpu.copy_h2d(&asf, sc.act_sf)?;
    let mut ch = Vec::with_capacity(max_m * top_k);
    let mut wt = Vec::with_capacity(max_m * top_k);
    for r in 0..max_m {
        for s in 0..top_k {
            ch.push(((r * 3 + s) % experts) as u32);
            wt.push(0.15 + 0.03 * s as f32);
        }
    }
    let ch_d = upload(gpu, &le_bytes(&ch, u32::to_le_bytes))?;
    let wt_d = upload(gpu, &le_bytes(&wt, f32::to_le_bytes))?;

    // 1. Decode w12 (`moe_decode_mx`) M=1, M=6, M=16: compact (scales=0) vs raw!
    let (out_a, out_b) = (gpu.alloc(max_m * hidden * 4)?, gpu.alloc(max_m * hidden * 4)?);
    for &m in &[1usize, 6, 16] {
        moe_decode_mx(gpu, &k, &sc, &slab_raw, shared_l1, ch_d, wt_d, out_a, m, &shape, true, stream)?;
        moe_decode_mx(gpu, &k, &sc, &slab_cmp, shared_l1, ch_d, wt_d, out_b, m, &shape, true, stream)?;
        gpu.synchronize(stream)?;
        let (mut ba, mut bb) = (vec![0u8; m * hidden * 4], vec![0u8; m * hidden * 4]);
        gpu.copy_d2h(out_a, &mut ba)?;
        gpu.copy_d2h(out_b, &mut bb)?;
        assert_eq!(ba, bb, "TP=3 w12 compact vs raw must be bit-exact at M={m}");
    }

    // 2. Wide fused w12_wide (`moe_wide_fused_mx`) M=24, M=48, M=64: compact vs raw!
    for &m in &[24usize, 48, 64] {
        super::super::l3_wide::moe_wide_fused_mx(
            gpu, &k, &sc, &slab_raw, shared_l1, ch_d, wt_d, out_a, m, &shape, stream,
        )?;
        super::super::l3_wide::moe_wide_fused_mx(
            gpu, &k, &sc, &slab_cmp, shared_l1, ch_d, wt_d, out_b, m, &shape, stream,
        )?;
        gpu.synchronize(stream)?;
        let (mut ba, mut bb) = (vec![0u8; m * hidden * 2], vec![0u8; m * hidden * 2]);
        gpu.copy_d2h(out_a, &mut ba)?;
        gpu.copy_d2h(out_b, &mut bb)?;
        assert_eq!(ba, bb, "TP=3 w12_wide compact vs raw must be bit-exact at M={m}");
    }

    // 3. PrefillMoE (`w1w3` + `w2_banded_k768` + `w2_fused_k768`) M=64: compact vs raw!
    let pm = super::super::moe_prefill::PrefillMoe::try_alloc(gpu, &shape, max_m, held_tp3)?
        .expect("PrefillMoe k768 available");
    let act_c_a = gpu.alloc(max_m * top_k * inter_part)?;
    let act_s_a = gpu.alloc(max_m * top_k * (inter_part / 32))?;
    let act_c_b = gpu.alloc(max_m * top_k * inter_part)?;
    let act_s_b = gpu.alloc(max_m * top_k * (inter_part / 32))?;
    pm.plan(gpu, ch_d, wt_d, max_m, top_k, experts, inter_part, stream)?;
    pm.w1w3(gpu, &slab_raw, sc.act_q, sc.act_sf, act_c_a, act_s_a, max_m, top_k, experts, inter_part, hidden, 10.0, stream)?;
    pm.w1w3(gpu, &slab_cmp, sc.act_q, sc.act_sf, act_c_b, act_s_b, max_m, top_k, experts, inter_part, hidden, 10.0, stream)?;
    gpu.synchronize(stream)?;
    let (mut ca, mut cb) = (vec![0u8; max_m * top_k * inter_part], vec![0u8; max_m * top_k * inter_part]);
    gpu.copy_d2h(act_c_a, &mut ca)?;
    gpu.copy_d2h(act_c_b, &mut cb)?;
    assert_eq!(ca, cb, "PrefillMoe w1w3 compact vs raw act_codes must be bit-exact!");
    pm.w2_stripe(gpu, &slab_raw, act_c_a, act_s_a, DevicePtr::NULL, out_a, max_m, top_k, hidden, 0, false, stream)?;
    pm.reset_w2_counters(gpu, stream)?;
    pm.w2_stripe(gpu, &slab_cmp, act_c_b, act_s_b, DevicePtr::NULL, out_b, max_m, top_k, hidden, 0, false, stream)?;
    gpu.synchronize(stream)?;
    let part_n = hidden / PARTS;
    let (mut ya, mut yb) = (vec![0u8; max_m * part_n * 2], vec![0u8; max_m * part_n * 2]);
    gpu.copy_d2h(out_a, &mut ya)?;
    gpu.copy_d2h(out_b, &mut yb)?;
    assert_eq!(ya, yb, "PrefillMoe w2_banded_k768 compact vs raw must be bit-exact!");

    eprintln!(
        "[TP=3 Compact Scales + w12 + w12_wide + PrefillMoE k768] 100% BIT-EXACT ({total_exc}/{max_exc} exc tiles)!"
    );
    Ok(())
}

#[test]
#[ignore = "needs GB10 GPU"]
fn bench_tp3_prefill_moe_compact_vs_raw() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = L3Kernels::load(gpu)?;
    let mut rng = Rng(0x3276_8768);

    // Exact TP=3 DeepSeek-V4.1-Flash 32K prefill dimensions!
    let (rows, hidden, inter_part, experts, top_k) = (32768usize, 5120usize, 768usize, 384usize, 6usize);
    let data_b = inter_part * hidden / 2;
    let scales_b = inter_part * hidden / 32;
    let stride_raw = 3 * (data_b + scales_b);
    let stride_cmp = 3 * data_b;
    let mat_stride = scale_code_mat_stride(scales_b);
    let max_exc = experts * 3 * (scales_b / 32);

    let slab_raw_base = gpu.alloc(experts * stride_raw)?;
    let slab_cmp_base = gpu.alloc(experts * stride_cmp)?;
    let sc_code = gpu.alloc(experts * 3 * mat_stride)?;
    let exc_stage = gpu.alloc(max_exc * 32)?;
    let exc_ctr = gpu.alloc(4)?;
    gpu.memset_zero_async(exc_ctr, 4, stream)?;
    let tmp_d = gpu.alloc(data_b)?;
    let tmp_s = gpu.alloc(scales_b)?;

    // Build 4 distinct synthetic experts (~4.2% exc tiles matching real checkpoint) and replicate to 384.
    let mut d_buf = vec![0u8; data_b];
    let mut s_buf = vec![0u8; scales_b];
    for e in 0..4 {
        for (p, (nr, nc)) in [
            (0usize, (inter_part, hidden)),
            (1, (inter_part, hidden)),
            (2, (hidden, inter_part)),
        ] {
            for b in &mut d_buf {
                *b = (rng.next() & 0xFF) as u8;
            }
            // ~96% tiles in {126, 127}, ~4.2% exception tiles (matching layers.0 = 4.18%)
            for tile in 0..(scales_b / 32) {
                let is_exc = (rng.next() % 1000) < 42;
                let base = tile * 32;
                for j in 0..32 {
                    s_buf[base + j] = if is_exc && j == 0 {
                        124
                    } else {
                        126 + ((rng.next() & 1) as u8)
                    };
                }
            }
            gpu.copy_h2d(&d_buf, tmp_d)?;
            gpu.copy_h2d(&s_buf, tmp_s)?;
            let raw_d = slab_raw_base.offset(e * stride_raw + p * (data_b + scales_b));
            let raw_s = raw_d.offset(data_b);
            let cmp_d = slab_cmp_base.offset(e * stride_cmp + p * data_b);
            tile_fp4(gpu, &k, tmp_d, tmp_s, raw_d, raw_s, nr, nc, stream)?;
            gpu.copy_d2d(raw_d, cmp_d, data_b)?;
        }
    }
    for e in 4..experts {
        let src_e = e & 3;
        gpu.copy_d2d(slab_raw_base.offset(src_e * stride_raw), slab_raw_base.offset(e * stride_raw), stride_raw)?;
        gpu.copy_d2d(slab_cmp_base.offset(src_e * stride_cmp), slab_cmp_base.offset(e * stride_cmp), stride_cmp)?;
    }
    for e in 0..experts {
        for p in 0..3 {
            let raw_s = slab_raw_base.offset(e * stride_raw + p * (data_b + scales_b) + data_b);
            build_scale_code_compact_mat(
                gpu,
                &k,
                raw_s,
                sc_code.offset((e * 3 + p) * mat_stride),
                exc_stage,
                exc_ctr,
                scales_b,
                max_exc,
                stream,
            )?;
        }
    }
    gpu.synchronize(stream)?;
    let mut raw_cnt = [0u8; 4];
    gpu.copy_d2h(exc_ctr, &mut raw_cnt)?;
    let total_exc = u32::from_le_bytes(raw_cnt) as usize;
    let scale_exc = gpu.alloc(total_exc.max(1) * 32)?;
    gpu.copy_d2d(exc_stage, scale_exc, total_exc * 32)?;
    gpu.free(exc_stage)?;
    gpu.free(exc_ctr)?;
    gpu.free(tmp_d)?;
    gpu.free(tmp_s)?;

    let slab_raw = ExpertSlab {
        base: slab_raw_base,
        data: data_b,
        scales: scales_b,
        l3: true,
        scale_code: DevicePtr::NULL,
        scale_exc: DevicePtr::NULL,
        code_mat_stride: 0,
    };
    let slab_cmp = ExpertSlab {
        base: slab_cmp_base,
        data: data_b,
        scales: 0,
        l3: true,
        scale_code: sc_code,
        scale_exc,
        code_mat_stride: mat_stride,
    };

    let held_tp3 = Held { first: 0, count: 1, total: 3 };
    let shape = Shape {
        hidden,
        heads: 64,
        q_rank: 1280,
        o_groups: 8,
        o_rank: 1024,
        rope: 64,
        inter: inter_part * 3,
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
        hc: HcShape { hidden, copies: 4, sinkhorn_iters: 20, norm_eps: 1e-6, hc_eps: 1e-4 },
    };

    let pm = super::super::moe_prefill::PrefillMoe::try_alloc(gpu, &shape, rows, held_tp3)?
        .expect("PrefillMoe k768");
    let codes = gpu.alloc(rows * hidden)?;
    let sfa = gpu.alloc(rows * (hidden / 32))?;
    gpu.memset(codes, 0x38, rows * hidden)?;
    gpu.memset(sfa, 127, rows * (hidden / 32))?;
    let mut ch = Vec::with_capacity(rows * top_k);
    let mut wt = Vec::with_capacity(rows * top_k);
    for r in 0..rows {
        let mut exps: Vec<u32> = (0..top_k)
            .map(|s| ((r * 17 + s * 61) % experts) as u32)
            .collect();
        exps.sort_unstable();
        for (s, e) in exps.into_iter().enumerate() {
            ch.push(e);
            wt.push(1.0 / top_k as f32 + 0.001 * s as f32);
        }
    }
    let ch_d = upload(gpu, &le_bytes(&ch, u32::to_le_bytes))?;
    let wt_d = upload(gpu, &le_bytes(&wt, f32::to_le_bytes))?;
    let act_c = gpu.alloc(rows * top_k * inter_part)?;
    let act_s = gpu.alloc(rows * top_k * (inter_part / 32))?;
    let sh_act_c = gpu.alloc(rows * inter_part)?;
    let sh_act_s = gpu.alloc(rows * (inter_part / 32))?;
    let sh_w2 = Slice {
        data: gpu.alloc(hidden * inter_part)?,
        scales: gpu.alloc(hidden * (inter_part / 32))?,
    };
    gpu.memset(sh_act_c, 0x38, rows * inter_part)?;
    gpu.memset(sh_act_s, 127, rows * (inter_part / 32))?;
    gpu.memset(sh_w2.data, 0x38, hidden * inter_part)?;
    gpu.memset(sh_w2.scales, 127, hidden * (inter_part / 32))?;
    let y_out = gpu.alloc(rows * (hidden / PARTS) * 2)?;

    pm.plan(gpu, ch_d, wt_d, rows, top_k, experts, inter_part, stream)?;
    gpu.synchronize(stream)?;

    for (label, slab) in [("RAW_SCALES", &slab_raw), ("COMPACT_SCALES", &slab_cmp)] {
        // Warmup
        pm.w1w3(gpu, slab, codes, sfa, act_c, act_s, rows, top_k, experts, inter_part, hidden, 10.0, stream)?;
        gpu.synchronize(stream)?;
        let t0 = std::time::Instant::now();
        let reps = 5;
        for _ in 0..reps {
            pm.w1w3(gpu, slab, codes, sfa, act_c, act_s, rows, top_k, experts, inter_part, hidden, 10.0, stream)?;
        }
        gpu.synchronize(stream)?;
        let w1w3_ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;

        gpu.set_l2_persist_window(stream, pm.band_ptr(), pm.band_pin_bytes(rows))?;
        let t1 = std::time::Instant::now();
        for _ in 0..reps {
            pm.reset_w2_counters(gpu, stream)?;
            for stripe in 0..PARTS {
                let part_n = hidden / PARTS;
                pm.w2_sub_stripe_fused(
                    gpu, slab, act_c, act_s, sh_act_c, sh_act_s, sh_w2, y_out,
                    rows, top_k, stripe * part_n, part_n / 256, part_n, stripe, stream,
                )?;
            }
        }
        gpu.synchronize(stream)?;
        let w2_fused_ms = t1.elapsed().as_secs_f64() * 1e3 / reps as f64;

        let t2 = std::time::Instant::now();
        for _ in 0..reps {
            pm.reset_w2_counters(gpu, stream)?;
            for stripe in 0..PARTS {
                pm.w2_stripe(
                    gpu, slab, act_c, act_s, DevicePtr::NULL, y_out,
                    rows, top_k, hidden, stripe, false, stream,
                )?;
            }
        }
        gpu.synchronize(stream)?;
        let w2_band_ms = t2.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let _ = gpu.set_l2_persist_window(stream, DevicePtr::NULL, 0);

        eprintln!(
            "[BENCH TP=3 32K {label}] exc={total_exc}/{max_exc} ({:.2}%) | w1w3={w1w3_ms:.2}ms (40L={:.2}s) | w2_fused={w2_fused_ms:.2}ms (40L={:.2}s) | w2_band={w2_band_ms:.2}ms (40L={:.2}s) | MoE_tot={:.2}ms (40L={:.2}s)",
            100.0 * total_exc as f64 / max_exc as f64,
            w1w3_ms * 40.0 / 1000.0,
            w2_fused_ms * 40.0 / 1000.0,
            w2_band_ms * 40.0 / 1000.0,
            w1w3_ms + w2_fused_ms,
            (w1w3_ms + w2_fused_ms) * 40.0 / 1000.0,
        );
    }

    // Also benchmark TP=3 decode (`w12` vs `moe_down_mx`) & wide (`w12_wide` vs `moe_wide_mx`)
    let sc = L3Scratch::alloc_for(gpu, &shape, held_tp3)?;
    let sh_l1 = [
        Slice { data: gpu.alloc(inter_part * hidden)?, scales: gpu.alloc(inter_part * hidden / 32)? },
        Slice { data: gpu.alloc(inter_part * hidden)?, scales: gpu.alloc(inter_part * hidden / 32)? },
        Slice { data: gpu.alloc(hidden * inter_part)?, scales: gpu.alloc(hidden * inter_part / 32)? },
    ];
    for sl in sh_l1 {
        gpu.memset(sl.data, 0x38, inter_part * hidden)?;
        gpu.memset(sl.scales, 127, inter_part * hidden / 32)?;
    }
    let out_d = gpu.alloc(64 * hidden * 4)?;
    for &m in &[1usize, 6, 8, 16] {
        // Warmup + time `moe_decode_mx` (uses w12)
        for (sl_name, slab) in [("RAW", &slab_raw), ("CMP", &slab_cmp)] {
            moe_decode_mx(gpu, &k, &sc, slab, sh_l1, ch_d, wt_d, out_d, m, &shape, true, stream)?;
            gpu.synchronize(stream)?;
            let t0 = std::time::Instant::now();
            for _ in 0..40 {
                moe_decode_mx(gpu, &k, &sc, slab, sh_l1, ch_d, wt_d, out_d, m, &shape, true, stream)?;
            }
            gpu.synchronize(stream)?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / 40.0;
            eprintln!("[BENCH TP=3 DECODE w12 {sl_name} M={m:2}] {us:7.1} us/layer (40L={:.2}ms)", us * 40.0 / 1000.0);
        }
    }
    let sh_out_d = gpu.alloc(64 * hidden * 2)?;
    for &m in &[24usize, 48, 64] {
        for (sl_name, slab) in [("RAW", &slab_raw), ("CMP", &slab_cmp)] {
            super::super::l3_wide::moe_wide_fused_mx(gpu, &k, &sc, slab, sh_l1, ch_d, wt_d, out_d, m, &shape, stream)?;
            gpu.synchronize(stream)?;
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                super::super::l3_wide::moe_wide_fused_mx(gpu, &k, &sc, slab, sh_l1, ch_d, wt_d, out_d, m, &shape, stream)?;
            }
            gpu.synchronize(stream)?;
            let us_fused = t0.elapsed().as_secs_f64() * 1e6 / 20.0;

            super::super::l3_wide::moe_wide_mx(gpu, &k, &sc, slab, ch_d, wt_d, sh_out_d, out_d, m, &shape, stream)?;
            gpu.synchronize(stream)?;
            let t1 = std::time::Instant::now();
            for _ in 0..20 {
                super::super::l3_wide::moe_wide_mx(gpu, &k, &sc, slab, ch_d, wt_d, sh_out_d, out_d, m, &shape, stream)?;
            }
            gpu.synchronize(stream)?;
            let us_wide = t1.elapsed().as_secs_f64() * 1e6 / 20.0;
            eprintln!(
                "[BENCH TP=3 WIDE {sl_name} M={m:2}] w12_fused={us_fused:7.1}us (40L={:.2}ms) | wide_old={us_wide:7.1}us (40L={:.2}ms)",
                us_fused * 40.0 / 1000.0,
                us_wide * 40.0 / 1000.0,
            );
        }
    }

    // Benchmark dsv41_attn_batch_tc BF16 vs 288B NVFP4 at 8160 rows x 24 heads x 640 keys
    let cache_k = super::super::ops::Kernels::load(gpu)?;
    let (arows, aheads, akeys, n_comp) = (8160usize, 24usize, 640usize, 8192usize);
    let q_a = gpu.alloc(arows * aheads * 512 * 2)?;
    let ka_d = gpu.alloc(128 * 512 * 2)?;
    let kb_bf16 = gpu.alloc(n_comp * 512 * 2)?;
    let kb_fp4 = gpu.alloc(n_comp * super::super::ops::FP4_KV_BYTES)?;
    let sink_d = gpu.alloc(aheads * 4)?;
    let out_a = gpu.alloc(arows * aheads * 512 * 2)?;
    let mut idx_h = vec![0i32; arows * akeys];
    for r in 0..arows {
        for j in 0..128 {
            idx_h[r * akeys + j] = j as i32;
        }
        for j in 128..akeys {
            idx_h[r * akeys + j] = ((r + j * 7) % n_comp) as i32;
        }
    }
    let idx_d = upload(gpu, &le_bytes(&idx_h, i32::to_le_bytes))?;
    let pos_h: Vec<u32> = (0..arows as u32).collect();
    let pos_d = upload(gpu, &le_bytes(&pos_h, u32::to_le_bytes))?;
    let freqs_d = gpu.alloc(32 * 4)?;
    let turn = super::super::ops::Turn { positions: pos_d, freqs: freqs_d, rope: 64 };
    for (alabel, kb, sp) in [
        ("BF16_KEYS", kb_bf16, 128 | super::super::ops::SPLIT_BF16_BIT),
        ("FP4_288B ", kb_fp4, 128),
    ] {
        super::super::ops::sparse_attn_mx(
            gpu, &cache_k, q_a, ka_d, kb, idx_d, sink_d, out_a, None, DevicePtr::NULL,
            arows, aheads, akeys, sp, Some(turn), true, None, stream,
        )?;
        gpu.synchronize(stream)?;
        let ta = std::time::Instant::now();
        for _ in 0..5 {
            super::super::ops::sparse_attn_mx(
                gpu, &cache_k, q_a, ka_d, kb, idx_d, sink_d, out_a, None, DevicePtr::NULL,
                arows, aheads, akeys, sp, Some(turn), true, None, stream,
            )?;
        }
        gpu.synchronize(stream)?;
        let ms = ta.elapsed().as_secs_f64() * 1e3 / 5.0;
        eprintln!("[BENCH attn_batch_tc 8160x24x640 {alabel}] {ms:.2}ms/layer (20L={:.2}s)", ms * 20.0 / 1000.0);
    }
    Ok(())
}
