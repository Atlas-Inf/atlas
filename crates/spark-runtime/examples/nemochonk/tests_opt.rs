// SPDX-License-Identifier: AGPL-3.0-only
//! Device checks for W4A8 experts, persistent MoE TC, and row-invariant router TC.
use super::tests::{bf, put};
use super::*;

#[test]
#[ignore = "requires idle SM121"]
fn device_router_and_bf16_tc() -> Result<()> {
    let g = backend()?;
    let (n, k) = (512usize, 3072usize);
    let a = bf(
        &g,
        &(0..64 * k)
            .map(|i| ((i * 19 % 127) as f32 - 63.) / 128.)
            .collect::<Vec<_>>(),
    )?;
    let w = bf(
        &g,
        &(0..n * k)
            .map(|i| ((i * 31 % 113) as f32 - 56.) / 128.)
            .collect::<Vec<_>>(),
    )?;
    let ref_f32 = g.alloc(n * 4)?;
    launch(
        &g,
        "gemv",
        "dense_gemv_bf16_fp32out",
        [n as u32 / 4, 1, 1],
        256,
        &[a, w, ref_f32],
        &[n as u32, k as u32],
    )?;
    let mut r0 = vec![0u8; n * 4];
    g.copy_d2h(ref_f32, &mut r0)?;
    let out_f32 = g.alloc(64 * n * 4)?;
    let out_bf = g.alloc(64 * n * 2)?;
    let mut first_row = vec![];
    for m in [1u32, 16, 32, 64] {
        launch(
            &g,
            "nano",
            "nano_router_tc",
            [32, 1, 1],
            256,
            &[a, w, out_f32],
            &[m, n as u32, k as u32],
        )?;
        let mut got = vec![0u8; n * 4];
        g.copy_d2h(out_f32, &mut got)?;
        if first_row.is_empty() {
            for (x, y) in got.chunks_exact(4).zip(r0.chunks_exact(4)) {
                let (a, b) = (
                    f32::from_le_bytes(x.try_into()?),
                    f32::from_le_bytes(y.try_into()?),
                );
                assert!((a - b).abs() < 2e-3, "router {a} vs {b}");
            }
            first_row = got;
        } else {
            assert_eq!(got, first_row, "router not row-invariant at m={m}");
        }
        launch(
            &g,
            "nano",
            "nano_bf16_tc",
            [32, 1, 1],
            256,
            &[a, w, out_bf],
            &[m, n as u32, k as u32],
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_moe_tc() -> Result<()> {
    let g = backend()?;
    let meta = g.alloc(4 * 4096)?;
    for (d, n, k) in [(0u32, 4096usize, 768usize), (1, 768, 4096)] {
        let codes = g.alloc(17 * n * k / 2)?;
        let sf = g.alloc(17 * n * k / 32)?;
        g.memset(codes, 0x92, 17 * n * k / 2)?;
        g.memset(sf, 120, 17 * n * k / 32)?;
        let input = bf(
            &g,
            &(0..640 * k)
                .map(|i| ((i * 13 % 199) as f32 - 99.) / 256.)
                .collect::<Vec<_>>(),
        )?;
        let out_ref = g.alloc(n * 640 * 2)?;
        let out_tc = g.alloc(n * 640 * 2)?;
        for slots in [10u32, 20, 80, 320, 640] {
            let bytes: Vec<_> = (0..slots)
                .flat_map(|i| ((i * 3) % 17).to_le_bytes())
                .collect();
            let ids = put(&g, &bytes)?;
            let len = n * slots as usize * 2;
            launch(
                &g,
                "nano",
                "nano_expert",
                [n as u32 / 8, slots, 1],
                256,
                &[input, codes, sf, ids, out_ref],
                &[d],
            )?;
            launch(
                &g,
                "nano",
                "nano_moe_plan",
                [1, 1, 1],
                512,
                &[ids, meta],
                &[slots],
            )?;
            g.memset(out_tc, 0xff, len)?;
            launch(
                &g,
                "nano",
                "nano_moe_tc",
                [192, 1, 1],
                256,
                &[input, codes, sf, meta, out_tc],
                &[d],
            )?;
            let (mut a, mut b) = (vec![0u8; len], vec![0u8; len]);
            g.copy_d2h(out_ref, &mut a)?;
            g.copy_d2h(out_tc, &mut b)?;
            for (i, (x, y)) in a.chunks_exact(2).zip(b.chunks_exact(2)).enumerate() {
                let (u, v) = (
                    half::bf16::from_le_bytes(x.try_into()?).to_f32(),
                    half::bf16::from_le_bytes(y.try_into()?).to_f32(),
                );
                assert!(
                    (u - v).abs() <= 1e-2 + 1e-2 * u.abs(),
                    "moe_tc d={d} slots={slots} i={i}: {u} vs {v}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_w4a8_and_nvfp4_mxfp8() -> Result<()> {
    let g = backend()?;
    let (m, k) = (130u32, 4096u32);
    let raw_v: Vec<f32> = (0..(m * k) as usize)
        .map(|i| ((i * 23 % 251) as f32 - 125.) / 32.)
        .collect();
    let (x1, x2) = (bf(&g, &raw_v)?, bf(&g, &raw_v)?);
    let sf_len = m.next_multiple_of(128) as usize * (k / 32) as usize;
    let (q1, s1, q2, s2) = (
        g.alloc((m * k) as usize)?,
        g.alloc(sf_len)?,
        g.alloc((m * k) as usize)?,
        g.alloc(sf_len)?,
    );
    g.memset(s1, 0, sf_len)?;
    g.memset(s2, 0, sf_len)?;
    launch(
        &g,
        "nano",
        "nano_relu",
        [m * k / 256, 1, 1],
        256,
        &[x1],
        &[],
    )?;
    launch(
        &g,
        "mxfp8_act_quant",
        "mxfp8_quant_act_bf16",
        [(m * k).div_ceil(2048), 1, 1],
        256,
        &[x1, q1, s1],
        &[m, k, k, k / 32],
    )?;
    launch(
        &g,
        "nano_w4",
        "nano_relu_mxfp8_quant_lt",
        [(m * (k / 8)).div_ceil(256), 1, 1],
        256,
        &[x2, q2, s2],
        &[m, k],
    )?;
    for (p1, p2, len) in [(q1, q2, (m * k) as usize), (s1, s2, sf_len)] {
        let (mut a, mut b) = (vec![0u8; len], vec![0u8; len]);
        g.copy_d2h(p1, &mut a)?;
        g.copy_d2h(p2, &mut b)?;
        assert_eq!(a, b, "fused relu_quant_lt mismatch");
    }
    let (n, kw, mw) = (256u32, 768u32, 16u32);
    // Exact check: all +1 codes, scale 1.0 (0x38), scale2 1/256, act 1.0 -> exact kw/256 = 3.0.
    let (wp0, ws0) = (
        g.alloc((n * kw / 2) as usize)?,
        g.alloc((n * kw / 16) as usize)?,
    );
    g.memset(wp0, 0x22, (n * kw / 2) as usize)?;
    g.memset(ws0, 0x38, (n * kw / 16) as usize)?;
    let (wq, wsf) = (
        g.alloc((n * kw) as usize)?,
        g.alloc((n * kw / 32) as usize)?,
    );
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_nvfp4_to_mxfp8")?)
        .grid([(n * kw / 32).div_ceil(256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(wp0)
        .arg_ptr(ws0)
        .arg_ptr(wq)
        .arg_ptr(wsf)
        .arg_f32(1. / 256.)
        .arg_u32(n)
        .arg_u32(kw)
        .launch(g.default_stream())?;
    let act1 = bf(&g, &vec![1.0f32; (mw * kw) as usize])?;
    let (y1, y2) = (
        g.alloc((mw * n * 2) as usize)?,
        g.alloc((mw * n * 2) as usize)?,
    );
    launch(
        &g,
        "mxfp8_act_quant",
        "mxfp8_quant_act_bf16",
        [(mw * kw).div_ceil(2048), 1, 1],
        256,
        &[act1, q1, s1],
        &[mw, kw, kw, kw / 32],
    )?;
    spark_runtime::cublaslt::fp8_gemm_act_weight_t_mx_pinned(
        q1.0,
        s1.0,
        wq.0,
        wsf.0,
        y2.0,
        [mw, n, kw],
        g.default_stream(),
    )?;
    let mut b0 = vec![0u8; (mw * n * 2) as usize];
    g.copy_d2h(y2, &mut b0)?;
    for p in b0.chunks_exact(2) {
        assert_eq!(
            half::bf16::from_le_bytes(p.try_into()?).to_f32(),
            3.0,
            "exact nv_to_mxfp8"
        );
    }
    let w_bf = bf(
        &g,
        &(0..(n * kw) as usize)
            .map(|i| ((i * 29 % 197) as f32 - 98.) / 128.)
            .collect::<Vec<_>>(),
    )?;
    let (wp, ws) = (
        g.alloc((n * kw / 2) as usize)?,
        g.alloc((n * kw / 16) as usize)?,
    );
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_quant_nvfp4_mse")?)
        .grid([n, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(w_bf)
        .arg_ptr(wp)
        .arg_ptr(ws)
        .arg_f32(1. / 256.)
        .arg_u32(n)
        .arg_u32(kw)
        .launch(g.default_stream())?;
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_nvfp4_to_mxfp8")?)
        .grid([(n * kw / 32).div_ceil(256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(wp)
        .arg_ptr(ws)
        .arg_ptr(wq)
        .arg_ptr(wsf)
        .arg_f32(1. / 256.)
        .arg_u32(n)
        .arg_u32(kw)
        .launch(g.default_stream())?;
    let act = bf(
        &g,
        &(0..(mw * kw) as usize)
            .map(|i| ((i * 17 % 131) as f32 - 65.) / 64.)
            .collect::<Vec<_>>(),
    )?;
    KernelLaunch::new(&g, g.kernel("w4a16_gemv", "w4a16_gemv_tc8")?)
        .grid([n / 16, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(act)
        .arg_ptr(wp)
        .arg_ptr(ws)
        .arg_f32(1. / 256.)
        .arg_ptr(y1)
        .arg_u32(mw)
        .arg_u32(n)
        .arg_u32(kw)
        .launch(g.default_stream())?;
    launch(
        &g,
        "mxfp8_act_quant",
        "mxfp8_quant_act_bf16",
        [(mw * kw).div_ceil(2048), 1, 1],
        256,
        &[act, q1, s1],
        &[mw, kw, kw, kw / 32],
    )?;
    spark_runtime::cublaslt::fp8_gemm_act_weight_t_mx_pinned(
        q1.0,
        s1.0,
        wq.0,
        wsf.0,
        y2.0,
        [mw, n, kw],
        g.default_stream(),
    )?;
    let (mut b1, mut b2) = (
        vec![0u8; (mw * n * 2) as usize],
        vec![0u8; (mw * n * 2) as usize],
    );
    g.copy_d2h(y1, &mut b1)?;
    g.copy_d2h(y2, &mut b2)?;
    let (mut sq_err, mut sq_ref) = (0f64, 0f64);
    for (p, q) in b1.chunks_exact(2).zip(b2.chunks_exact(2)) {
        let (u, v) = (
            half::bf16::from_le_bytes(p.try_into()?).to_f32() as f64,
            half::bf16::from_le_bytes(q.try_into()?).to_f32() as f64,
        );
        sq_err += (u - v) * (u - v);
        sq_ref += u * u;
    }
    let rel_rms = (sq_err / sq_ref.max(1e-12)).sqrt();
    assert!(rel_rms < 0.06, "nv_to_mxfp8 rel_rms={rel_rms}");
    let em = 13u32;
    let (w1c, w1s, w2c, w2s) = (
        g.alloc(4096 * 384)?,
        g.alloc(4096 * 24)?,
        g.alloc(768 * 2048)?,
        g.alloc(768 * 128)?,
    );
    g.memset(w1c, 0x22, 4096 * 384)?;
    g.memset(w1s, 121, 4096 * 24)?;
    g.memset(w2c, 0x92, 768 * 2048)?;
    g.memset(w2s, 122, 768 * 128)?;
    let ex = bf(
        &g,
        &(0..(em * 768) as usize)
            .map(|i| ((i * 11 % 101) as f32 - 50.) / 64.)
            .collect::<Vec<_>>(),
    )?;
    let routes = g.alloc((em * 10 * 4) as usize)?;
    g.memset(routes, 0, (em * 10 * 4) as usize)?;
    let tmp = g.alloc(1 << 16)?;
    forward::group(&g, routes, tmp, em, 128)?;
    let (xc, xs) = (g.alloc((em * 768) as usize)?, g.alloc((em * 24) as usize)?);
    launch(
        &g,
        "nano_w4",
        "nano_mxfp8_quant_rowmajor",
        [(em * 96).div_ceil(256), 1, 1],
        256,
        &[ex, xc, xs],
        &[em, 768],
    )?;
    let tiles = (em * 10).div_ceil(64) + 512;
    let (mid_mx, out_w4a8) = (
        g.alloc((em * 10 * 42240) as usize)?,
        g.alloc((em * 10 * 768 * 2) as usize)?,
    );
    launch(
        &g,
        "nano_w4",
        "nano_w4a8_tile",
        [32, tiles, 1],
        256,
        &[xc, xs, w1c, w1s, tmp, mid_mx],
        &[em, 4096, 768, 1],
    )?;
    launch(
        &g,
        "nano_w4",
        "nano_w4a8_down",
        [6, tiles, 1],
        128,
        &[
            mid_mx,
            mid_mx.offset((em * 10 * 4096) as usize),
            w2c,
            w2s,
            tmp,
            out_w4a8,
        ],
        &[768, 4096],
    )?;
    let (mid_ref, out_ref) = (
        g.alloc((em * 10 * 4096 * 2) as usize)?,
        g.alloc((em * 10 * 768 * 2) as usize)?,
    );
    launch(
        &g,
        "nano",
        "nano_expert",
        [512, em * 10, 1],
        256,
        &[ex, w1c, w1s, routes, mid_ref],
        &[0],
    )?;
    launch(
        &g,
        "nano",
        "nano_expert",
        [96, em * 10, 1],
        256,
        &[mid_ref, w2c, w2s, routes, out_ref],
        &[1],
    )?;
    let (mut g1, mut g2) = (
        vec![0u8; (em * 10 * 768 * 2) as usize],
        vec![0u8; (em * 10 * 768 * 2) as usize],
    );
    g.copy_d2h(out_ref, &mut g1)?;
    g.copy_d2h(out_w4a8, &mut g2)?;
    let (mut e2, mut r2) = (0f64, 0f64);
    for (p, q) in g1.chunks_exact(2).zip(g2.chunks_exact(2)) {
        let (u, v) = (
            half::bf16::from_le_bytes(p.try_into()?).to_f32() as f64,
            half::bf16::from_le_bytes(q.try_into()?).to_f32() as f64,
        );
        e2 += (u - v) * (u - v);
        r2 += u * u;
    }
    let w4a8_rms = (e2 / r2.max(1e-12)).sqrt();
    assert!(w4a8_rms < 0.04, "w4a8_tile rel_rms={w4a8_rms}");
    Ok(())
}
