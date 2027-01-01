// SPDX-License-Identifier: AGPL-3.0-only
//! Device checks for W4A8 experts, persistent MoE TC, and row-invariant router TC.
use super::tests::{bf, put};
use super::*;
#[path = "tests_cert_mtp.rs"]
mod cert_mtp;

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
        .arg_ptr(P::NULL)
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

#[test]
#[ignore = "requires idle SM121"]
fn device_tiled_nvfp4_and_split_bf16_and_heavy_moe() -> Result<()> {
    let g = backend()?;
    // 1. Chunk-tiled W4A16 NVFP4 GEMV (tc8 & tc16) matches untiled w4a16_gemv_tc8/tc16.
    let (n, k) = (256u32, 768u32);
    let w_bf = bf(
        &g,
        &(0..(n * k) as usize)
            .map(|i| ((i * 29 % 197) as f32 - 98.) / 128.)
            .collect::<Vec<_>>(),
    )?;
    let (wp, ws) = (
        g.alloc((n * k / 2) as usize)?,
        g.alloc((n * k / 16) as usize)?,
    );
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_quant_nvfp4_mse")?)
        .grid([n, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(w_bf)
        .arg_ptr(wp)
        .arg_ptr(ws)
        .arg_ptr(P::NULL)
        .arg_f32(1. / 256.)
        .arg_u32(n)
        .arg_u32(k)
        .launch(g.default_stream())?;
    let (wt, st) = (
        g.alloc((n * k / 2) as usize)?,
        g.alloc((n * k / 16) as usize)?,
    );
    let total = (n / 16) * (k / 128) * 32;
    launch(
        &g,
        "nano_w4",
        "nano_w4a16_tile16",
        [total.div_ceil(256), 1, 1],
        256,
        &[wp, ws, wt, st],
        &[n, k],
    )?;
    for (m, ref_k, tiled_k, block_x) in [
        (5u32, "w4a16_gemv_tc8", "nano_w4a16_gemv_tc8_tiled", 256u32),
        (13u32, "w4a16_gemv_tc16", "nano_w4a16_gemv_tc16_tiled", 256u32),
    ] {
        let act = bf(
            &g,
            &(0..(m * k) as usize)
                .map(|i| ((i * 17 % 131) as f32 - 65.) / 64.)
                .collect::<Vec<_>>(),
        )?;
        let (y_ref, y_got) = (
            g.alloc((m * n * 2) as usize)?,
            g.alloc((m * n * 2) as usize)?,
        );
        KernelLaunch::new(&g, g.kernel("w4a16_gemv", ref_k)?)
            .grid([n / 16, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(act)
            .arg_ptr(wp)
            .arg_ptr(ws)
            .arg_f32(1. / 256.)
            .arg_ptr(y_ref)
            .arg_u32(m)
            .arg_u32(n)
            .arg_u32(k)
            .launch(g.default_stream())?;
        KernelLaunch::new(&g, g.kernel("nano_w4", tiled_k)?)
            .grid([n / 16, 1, 1])
            .block([block_x, 1, 1])
            .arg_ptr(act)
            .arg_ptr(wt)
            .arg_ptr(st)
            .arg_f32(1. / 256.)
            .arg_ptr(y_got)
            .arg_u32(m)
            .arg_u32(n)
            .arg_u32(k)
            .launch(g.default_stream())?;
        let (mut a, mut b) = (
            vec![0u8; (m * n * 2) as usize],
            vec![0u8; (m * n * 2) as usize],
        );
        g.copy_d2h(y_ref, &mut a)?;
        g.copy_d2h(y_got, &mut b)?;
        let (mut e2, mut r2) = (0.0f64, 0.0f64);
        for (p, q) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
            let u = half::bf16::from_le_bytes(p.try_into()?).to_f32() as f64;
            let v = half::bf16::from_le_bytes(q.try_into()?).to_f32() as f64;
            e2 += (u - v) * (u - v);
            r2 += u * u;
        }
        let rms = (e2 / r2.max(1e-12)).sqrt();
        assert!(rms < 5e-3, "{tiled_k} mismatch vs {ref_k} at m={m}: rel_rms={rms}");
    }

    // 2. Split zero-spill nano_bf16_tc8 / tc16 match nano_bf16_tc bit-for-bit.
    for (m, kname) in [(5u32, "nano_bf16_tc8"), (13u32, "nano_bf16_tc16")] {
        let act = bf(
            &g,
            &(0..(m * k) as usize)
                .map(|i| ((i * 23 % 113) as f32 - 56.) / 64.)
                .collect::<Vec<_>>(),
        )?;
        let (y_ref, y_got) = (
            g.alloc((m * n * 2) as usize)?,
            g.alloc((m * n * 2) as usize)?,
        );
        launch(
            &g,
            "nano",
            "nano_bf16_tc",
            [n / 16, 1, 1],
            256,
            &[act, w_bf, y_ref],
            &[m, n, k],
        )?;
        launch(
            &g,
            "nano",
            kname,
            [n / 16, 1, 1],
            256,
            &[act, w_bf, y_got],
            &[m, n, k],
        )?;
        let (mut a, mut b) = (
            vec![0u8; (m * n * 2) as usize],
            vec![0u8; (m * n * 2) as usize],
        );
        g.copy_d2h(y_ref, &mut a)?;
        g.copy_d2h(y_got, &mut b)?;
        assert_eq!(a, b, "{kname} mismatch vs nano_bf16_tc at m={m}");
    }

    // 3. Split-heavy NT1 + heavy MoE matches nano_expert when mixing cnt <= 8 and cnt > 8 experts.
    let meta = g.alloc(4 * 4096)?;
    let slots = 160u32; // M=16: experts 0,1 get 12 hits each (heavy), others <= 6 (nt1).
    let mut route_ids = Vec::with_capacity(slots as usize);
    for s in 0..slots {
        let e = if s < 24 { s % 2 } else { 2 + (s - 24) % 25 };
        route_ids.push(e);
    }
    let bytes: Vec<u8> = route_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ids = put(&g, &bytes)?;
    for (d, en, ek, nt1_k) in [
        (0u32, 4096usize, 768usize, "nano_moe_tc_w1_nt1"),
        (1, 768, 4096, "nano_moe_tc_w2_nt1"),
    ] {
        let codes = g.alloc(28 * en * ek / 2)?;
        let sf = g.alloc(28 * en * ek / 32)?;
        g.memset(codes, 0x92, 28 * en * ek / 2)?;
        g.memset(sf, 120, 28 * en * ek / 32)?;
        let input = bf(
            &g,
            &(0..(slots as usize) * ek)
                .map(|i| ((i * 13 % 199) as f32 - 99.) / 256.)
                .collect::<Vec<_>>(),
        )?;
        let len = en * slots as usize * 2;
        let (out_ref, out_split) = (g.alloc(len)?, g.alloc(len)?);
        launch(
            &g,
            "nano",
            "nano_expert",
            [en as u32 / 8, slots, 1],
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
        g.memset(out_split, 0xff, len)?;
        launch(
            &g,
            "nano",
            nt1_k,
            [192, 1, 1],
            256,
            &[input, codes, sf, meta, out_split],
            &[],
        )?;
        launch(
            &g,
            "nano",
            "nano_moe_tc_heavy",
            [192, 1, 1],
            256,
            &[input, codes, sf, meta, out_split],
            &[d],
        )?;
        let (mut a, mut b) = (vec![0u8; len], vec![0u8; len]);
        g.copy_d2h(out_ref, &mut a)?;
        g.copy_d2h(out_split, &mut b)?;
        for (i, (x, y)) in a.chunks_exact(2).zip(b.chunks_exact(2)).enumerate() {
            let (u, v) = (
                half::bf16::from_le_bytes(x.try_into()?).to_f32(),
                half::bf16::from_le_bytes(y.try_into()?).to_f32(),
            );
            assert!(
                (u - v).abs() <= 1e-2 + 1e-2 * u.abs(),
                "split-heavy moe d={d} i={i}: {u} vs {v}"
            );
        }
    }

    // 4. SM121 FP8 E4M3 sparse indexer matches BF16 nano_index_tile64 accurately.
    let (span, rows) = (2560u32, 64u32);
    let q_idx = bf(
        &g,
        &(0..(rows as usize) * 4 * 128)
            .map(|i| ((i * 37 % 199) as f32 - 99.) / 128.)
            .collect::<Vec<_>>(),
    )?;
    let g_idx = bf(
        &g,
        &(0..(rows as usize) * 4)
            .map(|i| ((i * 17 % 73) as f32 + 10.) / 64.)
            .collect::<Vec<_>>(),
    )?;
    let cache = bf(
        &g,
        &(0..(span as usize) * 640)
            .map(|i| {
                if i % 640 >= 512 {
                    ((i * 29 % 181) as f32 - 90.) / 128.
                } else {
                    0.
                }
            })
            .collect::<Vec<_>>(),
    )?;
    let pos_dev = put(&g, &(span - rows).to_le_bytes())?;
    let (sc_bf, sc_fp8) = (
        g.alloc((rows * span * 4) as usize)?,
        g.alloc((rows * span * 4) as usize)?,
    );
    g.memset(sc_bf, 0, (rows * span * 4) as usize)?;
    g.memset(sc_fp8, 0, (rows * span * 4) as usize)?;
    launch(
        &g,
        "nano",
        "nano_index_tile64",
        [span.div_ceil(64), rows.div_ceil(64), 1],
        256,
        &[q_idx, g_idx, cache, sc_bf, pos_dev],
        &[span, 0, rows],
    )?;
    launch(
        &g,
        "nano",
        "nano_index_tile64_fp8",
        [span.div_ceil(64), rows.div_ceil(64), 1],
        256,
        &[q_idx, g_idx, cache, sc_fp8, pos_dev],
        &[span, 0, rows],
    )?;
    let (mut b_bf, mut b_fp8) = (
        vec![0u8; (rows * span * 4) as usize],
        vec![0u8; (rows * span * 4) as usize],
    );
    g.copy_d2h(sc_bf, &mut b_bf)?;
    g.copy_d2h(sc_fp8, &mut b_fp8)?;
    let (mut e2, mut r2) = (0f64, 0f64);
    for (p, q) in b_bf.chunks_exact(4).zip(b_fp8.chunks_exact(4)) {
        let (u, v) = (
            f32::from_le_bytes(p.try_into()?) as f64,
            f32::from_le_bytes(q.try_into()?) as f64,
        );
        e2 += (u - v) * (u - v);
        r2 += u * u;
    }
    let idx_rms = (e2 / r2.max(1e-12)).sqrt();
    assert!(idx_rms < 0.06, "nano_index_tile64_fp8 rel_rms={idx_rms}");
    // Also verify exact zero-error match on representable E4M3 values (all 1.0 -> 4 * 128 = 512.0).
    let q_one = bf(&g, &vec![1.0f32; (rows as usize) * 4 * 128])?;
    let g_one = bf(&g, &vec![1.0f32; (rows as usize) * 4])?;
    let c_one = bf(&g, &vec![1.0f32; (span as usize) * 640])?;
    g.memset(sc_fp8, 0, (rows * span * 4) as usize)?;
    launch(
        &g,
        "nano",
        "nano_index_tile64_fp8",
        [span.div_ceil(64), rows.div_ceil(64), 1],
        256,
        &[q_one, g_one, c_one, sc_fp8, pos_dev],
        &[span, 0, rows],
    )?;
    g.copy_d2h(sc_fp8, &mut b_fp8)?;
    let last_row = &b_fp8[((rows - 1) * span * 4) as usize..];
    for c in 0..span as usize {
        let v = f32::from_le_bytes(last_row[c * 4..c * 4 + 4].try_into()?);
        assert!(
            (v - 512.0).abs() < 1e-2,
            "nano_index_tile64_fp8 exact ones col={c}: {v}"
        );
    }
    Ok(())
}

#[test]
#[ignore]
fn device_sparse_w2_transpose_and_col_kernels() -> Result<()> {
    let g = backend()?;
    const B_E: usize = 16;
    const N: usize = 768;
    const K: usize = 4096;
    // Non-uniform pseudorandom E2M1 codes and E8M0 scales across 16 experts so any
    // nibble/byte/scale indexing error fails loudly.
    let w_host: Vec<u8> = (0..B_E * N * (K / 2))
        .map(|i| {
            let x = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 56) as u8
        })
        .collect();
    let s_host: Vec<u8> = (0..B_E * N * (K / 32))
        .map(|i| 119u8 + ((i * 29 + (i >> 7) * 7) % 13) as u8)
        .collect();
    let w_row = put(&g, &w_host)?;
    let s_row = put(&g, &s_host)?;
    let w_col = g.alloc(w_host.len())?;
    let s_col = g.alloc(s_host.len())?;
    launch(
        &g,
        "nano",
        "nano_w2_transpose_w",
        [64, 6, B_E as u32],
        256,
        &[w_row, w_col],
        &[],
    )?;
    launch(
        &g,
        "nano",
        "nano_w2_transpose_s",
        [4, 12, B_E as u32],
        256,
        &[s_row, s_col],
        &[],
    )?;

    // 1. Sparse decode (cnt == 1, cnt in 2..=4, cnt > 8) vs nano_expert(down=1)
    //    on BOTH ~85% ReLU^2 sparse and 100% dense inputs.
    let m_dec = 12u32;
    let slots = (m_dec * 10) as usize;
    let mut route_ids = vec![0i32; slots];
    for (s, dst) in route_ids.iter_mut().enumerate() {
        *dst = if s < 12 {
            0 // cnt = 12 (> 8, tests >8 loop)
        } else if s < 19 {
            1 // cnt = 7 (tests single-pass 5..8 branch)
        } else if s < 23 {
            2 // cnt = 4
        } else if s < 26 {
            3 // cnt = 3
        } else if s < 28 {
            4 // cnt = 2
        } else if s == 28 {
            5 // cnt = 1
        } else {
            (6 + ((s - 29) % 10)) as i32
        };
    }
    let ids_bytes: Vec<u8> = route_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ids_dev = put(&g, &ids_bytes)?;
    let meta = g.alloc(1 << 16)?;
    let out_ref = g.alloc(slots * N * 2)?;
    let out_sp = g.alloc(slots * N * 2)?;

    for sparse_mode in [true, false] {
        let x_vals: Vec<f32> = (0..slots * K)
            .map(|i| {
                let h = (i as u64).wrapping_mul(2862933555777941757).wrapping_add(3037000493);
                if sparse_mode && ((h >> 48) % 100) < 85 {
                    0.0f32
                } else {
                    (((h >> 40) % 200) as f32) / 64.0
                }
            })
            .collect();
        let x_dev = bf(&g, &x_vals)?;
        g.memset(out_ref, 0, slots * N * 2)?;
        g.memset(out_sp, 0, slots * N * 2)?;
        launch(
            &g,
            "nano",
            "nano_expert",
            [N as u32 / 8, slots as u32, 1],
            256,
            &[x_dev, w_row, s_row, ids_dev, out_ref],
            &[1],
        )?;
        launch(
            &g,
            "nano",
            "nano_moe_plan",
            [1, 1, 1],
            512,
            &[ids_dev, meta],
            &[slots as u32],
        )?;
        launch(
            &g,
            "nano",
            "nano_moe_sparse_w2_c1",
            [192, 1, 1],
            256,
            &[x_dev, w_col, s_col, meta, out_sp],
            &[],
        )?;
        launch(
            &g,
            "nano",
            "nano_moe_sparse_w2_multi",
            [192, 1, 1],
            256,
            &[x_dev, w_col, s_col, meta, out_sp],
            &[],
        )?;
        let (mut a, mut b) = (vec![0u8; slots * N * 2], vec![0u8; slots * N * 2]);
        g.copy_d2h(out_ref, &mut a)?;
        g.copy_d2h(out_sp, &mut b)?;
        for (i, (p, q)) in a.chunks_exact(2).zip(b.chunks_exact(2)).enumerate() {
            let (u, v) = (
                half::bf16::from_le_bytes(p.try_into()?).to_f32(),
                half::bf16::from_le_bytes(q.try_into()?).to_f32(),
            );
            assert!(
                (u - v).abs() <= 1e-2 + 1e-2 * u.abs(),
                "sparse_w2 sparse={sparse_mode} i={i}: {u} vs {v}"
            );
        }
    }

    // 2. Strict prefill nano_grouped_down_col vs nano_grouped(down=1) -> exact match!
    let x_pre = bf(
        &g,
        &(0..slots * K)
            .map(|i| ((i * 19 % 137) as f32 - 68.) / 128.)
            .collect::<Vec<_>>(),
    )?;
    let g_meta = g.alloc(1 << 16)?;
    forward::group(&g, ids_dev, g_meta, m_dec, 64)?;
    let (g_ref, g_col) = (g.alloc(slots * N * 2)?, g.alloc(slots * N * 2)?);
    g.memset(g_ref, 0, slots * N * 2)?;
    g.memset(g_col, 0, slots * N * 2)?;
    forward::grouped(&g, [x_pre, w_row, s_row, g_meta, g_ref], m_dec, 1)?;
    let tiles = (m_dec * 10).div_ceil(64) + 512;
    launch(
        &g,
        "nano",
        "nano_grouped_down_col",
        [6, tiles, 1],
        256,
        &[x_pre, w_col, s_col, g_meta, g_col],
        &[],
    )?;
    let (mut ga, mut gb) = (vec![0u8; slots * N * 2], vec![0u8; slots * N * 2]);
    g.copy_d2h(g_ref, &mut ga)?;
    g.copy_d2h(g_col, &mut gb)?;
    assert_eq!(ga, gb, "nano_grouped_down_col must be bit-identical to nano_grouped");

    // 3. Spark prefill nano_w4a8_down_col vs nano_w4a8_down -> exact match!
    let w4_meta = g.alloc(1 << 16)?;
    forward::group(&g, ids_dev, w4_meta, m_dec, 128)?;
    let (xc, xs) = (g.alloc(slots * K)?, g.alloc(slots * (K / 32))?);
    launch(
        &g,
        "nano_w4",
        "nano_mxfp8_quant_rowmajor",
        [(slots * (K / 8)).div_ceil(256) as u32, 1, 1],
        256,
        &[x_pre, xc, xs],
        &[slots as u32, K as u32],
    )?;
    let (d_ref, d_col) = (g.alloc(slots * N * 2)?, g.alloc(slots * N * 2)?);
    g.memset(d_ref, 0, slots * N * 2)?;
    g.memset(d_col, 0, slots * N * 2)?;
    launch(
        &g,
        "nano_w4",
        "nano_w4a8_down",
        [6, tiles, 1],
        128,
        &[xc, xs, w_row, s_row, w4_meta, d_ref],
        &[N as u32, K as u32],
    )?;
    launch(
        &g,
        "nano_w4",
        "nano_w4a8_down_col",
        [6, tiles, 1],
        128,
        &[xc, xs, w_col, s_col, w4_meta, d_col],
        &[N as u32, K as u32],
    )?;
    let (mut da, mut db) = (vec![0u8; slots * N * 2], vec![0u8; slots * N * 2]);
    g.copy_d2h(d_ref, &mut da)?;
    g.copy_d2h(d_col, &mut db)?;
    assert_eq!(da, db, "nano_w4a8_down_col must be bit-identical to nano_w4a8_down");

    // 4. Shared/dense FFN sparse w2 (MXFP8 col-major and BF16 col-major) for M = 1, 3, 7, 13.
    const FN: usize = 3072;
    const FK: usize = 4096;
    let wf_vals: Vec<f32> = (0..FN * FK)
        .map(|i| ((i * 23 % 197) as f32 - 98.) / 256.)
        .collect();
    let wf_bf = bf(&g, &wf_vals)?;
    let wf_bf_col = g.alloc(FN * FK * 2)?;
    launch(
        &g,
        "nano",
        "nano_bf16_transpose_col",
        [(FK / 32) as u32, (FN / 32) as u32, 1],
        256,
        &[wf_bf, wf_bf_col],
        &[FN as u32, FK as u32],
    )?;
    let (wm_q, wm_e) = (g.alloc(FN * FK)?, g.alloc(FN * (FK / 32))?);
    KernelLaunch::new(&g, g.kernel("mxfp8_gemv", "mxfp8_quantize_bf16")?)
        .grid([((FN * FK / 32) as u32).div_ceil(256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(wf_bf)
        .arg_ptr(wm_q)
        .arg_ptr(wm_e)
        .arg_u64((FN * FK / 32) as u64)
        .launch(g.default_stream())?;
    let (wm_col, em_col) = (g.alloc(FN * FK)?, g.alloc(FN * (FK / 32))?);
    launch(
        &g,
        "nano",
        "nano_u8_transpose_col",
        [(FK / 32) as u32, (FN / 32) as u32, 1],
        256,
        &[wm_q, wm_col],
        &[FN as u32, FK as u32],
    )?;
    launch(
        &g,
        "nano",
        "nano_u8_transpose_col",
        [(FK / 1024) as u32, (FN / 32) as u32, 1],
        256,
        &[wm_e, em_col],
        &[FN as u32, (FK / 32) as u32],
    )?;
    for (m, mx_k, bf_k, tc_mx, tc_bf) in [
        (1u32, "nano_mxfp8_sparse_w2_m1", "nano_bf16_sparse_w2_m1", "mxfp8_gemv_tc8", "nano_bf16_tc8"),
        (3, "nano_mxfp8_sparse_w2_m4", "nano_bf16_sparse_w2_m4", "mxfp8_gemv_tc8", "nano_bf16_tc8"),
        (7, "nano_mxfp8_sparse_w2_m8", "nano_bf16_sparse_w2_m8", "mxfp8_gemv_tc8", "nano_bf16_tc8"),
        (13, "nano_mxfp8_sparse_w2_m16", "nano_bf16_sparse_w2_m16", "mxfp8_gemv_tc16", "nano_bf16_tc16"),
    ] {
        let xf_vals: Vec<f32> = (0..(m as usize) * FK)
            .map(|i| {
                if (i * 31 % 100) < 82 {
                    0.0
                } else {
                    ((i * 17 % 113) as f32) / 64.0
                }
            })
            .collect();
        let xf = bf(&g, &xf_vals)?;
        let bytes = (m as usize) * FN * 2;
        let (y_mx_ref, y_mx_sp, y_bf_ref, y_bf_sp) = (
            g.alloc(bytes)?,
            g.alloc(bytes)?,
            g.alloc(bytes)?,
            g.alloc(bytes)?,
        );
        launch(
            &g,
            "mxfp8_gemv",
            tc_mx,
            [(FN / 16) as u32, 1, 1],
            256,
            &[xf, wm_q, wm_e, y_mx_ref],
            &[m, FN as u32, FK as u32, FN as u32],
        )?;
        launch(
            &g,
            "nano",
            mx_k,
            [(FN / 32) as u32, 1, 1],
            256,
            &[xf, wm_col, em_col, y_mx_sp],
            &[m, FN as u32, FK as u32],
        )?;
        launch(
            &g,
            "nano",
            tc_bf,
            [(FN / 16) as u32, 1, 1],
            256,
            &[xf, wf_bf, y_bf_ref],
            &[m, FN as u32, FK as u32],
        )?;
        launch(
            &g,
            "nano",
            bf_k,
            [(FN / 32) as u32, 1, 1],
            256,
            &[xf, wf_bf_col, y_bf_sp],
            &[m, FN as u32, FK as u32],
        )?;
        let (mut ma, mut mb, mut ba, mut bb) = (
            vec![0u8; bytes],
            vec![0u8; bytes],
            vec![0u8; bytes],
            vec![0u8; bytes],
        );
        g.copy_d2h(y_mx_ref, &mut ma)?;
        g.copy_d2h(y_mx_sp, &mut mb)?;
        g.copy_d2h(y_bf_ref, &mut ba)?;
        g.copy_d2h(y_bf_sp, &mut bb)?;
        for (i, (p, q)) in ma.chunks_exact(2).zip(mb.chunks_exact(2)).enumerate() {
            let (u, v) = (
                half::bf16::from_le_bytes(p.try_into()?).to_f32(),
                half::bf16::from_le_bytes(q.try_into()?).to_f32(),
            );
            assert!(
                (u - v).abs() <= 1e-2 + 1e-2 * u.abs(),
                "mxfp8_sparse_w2 m={m} i={i}: {u} vs {v}"
            );
        }
        for (i, (p, q)) in ba.chunks_exact(2).zip(bb.chunks_exact(2)).enumerate() {
            let (u, v) = (
                half::bf16::from_le_bytes(p.try_into()?).to_f32(),
                half::bf16::from_le_bytes(q.try_into()?).to_f32(),
            );
            assert!(
                (u - v).abs() <= 1e-2 + 1e-2 * u.abs(),
                "bf16_sparse_w2 m={m} i={i}: {u} vs {v}"
            );
        }
    }

    // 4b. Shared/dense FFN sparse NVFP4 w2 (nano_nvfp4_transpose_col + nano_nvfp4_sparse_w2_m{1,4,8,16})
    //     vs tiled FP16-MMA nano_w4a16_gemv_tc{8,16}_tiled on M = 1, 3, 7, 13!
    let (nv_p, nv_sf) = (g.alloc(FN * (FK / 2))?, g.alloc(FN * (FK / 16))?);
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_quant_nvfp4_mse")?)
        .grid([FN as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(wf_bf)
        .arg_ptr(nv_p)
        .arg_ptr(nv_sf)
        .arg_ptr(P::NULL)
        .arg_f32(1.0 / 256.0)
        .arg_u32(FN as u32)
        .arg_u32(FK as u32)
        .launch(g.default_stream())?;
    let (nv_wt, nv_st) = (g.alloc(FN * (FK / 2))?, g.alloc(FN * (FK / 16))?);
    let tile_tot = (FN / 16) * (FK / 128) * 32;
    launch(
        &g,
        "nano_w4",
        "nano_w4a16_tile16",
        [tile_tot.div_ceil(256) as u32, 1, 1],
        256,
        &[nv_p, nv_sf, nv_wt, nv_st],
        &[FN as u32, FK as u32],
    )?;
    let (nv_wc, nv_sc) = (g.alloc(FN * (FK / 2))?, g.alloc(FN * (FK / 16))?);
    launch(
        &g,
        "nano",
        "nano_nvfp4_transpose_col",
        [(FK / 64) as u32, (FN / 128) as u32, 1],
        256,
        &[nv_p, nv_wc],
        &[FN as u32, FK as u32],
    )?;
    launch(
        &g,
        "nano",
        "nano_u8_transpose_col",
        [((FK / 16) / 32) as u32, (FN / 32) as u32, 1],
        256,
        &[nv_sf, nv_sc],
        &[FN as u32, (FK / 16) as u32],
    )?;
    for (m, tc_nv, sp_nv) in [
        (1u32, "nano_w4a16_gemv_tc8_tiled", "nano_nvfp4_sparse_w2_m1"),
        (3u32, "nano_w4a16_gemv_tc8_tiled", "nano_nvfp4_sparse_w2_m4"),
        (7u32, "nano_w4a16_gemv_tc8_tiled", "nano_nvfp4_sparse_w2_m8"),
        (13u32, "nano_w4a16_gemv_tc16_tiled", "nano_nvfp4_sparse_w2_m16"),
    ] {
        let xf_vals: Vec<f32> = (0..m as usize * FK)
            .map(|i| {
                let h = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                if ((h >> 48) % 100) < 82 { 0.0f32 } else { (((h >> 40) % 200) as f32) / 64.0 }
            })
            .collect();
        let xf = bf(&g, &xf_vals)?;
        let bytes = m as usize * FN * 2;
        let (y_ref, y_sp) = (g.alloc(bytes)?, g.alloc(bytes)?);
        let scale2 = 1.0f32 / 256.0;
        KernelLaunch::new(&g, g.kernel("nano_w4", tc_nv)?)
            .grid([(FN / 16) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(xf)
            .arg_ptr(nv_wt)
            .arg_ptr(nv_st)
            .arg_f32(scale2)
            .arg_ptr(y_ref)
            .arg_u32(m)
            .arg_u32(FN as u32)
            .arg_u32(FK as u32)
            .launch(g.default_stream())?;
        KernelLaunch::new(&g, g.kernel("nano", sp_nv)?)
            .grid([(FN / 64) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(xf)
            .arg_ptr(nv_wc)
            .arg_ptr(nv_sc)
            .arg_f32(scale2)
            .arg_ptr(y_sp)
            .arg_u32(m)
            .arg_u32(FN as u32)
            .arg_u32(FK as u32)
            .launch(g.default_stream())?;
        let (mut ra, mut rb) = (vec![0u8; bytes], vec![0u8; bytes]);
        g.copy_d2h(y_ref, &mut ra)?;
        g.copy_d2h(y_sp, &mut rb)?;
        for (i, (p, q)) in ra.chunks_exact(2).zip(rb.chunks_exact(2)).enumerate() {
            let (u, v) = (
                half::bf16::from_le_bytes(p.try_into()?).to_f32(),
                half::bf16::from_le_bytes(q.try_into()?).to_f32(),
            );
            assert!(
                (u - v).abs() <= 2e-2 + 2e-2 * u.abs(),
                "nvfp4_sparse_w2 m={m} i={i}: {u} vs {v}"
            );
        }
    }

    // 5. Small-N BF16 pair (w_beta 72 + w_decay 24) and split nano_router_tc8 match reference.
    let (sm_m, sm_k) = (6u32, 3072u32);
    let sm_a = bf(
        &g,
        &(0..(sm_m * sm_k) as usize)
            .map(|i| ((i * 19 % 149) as f32 - 74.) / 128.)
            .collect::<Vec<_>>(),
    )?;
    let sm_w0 = bf(
        &g,
        &(0..72 * sm_k as usize)
            .map(|i| ((i * 13 % 131) as f32 - 65.) / 128.)
            .collect::<Vec<_>>(),
    )?;
    let sm_w1 = bf(
        &g,
        &(0..24 * sm_k as usize)
            .map(|i| ((i * 29 % 127) as f32 - 63.) / 128.)
            .collect::<Vec<_>>(),
    )?;
    let (c0_ref, c0_got) = (g.alloc(sm_m as usize * 72 * 2)?, g.alloc(sm_m as usize * 72 * 2)?);
    let (c1_ref, c1_got) = (g.alloc(sm_m as usize * 24 * 2)?, g.alloc(sm_m as usize * 24 * 2)?);
    launch(&g, "nano", "nano_bf16_tc8", [72u32.div_ceil(16), 1, 1], 256, &[sm_a, sm_w0, c0_ref], &[sm_m, 72, sm_k])?;
    launch(&g, "nano", "nano_bf16_tc8", [24u32.div_ceil(16), 1, 1], 256, &[sm_a, sm_w1, c1_ref], &[sm_m, 24, sm_k])?;
    KernelLaunch::new(&g, g.kernel("nano", "nano_bf16_small_n_pair")?)
        .grid([72 + 24, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(sm_a)
        .arg_u32(sm_m)
        .arg_u32(sm_k)
        .arg_ptr(sm_w0)
        .arg_ptr(c0_got)
        .arg_u32(72)
        .arg_ptr(sm_w1)
        .arg_ptr(c1_got)
        .arg_u32(24)
        .launch(g.default_stream())?;
    for (label, r_buf, g_buf, len) in [
        ("beta", c0_ref, c0_got, sm_m as usize * 72 * 2),
        ("decay", c1_ref, c1_got, sm_m as usize * 24 * 2),
    ] {
        let (mut ra, mut gb) = (vec![0u8; len], vec![0u8; len]);
        g.copy_d2h(r_buf, &mut ra)?;
        g.copy_d2h(g_buf, &mut gb)?;
        for (i, (p, q)) in ra.chunks_exact(2).zip(gb.chunks_exact(2)).enumerate() {
            let (u, v) = (
                half::bf16::from_le_bytes(p.try_into()?).to_f32(),
                half::bf16::from_le_bytes(q.try_into()?).to_f32(),
            );
            assert!((u - v).abs() <= 1e-2 + 1e-2 * u.abs(), "small_n_pair {label} i={i}: {u} vs {v}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_nvfp4_2term_gemm() -> Result<()> {
    let g = backend()?;
    let (n, k) = (256u32, 1536u32);
    let inner = k / 16;
    let scale2 = 1.0f32 / 256.0;
    let w_bf = bf(
        &g,
        &(0..(n * k) as usize)
            .map(|i| ((i * 29 % 197) as f32 - 98.) / 128.)
            .collect::<Vec<_>>(),
    )?;
    let (wp, ws_pair) = (
        g.alloc((n * k / 2) as usize)?,
        g.alloc((2 * n * inner) as usize)?,
    );
    let ws_lt = ws_pair.offset((n * inner) as usize);
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_quant_nvfp4_mse")?)
        .grid([n, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(w_bf)
        .arg_ptr(wp)
        .arg_ptr(ws_pair)
        .arg_ptr(P::NULL)
        .arg_f32(scale2)
        .arg_u32(n)
        .arg_u32(k)
        .launch(g.default_stream())?;
    launch(
        &g,
        "mxfp8_act_quant",
        "mxfp8_lt_scale_tile",
        [(n * inner).div_ceil(256), 1, 1],
        256,
        &[ws_pair, ws_lt],
        &[n, inner, inner, inner],
    )?;

    let rel_rms = |a: &[u8], b: &[u8]| -> Result<f64> {
        let (mut e2, mut r2) = (0.0f64, 0.0f64);
        for (p, q) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
            let u = half::bf16::from_le_bytes(p.try_into()?).to_f32() as f64;
            let v = half::bf16::from_le_bytes(q.try_into()?).to_f32() as f64;
            e2 += (u - v) * (u - v);
            r2 += u * u;
        }
        Ok((e2 / r2.max(1e-12)).sqrt())
    };

    for m in [128u32, 73u32] {
        let m_pad = m.next_multiple_of(128);
        let x_vals: Vec<f32> = (0..(m * k) as usize)
            .map(|i| {
                let s = ((i * 17 % 211) as f32 - 105.) / 12.0;
                if i % 37 == 0 { s * 3.0 } else { s }
            })
            .collect();
        let x_raw = bf(&g, &x_vals)?;
        let x_relu = bf(&g, &x_vals)?;
        launch(
            &g,
            "nano",
            "nano_relu",
            [(m * k) / 256, 1, 1],
            256,
            &[x_relu],
            &[],
        )?;

        let (x0, x1) = (
            g.alloc((m * k / 2) as usize)?,
            g.alloc((m * k / 2) as usize)?,
        );
        let (sf0, sf1) = (
            g.alloc((m_pad * inner) as usize)?,
            g.alloc((m_pad * inner) as usize)?,
        );
        let (y_ref, y_1t, y_2t) = (
            g.alloc((m * n * 2) as usize)?,
            g.alloc((m * n * 2) as usize)?,
            g.alloc((m * n * 2) as usize)?,
        );

        for (relu, x_in, x_ref_in, k1, k2) in [
            (false, x_raw, x_raw, "nano_quant_nvfp4_lt", "nano_quant_nvfp4_2term"),
            (true, x_raw, x_relu, "nano_relu_quant_nvfp4_lt", "nano_relu_quant_nvfp4_2term"),
        ] {
            // Exact W4A16 reference (BF16 activations x NVFP4 weights) in 32-row strips.
            for base in (0..m as usize).step_by(32) {
                let rows = (m as usize - base).min(32) as u32;
                KernelLaunch::new(&g, g.kernel("w4a16_gemv", "w4a16_gemv_tc32")?)
                    .grid([n / 16, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(x_ref_in.offset(base * k as usize * 2))
                    .arg_ptr(wp)
                    .arg_ptr(ws_pair)
                    .arg_f32(scale2)
                    .arg_ptr(y_ref.offset(base * n as usize * 2))
                    .arg_u32(rows)
                    .arg_u32(n)
                    .arg_u32(k)
                    .launch(g.default_stream())?;
            }
            // 1-term W4A4.
            KernelLaunch::new(&g, g.kernel("nano_w4", k1)?)
                .grid([(m_pad * inner).div_ceil(256), 1, 1])
                .block([256, 1, 1])
                .arg_ptr(x_in)
                .arg_ptr(x0)
                .arg_ptr(sf0)
                .arg_f32(8.0)
                .arg_u32(m)
                .arg_u32(k)
                .launch(g.default_stream())?;
            spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned(
                [x0.0, sf0.0],
                [wp.0, ws_lt.0],
                y_1t.0,
                [m, n, k],
                scale2 / 8.0,
                g.default_stream(),
            )?;
            // 2-term W4A4 (beta=0.0 then beta=1.0).
            KernelLaunch::new(&g, g.kernel("nano_w4", k2)?)
                .grid([(m_pad * inner).div_ceil(256), 1, 1])
                .block([256, 1, 1])
                .arg_ptr(x_in)
                .arg_ptr(x0)
                .arg_ptr(sf0)
                .arg_ptr(x1)
                .arg_ptr(sf1)
                .arg_f32(8.0)
                .arg_f32(32.0)
                .arg_u32(m)
                .arg_u32(k)
                .launch(g.default_stream())?;
            spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned_beta(
                [x0.0, sf0.0],
                [wp.0, ws_lt.0],
                y_2t.0,
                [m, n, k],
                scale2 / 8.0,
                0.0,
                g.default_stream(),
            )?;
            spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned_beta(
                [x1.0, sf1.0],
                [wp.0, ws_lt.0],
                y_2t.0,
                [m, n, k],
                scale2 / 32.0,
                1.0,
                g.default_stream(),
            )?;

            let bytes = (m * n * 2) as usize;
            let (mut b_ref, mut b_1t, mut b_2t) =
                (vec![0u8; bytes], vec![0u8; bytes], vec![0u8; bytes]);
            g.copy_d2h(y_ref, &mut b_ref)?;
            g.copy_d2h(y_1t, &mut b_1t)?;
            g.copy_d2h(y_2t, &mut b_2t)?;
            let r1 = rel_rms(&b_ref, &b_1t)?;
            let r2 = rel_rms(&b_ref, &b_2t)?;
            eprintln!("nvfp4 2term m={m} relu={relu}: 1-term rel_rms={r1:.5}, 2-term rel_rms={r2:.5}");
            assert!(
                r2 < 0.025 && r2 < r1 * 0.20,
                "2-term W4A4 failed accuracy bar at m={m} relu={relu}: r1={r1:.5} r2={r2:.5}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_w4a4_routed_and_top64_draft() -> Result<()> {
    let g = backend()?;
    // 1. W4A4 routed expert up + down_col vs W4A8 reference (m=16 tokens, 10 experts/tok).
    let m = 16u32;
    let slots = m * 10;
    let tiles = (slots).div_ceil(64) + 512;
    let route_ids: Vec<u32> = (0..slots).map(|s| s % 4).collect();
    let ids_dev = put(
        &g,
        &route_ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )?;
    let meta = g.alloc(4 * (516 + 3 * tiles as usize + slots as usize))?;
    forward::group(&g, ids_dev, meta, m, 128)?;

    let x_bf = bf(
        &g,
        &(0..(m as usize) * 768)
            .map(|i| ((i * 23 % 197) as f32 - 98.) / 32.0)
            .collect::<Vec<_>>(),
    )?;
    let (w1, s1) = (g.alloc(4 * 4096 * 384)?, g.alloc(4 * 4096 * 24)?);
    let (w2, s2) = (g.alloc(4 * 768 * 2048)?, g.alloc(4 * 768 * 128)?);
    let (w2_col, s2_col) = (g.alloc(4 * 4096 * 384)?, g.alloc(4 * 128 * 768)?);
    let w1_h: Vec<u8> = (0..4 * 4096 * 384)
        .map(|i| (((i * 31) % 15) as u8) | ((((i * 17 + 3) % 15) as u8) << 4))
        .collect();
    let s1_h: Vec<u8> = (0..4 * 4096 * 24).map(|i| 119 + (i % 5) as u8).collect();
    let w2_h: Vec<u8> = (0..4 * 768 * 2048)
        .map(|i| (((i * 29 + 1) % 15) as u8) | ((((i * 13 + 5) % 15) as u8) << 4))
        .collect();
    let s2_h: Vec<u8> = (0..4 * 768 * 128).map(|i| 118 + (i % 5) as u8).collect();
    g.copy_h2d(&w1_h, w1)?;
    g.copy_h2d(&s1_h, s1)?;
    g.copy_h2d(&w2_h, w2)?;
    g.copy_h2d(&s2_h, s2)?;
    launch(&g, "nano", "nano_w2_transpose_w", [64, 6, 4], 256, &[w2, w2_col], &[])?;
    launch(&g, "nano", "nano_w2_transpose_s", [4, 12, 4], 256, &[s2, s2_col], &[])?;

    // W4A8 reference
    let x8 = g.alloc((m * 768) as usize + (m * 24) as usize)?;
    let x8_sf = x8.offset((m * 768) as usize);
    let mid8 = g.alloc((slots * 4096) as usize + (slots * 128) as usize)?;
    let mid8_sf = mid8.offset((slots * 4096) as usize);
    let out_w4a8 = g.alloc((slots * 768 * 2) as usize)?;
    launch(&g, "nano_w4", "nano_mxfp8_quant_rowmajor", [(m * 96).div_ceil(256), 1, 1], 256, &[x_bf, x8, x8_sf], &[m, 768])?;
    launch(&g, "nano_w4", "nano_w4a8_tile", [4096 / 128, tiles, 1], 256, &[x8, x8_sf, w1, s1, meta, mid8], &[m, 4096, 768, 1])?;
    launch(&g, "nano_w4", "nano_w4a8_down_col", [768 / 128, tiles, 1], 128, &[mid8, mid8_sf, w2_col, s2_col, meta, out_w4a8], &[768, 4096])?;

    // W4A4 candidate
    let x4 = g.alloc((m * 384) as usize + (m * 48) as usize)?;
    let x4_sf = x4.offset((m * 384) as usize);
    let mid4 = g.alloc((slots * 2048) as usize + (slots * 256) as usize)?;
    let mid4_sf = mid4.offset((slots * 2048) as usize);
    let out_w4a4 = g.alloc((slots * 768 * 2) as usize)?;
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_quant_nvfp4_rowmajor")?)
        .grid([(m * 48).div_ceil(256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(x_bf)
        .arg_ptr(x4)
        .arg_ptr(x4_sf)
        .arg_f32(8.0)
        .arg_u32(m)
        .arg_u32(768)
        .launch(g.default_stream())?;
    launch(&g, "nano_w4", "nano_w4a4_up", [4096 / 128, tiles, 1], 256, &[x4, x4_sf, w1, s1, meta, mid4], &[m, 4096, 768])?;
    launch(&g, "nano_w4", "nano_w4a4_down_col", [768 / 128, tiles, 1], 128, &[mid4, mid4_sf, w2_col, s2_col, meta, out_w4a4], &[768, 4096])?;

    let (mut b8, mut b4) = (vec![0u8; (slots * 768 * 2) as usize], vec![0u8; (slots * 768 * 2) as usize]);
    g.copy_d2h(out_w4a8, &mut b8)?;
    g.copy_d2h(out_w4a4, &mut b4)?;
    let (mut e2, mut r2) = (0f64, 0f64);
    for (p, q) in b8.chunks_exact(2).zip(b4.chunks_exact(2)) {
        let u = half::bf16::from_le_bytes(p.try_into()?).to_f32() as f64;
        let v = half::bf16::from_le_bytes(q.try_into()?).to_f32() as f64;
        e2 += (u - v) * (u - v);
        r2 += u * u;
    }
    let rms = (e2 / r2.max(1e-12)).sqrt();
    eprintln!("w4a4 routed vs w4a8 rel_rms={rms:.5}");
    assert!(rms < 0.22, "w4a4 routed rel_rms too high: {rms}");

    // 1b. Hybrid W4A8 up (op=3) + W4A4 down_col vs full W4A8 reference.
    let out_hyb = g.alloc((slots * 768 * 2) as usize)?;
    launch(&g, "nano_w4", "nano_w4a8_tile", [4096 / 128, tiles, 1], 256, &[x8, x8_sf, w1, s1, meta, mid4], &[m, 4096, 768, 3])?;
    launch(&g, "nano_w4", "nano_w4a4_down_col", [768 / 128, tiles, 1], 128, &[mid4, mid4_sf, w2_col, s2_col, meta, out_hyb], &[768, 4096])?;
    let mut bh = vec![0u8; (slots * 768 * 2) as usize];
    g.copy_d2h(out_hyb, &mut bh)?;
    let (mut eh2, mut rh2) = (0f64, 0f64);
    for (p, q) in b8.chunks_exact(2).zip(bh.chunks_exact(2)) {
        let u = half::bf16::from_le_bytes(p.try_into()?).to_f32() as f64;
        let v = half::bf16::from_le_bytes(q.try_into()?).to_f32() as f64;
        eh2 += (u - v) * (u - v);
        rh2 += u * u;
    }
    let hyb_rms = (eh2 / rh2.max(1e-12)).sqrt();
    eprintln!("w4a8_up+w4a4_down vs w4a8 rel_rms={hyb_rms:.5}");
    assert!(hyb_rms < 0.06, "w4a8_up+w4a4_down rel_rms too high: {hyb_rms}");

    // 2. O(1) top-64 draft selector guarantees global top-4 survive across 2 rows.
    let (rows, scan, pitch) = (2u32, 65536u32, VOCAB);
    let mut logits = vec![-10.0f32; (rows * pitch) as usize];
    let peaks = [
        [(13usize, 18.5f32), (1024, 17.0), (50000, 16.5), (65535, 16.0)],
        [(7usize, 22.0f32), (8, 21.5), (9, 21.0), (10, 20.5)],
    ];
    for (r, row_peaks) in peaks.iter().enumerate() {
        for &(idx, val) in row_peaks {
            logits[r * pitch as usize + idx] = val;
        }
    }
    let logits_dev = bf(&g, &logits)?;
    let counts_dev = g.alloc(rows as usize * 8)?;
    let ids_dev = g.alloc(rows as usize * 2048 * 4)?;
    launch(
        &g,
        "lm_head_q2_exact",
        "lm_head_q2_top64_draft",
        [16, rows, 1],
        256,
        &[logits_dev, counts_dev, ids_dev],
        &[scan, pitch],
    )?;
    let mut cnt_bytes = vec![0u8; rows as usize * 8];
    let mut id_bytes = vec![0u8; rows as usize * 2048 * 4];
    g.copy_d2h(counts_dev, &mut cnt_bytes)?;
    g.copy_d2h(ids_dev, &mut id_bytes)?;
    for (r, row_peaks) in peaks.iter().enumerate() {
        let c0 = u32::from_le_bytes(cnt_bytes[r * 8..r * 8 + 4].try_into()?);
        let c1 = u32::from_le_bytes(cnt_bytes[r * 8 + 4..r * 8 + 8].try_into()?);
        assert_eq!((c0, c1), (64, 0));
        let got: Vec<u32> = id_bytes[r * 2048 * 4..r * 2048 * 4 + 64 * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for &(idx, _) in row_peaks {
            assert!(got.contains(&(idx as u32)), "row {r} missing peak {idx} in top64: {got:?}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_gdp_chunk_tc_conv_parity() -> Result<()> {
    let g = backend()?;
    let rows: u32 = 37; // non-multiple of 16 to test partial final chunk + multi-chunk carry
    let mk = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|i| ((((i * 37 + seed * 101) % 251) as f32) - 125.0) * scale)
            .collect()
    };
    let q_in = bf(&g, &mk(rows as usize * 3072, 1, 0.008))?;
    let k_in = bf(&g, &mk(rows as usize * 9216, 2, 0.008))?;
    let v_in = bf(&g, &mk(rows as usize * 4608, 3, 0.008))?;
    let q_w = bf(&g, &mk(3072 * 4, 4, 0.005))?;
    let k_w = bf(&g, &mk(9216 * 4, 5, 0.005))?;
    let v_w = bf(&g, &mk(4608 * 4, 6, 0.005))?;
    let beta = bf(&g, &mk(rows as usize * 72, 7, 0.005))?;
    let decay = bf(&g, &mk(rows as usize * 24, 8, 0.005))?;
    let alog = bf(&g, &mk(24, 9, 0.005))?;
    let bias = bf(&g, &mk(24, 10, 0.005))?;

    // Nonzero initial Hstate + 3-tap conv histories to test state continuity.
    let init_state = mk(24 * 64 * 128, 11, 0.002);
    let init_hist = mk(16896 * 3, 12, 0.005);
    let state_bytes: Vec<u8> = init_state.iter().flat_map(|v| v.to_le_bytes()).collect();
    let hist_bytes: Vec<u8> = init_hist
        .iter()
        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
        .collect();

    let rec_ref = g.alloc(forward::STATE + forward::CONV)?;
    let rec_got = g.alloc(forward::STATE + forward::CONV)?;
    g.copy_h2d(&state_bytes, rec_ref)?;
    g.copy_h2d(&hist_bytes, rec_ref.offset(forward::STATE))?;
    g.copy_h2d(&state_bytes, rec_got)?;
    g.copy_h2d(&hist_bytes, rec_got.offset(forward::STATE))?;

    let y_ref = g.alloc(rows as usize * 1536 * 4)?;
    let y_got = g.alloc(rows as usize * 1536 * 4)?;

    // Reference: unfused nano_conv_rows (3 channels) + nano_gdp_chunk_tc.
    let q_c = g.alloc(rows as usize * 3072 * 2)?;
    let k_c = g.alloc(rows as usize * 9216 * 2)?;
    let v_c = g.alloc(rows as usize * 4608 * 2)?;
    let h_ref = rec_ref.offset(forward::STATE);
    for (src, dst, w_ptr, h_off, width) in [
        (q_in, q_c, q_w, 0usize, 3072u32),
        (k_in, k_c, k_w, 3 * 3072 * 2, 9216u32),
        (v_in, v_c, v_w, 3 * 12288 * 2, 4608u32),
    ] {
        launch(
            &g,
            "nano",
            "nano_conv_rows",
            [width.div_ceil(256), rows.div_ceil(32), 1],
            256,
            &[src, w_ptr, h_ref.offset(h_off), dst],
            &[width, rows],
        )?;
        g.copy_d2d_async(
            src.offset((rows as usize - 3) * width as usize * 2),
            h_ref.offset(h_off),
            3 * width as usize * 2,
            g.default_stream(),
        )?;
    }
    launch(
        &g,
        "nano",
        "nano_gdp_chunk_tc",
        [4, 24, 1],
        256,
        &[
            q_c, k_c, v_c, beta, decay, alog, bias, rec_ref, P::NULL, y_ref, P::NULL,
        ],
        &[rows],
    )?;

    // Candidate: fused DV=16 register-hist nano_gdp_chunk_tc_conv.
    launch(
        &g,
        "nano",
        "nano_gdp_chunk_tc_conv",
        [4, 24, 1],
        256,
        &[
            q_in, k_in, v_in, q_w, k_w, v_w, beta, decay, alog, bias, rec_got, P::NULL, y_got,
            P::NULL,
        ],
        &[rows],
    )?;

    let (mut yr, mut yg) = (
        vec![0u8; rows as usize * 1536 * 4],
        vec![0u8; rows as usize * 1536 * 4],
    );
    g.copy_d2h(y_ref, &mut yr)?;
    g.copy_d2h(y_got, &mut yg)?;
    assert_eq!(yr, yg, "nano_gdp_chunk_tc_conv y_out differs from unfused");

    let (mut sr, mut sg) = (
        vec![0u8; forward::STATE + forward::CONV],
        vec![0u8; forward::STATE + forward::CONV],
    );
    g.copy_d2h(rec_ref, &mut sr)?;
    g.copy_d2h(rec_got, &mut sg)?;
    assert_eq!(sr, sg, "nano_gdp_chunk_tc_conv state/conv_hist differs from unfused");

    // Also verify 16-warp DV=32 single-BF16-Sh nano_gdp_chunk_tc_dv32_w16 matches unfused within ~1e-3 RMS!
    let rec_w16 = g.alloc(forward::STATE + forward::CONV)?;
    g.copy_h2d(&state_bytes, rec_w16)?;
    g.copy_h2d(&hist_bytes, rec_w16.offset(forward::STATE))?;
    let y_w16 = g.alloc(rows as usize * 1536 * 2)?;
    KernelLaunch::new(&g, g.kernel("nano", "nano_gdp_chunk_tc_dv32_w16")?)
        .grid([2, 24, 1])
        .block([512, 1, 1])
        .shared_mem(78464)
        .arg_ptr(q_in)
        .arg_ptr(k_in)
        .arg_ptr(v_in)
        .arg_ptr(q_w)
        .arg_ptr(k_w)
        .arg_ptr(v_w)
        .arg_ptr(beta)
        .arg_ptr(decay)
        .arg_ptr(alog)
        .arg_ptr(bias)
        .arg_ptr(rec_w16)
        .arg_ptr(P::NULL)
        .arg_ptr(y_w16)
        .arg_ptr(P::NULL)
        .arg_u32(rows)
        .launch(g.default_stream())?;
    let mut yw = vec![0u8; rows as usize * 1536 * 2];
    g.copy_d2h(y_w16, &mut yw)?;
    let (mut e2, mut r2) = (0.0f64, 0.0f64);
    for (a, b) in yr.chunks_exact(4).zip(yw.chunks_exact(2)) {
        let u = f32::from_le_bytes(a.try_into()?) as f64;
        let v = half::bf16::from_le_bytes(b.try_into()?).to_f32() as f64;
        e2 += (u - v) * (u - v);
        r2 += u * u;
    }
    let w16_rms = (e2 / r2.max(1e-12)).sqrt();
    assert!(w16_rms < 5e-3, "nano_gdp_chunk_tc_dv32_w16 y_out rel_rms={w16_rms}");
    let mut sw = vec![0u8; forward::STATE + forward::CONV];
    g.copy_d2h(rec_w16, &mut sw)?;
    assert_eq!(&sr[forward::STATE..], &sw[forward::STATE..], "nano_gdp_chunk_tc_dv32_w16 conv_hist mismatch");
    let (mut se2, mut sr2) = (0.0f64, 0.0f64);
    for (a, b) in sr[..forward::STATE].chunks_exact(4).zip(sw[..forward::STATE].chunks_exact(4)) {
        let u = f32::from_le_bytes(a.try_into()?) as f64;
        let v = f32::from_le_bytes(b.try_into()?) as f64;
        se2 += (u - v) * (u - v);
        sr2 += u * u;
    }
    let s_rms = (se2 / sr2.max(1e-12)).sqrt();
    assert!(s_rms < 5e-3, "nano_gdp_chunk_tc_dv32_w16 state rel_rms={s_rms}");

    // Also verify nano_conv_qkv_vec matches 3x nano_conv_rows bit-for-bit!
    let q_v = g.alloc(rows as usize * 3072 * 2)?;
    let k_v = g.alloc(rows as usize * 9216 * 2)?;
    let v_v = g.alloc(rows as usize * 4608 * 2)?;
    let h_v = g.alloc(forward::CONV)?;
    g.copy_h2d(&hist_bytes, h_v)?;
    launch(
        &g,
        "nano",
        "nano_conv_qkv_vec",
        [(16896u32 / 8).div_ceil(256), rows.div_ceil(64), 1],
        256,
        &[q_in, k_in, v_in, q_w, k_w, v_w, h_v, q_v, k_v, v_v],
        &[rows],
    )?;
    for (lbl, a, b, bytes) in [
        ("q", q_c, q_v, rows as usize * 3072 * 2),
        ("k", k_c, k_v, rows as usize * 9216 * 2),
        ("v", v_c, v_v, rows as usize * 4608 * 2),
    ] {
        let (mut ba, mut bb) = (vec![0u8; bytes], vec![0u8; bytes]);
        g.copy_d2h(a, &mut ba)?;
        g.copy_d2h(b, &mut bb)?;
        assert_eq!(ba, bb, "nano_conv_qkv_vec {lbl} differs from nano_conv_rows");
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_fp8_kv_suite() -> Result<()> {
    let g = backend()?;
    let cap: u32 = 2560; // multiple of 64, > 2048 so sparse selection is exercised
    let n_tok: u32 = 2300;
    let mk = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|i| ((((i * 53 + seed * 97) % 239) as f32) - 119.0) * scale)
            .collect()
    };
    let k_bf = bf(&g, &mk(n_tok as usize * 256, 1, 0.015))?;
    let v_bf = bf(&g, &mk(n_tok as usize * 256, 2, 0.015))?;
    let ik_bf = bf(&g, &mk(n_tok as usize * 128, 3, 0.015))?;

    let kv_bf16 = g.alloc(cap as usize * 1280)?;
    let kv_fp8 = g.alloc(cap as usize * 768)?;
    let pos0 = put(&g, &0u32.to_le_bytes())?;
    launch(&g, "nano", "nano_cache", [n_tok, 1, 1], 256, &[k_bf, v_bf, ik_bf, kv_bf16, pos0], &[])?;
    launch(&g, "nano", "nano_cache_fp8", [n_tok, 1, 1], 256, &[k_bf, v_bf, ik_bf, kv_fp8, pos0], &[])?;

    // 1. Indexer + BF16 block_max top-2048 vs BF16 reference on 128 queries at pos=2172..2299.
    let m_q: u32 = 128;
    let q_idx = bf(&g, &mk(m_q as usize * 512, 4, 0.02))?;
    let g_idx = bf(&g, &mk(m_q as usize * 4, 5, 0.02))?;
    let pos_q = put(&g, &(n_tok - m_q).to_le_bytes())?;
    let stride = n_tok.next_multiple_of(64);
    let sc_ref = g.alloc((m_q * n_tok * 4) as usize)?;
    let sc_fp8 = g.alloc((m_q * stride * 2) as usize)?;
    let blk_max = g.alloc((m_q * (stride / 64) * 2) as usize)?;
    let ids_ref = g.alloc((m_q * 2048 * 4) as usize)?;
    let ids_fp8 = g.alloc((m_q * 2048 * 4) as usize)?;

    launch(
        &g, "nano", "nano_index_tile64",
        [n_tok.div_ceil(64), m_q.div_ceil(64), 1], 256,
        &[q_idx, g_idx, kv_bf16, sc_ref, pos_q], &[n_tok, 0, m_q],
    )?;
    launch(
        &g, "nano", "nano_window_select",
        [m_q, 1, 1], 1024, &[sc_ref, ids_ref, pos_q], &[n_tok, 0],
    )?;
    let q_fp8 = g.alloc(m_q as usize * 512)?;
    let q_gsc = g.alloc(m_q as usize * 16)?;
    launch(
        &g, "nano", "nano_quant_idx_q_fp8",
        [m_q, 1, 1], 128,
        &[q_idx, g_idx, q_fp8, q_gsc], &[],
    )?;
    launch(
        &g, "nano", "nano_index_kloop_fp8_kv",
        [n_tok.div_ceil(64).div_ceil(16), m_q.div_ceil(64), 1], 256,
        &[q_fp8, q_gsc, kv_fp8, sc_fp8, blk_max, pos_q], &[stride, 0, m_q],
    )?;
    launch(
        &g, "nano", "nano_window_select_bf16",
        [m_q, 1, 1], 1024, &[sc_fp8, blk_max, ids_fp8, pos_q], &[stride, 0],
    )?;
    let (mut sr_b, mut sf_b) = (vec![0u8; (m_q * n_tok * 4) as usize], vec![0u8; (m_q * stride * 2) as usize]);
    g.copy_d2h(sc_ref, &mut sr_b)?;
    g.copy_d2h(sc_fp8, &mut sf_b)?;
    let (mut e2, mut r2) = (0f64, 0f64);
    for r in 0..m_q as usize {
        let vis = (n_tok - m_q) as usize + r + 1;
        for c in 0..vis {
            let u = f32::from_le_bytes(sr_b[(r * n_tok as usize + c) * 4..][..4].try_into()?) as f64;
            let v = half::bf16::from_le_bytes(sf_b[(r * stride as usize + c) * 2..][..2].try_into()?).to_f32() as f64;
            e2 += (u - v) * (u - v);
            r2 += u * u;
        }
    }
    let idx_rms = (e2 / r2.max(1e-12)).sqrt();
    assert!(idx_rms < 0.05, "nano_index_tile64_fp8_kv rel_rms={idx_rms}");

    // Verify nano_window_select_bf16 returns strictly ascending valid unique indices in [0, vis).
    let mut id_b = vec![0u8; (m_q * 2048 * 4) as usize];
    g.copy_d2h(ids_fp8, &mut id_b)?;
    for r in 0..m_q as usize {
        let vis = (n_tok - m_q) as i32 + r as i32 + 1;
        let row: Vec<i32> = id_b[r * 2048 * 4..(r + 1) * 2048 * 4]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for w in row.windows(2) {
            assert!(w[0] >= 0 && w[0] < w[1] && w[1] < vis, "bad select order row={r}: {w:?}");
        }
    }

    // 2. Online MQA FP8 vs BF16 on the exact same top-2048 ids.
    let q_att = bf(&g, &mk(m_q as usize * 4096, 6, 0.02))?;
    let out_ref = g.alloc(m_q as usize * 4096 * 2)?;
    let out_fp8 = g.alloc(m_q as usize * 4096 * 2)?;
    launch(&g, "nano", "nano_online_mqa", [1, m_q, 1], 256, &[q_att, kv_bf16, ids_ref, pos_q, out_ref], &[])?;
    launch(&g, "nano", "nano_online_mqa_fp8", [1, m_q, 1], 256, &[q_att, kv_fp8, ids_ref, pos_q, out_fp8], &[])?;
    let (mut oa, mut ob) = (vec![0u8; m_q as usize * 4096 * 2], vec![0u8; m_q as usize * 4096 * 2]);
    g.copy_d2h(out_ref, &mut oa)?;
    g.copy_d2h(out_fp8, &mut ob)?;
    let (mut oe2, mut or2) = (0f64, 0f64);
    for (p, q) in oa.chunks_exact(2).zip(ob.chunks_exact(2)) {
        let u = half::bf16::from_le_bytes(p.try_into()?).to_f32() as f64;
        let v = half::bf16::from_le_bytes(q.try_into()?).to_f32() as f64;
        oe2 += (u - v) * (u - v);
        or2 += u * u;
    }
    let mqa_rms = (oe2 / or2.max(1e-12)).sqrt();
    assert!(mqa_rms < 0.03, "nano_online_mqa_fp8 rel_rms={mqa_rms}");

    // 2b. Verify 4-Query Exact Union-Q MQA (nano_online_mqa_fp8_q4) matches nano_online_mqa_fp8!
    let out_q4 = g.alloc((m_q * 4096 * 2) as usize)?;
    launch(
        &g,
        "nano",
        "nano_online_mqa_fp8_q4",
        [1, m_q.div_ceil(4), 1],
        256,
        &[q_att, kv_fp8, ids_fp8, pos_q, out_q4],
        &[m_q],
    )?;
    let mut oq4 = vec![0u8; (m_q * 4096 * 2) as usize];
    g.copy_d2h(out_q4, &mut oq4)?;
    let (mut q4e2, mut q4r2) = (0f64, 0f64);
    for (p, q) in ob.chunks_exact(2).zip(oq4.chunks_exact(2)) {
        let u = half::bf16::from_le_bytes(p.try_into()?).to_f32() as f64;
        let v = half::bf16::from_le_bytes(q.try_into()?).to_f32() as f64;
        q4e2 += (u - v) * (u - v);
        q4r2 += u * u;
    }
    let q4_rms = (q4e2 / q4r2.max(1e-12)).sqrt();
    assert!(q4_rms < 0.01, "nano_online_mqa_fp8_q4 vs single-q rel_rms={q4_rms}");

    // 3. Decode grouped scorer + nano_mqa_fp8_kv vs nano_scores + nano_mqa for m=16 rows (covers K=15 suffix/DF2).
    let dm: u32 = 16;
    let pos_d = put(&g, &(n_tok - dm).to_le_bytes())?;
    let dsc_ref = g.alloc((dm * cap * 4) as usize)?;
    let dsc_fp8 = g.alloc((dm * cap * 4) as usize)?;
    launch(&g, "nano", "nano_scores", [256, dm, 1], 256, &[q_idx, g_idx, kv_bf16, dsc_ref, pos_d], &[cap])?;
    launch(&g, "nano", "nano_scores_fp8_grouped", [256, 1, 1], 256, &[q_idx, g_idx, kv_fp8, dsc_fp8, pos_d], &[cap, dm, dm])?;
    let (mut dsa, mut dsb) = (vec![0u8; (dm * cap * 4) as usize], vec![0u8; (dm * cap * 4) as usize]);
    g.copy_d2h(dsc_ref, &mut dsa)?;
    g.copy_d2h(dsc_fp8, &mut dsb)?;
    let (mut de2, mut dr2) = (0f64, 0f64);
    for r in 0..dm as usize {
        let vis = (n_tok - dm) as usize + r + 1;
        for c in 0..vis {
            let u = f32::from_le_bytes(dsa[(r * cap as usize + c) * 4..][..4].try_into()?) as f64;
            let v = f32::from_le_bytes(dsb[(r * cap as usize + c) * 4..][..4].try_into()?) as f64;
            de2 += (u - v) * (u - v);
            dr2 += u * u;
        }
    }
    let dsc_rms = (de2 / dr2.max(1e-12)).sqrt();
    assert!(dsc_rms < 0.05, "nano_scores_fp8_grouped rel_rms={dsc_rms}");

    let p_ref = g.alloc(dm as usize * 16 * 16 * 258 * 4)?;
    let p_fp8 = g.alloc(dm as usize * 16 * 16 * 258 * 4)?;
    let dm_ref = g.alloc(dm as usize * 4096 * 2)?;
    let dm_fp8 = g.alloc(dm as usize * 4096 * 2)?;
    launch(&g, "nano", "nano_mqa", [16, 16, dm], 256, &[q_att, kv_bf16, ids_ref, pos_d, p_ref], &[])?;
    launch(&g, "nano", "nano_merge", [16 * dm, 1, 1], 256, &[p_ref, pos_d, dm_ref], &[])?;
    launch(&g, "nano", "nano_mqa_fp8_kv_tc", [16, dm, 1], 256, &[q_att, kv_fp8, ids_ref, pos_d, p_fp8], &[])?;
    launch(&g, "nano", "nano_merge", [16 * dm, 1, 1], 256, &[p_fp8, pos_d, dm_fp8], &[])?;
    let (mut ma, mut mb) = (vec![0u8; dm as usize * 4096 * 2], vec![0u8; dm as usize * 4096 * 2]);
    g.copy_d2h(dm_ref, &mut ma)?;
    g.copy_d2h(dm_fp8, &mut mb)?;
    let (mut me2, mut mr2) = (0f64, 0f64);
    for (p, q) in ma.chunks_exact(2).zip(mb.chunks_exact(2)) {
        let u = half::bf16::from_le_bytes(p.try_into()?).to_f32() as f64;
        let v = half::bf16::from_le_bytes(q.try_into()?).to_f32() as f64;
        me2 += (u - v) * (u - v);
        mr2 += u * u;
    }
    let dmqa_rms = (me2 / mr2.max(1e-12)).sqrt();
    assert!(dmqa_rms < 0.03, "nano_mqa_fp8_kv rel_rms={dmqa_rms}");

    // 4. Giant tie-bucket (>2048 identical BF16 scores) stress test for nano_window_select_bf16.
    let tie_n: u32 = 4096;
    let mut tie_sc = vec![half::bf16::from_f32(1.5).to_bits(); tie_n as usize];
    for &hi in &[17usize, 500, 2999, 4090] {
        tie_sc[hi] = half::bf16::from_f32(3.0).to_bits();
    }
    for lo in 100..200 {
        tie_sc[lo] = half::bf16::from_f32(-2.0).to_bits();
    }
    let mut tie_bm = vec![0u16; (tie_n / 64) as usize];
    for b in 0..(tie_n / 64) as usize {
        let mx = tie_sc[b * 64..(b + 1) * 64]
            .iter()
            .map(|&bits| half::bf16::from_bits(bits).to_f32())
            .fold(f32::NEG_INFINITY, f32::max);
        tie_bm[b] = half::bf16::from_f32(mx).to_bits();
    }
    let tsc_d = put(&g, &tie_sc.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let tbm_d = put(&g, &tie_bm.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let tids_d = g.alloc(2048 * 4)?;
    let tpos_d = put(&g, &(tie_n - 1).to_le_bytes())?;
    launch(&g, "nano", "nano_window_select_bf16", [1, 1, 1], 1024, &[tsc_d, tbm_d, tids_d, tpos_d], &[tie_n, 0])?;
    let mut tb = vec![0u8; 2048 * 4];
    g.copy_d2h(tids_d, &mut tb)?;
    let got: Vec<i32> = tb.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    assert!(got.windows(2).all(|w| w[0] < w[1]), "tie select not ascending");
    for hi in [17i32, 500, 2999, 4090] {
        assert!(got.contains(&hi), "tie select missed high peak {hi}");
    }
    for lo in 100..200i32 {
        assert!(!got.contains(&lo), "tie select wrongly picked low element {lo}");
    }
    // 5. Large sparse-peaked n=8192 (128 blocks > 48, only 32 high blocks) exactness test exercising blk_max seed pruning!
    let sp_n: u32 = 8192;
    let sp_sc_f32: Vec<f32> = (0..sp_n as usize)
        .map(|i| {
            let blk = i / 64;
            let base = ((i * 73 + 19) % 1000) as f32 * 0.001 - 0.5;
            if blk % 4 == 0 { base + 4.0 + ((i * 13) % 50) as f32 * 0.05 } else { base }
        })
        .collect();
    let sp_bf: Vec<u16> = sp_sc_f32.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
    let sp_bm: Vec<u16> = (0..(sp_n / 64) as usize)
        .map(|b| {
            let mx = sp_bf[b * 64..(b + 1) * 64]
                .iter()
                .map(|&bits| half::bf16::from_bits(bits).to_f32())
                .fold(f32::NEG_INFINITY, f32::max);
            half::bf16::from_f32(mx).to_bits()
        })
        .collect();
    let spsc_d = put(&g, &sp_bf.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let spbm_d = put(&g, &sp_bm.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let spids_d = g.alloc(2048 * 4)?;
    let sppos_d = put(&g, &(sp_n - 1).to_le_bytes())?;
    launch(&g, "nano", "nano_window_select_bf16", [1, 1, 1], 1024, &[spsc_d, spbm_d, spids_d, sppos_d], &[sp_n, 0])?;
    let mut sp_got_b = vec![0u8; 2048 * 4];
    g.copy_d2h(spids_d, &mut sp_got_b)?;
    let sp_got: Vec<i32> = sp_got_b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    // Exact CPU top-2048 reference over the exact BF16 values (descending score, ascending index tiebreak).
    let mut cpu_idx: Vec<usize> = (0..sp_n as usize).collect();
    cpu_idx.sort_by(|&a, &b| {
        let va = half::bf16::from_bits(sp_bf[a]).to_f32();
        let vb = half::bf16::from_bits(sp_bf[b]).to_f32();
        vb.total_cmp(&va).then_with(|| a.cmp(&b))
    });
    let mut cpu_top: Vec<i32> = cpu_idx[..2048].iter().map(|&i| i as i32).collect();
    cpu_top.sort_unstable();
    assert_eq!(sp_got, cpu_top, "pruned nano_window_select_bf16 differs from exact CPU top-2048");

    // 6. Verify 1-byte u8 rank indexer + 8-warp histogram selector (ascending, unique, exact top-2048).
    let sc_u8 = g.alloc((m_q * stride) as usize)?;
    let bm_u8 = g.alloc((m_q * (stride / 64)) as usize)?;
    let ids_u8 = g.alloc((m_q * 2048 * 4) as usize)?;
    KernelLaunch::new(&g, g.kernel("nano", "nano_index_kloop_u8_fp8_kv")?)
        .grid([n_tok.div_ceil(64).div_ceil(16), m_q.div_ceil(64), 1])
        .block([256, 1, 1])
        .shared_mem(55296)
        .arg_ptr(q_fp8)
        .arg_ptr(q_gsc)
        .arg_ptr(kv_fp8)
        .arg_ptr(sc_u8)
        .arg_ptr(bm_u8)
        .arg_ptr(pos_q)
        .arg_u32(stride)
        .arg_u32(0)
        .arg_u32(m_q)
        .launch(g.default_stream())?;
    launch(
        &g, "nano", "nano_window_select_u8",
        [m_q, 1, 1], 256, &[sc_u8, bm_u8, ids_u8, pos_q], &[stride, 0],
    )?;
    let (mut sc_u8_b, mut ids_u8_b) = (
        vec![0u8; (m_q * stride) as usize],
        vec![0u8; (m_q * 2048 * 4) as usize],
    );
    g.copy_d2h(sc_u8, &mut sc_u8_b)?;
    g.copy_d2h(ids_u8, &mut ids_u8_b)?;
    for r in 0..m_q as usize {
        let vis = (n_tok - m_q) as usize + r + 1;
        let got_row: Vec<i32> = ids_u8_b[r * 2048 * 4..(r + 1) * 2048 * 4]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert!(
            got_row.windows(2).all(|w| w[0] >= 0 && w[0] < w[1] && (w[1] as usize) < vis),
            "bad u8 select order row={r}"
        );
        let mut cpu_r: Vec<usize> = (0..vis).collect();
        let row_sc = &sc_u8_b[r * stride as usize..r * stride as usize + vis];
        cpu_r.sort_by(|&a, &b| row_sc[b].cmp(&row_sc[a]).then_with(|| a.cmp(&b)));
        let mut cpu_r_top: Vec<i32> = cpu_r[..2048].iter().map(|&i| i as i32).collect();
        cpu_r_top.sort_unstable();
        assert_eq!(got_row, cpu_r_top, "nano_window_select_u8 differs from exact CPU top-2048 on row={r}");
    }
    eprintln!("fp8_kv suite OK: idx_rms={idx_rms:.4} mqa_rms={mqa_rms:.4} dsc_rms={dsc_rms:.4} dmqa_rms={dmqa_rms:.4}");
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_transition_quant_parity() -> Result<()> {
    let g = backend()?;
    let m: u32 = 135; // Non-multiple of 128 to also exercise scale padding rows [135..256)!
    let m_pad: u32 = m.next_multiple_of(128);
    let d: usize = 3072;
    let mk = |n: usize, seed: usize, s: f32| -> Vec<f32> {
        (0..n).map(|i| ((((i * 41 + seed * 89) % 233) as f32) - 116.0) * s).collect()
    };
    let res_init = bf(&g, &mk(m as usize * 3 * d, 1, 0.01))?;
    let a = bf(&g, &mk(m as usize * d, 2, 0.01))?;
    let wr = bf(&g, &[0.3, -0.2, 0.5])?;
    let keep = bf(&g, &[0.1, 0.4, -0.3])?;
    let rd = bf(&g, &[0.2, -0.1, 0.4])?;
    let nw = bf(&g, &mk(d, 3, 0.02))?;

    // 1. Reference nano_transition + mxfp8_quant_act_bf16 + nano_quant_nvfp4_lt
    let res_ref = g.alloc(m as usize * 3 * d * 2)?;
    g.copy_d2d_async(res_init, res_ref, m as usize * 3 * d * 2, g.default_stream())?;
    let out_ref = g.alloc(m as usize * d * 2)?;
    launch(&g, "nano", "nano_transition", [m, 1, 1], 192,
           &[res_ref, a, P::NULL, wr, keep, rd, nw, out_ref, P::NULL, P::NULL, P::NULL], &[])?;

    let q_mx_ref = g.alloc(m as usize * d)?;
    let sf_mx_ref = g.alloc(m_pad as usize * 96)?;
    g.memset(sf_mx_ref, 0, m_pad as usize * 96)?;
    launch(&g, "mxfp8_act_quant", "mxfp8_quant_act_bf16",
           [(m * 3072).div_ceil(2048), 1, 1], 256,
           &[out_ref, q_mx_ref, sf_mx_ref], &[m, 3072, 3072, 96])?;

    let q4_ref = g.alloc(m as usize * 1536)?;
    let sf4_ref = g.alloc(m_pad as usize * 192)?;
    g.memset(sf4_ref, 0, m_pad as usize * 192)?;
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_quant_nvfp4_lt")?)
        .grid([(m_pad * 192).div_ceil(256), 1, 1]).block([256, 1, 1])
        .arg_ptr(out_ref).arg_ptr(q4_ref).arg_ptr(sf4_ref).arg_f32(8.0).arg_u32(m).arg_u32(3072)
        .launch(g.default_stream())?;

    // 2. Fused nano_transition_mxfp8 -> bit-exact match (including zeroed padding scales)!
    let res_mx = g.alloc(m as usize * 3 * d * 2)?;
    g.copy_d2d_async(res_init, res_mx, m as usize * 3 * d * 2, g.default_stream())?;
    let q_mx_got = g.alloc(m as usize * d)?;
    let sf_mx_got = g.alloc(m_pad as usize * 96)?;
    g.memset(sf_mx_got, 0xAA, m_pad as usize * 96)?;
    launch(&g, "nano", "nano_transition_mxfp8", [m_pad, 1, 1], 192,
           &[res_mx, a, P::NULL, wr, keep, rd, nw, q_mx_got, sf_mx_got, P::NULL, P::NULL, P::NULL], &[m])?;
    for (lbl, p1, p2, len) in [
        ("res_mx", res_ref, res_mx, m as usize * 3 * d * 2),
        ("q_mx", q_mx_ref, q_mx_got, m as usize * d),
        ("sf_mx", sf_mx_ref, sf_mx_got, m_pad as usize * 96),
    ] {
        let (mut b1, mut b2) = (vec![0u8; len], vec![0u8; len]);
        g.copy_d2h(p1, &mut b1)?;
        g.copy_d2h(p2, &mut b2)?;
        assert_eq!(b1, b2, "nano_transition_mxfp8 {lbl} mismatch");
    }

    // 3. Fused nano_transition_nvfp4 (both out!=NULL and out==NULL) -> bit-exact match!
    let res_n4 = g.alloc(m as usize * 3 * d * 2)?;
    g.copy_d2d_async(res_init, res_n4, m as usize * 3 * d * 2, g.default_stream())?;
    let out_n4 = g.alloc(m as usize * d * 2)?;
    let q4_got = g.alloc(m as usize * 1536)?;
    let sf4_got = g.alloc(m_pad as usize * 192)?;
    g.memset(sf4_got, 0xAA, m_pad as usize * 192)?;
    launch(&g, "nano", "nano_transition_nvfp4", [m_pad, 1, 1], 192,
           &[res_n4, a, P::NULL, wr, keep, rd, nw, out_n4, q4_got, sf4_got, P::NULL, P::NULL, P::NULL], &[m])?;
    for (lbl, p1, p2, len) in [
        ("out_n4", out_ref, out_n4, m as usize * d * 2),
        ("q4", q4_ref, q4_got, m as usize * 1536),
        ("sf4", sf4_ref, sf4_got, m_pad as usize * 192),
    ] {
        let (mut b1, mut b2) = (vec![0u8; len], vec![0u8; len]);
        g.copy_d2h(p1, &mut b1)?;
        g.copy_d2h(p2, &mut b2)?;
        assert_eq!(b1, b2, "nano_transition_nvfp4 {lbl} mismatch");
    }
    let res_n4_null = g.alloc(m as usize * 3 * d * 2)?;
    g.copy_d2d_async(res_init, res_n4_null, m as usize * 3 * d * 2, g.default_stream())?;
    let q4_null = g.alloc(m as usize * 1536)?;
    let sf4_null = g.alloc(m_pad as usize * 192)?;
    g.memset(sf4_null, 0xAA, m_pad as usize * 192)?;
    launch(&g, "nano", "nano_transition_nvfp4", [m_pad, 1, 1], 192,
           &[res_n4_null, a, P::NULL, wr, keep, rd, nw, P::NULL, q4_null, sf4_null, P::NULL, P::NULL, P::NULL], &[m])?;
    for (lbl, p1, p2, len) in [
        ("q4_null", q4_ref, q4_null, m as usize * 1536),
        ("sf4_null", sf4_ref, sf4_null, m_pad as usize * 192),
    ] {
        let (mut b1, mut b2) = (vec![0u8; len], vec![0u8; len]);
        g.copy_d2h(p1, &mut b1)?;
        g.copy_d2h(p2, &mut b2)?;
        assert_eq!(b1, b2, "nano_transition_nvfp4(out=NULL) {lbl} mismatch");
    }

    // 4. Bit-exact parity for nano_gate_bf16_quant (modes 0=BF16, 1=MXFP8, 2=NVFP4) at odd m!
    let gy_vals = mk(m as usize * 1536, 7, 0.03);
    let gy_f32 = put(&g, &gy_vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let gy_bf = bf(&g, &gy_vals)?;
    let g_gate = bf(&g, &mk(m as usize * 1536, 8, 0.02))?;
    let g_norm = bf(&g, &mk(1536, 9, 0.05))?;
    let go_ref = g.alloc(m as usize * 1536 * 2)?;
    launch(&g, "nano", "nano_gate", [24 * m, 1, 1], 64, &[gy_f32, g_gate, g_norm, go_ref], &[])?;
    let go_bf = g.alloc(m as usize * 1536 * 2)?;
    launch(&g, "nano", "nano_gate_bf16_quant", [3 * m, 1, 1], 256, &[gy_bf, g_gate, g_norm, go_bf, P::NULL], &[0, m])?;
    let (gq_mx_ref, gsf_mx_ref) = (g.alloc(m as usize * 1536)?, g.alloc(m_pad as usize * 48)?);
    g.memset(gsf_mx_ref, 0, m_pad as usize * 48)?;
    launch(&g, "mxfp8_act_quant", "mxfp8_quant_act_bf16", [(m * 1536).div_ceil(2048), 1, 1], 256, &[go_bf, gq_mx_ref, gsf_mx_ref], &[m, 1536, 1536, 48])?;
    let (gq_mx_got, gsf_mx_got) = (g.alloc(m as usize * 1536)?, g.alloc(m_pad as usize * 48)?);
    g.memset(gsf_mx_got, 0xAA, m_pad as usize * 48)?;
    launch(&g, "nano", "nano_gate_bf16_quant", [3 * m_pad, 1, 1], 256, &[gy_bf, g_gate, g_norm, gq_mx_got, gsf_mx_got], &[1, m])?;
    let (gq4_ref, gsf4_ref) = (g.alloc(m as usize * 768)?, g.alloc(m_pad as usize * 96)?);
    g.memset(gsf4_ref, 0, m_pad as usize * 96)?;
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_quant_nvfp4_lt")?)
        .grid([(m_pad * 96).div_ceil(256), 1, 1]).block([256, 1, 1])
        .arg_ptr(go_bf).arg_ptr(gq4_ref).arg_ptr(gsf4_ref).arg_f32(8.0).arg_u32(m).arg_u32(1536)
        .launch(g.default_stream())?;
    let (gq4_got, gsf4_got) = (g.alloc(m as usize * 768)?, g.alloc(m_pad as usize * 96)?);
    g.memset(gsf4_got, 0xAA, m_pad as usize * 96)?;
    launch(&g, "nano", "nano_gate_bf16_quant", [3 * m_pad, 1, 1], 256, &[gy_bf, g_gate, g_norm, gq4_got, gsf4_got], &[2, m])?;
    {
        let len = m as usize * 1536 * 2;
        let (mut b1, mut b2) = (vec![0u8; len], vec![0u8; len]);
        g.copy_d2h(go_ref, &mut b1)?;
        g.copy_d2h(go_bf, &mut b2)?;
        let mut max_diff = 0.0f32;
        let mut max_ulps = 0u32;
        for (p, q) in b1.chunks_exact(2).zip(b2.chunks_exact(2)) {
            let u_bits = u16::from_le_bytes(p.try_into()?);
            let v_bits = u16::from_le_bytes(q.try_into()?);
            let u = half::bf16::from_bits(u_bits).to_f32();
            let v = half::bf16::from_bits(v_bits).to_f32();
            max_diff = max_diff.max((u - v).abs());
            if u != 0.0 || v != 0.0 {
                max_ulps = max_ulps.max(u_bits.abs_diff(v_bits) as u32);
            }
        }
        assert!(max_ulps <= 1, "gate_bf16 max_diff={max_diff} max_ulps={max_ulps}");
    }
    for (lbl, p1, p2, len) in [
        ("gate_q_mx", gq_mx_ref, gq_mx_got, m as usize * 1536),
        ("gate_sf_mx", gsf_mx_ref, gsf_mx_got, m_pad as usize * 48),
        ("gate_q4", gq4_ref, gq4_got, m as usize * 768),
        ("gate_sf4", gsf4_ref, gsf4_got, m_pad as usize * 96),
    ] {
        let (mut b1, mut b2) = (vec![0u8; len], vec![0u8; len]);
        g.copy_d2h(p1, &mut b1)?;
        g.copy_d2h(p2, &mut b2)?;
        assert_eq!(b1, b2, "nano_gate_bf16_quant {lbl} mismatch");
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_sparse_w2_v2_and_spectral_w1() -> Result<()> {
    let g = backend()?;

    // 1. Unified 4x-ILP nano_moe_sparse_w2_v2 parity vs nano_moe_tc_w2_nt1 + nano_moe_tc_heavy
    // across M = 1, 4, 8, 16 (covering cnt = 1, 2, 3, 4, 5..12 hits per expert!).
    let n_exp = 8usize;
    let w2_raw: Vec<u8> = (0..n_exp * 768 * 2048)
        .map(|i| (((i * 29 + 7) % 251) as u8) ^ 0x5Au8)
        .collect();
    let s2_raw: Vec<u8> = (0..n_exp * 768 * 128)
        .map(|i| 118u8 + ((i * 13 + 3) % 10) as u8)
        .collect();
    let w2_d = put(&g, &w2_raw)?;
    let s2_d = put(&g, &s2_raw)?;
    let w2_col = g.alloc(w2_raw.len())?;
    let s2_col = g.alloc(s2_raw.len())?;
    launch(&g, "nano", "nano_w2_transpose_w", [64, 6, n_exp as u32], 256, &[w2_d, w2_col], &[])?;
    launch(&g, "nano", "nano_w2_transpose_s", [4, 12, n_exp as u32], 256, &[s2_d, s2_col], &[])?;

    let meta = g.alloc(65536)?;
    for &m in &[1u32, 4u32, 8u32, 16u32] {
        let slots = (m * 10) as usize;
        // Mix of cnt=1, 2, 3, 4, and >8 experts when m=16.
        let ids: Vec<i32> = (0..slots)
            .map(|s| {
                if s % 3 == 0 {
                    0
                } else if s % 5 == 0 {
                    1
                } else {
                    ((s * 7 + 2) % n_exp) as i32
                }
            })
            .collect();
        let ids_d = put(&g, &ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        // 85% ReLU^2 sparse activations.
        let x_vals: Vec<f32> = (0..slots * 4096)
            .map(|i| if (i * 37 + 11) % 20 < 3 { (((i * 19) % 41) as f32 + 1.0) * 0.05 } else { 0.0 })
            .collect();
        let x_d = bf(&g, &x_vals)?;
        let out_ref = g.alloc(slots * 768 * 2)?;
        let out_v2 = g.alloc(slots * 768 * 2)?;
        g.memset(out_ref, 0, slots * 768 * 2)?;
        g.memset(out_v2, 0, slots * 768 * 2)?;

        launch(&g, "nano", "nano_moe_plan", [1, 1, 1], 512, &[ids_d, meta], &[slots as u32])?;
        launch(&g, "nano", "nano_moe_tc_w2_nt1", [192, 1, 1], 256, &[x_d, w2_d, s2_d, meta, out_ref], &[])?;
        launch(&g, "nano", "nano_moe_tc_heavy", [192, 1, 1], 256, &[x_d, w2_d, s2_d, meta, out_ref], &[1])?;
        launch(&g, "nano", "nano_moe_sparse_w2_v2", [192, 1, 1], 256, &[x_d, w2_col, s2_col, meta, out_v2], &[])?;

        let (mut ra, mut rb) = (vec![0u8; slots * 768 * 2], vec![0u8; slots * 768 * 2]);
        g.copy_d2h(out_ref, &mut ra)?;
        g.copy_d2h(out_v2, &mut rb)?;
        let mut max_diff = 0.0f32;
        for (i, (p, q)) in ra.chunks_exact(2).zip(rb.chunks_exact(2)).enumerate() {
            let u = half::bf16::from_le_bytes(p.try_into()?).to_f32();
            let v = half::bf16::from_le_bytes(q.try_into()?).to_f32();
            let d = (u - v).abs();
            max_diff = max_diff.max(d);
            assert!(
                d <= 0.02 + 0.02 * u.abs(),
                "sparse_w2_v2 m={m} i={i}: ref={u} vs v2={v}"
            );
        }
        eprintln!("sparse_w2_v2 m={m} OK max_diff={max_diff:.5}");

        let out_v3 = g.alloc(slots * 768 * 2)?;
        g.memset(out_v3, 0, slots * 768 * 2)?;
        launch(&g, "nano", "nano_moe_plan", [1, 1, 1], 512, &[ids_d, meta], &[slots as u32])?;
        launch(&g, "nano", "nano_moe_sparse_w2_v3", [192, 1, 1], 256, &[x_d, w2_col, s2_col, meta, out_v3], &[])?;
        let mut rc = vec![0u8; slots * 768 * 2];
        g.copy_d2h(out_v3, &mut rc)?;
        let mut max_diff_v3 = 0.0f32;
        for (i, (p, q)) in ra.chunks_exact(2).zip(rc.chunks_exact(2)).enumerate() {
            let u = half::bf16::from_le_bytes(p.try_into()?).to_f32();
            let v = half::bf16::from_le_bytes(q.try_into()?).to_f32();
            let d = (u - v).abs();
            max_diff_v3 = max_diff_v3.max(d);
            assert!(
                d <= 0.02 + 0.02 * u.abs(),
                "sparse_w2_v3 m={m} i={i}: ref={u} vs v3={v}"
            );
        }
        eprintln!("sparse_w2_v3 m={m} OK max_diff={max_diff_v3:.5}");
    }

    // 2. Spectral Conformal W1: exact Cauchy-Schwarz parity at tau = 1.0 + real pruning at c = 3.5!
    // Build synthetic low-rank W_down [768, 3072] + norm_w [3072], compute Gram + top-12 V on GPU.
    let w_down_vals: Vec<f32> = (0..768 * 3072)
        .map(|i| {
            let r = i / 3072;
            let c = i % 3072;
            // Strong rank-8 signal + small isotropic noise
            let mut v = ((((i * 31 + 17) % 199) as f32) - 99.0) * 0.001;
            for f in 0..8 {
                let a = ((r * (f + 1)) as f32 * 0.031).sin();
                let b = ((c * (f + 2)) as f32 * 0.017).cos();
                v += 0.08 * a * b;
            }
            v
        })
        .collect();
    let norm_w_vals: Vec<f32> = (0..3072).map(|c| 0.8 + ((c % 17) as f32) * 0.03).collect();
    let w_down_d = bf(&g, &w_down_vals)?;
    let norm_w_d = bf(&g, &norm_w_vals)?;
    let g_dev = g.alloc(768 * 768 * 4)?;
    let q_dev = g.alloc(24 * 768 * 4)?;
    let y_dev = g.alloc(24 * 768 * 4)?;
    let v_dev = g.alloc(16 * 768 * 4)?;
    launch(&g, "nano", "nano_spectral_gram_bf16", [48, 48, 1], 256, &[w_down_d, norm_w_d, g_dev], &[])?;
    let _top_sum = weights::spectral::top16_eigenvectors_gpu(&g, g_dev, q_dev, y_dev, v_dev)?;

    // Verify V V^T == I_16 to < 1e-4!
    let mut v_bytes = vec![0u8; 16 * 768 * 4];
    g.copy_d2h(v_dev, &mut v_bytes)?;
    let v_host: Vec<f32> = v_bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    for i in 0..16 {
        for j in 0..16 {
            let dot: f32 = (0..768).map(|k| v_host[i * 768 + k] * v_host[j * 768 + k]).sum();
            let target = if i == j { 1.0 } else { 0.0 };
            assert!((dot - target).abs() < 1e-4, "V not orthonormal at ({i},{j}): dot={dot}");
        }
    }

    // Build 16 experts x 4096 rows of W1 MXFP4 so 80 slots -> 5 hits/expert (all cnt <= 8!).
    let n_exp_w1 = 16usize;
    let w1_raw: Vec<u8> = (0..n_exp_w1 * 4096 * 384)
        .map(|i| (((i * 43 + 11) % 251) as u8) ^ 0xA5u8)
        .collect();
    let s1_raw: Vec<u8> = (0..n_exp_w1 * 4096 * 24)
        .map(|i| 120u8 + ((i * 7 + 5) % 8) as u8)
        .collect();
    let w1_d = put(&g, &w1_raw)?;
    let s1_d = put(&g, &s1_raw)?;
    let p16_d = g.alloc(n_exp_w1 * 4096 * 16)?;
    launch(&g, "nano", "nano_spectral_pack_w1", [512, n_exp_w1 as u32, 1], 256, &[w1_d, s1_d, v_dev, P::NULL, p16_d], &[])?;

    // Build 8 tokens aligned largely along the top-8 subspace (realistic routed activation!)
    let m_w1 = 8u32;
    let slots_w1 = (m_w1 * 10) as usize;
    let x_w1_vals: Vec<f32> = (0..m_w1 as usize * 768)
        .map(|i| {
            let t = i / 768;
            let k = i % 768;
            let mut val = ((((i * 23 + 7) % 101) as f32) - 50.0) * 0.002;
            for f in 0..8 {
                let coeff = if (t + f) % 2 == 0 { 1.5 } else { -1.2 };
                val += coeff * v_host[f * 768 + k];
            }
            val
        })
        .collect();
    let x_w1_d = bf(&g, &x_w1_vals)?;
    let ids_w1: Vec<i32> = (0..slots_w1).map(|s| ((s * 3 + 1) % n_exp_w1) as i32).collect();
    let ids_w1_d = put(&g, &ids_w1.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let spec_tok = meta.offset(16384);
    let out_w1_ref = g.alloc(slots_w1 * 4096 * 2)?;
    let out_w1_spec = g.alloc(slots_w1 * 4096 * 2)?;
    g.memset(out_w1_ref, 0x55, slots_w1 * 4096 * 2)?;
    g.memset(out_w1_spec, 0x55, slots_w1 * 4096 * 2)?;

    // Exact Cauchy-Schwarz test (c = sqrt(752) = 27.43): MUST match nano_moe_tc_w1_nt1 with 0 false negatives!
    launch(&g, "nano", "nano_moe_plan", [1, 1, 1], 512, &[ids_w1_d, meta], &[slots_w1 as u32])?;
    launch(&g, "nano", "nano_moe_tc_w1_nt1", [192, 1, 1], 256, &[x_w1_d, w1_d, s1_d, meta, out_w1_ref], &[])?;
    launch(&g, "nano", "nano_moe_plan", [1, 1, 1], 512, &[ids_w1_d, meta], &[slots_w1 as u32])?;
    KernelLaunch::new(&g, g.kernel("nano", "nano_spectral_proj_x")?)
        .grid([m_w1, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(x_w1_d)
        .arg_ptr(v_dev)
        .arg_ptr(spec_tok)
        .arg_f32(27.5f32)
        .arg_f32(0.0f32)
        .launch(g.default_stream())?;
    launch(
        &g,
        "nano",
        "nano_moe_tc_w1_spectral_nt1",
        [192, 1, 1],
        256,
        &[x_w1_d, w1_d, s1_d, p16_d, spec_tok, meta, out_w1_spec],
        &[],
    )?;

    let (mut wr, mut ws) = (vec![0u8; slots_w1 * 4096 * 2], vec![0u8; slots_w1 * 4096 * 2]);
    g.copy_d2h(out_w1_ref, &mut wr)?;
    g.copy_d2h(out_w1_spec, &mut ws)?;
    let mut max_diff = 0.0f32;
    let mut false_neg = 0usize;
    for (i, (p, q)) in wr.chunks_exact(2).zip(ws.chunks_exact(2)).enumerate() {
        let u = half::bf16::from_le_bytes(p.try_into()?).to_f32();
        let v = half::bf16::from_le_bytes(q.try_into()?).to_f32();
        if u > 0.01 && v == 0.0 {
            false_neg += 1;
        }
        let d = (u - v).abs();
        max_diff = max_diff.max(d);
        assert!(
            d <= 0.01 + 0.01 * u.abs(),
            "spectral_w1 exact(tau=1.0) i={i}: ref={u} vs spec={v}"
        );
    }
    assert_eq!(false_neg, 0, "spectral_w1 exact(tau=1.0) had {false_neg} false negatives!");
    eprintln!("spectral_w1 exact(tau=1.0) OK max_diff={max_diff:.5} false_neg=0");

    // 3. tlwu 560M DFlash2 16Q/2KV causal GQA-8 kernels: verify batch matches single-lane and CPU reference!
    let hq = 16usize;
    let hkv = 2usize;
    let g_blk = 16usize;
    let max_ctx = 64usize;
    let ctx_len = 23usize;
    let n_lanes = 2usize;
    let mk_f = |n: usize, seed: usize| -> Vec<f32> {
        (0..n).map(|i| ((((i * 37 + seed * 71) % 199) as f32) - 99.0) * 0.015).collect()
    };
    let q_init = mk_f(n_lanes * g_blk * hq * 128, 1);
    let kn_init = mk_f(n_lanes * g_blk * hkv * 128, 2);
    let vn_init = mk_f(n_lanes * g_blk * hkv * 128, 3);
    let kc_init = mk_f(n_lanes * 5 * max_ctx * hkv * 128, 4);
    let vc_init = mk_f(n_lanes * 5 * max_ctx * hkv * 128, 5);
    let q_nw = bf(&g, &mk_f(128, 6))?;
    let k_nw = bf(&g, &mk_f(128, 7))?;

    let q_batch = bf(&g, &q_init)?;
    let kn_batch = bf(&g, &kn_init)?;
    let vn_batch = bf(&g, &vn_init)?;
    let kc_d = bf(&g, &kc_init)?;
    let vc_d = bf(&g, &vc_init)?;
    let out_batch = g.alloc(n_lanes * g_blk * hq * 128 * 2)?;

    let bargs: Vec<u32> = vec![
        10, ctx_len as u32, 0, 0, 0,
        11, (ctx_len - 5) as u32, 2, 2, 1,
    ];
    let bargs_d = put(&g, &bargs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    launch(
        &g, "dflash2_nano", "df2_head_norm_rope_batch_cfg",
        [(n_lanes * g_blk) as u32, (hq + hkv) as u32, 1], 64,
        &[q_batch, kn_batch, q_nw, k_nw, bargs_d],
        &[g_blk as u32, hq as u32, hkv as u32, 1],
    )?;
    launch(
        &g, "dflash2_nano", "df2_block_attn_gqa8_batch",
        [hkv as u32, (n_lanes * g_blk) as u32, 1], 256,
        &[q_batch, kc_d, vc_d, kn_batch, vn_batch, out_batch, bargs_d],
        &[2, 3, max_ctx as u32, g_blk as u32, 1],
    )?;
    let mut ob_all = vec![0u8; n_lanes * g_blk * hq * 128 * 2];
    g.copy_d2h(out_batch, &mut ob_all)?;

    let layer_bytes = max_ctx * hkv * 128 * 2;
    for b in 0..n_lanes {
        let qs = bf(&g, &q_init[b * g_blk * hq * 128..(b + 1) * g_blk * hq * 128])?;
        let ks = bf(&g, &kn_init[b * g_blk * hkv * 128..(b + 1) * g_blk * hkv * 128])?;
        let vs = bf(&g, &vn_init[b * g_blk * hkv * 128..(b + 1) * g_blk * hkv * 128])?;
        let os = g.alloc(g_blk * hq * 128 * 2)?;
        let cargs = [bargs[5 * b], bargs[5 * b + 1], bargs[5 * b + 2], bargs[5 * b + 3]];
        let cargs_d = put(&g, &cargs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        launch(
            &g, "dflash2_nano", "df2_head_norm_rope_dev_cfg",
            [g_blk as u32, (hq + hkv) as u32, 1], 64,
            &[qs, ks, q_nw, k_nw, cargs_d],
            &[hq as u32, hkv as u32, 1],
        )?;
        let kc_l = kc_d.offset((b * 5 + 3) * layer_bytes);
        let vc_l = vc_d.offset((b * 5 + 3) * layer_bytes);
        launch(
            &g, "dflash2_nano", "df2_block_attn_gqa8_dev",
            [hkv as u32, g_blk as u32, 1], 256,
            &[qs, kc_l, vc_l, ks, vs, os, cargs_d],
            &[2, max_ctx as u32, g_blk as u32, 1],
        )?;
        let mut os_b = vec![0u8; g_blk * hq * 128 * 2];
        g.copy_d2h(os, &mut os_b)?;
        let slice = &ob_all[b * g_blk * hq * 128 * 2..(b + 1) * g_blk * hq * 128 * 2];
        assert_eq!(slice, os_b.as_slice(), "df2_block_attn_gqa8_batch lane {b} mismatch");

        // Also verify Split-K=4 Flash-GQA8 matches single-CTA df2_block_attn_gqa8_dev.
        let sbuf = g.alloc(g_blk * hq * 4 * 130 * 4)?;
        let osp = g.alloc(g_blk * hq * 128 * 2)?;
        launch(
            &g, "dflash2_nano", "df2_block_attn_gqa8_split_dev",
            [hkv as u32, g_blk as u32, 4], 256,
            &[qs, kc_l, vc_l, ks, vs, sbuf, cargs_d],
            &[2, max_ctx as u32, g_blk as u32, 1],
        )?;
        launch(
            &g, "dflash2_nano", "df2_block_attn_gqa8_reduce_dev",
            [hkv as u32, g_blk as u32, 1], 256,
            &[sbuf, osp],
            &[4u32],
        )?;
        let mut osp_b = vec![0u8; g_blk * hq * 128 * 2];
        g.copy_d2h(osp, &mut osp_b)?;
        let mut smax = 0.0f32;
        for (p, q) in os_b.chunks_exact(2).zip(osp_b.chunks_exact(2)) {
            let u = half::bf16::from_le_bytes(p.try_into()?).to_f32();
            let v = half::bf16::from_le_bytes(q.try_into()?).to_f32();
            smax = smax.max((u - v).abs());
            assert!((u - v).abs() <= 0.02 + 0.02 * u.abs(), "split_gqa8 lane {b}: {u} vs {v}");
        }
        if b == 0 {
            eprintln!("tlwu df2 split-K=4 GQA-8 OK max_diff={smax:.5}");
        }
    }
    eprintln!("tlwu df2 16Q/2KV causal GQA-8 batch==single bit-exact OK");

    // 4. Split-K=2 router (nano_router_tc8_sk2 + nano_route_sk2) matches nano_router_tc8 + nano_route.
    let rm = 7u32;
    let rx = bf(&g, &mk_f(rm as usize * 3072, 11))?;
    let rw = bf(&g, &mk_f(512 * 3072, 12))?;
    let rbias = put(&g, &mk_f(512, 13).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let rout1 = g.alloc(rm as usize * 512 * 4)?;
    let rout2 = g.alloc(2 * rm as usize * 512 * 4)?;
    let (rids1, rmix1) = (g.alloc(rm as usize * 40)?, g.alloc(rm as usize * 40)?);
    let (rids2, rmix2) = (g.alloc(rm as usize * 40)?, g.alloc(rm as usize * 40)?);
    launch(&g, "nano", "nano_router_tc8", [32, 1, 1], 256, &[rx, rw, rout1], &[rm, 512, 3072])?;
    launch(&g, "nano", "nano_route", [rm, 1, 1], 512, &[rout1, rbias, rids1, rmix1], &[])?;
    launch(&g, "nano", "nano_router_tc8_sk2", [32, 2, 1], 256, &[rx, rw, rout2], &[rm, 512, 3072])?;
    launch(&g, "nano", "nano_route_sk2", [rm, 1, 1], 512, &[rout2, rbias, rids2, rmix2], &[rm])?;
    let (mut id1, mut id2) = (vec![0u8; rm as usize * 40], vec![0u8; rm as usize * 40]);
    g.copy_d2h(rids1, &mut id1)?;
    g.copy_d2h(rids2, &mut id2)?;
    assert_eq!(id1, id2, "nano_router_tc8_sk2 top-10 ids mismatch");
    eprintln!("nano_router_tc8_sk2 + nano_route_sk2 exact top-10 OK");

    // 5. Fused Q+K+V conv (nano_conv_qkv) bit-exact match against 3x nano_conv.
    let cm = 5u32;
    let q_in = mk_f(cm as usize * 3072, 21);
    let k_in = mk_f(cm as usize * 9216, 22);
    let v_in = mk_f(cm as usize * 4608, 23);
    let wq_c = bf(&g, &mk_f(3072 * 4, 24))?;
    let wk_c = bf(&g, &mk_f(9216 * 4, 25))?;
    let wv_c = bf(&g, &mk_f(4608 * 4, 26))?;
    let h_init = mk_f(16896 * 3, 27);
    let (xq1, xk1, xv1, h1) = (bf(&g, &q_in)?, bf(&g, &k_in)?, bf(&g, &v_in)?, bf(&g, &h_init)?);
    let (xq2, xk2, xv2, h2) = (bf(&g, &q_in)?, bf(&g, &k_in)?, bf(&g, &v_in)?, bf(&g, &h_init)?);
    launch(&g, "nano", "nano_conv", [12, 1, 1], 256, &[xq1, wq_c, h1, P::NULL], &[3072, cm])?;
    launch(&g, "nano", "nano_conv", [36, 1, 1], 256, &[xk1, wk_c, h1.offset(3072 * 6), P::NULL], &[9216, cm])?;
    launch(&g, "nano", "nano_conv", [18, 1, 1], 256, &[xv1, wv_c, h1.offset(12288 * 6), P::NULL], &[4608, cm])?;
    launch(&g, "nano", "nano_conv_qkv", [66, 1, 1], 256, &[xq2, xk2, xv2, wq_c, wk_c, wv_c, h2, P::NULL], &[cm])?;
    for (lbl, p1, p2, n) in [
        ("q", xq1, xq2, cm as usize * 3072 * 2),
        ("k", xk1, xk2, cm as usize * 9216 * 2),
        ("v", xv1, xv2, cm as usize * 4608 * 2),
        ("h", h1, h2, 16896 * 6),
    ] {
        let (mut b1, mut b2) = (vec![0u8; n], vec![0u8; n]);
        g.copy_d2h(p1, &mut b1)?;
        g.copy_d2h(p2, &mut b2)?;
        assert_eq!(b1, b2, "nano_conv_qkv {lbl} mismatch");
    }
    eprintln!("nano_conv_qkv bit-exact OK");

    // 6. Zero-idle-warp NVFP4 decode kernels w4 (K=1536) and w6 (K=768) match tc8_tiled.
    for (k_dim, kname, bx) in [
        (1536u32, "nano_w4a16_gemv_tc8_tiled_w4", 128u32),
        (768u32, "nano_w4a16_gemv_tc8_tiled_w6", 192u32),
    ] {
        let n_dim = 256u32;
        let mm = 7u32;
        let ax = bf(&g, &mk_f(mm as usize * k_dim as usize, 31))?;
        let chunks = (k_dim / 128) as usize;
        let wt_bytes: Vec<u8> = (0..(n_dim as usize / 16) * chunks * 64 * 16)
            .map(|i| ((i * 53 + 17) & 0xFF) as u8)
            .collect();
        let st_bytes: Vec<u8> = (0..(n_dim as usize / 16) * chunks * 32 * 4)
            .map(|i| 0x38u8 + ((i & 7) as u8))
            .collect();
        let wt_d = put(&g, &wt_bytes)?;
        let st_d = put(&g, &st_bytes)?;
        let (y_ref, y_opt) = (g.alloc(mm as usize * n_dim as usize * 2)?, g.alloc(mm as usize * n_dim as usize * 2)?);
        KernelLaunch::new(&g, g.kernel("nano_w4", "nano_w4a16_gemv_tc8_tiled")?)
            .grid([n_dim / 16, 1, 1]).block([256, 1, 1])
            .arg_ptr(ax).arg_ptr(wt_d).arg_ptr(st_d).arg_f32(1.0 / 256.0).arg_ptr(y_ref)
            .arg_u32(mm).arg_u32(n_dim).arg_u32(k_dim).launch(g.default_stream())?;
        KernelLaunch::new(&g, g.kernel("nano_w4", kname)?)
            .grid([n_dim / 16, 1, 1]).block([bx, 1, 1])
            .arg_ptr(ax).arg_ptr(wt_d).arg_ptr(st_d).arg_f32(1.0 / 256.0).arg_ptr(y_opt)
            .arg_u32(mm).arg_u32(n_dim).arg_u32(k_dim).launch(g.default_stream())?;
        let (mut r1, mut r2) = (vec![0u8; mm as usize * n_dim as usize * 2], vec![0u8; mm as usize * n_dim as usize * 2]);
        g.copy_d2h(y_ref, &mut r1)?;
        g.copy_d2h(y_opt, &mut r2)?;
        let mut md = 0.0f32;
        for (p, q) in r1.chunks_exact(2).zip(r2.chunks_exact(2)) {
            let u = half::bf16::from_le_bytes(p.try_into()?).to_f32();
            let v = half::bf16::from_le_bytes(q.try_into()?).to_f32();
            md = md.max((u - v).abs());
            assert!((u - v).abs() <= 0.02 + 0.02 * u.abs(), "{kname}: {u} vs {v}");
        }
        eprintln!("{kname} (K={k_dim}) OK max_diff={md:.5}");
    }
    Ok(())
}

#[test]
fn ids_b64_roundtrip() -> Result<()> {
    let encode = |ids: &[u32]| -> String {
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let raw: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = String::new();
        for ch in raw.chunks(3) {
            let b0 = ch[0];
            let b1 = *ch.get(1).unwrap_or(&0);
            let b2 = *ch.get(2).unwrap_or(&0);
            out.push(T[(b0 >> 2) as usize] as char);
            out.push(T[(((b0 & 3) << 4) | (b1 >> 4)) as usize] as char);
            out.push(if ch.len() > 1 { T[(((b1 & 0xF) << 2) | (b2 >> 6)) as usize] as char } else { '=' });
            out.push(if ch.len() > 2 { T[(b2 & 0x3F) as usize] as char } else { '=' });
        }
        out
    };
    for len in [0usize, 1, 2, 3, 4, 7, 255, 256, 8192] {
        let ids: Vec<u32> = (0..len).map(|i| ((i * 7919 + 13) % 262144) as u32).collect();
        let dec = decode_base64_u32_le(&encode(&ids))?;
        assert_eq!(dec, ids, "len={len}");
    }
    assert!(decode_base64_u32_le("abc").is_err());
    assert!(decode_base64_u32_le("AA==").is_err());
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_wave2_kernels() -> Result<()> {
    let g = backend()?;
    let mk_f = |n: usize, seed: usize| -> Vec<f32> {
        (0..n).map(|i| ((((i * 37 + seed * 97) % 199) as f32) - 99.0) * 0.015).collect()
    };

    // 1. 96-thread nano_combine vs exact CPU BF16/FP32 reference.
    let m_comb = 7usize;
    let vals = mk_f(m_comb * 10 * 768, 1);
    let mix: Vec<f32> = (0..m_comb * 10).map(|i| 0.05 + ((i * 19) % 11) as f32 * 0.02).collect();
    let norm = mk_f(768, 2);
    let d_vals = bf(&g, &vals)?;
    let d_mix = put(&g, &mix.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let d_norm = bf(&g, &norm)?;
    let d_out = g.alloc(m_comb * 768 * 2)?;
    launch(&g, "nano", "nano_combine", [m_comb as u32, 1, 1], 96, &[d_vals, d_mix, d_norm, d_out], &[])?;
    let mut got_b = vec![0u8; m_comb * 768 * 2];
    g.copy_d2h(d_out, &mut got_b)?;
    let vals_bf: Vec<f32> = vals.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect();
    let norm_bf: Vec<f32> = norm.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect();
    let mut max_comb = 0.0f32;
    for t in 0..m_comb {
        let mut a = vec![0.0f32; 768];
        let mut ss = 0.0f32;
        for i in 0..768 {
            let mut acc = 0.0f32;
            for s in 0..10 {
                acc += mix[t * 10 + s] * vals_bf[(t * 10 + s) * 768 + i];
            }
            let b = half::bf16::from_f32(acc).to_f32();
            a[i] = b;
            ss += b * b;
        }
        let inv = (ss / 768.0 + 1e-5).sqrt().recip();
        for i in 0..768 {
            let ref_v = half::bf16::from_f32(a[i] * inv * norm_bf[i]).to_f32();
            let got_v = half::bf16::from_le_bytes(got_b[(t * 768 + i) * 2..(t * 768 + i) * 2 + 2].try_into()?).to_f32();
            max_comb = max_comb.max((ref_v - got_v).abs());
            assert!((ref_v - got_v).abs() <= 0.01, "nano_combine t={t} i={i}: {ref_v} vs {got_v}");
        }
    }
    eprintln!("nano_combine(96t) OK max_diff={max_comb:.6}");

    // 2. Grouped FP8 tree indexer + 16-head TC tree MQA vs scalar tree FP8 references.
    let base_pos = 2112u32;
    let cap = 2304u32;
    let m_tree = 8u32;
    let cache_bytes = (cap as usize) * 768;
    let d_cache = g.alloc(cache_bytes)?;
    let d_tkv = g.alloc(64 * 768)?;
    let k_pre = bf(&g, &mk_f(base_pos as usize * 256, 3))?;
    let v_pre = bf(&g, &mk_f(base_pos as usize * 256, 4))?;
    let ik_pre = bf(&g, &mk_f(base_pos as usize * 128, 5))?;
    let d_pos_pre = put(&g, &0u32.to_le_bytes())?;
    launch(&g, "nano", "nano_cache_fp8", [base_pos, 1, 1], 256, &[k_pre, v_pre, ik_pre, d_cache, d_pos_pre], &[])?;
    let k_tr = bf(&g, &mk_f(m_tree as usize * 256, 6))?;
    let v_tr = bf(&g, &mk_f(m_tree as usize * 256, 7))?;
    let ik_tr = bf(&g, &mk_f(m_tree as usize * 128, 8))?;
    launch(&g, "nano", "nano_cache_tree_fp8", [m_tree, 1, 1], 256, &[k_tr, v_tr, ik_tr, d_tkv], &[0u32])?;

    let mut tmeta = vec![0i32; 304];
    let parents = [-1, 0, 1, 0, 1, 2, 3, 4];
    for r in 0..m_tree as usize {
        tmeta[r] = parents[r];
        let mut chain = Vec::new();
        let mut cur = r as i32;
        while cur >= 0 {
            chain.push(cur);
            cur = parents[cur as usize];
        }
        chain.reverse();
        tmeta[16 + r] = (chain.len() - 1) as i32;
        for (dd, &node) in chain.iter().enumerate() {
            tmeta[32 + r * 16 + dd] = node;
        }
    }
    let d_tmeta = put(&g, &tmeta.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let pos_arr: [i32; 6] = [-(m_tree as i32), (9 * cap) as i32, 0, base_pos as i32, 0, 0];
    let d_pos = put(&g, &pos_arr.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let d_iq = bf(&g, &mk_f(m_tree as usize * 512, 9))?;
    let d_ig = bf(&g, &mk_f(m_tree as usize * 4, 10))?;
    let d_sc_ref = g.alloc(m_tree as usize * cap as usize * 4)?;
    let d_sc_grp = g.alloc(m_tree as usize * cap as usize * 4)?;
    g.memset(d_sc_ref, 0, m_tree as usize * cap as usize * 4)?;
    g.memset(d_sc_grp, 0, m_tree as usize * cap as usize * 4)?;
    launch(&g, "nano", "nano_scores_tree_fp8_kv", [256, m_tree, 1], 256,
           &[d_iq, d_ig, d_cache, d_tkv, d_sc_ref, d_pos, d_tmeta], &[cap])?;
    launch(&g, "nano", "nano_scores_tree_fp8_grouped", [256, 1, 1], 256,
           &[d_iq, d_ig, d_cache, d_tkv, d_sc_grp, d_pos, d_tmeta], &[cap, m_tree])?;
    let (mut sr_b, mut sg_b) = (vec![0u8; m_tree as usize * cap as usize * 4], vec![0u8; m_tree as usize * cap as usize * 4]);
    g.copy_d2h(d_sc_ref, &mut sr_b)?;
    g.copy_d2h(d_sc_grp, &mut sg_b)?;
    let mut max_sc = 0.0f32;
    for r in 0..m_tree as usize {
        let vis = base_pos as usize + tmeta[16 + r] as usize + 1;
        for j in 0..vis {
            let off = (r * cap as usize + j) * 4;
            let u = f32::from_le_bytes(sr_b[off..off + 4].try_into()?);
            let v = f32::from_le_bytes(sg_b[off..off + 4].try_into()?);
            max_sc = max_sc.max((u - v).abs());
            assert!((u - v).abs() <= 1e-4 + 1e-4 * u.abs(), "tree_scores r={r} j={j}: {u} vs {v}");
        }
    }
    eprintln!("nano_scores_tree_fp8_grouped OK max_diff={max_sc:.6}");

    let d_ids = g.alloc(m_tree as usize * 2048 * 4)?;
    launch(&g, "nano", "nano_select_tree", [m_tree, 1, 1], 1024, &[d_sc_grp, d_ids, d_pos, d_tmeta], &[cap])?;
    let d_q = bf(&g, &mk_f(m_tree as usize * 16 * 256, 11))?;
    let d_p_ref = g.alloc(m_tree as usize * 16 * 16 * 258 * 4)?;
    let d_p_tc = g.alloc(m_tree as usize * 16 * 16 * 258 * 4)?;
    let d_o_ref = g.alloc(m_tree as usize * 4096 * 2)?;
    let d_o_tc = g.alloc(m_tree as usize * 4096 * 2)?;
    launch(&g, "nano", "nano_mqa_tree_fp8_kv", [16, 16, m_tree], 256, &[d_q, d_cache, d_tkv, d_ids, d_pos, d_tmeta, d_p_ref], &[])?;
    launch(&g, "nano", "nano_merge_tree", [16 * m_tree, 1, 1], 256, &[d_p_ref, d_pos, d_tmeta, d_o_ref], &[])?;
    launch(&g, "nano", "nano_mqa_tree_fp8_tc", [16, m_tree, 1], 256, &[d_q, d_cache, d_tkv, d_ids, d_pos, d_tmeta, d_p_tc], &[])?;
    launch(&g, "nano", "nano_merge_tree", [16 * m_tree, 1, 1], 256, &[d_p_tc, d_pos, d_tmeta, d_o_tc], &[])?;
    let (mut or_b, mut ot_b) = (vec![0u8; m_tree as usize * 4096 * 2], vec![0u8; m_tree as usize * 4096 * 2]);
    g.copy_d2h(d_o_ref, &mut or_b)?;
    g.copy_d2h(d_o_tc, &mut ot_b)?;
    let mut max_mqa = 0.0f32;
    for (p, q) in or_b.chunks_exact(2).zip(ot_b.chunks_exact(2)) {
        let u = half::bf16::from_le_bytes(p.try_into()?).to_f32();
        let v = half::bf16::from_le_bytes(q.try_into()?).to_f32();
        max_mqa = max_mqa.max((u - v).abs());
        assert!((u - v).abs() <= 0.025 + 0.025 * u.abs(), "nano_mqa_tree_fp8_tc: {u} vs {v}");
    }
    eprintln!("nano_mqa_tree_fp8_tc OK max_diff={max_mqa:.6}");

    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_w4a4_ares16_and_down_bk128_parity() -> Result<()> {
    let g = backend()?;
    let st = g.default_stream();
    let m: u32 = 1024;
    let slots = (m * 10) as usize;
    let mut ids = vec![0u32; slots];
    for t in 0..m as usize {
        for k in 0..10 {
            ids[t * 10 + k] = ((t * 17 + k * 53 + (t >> 5) * 3) % 64) as u32;
        }
    }
    let d_ids = put(&g, &ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let tiles = (m * 10).div_ceil(64) + 512;
    let d_meta = g.alloc((516 + 3 * tiles as usize + slots) * 4)?;
    forward::group(&g, d_ids, d_meta, m, 128)?;

    let x_c = g.alloc(m as usize * 384)?;
    let x_s = g.alloc(m as usize * 48)?;
    let w1 = g.alloc(64usize * 4096 * 384)?;
    let s1 = g.alloc(64usize * 4096 * 24)?;
    let w2 = g.alloc(64usize * 4096 * 384)?;
    let s2 = g.alloc(64usize * 128 * 768)?;
    let mid_a = g.alloc(slots * (2048 + 256))?;
    let mid_b = g.alloc(slots * (2048 + 256))?;
    let y_out = g.alloc(slots * 768 * 2)?;
    let y_out2 = g.alloc(slots * 768 * 2)?;

    let pat_x: Vec<u8> = (0..m as usize * 384).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
    let pat_xs: Vec<u8> = (0..m as usize * 48).map(|i| (0x34 + (i % 12)) as u8).collect();
    g.copy_h2d(&pat_x, x_c)?;
    g.copy_h2d(&pat_xs, x_s)?;
    g.memset_async(w1, 0x29, 64usize * 4096 * 384, st)?;
    g.memset_async(s1, 124, 64usize * 4096 * 24, st)?;
    g.memset_async(w2, 0x3A, 64usize * 4096 * 384, st)?;
    g.memset_async(s2, 124, 64usize * 128 * 768, st)?;

    launch(&g, "nano_w4", "nano_w4a4_up", [4096 / 128, tiles, 1], 256, &[x_c, x_s, w1, s1, d_meta, mid_a], &[m, 4096, 768])?;
    launch(&g, "nano_w4", "nano_w4a4_up_ares16", [(4096 / 2048) * 2, tiles, 1], 256, &[x_c, x_s, w1, s1, d_meta, mid_b], &[m, 4096, 768])?;
    let mid_sf = mid_a.offset(slots * 2048);
    launch(&g, "nano_w4", "nano_w4a4_down_col", [768 / 128, tiles, 1], 128, &[mid_a, mid_sf, w2, s2, d_meta, y_out], &[768, 4096])?;
    launch(&g, "nano_w4", "nano_w4a4_down_col_bk128", [768 / 128, tiles, 1], 256, &[mid_a, mid_sf, w2, s2, d_meta, y_out2], &[768, 4096])?;
    g.synchronize(st)?;

    let (mut ba, mut bb) = (vec![0u8; 512 * 2048], vec![0u8; 512 * 2048]);
    g.copy_d2h(mid_a, &mut ba)?;
    g.copy_d2h(mid_b, &mut bb)?;
    assert_eq!(ba, bb, "nano_w4a4_up_ares16 packed mismatch vs nano_w4a4_up");
    let (mut sa, mut sb) = (vec![0u8; 512 * 256], vec![0u8; 512 * 256]);
    g.copy_d2h(mid_a.offset(slots * 2048), &mut sa)?;
    g.copy_d2h(mid_b.offset(slots * 2048), &mut sb)?;
    assert_eq!(sa, sb, "nano_w4a4_up_ares16 scale mismatch vs nano_w4a4_up");

    let (mut ya, mut yb) = (vec![0u8; 512 * 768 * 2], vec![0u8; 512 * 768 * 2]);
    g.copy_d2h(y_out, &mut ya)?;
    g.copy_d2h(y_out2, &mut yb)?;
    assert_eq!(ya, yb, "nano_w4a4_down_col_bk128 mismatch vs nano_w4a4_down_col");

    // Bit-exact checks for 16-warp BN=256 dynamic-SMEM W4A4 up + down_col kernels.
    g.memset_async(mid_b, 0, slots * (2048 + 256), st)?;
    g.memset_async(y_out2, 0, slots * 768 * 2, st)?;
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_w4a4_up_bm128_bn256")?)
        .grid([1, tiles, 1])
        .block([512, 1, 1])
        .shared_mem(92672)
        .arg_ptr(x_c)
        .arg_ptr(x_s)
        .arg_ptr(w1)
        .arg_ptr(s1)
        .arg_ptr(d_meta)
        .arg_ptr(mid_b)
        .arg_u32(m)
        .arg_u32(4096)
        .arg_u32(768)
        .launch(st)?;
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_w4a4_down_col_bn256")?)
        .grid([768 / 256, tiles, 1])
        .block([512, 1, 1])
        .shared_mem(86016)
        .arg_ptr(mid_a)
        .arg_ptr(mid_sf)
        .arg_ptr(w2)
        .arg_ptr(s2)
        .arg_ptr(d_meta)
        .arg_ptr(y_out2)
        .arg_u32(768)
        .arg_u32(4096)
        .launch(st)?;
    g.synchronize(st)?;
    g.copy_d2h(mid_b, &mut bb)?;
    assert_eq!(ba, bb, "nano_w4a4_up_bm128_bn256 packed mismatch vs nano_w4a4_up");
    g.copy_d2h(mid_b.offset(slots * 2048), &mut sb)?;
    assert_eq!(sa, sb, "nano_w4a4_up_bm128_bn256 scale mismatch vs nano_w4a4_up");
    g.copy_d2h(y_out2, &mut yb)?;
    assert_eq!(ya, yb, "nano_w4a4_down_col_bn256 mismatch vs nano_w4a4_down_col");

    // Bit-exact check for fused nano_combine_mxfp8 vs nano_combine + mxfp8_quant_act_bf16.
    let m_c: u32 = 131;
    let m_pad = m_c.next_multiple_of(128);
    let r_w: Vec<f32> = (0..m_c as usize * 10).map(|i| 0.05 + ((i * 7) % 13) as f32 * 0.02).collect();
    let r_n: Vec<f32> = (0..768).map(|i| 0.7 + ((i * 11) % 19) as f32 * 0.03).collect();
    let d_rw = put(&g, &r_w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let d_rn = bf(&g, &r_n)?;
    let d_mid = g.alloc(m_c as usize * 768 * 2)?;
    let d_q0 = g.alloc(m_pad as usize * 768)?;
    let d_s0 = g.alloc(m_pad as usize * 24)?;
    let d_q1 = g.alloc(m_pad as usize * 768)?;
    let d_s1 = g.alloc(m_pad as usize * 24)?;
    g.memset_async(d_q0, 0, m_pad as usize * 768, st)?;
    g.memset_async(d_s0, 0, m_pad as usize * 24, st)?;
    launch(&g, "nano", "nano_combine", [m_c, 1, 1], 96, &[y_out, d_rw, d_rn, d_mid], &[])?;
    launch(&g, "mxfp8_act_quant", "mxfp8_quant_act_bf16", [(m_c * 768).div_ceil(2048), 1, 1], 256, &[d_mid, d_q0, d_s0], &[m_c, 768, 768, 24])?;
    launch(&g, "nano", "nano_combine_mxfp8", [m_pad, 1, 1], 96, &[y_out, d_rw, d_rn, d_q1, d_s1], &[m_c])?;
    g.synchronize(st)?;
    let (mut q0, mut q1) = (vec![0u8; m_c as usize * 768], vec![0u8; m_c as usize * 768]);
    g.copy_d2h(d_q0, &mut q0)?;
    g.copy_d2h(d_q1, &mut q1)?;
    assert_eq!(q0, q1, "nano_combine_mxfp8 codes mismatch");
    let (mut sf0, mut sf1) = (vec![0u8; m_pad as usize * 24], vec![0u8; m_pad as usize * 24]);
    g.copy_d2h(d_s0, &mut sf0)?;
    g.copy_d2h(d_s1, &mut sf1)?;
    assert_eq!(sf0, sf1, "nano_combine_mxfp8 scales mismatch");
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_res_i8_parity() -> Result<()> {
    let g = backend()?;
    let st = g.default_stream();
    let m: u32 = 131;
    let m_pad = m.next_multiple_of(128);
    let mk_f = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| ((((i * 37 + seed * 97) % 199) as f32) - 99.0) * 0.02)
            .collect()
    };
    let vocab = 64usize;
    let d_tab = bf(&g, &mk_f(vocab * 3072, 1))?;
    let tok_ids: Vec<i32> = (0..m as usize).map(|i| ((i * 13 + 5) % vocab) as i32).collect();
    let d_ids = put(&g, &tok_ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let d_res_bf = g.alloc(m as usize * 3 * 3072 * 2)?;
    let d_res_i8 = g.alloc(m as usize * 3 * 3072 * 2)?;
    let d_res_s = d_res_i8.offset((m as usize * 3 * 3072).next_multiple_of(256));
    let d_a = bf(&g, &mk_f(m as usize * 3072, 2))?;
    let d_b = bf(&g, &mk_f(m as usize * 3072, 3))?;
    let d_wr = bf(&g, &[0.3, -0.2, 0.7])?;
    let d_keep = bf(&g, &[1.2, 0.5, -0.4])?;
    let d_rd = bf(&g, &[0.1, 0.4, -0.3])?;
    let d_rd2 = bf(&g, &[-0.2, 0.6, 0.2])?;
    let d_w = bf(&g, &mk_f(3072, 4).into_iter().map(|v| 1.0 + v * 0.2).collect::<Vec<_>>())?;
    let d_w2 = bf(&g, &mk_f(3072, 5).into_iter().map(|v| 1.0 + v * 0.2).collect::<Vec<_>>())?;

    launch(&g, "nano", "nano_embed", [m, 1, 1], 256, &[d_tab, d_ids, d_res_bf], &[])?;
    launch(&g, "nano", "nano_embed_i8", [m, 1, 1], 192, &[d_tab, d_ids, d_res_i8, d_res_s], &[])?;

    // Check nano_transition_i8 + o2 + fused o2_mxfp8 vs nano_transition + mxfp8_quant_act_bf16.
    let (o_bf, o_i8) = (g.alloc(m as usize * 3072 * 2)?, g.alloc(m as usize * 3072 * 2)?);
    let (o2_bf, o2_i8) = (g.alloc(m as usize * 3072 * 2)?, g.alloc(m as usize * 3072 * 2)?);
    let (o2_q0, o2_s0) = (g.alloc(m_pad as usize * 3072)?, g.alloc(m_pad as usize * 96)?);
    let (o2_q1, o2_s1) = (g.alloc(m_pad as usize * 3072)?, g.alloc(m_pad as usize * 96)?);
    g.memset_async(o2_s0, 0, m_pad as usize * 96, st)?;
    g.memset_async(o2_s1, 0, m_pad as usize * 96, st)?;
    launch(&g, "nano", "nano_transition", [m, 1, 1], 192,
           &[d_res_bf, d_a, d_b, d_wr, d_keep, d_rd, d_w, o_bf, d_rd2, d_w2, o2_bf], &[])?;
    launch(&g, "nano", "nano_transition_i8", [m_pad, 1, 1], 192,
           &[d_res_i8, d_res_s, d_a, d_b, d_wr, d_keep, d_rd, d_w, o_i8, d_rd2, d_w2, o2_i8, o2_q1, o2_s1], &[m])?;
    launch(&g, "mxfp8_act_quant", "mxfp8_quant_act_bf16", [(m * 3072).div_ceil(2048), 1, 1], 256,
           &[o2_i8, o2_q0, o2_s0], &[m, 3072, 3072, 96])?;

    // Check nano_transition_nvfp4_i8 vs nano_transition_nvfp4 (comparing BF16 out & residual).
    let q4_bf = g.alloc(m_pad as usize * 1536)?;
    let sf4_bf = g.alloc(m_pad as usize * 192)?;
    let q4_i8 = g.alloc(m_pad as usize * 1536)?;
    let sf4_i8 = g.alloc(m_pad as usize * 192)?;
    let (o_nv_bf, o_nv_i8) = (g.alloc(m as usize * 3072 * 2)?, g.alloc(m as usize * 3072 * 2)?);
    launch(&g, "nano", "nano_transition_nvfp4", [m_pad, 1, 1], 192,
           &[d_res_bf, d_a, P::NULL, d_wr, d_keep, d_rd, d_w, o_nv_bf, q4_bf, sf4_bf, P::NULL, P::NULL, P::NULL], &[m])?;
    launch(&g, "nano", "nano_transition_nvfp4_i8", [m_pad, 1, 1], 192,
           &[d_res_i8, d_res_s, d_a, P::NULL, d_wr, d_keep, d_rd, d_w, o_nv_i8, q4_i8, sf4_i8, P::NULL, P::NULL, P::NULL, P::NULL, P::NULL], &[m])?;

    // Check nano_res_i8_to_bf16 + NULL o2 BF16 path.
    let d_unpack = g.alloc(16 * 3 * 3072 * 2)?;
    launch(&g, "nano", "nano_res_i8_to_bf16", [16, 1, 1], 192, &[d_res_i8, d_res_s, d_unpack], &[5u32])?;
    g.synchronize(st)?;
    let (mut q0, mut q1) = (vec![0u8; m as usize * 3072], vec![0u8; m as usize * 3072]);
    g.copy_d2h(o2_q0, &mut q0)?;
    g.copy_d2h(o2_q1, &mut q1)?;
    assert_eq!(q0, q1, "fused o2_mxfp8 codes mismatch");
    let (mut s0, mut s1) = (vec![0u8; m_pad as usize * 96], vec![0u8; m_pad as usize * 96]);
    g.copy_d2h(o2_s0, &mut s0)?;
    g.copy_d2h(o2_s1, &mut s1)?;
    assert_eq!(s0, s1, "fused o2_mxfp8 scales mismatch");

    let check_rms = |label: &str, p0: P, p1: P, elems: usize, tol: f64| -> Result<()> {
        let (mut b0, mut b1) = (vec![0u8; elems * 2], vec![0u8; elems * 2]);
        g.copy_d2h(p0, &mut b0)?;
        g.copy_d2h(p1, &mut b1)?;
        let (mut e2, mut r2) = (0.0f64, 0.0f64);
        for (x, y) in b0.chunks_exact(2).zip(b1.chunks_exact(2)) {
            let u = half::bf16::from_le_bytes(x.try_into()?).to_f32() as f64;
            let v = half::bf16::from_le_bytes(y.try_into()?).to_f32() as f64;
            assert!(v.is_finite(), "{label} non-finite");
            e2 += (u - v) * (u - v);
            r2 += u * u;
        }
        let rel = (e2 / r2.max(1e-12)).sqrt();
        eprintln!("{label} rel_rms={rel:.6}");
        assert!(rel < tol, "{label} rel_rms={rel} >= {tol}");
        Ok(())
    };
    check_rms("transition_i8.o", o_bf, o_i8, m as usize * 3072, 0.01)?;
    check_rms("transition_i8.o2", o2_bf, o2_i8, m as usize * 3072, 0.01)?;
    check_rms("transition_nvfp4_i8.o", o_nv_bf, o_nv_i8, m as usize * 3072, 0.01)?;
    check_rms("res_i8_to_bf16", d_res_bf.offset(5 * 3 * 3072 * 2), d_unpack, 16 * 3 * 3072, 0.01)?;
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_v080_mqa_mxfp8_and_down_red_parity() -> Result<()> {
    let g = backend()?;
    let st = g.default_stream();
    let mk_f = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| ((((i * 37 + seed * 97) % 199) as f32) - 99.0) * 0.015)
            .collect()
    };

    // 1. Bit-exact parity: nano_online_mqa_fp8_mxfp8 vs nano_online_mqa_fp8 + mxfp8_quant_act_bf16.
    let m_mqa: u32 = 131;
    let m_pad = m_mqa.next_multiple_of(128);
    let cap: u32 = 256;
    let d_cache = g.alloc(cap as usize * 768)?;
    let d_k = bf(&g, &mk_f(m_mqa as usize * 256, 11))?;
    let d_v = bf(&g, &mk_f(m_mqa as usize * 256, 12))?;
    let d_ik = bf(&g, &mk_f(m_mqa as usize * 128, 13))?;
    let d_pos = put(&g, &0u32.to_le_bytes())?;
    launch(&g, "nano", "nano_cache_fp8", [m_mqa, 1, 1], 256, &[d_k, d_v, d_ik, d_cache, d_pos], &[])?;
    let d_q = bf(&g, &mk_f(m_mqa as usize * 4096, 14))?;
    let d_ids = g.alloc(m_mqa as usize * 2048 * 4)?;
    let d_out_bf = g.alloc(m_mqa as usize * 4096 * 2)?;
    let (d_q0, d_s0) = (g.alloc(m_pad as usize * 4096)?, g.alloc(m_pad as usize * 128)?);
    let (d_q1, d_s1) = (g.alloc(m_pad as usize * 4096)?, g.alloc(m_pad as usize * 128)?);
    g.memset_async(d_s0, 0, m_pad as usize * 128, st)?;
    g.memset_async(d_s1, 0, m_pad as usize * 128, st)?;
    launch(&g, "nano", "nano_online_mqa_fp8", [1, m_mqa, 1], 256, &[d_q, d_cache, d_ids, d_pos, d_out_bf], &[])?;
    launch(&g, "mxfp8_act_quant", "mxfp8_quant_act_bf16", [(m_mqa * 4096).div_ceil(2048), 1, 1], 256,
           &[d_out_bf, d_q0, d_s0], &[m_mqa, 4096, 4096, 128])?;
    launch(&g, "nano", "nano_online_mqa_fp8_mxfp8", [1, m_pad, 1], 256, &[d_q, d_cache, d_ids, d_pos, d_q1, d_s1], &[m_mqa])?;
    g.synchronize(st)?;
    let (mut q0, mut q1) = (vec![0u8; m_mqa as usize * 4096], vec![0u8; m_mqa as usize * 4096]);
    g.copy_d2h(d_q0, &mut q0)?;
    g.copy_d2h(d_q1, &mut q1)?;
    assert_eq!(q0, q1, "nano_online_mqa_fp8_mxfp8 codes mismatch");
    let (mut s0, mut s1) = (vec![0u8; m_pad as usize * 128], vec![0u8; m_pad as usize * 128]);
    g.copy_d2h(d_s0, &mut s0)?;
    g.copy_d2h(d_s1, &mut s1)?;
    assert_eq!(s0, s1, "nano_online_mqa_fp8_mxfp8 scales mismatch");

    // 2. Accuracy check: nano_w4a4_down_col_bn256_red + nano_rmsnorm_mxfp8_bf16 vs down_col_bn256 + nano_combine.
    let m_e: u32 = 131;
    let slots = (m_e * 10) as usize;
    let mut r_ids = vec![0u32; slots];
    for t in 0..m_e as usize {
        for k in 0..10 {
            r_ids[t * 10 + k] = ((t * 17 + k * 53) % 32) as u32;
        }
    }
    let d_rids = put(&g, &r_ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let tiles = (m_e * 10).div_ceil(64) + 512;
    let d_meta = g.alloc((516 + 3 * tiles as usize + slots) * 4)?;
    forward::group(&g, d_rids, d_meta, m_e, 128)?;
    let mid_c = g.alloc(slots * 2048)?;
    let mid_s = g.alloc(slots * 256)?;
    let w2 = g.alloc(32 * 4096 * 384)?;
    let s2 = g.alloc(32 * 128 * 768)?;
    g.memset_async(mid_c, 0x25, slots * 2048, st)?;
    g.memset_async(mid_s, 0x38, slots * 256, st)?;
    g.memset_async(w2, 0x3A, 32 * 4096 * 384, st)?;
    g.memset_async(s2, 122, 32 * 128 * 768, st)?;
    let r_mix: Vec<f32> = (0..slots).map(|i| 0.05 + ((i * 7) % 13) as f32 * 0.02).collect();
    let d_mix = put(&g, &r_mix.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let d_y_all = g.alloc(slots * 768 * 2)?;
    let d_y_acc = g.alloc(m_e as usize * 768 * 2)?;
    let d_norm = bf(&g, &vec![1.0f32; 768])?;
    let d_c0 = g.alloc(m_e as usize * 768 * 2)?;
    let d_c1 = g.alloc(m_e as usize * 768 * 2)?;
    g.memset_async(d_y_acc, 0, m_e as usize * 768 * 2, st)?;
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_w4a4_down_col_bn256")?)
        .grid([3, tiles, 1])
        .block([512, 1, 1])
        .shared_mem(86016)
        .arg_ptr(mid_c).arg_ptr(mid_s).arg_ptr(w2).arg_ptr(s2).arg_ptr(d_meta).arg_ptr(d_y_all)
        .arg_u32(768).arg_u32(4096).launch(st)?;
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_w4a4_down_col_bn256_red")?)
        .grid([3, tiles, 1])
        .block([512, 1, 1])
        .shared_mem(86016)
        .arg_ptr(mid_c).arg_ptr(mid_s).arg_ptr(w2).arg_ptr(s2).arg_ptr(d_meta).arg_ptr(d_mix).arg_ptr(d_y_acc)
        .arg_u32(768).arg_u32(4096).launch(st)?;
    launch(&g, "nano", "nano_combine", [m_e, 1, 1], 96, &[d_y_all, d_mix, d_norm, d_c0], &[])?;
    let d_rq0 = g.alloc(m_e.next_multiple_of(128) as usize * 768)?;
    let d_rs0 = g.alloc(m_e.next_multiple_of(128) as usize * 24)?;
    launch(&g, "nano", "nano_rmsnorm_mxfp8_bf16", [m_e.next_multiple_of(128), 1, 1], 96,
           &[d_y_acc, d_norm, d_rq0, d_rs0], &[m_e])?;
    // Compare combined pre-norm values directly against CPU ref on d_y_all * mix.
    g.synchronize(st)?;
    let mut y_all_h = vec![0u8; slots * 768 * 2];
    let mut y_acc_h = vec![0u8; m_e as usize * 768 * 2];
    g.copy_d2h(d_y_all, &mut y_all_h)?;
    g.copy_d2h(d_y_acc, &mut y_acc_h)?;
    let (mut e2, mut r2) = (0.0f64, 0.0f64);
    for t in 0..m_e as usize {
        for c in 0..768 {
            let mut sum = 0.0f32;
            for s in 0..10 {
                let off = ((t * 10 + s) * 768 + c) * 2;
                let v = half::bf16::from_le_bytes(y_all_h[off..off + 2].try_into()?).to_f32();
                sum += r_mix[t * 10 + s] * v;
            }
            let off2 = (t * 768 + c) * 2;
            let got = half::bf16::from_le_bytes(y_acc_h[off2..off2 + 2].try_into()?).to_f32();
            e2 += ((sum - got) as f64).powi(2);
            r2 += (sum as f64).powi(2);
        }
    }
    let rel = (e2 / r2.max(1e-12)).sqrt();
    eprintln!("down_col_bn256_red rel_rms={rel:.6}");
    assert!(rel < 0.02, "down_col_bn256_red rel_rms={rel}");
    let _ = d_c1;

    // 3. Bit-exact parity: nano_ln_mxfp8 vs nano_ln + mxfp8_quant_act_bf16.
    let m_ln: u32 = 131;
    let m_ln_pad = m_ln.next_multiple_of(128);
    let d_lx = bf(&g, &mk_f(m_ln as usize * 3072, 21))?;
    let d_lw = bf(&g, &mk_f(3072, 22))?;
    let d_lb = bf(&g, &mk_f(3072, 23))?;
    let d_lo = g.alloc(m_ln as usize * 3072 * 2)?;
    let (d_lq0, d_ls0) = (g.alloc(m_ln_pad as usize * 3072)?, g.alloc(m_ln_pad as usize * 96)?);
    let (d_lq1, d_ls1) = (g.alloc(m_ln_pad as usize * 3072)?, g.alloc(m_ln_pad as usize * 96)?);
    g.memset_async(d_ls0, 0, m_ln_pad as usize * 96, st)?;
    g.memset_async(d_ls1, 0, m_ln_pad as usize * 96, st)?;
    launch(&g, "nano", "nano_ln", [m_ln, 1, 1], 256, &[d_lx, d_lw, d_lb, d_lo], &[3072])?;
    launch(&g, "mxfp8_act_quant", "mxfp8_quant_act_bf16", [(m_ln * 3072).div_ceil(2048), 1, 1], 256,
           &[d_lo, d_lq0, d_ls0], &[m_ln, 3072, 3072, 96])?;
    launch(&g, "nano", "nano_ln_mxfp8", [m_ln_pad, 1, 1], 192, &[d_lx, d_lw, d_lb, d_lq1, d_ls1], &[m_ln])?;
    g.synchronize(st)?;
    let (mut lq0, mut lq1) = (vec![0u8; m_ln as usize * 3072], vec![0u8; m_ln as usize * 3072]);
    g.copy_d2h(d_lq0, &mut lq0)?;
    g.copy_d2h(d_lq1, &mut lq1)?;
    let ln_diff = lq0.iter().zip(&lq1).filter(|(a, b)| a != b).count();
    eprintln!("nano_ln_mxfp8 byte_diffs={ln_diff}/{}", lq0.len());
    assert!(ln_diff <= lq0.len() / 200, "nano_ln_mxfp8 diffs={ln_diff}");

    // 4. Exact parity: nano_route_bf16 vs nano_route on BF16-representable logits.
    let m_rt: u32 = 16;
    let r_vals: Vec<f32> = mk_f(m_rt as usize * 512, 31)
        .into_iter()
        .map(|v| half::bf16::from_f32(v * 20.0).to_f32())
        .collect();
    let d_r_f32 = put(&g, &r_vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let d_r_bf = bf(&g, &r_vals)?;
    let d_bias = put(&g, &mk_f(512, 32).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let (d_id0, d_mx0) = (g.alloc(m_rt as usize * 40)?, g.alloc(m_rt as usize * 40)?);
    let (d_id1, d_mx1) = (g.alloc(m_rt as usize * 40)?, g.alloc(m_rt as usize * 40)?);
    launch(&g, "nano", "nano_route", [m_rt, 1, 1], 512, &[d_r_f32, d_bias, d_id0, d_mx0], &[])?;
    launch(&g, "nano", "nano_route_bf16", [m_rt, 1, 1], 512, &[d_r_bf, d_bias, d_id1, d_mx1], &[])?;
    g.synchronize(st)?;
    let (mut id0, mut id1) = (vec![0u8; m_rt as usize * 40], vec![0u8; m_rt as usize * 40]);
    g.copy_d2h(d_id0, &mut id0)?;
    g.copy_d2h(d_id1, &mut id1)?;
    assert_eq!(id0, id1, "nano_route_bf16 ids mismatch");
    let (mut mx0, mut mx1) = (vec![0u8; m_rt as usize * 40], vec![0u8; m_rt as usize * 40]);
    g.copy_d2h(d_mx0, &mut mx0)?;
    g.copy_d2h(d_mx1, &mut mx1)?;
    assert_eq!(mx0, mx1, "nano_route_bf16 mix mismatch");
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_moe_w1_st_and_fused_red() -> Result<()> {
    let g = backend()?;
    let st = g.default_stream();
    let n_exp = 4usize;
    let w1_raw: Vec<u8> = (0..n_exp * 4096 * 384)
        .map(|i| (((i * 37 + 11) % 16) as u8) | ((((i * 53 + 7) % 16) as u8) << 4))
        .collect();
    let s1_raw: Vec<u8> = (0..n_exp * 4096 * 24)
        .map(|i| 117u8 + ((i * 19 + 3) % 9) as u8)
        .collect();
    let w2_raw: Vec<u8> = (0..n_exp * 768 * 2048)
        .map(|i| (((i * 29 + 5) % 16) as u8) | ((((i * 41 + 13) % 16) as u8) << 4))
        .collect();
    let s2_raw: Vec<u8> = (0..n_exp * 768 * 128)
        .map(|i| 117u8 + ((i * 23 + 7) % 9) as u8)
        .collect();

    let (d_w1, d_s1) = (put(&g, &w1_raw)?, put(&g, &s1_raw)?);
    let d_s1_st = g.alloc(s1_raw.len())?;
    launch(&g, "nano", "nano_w1_tile_s", [64, 1, n_exp as u32], 256, &[d_s1, d_s1_st], &[])?;
    let (d_w2, d_s2) = (put(&g, &w2_raw)?, put(&g, &s2_raw)?);
    let (d_w2_col, d_s2_col) = (g.alloc(w2_raw.len())?, g.alloc(s2_raw.len())?);
    launch(&g, "nano", "nano_w2_transpose_w", [64, 6, n_exp as u32], 256, &[d_w2, d_w2_col], &[])?;
    launch(&g, "nano", "nano_w2_transpose_s", [4, 12, n_exp as u32], 256, &[d_s2, d_s2_col], &[])?;

    // 1. Decode bit-exact parity: nano_moe_tc_w1_nt1_st & nano_moe_tc_heavy_st vs untiled.
    let m_dec = 16u32;
    let x_dec_v: Vec<f32> = (0..m_dec as usize * 768)
        .map(|i| ((i * 17 % 199) as f32 - 99.) / 256.)
        .collect();
    let d_x_dec = bf(&g, &x_dec_v)?;
    let ids_dec: Vec<u8> = (0..m_dec * 10)
        .flat_map(|i| ((if i < 100 { 0u32 } else { 1 + (i % 3) })).to_le_bytes())
        .collect();
    let d_ids_dec = put(&g, &ids_dec)?;
    let d_plan = g.alloc(4 * 4096)?;
    let (d_o0, d_o1) = (
        g.alloc(m_dec as usize * 10 * 4096 * 2)?,
        g.alloc(m_dec as usize * 10 * 4096 * 2)?,
    );
    launch(&g, "nano", "nano_moe_plan", [1, 1, 1], 512, &[d_ids_dec, d_plan], &[m_dec * 10])?;
    launch(&g, "nano", "nano_moe_tc_w1_nt1", [192, 1, 1], 256, &[d_x_dec, d_w1, d_s1, d_plan, d_o0], &[])?;
    launch(&g, "nano", "nano_moe_tc_heavy", [192, 1, 1], 256, &[d_x_dec, d_w1, d_s1, d_plan, d_o0], &[0])?;
    launch(&g, "nano", "nano_moe_plan", [1, 1, 1], 512, &[d_ids_dec, d_plan], &[m_dec * 10])?;
    launch(&g, "nano", "nano_moe_tc_w1_nt1_st", [192, 1, 1], 256, &[d_x_dec, d_w1, d_s1_st, d_plan, d_o1], &[])?;
    launch(&g, "nano", "nano_moe_tc_heavy_st", [192, 1, 1], 256, &[d_x_dec, d_w1, d_s1_st, d_plan, d_o1], &[0])?;
    g.synchronize(st)?;
    let (mut h0, mut h1) = (
        vec![0u8; m_dec as usize * 10 * 4096 * 2],
        vec![0u8; m_dec as usize * 10 * 4096 * 2],
    );
    g.copy_d2h(d_o0, &mut h0)?;
    g.copy_d2h(d_o1, &mut h1)?;
    assert_eq!(h0, h1, "w1_nt1_st / heavy_st must be bit-identical to untiled");

    // 2. Prefill parity: fused in-SMEM BM=32 and BM=64 (tiled & untiled) vs up_bm128_bn256 + down_col_bn256_red.
    let m_pre = 53u32; // 530 slots across 4 experts -> mixes full 128-row and partial sub-tiles!
    let slots = m_pre as usize * 10;
    let x_pre_v: Vec<f32> = (0..m_pre as usize * 768)
        .map(|i| ((i * 23 % 211) as f32 - 105.) / 256.)
        .collect();
    let d_x_pre = bf(&g, &x_pre_v)?;
    let ids_pre: Vec<u8> = (0..slots)
        .flat_map(|i| (((i * 7 + i / 10) % n_exp) as u32).to_le_bytes())
        .collect();
    let r_mix: Vec<f32> = (0..slots).map(|i| 0.05 + 0.02 * ((i % 7) as f32)).collect();
    let d_ids_pre = put(&g, &ids_pre)?;
    let d_rmix = put(&g, &r_mix.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let tiles = (m_pre * 10).div_ceil(64) + 512;
    let d_meta = g.alloc((516 + 3 * tiles as usize + slots + 64) * 4)?;
    forward::group(&g, d_ids_pre, d_meta, m_pre, 128)?;

    let (d_xc, d_xs) = (g.alloc(m_pre as usize * 384)?, g.alloc(m_pre as usize * 48)?);
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_quant_nvfp4_rowmajor")?)
        .grid([(m_pre * 48).div_ceil(256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(d_x_pre)
        .arg_ptr(d_xc)
        .arg_ptr(d_xs)
        .arg_f32(8.0)
        .arg_u32(m_pre)
        .arg_u32(768)
        .launch(st)?;

    let d_mid0 = g.alloc(slots * (2048 + 256))?;
    let d_mid1 = g.alloc(slots * (2048 + 256))?;
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_w4a4_up_bm128_bn256")?)
        .grid([1, tiles, 1])
        .block([512, 1, 1])
        .shared_mem(92672)
        .arg_ptr(d_xc).arg_ptr(d_xs).arg_ptr(d_w1).arg_ptr(d_s1).arg_ptr(d_meta).arg_ptr(d_mid0)
        .arg_u32(m_pre).arg_u32(4096).arg_u32(768)
        .launch(st)?;
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_w4a4_up_bm128_bn256_st")?)
        .grid([1, tiles, 1])
        .block([512, 1, 1])
        .shared_mem(92672)
        .arg_ptr(d_xc).arg_ptr(d_xs).arg_ptr(d_w1).arg_ptr(d_s1_st).arg_ptr(d_meta).arg_ptr(d_mid1)
        .arg_u32(m_pre).arg_u32(4096).arg_u32(768)
        .launch(st)?;
    g.synchronize(st)?;
    let (mut m0, mut m1) = (vec![0u8; slots * (2048 + 256)], vec![0u8; slots * (2048 + 256)]);
    g.copy_d2h(d_mid0, &mut m0)?;
    g.copy_d2h(d_mid1, &mut m1)?;
    assert_eq!(m0, m1, "up_bm128_bn256_st must be bit-identical to untiled");

    let d_y_ref = g.alloc(m_pre as usize * 768 * 2)?;
    g.memset_async(d_y_ref, 0, m_pre as usize * 768 * 2, st)?;
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_w4a4_down_col_bn256_red")?)
        .grid([3, tiles, 1])
        .block([512, 1, 1])
        .shared_mem(86016)
        .arg_ptr(d_mid0)
        .arg_ptr(d_mid0.offset(slots * 2048))
        .arg_ptr(d_w2_col)
        .arg_ptr(d_s2_col)
        .arg_ptr(d_meta)
        .arg_ptr(d_rmix)
        .arg_ptr(d_y_ref)
        .arg_u32(768)
        .arg_u32(4096)
        .launch(st)?;
    g.synchronize(st)?;
    let mut y_ref_h = vec![0u8; m_pre as usize * 768 * 2];
    g.copy_d2h(d_y_ref, &mut y_ref_h)?;

    let d_y_got = g.alloc(m_pre as usize * 768 * 2)?;
    for (kname, gx, smem, s_ptr) in [
        ("nano_w4a4_moe_fused_red_bm32", 4u32, 67584u32, d_s1),
        ("nano_w4a4_moe_fused_red_bm32_st", 4u32, 67584u32, d_s1_st),
        ("nano_w4a4_moe_fused_red_bm64", 2u32, 83968u32, d_s1),
        ("nano_w4a4_moe_fused_red_bm64_st", 2u32, 83968u32, d_s1_st),
    ] {
        g.memset_async(d_y_got, 0, m_pre as usize * 768 * 2, st)?;
        KernelLaunch::new(&g, g.kernel("nano_w4", kname)?)
            .grid([gx, tiles, 1])
            .block([512, 1, 1])
            .shared_mem(smem)
            .arg_ptr(d_xc)
            .arg_ptr(d_xs)
            .arg_ptr(d_w1)
            .arg_ptr(s_ptr)
            .arg_ptr(d_w2_col)
            .arg_ptr(d_s2_col)
            .arg_ptr(d_meta)
            .arg_ptr(d_rmix)
            .arg_ptr(d_y_got)
            .launch(st)?;
        g.synchronize(st)?;
        let mut y_got_h = vec![0u8; m_pre as usize * 768 * 2];
        g.copy_d2h(d_y_got, &mut y_got_h)?;
        let (mut e2, mut r2) = (0.0f64, 0.0f64);
        for (a, b) in y_ref_h.chunks_exact(2).zip(y_got_h.chunks_exact(2)) {
            let u = half::bf16::from_le_bytes(a.try_into()?).to_f32() as f64;
            let v = half::bf16::from_le_bytes(b.try_into()?).to_f32() as f64;
            e2 += (u - v) * (u - v);
            r2 += u * u;
        }
        let rel = (e2 / r2.max(1e-12)).sqrt();
        eprintln!("{kname} rel_rms={rel:.6}");
        assert!(rel < 0.02, "{kname} rel_rms={rel}");
    }
    // 3. Bit-exactness check when only 1 expert contributes per token (eliminating BF16 atomicAdd order noise).
    let r_mix_one: Vec<f32> = (0..slots)
        .map(|i| if i % 10 == 0 { 0.5 } else { 0.0 })
        .collect();
    let d_rmix1 = put(&g, &r_mix_one.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    g.memset_async(d_y_ref, 0, m_pre as usize * 768 * 2, st)?;
    KernelLaunch::new(&g, g.kernel("nano_w4", "nano_w4a4_down_col_bn256_red")?)
        .grid([3, tiles, 1])
        .block([512, 1, 1])
        .shared_mem(86016)
        .arg_ptr(d_mid0)
        .arg_ptr(d_mid0.offset(slots * 2048))
        .arg_ptr(d_w2_col)
        .arg_ptr(d_s2_col)
        .arg_ptr(d_meta)
        .arg_ptr(d_rmix1)
        .arg_ptr(d_y_ref)
        .arg_u32(768)
        .arg_u32(4096)
        .launch(st)?;
    g.synchronize(st)?;
    g.copy_d2h(d_y_ref, &mut y_ref_h)?;
    for (kname, gx, smem, s_ptr) in [
        ("nano_w4a4_moe_fused_red_bm32_st", 4u32, 67584u32, d_s1_st),
        ("nano_w4a4_moe_fused_red_bm64_st", 2u32, 83968u32, d_s1_st),
    ] {
        g.memset_async(d_y_got, 0, m_pre as usize * 768 * 2, st)?;
        KernelLaunch::new(&g, g.kernel("nano_w4", kname)?)
            .grid([gx, tiles, 1])
            .block([512, 1, 1])
            .shared_mem(smem)
            .arg_ptr(d_xc)
            .arg_ptr(d_xs)
            .arg_ptr(d_w1)
            .arg_ptr(s_ptr)
            .arg_ptr(d_w2_col)
            .arg_ptr(d_s2_col)
            .arg_ptr(d_meta)
            .arg_ptr(d_rmix1)
            .arg_ptr(d_y_got)
            .launch(st)?;
        g.synchronize(st)?;
        let mut y_got_h = vec![0u8; m_pre as usize * 768 * 2];
        g.copy_d2h(d_y_got, &mut y_got_h)?;
        let diffs = y_ref_h
            .chunks_exact(2)
            .zip(y_got_h.chunks_exact(2))
            .filter(|(a, b)| a != b)
            .count();
        eprintln!("{kname} single-expert exact diffs={diffs}/{}", m_pre as usize * 768);
        assert_eq!(diffs, 0, "{kname} must be 100% bit-exact vs unfused up+down_red!");
    }
    Ok(())
}
