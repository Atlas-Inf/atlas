// SPDX-License-Identifier: AGPL-3.0-only
//! Device checks for the FP4 projection and expert paths.
use super::tests::{bf, put};
use super::*;
#[test]
#[ignore = "requires idle SM121"]
fn device_nvfp4_tile() -> Result<()> {
    let g = backend()?;
    let alloc = |n: usize, v: u8| -> Result<P> {
        let p = g.alloc(n)?;
        g.memset(p, v, n)?;
        Ok(p)
    };
    // Packed +1 codes. A has unit effective scale after 8x activation
    // scaling, B carries 1/256. Exercise both edge CTAs and the GLM path.
    for k in [768u32, 1536, 3072, 4096, 6144, 9216, 12288] {
        let n = 128u32;
        let m = 129u32;
        let a = alloc((m * k / 2) as usize, 0x22)?;
        let sa = alloc((m.next_multiple_of(128) * k / 16) as usize, 0x50)?;
        let b = alloc((n * k / 2) as usize, 0x22)?;
        let sb = alloc((n * k / 16) as usize, 0x38)?;
        let c = g.alloc((m * n * 2) as usize)?;
        launch(
            &g,
            "nano_w4",
            "nano_w4_tile",
            [1, 2, 1],
            256,
            &[a, sa, b, sb, P::NULL, c],
            &[m, n, k, 0],
        )?;
        let check = |rows: u32| -> Result<()> {
            let mut out = vec![0; (rows * n * 2) as usize];
            g.copy_d2h(c, &mut out)?;
            for pair in out.chunks_exact(2) {
                assert_eq!(
                    half::bf16::from_le_bytes(pair.try_into()?).to_f32(),
                    k as f32 / 256.
                );
            }
            Ok(())
        };
        check(m)?;
        g.memset(c, 0, (m * n * 2) as usize)?;
        spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned(
            [a.0, sa.0],
            [b.0, sb.0],
            c.0,
            [m, n, k],
            1. / 2048.,
            g.default_stream(),
        )?;
        check(m)?;
        g.memset(c, 0, (m * n * 2) as usize)?;
        for rows in [3, 32] {
            let x = bf(&g, &vec![1.; (k * rows) as usize])?;
            KernelLaunch::new(&g, g.kernel("w4a16_gemv", "w4a16_gemv_tc8")?)
                .grid([n / 16, 1, 1])
                .block([256, 1, 1])
                .arg_ptr(x)
                .arg_ptr(b)
                .arg_ptr(sb)
                .arg_f32(1. / 256.)
                .arg_ptr(c)
                .arg_u32(rows)
                .arg_u32(n)
                .arg_u32(k)
                .launch(g.default_stream())?;
            check(rows)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_shared_routes() -> Result<()> {
    let g = backend()?;
    // 0..9 and 5..14 include five repeated experts with different slots.
    let ids: Vec<_> = (0..10u32)
        .chain(5..15u32)
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let routes = g.alloc(ids.len())?;
    g.copy_h2d(&ids, routes)?;
    for (d, n, k) in [(0u32, 4096, 768), (1, 768, 4096)] {
        let codes = g.alloc(15 * n * k / 2)?;
        let sf = g.alloc(15 * n * k / 32)?;
        g.memset(codes, 0x92, 15 * n * k / 2)?;
        g.memset(sf, 120, 15 * n * k / 32)?;
        let input = bf(
            &g,
            &(0..20 * k)
                .map(|i| (i % 293) as f32 / 256.)
                .collect::<Vec<_>>(),
        )?;
        let mut reference = vec![];
        for name in ["nano_expert", "nano_expert_pair"] {
            let out = g.alloc(n * 20 * 2)?;
            g.memset(out, 0xff, n * 20 * 2)?;
            launch(
                &g,
                "nano",
                name,
                [n as u32 / 8, 20, 1],
                256,
                &[input, codes, sf, routes, out],
                &[d],
            )?;
            let mut bytes = vec![0; n * 20 * 2];
            g.copy_d2h(out, &mut bytes)?;
            if !reference.is_empty() {
                assert!(reference == bytes, "overlapping route mismatch");
            }
            reference = bytes;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_fused_w4_activation() -> Result<()> {
    let g = backend()?;
    let (n, k, m) = (4096usize, 768usize, 13usize);
    let alloc = |n: usize, v: u8| -> Result<P> {
        let p = g.alloc(n)?;
        g.memset(p, v, n)?;
        Ok(p)
    };
    let codes = alloc(n * k / 2, 0x22)?;
    let scales = alloc(n * k / 16, 0x38)?;
    let x = alloc(m * k / 2, 0x22)?;
    let a = alloc(m * k / 16, 0x50)?;
    let routes = alloc(10 * m * 4, 0)?;
    let tmp = alloc(1 << 16, 0)?;
    forward::group(&g, routes, tmp, m as u32, 128)?;
    let slots = 10 * m;
    let size = slots * n;
    let output = alloc(size * 9 / 16, 0xff)?;
    launch(
        &g,
        "nano_w4",
        "nano_w4_tile",
        [32, (slots as u32).div_ceil(64) + 512, 1],
        256,
        &[x, a, codes, scales, tmp, output],
        &[m as u32, n as u32, k as u32, 1],
    )?;
    // Every input element and weight nibble is +1. Projected value = 3.
    let raw = bf(&g, &vec![3.; size])?;
    launch(
        &g,
        "nano",
        "nano_relu",
        [(size / 256) as u32, 1, 1],
        256,
        &[raw],
        &[],
    )?;
    let expected = alloc(size * 9 / 16, 0)?;
    KernelLaunch::new(&g, g.kernel("nano_w4", "moe_w4a4_quant_input")?)
        .grid([(size as u32 / 16).div_ceil(256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(raw)
        .arg_ptr(expected)
        .arg_ptr(expected.offset(size / 2))
        .arg_f32(8.)
        .arg_u32(size as u32 / 16)
        .launch(g.default_stream())?;
    let mut got = vec![0; size * 9 / 16];
    let mut want = got.clone();
    g.copy_d2h(expected, &mut want)?;
    g.copy_d2h(output, &mut got)?;
    assert!(
        got == want,
        "fused activation differs from the original two launches"
    );
    Ok(())
}
// Matrix calibration and a known-answer check for the SM121 NVFP4 path.
#[test]
#[ignore = "requires idle SM121"]
fn calibrate_nvfp4() -> Result<()> {
    let g = backend()?;
    let n = 4096;
    let stream = g.default_stream();
    let matrix = |size, b| -> Result<P> {
        let p = g.alloc(size)?;
        g.memset(p, b, size)?;
        Ok(p)
    };
    let a = matrix(n * n / 2, 0x22)?;
    let b = matrix(n * n / 2, 0x22)?;
    let s1 = matrix(n * n / 16, 0x50)?;
    let s2 = matrix(n * n / 16, 0x38)?;
    let y = g.alloc(n * n * 2)?;
    let run = || {
        spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned(
            [a.0, s1.0],
            [b.0, s2.0],
            y.0,
            [n as u32; 3],
            1. / 2048.,
            stream,
        )
    };
    for _ in 0..6 {
        run()?;
    }
    g.synchronize(stream)?;
    let mut speeds = [0.; 7];
    for speed in &mut speeds {
        let start = Instant::now();
        for _ in 0..10 {
            run()?;
        }
        g.synchronize(stream)?;
        *speed = 20. * (n as f64).powi(3) / start.elapsed().as_secs_f64() / 1e12;
    }
    speeds.sort_by(f64::total_cmp);
    let mut first = [0; 2];
    g.copy_d2h(y, &mut first)?;
    assert_eq!(half::bf16::from_le_bytes(first).to_f32(), 16.0);
    println!(
        "{}",
        json!({"test":"nvfp4_TFLOPs","samples":speeds,"median":speeds[3],"best":speeds[6]})
    );
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_lt_scales() -> Result<()> {
    // Test both odd activation rows and the second weight tile. Using
    // +1 codes and powers of two keeps the expected reduction exact.
    let g = backend()?;
    let (m, n, k) = (129_usize, 256_usize, 768_usize);
    let scale = |rows: usize, salt: usize| -> Result<[u64; 2]> {
        let inner = k / 16;
        let raw = (0..rows * inner)
            .map(|i| 56 + 8 * ((i / inner * salt + i % inner / 3 + i / inner / 32) % 3) as u8)
            .collect::<Vec<u8>>();
        let src = put(&g, &raw)?;
        let size = rows.next_multiple_of(128) * inner;
        let tiled = g.alloc(size)?;
        let x = put(&g, &vec![0x22; rows * k / 2])?;
        launch(
            &g,
            "mxfp8_act_quant",
            "mxfp8_lt_scale_tile",
            [size.div_ceil(256) as u32, 1, 1],
            256,
            &[src, tiled],
            &[rows as u32, inner as u32, inner as u32, inner as u32],
        )?;
        Ok([x.0, tiled.0])
    };
    let y = g.alloc(m * n * 2)?;
    spark_runtime::cublaslt::nvfp4_gemm_act_weight_t_pinned(
        scale(m, 1)?,
        scale(n, 2)?,
        y.0,
        [m as u32, n as u32, k as u32],
        1. / 2048.,
        g.default_stream(),
    )?;
    let mut bytes = vec![0; m * n * 2];
    g.copy_d2h(y, &mut bytes)?;
    for (i, pair) in bytes.chunks_exact(2).enumerate() {
        let exp = |r: usize, s: usize, j: usize| (r * s + j / 3 + r / 32) % 3;
        let sum = (0..k / 16)
            .map(|j| 16u32 << (exp(i / n, 1, j) + exp(i % n, 2, j)))
            .sum::<u32>();
        assert_eq!(
            half::bf16::from_le_bytes(pair.try_into()?),
            half::bf16::from_f32(sum as f32 / 2048.),
            "element {i}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_compact_routes() -> Result<()> {
    let g = backend()?;
    let plan = g.alloc(4 * (1 + 5 * 320))?;
    for (d, n, k) in [(0u32, 4096, 768), (1, 768, 4096)] {
        let codes = g.alloc(17 * n * k / 2)?;
        let sf = g.alloc(17 * n * k / 32)?;
        g.memset(codes, 0x92, 17 * n * k / 2)?;
        g.memset(sf, 120, 17 * n * k / 32)?;
        let input = bf(
            &g,
            &(0..320 * k)
                .map(|i| (i % 293) as f32 / 256.)
                .collect::<Vec<_>>(),
        )?;
        let out = g.alloc(n * 320 * 2)?;
        for slots in [40, 60, 80, 320] {
            let bytes: Vec<_> = (0..slots)
                .flat_map(|i| ((i * 3u32) % 17).to_le_bytes())
                .collect();
            let ids = put(&g, &bytes)?;
            launch(
                &g,
                "nano",
                "nano_short_plan",
                [1, 1, 1],
                512,
                &[ids, plan],
                &[slots],
            )?;
            let mut reference = vec![];
            for (name, indices) in [("nano_expert", ids), ("nano_short_expert", plan)] {
                let len = n * slots as usize * 2;
                g.memset(out, 0xff, len)?;
                launch(
                    &g,
                    "nano",
                    name,
                    [n as u32 / 8, slots, 1],
                    256,
                    &[input, codes, sf, indices, out],
                    &[d],
                )?;
                let mut bytes = vec![0; len];
                g.copy_d2h(out, &mut bytes)?;
                if !reference.is_empty() {
                    assert!(reference == bytes, "compact routes mismatch {d} {slots}");
                }
                reference = bytes;
            }
        }
    }
    Ok(())
}
