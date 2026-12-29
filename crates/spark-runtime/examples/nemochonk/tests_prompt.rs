// SPDX-License-Identifier: AGPL-3.0-only
//! Tests comparing prompt-only recurrence kernels to the original single-pass path.
use super::tests::{bf, floats, put};
use super::*;
use half::bf16;
#[test]
#[ignore = "requires idle SM121"]
fn device_parallel_gdp() -> Result<()> {
    let g = backend()?;
    let rows = 129;
    let f = |n: usize, a: usize| {
        (0..n)
            .map(|i| ((i * a % 127) as f32 - 63.) / 128.)
            .collect::<Vec<_>>()
    };
    let mut blocks = Vec::new();
    let mut old = Vec::new();
    for n in [3072, 9216, 4608] {
        let raw = f(rows * n, 17);
        let x = bf(&g, &raw)?;
        let u = bf(&g, &raw)?;
        let w = bf(&g, &f(4 * n, 11))?;
        let hist = bf(&g, &f(3 * n, 13))?;
        let y = g.alloc(rows * n * 2)?;
        launch(
            &g,
            "nano",
            "nano_conv_rows",
            [(n / 256) as u32, (rows as u32).div_ceil(32), 1],
            256,
            &[x, w, hist, y],
            &[n as u32, rows as u32],
        )?;
        launch(
            &g,
            "nano",
            "nano_conv",
            [(n / 256) as u32, 1, 1],
            256,
            &[u, w, hist, P::NULL],
            &[n as u32, rows as u32],
        )?;
        let mut a = vec![0; rows * n * 2];
        let mut b = a.clone();
        g.copy_d2h(u, &mut a)?;
        g.copy_d2h(y, &mut b)?;
        assert!(a == b);
        blocks.push(y);
        old.push(u);
    }
    let beta = bf(&g, &f(72 * rows, 9))?;
    let decay = bf(&g, &f(24 * rows, 3))?;
    let alog = bf(&g, &f(24, 2))?;
    let bias = bf(&g, &f(24, 5))?;
    let state = f(forward::STATE / 4, 1);
    let s1 = floats(&g, &state)?;
    let s2 = floats(&g, &state)?;
    let y1 = g.alloc(1536 * rows * 4)?;
    let y2 = g.alloc(1536 * rows * 4)?;
    let data = g.alloc(24 * rows * 8 * 4)?;
    launch(
        &g,
        "nano",
        "nano_gdp",
        [24, 8, 1],
        256,
        &[
            old[0],
            old[1],
            old[2],
            beta,
            decay,
            alog,
            bias,
            s1,
            y1,
            P::NULL,
        ],
        &[rows as u32],
    )?;
    launch(
        &g,
        "nano",
        "nano_factors",
        [24, rows as u32, 1],
        128,
        &[
            blocks[0], blocks[1], beta, decay, alog, bias, data, old[0], old[1],
        ],
        &[],
    )?;
    launch(
        &g,
        "nano",
        "nano_recur",
        [24, 8, 1],
        256,
        &[old[0], old[1], blocks[2], data, s2, y2],
        &[rows as u32],
    )?;
    for (x, y, len) in [(y1, y2, 1536 * rows * 4), (s1, s2, forward::STATE)] {
        let mut a = vec![0; len];
        let mut b = a.clone();
        g.copy_d2h(x, &mut a)?;
        g.copy_d2h(y, &mut b)?;
        assert!(a == b, "recurrent output/state mismatch");
    }
    Ok(())
}

// Matrix calibration and a known-answer check for the SM121 MXFP8 path.
#[test]
#[ignore = "requires idle SM121"]
fn calibrate_mx() -> Result<()> {
    let g = backend()?;
    let n = 4096;
    let stream = g.default_stream();
    let matrix = |size, b| -> Result<P> {
        let p = g.alloc(size)?;
        g.memset(p, b, size)?;
        Ok(p)
    };
    let a = matrix(n * n, 0x39)?;
    let b = matrix(n * n, 0x3b)?;
    let s1 = matrix(n * n / 32, 120)?;
    let s2 = matrix(n * n / 32, 122)?;
    let y = g.alloc(n * n * 2)?;
    let run = || {
        spark_runtime::cublaslt::fp8_gemm_act_weight_t_mx_pinned(
            a.0,
            s1.0,
            b.0,
            s2.0,
            y.0,
            [n as u32; 3],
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
    assert_eq!(half::bf16::from_le_bytes(first).to_f32(), 1.546875);
    println!(
        "{}",
        json!({"test":"mx_TFLOPs","samples":speeds,"median":speeds[3],"best":speeds[6]})
    );
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_transition() -> Result<()> {
    let g = backend()?;
    let input = |n: usize, o| {
        bf(
            &g,
            &(0..n)
                .map(|i| (((i + o) * 719 % 1021) as f32 - 510.) / 256.)
                .collect::<Vec<_>>(),
        )
    };
    let n = 3072 * 11;
    let (a, b, w, h, r, v, r2, v2) = (
        input(n, 12usize)?,
        input(n, 57)?,
        input(3, 3)?,
        input(3, 27)?,
        input(3, 68)?,
        input(3072, 1)?,
        input(3, 44)?,
        input(3072, 19)?,
    );
    for extra in [P::NULL, b] {
        for dual in [false, true] {
            let res = input(3 * n, 17)?;
            let check = input(3 * n, 17)?;
            let z = g.alloc(n * 2)?;
            let y = g.alloc(n * 2)?;
            let z2 = g.alloc(n * 2)?;
            let y2 = g.alloc(n * 2)?;
            let aux = if dual { r2 } else { P::NULL };
            launch(
                &g,
                "nano",
                "nano_write",
                [12 * 11, 1, 1],
                256,
                &[res, a, extra, w, h],
                &[],
            )?;
            launch(
                &g,
                "nano",
                "nano_read",
                [11, 1 + u32::from(dual), 1],
                192,
                &[res, r, v, z, aux, v2, z2],
                &[],
            )?;
            launch(
                &g,
                "nano",
                "nano_transition",
                [11, 1, 1],
                192,
                &[check, a, extra, w, h, r, v, y, aux, v2, y2],
                &[],
            )?;
            for (one, two, count) in [
                (res, check, 3 * n),
                (z, y, n),
                (z2, y2, if dual { n } else { 0 }),
            ] {
                if count == 0 {
                    continue;
                }
                let mut x = vec![0; count * 2];
                let mut y = x.clone();
                g.copy_d2h(one, &mut x)?;
                g.copy_d2h(two, &mut y)?;
                assert!(x == y, "transition mismatch");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_route_ties() -> Result<()> {
    let g = backend()?;
    // Several winners from the same warp, biased ties, negative scores.
    let bias: Vec<f32> = (0..512)
        .map(|i| ((i * 317 % 13) as f32 - 12.) / 4.)
        .collect();
    let indices = g.alloc(40)?;
    let mix = g.alloc(40)?;
    launch(
        &g,
        "nano",
        "nano_route",
        [1, 1, 1],
        512,
        &[floats(&g, &[0.; 512])?, floats(&g, &bias)?, indices, mix],
        &[],
    )?;
    let mut raw = [0; 40];
    g.copy_d2h(indices, &mut raw)?;
    let mut order: Vec<usize> = (0..512).collect();
    order.sort_by(|&a, &b| bias[b].total_cmp(&bias[a]));
    for (i, buf) in raw.chunks_exact(4).enumerate() {
        assert_eq!(u32::from_le_bytes(buf.try_into()?) as usize, order[i]);
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_prompt_mqa() -> Result<()> {
    // Compare the MMA path to the old FP32 softmax around the first
    // causal partition boundary. Row 0 must never see the future outlier.
    let g = backend()?;
    let pos = put(&g, &126u32.to_le_bytes())?;
    let q = bf(
        &g,
        &(0..4096 * 4)
            .map(|i| ((i * 7 % 13) as f32 - 6.) / 8.)
            .collect::<Vec<_>>(),
    )?;
    let mut src = (0..130 * 640)
        .map(|i| ((i * 11 % 47) as f32 - 23.) / 32.)
        .collect::<Vec<_>>();
    src[129 * 640 + 256..129 * 640 + 512].fill(10.);
    let cache = bf(&g, &src)?;
    let p = g.alloc(4 * 16 * 16 * 258 * 4)?;
    let y = g.alloc(4 * 4096 * 2)?;
    let calc = |fast: u32| -> Result<Vec<f32>> {
        let (name, grid) = if fast == 2 {
            ("nano_online_mqa", [1, 4, 1])
        } else if fast == 1 {
            ("nano_prompt_mqa", [16, 4, 1])
        } else {
            ("nano_mqa", [16, 16, 4])
        };
        launch(
            &g,
            "nano",
            name,
            grid,
            256,
            &[q, cache, P::NULL, pos, if fast == 2 { y } else { p }],
            &[],
        )?;
        if fast != 2 {
            launch(&g, "nano", "nano_merge", [64, 1, 1], 256, &[p, pos, y], &[])?;
        }
        let mut buf = vec![0; 4 * 4096 * 2];
        g.copy_d2h(y, &mut buf)?;
        Ok(buf
            .chunks_exact(2)
            .map(|v| bf16::from_le_bytes([v[0], v[1]]).to_f32())
            .collect())
    };
    let reference = calc(0)?;
    for mode in 1..=2 {
        for (x, y) in calc(mode)?.iter().zip(&reference) {
            assert!((x - y).abs() < 0.004, "{mode}: {x} vs {y}");
        }
    }
    Ok(())
}

#[path = "tests_varlen.rs"]
mod varlen;
