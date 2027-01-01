// SPDX-License-Identifier: AGPL-3.0-only
//! GPU tests for 0-ULP certified INT8 LM head (including overflow fallback) and MTP-K lanes.
use super::super::tests::{bf, put};
use super::super::*;

#[test]
#[ignore = "requires idle SM121"]
fn device_cert_int8_head_exact_and_overflow() -> Result<()> {
    let g = backend()?;
    let (n, k, rows) = (VOCAB, 3072u32, 4u32);
    // Construct realistic BF16 W [262144, 3072] with deterministic non-trivial pattern.
    // To keep host setup fast, build 256 unique rows and tile them across VOCAB with unique
    // row-dependent offsets on rows 17, 4096, 131072, 262143 so argmaxes are distinct.
    let mut w_host = vec![0u8; n as usize * k as usize * 2];
    for r in 0..256usize {
        for c in 0..k as usize {
            let v = (((r * 131 + c * 17) % 251) as f32 - 125.0) / 128.0;
            let b = half::bf16::from_f32(v).to_le_bytes();
            w_host[(r * k as usize + c) * 2] = b[0];
            w_host[(r * k as usize + c) * 2 + 1] = b[1];
        }
    }
    let chunk = 256 * k as usize * 2;
    for blk in 1..(n as usize / 256) {
        w_host.copy_within(0..chunk, blk * chunk);
    }
    let set_row = |buf: &mut [u8], row: usize, scale: f32, bias: f32| {
        for c in 0..k as usize {
            let v = bias + scale * (((c * 29 + row * 7) % 127) as f32 - 63.0) / 64.0;
            let b = half::bf16::from_f32(v).to_le_bytes();
            buf[(row * k as usize + c) * 2] = b[0];
            buf[(row * k as usize + c) * 2 + 1] = b[1];
        }
    };
    set_row(&mut w_host, 17, 1.0, 0.25);
    set_row(&mut w_host, 18, 1.0, 0.249); // near-tie runner-up
    set_row(&mut w_host, 131077, 1.2, -0.3);
    set_row(&mut w_host, 262140, 0.9, 0.4);

    let w_dev = g.alloc(w_host.len())?;
    for (i, part) in w_host.chunks(64 << 20).enumerate() {
        g.copy_h2d(part, w_dev.offset(i * (64 << 20)))?;
    }
    // Row 0: aligns with row 17 (near-tie with 18); Row 1: aligns with 131077;
    // Row 2: aligns with 262140; Row 3: all-zero (forces full 262144-row overflow fallback -> id 0).
    let mut x_f32 = vec![0.0f32; rows as usize * k as usize];
    for c in 0..k as usize {
        x_f32[c] = 0.25 + (((c * 29 + 17 * 7) % 127) as f32 - 63.0) / 64.0;
        x_f32[k as usize + c] = -0.3 + 1.2 * (((c * 29 + 131077 * 7) % 127) as f32 - 63.0) / 64.0;
        x_f32[2 * k as usize + c] =
            0.4 + 0.9 * (((c * 29 + 262140 * 7) % 127) as f32 - 63.0) / 64.0;
        // row 3 remains 0.0 -> triggers overflow fallback!
    }
    let x_dev = bf(&g, &x_f32)?;

    // Reference exact BF16->FP32 logits + argmax.
    let ref_logits = g.alloc(rows as usize * n as usize * 4)?;
    let ref_tok = g.alloc(rows as usize * 4)?;
    for r in 0..rows as usize {
        launch(
            &g,
            "gemv",
            "dense_gemv_bf16_fp32out",
            [n / 4, 1, 1],
            256,
            &[
                x_dev.offset(r * k as usize * 2),
                w_dev,
                ref_logits.offset(r * n as usize * 4),
            ],
            &[n, k],
        )?;
    }
    launch(
        &g,
        "nano",
        "nano_best_batch",
        [rows, 1, 1],
        1024,
        &[ref_logits, P::NULL, P::NULL, P::NULL, ref_tok],
        &[0],
    )?;
    let mut want_bytes = vec![0u8; rows as usize * 4];
    g.copy_d2h(ref_tok, &mut want_bytes)?;

    // Build certified INT8 sidecar and run full certified screen + overflow fallback + refine.
    let cq = g.alloc(n as usize * k as usize)?;
    let cs = g.alloc(n as usize * 4)?;
    let ce = g.alloc(n as usize * 4)?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_row_stats",
        [n, 1, 1],
        256,
        &[w_dev, cs, ce],
        &[n, k],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_pack",
        [n / 16, 96, 1],
        32,
        &[w_dev, cs, cq],
        &[n, k],
    )?;
    let out = g.alloc(rows as usize * n as usize * 4)?;
    let refined = g.alloc(rows as usize * 2048 * 4)?;
    let meta = g.alloc(4096)?;
    let count = g.alloc(rows as usize * 8)?;
    let ids = g.alloc(rows as usize * 2048 * 4)?;
    let got_tok = g.alloc(rows as usize * 4)?;
    let x_norms = meta;
    let exact_top = meta.offset(256);
    let row_best = meta.offset(512);
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_init",
        [rows, 1, 1],
        256,
        &[x_dev, x_norms, row_best, count],
        &[k],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_screen_8",
        [n / 128, 1, 1],
        256,
        &[x_dev, cq, cs, out, row_best],
        &[rows, n, k],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_exact_top",
        [rows, 1, 1],
        64,
        &[x_dev, w_dev, row_best, exact_top],
        &[k],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_filter",
        [n / 2048, rows, 1],
        256,
        &[out, x_norms, ce, exact_top, row_best, count, ids],
        &[n],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_overflow_fallback",
        [256, rows, 1],
        256,
        &[x_dev, w_dev, out, count],
        &[n, k],
    )?;
    launch(
        &g,
        "nano",
        "nano_refine",
        [512, rows, 1],
        256,
        &[x_dev, w_dev, refined, count, ids],
        &[],
    )?;
    launch(
        &g,
        "nano",
        "nano_best_batch",
        [rows, 1, 1],
        1024,
        &[out, refined, count, ids, got_tok],
        &[0],
    )?;
    let mut got_bytes = vec![0u8; rows as usize * 4];
    g.copy_d2h(got_tok, &mut got_bytes)?;
    assert_eq!(got_bytes, want_bytes, "certified INT8 head argmax mismatch");
    // Verify row 3 actually took the overflow sentinel path while rows 0..2 stayed small.
    let mut cnt_bytes = vec![0u8; rows as usize * 8];
    g.copy_d2h(count, &mut cnt_bytes)?;
    let cnt = |i: usize| u32::from_le_bytes(cnt_bytes[i * 4..i * 4 + 4].try_into().unwrap());
    assert!(cnt(0) >= 1 && cnt(0) <= 64, "row 0 survivors={}", cnt(0));
    assert_eq!(cnt(7), 0xFFFFFFFFu32, "row 3 must set overflow sentinel");
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_cert_q4_head_exact_greedy_and_stochastic() -> Result<()> {
    let g = backend()?;
    let (n, k, rows) = (VOCAB, 3072u32, 4u32);
    let mut w_host = vec![0u8; n as usize * k as usize * 2];
    for r in 0..256usize {
        for c in 0..k as usize {
            let v = (((r * 131 + c * 17) % 251) as f32 - 125.0) / 128.0;
            let b = half::bf16::from_f32(v).to_le_bytes();
            w_host[(r * k as usize + c) * 2] = b[0];
            w_host[(r * k as usize + c) * 2 + 1] = b[1];
        }
    }
    let chunk = 256 * k as usize * 2;
    for blk in 1..(n as usize / 256) {
        w_host.copy_within(0..chunk, blk * chunk);
    }
    let set_row = |buf: &mut [u8], row: usize, scale: f32, bias: f32| {
        for c in 0..k as usize {
            let v = bias + scale * (((c * 29 + row * 7) % 127) as f32 - 63.0) / 64.0;
            let b = half::bf16::from_f32(v).to_le_bytes();
            buf[(row * k as usize + c) * 2] = b[0];
            buf[(row * k as usize + c) * 2 + 1] = b[1];
        }
    };
    set_row(&mut w_host, 17, 1.0, 0.25);
    set_row(&mut w_host, 18, 1.0, 0.249);
    set_row(&mut w_host, 131077, 1.2, -0.3);
    set_row(&mut w_host, 262140, 0.9, 0.4);

    let w_dev = g.alloc(w_host.len())?;
    for (i, part) in w_host.chunks(64 << 20).enumerate() {
        g.copy_h2d(part, w_dev.offset(i * (64 << 20)))?;
    }
    let mut x_f32 = vec![0.0f32; rows as usize * k as usize];
    for c in 0..k as usize {
        x_f32[c] = 0.25 + (((c * 29 + 17 * 7) % 127) as f32 - 63.0) / 64.0;
        x_f32[k as usize + c] = -0.3 + 1.2 * (((c * 29 + 131077 * 7) % 127) as f32 - 63.0) / 64.0;
        x_f32[2 * k as usize + c] =
            0.4 + 0.9 * (((c * 29 + 262140 * 7) % 127) as f32 - 63.0) / 64.0;
    }
    let x_dev = bf(&g, &x_f32)?;

    let ref_logits = g.alloc(rows as usize * n as usize * 4)?;
    let ref_tok = g.alloc(rows as usize * 4)?;
    for r in 0..rows as usize {
        launch(
            &g,
            "gemv",
            "dense_gemv_bf16_fp32out",
            [n / 4, 1, 1],
            256,
            &[
                x_dev.offset(r * k as usize * 2),
                w_dev,
                ref_logits.offset(r * n as usize * 4),
            ],
            &[n, k],
        )?;
    }
    launch(
        &g,
        "nano",
        "nano_best_batch",
        [rows, 1, 1],
        1024,
        &[ref_logits, P::NULL, P::NULL, P::NULL, ref_tok],
        &[0],
    )?;
    let mut want_greedy = vec![0u8; rows as usize * 4];
    g.copy_d2h(ref_tok, &mut want_greedy)?;

    let cq = g.alloc(n as usize * k as usize / 2)?;
    let cm = g.alloc(n as usize * (k as usize / 64) * 4)?;
    let ce = g.alloc(n as usize * 4)?;
    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_q4_pack",
        [n / 16, 1, 1],
        256,
        &[w_dev, cq, cm, ce],
        &[n, k],
    )?;
    let out = g.alloc(rows as usize * n as usize * 4)?;
    let refined = g.alloc(rows as usize * 2048 * 4)?;
    let meta = g.alloc(4096)?;
    let count = g.alloc(rows as usize * 8)?;
    let ids = g.alloc(rows as usize * 2048 * 4)?;
    let got_tok = g.alloc(rows as usize * 4)?;
    let x_norms = meta;
    let exact_top = meta.offset(256);
    let row_best = meta.offset(512);

    // 1. Greedy 0-ULP exact check + overflow fallback (row 3).
    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_q4_init",
        [rows, 1, 1],
        256,
        &[x_dev, x_norms, row_best, count],
        &[k],
    )?;
    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_q4_screen_8",
        [n / 128, 1, 1],
        256,
        &[x_dev, cq, cm, out, row_best],
        &[rows, n, k],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_exact_top",
        [rows, 1, 1],
        64,
        &[x_dev, w_dev, row_best, exact_top],
        &[k],
    )?;
    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_q4_filter_stoch",
        [n / 2048, rows, 1],
        256,
        &[out, x_norms, ce, exact_top, row_best, P::NULL, count, ids],
        &[n],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_overflow_fallback",
        [256, rows, 1],
        256,
        &[x_dev, w_dev, out, count],
        &[n, k],
    )?;
    launch(
        &g,
        "nano",
        "nano_refine",
        [512, rows, 1],
        256,
        &[x_dev, w_dev, refined, count, ids],
        &[],
    )?;
    launch(
        &g,
        "nano",
        "nano_best_batch",
        [rows, 1, 1],
        1024,
        &[out, refined, count, ids, got_tok],
        &[0],
    )?;
    let mut got_greedy = vec![0u8; rows as usize * 4];
    g.copy_d2h(got_tok, &mut got_greedy)?;
    assert_eq!(got_greedy, want_greedy, "certified Q4 head greedy mismatch");
    let mut cnt_bytes = vec![0u8; rows as usize * 8];
    g.copy_d2h(count, &mut cnt_bytes)?;
    let cnt = |i: usize| u32::from_le_bytes(cnt_bytes[i * 4..i * 4 + 4].try_into().unwrap());
    assert!(cnt(0) >= 1 && cnt(0) <= 512, "row 0 survivors={}", cnt(0));
    assert_eq!(cnt(7), 0xFFFFFFFFu32, "row 3 must set overflow sentinel");

    // 2. Stochastic exact FP64 min_p check (mixed greedy, T=1.0 min_p=0.005, T=0.8 min_p=0.0, overflow).
    let mut sp_bytes = Vec::with_capacity(rows as usize * 16);
    for (temp, min_p, u) in [
        (1.0f32, 0.005f32, 0.37f64),
        (0.0f32, 0.0f32, 0.0f64),
        (0.8f32, 0.0f32, 0.63f64),
        (1.0f32, 0.05f32, 0.42f64),
    ] {
        let ub = u.to_bits();
        sp_bytes.extend_from_slice(&temp.to_le_bytes());
        sp_bytes.extend_from_slice(&min_p.to_le_bytes());
        sp_bytes.extend_from_slice(&(ub as u32).to_le_bytes());
        sp_bytes.extend_from_slice(&((ub >> 32) as u32).to_le_bytes());
    }
    let sp_dev = put(&g, &sp_bytes)?;
    launch(
        &g,
        "nano",
        "nano_sample_batch",
        [rows, 1, 1],
        512,
        &[ref_logits, sp_dev, ref_tok],
        &[],
    )?;
    let mut want_stoch = vec![0u8; rows as usize * 4];
    g.copy_d2h(ref_tok, &mut want_stoch)?;

    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_q4_init",
        [rows, 1, 1],
        256,
        &[x_dev, x_norms, row_best, count],
        &[k],
    )?;
    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_q4_screen_8",
        [n / 128, 1, 1],
        256,
        &[x_dev, cq, cm, out, row_best],
        &[rows, n, k],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_exact_top",
        [rows, 1, 1],
        64,
        &[x_dev, w_dev, row_best, exact_top],
        &[k],
    )?;
    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_q4_filter_stoch",
        [n / 2048, rows, 1],
        256,
        &[out, x_norms, ce, exact_top, row_best, sp_dev, count, ids],
        &[n],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_overflow_fallback",
        [256, rows, 1],
        256,
        &[x_dev, w_dev, out, count],
        &[n, k],
    )?;
    launch(
        &g,
        "nano",
        "nano_refine",
        [512, rows, 1],
        256,
        &[x_dev, w_dev, refined, count, ids],
        &[],
    )?;
    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_q4_sample",
        [rows, 1, 1],
        512,
        &[out, refined, count, ids, sp_dev, got_tok],
        &[n],
    )?;
    let mut got_stoch = vec![0u8; rows as usize * 4];
    g.copy_d2h(got_tok, &mut got_stoch)?;
    assert_eq!(got_stoch, want_stoch, "certified Q4 head stochastic mismatch");

    // 3. 8-segment Cauchy-Schwarz AffQ4 greedy + stochastic 0-ULP exactness check.
    let ce8 = g.alloc(n as usize * 8 * 2)?;
    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_q4_pack_seg8",
        [n / 16, 1, 1],
        256,
        &[w_dev, cq, cm, ce8],
        &[n, k],
    )?;
    let exact_top8 = meta.offset(2048);
    let row_best8 = meta.offset(2560);
    for (sp_ptr, want, label) in [
        (P::NULL, &want_greedy, "seg8 greedy"),
        (sp_dev, &want_stoch, "seg8 stoch"),
    ] {
        launch(
            &g,
            "lm_head_cert_q4",
            "lm_head_cert_q4_init_seg8",
            [rows, 1, 1],
            256,
            &[x_dev, x_norms, row_best8, count],
            &[k],
        )?;
        launch(
            &g,
            "lm_head_cert_q4",
            "lm_head_cert_q4_screen_8",
            [n / 128, 1, 1],
            256,
            &[x_dev, cq, cm, out, row_best8],
            &[rows, n, k],
        )?;
        launch(
            &g,
            "lm_head_cert_int8",
            "lm_head_cert_exact_top",
            [rows, 1, 1],
            64,
            &[x_dev, w_dev, row_best8, exact_top8],
            &[k],
        )?;
        launch(
            &g,
            "lm_head_cert_q4",
            "lm_head_cert_q4_filter_seg8",
            [n / 2048, rows, 1],
            256,
            &[out, x_norms, ce8, exact_top8, row_best8, sp_ptr, count, ids],
            &[n],
        )?;
        launch(
            &g,
            "lm_head_cert_q4",
            "lm_head_cert_q4_overflow_8",
            [n / 128, 1, 1],
            256,
            &[x_dev, w_dev, out, count],
            &[rows, n, k],
        )?;
        launch(
            &g,
            "nano",
            "nano_refine",
            [512, rows, 1],
            256,
            &[x_dev, w_dev, refined, count, ids],
            &[],
        )?;
        if sp_ptr.is_null() {
            launch(
                &g,
                "nano",
                "nano_best_batch",
                [rows, 1, 1],
                1024,
                &[out, refined, count, ids, got_tok],
                &[0],
            )?;
        } else {
            launch(
                &g,
                "lm_head_cert_q4",
                "lm_head_cert_q4_sample",
                [rows, 1, 1],
                512,
                &[out, refined, count, ids, sp_dev, got_tok],
                &[n],
            )?;
        }
        let mut got = vec![0u8; rows as usize * 4];
        g.copy_d2h(got_tok, &mut got)?;
        assert_eq!(&got, want, "certified Q4 head {label} mismatch");
    }

    // 4. Verify 3-Tier Dual-Plane 0-ULP Certified AffQ4 (shortlist near-tie, tail hits, and overflow).
    let plane_bytes = n as usize * k as usize / 4;
    let err_bytes = n as usize * 8 * 2;
    let dp_q = g.alloc(plane_bytes * 2)?;
    let dp_s = g.alloc(n as usize * (k as usize / 64) * 4)?;
    let dp_e = g.alloc(err_bytes * 2)?;
    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_q4_pack_dp_seg8",
        [n / 16, 1, 1],
        256,
        &[w_dev, dp_q, dp_q.offset(plane_bytes), dp_s, dp_e, dp_e.offset(err_bytes)],
        &[n, k],
    )?;
    let n_short = 32768u32;
    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_q4_init_seg8",
        [rows, 1, 1],
        256,
        &[x_dev, x_norms, row_best8, count],
        &[k],
    )?;
    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_dp_short_8",
        [n_short / 128, 1, 1],
        256,
        &[x_dev, dp_q, dp_q.offset(plane_bytes), dp_s, out, row_best8],
        &[rows, n_short, k],
    )?;
    launch(
        &g,
        "lm_head_cert_int8",
        "lm_head_cert_exact_top",
        [rows, 1, 1],
        64,
        &[x_dev, w_dev, row_best8, exact_top8],
        &[k],
    )?;
    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_q4_filter_seg8_batch",
        [n_short / 2048, 1, 1],
        256,
        &[out, x_norms, dp_e, exact_top8, row_best8, P::NULL, count, ids],
        &[rows, n_short],
    )?;
    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_dp_tail_8",
        [(n - n_short) / 128, 1, 1],
        256,
        &[
            x_dev,
            dp_q,
            dp_q.offset(plane_bytes),
            dp_s,
            x_norms,
            dp_e,
            dp_e.offset(err_bytes),
            exact_top8,
            count,
            ids,
        ],
        &[rows, n_short, n, k],
    )?;
    launch(
        &g,
        "lm_head_cert_q4",
        "lm_head_cert_q4_overflow_8",
        [n / 128, 1, 1],
        256,
        &[x_dev, w_dev, out, count],
        &[rows, n, k],
    )?;
    launch(
        &g,
        "nano",
        "nano_refine",
        [512, rows, 1],
        256,
        &[x_dev, w_dev, refined, count, ids],
        &[],
    )?;
    launch(
        &g,
        "nano",
        "nano_best_batch",
        [rows, 1, 1],
        1024,
        &[out, refined, count, ids, got_tok],
        &[0],
    )?;
    let mut got_dp = vec![0u8; rows as usize * 4];
    g.copy_d2h(got_tok, &mut got_dp)?;
    assert_eq!(got_dp, want_greedy, "certified Dual-Plane Q4 head mismatch");
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_mtp_k_lane_bookkeeping() -> Result<()> {
    let g = backend()?;
    // Simulate 2 lanes with K=2: lane 0 accepts 2/2, lane 1 accepts 1/2.
    let ids = g.alloc(512 * 4)?;
    let pos = put(
        &g,
        &[
            u32::MAX,
            9 * 64,
            0,
            10,
            100,
            0, // lane 0: slot 0, pos 10, tok 100, parity 0
            1,
            20,
            200,
            1, // lane 1: slot 1, pos 20, tok 200, parity 1
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>(),
    )?;
    // Step 0 drafts: d0 = [101, 201].
    g.copy_h2d(
        &[101u32, 201]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
        ids,
    )?;
    launch(
        &g,
        "nano",
        "nano_lanes_draft_next",
        [1, 1, 1],
        32,
        &[ids, pos],
        &[2, 0],
    )?;
    // Step 1 drafts: d1 = [102, 202].
    g.copy_h2d(
        &[102u32, 202]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
        ids,
    )?;
    launch(
        &g,
        "nano",
        "nano_lanes_pack_k",
        [1, 1, 1],
        32,
        &[ids, pos],
        &[2, 2],
    )?;
    let mut packed = [0u8; 6 * 4];
    g.copy_d2h(ids, &mut packed)?;
    let got: Vec<u32> = packed
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got, vec![100, 101, 102, 200, 201, 202]);
    // Target outputs: lane 0 matches both [101, 102, 103]; lane 1 matches first only [201, 999, 888].
    g.copy_h2d(
        &[101u32, 102, 103, 201, 999, 888]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
        ids,
    )?;
    launch(
        &g,
        "nano",
        "nano_lanes_pick_k",
        [1, 1, 1],
        32,
        &[ids, pos],
        &[2, 2],
    )?;
    let mut out = [0u8; 32 * 4];
    g.copy_d2h(ids.offset(256 * 4), &mut out)?;
    let rec: Vec<u32> = out
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(rec[0], 2);
    assert_eq!(&rec[1..4], &[101, 102, 103]);
    assert_eq!(rec[16], 1);
    assert_eq!(&rec[17..20], &[201, 999, 888]);
    let mut prime_ids = [0u8; 4 * 4];
    g.copy_d2h(ids, &mut prime_ids)?;
    let pids: Vec<u32> = prime_ids
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(pids, vec![101, 102, 201, 999]);
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_moe_nt1() -> Result<()> {
    let g = backend()?;
    // Verify nano_moe_tc_w1_nt1 and nano_moe_tc_w2_nt1 match nano_expert for M=1,4,8.
    let meta = g.alloc(4 * 4096)?;
    for (d, n, k, kname) in [
        (0u32, 4096usize, 768usize, "nano_moe_tc_w1_nt1"),
        (1u32, 768usize, 4096usize, "nano_moe_tc_w2_nt1"),
    ] {
        let codes = g.alloc(17 * n * k / 2)?;
        let sf = g.alloc(17 * n * k / 32)?;
        g.memset(codes, 0x92, 17 * n * k / 2)?;
        g.memset(sf, 120, 17 * n * k / 32)?;
        let input = bf(
            &g,
            &(0..80 * k)
                .map(|i| ((i * 13 % 199) as f32 - 99.) / 256.)
                .collect::<Vec<_>>(),
        )?;
        let (out_ref, out_nt1) = (g.alloc(n * 80 * 2)?, g.alloc(n * 80 * 2)?);
        for slots in [10u32, 40, 80] {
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
            g.memset(out_nt1, 0xff, len)?;
            launch(
                &g,
                "nano",
                kname,
                [192, 1, 1],
                256,
                &[input, codes, sf, meta, out_nt1],
                &[],
            )?;
            let (mut a, mut b) = (vec![0u8; len], vec![0u8; len]);
            g.copy_d2h(out_ref, &mut a)?;
            g.copy_d2h(out_nt1, &mut b)?;
            for (x, y) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
                let (u, v) = (
                    half::bf16::from_le_bytes(x.try_into()?).to_f32(),
                    half::bf16::from_le_bytes(y.try_into()?).to_f32(),
                );
                assert!(
                    (u - v).abs() <= 1e-2 + 1e-2 * u.abs(),
                    "{kname}: {u} vs {v}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_window_select_exact() -> Result<()> {
    let g = backend()?;
    for (n, all_ties) in [
        (2049u32, false),
        (16385, false),
        (65536, false),
        (4096, true),
    ] {
        let mut host = vec![0.0f32; n as usize];
        for (i, v) in host.iter_mut().enumerate() {
            *v = if all_ties {
                if i == 77 { 0.0 } else { 1.0 }
            } else {
                // Mix distinct scores + deliberate exact ties + zeros + negatives.
                let bucket = ((i * 2654435761usize) >> 18) & 16383;
                if i % 11 == 0 {
                    0.0
                } else {
                    (bucket as f32) * 0.001 - 2.0
                }
            };
        }
        let mut order: Vec<usize> = (0..n as usize).collect();
        order.sort_by(|&a, &b| host[b].total_cmp(&host[a]).then_with(|| a.cmp(&b)));
        let mut expect: Vec<u32> = order[..2048].iter().map(|&i| i as u32).collect();
        expect.sort_unstable();
        let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
        let scores = put(&g, &bytes)?;
        let pos = put(&g, &(n - 1).to_le_bytes())?;
        let ids = g.alloc(2048 * 4)?;
        g.memset(ids, 0xff, 2048 * 4)?;
        launch(
            &g,
            "nano",
            "nano_window_select",
            [1, 1, 1],
            1024,
            &[scores, ids, pos],
            &[n, 0],
        )?;
        let mut raw = vec![0u8; 2048 * 4];
        g.copy_d2h(ids, &mut raw)?;
        let got: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(
            got, expect,
            "nano_window_select mismatch for n={n} ties={all_ties}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_df2_fused_norm_rope_and_attn() -> Result<()> {
    let g = backend()?;
    let block = 16usize;
    let max_ctx = 64usize;
    let ctx_len = 80usize; // wraps circular buffer (> max_ctx)
    let ctx_start = ctx_len - max_ctx;

    let mk = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + seed * 13) % 199) as f32 - 99.0) / 128.0)
            .collect()
    };
    let q_init = mk(block * 24 * 128, 1);
    let k_init = mk(block * 8 * 128, 2);
    let v_init = mk(block * 8 * 128, 3);
    let q_nw = bf(&g, &mk(128, 4))?;
    let k_nw = bf(&g, &mk(128, 5))?;
    let kc = bf(&g, &mk(max_ctx * 8 * 128, 6))?;
    let vc = bf(&g, &mk(max_ctx * 8 * 128, 7))?;
    let v_noise = bf(&g, &v_init)?;
    let ctx_args = put(
        &g,
        &[0u32, ctx_len as u32, ctx_start as u32, ctx_start as u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;

    for apply_rope in [0u32, 1u32] {
        let q_ref = bf(&g, &q_init)?;
        let k_ref = bf(&g, &k_init)?;
        let q_fus = bf(&g, &q_init)?;
        let k_fus = bf(&g, &k_init)?;
        let out_ref = g.alloc(block * 24 * 128 * 2)?;
        let out_fus = g.alloc(block * 24 * 128 * 2)?;

        launch(&g, "dflash2_nano", "df2_head_rms_norm_128", [(block * 24) as u32, 1, 1], 32, &[q_ref, q_nw], &[])?;
        launch(&g, "dflash2_nano", "df2_head_rms_norm_128", [(block * 8) as u32, 1, 1], 32, &[k_ref, k_nw], &[])?;
        if apply_rope != 0 {
            launch(&g, "dflash2_nano", "df2_rope_inplace", [block as u32, 24, 1], 64, &[q_ref], &[ctx_len as u32])?;
            launch(&g, "dflash2_nano", "df2_rope_inplace", [block as u32, 8, 1], 64, &[k_ref], &[ctx_len as u32])?;
        }
        launch(
            &g,
            "dflash2_nano",
            "df2_block_attn",
            [24, block as u32, 1],
            128,
            &[q_ref, kc, vc, k_ref, v_noise, out_ref],
            &[ctx_start as u32, ctx_len as u32, max_ctx as u32, block as u32],
        )?;

        launch(
            &g,
            "dflash2_nano",
            "df2_head_norm_rope_dev",
            [block as u32, 32, 1],
            64,
            &[q_fus, k_fus, q_nw, k_nw, ctx_args],
            &[apply_rope],
        )?;
        launch(
            &g,
            "dflash2_nano",
            "df2_block_attn_dev",
            [8, (block / 4) as u32, 1],
            384,
            &[q_fus, kc, vc, k_fus, v_noise, out_fus, ctx_args],
            &[2, max_ctx as u32, block as u32],
        )?;

        let (mut a, mut b) = (vec![0u8; block * 24 * 128 * 2], vec![0u8; block * 24 * 128 * 2]);
        g.copy_d2h(out_ref, &mut a)?;
        g.copy_d2h(out_fus, &mut b)?;
        for (i, (p, q)) in a.chunks_exact(2).zip(b.chunks_exact(2)).enumerate() {
            let u = half::bf16::from_le_bytes(p.try_into()?).to_f32();
            let v = half::bf16::from_le_bytes(q.try_into()?).to_f32();
            assert!(
                (u - v).abs() <= 2e-2 + 2e-2 * u.abs(),
                "df2 fused rope={apply_rope} i={i}: {u} vs {v}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_df2_tree_sample_exact() -> Result<()> {
    let g = backend()?;
    // 4-node tree: root 0 (tok 10) -> children 1 (tok 2) and 2 (tok 5); child 1 -> leaf 3 (tok 7).
    // Verify exact marginal distribution P(Y_0 = v) == p_0(v) over 200 stratified uniforms on
    // BOTH the fast certified candidate path and the full-vocab overflow path!
    let s = 4usize;
    let n_vocab = 64usize;
    let cand_stride = 2048usize;
    let row0_logits: Vec<f32> = (0..n_vocab)
        .map(|v| match v {
            2 => 3.2, // child 1
            5 => 2.8, // child 2
            1 => 2.5, // non-child survivor
            9 => 2.1, // non-child survivor
            _ => -8.0,
        })
        .collect();
    let row1_logits: Vec<f32> = (0..n_vocab)
        .map(|v| if v == 7 { 4.0 } else if v == 3 { 2.0 } else { -8.0 })
        .collect();
    let row_leaf: Vec<f32> = (0..n_vocab).map(|v| if v == 11 { 5.0 } else { -8.0 }).collect();

    let mut full = Vec::with_capacity(s * n_vocab);
    full.extend_from_slice(&row0_logits);
    full.extend_from_slice(&row1_logits);
    full.extend_from_slice(&row_leaf);
    full.extend_from_slice(&row_leaf);
    let full_dev = put(&g, &full.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;

    let mut refined = vec![0.0f32; s * cand_stride];
    let mut ids = vec![0u32; s * cand_stride];
    for (r, row) in [&row0_logits, &row1_logits, &row_leaf, &row_leaf].iter().enumerate() {
        for v in 0..n_vocab {
            refined[r * cand_stride + v] = row[v];
            ids[r * cand_stride + v] = v as u32;
        }
    }
    let ref_dev = put(&g, &refined.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let ids_dev = put(&g, &ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;

    let mut meta = [0i32; 320];
    meta[0..4].copy_from_slice(&[-1, 0, 0, 1]);
    meta[16..20].copy_from_slice(&[0, 1, 1, 2]);
    meta[288..292].copy_from_slice(&[10, 2, 5, 7]);
    let meta_dev = put(&g, &meta.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;

    let temp = 1.0f32;
    let min_p = 0.005f32;
    let params_dev = put(
        &g,
        &[temp.to_bits(), min_p.to_bits(), 0, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    let tok_dev = g.alloc(512 * 4)?;
    let win_dev = g.alloc(16 * 4)?;
    let pos_dev = g.alloc(16)?;
    let spec_dev = g.alloc(8192)?;

    // Exact target probabilities for root row 0 under (temp=1.0, min_p=0.005).
    let max0 = row0_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let w0: Vec<f64> = row0_logits
        .iter()
        .map(|&x| {
            let e = ((x as f64) - max0).exp();
            if e >= min_p as f64 { e } else { 0.0 }
        })
        .collect();
    let z0: f64 = w0.iter().sum();
    let p0: Vec<f64> = w0.iter().map(|&w| w / z0).collect();

    for overflow in [false, true] {
        let mut counts = vec![0u32; s * 2];
        for r in 0..s {
            counts[2 * r] = if overflow { 2049 } else { n_vocab as u32 };
            counts[2 * r + 1] = if overflow { u32::MAX } else { 0 };
        }
        let counts_dev = put(&g, &counts.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        let mut hist = vec![0usize; n_vocab];
        let trials = 200usize;
        for t in 0..trials {
            let u_acc = (t as f64 + 0.5) / (trials as f64);
            let u_draw = (((t * 73 + 19) % trials) as f64 + 0.5) / (trials as f64);
            let mut ubuf = [0u8; 32 * 8];
            for k in 0..16 {
                ubuf[k * 8..k * 8 + 8].copy_from_slice(&u_acc.to_le_bytes());
                ubuf[(16 + k) * 8..(16 + k) * 8 + 8].copy_from_slice(&u_draw.to_le_bytes());
            }
            g.copy_h2d(&ubuf, spec_dev.offset(6336))?;
            launch(
                &g,
                "lm_head_cert_q4",
                "lm_head_cert_q4_tree_sample",
                [1, 1, 1],
                512,
                &[
                    full_dev, ref_dev, counts_dev, ids_dev, meta_dev, spec_dev, params_dev,
                    tok_dev, win_dev, pos_dev,
                ],
                &[s as u32, n_vocab as u32],
            )?;
            let mut out = [0u8; 20];
            g.copy_d2h(tok_dev.offset(256 * 4), &mut out)?;
            let a = u32::from_le_bytes(out[0..4].try_into()?) as usize;
            let y0 = u32::from_le_bytes(out[4..8].try_into()?) as usize;
            assert!(a <= 2 && y0 < n_vocab, "invalid tree sample out a={a} y0={y0}");
            hist[y0] += 1;
        }
        for v in 0..n_vocab {
            let emp = hist[v] as f64 / trials as f64;
            assert!(
                (emp - p0[v]).abs() <= 0.025,
                "tree_sample overflow={overflow} tok={v}: emp={emp:.4} vs exact={:.4}",
                p0[v]
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_df2_batch_kernels_match_single() -> Result<()> {
    let g = backend()?;
    let n_lanes = 3usize;
    let g_blk = 16usize;
    let gh = 4usize;
    let max_ctx = 64usize;
    let max_slots = 4usize;
    let layer_idx = 2usize;

    let mk = |n: usize, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 41 + seed * 17) % 197) as f32 - 98.0) / 128.0)
            .collect()
    };

    // Per-lane config: (slot, anchor, ctx_len, ctx_start)
    let lane_cfg: [(usize, u32, usize, usize); 3] = [
        (3, 5, 19, 0),
        (0, 12, 80, 16), // wrapped circular KV!
        (2, 7, 45, 10),
    ];
    let kv_layer_elems = max_ctx * 8 * 128;
    let total_kv = max_slots * 5 * kv_layer_elems;
    let kc_init = mk(total_kv, 10);
    let vc_init = mk(total_kv, 11);
    let kc_ref = bf(&g, &kc_init)?;
    let vc_ref = bf(&g, &vc_init)?;
    let kc_bat = bf(&g, &kc_init)?;
    let vc_bat = bf(&g, &vc_init)?;

    // 1. Verify df2_cache_ctx_kv_batch matches df2_cache_ctx_kv
    let k_new_init = mk(6 * 8 * 128, 12);
    let v_new_init = mk(6 * 8 * 128, 13);
    let k_new = bf(&g, &k_new_init)?;
    let v_new = bf(&g, &v_new_init)?;
    let q_nw = bf(&g, &mk(128, 14))?;
    let k_nw = bf(&g, &mk(128, 15))?;
    let mut sp_pairs = Vec::new();
    let counts = [2usize, 3usize, 1usize];
    let mut off = 0usize;
    for (b, &(slot, _, ctx_len, _)) in lane_cfg.iter().enumerate() {
        let cnt = counts[b];
        let kc_l = kc_ref.offset((slot * 5 + layer_idx) * kv_layer_elems * 2);
        let vc_l = vc_ref.offset((slot * 5 + layer_idx) * kv_layer_elems * 2);
        launch(
            &g,
            "dflash2_nano",
            "df2_cache_ctx_kv",
            [cnt as u32, 8, 1],
            64,
            &[
                k_new.offset(off * 1024 * 2),
                v_new.offset(off * 1024 * 2),
                k_nw,
                kc_l,
                vc_l,
            ],
            &[ctx_len as u32, max_ctx as u32, 1],
        )?;
        for r in 0..cnt {
            sp_pairs.push(slot as u32);
            sp_pairs.push((ctx_len + r) as u32);
        }
        off += cnt;
    }
    let sp_dev = put(
        &g,
        &sp_pairs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )?;
    launch(
        &g,
        "dflash2_nano",
        "df2_cache_ctx_kv_batch",
        [6, 8, 1],
        64,
        &[k_new, v_new, k_nw, kc_bat, vc_bat, sp_dev],
        &[layer_idx as u32, max_ctx as u32, 1],
    )?;
    let (mut kr, mut kb) = (vec![0u8; total_kv * 2], vec![0u8; total_kv * 2]);
    let (mut vr, mut vb) = (vec![0u8; total_kv * 2], vec![0u8; total_kv * 2]);
    g.copy_d2h(kc_ref, &mut kr)?;
    g.copy_d2h(kc_bat, &mut kb)?;
    g.copy_d2h(vc_ref, &mut vr)?;
    g.copy_d2h(vc_bat, &mut vb)?;
    assert_eq!(kr, kb, "df2_cache_ctx_kv_batch K mismatch");
    assert_eq!(vr, vb, "df2_cache_ctx_kv_batch V mismatch");

    // 2. Verify df2_head_norm_rope_batch + df2_block_attn_batch match single-lane dev kernels
    let q_init = mk(n_lanes * g_blk * 24 * 128, 20);
    let k_init = mk(n_lanes * g_blk * 8 * 128, 21);
    let v_init = mk(n_lanes * g_blk * 8 * 128, 22);
    let q_bat = bf(&g, &q_init)?;
    let k_bat = bf(&g, &k_init)?;
    let v_bat = bf(&g, &v_init)?;
    let out_bat = g.alloc(n_lanes * g_blk * 24 * 128 * 2)?;

    let mut bargs = Vec::new();
    for (b, &(slot, anchor, ctx_len, ctx_start)) in lane_cfg.iter().enumerate() {
        let len_after = ctx_len + counts[b];
        bargs.extend_from_slice(&[anchor, len_after as u32, ctx_start as u32, ctx_start as u32, slot as u32]);
    }
    let bargs_dev = put(&g, &bargs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    launch(
        &g,
        "dflash2_nano",
        "df2_head_norm_rope_batch",
        [(n_lanes * g_blk) as u32, 32, 1],
        64,
        &[q_bat, k_bat, q_nw, k_nw, bargs_dev],
        &[g_blk as u32, 1],
    )?;
    launch(
        &g,
        "dflash2_nano",
        "df2_block_attn_batch",
        [8, (n_lanes * g_blk / 4) as u32, 1],
        384,
        &[q_bat, kc_bat, vc_bat, k_bat, v_bat, out_bat, bargs_dev],
        &[2, layer_idx as u32, max_ctx as u32, g_blk as u32],
    )?;
    let mut got_bat = vec![0u8; n_lanes * g_blk * 24 * 128 * 2];
    g.copy_d2h(out_bat, &mut got_bat)?;

    for (b, &(slot, anchor, ctx_len, ctx_start)) in lane_cfg.iter().enumerate() {
        let len_after = ctx_len + counts[b];
        let qs = bf(&g, &q_init[b * g_blk * 3072..(b + 1) * g_blk * 3072])?;
        let ks = bf(&g, &k_init[b * g_blk * 1024..(b + 1) * g_blk * 1024])?;
        let vs = bf(&g, &v_init[b * g_blk * 1024..(b + 1) * g_blk * 1024])?;
        let os = g.alloc(g_blk * 3072 * 2)?;
        let cargs = put(
            &g,
            &[anchor, len_after as u32, ctx_start as u32, ctx_start as u32]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        launch(&g, "dflash2_nano", "df2_head_norm_rope_dev", [g_blk as u32, 32, 1], 64, &[qs, ks, q_nw, k_nw, cargs], &[1])?;
        let kc_l = kc_bat.offset((slot * 5 + layer_idx) * kv_layer_elems * 2);
        let vc_l = vc_bat.offset((slot * 5 + layer_idx) * kv_layer_elems * 2);
        launch(&g, "dflash2_nano", "df2_block_attn_dev", [8, (g_blk / 4) as u32, 1], 384, &[qs, kc_l, vc_l, ks, vs, os, cargs], &[2, max_ctx as u32, g_blk as u32])?;
        let mut ref_b = vec![0u8; g_blk * 3072 * 2];
        g.copy_d2h(os, &mut ref_b)?;
        let slice = &got_bat[b * g_blk * 3072 * 2..(b + 1) * g_blk * 3072 * 2];
        assert_eq!(slice, ref_b.as_slice(), "df2_block_attn_batch lane {b} mismatch");
    }

    // 3. Verify df2_rms_norm_gather_batch matches df2_rms_norm_3072 on first gh rows per lane
    let nw = bf(&g, &mk(3072, 30))?;
    let norm_bat = g.alloc(n_lanes * gh * 3072 * 2)?;
    launch(
        &g,
        "dflash2_nano",
        "df2_rms_norm_gather_batch",
        [(n_lanes * gh) as u32, 1, 1],
        256,
        &[out_bat, nw, norm_bat],
        &[g_blk as u32, gh as u32],
    )?;
    let mut got_norm = vec![0u8; n_lanes * gh * 3072 * 2];
    g.copy_d2h(norm_bat, &mut got_norm)?;
    for b in 0..n_lanes {
        let nr = g.alloc(gh * 3072 * 2)?;
        launch(
            &g,
            "dflash2_nano",
            "df2_rms_norm_3072",
            [gh as u32, 1, 1],
            256,
            &[out_bat.offset(b * g_blk * 3072 * 2), nw, nr],
            &[],
        )?;
        let mut ref_n = vec![0u8; gh * 3072 * 2];
        g.copy_d2h(nr, &mut ref_n)?;
        assert_eq!(
            &got_norm[b * gh * 3072 * 2..(b + 1) * gh * 3072 * 2],
            ref_n.as_slice(),
            "df2_rms_norm_gather_batch lane {b} mismatch"
        );
    }

    // 4. Verify df2_scatter_batch_drafts lands exact drafts at target_token_buf[128 + 8*b + j]
    let mut raw_out = vec![0u32; n_lanes * 16];
    for b in 0..n_lanes {
        for j in 0..gh {
            raw_out[b * 16 + j] = (1000 * (b + 1) + j) as u32;
        }
    }
    let out_toks = put(&g, &raw_out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    let target_buf = g.alloc(256 * 4)?;
    g.memset(target_buf, 0, 256 * 4)?;
    launch(
        &g,
        "dflash2_nano",
        "df2_scatter_batch_drafts",
        [1, 1, 1],
        32,
        &[out_toks, target_buf],
        &[n_lanes as u32, (gh - 1) as u32],
    )?;
    let mut tbytes = vec![0u8; 256 * 4];
    g.copy_d2h(target_buf, &mut tbytes)?;
    for b in 0..n_lanes {
        for j in 0..(gh - 1) {
            let idx = 128 + 8 * b + j;
            let got = u32::from_le_bytes(tbytes[idx * 4..idx * 4 + 4].try_into()?);
            assert_eq!(got, (1000 * (b + 1) + 1 + j) as u32);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_mtp_tree_topk_and_beam_build() -> Result<()> {
    let g = backend()?;

    // 1. Verify nano_best_draft_topk on 2 rows (row 0: 64 candidates with a duplicate token ID;
    //    row 1: tie-break by smaller token ID + exact softmax prob normalization).
    let rows = 2usize;
    let mut screen = vec![0.0f32; rows * 2048];
    let mut cands = vec![0u32; rows * 2048];
    let counts = [64u32, 0u32, 6u32, 0u32];
    for i in 0..64usize {
        cands[i] = (1000 + i) as u32;
        screen[i] = -5.0 + (i as f32) * 0.01;
    }
    // Inject known top-4 on row 0, plus a duplicate of token 5000 with lower logit.
    cands[5] = 5000;
    screen[5] = 10.0;
    cands[12] = 5000;
    screen[12] = 9.5; // duplicate must be skipped
    cands[20] = 5001;
    screen[20] = 9.0;
    cands[33] = 5002;
    screen[33] = 8.0;
    cands[41] = 5003;
    screen[41] = 7.0;

    // Row 1: exact tie at 4.0 between tokens 300 and 200 -> 200 must win!
    let r1_ids = [400u32, 300, 200, 500, 100, 600];
    let r1_vals = [1.0f32, 4.0, 4.0, 2.0, 3.0, 0.0];
    cands[2048..2054].copy_from_slice(&r1_ids);
    screen[2048..2054].copy_from_slice(&r1_vals);

    let scr_dev = put(
        &g,
        &screen.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )?;
    let cnt_dev = put(
        &g,
        &counts.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )?;
    let cid_dev = put(
        &g,
        &cands.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )?;
    let tok_dev = g.alloc(512 * 4)?;
    let top_ids_dev = g.alloc(64 * 4)?;
    let top_probs_dev = g.alloc(64 * 4)?;

    launch(
        &g,
        "nano",
        "nano_best_draft_topk",
        [rows as u32, 1, 1],
        256,
        &[scr_dev, cnt_dev, cid_dev, tok_dev, top_ids_dev, top_probs_dev],
        &[],
    )?;

    let mut raw_ids = vec![0u8; 8 * 4];
    let mut raw_probs = vec![0u8; 8 * 4];
    let mut raw_toks = vec![0u8; 2 * 4];
    g.copy_d2h(top_ids_dev, &mut raw_ids)?;
    g.copy_d2h(top_probs_dev, &mut raw_probs)?;
    g.copy_d2h(tok_dev, &mut raw_toks)?;
    let r_u32 = |buf: &[u8], i: usize| u32::from_le_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap());
    let r_f32 = |buf: &[u8], i: usize| f32::from_le_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap());

    assert_eq!(r_u32(&raw_toks, 0), 5000);
    assert_eq!(
        [r_u32(&raw_ids, 0), r_u32(&raw_ids, 1), r_u32(&raw_ids, 2), r_u32(&raw_ids, 3)],
        [5000, 5001, 5002, 5003]
    );
    assert!(r_f32(&raw_probs, 0) > r_f32(&raw_probs, 1));
    assert!(r_f32(&raw_probs, 1) > r_f32(&raw_probs, 2));
    assert_eq!(r_u32(&raw_toks, 1), 200);
    assert_eq!(
        [r_u32(&raw_ids, 4), r_u32(&raw_ids, 5), r_u32(&raw_ids, 6), r_u32(&raw_ids, 7)],
        [200, 300, 100, 500]
    );
    let r1_sum: f32 = r1_vals.iter().map(|&v| (v - 4.0).exp()).sum();
    assert!((r_f32(&raw_probs, 4) - 1.0 / r1_sum).abs() < 1e-5);

    // 2. Verify 3-step B=2, D=3, S=8 beam tree build including in-place hidden gather when both
    //    depth-2 winners come from beam 1!
    let x_init: Vec<f32> = (0..2 * 3072)
        .map(|i| if i < 3072 { 1.5 } else { -2.5 })
        .collect();
    let x_dev = bf(&g, &x_init)?;
    let mtp_buf = g.alloc(4096)?;
    let tree_meta = g.alloc(2048)?;
    let pos_dev = put(
        &g,
        &[u32::MAX, 9 * 64, 0, 19, 777, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    let tmp_ids_ptr = mtp_buf.offset(384 * 4);
    let tmp_probs_ptr = mtp_buf.offset(448 * 4);

    // Step 0 top-4: [10 (0.50), 20 (0.45), 30 (0.04), 40 (0.01)]
    g.copy_h2d(
        &[10u32, 20, 30, 40].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        tmp_ids_ptr,
    )?;
    g.copy_h2d(
        &[0.50f32, 0.45, 0.04, 0.01].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        tmp_probs_ptr,
    )?;
    launch(
        &g,
        "nano",
        "nano_mtp_tree_step_init",
        [1, 1, 1],
        256,
        &[x_dev, tok_dev, pos_dev, mtp_buf, tree_meta],
        &[2],
    )?;

    // Check slot(2)[1] received copy of slot(2)[0] (= 1.5), and ids[0..2] = [10, 20], p[3] = 20.
    let mut xb = vec![0u8; 2 * 3072 * 2];
    g.copy_d2h(x_dev, &mut xb)?;
    assert_eq!(half::bf16::from_le_bytes([xb[3072 * 2], xb[3072 * 2 + 1]]).to_f32(), 1.5);

    // Overwrite x_dev with distinct hidden states for beam 0 (3.0) and beam 1 (-4.0).
    let x_step1: Vec<f32> = (0..2 * 3072)
        .map(|i| if i < 3072 { 3.0 } else { -4.0 })
        .collect();
    let x_step1_dev = bf(&g, &x_step1)?;
    g.copy_d2d_async(x_step1_dev, x_dev, 2 * 3072 * 2, g.default_stream())?;

    // Step 1 top-4 for beam 0 (tok 10, p=0.50) and beam 1 (tok 20, p=0.45):
    // Make BOTH top depth-2 nodes come from beam 1 (p=0.45*0.55=0.2475 and 0.45*0.40=0.1800)
    // vs beam 0's best (0.50*0.30=0.1500) to stress in-place gather sb0=1, sb1=1!
    g.copy_h2d(
        &[101u32, 102, 103, 104, 201, 202, 203, 204]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        tmp_ids_ptr,
    )?;
    g.copy_h2d(
        &[0.30f32, 0.25, 0.25, 0.20, 0.55, 0.40, 0.03, 0.02]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        tmp_probs_ptr,
    )?;
    launch(
        &g,
        "nano",
        "nano_mtp_tree_step_advance",
        [1, 1, 1],
        256,
        &[x_dev, tok_dev, pos_dev, mtp_buf, tree_meta],
        &[2, 1, 1],
    )?;

    // Verify both beam 0 and beam 1 now hold beam 1's hidden state (-4.0), and ids = [201, 202].
    g.copy_d2h(x_dev, &mut xb)?;
    assert_eq!(half::bf16::from_le_bytes([xb[0], xb[1]]).to_f32(), -4.0);
    assert_eq!(half::bf16::from_le_bytes([xb[3072 * 2], xb[3072 * 2 + 1]]).to_f32(), -4.0);
    g.copy_d2h(tok_dev, &mut raw_toks)?;
    assert_eq!([r_u32(&raw_toks, 0), r_u32(&raw_toks, 1)], [201, 202]);

    // Step 2 top-4 for [201 (p=0.2475), 202 (p=0.1800)]:
    g.copy_h2d(
        &[2011u32, 2012, 2013, 2014, 2021, 2022, 2023, 2024]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        tmp_ids_ptr,
    )?;
    g.copy_h2d(
        &[0.80f32, 0.10, 0.05, 0.05, 0.90, 0.05, 0.03, 0.02]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        tmp_probs_ptr,
    )?;
    launch(
        &g,
        "nano",
        "nano_mtp_tree_step_advance",
        [1, 1, 1],
        256,
        &[x_dev, tok_dev, pos_dev, mtp_buf, tree_meta],
        &[2, 2, 0],
    )?;

    // Build final S=8 tree. Top-7 non-root cumulative probabilities are:
    //   10 (0.50), 20 (0.45), 201 (0.2475), 2011 (0.198), 202 (0.180), 2021 (0.162), 101 (0.150)!
    launch(
        &g,
        "nano",
        "nano_mtp_tree_build_final",
        [1, 1, 1],
        32,
        &[tok_dev, pos_dev, mtp_buf, tree_meta],
        &[8, 0],
    )?;

    let mut tm = vec![0u8; 320 * 4];
    let mut pb = vec![0u8; 6 * 4];
    g.copy_d2h(tree_meta, &mut tm)?;
    g.copy_d2h(pos_dev, &mut pb)?;
    let r_i32 = |buf: &[u8], i: usize| i32::from_le_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap());

    assert_eq!(r_i32(&pb, 0), -8);
    assert_eq!(r_i32(&pb, 3), 20);
    let mut toks: Vec<i32> = (0..8).map(|r| r_i32(&tm, 288 + r)).collect();
    assert_eq!(toks[0], 777);
    // Check DFS pre-order + ancestor table invariant for every row.
    for r in 0..8usize {
        let par = r_i32(&tm, r);
        let dep = r_i32(&tm, 16 + r);
        if r == 0 {
            assert_eq!(par, -1);
            assert_eq!(dep, 0);
        } else {
            assert!(par >= 0 && (par as usize) < r, "non-DFS parent {par} at row {r}");
            assert_eq!(dep, r_i32(&tm, 16 + par as usize) + 1);
        }
        assert_eq!(r_i32(&tm, 32 + r * 16), 0);
        assert_eq!(r_i32(&tm, 32 + r * 16 + dep as usize), r as i32);
    }
    toks.sort_unstable();
    assert_eq!(toks, vec![10, 20, 101, 201, 202, 777, 2011, 2021]);
    Ok(())
}
