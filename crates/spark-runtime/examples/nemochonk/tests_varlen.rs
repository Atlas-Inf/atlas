// SPDX-License-Identifier: AGPL-3.0-only
//! Device checks for chunked TC GDP varlen, parity lane banks, and 64x64 indexer.
use super::super::tests::{bf, put};
use super::super::*;

#[test]
#[ignore = "requires idle SM121"]
fn device_gdp_chunk_tc_and_varlen() -> Result<()> {
    let g = backend()?;
    let f = |n: usize, a: usize| -> Vec<f32> {
        (0..n)
            .map(|i| ((i * a % 127) as f32 - 63.) / 128.)
            .collect()
    };
    let lens = [1usize, 17, 35];
    let total: usize = lens.iter().sum();
    let q_raw = f(total * 3072, 17);
    let k_raw = f(total * 9216, 13);
    let v_raw = f(total * 4608, 19);
    let beta_raw = f(total * 72, 9);
    let decay_raw = f(total * 24, 3);
    let alog = bf(&g, &f(24, 2))?;
    let bias = bf(&g, &f(24, 5))?;
    let q = bf(&g, &q_raw)?;
    let k = bf(&g, &k_raw)?;
    let v = bf(&g, &v_raw)?;
    let beta = bf(&g, &beta_raw)?;
    let decay = bf(&g, &decay_raw)?;
    let s_ref = g.alloc(3 * forward::REC)?;
    let s_tc = g.alloc(3 * forward::REC)?;
    g.memset(s_ref, 0, 3 * forward::REC)?;
    g.memset(s_tc, 0, 3 * forward::REC)?;
    let y_ref = g.alloc(total * 1536 * 4)?;
    let y_tc = g.alloc(total * 1536 * 4)?;
    let mut segs = Vec::new();
    let mut tok0 = 0usize;
    for (slot, &len) in lens.iter().enumerate() {
        segs.extend([slot as u32, tok0 as u32, len as u32, 0u32]);
        launch(
            &g,
            "nano",
            "nano_gdp",
            [24, 8, 1],
            256,
            &[
                q.offset(tok0 * 3072 * 2),
                k.offset(tok0 * 9216 * 2),
                v.offset(tok0 * 4608 * 2),
                beta.offset(tok0 * 72 * 2),
                decay.offset(tok0 * 24 * 2),
                alog,
                bias,
                s_ref.offset(slot * forward::REC),
                y_ref.offset(tok0 * 1536 * 4),
                P::NULL,
            ],
            &[len as u32],
        )?;
        tok0 += len;
    }
    let segs_dev = put(
        &g,
        &segs
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    launch(
        &g,
        "nano",
        "nano_gdp_chunk_tc",
        [4, 24, 3],
        256,
        &[
            q,
            k,
            v,
            beta,
            decay,
            alog,
            bias,
            s_tc,
            P::NULL,
            y_tc,
            segs_dev,
        ],
        &[total as u32],
    )?;
    let (mut a, mut b) = (vec![0u8; total * 1536 * 4], vec![0u8; total * 1536 * 4]);
    g.copy_d2h(y_ref, &mut a)?;
    g.copy_d2h(y_tc, &mut b)?;
    for (i, (x, y)) in a.chunks_exact(4).zip(b.chunks_exact(4)).enumerate() {
        let (u, v) = (
            f32::from_le_bytes(x.try_into()?),
            f32::from_le_bytes(y.try_into()?),
        );
        assert!((u - v).abs() < 2e-3, "gdp_chunk_tc y[{i}]: {u} vs {v}");
    }
    for slot in 0..3 {
        let (mut sa, mut sb) = (vec![0u8; forward::STATE], vec![0u8; forward::STATE]);
        g.copy_d2h(s_ref.offset(slot * forward::REC), &mut sa)?;
        g.copy_d2h(s_tc.offset(slot * forward::REC), &mut sb)?;
        for (i, (x, y)) in sa.chunks_exact(4).zip(sb.chunks_exact(4)).enumerate() {
            let (u, v) = (
                f32::from_le_bytes(x.try_into()?),
                f32::from_le_bytes(y.try_into()?),
            );
            assert!(
                (u - v).abs() < 2e-3,
                "gdp_chunk_tc state[{slot}][{i}]: {u} vs {v}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_lanes_parity() -> Result<()> {
    let g = backend()?;
    let f = |n: usize, a: usize| -> Vec<f32> {
        (0..n)
            .map(|i| ((i * a % 127) as f32 - 63.) / 128.)
            .collect()
    };
    let (q, k, v) = (
        bf(&g, &f(4 * 3072, 7))?,
        bf(&g, &f(4 * 9216, 11))?,
        bf(&g, &f(4 * 4608, 13))?,
    );
    let (beta, decay) = (bf(&g, &f(4 * 72, 5))?, bf(&g, &f(4 * 24, 3))?);
    let (alog, bias) = (bf(&g, &f(24, 2))?, bf(&g, &f(24, 5))?);
    let rec = g.alloc(2 * forward::REC)?;
    let sav = g.alloc(2 * forward::REC)?;
    g.memset(rec, 0, 2 * forward::REC)?;
    g.memset(sav, 0, 2 * forward::REC)?;
    let y_lanes = g.alloc(4 * 1536 * 4)?;
    // Lane 0 (slot 0, parity 0): reads rec[0], writes row0->rec[0], row1->sav[0].
    // Lane 1 (slot 1, parity 1): reads sav[1], writes row0->sav[1], row1->rec[1].
    let cmd = [(-2i32) as u32, 0, 0, 0, 0, 0, 1, 0, 0, 1];
    let pdev = put(
        &g,
        &cmd.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
    )?;
    launch(
        &g,
        "nano",
        "nano_gdp_lanes",
        [24, 8, 2],
        256,
        &[q, k, v, beta, decay, alog, bias, rec, y_lanes, sav, pdev],
        &[],
    )?;
    // Reference: run nano_gdp(rows=2) on lane 1 inputs into a fresh buffer.
    let (ref_s1, ref_s0, y_ref) = (
        g.alloc(forward::STATE)?,
        g.alloc(forward::STATE)?,
        g.alloc(2 * 1536 * 4)?,
    );
    g.memset(ref_s1, 0, forward::STATE)?;
    launch(
        &g,
        "nano",
        "nano_gdp",
        [24, 8, 1],
        256,
        &[
            q.offset(2 * 3072 * 2),
            k.offset(2 * 9216 * 2),
            v.offset(2 * 4608 * 2),
            beta.offset(2 * 72 * 2),
            decay.offset(2 * 24 * 2),
            alog,
            bias,
            ref_s1,
            y_ref,
            ref_s0,
        ],
        &[2],
    )?;
    for (p1, p2, len) in [
        (sav.offset(forward::REC), ref_s0, forward::STATE),
        (rec.offset(forward::REC), ref_s1, forward::STATE),
        (y_lanes.offset(2 * 1536 * 4), y_ref, 2 * 1536 * 4),
    ] {
        let (mut a, mut b) = (vec![0u8; len], vec![0u8; len]);
        g.copy_d2h(p1, &mut a)?;
        g.copy_d2h(p2, &mut b)?;
        assert_eq!(a, b, "parity bank mismatch");
    }
    // Also verify nano_index_tile64 matches nano_index_tile bit-for-bit across causal boundary.
    let (rows, cap) = (70u32, 2200u32);
    let q_idx = bf(&g, &f((rows * 512) as usize, 17))?;
    let g_idx = bf(&g, &f((rows * 4) as usize, 13))?;
    let cache = bf(&g, &f((cap * 640) as usize, 11))?;
    let p_idx = put(&g, &2020u32.to_le_bytes())?;
    let (sc1, sc2) = (
        g.alloc((rows * cap * 4) as usize)?,
        g.alloc((rows * cap * 4) as usize)?,
    );
    g.memset(sc1, 0, (rows * cap * 4) as usize)?;
    g.memset(sc2, 0, (rows * cap * 4) as usize)?;
    launch(
        &g,
        "nano",
        "nano_index_tile",
        [(2020 + rows).div_ceil(64), rows.div_ceil(16), 1],
        128,
        &[q_idx, g_idx, cache, sc1, p_idx],
        &[cap, 0, rows],
    )?;
    launch(
        &g,
        "nano",
        "nano_index_tile64",
        [(2020 + rows).div_ceil(64), rows.div_ceil(64), 1],
        256,
        &[q_idx, g_idx, cache, sc2, p_idx],
        &[cap, 0, rows],
    )?;
    let (mut s1, mut s2) = (
        vec![0u8; (rows * cap * 4) as usize],
        vec![0u8; (rows * cap * 4) as usize],
    );
    g.copy_d2h(sc1, &mut s1)?;
    g.copy_d2h(sc2, &mut s2)?;
    assert_eq!(s1, s2, "nano_index_tile64 mismatch");
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_sample_batch() -> Result<()> {
    let g = backend()?;
    let rows = 5usize;
    let mut logits = vec![-20.0f32; rows * VOCAB as usize];
    for r in 0..rows {
        let base = r * VOCAB as usize;
        logits[base + 17] = -1.0;
        logits[base + 8192 + 5] = 0.0;
        logits[base + 3 * 8192 + 123] = -0.25;
        logits[base + 31 * 8192 + 8191] = -0.5;
    }
    logits[4 * VOCAB as usize + 999] = f32::NAN;
    let raw: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let d_logits = put(&g, &raw)?;
    let cases: &[(f32, f32, f64)] = &[
        (0.0, 0.0, 0.0),
        (0.8, 0.05, 0.0),
        (0.8, 0.05, 0.42),
        (1.0, 0.0, 0.999999),
        (0.8, 0.0, 0.5),
    ];
    let mut pbytes = Vec::new();
    for &(t, mp, u) in cases {
        let ub = u.to_bits();
        pbytes.extend_from_slice(&t.to_le_bytes());
        pbytes.extend_from_slice(&mp.to_le_bytes());
        pbytes.extend_from_slice(&(ub as u32).to_le_bytes());
        pbytes.extend_from_slice(&((ub >> 32) as u32).to_le_bytes());
    }
    let d_params = put(&g, &pbytes)?;
    let d_out = g.alloc(rows * 4)?;
    launch(
        &g,
        "nano",
        "nano_sample_batch",
        [rows as u32, 1, 1],
        512,
        &[d_logits, d_params, d_out],
        &[],
    )?;
    let mut got_bytes = vec![0u8; rows * 4];
    g.copy_d2h(d_out, &mut got_bytes)?;
    let got: Vec<u32> = got_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got[0], 8192 + 5, "greedy argmax");
    assert_eq!(got[4], VOCAB, "NaN sentinel");
    for r in 1..4 {
        let row_bytes = &raw[r * VOCAB as usize * 4..(r + 1) * VOCAB as usize * 4];
        let expected = sampling::draw(row_bytes, [cases[r].0, cases[r].1], cases[r].2)?;
        assert_eq!(got[r], expected, "sample row {r}");
    }
    Ok(())
}
