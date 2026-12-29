// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
#[test]
fn layout() {
    let p = plan(PATTERN).unwrap();
    assert_eq!(p.len(), 40);
    assert_eq!(p.iter().filter(|b| b.sparse).count(), 8);
    assert_eq!(p.iter().filter(|b| b.ffn == Some(b'E')).count(), 28);
    assert_eq!(p.iter().filter(|b| b.ffn == Some(b'-')).count(), 4);
    assert_eq!(p[0].ffn_key(), 1);
    assert_eq!(p[3].ffn_key(), 5);
    assert!(plan("E").is_err());
    assert!(plan("MEE").is_err());
}
#[test]
fn bounds() {
    assert!(validate(&[1, 2], 1, 3).is_ok());
    assert!(validate(&[], 1, 1).is_err());
    assert!(validate(&[VOCAB], 1, 2).is_err());
    assert!(validate(&[1, 2], 2, 3).is_err());
    assert!(validate(&[1], 0, 8).is_err());
}

use half::bf16;
pub(super) fn put(g: &dyn GpuBackend, bytes: &[u8]) -> Result<P> {
    let p = g.alloc(bytes.len())?;
    g.copy_h2d(bytes, p)?;
    Ok(p)
}
pub(super) fn floats(g: &dyn GpuBackend, v: &[f32]) -> Result<P> {
    put(
        g,
        &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
    )
}
pub(super) fn bf(g: &dyn GpuBackend, v: &[f32]) -> Result<P> {
    put(
        g,
        &v.iter()
            .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>(),
    )
}
#[test]
#[ignore = "requires idle SM121"]
fn device_gdp() -> Result<()> {
    // Independent scalar delta recurrence. Non-orthogonal update vectors,
    // nonzero initial state and two rows catch time and decay ordering errors.
    let g = backend()?;
    let values = |len: usize, seed: usize| {
        (0..len)
            .map(|i| (((i * seed + 11) % 31) as f32 - 15.) / 16.)
            .collect::<Vec<_>>()
    };
    let q = values(2 * 3072, 11);
    let k = values(2 * 9216, 5);
    let v = values(2 * 4608, 13);
    let mut state = values(24 * 64 * 128, 9);
    let h = floats(&g, &state)?;
    let saved = g.alloc(forward::STATE)?;
    let zeros = bf(&g, &[0.; 144])?;
    let y = g.alloc(2 * 1536 * 4)?;
    launch(
        &g,
        "nano",
        "nano_gdp",
        [24, 8, 1],
        256,
        &[
            bf(&g, &q)?,
            bf(&g, &k)?,
            bf(&g, &v)?,
            zeros,
            zeros,
            zeros,
            zeros,
            h,
            y,
            saved,
        ],
        &[2],
    )?;
    let mut buf = vec![0; 2 * 1536 * 4];
    g.copy_d2h(y, &mut buf)?;
    let norm = |x: &[f32]| (x.iter().map(|a| a * a).sum::<f32>() + 1.0e-6_f32).sqrt();
    let dot = |x: &[f32], z: &[f32]| x.iter().zip(z).map(|(a, b)| a * b).sum::<f32>();
    let mut checkpoint = vec![0; forward::STATE];
    g.copy_d2h(saved, &mut checkpoint)?;
    for head in 0..48 {
        if head == 24 {
            for (val, raw) in state.iter().zip(checkpoint.chunks_exact(4)) {
                assert!((val - f32::from_le_bytes(raw.try_into()?)).abs() < 2.0e-5_f32);
            }
        }
        let query = &q[head * 128..][..128];
        for i in 0..64 {
            let st = &mut state[(head % 24 * 64 + i) * 128..][..128];
            for a in st.iter_mut() {
                *a *= 0.5;
            }
            for step in 0..3 {
                let j = head * 3 + step;
                let key = &k[j * 128..][..128];
                let update = (v[j * 64 + i] - dot(st, key) / norm(key)) * 0.5;
                for l in 0..128 {
                    st[l] += key[l] * update / norm(key);
                }
            }
            let expected = dot(st, query) / norm(query) / 128f32.sqrt();
            let got = f32::from_le_bytes(buf[(head * 64 + i) * 4..][..4].try_into()?);
            assert!((got - expected).abs() < 2.0e-5_f32, "{got} vs {expected}");
        }
    }
    Ok(())
}
#[test]
#[ignore = "requires idle SM121"]
fn device_route_and_mx() -> Result<()> {
    let g = backend()?;
    let b = floats(
        &g,
        &(0..512)
            .map(|i| if i == 500 { 1. } else { 0. })
            .collect::<Vec<_>>(),
    )?;
    let ids = g.alloc(40)?;
    let mix = g.alloc(40)?;
    launch(
        &g,
        "nano",
        "nano_route",
        [1, 1, 1],
        512,
        &[floats(&g, &[0.; 512])?, b, ids, mix],
        &[],
    )?;
    let mut result = [0; 40];
    g.copy_d2h(ids, &mut result)?;
    for (j, id) in [500u32, 0, 1, 2, 3, 4, 5, 6, 7, 8].iter().enumerate() {
        assert_eq!(&result[j * 4..][..4], id.to_le_bytes());
    }
    g.copy_d2h(mix, &mut result)?;
    for x in result.chunks_exact(4) {
        assert!((f32::from_le_bytes(x.try_into()?) - 0.316).abs() < 1e-6);
    }
    let z = put(&g, &[0; 4])?;
    let y = g.alloc(4096 * 2)?;
    let a = bf(&g, &[1.; 768])?;
    // Alternating +1 and -0.5 at 2^-6. Pre-activation dot is exactly 3.
    let codes = put(&g, &vec![0x92; 4096 * 384])?;
    let scales = put(&g, &vec![121; 4096 * 24])?;
    launch(
        &g,
        "nano",
        "nano_expert",
        [512, 1, 1],
        256,
        &[a, codes, scales, z, y],
        &[0],
    )?;
    let mut got = [0; 8192];
    g.copy_d2h(y, &mut got)?;
    let refval = bf16::from_f32((16. * (3f32 / 16.).tanh()).powi(2)).to_le_bytes();
    assert!(got.chunks_exact(2).all(|x| x == refval));
    Ok(())
}
#[test]
#[ignore = "requires idle SM121"]
fn device_sparse_boundary() -> Result<()> {
    let g = backend()?;
    let pos = put(&g, &2048u32.to_le_bytes())?;
    let mut scores = [1.; 2049];
    scores[42] = 0.;
    let ids = g.alloc(2048 * 4)?;
    launch(
        &g,
        "nano",
        "nano_select",
        [1, 1, 1],
        1024,
        &[floats(&g, &scores)?, ids, pos],
        &[2049],
    )?;
    let mut selected = [0; 8192];
    g.copy_d2h(ids, &mut selected)?;
    for (j, bytes) in selected.chunks_exact(4).enumerate() {
        assert_eq!(
            u32::from_le_bytes(bytes.try_into()?) as usize,
            j + usize::from(j >= 42)
        );
    }
    let mut cache = vec![1.; 2049 * 640];
    cache[42 * 640..43 * 640].fill(32.);
    let partial = g.alloc(16 * 16 * 258 * 4)?;
    let out = g.alloc(4096 * 2)?;
    launch(
        &g,
        "nano",
        "nano_mqa",
        [16, 16, 1],
        256,
        &[bf(&g, &[0.; 4096])?, bf(&g, &cache)?, ids, pos, partial],
        &[],
    )?;
    launch(
        &g,
        "nano",
        "nano_merge",
        [16, 1, 1],
        256,
        &[partial, pos, out],
        &[],
    )?;
    let mut got = [0; 8192];
    g.copy_d2h(out, &mut got)?;
    assert!(got.chunks_exact(2).all(|b| b == bf16::ONE.to_le_bytes()));
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_vocab_pair_and_gather() -> Result<()> {
    let g = backend()?;
    let vals = |len: usize, seed: usize| {
        (0..len)
            .map(|i| (((i * seed + 7) % 137) as f32 - 68.) / 71.)
            .collect::<Vec<_>>()
    };
    let w = bf(&g, &vals(3072 * 8, 19))?;
    let x = bf(&g, &vals(3072 * 2, 31))?;
    let pair = g.alloc(VOCAB as usize * 8)?;
    let gathered = g.alloc(2 * 2048 * 4)?;
    let mut candidates = vec![0u32; 4096];
    for r in [0, 2048] {
        candidates[r] = 5;
        candidates[r + 512] = 2;
        candidates[r + 513] = 7;
    }
    let ints = |v: &[u32]| {
        put(
            &g,
            &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        )
    };
    let counts = ints(&[1, 2, 1, 2])?;
    let ids = ints(&candidates)?;
    launch(
        &g,
        "nano",
        "nano_head_pair",
        [2, 1, 1],
        256,
        &[x, w, pair],
        &[],
    )?;
    launch(
        &g,
        "nano",
        "nano_refine",
        [1, 2, 1],
        256,
        &[x, w, gathered, counts, ids],
        &[],
    )?;
    let single = g.alloc(32)?;
    for r in 0..2 {
        launch(
            &g,
            "gemv",
            "dense_gemv_bf16_fp32out",
            [2, 1, 1],
            256,
            &[x.offset(r * 6144), w, single],
            &[8, 3072],
        )?;
        let mut expected = [0; 32];
        let mut actual = [0; 32];
        g.copy_d2h(single, &mut expected)?;
        g.copy_d2h(pair.offset(r * VOCAB as usize * 4), &mut actual)?;
        assert_eq!(actual, expected);
        g.copy_d2h(gathered.offset(r * 8192), &mut actual[..12])?;
        for (i, j) in [5, 2, 7].into_iter().enumerate() {
            assert_eq!(actual[4 * i..][..4], expected[4 * j..][..4]);
        }
    }
    Ok(())
}

#[test]
fn prompt_schedule() {
    for n in [1, 7, 8, 9, 31, 32, 129, 2048, 4095, 4096, 4097, 32768] {
        let mut rem = n;
        while rem > 0 {
            let size = forward::tile(rem, 4096);
            assert!(size <= 4096 && size > 0 && size <= rem);
            assert!(size <= 8 || size >= 32);
            rem -= size;
        }
        assert!(forward::tile(n, 8) <= 8);
    }
}
#[test]
#[ignore = "requires idle SM121"]
fn device_expert_groups() -> Result<()> {
    let g = backend()?;
    // Strided non-contiguous and heavily skewed assignments, with empty
    // experts, partial tiles and repeated token slots. Both orientations.
    let m = 67;
    let choices: Vec<u32> = (0..m * 10)
        .map(|i| if i % 3 == 0 { 4 } else { i as u32 % 3 })
        .collect();
    let ids = put(
        &g,
        &choices
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let tmp = g.alloc(1 << 20)?;
    forward::group(&g, ids, tmp, m as u32, 64)?;
    for (n, k, down) in [(4096, 768, 0u32), (768, 4096, 1)] {
        let bytes: Vec<_> = (0..5 * n * k / 2)
            .map(|i| ((i * 71 + i / (k / 2) + 9) % 256) as u8)
            .collect();
        let w = put(&g, &bytes)?;
        let sc = put(
            &g,
            &(0..5 * n * k / 32)
                .map(|i| 120 + (i % 5) as u8)
                .collect::<Vec<_>>(),
        )?;
        let x = bf(
            &g,
            &(0..k * m * 10)
                .map(|i| ((i * 17 % 31) as f32 - 15.) / 32.)
                .collect::<Vec<_>>(),
        )?;
        let y = g.alloc(m * 10 * n * 2)?;
        let reference = g.alloc(m * 10 * n * 2)?;
        launch(
            &g,
            "nano",
            "nano_expert",
            [(n / 8) as u32, (10 * m) as u32, 1],
            256,
            &[x, w, sc, ids, reference],
            &[down],
        )?;
        forward::grouped(&g, [x, w, sc, tmp, y], m as u32, down)?;
        let mut a = vec![0; m * 10 * n * 2];
        let mut b = a.clone();
        g.copy_d2h(y, &mut a)?;
        g.copy_d2h(reference, &mut b)?;
        assert!(
            a == b,
            "grouped output disagrees on exactly representable sums, down={down}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires idle SM121"]
fn device_prompt_index() -> Result<()> {
    let g = backend()?;
    let cap = 2092;
    let pos = put(&g, &2040u32.to_le_bytes())?;
    let seq = |n: usize, s: usize| {
        bf(
            &g,
            &(0..n)
                .map(|i| ((i * s % 59) as f32 - 29.) / 16.)
                .collect::<Vec<_>>(),
        )
    };
    let cache = seq(cap * 640, 11)?;
    let q = seq(37 * 512, 31)?;
    let gates = seq(37 * 4, 7)?;
    let a = g.alloc(37 * cap * 4)?;
    let b = g.alloc(37 * cap * 4)?;
    launch(
        &g,
        "nano",
        "nano_scores",
        [256, 37, 1],
        256,
        &[q, gates, cache, a, pos],
        &[cap as u32],
    )?;
    launch(
        &g,
        "nano",
        "nano_index_tile",
        [(cap as u32).div_ceil(64), 2, 1],
        128,
        &[q, gates, cache, b, pos],
        &[cap as u32, 9, 28],
    )?;
    let mut expected = vec![0; cap * 4];
    let mut actual = expected.clone();
    for i in 0..28 {
        let n = (2040 + i + 10) * 4;
        g.copy_d2h(a.offset((i + 9) * cap * 4), &mut expected[..n])?;
        g.copy_d2h(b.offset(i * cap * 4), &mut actual[..n])?;
        assert!(expected[..n] == actual[..n], "wrong index score on row {i}");
    }
    Ok(())
}
#[test]
#[ignore = "requires idle SM121"]
fn device_draft_handoff() -> Result<()> {
    let g = backend()?;
    for d in [0, 1035, VOCAB - 1, u32::MAX] {
        let ids = put(
            &g,
            &[d, 0, 0]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        let cmd = put(
            &g,
            &[41u32, 42, 7]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        launch(
            &g,
            "nano",
            "nano_pair_input",
            [1, 1, 1],
            32,
            &[ids, cmd],
            &[],
        )?;
        let mut got = [0; 12];
        g.copy_d2h(ids, &mut got)?;
        let want = [7, if d < VOCAB { d } else { 0 }, d];
        assert_eq!(
            got.as_slice(),
            want.into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
        g.copy_d2h(cmd, &mut got)?;
        assert_eq!(&got[..4], 42u32.to_le_bytes());
    }
    Ok(())
}

#[test]
fn scratch_bounds() {
    for width in [8usize, 127, 128, 129, 8192, 16384, MAX_PROMPT_TILE] {
        for (nv4, cert) in [(false, false), (false, true), (true, false)] {
            let (s, total) = forward::layout(width, nv4, cert);
            let bytes = |i: usize| s[i + 1] - s[i];
            assert!(
                bytes(0) >= (MAX_PROMPT_TILE + MAX_PROMPT_TILE.div_ceil(forward::MQA_WINDOW)) * 4
            );
            assert!(bytes(13) >= 8 * 16 * 16 * 258 * 4 && bytes(13) >= 2 * VOCAB as usize * 4);
            assert!(bytes(13) >= width * 16896 * 2);
            assert!(bytes(9) >= 8 * 40960 * 2);
            assert!(bytes(9) >= width * 40960 * if nv4 { 9 } else { 32 } / 16);
            if cert {
                assert!(bytes(13) >= 64 * VOCAB as usize * 4);
            }
            if nv4 {
                assert!(bytes(13) >= 8 * VOCAB as usize * 4);
                assert!(bytes(13) >= width.min(32) * 16 * 16 * 258 * 4);
                assert!(bytes(9) >= width.min(32) * 81920);
                assert!(bytes(16) >= width.next_multiple_of(128) * 12288 / 16);
            }
            assert!(s.iter().all(|o| o % 256 == 0 && *o < total));
        }
    }
}
