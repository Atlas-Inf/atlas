// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

pub(super) fn run(gpu: &IntelGpuBackend) {
    let g: &dyn GpuBackend = gpu;
    let stream = g.default_stream();
    // ── 2. QSA Indexer Oracle Parity (qsa_block_pool -> qsa_qprep -> qsa_score) ──
    {
        let k_pool = g.kernel("qsa_indexer", "qsa_block_pool").unwrap();
        let k_qprep = g.kernel("qsa_indexer", "qsa_qprep").unwrap();
        let k_score = g.kernel("qsa_indexer", "qsa_score").unwrap();

        let d = ref_cpu::QsaDims {
            hidden: HIDDEN,
            n_heads: 4,
            kv_heads: 1,
            head_dim: 128,
            rotary_dim: 64,
            budget: 2048,
            ratio: 4,
            rope_theta: 10_000_000.0,
            eps: EPS,
        };
        let mut rng = Rng(0xB5AD_4ECE_DA08_1AFF);
        let blocks = 24usize;
        let seq = blocks * d.ratio;
        let raw_keys = bf16_round(&rng.vec(seq * d.head_dim, 1.0));
        let k_norm = bf16_round(
            &rng.vec(d.head_dim, 0.3)
                .iter()
                .map(|v| v - 0.08)
                .collect::<Vec<_>>(),
        );
        let q_norm = bf16_round(
            &rng.vec(d.head_dim, 0.3)
                .iter()
                .map(|v| v - 0.05)
                .collect::<Vec<_>>(),
        );
        let q_in = bf16_round(&rng.vec(d.n_heads * d.head_dim, 1.0));
        let pos = (seq - 1) as u32;

        let mut want_bk = Vec::with_capacity(blocks * d.head_dim);
        for b in 0..blocks {
            let slice = &raw_keys[b * d.ratio * d.head_dim..(b + 1) * d.ratio * d.head_dim];
            want_bk.extend(ref_cpu::qsa_block_key(&d, &k_norm, slice, b * d.ratio));
        }
        let mut want_q = Vec::with_capacity(d.n_heads * d.head_dim);
        for h in 0..d.n_heads {
            let slice = &q_in[h * d.head_dim..(h + 1) * d.head_dim];
            want_q.extend(ref_cpu::qsa_query_head(&d, &q_norm, slice, pos as usize));
        }
        let want_bk_bf16 = bf16_round(&want_bk);
        let want_sc: Vec<f32> = (0..blocks)
            .map(|b| {
                ref_cpu::qsa_block_score(
                    &d,
                    &want_q,
                    &want_bk_bf16[b * d.head_dim..(b + 1) * d.head_dim],
                )
            })
            .collect();

        let d_rk = upload(g, &bf16_bytes(&raw_keys));
        let d_kn = upload(g, &bf16_bytes(&k_norm));
        let d_qn = upload(g, &bf16_bytes(&q_norm));
        let d_qi = upload(g, &bf16_bytes(&q_in));
        let d_bk = g.alloc(blocks * d.head_dim * 2).unwrap();
        let d_qo = g.alloc(d.n_heads * d.head_dim * 4).unwrap();
        let d_sc = g.alloc(blocks * 4).unwrap();

        ops::qsa_block_pool(
            g,
            k_pool,
            d_rk,
            d_kn,
            d_bk,
            0,
            blocks as u32,
            d.ratio as u32,
            d.head_dim as u32,
            d.rotary_dim as u32,
            d.rope_theta,
            d.eps,
            stream,
        )
        .unwrap();
        ops::qsa_qprep(
            g,
            k_qprep,
            d_qi,
            d_qn,
            d_qo,
            d.n_heads as u32,
            d.head_dim as u32,
            d.rotary_dim as u32,
            pos,
            d.rope_theta,
            d.eps,
            stream,
        )
        .unwrap();
        ops::qsa_score(
            g,
            k_score,
            d_qo,
            d_bk,
            d_sc,
            blocks as u32,
            d.n_heads as u32,
            d.head_dim as u32,
            stream,
        )
        .unwrap();
        g.synchronize(stream).unwrap();

        check_parity(
            "QSA qsa_block_pool",
            &download_bf16(g, d_bk, blocks * d.head_dim),
            &want_bk_bf16,
            2e-2,
        );
        check_parity(
            "QSA qsa_qprep",
            &download_f32(g, d_qo, d.n_heads * d.head_dim),
            &want_q,
            1e-4,
        );
        check_parity(
            "QSA qsa_score",
            &download_f32(g, d_sc, blocks),
            &want_sc,
            5e-2,
        );
    }
}
