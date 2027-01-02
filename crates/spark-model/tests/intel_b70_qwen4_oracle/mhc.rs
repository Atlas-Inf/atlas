// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

pub(super) fn run(gpu: &IntelGpuBackend) {
    let g: &dyn GpuBackend = gpu;
    let stream = g.default_stream();
    // ── 3. mHC Oracle Parity (T=1 split decode, T=16 oneMKL XMX prefill, hc_post, hc_head) ──
    {
        let k_expand = g.kernel("hyper_connection", "hc_expand").unwrap();
        let k_pre = g.kernel("hyper_connection", "hc_pre").unwrap();
        let k_head = g.kernel("hyper_connection", "hc_head").unwrap();
        let k_post = g.kernel("hyper_connection", "hc_post").unwrap();

        let wide = HC * HIDDEN;
        let mut rng = Rng(0xC0FF_EE42_1337_BEEF);
        let norm_w = rng.vec(wide, 0.25);
        let down_w = bf16_round(&rng.vec(RANK * wide, 0.02));
        let up_orig = bf16_round(&rng.vec(wide * RANK, 0.02));
        let up_t = transpose(&up_orig, wide, RANK);
        let inj_w = bf16_round(&rng.vec(HC * wide, 0.02));

        let dims = ref_cpu::PleDims {
            hidden: HIDDEN,
            hc_count: HC,
            ple_embed_dim: 0,
            kernel: 4,
            dilation: 3,
            eps: EPS,
        };
        let site = HcLowRank {
            norm_w: upload(g, &f32_bytes(&norm_w)),
            down_w: upload(g, &bf16_bytes(&down_w)),
            up_w: upload(g, &bf16_bytes(&up_t)),
            inject_w: upload(g, &bf16_bytes(&inj_w)),
            down_fp8_w: DevicePtr::NULL,
            down_fp8_scale: DevicePtr::NULL,
            up_fp8_w: DevicePtr::NULL,
            up_fp8_scale: DevicePtr::NULL,
            rank: RANK,
            fp8: None,
        };
        let hc_w = ref_cpu::HyperConnectionWeights {
            hc_norm: &norm_w,
            mix_down: &down_w,
            mix_up: &up_orig,
            block_inject: Some(&inj_w),
        };

        for &tokens in &[1usize, 16usize] {
            let x_bf16 = bf16_round(&rng.vec(tokens * HIDDEN, 0.8));
            let d_x = upload(g, &bf16_bytes(&x_bf16));
            let d_streams = g.alloc(tokens * wide * 4).unwrap();
            ops::hc_expand(
                g,
                k_expand,
                d_x,
                d_streams,
                tokens as u32,
                HIDDEN as u32,
                HC as u32,
                stream,
            )
            .unwrap();
            g.synchronize(stream).unwrap();
            let streams = download_f32(g, d_streams, tokens * wide);

            let mut want_y = Vec::with_capacity(tokens * HIDDEN);
            let mut want_inj = Vec::with_capacity(tokens * HC);
            for t in 0..tokens {
                let o = ref_cpu::hyper_connection_forward(
                    &dims,
                    &hc_w,
                    RANK,
                    &streams[t * wide..(t + 1) * wide],
                );
                want_y.extend(o.mixed);
                want_inj.extend(o.injection);
            }

            let d_y = g.alloc(tokens * HIDDEN * 2).unwrap();
            let d_inj = g.alloc(tokens * HC * 4).unwrap();
            let scratch = g.alloc(64 * 1024 * 1024).unwrap();

            ops::hc_pre_lowrank(
                g,
                k_pre,
                d_streams,
                &site,
                d_y,
                d_inj,
                scratch,
                tokens as u32,
                HIDDEN as u32,
                HC as u32,
                EPS,
                stream,
            )
            .unwrap();
            g.synchronize(stream).unwrap();

            let tag = if tokens == 1 {
                "mHC T=1 split decode"
            } else {
                "mHC T=16 oneMKL XMX prefill"
            };
            check_parity(
                &format!("{tag} y"),
                &download_bf16(g, d_y, tokens * HIDDEN),
                &want_y,
                2e-2,
            );
            check_parity(
                &format!("{tag} inj"),
                &download_f32(g, d_inj, tokens * HC),
                &want_inj,
                1e-2,
            );

            let blk = bf16_round(&rng.vec(tokens * HIDDEN, 0.5));
            let d_blk = upload(g, &bf16_bytes(&blk));
            let d_post = g.alloc(tokens * wide * 4).unwrap();
            ops::hc_post_lowrank(
                g,
                k_post,
                d_blk,
                d_streams,
                d_inj,
                d_post,
                tokens as u32,
                HIDDEN as u32,
                HC as u32,
                stream,
            )
            .unwrap();
            g.synchronize(stream).unwrap();
            let mut want_post = vec![0.0f32; tokens * wide];
            for t in 0..tokens {
                for s in 0..HC {
                    for d in 0..HIDDEN {
                        want_post[t * wide + s * HIDDEN + d] = streams[t * wide + s * HIDDEN + d]
                            + blk[t * HIDDEN + d] * want_inj[t * HC + s];
                    }
                }
            }
            check_parity(
                &format!("{tag} hc_post"),
                &download_f32(g, d_post, tokens * wide),
                &want_post,
                2e-2,
            );
        }

        let streams1 = rng.vec(wide, 0.8);
        let d_s1 = upload(g, &f32_bytes(&streams1));
        let d_y1 = g.alloc(HIDDEN * 2).unwrap();
        let site_head = HcLowRank {
            inject_w: DevicePtr::NULL,
            ..site
        };
        let hc_w_head = ref_cpu::HyperConnectionWeights {
            block_inject: None,
            ..hc_w
        };
        let want_head = ref_cpu::hyper_connection_forward(&dims, &hc_w_head, RANK, &streams1).mixed;
        ops::hc_head_lowrank(
            g,
            k_head,
            d_s1,
            &site_head,
            d_y1,
            DevicePtr::NULL,
            1,
            HIDDEN as u32,
            HC as u32,
            EPS,
            stream,
        )
        .unwrap();
        g.synchronize(stream).unwrap();
        check_parity(
            "mHC hc_head (final norm)",
            &download_bf16(g, d_y1, HIDDEN),
            &want_head,
            2e-2,
        );
    }
}
