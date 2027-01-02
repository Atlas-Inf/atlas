// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

pub(super) fn run(gpu: &IntelGpuBackend) {
    let g: &dyn GpuBackend = gpu;
    let stream = g.default_stream();
    // ── 1. PLE Oracle Parity (ple_gate -> ple_conv -> ple_add_highway) ──
    {
        let k_gate = g.kernel("ple", "ple_gate").unwrap();
        let k_conv = g.kernel("ple", "ple_conv").unwrap();
        let k_add = g.kernel("ple", "ple_add_highway").unwrap();

        let wide = HC * HIDDEN;
        let k_size = 4usize;
        let dilation = 3usize;
        let state_len = (k_size - 1) * dilation;
        let embed_dim = 256usize;
        let tokens = 16usize;
        let mut rng = Rng(0x243F_6A88_85A3_08D3);

        let dims = ref_cpu::PleDims {
            hidden: HIDDEN,
            hc_count: HC,
            ple_embed_dim: embed_dim,
            kernel: k_size,
            dilation,
            eps: EPS,
        };
        let norm_key = bf16_round(
            &rng.vec(wide, 0.3)
                .iter()
                .map(|v| v - 0.1067)
                .collect::<Vec<_>>(),
        );
        let norm_query = bf16_round(
            &rng.vec(wide, 0.3)
                .iter()
                .map(|v| v - 0.05)
                .collect::<Vec<_>>(),
        );
        let norm_conv = bf16_round(
            &rng.vec(wide, 0.3)
                .iter()
                .map(|v| v - 0.05)
                .collect::<Vec<_>>(),
        );
        let key_proj = rng.vec(wide * embed_dim, (embed_dim as f32).sqrt().recip());
        let val_proj = rng.vec(HIDDEN * embed_dim, (embed_dim as f32).sqrt().recip());
        let conv1d = bf16_round(&rng.vec(wide * k_size, 0.5));
        let emb = rng.vec(tokens * embed_dim, 0.5);
        let hidden = rng.vec(tokens * wide, 0.5);

        let mut key_out = vec![0.0f32; tokens * wide];
        let mut val_out = vec![0.0f32; tokens * HIDDEN];
        for t in 0..tokens {
            for r in 0..wide {
                let mut acc = 0.0f32;
                for c in 0..embed_dim {
                    acc += emb[t * embed_dim + c] * key_proj[r * embed_dim + c];
                }
                key_out[t * wide + r] = acc;
            }
            for r in 0..HIDDEN {
                let mut acc = 0.0f32;
                for c in 0..embed_dim {
                    acc += emb[t * embed_dim + c] * val_proj[r * embed_dim + c];
                }
                val_out[t * HIDDEN + r] = acc;
            }
        }
        let key_bf16 = bf16_round(&key_out);
        let val_bf16 = bf16_round(&val_out);

        let ple_w = ref_cpu::PleWeights {
            key_proj: &key_proj,
            value_proj: &val_proj,
            norm_key: &norm_key,
            norm_query: &norm_query,
            norm_conv: &norm_conv,
            conv1d: &conv1d,
        };
        let want_ple = ref_cpu::ple_forward(&dims, &ple_w, &emb, &hidden);
        let want_hw: Vec<f32> = hidden.iter().zip(&want_ple).map(|(a, b)| a + b).collect();

        let d_hid = upload(g, &f32_bytes(&hidden));
        let d_key = upload(g, &bf16_bytes(&key_bf16));
        let d_val = upload(g, &bf16_bytes(&val_bf16));
        let d_nq = upload(g, &f32_bytes(&norm_query));
        let d_nk = upload(g, &f32_bytes(&norm_key));
        let d_nc = upload(g, &f32_bytes(&norm_conv));
        let d_cw = upload(g, &bf16_bytes(&conv1d));
        let d_g = g.alloc(tokens * wide * 4).unwrap();
        let d_gn = g.alloc(tokens * wide * 4).unwrap();
        let d_st = g.alloc(state_len * wide * 4).unwrap();
        g.memset(d_st, 0, state_len * wide * 4).unwrap();
        let d_out = g.alloc(tokens * wide * 4).unwrap();

        ops::ple_gate(
            g,
            k_gate,
            d_hid,
            d_key,
            d_val,
            d_nq,
            d_nk,
            d_nc,
            d_g,
            d_gn,
            tokens as u32,
            HIDDEN as u32,
            HC as u32,
            EPS,
            stream,
        )
        .unwrap();
        ops::ple_conv(
            g,
            k_conv,
            d_gn,
            d_g,
            d_cw,
            d_st,
            d_out,
            tokens as u32,
            wide as u32,
            k_size as u32,
            dilation as u32,
            stream,
        )
        .unwrap();
        ops::ple_add_highway(g, k_add, d_out, d_hid, (tokens * wide) as u32, stream).unwrap();
        g.synchronize(stream).unwrap();

        check_parity(
            "PLE ple_gate+ple_conv",
            &download_f32(g, d_out, tokens * wide),
            &want_ple,
            3e-2,
        );
        check_parity(
            "PLE ple_add_highway",
            &download_f32(g, d_hid, tokens * wide),
            &want_hw,
            3e-2,
        );
    }
}
