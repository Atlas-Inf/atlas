// SPDX-License-Identifier: AGPL-3.0-only

//! Persistent Intel Arc Pro B70 parity gate for Qwen4-35B-A3B (`qwen4_exp`)
//! kernels against Atlas's HuggingFace-verified FP32 CPU reference
//! (`atlas_core::qwen4exp_reference`).

#![cfg(all(feature = "intel", not(feature = "cuda")))]

use atlas_core::qwen4exp_reference as ref_cpu;
use spark_model::layers::ops;
use spark_model::layers::qwen3_attention::HcLowRank;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::intel_backend::IntelGpuBackend;

const HC: usize = 4;
const HIDDEN: usize = 2048;
const RANK: usize = 256;
const EPS: f32 = 1e-6;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn signed(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (u * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.signed(scale)).collect()
    }
}

fn bf16_round(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|&v| half::bf16::from_f32(v).to_f32())
        .collect()
}

fn transpose(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; v.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = v[r * cols + c];
        }
    }
    out
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn upload(g: &dyn GpuBackend, bytes: &[u8]) -> DevicePtr {
    let p = g.alloc(bytes.len()).expect("alloc");
    g.copy_h2d(bytes, p).expect("h2d");
    p
}

fn download_bf16(g: &dyn GpuBackend, p: DevicePtr, n: usize) -> Vec<f32> {
    let mut buf = vec![0u8; n * 2];
    g.copy_d2h(p, &mut buf).expect("d2h");
    buf.chunks_exact(2)
        .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

fn download_f32(g: &dyn GpuBackend, p: DevicePtr, n: usize) -> Vec<f32> {
    let mut buf = vec![0u8; n * 4];
    g.copy_d2h(p, &mut buf).expect("d2h");
    buf.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn metrics(got: &[f32], want: &[f32]) -> (f32, f64) {
    assert_eq!(got.len(), want.len());
    let mut max_abs = 0.0f32;
    let (mut dot, mut ng, mut nw) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in got.iter().zip(want.iter()) {
        assert!(a.is_finite(), "non-finite GPU output");
        max_abs = max_abs.max((a - b).abs());
        dot += (a as f64) * (b as f64);
        ng += (a as f64) * (a as f64);
        nw += (b as f64) * (b as f64);
    }
    let cos = if ng > 0.0 && nw > 0.0 {
        dot / (ng.sqrt() * nw.sqrt())
    } else {
        1.0
    };
    (max_abs, cos)
}

fn check_parity(label: &str, got: &[f32], want: &[f32], max_tol: f32) {
    let (max_abs, cos) = metrics(got, want);
    println!("  [PARITY] {label:32} max_abs={max_abs:.6e} (tol={max_tol:.1e}) cos={cos:.8}");
    assert!(
        max_abs <= max_tol && cos >= 0.9999,
        "PARITY FAIL {label}: max_abs={max_abs} > {max_tol} or cos={cos}"
    );
}

#[test]
fn intel_b70_qwen4_ple_qsa_hc_oracle_parity() {
    let gpu = IntelGpuBackend::new().expect("Intel B70 backend");
    let g: &dyn GpuBackend = &gpu;
    let stream = g.default_stream();
    println!(
        "=== Intel B70 Qwen4-35B-A3B Oracle Parity Gate ({}) ===",
        gpu.device_name()
    );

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

    println!("=== ALL INTEL B70 QWEN4-35B-A3B ORACLE PARITY GATES PASSED! ===");
}
