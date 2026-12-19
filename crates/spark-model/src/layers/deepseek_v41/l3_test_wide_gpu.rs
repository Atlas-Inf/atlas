// SPDX-License-Identifier: AGPL-3.0-only

//! GB10 GPU parity & microbenchmark tests for:
//! 1. Wide SM121 L3 MoE (`17 <= M <= 128`): `moe_wide_mx` vs `dsv41_mxg_l3` + `pairs_sum`.
//! 2. 1-launch batched multi-seq attention (`C=16, R=96`): `attn_batch_multi` vs serial.

use std::time::Instant;

use atlas_core::numeric::f32_to_bf16;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::super::cache_recipe::bf16_to_f32;
use super::super::hc::HcShape;
use super::super::l3::{L3Kernels, L3Scratch, act_quant_mx, tile_fp4};
use super::super::moe_gemm::{Act, ExpertGemm, Runs, Sent};
use super::super::moe_grouped::Plan;
use super::super::parts::PARTS;
use super::super::shape::Shape;
use super::super::test_support::{Rng, backend};
use super::super::weights::ExpertSlab;
use super::moe_wide_mx;

fn rand_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    (0..n)
        .map(|_| ((rng.next() % 2001) as f32 - 1000.0) * 0.002)
        .collect()
}

fn bf16_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter()
        .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
        .collect()
}

fn from_bf16_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn test_shape(hidden: usize, inter: usize, experts: usize, top_k: usize) -> Shape {
    Shape {
        hidden,
        heads: 64,
        q_rank: 1536,
        o_groups: 4,
        o_rank: 512,
        rope: 64,
        inter,
        experts,
        top_k,
        route_scale: 1.0,
        swiglu_limit: 10.0,
        norm_eps: 1e-6,
        index_topk: 512,
        index_heads: 32,
        candidate_blocks: 0,
        candidate_block_size: 0,
        image_token_id: 0,
        hc: HcShape {
            hidden,
            copies: 4,
            sinkhorn_iters: 20,
            norm_eps: 1e-6,
            hc_eps: 1e-6,
        },
    }
}

fn alloc_l3_slab(
    gpu: &dyn GpuBackend,
    k: &L3Kernels,
    experts: usize,
    part_rows: usize,
    hidden: usize,
    seed: u64,
    stream: u64,
) -> ExpertSlab {
    let rm_data = part_rows * hidden / 2;
    let rm_scales = part_rows * hidden / 32;
    let proj_bytes = rm_data + rm_scales;
    let stride = 3 * proj_bytes;
    let rm_base = gpu.alloc(experts * stride).unwrap();
    let l3_base = gpu.alloc(experts * stride).unwrap();
    let mut rng = Rng(seed);
    let patterns = experts.min(16);
    for p in 0..patterns {
        for proj in 0..3 {
            let (n, cols) = if proj < 2 {
                (part_rows, hidden)
            } else {
                (hidden, part_rows)
            };
            let mut d = vec![0u8; rm_data];
            let mut s = vec![0u8; rm_scales];
            for b in &mut d {
                *b = (rng.next() & 0xFF) as u8;
            }
            for sc in &mut s {
                *sc = (122 + (rng.next() % 5)) as u8;
            }
            let off = p * stride + proj * proj_bytes;
            gpu.copy_h2d(&d, rm_base.offset(off)).unwrap();
            gpu.copy_h2d(&s, rm_base.offset(off + rm_data)).unwrap();
            tile_fp4(
                gpu,
                k,
                rm_base.offset(off),
                rm_base.offset(off + rm_data),
                l3_base.offset(off),
                l3_base.offset(off + rm_data),
                n,
                cols,
                stream,
            )
            .unwrap();
        }
    }
    for e in patterns..experts {
        let src = (e % patterns) * stride;
        gpu.copy_d2d_async(
            l3_base.offset(src),
            l3_base.offset(e * stride),
            stride,
            stream,
        )
        .unwrap();
    }
    gpu.synchronize(stream).unwrap();
    gpu.free(rm_base).unwrap();
    ExpertSlab {
        base: l3_base,
        data: rm_data,
        scales: rm_scales,
        l3: true,
        scale_code: DevicePtr::NULL,
        scale_exc: DevicePtr::NULL,
        code_mat_stride: 0,
    }
}

#[test]
#[ignore = "requires GB10 GPU"]
fn wide_l3_moe_parity_and_bench() {
    let gpu = backend().unwrap();
    let stream = gpu.default_stream();
    let k = L3Kernels::load(gpu).unwrap();
    let (hidden, inter, experts, top_k) = (5120, 2304, 384, 6);
    let part_rows = inter / PARTS; // 576
    let part_n = hidden / PARTS; // 1280
    let s = test_shape(hidden, inter, experts, top_k);
    let sc = L3Scratch::alloc(gpu, &s).unwrap();
    let l3_slab = alloc_l3_slab(gpu, &k, experts, part_rows, hidden, 42, stream);

    let max_m = 128;
    let eg = ExpertGemm::alloc(gpu, &s, max_m).unwrap();
    let x_bf = bf16_bytes(&rand_f32(max_m * hidden, 101));
    let x_dev = gpu.alloc(x_bf.len()).unwrap();
    gpu.copy_h2d(&x_bf, x_dev).unwrap();
    let sh_bf = bf16_bytes(&rand_f32(max_m * hidden, 202));
    let sh_dev = gpu.alloc(sh_bf.len()).unwrap();
    gpu.copy_h2d(&sh_bf, sh_dev).unwrap();

    let chosen_dev = gpu.alloc(max_m * top_k * 4).unwrap();
    let weights_dev = gpu.alloc(max_m * top_k * 4).unwrap();
    let out_wide = gpu.alloc(max_m * hidden * 2).unwrap();
    let out_ref = gpu.alloc(max_m * hidden * 2).unwrap();
    let row_of_dev = gpu.alloc(max_m * top_k * 4).unwrap();
    let act_w_dev = gpu.alloc(max_m * top_k * 4).unwrap();
    let inner_ref = gpu.alloc(max_m * (top_k + 1) * part_rows * 2).unwrap();

    for &m in &[24usize, 48, 96, 128] {
        let mut chosen = Vec::with_capacity(m * top_k);
        let mut weights = Vec::with_capacity(m * top_k);
        for r in 0..m {
            let mut row_e = Vec::with_capacity(top_k);
            for slot in 0..top_k {
                let mut e = if slot < 2 {
                    ((r * 3 + slot * 7) % 24) as u32
                } else {
                    ((r * 13 + slot * 59 + 24) % experts) as u32
                };
                while row_e.contains(&e) {
                    e = (e + 1) % (experts as u32);
                }
                row_e.push(e);
            }
            row_e.sort_unstable();
            chosen.extend_from_slice(&row_e);
            for slot in 0..top_k {
                weights.push(0.1 + 0.05 * ((r + slot) % 5) as f32);
            }
        }
        let ch_b: Vec<u8> = chosen.iter().flat_map(|v| v.to_le_bytes()).collect();
        let wt_b: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.copy_h2d(&ch_b, chosen_dev).unwrap();
        gpu.copy_h2d(&wt_b, weights_dev).unwrap();

        let plan = Plan::new(&chosen, &weights, top_k, top_k + 1, experts);
        let runs = Runs::new(&plan, m, top_k, top_k + 1);
        eg.upload(gpu, &runs).unwrap();
        let ro_b: Vec<u8> = plan.row_of.iter().flat_map(|v| v.to_le_bytes()).collect();
        let aw_b: Vec<u8> = plan.weights.iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.copy_h2d(&ro_b, row_of_dev).unwrap();
        gpu.copy_h2d(&aw_b, act_w_dev).unwrap();
        eg.round_rows(gpu, x_dev, 0, m, hidden, stream).unwrap();
        let sent = Sent::new(runs.pairs(), m, part_rows);
        let whole = runs.whole();
        let act = Act {
            codes: inner_ref,
            scales: inner_ref.offset(sent.scales),
            weights: act_w_dev,
            limit: s.swiglu_limit,
        };
        eg.project_in(
            gpu,
            &l3_slab,
            &runs,
            whole.tiles.clone(),
            row_of_dev,
            DevicePtr::NULL,
            Some(act),
            part_rows,
            hidden,
            stream,
        )
        .unwrap();
        for stripe in 0..PARTS {
            eg.project_out(
                gpu, &l3_slab, &whole, inner_ref, sent, part_rows, hidden, stripe, stream,
            )
            .unwrap();
            eg.sum(
                gpu,
                sh_dev,
                hidden,
                stripe * part_n,
                out_ref.offset(stripe * m * part_n * 2),
                m,
                top_k,
                part_n,
                false,
                stream,
            )
            .unwrap();
        }
        gpu.synchronize(stream).unwrap();

        act_quant_mx(gpu, &k, x_dev, sc.act_q, sc.act_sf, m, hidden, stream).unwrap();
        moe_wide_mx(
            gpu,
            &k,
            &sc,
            &l3_slab,
            chosen_dev,
            weights_dev,
            sh_dev,
            out_wide,
            m,
            &s,
            stream,
        )
        .unwrap();
        gpu.synchronize(stream).unwrap();

        let mut b_ref = vec![0u8; m * hidden * 2];
        let mut b_wide = vec![0u8; m * hidden * 2];
        gpu.copy_d2h(out_ref, &mut b_ref).unwrap();
        gpu.copy_d2h(out_wide, &mut b_wide).unwrap();
        let f_ref = from_bf16_bytes(&b_ref);
        let f_wide = from_bf16_bytes(&b_wide);
        let mut max_abs = 0.0f32;
        let mut exact = 0usize;
        let mut sum_sq = 0.0f64;
        let mut diff_sq = 0.0f64;
        for (&a, &b) in f_ref.iter().zip(&f_wide) {
            if f32_to_bf16(a) == f32_to_bf16(b) {
                exact += 1;
            }
            let d = (a - b).abs();
            max_abs = max_abs.max(d);
            sum_sq += (a as f64) * (a as f64);
            diff_sq += (d as f64) * (d as f64);
        }
        let rel_l2 = (diff_sq / sum_sq.max(1e-12)).sqrt();
        assert!(
            exact * 1000 >= f_ref.len() * 999 && rel_l2 < 1e-3,
            "wide_l3_moe M={m}: exact={exact}/{} max_abs={max_abs} rel_l2={rel_l2}",
            f_ref.len()
        );

        let iters = 10;
        let t0 = Instant::now();
        for _ in 0..iters {
            act_quant_mx(gpu, &k, x_dev, sc.act_q, sc.act_sf, m, hidden, stream).unwrap();
            moe_wide_mx(
                gpu,
                &k,
                &sc,
                &l3_slab,
                chosen_dev,
                weights_dev,
                sh_dev,
                out_wide,
                m,
                &s,
                stream,
            )
            .unwrap();
        }
        gpu.synchronize(stream).unwrap();
        let wide_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            eg.round_rows(gpu, x_dev, 0, m, hidden, stream).unwrap();
            eg.project_in(
                gpu,
                &l3_slab,
                &runs,
                whole.tiles.clone(),
                row_of_dev,
                DevicePtr::NULL,
                Some(act),
                part_rows,
                hidden,
                stream,
            )
            .unwrap();
            for stripe in 0..PARTS {
                eg.project_out(
                    gpu, &l3_slab, &whole, inner_ref, sent, part_rows, hidden, stripe, stream,
                )
                .unwrap();
                eg.sum(
                    gpu,
                    sh_dev,
                    hidden,
                    stripe * part_n,
                    out_ref.offset(stripe * m * part_n * 2),
                    m,
                    top_k,
                    part_n,
                    false,
                    stream,
                )
                .unwrap();
            }
        }
        gpu.synchronize(stream).unwrap();
        let mxg_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "[Wide L3 MoE M={m}] exact={exact}/{} max_abs={max_abs:.4} | wide={wide_us:.0}us (40L={:.1}ms) vs mxg_l3={mxg_us:.0}us (40L={:.1}ms) -> {:.2}x faster!",
            f_ref.len(),
            wide_us * 40.0 / 1e3,
            mxg_us * 40.0 / 1e3,
            mxg_us / wide_us
        );
        if m <= 64 {
            let zero_sh = vec![0u8; max_m * hidden * 2];
            gpu.copy_h2d(&zero_sh, sh_dev).unwrap();
            let zero_w = gpu.alloc(part_rows * hidden).unwrap();
            let zero_s = gpu.alloc(part_rows * hidden / 32).unwrap();
            gpu.memset(zero_w, 0, part_rows * hidden).unwrap();
            gpu.memset(zero_s, 127, part_rows * hidden / 32).unwrap();
            let zslice = super::super::weights::Slice {
                data: zero_w,
                scales: zero_s,
            };
            let shared_l1 = [zslice, zslice, zslice];
            act_quant_mx(gpu, &k, x_dev, sc.act_q, sc.act_sf, m, hidden, stream).unwrap();
            moe_wide_mx(
                gpu,
                &k,
                &sc,
                &l3_slab,
                chosen_dev,
                weights_dev,
                sh_dev,
                out_ref,
                m,
                &s,
                stream,
            )
            .unwrap();
            super::moe_wide_fused_mx(
                gpu,
                &k,
                &sc,
                &l3_slab,
                shared_l1,
                chosen_dev,
                weights_dev,
                out_wide,
                m,
                &s,
                stream,
            )
            .unwrap();
            gpu.synchronize(stream).unwrap();
            let (mut br, mut bf) = (vec![0u8; m * hidden * 2], vec![0u8; m * hidden * 2]);
            gpu.copy_d2h(out_ref, &mut br).unwrap();
            gpu.copy_d2h(out_wide, &mut bf).unwrap();
            let (fr, ff) = (from_bf16_bytes(&br), from_bf16_bytes(&bf));
            let mut ex = 0usize;
            let mut mabs = 0.0f32;
            let mut sum_sq = 0.0f64;
            let mut diff_sq = 0.0f64;
            for (&a, &b) in fr.iter().zip(&ff) {
                if f32_to_bf16(a) == f32_to_bf16(b) {
                    ex += 1;
                }
                let d = (a - b).abs();
                mabs = mabs.max(d);
                sum_sq += (a as f64) * (a as f64);
                diff_sq += (d as f64) * (d as f64);
            }
            let rel_l2 = (diff_sq / sum_sq.max(1e-12)).sqrt();
            let tf = Instant::now();
            for _ in 0..iters {
                super::moe_wide_fused_mx(
                    gpu,
                    &k,
                    &sc,
                    &l3_slab,
                    shared_l1,
                    chosen_dev,
                    weights_dev,
                    out_wide,
                    m,
                    &s,
                    stream,
                )
                .unwrap();
            }
            gpu.synchronize(stream).unwrap();
            let fused_us = tf.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!(
                "[Wide Fused W9 M={m}] exact={ex}/{} rel_l2={rel_l2:.5} max_abs={mabs:.4} | fused={fused_us:.0}us (40L={:.1}ms) vs wide_old={wide_us:.0}us (40L={:.1}ms)",
                fr.len(),
                fused_us * 40.0 / 1e3,
                wide_us * 40.0 / 1e3
            );
            assert!(
                rel_l2 < 5e-3,
                "moe_wide_fused_mx M={m} mismatch: rel_l2={rel_l2} max_abs={mabs}"
            );
            gpu.free(zero_w).unwrap();
            gpu.free(zero_s).unwrap();
            gpu.copy_h2d(&sh_bf, sh_dev).unwrap();
        }
    }
}
