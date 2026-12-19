// SPDX-License-Identifier: AGPL-3.0-only

//! Self-contained GB10 GPU parity tests for SM121 L1/L3 tiled GEMV, MoE,
//! and prefill `dsv41_mxg_l3` kernels (`dsv41_l3.cu`).

use anyhow::Result;
use spark_runtime::gpu::GpuBackend;

use super::*;
use crate::layers::deepseek_v41::cache_recipe::bf16_to_f32;
use crate::layers::deepseek_v41::hc::HcShape;
use crate::layers::deepseek_v41::test_support::backend;
use crate::layers::deepseek_v41::weights::ExpertSlab;

fn f32_to_bf16(v: f32) -> u16 {
    atlas_core::numeric::f32_to_bf16(v)
}

fn decode_e2m1(nib: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(nib & 7) as usize];
    if (nib & 8) != 0 { -v } else { v }
}

fn decode_e4m3(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((byte >> 3) & 0x0F) as i32;
    let man = (byte & 0x07) as i32;
    if exp == 0 {
        sign * (man as f32) * 2.0f32.powi(-9)
    } else if exp == 15 && man == 7 {
        0.0
    } else {
        sign * (1.0 + (man as f32) / 8.0) * 2.0f32.powi(exp - 7)
    }
}

fn decode_e8m0(s: u8) -> f32 {
    if s == 0 || s == 255 {
        0.0
    } else {
        f32::from_bits((s as u32) << 23)
    }
}

fn quant_e4m3_block(vals: &[f32]) -> (Vec<u8>, u8, Vec<f32>) {
    let mut amax = 0.0f32;
    for &v in vals {
        amax = amax.max(v.abs());
    }
    let ratio = amax.max(1e-4) / 448.0;
    let bits = ratio.to_bits();
    let exp = (((bits >> 23) & 0xFF) as i32) - 127 + i32::from((bits & 0x7FFFFF) != 0);
    let sf_byte = (exp + 127) as u8;
    let scale = decode_e8m0(sf_byte);
    let mut codes = Vec::with_capacity(32);
    let mut deq = Vec::with_capacity(32);
    for &v in vals {
        let s = (v / scale).clamp(-448.0, 448.0);
        let mag = s.abs();
        let mexp = (((mag.to_bits() >> 23) & 0xFF) as i32) - 127;
        let step = 2.0f32.powi(mexp.max(-6) - 3);
        let rounded = ((mag / step).round_ties_even() * step)
            .min(448.0)
            .copysign(s);
        let mut best_c = 0u8;
        let mut best_err = f32::INFINITY;
        for c in 0u8..=254 {
            if (c & 0x7F) == 0x7F {
                continue;
            }
            let err = (decode_e4m3(c) - rounded).abs();
            if err < best_err {
                best_err = err;
                best_c = c;
            }
        }
        codes.push(best_c);
        deq.push(decode_e4m3(best_c) * scale);
    }
    (codes, sf_byte, deq)
}

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed
}

#[test]
#[ignore = "needs GB10 GPU"]
fn l1_fp8_gemv_mx_matches_cpu_reference() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = L3Kernels::load(gpu)?;
    let (n, cols) = (128usize, 256usize);
    let mut seed = 0x1234_5678_9abc_def0u64;

    // Random valid E4M3 weights + E8M0 scales.
    let mut w_raw = vec![0u8; n * cols];
    for b in &mut w_raw {
        let v = (lcg(&mut seed) >> 56) as u8;
        *b = if (v & 0x7F) == 0x7F { 0x38 } else { v & 0xBF }; // keep finite & moderate
    }
    let mut s_raw = vec![0u8; n * (cols / 32)];
    for s in &mut s_raw {
        *s = 123 + ((lcg(&mut seed) >> 60) as u8 % 7); // 2^-4..2^+2
    }

    let w_dev = gpu.alloc(w_raw.len())?;
    let s_dev = gpu.alloc(s_raw.len())?;
    gpu.copy_h2d(&w_raw, w_dev)?;
    gpu.copy_h2d(&s_raw, s_dev)?;
    let w_l1 = alloc_l1_fp8(
        gpu,
        &k,
        Slice {
            data: w_dev,
            scales: s_dev,
        },
        n,
        cols,
        stream,
    )?;

    for &m in &[1usize, 6, 8, 16] {
        let mut x_bf16 = vec![0u16; m * cols];
        for v in &mut x_bf16 {
            let f = (((lcg(&mut seed) >> 48) as i32 % 200) as f32 - 100.0) * 0.02;
            *v = f32_to_bf16(f);
        }
        let x_bytes: Vec<u8> = x_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_dev = gpu.alloc(x_bytes.len())?;
        let act_q = gpu.alloc(m * cols)?;
        let act_sf = gpu.alloc(m * (cols / 32))?;
        let out_f32 = gpu.alloc(m * n * 4)?;
        let out_parts = gpu.alloc(m * n * 2)?;
        gpu.copy_h2d(&x_bytes, x_dev)?;

        act_quant_mx(gpu, &k, x_dev, act_q, act_sf, m, cols, stream)?;
        fp8_gemv_mx(
            gpu,
            &k,
            act_q,
            act_sf,
            w_l1,
            out_f32,
            m,
            n,
            cols,
            n,
            GemvOutMode::F32RowMajor,
            stream,
        )?;
        fp8_gemv_mx(
            gpu,
            &k,
            act_q,
            act_sf,
            w_l1,
            out_parts,
            m,
            n,
            cols,
            n,
            GemvOutMode::Bf16SublayerParts,
            stream,
        )?;
        gpu.synchronize(stream)?;

        let mut got_q = vec![0u8; m * cols];
        let mut got_sf = vec![0u8; m * (cols / 32)];
        let mut got_f32_b = vec![0u8; m * n * 4];
        let mut got_parts_b = vec![0u8; m * n * 2];
        gpu.copy_d2h(act_q, &mut got_q)?;
        gpu.copy_d2h(act_sf, &mut got_sf)?;
        gpu.copy_d2h(out_f32, &mut got_f32_b)?;
        gpu.copy_d2h(out_parts, &mut got_parts_b)?;

        let mut max_rel = 0.0f32;
        let part_n = n / PARTS;
        for r in 0..m {
            for col in 0..n {
                let mut ref_sum = 0.0f32;
                for blk in 0..(cols / 32) {
                    let sa = decode_e8m0(got_sf[r * (cols / 32) + blk]);
                    let sb = decode_e8m0(s_raw[col * (cols / 32) + blk]);
                    let mut p = 0.0f32;
                    for j in 0..32 {
                        let a = decode_e4m3(got_q[r * cols + blk * 32 + j]);
                        let b = decode_e4m3(w_raw[col * cols + blk * 32 + j]);
                        p += a * b;
                    }
                    ref_sum += p * sa * sb;
                }
                let idx = r * n + col;
                let got = f32::from_le_bytes(got_f32_b[idx * 4..idx * 4 + 4].try_into().unwrap());
                let rel = (got - ref_sum).abs() / ref_sum.abs().max(1.0);
                max_rel = max_rel.max(rel);
                assert!(
                    rel < 1e-4,
                    "L1 FP8 GEMV mismatch m={m} r={r} col={col}: got={got} ref={ref_sum}"
                );
                let p = col / part_n;
                let pcol = col % part_n;
                let pidx = (p * m + r) * part_n + pcol;
                let got_p = bf16_to_f32(u16::from_le_bytes(
                    got_parts_b[pidx * 2..pidx * 2 + 2].try_into().unwrap(),
                ));
                let want_p = bf16_to_f32(f32_to_bf16(got));
                assert_eq!(got_p.to_bits(), want_p.to_bits(), "SublayerParts mismatch");
            }
        }
        eprintln!("[L1 FP8 GEMV m={m}] max_rel={max_rel:.2e} OK");
        for p in [x_dev, act_q, act_sf, out_f32, out_parts] {
            gpu.free(p)?;
        }
    }
    for p in [w_dev, s_dev, w_l1.data, w_l1.scales] {
        gpu.free(p)?;
    }
    Ok(())
}

#[test]
#[ignore = "needs GB10 GPU"]
fn l3_moe_decode_mx_matches_cpu_reference() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = L3Kernels::load(gpu)?;
    let (hidden, inter_part, experts, top_k) = (256usize, 128usize, 16usize, 4usize);
    let shape = Shape {
        hidden,
        heads: 32,
        q_rank: 128,
        o_groups: 4,
        o_rank: 64,
        rope: 64,
        inter: inter_part * PARTS,
        experts,
        top_k,
        route_scale: 1.0,
        swiglu_limit: 10.0,
        norm_eps: 1e-6,
        index_topk: 64,
        index_heads: 8,
        candidate_blocks: 8,
        candidate_block_size: 8,
        image_token_id: 0,
        hc: HcShape {
            hidden,
            copies: 4,
            sinkhorn_iters: 20,
            norm_eps: 1e-6,
            hc_eps: 1e-4,
        },
    };
    let sc = L3Scratch::alloc(gpu, &shape)?;
    let mut seed = 0xfeed_face_cafe_babeu64;

    // Build synthetic routed experts [experts, 3] in row-major then tile to L3.
    let data_b = inter_part * hidden / 2;
    let scales_b = inter_part * hidden / 32;
    let stride = 3 * (data_b + scales_b);
    let slab_base = gpu.alloc(experts * stride)?;
    let tmp_d = gpu.alloc(data_b)?;
    let tmp_s = gpu.alloc(scales_b)?;

    let mut host_e: Vec<[Vec<u8>; 6]> = Vec::with_capacity(experts);
    for e in 0..experts {
        let mut projs: [Vec<u8>; 6] = Default::default();
        for p in 0..3 {
            let (nr, nc) = if p < 2 {
                (inter_part, hidden)
            } else {
                (hidden, inter_part)
            };
            let mut d = vec![0u8; nr * nc / 2];
            for b in &mut d {
                *b = (lcg(&mut seed) >> 56) as u8;
            }
            let mut s = vec![0u8; nr * nc / 32];
            for b in &mut s {
                *b = 124 + ((lcg(&mut seed) >> 60) as u8 % 5);
            }
            gpu.copy_h2d(&d, tmp_d)?;
            gpu.copy_h2d(&s, tmp_s)?;
            let at = e * stride + p * (data_b + scales_b);
            tile_fp4(
                gpu,
                &k,
                tmp_d,
                tmp_s,
                slab_base.offset(at),
                slab_base.offset(at + data_b),
                nr,
                nc,
                stream,
            )?;
            projs[p * 2] = d;
            projs[p * 2 + 1] = s;
        }
        host_e.push(projs);
    }
    let slab = ExpertSlab {
        base: slab_base,
        data: data_b,
        scales: scales_b,
        l3: true,
        scale_code: DevicePtr::NULL,
        scale_exc: DevicePtr::NULL,
        code_mat_stride: 0,
    };

    // Synthetic shared expert FP8 weights (w1, w3, w2) -> L1.
    let mut make_fp8 = |nr: usize, nc: usize| -> Result<(Vec<u8>, Vec<u8>, Slice)> {
        let mut d = vec![0u8; nr * nc];
        for b in &mut d {
            let v = (lcg(&mut seed) >> 56) as u8;
            *b = if (v & 0x7F) == 0x7F { 0x38 } else { v & 0xBF };
        }
        let mut s = vec![0u8; nr * nc / 32];
        for b in &mut s {
            *b = 123 + ((lcg(&mut seed) >> 60) as u8 % 5);
        }
        let dd = gpu.alloc(d.len())?;
        let ds = gpu.alloc(s.len())?;
        gpu.copy_h2d(&d, dd)?;
        gpu.copy_h2d(&s, ds)?;
        let l1 = alloc_l1_fp8(
            gpu,
            &k,
            Slice {
                data: dd,
                scales: ds,
            },
            nr,
            nc,
            stream,
        )?;
        gpu.synchronize(stream)?;
        gpu.free(dd)?;
        gpu.free(ds)?;
        Ok((d, s, l1))
    };
    let (sw1_d, sw1_s, sw1_l1) = make_fp8(inter_part, hidden)?;
    let (sw3_d, sw3_s, sw3_l1) = make_fp8(inter_part, hidden)?;
    let (sw2_d, sw2_s, sw2_l1) = make_fp8(hidden, inter_part)?;

    for &m in &[1usize, 6, 12] {
        let mut x_bf16 = vec![0u16; m * hidden];
        for v in &mut x_bf16 {
            let f = (((lcg(&mut seed) >> 48) as i32 % 100) as f32 - 50.0) * 0.015;
            *v = f32_to_bf16(f);
        }
        let x_bytes: Vec<u8> = x_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_dev = gpu.alloc(x_bytes.len())?;
        gpu.copy_h2d(&x_bytes, x_dev)?;
        act_quant_mx(gpu, &k, x_dev, sc.act_q, sc.act_sf, m, hidden, stream)?;

        let mut chosen = Vec::with_capacity(m * top_k);
        let mut wts = Vec::with_capacity(m * top_k);
        for r in 0..m {
            let base = (r * 3) % (experts - top_k);
            for slot in 0..top_k {
                chosen.push((base + slot) as u32);
                wts.push(0.2 + 0.1 * slot as f32);
            }
        }
        let ch_b: Vec<u8> = chosen.iter().flat_map(|v| v.to_le_bytes()).collect();
        let wt_b: Vec<u8> = wts.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ch_dev = gpu.alloc(ch_b.len())?;
        let wt_dev = gpu.alloc(wt_b.len())?;
        let out_dev = gpu.alloc(m * hidden * 4)?;
        gpu.copy_h2d(&ch_b, ch_dev)?;
        gpu.copy_h2d(&wt_b, wt_dev)?;

        moe_decode_mx(
            gpu,
            &k,
            &sc,
            &slab,
            [sw1_l1, sw3_l1, sw2_l1],
            ch_dev,
            wt_dev,
            out_dev,
            m,
            &shape,
            true,
            stream,
        )?;
        gpu.synchronize(stream)?;

        let mut got_q = vec![0u8; m * hidden];
        let mut got_sf = vec![0u8; m * (hidden / 32)];
        let mut got_out_b = vec![0u8; m * hidden * 4];
        gpu.copy_d2h(sc.act_q, &mut got_q)?;
        gpu.copy_d2h(sc.act_sf, &mut got_sf)?;
        gpu.copy_d2h(out_dev, &mut got_out_b)?;

        let fp4_dot =
            |xq: &[u8], xs: &[u8], wd: &[u8], ws: &[u8], nr: usize, nc: usize| -> Vec<f32> {
                let mut out = vec![0.0f32; nr];
                for row in 0..nr {
                    let mut sum = 0.0f32;
                    for blk in 0..(nc / 32) {
                        let sa = decode_e8m0(xs[blk]);
                        let sb = decode_e8m0(ws[row * (nc / 32) + blk]);
                        let mut p = 0.0f32;
                        for i in 0..16 {
                            let byte = wd[row * (nc / 2) + blk * 16 + i];
                            p += decode_e4m3(xq[blk * 32 + 2 * i]) * decode_e2m1(byte & 0xF);
                            p += decode_e4m3(xq[blk * 32 + 2 * i + 1]) * decode_e2m1(byte >> 4);
                        }
                        sum += p * sa * sb;
                    }
                    out[row] = sum;
                }
                out
            };
        let fp8_dot =
            |xq: &[u8], xs: &[u8], wd: &[u8], ws: &[u8], nr: usize, nc: usize| -> Vec<f32> {
                let mut out = vec![0.0f32; nr];
                for row in 0..nr {
                    let mut sum = 0.0f32;
                    for blk in 0..(nc / 32) {
                        let sa = decode_e8m0(xs[blk]);
                        let sb = decode_e8m0(ws[row * (nc / 32) + blk]);
                        let mut p = 0.0f32;
                        for j in 0..32 {
                            p += decode_e4m3(xq[blk * 32 + j])
                                * decode_e4m3(wd[row * nc + blk * 32 + j]);
                        }
                        sum += p * sa * sb;
                    }
                    out[row] = sum;
                }
                out
            };
        let swiglu_q = |g: &[f32], u: &[f32], w: f32| -> (Vec<u8>, Vec<u8>) {
            let mut vals = vec![0.0f32; inter_part];
            for i in 0..inter_part {
                let gf = bf16_to_f32(f32_to_bf16(g[i])).min(10.0);
                let uf = bf16_to_f32(f32_to_bf16(u[i])).clamp(-10.0, 10.0);
                vals[i] = bf16_to_f32(f32_to_bf16(w * (gf / (1.0 + (-gf).exp()) * uf)));
            }
            let mut q = Vec::with_capacity(inter_part);
            let mut s = Vec::with_capacity(inter_part / 32);
            for blk in 0..(inter_part / 32) {
                let (cq, cs, _) = quant_e4m3_block(&vals[blk * 32..(blk + 1) * 32]);
                q.extend_from_slice(&cq);
                s.push(cs);
            }
            (q, s)
        };

        let mut max_rel = 0.0f32;
        for r in 0..m {
            let xq = &got_q[r * hidden..(r + 1) * hidden];
            let xs = &got_sf[r * (hidden / 32)..(r + 1) * (hidden / 32)];
            let mut ref_out = vec![0.0f32; hidden];
            for slot in 0..top_k {
                let e = chosen[r * top_k + slot] as usize;
                let w = wts[r * top_k + slot];
                let g = fp4_dot(xq, xs, &host_e[e][0], &host_e[e][1], inter_part, hidden);
                let u = fp4_dot(xq, xs, &host_e[e][2], &host_e[e][3], inter_part, hidden);
                let (iq, is) = swiglu_q(&g, &u, w);
                let y = fp4_dot(&iq, &is, &host_e[e][4], &host_e[e][5], hidden, inter_part);
                for d in 0..hidden {
                    ref_out[d] += y[d];
                }
            }
            let sg = fp8_dot(xq, xs, &sw1_d, &sw1_s, inter_part, hidden);
            let su = fp8_dot(xq, xs, &sw3_d, &sw3_s, inter_part, hidden);
            let (siq, sis) = swiglu_q(&sg, &su, 1.0);
            let sy = fp8_dot(&siq, &sis, &sw2_d, &sw2_s, hidden, inter_part);
            for d in 0..hidden {
                ref_out[d] += sy[d];
                let idx = r * hidden + d;
                let got = f32::from_le_bytes(got_out_b[idx * 4..idx * 4 + 4].try_into().unwrap());
                let rel = (got - ref_out[d]).abs() / ref_out[d].abs().max(1.0);
                max_rel = max_rel.max(rel);
                assert!(
                    rel < 2e-3,
                    "L3 MoE mismatch m={m} r={r} d={d}: got={got} ref={}",
                    ref_out[d]
                );
            }
        }
        eprintln!("[L3 MoE decode m={m}] max_rel={max_rel:.2e} OK");
        for p in [x_dev, ch_dev, wt_dev, out_dev] {
            gpu.free(p)?;
        }
    }
    Ok(())
}
