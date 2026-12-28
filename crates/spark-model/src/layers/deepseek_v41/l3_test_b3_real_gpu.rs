// SPDX-License-Identifier: AGPL-3.0-only

//! Wave B3 real 1214 kernel microbench test on GB10.

use anyhow::Result;
use spark_runtime::gpu::GpuBackend;

use super::*;
use crate::layers::deepseek_v41::draft_ops::DraftKernels;
use crate::layers::deepseek_v41::hc::HcShape;
use crate::layers::deepseek_v41::test_support::{backend, le_bytes, upload};
use crate::layers::deepseek_v41::weights::ExpertSlab;

#[test]
#[ignore = "needs GB10 GPU"]
fn wave_b3_real_1214_kernel_bench() -> Result<()> {
    use crate::layers::deepseek_v41::hc::{self, HcKernels, HcSite, SiteOut};
    use crate::layers::deepseek_v41::moe::MoeKernels;
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = L3Kernels::load(gpu)?;
    let hc_k = HcKernels::load(gpu)?;
    let moe_k = MoeKernels::load(gpu)?;
    let dk = DraftKernels::load(gpu)?;
    let bench =
        |name: &str, bytes: usize, iters: usize, f: &mut dyn FnMut() -> Result<()>| -> Result<()> {
            for _ in 0..5 {
                f()?;
            }
            gpu.synchronize(stream)?;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                f()?;
            }
            gpu.synchronize(stream)?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!(
                "[1214 {name:30}] {us:7.1} us ({:6.1} GB/s)",
                (bytes as f64) / (us * 1e3)
            );
            Ok(())
        };

    let hc_sh = HcShape {
        hidden: 5120,
        copies: 4,
        sinkhorn_iters: 20,
        norm_eps: 1e-6,
        hc_eps: 1e-4,
    };
    let (sc_d, bs_d) = (gpu.alloc(12)?, gpu.alloc(24 * 4)?);
    let (st_d, pre_d, post_d, comb_d) = (
        gpu.alloc(6 * 4 * 5120 * 2)?,
        gpu.alloc(6 * 16)?,
        gpu.alloc(6 * 16)?,
        gpu.alloc(6 * 64)?,
    );
    let (nw_d, col_d, nrm_d, qnt_d) = (
        gpu.alloc(5120 * 2)?,
        gpu.alloc(6 * 10240)?,
        gpu.alloc(6 * 10240)?,
        gpu.alloc(6 * 10240)?,
    );
    let (prt_d, aq_d, asf_d) = (
        gpu.alloc(hc_sh.partials(6))?,
        gpu.alloc(6 * 8192)?,
        gpu.alloc(6 * 256)?,
    );
    let site_o = SiteOut {
        collapsed: col_d,
        normed: nrm_d,
        quantized: qnt_d,
        partials: prt_d,
    };
    let l2_flush = gpu.alloc(40 * 1024 * 1024)?;
    for &m in &[1usize, 6] {
        let fn_big = gpu.alloc(16 * 24 * 20480 * 4)?;
        let mut idx = 0usize;
        bench(
            &format!("hc_site_mx M={m} (COLD)"),
            24 * 20480 * 4,
            160,
            &mut || {
                let sw = HcSite {
                    fn_: fn_big.offset((idx & 15) * 24 * 20480 * 4),
                    scale: sc_d,
                    base: bs_d,
                };
                idx += 1;
                hc::site_mx(
                    gpu,
                    &hc_k,
                    &hc_sh,
                    &sw,
                    None,
                    st_d,
                    pre_d,
                    pre_d,
                    post_d,
                    comb_d,
                    nw_d,
                    site_o,
                    Some((aq_d, asf_d)),
                    m,
                    stream,
                )
            },
        )?;
        gpu.free(fn_big)?;
    }

    let (woa_sz, out_d, out_sf) = (
        2 * 1024 * 4096,
        gpu.alloc(6 * 32320 * 4)?,
        gpu.alloc(6 * 64)?,
    );
    let (woa_big, woa_sbig) = (gpu.alloc(4 * woa_sz)?, gpu.alloc(4 * woa_sz / 32)?);
    for &m in &[1usize, 6] {
        let (mut i, mut j) = (0usize, 0usize);
        bench(
            &format!("wo_a groups_mx_q M={m} COLD"),
            woa_sz + woa_sz / 32,
            80,
            &mut || {
                let s = Slice {
                    data: woa_big.offset((i & 3) * woa_sz),
                    scales: woa_sbig.offset((i & 3) * (woa_sz / 32)),
                };
                i += 1;
                fp8_gemv_groups_mx_q(
                    gpu, &k, aq_d, asf_d, s, out_d, out_sf, m, 2, 1024, 4096, stream,
                )
            },
        )?;
        bench(
            &format!("wo_a groups_mx   M={m} COLD"),
            woa_sz + woa_sz / 32,
            80,
            &mut || {
                let s = Slice {
                    data: woa_big.offset((j & 3) * woa_sz),
                    scales: woa_sbig.offset((j & 3) * (woa_sz / 32)),
                };
                j += 1;
                fp8_gemv_groups_mx(gpu, &k, aq_d, asf_d, s, out_d, m, 2, 1024, 4096, stream)
            },
        )?;
    }
    gpu.free(woa_big)?;
    gpu.free(woa_sbig)?;

    let wqb_sz = 8192 * 1280;
    let (wqb_big, wqb_sbig) = (gpu.alloc(4 * wqb_sz)?, gpu.alloc(4 * wqb_sz / 32)?);
    let (mut qi, mut bi, mut ti) = (0usize, 0usize, 0usize);
    bench(
        "wq_b w4 MT=2 M=1 COLD",
        wqb_sz + wqb_sz / 32,
        80,
        &mut || {
            let s = Slice {
                data: wqb_big.offset((qi & 3) * wqb_sz),
                scales: wqb_sbig.offset((qi & 3) * (wqb_sz / 32)),
            };
            qi += 1;
            fp8_gemv_mx(
                gpu,
                &k,
                aq_d,
                asf_d,
                s,
                out_d,
                1,
                8192,
                1280,
                8192,
                GemvOutMode::Bf16RowMajor,
                stream,
            )
        },
    )?;
    bench(
        "wo_b w4 MT=2 M=1 COLD",
        wqb_sz + wqb_sz / 32,
        80,
        &mut || {
            let s = Slice {
                data: wqb_big.offset((bi & 3) * wqb_sz),
                scales: wqb_sbig.offset((bi & 3) * (wqb_sz / 32)),
            };
            bi += 1;
            fp8_gemv_mx(
                gpu,
                &k,
                aq_d,
                asf_d,
                s,
                out_d,
                1,
                5120,
                2048,
                5120,
                GemvOutMode::Bf16SublayerParts,
                stream,
            )
        },
    )?;
    let qka_sz = 448 * 5120;
    let ks_sc = L3Scratch::alloc(
        gpu,
        &Shape {
            hidden: 5120,
            heads: 64,
            q_rank: 1280,
            o_groups: 8,
            o_rank: 1024,
            rope: 64,
            inter: 2304,
            experts: 384,
            top_k: 6,
            route_scale: 1.0,
            swiglu_limit: 10.0,
            norm_eps: 1e-6,
            index_topk: 512,
            index_heads: 32,
            candidate_blocks: 64,
            candidate_block_size: 16,
            image_token_id: 0,
            hc: hc_sh,
        },
    )?;
    bench(
        "wq_a+wkv MT=2 M=1 COLD",
        qka_sz + qka_sz / 32,
        80,
        &mut || {
            let off = (ti & 15) * qka_sz;
            let sa = Slice {
                data: wqb_big.offset(off),
                scales: wqb_sbig.offset(off / 32),
            };
            let sb = Slice {
                data: wqb_big.offset(off + 320 * 5120),
                scales: wqb_sbig.offset((off + 320 * 5120) / 32),
            };
            ti += 1;
            fp8_gemv_two_mx(
                gpu,
                &k,
                aq_d,
                asf_d,
                (sa, out_d, 320, 448),
                (sb, out_d.offset(640), 128, 448),
                1,
                5120,
                stream,
            )
        },
    )?;
    let mut ti2 = 0usize;
    bench(
        "wq_a+wkv ks3  M=1 COLD",
        qka_sz + qka_sz / 32,
        80,
        &mut || {
            let off = (ti2 & 15) * qka_sz;
            let sa = Slice {
                data: wqb_big.offset(off),
                scales: wqb_sbig.offset(off / 32),
            };
            let sb = Slice {
                data: wqb_big.offset(off + 320 * 5120),
                scales: wqb_sbig.offset((off + 320 * 5120) / 32),
            };
            ti2 += 1;
            fp8_gemv_two_mx_ks3(
                gpu,
                &k,
                &ks_sc,
                (sa, out_d, 320, 448),
                (sb, out_d.offset(640), 128, 448),
                1,
                5120,
                stream,
            )
        },
    )?;
    gpu.free(wqb_big)?;
    gpu.free(wqb_sbig)?;
    let (nh, kh) = (32320usize, 5120usize);
    let (wh_d, sh_d, xh_d) = (
        gpu.alloc(nh * kh)?,
        gpu.alloc(nh * kh / 32)?,
        gpu.alloc(6 * kh * 2)?,
    );
    for &m in &[1usize, 6] {
        bench(
            &format!("HeadPick bf16_l1 M={m}"),
            nh * kh + nh * kh / 32,
            30,
            &mut || {
                KernelLaunch::new(gpu, k.fp8_gemv_bf16_l1)
                    .grid([(nh.div_ceil(16)) as u32, 1, 1])
                    .block([128, 1, 1])
                    .arg_ptr(xh_d)
                    .arg_ptr(wh_d)
                    .arg_ptr(sh_d)
                    .arg_ptr(out_d)
                    .arg_u32(m as u32)
                    .arg_u32(nh as u32)
                    .arg_u32(kh as u32)
                    .arg_u32(nh as u32)
                    .launch(stream)
            },
        )?;
        bench(
            &format!("HeadPick L1 MX8  M={m}"),
            nh * kh + nh * kh / 32,
            30,
            &mut || {
                fp8_gemv_mx(
                    gpu,
                    &k,
                    aq_d,
                    asf_d,
                    Slice {
                        data: wh_d,
                        scales: sh_d,
                    },
                    out_d,
                    m,
                    nh,
                    kh,
                    nh,
                    GemvOutMode::F32RowMajor,
                    stream,
                )
            },
        )?;
    }
    bench(
        "Draft head FP4_L3 M=5",
        nh * kh / 2 + nh * kh / 32,
        40,
        &mut || {
            crate::layers::deepseek_v41::draft_ops::fp4_gemv_mx(
                gpu, &dk, aq_d, asf_d, wh_d, sh_d, out_d, 5, nh, kh, nh, stream,
            )
        },
    )?;
    gpu.free(wh_d)?;
    gpu.free(sh_d)?;

    // 5. Real MoE 1214 (inter_part=576, H=5120, 64 experts -> 318 MB COLD!): split UP vs DOWN!
    let (hidden, inter_part, experts, top_k) = (5120usize, 576usize, 64usize, 6usize);
    let data_b = inter_part * hidden / 2;
    let scales_b = inter_part * hidden / 32;
    let stride = 3 * (data_b + scales_b);
    let slab_d = gpu.alloc(experts * stride)?;
    let sw1 = Slice {
        data: gpu.alloc(inter_part * hidden)?,
        scales: gpu.alloc(inter_part * hidden / 32)?,
    };
    let sw3 = Slice {
        data: gpu.alloc(inter_part * hidden)?,
        scales: gpu.alloc(inter_part * hidden / 32)?,
    };
    let sw2 = Slice {
        data: gpu.alloc(hidden * inter_part)?,
        scales: gpu.alloc(hidden * inter_part / 32)?,
    };
    let shape = Shape {
        hidden,
        heads: 64,
        q_rank: 1280,
        o_groups: 8,
        o_rank: 1024,
        rope: 64,
        inter: inter_part * PARTS,
        experts,
        top_k,
        route_scale: 1.0,
        swiglu_limit: 10.0,
        norm_eps: 1e-6,
        index_topk: 512,
        index_heads: 32,
        candidate_blocks: 64,
        candidate_block_size: 16,
        image_token_id: 0,
        hc: hc_sh,
    };
    let sc = L3Scratch::alloc(gpu, &shape)?;
    let mut slab = ExpertSlab {
        base: slab_d,
        data: data_b,
        scales: scales_b,
        l3: true,
        scale_code: DevicePtr::NULL,
        scale_exc: DevicePtr::NULL,
        code_mat_stride: 0,
    };
    let (sc_ptr, sc_mat_stride) = build_scale_code(gpu, &k, &slab, experts, stream)?;
    gpu.synchronize(stream)?;
    slab.scale_code = sc_ptr;
    slab.code_mat_stride = sc_mat_stride;
    for &(m, step) in &[(1usize, 1usize), (3, 5), (6, 4)] {
        let (mut ch, mut wt) = (Vec::new(), Vec::new());
        for r in 0..m {
            for s in 0..top_k {
                ch.push(((r * step + s) % experts) as u32);
                wt.push(0.2f32);
            }
        }
        let uniq: std::collections::HashSet<u32> = ch.iter().copied().collect();
        let ch_d = upload(gpu, &le_bytes(&ch, u32::to_le_bytes))?;
        let wt_d = upload(gpu, &le_bytes(&wt, f32::to_le_bytes))?;
        let up_bytes = uniq.len() * 2 * (data_b + scales_b)
            + 2 * (inter_part * hidden + inter_part * hidden / 32);
        let dn_bytes =
            uniq.len() * (data_b + scales_b) + (inter_part * hidden + inter_part * hidden / 32);
        KernelLaunch::new(gpu, k.moe_union)
            .grid([1, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(ch_d)
            .arg_ptr(wt_d)
            .arg_ptr(sc.moe_union)
            .arg_u32(m as u32)
            .arg_u32(top_k as u32)
            .arg_u32(experts as u32)
            .arg_ptr(sc.live_mask)
            .launch(stream)?;
        bench(
            &format!("MoE UP   M={m} ({:2}u) 576", uniq.len()),
            up_bytes,
            40,
            &mut || {
                KernelLaunch::new(gpu, k.moe_up_mx)
                    .grid([(inter_part / 32) as u32, (m * top_k + 1) as u32, 1])
                    .block([128, 1, 1])
                    .arg_ptr(sc.act_q)
                    .arg_ptr(sc.act_sf)
                    .arg_ptr(slab.base)
                    .arg_ptr(sc.moe_union)
                    .arg_ptr(sw1.data)
                    .arg_ptr(sw1.scales)
                    .arg_ptr(sw3.data)
                    .arg_ptr(sw3.scales)
                    .arg_ptr(sc.inner_q)
                    .arg_ptr(sc.inner_sf)
                    .arg_ptr(sc.shared_q)
                    .arg_ptr(sc.shared_sf)
                    .arg_u32(m as u32)
                    .arg_u32(inter_part as u32)
                    .arg_u32(hidden as u32)
                    .arg_u64(stride as u64)
                    .arg_u32(data_b as u32)
                    .arg_u32(scales_b as u32)
                    .arg_f32(10.0)
                    .arg_ptr(slab.scale_code)
                    .arg_u32(slab.code_mat_stride as u32)
                    .arg_ptr(slab.scale_exc)
                    .launch(stream)
            },
        )?;
        bench(
            &format!("MoE DOWN M={m} ({:2}u) 576", uniq.len()),
            dn_bytes,
            40,
            &mut || {
                KernelLaunch::new(gpu, k.moe_down_mx)
                    .grid([(hidden / 16) as u32, 1, 1])
                    .block([96, 1, 1])
                    .arg_ptr(sc.inner_q)
                    .arg_ptr(sc.inner_sf)
                    .arg_ptr(sc.shared_q)
                    .arg_ptr(sc.shared_sf)
                    .arg_ptr(slab.base)
                    .arg_ptr(sc.moe_union)
                    .arg_ptr(sw2.data)
                    .arg_ptr(sw2.scales)
                    .arg_ptr(out_d)
                    .arg_u32(m as u32)
                    .arg_u32(hidden as u32)
                    .arg_u32(inter_part as u32)
                    .arg_u64(stride as u64)
                    .arg_u32(data_b as u32)
                    .arg_u32(scales_b as u32)
                    .arg_u32(0)
                    .arg_ptr(slab.scale_code)
                    .arg_u32(slab.code_mat_stride as u32)
                    .arg_ptr(slab.scale_exc)
                    .launch(stream)
            },
        )?;
        gpu.free(ch_d)?;
        gpu.free(wt_d)?;
    }
    let g_sz = 384 * 5120 * 2;
    let (g_big, b_d, rs_d) = (
        gpu.alloc(8 * g_sz)?,
        gpu.alloc(384 * 4)?,
        gpu.alloc(8 * 384 * 4)?,
    );
    let route_shape = Shape {
        experts: 384,
        ..shape
    };
    let mut gi = 0usize;
    for &rm in &[1usize, 2, 4, 6, 8] {
        if rm <= 6 {
            bench(
                &format!("scores_vec    M={rm} COLD"),
                g_sz,
                120,
                &mut || {
                    let gp = g_big.offset((gi & 7) * g_sz);
                    gi += 1;
                    KernelLaunch::new(gpu, moe_k.scores_vec_bf16)
                        .grid([384u32, 1, 1])
                        .block([128, 1, 1])
                        .arg_ptr(xh_d)
                        .arg_ptr(gp)
                        .arg_ptr(rs_d)
                        .arg_u32(5120)
                        .arg_u32(384)
                        .arg_u32(rm as u32)
                        .launch(stream)
                },
            )?;
        }
        bench(
            &format!("scores_tc_l2  M={rm} COLD"),
            g_sz,
            120,
            &mut || {
                let gp = g_big.offset((gi & 7) * g_sz);
                gi += 1;
                KernelLaunch::new(gpu, moe_k.scores_tc_tiled)
                    .grid([(384 / 8) as u32, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(xh_d)
                    .arg_ptr(gp)
                    .arg_ptr(rs_d)
                    .arg_u32(5120)
                    .arg_u32(384)
                    .arg_u32(rm as u32)
                    .launch(stream)
            },
        )?;
        bench(
            &format!("route+union   M={rm} COLD"),
            g_sz,
            120,
            &mut || {
                let gp = g_big.offset((gi & 7) * g_sz);
                gi += 1;
                route_and_union_l3(
                    gpu,
                    &moe_k,
                    &k,
                    &sc,
                    xh_d,
                    gp,
                    Some(gp),
                    b_d,
                    DevicePtr::NULL,
                    DevicePtr::NULL,
                    rs_d,
                    rm,
                    &route_shape,
                    stream,
                )
            },
        )?;
    }
    let _ = (l2_flush, data_b, scales_b, stride);
    Ok(())
}
