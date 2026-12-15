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
    use crate::layers::deepseek_v41::moe::{self, MoeKernels};
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = L3Kernels::load(gpu)?;
    let hc_k = HcKernels::load(gpu)?;
    let moe_k = MoeKernels::load(gpu)?;
    let dk = DraftKernels::load(gpu)?;
    let tc_f32 = gpu.kernel("dsv41_tc", "dsv41_fp8_gemv_tc8_f32_staged")?;
    fn bench(
        gpu: &dyn GpuBackend,
        stream: u64,
        name: &str,
        bytes: usize,
        iters: usize,
        mut f: impl FnMut() -> Result<()>,
    ) -> Result<()> {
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
        let gbs = (bytes as f64) / (us * 1e3);
        eprintln!("[1214 {name:30}] {us:7.1} us ({gbs:6.1} GB/s)");
        Ok(())
    }

    // 1. HC site (H=5120, hc=4): 24 * 20480 * 4 = 1.966 MB cold
    let hc_sh = HcShape {
        hidden: 5120,
        copies: 4,
        sinkhorn_iters: 20,
        norm_eps: 1e-6,
        hc_eps: 1e-4,
    };
    let fn_d = gpu.alloc(24 * 20480 * 4)?;
    let sc_d = gpu.alloc(12)?;
    let bs_d = gpu.alloc(24 * 4)?;
    let st_d = gpu.alloc(6 * 4 * 5120 * 2)?;
    let pre_d = gpu.alloc(6 * 4 * 4)?;
    let post_d = gpu.alloc(6 * 4 * 4)?;
    let comb_d = gpu.alloc(6 * 16 * 4)?;
    let nw_d = gpu.alloc(5120 * 2)?;
    let col_d = gpu.alloc(6 * 5120 * 2)?;
    let nrm_d = gpu.alloc(6 * 5120 * 2)?;
    let qnt_d = gpu.alloc(6 * 5120 * 2)?;
    let prt_d = gpu.alloc(hc_sh.partials(6))?;
    let aq_d = gpu.alloc(6 * 8192)?;
    let asf_d = gpu.alloc(6 * 256)?;
    let site_w = HcSite {
        fn_: fn_d,
        scale: sc_d,
        base: bs_d,
    };
    let site_o = SiteOut {
        collapsed: col_d,
        normed: nrm_d,
        quantized: qnt_d,
        partials: prt_d,
    };
    // Flush L2 with 40MB array to measure TRUE cold DRAM bandwidth!
    let l2_flush = gpu.alloc(40 * 1024 * 1024)?;
    for &m in &[1usize, 6] {
        bench(
            gpu,
            stream,
            &format!("hc_site_mx M={m} (L2-warm)"),
            24 * 20480 * 4,
            200,
            || {
                hc::site_mx(
                    gpu,
                    &hc_k,
                    &hc_sh,
                    &site_w,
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
        // Cold-DRAM HC site: rotate over 16 copies of fn_ (32 MB > 24 MB L2)
        let fn_big = gpu.alloc(16 * 24 * 20480 * 4)?;
        let mut idx = 0usize;
        bench(
            gpu,
            stream,
            &format!("hc_site_mx M={m} (COLD)"),
            24 * 20480 * 4,
            160,
            || {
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

    // 2. wo_a (groups=2, n=1024, k=4096): groups_mx_q vs groups_mx (COLD: 4 copies = 35 MB)
    let woa_sz = 2 * 1024 * 4096;
    let woa_big = gpu.alloc(4 * woa_sz)?;
    let woa_sbig = gpu.alloc(4 * woa_sz / 32)?;
    let out_d = gpu.alloc(6 * 32320 * 4)?;
    let out_sf = gpu.alloc(6 * 2048 / 32)?;
    for &m in &[1usize, 6] {
        let mut i = 0usize;
        bench(
            gpu,
            stream,
            &format!("wo_a groups_mx_q M={m} COLD"),
            woa_sz + woa_sz / 32,
            80,
            || {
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
        let mut j = 0usize;
        bench(
            gpu,
            stream,
            &format!("wo_a groups_mx   M={m} COLD"),
            woa_sz + woa_sz / 32,
            80,
            || {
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

    // 3. HeadPick: 32320 x 5120 (170.7 MB -> naturally COLD!)
    let (nh, kh) = (32320usize, 5120usize);
    let wh_d = gpu.alloc(nh * kh)?;
    let sh_d = gpu.alloc(nh * kh / 32)?;
    let xh_d = gpu.alloc(6 * kh * 2)?;
    for &m in &[1usize, 6] {
        bench(
            gpu,
            stream,
            &format!("HeadPick bf16_l1 M={m}"),
            nh * kh + nh * kh / 32,
            30,
            || {
                KernelLaunch::new(gpu, k.fp8_gemv_bf16_l1)
                    .grid([(nh / 8) as u32, 1, 1])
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
            gpu,
            stream,
            &format!("HeadPick OLD tc8 M={m}"),
            nh * kh + nh * kh / 32,
            30,
            || {
                KernelLaunch::new(gpu, tc_f32)
                    .grid([(nh / 16) as u32, 1, 1])
                    .block([256, 1, 1])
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
            gpu,
            stream,
            &format!("HeadPick L1 MX8  M={m}"),
            nh * kh + nh * kh / 32,
            30,
            || {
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
    // 4. Draft FP4 L3 head: 32320 x 5120 / 2 = 87.9 MB COLD!
    bench(
        gpu,
        stream,
        "Draft head FP4_L3 M=5",
        nh * kh / 2 + nh * kh / 32,
        40,
        || {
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
    let slab = ExpertSlab {
        base: slab_d,
        data: data_b,
        scales: scales_b,
        l3: true,
    };
    for &(m, step) in &[(1usize, 1usize), (3, 5), (6, 4)] {
        let mut ch = Vec::new();
        let mut wt = Vec::new();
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
        // Build union once
        KernelLaunch::new(gpu, k.moe_union)
            .grid([1, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(ch_d)
            .arg_ptr(wt_d)
            .arg_ptr(sc.moe_union)
            .arg_u32(m as u32)
            .arg_u32(top_k as u32)
            .arg_u32(experts as u32)
            .launch(stream)?;
        bench(
            gpu,
            stream,
            &format!("MoE UP   M={m} ({:2}u) 576", uniq.len()),
            up_bytes,
            40,
            || {
                KernelLaunch::new(gpu, k.moe_up_mx)
                    .grid([(inter_part / 32) as u32, (m * top_k + 1) as u32, 1])
                    .block([256, 1, 1])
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
                    .launch(stream)
            },
        )?;
        bench(
            gpu,
            stream,
            &format!("MoE DOWN M={m} ({:2}u) 576", uniq.len()),
            dn_bytes,
            40,
            || {
                KernelLaunch::new(gpu, k.moe_down_mx)
                    .grid([(hidden / 32) as u32, 1, 1])
                    .block([192, 1, 1])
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
                    .launch(stream)
            },
        )?;
        gpu.free(ch_d)?;
        gpu.free(wt_d)?;
    }

    // 6. Router TC (384 x 5120 BF16 = 3.93 MB -> rotate 8 copies = 31.4 MB COLD!)
    let g_sz = 384 * 5120 * 2;
    let g_big = gpu.alloc(8 * g_sz)?;
    let b_d = gpu.alloc(384 * 4)?;
    let rs_d = gpu.alloc(6 * 384 * 4)?;
    let ch_d = gpu.alloc(6 * 6 * 4)?;
    let wt_d = gpu.alloc(6 * 6 * 4)?;
    let mut gi = 0usize;
    bench(gpu, stream, "route_tc M=6 COLD", g_sz, 120, || {
        let gp = g_big.offset((gi & 7) * g_sz);
        gi += 1;
        moe::route_fast(
            gpu,
            &moe_k,
            xh_d,
            gp,
            b_d,
            DevicePtr::NULL,
            DevicePtr::NULL,
            0,
            rs_d,
            ch_d,
            wt_d,
            6,
            5120,
            384,
            6,
            1.0,
            true,
            false,
            stream,
        )
    })?;
    let _ = (l2_flush, data_b, scales_b, stride);
    Ok(())
}
