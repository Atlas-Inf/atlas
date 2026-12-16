// SPDX-License-Identifier: AGPL-3.0-only

//! GB10 L1/L3 bandwidth microbench test (`dsv41_l3.cu`).

use anyhow::Result;
use spark_runtime::gpu::GpuBackend;

use super::*;
use crate::layers::deepseek_v41::hc::HcShape;
use crate::layers::deepseek_v41::test_support::backend;
use crate::layers::deepseek_v41::weights::ExpertSlab;

#[test]
#[ignore = "needs GB10 GPU"]
fn l3_bandwidth_microbench() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = L3Kernels::load(gpu)?;
    let tc_fp8 = gpu.kernel("dsv41_tc", "dsv41_fp8_gemv_tc8")?;
    let tc_fp8_f32_st = gpu.kernel("dsv41_tc", "dsv41_fp8_gemv_tc8_f32_staged")?;
    let mxg_orig = gpu.kernel("dsv41_mxg", "dsv41_mxg")?;

    // 1. Compare L1 dsv41_fp8_gemv_mx vs old dsv41_fp8_gemv_tc8 on [5120, 5120] & [32768, 5120]
    for &(n, cols, label) in &[
        (1280usize, 5120usize, "wq_a 1280x5120"),
        (320, 5120, "wq_a_tp 320x5120"),
        (8192, 1280, "wq_b 8192x1280"),
        (5120, 2048, "wo_b 5120x2048"),
        (32768, 5120, "head 32768x5120"),
    ] {
        let w_rm = gpu.alloc(n * cols)?;
        let s_rm = gpu.alloc(n * cols / 32)?;
        gpu.memset(w_rm, 0x38, n * cols)?;
        gpu.memset(s_rm, 127, n * cols / 32)?;
        let w_l1 = alloc_l1_fp8(
            gpu,
            &k,
            Slice {
                data: w_rm,
                scales: s_rm,
            },
            n,
            cols,
            stream,
        )?;
        let x = gpu.alloc(16 * cols * 2)?;
        let aq = gpu.alloc(16 * cols)?;
        let asf = gpu.alloc(16 * cols / 32)?;
        let out = gpu.alloc(16 * n * 4)?;
        gpu.memset(x, 0x3F, 16 * cols * 2)?;
        act_quant_mx(gpu, &k, x, aq, asf, 16, cols, stream)?;
        gpu.synchronize(stream)?;
        let bytes = (n * cols + n * cols / 32) as f64;
        for &m in &[1usize, 6] {
            let iters = if n >= 32768 { 20 } else { 100 };
            // Warmup + time L1
            for _ in 0..5 {
                fp8_gemv_mx(
                    gpu,
                    &k,
                    aq,
                    asf,
                    w_l1,
                    out,
                    m,
                    n,
                    cols,
                    n,
                    GemvOutMode::Bf16RowMajor,
                    stream,
                )?;
            }
            gpu.synchronize(stream)?;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                fp8_gemv_mx(
                    gpu,
                    &k,
                    aq,
                    asf,
                    w_l1,
                    out,
                    m,
                    n,
                    cols,
                    n,
                    GemvOutMode::Bf16RowMajor,
                    stream,
                )?;
            }
            gpu.synchronize(stream)?;
            let us_l1 = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let gbs_l1 = bytes / (us_l1 * 1e3);

            // Warmup + time old TC
            let old_k = if n >= 32768 { tc_fp8_f32_st } else { tc_fp8 };
            for _ in 0..5 {
                KernelLaunch::new(gpu, old_k)
                    .grid([(n / 16) as u32, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(x)
                    .arg_ptr(w_rm)
                    .arg_ptr(s_rm)
                    .arg_ptr(out)
                    .arg_u32(m as u32)
                    .arg_u32(n as u32)
                    .arg_u32(cols as u32)
                    .arg_u32(n as u32)
                    .launch(stream)?;
            }
            gpu.synchronize(stream)?;
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                KernelLaunch::new(gpu, old_k)
                    .grid([(n / 16) as u32, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(x)
                    .arg_ptr(w_rm)
                    .arg_ptr(s_rm)
                    .arg_ptr(out)
                    .arg_u32(m as u32)
                    .arg_u32(n as u32)
                    .arg_u32(cols as u32)
                    .arg_u32(n as u32)
                    .launch(stream)?;
            }
            gpu.synchronize(stream)?;
            let us_old = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let gbs_old = bytes / (us_old * 1e3);
            eprintln!(
                "[BENCH {label:16} M={m}] L1={us_l1:6.1}us ({gbs_l1:5.1} GB/s) vs OLD={us_old:6.1}us ({gbs_old:5.1} GB/s)"
            );
        }
        for p in [w_rm, s_rm, w_l1.data, w_l1.scales, x, aq, asf, out] {
            gpu.free(p)?;
        }
    }

    // 2. Compare MoE decode (M=1, M=6) + Prefill mxg_l3 vs mxg_orig on real dimensions (inter_part=384, hidden=5120, 64 experts)
    let (hidden, inter_part, experts, top_k) = (5120usize, 384usize, 64usize, 6usize);
    let data_b = inter_part * hidden / 2;
    let scales_b = inter_part * hidden / 32;
    let stride = 3 * (data_b + scales_b);
    let slab_rm = gpu.alloc(experts * stride)?;
    let slab_l3 = gpu.alloc(experts * stride)?;
    gpu.memset(slab_rm, 0x21, experts * stride)?;
    gpu.memset(slab_l3, 0x21, experts * stride)?;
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
        o_groups: 16,
        o_rank: 256,
        rope: 64,
        inter: inter_part * PARTS,
        experts,
        top_k,
        route_scale: 1.0,
        swiglu_limit: 10.0,
        norm_eps: 1e-6,
        index_topk: 512,
        index_heads: 64,
        candidate_blocks: 64,
        candidate_block_size: 16,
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
    let slab = ExpertSlab {
        base: slab_l3,
        data: data_b,
        scales: scales_b,
        l3: true,
        scale_code: DevicePtr::NULL,
        code_mat_stride: 0,
    };
    let out = gpu.alloc(16 * hidden * 4)?;
    for &m in &[1usize, 6] {
        let mut ch = Vec::new();
        let mut wt = Vec::new();
        for r in 0..m {
            for s in 0..top_k {
                ch.push(((r * 4 + s) % experts) as u32); // M=1 -> 6 unique, M=6 -> 26 unique
                wt.push(0.2f32);
            }
        }
        let unique: std::collections::HashSet<u32> = ch.iter().copied().collect();
        let ch_b: Vec<u8> = ch.iter().flat_map(|v| v.to_le_bytes()).collect();
        let wt_b: Vec<u8> = wt.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ch_d = gpu.alloc(ch_b.len())?;
        let wt_d = gpu.alloc(wt_b.len())?;
        gpu.copy_h2d(&ch_b, ch_d)?;
        gpu.copy_h2d(&wt_b, wt_d)?;
        for _ in 0..5 {
            moe_decode_mx(
                gpu,
                &k,
                &sc,
                &slab,
                [sw1, sw3, sw2],
                ch_d,
                wt_d,
                out,
                m,
                &shape,
                false,
                stream,
            )?;
        }
        gpu.synchronize(stream)?;
        let t0 = std::time::Instant::now();
        let iters = 30;
        for _ in 0..iters {
            moe_decode_mx(
                gpu,
                &k,
                &sc,
                &slab,
                [sw1, sw3, sw2],
                ch_d,
                wt_d,
                out,
                m,
                &shape,
                false,
                stream,
            )?;
        }
        gpu.synchronize(stream)?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bytes =
            (unique.len() * stride + 3 * (inter_part * hidden + inter_part * hidden / 32)) as f64;
        eprintln!(
            "[BENCH MoE L3 M={m} ({} uniq)] {us:6.1}us ({:5.1} GB/s) => 40L={:.2}ms",
            unique.len(),
            bytes / (us * 1e3),
            us * 40.0 / 1000.0
        );
        gpu.free(ch_d)?;
        gpu.free(wt_d)?;
    }

    // 3. Prefill mxg_l3 vs mxg_orig: 64 experts x 128 pairs = 8192 pairs
    let pairs = experts * 128;
    let codes = gpu.alloc(pairs * hidden)?;
    let sfa = gpu.alloc(pairs * (hidden / 32))?;
    let act_c = gpu.alloc(pairs * inter_part)?;
    let act_s = gpu.alloc(pairs * (inter_part / 32))?;
    let pair_out = gpu.alloc(pairs * (hidden / 4) * 2)?;
    let mut tiles_h = Vec::with_capacity(experts * 3);
    for e in 0..experts {
        tiles_h.extend([e as u32, (e * 128) as u32, 128u32]);
    }
    let tiles_b: Vec<u8> = tiles_h.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tiles_d = gpu.alloc(tiles_b.len())?;
    gpu.copy_h2d(&tiles_b, tiles_d)?;
    for (name, kern, shm, sl) in [
        ("OLD mxg", mxg_orig, 49_664u32, slab_rm),
        ("NEW mxg_l3", k.mxg_l3, MXG_L3_SHARED, slab_l3),
    ] {
        for _ in 0..2 {
            KernelLaunch::new(gpu, kern)
                .grid([(inter_part / 64) as u32, experts as u32, 1])
                .block([128, 1, 1])
                .shared_mem(shm)
                .arg_ptr(codes)
                .arg_ptr(sfa)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(sl)
                .arg_ptr(tiles_d)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(DevicePtr::NULL)
                .arg_u64(stride as u64)
                .arg_u32(0)
                .arg_u32((data_b + scales_b) as u32)
                .arg_u32(data_b as u32)
                .arg_u32((data_b + scales_b + data_b) as u32)
                .arg_u32(64)
                .arg_u32(0)
                .arg_u32(hidden as u32)
                .arg_u32(inter_part as u32)
                .arg_u32(0)
                .arg_u64(0)
                .arg_ptr(act_c)
                .arg_ptr(act_s)
                .arg_ptr(DevicePtr::NULL)
                .arg_f32(10.0)
                .arg_u32(inter_part as u32)
                .launch(stream)?;
        }
        gpu.synchronize(stream)?;
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            KernelLaunch::new(gpu, kern)
                .grid([(inter_part / 64) as u32, experts as u32, 1])
                .block([128, 1, 1])
                .shared_mem(shm)
                .arg_ptr(codes)
                .arg_ptr(sfa)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(sl)
                .arg_ptr(tiles_d)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(DevicePtr::NULL)
                .arg_u64(stride as u64)
                .arg_u32(0)
                .arg_u32((data_b + scales_b) as u32)
                .arg_u32(data_b as u32)
                .arg_u32((data_b + scales_b + data_b) as u32)
                .arg_u32(64)
                .arg_u32(0)
                .arg_u32(hidden as u32)
                .arg_u32(inter_part as u32)
                .arg_u32(0)
                .arg_u64(0)
                .arg_ptr(act_c)
                .arg_ptr(act_s)
                .arg_ptr(DevicePtr::NULL)
                .arg_f32(10.0)
                .arg_u32(inter_part as u32)
                .launch(stream)?;
        }
        gpu.synchronize(stream)?;
        let ms_in = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
        let gbs_in = (experts * 2 * (data_b + scales_b)) as f64 / (ms_in * 1e6);
        eprintln!("[BENCH PREFILL {name:10} IN  64e] {ms_in:6.2}ms ({gbs_in:5.1} GB/s)");
        let w2_off = (2 * (data_b + scales_b)) as u32;
        gpu.synchronize(stream)?;
        let t1 = std::time::Instant::now();
        for _ in 0..10 {
            KernelLaunch::new(gpu, kern)
                .grid([((hidden / 4) / 128) as u32, experts as u32, 1])
                .block([128, 1, 1])
                .shared_mem(shm)
                .arg_ptr(act_c)
                .arg_ptr(act_s)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(sl)
                .arg_ptr(tiles_d)
                .arg_ptr(pair_out)
                .arg_ptr(pair_out)
                .arg_u64(stride as u64)
                .arg_u32(w2_off)
                .arg_u32(w2_off)
                .arg_u32(w2_off + data_b as u32)
                .arg_u32(w2_off + data_b as u32)
                .arg_u32(128)
                .arg_u32(64)
                .arg_u32(inter_part as u32)
                .arg_u32((hidden / 4) as u32)
                .arg_u32(0)
                .arg_u64(0)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(DevicePtr::NULL)
                .arg_f32(0.0)
                .arg_u32((hidden / 4) as u32)
                .launch(stream)?;
        }
        gpu.synchronize(stream)?;
        let ms_out = t1.elapsed().as_secs_f64() * 1e3 / 10.0;
        let gbs_out = (experts * (data_b + scales_b) / 4) as f64 / (ms_out * 1e6);
        eprintln!("[BENCH PREFILL {name:10} OUT 64e] {ms_out:6.2}ms ({gbs_out:5.1} GB/s)");
    }

    // 4. wo_a grouped FP8 GEMV (16 heads x 1024 x 512)
    {
        let (groups, n, cols) = (16usize, 1024usize, 512usize);
        let w_rm = gpu.alloc(groups * n * cols)?;
        let s_rm = gpu.alloc(groups * n * cols / 32)?;
        gpu.memset(w_rm, 0x38, groups * n * cols)?;
        gpu.memset(s_rm, 127, groups * n * cols / 32)?;
        let w_l1 = alloc_l1_fp8_groups(
            gpu,
            &k,
            Slice {
                data: w_rm,
                scales: s_rm,
            },
            groups,
            n,
            cols,
            stream,
        )?;
        let x = gpu.alloc(16 * groups * cols * 2)?;
        let aq = gpu.alloc(16 * groups * cols)?;
        let asf = gpu.alloc(16 * groups * cols / 32)?;
        let out = gpu.alloc(16 * n)?;
        let out_sf = gpu.alloc(16 * n / 32)?;
        gpu.memset(x, 0x3F, 16 * groups * cols * 2)?;
        act_quant_mx(gpu, &k, x, aq, asf, 16, groups * cols, stream)?;
        gpu.synchronize(stream)?;
        let bytes = (groups * n * cols + groups * n * cols / 32) as f64;
        for &m in &[1usize, 6, 8, 12] {
            for _ in 0..5 {
                fp8_gemv_groups_mx_q(
                    gpu, &k, aq, asf, w_l1, out, out_sf, m, groups, n, cols, stream,
                )?;
            }
            gpu.synchronize(stream)?;
            let t0 = std::time::Instant::now();
            for _ in 0..50 {
                fp8_gemv_groups_mx_q(
                    gpu, &k, aq, asf, w_l1, out, out_sf, m, groups, n, cols, stream,
                )?;
            }
            gpu.synchronize(stream)?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
            eprintln!(
                "[BENCH wo_a 16x1024x512 M={m:2}] {us:6.1}us ({:5.1} GB/s) => 40L={:.2}ms",
                bytes / (us * 1e3),
                us * 40.0 / 1e3
            );
        }
    }

    // 5. Q2 head screen timing (32320 x 5120) vs FP8 L1 head
    {
        let (n, cols) = (32320usize, 5120usize);
        let q2_s = gpu.kernel("dsv41_head", "dsv41_head_q2_screen")?;
        let codes = gpu.alloc((n / 16) * (cols / 32) * 32 * 4)?;
        let scales = gpu.alloc((n / 16) * (cols / 32) * 16 * 4)?;
        let x = gpu.alloc(16 * cols * 2)?;
        let coarse = gpu.alloc(16 * n * 4)?;
        let row_max = gpu.alloc(16 * 4)?;
        gpu.memset(codes, 0x55, (n / 16) * (cols / 32) * 32 * 4)?;
        gpu.memset(scales, 0x38, (n / 16) * (cols / 32) * 16 * 4)?;
        gpu.memset(x, 0x3F, 16 * cols * 2)?;
        let bytes = ((n / 16) * (cols / 32) * (32 + 16) * 4) as f64;
        for &m in &[1usize, 6, 8, 12] {
            for _ in 0..5 {
                KernelLaunch::new(gpu, q2_s)
                    .grid([(n / 16).div_ceil(8) as u32, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(x)
                    .arg_ptr(codes)
                    .arg_ptr(scales)
                    .arg_ptr(coarse)
                    .arg_ptr(row_max)
                    .arg_u32(m as u32)
                    .arg_u32(n as u32)
                    .arg_u32(cols as u32)
                    .launch(stream)?;
            }
            gpu.synchronize(stream)?;
            let t0 = std::time::Instant::now();
            for _ in 0..30 {
                KernelLaunch::new(gpu, q2_s)
                    .grid([(n / 16).div_ceil(8) as u32, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(x)
                    .arg_ptr(codes)
                    .arg_ptr(scales)
                    .arg_ptr(coarse)
                    .arg_ptr(row_max)
                    .arg_u32(m as u32)
                    .arg_u32(n as u32)
                    .arg_u32(cols as u32)
                    .launch(stream)?;
            }
            gpu.synchronize(stream)?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / 30.0;
            eprintln!(
                "[BENCH head_q2_screen 32320x5120 M={m:2}] {us:6.1}us ({:5.1} GB/s)",
                bytes / (us * 1e3)
            );
        }
    }
    Ok(())
}
