// SPDX-License-Identifier: AGPL-3.0-only

//! GB10 GPU parity & bandwidth microbench tests for `dsv41_mxg_l3` prefill.

use anyhow::Result;
use spark_runtime::gpu::GpuBackend;

use super::*;
use crate::layers::deepseek_v41::test_support::backend;

fn f32_to_bf16(v: f32) -> u16 {
    atlas_core::numeric::f32_to_bf16(v)
}

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed
}

#[test]
#[ignore = "needs GB10 GPU"]
fn l3_mxg_prefill_matches_row_major_mxg() -> Result<()> {
    let gpu = backend()?;
    let stream = gpu.default_stream();
    let k = L3Kernels::load(gpu)?;
    let mxg_orig = gpu.kernel("dsv41_mxg", "dsv41_mxg")?;
    let (rows, inter_part, hidden, experts) = (96usize, 128usize, 256usize, 4usize);
    let data_b = inter_part * hidden / 2;
    let scales_b = inter_part * hidden / 32;
    let stride = 3 * (data_b + scales_b);
    let mut seed = 0xabcd_ef01_2345_6789u64;

    let slab_rm = gpu.alloc(experts * stride)?;
    let slab_l3 = gpu.alloc(experts * stride)?;
    for e in 0..experts {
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
            let at = e * stride + p * (data_b + scales_b);
            gpu.copy_h2d(&d, slab_rm.offset(at))?;
            gpu.copy_h2d(&s, slab_rm.offset(at + data_b))?;
            tile_fp4(
                gpu,
                &k,
                slab_rm.offset(at),
                slab_rm.offset(at + data_b),
                slab_l3.offset(at),
                slab_l3.offset(at + data_b),
                nr,
                nc,
                stream,
            )?;
        }
    }

    // Synthetic quantized activations [rows, hidden] + scales.
    let mut x_bf16 = vec![0u16; rows * hidden];
    for v in &mut x_bf16 {
        let f = (((lcg(&mut seed) >> 48) as i32 % 120) as f32 - 60.0) * 0.015;
        *v = f32_to_bf16(f);
    }
    let x_b: Vec<u8> = x_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x_dev = gpu.alloc(x_b.len())?;
    let codes = gpu.alloc(rows * hidden)?;
    let sfa = gpu.alloc(rows * (hidden / 32))?;
    gpu.copy_h2d(&x_b, x_dev)?;
    act_quant_mx(gpu, &k, x_dev, codes, sfa, rows, hidden, stream)?;

    // 2 tiles: expert 1 (0..48), expert 3 (48..96).
    let tiles_h: Vec<u32> = vec![1, 0, 48, 3, 48, 48];
    let tiles_b: Vec<u8> = tiles_h.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tiles_dev = gpu.alloc(tiles_b.len())?;
    gpu.copy_h2d(&tiles_b, tiles_dev)?;
    let wts_h = vec![0.5f32; rows];
    let wts_b: Vec<u8> = wts_h.iter().flat_map(|v| v.to_le_bytes()).collect();
    let wts_dev = gpu.alloc(wts_b.len())?;
    gpu.copy_h2d(&wts_b, wts_dev)?;

    // 1. Test fused gate+up -> act_codes + act_sf
    let act_c_rm = gpu.alloc(rows * inter_part)?;
    let act_s_rm = gpu.alloc(rows * (inter_part / 32))?;
    let act_c_l3 = gpu.alloc(rows * inter_part)?;
    let act_s_l3 = gpu.alloc(rows * (inter_part / 32))?;
    for (kern, blk, shm, slab_p, ac, as_, is_l3) in [
        (mxg_orig, 128u32, 49_664u32, slab_rm, act_c_rm, act_s_rm, false),
        (k.mxg_l3, 256u32, MXG_L3_SHARED, slab_l3, act_c_l3, act_s_l3, true),
    ] {
        let mut l = KernelLaunch::new(gpu, kern)
            .grid([(inter_part / 64) as u32, 2, 1])
            .block([blk, 1, 1])
            .shared_mem(shm)
            .arg_ptr(codes)
            .arg_ptr(sfa)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(slab_p)
            .arg_ptr(tiles_dev)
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
            .arg_ptr(ac)
            .arg_ptr(as_)
            .arg_ptr(wts_dev)
            .arg_f32(10.0)
            .arg_u32(inter_part as u32);
        if is_l3 {
            l = l
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(DevicePtr::NULL)
                .arg_u32(0)
                .arg_u32(0)
                .arg_u32(1)
                .arg_u32(0)
                .arg_u32(data_b as u32);
        }
        l.launch(stream)?;
    }

    // 2. Test w2 -> coalesced BF16 output
    let out_rm = gpu.alloc(rows * hidden * 2)?;
    let out_l3 = gpu.alloc(rows * hidden * 2)?;
    let w2_off = (2 * (data_b + scales_b)) as u32;
    for (kern, blk, shm, slab_p, ac, as_, out_p, is_l3) in [
        (
            mxg_orig, 128u32, 49_664u32, slab_rm, act_c_rm, act_s_rm, out_rm, false,
        ),
        (
            k.mxg_l3,
            256u32,
            MXG_L3_SHARED,
            slab_l3,
            act_c_l3,
            act_s_l3,
            out_l3,
            true,
        ),
    ] {
        let mut l = KernelLaunch::new(gpu, kern)
            .grid([(hidden / 128) as u32, 2, 1])
            .block([blk, 1, 1])
            .shared_mem(shm)
            .arg_ptr(ac)
            .arg_ptr(as_)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(slab_p)
            .arg_ptr(tiles_dev)
            .arg_ptr(out_p)
            .arg_ptr(out_p)
            .arg_u64(stride as u64)
            .arg_u32(w2_off)
            .arg_u32(w2_off)
            .arg_u32(w2_off + data_b as u32)
            .arg_u32(w2_off + data_b as u32)
            .arg_u32(128)
            .arg_u32(64)
            .arg_u32(inter_part as u32)
            .arg_u32(hidden as u32)
            .arg_u32(0)
            .arg_u64(0)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_ptr(DevicePtr::NULL)
            .arg_f32(0.0)
            .arg_u32(hidden as u32);
        if is_l3 {
            l = l
                .arg_ptr(DevicePtr::NULL)
                .arg_ptr(DevicePtr::NULL)
                .arg_u32(0)
                .arg_u32(2)
                .arg_u32(2)
                .arg_u32(0)
                .arg_u32(data_b as u32);
        }
        l.launch(stream)?;
    }
    gpu.synchronize(stream)?;

    let mut c_rm = vec![0u8; rows * inter_part];
    let mut c_l3 = vec![0u8; rows * inter_part];
    let mut s_rm = vec![0u8; rows * (inter_part / 32)];
    let mut s_l3 = vec![0u8; rows * (inter_part / 32)];
    gpu.copy_d2h(act_c_rm, &mut c_rm)?;
    gpu.copy_d2h(act_c_l3, &mut c_l3)?;
    gpu.copy_d2h(act_s_rm, &mut s_rm)?;
    gpu.copy_d2h(act_s_l3, &mut s_l3)?;
    assert_eq!(
        c_rm, c_l3,
        "dsv41_mxg_l3 act_codes must match dsv41_mxg bit-exact!"
    );
    assert_eq!(
        s_rm, s_l3,
        "dsv41_mxg_l3 act_sf must match dsv41_mxg bit-exact!"
    );

    let mut o_rm = vec![0u8; rows * hidden * 2];
    let mut o_l3 = vec![0u8; rows * hidden * 2];
    gpu.copy_d2h(out_rm, &mut o_rm)?;
    gpu.copy_d2h(out_l3, &mut o_l3)?;
    assert_eq!(
        o_rm, o_l3,
        "dsv41_mxg_l3 BF16 w2 output must match dsv41_mxg bit-exact!"
    );
    eprintln!(
        "[L3 dsv41_mxg_l3 prefill] act_codes + act_sf + w2 BF16 BIT-EXACT match vs dsv41_mxg!"
    );
    Ok(())
}
