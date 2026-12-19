// SPDX-License-Identifier: AGPL-3.0-only
//! GPU-side weight packing, MSE NVFP4/MXFP8 quantization, and Lt scale tiling.
use super::*;

pub(super) fn pack_mx(
    gpu: &dyn GpuBackend,
    w: &mut Weights,
    key: String,
    s: P,
    blocks_cnt: usize,
) -> Result<usize> {
    let old = w.at(&key);
    let (q, e) = (gpu.alloc(blocks_cnt * 32)?, gpu.alloc(blocks_cnt)?);
    launch(
        gpu,
        "nano",
        "nano_pack",
        [blocks_cnt.div_ceil(8) as u32, 1, 1],
        256,
        &[old, s, q, e],
        &[(blocks_cnt * 32) as u32],
    )?;
    gpu.synchronize(gpu.default_stream())?;
    w.mx.insert(key.clone(), e);
    w.ptrs.insert(key, q);
    gpu.free(old)?;
    Ok(blocks_cnt * 32)
}

pub(super) fn quantize_nv4_mse(
    gpu: &dyn GpuBackend,
    w: &mut Weights,
    key: String,
    n: usize,
    k: usize,
) -> Result<()> {
    let old = w.at(&key);
    let (packed, sf) = (gpu.alloc(n * k / 2)?, gpu.alloc(n * k / 16)?);
    KernelLaunch::new(gpu, gpu.kernel("nano_w4", "nano_quant_nvfp4_mse")?)
        .grid([n as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(old)
        .arg_ptr(packed)
        .arg_ptr(sf)
        .arg_f32(1. / 256.)
        .arg_u32(n as u32)
        .arg_u32(k as u32)
        .launch(gpu.default_stream())?;
    gpu.synchronize(gpu.default_stream())?;
    w.nv4.insert(key.clone(), sf);
    w.ptrs.insert(key, packed);
    gpu.free(old)
}

pub(super) fn quantize_mxfp8(
    gpu: &dyn GpuBackend,
    w: &mut Weights,
    key: String,
    n: usize,
    k: usize,
) -> Result<()> {
    let old = w.at(&key);
    let blocks = n * k / 32;
    let (q, e) = (gpu.alloc(n * k)?, gpu.alloc(blocks)?);
    KernelLaunch::new(gpu, gpu.kernel("mxfp8_gemv", "mxfp8_quantize_bf16")?)
        .grid([blocks.div_ceil(256) as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(old)
        .arg_ptr(q)
        .arg_ptr(e)
        .arg_u64(blocks as u64)
        .launch(gpu.default_stream())?;
    gpu.synchronize(gpu.default_stream())?;
    w.mx.insert(key.clone(), e);
    w.ptrs.insert(key, q);
    gpu.free(old)
}

pub(super) fn finalize_mx(
    gpu: &dyn GpuBackend,
    weights: &mut Weights,
    shapes: &[(String, usize)],
    need_fp8: bool,
    need_tiled: bool,
    expand_dense: bool,
) -> Result<()> {
    for (key, count) in shapes {
        let (w, e) = (weights.at(key), weights.mx[key]);
        let (n, k) = weights.shapes[key];
        if need_fp8 {
            let inner = k / 32;
            ensure!(n % 128 == 0 && k % 128 == 0, "unpadded MX shape");
            let sf = gpu.alloc(n * inner)?;
            launch(
                gpu,
                "mxfp8_act_quant",
                "mxfp8_lt_scale_tile",
                [(n * inner).div_ceil(256) as u32, 1, 1],
                256,
                &[e, sf],
                &[n as u32, inner as u32, inner as u32, inner as u32],
            )?;
            weights.fp8.insert(key.clone(), (w, sf));
        } else if expand_dense {
            let twin = gpu.alloc(2 * count)?;
            launch(
                gpu,
                "nano",
                "nano_expand",
                [count.div_ceil(256) as u32, 1, 1],
                256,
                &[w, e, twin],
                &[*count as u32],
            )?;
            weights.dense.insert(key.clone(), twin);
        }
        if need_tiled {
            ensure!(n % 16 == 0 && k % 64 == 0, "unsupported MX tile");
            let (wt, et) = (gpu.alloc(*count)?, gpu.alloc(count / 32)?);
            launch(
                gpu,
                "mxfp8_gemv",
                "mxfp8_tile16",
                [(count / 32).div_ceil(256) as u32, 1, 1],
                256,
                &[w, e, wt, et],
                &[n as u32, k as u32],
            )?;
            gpu.synchronize(gpu.default_stream())?;
            weights.mx.insert(key.clone(), et);
            weights.ptrs.insert(key.clone(), wt);
            if !need_fp8 {
                gpu.free(w)?;
            }
            gpu.free(e)?;
        }
    }
    gpu.synchronize(gpu.default_stream())
}
