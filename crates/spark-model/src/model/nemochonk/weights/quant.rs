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
    let inner = k / 16;
    let (packed, sf) = (gpu.alloc(n * k / 2)?, gpu.alloc(2 * n * inner)?);
    let norm_buf = gpu.alloc(8)?;
    gpu.memset_async(norm_buf, 0, 8, gpu.default_stream())?;
    KernelLaunch::new(gpu, gpu.kernel("nano_w4", "nano_quant_nvfp4_mse")?)
        .grid([n as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(old)
        .arg_ptr(packed)
        .arg_ptr(sf)
        .arg_ptr(norm_buf)
        .arg_f32(1. / 256.)
        .arg_u32(n as u32)
        .arg_u32(k as u32)
        .launch(gpu.default_stream())?;
    launch(
        gpu,
        "mxfp8_act_quant",
        "mxfp8_lt_scale_tile",
        [(n * inner).div_ceil(256) as u32, 1, 1],
        256,
        &[sf, sf.offset(n * inner)],
        &[n as u32, inner as u32, inner as u32, inner as u32],
    )?;
    if n.is_multiple_of(16) && k.is_multiple_of(128) {
        let (wt, st) = (gpu.alloc(n * k / 2)?, gpu.alloc(n * inner)?);
        let total = (n / 16) * (k / 128) * 32;
        launch(
            gpu,
            "nano_w4",
            "nano_w4a16_tile16",
            [total.div_ceil(256) as u32, 1, 1],
            256,
            &[packed, sf, wt, st],
            &[n as u32, k as u32],
        )?;
        w.nv4_tiled.insert(key.clone(), (wt, st));
    }
    if (key.ends_with(".shared_experts.w2.weight") || key.ends_with(".ffn.ffn.w2.weight"))
        && std::env::var("NANO_SPARSE_NV4_W2").as_deref() != Ok("0")
        && n.is_multiple_of(128)
        && k.is_multiple_of(64)
        && inner.is_multiple_of(32)
    {
        let (wc, sc) = (gpu.alloc(n * k / 2)?, gpu.alloc(n * inner)?);
        launch(
            gpu,
            "nano",
            "nano_nvfp4_transpose_col",
            [(k / 64) as u32, (n / 128) as u32, 1],
            256,
            &[packed, wc],
            &[n as u32, k as u32],
        )?;
        launch(
            gpu,
            "nano",
            "nano_u8_transpose_col",
            [(inner / 32) as u32, (n / 32) as u32, 1],
            256,
            &[sf, sc],
            &[n as u32, inner as u32],
        )?;
        w.nv4_col.insert(key.clone(), (wc, sc));
    }
    gpu.synchronize(gpu.default_stream())?;
    let mut norm_bytes = [0u8; 8];
    gpu.copy_d2h(norm_buf, &mut norm_bytes)?;
    gpu.free(norm_buf)?;
    let orig_ss = f32::from_le_bytes(norm_bytes[0..4].try_into().unwrap());
    let quant_ss = f32::from_le_bytes(norm_bytes[4..8].try_into().unwrap());
    let norm_pow: f32 = std::env::var("NANO_NV4_NORM_POW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.5);
    let comp = if norm_pow != 0. && orig_ss > 0. && quant_ss > 0. {
        (orig_ss / quant_ss).powf(norm_pow)
    } else {
        1.0
    };
    w.nv4.insert(key.clone(), sf);
    w.nv4_scale.insert(key.clone(), (1. / 256.) * comp);
    w.ptrs.insert(key, packed);
    gpu.free(old)
}

/// Dual-resident MSE-NVFP4 decode (chunk-tiled `nv4_tiled`) + MXFP8 prefill (`fp8`).
/// Gives zero decode bandwidth penalty (pure NVFP4 on decode/verify) while preserving
/// full MXFP8 W8A8 precision on wide prefill and Prompt NLL with less total VRAM than
/// keeping both untiled + tiled MXFP8 copies.
pub(super) fn quantize_nv4_dual_mx(
    gpu: &dyn GpuBackend,
    w: &mut Weights,
    key: String,
    n: usize,
    k: usize,
    qscale: Option<(P, usize)>,
) -> Result<()> {
    let old = w.at(&key);
    let inner = k / 16;
    ensure!(
        n.is_multiple_of(128) && k.is_multiple_of(128),
        "dual-resident shape must be 128-aligned: {key} ({n}x{k})"
    );
    let (packed, sf) = (gpu.alloc(n * k / 2)?, gpu.alloc(n * inner)?);
    let norm_buf = gpu.alloc(8)?;
    gpu.memset_async(norm_buf, 0, 8, gpu.default_stream())?;
    KernelLaunch::new(gpu, gpu.kernel("nano_w4", "nano_quant_nvfp4_mse")?)
        .grid([n as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(old)
        .arg_ptr(packed)
        .arg_ptr(sf)
        .arg_ptr(norm_buf)
        .arg_f32(1. / 256.)
        .arg_u32(n as u32)
        .arg_u32(k as u32)
        .launch(gpu.default_stream())?;
    let (wt, st) = (gpu.alloc(n * k / 2)?, gpu.alloc(n * inner)?);
    let total = (n / 16) * (k / 128) * 32;
    launch(
        gpu,
        "nano_w4",
        "nano_w4a16_tile16",
        [total.div_ceil(256) as u32, 1, 1],
        256,
        &[packed, sf, wt, st],
        &[n as u32, k as u32],
    )?;
    if (key.ends_with(".shared_experts.w2.weight") || key.ends_with(".ffn.ffn.w2.weight"))
        && std::env::var("NANO_SPARSE_NV4_W2").as_deref() != Ok("0")
        && n.is_multiple_of(128)
        && k.is_multiple_of(64)
        && inner.is_multiple_of(32)
    {
        let (wc, sc) = (gpu.alloc(n * k / 2)?, gpu.alloc(n * inner)?);
        launch(
            gpu,
            "nano",
            "nano_nvfp4_transpose_col",
            [(k / 64) as u32, (n / 128) as u32, 1],
            256,
            &[packed, wc],
            &[n as u32, k as u32],
        )?;
        launch(
            gpu,
            "nano",
            "nano_u8_transpose_col",
            [(inner / 32) as u32, (n / 32) as u32, 1],
            256,
            &[sf, sc],
            &[n as u32, inner as u32],
        )?;
        w.nv4_col.insert(key.clone(), (wc, sc));
    }

    let blocks = n * k / 32;
    let (q_mx, e_mx, sf_lt) = (gpu.alloc(n * k)?, gpu.alloc(blocks)?, gpu.alloc(blocks)?);
    if let Some((s_ptr, blocks_cnt)) = qscale {
        ensure!(blocks_cnt == blocks, "qscale size mismatch on {key}");
        launch(
            gpu,
            "nano",
            "nano_pack",
            [blocks.div_ceil(8) as u32, 1, 1],
            256,
            &[old, s_ptr, q_mx, e_mx],
            &[(n * k) as u32],
        )?;
    } else {
        KernelLaunch::new(gpu, gpu.kernel("mxfp8_gemv", "mxfp8_quantize_bf16")?)
            .grid([blocks.div_ceil(256) as u32, 1, 1])
            .block([256, 1, 1])
            .arg_ptr(old)
            .arg_ptr(q_mx)
            .arg_ptr(e_mx)
            .arg_u64(blocks as u64)
            .launch(gpu.default_stream())?;
    }
    let mx_inner = k / 32;
    launch(
        gpu,
        "mxfp8_act_quant",
        "mxfp8_lt_scale_tile",
        [blocks.div_ceil(256) as u32, 1, 1],
        256,
        &[e_mx, sf_lt],
        &[n as u32, mx_inner as u32, mx_inner as u32, mx_inner as u32],
    )?;
    gpu.synchronize(gpu.default_stream())?;

    let mut norm_bytes = [0u8; 8];
    gpu.copy_d2h(norm_buf, &mut norm_bytes)?;
    gpu.free(norm_buf)?;
    gpu.free(packed)?;
    gpu.free(sf)?;
    gpu.free(e_mx)?;
    gpu.free(old)?;

    let orig_ss = f32::from_le_bytes(norm_bytes[0..4].try_into().unwrap());
    let quant_ss = f32::from_le_bytes(norm_bytes[4..8].try_into().unwrap());
    let norm_pow: f32 = std::env::var("NANO_NV4_NORM_POW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.5);
    let comp = if norm_pow != 0. && orig_ss > 0. && quant_ss > 0. {
        (orig_ss / quant_ss).powf(norm_pow)
    } else {
        1.0
    };
    w.nv4_tiled.insert(key.clone(), (wt, st));
    w.nv4_scale.insert(key.clone(), (1. / 256.) * comp);
    w.fp8.insert(key.clone(), (q_mx, sf_lt));
    w.ptrs.insert(key, q_mx);
    Ok(())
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

/// Lossless-shape MXFP8 LM head for the GB10 tiled tensor-core GEMV path.
/// Keeps `NANO_BF16_LM_HEAD=1` as a one-variable BF16 A/B escape hatch.
pub(super) fn quantize_output_lm_head(gpu: &dyn GpuBackend, w: &mut Weights) -> Result<bool> {
    if !gpu.ships_kernel("mxfp8_gemv", "mxfp8_gemv_tc8_tiled")
        || std::env::var("NANO_BF16_LM_HEAD").as_deref() == Ok("1")
    {
        return Ok(false);
    }
    let key = "output.weight".to_string();
    let (n, k) = (VOCAB as usize, 3072usize);
    quantize_mxfp8(gpu, w, key.clone(), n, k)?;
    w.shapes.insert(key.clone(), (n, k));
    finalize_mx(gpu, w, &[(key, n * k)], false, true, false)?;
    Ok(true)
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
            let sparse_ffn = std::env::var("NANO_SPARSE_FFN_W2").as_deref() == Ok("1")
                && (key.ends_with(".shared_experts.w2.weight")
                    || key.ends_with(".ffn.ffn.w2.weight"))
                && n.is_multiple_of(32)
                && k.is_multiple_of(1024);
            if sparse_ffn {
                let (wc, ec) = (gpu.alloc(*count)?, gpu.alloc(count / 32)?);
                launch(
                    gpu,
                    "nano",
                    "nano_u8_transpose_col",
                    [(k / 32) as u32, (n / 32) as u32, 1],
                    256,
                    &[w, wc],
                    &[n as u32, k as u32],
                )?;
                launch(
                    gpu,
                    "nano",
                    "nano_u8_transpose_col",
                    [(k / 1024) as u32, (n / 32) as u32, 1],
                    256,
                    &[e, ec],
                    &[n as u32, (k / 32) as u32],
                )?;
                gpu.synchronize(gpu.default_stream())?;
                weights.mx.remove(key);
                weights.mx_col.insert(key.clone(), ec);
                weights.ptrs.insert(key.clone(), wc);
            } else {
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
            }
            if !need_fp8 {
                gpu.free(w)?;
            }
            gpu.free(e)?;
        }
    }
    gpu.synchronize(gpu.default_stream())
}
