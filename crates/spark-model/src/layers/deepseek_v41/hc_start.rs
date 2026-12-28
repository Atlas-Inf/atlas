// SPDX-License-Identifier: AGPL-3.0-only

//! Hyper-Connection stream initialization (`dsv41_hc_start`) and split-weight tests.

use anyhow::{Result, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::{KernelLaunch, div_ceil};

use super::{FINISH_THREADS, HcKernels, HcShape, HcSite, IDENTITY_PRE, SiteOut, SublayerParts};

/// Critical-path HC prep (ZERO `hc_fn` reads): optional `expand_parts` +
/// `collapse` + `rms_norm` + fused MXFP8 `(act_q, act_sf)` in one launch.
#[allow(clippy::too_many_arguments)]
pub fn prep_mx(
    gpu: &dyn GpuBackend,
    kernels: &HcKernels,
    shape: &HcShape,
    before: Option<SublayerParts>,
    streams: DevicePtr,
    pre_in: DevicePtr,
    post: DevicePtr,
    comb: DevicePtr,
    norm_weight: DevicePtr,
    out: SiteOut,
    mx_out: Option<(DevicePtr, DevicePtr)>,
    tokens: usize,
    stream: u64,
) -> Result<()> {
    let before = before.unwrap_or(SublayerParts {
        parts: DevicePtr::NULL,
        rows: 0,
    });
    let (act_q, act_sf) = mx_out.unwrap_or((DevicePtr::NULL, DevicePtr::NULL));
    let n8 = shape.hidden / 8;
    let blk = if shape.hidden.is_multiple_of(32) && n8 <= 640 && n8.is_multiple_of(32) {
        n8 as u32
    } else {
        FINISH_THREADS
    };
    KernelLaunch::new(gpu, kernels.prep_mx)
        .grid([tokens as u32, 1, 1])
        .block([blk, 1, 1])
        .arg_ptr(before.parts)
        .arg_ptr(streams)
        .arg_ptr(pre_in)
        .arg_ptr(post)
        .arg_ptr(comb)
        .arg_ptr(norm_weight)
        .arg_ptr(out.collapsed)
        .arg_ptr(out.normed)
        .arg_ptr(out.quantized)
        .arg_ptr(act_q)
        .arg_ptr(act_sf)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .arg_u32(before.rows as u32)
        .arg_f32(shape.norm_eps)
        .launch(stream)
}

/// Single-kernel fused FP32 HC mix + Sinkhorn-20 finish (`1 <= tokens <= 8`):
/// eliminates the 80/step `mix_finish_fast` launch and avoids PDL DRAM contention
/// with `wo_b`/`moe_down`, running cleanly inside the `all_reduce_bf16` window.
#[allow(clippy::too_many_arguments)]
pub fn mix_fused(
    gpu: &dyn GpuBackend,
    kernels: &HcKernels,
    shape: &HcShape,
    weights: &HcSite,
    streams: DevicePtr,
    partials: DevicePtr,
    counter: DevicePtr,
    pre_out: DevicePtr,
    post: DevicePtr,
    comb: DevicePtr,
    tokens: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        shape.hidden.is_multiple_of(128)
            && shape.copies == 4
            && (1..=super::super::l3::L3_WIDE_L1_MAX_M).contains(&tokens),
        "dsv41_hc_mix_fused: hidden={} copies={} tokens={tokens}",
        shape.hidden,
        shape.copies
    );
    KernelLaunch::new(gpu, kernels.mix_fused)
        .grid([(shape.hidden / 128) as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(streams)
        .arg_ptr(weights.fn_)
        .arg_ptr(partials)
        .arg_ptr(counter)
        .arg_ptr(weights.scale)
        .arg_ptr(weights.base)
        .arg_ptr(pre_out)
        .arg_ptr(post)
        .arg_ptr(comb)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .arg_u32(tokens as u32)
        .arg_u32(shape.sinkhorn_iters as u32)
        .arg_f32(shape.norm_eps)
        .arg_f32(shape.hc_eps)
        .launch(stream)
}

/// Off-critical-path single-wave 240 GB/s HC mix (`40` CTAs x `256` threads) +
/// `1`-warp/token Sinkhorn finish, designed to overlap on `sc.beside`.
#[allow(clippy::too_many_arguments)]
pub fn mix_fast(
    gpu: &dyn GpuBackend,
    kernels: &HcKernels,
    shape: &HcShape,
    weights: &HcSite,
    streams: DevicePtr,
    partials: DevicePtr,
    pre_out: DevicePtr,
    post: DevicePtr,
    comb: DevicePtr,
    tokens: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        shape.hidden.is_multiple_of(128)
            && shape.copies == 4
            && tokens <= super::super::l3::L3_WIDE_L1_MAX_M,
        "dsv41_hc_mix_fast: hidden={} copies={} tokens={tokens}",
        shape.hidden,
        shape.copies
    );
    KernelLaunch::new(gpu, kernels.mix_fast)
        .grid([(shape.hidden / 128) as u32, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(streams)
        .arg_ptr(weights.fn_)
        .arg_ptr(partials)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .arg_u32(tokens as u32)
        .launch(stream)?;
    KernelLaunch::new(gpu, kernels.mix_finish_fast)
        .grid([tokens as u32, 1, 1])
        .block([32, 1, 1])
        .arg_ptr(partials)
        .arg_ptr(weights.scale)
        .arg_ptr(weights.base)
        .arg_ptr(pre_out)
        .arg_ptr(post)
        .arg_ptr(comb)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .arg_u32(shape.sinkhorn_iters as u32)
        .arg_f32(shape.norm_eps)
        .arg_f32(shape.hc_eps)
        .launch(stream)
}

/// Where a pass starts for `rows` tokens: every copy of `streams` (`[rows,
/// copies, hidden]` BF16) the token's embedding (`tokens`, `[rows, hidden]`
/// BF16), and `pre` (`[rows, copies]` FP32) [`IDENTITY_PRE`].
#[allow(clippy::too_many_arguments)]
pub fn start(
    gpu: &dyn GpuBackend,
    kernels: &HcKernels,
    shape: &HcShape,
    tokens: DevicePtr,
    streams: DevicePtr,
    pre: DevicePtr,
    rows: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        shape.hidden.is_multiple_of(8) && shape.copies == IDENTITY_PRE.len(),
        "dsv41_hc_start: {} copies of {}",
        shape.copies,
        shape.hidden
    );
    KernelLaunch::new(gpu, kernels.start)
        .grid([div_ceil((rows * shape.hidden / 8) as u32, 256), 1, 1])
        .block([256, 1, 1])
        .arg_ptr(tokens)
        .arg_ptr(streams)
        .arg_ptr(pre)
        .arg_u32(rows as u32)
        .arg_u32(shape.hidden as u32)
        .arg_u32(shape.copies as u32)
        .launch(stream)
}

/// A site's `fn_` (FP32) as three BF16 matrices that sum to it bit-exact.
pub fn split_fn(words: &[f32]) -> Option<Vec<u16>> {
    use atlas_core::numeric::f32_to_bf16;
    let widen = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    let mut out = vec![0u16; 3 * words.len()];
    for (i, &w) in words.iter().enumerate() {
        let mut rest = w;
        let mut sum = 0.0f32;
        for share in 0..3 {
            let bits = f32_to_bf16(rest);
            out[share * words.len() + i] = bits;
            rest -= widen(bits);
            sum += widen(bits);
        }
        if rest != 0.0 || sum != w {
            return None;
        }
    }
    Some(out)
}

/// Repack [`split_fn`] output (`[3, mix_rows, copies, hidden]`) into the
/// XOR-swizzled tensor-core layout `[hidden / 64, copies, 3, mix_rows, 64]`
/// read by `dsv41_hc_site_rows_fused` (`copies == 4`, `mix_rows == 24`,
/// `hidden % 64 == 0`). Same byte size as `shares`.
pub fn pack_split_swz(shares: &[u16], copies: usize, hidden: usize) -> Vec<u16> {
    let mix_rows = (2 + copies) * copies;
    let n_blks = hidden / 64;
    let share_stride = mix_rows * copies * hidden;
    let mut out = vec![0u16; shares.len()];
    for d_blk in 0..n_blks {
        for r in 0..copies {
            for share in 0..3 {
                for nr in 0..mix_rows {
                    for c8 in 0..8 {
                        let swz_c = c8 ^ (nr & 7);
                        let src =
                            share * share_stride + (nr * copies + r) * hidden + d_blk * 64 + c8 * 8;
                        let dst =
                            (((d_blk * copies + r) * 3 + share) * mix_rows + nr) * 64 + swz_c * 8;
                        out[dst..dst + 8].copy_from_slice(&shares[src..src + 8]);
                    }
                }
            }
        }
    }
    out
}

/// Launch single-pass super-fused prefill Hyper-Connections site
/// (`dsv41_hc_site_rows_fused`), replacing `site_rows` + `bf16_gemm_f32out` +
/// `mix_rows` with zero second DRAM sweep of `streams`.
#[allow(clippy::too_many_arguments)]
pub fn site_rows_fused(
    gpu: &dyn GpuBackend,
    kernels: &HcKernels,
    shape: &HcShape,
    weights: &HcSite,
    split_swz: DevicePtr,
    before: Option<SublayerParts>,
    streams: DevicePtr,
    pre_in: DevicePtr,
    pre_out: DevicePtr,
    post: DevicePtr,
    comb: DevicePtr,
    norm_weight: DevicePtr,
    out: SiteOut,
    x_scratch: DevicePtr,
    x_scratch_bytes: usize,
    mx: Option<(DevicePtr, DevicePtr, DevicePtr, usize)>,
    tokens: usize,
    stream: u64,
) -> Result<()> {
    ensure!(
        shape.copies == 4 && shape.hidden.is_multiple_of(64),
        "dsv41_hc_site_rows_fused: copies={} hidden={}",
        shape.copies,
        shape.hidden
    );
    let (parts, part_rows) = match before {
        Some(b) => (b.parts, b.rows),
        None => (DevicePtr::NULL, 0),
    };
    let (gemm_q, gemm_sf, raw_sf, inner_pad) =
        mx.unwrap_or((DevicePtr::NULL, DevicePtr::NULL, DevicePtr::NULL, 0));
    let use_scratch = out.collapsed.is_null();
    static FUSED_NT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let want_nt = *FUSED_NT.get_or_init(|| {
        std::env::var("ATLAS_DSV41_HC_FUSED_NT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| matches!(v, 1 | 2 | 4))
            .unwrap_or(1)
    });
    static FUSED_MAX_CTAS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cta_cap = *FUSED_MAX_CTAS.get_or_init(|| {
        std::env::var("ATLAS_DSV41_HC_FUSED_MAX_CTAS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|v| v.clamp(12, 96))
            .unwrap_or(48)
    });
    const M_TILE: usize = 16;
    let nt = if want_nt == 4
        && tokens >= 16 * M_TILE * 4
        && (!use_scratch || x_scratch_bytes >= 24 * M_TILE * 4 * shape.hidden * 2)
    {
        4
    } else if want_nt >= 2
        && tokens >= 16 * M_TILE * 2
        && (!use_scratch || x_scratch_bytes >= 24 * M_TILE * 2 * shape.hidden * 2)
    {
        2
    } else {
        1
    };
    let m_super = M_TILE * nt;
    let total_tiles = tokens.div_ceil(m_super).max(1);
    let tile_bytes = m_super * shape.hidden * 2;
    // Cap CTAs so `x_scratch` stays inside L2, preventing eviction against
    // streaming `streams`/`x_parts`.
    let max_ctas = if use_scratch {
        (x_scratch_bytes / tile_bytes).clamp(1, cta_cap)
    } else {
        cta_cap
    };
    let grid_x = total_tiles.min(max_ctas) as u32;
    let kern = match nt {
        4 => kernels.site_rows_fused_nt4,
        2 => kernels.site_rows_fused_nt2,
        _ => kernels.site_rows_fused,
    };
    KernelLaunch::new(gpu, kern)
        .grid([grid_x, 1, 1])
        .block([128, 1, 1])
        .arg_ptr(streams)
        .arg_ptr(parts)
        .arg_ptr(split_swz)
        .arg_ptr(weights.scale)
        .arg_ptr(weights.base)
        .arg_ptr(pre_in)
        .arg_ptr(pre_out)
        .arg_ptr(post)
        .arg_ptr(comb)
        .arg_ptr(norm_weight)
        .arg_ptr(out.collapsed)
        .arg_ptr(x_scratch)
        .arg_ptr(out.normed)
        .arg_ptr(out.quantized)
        .arg_ptr(gemm_q)
        .arg_ptr(gemm_sf)
        .arg_ptr(raw_sf)
        .arg_u32(tokens as u32)
        .arg_u32(shape.hidden as u32)
        .arg_u32(part_rows as u32)
        .arg_u32(shape.sinkhorn_iters as u32)
        .arg_f32(shape.norm_eps)
        .arg_f32(shape.hc_eps)
        .arg_u32(inner_pad as u32)
        .arg_u32(u32::from(use_scratch))
        .launch(stream)
}

#[cfg(test)]
mod split_tests {
    use super::split_fn;

    #[test]
    fn an_fp32_weight_is_the_sum_of_its_three_bf16_shares() {
        let widen = |bits: u16| f32::from_bits(u32::from(bits) << 16);
        // Every mantissa, over the exponents a weight has.
        let words: Vec<f32> = (0..4096u32)
            .map(|i| {
                let bits = i.wrapping_mul(0x9e37_79b9);
                f32::from_bits((bits & 0x807f_ffff) | ((100 + i % 30) << 23))
            })
            .chain([0.0, -0.0, 1.0, -1.5, 3.0e-3])
            .collect();
        let shares = split_fn(&words).expect("every value splits");
        for (i, &w) in words.iter().enumerate() {
            let [a, b, c] = [0, 1, 2].map(|s| widen(shares[s * words.len() + i]));
            assert_eq!((a + b) + c, w, "{w:e}");
        }
    }
}
