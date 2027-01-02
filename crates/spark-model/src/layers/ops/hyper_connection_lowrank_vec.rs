// SPDX-License-Identifier: AGPL-3.0-only

//! The `ATLAS_QWEN4EXP_HC_FAST` vectorized decode arm of the low-rank mHC
//! collapse (`hc_pre_vec`) plus its >8-token row-grouped wrapper. Split out
//! of `hyper_connection_lowrank_split.rs` for the 500-LoC cap; that file
//! re-exports the public surface.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use super::hyper_connection_lowrank_gemm::{hc_fast, hc_wide};
use super::hyper_connection_lowrank_mma::{hc_mma_down_finish, hc_stage_split};
use super::qwen4exp_decode_fuse::{HcPostFold, hc_post_stage};
use crate::layers::qwen3_attention::HcLowRank;

// Shape of the vectorized kernels; each must match its HC_V_* define in
// kernels/gb10/qwen3.8-flash-next/nvfp4/hyper_connection.cu. T <= 4 runs
// `hc_pre_{down,finish}_vec`, T = 5..HC_V_MAX their `_vec8` twins (the same
// per-output operations; shorter rings for the larger token count).
const HC_V_MAX: u32 = 8;
const HC_V_TWIN_MIN: u32 = 5;
/// Tokens the row-grouped `_vec_rows` twins take in one launch (HC_V_ROWS_MAX).
pub(super) const HC_V_ROWS_MAX: u32 = 32;
const HC_V_DOWN_CPT: u32 = 2; // chains per thread
// The `_fp8` twins load 4 fp8 bytes per lane (uint32, a full 128 B wave
// sector) and run block = 64: rows * 8 threads = 33 CTAs fill all CUs.
const HC_V_DOWN_CPT_FP8: u32 = 4;
const HC_V_DOWN_BLOCK_FP8: u32 = 64;
// `hc_pre_down_vec_wide` (ATLAS_QWEN4EXP_HC_WIDE): its HC_V_WIDE_* defines.
const HC_V_WIDE_G: u32 = 8;
const HC_V_WIDE_DOWN_CPT: u32 = 4;
const HC_V_WIDE_DOWN_UNROLL: u32 = 16;
/// Widths the re-tiled down walk serves: past three 8-token groups, where
/// the `_rows` grid (41 CTAs a group at 150 registers) no longer fits one wave.
const HC_V_WIDE_MIN: u32 = 25;
/// The stage's blocks per token at those widths: 25+ tokens already fill the
/// part, and every block re-reads its token's 40 KB for the RMS.
const HC_V_WIDE_STAGE_SPLIT: u32 = 2;
const HC_V_DOWN_UNROLL: u32 = 32;
const HC_V_FIN_DPT: u32 = 4; // output dims per thread
const HC_V_FIN_UNROLL: u32 = 32;
// Launch geometry: pure scheduling, swept in the bench (2026-10-05, GB10).
const HC_V_DOWN_BLOCK: u32 = 128;
const HC_V_FIN_BLOCK: u32 = 128;
const HC_V_STAGE_SPLIT: u32 = 8;
pub(super) const HC_V_POST_BLOCK: u32 = 64;

/// Whether every pointer the vectorized kernels read with a vector load is
/// 16-byte aligned (device allocations and the arena are; this guards a
/// sub-allocation that is not).
pub(super) fn hc_vec_aligned(ptrs: &[DevicePtr]) -> bool {
    ptrs.iter().all(|p| p.0.is_multiple_of(16))
}

/// `ATLAS_QWEN4EXP_HC_FAST` arm of [`hc_pre_split`]: the same collapse as
/// stage + down + finish, with 16-byte-class vector loads kept in flight by a
/// rolling register ring, the injection rows folded into the down launch and
/// the stage spread over `HC_V_STAGE_SPLIT` blocks per token. Bit-identical
/// by construction (see the kernel note). Returns `false`, having launched
/// nothing, when the shape or the build does not fit, so the caller falls
/// through to the default kernels.
#[allow(clippy::too_many_arguments)]
pub(super) fn hc_pre_vec(
    gpu: &dyn GpuBackend,
    streams: DevicePtr,
    w: &HcLowRank,
    y_out: DevicePtr,
    inj_out: DevicePtr,
    normed: DevicePtr,
    low: DevicePtr,
    num_tokens: u32,
    hidden_size: u32,
    hc_mult: u32,
    norm_eps: f32,
    fold: Option<HcPostFold>,
    stream: u64,
) -> Result<bool> {
    let hc_dim = hc_mult * hidden_size;
    let rank = w.rank as u32;
    let fits = num_tokens <= HC_V_ROWS_MAX
        && (num_tokens <= HC_V_MAX || fold.is_none())
        && hc_mult == 4
        && hidden_size.is_multiple_of(HC_V_FIN_DPT)
        && hc_dim.is_multiple_of(4 * HC_V_STAGE_SPLIT)
        && hc_dim.is_multiple_of(32)
        && (hc_dim / 32).is_multiple_of(HC_V_DOWN_UNROLL)
        && rank.is_multiple_of(HC_V_FIN_UNROLL)
        && hc_vec_aligned(&[
            streams,
            w.norm_w,
            w.down_w,
            w.up_w,
            w.inject_w,
            w.down_fp8_w,
            w.up_fp8_w,
            y_out,
            normed,
            low,
        ]);
    if !fits {
        return Ok(false);
    }
    // Streaming INT8 Q8 VALU hyper-connections (gfx1151 Qwen4-35B-A3B): skips
    // `hc_pre_stage_vec` and `normed` DRAM traffic completely, reads 512 B
    // coalesced nontemporal Q8 tiles, row-invariant across R = 1..32.
    if cfg!(atlas_hip)
        && hidden_size == 2048
        && hc_mult == 4
        && rank == 256
        && !w.down_fp8_w.is_null()
        && !w.up_fp8_w.is_null()
    {
        let k_dots_r4 = crate::layers::try_shipped_kernel(gpu, "hc_q8_decode", "hc_q8_dots_r4");
        let k_dots_r8 = crate::layers::try_shipped_kernel(gpu, "hc_q8_decode", "hc_q8_dots_r8");
        let k_mix_r4 = crate::layers::try_shipped_kernel(gpu, "hc_q8_decode", "hc_q8_mix_r4");
        let k_mix_r8 = crate::layers::try_shipped_kernel(gpu, "hc_q8_decode", "hc_q8_mix_r8");
        if k_dots_r4.0 != 0 && k_dots_r8.0 != 0 && k_mix_r4.0 != 0 && k_mix_r8.0 != 0 {
            if let Some(f) = fold {
                let k_post = gpu.kernel("hyper_connection", "hc_post")?;
                super::hyper_connection_lowrank::hc_post_lowrank(
                    gpu,
                    k_post,
                    f.block_out,
                    streams,
                    f.inj,
                    streams,
                    num_tokens,
                    hidden_size,
                    hc_mult,
                    stream,
                )?;
            }
            let with_inj = !inj_out.is_null();
            let m_rows: u32 = if with_inj { 260 } else { 256 };
            let m_tiles: u32 = m_rows.div_ceil(16);
            let mut r0: u32 = 0;
            while r0 < num_tokens {
                let chunk = (num_tokens - r0).min(8);
                let (k_dots, k_mix) = if chunk <= 4 {
                    (k_dots_r4, k_mix_r4)
                } else {
                    (k_dots_r8, k_mix_r8)
                };
                let h_off = streams.offset(r0 as usize * hc_dim as usize * 4);
                let y_off = y_out.offset(r0 as usize * hidden_size as usize * 2);
                let inj_off = if with_inj {
                    inj_out.offset(r0 as usize * hc_mult as usize * 4)
                } else {
                    DevicePtr::NULL
                };
                KernelLaunch::new(gpu, k_dots)
                    .grid([m_tiles, 16, 1])
                    .block([128, 1, 1])
                    .arg_ptr(w.down_fp8_w)
                    .arg_ptr(w.down_fp8_scale)
                    .arg_u32(m_rows)
                    .arg_ptr(h_off)
                    .arg_ptr(normed)
                    .arg_i32(chunk as i32)
                    .launch(stream)?;
                KernelLaunch::new(gpu, k_mix)
                    .grid([128, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(w.up_fp8_w)
                    .arg_ptr(w.up_fp8_scale)
                    .arg_ptr(w.norm_w)
                    .arg_ptr(normed)
                    .arg_ptr(h_off)
                    .arg_ptr(y_off)
                    .arg_ptr(inj_off)
                    .arg_f32(norm_eps)
                    .arg_i32(chunk as i32)
                    .launch(stream)?;
                r0 += chunk;
            }
            return Ok(true);
        }
    }
    // Streaming lossless BF16 hyper-connections (gfx1151 Qwen4-35B-A3B): the
    // checkpoint BF16 weights are read directly with nontemporal vector loads;
    // there is no packing or extra weight copy. Like the Q8 arm this skips the
    // stage kernel and the normed DRAM pass while preserving row-invariant FP32
    // accumulation for serial decode versus verify.
    if cfg!(atlas_hip)
        && hidden_size == 2048
        && hc_mult == 4
        && rank == 256
        && w.down_fp8_w.is_null()
    {
        let k_dots_r4 = crate::layers::try_shipped_kernel(gpu, "hc_bf16_decode", "hc_bf16_dots_r4");
        let k_dots_r8 = crate::layers::try_shipped_kernel(gpu, "hc_bf16_decode", "hc_bf16_dots_r8");
        let k_mix_r4 = crate::layers::try_shipped_kernel(gpu, "hc_bf16_decode", "hc_bf16_mix_r4");
        let k_mix_r8 = crate::layers::try_shipped_kernel(gpu, "hc_bf16_decode", "hc_bf16_mix_r8");
        if k_dots_r4.0 != 0 && k_dots_r8.0 != 0 && k_mix_r4.0 != 0 && k_mix_r8.0 != 0 {
            if let Some(f) = fold {
                let k_post = gpu.kernel("hyper_connection", "hc_post")?;
                super::hyper_connection_lowrank::hc_post_lowrank(
                    gpu,
                    k_post,
                    f.block_out,
                    streams,
                    f.inj,
                    streams,
                    num_tokens,
                    hidden_size,
                    hc_mult,
                    stream,
                )?;
            }
            let with_inj = !inj_out.is_null();
            let m_rows: u32 = if with_inj { 260 } else { 256 };
            let m_tiles: u32 = m_rows.div_ceil(16);
            let mut r0: u32 = 0;
            while r0 < num_tokens {
                let chunk = (num_tokens - r0).min(8);
                let (k_dots, k_mix) = if chunk <= 4 {
                    (k_dots_r4, k_mix_r4)
                } else {
                    (k_dots_r8, k_mix_r8)
                };
                let h_off = streams.offset(r0 as usize * hc_dim as usize * 4);
                let y_off = y_out.offset(r0 as usize * hidden_size as usize * 2);
                let inj_off = if with_inj {
                    inj_out.offset(r0 as usize * hc_mult as usize * 4)
                } else {
                    DevicePtr::NULL
                };
                KernelLaunch::new(gpu, k_dots)
                    .grid([m_tiles, 16, 1])
                    .block([128, 1, 1])
                    .arg_ptr(w.down_w)
                    .arg_ptr(w.inject_w)
                    .arg_ptr(w.norm_w)
                    .arg_u32(m_rows)
                    .arg_ptr(h_off)
                    .arg_ptr(normed)
                    .arg_i32(chunk as i32)
                    .launch(stream)?;
                let mix_grid = if chunk <= 4 { 32 } else { 64 };
                KernelLaunch::new(gpu, k_mix)
                    .grid([mix_grid, 1, 1])
                    .block([256, 1, 1])
                    .arg_ptr(w.up_w)
                    .arg_ptr(w.norm_w)
                    .arg_ptr(normed)
                    .arg_ptr(h_off)
                    .arg_ptr(y_off)
                    .arg_ptr(inj_off)
                    .arg_f32(norm_eps)
                    .arg_i32(chunk as i32)
                    .launch(stream)?;
                r0 += chunk;
            }
            return Ok(true);
        }
    }
    // Past HC_V_MAX tokens (the exact batching lane's wide steps): groups of
    // HC_V_MAX tokens on blockIdx.y of one launch, each the `_vec8` body.
    let groups = num_tokens.div_ceil(HC_V_MAX);
    let wide = num_tokens >= HC_V_WIDE_MIN
        && hc_wide()
        && (hc_dim / 32).is_multiple_of(HC_V_WIDE_DOWN_UNROLL)
        && crate::layers::try_kernel(gpu, "hyper_connection", "hc_pre_down_vec_wide").0 != 0;
    // ATLAS_QWEN4EXP_FP8_MHC: the strix-hip `_fp8` twins carry down/up as
    // per-row FP8 E4M3. They only exist in the T <= 4 / T = 5..8 arms
    // (single-launch shapes), and only where BOTH fp8 weights were built —
    // the gate keeps the lookup out of the boot audit otherwise.
    let fp8 = cfg!(atlas_hip) && !w.down_fp8_w.is_null() && !w.up_fp8_w.is_null();
    let k_down_fp8 =
        crate::layers::try_kernel_gated(fp8, gpu, "hyper_connection", "hc_pre_down_vec_fp8");
    let k_down_fp8_8 =
        crate::layers::try_kernel_gated(fp8, gpu, "hyper_connection", "hc_pre_down_vec8_fp8");
    let k_fin_fp8 =
        crate::layers::try_kernel_gated(fp8, gpu, "hyper_connection", "hc_pre_finish_vec_fp8");
    let k_fin_fp8_8 =
        crate::layers::try_kernel_gated(fp8, gpu, "hyper_connection", "hc_pre_finish_vec8_fp8");
    // (bf16 kernel name, fp8 down handle, fp8 finish handle, fp8 arm?)
    let (down, fin, k_down_f, k_fin_f, fp8_arm) = match (groups > 1, num_tokens >= HC_V_TWIN_MIN) {
        (true, _) if wide => (
            "hc_pre_down_vec_wide",
            "hc_pre_finish_vec_rows",
            KernelHandle(0),
            KernelHandle(0),
            false,
        ),
        (true, _) => (
            "hc_pre_down_vec_rows",
            "hc_pre_finish_vec_rows",
            KernelHandle(0),
            KernelHandle(0),
            false,
        ),
        (false, true) => {
            let fp8_arm = k_down_fp8_8.0 != 0 && k_fin_fp8_8.0 != 0;
            (
                "hc_pre_down_vec8",
                "hc_pre_finish_vec8",
                k_down_fp8_8,
                k_fin_fp8_8,
                fp8_arm,
            )
        }
        (false, false) => {
            let fp8_arm = k_down_fp8.0 != 0 && k_fin_fp8.0 != 0;
            (
                "hc_pre_down_vec",
                "hc_pre_finish_vec",
                k_down_fp8,
                k_fin_fp8,
                fp8_arm,
            )
        }
    };
    let k_stage = crate::layers::try_kernel(gpu, "hyper_connection", "hc_pre_stage_vec");
    let (k_down, k_fin) = if fp8_arm {
        (k_down_f, k_fin_f)
    } else {
        (
            crate::layers::try_kernel(gpu, "hyper_connection", down),
            crate::layers::try_kernel(gpu, "hyper_connection", fin),
        )
    };
    if k_stage.0 == 0 || k_down.0 == 0 || k_fin.0 == 0 {
        return Ok(false);
    }

    // The stage kernel's RMS is `hc_pre_stage`'s 1024-thread reduction; it is
    // only bit-identical at that width.
    if let Some(fold) = fold {
        hc_post_stage(
            gpu,
            fold,
            streams,
            w.norm_w,
            normed,
            num_tokens,
            hidden_size,
            hc_mult,
            norm_eps,
            stream,
        )?;
    } else {
        let fixed = if wide {
            HC_V_WIDE_STAGE_SPLIT
        } else {
            HC_V_STAGE_SPLIT
        };
        let split = hc_stage_split(gpu, num_tokens, HC_V_STAGE_SPLIT, fixed);
        KernelLaunch::new(gpu, k_stage)
            .grid([num_tokens, split, 1])
            .block([1024, 1, 1])
            .arg_ptr(streams)
            .arg_ptr(w.norm_w)
            .arg_ptr(normed)
            .arg_u32(hidden_size)
            .arg_u32(hc_mult)
            .arg_f32(norm_eps)
            .launch(stream)?;
    }

    // ATLAS_QWEN4EXP_HC_MMA: down + finish on tensor cores (contract (b)).
    let mma = [normed, low, y_out, inj_out];
    if hc_mma_down_finish(gpu, w, mma, [num_tokens, hidden_size, hc_mult], stream)? {
        return Ok(true);
    }
    // `inj_out` NULL is the model-level head: no injection rows.
    let rows = rank + if inj_out.is_null() { 0 } else { hc_mult };
    let (cpt, down_groups, down_block) = if wide {
        (
            HC_V_WIDE_DOWN_CPT,
            num_tokens.div_ceil(HC_V_WIDE_G),
            HC_V_DOWN_BLOCK,
        )
    } else if fp8_arm {
        (HC_V_DOWN_CPT_FP8, groups, HC_V_DOWN_BLOCK_FP8)
    } else {
        (HC_V_DOWN_CPT, groups, HC_V_DOWN_BLOCK)
    };
    let down_threads = rows * (32 / cpt);
    let down_launch = KernelLaunch::new(gpu, k_down)
        .grid([down_threads.div_ceil(down_block), down_groups, 1])
        .block([down_block, 1, 1])
        .arg_ptr(normed);
    let down_launch = if fp8_arm {
        down_launch.arg_ptr(w.down_fp8_w).arg_ptr(w.down_fp8_scale)
    } else {
        down_launch.arg_ptr(w.down_w)
    };
    down_launch
        .arg_ptr(if inj_out.is_null() {
            DevicePtr::NULL
        } else {
            w.inject_w
        })
        .arg_ptr(low)
        .arg_ptr(inj_out)
        .arg_u32(hidden_size)
        .arg_u32(hc_mult)
        .arg_u32(rank)
        .arg_u32(num_tokens)
        .launch(stream)?;

    let fin_threads = hc_dim / HC_V_FIN_DPT;
    let fin_launch = KernelLaunch::new(gpu, k_fin)
        .grid([fin_threads.div_ceil(HC_V_FIN_BLOCK), groups, 1])
        .block([HC_V_FIN_BLOCK, 1, 1])
        .shared_mem(num_tokens.min(HC_V_MAX) * rank * 4)
        .arg_ptr(normed)
        .arg_ptr(low);
    let fin_launch = if fp8_arm {
        fin_launch.arg_ptr(w.up_fp8_w).arg_ptr(w.up_fp8_scale)
    } else {
        fin_launch.arg_ptr(w.up_w)
    };
    fin_launch
        .arg_ptr(y_out)
        .arg_u32(hidden_size)
        .arg_u32(rank)
        .arg_u32(num_tokens)
        .launch(stream)?;
    Ok(true)
}

/// `ATLAS_QWEN4EXP_BATCH_FAST` with `ATLAS_QWEN4EXP_HC_FAST`: a low-rank
/// `hc_pre` (`inject`) or head collapse of HC_V_MAX < `num_tokens` <=
/// [`HC_V_ROWS_MAX`] decode rows as ONE row-grouped vectorized collapse, each
/// row the single-row decode collapse's bytes. `Ok(false)`, nothing
/// launched, where it does not apply; the caller then chunks by HC_V_MAX.
#[allow(clippy::too_many_arguments)]
pub(super) fn hc_pre_rows_wide(
    gpu: &dyn GpuBackend,
    streams: DevicePtr,
    w: &HcLowRank,
    y_out: DevicePtr,
    inj_out: DevicePtr,
    scratch: DevicePtr,
    num_tokens: u32,
    hidden_size: u32,
    hc_mult: u32,
    norm_eps: f32,
    stream: u64,
) -> Result<bool> {
    if !hc_fast() || !(HC_V_MAX + 1..=HC_V_ROWS_MAX).contains(&num_tokens) || scratch.is_null() {
        return Ok(false);
    }
    // `hc_pre_split`'s scratch layout.
    let hc_dim = (hc_mult * hidden_size) as usize;
    let low = scratch.offset(64 * hc_dim * 4);
    hc_pre_vec(
        gpu,
        streams,
        w,
        y_out,
        inj_out,
        scratch,
        low,
        num_tokens,
        hidden_size,
        hc_mult,
        norm_eps,
        None,
        stream,
    )
}
