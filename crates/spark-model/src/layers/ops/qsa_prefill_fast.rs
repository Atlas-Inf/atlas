// SPDX-License-Identifier: AGPL-3.0-only

//! `ATLAS_QSA_PREFILL_FAST=1` launchers: the exact FP32 fast QSA scorer
//! (`qsa_score_rows_tc_fast`, `qsa_prefill_fast.cu`) and its 2-pass 11-bit
//! MSB histogram radix top-k (`qsa_topk_rows_radix`). Split out of
//! `ops/qsa_prefill_attn.rs` for the 500-LoC cap.

use super::qsa_prefill_attn::{QSC_BM, qsa_score_rows_tc_smem};
use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

/// K-blocks per CTA in `qsa_score_rows_tc_fast` (`QSF_B_CHUNK = 256`).
pub const QSF_B_CHUNK: u32 = 256;

/// Whether the exact fast QSA path is enabled. On strix-hip the radix top-k
/// is the default exact implementation (the CUDA/PTX scorer is not part of
/// that target); elsewhere it remains the explicit `ATLAS_QSA_PREFILL_FAST=1`
/// opt-in. An explicit `0`/`false` disables both.
pub fn qsa_prefill_fast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(
        || match std::env::var("ATLAS_QSA_PREFILL_FAST").as_deref() {
            Ok("0") | Ok("false") => false,
            Ok("1") | Ok("true") => true,
            _ => cfg!(atlas_hip),
        },
    )
}

/// Fast long-context QSA TC scorer (`qsa_prefill_fast::qsa_score_rows_tc_fast`):
/// 256 K-blocks per CTA (8x fewer Q reloads), vectorized loads, causal skip.
#[allow(clippy::too_many_arguments)]
pub fn qsa_score_rows_tc_fast(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    q: DevicePtr,
    block_keys: DevicePtr,
    scores: DevicePtr,
    rows: u32,
    n_blocks_max: u32,
    first_pos: u32,
    score_stride: u32,
    ratio: u32,
    n_heads: u32,
    hd: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([rows.div_ceil(QSC_BM), n_blocks_max.div_ceil(QSF_B_CHUNK), 1])
        .block([128, 1, 1])
        .shared_mem(qsa_score_rows_tc_smem(n_heads, hd))
        .arg_ptr(q)
        .arg_ptr(block_keys)
        .arg_ptr(scores)
        .arg_u32(first_pos)
        .arg_u32(score_stride)
        .arg_u32(ratio)
        .arg_u32(n_heads)
        .arg_u32(hd)
        .arg_u32(rows)
        .arg_u32(n_blocks_max)
        .launch(stream)
}

/// 2-pass 11-bit MSB histogram top-k (`qsa_prefill_fast::qsa_topk_rows_radix`),
/// bit-identical to `qsa_topk_rows`.
#[allow(clippy::too_many_arguments)]
pub fn qsa_topk_rows_radix(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    scores: DevicePtr,
    lists: DevicePtr,
    rows: u32,
    first_pos: u32,
    score_stride: u32,
    ratio: u32,
    topk: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([rows, 1, 1])
        .block([512, 1, 1])
        .arg_ptr(scores)
        .arg_ptr(lists)
        .arg_u32(first_pos)
        .arg_u32(score_stride)
        .arg_u32(ratio)
        .arg_u32(topk)
        .launch(stream)
}
