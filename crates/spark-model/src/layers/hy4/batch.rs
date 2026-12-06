// SPDX-License-Identifier: AGPL-3.0-only

use anyhow::Result;
use spark_runtime::{
    gpu::{DevicePtr, GpuBackend},
    kernel_args::KernelLaunch,
};

pub const MAX_ROWS: usize = 256;
pub const SWA_TILE_ROWS: usize = 256;
pub const DSA_TILE_ROWS: usize = 64;
pub const VERIFY_TILE_ROWS: usize = 8;

/// Prefill chunk width: the wide workspace and the expert-FFN/attention/Engram
/// batch gate. Weights and collectives run once per chunk instead of per
/// MAX_ROWS slice, while VERIFY keeps using the MAX_ROWS-wide workspace.
/// ATLAS_HY4_PREFILL_ROWS overrides the width at startup (default 4096,
/// matching Ling #147) so chunk-width sweeps do not need a rebuild per width.
pub fn prefill_rows() -> usize {
    static WIDTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *WIDTH.get_or_init(|| {
        let rows = match std::env::var("ATLAS_HY4_PREFILL_ROWS") {
            Ok(v) => v
                .parse::<usize>()
                .expect("ATLAS_HY4_PREFILL_ROWS must be an integer"),
            Err(_) => 4096,
        };
        // The expert batching tiles in 64-row blocks and the workspace must
        // hold at least one MAX_ROWS slice; 8192 matches the ling driver cap.
        assert!(
            rows >= MAX_ROWS && rows.is_multiple_of(64) && rows <= 8192,
            "ATLAS_HY4_PREFILL_ROWS must be a multiple of 64 in [256, 8192], got {rows}"
        );
        rows
    })
}

pub(crate) fn linear_mma_from_env(v: Option<&str>) -> bool {
    v != Some("0")
}

/// `ATLAS_HY4_LINEAR_MMA`: tensor-core BF16/FP8 batch linear projections
/// (`hy4_batch_linear_mma` / `hy4_batch_linear_bf16_mma[_bias]`). Graduated
/// default ON (2026-11-29 GB10 TP2=2 audit); `ATLAS_HY4_LINEAR_MMA=0`
/// restores the scalar `hy4_batch_linear` fallback for off-tests. Read once.
pub(crate) fn linear_mma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| linear_mma_from_env(std::env::var("ATLAS_HY4_LINEAR_MMA").ok().as_deref()))
}

pub(crate) fn expert_mma_from_env(v: Option<&str>) -> bool {
    v != Some("0")
}

/// `ATLAS_HY4_EXPERT_MMA`: native-FP4 (`mxf4nvf4`) tensor-core expert FFN
/// (`hy4_expert_quantize` + `hy4_batch_expert_mma`) for `rows >= 32`.
/// Graduated default ON (2026-11-29 GB10 TP2=2 audit);
/// `ATLAS_HY4_EXPERT_MMA=0` restores `hy4_batch_expert`. Read once.
pub(crate) fn expert_mma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| expert_mma_from_env(std::env::var("ATLAS_HY4_EXPERT_MMA").ok().as_deref()))
}

pub(crate) fn mla_mma_from_env(v: Option<&str>) -> bool {
    v != Some("0")
}

/// `ATLAS_HY4_MLA_MMA`: tensor-core absorbed-MLA batch attention
/// (`hy4_mla_batch_partial_mma`, heads <= 32, ~99 KiB dynamic smem).
/// Graduated default ON (2026-11-29 GB10 TP2=2 audit);
/// `ATLAS_HY4_MLA_MMA=0` restores scalar `hy4_mla_batch_partial`. Read once.
pub(crate) fn mla_mma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| mla_mma_from_env(std::env::var("ATLAS_HY4_MLA_MMA").ok().as_deref()))
}

/// `ATLAS_HY4_MLA_SWA_MULTIROW`: fused 2-query-row SWA tensor-core MLA
/// (`hy4_mla_swa_r2_smem_mma`, 82.3 KiB dynamic smem), halving global K reads
/// across adjacent query rows and fusing `hy4_mla_batch_merge` on all 30 SWA
/// layers. Default ON (`!= "0"`).
pub(crate) fn mla_swa_multirow() -> bool {
    std::env::var("ATLAS_HY4_MLA_SWA_MULTIROW").ok().as_deref() != Some("0")
}

/// `ATLAS_HY4_MLA_DSA_FUSED`: opt-in fused single-launch DSA tensor-core MLA
/// (`hy4_mla_dsa_fused_mma`, 100.3 KiB dynamic smem) when `count <= 512` and
/// `heads >= 16`. Default OFF (`== "1"`): changing DSA online-softmax chunks
/// from 128 to 64 keys on early prefill rows alters greedy decode acceptance
/// on `edit-sql`/`code-limiter` without improving 4K/16K cold prefill.
pub(crate) fn mla_dsa_fused() -> bool {
    std::env::var("ATLAS_HY4_MLA_DSA_FUSED").ok().as_deref() == Some("1")
}

/// `ATLAS_HY4_MLA_DECODE_MMA`: routes single-row decode (`forward_one`) through
/// tensor-core MLA (`hy4_mla_swa_r2_smem_mma` / `hy4_mla_batch_partial_mma`)
/// when `heads >= 16`, reading KV once per split instead of 16x across heads.
/// Default ON (`!= "0"`).
pub(crate) fn mla_decode_mma() -> bool {
    std::env::var("ATLAS_HY4_MLA_DECODE_MMA").ok().as_deref() != Some("0")
}

/// `ATLAS_HY4_MLA_VERIFY_MMA`: opt-in tensor-core MLA on sub-32-row `VERIFY`
/// batches when `heads >= 16`. Default OFF (`== "1"`) pending A/B verification.
pub(crate) fn mla_verify_mma() -> bool {
    std::env::var("ATLAS_HY4_MLA_VERIFY_MMA").ok().as_deref() == Some("1")
}

/// `ATLAS_HY4_INDEX_SCORE_MMA`: tensor-core FP8 (`m16n8k32.e4m3`) batched DSA
/// index scoring (`hy4_index_scores_batch_mma`, 64 groups/page × 8 query rows
/// per CTA). Default ON (`!= "0"`); setting `=0` falls back to scalar
/// `hy4_index_scores_batch`.
pub(crate) fn index_score_mma() -> bool {
    std::env::var("ATLAS_HY4_INDEX_SCORE_MMA").ok().as_deref() != Some("0")
}

pub(crate) fn router_mma_from_env(v: Option<&str>) -> bool {
    v == Some("1")
}

/// `ATLAS_HY4_ROUTER_MMA`: opt-in tensor-core router GEMM (`float_out == 1`).
/// Kept default OFF (`== "1"` only): FP32 accumulation order in the BF16 MMA
/// kernel can flip top-k expert ties on near-equal router logits (Report P1 #5).
/// Read once.
pub(crate) fn router_mma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| router_mma_from_env(std::env::var("ATLAS_HY4_ROUTER_MMA").ok().as_deref()))
}

/// Packed-context prefill gate (`ATLAS_HY4_PACKED_PREFILL`, default enabled).
/// Setting `ATLAS_HY4_PACKED_PREFILL=0` restores legacy 256-row attention
/// sub-chunking and 8-row SWA causal tiles for A/B comparisons.
pub fn packed_prefill() -> bool {
    std::env::var("ATLAS_HY4_PACKED_PREFILL").ok().as_deref() != Some("0")
}

/// Maximum rows processed in a single `AttentionCache::forward_batch` call.
pub fn attn_batch_rows() -> usize {
    if packed_prefill() {
        prefill_rows().max(MAX_ROWS)
    } else {
        MAX_ROWS
    }
}

/// Attention chunk width for `AttentionCache::forward`: full `prefill_rows()`
/// during prefill, or `MAX_ROWS` while speculative prefix capture is active.
pub fn attn_chunk_rows(prefix_capturing: bool) -> usize {
    if prefix_capturing {
        MAX_ROWS
    } else {
        attn_batch_rows()
    }
}

/// SWA causal tile width (`ATLAS_HY4_SWA_TILE_ROWS`, default 64).
pub fn swa_tile_rows() -> usize {
    if !packed_prefill() {
        return VERIFY_TILE_ROWS;
    }
    match std::env::var("ATLAS_HY4_SWA_TILE_ROWS") {
        Ok(v) => v
            .parse::<usize>()
            .ok()
            .filter(|&r| r > 0 && r <= prefill_rows().max(MAX_ROWS))
            .unwrap_or(SWA_TILE_ROWS),
        Err(_) => SWA_TILE_ROWS,
    }
}

/// DSA indexed causal tile width (`ATLAS_HY4_DSA_TILE_ROWS`, default 64, up to `MAX_ROWS = 256`).
pub fn dsa_tile_rows() -> usize {
    if !packed_prefill() {
        return DSA_TILE_ROWS;
    }
    match std::env::var("ATLAS_HY4_DSA_TILE_ROWS") {
        Ok(v) => v
            .parse::<usize>()
            .ok()
            .filter(|&r| r > 0 && r <= MAX_ROWS)
            .unwrap_or(DSA_TILE_ROWS),
        Err(_) => DSA_TILE_ROWS,
    }
}

pub(crate) fn cublaslt_enabled_from(v: Option<&str>) -> bool {
    !matches!(v, Some("0") | Some("false"))
}

fn cublaslt_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cublaslt_enabled_from(std::env::var("ATLAS_HY4_CUBLASLT").ok().as_deref()))
}

/// `ATLAS_HY4_PROJ_GEMM_MIN_ROWS`: the smallest batch the Hy4 BF16 projections
/// take the split-K-free workspace-free cuBLASLt tensor-core lane for.
/// Default 16; `0` restores the kernel-only floor (`u32::MAX`). Read once.
pub(crate) fn proj_gemm_min_rows_from(v: Option<&str>) -> u32 {
    match v {
        None => 16,
        Some("0") => u32::MAX,
        Some(s) => s.parse::<u32>().ok().unwrap_or(16).max(1),
    }
}

fn proj_gemm_min_rows() -> u32 {
    static MIN: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        proj_gemm_min_rows_from(
            std::env::var("ATLAS_HY4_PROJ_GEMM_MIN_ROWS")
                .ok()
                .as_deref(),
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CublasLtPlan {
    /// Contiguous 1-head BF16 projection (`heads == 1`, `xr == k`, `yr == n`, `wr == k`).
    Packed { m: u32, n: u32, k: u32 },
    /// Multi-head or row-strided BF16 projection (`wr == k`, non-overlapping row/head strides).
    Strided {
        m: u32,
        g: u32,
        n: u32,
        k: u32,
        a_stride: u32,
        c_stride: u32,
        a_batch_stride: u32,
        c_batch_stride: u32,
    },
}

/// Evaluates whether a `batch::gemm` call is eligible for the split-K-free,
/// workspace-free cuBLASLt BF16 fast path.
///
/// Guards:
/// - `cublaslt_on`: `ATLAS_HY4_CUBLASLT` enabled
/// - `kind == 0` (BF16 weights) and `float_out == 0` (BF16 output; keeps
///   `float_out == 1` router GEMMs off cuBLASLt so `ATLAS_HY4_ROUTER_MMA`
///   stays opt-in)
/// - `!has_bias_or_scale`: `buffers[2]` is null
/// - `rows >= min_rows` (`ATLAS_HY4_PROJ_GEMM_MIN_ROWS`, default 16)
/// - `wr == k` (contiguous `[n, k]` weight rows per head)
pub(crate) fn cublaslt_plan(
    dimensions: [usize; 9],
    flags: [u32; 2],
    has_bias_or_scale: bool,
    cublaslt_on: bool,
    min_rows: u32,
) -> Option<CublasLtPlan> {
    let [n, k, rows, heads, xh, yh, xr, yr, wr] = dimensions;
    let [kind, float_out] = flags;
    if !cublaslt_on || kind != 0 || float_out != 0 || has_bias_or_scale {
        return None;
    }
    let m = u32::try_from(rows).ok()?;
    let g = u32::try_from(heads).ok()?;
    let n32 = u32::try_from(n).ok()?;
    let k32 = u32::try_from(k).ok()?;
    if m < min_rows || m == 0 || g == 0 || n32 == 0 || k32 == 0 || wr != k {
        return None;
    }
    if g == 1 && xr == k && yr == n {
        return Some(CublasLtPlan::Packed { m, n: n32, k: k32 });
    }
    let a_stride = u32::try_from(xr).ok()?;
    let c_stride = u32::try_from(yr).ok()?;
    let a_batch_stride = if g == 1 { k32 } else { u32::try_from(xh).ok()? };
    let c_batch_stride = if g == 1 { n32 } else { u32::try_from(yh).ok()? };
    if u64::from(a_batch_stride) < u64::from(k32)
        || u64::from(a_stride) < u64::from(g - 1) * u64::from(a_batch_stride) + u64::from(k32)
        || u64::from(c_batch_stride) < u64::from(n32)
        || u64::from(c_stride) < u64::from(g - 1) * u64::from(c_batch_stride) + u64::from(n32)
    {
        return None;
    }
    Some(CublasLtPlan::Strided {
        m,
        g,
        n: n32,
        k: k32,
        a_stride,
        c_stride,
        a_batch_stride,
        c_batch_stride,
    })
}

pub(crate) fn gemm(
    gpu: &dyn GpuBackend,
    buffers: [DevicePtr; 4],
    dimensions: [usize; 9],
    flags: [u32; 2],
    stream: u64,
) -> Result<()> {
    let [n, k, rows, heads, ..] = dimensions;
    let [kind, float_out] = flags;
    if let Some(plan) = cublaslt_plan(
        dimensions,
        flags,
        !buffers[2].is_null(),
        cublaslt_enabled(),
        proj_gemm_min_rows(),
    ) {
        let lt_res = match plan {
            CublasLtPlan::Packed { m, n, k } => {
                spark_runtime::cublaslt::bf16_gemm_act_weight_t_in_order_no_workspace(
                    buffers[0].0,
                    buffers[1].0,
                    buffers[3].0,
                    [m, n, k],
                    stream,
                )
            }
            CublasLtPlan::Strided {
                m,
                g,
                n,
                k,
                a_stride,
                c_stride,
                a_batch_stride,
                c_batch_stride,
            } => spark_runtime::cublaslt::bf16_grouped_gemm_act_weight_t_strided_in_order(
                buffers[0].0,
                buffers[1].0,
                buffers[3].0,
                m,
                g,
                n,
                k,
                a_stride,
                c_stride,
                a_batch_stride,
                c_batch_stride,
                stream,
            ),
        };
        let lt_ok = lt_res.unwrap_or_else(|e| {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!(
                    "hy4 prefill cuBLASLt lane unavailable ({e}); falling back to Hy4 kernels"
                );
            }
            false
        });
        if lt_ok {
            return Ok(());
        }
    }
    // Tensor-core paths (ATLAS_HY4_LINEAR_MMA, default on; =0 disables):
    // fp8-e4m3 weights decode to bf16 in-kernel (numerics identical to the
    // GEMV, bf16 output only), and bf16 weights run mma directly. Requires
    // K%32; crossover vs the GEMV is rows~32 on GB10 (kernel bench), so
    // decode stays on the GEMV.
    // The fp32 router GEMM (the only float_out==1 caller) stays on the
    // scalar GEMV by default because fp32 accumulation order flips top-k
    // expert ties (parity break). ATLAS_HY4_ROUTER_MMA=1 opts it into the
    // same bf16 mma kernel with fp32 accumulate and fp32 logits output.
    let linear_mma = linear_mma();
    let router_mma = router_mma();
    let mma_fp8 = kind == 1 && float_out == 0 && linear_mma;
    let mma_bf16 = kind == 0 && float_out == 0 && linear_mma;
    let mma_router = kind == 0 && float_out == 1 && router_mma;
    if (mma_fp8 || mma_bf16 || mma_router) && k % 32 == 0 && rows >= 32 {
        let name = if mma_fp8 {
            "hy4_batch_linear_mma"
        } else if buffers[2].is_null() {
            "hy4_batch_linear_bf16_mma"
        } else {
            "hy4_batch_linear_bf16_mma_bias"
        };
        let mut launch = KernelLaunch::new(gpu, gpu.op_cache().kernel(gpu, "hy4_ffn", name)?)
            .grid([
                n.div_ceil(128) as u32,
                rows.div_ceil(64) as u32,
                heads as u32,
            ])
            .block([256, 1, 1]);
        for ptr in buffers {
            launch = launch.arg_ptr(ptr);
        }
        for n in dimensions {
            launch = launch.arg_u32(u32::try_from(n)?);
        }
        if mma_bf16 || mma_router {
            launch = launch.arg_u32(float_out);
        }
        return launch.launch(stream);
    }
    let mut launch = KernelLaunch::new(
        gpu,
        gpu.op_cache().kernel(gpu, "hy4_ffn", "hy4_batch_linear")?,
    )
    .grid([n.div_ceil(8) as u32, rows.div_ceil(8) as u32, heads as u32])
    .block([256, 1, 1]);
    for ptr in buffers {
        launch = launch.arg_ptr(ptr);
    }
    for n in dimensions {
        launch = launch.arg_u32(u32::try_from(n)?);
    }
    for flag in flags {
        launch = launch.arg_u32(flag);
    }
    launch.launch(stream)
}

pub(crate) fn linear(
    gpu: &dyn GpuBackend,
    buffers: [DevicePtr; 4],
    dimensions: [usize; 3],
    flags: [u32; 2],
    stream: u64,
) -> Result<()> {
    let [n, k, rows] = dimensions;
    gemm(gpu, buffers, [n, k, rows, 1, 0, 0, k, n, k], flags, stream)
}

#[cfg(test)]
#[path = "batch_tests.rs"]
mod tests;
