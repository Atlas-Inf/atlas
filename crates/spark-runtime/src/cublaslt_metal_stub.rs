// SPDX-License-Identifier: AGPL-3.0-only

//! Metal-build stub of the cuda-only `cublaslt` module.
//!
//! The real [`crate::cublaslt`] module (cuBLASLt BF16/FP8 act·weightᵀ GEMMs)
//! is gated behind `feature = "cuda"` because it links cuBLASLt, which does
//! not exist on macOS. spark-model names these entry points unconditionally,
//! so the metal build (`cargo check --features metal`, cuda off) needs the
//! symbols to resolve even though FP8 inference never runs there. The bodies
//! are `unreachable!` — reaching one on metal is a bug.

use anyhow::Result;

/// Mirrors `cublaslt::Bf16GemmFallback` for API parity; unused on metal.
pub type Bf16GemmFallback = dyn Fn(u64, u64, u64, u32, u32, u32, u64) -> Result<()> + Send + Sync;

/// Mirrors the geometry constants in `cublaslt` for API parity; the values
/// are the same single source of truth (the stub is never executed).
pub const DENSE_GEMM_BF16_PIPELINED_TILE: u32 = 128;
pub const DENSE_GEMM_BF16_PIPELINED_THREADS: u32 = 256;
pub const DENSE_GEMM_BF16_SCALAR_TILE: u32 = 16;
pub const DENSE_GEMV_BATCHM_MAX_M: u32 = 8;
pub const DENSE_GEMV_BATCHM_OUTPUTS_PER_BLOCK: u32 = 4;
pub const DENSE_GEMV_BATCHM_THREADS: u32 = 256;

/// The real `version()` reads the linked libcublasLt; under the stub there
/// is none, and 0 says so.
pub fn version() -> usize {
    0
}

/// No cuBLASLt one-time cost exists without cuBLASLt; Intel and Metal GEMM
/// dispatch already warms through their native backends.
pub fn prewarm(_stream: u64) {}

/// Mirrors `cublaslt::Bf16Epilogue`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bf16Epilogue {
    pub bias: u64,
    pub resid: u64,
    pub gelu: bool,
}

/// No cuBLASLt on metal: the caller keeps its own kernel.
pub fn bf16_gemm_act_weight_t_epi(
    _act: u64,
    _weight: u64,
    _out: u64,
    _mnk: [u32; 3],
    _epi: Bf16Epilogue,
    _stream: u64,
) -> Result<()> {
    anyhow::bail!("cuBLASLt is cuda-only")
}

pub fn install_bf16_fallback(_f: Box<Bf16GemmFallback>) -> bool {
    unreachable!("cublaslt::install_bf16_fallback is cuda-only (not built for metal)")
}

pub fn make_bf16_fallback(
    _pipelined: crate::gpu::KernelHandle,
    _scalar: crate::gpu::KernelHandle,
    _gemv_batchm: crate::gpu::KernelHandle,
) -> Box<Bf16GemmFallback> {
    unreachable!("cublaslt::make_bf16_fallback is cuda-only (not built for metal)")
}

pub fn bf16_gemm_act_weight_t(
    act: u64,
    weight: u64,
    out: u64,
    m: u32,
    n: u32,
    k: u32,
    _stream: u64,
) -> Result<()> {
    #[cfg(feature = "intel")]
    {
        return crate::intel_backend::global_gemm_bf16(act, weight, out, m, n, k);
    }
    #[cfg(not(feature = "intel"))]
    {
        let _ = (act, weight, out, m, n, k);
        unreachable!("cublaslt::bf16_gemm_act_weight_t is cuda-only (not built for metal)")
    }
}

pub fn bf16_gemm_act_weight_t_f32out(
    _act: u64,
    _weight: u64,
    _out: u64,
    _m: u32,
    _n: u32,
    _k: u32,
    _stream: u64,
) -> Result<()> {
    unreachable!("cublaslt::bf16_gemm_act_weight_t_f32out is cuda-only (not built for metal)")
}

pub fn tf32_gemm_act_weight_t(
    _act: u64,
    _weight: u64,
    _out: u64,
    _m: u32,
    _n: u32,
    _k: u32,
    _stream: u64,
) -> Result<()> {
    unreachable!("cublaslt::tf32_gemm_act_weight_t is cuda-only (not built for metal)")
}

pub fn fp8_gemm_act_weight_t_rowwise(
    _act_fp8: u64,
    _act_scale: u64,
    _weight_fp8: u64,
    _weight_scale: u64,
    _out: u64,
    _m: u32,
    _n: u32,
    _k: u32,
    _stream: u64,
) -> Result<()> {
    unreachable!("cublaslt::fp8_gemm_act_weight_t_rowwise is cuda-only (not built for metal)")
}

pub fn fp8_gemm_act_weight_t_blkscaled(
    _act_fp8: u64,
    _act_scale: u64,
    _weight_fp8: u64,
    _weight_block_scale: u64,
    _out: u64,
    _m: u32,
    _n: u32,
    _k: u32,
    _stream: u64,
) -> Result<()> {
    unreachable!("cublaslt::fp8_gemm_act_weight_t_blkscaled is cuda-only (not built for metal)")
}

#[allow(clippy::too_many_arguments)]
pub fn bf16_grouped_gemm_act_weight_t_strided_in_order(
    _act: u64,
    _weight: u64,
    _out: u64,
    _m: u32,
    _g: u32,
    _n: u32,
    _k: u32,
    _a_stride: u32,
    _c_stride: u32,
    _a_batch_stride: u32,
    _c_batch_stride: u32,
    _stream: u64,
) -> Result<bool> {
    anyhow::bail!("cublaslt::bf16_grouped_gemm_act_weight_t_strided_in_order requires CUDA")
}

#[allow(clippy::too_many_arguments)]
pub fn bf16_grouped_gemm_act_weight_t(
    _act: u64,
    _weight: u64,
    _out: u64,
    _m: u32,
    _g: u32,
    _n: u32,
    _k: u32,
    _a_stride: u32,
    _c_stride: u32,
    _stream: u64,
) -> Result<()> {
    anyhow::bail!("cublaslt::bf16_grouped_gemm_act_weight_t requires CUDA")
}

/// No CUDA FP8 library on Metal; the opt-in caller fails explicitly.
#[allow(clippy::too_many_arguments)]
pub fn fp8_gemm_act_weight_t_tensorwise(
    _act: u64,
    _weight: u64,
    _out: u64,
    _m: u32,
    _n: u32,
    _k: u32,
    _no_split_k: bool,
    _stream: u64,
) -> anyhow::Result<()> {
    anyhow::bail!("cuBLASLt tensorwise FP8 requires CUDA")
}

pub fn fp8_blkscaled_pinned_prepare(_weight_sf: u64, _act_sf: u64, _n: u32, _k: u32) -> Result<()> {
    unreachable!("cublaslt::fp8_blkscaled_pinned_prepare is cuda-only (not built for metal)")
}

pub fn fp8_gemm_act_weight_t_blkscaled_pinned(
    _act_fp8: u64,
    _act_scale: u64,
    _weight_fp8: u64,
    _weight_block_scale: u64,
    _out: u64,
    [_m, _n, _k]: [u32; 3],
    _stream: u64,
) -> Result<()> {
    unreachable!(
        "cublaslt::fp8_gemm_act_weight_t_blkscaled_pinned is cuda-only (not built for metal)"
    )
}

pub fn fp8_gemm_act_weight_t_mx(
    _act_fp8: u64,
    _act_sf: u64,
    _weight_fp8: u64,
    _weight_sf: u64,
    _out: u64,
    [_m, _n, _k]: [u32; 3],
    _stream: u64,
) -> Result<()> {
    unreachable!("cublaslt::fp8_gemm_act_weight_t_mx is cuda-only (not built for metal)")
}

pub fn fp8_gemm_act_weight_t_mx_pinned(
    _act_fp8: u64,
    _act_sf: u64,
    _weight_fp8: u64,
    _weight_sf: u64,
    _out: u64,
    [_m, _n, _k]: [u32; 3],
    _stream: u64,
) -> Result<()> {
    unreachable!("cublaslt::fp8_gemm_act_weight_t_mx_pinned is cuda-only (not built for metal)")
}

pub fn fp8_gemm_mx_pinned_prepare(_n: u32, _k: u32, _ref_m: u32, _stream: u64) -> Result<()> {
    unreachable!("cublaslt::fp8_gemm_mx_pinned_prepare is cuda-only (not built for metal)")
}

pub fn nvfp4_gemm_pinned_prepare(_n: u32, _k: u32, _ref_m: u32, _stream: u64) -> Result<()> {
    unreachable!("cublaslt::nvfp4_gemm_pinned_prepare is cuda-only (not built for metal)")
}

pub fn nvfp4_gemm_act_weight_t_pinned(
    _activation: [u64; 2],
    _weight: [u64; 2],
    _out: u64,
    _shape: [u32; 3],
    _alpha: f32,
    _stream: u64,
) -> Result<()> {
    unreachable!("cublaslt::nvfp4_gemm_act_weight_t_pinned is cuda-only (not built for metal)")
}

#[allow(clippy::too_many_arguments)]
pub fn nvfp4_gemm_act_weight_t_pinned_beta(
    _activation: [u64; 2],
    _weight: [u64; 2],
    _out: u64,
    _shape: [u32; 3],
    _alpha: f32,
    _beta: f32,
    _stream: u64,
) -> Result<()> {
    unreachable!("cublaslt::nvfp4_gemm_act_weight_t_pinned_beta is cuda-only (not built for metal)")
}

pub fn fp8_gemm_mx_prepare(_n: u32, _k: u32, _m_max: u32, _stream: u64) -> Result<()> {
    unreachable!("cublaslt::fp8_gemm_mx_prepare is cuda-only (not built for metal)")
}

pub fn available() -> bool {
    #[cfg(feature = "intel")]
    {
        return crate::intel_backend::is_initialized();
    }
    #[cfg(not(feature = "intel"))]
    {
        false
    }
}

pub fn bf16_gemm_act_weight_n(
    act: u64,
    weight: u64,
    out: u64,
    m: u32,
    n: u32,
    k: u32,
    _stream: u64,
) -> Result<()> {
    #[cfg(feature = "intel")]
    {
        return crate::intel_backend::global_gemm_bf16_n(act, weight, out, m, n, k);
    }
    #[cfg(not(feature = "intel"))]
    {
        let _ = (act, weight, out, m, n, k);
        anyhow::bail!("cublaslt::bf16_gemm_act_weight_n unavailable without cuda")
    }
}

pub fn bf16_gemm_act_weight_t_fixed(
    _act: u64,
    _weight: u64,
    _out: u64,
    _mnk: [u32; 3],
    _ref_m: u32,
    _stream: u64,
) -> Result<bool> {
    Ok(false)
}

pub fn bf16_gemm_act_weight_t_kchain(
    _act: u64,
    _weight: u64,
    _out: u64,
    _m: u32,
    _n: u32,
    _k: u32,
    _stream: u64,
) -> Result<bool> {
    Ok(false)
}

pub fn bf16_gemm_act_weight_t_kchain_any(
    _act: u64,
    _weight: u64,
    _out: u64,
    _mnk: [u32; 3],
    _stream: u64,
) -> Result<bool> {
    Ok(false)
}

pub fn bf16_gemm_act_weight_t_in_order_no_workspace(
    _act: u64,
    _weight: u64,
    _out: u64,
    _mnk: [u32; 3],
    _stream: u64,
) -> Result<bool> {
    Ok(false)
}
