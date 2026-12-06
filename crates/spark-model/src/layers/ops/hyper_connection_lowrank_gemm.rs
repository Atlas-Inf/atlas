// SPDX-License-Identifier: AGPL-3.0-only

//! Raw-GEMM plumbing split out of `hyper_connection_lowrank.rs` to keep
//! that file under the 500-LoC cap; same module surface via re-import.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};

use spark_runtime::kernel_args::KernelLaunch;

/// `dense_gemm_bf16_pipelined` launch over raw BF16 pointers (the hc weights
/// are plain `DevicePtr`s, not `DenseWeight`s). Mirrors
/// `ops::dense_gemm_bf16_pipelined` exactly: out[m,n] = a[m,k] x w[n,k]^T.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_raw(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    a: DevicePtr,
    w: DevicePtr,
    out: DevicePtr,
    m: u32,
    n: u32,
    k: u32,
    stream: u64,
) -> Result<()> {
    KernelLaunch::new(gpu, kernel)
        .grid([n.div_ceil(128), m.div_ceil(128), 1])
        .block([256, 1, 1])
        .arg_ptr(a)
        .arg_ptr(w)
        .arg_ptr(out)
        .arg_u32(m)
        .arg_u32(n)
        .arg_u32(k)
        .launch(stream)
}

/// Block width for stage 3 (`ATLAS_HC_FIN_BLOCK`, default 128). Kept as a knob
/// because it is pure launch geometry — it cannot change the arithmetic, only
/// how much of the machine runs it.
/// `ATLAS_HC_FIN_X4`: stream-per-warp `hc_pre_finish_x4` (default on) vs the
/// thread-per-`d` `hc_pre_finish` (`=0`). Read once per process.
pub(crate) fn hc_finish_x4() -> bool {
    static X4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *X4.get_or_init(|| std::env::var("ATLAS_HC_FIN_X4").as_deref() != Ok("0"))
}

/// `ATLAS_HC_MT=1`: token-fused decode collapse (`hc_pre_down_mt` +
/// `hc_pre_finish_x4_mt`) for T <= 4. Bit-identical to the per-token kernels,
/// so the flag only picks launch shape. Off by default: on gfx1151 the pair
/// measured SLOWER than the per-token kernels (strix job 146: 0.91x at T=1,
/// 0.69x at T=2; #154 closed on it), and it is unmeasured on GB10.
/// Never on under HIP: the strix-hip twin of `hyper_connection.cu` does not
/// carry these kernels, and the dispatch looks them up per call, so a default-on
/// HIP arm made the first decode step abort in the kernel audit. Read once per
/// process.
pub(crate) fn hc_token_fused() -> bool {
    static MT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MT.get_or_init(|| !cfg!(atlas_hip) && std::env::var("ATLAS_HC_MT").as_deref() == Ok("1"))
}

/// `ATLAS_QWEN4EXP_HC_FAST=1`: the vectorized decode collapse
/// (`hc_pre_stage_vec` + `hc_pre_down_vec` + `hc_pre_finish_vec`, T <= 4;
/// their `_vec8` twins at T = 5..8, the multi-sequence batches) and
/// `hc_post_vec` (every T). Bit-identical to the default kernels -- each
/// output is the same IEEE operation sequence, only the load shape and grid
/// change; `scripts/dev/qwen4exp_hc_decode_bench.cu` compares every byte --
/// and measured 1.6x per mHC site at T=1 on GB10 (stage + down + finish +
/// post 124 -> 76 us; 1.48x at T=4, 124 -> 84 us; 1.25x at T=8, 131 ->
/// 105 us). Default off until A/B'd end to end.
/// The strix-hip twin carries the same `*_vec*` entry points (the PTX
/// streaming loads replaced by plain vector loads — gfx1151 has no
/// `ld.global.nc`), so the flag enables them there too. Read once per
/// process.
pub(crate) fn hc_fast() -> bool {
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAST.get_or_init(|| std::env::var("ATLAS_QWEN4EXP_HC_FAST").as_deref() == Ok("1"))
}

/// `ATLAS_QWEN4EXP_FP8_MHC` (read once, default off): quantize each site's
/// mHC `down_w`/`up_w` to per-row FP8 E4M3 at load so the gfx1151
/// `hc_pre_{down,finish}_vec{,8}_fp8` decode arms read half the weight
/// bytes. Opt-in numerics path; off leaves the weights BF16 and the fp8
/// handles NULL.
pub(crate) fn fp8_mhc_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ATLAS_QWEN4EXP_FP8_MHC").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

/// `ATLAS_QWEN4EXP_HC_WIDE=1` (read once, default off): 25..32-token
/// collapses take `hc_pre_down_vec_wide` — the same chains as
/// `hc_pre_down_vec_rows`, four per thread instead of two, so the four
/// 8-token groups fit one wave — and run the stage over 2 blocks a token
/// instead of 8 (pure geometry: each block's RMS is the same 1024-thread
/// reduction). scripts/dev/qwen4exp_hc_wide_bench.cu: byte-identical, site
/// ~177 -> ~125 us at T = 32 (stage 20.5 -> 11.4, down ~105 -> ~64). The
/// padded last group reads `normed` rows past the batch (below row 32): in
/// bounds by `hc_pre_split`'s scratch LAYOUT, whose `normed` spans 64 rows
/// before `low` (no host check of the buffer's size beyond that layout).
pub(crate) fn hc_wide() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_QWEN4EXP_HC_WIDE").as_deref() == Ok("1"))
}

pub(crate) fn hc_finish_block() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("ATLAS_HC_FIN_BLOCK")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|n| (32..=1024).contains(n) && n % 32 == 0)
            .unwrap_or(128)
    })
}

/// One projection of the collapse, on whichever GEMM actually fills the part.
///
/// `dense_gemm_bf16_pipelined` emits a 128x128 output tile, so its grid is
/// `[ceil(N/128), ceil(M/128)]`. Two of this collapse's three projections are
/// skinny in N, and that grid leaves the machine idle. nsys over the 96-token
/// prefill chunk of a 118-token prompt (2026-08-30, 483 ms window):
///
///   projection      M      N      K      grid    us/call   total
///   up             96  10240    320    80x1x1       43.7    4.3 ms
///   down           96    320  10240     3x1x1      374.5   36.3 ms
///   inject         96      4  10240     1x1x1      409.4   39.3 ms
///
/// `up` and `down` are the SAME 96x320x10240 MAC count and differ 8.6x, and
/// `inject` does 80x LESS arithmetic than `down` in MORE time. The cost is the
/// grid, not the math: three CTAs and one CTA on a 48-SM part. Together the
/// two skinny projections were 75.6 ms, **15.7% of the whole prefill window**.
///
/// N <= 320 against K = 10240 is a split-K shape, which the tile kernel does
/// not have and cuBLASLt picks automatically. So route by whether the tile
/// grid can cover the part -- the same machine-fill rule
/// `qwen3_ssm::kernel_select` already uses (`n.div_ceil(128) >= sm_count`) --
/// and leave `up`, whose 80 CTAs already do, where it is.
///
/// The fallback is not a policy knob. cuBLASLt is linked unconditionally and
/// pre-warmed at load (`serve_load.rs`), but if the handle cannot be created
/// the collapse must still compute rather than fail the request; it warns
/// once and then runs the tile kernel forever.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hc_gemm(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    a: DevicePtr,
    w: DevicePtr,
    out: DevicePtr,
    m: u32,
    n: u32,
    k: u32,
    sm_count: u32,
    stream: u64,
) -> Result<()> {
    // ATLAS_QWEN4EXP_PREFILL_ROWINV: one cuBLASLt configuration at any height.
    if super::qwen4exp_rowinv::try_bf16_gemm(a, w.0, out, [m, n, k], stream)? {
        return Ok(());
    }
    // On native HIP the machine-fill test stays for NVIDIA: hipBLASLt wins
    // at EVERY shape on gfx1151 (measured 2026-10-04: 2.3-2.6x the tile
    // kernel incl. the wide up-projection), so try it unconditionally; any
    // Err lands on the same warn-once + gemm_raw fallback.
    if cfg!(atlas_hip) || n.div_ceil(128) * m.div_ceil(128) < sm_count {
        // On NVIDIA, call cuBLASLt directly so `ATLAS_BF16_GEMM_CUTLASS=1`
        // (which runs non-split-K 128x128 tiles and leaves most SMs idle on
        // skinny N=256 / slab<=2048 shapes) does not starve `hc_low`.
        #[cfg(not(atlas_hip))]
        if spark_runtime::cublaslt::available() {
            match spark_runtime::cublaslt::bf16_gemm_act_weight_t(a.0, w.0, out.0, m, n, k, stream)
            {
                Ok(()) => return Ok(()),
                Err(e) if spark_runtime::cutlass::launch_failed(&e) => return Err(e),
                Err(_) => {}
            }
        }
        match crate::layers::ops::cublas_bf16_proj_dense(a, w, out, m, n, k, stream) {
            Ok(()) => return Ok(()),
            // A failed launch may have written part of `out`: never rerun it.
            Err(e) if spark_runtime::cutlass::launch_failed(&e) => return Err(e),
            Err(e) => {
                static WARNED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
                if WARNED.set(()).is_ok() {
                    tracing::warn!(
                        "mHC collapse: cuBLASLt unavailable ({e}); the skinny \
                         projections fall back to the tile kernel, which \
                         launches {} CTAs on {sm_count} SMs",
                        n.div_ceil(128) * m.div_ceil(128),
                    );
                }
            }
        }
    }
    // ATLAS_LT_KCHAIN_PIN: the tile kernel's own in-order k-chain on a faster
    // cuBLASLt kernel, byte for byte (`cublaslt::kchain_pin`; the mHC down
    // GEMM of a full 2048-row slab, 2048x320x10240: 0.43 -> 0.31 ms).
    if spark_runtime::cublaslt::bf16_gemm_act_weight_t_kchain(a.0, w.0, out.0, m, n, k, stream)? {
        return Ok(());
    }
    gemm_raw(gpu, kernel, a, w, out, m, n, k, stream)
}
