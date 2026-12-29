// SPDX-License-Identifier: AGPL-3.0-only
//! Minimal cuBLASLt FFI for the high-efficiency GEMM path (`ATLAS_CUBLAS_GEMM`).
//!
//! The hand-written mma.sync projection/MoE GEMMs reach only ~30% of the cuBLAS
//! ceiling on GB10 (measured: 32 vs 85 TFLOPS bf16, 152 fp8, on the SSM-qkvz
//! shape 3537×12288×2048). This routes those GEMMs through cuBLASLt instead.
//! BF16 only for now — correctness-clean (no scale-format issues); native fp8
//! block-scaled is the follow-up once the end-to-end win is proven.

use anyhow::{Result, bail};
use std::ffi::c_void;
use std::sync::OnceLock;

// Native FP8 (E4M3) GEMM paths live in the `fp8` sibling (≤500 LoC split);
// re-exported so `spark_runtime::cublaslt::fp8_gemm_*` paths are unchanged.
mod fp8;
mod fp8_tensorwise;
pub use fp8_tensorwise::fp8_gemm_act_weight_t_tensorwise;
mod grouped;
pub use fp8::{
    fp8_blkscaled_pinned_prepare, fp8_gemm_act_weight_t_blkscaled,
    fp8_gemm_act_weight_t_blkscaled_pinned, fp8_gemm_act_weight_t_mx,
    fp8_gemm_act_weight_t_mx_pinned, fp8_gemm_act_weight_t_rowwise,
};
mod mx_algo;
pub use grouped::{
    bf16_grouped_gemm_act_weight_t, bf16_grouped_gemm_act_weight_t_strided_in_order,
};
pub use mx_algo::{fp8_gemm_mx_pinned_prepare, fp8_gemm_mx_prepare, nvfp4_gemm_pinned_prepare};
// The MXFP8 kernel choice's introspection, for tests and benches only.
#[cfg(any(test, feature = "test-utils"))]
pub use fp8::fp8_gemm_act_weight_t_mx_candidate;
#[cfg(any(test, feature = "test-utils"))]
pub use mx_algo::{MX_CANDIDATES, fp8_gemm_mx_candidate_times, mx_algo_description, mx_per_bucket};
mod mx_sweep;
pub use mx_sweep::{MX_SWEEP, MxSweepShape};
mod tf32;
pub use tf32::tf32_gemm_act_weight_t;
mod fixed_algo;
mod gemm_bf16;
pub use gemm_bf16::{Bf16Epilogue, bf16_gemm_act_weight_t_epi};
mod kchain_pin;
pub use fixed_algo::{bf16_fixed_algo_description, bf16_gemm_act_weight_t_fixed};
use gemm_bf16::gemm_bf16;
pub use kchain_pin::{
    bf16_gemm_act_weight_t_in_order_no_workspace, bf16_gemm_act_weight_t_kchain,
    bf16_gemm_act_weight_t_kchain_any,
};

// The BF16 Atlas-kernel fallback (installed when cuBLASLt is a stub) lives in
// the `bf16_fallback` sibling (≤500 LoC split); re-exported so
// `spark_runtime::cublaslt::*` paths are unchanged.
mod bf16_fallback;
pub(crate) use bf16_fallback::{BF16_FALLBACK, FALLBACK_LOGGED};
pub use bf16_fallback::{
    Bf16GemmFallback, DENSE_GEMM_BF16_PIPELINED_THREADS, DENSE_GEMM_BF16_PIPELINED_TILE,
    DENSE_GEMM_BF16_SCALAR_TILE, DENSE_GEMV_BATCHM_MAX_M, DENSE_GEMV_BATCHM_OUTPUTS_PER_BLOCK,
    DENSE_GEMV_BATCHM_THREADS, install_bf16_fallback, make_bf16_fallback,
};

#[allow(non_camel_case_types)]
type cublasLtHandle_t = *mut c_void;
#[allow(non_camel_case_types)]
type cublasLtMatmulDesc_t = *mut c_void;
#[allow(non_camel_case_types)]
type cublasLtMatrixLayout_t = *mut c_void;
#[allow(non_camel_case_types)]
type cublasLtMatmulPreference_t = *mut c_void;

const CUDA_R_16BF: i32 = 14;
const CUDA_R_32F: i32 = 0;
const CUDA_R_8F_E4M3: i32 = 28;
const CUBLAS_COMPUTE_32F: i32 = 68;
const CUBLAS_COMPUTE_32F_FAST_TF32: i32 = 77;
const CUBLAS_OP_N: i32 = 0;
const CUBLAS_OP_T: i32 = 1;
const DESC_TRANSA: u32 = 3;
const DESC_TRANSB: u32 = 4;
const DESC_A_SCALE_POINTER: u32 = 17;
const DESC_B_SCALE_POINTER: u32 = 18;
const DESC_A_SCALE_MODE: u32 = 31;
const DESC_B_SCALE_MODE: u32 = 32;
/// `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`: one UE8M0 scale per 32 K
/// values (MXFP8), in cuBLASLt's tiled scale layout.
const SCALE_MODE_VEC32_UE8M0: i32 = 2;
const SCALE_MODE_OUTER_VEC_32F: i32 = 3;
const SCALE_MODE_VEC128_32F: i32 = 4;
const SCALE_MODE_BLK128X128_32F: i32 = 5;
const PREF_MAX_WORKSPACE_BYTES: u32 = 1;
const DESC_EPILOGUE: u32 = 7;
const DESC_BIAS_POINTER: u32 = 8;
const DESC_BIAS_DATA_TYPE: u32 = 26;
const EPILOGUE_BIAS: i32 = 4;
const EPILOGUE_GELU_BIAS: i32 = 36;

unsafe extern "C" {
    fn cublasLtGetVersion() -> usize;
    fn cublasLtCreate(handle: *mut cublasLtHandle_t) -> i32;
    fn cublasLtMatmulDescCreate(
        desc: *mut cublasLtMatmulDesc_t,
        compute_type: i32,
        scale_type: i32,
    ) -> i32;
    fn cublasLtMatmulDescSetAttribute(
        desc: cublasLtMatmulDesc_t,
        attr: u32,
        buf: *const c_void,
        size: usize,
    ) -> i32;
    fn cublasLtMatmulDescDestroy(desc: cublasLtMatmulDesc_t) -> i32;
    fn cublasLtMatrixLayoutCreate(
        layout: *mut cublasLtMatrixLayout_t,
        dtype: i32,
        rows: u64,
        cols: u64,
        ld: i64,
    ) -> i32;
    fn cublasLtMatrixLayoutSetAttribute(
        layout: cublasLtMatrixLayout_t,
        attr: u32,
        buf: *const c_void,
        size: usize,
    ) -> i32;
    fn cublasLtMatrixLayoutDestroy(layout: cublasLtMatrixLayout_t) -> i32;
    fn cublasLtMatmulPreferenceCreate(pref: *mut cublasLtMatmulPreference_t) -> i32;
    fn cublasLtMatmulPreferenceSetAttribute(
        pref: cublasLtMatmulPreference_t,
        attr: u32,
        buf: *const c_void,
        size: usize,
    ) -> i32;
    fn cublasLtMatmulPreferenceDestroy(pref: cublasLtMatmulPreference_t) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn cublasLtMatmulAlgoGetHeuristic(
        handle: cublasLtHandle_t,
        desc: cublasLtMatmulDesc_t,
        a: cublasLtMatrixLayout_t,
        b: cublasLtMatrixLayout_t,
        c: cublasLtMatrixLayout_t,
        d: cublasLtMatrixLayout_t,
        pref: cublasLtMatmulPreference_t,
        requested: i32,
        results: *mut c_void,
        returned: *mut i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn cublasLtMatmul(
        handle: cublasLtHandle_t,
        desc: cublasLtMatmulDesc_t,
        alpha: *const c_void,
        a: *const c_void,
        layout_a: cublasLtMatrixLayout_t,
        b: *const c_void,
        layout_b: cublasLtMatrixLayout_t,
        beta: *const c_void,
        c: *const c_void,
        layout_c: cublasLtMatrixLayout_t,
        d: *mut c_void,
        layout_d: cublasLtMatrixLayout_t,
        algo: *const c_void,
        workspace: *mut c_void,
        workspace_size: usize,
        stream: *mut c_void,
    ) -> i32;
    fn cuMemAlloc_v2(dptr: *mut u64, bytesize: usize) -> i32;
    fn cuMemFree_v2(dptr: u64) -> i32;
    fn cuStreamSynchronize(stream: u64) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn cuLaunchKernel(
        f: u64,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared_mem_bytes: u32,
        stream: u64,
        params: *mut *mut c_void,
        extra: *mut c_void,
    ) -> i32;
}

struct Ctx {
    handle: cublasLtHandle_t,
    lanes: crate::lane::LaneWorkspace,
    ws_size: usize,
}

impl Ctx {
    /// The calling thread's scratch lane's workspace (`crate::lane`).
    fn workspace(&self) -> Result<u64> {
        self.lanes.get()
    }
}

fn alloc_workspace(bytes: usize) -> Result<u64> {
    let mut ws: u64 = 0;
    let st = unsafe { cuMemAlloc_v2(&mut ws, bytes) };
    if st != 0 {
        bail!("cuMemAlloc cuBLASLt workspace failed: {st}");
    }
    Ok(ws)
}
// cuBLASLt handle + device workspace are process-global; matmul is invoked
// serially from the single-threaded scheduler forward.
unsafe impl Send for Ctx {}
unsafe impl Sync for Ctx {}

/// STATIC, DELIBERATELY — CUDA host. This is a workspace allocated in THE
/// process CUDA context (see `atlas_core::cuda_host`, which establishes one
/// per process) and sized by a fixed budget, not by any model's shapes: the
/// bounds below are generous upper limits chosen to fit any realistic serving
/// configuration, so a swap needs no reallocation and re-allocating per model
/// would churn hundreds of megabytes for no change in what is mapped.
///
/// It survives a model swap for the same reason the context does. Nothing in
/// it is derived from a model — no token ids, no weight pointers, no shapes —
/// only scratch the library plans within.
static CTX: OnceLock<Ctx> = OnceLock::new();

fn ctx() -> Result<&'static Ctx> {
    if let Some(c) = CTX.get() {
        return Ok(c);
    }
    let mut handle: cublasLtHandle_t = std::ptr::null_mut();
    let st = unsafe { cublasLtCreate(&mut handle) };
    if st != 0 {
        bail!("cublasLtCreate failed: {st}");
    }
    let ws_size = 64 * 1024 * 1024;
    let mut ws: u64 = 0;
    let st = unsafe { cuMemAlloc_v2(&mut ws, ws_size) };
    if st != 0 {
        bail!("cuMemAlloc cuBLASLt workspace failed: {st}");
    }
    let _ = CTX.set(Ctx {
        handle,
        lanes: crate::lane::LaneWorkspace::new(ws_size, ws, alloc_workspace),
        ws_size,
    });
    Ok(CTX.get().unwrap())
}

/// Force cuBLASLt's one-time costs at MODEL LOAD instead of on request 1.
///
/// The lazy `ctx()` means the first GEMM pays `cublasLtCreate`, the 64 MB
/// workspace alloc, and — the expensive part — the library's kernel-image
/// load and heuristic warm-up. Measured on the 35B flagship (2026-08-22,
/// dgx1): the first in-serve request read ~0.9 s slower than warm requests
/// once QKVZ routed through cuBLASLt, and cold TTFT is a headline metric.
/// One 64x64x64 BF16 GEMM here is trivial GPU work and moves that cost to
/// load time, where it overlaps the operator's mental model of "loading".
///
/// Never fails the serve: a pre-warm failure is logged and swallowed — the
/// lazy path remains and request 1 simply pays the old cost.
pub fn prewarm(stream: u64) {
    let r = (|| -> Result<()> {
        let bytes = 64usize * 64 * 2;
        let mut a = 0u64;
        let mut b = 0u64;
        let mut d = 0u64;
        unsafe {
            chk(cuMemAlloc_v2(&mut a, bytes), "prewarm alloc a")?;
            chk(cuMemAlloc_v2(&mut b, bytes), "prewarm alloc b")?;
            chk(cuMemAlloc_v2(&mut d, bytes), "prewarm alloc d")?;
        }
        let res = bf16_gemm_act_weight_t(a, b, d, 64, 64, 64, stream);
        unsafe {
            chk(cuStreamSynchronize(stream), "prewarm sync")?;
            let _ = cuMemFree_v2(a);
            let _ = cuMemFree_v2(b);
            let _ = cuMemFree_v2(d);
        }
        res
    })();
    match r {
        Ok(()) => tracing::info!("cuBLASLt pre-warmed (handle + workspace + kernel images)"),
        Err(e) => tracing::warn!("cuBLASLt pre-warm failed (request 1 pays lazy init): {e}"),
    }
}

fn chk(status: i32, what: &str) -> Result<()> {
    if status != 0 {
        bail!("cuBLASLt {what} failed: status {status}");
    }
    Ok(())
}

static CUBLASLT_LIVE_LOGGED: std::sync::Once = std::sync::Once::new();

/// Whether cuBLASLt is usable at all — handle plus the 64 MB workspace.
///
/// Memoised by `ctx()`, so this is one atomic load after the first call. Call
/// sites use it to choose a WEIGHT LAYOUT up front (see
/// `hyper_connection_lowrank::hc_pre_gemm`, which skips staging a transposed
/// copy entirely when cuBLASLt can take the checkpoint layout directly), which
/// a per-GEMM `Result` cannot express.
pub fn available() -> bool {
    ctx().is_ok()
}

/// The linked cuBLASLt's version, `major * 10000 + minor * 100 + patch`
/// (130000 for CUDA 13.0's); 0 under the stub shims. Which kernel the
/// heuristic picks for a shape -- and so the exact bits of the result --
/// changes between versions: a caller whose output must equal another
/// kernel's bit for bit gates on the versions it was verified against.
pub fn version() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| unsafe { cublasLtGetVersion() })
}

/// Row-major `out[M,N] = act[M,K] @ weight[K,N]`, all BF16 — the NON-transposed
/// twin of [`bf16_gemm_act_weight_t`], for a weight already stored `[K,N]`.
///
/// Same column-major mapping with `opN` on A: a row-major `[K,N]` weight IS a
/// column-major `(N,K)` matrix with `ld = N`, so `D[N,M] = opN(Aᶜ[N,K]) ·
/// opN(actᶜ[K,M])`. Nothing else differs — same compute type, same accumulation
/// width, same output layout.
///
/// Exists so a caller holding `[K,N]` does not have to materialise `[N,K]`
/// first. The mHC collapse was spending 9.0 ms of a 422 ms prefill on exactly
/// that staging transpose (`hc_transpose_bf16`, 97 launches x ~93 us).
pub fn bf16_gemm_act_weight_n(
    act: u64,
    weight: u64,
    out: u64,
    m: u32,
    n: u32,
    k: u32,
    stream: u64,
) -> Result<()> {
    gemm_bf16(act, weight, out, m, n, k, CUBLAS_OP_N, stream)
}

/// Row-major `out[M,N] = act[M,K] @ weight[N,K]ᵀ`, all BF16 — the standard
/// projection GEMM (activation × transposed weight). Maps to cuBLASLt's
/// column-major convention as `D[N,M] = opT(weightᶜ[K,N]) · opN(actᶜ[K,M])`.
/// Any failure of the cuBLASLt path (stub shim, missing hipBLASLt, or a
/// rejected shape) routes to the installed Atlas fallback; with none
/// installed the error propagates.
pub fn bf16_gemm_act_weight_t(
    act: u64,
    weight: u64,
    out: u64,
    m: u32,
    n: u32,
    k: u32,
    stream: u64,
) -> Result<()> {
    match gemm_bf16(act, weight, out, m, n, k, CUBLAS_OP_T, stream) {
        Ok(()) => {
            CUBLASLT_LIVE_LOGGED.call_once(|| {
                tracing::info!(
                    "cuBLASLt BF16 GEMM live (first matmul status 0 — real library \
                     answered; on HIP targets this is the hipBLASLt shim)"
                );
            });
            Ok(())
        }
        Err(e) => {
            if let Some(fallback) = BF16_FALLBACK.get() {
                FALLBACK_LOGGED.call_once(|| {
                    tracing::info!(
                        "cuBLASLt unavailable ({e}); BF16 projections route through \
                         the installed Atlas GEMM fallback"
                    );
                });
                return fallback(act, weight, out, m, n, k, stream);
            }
            Err(e)
        }
    }
}

/// [`bf16_gemm_act_weight_t`] with an FP32 `out[M,N]`: the FP32 accumulator
/// unrounded (GLM-5's `moe_router_dtype: float32` router logits, the
/// reference's `torch.mm(x, w.T, out_dtype=float32)`). No BF16 fallback.
pub fn bf16_gemm_act_weight_t_f32out(
    act: u64,
    weight: u64,
    out: u64,
    m: u32,
    n: u32,
    k: u32,
    stream: u64,
) -> Result<()> {
    let pick = if kchain_pin::applies(m, n, true) {
        kchain_pin::Pick::Pin
    } else {
        kchain_pin::Pick::First
    };
    gemm_bf16::gemm_bf16_pick(
        act,
        weight,
        out,
        [m, n, k],
        CUBLAS_OP_T,
        pick,
        CUDA_R_32F,
        gemm_bf16::Bf16Epilogue::default(),
        stream,
    )
    .map(|_| ())
}

/// BF16 output from packed NVFP4 A and B, both with Lt tiled E4M3 scales.
/// Each pair holds [data, scales]. Alpha restores the product of global scales.
pub fn nvfp4_gemm_act_weight_t_pinned(
    activation: [u64; 2],
    weight: [u64; 2],
    out: u64,
    shape: [u32; 3],
    alpha: f32,
    stream: u64,
) -> Result<()> {
    nvfp4_gemm_act_weight_t_pinned_beta(activation, weight, out, shape, alpha, 0.0, stream)
}

/// Same as [`nvfp4_gemm_act_weight_t_pinned`] with explicit `beta` accumulation
/// (`out = alpha * (act @ weight^T) + beta * out`), used for 2-term residual W4A4.
pub fn nvfp4_gemm_act_weight_t_pinned_beta(
    activation: [u64; 2],
    weight: [u64; 2],
    out: u64,
    [m, n, k]: [u32; 3],
    alpha: f32,
    beta: f32,
    stream: u64,
) -> Result<()> {
    let ctx = ctx()?;
    let ops = fixed_algo::Operands::Nvfp4 {
        weight_sf: weight[1],
        act_sf: activation[1],
    };
    let p = fixed_algo::Problem::with(m, n, k, ops)?;
    let algo = mx_algo::pinned(ctx, n, k, ops)?;
    anyhow::ensure!(
        mx_algo::takes(ctx, &p, &algo),
        "NVFP4 algo rejected {m} x {n} x {k}"
    );
    mx_algo::matmul_scaled_beta(
        ctx,
        &p,
        &algo,
        [weight[0], activation[0], out],
        stream,
        alpha,
        beta,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Under the CI GPU stubs (`scripts/ci_gpu_stubs.sh`) `cublasLtCreate`
    /// returns 1, so `ctx()` fails deterministically and
    /// `bf16_gemm_act_weight_t` must route to the installed fallback with the
    /// exact (act, weight, out, m, n, k, stream) it was given. On a build
    /// where real cuBLASLt exists the fallback is never consulted — this
    /// test only asserts the wiring, which is also exercised on hosts where
    /// the FFI itself fails to resolve.
    #[test]
    fn install_bf16_fallback_first_wins_and_dispatches() {
        type Call = (u64, u64, u64, u32, u32, u32, u64);
        static CALLS: Mutex<Vec<Call>> = Mutex::new(Vec::new());
        let installed = install_bf16_fallback(Box::new(|act, weight, out, m, n, k, stream| {
            CALLS
                .lock()
                .unwrap()
                .push((act, weight, out, m, n, k, stream));
            Ok(())
        }));
        assert!(installed, "first install_bf16_fallback must succeed");
        assert!(
            !install_bf16_fallback(Box::new(|_, _, _, _, _, _, _| {
                anyhow::bail!("must never run: second install rejected")
            })),
            "second install_bf16_fallback must return false"
        );
        // Only meaningful where ctx() fails (CI stubs / HIP shim). On a host
        // with a real cuBLASLt this call would attempt a device GEMM instead,
        // so the assertion is conditional on the error path being reachable.
        if ctx().is_err() {
            bf16_gemm_act_weight_t(0xAA, 0xBB, 0xCC, 22, 16384, 2560, 0x11)
                .expect("fallback must serve the GEMM when ctx() fails");
            let calls = CALLS.lock().unwrap();
            assert_eq!(
                calls.as_slice(),
                &[(0xAA, 0xBB, 0xCC, 22, 16384, 2560, 0x11)]
            );
        }
    }
}
