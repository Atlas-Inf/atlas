// SPDX-License-Identifier: AGPL-3.0-only

//! Dense SwiGLU FFN component for non-MoE models.
//!
//! Forward: gate = gate_proj(x), up = up_proj(x), out = down_proj(SiLU(gate) * up)
//! 2 fused kernel launches per decode token (dual GEMV + SiLU-fused down GEMV).

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};

use crate::layer::ForwardContext;
use crate::layers::ops;
use crate::layers::w4a16_gemv_tiers::W4a16BatchmTiers;
use crate::weight_map::{
    DenseWeight, Fp8Weight, Fp8WeightTransposed, PackedQ2Weight, QuantizedWeight,
};

macro_rules! env_present_once {
    ($name:literal) => {{
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os($name).is_some())
    }};
}

macro_rules! env_is_one_once {
    ($name:literal) => {{
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var($name).ok().as_deref() == Some("1"))
    }};
}

#[path = "dense_ffn_dp4a.rs"]
mod dp4a_decode;
#[path = "dense_ffn_exact.rs"]
mod exact_rows;
#[path = "dense_ffn_native.rs"]
mod native;
#[path = "dense_ffn_prefill_bf16.rs"]
mod prefill_bf16;
#[path = "dense_ffn_prefill_bf16mma.rs"]
mod prefill_bf16mma;
#[path = "dense_ffn_tp_split.rs"]
mod tp_split;
#[path = "dense_ffn_w4a4_rows.rs"]
mod w4a4_rows;
pub use native::DenseNative;
pub(crate) use tp_split::dense_tp_split_requested;
pub use w4a4_rows::W4a4InputScales;

pub struct DenseFfnWeights {
    pub gate_proj: QuantizedWeight,
    pub up_proj: QuantizedWeight,
    pub down_proj: QuantizedWeight,
    /// Transposed ([K/2, N]) copies for the fast `w4a16_gemm_t_m128` prefill
    /// kernel. `None` → prefill falls back to the slow M64xN64 base kernel.
    /// The non-transposed copies above are kept for the decode gemv path.
    pub gate_proj_t: Option<QuantizedWeight>,
    pub up_proj_t: Option<QuantizedWeight>,
    pub down_proj_t: Option<QuantizedWeight>,
}

/// BF16 dense MLP weights — alternative to NVFP4 for precision-sensitive
/// models (Gemma-4-31B). Each is `[N, K]` row-major BF16. When installed
/// on a `DenseFfnLayer` via `set_bf16_weights`, the forward paths
/// dispatch to `dense_gemv_bf16` / `dense_gemm_bf16` instead of the
/// w4a16 NVFP4 kernels. Costs ~3.4 GB extra GPU memory on Gemma-4-31B
/// (3 × hidden×intermediate × 2 bytes) vs NVFP4's 0.5 bytes/weight.
pub struct DenseFfnWeightsBf16 {
    pub gate_proj: DenseWeight,
    pub up_proj: DenseWeight,
    pub down_proj: DenseWeight,
}

/// Native block-scaled FP8 dense MLP weights — loaded directly from an FP8
/// checkpoint (no NVFP4 requant). When installed via `set_fp8_weights`, decode
/// dispatches `w8a16_gemv` and prefill `w8a16_gemm` per projection (BF16 act ×
/// FP8 E4M3 weight with 2D block scales), mirroring the SSM/attention FP8 path.
pub struct DenseFfnWeightsFp8 {
    pub gate_proj: Fp8Weight,
    pub up_proj: Fp8Weight,
    pub down_proj: Fp8Weight,
}

/// Native keep-packed ternary Q2_0 dense MLP weights — loaded directly from a
/// PrismML Q2_0 GGUF (`ATLAS_GGUF_NATIVE_Q2=1`) with NO dequant / NVFP4 requant.
/// Each projection is a raw `block_q2_0` buffer (2-bit codes + inline fp16 scale
/// per group). When installed via `set_q2_weights`, decode dispatches
/// `q2_0_gemv` (BF16 act × 2-bit weight, dequant-in-dot-product), mirroring the
/// FP8 path but with the weights ~4× smaller resident.
pub struct DenseFfnWeightsQ2 {
    pub gate_proj: PackedQ2Weight,
    pub up_proj: PackedQ2Weight,
    pub down_proj: PackedQ2Weight,
}

/// Activation function for gated FFN (SiLU for Qwen/Llama, GELU for Gemma-4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnActivation {
    SiLU,
    GeLU,
}

/// A per-projection int8 W4A8 weight, built lazily from the NVFP4 weight on the
/// first `ATLAS_INT8_PREFILL` prefill (see `DenseFfnLayer::ensure_int8_weight`).
/// `w_i8` is `[N, K]` signed int8; `w_scale` is `[N, K/32]` F32. Cached for the
/// process lifetime in a `OnceLock`, so the requant kernel runs once per weight.
#[derive(Debug, Clone, Copy)]
struct Int8Weight {
    w_i8: DevicePtr,
    w_scale: DevicePtr,
}

/// Q4_K-quantized FFN weight (GGML block_q4_K layout), materialized once at first
/// `ATLAS_FFN_MMQ` prefill and cached for process lifetime in a `OnceLock`.
#[derive(Debug, Clone, Copy)]
struct Q4kWeight {
    w_q4k: DevicePtr,
}

/// block_nvfp4-repacked FFN weight for the `ATLAS_FFN_NVFP4_MMQ` W4A4 prefill arm.
/// Raw bit shuffle of the checkpoint's NVFP4 (same e2m1 codes + e4m3 scale bytes,
/// same total bytes) — materialized once and cached for process lifetime.
#[derive(Debug, Clone, Copy)]
struct Fp4MmqWeight {
    w: DevicePtr,
}

pub struct DenseFfnLayer {
    pub weights: DenseFfnWeights,
    activation: FfnActivation,
    w4a16_gemv: KernelHandle,
    /// Single-warp `w4a16_gemv_sw`. `KernelHandle(0)` on miss → base GEMV.
    w4a16_gemv_sw: KernelHandle,
    w4a16_gemv_dual: KernelHandle,
    w4a16_gemv_silu_input: KernelHandle,
    // LOSSLESS single-warp-per-output decode variants (8 outputs/block, no smem
    // cross-warp reduce). Bit-identical to the 64-thread kernels (proven by the
    // w4a16_gemv_sw microtest). Default ON via `ModelLevers::gemv_sw`;
    // `ATLAS_NO_GEMV_SW=1` restores the 64-thread kernels. KernelHandle(0) on
    // miss → fall back to base kernels.
    w4a16_gemv_dual_sw: KernelHandle,
    w4a16_gemv_silu_input_sw: KernelHandle,
    w4a16_gemv_dual_batch2: KernelHandle,
    w4a16_gemv_dual_batch3: KernelHandle,
    w4a16_gemv_batch2: KernelHandle,
    w4a16_gemv_batch3: KernelHandle,
    /// Wide fallback for `batchm_kernel` when the narrow family (M=4..8)
    /// cannot cover `m`: DFlash verify at n=9..16 (batched seqs / γ>8).
    /// Same "narrow tier first, else batch16" rule as
    /// `mtp_head::lm_head_batch_kernel` and `lm_head_batched`.
    /// `KernelHandle(0)` on miss → caller falls to `forward_prefill`.
    w4a16_gemv_batch16: KernelHandle,
    dp4a_quant_k: KernelHandle,
    dp4a_silu_quant_k: KernelHandle,
    dp4a_gemv_k: KernelHandle,
    dp4a_quant_batch4_k: KernelHandle,
    /// Guard-free m == 4 specialization of the batch4 DP4A GEMVs.
    dp4a_gemv_batch4_k: KernelHandle,
    dp4a_dual_batch4_k: KernelHandle,
    /// Runtime-row-guarded batch4 DP4A GEMVs for the m == 2..3 verify rows.
    dp4a_gemv_batch4_dyn_k: KernelHandle,
    dp4a_dual_batch4_dyn_k: KernelHandle,
    /// DP4A batch8 GEMVs: FIXED8 for m == 8, runtime-guarded for m in 5..7.
    dp4a_gemv_batch8_k: KernelHandle,
    dp4a_dual_batch8_k: KernelHandle,
    dp4a_gemv_batch8_dyn_k: KernelHandle,
    dp4a_dual_batch8_dyn_k: KernelHandle,
    /// vl2 dual twin (2 virtual lanes/thread, 8 outputs/block) — dyn only;
    /// the single-GEMV arm stays vl1 (at K=17408 the fixed vl1 is already
    /// roofline-bound). Preferred when linked and ATLAS_GEMV_VL2 != 0.
    dp4a_dual_batch8_dyn_vl2_k: KernelHandle,
    /// Narrow `w4a16_gemv_batch{M}` family (M=4..8) for the K=4 verify FFN and
    /// the K=5..8 chain verify. SSOT for the M -> tier decision; individual
    /// tiers are 0-handles when the target did not load them.
    w4a16_batchm: W4a16BatchmTiers,
    w4a16_gemm: KernelHandle,
    // 128x128 2-stage cp.async pipelined w4a16 GEMM — the fast prefill kernel
    // attention/SSM already use. The base `w4a16_gemm` (M64xN64) only hits
    // ~10 TFLOPS at M=8k and was the flat ~155 tok/s dense-FFN prefill
    // bottleneck on Qwen3.6-27B. KernelHandle(0) on miss → scalar-tile fallback.
    w4a16_gemm_t_m128_k: KernelHandle,
    /// Small-M row-GEMV (`ATLAS_FFN_ROWGEMV=1`); handles 0 off strix-hip.
    w4a16_rowgemv: super::ops::RowGemvKernels,
    w4a16_gemm_t_m128_k16_k: KernelHandle,
    // v2: 8-warp (256-thread) variant of t_m128 — parallel chunk MMAs, 3 CTAs/SM.
    // Preferred over t_m128 for dense-FFN prefill when present. KernelHandle(0) → use t_m128.
    w4a16_gemm_t_m128_v2_k: KernelHandle,
    // LOSSLESS BF16 variant of t_m128: same 128x128 cp.async tiling, but FP4→BF16
    // dequant + BF16 m16n8k16 MMA (FP32 accum) instead of the FP8-E4M3 crush the
    // default NVIDIA t_m128 uses. The FP8 path perturbs generation (measured
    // length-truncations / accuracy risk on Qwen3.6-27B); this kernel keeps prefill
    // outputs bit-for-bit vs the base `w4a16_gemm`. OPT-IN only, gated by
    // ATLAS_BF16_TC_PREFILL (default off → dispatch unchanged). KernelHandle(0) on miss.
    w4a16_gemm_t_m128_bf16_k: KernelHandle,
    // v2 of the LOSSLESS BF16 128x128 prefill kernel: same MMA instruction order
    // (so BIT-IDENTICAL to bf16_k, proven by w4a16_bf16_v2_microtest) but a
    // smaller A-tile smem pad lifts occupancy from 2→3 CTAs/SM (~+50% resident
    // warps), giving a measured ~3-8% faster prefill GEMM on this latency-bound
    // kernel. Preferred over bf16_k when present. KernelHandle(0) on miss → bf16_k.
    w4a16_gemm_t_m128_bf16_v2_k: KernelHandle,
    // FP8 M64 prefill (w4a16_gemm_t): m16n8k32 e4m3 MMA + M_TILE=64. Packed 1-byte
    // operands cut shared-memory load instructions ~4x (the v2 BF16 path is
    // smem-bandwidth-bound, L1/TEX 90% per ncu), and M64's lower register pressure
    // lifts occupancy → measured ~44 TFLOP/s vs ~30 for v2 (~1.47x prefill) on dgx1.
    // LOSSY (FP8 E4M3, cosine ~0.9997) — OPT-IN via ATLAS_FP8_M64_PREFILL, gated on
    // quality. KernelHandle(0) on miss → dispatch unchanged.
    w4a16_gemm_t_k: KernelHandle,
    // int8 W4A8 prefill (ATLAS_INT8_PREFILL): the validated requant→faith2
    // pipeline (cosine 0.999978). `int8_gemm_faith2` is an int8×int8 MMA with
    // per-32 block scales, so BOTH operands must be int8 — unlike the FP8 path
    // (mixed BF16×FP8). At first int8 prefill we requant the NVFP4 gate/up/down
    // weights to int8 once (`requant_w_nvfp4_int8`, cached in the OnceLocks
    // below) and requant the BF16 activations every call (`requant_a_bf16_int8`,
    // into `int8_a_scratch`). KernelHandle(0) on miss → arm never taken.
    int8_faith2_k: KernelHandle,
    // faith5: int32 per-sb accumulation (breaks the MMA→scale dependency chain).
    // Opt-in via ATLAS_INT8_FAITH5=1 (replaces faith2 for int8 prefill GEMMs).
    int8_faith5_k: KernelHandle,
    requant_w_int8_k: KernelHandle,
    requant_a_int8_k: KernelHandle,
    // Lazily-built, process-lifetime int8 weight copies (one per projection),
    // requanted from `self.weights.{gate,up,down}_proj`. Only ever touched when
    // ATLAS_INT8_PREFILL is set → default-off path is byte-identical.
    int8_gate: std::sync::OnceLock<Int8Weight>,
    int8_up: std::sync::OnceLock<Int8Weight>,
    int8_down: std::sync::OnceLock<Int8Weight>,
    // Activation-requant scratch for the int8/NVFP4/Q4_K prefill GEMMs is now
    // shared, arena-owned (BufferArena::ffn_act_{q8,a,scale}), sized once for
    // max_batch_tokens × max(h, inter) — no per-layer allocation.
    // W4A4 native-FP4 prefill (ATLAS_FP4_PREFILL): NVFP4 weights consumed directly
    // (no requant), BF16 activations quantized to NVFP4 each call into ffn_act_a/scale.
    // KernelHandle(0) on miss → arm never taken (default-off byte-identical).
    w4a4_gemm_k: KernelHandle,
    // M-fast W4A4 schedule keeps weight panels resident in L2 across the
    // 128-token M tiles. Prefer it for long prefills when the target ships it.
    w4a4_gemm_mfast_k: KernelHandle,
    quantize_nvfp4_k: KernelHandle,
    // Q4_K MMQ prefill (ATLAS_FFN_MMQ): vendored llama Q4_K W4A8 GEMM. Weights
    // materialized NVFP4→bf16→Q4_K once (lazy, cached in the OnceLocks); activations
    // quantized to q8_1_mmq each call into ffn_act_q8. KernelHandle(0) → arm skipped.
    q4k_mmq_nc_k: KernelHandle,
    q4k_mmq_wc_k: KernelHandle,
    q4k_quant_act_k: KernelHandle,
    q4k_quant_w_k: KernelHandle,
    dequant_nvfp4_bf16_k: KernelHandle,
    q4k_gate: std::sync::OnceLock<Q4kWeight>,
    q4k_up: std::sync::OnceLock<Q4kWeight>,
    q4k_down: std::sync::OnceLock<Q4kWeight>,
    // NVFP4 W4A4 MMQ prefill (ATLAS_FFN_NVFP4_MMQ): vendored llama Blackwell block-scale
    // FP4 MMA (80 TFLOP/s vs t_m128 ~51 on GB10). Gate/up weights repacked ONCE at load
    // (raw bit shuffle, checkpoint layout → block_nvfp4, zero requantization); activations
    // quantized per call into the shared ffn_act_q8 scratch; the per-tensor scale2 is
    // folded in the scaled SiLU-mul. KernelHandle(0) → arm skipped.
    nvfp4_mmq_nc_k: KernelHandle,
    nvfp4_mmq_wc_k: KernelHandle,
    /// M-sized MMQ tiles for DECODE. The 128 tile issues MMAs for all 128 columns
    /// regardless of m, so at m=16 it discards 112 of them; these size the tile to
    /// the batch. try_kernel: 0-handle -> dispatch keeps the 128 tile.
    nvfp4_mmq16_nc_k: KernelHandle,
    nvfp4_mmq16_wc_k: KernelHandle,
    nvfp4_mmq32_nc_k: KernelHandle,
    nvfp4_mmq32_wc_k: KernelHandle,
    nvfp4_mmq64_nc_k: KernelHandle,
    nvfp4_mmq64_wc_k: KernelHandle,
    nvfp4_quant_act_k: KernelHandle,
    nvfp4_repack_k: KernelHandle,
    nvfp4_silu_scaled_k: KernelHandle,
    nvfp4_silu_quant_k: KernelHandle,
    nvfp4_scale_k: KernelHandle,
    fp4mmq_gate: std::sync::OnceLock<Fp4MmqWeight>,
    fp4mmq_up: std::sync::OnceLock<Fp4MmqWeight>,
    fp4mmq_down: std::sync::OnceLock<Fp4MmqWeight>,
    // Small-M (DFlash verify M=17) routing companion to `w4a16_gemm_t_k`
    // (declared above): deep-K variant. w4a16_m17_bench: `w4a16_gemm_t_k64`
    // wins deep-K down_proj (554 vs 810us at K=17408); the M64-tile
    // `w4a16_gemm_t` beats M128 tiles at M<=64 (283 vs 324us on gate/up).
    // KernelHandle(0) → m128 dispatch.
    w4a16_gemm_t_k64_k: KernelHandle,
    /// SiLU(gate)*up or GELU(gate)*up depending on activation.
    act_mul: KernelHandle,
    /// Multi-row passes on W4A4 at the checkpoint's input scales (`enable_w4a4_rows`).
    w4a4_rows: Option<w4a4_rows::W4a4Rows>,
    /// TP-sharded dense FFN's local intermediate width. `Some(n)`: the
    /// loader installed gate/up column-parallel and down row-parallel on
    /// `intermediate_size / tp_world_size`, so every row path runs on `n`
    /// and each public entry all-reduces its `[rows, hidden]` output.
    /// `None`: ordinary full-width FFN (untouched).
    local_inter: Option<u32>,
    /// BF16 dense MLP weights — when `Some`, all forward paths use the
    /// `dense_gemv_bf16` / `dense_gemm_bf16` kernels instead of w4a16
    /// NVFP4. Falls back to the NVFP4 weights when `None`. Set via
    /// `set_bf16_weights`. Used by Gemma-4 dense to avoid the structural
    /// NVFP4 attention drift on greedy code generation (the fib test's
    /// broken-indentation pattern).
    bf16_weights: Option<DenseFfnWeightsBf16>,
    prefill_bf16_weights: Option<DenseFfnWeightsBf16>,
    dense_gemv_bf16_k: KernelHandle,
    dense_gemv_bf16_batch2_k: KernelHandle,
    dense_gemm_bf16_k: KernelHandle,
    // Pipelined tensor-core BF16 GEMM (same `gemm` module as the scalar
    // `dense_gemm_bf16`). Preferred by the BF16 prefill arm when present —
    // same convention as `ops::dense_gemm_prefill`. KernelHandle(0) on miss.
    dense_gemm_pipelined_k: KernelHandle,
    // Tensor-core BF16 GEMM (m16n8k16 MMA) for the dense-FFN PREFILL path.
    // The scalar `dense_gemm_bf16` is ~10x too slow on long prefills (it was
    // the flat ~155 tok/s prefill bottleneck on Qwen3.6-27B dense NVFP4).
    // KernelHandle(0) on miss → forward_prefill falls back to the scalar path.
    // Decode (gemv, M=1) is untouched, so TPOT is unaffected.
    dense_gemm_tc_k: KernelHandle,
    /// Native FP8 dense MLP weights — when `Some`, decode/prefill dispatch the
    /// block-scaled FP8 kernels (`w8a16_gemv` / `w8a16_gemm`) instead of w4a16
    /// NVFP4. Set via `set_fp8_weights` for native FP8 checkpoints (Qwythos /
    /// Ornith-FP8). Spec-decode batched paths fall back to dequant — dense
    /// qwen3_5 has no MTP, so they're never reached.
    fp8_weights: Option<DenseFfnWeightsFp8>,
    w8a16_gemv_k: KernelHandle,
    w8a16_gemm_k: KernelHandle,
    // Fused FP8 decode GEMVs (gate+up in one launch / silu+down in one launch),
    // mirroring the NVFP4 w4a16_gemv_dual / w4a16_gemv_silu_input. KernelHandle(0)
    // on miss → fall back to the 3-launch w8a16_gemv path. Module = .cu file stem.
    w8a16_gemv_dual_k: KernelHandle,
    w8a16_gemv_silu_input_k: KernelHandle,
    // Fast transposed FP8 prefill GEMM (128x128 / 8-warp / two-level FP32 fold).
    // Preferred over w8a16_gemm when a transposed FP8 weight copy is present.
    // KernelHandle(0) → fall back to non-transposed w8a16_gemm.
    w8a16_gemm_t_m128_k: KernelHandle,
    /// v0 LoRA overlay for gate/up/down. `set_lora_weights` REJECTS layers
    /// where `fp8_weights` or `bf16_weights` are installed (v0 supports the
    /// NVFP4 dispatch path only — the FP8/BF16 decode branches early-return
    /// before the NVFP4 tail where the deltas will land; holo is NVFP4 so
    /// it is unaffected). M0: stored only — compute reads land in M1.
    #[allow(dead_code)]
    lora: Option<ops::lora_delta::LoraFfnWeights>,
    /// The checkpoint's MXFP8 projections (`ATLAS_GLM_FP4L_DENSE_MXFP8`,
    /// `dense_ffn_native.rs`): when set, every row runs on them.
    native: Option<DenseNative>,

    /// Native keep-packed ternary Q2_0 dense MLP weights (`ATLAS_GGUF_NATIVE_Q2`).
    /// When installed via `set_q2_weights`, decode dispatches `q2_0_gemv_vec`
    /// (BF16 activation × packed 2-bit weight, dequant-in-dot-product) — the
    /// weights stay 2-bit resident (no NVFP4 requant). Highest-priority forward
    /// branch. Prefill/batched paths for packed-Q2 are a deferred (Tier-2) phase
    /// and currently bail — dense qwen35 has no MTP so k2/k3 are never reached.
    q2_weights: Option<DenseFfnWeightsQ2>,
    q2_0_gemv_k: KernelHandle,
    // Batched (M=1..8) packed-Q2 decode GEMV handle. The kernel + wrapper are
    // built and validated (CPU math test), but the batched-decode call site
    // (spec-decode verify rows) is deferred to the same Tier-2 phase as prefill;
    // dense qwen35 has no MTP so no batched decode reaches the FFN today.
    #[allow(dead_code)]
    q2_0_gemv_batchm_k: KernelHandle,
    // Load-time packed-Q2 → BF16 dequant kernel (`dequant_gguf_bf16` module).
    // Used by packed-Q2 PREFILL: dequant each proj into a TRANSIENT BF16 scratch
    // buffer, run the normal BF16 GEMM, free the scratch — the resident weight
    // stays 2-bit. Decode uses the native `q2_0_gemv` (no dequant). Tier-1 path.
    dequant_q2_0_gn_k: KernelHandle,
    // Native Q2_0 MMQ prefill (Tier-2, `ATLAS_GGUF_NATIVE_Q2_MMQ=1`): keeps the
    // 2-bit weight packed and runs a tensor-core int8 MMA (dequant-in-register)
    // against a q8_1 activation — no BF16 weight scratch, no dequant tax, no race.
    // The q8_1 activation quantizer is SHARED with Q4_K (`q4k_quant_act_k`).
    // KernelHandle(0) when absent → falls back to the transient-dequant path.
    q2_0_mmq_nc_k: KernelHandle,
    q2_0_mmq_wc_k: KernelHandle,
    /// NVFP4 prefill on BF16 tensor cores (`dense_ffn_prefill_bf16mma.rs`).
    bf16mma: ops::DenseBf16mma,
}

/// Whether the NVFP4 W4A4 MMQ prefill arm (`atlas_nvfp4_mmq*` + the FP4
/// activation quantizer) runs for this layer. **OPT-IN** —
/// `ATLAS_FFN_NVFP4_MMQ=1` — since job 369 (Qwen3.8-27B NVFP4, GB10): the
/// FP4-activation path is measurably worse on quality — 8x12k perplexity
/// −0.76 % (first 2k) / −0.45 % (rest) for W4A16, chunk-boundary drift
/// token-0 max|Δlogprob| median 1.9 / max 12.2 nats vs 8/8 identical under
/// W4A16 — for a ~7 % TTFT win on a 10k cold prefill. W4A16 (BF16
/// activations) is the default again.
///
/// The retired kill-switch `ATLAS_NO_FFN_NVFP4_MMQ` is now inert: the arm it
/// suppressed is already off. It is still read once per site to WARN on
/// stale recipes rather than silently ignoring a flag that used to matter.
pub(crate) fn fp4mmq_prefill_decision(env: Option<&str>, handles_ok: bool, silu: bool) -> bool {
    handles_ok && silu && env == Some("1")
}

/// Warn once (per the caller's once-latch) that `ATLAS_NO_FFN_NVFP4_MMQ` is
/// deprecated. Called from both the forward path (`ctx.stats.once`) and the
/// load-time finalize (`gpu.op_cache().once`).
fn deprecated_no_ffn_nvfp4_mmq_message() -> &'static str {
    "ATLAS_NO_FFN_NVFP4_MMQ is deprecated: the NVFP4 W4A4 MMQ prefill arm is now \
     opt-in (ATLAS_FFN_NVFP4_MMQ=1), so the kill switch is a no-op. Remove it \
     from your recipe."
}

/// M-sized MMQ tiles: **ON by default**, disabled by `ATLAS_NO_MMQ_SMALL_TILE=1`.
/// Strict `== "1"` on an `ATLAS_NO_*` name — presence flags here are enabled by `=0`.
fn mmq_small_tile_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_NO_MMQ_SMALL_TILE").as_deref() != Ok("1"))
}

/// The m=64 MMQ tile: **ON by default**, disabled by `ATLAS_NO_MMQ_TILE64=1`. Separate
/// from `ATLAS_NO_MMQ_SMALL_TILE` so this arm can be A/B'd without also reverting the
/// already-shipped 16/32 tiles. Strict `== "1"`, matching the sibling above.
fn mmq_tile64_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_NO_MMQ_TILE64").as_deref() != Ok("1"))
}
impl DenseFfnLayer {
    /// `model_type` gates the optional `w4a16_gemv_tc*` tier probes (GLM
    /// series only) inside `W4a16BatchmTiers::resolve`.
    pub fn new(weights: DenseFfnWeights, gpu: &dyn GpuBackend, model_type: &str) -> Result<Self> {
        Self::new_with_activation(weights, FfnActivation::SiLU, gpu, model_type)
    }

    pub fn new_with_activation(
        weights: DenseFfnWeights,
        activation: FfnActivation,
        gpu: &dyn GpuBackend,
        model_type: &str,
    ) -> Result<Self> {
        let act_mul = match activation {
            FfnActivation::SiLU => gpu.kernel("moe_silu_mul", "moe_silu_mul")?,
            FfnActivation::GeLU => gpu.kernel("gelu", "gelu_mul")?,
        };
        // BF16 path kernels — optional (only loaded if available; gemma4
        // is the only consumer today). `try_kernel` returns
        // `KernelHandle(0)` on miss so we don't break NVFP4-only models
        // that were built without these kernels. Module names per
        // `kernels/gb10/{target}/nvfp4/KERNEL.toml`:
        //   `dense_gemv_bf16 = "gemv"`, `dense_gemm_bf16 = "gemm"`.
        let dense_gemv_bf16_k = super::try_kernel(gpu, "gemv", "dense_gemv_bf16");
        let dense_gemv_bf16_batch2_k =
            super::try_kernel(gpu, "dense_gemv_bf16_batch2", "dense_gemv_bf16_batch2");
        let dense_gemm_bf16_k = super::try_kernel(gpu, "gemm", "dense_gemm_bf16");
        let dense_gemm_tc_k = super::try_kernel(gpu, "gemm_tc", "dense_gemm_tc");
        // Same module as the scalar `dense_gemm_bf16`; preferred by the BF16
        // prefill arm when present (the same convention `ops::dense_gemm_prefill`
        // applies for attention/SSM). The HIP port is CPU-oracle-validated at
        // prefill shapes; see `dense_gemm_bf16_oracle`.
        let dense_gemm_pipelined_k = super::try_kernel(gpu, "gemm", "dense_gemm_bf16_pipelined");

        let layer = Self {
            weights,
            activation,
            w4a16_gemv: gpu.kernel("w4a16_gemv", "w4a16_gemv")?,
            w4a16_gemv_sw: super::try_kernel(gpu, "w4a16_gemv", "w4a16_gemv_sw"),
            w4a16_gemv_dual: gpu.kernel("w4a16_gemv_fused", "w4a16_gemv_dual")?,
            w4a16_gemv_silu_input: gpu.kernel("w4a16_gemv_fused", "w4a16_gemv_silu_input")?,
            w4a16_gemv_dual_sw: super::try_kernel(gpu, "w4a16_gemv_fused", "w4a16_gemv_dual_sw"),
            w4a16_gemv_silu_input_sw: super::try_kernel(
                gpu,
                "w4a16_gemv_fused",
                "w4a16_gemv_silu_input_sw",
            ),
            w4a16_gemv_dual_batch2: gpu.kernel("w4a16_gemv", "w4a16_gemv_dual_batch2")?,
            w4a16_gemv_dual_batch3: gpu.kernel("w4a16_gemv", "w4a16_gemv_dual_batch3")?,
            w4a16_gemv_batch2: gpu.kernel("w4a16_gemv", "w4a16_gemv_batch2")?,
            w4a16_gemv_batch3: gpu.kernel("w4a16_gemv", "w4a16_gemv_batch3")?,
            w4a16_gemv_batch16: super::try_kernel(gpu, "w4a16_gemv", "w4a16_gemv_batch16"),
            dp4a_quant_k: super::try_kernel_gated(
                cfg!(atlas_scale),
                gpu,
                "w4a16_gemv_dp4a",
                "quantize_act_int8_g16",
            ),
            dp4a_silu_quant_k: super::try_kernel_gated(
                cfg!(atlas_scale),
                gpu,
                "w4a16_gemv_dp4a",
                "silu_mul_quant_int8_g16",
            ),
            dp4a_gemv_k: super::try_kernel_gated(
                cfg!(atlas_scale),
                gpu,
                "w4a16_gemv_dp4a",
                "w4a16_gemv_dp4a",
            ),
            dp4a_quant_batch4_k: super::try_kernel_gated(
                cfg!(atlas_scale),
                gpu,
                "w4a16_gemv_dp4a",
                "quantize_act_int8_g16_batch4_d4",
            ),
            dp4a_gemv_batch4_k: super::try_kernel_gated(
                cfg!(atlas_scale),
                gpu,
                "w4a16_gemv_dp4a",
                "w4a16_gemv_dp4a_batch4_d4",
            ),
            dp4a_dual_batch4_k: super::try_kernel_gated(
                cfg!(atlas_scale),
                gpu,
                "w4a16_gemv_dp4a",
                "w4a16_gemv_dp4a_dual_batch4_d4",
            ),
            dp4a_gemv_batch4_dyn_k: super::try_kernel_gated(
                cfg!(atlas_scale),
                gpu,
                "w4a16_gemv_dp4a",
                "w4a16_gemv_dp4a_batch4_d4_dyn",
            ),
            dp4a_dual_batch4_dyn_k: super::try_kernel_gated(
                cfg!(atlas_scale),
                gpu,
                "w4a16_gemv_dp4a",
                "w4a16_gemv_dp4a_dual_batch4_d4_dyn",
            ),
            dp4a_gemv_batch8_k: super::try_kernel_gated(
                cfg!(atlas_scale),
                gpu,
                "w4a16_gemv_dp4a",
                "w4a16_gemv_dp4a_batch8_d4",
            ),
            dp4a_dual_batch8_k: super::try_kernel_gated(
                cfg!(atlas_scale),
                gpu,
                "w4a16_gemv_dp4a",
                "w4a16_gemv_dp4a_dual_batch8_d4",
            ),
            dp4a_gemv_batch8_dyn_k: super::try_kernel_gated(
                cfg!(atlas_scale),
                gpu,
                "w4a16_gemv_dp4a",
                "w4a16_gemv_dp4a_batch8_d4_dyn",
            ),
            dp4a_dual_batch8_dyn_k: super::try_kernel_gated(
                cfg!(atlas_scale),
                gpu,
                "w4a16_gemv_dp4a",
                "w4a16_gemv_dp4a_dual_batch8_d4_dyn",
            ),

            dp4a_dual_batch8_dyn_vl2_k: super::try_kernel_gated(
                cfg!(atlas_scale),
                gpu,
                "w4a16_gemv_dp4a",
                "w4a16_gemv_dp4a_dual_batch8_d4_dyn_vl2",
            ),
            w4a16_batchm: W4a16BatchmTiers::resolve(gpu, model_type == "glm5_next"),
            w4a16_gemm: gpu.kernel("w4a16", "w4a16_gemm")?,
            w4a16_gemm_t_m128_k: super::ops::w4a16_m128_kernel(gpu),
            w4a16_rowgemv: super::ops::RowGemvKernels::resolve(gpu)?,
            w4a16_gemm_t_m128_k16_k: super::try_kernel(gpu, "w4a16", "w4a16_gemm_t_m128_k16"),
            w4a16_gemm_t_m128_v2_k: super::w4a16_v2_kernel(gpu),
            w4a16_gemm_t_m128_bf16_k: super::try_kernel(gpu, "w4a16", "w4a16_gemm_t_m128_bf16"),
            w4a16_gemm_t_m128_bf16_v2_k: super::try_kernel(
                gpu,
                "w4a16",
                "w4a16_gemm_t_m128_bf16_v2",
            ),
            w4a16_gemm_t_k: super::tgemm_kernel(gpu),
            int8_faith2_k: super::try_kernel(gpu, "w4a16", "int8_gemm_faith2"),
            int8_faith5_k: super::try_kernel(gpu, "w4a16", "int8_gemm_i32acc"),
            requant_w_int8_k: super::try_kernel(gpu, "w4a16", "requant_w_nvfp4_int8"),
            requant_a_int8_k: super::try_kernel(gpu, "w4a16", "requant_a_bf16_int8"),
            int8_gate: std::sync::OnceLock::new(),
            int8_up: std::sync::OnceLock::new(),
            int8_down: std::sync::OnceLock::new(),
            w4a4_gemm_k: super::try_kernel(gpu, "w4a4", "w4a4_gemm"),
            w4a4_gemm_mfast_k: super::try_kernel(gpu, "w4a4", "w4a4_gemm_mfast"),
            quantize_nvfp4_k: super::try_kernel(gpu, "quantize_nvfp4", "quantize_bf16_to_nvfp4"),
            q4k_mmq_nc_k: super::try_kernel(gpu, "q4k_mmq", "atlas_q4k_mmq128_nc"),
            q4k_mmq_wc_k: super::try_kernel(gpu, "q4k_mmq", "atlas_q4k_mmq128_wc"),
            q4k_quant_act_k: super::try_kernel(gpu, "q4k_mmq", "atlas_q8_1_quantize_ds4_bf16"),
            q4k_quant_w_k: super::try_kernel(gpu, "q4k_quantize", "q4k_quantize"),
            dequant_nvfp4_bf16_k: super::try_kernel(
                gpu,
                "dequant_nvfp4_bf16",
                "dequant_nvfp4_to_bf16",
            ),
            q4k_gate: std::sync::OnceLock::new(),
            q4k_up: std::sync::OnceLock::new(),
            q4k_down: std::sync::OnceLock::new(),
            nvfp4_mmq_nc_k: super::try_kernel(gpu, "nvfp4_mmq", "atlas_nvfp4_mmq128_nc"),
            nvfp4_mmq_wc_k: super::try_kernel(gpu, "nvfp4_mmq", "atlas_nvfp4_mmq128_wc"),
            nvfp4_mmq16_nc_k: super::try_kernel(gpu, "nvfp4_mmq", "atlas_nvfp4_mmq16_nc"),
            nvfp4_mmq16_wc_k: super::try_kernel(gpu, "nvfp4_mmq", "atlas_nvfp4_mmq16_wc"),
            nvfp4_mmq32_nc_k: super::try_kernel(gpu, "nvfp4_mmq", "atlas_nvfp4_mmq32_nc"),
            nvfp4_mmq32_wc_k: super::try_kernel(gpu, "nvfp4_mmq", "atlas_nvfp4_mmq32_wc"),
            nvfp4_mmq64_nc_k: super::try_kernel(gpu, "nvfp4_mmq", "atlas_nvfp4_mmq64_nc"),
            nvfp4_mmq64_wc_k: super::try_kernel(gpu, "nvfp4_mmq", "atlas_nvfp4_mmq64_wc"),
            nvfp4_quant_act_k: super::try_kernel(gpu, "nvfp4_mmq", "atlas_nvfp4_quantize_bf16"),
            nvfp4_repack_k: super::try_kernel(gpu, "nvfp4_mmq", "atlas_nvfp4_repack"),
            nvfp4_silu_scaled_k: super::try_kernel(gpu, "nvfp4_mmq", "atlas_nvfp4_silu_mul_scaled"),
            nvfp4_silu_quant_k: super::try_kernel(gpu, "nvfp4_mmq", "atlas_nvfp4_silu_mul_quant"),
            nvfp4_scale_k: super::try_kernel(gpu, "nvfp4_mmq", "atlas_nvfp4_scale_bf16"),
            fp4mmq_gate: std::sync::OnceLock::new(),
            fp4mmq_up: std::sync::OnceLock::new(),
            fp4mmq_down: std::sync::OnceLock::new(),
            w4a16_gemm_t_k64_k: super::k64_kernel(gpu).unwrap_or(KernelHandle(0)),
            act_mul,
            w4a4_rows: None,
            local_inter: None,
            bf16_weights: None,
            prefill_bf16_weights: None,
            dense_gemv_bf16_k,
            dense_gemv_bf16_batch2_k,
            dense_gemm_bf16_k,
            dense_gemm_pipelined_k,
            dense_gemm_tc_k,
            fp8_weights: None,
            w8a16_gemv_k: super::try_kernel(gpu, "w8a16_gemv", "w8a16_gemv"),
            w8a16_gemm_k: super::try_kernel(gpu, "w8a16_gemm", "w8a16_gemm"),
            w8a16_gemv_dual_k: super::try_kernel(gpu, "w8a16_gemv_fused", "w8a16_gemv_dual"),
            w8a16_gemv_silu_input_k: super::try_kernel(
                gpu,
                "w8a16_gemv_fused",
                "w8a16_gemv_silu_input",
            ),
            w8a16_gemm_t_m128_k: super::try_kernel(gpu, "w8a16_gemm_t_m128", "w8a16_gemm_t_m128"),
            lora: None,
            native: None,
            q2_weights: None,
            // Winner of the decode-GEMV bench: candidate B (vectorized code loads
            // + smem A-stage, 1 warp/row × 8 rows/CTA). ~268 GB/s (98% of the
            // 273 GB/s LPDDR5X peak) at gate/up M=1 — 9.5× the original
            // whole-block-strided `q2_0_gemv`. Same `(code-1)*d` FP32 numerics.
            q2_0_gemv_k: super::try_kernel(gpu, "q2_0_gemv_vec", "q2_0_gemv_vec"),
            q2_0_gemv_batchm_k: super::try_kernel(gpu, "q2_0_gemv_vec", "q2_0_gemv_vec_batchm"),
            dequant_q2_0_gn_k: super::try_kernel(
                gpu,
                "dequant_gguf_bf16",
                "dequant_q2_0_gn_to_bf16",
            ),
            // Resolved by `set_q2_weights`, never here: q2_0_mmq ships only
            // in GGUF-serving targets, and an unconditional probe fails the
            // boot audit on every dense-FFN model that never installs
            // packed-Q2 weights.
            q2_0_mmq_nc_k: KernelHandle(0),
            q2_0_mmq_wc_k: KernelHandle(0),
            bf16mma: ops::DenseBf16mma::load(gpu),
        };
        Ok(layer)
    }

    /// Load-time finalize for the Q4_K MMQ prefill path (`ATLAS_FFN_MMQ`). MUST run at
    /// load, BEFORE the KV cache is sized, so the net FFN footprint is correct when the KV
    /// cache claims free memory. Order is critical: (1) eagerly materialize the Q4_K weights
    /// (+9.63 GB) so they are accounted for now rather than lazily on first prefill (which
    /// would over-subscribe AFTER the KV cache already grabbed the freed `_t` space → decode
    /// OOM-throttle); (2) free the transposed `_proj_t` copies (−9.63 GB, dead under Q4_K
    /// prefill — only the unreachable `Some(wt)` arms read them). Net FFN = baseline; decode
    /// untouched (NVFP4 gemv on the non-`_t` copies). No-op unless Q4_K is active.
    pub fn finalize_q4k_load(
        &mut self,
        gpu: &dyn GpuBackend,
        h: u32,
        inter: u32,
        stream: u64,
    ) -> Result<()> {
        // Packed-Q2 (ATLAS_GGUF_NATIVE_Q2) FFN keeps its NVFP4 source weights
        // NULL — the Q4_K prefill copy is built by dequant-ing those (NULL) NVFP4
        // blocks, so running it here is a null-ptr kernel launch (CUDA 700).
        // Packed-Q2 has its own prefill path (transient dequant), so skip.
        if self.q2_weights.is_some() {
            return Ok(());
        }
        let q4k_active = self.q4k_mmq_nc_k.0 != 0
            && self.q4k_quant_act_k.0 != 0
            && self.q4k_quant_w_k.0 != 0
            && self.dequant_nvfp4_bf16_k.0 != 0
            && env_present_once!("ATLAS_FFN_MMQ");
        if !q4k_active {
            return Ok(());
        }
        // (1) eagerly materialize the prefill weights BEFORE freeing `_t`, so the KV cache
        // (sized after load) can't claim the freed space before the weights exist.
        // gate/up: Q4_K (N=inter,K=h). down: HYBRID → int8 faith2 (N=h,K=inter) for accuracy,
        // else Q4_K. ensure_int8_weight reads the non-`_t` NVFP4 down_proj (kept for decode gemv).
        self.ensure_q4k_weight(
            &self.q4k_gate,
            gpu,
            &self.weights.gate_proj,
            inter,
            h,
            stream,
        )?;
        self.ensure_q4k_weight(&self.q4k_up, gpu, &self.weights.up_proj, inter, h, stream)?;
        let down_faith2 = self.int8_faith2_k.0 != 0
            && self.requant_a_int8_k.0 != 0
            && !env_present_once!("ATLAS_FFN_MMQ_DOWN_Q4K");
        if down_faith2 {
            self.ensure_int8_weight(
                &self.int8_down,
                gpu,
                &self.weights.down_proj,
                h,
                inter,
                stream,
            )?;
        } else {
            self.ensure_q4k_weight(
                &self.q4k_down,
                gpu,
                &self.weights.down_proj,
                h,
                inter,
                stream,
            )?;
        }
        gpu.synchronize(stream)?;
        // (2) free the dead transposed copies
        let mut freed = 0usize;
        for wt in [
            &mut self.weights.gate_proj_t,
            &mut self.weights.up_proj_t,
            &mut self.weights.down_proj_t,
        ] {
            if let Some(w) = wt.as_ref()
                && !w.weight.is_null()
            {
                gpu.free(w.weight)?;
                gpu.free(w.weight_scale)?;
                freed += 1;
            }
            *wt = None;
        }
        if freed > 0 {
            // Log-once latch (see `atlas_core::scope`). It holds no model-derived
            // value — the message is rebuilt from the arguments every call — so a
            // stale entry cannot produce a wrong answer, only a suppressed duplicate
            // line after a model swap. Scoping it would thread a logging concern
            // through the call path to prevent one repeated INFO line.
            // Latched on the BACKEND (`OpCache::once`), which exists by load
            // time: `finalize_q4k_load` takes the `gpu` it is loading onto. A
            // static meant only the first model in the process reported the
            // decision.
            if gpu.op_cache().once("log:ffn_mmq_freed_twins") {
                tracing::info!(
                    "[atlas] ATLAS_FFN_MMQ: freed transposed FFN `_t` copies (dead under Q4_K prefill) — Q4_K weights net to ~0 vs NVFP4 baseline"
                );
            }
        }
        Ok(())
    }

    /// Eagerly materialize the block_nvfp4 gate/up copies for the `ATLAS_FFN_NVFP4_MMQ`
    /// W4A4 prefill arm at LOAD time (before KV sizing), then free the now-dead gate/up
    /// transposed `_t` copies so net FFN footprint stays at the NVFP4 baseline. Down is
    /// untouched (hybrid: it stays on the default t_m128 path for accuracy → keeps its
    /// `_t` copy). No-op unless the env + kernels are present.
    pub fn finalize_nvfp4_mmq_load(
        &mut self,
        gpu: &dyn GpuBackend,
        h: u32,
        inter: u32,
        stream: u64,
    ) -> Result<()> {
        // Packed-Q2 (ATLAS_GGUF_NATIVE_Q2) FFN keeps its NVFP4 source weights
        // NULL. The W4A4-MMQ finalize (opt-in via ATLAS_FFN_NVFP4_MMQ=1)
        // repacks the NVFP4 gate/up — over NULL pointers that's a
        // CUDA-700 illegal access. Packed-Q2 uses its own decode/prefill path.
        if self.q2_weights.is_some() {
            return Ok(());
        }
        // The same resolved flag the forward arm uses (plus repack_k, needed
        // only here): the `_t` frees below run only when the FP4-MMQ prefill
        // path is actually enabled, so a default boot keeps the transposed
        // copies the W4A16 prefill kernels need.
        let active = fp4mmq_prefill_decision(
            std::env::var("ATLAS_FFN_NVFP4_MMQ").ok().as_deref(),
            self.nvfp4_mmq_nc_k.0 != 0
                && self.nvfp4_quant_act_k.0 != 0
                && self.nvfp4_repack_k.0 != 0
                && self.nvfp4_silu_scaled_k.0 != 0,
            matches!(self.activation, FfnActivation::SiLU),
        );
        if !active {
            if env_present_once!("ATLAS_NO_FFN_NVFP4_MMQ")
                && gpu.op_cache().once("log:ffn_no_nvfp4_mmq_deprecated")
            {
                tracing::warn!("{}", deprecated_no_ffn_nvfp4_mmq_message());
            }
            return Ok(());
        }
        self.ensure_nvfp4_mmq_weight(
            &self.fp4mmq_gate,
            gpu,
            &self.weights.gate_proj,
            inter,
            h,
            stream,
        )?;
        self.ensure_nvfp4_mmq_weight(
            &self.fp4mmq_up,
            gpu,
            &self.weights.up_proj,
            inter,
            h,
            stream,
        )?;
        let down_mmq = !env_present_once!("ATLAS_NO_FFN_NVFP4_MMQ_DOWN");
        if down_mmq {
            self.ensure_nvfp4_mmq_weight(
                &self.fp4mmq_down,
                gpu,
                &self.weights.down_proj,
                h,
                inter,
                stream,
            )?;
        }
        gpu.synchronize(stream)?;
        // Free the dead transposed copies (prefill for those projections now runs on the
        // MMQ arm; decode reads the non-transposed originals). down_proj_t is freed only
        // when the down A/B gate is on.
        let mut down_t = if down_mmq {
            Some(&mut self.weights.down_proj_t)
        } else {
            None
        };
        let mut freed = 0usize;
        for wt in [&mut self.weights.gate_proj_t, &mut self.weights.up_proj_t]
            .into_iter()
            .chain(down_t.take())
        {
            if let Some(w) = wt.as_ref()
                && !w.weight.is_null()
            {
                gpu.free(w.weight)?;
                gpu.free(w.weight_scale)?;
                freed += 1;
            }
            *wt = None;
        }
        if freed > 0 {
            // Log-once latch (see `atlas_core::scope`). It holds no model-derived
            // value — the message is rebuilt from the arguments every call — so a
            // stale entry cannot produce a wrong answer, only a suppressed duplicate
            // line after a model swap. Scoping it would thread a logging concern
            // through the call path to prevent one repeated INFO line.
            // Latched on the BACKEND (`OpCache::once`), which exists by load
            // time: `finalize_q4k_load` takes the `gpu` it is loading onto. A
            // static meant only the first model in the process reported the
            // decision.
            if gpu.op_cache().once("log:ffn_fp4mmq_freed_twins") {
                tracing::info!(
                    "[atlas] ATLAS_FFN_NVFP4_MMQ: freed gate/up `_t` copies (dead under FP4-MMQ prefill) — block_nvfp4 copies net to ~0 vs NVFP4 baseline"
                );
            }
        }
        Ok(())
    }

    /// Ensure the block_nvfp4 copy of one NVFP4 projection exists (raw repack of the
    /// checkpoint's packed E2M1 `[N, K/2]` + E4M3 `[N, K/16]` scales — zero numerics;
    /// scale2 folded at the SiLU-mul). Cached in `cell` for process lifetime.
    fn ensure_nvfp4_mmq_weight(
        &self,
        cell: &std::sync::OnceLock<Fp4MmqWeight>,
        gpu: &dyn GpuBackend,
        src: &QuantizedWeight,
        n: u32,
        k: u32,
        stream: u64,
    ) -> Result<Fp4MmqWeight> {
        if let Some(w) = cell.get() {
            return Ok(*w);
        }
        let w = gpu.alloc(ops::nvfp4_mmq_weight_bytes(n, k))?;
        ops::nvfp4_mmq_repack(
            gpu,
            self.nvfp4_repack_k,
            src.weight,
            src.weight_scale,
            w,
            n,
            k,
            stream,
        )?;
        let built = Fp4MmqWeight { w };
        if let Err(dup) = cell.set(built) {
            gpu.synchronize(stream)?;
            let _ = gpu.free(dup.w);
        }
        Ok(*cell.get().expect("fp4mmq weight cell set above"))
    }

    /// Install native block-scaled FP8 dense MLP weights. After this call the
    /// forward paths dispatch `w8a16_gemv` (decode) / `w8a16_gemm` (prefill)
    /// instead of w4a16 NVFP4. Caller must ensure those kernels are present in
    /// the target (they are for the qwen3_5/ornith nvfp4 bundle).
    pub fn set_fp8_weights(&mut self, gate: Fp8Weight, up: Fp8Weight, down: Fp8Weight) {
        self.fp8_weights = Some(DenseFfnWeightsFp8 {
            gate_proj: gate,
            up_proj: up,
            down_proj: down,
        });
    }

    /// Install the startup-static LoRA FFN overlay (gate/up/down deltas).
    /// Hard-rejects when FP8/BF16 weight overlays are installed — those
    /// decode branches early-return before the NVFP4 tail where the M1
    /// delta insertions land, so a permissive install would silently skip
    /// deltas. holo is NVFP4, so it is unaffected.
    pub fn set_lora_weights(&mut self, w: ops::lora_delta::LoraFfnWeights) -> Result<()> {
        anyhow::ensure!(
            self.fp8_weights.is_none() && self.bf16_weights.is_none(),
            "LoRA v0 supports only the NVFP4 dense-FFN path (FP8/BF16 weight \
             overlays installed on this layer)"
        );
        self.lora = Some(w);
        Ok(())
    }

    /// Install native keep-packed ternary Q2_0 dense MLP weights. After this
    /// call, decode `forward` dispatches `q2_0_gemv` per projection (weights
    /// stay 2-bit resident, no NVFP4 requant) as the highest-priority path.
    /// Caller must ensure the `q2_0_gemv` kernel is present in the target
    /// (checked at forward time; falls through to a clear error otherwise).
    /// Prefill for packed-Q2 is a deferred phase — see `forward_prefill`.
    pub fn set_q2_weights(
        &mut self,
        gate: PackedQ2Weight,
        up: PackedQ2Weight,
        down: PackedQ2Weight,
        gpu: &dyn GpuBackend,
    ) {
        self.q2_weights = Some(DenseFfnWeightsQ2 {
            gate_proj: gate,
            up_proj: up,
            down_proj: down,
        });
        // Resolved here, not in the constructor: these ship only in
        // GGUF-serving targets and the boot audit fails closed on an
        // unconditional probe everywhere else.
        self.q2_0_mmq_nc_k = super::try_kernel(gpu, "q2_0_mmq", "atlas_q2_0_mmq128_nc");
        self.q2_0_mmq_wc_k = super::try_kernel(gpu, "q2_0_mmq", "atlas_q2_0_mmq128_wc");
    }

    /// Install BF16 dense MLP weights. After this call, the forward paths
    /// dispatch to the BF16 GEMV/GEMM kernels instead of w4a16. The
    /// caller must ensure the BF16 kernels are loaded (see
    /// `dense_gemv_bf16_k` / `dense_gemm_bf16_k` checks). Small-batch
    /// paths reuse `forward_prefill` so they cannot enter NVFP4 kernels
    /// with the null placeholder weights used by BF16-native layers.
    pub fn set_bf16_weights(&mut self, gate: DenseWeight, up: DenseWeight, down: DenseWeight) {
        self.bf16_weights = Some(DenseFfnWeightsBf16 {
            gate_proj: gate,
            up_proj: up,
            down_proj: down,
        });
    }

    /// Ensure the int8 W4A8 copy of one NVFP4 projection weight exists, building
    /// it once via `requant_w_nvfp4_int8` and caching it in `cell`. Reads the
    /// NON-transposed NVFP4 layout (`weight` = packed E2M1 `[N, K/2]`,
    /// `weight_scale` = per-16 E4M3 `[N, K/16]`, `weight_scale_2` = per-tensor
    /// F32) — so it is independent of the `*_proj_t` transposed copies. The
    /// requant launches on `stream`; the subsequent faith2 read is stream-ordered
    /// after it, so no host sync is needed.
    fn ensure_int8_weight(
        &self,
        cell: &std::sync::OnceLock<Int8Weight>,
        gpu: &dyn GpuBackend,
        src: &QuantizedWeight,
        n: u32,
        k: u32,
        stream: u64,
    ) -> Result<Int8Weight> {
        if let Some(w) = cell.get() {
            return Ok(*w);
        }
        let (nn, kk) = (n as usize, k as usize);
        let w_i8 = gpu.alloc(nn * kk)?; // [N, K] int8
        let w_scale = gpu.alloc(nn * (kk / 32) * 4)?; // [N, K/32] F32
        ops::requant_w_nvfp4_int8(
            gpu,
            self.requant_w_int8_k,
            src.weight,
            src.weight_scale,
            src.weight_scale_2,
            w_i8,
            w_scale,
            n,
            k,
            stream,
        )?;
        let built = Int8Weight { w_i8, w_scale };
        // Lost a race (another thread built first): free our duplicate buffers.
        if let Err(dup) = cell.set(built) {
            let _ = gpu.free(dup.w_i8);
            let _ = gpu.free(dup.w_scale);
        }
        Ok(*cell.get().expect("int8 weight cell set above"))
    }

    /// Lazily materialize a Q4_K FFN weight from the NVFP4 source: dequant NVFP4→bf16
    /// (transient buffer, freed) then quantize bf16→GGML block_q4_K (cached for the
    /// process lifetime). `src` is the non-transposed NVFP4 weight `[n, k]`.
    fn ensure_q4k_weight(
        &self,
        cell: &std::sync::OnceLock<Q4kWeight>,
        gpu: &dyn GpuBackend,
        src: &QuantizedWeight,
        n: u32,
        k: u32,
        stream: u64,
    ) -> Result<Q4kWeight> {
        if let Some(w) = cell.get() {
            return Ok(*w);
        }
        // transient bf16 [n, k] (freed after quantize); persistent Q4_K bytes.
        let bf16_tmp = gpu.alloc((n as usize) * (k as usize) * 2)?;
        ops::dequant_nvfp4_to_bf16(
            gpu,
            self.dequant_nvfp4_bf16_k,
            src.weight,
            src.weight_scale,
            bf16_tmp,
            src.weight_scale_2,
            n,
            k,
            stream,
        )?;
        let w_q4k = gpu.alloc(ops::q4k_weight_bytes(n, k))?;
        ops::quantize_weight_q4k(gpu, self.q4k_quant_w_k, bf16_tmp, w_q4k, n, k, stream)?;
        // bf16_tmp consumed by the quantize on `stream`; sync before freeing it.
        gpu.synchronize(stream)?;
        let _ = gpu.free(bf16_tmp);
        let built = Q4kWeight { w_q4k };
        if let Err(dup) = cell.set(built) {
            let _ = gpu.free(dup.w_q4k);
        }
        Ok(*cell.get().expect("q4k weight cell set above"))
    }

    /// Replace the SiLU-multiply kernel (same signature as `moe_silu_mul`) for
    /// a model whose activation differs (Ricursive's clamped SwiGLU). The fused
    /// SiLU-input GEMVs compute their own unclamped SiLU, so they are disabled.
    pub fn set_act_mul(&mut self, kernel: KernelHandle) {
        self.act_mul = kernel;
        self.w4a16_gemv_silu_input = KernelHandle(0);
        self.w4a16_gemv_silu_input_sw = KernelHandle(0);
    }

    /// Mark this FFN TP-sharded on `local_inter` (`intermediate_size` /
    /// `tp_world_size`): gate/up column-parallel, down row-parallel. Every
    /// row path below then computes on the local width and each public
    /// entry all-reduces its `[rows, hidden]` output before returning.
    /// Only a loader that actually shards the weights may set this.
    pub fn set_tp_sharded(&mut self, local_inter: usize) {
        self.local_inter = Some(local_inter as u32);
    }

    /// The intermediate width this FFN's weights span: the TP-local slice
    /// when [`Self::set_tp_sharded`] ran, else the config's full size.
    fn inter(&self, ctx: &ForwardContext) -> u32 {
        self.local_inter
            .unwrap_or(ctx.config.intermediate_size as u32)
    }

    /// Sum the `[rows, hidden]` partial output a TP-sharded FFN leaves in
    /// `moe_output` (its down projection is row-parallel) across the TP
    /// ranks. No-op on a full-width layer.
    fn tp_reduce(&self, rows: usize, ctx: &ForwardContext, stream: u64) -> Result<()> {
        if self.local_inter.is_none() || ctx.config.tp_world_size <= 1 {
            return Ok(());
        }
        let Some(comm) = ctx.comm else {
            anyhow::bail!("TP-sharded dense FFN ran without a communicator");
        };
        comm.all_reduce_async(
            ctx.buffers.moe_output().0,
            rows * ctx.config.hidden_size * 2,
            stream,
        )
    }

    /// Single-token decode, then the TP output all-reduce (a no-op seam
    /// on a full-width layer). See `forward_inner` for the dispatch.
    pub fn forward(
        &self,
        input: DevicePtr,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<DevicePtr> {
        let out = self.forward_inner(input, ctx, stream)?;
        self.tp_reduce(1, ctx, stream)?;
        Ok(out)
    }

    /// Single-token decode: 2-3 kernel launches depending on activation.
    /// SiLU: dual GEMV + SiLU-fused down GEMV (2 launches).
    /// GELU: dual GEMV + gelu_mul + down GEMV (3 launches, no fused GELU down kernel).
    fn forward_inner(
        &self,
        input: DevicePtr,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<DevicePtr> {
        if self.try_native(input, 1, ctx, stream)? {
            return Ok(ctx.buffers.moe_output());
        }
        let h = ctx.config.hidden_size as u32;
        let inter = self.inter(ctx);

        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();

        // Native keep-packed Q2_0 dispatch (highest priority). Per-projection
        // `q2_0_gemv`: BF16 activation × packed 2-bit weight, dequant in the
        // dot-product — weights never expand to BF16/NVFP4. No fused dual/silu
        // kernel yet, so this is gate + up + silu_mul + down (4 launches),
        // mirroring the FP8 non-fused fallback. SiLU only (Ternary-Bonsai is a
        // Qwen-family SwiGLU); GeLU packed-Q2 is a follow-up.
        if let Some(ref q2w) = self.q2_weights {
            if self.q2_0_gemv_k.0 == 0 {
                anyhow::bail!(
                    "q2_0_gemv kernel missing in this target build — packed-Q2 decode \
                     (ATLAS_GGUF_NATIVE_Q2) is unavailable"
                );
            }
            if self.activation != FfnActivation::SiLU {
                anyhow::bail!(
                    "packed-Q2 FFN decode supports SiLU only (got {:?})",
                    self.activation
                );
            }
            let output = ctx.buffers.moe_output();
            ops::q2_0_gemv_vec(
                ctx.gpu,
                self.q2_0_gemv_k,
                input,
                &q2w.gate_proj,
                gate_out,
                stream,
            )?;
            ops::q2_0_gemv_vec(
                ctx.gpu,
                self.q2_0_gemv_k,
                input,
                &q2w.up_proj,
                up_out,
                stream,
            )?;
            ops::silu_mul(
                ctx.gpu,
                self.act_mul,
                gate_out,
                up_out,
                gate_out,
                inter,
                stream,
            )?;
            ops::q2_0_gemv_vec(
                ctx.gpu,
                self.q2_0_gemv_k,
                gate_out,
                &q2w.down_proj,
                output,
                stream,
            )?;
            return Ok(output);
        }

        // FP8 dispatch: prefer the fused FP8 dual-GEMV (gate+up in one launch) +
        // SiLU-fused down GEMV, mirroring the NVFP4 path. Collapses gate+up+
        // silu_mul+down (4 launches) to dual+silu (2). Falls back to the
        // 3-launch per-projection `w8a16_gemv` path when the fused kernels or a
        // non-SiLU activation make the fast path unavailable.
        if let Some(ref fp8w) = self.fp8_weights {
            let output = ctx.buffers.moe_output();
            if self.activation == FfnActivation::SiLU
                && self.w8a16_gemv_dual_k.0 != 0
                && self.w8a16_gemv_silu_input_k.0 != 0
            {
                ops::w8a16_gemv_dual(
                    ctx.gpu,
                    self.w8a16_gemv_dual_k,
                    input,
                    fp8w.gate_proj.weight,
                    fp8w.gate_proj.row_scale,
                    gate_out,
                    fp8w.up_proj.weight,
                    fp8w.up_proj.row_scale,
                    up_out,
                    inter,
                    h,
                    stream,
                )?;
                ops::w8a16_gemv_silu_input(
                    ctx.gpu,
                    self.w8a16_gemv_silu_input_k,
                    gate_out,
                    up_out,
                    fp8w.down_proj.weight,
                    fp8w.down_proj.row_scale,
                    output,
                    h,
                    inter,
                    stream,
                )?;
                return Ok(output);
            }
            ops::w8a16_gemv(
                ctx.gpu,
                self.w8a16_gemv_k,
                input,
                fp8w.gate_proj.weight,
                fp8w.gate_proj.row_scale,
                gate_out,
                inter,
                h,
                stream,
            )?;
            ops::w8a16_gemv(
                ctx.gpu,
                self.w8a16_gemv_k,
                input,
                fp8w.up_proj.weight,
                fp8w.up_proj.row_scale,
                up_out,
                inter,
                h,
                stream,
            )?;
            ops::silu_mul(
                ctx.gpu,
                self.act_mul,
                gate_out,
                up_out,
                gate_out,
                inter,
                stream,
            )?;
            ops::w8a16_gemv(
                ctx.gpu,
                self.w8a16_gemv_k,
                gate_out,
                fp8w.down_proj.weight,
                fp8w.down_proj.row_scale,
                output,
                h,
                inter,
                stream,
            )?;
            return Ok(output);
        }

        // BF16 dispatch: per-projection GEMV via `dense_gemv_bf16`. We
        // don't have a fused dual-BF16-GEMV kernel today; two sequential
        // launches are still BF16-precision-correct and only ~10% slower
        // than the fused w4a16 path on Gemma-4-31B (the cost is dominated
        // by the bigger BF16 weight reads, not launch overhead).
        if let Some(ref bf16w) = self.bf16_weights {
            ops::dense_gemv(
                ctx.gpu,
                self.dense_gemv_bf16_k,
                input,
                &bf16w.gate_proj,
                gate_out,
                inter,
                h,
                stream,
            )?;
            ops::dense_gemv(
                ctx.gpu,
                self.dense_gemv_bf16_k,
                input,
                &bf16w.up_proj,
                up_out,
                inter,
                h,
                stream,
            )?;
            ops::silu_mul(
                ctx.gpu,
                self.act_mul,
                gate_out,
                up_out,
                gate_out,
                inter,
                stream,
            )?;
            let output = ctx.buffers.moe_output();
            ops::dense_gemv(
                ctx.gpu,
                self.dense_gemv_bf16_k,
                gate_out,
                &bf16w.down_proj,
                output,
                h,
                inter,
                stream,
            )?;
            return Ok(output);
        }

        if let Some(output) = self.forward_dp4a_single(input, ctx, stream)? {
            return Ok(output);
        }

        // ATLAS_DECODE_FFN_VIA_GEMM=1: route decode's M=1 FFN projections
        // through the SAME transposed-weight GEMM kernels the DFlash verify
        // path uses (`w4a16_prefill_gemm` → w4a16_gemm_t / _t_k64), instead
        // of the dedicated GEMV kernels. Purpose: bit-identical FFN numerics
        // between serial decode and batched verify — the batch-K vs batch-1
        // divergence #218's bisect isolated ("FFN non-associativity") and the
        // root cause of the T=0 spec trajectory flips (2026-07-07 session).
        // Split SiLU staging already matches prefill SiLU numerics (swiglu
        // clamp), so with this arm the whole FFN block is kernel-identical to
        // a verify row. Requires the *_proj_t transposed copies (the NVFP4-MMQ
        // prefill arm FREES them — disable it if the warn below fires).
        // The `OnceLock<bool>` static that lived here is now a field on
        // `layers::ops::ModelLevers` — resolved when the model is built and carried
        // on `ForwardContext`, because a static outlives the model whose flags it
        // encodes.
        if ctx.levers.decode_ffn_via_gemm
            && self.activation == FfnActivation::SiLU
            && self.act_mul.0 != 0
        {
            let wt_alive =
                |w: &Option<QuantizedWeight>| w.as_ref().is_some_and(|w| !w.weight.is_null());
            if wt_alive(&self.weights.gate_proj_t) && wt_alive(&self.weights.up_proj_t) {
                // Log-once latch (see `atlas_core::scope`). It holds no model-derived
                // value — the message is rebuilt from the arguments every call — so a
                // stale entry cannot produce a wrong answer, only a suppressed duplicate
                // line after a model swap. Scoping it would thread a logging concern
                // through the call path to prevent one repeated INFO line.
                if ctx.stats.once("log:decode_ffn_via_gemm") {
                    tracing::info!(
                        "decode FFN via verify GEMM path (ATLAS_DECODE_FFN_VIA_GEMM=1): \
                         gate/up/down through w4a16_prefill_gemm at M=1"
                    );
                }
                self.w4a16_prefill_gemm(
                    ctx,
                    &self.weights.gate_proj,
                    self.weights.gate_proj_t.as_ref(),
                    input,
                    gate_out,
                    1,
                    inter,
                    h,
                    stream,
                )?;
                self.w4a16_prefill_gemm(
                    ctx,
                    &self.weights.up_proj,
                    self.weights.up_proj_t.as_ref(),
                    input,
                    up_out,
                    1,
                    inter,
                    h,
                    stream,
                )?;
                ops::silu_mul(
                    ctx.gpu,
                    self.act_mul,
                    gate_out,
                    up_out,
                    gate_out,
                    inter,
                    stream,
                )?;
                let output = ctx.buffers.moe_output();
                self.w4a16_prefill_gemm(
                    ctx,
                    &self.weights.down_proj,
                    self.weights.down_proj_t.as_ref(),
                    gate_out,
                    output,
                    1,
                    h,
                    inter,
                    stream,
                )?;
                return Ok(output);
            }
            // Log-once latch (see `atlas_core::scope`). It holds no model-derived
            // value — the message is rebuilt from the arguments every call — so a
            // stale entry cannot produce a wrong answer, only a suppressed duplicate
            // line after a model swap. Scoping it would thread a logging concern
            // through the call path to prevent one repeated INFO line.
            if ctx.stats.once("log:decode_ffn_no_twins") {
                tracing::warn!(
                    "ATLAS_DECODE_FFN_VIA_GEMM=1 requested but transposed FFN copies \
                     are freed/absent (NVFP4-MMQ prefill arm?) — falling back to GEMV; \
                     the unification experiment is NOT active"
                );
            }
        }

        // Fused gate_proj + up_proj: [1, H] → [1, inter] × 2.
        // Single-warp variant (lossless) when the lever is on and the kernel
        // resolved; otherwise the 64-thread kernel. Dual and silu-input SW
        // are independent — missing silu_input_sw must not skip dual_sw on
        // the default split-SiLU path.
        let use_dual_sw = ops::use_gemv_sw(ctx.levers.gemv_sw, self.w4a16_gemv_dual_sw);
        let use_silu_sw = ops::use_gemv_sw(ctx.levers.gemv_sw, self.w4a16_gemv_silu_input_sw);
        if use_dual_sw {
            ops::w4a16_gemv_dual_sw(
                ctx.gpu,
                self.w4a16_gemv_dual_sw,
                input,
                &self.weights.gate_proj,
                gate_out,
                &self.weights.up_proj,
                up_out,
                inter,
                h,
                stream,
            )?;
        } else {
            ops::w4a16_gemv_dual(
                ctx.gpu,
                self.w4a16_gemv_dual,
                input,
                &self.weights.gate_proj,
                gate_out,
                &self.weights.up_proj,
                up_out,
                inter,
                h,
                stream,
            )?;
        }

        let output = ctx.buffers.moe_output();
        // Split SiLU+down (DEFAULT; kill-switch ATLAS_NO_DECODE_SPLIT_SILU): the fused
        // silu_input kernel recomputes the SiLU transcendentals per OUTPUT ROW (N/4
        // blocks × redundant __expf) and measures COMPUTE-bound — ncu: SM 57% vs
        // memory 23%, 186 GB/s vs the dual GEMV's 266. Staging silu(gate)*up once
        // (one elementwise launch, CUDA graphs amortize it) lets the down GEMV run
        // memory-bound like the dual. Also aligns decode with the prefill SiLU
        // numerics (swiglu clamp), which the fused kernel lacked.
        let split_silu = self.activation == FfnActivation::SiLU
            && self.act_mul.0 != 0
            && self.w4a16_gemv.0 != 0
            && std::env::var_os("ATLAS_NO_DECODE_SPLIT_SILU").is_none();
        if split_silu {
            ops::silu_mul(
                ctx.gpu,
                self.act_mul,
                gate_out,
                up_out,
                gate_out,
                inter,
                stream,
            )?;
            ops::w4a16_decode_gemv(
                ctx.gpu,
                self.w4a16_gemv,
                self.w4a16_gemv_sw,
                ctx.levers.gemv_sw,
                gate_out,
                &self.weights.down_proj,
                output,
                h,
                inter,
                stream,
            )?;
            return Ok(output);
        }
        match self.activation {
            FfnActivation::SiLU => {
                // Fused SiLU(gate)*up + down_proj: [1, inter] → [1, H]
                if use_silu_sw {
                    ops::w4a16_gemv_silu_input_sw(
                        ctx.gpu,
                        self.w4a16_gemv_silu_input_sw,
                        gate_out,
                        up_out,
                        &self.weights.down_proj,
                        output,
                        h,
                        inter,
                        stream,
                    )?;
                } else {
                    ops::w4a16_gemv_silu_input(
                        ctx.gpu,
                        self.w4a16_gemv_silu_input,
                        gate_out,
                        up_out,
                        &self.weights.down_proj,
                        output,
                        h,
                        inter,
                        stream,
                    )?;
                }
            }
            FfnActivation::GeLU => {
                // GELU(gate)*up → gate_out, then down_proj GEMV
                ops::silu_mul(
                    ctx.gpu,
                    self.act_mul,
                    gate_out,
                    up_out,
                    gate_out,
                    inter,
                    stream,
                )?;
                ops::w4a16_decode_gemv(
                    ctx.gpu,
                    self.w4a16_gemv,
                    self.w4a16_gemv_sw,
                    ctx.levers.gemv_sw,
                    gate_out,
                    &self.weights.down_proj,
                    output,
                    h,
                    inter,
                    stream,
                )?;
            }
        }

        Ok(output)
    }

    /// Packed-Q2 batched decode FFN for `m` concurrent rows (`m >= 2`). Mirrors
    /// the single-token `forward` packed-Q2 arm — per-projection keep-packed
    /// `q2_0_gemv_vec_batchm` (BF16 `[m,·]` activation × 2-bit weight, dequant in
    /// the dot-product, no BF16/NVFP4 expansion), SiLU-mul between gate/up, then
    /// down — but with `m` activation rows staged per weight read. This is the
    /// correctness path for concurrent decode (C>=2): the NVFP4 `forward_k2/k3`
    /// GEMVs read the NULL NVFP4 fallback weights, so packed-Q2 must route here.
    /// The wrapper chunks internally for `m > 8`. SiLU only (Ternary-Bonsai is a
    /// SwiGLU); output lands in `moe_output` as `[m, h]` row-major.
    fn forward_km_q2(
        &self,
        q2w: &DenseFfnWeightsQ2,
        input: DevicePtr,
        ctx: &ForwardContext,
        m: u32,
        stream: u64,
    ) -> Result<()> {
        if self.q2_0_gemv_batchm_k.0 == 0 {
            anyhow::bail!(
                "q2_0_gemv_vec_batchm kernel missing in this target build — packed-Q2 \
                 batched decode (ATLAS_GGUF_NATIVE_Q2, C>=2) is unavailable"
            );
        }
        if self.activation != FfnActivation::SiLU {
            anyhow::bail!(
                "packed-Q2 FFN batched decode supports SiLU only (got {:?})",
                self.activation
            );
        }
        let inter = self.inter(ctx);
        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();
        let batchm = |w: &PackedQ2Weight, inp: DevicePtr, out: DevicePtr| -> Result<()> {
            ops::q2_0_gemv_vec_batchm(ctx.gpu, self.q2_0_gemv_batchm_k, inp, w, out, m, stream)
        };
        batchm(&q2w.gate_proj, input, gate_out)?;
        batchm(&q2w.up_proj, input, up_out)?;
        ops::silu_mul(
            ctx.gpu,
            self.act_mul,
            gate_out,
            up_out,
            gate_out,
            m * inter,
            stream,
        )?;
        let output = ctx.buffers.moe_output();
        batchm(&q2w.down_proj, gate_out, output)?;
        Ok(())
    }

    /// K=2 speculative + the TP output all-reduce (no-op on a full-width layer).
    pub fn forward_k2(&self, input: DevicePtr, ctx: &ForwardContext, stream: u64) -> Result<()> {
        self.forward_k2_inner(input, ctx, stream)?;
        self.tp_reduce(2, ctx, stream)
    }

    /// K=2 speculative: read-once batched GEMV for two tokens.
    /// Native BF16 uses separate gate/up batch2 launches; NVFP4 keeps its fused path.
    fn forward_k2_inner(&self, input: DevicePtr, ctx: &ForwardContext, stream: u64) -> Result<()> {
        if self.try_glm_canonical_rows(input, 2, ctx, stream)? {
            return Ok(());
        }
        // ATLAS_EXACT_VERIFY: serial decode's arithmetic per row (`dense_ffn_exact.rs`).
        if self.forward_rows_exact(input, 2, ctx, stream)? {
            return Ok(());
        }
        // Packed-Q2: NVFP4 fallback weights are NULL, so the NVFP4 batch2 GEMVs
        // below would fault. Route to the keep-packed batchm FFN (m=2).
        if let Some(ref q2w) = self.q2_weights {
            return self.forward_km_q2(q2w, input, ctx, 2, stream);
        }
        if native_k2_uses_batch2(
            self.bf16_weights.is_some(),
            self.dense_gemv_bf16_batch2_k.0 != 0,
        ) {
            let h = ctx.config.hidden_size as u32;
            let inter = self.inter(ctx);
            let weights = self.bf16_weights.as_ref().unwrap();
            let gate_out = ctx.buffers.expert_gate_out();
            let up_out = ctx.buffers.expert_up_out();
            ops::dense_gemv_batch2(
                ctx.gpu,
                self.dense_gemv_bf16_batch2_k,
                input,
                &weights.gate_proj,
                gate_out,
                inter,
                h,
                inter,
                stream,
            )?;
            ops::dense_gemv_batch2(
                ctx.gpu,
                self.dense_gemv_bf16_batch2_k,
                input,
                &weights.up_proj,
                up_out,
                inter,
                h,
                inter,
                stream,
            )?;
            ops::silu_mul(
                ctx.gpu,
                self.act_mul,
                gate_out,
                up_out,
                gate_out,
                2 * inter,
                stream,
            )?;
            ops::dense_gemv_batch2(
                ctx.gpu,
                self.dense_gemv_bf16_batch2_k,
                gate_out,
                &weights.down_proj,
                ctx.buffers.moe_output(),
                h,
                inter,
                h,
                stream,
            )?;
            return Ok(());
        }
        if native_small_batch_uses_prefill(self.bf16_weights.is_some(), self.fp8_weights.is_some())
        {
            return self.forward_prefill_inner(input, 2, ctx, stream);
        }
        if self.forward_dp4a_batch(input, 2, ctx, stream)? {
            return Ok(());
        }

        let h = ctx.config.hidden_size as u32;
        let inter = self.inter(ctx);

        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();

        // Fused gate+up for 2 tokens
        ops::w4a16_gemv_dual_batch2(
            ctx.gpu,
            self.w4a16_gemv_dual_batch2,
            input,
            &self.weights.gate_proj,
            gate_out,
            &self.weights.up_proj,
            up_out,
            inter,
            h,
            stream,
        )?;
        ops::silu_mul(
            ctx.gpu,
            self.act_mul,
            gate_out,
            up_out,
            gate_out,
            2 * inter,
            stream,
        )?;
        let output = ctx.buffers.moe_output();
        ops::w4a16_gemv_batch2(
            ctx.gpu,
            self.w4a16_gemv_batch2,
            gate_out,
            &self.weights.down_proj,
            output,
            h,
            inter,
            stream,
        )?;

        Ok(())
    }

    /// K=3 speculative + the TP output all-reduce (no-op on a full-width layer).
    pub fn forward_k3(&self, input: DevicePtr, ctx: &ForwardContext, stream: u64) -> Result<()> {
        self.forward_k3_inner(input, ctx, stream)?;
        self.tp_reduce(3, ctx, stream)
    }

    /// K=3 speculative: batched GEMV for 3 tokens.
    /// 3 launches: dual batch3 (gate+up) + silu_mul + batch3 (down).
    fn forward_k3_inner(&self, input: DevicePtr, ctx: &ForwardContext, stream: u64) -> Result<()> {
        if self.try_glm_canonical_rows(input, 3, ctx, stream)? {
            return Ok(());
        }
        // ATLAS_EXACT_VERIFY: serial decode's arithmetic per row (`dense_ffn_exact.rs`).
        if self.forward_rows_exact(input, 3, ctx, stream)? {
            return Ok(());
        }
        // Packed-Q2: route to the keep-packed batchm FFN (m=3); NVFP4 weights null.
        if let Some(ref q2w) = self.q2_weights {
            return self.forward_km_q2(q2w, input, ctx, 3, stream);
        }
        if native_small_batch_uses_prefill(self.bf16_weights.is_some(), self.fp8_weights.is_some())
        {
            return self.forward_prefill_inner(input, 3, ctx, stream);
        }
        if self.forward_dp4a_batch(input, 3, ctx, stream)? {
            return Ok(());
        }

        let h = ctx.config.hidden_size as u32;
        let inter = self.inter(ctx);

        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();

        // Fused gate+up for 3 tokens
        ops::w4a16_gemv_dual_batch3(
            ctx.gpu,
            self.w4a16_gemv_dual_batch3,
            input,
            &self.weights.gate_proj,
            gate_out,
            &self.weights.up_proj,
            up_out,
            inter,
            h,
            stream,
        )?;
        ops::silu_mul(
            ctx.gpu,
            self.act_mul,
            gate_out,
            up_out,
            gate_out,
            3 * inter,
            stream,
        )?;
        let output = ctx.buffers.moe_output();
        ops::w4a16_gemv_batch3(
            ctx.gpu,
            self.w4a16_gemv_batch3,
            gate_out,
            &self.weights.down_proj,
            output,
            h,
            inter,
            stream,
        )?;

        Ok(())
    }

    /// Batchm-GEMV kernel for `m` verify rows: the narrowest resolved tier in
    /// `w4a16_gemv_batch{4,5,6,7,8}` that covers `m`, else `w4a16_gemv_batch16`
    /// for `m` in 9..=16 (batched DFlash verify — reads the weight ONCE for all
    /// rows instead of the `forward_prefill` tile-GEMM cliff). 0-handle when
    /// out of range or absent. See `layers::w4a16_gemv_tiers` for the narrow
    /// decision and the `ATLAS_NO_GEMV_EXACT_M_TIERS=1` kill switch.
    fn batchm_kernel(&self, m: u32) -> KernelHandle {
        let narrow = self.w4a16_batchm.kernel(m);
        if narrow.0 != 0 {
            return narrow;
        }
        if m <= 16 {
            self.w4a16_gemv_batch16
        } else {
            KernelHandle(0)
        }
    }

    /// Whether the M-row batched-GEMV verify path is available for `m` rows
    /// (batchm kernel present AND NVFP4 weights loaded — the batchm GEMV
    /// reads the non-transposed NVFP4 layout).
    pub fn can_forward_km(&self, m: u32) -> bool {
        self.batchm_kernel(m).0 != 0 && !self.weights.gate_proj.weight.is_null()
    }

    /// K=m (m<=16) speculative verify: batched GEMV for m tokens.
    /// 4 launches: batchm gate + batchm up + silu_mul + batchm down — each
    /// projection weight is read ONCE for all m rows at near-peak stream
    /// bandwidth. nsys (2026-07-18, M=4): the `forward_prefill` MMQ arm this
    /// replaces for the K=4 verify cost 54.8 ms/step across the 64-layer
    /// dense FFN stack (~156 GB/s effective at M=4); the batch GEMV family
    /// measures ~290 GB/s on the same shapes (w8a16_gemv_batch4 sibling),
    /// putting this path at the ~31 ms weight-traffic floor. m=5..8 uses
    /// `w4a16_gemv_batch8` (batchm_bench: same weight-streaming bandwidth,
    /// removing the M>4 tile-GEMV cliff for chain-verify K=5..8).
    pub fn forward_km(
        &self,
        input: DevicePtr,
        m: u32,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.forward_km_inner(input, m, ctx, stream)?;
        self.tp_reduce(m as usize, ctx, stream)
    }

    fn forward_km_inner(
        &self,
        input: DevicePtr,
        m: u32,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        if self.try_glm_canonical_rows(input, m as usize, ctx, stream)? {
            return Ok(());
        }
        // ATLAS_EXACT_VERIFY: serial decode's arithmetic per row (`dense_ffn_exact.rs`).
        if self.forward_rows_exact(input, m, ctx, stream)? {
            return Ok(());
        }
        if self.forward_dp4a_batch(input, m, ctx, stream)? {
            return Ok(());
        }
        let h = ctx.config.hidden_size as u32;
        let inter = self.inter(ctx);
        let kh = self.batchm_kernel(m);

        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();

        ops::w4a16_gemv_batchm(
            ctx.gpu,
            kh,
            input,
            &self.weights.gate_proj,
            gate_out,
            m,
            inter,
            h,
            stream,
        )?;
        ops::w4a16_gemv_batchm(
            ctx.gpu,
            kh,
            input,
            &self.weights.up_proj,
            up_out,
            m,
            inter,
            h,
            stream,
        )?;
        ops::silu_mul(
            ctx.gpu,
            self.act_mul,
            gate_out,
            up_out,
            gate_out,
            m * inter,
            stream,
        )?;
        let output = ctx.buffers.moe_output();
        ops::w4a16_gemv_batchm(
            ctx.gpu,
            kh,
            gate_out,
            &self.weights.down_proj,
            output,
            m,
            h,
            inter,
            stream,
        )?;

        Ok(())
    }

    /// N-token prefill: GEMM for all projections.
    /// W4A16 prefill/verify GEMM dispatch, routed by (M, K) per
    /// w4a16_m17_bench measurements on GB10:
    ///   - M<=64 (DFlash verify M=17): the M64-tile `w4a16_gemm_t` beats the
    ///     M128-tile kernels (283 vs 324us on gate/up — 87% of an M128 tile
    ///     is padding at M=17), and `w4a16_gemm_t_k64` wins deep-K down_proj
    ///     (554 vs 810us at K=17408, where N/128 CTAs can't fill the GPU and
    ///     the halved K-loop matters).
    ///   - M>64 (real prefill): v2 (8-warp) > t_m128 (4-warp), unchanged.
    ///   - No transposed copy: base `w4a16_gemm` (9-12x the bandwidth floor —
    ///     last resort).
    ///
    /// Kill-switch: ATLAS_FFN_SMALLM=0 restores the m128-only dispatch for A/B.
    #[allow(clippy::too_many_arguments)]
    fn w4a16_prefill_gemm(
        &self,
        ctx: &ForwardContext,
        w: &QuantizedWeight,
        wt: Option<&QuantizedWeight>,
        input: DevicePtr,
        output: DevicePtr,
        m: u32,
        n: u32,
        k: u32,
        stream: u64,
    ) -> Result<()> {
        // The `OnceLock<bool>` static that lived here is now a field on
        // `layers::ops::ModelLevers` — resolved when the model is built and carried
        // on `ForwardContext`, because a static outlives the model whose flags it
        // encodes.
        if let Some(wt) = wt
            && ctx.levers.ffn_rowgemv
            && self.w4a16_rowgemv.fits(m, n, k)
        {
            return self
                .w4a16_rowgemv
                .launch(ctx.gpu, input, wt, output, m, n, k, stream);
        }
        if let Some(wt) = wt {
            if m <= 64 && k.is_multiple_of(32) && ctx.levers.ffn_small_m {
                if k >= crate::layers::w4a16_k64_min_k()
                    && k.is_multiple_of(64)
                    && self.w4a16_gemm_t_k64_k.0 != 0
                {
                    return ops::w4a16_gemm_n128(
                        ctx.gpu,
                        self.w4a16_gemm_t_k64_k,
                        input,
                        wt,
                        output,
                        m,
                        n,
                        k,
                        stream,
                    );
                }
                if self.w4a16_gemm_t_k.0 != 0 {
                    return ops::w4a16_gemm_n128(
                        ctx.gpu,
                        self.w4a16_gemm_t_k,
                        input,
                        wt,
                        output,
                        m,
                        n,
                        k,
                        stream,
                    );
                }
            }
            if self.w4a16_gemm_t_m128_v2_k.0 != 0 {
                return ops::w4a16_gemm_n128_m128_v2(
                    ctx.gpu,
                    self.w4a16_gemm_t_m128_v2_k,
                    input,
                    wt,
                    output,
                    m,
                    n,
                    k,
                    stream,
                );
            }
            if self.w4a16_gemm_t_m128_k.0 != 0 {
                return ops::w4a16_gemm_n128_m128(
                    ctx.gpu,
                    self.w4a16_gemm_t_m128_k,
                    input,
                    wt,
                    output,
                    m,
                    n,
                    k,
                    stream,
                );
            }
        }
        ops::w4a16_gemm(ctx.gpu, self.w4a16_gemm, input, w, output, m, n, k, stream)
    }

    /// Timed wrapper around the dense-FFN prefill.
    ///
    /// ★ THIS PATH HAD NO TIMERS AT ALL, and that hid the largest unexplained
    /// number on the board. Profiling nvidia/Gemma-4-31B-IT-NVFP4 at a
    /// 4096-token prompt: wall 28,180 ms, while EVERY profiled phase across
    /// `ATTN prefill [...]` and `MoE prefill [...]` summed to 3,269.8 ms. 88% of
    /// the prefill was invisible — not attributed to something slow, simply not
    /// instrumented. `forward_prefill` dispatches ~20 quantization arms and none
    /// of them reported elapsed time; only one-shot "which arm was chosen" INFO
    /// lines existed.
    ///
    /// One coarse timer first, deliberately: it answers whether the missing time
    /// is here at all before anyone threads timers through twenty arms. Same
    /// `<AREA> prefill [phase] N=<n>: <us>µs` shape the attention and MoE paths
    /// already emit, so the existing log-summing one-liners pick it up unchanged.
    pub fn forward_prefill(
        &self,
        input: DevicePtr,
        num_tokens: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        if !ctx.profile {
            self.forward_prefill_inner(input, num_tokens, ctx, stream)?;
            return self.tp_reduce(num_tokens, ctx, stream);
        }
        let t0 = std::time::Instant::now();
        let r = self.forward_prefill_inner(input, num_tokens, ctx, stream);
        // Sync so the figure is the kernel's, not the launch queue's — the
        // attention and MoE timers do the same under `ctx.profile`.
        ctx.gpu.synchronize(stream)?;
        tracing::info!(
            "  FFN prefill [dense_total] N={}: {}µs",
            num_tokens,
            t0.elapsed().as_micros()
        );
        r?;
        self.tp_reduce(num_tokens, ctx, stream)
    }

    fn forward_prefill_inner(
        &self,
        input: DevicePtr,
        num_tokens: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        if self.try_w4a4_rows(input, num_tokens, ctx, stream)?
            || self.try_glm_canonical_rows(input, num_tokens, ctx, stream)?
            || self.try_glm_prefill_bf16(input, num_tokens, ctx, stream)?
        {
            return Ok(());
        }
        let h = ctx.config.hidden_size as u32;
        let inter = self.inter(ctx);
        let m = num_tokens as u32;

        let gate_out = ctx.buffers.expert_gate_out();
        let up_out = ctx.buffers.expert_up_out();

        // Native keep-packed Q2_0 prefill (Tier-1): the resident weight stays
        // 2-bit, but prefill has no packed-MMQ kernel yet (that's Tier-2). So we
        // dequant each projection into a TRANSIENT BF16 scratch `[N, K]` via the
        // load-time `dequant_q2_0_gn_to_bf16` kernel, run the normal BF16
        // prefill GEMM (tensor-core when present), then free the scratch. Only a
        // per-matmul scratch is BF16 — the WeightStore blocks stay 2-bit. Decode
        // still uses the native `q2_0_gemv` (no dequant). SiLU only.
        if let Some(ref q2w) = self.q2_weights {
            if self.activation != FfnActivation::SiLU {
                anyhow::bail!(
                    "packed-Q2 FFN prefill supports SiLU only (got {:?})",
                    self.activation
                );
            }

            // Tier-2 native MMQ prefill (ATLAS_GGUF_NATIVE_Q2_MMQ=1): quantize the
            // activation to q8_1 ONCE per projection-input (gate/up share `input`;
            // down re-quantizes `gate_out`), then run the packed 2-bit MMQ GEMM —
            // no BF16 weight dequant, no shared `q2_dequant_scratch`. Requires the
            // MMQ kernel + the shared q8_1 quantizer + group-128 weights.
            let q2_mmq = self.q2_0_mmq_nc_k.0 != 0
                && self.q4k_quant_act_k.0 != 0
                && ops::native_q2_mmq_enabled()
                && q2w.gate_proj.group == 128
                && q2w.up_proj.group == 128
                && q2w.down_proj.group == 128;
            if q2_mmq {
                static Q2MMQ_LOG: std::sync::Once = std::sync::Once::new();
                Q2MMQ_LOG.call_once(|| {
                    eprintln!(
                        "[atlas] ATLAS_GGUF_NATIVE_Q2_MMQ=1: dense-FFN prefill via native packed Q2_0 MMQ (W2A8, keep-packed)"
                    );
                });
                let a_q8 = ctx.buffers.q2_act_q8();
                let mmq = |w: &PackedQ2Weight, out: DevicePtr| -> Result<()> {
                    ops::q2_0_mmq_gemm(
                        ctx.gpu,
                        self.q2_0_mmq_nc_k,
                        self.q2_0_mmq_wc_k,
                        a_q8,
                        w.weight,
                        out,
                        m,
                        w.n,
                        w.k,
                        stream,
                    )
                };
                // gate/up: quantize `input` [m,h] once, feed both.
                ops::quantize_act_q8_1(ctx.gpu, self.q4k_quant_act_k, input, a_q8, m, h, stream)?;
                mmq(&q2w.gate_proj, gate_out)?;
                mmq(&q2w.up_proj, up_out)?;
                ops::silu_mul(
                    ctx.gpu,
                    self.act_mul,
                    gate_out,
                    up_out,
                    gate_out,
                    m * inter,
                    stream,
                )?;
                // down: quantize `gate_out` [m,inter] (same-stream after silu_mul).
                let output = ctx.buffers.moe_output();
                ops::quantize_act_q8_1(
                    ctx.gpu,
                    self.q4k_quant_act_k,
                    gate_out,
                    a_q8,
                    m,
                    inter,
                    stream,
                )?;
                mmq(&q2w.down_proj, output)?;
                return Ok(());
            }

            // Transient-dequant stopgap (Tier-1): requires the load-time dequant kernel.
            if self.dequant_q2_0_gn_k.0 == 0 {
                anyhow::bail!(
                    "dequant_q2_0_gn_to_bf16 kernel missing in this target build — \
                     packed-Q2 (ATLAS_GGUF_NATIVE_Q2) prefill is unavailable"
                );
            }
            let tc = self.dense_gemm_tc_k.0 != 0;
            // Dequant one packed-Q2 projection into the PERSISTENT arena BF16
            // scratch `[n, k]`, run the BF16 GEMM (A=`in` [m,k] → out [m,n]). No
            // per-matmul alloc/sync/free: the arena buffer is sized to the
            // largest packed projection and reused. Gate → up → down run
            // sequentially on `stream`, so each GEMM consumes the scratch before
            // the next projection's dequant overwrites it (same-stream order).
            let scratch = ctx.buffers.q2_dequant_scratch();
            let q2_gemm = |w: &PackedQ2Weight, input: DevicePtr, out: DevicePtr| -> Result<()> {
                let (n, k) = (w.n, w.k);
                debug_assert!(
                    (n as usize) * (k as usize) * 2 <= ctx.buffers.q2_dequant_scratch_bytes(),
                    "packed-Q2 FFN dequant scratch too small for [{n},{k}] BF16"
                );
                ops::dequant_q2_0_gn_to_bf16(
                    ctx.gpu,
                    self.dequant_q2_0_gn_k,
                    w.weight,
                    scratch,
                    n,
                    k,
                    w.group as u32,
                    stream,
                )?;
                let dw = DenseWeight { weight: scratch };
                if tc {
                    ops::dense_gemm_tc(
                        ctx.gpu,
                        self.dense_gemm_tc_k,
                        input,
                        &dw,
                        out,
                        m,
                        n,
                        k,
                        stream,
                    )?;
                } else {
                    ops::dense_gemm(
                        ctx.gpu,
                        self.dense_gemm_bf16_k,
                        input,
                        &dw,
                        out,
                        m,
                        n,
                        k,
                        stream,
                    )?;
                }
                Ok(())
            };
            q2_gemm(&q2w.gate_proj, input, gate_out)?;
            q2_gemm(&q2w.up_proj, input, up_out)?;
            ops::silu_mul(
                ctx.gpu,
                self.act_mul,
                gate_out,
                up_out,
                gate_out,
                m * inter,
                stream,
            )?;
            let output = ctx.buffers.moe_output();
            q2_gemm(&q2w.down_proj, gate_out, output)?;
            return Ok(());
        }

        // FP8 prefill dispatch: per-projection block-scaled E4M3 weight × BF16
        // act. Prefer the fast transposed `w8a16_gemm_t_m128` (128x128 / 8-warp /
        // two-level FP32 fold) when a transposed FP8 weight copy is available;
        // fall back to the non-transposed `w8a16_gemm`. `DenseFfnWeightsFp8`
        // currently stores only non-transposed weights, so the fallback is taken
        // here today — the m128 preference engages once a `*_proj_t` FP8 copy is
        // installed (the kernel + handle are wired and ship via common/).
        if let Some(ref fp8w) = self.fp8_weights {
            // helper: transposed m128 when a B_t copy + handle are present, else
            // non-transposed w8a16_gemm.
            macro_rules! w8_gemm {
                ($w:expr, $wt:expr, $in:expr, $out:expr, $n:expr, $k:expr) => {
                    match $wt {
                        Some(wt) if self.w8a16_gemm_t_m128_k.0 != 0 => {
                            let wt: Fp8WeightTransposed = wt;
                            ops::w8a16_gemm_n128_m128(
                                ctx.gpu,
                                self.w8a16_gemm_t_m128_k,
                                $in,
                                wt.weight_t,
                                wt.scale_t,
                                $out,
                                m,
                                $n,
                                $k,
                                stream,
                            )?
                        }
                        _ => ops::w8a16_gemm(
                            ctx.gpu,
                            self.w8a16_gemm_k,
                            $in,
                            $w.weight,
                            $w.row_scale,
                            $out,
                            m,
                            $n,
                            $k,
                            stream,
                        )?,
                    }
                };
            }
            let gate_t: Option<Fp8WeightTransposed> = None;
            let up_t: Option<Fp8WeightTransposed> = None;
            let down_t: Option<Fp8WeightTransposed> = None;
            w8_gemm!(fp8w.gate_proj, gate_t, input, gate_out, inter, h);
            w8_gemm!(fp8w.up_proj, up_t, input, up_out, inter, h);
            ops::silu_mul(
                ctx.gpu,
                self.act_mul,
                gate_out,
                up_out,
                gate_out,
                m * inter,
                stream,
            )?;
            let output = ctx.buffers.moe_output();
            w8_gemm!(fp8w.down_proj, down_t, gate_out, output, h, inter);
            return Ok(());
        }

        // BF16 prefill dispatch. Prefer the tensor-core m16n8k16 MMA kernel
        // (`dense_gemm_tc`, 3-5x+ over scalar) — the scalar `dense_gemm_bf16`
        // was the flat ~155 tok/s prefill bottleneck on Qwen3.6-27B dense
        // NVFP4 (FFN = ~83% of prefill). Falls back to scalar if the TC
        // kernel isn't loaded for this target. Decode (gemv, M=1) is a
        // separate path, so TPOT is unaffected; BF16 MMA preserves coherence.
        if let Some(ref bf16w) = self.bf16_weights {
            // `dense_gemm_tc` is QUARANTINED: its gfx1151 WMMA port leaves part
            // of the output tile unwritten (NaN-sentinel oracle,
            // `dense_gemm_bf16_oracle`) and ran ~1000x slow in situ. It is
            // reachable only behind ATLAS_FFN_BF16_PREFILL_TC=1 for diagnosis;
            // the automatic chain is cublas -> pipelined -> scalar.
            let tc = env_is_one_once!("ATLAS_FFN_BF16_PREFILL_TC") && self.dense_gemm_tc_k.0 != 0;
            let pipelined = !tc && self.dense_gemm_pipelined_k.0 != 0;
            if ctx.stats.once("log:ffn_bf16_prefill_arm") {
                if tc {
                    tracing::warn!(
                        "[atlas] FFN BF16 prefill arm: ATLAS_FFN_BF16_PREFILL_TC=1 forces the \
                         QUARANTINED dense_gemm_tc (gfx1151 port leaves part of its output tile \
                         unwritten) — diagnosis only"
                    );
                }
                tracing::info!(
                    "[atlas] FFN BF16 prefill arm: cublas={} pipelined={pipelined} tc={tc} \
                     (tc_handle={}) m={m}",
                    ctx.dispatch.cublas_gemm,
                    self.dense_gemm_tc_k.0
                );
            }
            // helper: cuBLASLt when enabled (the big win at prefill M), else the
            // pipelined tensor-core kernel (the same `dense_gemm_prefill`
            // preference attention/SSM use; CPU-oracle-validated on gfx1151 by
            // `dense_gemm_bf16_oracle`), else scalar. `dense_gemm_tc` is
            // reachable only through the ATLAS_FFN_BF16_PREFILL_TC override
            // above — never as a silent fallback.
            macro_rules! ffn_gemm {
                ($a:expr, $b:expr, $c:expr, $n:expr, $k:expr, $label:expr) => {
                    if ctx.profile {
                        ctx.gpu.synchronize(stream)?;
                        let t0 = std::time::Instant::now();
                        // The launch status is the diagnostic signal, so it wins
                        // over a secondary sync error.
                        let r = ffn_gemm_launch!(
                            ctx, self, $a, $b, $c, m, $n, $k, stream, tc, pipelined
                        );
                        let timed = r.map(|_| ctx.gpu.synchronize(stream)).and_then(|x| x);
                        tracing::info!(
                            "  FFN prefill [{} arm={}] N={}: {}µs",
                            $label,
                            if ctx.dispatch.cublas_gemm {
                                "cublas"
                            } else if pipelined {
                                "pipelined"
                            } else if tc {
                                "tc"
                            } else {
                                "scalar"
                            },
                            m,
                            t0.elapsed().as_micros()
                        );
                        timed
                    } else {
                        ffn_gemm_launch!(ctx, self, $a, $b, $c, m, $n, $k, stream, tc, pipelined)
                    }
                };
            }
            macro_rules! ffn_gemm_launch {
                ($ctx:ident, $self:ident, $a:expr, $b:expr, $c:expr, $m:expr, $n:expr, $k:expr, $stream:expr, $tc:expr, $pipelined:expr) => {
                    if $ctx.dispatch.cublas_gemm {
                        ops::cublas_bf16_proj_dense($a, $b.weight, $c, $m, $n, $k, $stream)
                    } else if $pipelined {
                        ops::dense_gemm_bf16_pipelined(
                            $ctx.gpu,
                            $self.dense_gemm_pipelined_k,
                            $a,
                            $b,
                            $c,
                            $m,
                            $n,
                            $k,
                            $stream,
                        )
                    } else if $tc {
                        ops::dense_gemm_tc(
                            $ctx.gpu,
                            $self.dense_gemm_tc_k,
                            $a,
                            $b,
                            $c,
                            $m,
                            $n,
                            $k,
                            $stream,
                        )
                    } else {
                        ops::dense_gemm(
                            $ctx.gpu,
                            $self.dense_gemm_bf16_k,
                            $a,
                            $b,
                            $c,
                            $m,
                            $n,
                            $k,
                            $stream,
                        )
                    }
                };
            }
            ffn_gemm!(input, &bf16w.gate_proj, gate_out, inter, h, "gate_proj")?;
            ffn_gemm!(input, &bf16w.up_proj, up_out, inter, h, "up_proj")?;
            ops::silu_mul(
                ctx.gpu,
                self.act_mul,
                gate_out,
                up_out,
                gate_out,
                m * inter,
                stream,
            )?;
            let output = ctx.buffers.moe_output();
            ffn_gemm!(gate_out, &bf16w.down_proj, output, h, inter, "down_proj")?;
            return Ok(());
        }

        if self.try_prefill_bf16mma(input, m, ctx, stream)? {
            return Ok(());
        }
        // Prefill: prefer the 128x128 cp.async-pipelined `w4a16_gemm_t_m128`
        // (the kernel attention/SSM use) over the M64xN64 base `w4a16_gemm`
        // (~10 TFLOPS, the flat ~155 tok/s bottleneck). That kernel needs the
        // TRANSPOSED weight layout, so we use the `*_proj_t` copies built at
        // load (decode keeps the non-transposed weights via gemv → TPOT/
        // coherence unaffected). Falls back to base when no transposed copy /
        // kernel is present.
        // LOSSLESS prefill opt-in: when ATLAS_BF16_TC_PREFILL is set AND the
        // BF16 128x128 kernel is present, route prefill GEMMs through the
        // bit-equivalent BF16 tensor-core path instead of the default FP8-E4M3
        // `t_m128`. The FP8 crush is fast but perturbs generation (measured
        // length-truncations / accuracy risk on Qwen3.6-27B); the BF16 variant
        // keeps the same 128x128 cp.async speed at base-kernel precision.
        // Unset (default) → every arm below is byte-for-byte the prior behavior
        // (PCND: explicit opt-in, no silent default change). Read once per call.
        // Env read only here; the usable gate (`bf16_tc_prefill`) is derived
        // below AFTER v1/v2 selection, from the handle actually launched.
        // Gating on v1's handle while dispatching v2 admitted launches of a
        // kernel this target may not carry.
        let bf16_tc_env = env_present_once!("ATLAS_BF16_TC_PREFILL");
        // FP8 M64 fast-prefill opt-in: route prefill GEMMs through the m16n8k32
        // e4m3 M64 kernel (~1.47x vs v2 BF16, smem-relieved). Lossy (cosine 0.9997)
        // → highest priority when set, so it overrides the BF16/FP8 t_m128 arms.
        // PCND: explicit opt-in, default off = byte-for-byte prior behavior.
        let fp8_m64_prefill =
            self.w4a16_gemm_t_k.0 != 0 && env_present_once!("ATLAS_FP8_M64_PREFILL");
        // int8 W4A8 fast-prefill opt-in (ATLAS_INT8_PREFILL): route prefill GEMMs
        // through the validated requant→`int8_gemm_faith2` pipeline (cosine
        // 0.999978 vs the host full-precision dequant GEMM). HIGHEST priority when
        // set, so it overrides every other prefill arm. Needs both operands int8:
        // the NVFP4 weights are requanted to int8 once (cached, see
        // `ensure_int8_weight`) and the BF16 activations are requanted every call
        // into the shared scratch (`ensure_int8_scratch`). LOSSY (perf gate, not
        // bit-identical) — the _2.5h IoU gate is the final arbiter.
        // PCND: explicit opt-in, default off = byte-for-byte prior behavior; the
        // arm is a no-op (and no buffers are built) unless the kernels are loaded.
        let int8_prefill = self.int8_faith2_k.0 != 0 && env_present_once!("ATLAS_INT8_PREFILL");
        if int8_prefill {
            // Log-once latch (see `atlas_core::scope`). It holds no model-derived
            // value — the message is rebuilt from the arguments every call — so a
            // stale entry cannot produce a wrong answer, only a suppressed duplicate
            // line after a model swap. Scoping it would thread a logging concern
            // through the call path to prevent one repeated INFO line.
            if ctx.stats.once("log:ffn_int8_prefill") {
                tracing::info!(
                    "[atlas] ATLAS_INT8_PREFILL=1: dense-FFN prefill via int8_gemm_faith2 (W4A8 requant→int8 MMA, lossy ~0.99998 cosine)"
                );
            }
        }
        // NVFP4 W4A4 MMQ prefill (ATLAS_FFN_NVFP4_MMQ=1, OPT-IN — job 369 showed
        // it lossy on the 27B: chunk-boundary logit drift and +0.45..0.76 %
        // perplexity vs the default W4A16 path; ~7 % 10k TTFT cheaper) —
        // vendored llama Blackwell block-scale FP4 MMA, gate/up ONLY (hybrid:
        // down has its own opt-in below). SiLU models only (the scale2 fold
        // lives in the scaled SiLU-mul). Mutually exclusive with
        // ATLAS_FFN_MMQ (both use the shared ffn_act_q8 scratch); this arm wins.
        let fp4mmq_prefill = fp4mmq_prefill_decision(
            env_is_one_once!("ATLAS_FFN_NVFP4_MMQ").then_some("1"),
            self.nvfp4_mmq_nc_k.0 != 0
                && self.nvfp4_quant_act_k.0 != 0
                && self.nvfp4_repack_k.0 != 0
                && self.nvfp4_silu_scaled_k.0 != 0,
            matches!(self.activation, FfnActivation::SiLU),
        );
        if !fp4mmq_prefill
            && env_present_once!("ATLAS_NO_FFN_NVFP4_MMQ")
            && ctx.stats.once("log:ffn_no_nvfp4_mmq_deprecated")
        {
            tracing::warn!("{}", deprecated_no_ffn_nvfp4_mmq_message());
        }
        if fp4mmq_prefill {
            // Log-once latch (see `atlas_core::scope`). It holds no model-derived
            // value — the message is rebuilt from the arguments every call — so a
            // stale entry cannot produce a wrong answer, only a suppressed duplicate
            // line after a model swap. Scoping it would thread a logging concern
            // through the call path to prevent one repeated INFO line.
            if ctx.stats.once("log:ffn_fp4_mmq_prefill") {
                tracing::info!(
                    "[atlas] ATLAS_FFN_NVFP4_MMQ=1: dense-FFN gate/up prefill via vendored llama NVFP4 W4A4 MMQ (block-scale FP4 MMA, ~80 TFLOP/s vs t_m128 ~51)"
                );
            }
        }
        // Down-projection MMQ arm — follows the master switch (fp4mmq_prefill
        // is itself opt-in), with its own kill-switch
        // ATLAS_NO_FFN_NVFP4_MMQ_DOWN=1 for A/B within the opt-in arm: route
        // down through the same MMQ arm (t_m128 runs the narrow-N down at only
        // ~34 TFLOP/s in-model).
        // Accuracy note: down W4A4 cosine 0.9961 (random) — better than the previously
        // coherence-validated all-W4A4 config (0.991) — but still the heavy-tailed
        // projection, so it stays a SEPARATE opt-in gate.
        let fp4mmq_down = fp4mmq_prefill
            && self.nvfp4_scale_k.0 != 0
            && !env_present_once!("ATLAS_NO_FFN_NVFP4_MMQ_DOWN");
        // HYBRID: route the accuracy-critical down_proj OFF Q4_K onto the near-lossless faith2
        // NVFP4 path (W4A8 requant, cos 0.99998). down=SiLU(gate)*up is heavy-tailed; Q4_K
        // superblock scaling clips it (BFCL `multiple` -4.0%; llama promotes only down→Q6_K for
        // this reason). gate/up stay on Q4_K. Default ON when MMQ active; ATLAS_FFN_MMQ_DOWN_Q4K=1
        // = lossy all-Q4_K (A/B only). Defined here (self-fields+env, no q4k_prefill var dep) so the
        // int8 scratch below can size for the hybrid down.
        let down_faith2 = self.q4k_mmq_nc_k.0 != 0
            && self.q4k_quant_act_k.0 != 0
            && self.q4k_quant_w_k.0 != 0
            && self.dequant_nvfp4_bf16_k.0 != 0
            && self.int8_faith2_k.0 != 0
            && self.requant_a_int8_k.0 != 0
            && !fp4mmq_prefill
            && env_present_once!("ATLAS_FFN_MMQ")
            && !env_present_once!("ATLAS_FFN_MMQ_DOWN_Q4K");
        // Pre-allocate (or reuse) the activation-requant scratch once per call,
        // sized to the largest projection K (= max(h, inter)) so the per-GEMM
        // arms never trigger a mid-call grow/sync. NULL when the int8 path is off.
        // Shared, arena-owned activation-requant scratch (sized once for
        // max_batch_tokens × max(h, inter) in BufferSizes::from_config). Replaces
        // the former per-DenseFfnLayer grow-on-demand allocator that leaked
        // ~286MB × 64 layers on the MMQ prefill path.
        let (int8_a_i8, int8_a_scale) = if int8_prefill || down_faith2 {
            (ctx.buffers.ffn_act_a(), ctx.buffers.ffn_act_scale())
        } else {
            (DevicePtr::NULL, DevicePtr::NULL)
        };
        // W4A4 native-FP4 prefill (ATLAS_FP4_PREFILL) — HIGHEST priority. NVFP4 weights
        // used directly (no requant); BF16 activations quantized to NVFP4 each GEMM into
        // the shared scratch. Native FP4 tensor cores (sm_121a). Lossy (cos ~0.99 vs fp32).
        let fp4_prefill = (self.w4a4_gemm_mfast_k.0 != 0 || self.w4a4_gemm_k.0 != 0)
            && self.quantize_nvfp4_k.0 != 0
            && env_present_once!("ATLAS_FP4_PREFILL");
        if fp4_prefill {
            // Log-once latch (see `atlas_core::scope`). It holds no model-derived
            // value — the message is rebuilt from the arguments every call — so a
            // stale entry cannot produce a wrong answer, only a suppressed duplicate
            // line after a model swap. Scoping it would thread a logging concern
            // through the call path to prevent one repeated INFO line.
            if ctx.stats.once("log:ffn_fp4_prefill") {
                tracing::info!(
                    "[atlas] ATLAS_FP4_PREFILL=1: dense-FFN prefill via native W4A4 GEMM (M-fast schedule when available, sm_121a)"
                );
            }
        }
        // NVFP4 packed [m,K/2] + scale [m,K/16] both fit within the shared int8
        // buffers (a_i8 [m,K] ⊇ packed; a_scale [m,(K/32)*4] ⊇ scale). FP4-prefill
        // is a standalone A/B flag, never co-active with the int8/Q4_K down path.
        let (nvfp4_a_packed, nvfp4_a_scale) = if fp4_prefill {
            (ctx.buffers.ffn_act_a(), ctx.buffers.ffn_act_scale())
        } else {
            (DevicePtr::NULL, DevicePtr::NULL)
        };
        // Q4_K MMQ prefill (ATLAS_FFN_MMQ) — vendored llama Q4_K W4A8 GEMM. Highest priority
        // when enabled. Lossy (Q4_K weight format ≠ NVFP4); gate via BFCL before relying on it.
        let q4k_prefill = self.q4k_mmq_nc_k.0 != 0
            && self.q4k_quant_act_k.0 != 0
            && self.q4k_quant_w_k.0 != 0
            && self.dequant_nvfp4_bf16_k.0 != 0
            && !fp4mmq_prefill
            && env_present_once!("ATLAS_FFN_MMQ");
        if q4k_prefill {
            // Log-once latch (see `atlas_core::scope`). It holds no model-derived
            // value — the message is rebuilt from the arguments every call — so a
            // stale entry cannot produce a wrong answer, only a suppressed duplicate
            // line after a model swap. Scoping it would thread a logging concern
            // through the call path to prevent one repeated INFO line.
            if ctx.stats.once("log:ffn_q4k_prefill") {
                tracing::info!(
                    "[atlas] ATLAS_FFN_MMQ=1: dense-FFN prefill via vendored llama Q4_K MMQ (W4A8, +25%/+10% gate·down vs faith2)"
                );
            }
        }
        let q4k_a = if q4k_prefill {
            ctx.buffers.ffn_act_q8()
        } else {
            DevicePtr::NULL
        };
        // FP4-MMQ y scratch: block_fp4_mmq activations, in the SAME shared arena buffer
        // (fp4_act_scratch_bytes ≤ q8_1_scratch_bytes; mutually exclusive with q4k_prefill).
        let fp4_y = if fp4mmq_prefill {
            ctx.buffers.ffn_act_q8()
        } else {
            DevicePtr::NULL
        };
        // A/B escape hatch (benchmark only): force the proven v1 BF16 kernel even
        // when v2 is loaded, so v1-vs-v2 prefill TTFT can be compared in one
        // binary. Default unset → prefer v2 (the faster, bit-identical variant).
        let use_v2 = self.w4a16_gemm_t_m128_bf16_v2_k.0 != 0
            && !env_present_once!("ATLAS_DISABLE_PREFILL_V2");
        let bf16_kernel = if use_v2 {
            self.w4a16_gemm_t_m128_bf16_v2_k
        } else {
            self.w4a16_gemm_t_m128_bf16_k
        };
        // Final gate: the flag is honored only when the SELECTED kernel is
        // loaded (v2 when preferred, else v1) — not v1's handle unconditionally.
        let bf16_tc_prefill = bf16_kernel.0 != 0 && bf16_tc_env;

        macro_rules! w4_gemm {
            ($w:expr, $wt:expr, $cell:expr, $qcell:expr, $fp4cell:expr, $allow_fp4:expr, $in:expr, $out:expr, $n:expr, $k:expr, $allow_q4k:expr) => {
                match $wt {
                    // NVFP4 W4A4 MMQ prefill (ATLAS_FFN_NVFP4_MMQ) — HIGHEST priority.
                    // `$allow_fp4` = fp4mmq_prefill for gate/up, fp4mmq_down for down.
                    // Activation pre-quantized into `fp4_y` by the caller; the output is
                    // missing ×scale2, folded downstream (scaled SiLU-mul / scale_bf16).
                    _ if $allow_fp4 => {
                        let _ = $in;
                        let qw =
                            self.ensure_nvfp4_mmq_weight($fp4cell, ctx.gpu, $w, $n, $k, stream)?;
                        // Size the M tile to the batch when the batch is small and
                        // the small-tile entries are present. m must be <= mmq_x or
                        // grid.y>1 re-streams the weights per tile.
                        let (tk_nc, tk_wc, tile) = if m <= 16
                            && self.nvfp4_mmq16_nc_k.0 != 0
                            && mmq_small_tile_enabled()
                        {
                            (self.nvfp4_mmq16_nc_k, self.nvfp4_mmq16_wc_k, 16u32)
                        } else if m <= 32
                            && self.nvfp4_mmq32_nc_k.0 != 0
                            && mmq_small_tile_enabled()
                        {
                            (self.nvfp4_mmq32_nc_k, self.nvfp4_mmq32_wc_k, 32u32)
                        } else if m <= 64
                            && self.nvfp4_mmq64_nc_k.0 != 0
                            && mmq_small_tile_enabled()
                            && mmq_tile64_enabled()
                        {
                            (self.nvfp4_mmq64_nc_k, self.nvfp4_mmq64_wc_k, 64u32)
                        } else {
                            (self.nvfp4_mmq_nc_k, self.nvfp4_mmq_wc_k, 128u32)
                        };
                        ops::nvfp4_mmq_gemm_tiled(
                            ctx.gpu, tk_nc, tk_wc, tile, fp4_y, qw.w, $out, m, $n, $k, stream,
                        )?;
                    }
                    // Q4_K MMQ prefill (ATLAS_FFN_MMQ) — next priority, gated per-GEMM by
                    // `$allow_q4k` (false for down in the hybrid → falls to the faith2 arm).
                    // Activation `$in` is pre-quantized to q8_1 in `q4k_a` by the caller.
                    _ if q4k_prefill && $allow_q4k => {
                        let qw = self.ensure_q4k_weight($qcell, ctx.gpu, $w, $n, $k, stream)?;
                        ops::q4k_mmq_gemm(
                            ctx.gpu,
                            self.q4k_mmq_nc_k,
                            self.q4k_mmq_wc_k,
                            q4k_a,
                            qw.w_q4k,
                            $out,
                            m,
                            $n,
                            $k,
                            stream,
                        )?;
                    }
                    // W4A4 native-FP4 prefill (ATLAS_FP4_PREFILL) — HIGHEST priority.
                    // The activation is PRE-quantized into the NVFP4 scratch by the caller
                    // (`input` once for gate+up which share it; `gate_out` for down) — opt #1,
                    // avoids the redundant re-quant. This arm just runs w4a4_gemm against the
                    // native NVFP4 weight `$w` (no requant). sm_121a FP4 MMA.
                    _ if fp4_prefill => {
                        let _ = $in;
                        if self.w4a4_gemm_mfast_k.0 != 0 {
                            ops::w4a4_gemm_mfast(
                                ctx.gpu,
                                self.w4a4_gemm_mfast_k,
                                nvfp4_a_packed,
                                nvfp4_a_scale,
                                $w,
                                $out,
                                m,
                                $n,
                                $k,
                                stream,
                            )?;
                        } else {
                            ops::w4a4_gemm(
                                ctx.gpu,
                                self.w4a4_gemm_k,
                                nvfp4_a_packed,
                                nvfp4_a_scale,
                                $w,
                                $out,
                                m,
                                $n,
                                $k,
                                stream,
                            )?;
                        }
                    }
                    // int8 W4A8 fast prefill (ATLAS_INT8_PREFILL) — next priority.
                    // Independent of `$wt`/the transposed copies: requant reads the
                    // non-transposed NVFP4 `$w` directly. Builds (once) + caches the
                    // int8 weight in `$cell`, then requant_a + faith2 via the shared
                    // scratch. Lossy (cosine ~0.99998). Also the HYBRID down path
                    // (down_faith2 && !$allow_q4k): down falls here instead of Q4_K.
                    _ if int8_prefill || (down_faith2 && !$allow_q4k) => {
                        let iw = self.ensure_int8_weight($cell, ctx.gpu, $w, $n, $k, stream)?;
                        // faith5 (ATLAS_INT8_FAITH5=1): int32 per-sb accumulation
                        // breaks the MMA→scale dependency chain. Same kernel signature
                        // + grid/block as faith2 — just a different KernelHandle.
                        let int8_kernel = if self.int8_faith5_k.0 != 0
                            && env_present_once!("ATLAS_INT8_FAITH5")
                        {
                            self.int8_faith5_k
                        } else {
                            self.int8_faith2_k
                        };
                        ops::int8_gemm_faith2_prefill(
                            ctx.gpu,
                            int8_kernel,
                            self.requant_a_int8_k,
                            $in,
                            iw.w_i8,
                            iw.w_scale,
                            int8_a_i8,
                            int8_a_scale,
                            $out,
                            m,
                            $n,
                            $k,
                            stream,
                        )?;
                    }
                    // Lossless opt-in: BF16 128x128 tensor-core prefill (bit-equivalent
                    // to base `w4a16_gemm`). Preferred over the FP8 t_m128/v2 paths only
                    // when ATLAS_BF16_TC_PREFILL is set and the kernel is loaded. Within
                    // the lossless path, prefer the higher-occupancy v2 kernel (3 CTAs/SM,
                    // bit-identical to v1) when it is loaded; else the proven v1 kernel.
                    // Both go through the same launch helper (identical grid/block/args).
                    // FP8 M64 fast prefill (ATLAS_FP8_M64_PREFILL) — highest priority,
                    // M64 grid via the w4a16_gemm_n128 launcher.
                    Some(wt) if fp8_m64_prefill => ops::w4a16_gemm_n128(
                        ctx.gpu,
                        self.w4a16_gemm_t_k,
                        $in,
                        &wt,
                        $out,
                        m,
                        $n,
                        $k,
                        stream,
                    )?,
                    // v2's COMPILED signature carries a 9th param, `ldb`
                    // (transposed-B row stride; == N for the FFN twins, which
                    // are built unpadded). It MUST go through the `_ldb`
                    // launcher: the 8-arg helper leaves cuLaunchKernel reading
                    // one-past-the-end of the param array for `ldb` —
                    // CUDA_ERROR_INVALID_VALUE or a host SIGSEGV depending on
                    // the neighboring heap word. v1 takes exactly 8 params and
                    // stays on the 8-arg helper.
                    Some(wt) if bf16_tc_prefill && use_v2 => ops::w4a16_gemm_n128_m128_bf16_ldb(
                        ctx.gpu,
                        bf16_kernel,
                        $in,
                        &wt,
                        $out,
                        m,
                        $n,
                        $k,
                        $n,
                        stream,
                    )?,
                    Some(wt) if bf16_tc_prefill => ops::w4a16_gemm_n128_m128_bf16(
                        ctx.gpu,
                        bf16_kernel,
                        $in,
                        &wt,
                        $out,
                        m,
                        $n,
                        $k,
                        stream,
                    )?,
                    // Small-M routing (DFlash verify, M<=64): delegate to
                    // `w4a16_prefill_gemm`, which picks `w4a16_gemm_t` /
                    // `w4a16_gemm_t_k64` per the w4a16_m17_bench numbers and
                    // falls back to the same v2/m128 kernels below.
                    // ATLAS_FFN_SMALLM=0 disables. Sits after the opt-in
                    // quant arms so explicit MMQ/int8/FP8 experiments keep
                    // priority.
                    Some(wt) if m <= 64 => {
                        self.w4a16_prefill_gemm(ctx, $w, Some(&wt), $in, $out, m, $n, $k, stream)?
                    }
                    // Prefer v2 (8-warp) > t_m128 (4-warp) > scalar-tile base.
                    Some(wt) if self.w4a16_gemm_t_m128_v2_k.0 != 0 => ops::w4a16_gemm_n128_m128_v2(
                        ctx.gpu,
                        self.w4a16_gemm_t_m128_v2_k,
                        $in,
                        &wt,
                        $out,
                        m,
                        $n,
                        $k,
                        stream,
                    )?,
                    // A/B lever: ATLAS_W4A16_K16=1 routes through the K16 tile
                    // kernel (~20KB smem -> 3 CTAs/SM on gfx1151 vs 1 for m128).
                    Some(wt)
                        if self.w4a16_gemm_t_m128_k16_k.0 != 0
                            && env_present_once!("ATLAS_W4A16_K16") =>
                    {
                        ops::w4a16_gemm_n128_m128(
                            ctx.gpu,
                            self.w4a16_gemm_t_m128_k16_k,
                            $in,
                            &wt,
                            $out,
                            m,
                            $n,
                            $k,
                            stream,
                        )?
                    }
                    // A/B lever (gfx1151 occupancy): ATLAS_W4A16_M64=1 routes the
                    // transposed GEMM through the M64 kernel (2 CTAs/SM at ~27KB
                    // smem) instead of the M128 kernel (1 CTA/SM at ~37KB).
                    Some(wt)
                        if self.w4a16_gemm_t_m128_k.0 != 0
                            && self.w4a16_gemm_t_k.0 != 0
                            && env_present_once!("ATLAS_W4A16_M64") =>
                    {
                        ops::w4a16_gemm_n128(
                            ctx.gpu,
                            self.w4a16_gemm_t_k,
                            $in,
                            &wt,
                            $out,
                            m,
                            $n,
                            $k,
                            stream,
                        )?
                    }
                    Some(wt) if self.w4a16_gemm_t_m128_k.0 != 0 => ops::w4a16_gemm_n128_m128(
                        ctx.gpu,
                        self.w4a16_gemm_t_m128_k,
                        $in,
                        &wt,
                        $out,
                        m,
                        $n,
                        $k,
                        stream,
                    )?,
                    _ => {
                        ops::w4a16_gemm(ctx.gpu, self.w4a16_gemm, $in, $w, $out, m, $n, $k, stream)?
                    }
                }
            };
        }

        // W4A4 opt #1: quantize the gate/up SHARED input `[M, H]` to NVFP4 ONCE
        // (gate and up both read it) instead of per-GEMM. Reused by both arms below.
        if fp4_prefill {
            ops::quantize_bf16_to_nvfp4(
                ctx.gpu,
                self.quantize_nvfp4_k,
                input,
                nvfp4_a_packed,
                nvfp4_a_scale,
                m,
                h,
                stream,
            )?;
        }
        // Q4_K opt: quantize the gate/up SHARED input `[M, H]` to q8_1 ONCE (both read it).
        if q4k_prefill {
            ops::quantize_act_q8_1(ctx.gpu, self.q4k_quant_act_k, input, q4k_a, m, h, stream)?;
        }
        // FP4-MMQ: quantize the gate/up SHARED input `[M, H]` to block_fp4_mmq ONCE.
        if fp4mmq_prefill {
            ops::nvfp4_mmq_quantize_act(
                ctx.gpu,
                self.nvfp4_quant_act_k,
                input,
                fp4_y,
                m,
                h,
                stream,
            )?;
        }
        // Per-projection timers. `dense_total` localised 23.7 s of a 28.2 s
        // Gemma-4-31B prefill to this function; these say WHICH of the three
        // projections it is. Roofline for that shape: 3 x 5376 x 21504 x 4012 tok
        // x 60 layers = 167 TFLOP, so 23.7 s is ~7 TFLOP/s against a bf16
        // tensor-core peak two orders higher — a hypothesis these numbers test
        // rather than assume.
        // ★ PER-STEP, NOT CUMULATIVE. The first version of this timer measured
        // elapsed-since-one-start at each of the three call sites, so `up_proj`
        // included `gate_proj` and `down_proj` included both — and the summed
        // "total profiled" then exceeded the wall clock, which is the tell.
        macro_rules! ffn_step {
            ($label:expr, $t0:expr) => {
                if ctx.profile {
                    ctx.gpu.synchronize(stream)?;
                    tracing::info!(
                        "  FFN prefill [{}] N={}: {}µs",
                        $label,
                        num_tokens,
                        $t0.elapsed().as_micros()
                    );
                    #[allow(unused_assignments)]
                    {
                        $t0 = std::time::Instant::now();
                    }
                }
            };
        }
        #[allow(unused_mut, unused_assignments)]
        let mut t_ffn = std::time::Instant::now();
        // gate_proj GEMM: [M, H] → [M, inter]
        w4_gemm!(
            &self.weights.gate_proj,
            self.weights.gate_proj_t,
            &self.int8_gate,
            &self.q4k_gate,
            &self.fp4mmq_gate,
            fp4mmq_prefill,
            input,
            gate_out,
            inter,
            h,
            true
        );
        ffn_step!("gate_proj", t_ffn);
        // up_proj GEMM: [M, H] → [M, inter]
        w4_gemm!(
            &self.weights.up_proj,
            self.weights.up_proj_t,
            &self.int8_up,
            &self.q4k_up,
            &self.fp4mmq_up,
            fp4mmq_prefill,
            input,
            up_out,
            inter,
            h,
            true
        );
        ffn_step!("up_proj", t_ffn);

        // activation(gate) * up for all M tokens (SiLU or GELU)
        let fused_down_quant = fp4mmq_down && self.nvfp4_silu_quant_k.0 != 0;
        if fused_down_quant {
            // Fused SiLU-mul + quantize straight into the down MMQ's y-format: the
            // [M, inter] bf16 intermediate is never written or re-read (that round-trip
            // is why the unfused down arm measured neutral). scale2 folds happen inside,
            // pre-clamp — identical math to the two-step path below.
            ops::nvfp4_silu_mul_quant(
                ctx.gpu,
                self.nvfp4_silu_quant_k,
                gate_out,
                up_out,
                fp4_y,
                self.weights.gate_proj.weight_scale_2,
                self.weights.up_proj.weight_scale_2,
                m,
                inter,
                stream,
            )?;
        } else if fp4mmq_prefill {
            // FP4-MMQ outputs are missing the per-tensor FP32 scale2 (the hardware MMA
            // applies only the per-16 e4m3 scales) — fold it here, before the nonlinearity.
            ops::nvfp4_silu_mul_scaled(
                ctx.gpu,
                self.nvfp4_silu_scaled_k,
                gate_out,
                up_out,
                gate_out,
                self.weights.gate_proj.weight_scale_2,
                self.weights.up_proj.weight_scale_2,
                m * inter,
                stream,
            )?;
        } else {
            ops::silu_mul(
                ctx.gpu,
                self.act_mul,
                gate_out,
                up_out,
                gate_out,
                m * inter,
                stream,
            )?;
        }

        // W4A4 opt #1: quantize the down input (SiLU(gate)*up, `[M, inter]`) to NVFP4.
        if fp4_prefill {
            ops::quantize_bf16_to_nvfp4(
                ctx.gpu,
                self.quantize_nvfp4_k,
                gate_out,
                nvfp4_a_packed,
                nvfp4_a_scale,
                m,
                inter,
                stream,
            )?;
        }
        // Q4_K opt: quantize the down input (SiLU(gate)*up, `[M, inter]`) to q8_1.
        // Skip when the hybrid routes down to faith2 (it does its own int8 requant).
        if q4k_prefill && !down_faith2 {
            ops::quantize_act_q8_1(
                ctx.gpu,
                self.q4k_quant_act_k,
                gate_out,
                q4k_a,
                m,
                inter,
                stream,
            )?;
        }
        // FP4-MMQ down (two-step fallback, only when the fused kernel is absent):
        // quantize the down input (SiLU(gate)*up, `[M, inter]`) to block_fp4_mmq.
        if fp4mmq_down && !fused_down_quant {
            ops::nvfp4_mmq_quantize_act(
                ctx.gpu,
                self.nvfp4_quant_act_k,
                gate_out,
                fp4_y,
                m,
                inter,
                stream,
            )?;
        }
        // down_proj GEMM: [M, inter] → [M, H]
        // ($fp4cell is a placeholder — the FP4-MMQ arm is gated off by `false` below;
        // down stays on the default path in the FP4-MMQ hybrid.)
        let output = ctx.buffers.moe_output();
        w4_gemm!(
            &self.weights.down_proj,
            self.weights.down_proj_t,
            &self.int8_down,
            &self.q4k_down,
            &self.fp4mmq_down,
            fp4mmq_down,
            gate_out,
            output,
            h,
            inter,
            false
        );
        ffn_step!("down_proj", t_ffn);
        // FP4-MMQ down: fold the down-projection's per-tensor scale2 (no SiLU-mul here;
        // the consumer is the residual add).
        if fp4mmq_down {
            ops::nvfp4_scale_bf16(
                ctx.gpu,
                self.nvfp4_scale_k,
                output,
                self.weights.down_proj.weight_scale_2,
                m * h,
                stream,
            )?;
        }

        Ok(())
    }

    /// Batched forward (per-token loop). Used by forward_batched in model loop.
    pub fn forward_batched(
        &self,
        input: DevicePtr,
        num_tokens: usize,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        self.forward_prefill(input, num_tokens, ctx, stream)
    }
}

fn native_k2_uses_batch2(has_bf16: bool, has_batch2_kernel: bool) -> bool {
    has_bf16 && has_batch2_kernel
}

/// Native BF16/FP8 layers do not own usable NVFP4 fallback weights. Their
/// small-batch path must therefore use the format-aware prefill dispatcher.
fn native_small_batch_uses_prefill(has_bf16: bool, has_fp8: bool) -> bool {
    has_bf16 || has_fp8
}

#[cfg(test)]
mod tests {
    use super::{fp4mmq_prefill_decision, native_k2_uses_batch2, native_small_batch_uses_prefill};

    #[test]
    fn fp4mmq_prefill_is_opt_in() {
        // Default off even when every handle and SiLU are present —
        // job 369: W4A16 beats W4A4 on perplexity and chunk invariance.
        assert!(!fp4mmq_prefill_decision(None, true, true));
        assert!(fp4mmq_prefill_decision(Some("1"), true, true));
        // Presence-only values do not enable it.
        for v in ["0", "true", "yes", ""] {
            assert!(!fp4mmq_prefill_decision(Some(v), true, true));
        }
        // Preconditions still gate the opt-in.
        assert!(!fp4mmq_prefill_decision(Some("1"), false, true));
        assert!(!fp4mmq_prefill_decision(Some("1"), true, false));
    }

    #[test]
    fn bf16_k2_requires_weights_and_the_read_once_kernel() {
        assert!(native_k2_uses_batch2(true, true));
        assert!(!native_k2_uses_batch2(true, false));
        assert!(!native_k2_uses_batch2(false, true));
        assert!(!native_k2_uses_batch2(false, false));
    }

    #[test]
    fn native_small_batches_never_dispatch_null_nvfp4_placeholders() {
        assert!(native_small_batch_uses_prefill(true, false));
        assert!(native_small_batch_uses_prefill(false, true));
        assert!(native_small_batch_uses_prefill(true, true));
        assert!(!native_small_batch_uses_prefill(false, false));
    }
}
