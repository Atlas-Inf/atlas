// SPDX-License-Identifier: AGPL-3.0-only

//! Qwen3.8-Flash-Next low-rank mHC dispatch.
//!
//! Companion to `hyper_connection.rs`, which drives DeepSeek-V4's Sinkhorn
//! mixer. Both families share the `[T, hc_mult, H]` FP32 highway and the same
//! four kernel NAMES — a model shadow overrides the whole
//! `hyper_connection.cu` file, so `qwen3.8-flash-next` resolves
//! `hyper_connection::hc_pre` to the low-rank kernel while
//! `deepseek-v4-flash` resolves it to the Sinkhorn one. The two take
//! DIFFERENT argument lists, which is why the launches live apart.
//!
//! `hc_expand` is byte-identical across both and is not duplicated here.
//!
//! Selection is by WEIGHTS, not by model name: `HcSiteWeights::lowrank`
//! being `Some` is what routes here. A model that somehow carried both would
//! be a load-time bug, not a silent dispatch coin-flip.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use crate::layers::qwen3_attention::HcLowRank;

/// Above this many tokens the collapse goes to the GEMM formulation; at or
/// below it, to the hand-rolled split kernels.
///
/// 8 covers every genuinely decode-shaped call -- T=1 decode, and T=2/3/4 MTP
/// verify (`forward_k2`/`k3`, `forward_atomic_c4`) -- and nothing else. Those
/// are the shapes the split path was written for: its premise is that
/// `grid=[T]` means `grid=[1]` on one SM, which stops being true the moment T
/// reaches the tens.
///
/// This WAS 64, and lowering it to 8 was measured as a 13% REGRESSION
/// (2026-08-30, TTFT_GAP.md 6b). That measurement was real and its conclusion
/// -- "the hand-rolled path beats the tensor-core GEMM at these shapes" -- was
/// wrong. Two of `hc_pre_gemm`'s three projections were launching on THREE and
/// ONE CTA of a 48-SM part (`gemm_raw` emits a 128x128 output tile, and N is
/// 320 and 4), so lowering the gate moved short prefills onto two starved
/// kernels. With those routed by machine-fill in `hc_gemm` the collapse is
/// 9-60x faster on exactly those projections and the premise holds again.
///
/// A prefill is chunked (96 + tail here), so the TAIL chunk is what this gate
/// decides: at 64 a 118-token prompt ran its 22-token tail on the split path
/// for 27.7 ms of a 422 ms window.
pub(super) const HC_DECODE_MAX_T: u32 = 8;

/// `ATLAS_HC_DECODE_MAX_T`: deploy-time override for the decode split cut
/// (default `HC_DECODE_MAX_T`); A/Bs e.g. T=8 mHC on the GEMM path.
pub(super) fn hc_decode_max_t() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("ATLAS_HC_DECODE_MAX_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(HC_DECODE_MAX_T)
    })
}

/// `ATLAS_QWEN4EXP_NO_HC_GEMM=1`: revert the large-T collapse to the fused
/// FP32 kernel (deploy-time kill switch; the GEMM path rounds `normed` to
/// BF16 before the projections).
use super::hyper_connection_lowrank_gemm::hc_fast;
use super::hyper_connection_lowrank_prefill::hc_pre_gemm;
use super::hyper_connection_lowrank_split::{HC_V_POST_BLOCK, hc_pre_split, hc_vec_aligned};

pub(super) fn hc_gemm_disabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_QWEN4EXP_NO_HC_GEMM").as_deref() == Ok("1"))
}

/// Collapse the `hc_mult` streams to one, and emit the per-stream injection
/// weights the matching [`hc_post_lowrank`] needs.
///
/// `streams [T, hc, H] -> y_out [T, H]`, `inj_out [T, hc]`.
#[allow(clippy::too_many_arguments)]
pub fn hc_pre_lowrank(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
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
) -> Result<()> {
    anyhow::ensure!(
        !w.inject_w.is_null(),
        "hc_pre_lowrank needs block_inject_weight; a site loaded without one \
         is the model-level mixer and must use hc_head_lowrank"
    );
    // SMALL T (decode): three multi-block launches instead of the fused
    // kernel, whose grid=[T] means grid=[1] at decode — one block, one SM,
    // ~13 MB of weights per call (measured 2.0 ms; the whole token was
    // 96 x that). The fused kernel stays for prefill, where grid=[T]
    // already fills the machine and skips the global round trip.
    //
    // THRESHOLD. This was `<= 64`, chosen for decode shapes — but a short
    // PREFILL also has num_tokens <= 64, so a 60-token prompt took the
    // decode path while a 65-token one took the tensor-core GEMM. That split
    // is where the short-prefill cost lived: `hc_pre_down` + `hc_pre_finish`
    // measured 143 ms, 31% of a 60-token prefill (nsys 2026-08-30), both
    // running FP32 warp loops with a single dependent accumulator chain per
    // lane — ~19x off the roofline for what is a 393 MFLOP GEMM.
    //
    // The split path's own premise says when it stops applying: it exists
    // because "grid=[T] means grid=[1] at decode - one block, one SM". At
    // T=60, grid=[60] already fills a 48-SM part, so the premise is false and
    // the GEMM formulation — which the comment below notes was written
    // precisely because "47% of prefill was this collapse running as FP32
    // warp loops" — is the right one.
    //
    // 8 covers every genuinely decode-shaped call: T=1 decode, and T=2/3/4
    // MTP verify (forward_k2/k3, forward_atomic_c4). Above that we are in
    // prefill and want the GEMM.
    //
    // NOTE this makes short prefills numerically CONSISTENT with long ones
    // rather than introducing a new regime: the GEMM path rounds `normed` to
    // BF16, and every prefill over 64 tokens already took it. A 60- and a
    // 65-token prompt previously ran different arithmetic.
    // ATLAS_QWEN4EXP_PREFILL_ROWINV + _BF16_PROJ: the decode collapse at
    // every width.
    if super::qwen4exp_rowinv::hc_collapse(
        streams,
        w,
        y_out,
        inj_out,
        scratch,
        num_tokens,
        hidden_size,
        hc_mult,
        norm_eps,
        stream,
    )? {
        return Ok(());
    }
    // ATLAS_QWEN4EXP_PREFILL_ROWINV: the prefill formulation at every width.
    let split = num_tokens <= hc_decode_max_t() && !super::qwen4exp_rowinv::active();
    if split && !scratch.is_null() {
        return hc_pre_split(
            gpu,
            streams,
            w,
            y_out,
            inj_out,
            scratch,
            num_tokens,
            hidden_size,
            hc_mult,
            norm_eps,
            /* inject */ true,
            None,
            stream,
        );
    }
    // LARGE T (prefill): tensor-core GEMM formulation — 47% of prefill was
    // this collapse running as FP32 warp loops. Kill switch reverts to the
    // fused kernel below.
    if !scratch.is_null() && !hc_gemm_disabled() {
        return hc_pre_gemm(
            gpu,
            streams,
            w,
            y_out,
            inj_out,
            scratch,
            num_tokens,
            hidden_size,
            hc_mult,
            norm_eps,
            /* inject */ true,
            None,
            stream,
        );
    }
    // Block 1024 + dynamic shared for the staged normed vector [hc*H] and
    // the rank vector — the warp-cooperative core. This launch WAS the whole
    // decode budget at block 256 with per-thread serial rows (4.5 ms/call,
    // x96 calls/token); see the kernel's PERFORMANCE SHAPE note.
    let smem = (hc_mult * hidden_size + w.rank as u32) * 4;
    KernelLaunch::new(gpu, kernel)
        .grid([num_tokens, 1, 1])
        .block([1024, 1, 1])
        .shared_mem(smem)
        .arg_ptr(streams)
        .arg_ptr(w.norm_w)
        .arg_ptr(w.down_w)
        .arg_ptr(w.up_w)
        .arg_ptr(w.inject_w)
        .arg_ptr(y_out)
        .arg_ptr(inj_out)
        .arg_u32(hidden_size)
        .arg_u32(hc_mult)
        .arg_u32(w.rank as u32)
        .arg_f32(norm_eps)
        .launch(stream)
}

/// The model-level mixer (`use_combine=False`): the same collapse with no
/// injection vector.
///
/// This is also the model's FINAL NORMALIZATION — the checkpoint ships no
/// `model.norm.weight` because `hc_norm` here plays that role.
#[allow(clippy::too_many_arguments)]
pub fn hc_head_lowrank(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    streams: DevicePtr,
    w: &HcLowRank,
    y_out: DevicePtr,
    scratch: DevicePtr,
    num_tokens: u32,
    hidden_size: u32,
    hc_mult: u32,
    norm_eps: f32,
    stream: u64,
) -> Result<()> {
    // ATLAS_QWEN4EXP_PREFILL_ROWINV + _BF16_PROJ: the decode collapse at
    // every width.
    if super::qwen4exp_rowinv::hc_collapse(
        streams,
        w,
        y_out,
        DevicePtr::NULL,
        scratch,
        num_tokens,
        hidden_size,
        hc_mult,
        norm_eps,
        stream,
    )? {
        return Ok(());
    }
    // ATLAS_QWEN4EXP_PREFILL_ROWINV: the prefill formulation at every width.
    let split = num_tokens <= hc_decode_max_t() && !super::qwen4exp_rowinv::active();
    if split && !scratch.is_null() {
        return hc_pre_split(
            gpu,
            streams,
            w,
            y_out,
            DevicePtr::NULL,
            scratch,
            num_tokens,
            hidden_size,
            hc_mult,
            norm_eps,
            /* inject */ false,
            None,
            stream,
        );
    }
    // Same GEMM formulation as hc_pre — the head is the identical collapse
    // minus the injection GEMM (hc_pre_mix skips inj on a null inj_pre).
    if !scratch.is_null() && !hc_gemm_disabled() {
        return hc_pre_gemm(
            gpu,
            streams,
            w,
            y_out,
            DevicePtr::NULL,
            scratch,
            num_tokens,
            hidden_size,
            hc_mult,
            norm_eps,
            /* inject */ false,
            None,
            stream,
        );
    }
    let smem = (hc_mult * hidden_size + w.rank as u32) * 4;
    KernelLaunch::new(gpu, kernel)
        .grid([num_tokens, 1, 1])
        .block([1024, 1, 1])
        .shared_mem(smem)
        .arg_ptr(streams)
        .arg_ptr(w.norm_w)
        .arg_ptr(w.down_w)
        .arg_ptr(w.up_w)
        .arg_ptr(y_out)
        .arg_u32(hidden_size)
        .arg_u32(hc_mult)
        .arg_u32(w.rank as u32)
        .arg_f32(norm_eps)
        .launch(stream)
}

/// Inject the block output back into every stream:
/// `out[t, s*H + d] = residual[t, s*H + d] + block_out[t, d] * inj[t, s]`.
///
/// Note there is no `comb` argument: DeepSeek mixes streams with a full
/// `[hc, hc]` combine matrix on the way back, Qwen scales by one scalar per
/// stream. Passing a combine matrix here would not type-check, which is the
/// point of keeping the two launches separate.
#[allow(clippy::too_many_arguments)]
pub fn hc_post_lowrank(
    gpu: &dyn GpuBackend,
    kernel: KernelHandle,
    block_out: DevicePtr,
    residual: DevicePtr,
    inj: DevicePtr,
    out: DevicePtr,
    num_tokens: u32,
    hidden_size: u32,
    hc_mult: u32,
    stream: u64,
) -> Result<()> {
    // ATLAS_QWEN4EXP_HC_FAST: four d per thread over (T, H/4/block) blocks
    // instead of one block per token. Elementwise, so bit-identical.
    if hc_fast() && hidden_size.is_multiple_of(4) && hc_vec_aligned(&[block_out, residual, out]) {
        let k_vec = crate::layers::try_kernel(gpu, "hyper_connection", "hc_post_vec");
        if k_vec.0 != 0 {
            return KernelLaunch::new(gpu, k_vec)
                .grid([num_tokens, (hidden_size / 4).div_ceil(HC_V_POST_BLOCK), 1])
                .block([HC_V_POST_BLOCK, 1, 1])
                .arg_ptr(block_out)
                .arg_ptr(residual)
                .arg_ptr(inj)
                .arg_ptr(out)
                .arg_u32(hidden_size)
                .arg_u32(hc_mult)
                .launch(stream);
        }
    }
    KernelLaunch::new(gpu, kernel)
        .grid([num_tokens, 1, 1])
        .block([256, 1, 1])
        .arg_ptr(block_out)
        .arg_ptr(residual)
        .arg_ptr(inj)
        .arg_ptr(out)
        .arg_u32(hidden_size)
        .arg_u32(hc_mult)
        .launch(stream)
}
