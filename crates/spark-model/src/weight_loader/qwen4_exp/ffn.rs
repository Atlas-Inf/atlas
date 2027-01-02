// SPDX-License-Identifier: AGPL-3.0-only

//! The per-layer MoE block: 512 routed experts, top-10, plus a shared expert
//! and its sigmoid gate.
//!
//! This is `load_moe_qwen35` verbatim. Both the naming
//! (`mlp.gate`, `mlp.shared_expert.{gate,up,down}_proj`,
//! `mlp.shared_expert_gate`, `mlp.experts.{e}.{gate,up,down}_proj`) and the
//! on-disk quantization (standard ModelOpt NVFP4: packed E2M1 `weight`,
//! per-16 E4M3 `weight_scale`, per-tensor F32 `weight_scale_2`) are identical
//! to Qwen3.5/3.6 MoE. The expert COUNT and widths differ — 512 x 640 here
//! against 256 x 512 there — but those come from `config`, not from the
//! loader, so nothing needs re-deriving.
//!
//! The router (`mlp.gate`) is left BF16 and runtime-quantized to NVFP4 only
//! for the non-native-FP8 path, matching qwen35. Its precision matters more
//! than its size: at 512 experts the top-10 weights cluster tightly, and a
//! 4-bit ULP wider than that spread cannot tell them apart.
//!
//! FP4-Local keeps the shared expert MXFP8: it is the one expert every token
//! goes through, so the BF16-expand + NVFP4 requant the fused path would
//! impose is not paid here. The routed experts stay on `quantized_any`
//! exactly as every other pack.

use anyhow::{Context, Result};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::GpuBackend;
use spark_runtime::weights::{WeightDtype, WeightStore};

use crate::layers::ops::{Mxfp8Proj, Mxfp8ProjKernels, Mxfp8Scratch};
use crate::layers::{DenseFfnLayer, FfnComponent, MoeLayer};
use crate::weight_map::{
    Fp8ExpertWeight, Fp8Weight, Mxfp8Weight, Nvfp4Variant, WeightQuantFormat, dense_auto,
    load_dense_ffn, load_moe_qwen35, load_moe_qwen35_fp8_experts, quantize_to_nvfp4,
};
use spark_runtime::gpu::DevicePtr;

use super::mx8_common;

fn row_invariant_router_decision(
    fp4_local: bool,
    native_fp8_routed: bool,
    bf16_router: bool,
    router_nvfp4: bool,
) -> bool {
    (fp4_local || native_fp8_routed || bf16_router) && !router_nvfp4
}

fn null_shared_for_bf16(native_shared: bool, native_fp8_routed: bool, bf16_shared: bool) -> bool {
    native_shared || native_fp8_routed || bf16_shared
}

/// FFN dispatcher for the layer loop: Qwen3.8-Flash-Next ships `num_experts`
/// in config, so `num_experts == 0` is the dense backbone (Qwen4-35B, H=5120) —
/// a plain SwiGLU via the shared dense-FFN loader at `intermediate_size`.
/// Everything else in the layer (HC, GDN, QSA, PLE) is config-shaped already.
pub(super) fn build_ffn(
    store: &WeightStore,
    lp: &str,
    config: &ModelConfig,
    gpu: &dyn GpuBackend,
    variant: Nvfp4Variant,
    mx8_scratch: &mut Option<Mxfp8Scratch>,
) -> Result<FfnComponent> {
    if config.num_experts == 0 {
        return build_dense(store, lp, config, gpu, variant);
    }
    build_moe(store, lp, config, gpu, variant, mx8_scratch)
}

pub(super) fn build_dense(
    store: &WeightStore,
    lp: &str,
    config: &ModelConfig,
    gpu: &dyn GpuBackend,
    variant: Nvfp4Variant,
) -> Result<FfnComponent> {
    let absmax_k = gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?;
    let quantize_k = gpu.kernel("quantize_nvfp4", super::mode::weight_quantizer()?)?;
    let stream = gpu.default_stream();
    let weights = load_dense_ffn(
        store, lp, gpu, variant, absmax_k, quantize_k, stream, config,
    )
    .with_context(|| format!("qwen4_exp: dense MLP block at {lp}"))?;
    Ok(FfnComponent::Dense(
        DenseFfnLayer::new(weights, gpu, &config.model_type)
            .with_context(|| format!("qwen4_exp: dense MLP layer at {lp}"))?,
    ))
}

/// `true` when the shared expert sits in the store as checkpoint-native MXFP8
/// (FP4-Local) or as BF16 with opt-in `ATLAS_QWEN4EXP_BF16_TO_MXFP8` enabled.
fn mxfp8_shared(store: &WeightStore, lp: &str, inter: usize, h: usize) -> Result<bool> {
    let key = format!("{lp}.mlp.shared_expert.gate_proj.weight");
    let Ok(w) = store.get(&key) else {
        return Ok(false);
    };
    if w.dtype == WeightDtype::FP8E4M3 {
        for (proj, n, k) in [
            ("gate_proj", inter, h),
            ("up_proj", inter, h),
            ("down_proj", h, inter),
        ] {
            let [_, _] =
                mx8_common::module(store, &format!("{lp}.mlp.shared_expert.{proj}"), n, k)?;
        }
        return Ok(true);
    }
    if mx8_common::bf16_to_mx8_gdn()
        && crate::layers::moe::shared_mxfp8_requested()
        && w.dtype == WeightDtype::BF16
        && h.is_multiple_of(mx8_common::MX8_GROUP)
        && inter.is_multiple_of(mx8_common::MX8_GROUP)
    {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            if !mx8_common::bf16_present(store, &format!("{lp}.mlp.shared_expert.{proj}")) {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    Ok(false)
}

pub(super) fn build_moe(
    store: &WeightStore,
    lp: &str,
    config: &ModelConfig,
    gpu: &dyn GpuBackend,
    variant: Nvfp4Variant,
    mx8_scratch: &mut Option<Mxfp8Scratch>,
) -> Result<FfnComponent> {
    let h = config.hidden_size;
    let absmax_k = gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?;
    let quantize_k = gpu.kernel("quantize_nvfp4", "quantize_bf16_to_nvfp4")?;
    let stream = gpu.default_stream();
    let inter = config.shared_expert_intermediate_size;
    let native_shared = mxfp8_shared(store, lp, inter, h)?;
    let native_fp8_routed = store
        .get(&format!("{lp}.mlp.experts.0.gate_proj.weight"))
        .map(|w| w.dtype == WeightDtype::FP8E4M3)
        .unwrap_or(false)
        && store.contains(&format!("{lp}.mlp.experts.0.gate_proj.weight_scale_inv"))
        && std::env::var("ATLAS_FORCE_NVFP4_MOE").as_deref() != Ok("1");
    let bf16_router = store
        .get(&format!("{lp}.mlp.gate.weight"))
        .is_ok_and(|w| w.dtype == WeightDtype::BF16);
    let bf16_shared = !native_shared
        && !native_fp8_routed
        && ["gate_proj", "up_proj", "down_proj"].iter().all(|proj| {
            store
                .get(&format!("{lp}.mlp.shared_expert.{proj}.weight"))
                .is_ok_and(|w| w.dtype == WeightDtype::BF16)
                && !store.contains(&format!("{lp}.mlp.shared_expert.{proj}.weight_packed"))
        });
    let null_shared = null_shared_for_bf16(native_shared, native_fp8_routed, bf16_shared);

    let weights = load_moe_qwen35(
        store,
        lp,
        config.num_experts,
        gpu,
        config,
        variant,
        absmax_k,
        quantize_k,
        stream,
        native_fp8_routed,
        null_shared,
    )
    .with_context(|| format!("qwen4_exp: MoE block at {lp}"))?;

    // FP4-Local and official FP8 checkpoints ship mlp.gate as BF16;
    // requantizing it to NVFP4 is a lossy detour. Route on the shipped BF16
    // gate unless ATLAS_QWEN4EXP_ROUTER_NVFP4=1 asks for the old path (logged
    // as lossy).
    let fp4_local = !crate::weight_map::modelopt_local::host_decode_modules(config).is_empty();
    let router_nvfp4 = std::env::var("ATLAS_QWEN4EXP_ROUTER_NVFP4").as_deref() == Ok("1");
    let row_invariant_router =
        row_invariant_router_decision(fp4_local, native_fp8_routed, bf16_router, router_nvfp4);
    let gate_nvfp4 = if row_invariant_router {
        tracing::info!("qwen4_exp: router gate on shipped BF16 weight (gate_nvfp4=None)");
        None
    } else {
        if fp4_local && router_nvfp4 {
            tracing::warn!("ATLAS_QWEN4EXP_ROUTER_NVFP4=1: lossy requant of the BF16 router");
        }
        Some(quantize_to_nvfp4(
            &weights.gate,
            config.num_experts,
            h,
            gpu,
            absmax_k,
            quantize_k,
            stream,
        )?)
    };

    let mut moe = MoeLayer::new(weights, config.num_experts, gate_nvfp4, gpu, config)?;
    if native_fp8_routed {
        let fp8_experts =
            load_moe_qwen35_fp8_experts(store, lp, config.num_experts, gpu, config)
                .with_context(|| format!("qwen4_exp: native FP8 routed experts at {lp}"))?;
        let null_fw = Fp8Weight {
            weight: DevicePtr::NULL,
            row_scale: DevicePtr::NULL,
            n: 0,
            k: 0,
            scale_format: WeightQuantFormat::Fp8BlockScaled,
        };
        let null_shared = Fp8ExpertWeight {
            gate_proj: null_fw,
            up_proj: null_fw,
            down_proj: null_fw,
        };
        moe.set_fp8_experts(&fp8_experts, null_shared, gpu)?;
        if !native_shared {
            let sp = format!("{lp}.mlp.shared_expert");
            let se_gate = dense_auto(store, &format!("{sp}.gate_proj.weight"), gpu)?;
            let se_up = dense_auto(store, &format!("{sp}.up_proj.weight"), gpu)?;
            let se_down = dense_auto(store, &format!("{sp}.down_proj.weight"), gpu)?;
            moe.set_bf16_shared_expert(se_gate, se_up, se_down)?;
        }
    } else {
        if bf16_shared {
            tracing::info!("qwen4_exp: shared expert on shipped BF16 weights (gate/up/down dense)");
            let sp = format!("{lp}.mlp.shared_expert");
            let se_gate = dense_auto(store, &format!("{sp}.gate_proj.weight"), gpu)?;
            let se_up = dense_auto(store, &format!("{sp}.up_proj.weight"), gpu)?;
            let se_down = dense_auto(store, &format!("{sp}.down_proj.weight"), gpu)?;
            moe.set_bf16_shared_expert(se_gate, se_up, se_down)?;
        }
        // The routed prefill's W4A4 activation scales (`moe::w4a4_scales`).
        moe.load_w4a4_scales(store, &format!("{lp}.mlp"), config, gpu)?;
    }
    if row_invariant_router {
        moe.set_row_invariant_bf16_router();
    }
    if native_shared && crate::layers::moe::shared_mxfp8_requested() {
        moe.set_native_mxfp8_shared_expert(super::shared_mx8::load(store, lp, config, gpu)?)?;
    } else if native_shared {
        let m = |proj: &str, n: usize, k: usize| -> Result<Mxfp8Proj> {
            let [w, s] =
                mx8_common::module(store, &format!("{lp}.mlp.shared_expert.{proj}"), n, k)?;
            Ok(Mxfp8Proj {
                w: Mxfp8Weight {
                    tiled: false,
                    data: w,
                    scales: s,
                },
                n: n as u32,
                k: k as u32,
            })
        };
        // Gate‖up row-concatenated `[2*inter, h]` twin: one `mxfp8_proj` pass
        // then `fused_silu_mul` on the `[m, 2*inter]` layout for the ≤32-row
        // bands; the unfused trio stays for the prefill arm.
        let [gw, gs] = mx8_common::module(
            store,
            &format!("{lp}.mlp.shared_expert.gate_proj"),
            inter,
            h,
        )?;
        let [uw, us] =
            mx8_common::module(store, &format!("{lp}.mlp.shared_expert.up_proj"), inter, h)?;
        // The gate‖up rows land in ONE contiguous `[2*inter, h]` weight (and
        // `[2*inter, h/32]` scale) buffer: `gate_proj`/`up_proj` are views into
        // its halves, and the ≤32-row fused arm streams it in a single pass.
        // The store originals are reclaimed — no duplicate bytes stay resident.
        let gu_w = gpu.alloc(2 * inter * h)?;
        gpu.copy_d2d(gw, gu_w, inter * h)?;
        gpu.copy_d2d(uw, gu_w.offset(inter * h), inter * h)?;
        let gu_s = gpu.alloc(2 * inter * (h / 32))?;
        gpu.copy_d2d(gs, gu_s, inter * (h / 32))?;
        gpu.copy_d2d(us, gu_s.offset(inter * (h / 32)), inter * (h / 32))?;
        for proj in ["gate_proj", "up_proj"] {
            for t in ["weight", "weight_scale"] {
                store.reclaim(gpu, &format!("{lp}.mlp.shared_expert.{proj}.{t}"))?;
            }
        }
        let view = |rows_off: usize| Mxfp8Proj {
            w: Mxfp8Weight {
                tiled: false,
                data: gu_w.offset(rows_off * h),
                scales: gu_s.offset(rows_off * (h / 32)),
            },
            n: inter as u32,
            k: h as u32,
        };
        let gate_up = Some(crate::layers::moe::Mxfp8GateUp {
            proj: Mxfp8Proj {
                w: Mxfp8Weight {
                    tiled: false,
                    data: gu_w,
                    scales: gu_s,
                },
                n: (2 * inter) as u32,
                k: h as u32,
            },
            gate_up_out: gpu.alloc(32 * 2 * inter * 2)?,
            silu_mul: crate::layers::try_kernel(gpu, "gemm", "fused_silu_mul"),
        });
        // The shared MXFP8 BF16 prefill scratch: the MoE runs after the
        // layer's attention/GDN on the same stream, so the transient buffer
        // is never live twice.
        let scratch = mx8_common::scratch_for(mx8_scratch, config, gpu)?;
        moe.set_mxfp8_shared_expert(
            view(0),
            view(inter),
            m("down_proj", h, inter)?,
            gate_up,
            Mxfp8ProjKernels::resolve(gpu)?,
            scratch,
        )?;
    }
    Ok(FfnComponent::Moe(moe))
}

#[cfg(test)]
mod tests {
    use super::{null_shared_for_bf16, row_invariant_router_decision};

    #[test]
    fn bf16_router_is_preserved_unless_nvfp4_is_explicit() {
        assert!(row_invariant_router_decision(false, false, true, false));
        assert!(!row_invariant_router_decision(false, false, true, true));
        assert!(!row_invariant_router_decision(false, false, false, false));
    }

    #[test]
    fn bf16_shared_expert_uses_the_null_fused_slot() {
        assert!(null_shared_for_bf16(false, false, true));
        assert!(null_shared_for_bf16(true, false, false));
        assert!(null_shared_for_bf16(false, true, false));
        assert!(!null_shared_for_bf16(false, false, false));
    }
}
