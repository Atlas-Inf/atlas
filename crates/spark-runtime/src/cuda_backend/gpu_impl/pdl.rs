// SPDX-License-Identifier: AGPL-3.0-only

//! Programmatic dependent launch (PDL) gating: which kernel targets and
//! kernels are launched with PDL, and under which switch.
//!
//! Each PDL target names its switches, each with its own kernel list:
//! GLM-5.3-Flash under `ATLAS_PDL=1` ([`PDL_KERNELS`]), Qwen3.8-Flash-Next
//! under `ATLAS_QWEN4EXP_PDL=1` ([`QWEN4EXP_PDL_KERNELS`]), Ricursive Ripple
//! under `ATLAS_RICURSIVE_PDL=1` ([`RICURSIVE_PDL_KERNELS`]), Qwen3.8-27B under
//! `ATLAS_QWEN38_PDL=1` (prefill, [`QWEN38_PDL_KERNELS`]) and, separately,
//! `ATLAS_QWEN38_PDL_DECODE=1` (the decode chain,
//! [`QWEN38_PDL_DECODE_KERNELS`]), DeepSeek-V4.1-Flash under
//! `ATLAS_DSV41_PDL=1` (`pdl_dsv41.rs`), and Inkling 2 Mini always
//! ([`ALWAYS_ON`]: its decode chain, [`INKLING2_PDL_KERNELS`]). A kernel launches with PDL when a switch
//! that is on lists it. A list is its target's own: a `common/` kernel that
//! waits for one target's sake is launched with PDL only where a target lists
//! it (without the launch attribute its `griddepcontrol` instructions are
//! no-ops).

use std::sync::OnceLock;

#[path = "pdl_dsv41.rs"]
mod dsv41;
use dsv41::DSV41_PDL_KERNELS;

#[path = "pdl_glm53.rs"]
mod glm53;
use glm53::PDL_KERNELS;

/// A kernel target with PDL-entered kernels: its name and its switches. Every
/// copy of a kernel any of its lists names, in the kernels the target serves,
/// starts with `atlas_pdl_enter()`; launching any other kernel with PDL would
/// let it read its predecessor's output early.
pub(super) struct PdlTarget {
    pub(super) model: &'static str,
    pub(super) switches: &'static [PdlSwitch],
}

/// One PDL switch of a target: set to `1`, the kernels it lists launch with
/// PDL. A target's switches are independent; a kernel on two lists launches
/// with PDL when either is on.
pub(super) struct PdlSwitch {
    pub(super) name: &'static str,
    pub(super) kernels: &'static [&'static str],
}

impl PdlTarget {
    /// Whether any of this target's lists names `func_name`.
    #[cfg(test)]
    pub(super) fn lists(&self, func_name: &str) -> bool {
        self.switches.iter().any(|s| s.kernels.contains(&func_name))
    }

    /// Whether `func_name` launches with PDL when the switches `on` reports
    /// as set are on.
    fn pdl_kernel_with(&self, func_name: &str, on: impl Fn(&str) -> bool) -> bool {
        self.switches
            .iter()
            .any(|s| on(s.name) && s.kernels.contains(&func_name))
    }
}

pub(super) const PDL_TARGETS: &[PdlTarget] = &[
    PdlTarget {
        model: "glm-5.3-flash",
        switches: &[PdlSwitch {
            name: "ATLAS_PDL",
            kernels: PDL_KERNELS,
        }],
    },
    PdlTarget {
        model: "qwen3.8-flash-next",
        switches: &[PdlSwitch {
            name: "ATLAS_QWEN4EXP_PDL",
            kernels: QWEN4EXP_PDL_KERNELS,
        }],
    },
    QWEN4_35B_PDL_TARGET,
    PdlTarget {
        model: "ricursive-ripple-65b",
        switches: &[PdlSwitch {
            name: "ATLAS_RICURSIVE_PDL",
            kernels: RICURSIVE_PDL_KERNELS,
        }],
    },
    PdlTarget {
        model: "deepseek-v4.1-flash",
        switches: &[PdlSwitch {
            name: "ATLAS_DSV41_PDL",
            kernels: DSV41_PDL_KERNELS,
        }],
    },
    PdlTarget {
        model: "qwen3.8-27b",
        switches: &[
            PdlSwitch {
                name: "ATLAS_QWEN38_PDL",
                kernels: QWEN38_PDL_KERNELS,
            },
            PdlSwitch {
                name: "ATLAS_QWEN38_PDL_DECODE",
                kernels: QWEN38_PDL_DECODE_KERNELS,
            },
        ],
    },
    PdlTarget {
        model: "inkling-2-mini",
        switches: &[PdlSwitch {
            name: ALWAYS_ON,
            kernels: INKLING2_PDL_KERNELS,
        }],
    },
    PdlTarget {
        model: "nemochonk-nano",
        switches: &[PdlSwitch {
            name: "ATLAS_NEMOCHONK_PDL",
            kernels: NEMOCHONK_PDL_KERNELS,
        }],
    },
];

/// The name of a switch that is always on for its target: no environment
/// variable, the list launches with PDL whenever that target is served.
pub(super) const ALWAYS_ON: &str = "";

fn switch_on(name: &str) -> bool {
    name == ALWAYS_ON || std::env::var(name).as_deref() == Ok("1")
}

static PDL_TARGET: OnceLock<Option<&'static PdlTarget>> = OnceLock::new();

/// Record the served kernel target before any kernel handle is resolved.
pub fn configure_pdl(target_model: &str) {
    let served = PDL_TARGETS.iter().find(|t| t.model == target_model);
    for other in PDL_TARGETS.iter().filter(|t| t.model != target_model) {
        for switch in other
            .switches
            .iter()
            .filter(|s| s.name != ALWAYS_ON && switch_on(s.name))
        {
            tracing::warn!(
                "{}=1 ignored: it enables PDL for kernel target {}, not {target_model}",
                switch.name,
                other.model
            );
        }
    }
    let _ = PDL_TARGET.set(served);
}

fn target() -> Option<&'static PdlTarget> {
    PDL_TARGET.get().copied().flatten()
}

/// One of the served target's PDL switches is `1`: launch the kernels it
/// lists with programmatic dependent launch. Read once, after
/// [`configure_pdl`].
pub fn pdl_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| target().is_some_and(|t| t.switches.iter().any(|s| switch_on(s.name))))
}

/// Whether `func_name` launches with PDL: a switch of the served target that
/// is on lists it.
pub(super) fn pdl_kernel(func_name: &str) -> bool {
    pdl_enabled() && target().is_some_and(|t| t.pdl_kernel_with(func_name, switch_on))
}

/// Qwen3.8-Flash-Next (`ATLAS_QWEN4EXP_PDL=1`): the single-token decode chain
/// of a GDN layer, an attention layer and the MoE, as `atlas_pdl_enter()`
/// kernels. Not listed, on purpose: the RDMA one-shot all-reduce
/// (`rdma_oneshot_bf16` and `rdma_chain_bf16`, see their kernel note), the
/// routed-expert GEMVs, the QSA indexer and cuBLASLt. A kernel after an
/// unlisted one (or after a copy or memset) simply launches when its
/// predecessor completes.
pub(super) const QWEN4EXP_PDL_KERNELS: &[&str] = &[
    // The corrected-RNE weight converter of the draft copies enters first.
    "quantize_bf16_to_nvfp4_weight_rne",
    // mHC (ATLAS_QWEN4EXP_HC_FAST) and the fused seam.
    "hc_pre_stage_vec",
    "hc_pre_down_vec",
    "hc_pre_down_vec8",
    "hc_pre_finish_vec",
    "hc_pre_finish_vec8",
    "hc_pre_down_vec_rows",
    "hc_pre_finish_vec_rows",
    "hc_pre_down_vec_wide",
    "hc_post_vec",
    "hc_post_stage_vec",
    "hc_mma_down",
    "hc_mma_down_rows",
    "hc_mma_finish",
    "hc_mma_finish_rows",
    // GDN mixer: projections, the four small kernels and their fused twin.
    "dense_gemv_bf16",
    "dense_gemv_fp8w",
    "w4a16_gemv",
    "w4a16_gemv_sw",
    "dense_gemv_ba_gates",
    "causal_conv1d_update_l2norm_f32",
    "gated_delta_rule_decode_f32",
    "gated_rms_norm_f32_input_sigmoid",
    "qwen4exp_gdn_decode_fused",
    // The hardcoded repeat-2 twin of the fused GDN decode (`_r2`): only ever
    // launched on the qwen4-35b-a3b overlay (which also lists it), but it
    // shares this source file, so it is listed here too.
    "qwen4exp_gdn_decode_fused_r2",
    "qwen4exp_gdn_decode_fused_r2_bf16",
    // Attention mixer.
    "w4a16_gemv_qg",
    "w4a16_gemv_dual",
    "rms_norm",
    "rope_forward_mrope_interleaved",
    "rope_forward_mrope_interleaved_yarn",
    "reshape_and_cache_flash",
    "paged_decode_attn",
    "sigmoid_gate_mul",
    // MoE glue around the expert GEMVs, and the fused EP blend + post.
    "moe_topk_softmax",
    "moe_weighted_sum_blend",
    "moe_batched_blend",
    "moe_blend_hc_post",
    "bf16_add_inplace",
];

/// Ricursive Ripple: the DFlash verify chain. The small-M GEMVs touch their
/// weight panels into L2 during the wait (`atlas_pdl_enter_touch`); the rest
/// enter with `atlas_pdl_enter()`.
pub(super) const RICURSIVE_PDL_KERNELS: &[&str] = &[
    "bf16_gemv_m32",
    "fp8_gemv_m32",
    "w4a4_gemv_m32_bn32",
    "w4a4_gemv_m32_bn16",
    "silu_mul_clamp20",
    "value_residual_lerp",
    "rms_norm_vanilla_strided",
    "quantize_bf16_to_nvfp4",
    "rms_norm_vanilla",
    "paged_decode_attn",
    "reshape_and_cache_flash",
    "sigmoid_gate_mul",
];

/// Qwen3.8-27B (`ATLAS_QWEN38_PDL=1`, kernels of qwen3.6-27b's tree): the
/// dense prefill GEMMs with their activation quantizers and the GDN BA gates
/// (`dense_bf16mma_prefill.cu`, `gdn_ba_gates_prefill.cu`), and the prefill
/// glue that already enters first. The prefill norms, the GDN scan and conv,
/// and prefill attention are not PDL-entered: a listed kernel after one of
/// them launches when it completes. The decode chain has its own switch
/// ([`QWEN38_PDL_DECODE_KERNELS`]).
pub(super) const QWEN38_PDL_KERNELS: &[&str] = &[
    "dense_bf16mma_gate_up_silu",
    "dense_bf16mma_nvfp4",
    "dense_bf16mma_fp8",
    "dense_w4a4_gate_up_silu",
    "dense_w4a4_nvfp4",
    "dense_w4a8_gate_up_silu",
    "dense_w4a8_nvfp4",
    "dense_w4a8_gate_up_silu_mx",
    "dense_w4a8mx_nvfp4",
    "dense_w4a8ws_gate_up_silu",
    "dense_w4a8ws_nvfp4",
    "dense_w4a4ws_gate_up_silu",
    "dense_w4a4ws_nvfp4",
    "dense_w4a4wsl_gate_up_silu",
    "dense_w4a4wsl_nvfp4",
    "dense_w8a8_fp8",
    "dense_w8a8_fp8t",
    "dl_quant_nvfp4",
    "dl_quant_nvfp4_kt",
    "dl_quant_fp8",
    "gdn_ba_gates_prefill",
    "gdn_ba_gates_prefill_small",
    "bf16_residual_add",
    "rope_forward_mrope_interleaved",
    "reshape_and_cache_flash",
];

/// Qwen3.8-27B decode (`ATLAS_QWEN38_PDL_DECODE=1`, independent of
/// `ATLAS_QWEN38_PDL`): the single-token chain of a GDN layer, an attention
/// layer (FP8 and BF16 KV) and the dense FFN, the final norm and the LM head,
/// each `atlas_pdl_enter()` first. PDL is a property of the kernel, so a
/// listed kernel also launches with PDL where prefill or verify calls it.
/// Not listed: argmax and sampling (after the graph, behind a copy) and the
/// arms a default decode does not take (`--gdn-fused-norm`,
/// `ATLAS_NO_DECODE_SPLIT_SILU`, the TC/batch GEMV tiers).
pub(super) const QWEN38_PDL_DECODE_KERNELS: &[&str] = &[
    // Layer input norm and the residual + post-mixer norm.
    "rms_norm_residual",
    "residual_add_rms_norm",
    // GDN mixer: projections (FP8 block / NVFP4 / per-row FP8 / BF16), the
    // four small kernels.
    "w8a16_gemv",
    "w4a16_gemv",
    "w4a16_gemv_sw",
    "dense_gemv_fp8w",
    "dense_gemv_bf16",
    "dense_gemv_ba_gates",
    "causal_conv1d_update_l2norm_f32",
    "gated_delta_rule_decode_f32",
    "gated_rms_norm_f32_input",
    // Their fused twin (ATLAS_QWEN38_DECODE_FUSE).
    "qwen35_gdn_decode_fused",
    // Attention mixer: Q+gate and K/V GEMVs, q/k norm, MRoPE, the KV write
    // and paged decode attention (split-K and its reduce), the output gate.
    "w4a16_gemv_qg",
    "w4a16_gemv_dual",
    "rms_norm",
    "rope_forward_mrope_interleaved",
    "reshape_and_cache_flash",
    "reshape_and_cache_flash_fp8",
    "paged_decode_attn",
    "paged_decode_attn_fp8",
    "paged_decode_attn_splitk_fp8",
    "paged_decode_attn_reduce_fp8",
    "sigmoid_gate_mul",
    // Dense FFN: gate/up, SiLU-mul, down (the plain and `_sw` arms), and the
    // residual add.
    "w4a16_gemv_dual_sw",
    "moe_silu_mul",
    "bf16_residual_add",
    // The row-invariant tensor-core twins of the GEMVs above
    // (ATLAS_SKINNY_MMA), which take their place in decode and verify.
    "skinny_w4a16_t1",
    "skinny_w4a16_t2",
    "skinny_qg_t1",
    "skinny_qg_t2",
    "skinny_w8a16_t1",
    "skinny_w8a16_t2",
    // Their wide arms past 16 rows (batched decode and verify).
    "skinny_w4a16_w4",
    "skinny_w4a16_w8",
    "skinny_w4a16_w16",
    "skinny_w4a16_x8",
    "skinny_qg_w4",
    "skinny_qg_w8",
    "skinny_qg_w16",
    "skinny_qg_x8",
    "skinny_w8a16_w4",
    "skinny_w8a16_w8",
    "skinny_w8a16_w16",
];

#[cfg(test)]
#[path = "pdl_tests.rs"]
mod tests;

#[path = "pdl_inkling2.rs"]
mod inkling2;
use inkling2::INKLING2_PDL_KERNELS;

#[path = "pdl_qwen4_35b.rs"]
mod qwen4_35b;
use qwen4_35b::QWEN4_35B_PDL_TARGET;

#[path = "pdl_nemochonk.rs"]
mod nemochonk;
use nemochonk::NEMOCHONK_PDL_KERNELS;
