// SPDX-License-Identifier: AGPL-3.0-only

//! Model-side kernel-path levers, resolved once and then carried.
//!
//! The second of the two lever categories on [`crate::layer::ForwardContext`]:
//!
//! * [`super::GemmDispatch`] — which GEMM implementation each projection takes.
//! * [`ModelLevers`] — everything else the model's kernel paths branch on:
//!   the SSM/GDN recurrence variant, FFN routing, MoE quantization, LoRA
//!   application mode, diagnostics.
//!
//! Both were `OnceLock<bool>` statics reading `ATLAS_*` at first touch. Two
//! problems with that, and only the first is about hot-swap:
//!
//! 1. A static outlives the model whose flags it encodes. Load a second model
//!    whose recipe sets different levers and the process keeps taking the
//!    previous model's branches — silently, because a cached `bool` cannot
//!    report that it is stale.
//! 2. It hides the dependency. A function that reads the environment through a
//!    static declares nothing in its signature, cannot be exercised with a
//!    different configuration without mutating the process, and gives the
//!    compiler nothing to check.
//!
//! Carrying it fixes both, and a site that forgets the field fails to build.

/// Kernel-path levers for one loaded model.
///
/// Plain `Copy` data resolved from the environment at model construction. Group
/// membership follows the subsystem the lever steers, so a reader can see at a
/// glance which part of the forward pass a flag reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ModelLevers {
    // ── SSM / GDN recurrence ──
    /// Route GDN qkvz/out_proj decode through the checkpoint's native
    /// per-row FP8 weights (`qkvz_fp8w_rowwise`/`out_proj_fp8w_rowwise`,
    /// `dense_gemv_fp8w` family) — `ATLAS_GDN_FP8_DECODE=1`, opt-IN.
    /// Requires the rowwise weights to be installed (per-row FP8 checkpoint +
    /// tp=1); the dispatch sites additionally check `Fp8PerRow` before firing.
    pub gdn_fp8_decode: bool,
    /// Keep GDN recurrent state in registers across the prefill chunk loop.
    /// Default ON (the fold that shipped in PR #369, −7.25 % wall); the env var
    /// is an opt-OUT, which is why the field is stored positively and the
    /// resolution inverts it.
    pub gdn_regresident: bool,
    /// Batched FLA path for multi-sequence GDN decode.
    pub gdn_batched_fla: bool,
    /// WY17 GDN recurrence variant. Ships ON; `ATLAS_GDN_WY17=0` opts out.
    pub gdn_wy17: bool,
    /// WY-N GDN recurrence variant. Ships ON; `ATLAS_GDN_WYN=0` opts out.
    pub gdn_wyn: bool,
    /// Wide verify on the hybrid expert layout reads each expert once for all
    /// rows (`MoeLayer::forward_rows_t`) instead of looping over the rows.
    /// HIP enables the tiled-row arm statically; other backends keep it off.
    pub moe_t_rows: bool,
    /// Deferred SSM commit. Ships ON; `ATLAS_GDN_DEFERRED_COMMIT=0` opts out:
    /// wyN verify writes no per-token Hi_t snapshots nor the final H;
    /// `gated_delta_rule_commit` replays the accepted prefix from the live
    /// H0 instead. Cuts ~(K-1)×64 KB of state writes per (seq, v-head,
    /// layer) at accept-count ~2; kernel entry is load-fixed so verify
    /// CUDA-graph capture is unaffected. Same outputs, same committed
    /// state bit-for-bit — replay shares `gated_delta_rule_wyn_impl`.
    pub gdn_deferred_commit: bool,

    // ── FFN / MoE ──
    /// Lossless single-warp decode GEMV (`w4a16_gemv_sw`, `w4a16_gemv_dual_sw`).
    /// Ships ON; `ATLAS_NO_GEMV_SW=1` restores the 64-thread kernels.
    pub gemv_sw: bool,
    /// Route decode FFN through the tile GEMM rather than the scalar GEMV.
    pub decode_ffn_via_gemm: bool,
    /// Small-M FFN GEMM tile shape. Ships ON; `ATLAS_FFN_SMALLM=0` opts out.
    pub ffn_small_m: bool,
    /// Small-M W4A16 row-GEMV for M <= 17 FFN passes (DFlash verify) on
    /// targets that ship it (strix-hip). Numerics-changing (fp32 summation
    /// order), so opt-in: `ATLAS_FFN_ROWGEMV=1`.
    pub ffn_rowgemv: bool,
    /// FP4 holo layout for the MoE down projection.
    pub holo_moe_down_fp4: bool,
    /// FP4 holo layout for the MoE gate/up projections.
    pub holo_moe_gateup_fp4: bool,
    /// Collect per-layer MoE expert-union statistics. Diagnostic.
    pub moe_union_stats: bool,
    /// Routed NVFP4 MoE prefill on BF16 tensor cores with register dequant
    /// (`moe_bf16mma_prefill.cu`) where the target ships it. Opt-in.
    pub moe_prefill_bf16mma: bool,
    /// Dense NVFP4 MLP and FP8 GDN projection prefill on BF16 tensor cores
    /// with register dequant (`dense_bf16mma_prefill.cu`) where the target
    /// ships it. Opt-in.
    pub dense_prefill_bf16mma: bool,
    /// Under `dense_prefill_bf16mma`: those kernels serve every row count,
    /// not only prefill-sized ones (below 32 rows chat decode / verify
    /// batches keep their small-M kernels). Not from the environment: a
    /// score pass sets it on its own copy, so a request's rows take the same
    /// kernels whether it runs alone or merged into a bigger pass.
    pub dense_prefill_any_rows: bool,

    // ── Attention ──
    /// Dense qwen3_5 full-attention q/k/v/o kept native FP8 on CUDA
    /// ([`DENSE_NATIVE_FP8_ATTN`], `weight_loader/qwen35_dense/attn_fp8.rs`);
    /// their multi-row GEMVs then also chunk past 16 rows
    /// (`ops::fp8_rows_plan`). Opt-in.
    pub dense_native_fp8_attn: bool,
    /// Contiguous-attention path for the DFlash head.
    pub dflash_contig_attn: bool,
    /// Official Lightning product: preserve sequential Mamba recurrence during
    /// K-row verify while retaining batched projection staging.
    pub lightning_mamba_exact_recurrence: bool,
    /// Official Lightning product: use the scalar W8A16 input projection per
    /// verify row. The existing batch4 kernel is not byte-identical at K=4.
    pub lightning_mamba_scalar_in_proj: bool,
    /// qwen4_exp: every K-row verify row runs the kernels serial decode runs,
    /// bit for bit (`ATLAS_QWEN4EXP_EXACT_VERIFY=1`; design in
    /// `model/qwen4exp_exact_verify.rs`). Not from the environment directly:
    /// `TransformerModel::new` sets it for a qwen4_exp model only.
    pub qwen4exp_exact_verify: bool,
    /// Every row of a K=2..4 single-sequence verify runs serial decode's
    /// arithmetic: `qwen4exp_exact_verify`, or the dense qwen3_5 lever
    /// (`ATLAS_EXACT_VERIFY=1`, `model/exact_verify.rs`). Set by
    /// `TransformerModel::new`; the ops both models share read this one.
    pub exact_verify: bool,
    /// The widest single-sequence verify the dense lever makes exact
    /// (`model::exact_verify::max_rows`: 4 for MTP, 16 beside a DFlash
    /// drafter); 0 when the lever is off. Set by `TransformerModel::new`.
    pub exact_verify_rows: u32,
    /// The dense exact verify extended to rows of several sequences
    /// (`ATLAS_EXACT_VERIFY=1` with `ATLAS_SKINNY_MMA=1` on qwen3_5,
    /// `model::exact_verify::batch_lever`): every row of a batched
    /// multi-sequence decode or verify, up to
    /// [`crate::model::exact_verify::BATCH_MAX_ROWS`] rows, runs serial
    /// decode's arithmetic, so `Model::batch_verify_bit_exact` holds. Set by
    /// `TransformerModel::new`.
    pub dense_batch_exact: bool,
    /// qwen4_exp: the MTP verify ceiling in drafts (`ATLAS_QWEN4EXP_MTP_DEPTH`,
    /// `model/qwen4exp_mtp_depth.rs`), overriding the GDN layers' default 1.
    /// Set by `TransformerModel::new` for a qwen4_exp model only.
    pub qwen4exp_mtp_depth: Option<usize>,
    /// qwen4_exp: every row of a batched multi-sequence step runs the kernels
    /// single-sequence decode runs, bit for bit, with the per-row collectives
    /// batched (`ATLAS_QWEN4EXP_BATCH_FAST=1`; design in
    /// `model/qwen4exp_batch_fast.rs`). Set by `TransformerModel::new` for a
    /// qwen4_exp model only.
    pub qwen4exp_batch_fast: bool,
    /// `ATLAS_QWEN4EXP_BATCH_FAST_BISECT` (diagnostic, 0 = off): components of
    /// the exact batching lane forced back to one single-row launch per row
    /// (`model/qwen4exp_batch_fast.rs`, `BISECT_*`). Set with the lane.
    pub qwen4exp_batch_bisect: u32,
    /// qwen4_exp, under `qwen4exp_batch_fast`: the small per-row kernels of a
    /// batched step (MoE top-k and weighted-sum blend, the GDN mixer's four
    /// small kernels per sequence) as one multi-row launch each, every row's
    /// bytes the single-row kernel's (`ATLAS_QWEN4EXP_BATCH_SMALL=1`; design
    /// in `model/qwen4exp_batch_fast.rs`). Set with the lane.
    pub qwen4exp_batch_small: bool,
    /// Exact persistent K-row Mamba-2 verify (`mamba2_ssm_verify_exact_
    /// persistent`): decode's own column mapping, ±200 clamp and reduction
    /// order, with H held in shared memory across the K loop. Opt-in via
    /// ATLAS_MAMBA_VERIFY_EXACT, or armed by proposer-install policy for
    /// targets that disable the fused kernel.
    pub mamba_verify_exact: bool,
    /// Fused K-row Mamba-2 verify (`mamba2_ssm_verify`). Opt-out:
    /// `ATLAS_NO_MAMBA_VERIFY_FUSED` (presence-gated), or cleared at
    /// proposer install for targets whose fused verify isn't bit-exact
    /// (nemotron_h_omni).
    pub mamba_verify_fused: bool,

    // ── LoRA ──
    /// Apply LoRA eagerly at load instead of at each forward.
    pub lora_eager: bool,
    /// Allow hot rotation of LoRA adapters.
    pub lora_rotate: bool,

    // ── Diagnostics ──
    /// K=4 chain-widening diagnostics.
    pub k4_diag: bool,
    /// Per-layer hidden-state norm dumps on the Gemma-4 decode path. Heavy —
    /// one device-to-host copy per layer.
    pub gemma4_diag: bool,

    // ── Attention (cont.) ──
    /// BF16 tensor-core attention projections: dequant FP4 to BF16 and use a
    /// BF16 MMA instead of the default path, which crushes activations to FP8
    /// E4M3. Removes the FP8 prefill perturbation on those projections.
    pub bf16_tc_proj: bool,
    /// Configured max decode batch (`--max-batch-size`), the reference count
    /// the split-K attention split count is pinned to. Not from the
    /// environment: `TransformerModel::new` writes it from the serve arg.
    ///
    /// It pins DETERMINISM — the online-softmax split-merge is
    /// non-associative, so a sequence decoded alone must see the same
    /// reduction tree as one co-batched with fifteen others. Held in a
    /// `OnceLock` it was also idempotent, so a second model with a different
    /// max batch would silently keep the first model's split count.
    pub max_decode_seqs: u32,
    /// `ATLAS_MTP_SHADOW_TOPK=k` (0 = off, clamped to 8): the drafter D2Hs
    /// its logits and logs the top-k candidates. Observational only.
    pub shadow_topk: usize,
    /// `ATLAS_KV_POISON=1` — fill a fresh KV block with NaN instead of zero,
    /// the discriminator for the "unwritten fresh tail block read"
    /// hypothesis. A diagnostic that changes what the kernels READ, so it
    /// must not leak across a swap.
    pub kv_poison: bool,
    /// MTP drafter context policy (`ATLAS_NO_DRAFTER_CONTEXT` /
    /// `ATLAS_DRAFTER_PREFILL_ONLY`), resolved and logged once per model.
    /// The two halves are coupled — prefill without carry is a measured
    /// −927 ms/turn loss — so they travel as one value.
    pub drafter: crate::model::drafter_context::DrafterContext,
}

/// `ATLAS_QWEN4EXP_BATCH_FAST_BISECT` bits: each forces one component of a
/// batched step to single-row launches, one per row, as C1 runs them.
/// MoE experts per row (`forward_row_local`), the EP reduce still batched.
pub const BISECT_MOE_ROWS: u32 = 1;
/// MoE through `forward` per row: per-row experts AND per-row all-reduce.
pub const BISECT_MOE_FORWARD: u32 = 2;
/// mHC collapse (`hc_pre`, `hc_head`) one row a launch.
pub const BISECT_HC: u32 = 4;
/// GDN mixer through `ssm_forward` per sequence (projections, recurrence,
/// per-row TP all-reduce), the C1 mixer.
pub const BISECT_GDN: u32 = 8;
/// Attention Q/K/V and o_proj: the single-row GEMVs per row.
pub const BISECT_ATTN_PROJ: u32 = 16;
/// Attention core: the per-row phase (`qsa_rows.rs`, bs=1 a row).
pub const BISECT_ATTN_ROWS: u32 = 32;
/// LM head: `dense_gemv_bf16` per row.
pub const BISECT_HEAD: u32 = 64;
/// Verify-row MoE dedup (`forward_rows_t`): per-row expert launches on the
/// transposed tables instead of the `_t_rows` union kernels.
pub const BISECT_MOE_T_ROWS: u32 = 128;

/// The native FP8 dense attention lever ([`ModelLevers::dense_native_fp8_attn`]).
pub const DENSE_NATIVE_FP8_ATTN: &str = "ATLAS_DENSE_NATIVE_FP8_ATTN";

/// Opt-IN: off unless the variable is exactly `1`.
fn opt_in(var: &str) -> bool {
    std::env::var(var).ok().as_deref() == Some("1")
}

/// Opt-OUT: on unless the variable is exactly `0`.
fn opt_out(var: &str) -> bool {
    std::env::var(var).ok().as_deref() != Some("0")
}

/// Opt-IN accepting `true` as well as `1` — the LoRA levers' original spelling.
fn opt_in_truthy(var: &str) -> bool {
    std::env::var(var).is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

impl ModelLevers {
    /// [`Self::from_env`]'s opt-in rule (on only when `var` is exactly `1`),
    /// for load-time sites that run before a model carries its levers.
    pub fn opt_in(var: &str) -> bool {
        opt_in(var)
    }

    /// `ATLAS_QWEN4EXP_BATCH_FAST_BISECT` bit `bit` is set (lane on).
    pub fn batch_bisect(&self, bit: u32) -> bool {
        self.qwen4exp_batch_fast && self.qwen4exp_batch_bisect & bit != 0
    }

    /// The dense exact verify (`ATLAS_EXACT_VERIFY=1` on qwen3_5): the generic
    /// lever without the qwen4_exp one, for the ops only the dense model
    /// routes differently.
    pub fn dense_exact_verify(&self) -> bool {
        self.exact_verify && !self.qwen4exp_exact_verify
    }

    /// The widest exact forward under the dense lever (at least the MTP 4):
    /// the single-sequence verify's, or under [`Self::dense_batch_exact`] the
    /// widest batched multi-sequence step's.
    fn dense_exact_max_rows(&self) -> u32 {
        if self.dense_batch_exact {
            return crate::model::exact_verify::BATCH_MAX_ROWS as u32;
        }
        self.exact_verify_rows
            .max(crate::model::exact_verify::MAX_ROWS as u32)
    }

    /// Whether a `rows`-row forward is one the dense exact lever covers
    /// (2..=[`Self::exact_verify_rows`] rows of one sequence, or under
    /// [`Self::dense_batch_exact`] up to `BATCH_MAX_ROWS` rows of any number
    /// of sequences), so the ops take their row-exact arms at that width.
    pub fn dense_exact_rows(&self, rows: usize) -> bool {
        self.dense_exact_verify() && (2..=self.dense_exact_max_rows() as usize).contains(&rows)
    }

    /// The batch the paged-decode split-K count is pinned to
    /// (`qwen3_attention::split_ref_seqs`). Under the dense exact verify it is
    /// at least the widest exact forward, so serial decode (1 row) and every
    /// K-row verify, single- or multi-sequence, reduce attention over the
    /// same split count (`split_ref_seqs` takes the larger of the pin and the
    /// row count, and no exact forward has more rows than the pin).
    pub fn attn_split_ref_seqs(&self) -> u32 {
        if self.dense_exact_verify() {
            self.max_decode_seqs.max(self.dense_exact_max_rows())
        } else {
            self.max_decode_seqs
        }
    }

    /// Rows one launch of a multi-row mHC collapse may take under the exact
    /// batching lane (0: unchunked, the lane off): the split path's 8, or one
    /// row a launch under `BISECT_HC`.
    pub fn qwen4exp_hc_rows(&self) -> u32 {
        match (self.qwen4exp_batch_fast, self.batch_bisect(BISECT_HC)) {
            (false, _) => 0,
            (true, true) => 1,
            (true, false) => super::HC_SPLIT_MAX_ROWS,
        }
    }

    /// Resolve from the environment. Called once, when the model is built.
    pub fn from_env() -> Self {
        let lightning_lossless_target = opt_in("ATLAS_LIGHTNING_LOSSLESS_TARGET");
        let levers = Self {
            max_decode_seqs: 1,
            shadow_topk: crate::speculative::shadow_topk(),
            kv_poison: std::env::var("ATLAS_KV_POISON").as_deref() == Ok("1"),
            drafter: crate::model::drafter_context::resolve_from_env(),
            // `ATLAS_NO_GDN_REGRESIDENT` is a kill switch, so the variable is
            // negative and the field is positive: `!= "1"` means on.
            gdn_regresident: std::env::var("ATLAS_NO_GDN_REGRESIDENT").as_deref() != Ok("1"),
            gdn_batched_fla: opt_in("ATLAS_GDN_BATCHED_FLA"),
            gdn_fp8_decode: opt_in("ATLAS_GDN_FP8_DECODE"),
            moe_t_rows: false,
            // Opt-OUT — these three ship ON.
            gdn_wy17: opt_out("ATLAS_GDN_WY17"),
            gdn_wyn: opt_out("ATLAS_GDN_WYN"),
            gdn_deferred_commit: opt_out("ATLAS_GDN_DEFERRED_COMMIT"),
            ffn_small_m: opt_out("ATLAS_FFN_SMALLM"),
            ffn_rowgemv: opt_in("ATLAS_FFN_ROWGEMV"),
            gemv_sw: super::gemv_sw::gemv_sw_from(
                std::env::var("ATLAS_NO_GEMV_SW").ok().as_deref(),
            ),
            decode_ffn_via_gemm: opt_in("ATLAS_DECODE_FFN_VIA_GEMM"),
            // These two accept `true` as well as `1`.
            holo_moe_down_fp4: opt_in_truthy("ATLAS_HOLO_MOE_DOWN_FP4"),
            holo_moe_gateup_fp4: opt_in_truthy("ATLAS_HOLO_MOE_GATEUP_FP4"),
            moe_union_stats: opt_in("ATLAS_MOE_UNION_STATS"),
            moe_prefill_bf16mma: opt_in("ATLAS_MOE_PREFILL_BF16MMA"),
            dense_prefill_bf16mma: opt_in("ATLAS_DENSE_PREFILL_BF16MMA"),
            dense_prefill_any_rows: false,
            dense_native_fp8_attn: opt_in(DENSE_NATIVE_FP8_ATTN),
            dflash_contig_attn: opt_in("ATLAS_DFLASH_CONTIG_ATTN"),
            // Product installation also arms these. The explicit model-load
            // diagnostic lets a no-spec control use identical target arithmetic.
            lightning_mamba_exact_recurrence: lightning_lossless_target,
            lightning_mamba_scalar_in_proj: lightning_lossless_target,
            // Model-specific: `TransformerModel::new` sets it.
            qwen4exp_exact_verify: false,
            exact_verify: false,
            exact_verify_rows: 0,
            dense_batch_exact: false,
            qwen4exp_mtp_depth: None,
            qwen4exp_batch_fast: false,
            qwen4exp_batch_bisect: 0,
            qwen4exp_batch_small: false,
            // Presence-gated: any value disables.
            mamba_verify_fused: std::env::var_os("ATLAS_NO_MAMBA_VERIFY_FUSED").is_none(),
            mamba_verify_exact: opt_in("ATLAS_MAMBA_VERIFY_EXACT"),
            lora_eager: opt_in_truthy("ATLAS_LORA_EAGER"),
            lora_rotate: opt_in_truthy("ATLAS_LORA_ROTATE"),
            k4_diag: opt_in("ATLAS_K4_DIAG"),
            // Accepts `true` as well as `1`.
            gemma4_diag: opt_in_truthy("ATLAS_DIAG_GEMMA4"),
            // Presence-gated, not value-gated: any value enables it.
            bf16_tc_proj: std::env::var_os("ATLAS_BF16_TC_PROJ").is_some(),
        };
        if levers.gdn_deferred_commit {
            tracing::info!(
                "GDN deferred commit on (default; ATLAS_GDN_DEFERRED_COMMIT=0 opts out):                  wyN verify stores nothing; accepted prefix replayed from H0"
            );
        }
        levers
    }

    /// What a build resolves to with no `ATLAS_*` set — every opt-in off, the
    /// one opt-out lever on. Tests construct a context with this instead of
    /// mutating the process environment.
    pub fn defaults() -> Self {
        Self {
            max_decode_seqs: 1,
            shadow_topk: 0,
            kv_poison: false,
            drafter: crate::model::drafter_context::DrafterContext::BOTH,
            gdn_regresident: true,
            gdn_wy17: true,
            gdn_wyn: true,
            ffn_small_m: true,
            gemv_sw: true,
            gdn_deferred_commit: true,
            mamba_verify_fused: true,
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_opt_out_lever_is_on_by_default_and_every_opt_in_is_off() {
        let d = ModelLevers::defaults();
        // Six levers ship ON. Getting one of these senses backwards is a
        // silent behaviour change, which is why they are pinned here.
        assert!(d.gdn_regresident, "PR #369 folded this default-on");
        assert!(d.gdn_wy17 && d.gdn_wyn, "opt-OUT via =0");
        assert!(d.ffn_small_m, "opt-OUT via =0");
        assert!(
            d.gemv_sw,
            "lossless SW GEMV ships ON; ATLAS_NO_GEMV_SW=1 kills"
        );
        assert!(!d.gdn_batched_fla);
        assert!(!d.decode_ffn_via_gemm);
        assert!(!d.lora_eager);
        assert!(!d.k4_diag);
        assert!(!d.dense_native_fp8_attn);
        assert!(
            d.gdn_deferred_commit,
            "ATLAS_GDN_DEFERRED_COMMIT ships ON; =0 opts out"
        );
    }

    #[test]
    fn derive_default_is_not_the_shipped_default() {
        // Guard against reaching for `ModelLevers::default()` and silently
        // turning off a lever that ships on. `defaults()` is the shipped shape.
        assert_ne!(ModelLevers::default(), ModelLevers::defaults());
        assert!(!ModelLevers::default().gdn_regresident);
    }

    #[test]
    fn two_models_can_hold_different_levers() {
        // The property a static could not have.
        let a = ModelLevers::defaults();
        let b = ModelLevers {
            gdn_batched_fla: true,
            ..ModelLevers::defaults()
        };
        assert_ne!(a, b);
        assert!(!a.gdn_batched_fla && b.gdn_batched_fla);
    }
}
