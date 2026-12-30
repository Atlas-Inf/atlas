// SPDX-License-Identifier: AGPL-3.0-only

//! Weight-upload omission policy for loaders with specialized weight handling.

use atlas_core::config::ModelConfig;

use crate::cli;

/// ModelOpt NVFP4 ships one 0-dim F32 scalar per quantized projection. On
/// Qwen3.8-Flash-Next that is ~74k four-byte allocations (48 layers x 512
/// experts x 3 projections), each taking a full allocation granule — GBs of
/// padding for values the w4a16 path never reads. The NVFP4 loader already
/// treats the key as optional (`if store.contains(..) else NULL`), so not
/// uploading them is identical to loading a checkpoint that never had them.
///
/// Deliberately an ALLOW-LIST, not a blanket skip: `step3p7` reads
/// `input_scale` on its own loader path, and silently withholding a tensor a
/// loader DOES read is exactly the class of bug that stays invisible until
/// the output is subtly wrong.
pub(crate) fn skip_activation_scales(config: &ModelConfig) -> bool {
    matches!(config.model_type.as_str(), "qwen4_exp")
}

/// Whether this model's loader builds no MTP head, so `mtp.*` need not be
/// uploaded at all.
///
/// Measured, not estimated: `mtp.*` on this checkpoint is 5.21 GB (31 tensors,
/// 5.03 GB of which is the stacked BF16 expert pair) — not the ~1.5 GB an
/// earlier note claimed. That is 3.5x the figure the original drop was argued
/// against, and on a box where 0.90 utilization is already near the boot floor
/// it is the difference between a usable KV cache and none.
pub(crate) fn skip_mtp(config: &ModelConfig, args: &cli::ServeArgs) -> bool {
    // qwen4_exp now BUILDS an MTP head, but only under `--speculative`
    // (`weight_loader/qwen4_exp/mtp.rs`). Without the flag the `mtp.*` upload is
    // 5.21 GB of BF16 held resident for nothing, which on a 119.6 GB unified box
    // comes straight out of the KV cache. With the flag it is the drafter, on
    // rank 0 only (`factory::build`): every other rank skips it as well.
    let qwen4_exp = matches!(config.model_type.as_str(), "qwen4_exp")
        && (!args.speculative || config.ep_rank != 0);
    // The dense hybrid under `--dflash`: the DFlash drafter is the only
    // proposer, so an MTP head would be built only to be replaced (its BF16
    // weights, 0.85 GB on the 27B, and a private KV pool as large as 1/16 of
    // the target's, left allocated for the life of the process).
    let dense_dflash = config.model_type == "qwen3_5" && args.dflash && !args.speculative;
    qwen4_exp || dense_dflash
}
