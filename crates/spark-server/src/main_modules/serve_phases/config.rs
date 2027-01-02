// SPDX-License-Identifier: AGPL-3.0-only

//! Config / model-dir / vocab-cap helpers.

use std::path::Path;

use anyhow::{Context, Result};

use atlas_core::config::ModelConfig;

use crate::cli;

pub(crate) fn configure_attn_projection(config: &mut ModelConfig, dtype: &str) -> Result<()> {
    anyhow::ensure!(
        dtype != "fp8" || config.model_type == "hy_v4_flash",
        "--attn-proj-dtype fp8 is currently supported only by HY4"
    );
    config.attn_proj_bf16 = dtype == "bf16";
    if let Some(hy4) = &mut config.hy4 {
        hy4.attention_projection_fp8 = dtype == "fp8";
    }
    Ok(())
}

pub(crate) fn merge_sidecar_quant_config(model_dir: &Path, config: &mut ModelConfig) {
    if config.quantization_config.is_some() {
        return;
    }
    let hf_quant_path = model_dir.join("hf_quant_config.json");
    if !hf_quant_path.exists() {
        return;
    }
    match std::fs::read_to_string(&hf_quant_path) {
        Ok(raw_hq) => {
            let wrapped = format!(r#"{{"quantization_config":{raw_hq}}}"#);
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&wrapped) {
                config.quantization_config = atlas_core::config::parse_quantization_config(&v);
            }
        }
        Err(e) => tracing::warn!("Failed to read sibling hf_quant_config.json: {e}"),
    }
}

pub(crate) fn load_model_config(model_dir: &Path) -> Result<(ModelConfig, String)> {
    let config_path = model_dir.join("config.json");
    let params_path = model_dir.join("params.json");

    // Bare-GGUF directory (no config.json/params.json): synthesize the config
    // from the GGUF metadata block. Weight loading already routes to GgufLoader.
    if !config_path.exists()
        && !params_path.exists()
        && spark_runtime::weights::find_gguf(model_dir).is_some()
    {
        let config = spark_runtime::weights::config_from_gguf_dir(model_dir)
            .context("Failed to build ModelConfig from GGUF metadata")?;
        tracing::info!(
            "Built ModelConfig from GGUF metadata (model_type={}, layers={}, hidden={})",
            config.model_type,
            config.num_hidden_layers,
            config.hidden_size,
        );
        // No config.json string exists; the only downstream consumer
        // (resolve_model_name) falls back to the directory name.
        return Ok((config, String::new()));
    }

    let config_json = if config_path.exists() {
        std::fs::read_to_string(&config_path)
            .with_context(|| format!("Failed to read {}", config_path.display()))?
    } else if params_path.exists() {
        std::fs::read_to_string(&params_path)
            .with_context(|| format!("Failed to read {}", params_path.display()))?
    } else {
        anyhow::bail!(
            "No config.json, params.json, or .gguf found in {}",
            model_dir.display()
        );
    };
    let config = if params_path.exists() && !config_path.exists() {
        atlas_core::config::parse_mistral_params(&config_json)
            .context("Failed to parse params.json (Mistral format)")?
    } else {
        atlas_core::config::parse_config(&config_json).context("Failed to parse config.json")?
    };
    Ok((config, config_json))
}

pub(crate) fn resolve_model_dir(args: &cli::ServeArgs) -> Result<std::path::PathBuf> {
    use crate::model_resolver;
    if let Some(ref path) = args.model_from_path {
        model_resolver::resolve_model_dir(
            path.to_str().context("Invalid model path")?,
            args.cache_dir.as_deref(),
        )
    } else {
        let model_spec = args
            .model
            .as_deref()
            .context("Either MODEL or --model-from-path is required")?;
        model_resolver::resolve_model_dir(model_spec, args.cache_dir.as_deref())
    }
}

/// The vocabulary size (special tokens included) of `model_dir`'s
/// `tokenizer.json`, if it has one that parses. A full tokenizer parse
/// (~0.27 s for Qwen3.8's 248K vocabulary), so the caller runs it off the
/// critical path and hands the result to [`cap_vocab_size_to_tokenizer`].
pub(crate) fn tokenizer_vocab_size(model_dir: &Path) -> Option<usize> {
    let tok_dir = crate::tokenizer::ChatTokenizer::resolve_tokenizer_dir(model_dir);
    let tok_path = tok_dir.join("tokenizer.json");
    if tok_path.exists() {
        let tok = tokenizers::Tokenizer::from_file(&tok_path).ok()?;
        return Some(tok.get_vocab_size(true));
    }
    let tekken_path = tok_dir.join("tekken.json");
    if tekken_path.exists() {
        return crate::tokenizer::tekken::tekken_vocab_size(&tekken_path);
    }
    None
}

/// Cap `config.vocab_size` to the tokenizer's (from
/// [`tokenizer_vocab_size`]) when the tokenizer's is smaller.
pub(crate) fn cap_vocab_size_to_tokenizer(tok_vocab: Option<usize>, config: &mut ModelConfig) {
    if let Some(tok_vocab) = tok_vocab {
        cap_vocab_size(config, tok_vocab);
    }
}

pub(super) fn cap_vocab_size(config: &mut ModelConfig, tokenizer_vocab: usize) {
    // Ling's reference scores all 157184 checkpoint rows, including five
    // padding IDs beyond the last entry in tokenizer.json.
    if config.model_type != "bailing_moe_v3_vl"
        && tokenizer_vocab > 0
        && tokenizer_vocab < config.vocab_size
    {
        tracing::info!(
            "Capping vocab_size from {} to {} (tokenizer)",
            config.vocab_size,
            tokenizer_vocab,
        );
        config.vocab_size = tokenizer_vocab;
    }
}

/// Where the effective `num_drafts` came from. The CLI → MODEL.toml → engine
/// precedence is explicit (PCND); `apply_model_default_num_drafts` logs per
/// source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NumDraftsSource {
    Cli,
    ModelDefault,
    EngineDefault,
}

/// Resolve the effective draft count. An explicitly passed `--num-drafts`
/// ALWAYS wins — including `--num-drafts 1`: the previous sentinel test
/// (`args.num_drafts == 1` against the clap default) could not tell an
/// explicit 1 from an omitted flag and silently served the MODEL.toml
/// default instead. An omitted flag falls back to MODEL.toml
/// `[behavior].default_num_drafts` when set (> 0), else the engine default.
pub(crate) fn resolve_num_drafts(
    cli_num_drafts: Option<usize>,
    model_default_num_drafts: u32,
) -> (usize, NumDraftsSource) {
    let model_default = (model_default_num_drafts > 0).then_some(model_default_num_drafts as usize);
    match (cli_num_drafts, model_default) {
        (Some(v), _) => (v, NumDraftsSource::Cli),
        (None, Some(md)) => (md, NumDraftsSource::ModelDefault),
        (None, None) => (cli::DEFAULT_NUM_DRAFTS, NumDraftsSource::EngineDefault),
    }
}

pub(crate) fn apply_model_default_num_drafts(
    args: &mut cli::ServeArgs,
    ptx_set: &atlas_kernels::TargetPtxSet,
) {
    let dflash_default = if args.dflash {
        Some(args.resolved_dflash_gamma().saturating_sub(1))
    } else {
        None
    };
    let (effective, source) = if let Some(cli_val) = args.num_drafts {
        (cli_val, NumDraftsSource::Cli)
    } else if let Some(df_val) = dflash_default {
        (df_val, NumDraftsSource::ModelDefault)
    } else if ptx_set.behavior.default_num_drafts > 0 {
        (
            ptx_set.behavior.default_num_drafts as usize,
            NumDraftsSource::ModelDefault,
        )
    } else {
        (cli::DEFAULT_NUM_DRAFTS, NumDraftsSource::EngineDefault)
    };
    match source {
        NumDraftsSource::Cli => {
            let model_default = ptx_set.behavior.default_num_drafts as usize;
            if ptx_set.behavior.default_num_drafts > 0 && model_default != effective {
                tracing::info!(
                    "num_drafts: {} (K={}) from --num-drafts, overriding MODEL.toml default_num_drafts={}",
                    effective,
                    effective + 1,
                    model_default,
                );
            }
        }
        NumDraftsSource::ModelDefault => {
            tracing::info!(
                "num_drafts: using default {} (K={}) — pass --num-drafts to override",
                effective,
                effective + 1,
            );
        }
        NumDraftsSource::EngineDefault => {}
    }
    args.num_drafts = Some(effective);
}

/// SSM snapshots are found through the prefix cache alone, so without it no
/// request can read one: take no slots. They cost 2.4 GB on Qwen3.8-27B, and
/// saving into them split every long prompt at its tail. Runs before the
/// reserve preflight, which holds memory back for them.
pub(crate) fn drop_unreachable_ssm_slots(args: &mut cli::ServeArgs) {
    if !args.enable_prefix_caching {
        args.ssm_cache_slots = 0;
    }
}

/// Resolve the effective DFlash γ. An explicitly passed `--dflash-gamma`
/// ALWAYS wins; an omitted flag falls back to the target's MODEL.toml
/// `[dflash].gamma`, else `DEFAULT_DFLASH_GAMMA` (16, the block_size of
/// every published Qwen3.6-DFlash drafter). Must run BEFORE
/// `apply_model_default_num_drafts` — that function derives the dflash
/// num_drafts default from `resolved_dflash_gamma()`. No-op when
/// `--dflash` is absent: `dflash_gamma` stays `None` and
/// `resolved_dflash_gamma()` is never reached on the non-dflash path.
pub(crate) fn apply_model_default_dflash_gamma(
    args: &mut cli::ServeArgs,
    ptx_set: &atlas_kernels::TargetPtxSet,
) {
    if !args.dflash {
        return;
    }
    let (effective, source) = match (args.dflash_gamma, ptx_set.dflash.as_ref()) {
        (Some(v), _) => (v, NumDraftsSource::Cli),
        (None, Some(d)) => (d.gamma, NumDraftsSource::ModelDefault),
        (None, None) => (cli::DEFAULT_DFLASH_GAMMA, NumDraftsSource::EngineDefault),
    };
    let source_name = match source {
        NumDraftsSource::Cli => "cli",
        NumDraftsSource::ModelDefault => "model_toml",
        NumDraftsSource::EngineDefault => "engine_default",
    };
    tracing::info!("DFlash γ={effective} (source: {source_name})");
    args.dflash_gamma = Some(effective);
}

/// Resolve `--dflash-window-size` like γ: an explicit flag (0 = full
/// attention) always wins; an omitted flag inherits MODEL.toml
/// `[dflash].window_size` when set, else stays `None` so the drafter's own
/// `config.json` `sliding_window` (or `UNIFORM_CTX_WINDOW`) resolves it in
/// `dflash_head::layer_attention::resolve_context_window`.
pub(crate) fn apply_model_default_dflash_window(
    args: &mut cli::ServeArgs,
    ptx_set: &atlas_kernels::TargetPtxSet,
) {
    if !args.dflash || args.dflash_window_size.is_some() {
        return;
    }
    if let Some(d) = ptx_set.dflash.as_ref()
        && d.window_size > 0
    {
        args.dflash_window_size = Some(d.window_size);
        tracing::info!("DFlash window={} (source: model_toml)", d.window_size);
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::{
        NumDraftsSource, apply_model_default_dflash_gamma, apply_model_default_dflash_window,
        drop_unreachable_ssm_slots, resolve_num_drafts,
    };
    use crate::cli::{self, ServeArgs};

    /// The observed dgx2 bug: `--num-drafts 1` on a model with
    /// `default_num_drafts = 3` must serve 1 (K=2), not 3 (K=4).
    #[test]
    fn explicit_cli_value_equal_to_engine_default_beats_model_default() {
        assert_eq!(resolve_num_drafts(Some(1), 3), (1, NumDraftsSource::Cli));
    }

    #[test]
    fn explicit_cli_value_beats_model_default() {
        assert_eq!(resolve_num_drafts(Some(2), 3), (2, NumDraftsSource::Cli));
        assert_eq!(resolve_num_drafts(Some(3), 1), (3, NumDraftsSource::Cli));
    }

    #[test]
    fn omitted_flag_falls_back_to_model_default() {
        assert_eq!(
            resolve_num_drafts(None, 3),
            (3, NumDraftsSource::ModelDefault)
        );
    }

    #[test]
    fn omitted_flag_without_model_default_uses_engine_default() {
        assert_eq!(
            resolve_num_drafts(None, 0),
            (
                crate::cli::DEFAULT_NUM_DRAFTS,
                NumDraftsSource::EngineDefault
            )
        );
    }

    fn ptx_set(dflash_gamma: Option<usize>) -> atlas_kernels::TargetPtxSet {
        atlas_kernels::TargetPtxSet {
            target: atlas_kernels::KernelTarget {
                arch: "sm_121",
                model: "test-model",
                quant: "nvfp4",
            },
            modules: vec![],
            sampling: atlas_kernels::SamplingPresets::default(),
            behavior: atlas_kernels::ModelBehavior::default(),
            model_type_matches: vec![],
            match_names: &[],
            dflash: dflash_gamma.map(|gamma| atlas_kernels::DflashConfig {
                draft_model: "org/drafter",
                gamma,
                window_size: 4096,
                mask_token_id: 0,
                target_layer_ids: &[],
                drop_bf16: false,
            }),
            shadowed_dropped: &[],
            expected_absent: &[],
        }
    }

    fn dflash_args(extra: &[&str]) -> ServeArgs {
        let mut argv = vec!["spark", "org/m", "--dflash"];
        argv.extend_from_slice(extra);
        ServeArgs::parse_from(argv)
    }

    #[test]
    fn snapshot_slots_need_the_prefix_cache_that_finds_them() {
        for (flags, slots) in [
            (&["--ssm-cache-slots", "64"][..], 0),
            (&["--enable-prefix-caching"][..], 16),
            (
                &["--enable-prefix-caching", "--ssm-cache-slots", "64"][..],
                64,
            ),
        ] {
            let argv = ["spark", "org/m"].iter().chain(flags);
            let mut args = ServeArgs::parse_from(argv);
            drop_unreachable_ssm_slots(&mut args);
            assert_eq!(args.ssm_cache_slots, slots, "{flags:?}");
        }
    }

    /// The flag always wins — including over a MODEL.toml that pins a
    /// different γ (the qwen3.8-27b `gamma = 8` pairing).
    #[test]
    fn dflash_gamma_cli_beats_model_toml() {
        let mut args = dflash_args(&["--dflash-gamma", "12"]);
        apply_model_default_dflash_gamma(&mut args, &ptx_set(Some(8)));
        assert_eq!(args.resolved_dflash_gamma(), 12);
    }

    /// The exact bug this fixes: an omitted flag must reach the MODEL.toml
    /// `[dflash].gamma` instead of being sealed by a clap default.
    #[test]
    fn dflash_gamma_falls_back_to_model_toml() {
        let mut args = dflash_args(&[]);
        apply_model_default_dflash_gamma(&mut args, &ptx_set(Some(8)));
        assert_eq!(args.resolved_dflash_gamma(), 8);
    }

    #[test]
    fn dflash_gamma_without_model_toml_uses_engine_default() {
        let mut args = dflash_args(&[]);
        apply_model_default_dflash_gamma(&mut args, &ptx_set(None));
        assert_eq!(args.resolved_dflash_gamma(), cli::DEFAULT_DFLASH_GAMMA);
    }

    /// Without `--dflash` the resolver is a no-op: `dflash_gamma` stays
    /// `None` and nothing panics.
    #[test]
    fn dflash_gamma_untouched_without_dflash_flag() {
        let mut args = ServeArgs::parse_from(["spark", "org/m"]);
        apply_model_default_dflash_gamma(&mut args, &ptx_set(Some(8)));
        assert_eq!(args.dflash_gamma, None);
    }

    fn ptx_set_window(gamma: usize, window_size: usize) -> atlas_kernels::TargetPtxSet {
        let mut set = ptx_set(Some(gamma));
        set.dflash.as_mut().unwrap().window_size = window_size;
        set
    }

    /// An explicit `--dflash-window-size` (including 0 = full attention)
    /// always wins over MODEL.toml `[dflash].window_size`.
    #[test]
    fn dflash_window_cli_beats_model_toml() {
        for flag in ["3072", "0"] {
            let mut args = dflash_args(&["--dflash-window-size", flag]);
            apply_model_default_dflash_window(&mut args, &ptx_set_window(8, 2048));
            assert_eq!(args.dflash_window_size, Some(flag.parse().unwrap()));
        }
    }

    /// The exact bug this fixes: an omitted flag must reach the MODEL.toml
    /// `[dflash].window_size` instead of being sealed by a clap default.
    #[test]
    fn dflash_window_falls_back_to_model_toml() {
        let mut args = dflash_args(&[]);
        apply_model_default_dflash_window(&mut args, &ptx_set_window(8, 2048));
        assert_eq!(args.dflash_window_size, Some(2048));
    }

    /// No flag and no `[dflash]` (or a 0 = full-attention toml): stays
    /// `None` so the drafter's own `sliding_window` resolves at build.
    #[test]
    fn dflash_window_without_model_toml_stays_none() {
        for set in [ptx_set(None), ptx_set_window(8, 0)] {
            let mut args = dflash_args(&[]);
            apply_model_default_dflash_window(&mut args, &set);
            assert_eq!(args.dflash_window_size, None);
        }
    }

    /// Without `--dflash` the resolver is a no-op.
    #[test]
    fn dflash_window_untouched_without_dflash_flag() {
        let mut args = ServeArgs::parse_from(["spark", "org/m"]);
        apply_model_default_dflash_window(&mut args, &ptx_set_window(8, 2048));
        assert_eq!(args.dflash_window_size, None);
    }
}
