// SPDX-License-Identifier: AGPL-3.0-only

//! CLI half of the Qwen4-35B-A3B GB10 profile: fills the serve flags the
//! user did not pass with the tested sparkrun recipe values, so a bare
//! `spark serve RadixArk/Qwen4-35B-A3B-NVFP4` serves the production config.
//!
//! A field counts as user-set when clap reports its `ValueSource` as the
//! command line or an environment variable; such a field is never touched.
//! Sources (sparkrun-recipes `recipes/qwen4/`):
//! - NVFP4: `qwen4-35b-a3b-nvfp4-dflash2.yaml` (DFlash2 drafter).
//! - FP8: `qwen4-35b-a3b-fp8.yaml` (no speculation).
//!
//! Deliberately NOT defaulted here:
//! - `--kernel-target`: `(qwen4_exp, 2048)` is declared by exactly one GB10
//!   target (`qwen4-35b-a3b`), so resolution already picks it unpinned.
//! - `--draft-model`, `--dflash-gamma`, `--dflash-window-size`: MODEL.toml
//!   `[dflash]` already carries the recipe values (drafter, 8, 2048) and
//!   stays their single source.
//! - `--host`, `--port`, `--model-name`, `--no-tui`: deployment choices.

use clap::ArgMatches;
use clap::parser::ValueSource;

use super::Quant;
use crate::cli::ServeArgs;

/// A typed recipe value for one `ServeArgs` field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Val {
    Bool(bool),
    Usize(usize),
    U32(u32),
    F64(f64),
    Str(&'static str),
}

impl std::fmt::Display for Val {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Val::Bool(v) => write!(f, "{v}"),
            Val::Usize(v) => write!(f, "{v}"),
            Val::U32(v) => write!(f, "{v}"),
            Val::F64(v) => write!(f, "{v}"),
            Val::Str(v) => f.write_str(v),
        }
    }
}

/// `(clap arg id == ServeArgs field name, recipe value)`.
pub(crate) type CliDefault = (&'static str, Val);

/// sparkrun `qwen4-35b-a3b-nvfp4-dflash2.yaml`, minus the flags listed in
/// the module doc. Speculation (`--dflash`) is handled by `SPEC_FLAGS`.
pub(crate) const NVFP4: &[CliDefault] = &[
    ("gpu_memory_utilization", Val::F64(0.85)),
    ("oom_guard_mb", Val::Usize(4096)),
    ("kv_cache_dtype", Val::Str("bf16")),
    ("lm_head_dtype", Val::Str("fp8")),
    ("max_seq_len", Val::Usize(131072)),
    ("max_prefill_tokens", Val::Usize(16384)),
    ("max_num_seqs", Val::Usize(32)),
    ("max_batch_size", Val::Usize(32)),
    ("ssm_cache_slots", Val::Usize(32)),
    ("enable_prefix_caching", Val::Bool(true)),
    ("fast_load_prefetch_shards", Val::Bool(true)),
    ("request_timeout", Val::U32(3600)),
];

/// sparkrun `qwen4-35b-a3b-fp8.yaml`. That recipe passes no speculation,
/// no `--lm-head-dtype`, no prefill/batch sizing and no fast-load flag, so
/// those keep their engine defaults on FP8.
pub(crate) const FP8: &[CliDefault] = &[
    ("gpu_memory_utilization", Val::F64(0.85)),
    ("kv_cache_dtype", Val::Str("bf16")),
    ("max_seq_len", Val::Usize(65536)),
    ("max_num_seqs", Val::Usize(32)),
    ("ssm_cache_slots", Val::Usize(128)),
    ("ssm_checkpoint_interval", Val::Usize(32)),
    ("enable_prefix_caching", Val::Bool(true)),
    ("request_timeout", Val::U32(3600)),
];

/// Every flag that selects a speculative mode, plus the `--no-spec`
/// opt-out. Any of them user-set means the default mode is not applied.
pub(crate) const SPEC_FLAGS: &[&str] = &[
    "speculative",
    "dflash",
    "self_speculative",
    "ngram_speculative",
    "dfly_speculative",
    "no_spec",
];

/// The recipe table for this checkpoint; `None` when no recipe exists
/// (no quant config and no name hint), so nothing is defaulted.
pub(crate) fn table(quant: Quant) -> Option<&'static [CliDefault]> {
    match quant {
        Quant::Nvfp4 => Some(NVFP4),
        Quant::Fp8 => Some(FP8),
        Quant::Unknown => None,
    }
}

/// `--dflash` is the tested mode for NVFP4 only; the FP8 recipe serves
/// without speculation.
fn default_dflash(quant: Quant) -> bool {
    quant == Quant::Nvfp4
}

fn assign(args: &mut ServeArgs, id: &str, v: Val) {
    match (id, v) {
        ("gpu_memory_utilization", Val::F64(x)) => args.gpu_memory_utilization = x,
        ("oom_guard_mb", Val::Usize(x)) => args.oom_guard_mb = x,
        ("kv_cache_dtype", Val::Str(x)) => args.kv_cache_dtype = Some(x.to_string()),
        ("lm_head_dtype", Val::Str(x)) => args.lm_head_dtype = x.to_string(),
        ("max_seq_len", Val::Usize(x)) => args.max_seq_len = x,
        ("max_prefill_tokens", Val::Usize(x)) => args.max_prefill_tokens = x,
        ("max_num_seqs", Val::Usize(x)) => args.max_num_seqs = x,
        ("max_batch_size", Val::Usize(x)) => args.max_batch_size = x,
        ("ssm_cache_slots", Val::Usize(x)) => args.ssm_cache_slots = x,
        ("ssm_checkpoint_interval", Val::Usize(x)) => args.ssm_checkpoint_interval = x,
        ("enable_prefix_caching", Val::Bool(x)) => args.enable_prefix_caching = x,
        ("fast_load_prefetch_shards", Val::Bool(x)) => args.fast_load_prefetch_shards = x,
        ("request_timeout", Val::U32(x)) => args.request_timeout = x,
        _ => unreachable!("qwen4 CLI default {id}={v:?} has no setter"),
    }
}

/// The field's current value, for the override log line.
fn current(args: &ServeArgs, id: &str) -> String {
    match id {
        "gpu_memory_utilization" => args.gpu_memory_utilization.to_string(),
        "oom_guard_mb" => args.oom_guard_mb.to_string(),
        "kv_cache_dtype" => args.kv_cache_dtype.clone().unwrap_or_default(),
        "lm_head_dtype" => args.lm_head_dtype.clone(),
        "max_seq_len" => args.max_seq_len.to_string(),
        "max_prefill_tokens" => args.max_prefill_tokens.to_string(),
        "max_num_seqs" => args.max_num_seqs.to_string(),
        "max_batch_size" => args.max_batch_size.to_string(),
        "ssm_cache_slots" => args.ssm_cache_slots.to_string(),
        "ssm_checkpoint_interval" => args.ssm_checkpoint_interval.to_string(),
        "enable_prefix_caching" => args.enable_prefix_caching.to_string(),
        "fast_load_prefetch_shards" => args.fast_load_prefetch_shards.to_string(),
        "request_timeout" => args.request_timeout.to_string(),
        "speculative" => args.speculative.to_string(),
        "dflash" => args.dflash.to_string(),
        "self_speculative" => args.self_speculative.to_string(),
        "ngram_speculative" => args.ngram_speculative.to_string(),
        "dfly_speculative" => args.dfly_speculative.to_string(),
        "no_spec" => args.no_spec.to_string(),
        _ => unreachable!("qwen4 CLI default {id} has no reader"),
    }
}

/// `serve` arg ids the user set on the command line or through an env var.
/// Returns a predicate over clap arg ids (== `ServeArgs` field names).
pub(crate) fn user_set_in(matches: &ArgMatches) -> impl Fn(&str) -> bool + '_ {
    let serve = matches.subcommand_matches("serve");
    move |id: &str| {
        serve
            .and_then(|m| m.value_source(id))
            .is_some_and(|s| matches!(s, ValueSource::CommandLine | ValueSource::EnvVariable))
    }
}

/// What `apply` changed, for the boot log.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct CliReport {
    /// `flag=value` for every default written into `ServeArgs`.
    pub applied: Vec<String>,
    /// `flag=value` for every recipe flag the user set and we left alone.
    pub kept: Vec<String>,
}

impl CliReport {
    pub(crate) fn line(&self, quant: Quant) -> String {
        let none = |v: &Vec<String>| {
            if v.is_empty() {
                "none".to_string()
            } else {
                v.join(" ")
            }
        };
        let recipe = match quant {
            Quant::Nvfp4 => "nvfp4-dflash2",
            Quant::Fp8 => "fp8",
            Quant::Unknown => "none",
        };
        format!(
            "Qwen4-35B-A3B GB10 CLI defaults (recipe={recipe}): applied [{}]; user overrides kept [{}]",
            none(&self.applied),
            none(&self.kept)
        )
    }
}

fn flag(id: &str) -> String {
    id.replace('_', "-")
}

/// Fill every recipe field the user did not set, then default the
/// speculative mode. Must run before anything reads `args`.
pub(crate) fn apply(
    args: &mut ServeArgs,
    quant: Quant,
    user_set: &dyn Fn(&str) -> bool,
) -> CliReport {
    let mut report = CliReport::default();
    let Some(defaults) = table(quant) else {
        return report;
    };
    for &(id, v) in defaults {
        if user_set(id) {
            report
                .kept
                .push(format!("{}={}", flag(id), current(args, id)));
        } else {
            assign(args, id, v);
            report.applied.push(format!("{}={v}", flag(id)));
        }
    }
    let spec_user: Vec<&str> = SPEC_FLAGS
        .iter()
        .copied()
        .filter(|id| user_set(id))
        .collect();
    for id in &spec_user {
        report
            .kept
            .push(format!("{}={}", flag(id), current(args, id)));
    }
    // DFlash verifies on a WY family with no FP16 h-state twin, so the
    // validator rejects `--dflash` with `--ssm-h-dtype f16`: an explicit
    // f16 h-state means the default mode cannot apply.
    let h_f16 = spark_model::layers::qwen3_ssm::ssm_h_dtype_bits(args.ssm_h_dtype.as_deref()).0;
    if spec_user.is_empty() && default_dflash(quant) && !h_f16 {
        args.dflash = true;
        report.applied.push("dflash=true".to_string());
    }
    report
}
