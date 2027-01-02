// SPDX-License-Identifier: AGPL-3.0-only

//! Single-GPU auto-profile for Qwen4-35B-A3B on GB10 and strix-hip
//! (Linux and Windows) builds.
//!
//! Applied from `main` strictly BEFORE the Tokio runtime is built, while the
//! process is still single-threaded, so the `set_var` calls cannot race a
//! concurrent `getenv`. Every entry is installed via `set_if_unset`: an
//! explicit user `ATLAS_*` (including `=0`) always wins.
//!
//! Activation is deliberately narrow: a GB10 or strix-hip build, single
//! rank, the model resolved locally as Qwen4-35B-A3B (`qwen4_exp` / hidden 2048 / 256
//! experts, or `--kernel-target qwen4-35b-a3b`), and
//! `ATLAS_QWEN4EXP_SERVING_MODE` unset. Anything else — other models,
//! TP/EP > 1, `--check-kernels` — leaves the environment untouched.
//!
//! The same activation also fills unset serve flags with the tested
//! recipe values and defaults the speculative mode (`cli`). GB10 takes the
//! sparkrun recipes; strix-hip the `serve-amd.sh` / Windows ps1 recipe
//! (`strix`, NVFP4 and official FP8).

mod cli;
#[cfg(test)]
mod cli_tests;
mod strix;
#[cfg(test)]
mod strix_tests;

use crate::cli::{Cli, Command, ServeArgs};
use crate::main_modules::serve_phases::{
    load_model_config, merge_sidecar_quant_config, resolve_model_dir,
};

/// Which weight format the checkpoint carries. NVFP4-only lever values
/// (MXFP8 decode, W4A4 prefill, HC FP8) are applied ONLY for `Nvfp4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Quant {
    Nvfp4,
    Fp8,
    /// No quant config found anywhere; only the lossless table is applied.
    Unknown,
}

/// One `(env_name, default_value)` lever entry.
type Lever = (&'static str, &'static str);

/// Lossless on both NVFP4 and official FP8 checkpoints.
const COMMON: &[Lever] = &[
    ("ATLAS_MAX_BODY_BYTES", "268435456"),
    ("ATLAS_PLE_RESIDENT", "1"),
    ("ATLAS_QWEN4_35B_PDL", "1"),
    ("ATLAS_SKINNY_MMA", "1"),
    ("ATLAS_VERIFY_PICK_PAR", "1"),
    ("ATLAS_STRICT_SPEC", "1"),
    ("ATLAS_GDN_CHUNK_TC", "1"),
    ("ATLAS_QSA_SCORE_TC", "1"),
    ("ATLAS_QSA_PREFILL_FAST", "1"),
    ("ATLAS_QWEN4EXP_DECODE_GRAPH", "1"),
    ("ATLAS_QWEN4EXP_DECODE_GRAPH_WIDE", "1"),
    ("ATLAS_QWEN4EXP_DECODE_FUSE", "1"),
    ("ATLAS_QWEN4EXP_EXACT_VERIFY", "1"),
    ("ATLAS_QWEN4EXP_EXACT_DEFER", "1"),
    ("ATLAS_QWEN4EXP_GDN_COMMIT_FUSE", "1"),
    ("ATLAS_QWEN4EXP_HC_FAST", "1"),
    ("ATLAS_QWEN4EXP_HC_MMA", "1"),
    ("ATLAS_QWEN4EXP_HC_STAGE_FIT", "1"),
    ("ATLAS_QWEN4EXP_HC_WIDE", "1"),
    ("ATLAS_QWEN4EXP_BATCH_FAST", "1"),
    ("ATLAS_QWEN4EXP_BATCH_SMALL", "1"),
    ("ATLAS_QWEN4EXP_WIDE_FAST", "1"),
    ("ATLAS_QWEN4EXP_BF16_M32", "1"),
    ("ATLAS_QWEN4EXP_LMHEAD_BATCHM", "1"),
    ("ATLAS_QWEN4EXP_QKV_ROWS_2D", "1"),
    ("ATLAS_QWEN4EXP_QSA_COMMIT_ROWS", "1"),
    ("ATLAS_QWEN4EXP_QSA_COMMIT_TABLE", "1"),
    ("ATLAS_QWEN4EXP_QSA_DECODE_ROWS", "1"),
    ("ATLAS_QWEN4EXP_QSA_KEY_ONLY", "1"),
    ("ATLAS_QWEN4EXP_QSA_REUSE", "1"),
    ("ATLAS_QWEN4EXP_QSA_TOPK_WIDE", "1"),
    ("ATLAS_QWEN4EXP_AUX_PINNED", "1"),
    ("ATLAS_QWEN4EXP_CKPT_AUX_SHARE", "1"),
    ("ATLAS_QWEN4EXP_FINISH_LEAF", "1"),
    ("ATLAS_QWEN4EXP_VERIFY_BT_PINNED", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_HC", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_HC_SLAB", "512"),
    ("ATLAS_QWEN4EXP_PREFILL_HOST_IDS", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_QSA_LEAN", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_QSA_SCORE", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_BA_ROWS", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_GDN", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_MULTI", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_MULTI_CACHED", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_MIDCHUNK_CKPT", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_ROWINV", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_GEMM_RASTER", "1"),
    ("ATLAS_PREFILL_BURST", "1"),
    ("ATLAS_PREFILL_CODISPATCH", "1"),
    ("ATLAS_PREFILL_CODISPATCH_SETTLE_MS", "3"),
    ("ATLAS_PREFILL_CODISPATCH_WINDOW_MS", "20"),
    ("ATLAS_PREFILL_QUEUE_FIRST_CHUNK", "1"),
    ("ATLAS_PREFILL_SRPT", "0"),
    ("ATLAS_DECODE_TIME_SHARE", "0.05"),
    ("ATLAS_DECODE_SHARE_MAX_CHUNK", "10240"),
    ("ATLAS_GLM_PREFILL_YIELD_MS", "1200"),
    ("ATLAS_MARCONI_PREFILL_ONLY", "1"),
    ("ATLAS_GLM_PC_BRANCH", "1"),
    ("ATLAS_GLM_PC_BRANCH_MIN", "512"),
    ("ATLAS_GLM_PC_EVICT", "1"),
    ("ATLAS_PREFIX_SUBBLOCK", "0"),
];

/// NVFP4-checkpoint-only paths — never armed on official FP8 weights.
const NVFP4_ONLY: &[Lever] = &[
    ("ATLAS_QWEN4EXP_BF16_TO_MXFP8", "1"),
    ("ATLAS_QWEN4EXP_MXFP8_DECODE", "1"),
    ("ATLAS_QWEN4EXP_MXFP8_SHARED", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_W8A8", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_W4A4", "1"),
    ("ATLAS_QWEN4EXP_HC_FP8", "1"),
    ("ATLAS_QWEN4EXP_MOE_TC", "1"),
    ("ATLAS_QWEN4EXP_MOE_NO_CLAMP", "1"),
    ("ATLAS_QWEN4EXP_W4_ROWS", "1"),
    ("ATLAS_QWEN4EXP_W4_ROWS_WIDE", "1"),
    ("ATLAS_QWEN4EXP_ROWS32_TILE", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_MOE", "1"),
    ("ATLAS_QWEN4EXP_PREFILL_MOE_W2", "1"),
];

const DFLASH: &[Lever] = &[
    ("ATLAS_DFLASH_ASYNC_UPLOADS", "1"),
    ("ATLAS_DFLASH_BATCH_DEPTH", "2:5,4:3,8:3,16:2,32:2,48:1"),
    ("ATLAS_DFLASH_CONF_NO_K2_PENALTY", "1"),
    ("ATLAS_DFLASH_CONF_TAU", "0.15"),
    ("ATLAS_DFLASH_CONF_WIDTH", "1"),
    ("ATLAS_DFLASH_CONV_TWIN", "nvfp4"),
    ("ATLAS_DFLASH_CTX_ASYNC_POS", "1"),
    ("ATLAS_DFLASH_CTX_NVFP4", "1"),
    ("ATLAS_DFLASH_HEAD_TGEMM", "1"),
    ("ATLAS_DFLASH_HOT_VOCAB", "49152"),
    ("ATLAS_DFLASH_NVFP4_HEAD", "1"),
    ("ATLAS_DFLASH_NVFP4_TC", "1"),
    ("ATLAS_DFLASH_SKINNY_MAX_M", "64"),
    ("ATLAS_DFLASH_SPEC_THINK", "1"),
    ("ATLAS_MTP_GATE_FORCE", "1"),
];

const MTP: &[Lever] = &[
    ("ATLAS_MTP_GATE_FORCE", "1"),
    ("ATLAS_MTP_SPEC_THINK", "1"),
    ("ATLAS_MTP_MAX_SEQS", "32"),
];

fn tables(quant: Quant, dflash: bool, speculative: bool) -> Vec<&'static Lever> {
    let mut t: Vec<_> = COMMON.iter().collect();
    if quant == Quant::Nvfp4 {
        t.extend(NVFP4_ONLY.iter());
    }
    if dflash {
        t.extend(DFLASH.iter());
    } else if speculative {
        t.extend(MTP.iter());
    }
    t
}

/// Install each `(k, v)` through `set` only when `get` reports it unset.
/// Returns `(set, preserved)`; injectable so tests never touch process env.
fn apply(
    vars: &[&Lever],
    get: impl Fn(&str) -> Option<std::ffi::OsString>,
    mut set: impl FnMut(&str, &str),
) -> (usize, usize) {
    let mut set_n = 0;
    let mut kept_n = 0;
    for &&(k, v) in vars {
        if get(k).is_none() {
            set(k, v);
            set_n += 1;
        } else {
            kept_n += 1;
        }
    }
    (set_n, kept_n)
}

/// Quant classification from the checkpoint's own metadata; the model name
/// is used only when no quant config exists at all.
pub(crate) fn classify_quant(method: &str, algo: &str, format: &str, name_hint: &str) -> Quant {
    let blob = format!("{method} {algo} {format}").to_lowercase();
    if blob.contains("nvfp4") {
        return Quant::Nvfp4;
    }
    if blob.contains("fp8") {
        return Quant::Fp8;
    }
    let name = name_hint.to_lowercase();
    if name.contains("nvfp4") {
        Quant::Nvfp4
    } else if name.contains("fp8") {
        Quant::Fp8
    } else {
        Quant::Unknown
    }
}

/// `Some(quant)` iff the launch targets Qwen4-35B-A3B. The model dir is
/// resolved against the local cache only (no downloads); when it cannot be
/// resolved, `--kernel-target qwen4-35b-a3b` or the repo id is the fallback.
/// `None` for any other model — we simply apply nothing and the serve path
/// reports any resolution error itself.
fn detect_quant(args: &ServeArgs) -> Option<Quant> {
    let name_hint = args
        .model
        .clone()
        .or_else(|| {
            args.model_from_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
        })
        .unwrap_or_default();
    if let Ok(dir) = resolve_model_dir(args)
        && let Ok((mut config, _)) = load_model_config(&dir)
    {
        merge_sidecar_quant_config(&dir, &mut config);
        if config.model_type == "qwen4_exp"
            && config.hidden_size == 2048
            && config.num_experts == 256
        {
            let q = config.quantization_config.as_ref();
            return Some(classify_quant(
                q.map(|q| q.quant_method.as_str()).unwrap_or(""),
                q.map(|q| q.quant_algo.as_str()).unwrap_or(""),
                q.map(|q| q.format.as_str()).unwrap_or(""),
                &name_hint,
            ));
        }
        // Resolved to a different model entirely — do not touch the env.
        return None;
    }
    if args.kernel_target.as_deref() == Some("qwen4-35b-a3b")
        || name_hint.to_lowercase().contains("qwen4-35b-a3b")
    {
        return Some(classify_quant("", "", "", &name_hint));
    }
    None
}

/// Apply the auto-profile for a single-node GB10 or strix-hip Qwen4-35B-A3B serve:
/// first the CLI recipe defaults (into `cli`), then the `ATLAS_*` env
/// levers, selected from the FINAL args so `--speculative` alone still gets
/// the MTP table. Returns the boot-log lines (empty when the launch does
/// not match the profile or the user opted out).
pub(crate) fn maybe_apply(cli: &mut Cli, matches: &clap::ArgMatches) -> Vec<String> {
    let host = Host {
        targets_resolved: atlas_kernels::TARGETS_RESOLVED,
        serving_mode_set: std::env::var_os("ATLAS_QWEN4EXP_SERVING_MODE").is_some(),
        windows: cfg!(windows),
        host_mem_kb: strix::host_mem_total_kb(),
    };
    profile(
        cli,
        &cli::user_set_in(matches),
        &host,
        detect_quant,
        |k| std::env::var_os(k),
        // SAFETY: called from `main` before the Tokio runtime exists — the
        // process is single-threaded, so no concurrent `getenv` can race.
        |k, v| unsafe { std::env::set_var(k, v) },
    )
}

/// The process facts the profile depends on, injected so tests never touch
/// the real environment, host, or depend on which kernel targets were built.
struct Host<'a> {
    /// `atlas_kernels::TARGETS_RESOLVED` (`hw/model/quant,...`).
    targets_resolved: &'a str,
    /// `ATLAS_QWEN4EXP_SERVING_MODE` is set (opts out of the profile).
    serving_mode_set: bool,
    /// A Windows build (`cfg!(windows)`).
    windows: bool,
    /// Host `MemTotal` in kB (Linux), for the strix small-host lever.
    host_mem_kb: Option<u64>,
}

/// Which profile a binary gets, from the kernel targets it was built with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Platform {
    Gb10,
    StrixHip,
}

fn platform(targets_resolved: &str) -> Option<Platform> {
    let has = |hw: &str| targets_resolved.split(',').any(|t| t.starts_with(hw));
    if has("gb10/") {
        Some(Platform::Gb10)
    } else if has("strix-hip/") {
        Some(Platform::StrixHip)
    } else {
        None
    }
}

/// `maybe_apply` with every process input injected.
fn profile(
    cli: &mut Cli,
    user_set: &dyn Fn(&str) -> bool,
    host: &Host,
    detect: impl Fn(&ServeArgs) -> Option<Quant>,
    get: impl Fn(&str) -> Option<std::ffi::OsString>,
    set: impl FnMut(&str, &str),
) -> Vec<String> {
    // GB10 and strix-hip builds only: any other backend (SCALE strix,
    // Metal, ...) has neither lever set.
    let Some(platform) = platform(host.targets_resolved) else {
        return Vec::new();
    };
    let Command::Serve(args) = &mut cli.command else {
        return Vec::new();
    };
    if args.tp_size != 1 || args.ep_size != 1 || args.world_size != 1 || args.check_kernels {
        return Vec::new();
    }
    if host.serving_mode_set {
        return Vec::new();
    }
    let Some(quant) = detect(args) else {
        return Vec::new();
    };
    if platform == Platform::StrixHip {
        return strix_profile(args, quant, user_set, host, get, set);
    }
    let recipe = cli::gb10_recipe(quant);
    let cli_report = cli::apply(args, recipe, user_set);
    let vars = tables(quant, args.dflash, args.speculative);
    let (set_n, kept_n) = apply(&vars, get, set);
    let mode = match quant {
        Quant::Nvfp4 => "nvfp4",
        Quant::Fp8 => "fp8",
        Quant::Unknown => "bf16",
    };
    vec![
        format!(
            "Qwen4-35B-A3B GB10 defaults applied (mode={mode}, dflash={}, {set_n} defaults set, {kept_n} user overrides preserved)",
            args.dflash
        ),
        cli_report.line("GB10", recipe),
    ]
}

/// The strix-hip half of `profile`: classified NVFP4 and official FP8
/// checkpoints get their recipes; anything else is left untouched.
fn strix_profile(
    args: &mut ServeArgs,
    quant: Quant,
    user_set: &dyn Fn(&str) -> bool,
    host: &Host,
    get: impl Fn(&str) -> Option<std::ffi::OsString>,
    set: impl FnMut(&str, &str),
) -> Vec<String> {
    let Some(recipe) = strix::recipe(quant, host.windows) else {
        return Vec::new();
    };
    let cli_report = cli::apply(args, Some(recipe), user_set);
    let vars = strix::tables(args, quant, host.windows, host.host_mem_kb);
    let (set_n, kept_n) = apply(&vars, get, set);
    let spec = if args.dflash {
        "dflash"
    } else if args.speculative {
        "mtp"
    } else {
        "off"
    };
    vec![
        format!(
            "Qwen4-35B-A3B strix-hip defaults applied (mode={}, spec={spec}, {set_n} defaults set, {kept_n} user overrides preserved)",
            match quant {
                Quant::Nvfp4 => "nvfp4",
                Quant::Fp8 => "fp8",
                Quant::Unknown => "bf16",
            }
        ),
        cli_report.line("strix-hip", Some(recipe)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn nvfp4_table_includes_fp4_only_levers() {
        let names: Vec<_> = tables(Quant::Nvfp4, true, false)
            .iter()
            .map(|(k, _)| *k)
            .collect();
        assert!(names.contains(&"ATLAS_QWEN4EXP_BF16_TO_MXFP8"));
        assert!(names.contains(&"ATLAS_QWEN4EXP_HC_FP8"));
        assert!(names.contains(&"ATLAS_DFLASH_HOT_VOCAB"));
        assert!(names.contains(&"ATLAS_DFLASH_CONF_TAU"));
        // The DFLASH table forces the gate itself; the MTP table stays out.
        assert!(names.contains(&"ATLAS_MTP_GATE_FORCE"));
        assert!(!names.contains(&"ATLAS_MTP_SPEC_THINK"));
    }

    #[test]
    fn fp8_table_never_arms_nvfp4_paths() {
        let names: Vec<_> = tables(Quant::Fp8, true, false)
            .iter()
            .map(|(k, _)| *k)
            .collect();
        assert!(!names.contains(&"ATLAS_QWEN4EXP_BF16_TO_MXFP8"));
        assert!(!names.contains(&"ATLAS_QWEN4EXP_HC_FP8"));
        assert!(!names.contains(&"ATLAS_QWEN4EXP_PREFILL_W4A4"));
        assert!(names.contains(&"ATLAS_QWEN4EXP_PREFILL_ROWINV"));
    }

    #[test]
    fn mtp_table_only_when_not_dflash() {
        let names: Vec<_> = tables(Quant::Nvfp4, false, true)
            .iter()
            .map(|(k, _)| *k)
            .collect();
        assert!(names.contains(&"ATLAS_MTP_GATE_FORCE"));
        assert!(!names.contains(&"ATLAS_DFLASH_HOT_VOCAB"));
    }

    #[test]
    fn classify_prefers_config_over_name() {
        assert_eq!(
            classify_quant("modelopt", "NVFP4", "", "Qwen/Qwen4-35B-A3B-FP8"),
            Quant::Nvfp4
        );
        assert_eq!(classify_quant("fp8", "", "", "whatever"), Quant::Fp8);
        for model_ref in ["nvidia/Qwen4-35B-A3B-NVFP4", "RadixArk/Qwen4-35B-A3B-NVFP4"] {
            assert_eq!(
                classify_quant("", "", "", model_ref),
                Quant::Nvfp4,
                "{model_ref}"
            );
        }
        assert_eq!(classify_quant("", "", "", "org/model"), Quant::Unknown);
    }

    #[test]
    fn apply_preserves_user_overrides() {
        let env = std::cell::RefCell::new(HashMap::from([(
            "ATLAS_QWEN4EXP_HC_FP8".to_string(),
            "0".to_string(),
        )]));
        let vars = tables(Quant::Nvfp4, true, false);
        let (set_n, kept_n) = apply(
            &vars,
            |k| env.borrow().get(k).map(|v| v.clone().into()),
            |k, v| {
                env.borrow_mut().insert(k.into(), v.into());
            },
        );
        let env = env.into_inner();
        assert_eq!(set_n + kept_n, vars.len());
        assert_eq!(kept_n, 1);
        assert_eq!(env["ATLAS_QWEN4EXP_HC_FP8"], "0");
        assert_eq!(env["ATLAS_QWEN4EXP_MXFP8_DECODE"], "1");
    }
}
