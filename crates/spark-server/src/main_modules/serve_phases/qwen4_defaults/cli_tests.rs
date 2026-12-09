// SPDX-License-Identifier: AGPL-3.0-only

//! Tests for the CLI half of the Qwen4-35B-A3B GB10 profile (strix-hip:
//! `strix_tests`). Every case
//! goes through real clap parsing (so `ValueSource` is the real one) and
//! the real `profile` entry point, with the process env and the built
//! kernel targets injected.

use super::*;
use clap::{CommandFactory, FromArgMatches, Parser};
use std::cell::RefCell;
use std::collections::HashMap;

const GB10: &str = "gb10/qwen4-35b-a3b/nvfp4";
pub(super) const NVFP4_ID: &str = "RadixArk/Qwen4-35B-A3B-NVFP4";
pub(super) const FP8_ID: &str = "Qwen/Qwen4-35B-A3B-FP8";
/// Keeps `detect_quant` off the box's real HF cache: the model id then
/// classifies by name, exactly as on a box that has not downloaded it.
const NO_CACHE: &[&str] = &["--cache-dir", "/nonexistent/qwen4-zero-flag-test-cache"];

pub(super) struct Run {
    pub args: ServeArgs,
    pub lines: Vec<String>,
    pub env: HashMap<String, String>,
}

pub(super) fn run_on(targets: &str, model: &str, extra: &[&str]) -> Run {
    run_host(
        &Host {
            targets_resolved: targets,
            serving_mode_set: false,
            windows: false,
            host_mem_kb: None,
        },
        model,
        extra,
    )
}

/// `run_on` with the whole host injected (Windows / host RAM cases).
pub(super) fn run_host(host: &Host, model: &str, extra: &[&str]) -> Run {
    let mut argv = vec!["spark", "serve", model];
    argv.extend_from_slice(NO_CACHE);
    argv.extend_from_slice(extra);
    let matches = Cli::command()
        .try_get_matches_from(argv)
        .expect("argv parses");
    let mut cli = Cli::from_arg_matches(&matches).expect("matches convert");
    let env = RefCell::new(HashMap::new());
    let lines = profile(
        &mut cli,
        &cli::user_set_in(&matches),
        host,
        detect_quant,
        |k| env.borrow().get(k).map(|v: &String| v.clone().into()),
        |k, v| {
            env.borrow_mut().insert(k.to_string(), v.to_string());
        },
    );
    let Command::Serve(args) = cli.command else {
        unreachable!("serve argv")
    };
    Run {
        args,
        lines,
        env: env.into_inner(),
    }
}

fn run(model: &str, extra: &[&str]) -> Run {
    run_on(GB10, model, extra)
}

/// The argv with no flags at all, for "untouched" comparisons.
pub(super) fn bare_parse(model: &str) -> ServeArgs {
    let mut argv = vec!["spark", model];
    argv.extend_from_slice(NO_CACHE);
    ServeArgs::parse_from(argv)
}

/// The sparkrun `qwen4-35b-a3b-nvfp4-dflash2` recipe, field by field.
fn assert_nvfp4_recipe(a: &ServeArgs) {
    assert_eq!(a.gpu_memory_utilization, 0.85);
    assert_eq!(a.oom_guard_mb, 4096);
    assert_eq!(a.kv_cache_dtype.as_deref(), Some("bf16"));
    assert_eq!(a.lm_head_dtype, "fp8");
    assert_eq!(a.max_seq_len, 131072);
    assert_eq!(a.max_prefill_tokens, 16384);
    assert_eq!(a.max_num_seqs, 32);
    assert_eq!(a.max_batch_size, 32);
    assert_eq!(a.ssm_cache_slots, 32);
    assert!(a.enable_prefix_caching);
    assert!(a.fast_load_prefetch_shards);
    assert_eq!(a.request_timeout, 3600);
    assert!(a.dflash);
    assert!(!a.speculative);
}

#[test]
fn bare_argv_gets_every_recipe_value() {
    let r = run(NVFP4_ID, &[]);
    assert_nvfp4_recipe(&r.args);
    // Left to MODEL.toml `[dflash]` / the resolver, exactly as before.
    assert_eq!(r.args.draft_model, None);
    assert_eq!(r.args.dflash_gamma, None);
    assert_eq!(r.args.dflash_window_size, None);
    assert_eq!(r.args.kernel_target, None);
    assert_eq!(r.args.num_drafts, None);
    // The env table follows the defaulted mode: DFLASH, not MTP.
    assert_eq!(r.env["ATLAS_DFLASH_HOT_VOCAB"], "49152");
    assert!(!r.env.contains_key("ATLAS_MTP_SPEC_THINK"));
    assert_eq!(r.lines.len(), 2);
    assert!(
        r.lines[0].contains("mode=nvfp4, dflash=true"),
        "{}",
        r.lines[0]
    );
    assert!(r.lines[1].contains("max-seq-len=131072"), "{}", r.lines[1]);
    assert!(r.lines[1].contains("dflash=true"), "{}", r.lines[1]);
    assert!(
        r.lines[1].ends_with("user overrides kept [none]"),
        "{}",
        r.lines[1]
    );
}

#[test]
fn bare_argv_with_full_recipe_is_identical() {
    // The whole recipe spelled out resolves to the same args as the bare
    // command, apart from the three fields the recipe names that we leave
    // to MODEL.toml (same values there).
    let full = run(
        NVFP4_ID,
        &[
            "--gpu-memory-utilization",
            "0.85",
            "--oom-guard-mb",
            "4096",
            "--kv-cache-dtype",
            "bf16",
            "--lm-head-dtype",
            "fp8",
            "--max-seq-len",
            "131072",
            "--max-prefill-tokens",
            "16384",
            "--max-num-seqs",
            "32",
            "--max-batch-size",
            "32",
            "--ssm-cache-slots",
            "32",
            "--enable-prefix-caching=true",
            "--fast-load-prefetch-shards",
            "--dflash",
            "--request-timeout",
            "3600",
        ],
    );
    let bare = run(NVFP4_ID, &[]);
    assert_eq!(full.args, bare.args);
    assert_eq!(full.env, bare.env);
    assert!(
        full.lines[1].contains("applied [none]"),
        "{}",
        full.lines[1]
    );
}

/// An explicit argv fragment and the predicate that proves it survived.
type FlagCase = (&'static [&'static str], fn(&ServeArgs) -> bool);

#[test]
fn each_explicit_flag_wins() {
    let cases: &[FlagCase] = &[
        (&["--gpu-memory-utilization", "0.7"], |a| {
            a.gpu_memory_utilization == 0.7
        }),
        (&["--oom-guard-mb", "1024"], |a| a.oom_guard_mb == 1024),
        (&["--kv-cache-dtype", "fp8"], |a| {
            a.kv_cache_dtype.as_deref() == Some("fp8")
        }),
        (&["--lm-head-dtype", "bf16"], |a| a.lm_head_dtype == "bf16"),
        (&["--max-seq-len", "8192"], |a| a.max_seq_len == 8192),
        (&["--max-prefill-tokens", "4096"], |a| {
            a.max_prefill_tokens == 4096
        }),
        (&["--max-num-seqs", "4"], |a| a.max_num_seqs == 4),
        (&["--max-batch-size", "8"], |a| a.max_batch_size == 8),
        (&["--ssm-cache-slots", "16"], |a| a.ssm_cache_slots == 16),
        (&["--enable-prefix-caching=false"], |a| {
            !a.enable_prefix_caching
        }),
        (&["--request-timeout", "300"], |a| a.request_timeout == 300),
    ];
    for (flags, holds) in cases {
        let r = run(NVFP4_ID, flags);
        assert!(holds(&r.args), "{flags:?} lost to the default");
        assert!(
            r.lines[1].contains(&format!(
                "kept [{}",
                flags[0].trim_start_matches("--").split('=').next().unwrap()
            )),
            "{flags:?}: {}",
            r.lines[1]
        );
        // Every other field still gets its recipe value.
        assert!(r.args.dflash, "{flags:?}");
    }
}

#[test]
fn explicit_value_equal_to_clap_default_still_wins() {
    // `--max-batch-size 8` is the clap default: only ValueSource can tell
    // it apart from "not passed".
    let r = run(
        NVFP4_ID,
        &["--max-batch-size", "8", "--request-timeout", "300"],
    );
    assert_eq!(r.args.max_batch_size, 8);
    assert_eq!(r.args.request_timeout, 300);
    assert_eq!(r.args.max_seq_len, 131072);
}

#[test]
fn speculative_gives_mtp_and_no_dflash() {
    let r = run(NVFP4_ID, &["--speculative"]);
    assert!(r.args.speculative);
    assert!(!r.args.dflash);
    assert_eq!(r.env["ATLAS_MTP_SPEC_THINK"], "1");
    assert!(!r.env.contains_key("ATLAS_DFLASH_HOT_VOCAB"));
    assert!(r.lines[0].contains("dflash=false"), "{}", r.lines[0]);
    assert!(r.lines[1].contains("speculative=true"), "{}", r.lines[1]);
    // The non-speculation recipe values still apply.
    assert_eq!(r.args.max_seq_len, 131072);
}

#[test]
fn every_other_spec_mode_suppresses_the_default() {
    for flag in ["--self-speculative", "--ngram-speculative"] {
        let r = run(NVFP4_ID, &[flag]);
        assert!(!r.args.dflash, "{flag}");
        assert!(!r.args.speculative, "{flag}");
    }
    let r = run(NVFP4_ID, &["--dfly-speculative", "--num-drafts", "3"]);
    assert!(r.args.dfly_speculative && !r.args.dflash);
    let r = run(
        NVFP4_ID,
        &["--dflash", "--draft-model", "org/other-drafter"],
    );
    assert!(r.args.dflash);
    assert_eq!(r.args.draft_model.as_deref(), Some("org/other-drafter"));
}

#[test]
fn no_spec_gives_no_speculation() {
    let r = run(NVFP4_ID, &["--no-spec"]);
    assert!(!r.args.dflash && !r.args.speculative);
    assert!(!r.args.self_speculative && !r.args.ngram_speculative);
    assert!(!r.env.contains_key("ATLAS_DFLASH_HOT_VOCAB"));
    assert!(!r.env.contains_key("ATLAS_MTP_SPEC_THINK"));
    assert!(r.lines[1].contains("no-spec=true"), "{}", r.lines[1]);
    assert_eq!(r.args.max_seq_len, 131072);
}

#[test]
fn no_spec_conflicts_with_explicit_spec_modes() {
    for flag in [
        "--speculative",
        "--dflash",
        "--self-speculative",
        "--ngram-speculative",
    ] {
        let err = Cli::command()
            .try_get_matches_from(["spark", "serve", NVFP4_ID, "--no-spec", flag])
            .expect_err(flag);
        assert_eq!(
            err.kind(),
            clap::error::ErrorKind::ArgumentConflict,
            "{flag}"
        );
    }
}

#[test]
fn f16_h_state_skips_the_dflash_default() {
    // `--dflash` + `--ssm-h-dtype f16` is a validator error; an explicit
    // f16 h-state must not be turned into a refused launch.
    let r = run(NVFP4_ID, &["--ssm-h-dtype", "f16", "--gdn-fused-norm"]);
    assert!(!r.args.dflash);
}

#[test]
fn non_qwen4_model_is_untouched() {
    let r = run("org/some-other-model", &[]);
    assert_eq!(r.args, bare_parse("org/some-other-model"));
    assert!(r.lines.is_empty());
    assert!(r.env.is_empty());
}

#[test]
fn multi_rank_and_check_kernels_are_untouched() {
    for extra in [&["--check-kernels"][..], &["--tp-size", "2"][..]] {
        let r = run(NVFP4_ID, extra);
        assert!(!r.args.dflash, "{extra:?}");
        assert_eq!(r.args.max_seq_len, 32768, "{extra:?}");
        assert!(r.lines.is_empty() && r.env.is_empty(), "{extra:?}");
    }
}

#[test]
fn fp8_checkpoint_gets_the_fp8_recipe() {
    let r = run(FP8_ID, &[]);
    let a = &r.args;
    assert_eq!(a.gpu_memory_utilization, 0.85);
    assert_eq!(a.kv_cache_dtype.as_deref(), Some("bf16"));
    assert_eq!(a.max_seq_len, 65536);
    assert_eq!(a.max_num_seqs, 32);
    assert_eq!(a.ssm_cache_slots, 128);
    assert_eq!(a.ssm_checkpoint_interval, 32);
    assert!(a.enable_prefix_caching);
    assert_eq!(a.request_timeout, 3600);
    // The FP8 recipe passes none of these: engine defaults stay.
    let d = bare_parse(FP8_ID);
    assert_eq!(a.lm_head_dtype, d.lm_head_dtype);
    assert_eq!(a.max_prefill_tokens, d.max_prefill_tokens);
    assert_eq!(a.max_batch_size, d.max_batch_size);
    assert_eq!(a.oom_guard_mb, d.oom_guard_mb);
    assert!(!a.fast_load_prefetch_shards);
    assert!(!a.dflash && !a.speculative);
    assert!(
        r.lines[0].contains("mode=fp8, dflash=false"),
        "{}",
        r.lines[0]
    );
    assert!(r.lines[1].contains("recipe=fp8"), "{}", r.lines[1]);
    assert!(!r.env.contains_key("ATLAS_QWEN4EXP_BF16_TO_MXFP8"));
}

#[test]
fn unknown_quant_gets_env_profile_but_no_cli_defaults() {
    let r = run(NVFP4_ID, &["--kernel-target", "qwen4-35b-a3b"]);
    assert!(r.args.dflash, "name hint classifies NVFP4");
    let r = run("org/local-ckpt", &["--kernel-target", "qwen4-35b-a3b"]);
    let mut expected = bare_parse("org/local-ckpt");
    expected.kernel_target = Some("qwen4-35b-a3b".into());
    assert_eq!(r.args, expected);
    assert!(r.lines[1].contains("recipe=none"), "{}", r.lines[1]);
    assert!(!r.env.is_empty());
}

#[test]
fn other_backends_are_unchanged() {
    // Neither a GB10 nor a strix-hip target (e.g. a SCALE strix build).
    for targets in ["strix/qwen4-35b-a3b/nvfp4", ""] {
        let r = run_on(targets, NVFP4_ID, &[]);
        assert_eq!(r.args, bare_parse(NVFP4_ID), "{targets}");
        assert!(r.lines.is_empty() && r.env.is_empty(), "{targets}");
    }
}

#[test]
fn serving_mode_env_opts_out() {
    let matches = Cli::command()
        .try_get_matches_from(["spark", "serve", NVFP4_ID])
        .unwrap();
    let mut cli = Cli::from_arg_matches(&matches).unwrap();
    let host = Host {
        targets_resolved: GB10,
        serving_mode_set: true,
        windows: false,
        host_mem_kb: None,
    };
    let lines = profile(
        &mut cli,
        &cli::user_set_in(&matches),
        &host,
        |_| Some(Quant::Nvfp4),
        |_| None,
        |_, _| panic!("no env write when opted out"),
    );
    assert!(lines.is_empty());
    let Command::Serve(a) = cli.command else {
        unreachable!()
    };
    assert!(!a.dflash);
}

#[test]
fn every_table_entry_is_a_real_serve_arg() {
    // `value_source` panics in debug builds on an unknown id, so a typo in
    // a table id fails here rather than silently never matching.
    let matches = Cli::command()
        .try_get_matches_from(["spark", "serve", NVFP4_ID])
        .unwrap();
    let user_set = cli::user_set_in(&matches);
    for (id, _) in cli::NVFP4.iter().chain(cli::FP8) {
        assert!(!user_set(id), "{id}");
    }
    for id in cli::SPEC_FLAGS {
        assert!(!user_set(id), "{id}");
    }
}
