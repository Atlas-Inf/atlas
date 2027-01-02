// SPDX-License-Identifier: AGPL-3.0-only

//! Tests for the strix-hip half of the Qwen4-35B-A3B profile. Same harness
//! as `cli_tests` (real clap parsing, real `profile`), with the Windows
//! switch and the host RAM injected so both platforms run on any box.

use super::cli_tests::{FP8_ID, NVFP4_ID, Run, run_host, run_on};
use super::*;
use clap::{CommandFactory, FromArgMatches};
use std::cell::RefCell;
use std::collections::HashMap;

const STRIX: &str = "strix-hip/qwen4-35b-a3b/nvfp4";
/// 128 GiB Strix Halo: no small-host lever.
const BIG_HOST_KB: u64 = 128 * 1024 * 1024;
/// 64 GB Strix Halo (~62 GiB MemTotal).
const SMALL_HOST_KB: u64 = 65_000_000;

fn strix(windows: bool, mem_kb: Option<u64>, extra: &[&str]) -> Run {
    let host = Host {
        targets_resolved: STRIX,
        serving_mode_set: false,
        windows,
        host_mem_kb: mem_kb,
    };
    run_host(&host, NVFP4_ID, extra)
}

fn linux(extra: &[&str]) -> Run {
    strix(false, Some(BIG_HOST_KB), extra)
}

fn windows(extra: &[&str]) -> Run {
    strix(true, None, extra)
}

/// The serve flags both AMD scripts pass, field by field.
fn assert_strix_recipe(a: &ServeArgs) {
    assert_eq!(a.gpu_memory_utilization, 0.75);
    assert_eq!(a.kv_cache_dtype.as_deref(), Some("bf16"));
    assert_eq!(a.lm_head_dtype, "bf16");
    assert_eq!(a.attn_proj_dtype, "bf16");
    assert_eq!(a.max_seq_len, 40960);
    assert_eq!(a.max_prefill_tokens, 4096);
    assert_eq!(a.max_batch_size, 8);
    assert_eq!(a.ssm_cache_slots, 8);
    assert_eq!(a.ssm_checkpoint_interval, 2048);
    assert!(a.enable_prefix_caching);
    assert_eq!(a.request_timeout, 0);
    // MTP K=2: `--speculative`, num_drafts left to MODEL.toml (1).
    assert!(a.speculative && !a.dflash);
    assert_eq!(a.num_drafts, None);
}

const SHARED_ENV: &[(&str, &str)] = &[
    ("ATLAS_QWEN4EXP_FP8_GDN", "0"),
    ("ATLAS_QWEN4EXP_FP8_MHC", "0"),
    ("ATLAS_FP32_GATE", "1"),
    ("ATLAS_QWEN4EXP_MTP_BF16_ATTN", "1"),
    ("ATLAS_QWEN4EXP_MTP_BF16_ROUTER", "1"),
    ("ATLAS_MTP_SPEC_THINK", "1"),
    ("ATLAS_QWEN4EXP_DRAFT_HEAD_NVFP4", "1"),
    ("ATLAS_QWEN4EXP_DECODE_FUSE_MASK", "5"),
    ("ATLAS_GEMV_VL2", "0"),
    ("ATLAS_PLE_CACHE_GB", "1"),
    ("ATLAS_HIP_MOE_GROUPED_MIN_TOKENS", "32"),
    ("ATLAS_KV_EXTERNAL_RESERVE_GB", "0"),
    ("ATLAS_QWEN4EXP_BATCH_FAST", "1"),
    ("ATLAS_QWEN4EXP_BATCH_SMALL", "1"),
];

#[test]
fn bare_linux_gets_the_serve_amd_recipe() {
    let r = linux(&[]);
    assert_strix_recipe(&r.args);
    assert!(!r.args.no_fast_load);
    for (k, v) in SHARED_ENV {
        assert_eq!(r.env.get(*k).map(String::as_str), Some(*v), "{k}");
    }
    assert_eq!(r.env["ATLAS_FFN_SMALLM"], "0");
    assert_eq!(r.env["ATLAS_MTP_GATE_REPROBE"], "64");
    for k in [
        "ATLAS_OOM_WATCHDOG_MB",
        "ATLAS_MTP_ACCEPT_DEBUG",
        "ATLAS_MOE_TRANSPOSE_SAFETY_MB",
        "ATLAS_DFLASH_BATCH_DEPTH",
        // GB10-only levers stay off a HIP build.
        "ATLAS_MTP_GATE_FORCE",
        "ATLAS_QWEN4EXP_BF16_TO_MXFP8",
    ] {
        assert!(!r.env.contains_key(k), "{k}");
    }
    assert_eq!(r.lines.len(), 2);
    assert!(
        r.lines[0].starts_with("Qwen4-35B-A3B strix-hip defaults applied (mode=nvfp4, spec=mtp,"),
        "{}",
        r.lines[0]
    );
    assert!(r.lines[0].contains("0 user overrides"), "{}", r.lines[0]);
    assert!(
        r.lines[1].starts_with("Qwen4-35B-A3B strix-hip CLI defaults (recipe=nvfp4-mtp)"),
        "{}",
        r.lines[1]
    );
    assert!(r.lines[1].contains("speculative=true"), "{}", r.lines[1]);
    assert!(
        r.lines[1].ends_with("user overrides kept [none]"),
        "{}",
        r.lines[1]
    );
}

#[test]
fn bare_windows_gets_the_ps1_recipe() {
    let r = windows(&[]);
    assert_strix_recipe(&r.args);
    assert!(r.args.no_fast_load);
    for (k, v) in SHARED_ENV {
        assert_eq!(r.env.get(*k).map(String::as_str), Some(*v), "{k}");
    }
    assert_eq!(r.env["ATLAS_OOM_WATCHDOG_MB"], "400");
    // Linux-only exports, and the debug telemetry a server default must not
    // turn on.
    for k in [
        "ATLAS_MTP_ACCEPT_DEBUG",
        "ATLAS_FFN_SMALLM",
        "ATLAS_MTP_GATE_REPROBE",
    ] {
        assert!(!r.env.contains_key(k), "{k}");
    }
    assert!(r.lines[1].contains("no-fast-load=true"), "{}", r.lines[1]);
}

#[test]
fn full_serve_amd_command_matches_the_bare_one() {
    // serve-amd.sh's exec line for Qwen4 (sh:334-342), plus the two flags
    // the profile adds on top: prefix caching and request timeout 0.
    let full = linux(&[
        "--max-seq-len",
        "40960",
        "--max-prefill-tokens",
        "4096",
        "--gpu-memory-utilization",
        "0.75",
        "--kv-cache-dtype",
        "bf16",
        "--lm-head-dtype",
        "bf16",
        "--attn-proj-dtype",
        "bf16",
        "--max-batch-size",
        "8",
        "--speculative",
        "--num-drafts",
        "1",
        "--ssm-cache-slots",
        "8",
        "--ssm-checkpoint-interval",
        "2048",
        "--enable-prefix-caching",
        "--request-timeout",
        "0",
    ]);
    let mut bare = linux(&[]);
    // The script pins num_drafts; bare leaves MODEL.toml's 1 to resolve it.
    bare.args.num_drafts = Some(1);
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
fn each_explicit_flag_wins_on_strix() {
    let cases: &[FlagCase] = &[
        (&["--gpu-memory-utilization", "0.6"], |a| {
            a.gpu_memory_utilization == 0.6
        }),
        (&["--lm-head-dtype", "fp8"], |a| a.lm_head_dtype == "fp8"),
        (&["--attn-proj-dtype", "nvfp4"], |a| {
            a.attn_proj_dtype == "nvfp4"
        }),
        (&["--max-seq-len", "8192"], |a| a.max_seq_len == 8192),
        (&["--max-prefill-tokens", "2048"], |a| {
            a.max_prefill_tokens == 2048
        }),
        (&["--ssm-cache-slots", "16"], |a| a.ssm_cache_slots == 16),
        (&["--ssm-checkpoint-interval", "256"], |a| {
            a.ssm_checkpoint_interval == 256
        }),
        (&["--enable-prefix-caching=false"], |a| {
            !a.enable_prefix_caching
        }),
        (&["--request-timeout", "300"], |a| a.request_timeout == 300),
    ];
    for (flags, holds) in cases {
        for win in [false, true] {
            let r = strix(win, None, flags);
            assert!(holds(&r.args), "{flags:?} win={win} lost to the default");
            assert!(r.lines[1].contains("kept ["), "{flags:?}: {}", r.lines[1]);
            assert!(r.args.speculative, "{flags:?}");
        }
    }
    // Windows-only flag: an explicit `--no-fast-load=false` is not possible
    // (plain switch), but passing it is reported as kept, not applied.
    let r = windows(&["--no-fast-load"]);
    assert!(r.args.no_fast_load);
    assert!(
        r.lines[1].contains("kept [no-fast-load=true]"),
        "{}",
        r.lines[1]
    );
}

#[test]
fn batch_one_drops_the_batched_lanes_per_platform() {
    let r = linux(&["--max-batch-size", "1"]);
    assert_eq!(r.args.max_batch_size, 1);
    assert!(!r.env.contains_key("ATLAS_QWEN4EXP_BATCH_SMALL"));
    // sh:70 sets BATCH_FAST at any batch; ps1:135-140 only above 1.
    assert_eq!(r.env["ATLAS_QWEN4EXP_BATCH_FAST"], "1");
    let r = windows(&["--max-batch-size", "1"]);
    assert!(!r.env.contains_key("ATLAS_QWEN4EXP_BATCH_SMALL"));
    assert!(!r.env.contains_key("ATLAS_QWEN4EXP_BATCH_FAST"));
    // Checkpoint-preserving GDN stays exact at any batch on both.
    assert_eq!(r.env["ATLAS_QWEN4EXP_FP8_GDN"], "0");
}

#[test]
fn dflash_gets_the_amd_dflash_table() {
    for win in [false, true] {
        let r = strix(win, None, &["--dflash"]);
        assert!(r.args.dflash && !r.args.speculative);
        assert_eq!(r.env["ATLAS_DFLASH_BATCH_DEPTH"], "1:7,2:0");
        assert_eq!(r.env["ATLAS_DFLASH_OPTION_B"], "1");
        assert_eq!(r.env["ATLAS_DFLASH_CONV_TWIN"], "nvfp4");
        // GB10's DFlash levers are not part of the AMD recipe.
        assert!(!r.env.contains_key("ATLAS_DFLASH_HOT_VOCAB"));
        assert!(!r.env.contains_key("ATLAS_MTP_GATE_FORCE"));
        assert!(r.lines[0].contains("spec=dflash"), "{}", r.lines[0]);
        assert_eq!(r.args.max_seq_len, 40960);
    }
}

#[test]
fn no_spec_and_other_modes_suppress_mtp() {
    let r = linux(&["--no-spec"]);
    assert!(!r.args.speculative && !r.args.dflash);
    assert!(r.lines[0].contains("spec=off"), "{}", r.lines[0]);
    assert!(r.lines[1].contains("no-spec=true"), "{}", r.lines[1]);
    let r = linux(&["--ngram-speculative"]);
    assert!(r.args.ngram_speculative && !r.args.speculative);
    let r = linux(&["--speculative", "--num-drafts", "3"]);
    assert!(r.args.speculative);
    assert_eq!(r.args.num_drafts, Some(3));
}

#[test]
fn small_host_probe_is_linux_only() {
    let r = strix(false, Some(SMALL_HOST_KB), &[]);
    assert_eq!(r.env["ATLAS_MOE_TRANSPOSE_SAFETY_MB"], "20480");
    // Exactly 96 GiB is not "under 96 GiB" (sh:92 is `-lt`).
    let r = strix(false, Some(96 * 1024 * 1024), &[]);
    assert!(!r.env.contains_key("ATLAS_MOE_TRANSPOSE_SAFETY_MB"));
    let r = strix(false, None, &[]);
    assert!(!r.env.contains_key("ATLAS_MOE_TRANSPOSE_SAFETY_MB"));
    // Windows keeps its own CIM probe in the ps1.
    let r = strix(true, Some(SMALL_HOST_KB), &[]);
    assert!(!r.env.contains_key("ATLAS_MOE_TRANSPOSE_SAFETY_MB"));
}

#[test]
fn parse_mem_total() {
    let body = "MemTotal:       131072000 kB\nMemFree:        1 kB\n";
    assert_eq!(strix::parse_mem_total_kb(body), Some(131_072_000));
    assert_eq!(strix::parse_mem_total_kb("MemFree: 1 kB\n"), None);
}

#[test]
fn user_env_wins_on_strix() {
    let matches = Cli::command()
        .try_get_matches_from(["spark", "serve", NVFP4_ID])
        .unwrap();
    let mut cli = Cli::from_arg_matches(&matches).unwrap();
    let env = RefCell::new(HashMap::from([
        ("ATLAS_QWEN4EXP_FP8_GDN".to_string(), "1".to_string()),
        ("ATLAS_FFN_SMALLM".to_string(), "1".to_string()),
    ]));
    let host = Host {
        targets_resolved: STRIX,
        serving_mode_set: false,
        windows: false,
        host_mem_kb: None,
    };
    let lines = profile(
        &mut cli,
        &cli::user_set_in(&matches),
        &host,
        |_| Some(Quant::Nvfp4),
        |k| env.borrow().get(k).map(|v| v.clone().into()),
        |k, v| {
            env.borrow_mut().insert(k.into(), v.into());
        },
    );
    let env = env.into_inner();
    assert_eq!(env["ATLAS_QWEN4EXP_FP8_GDN"], "1");
    assert_eq!(env["ATLAS_FFN_SMALLM"], "1");
    assert_eq!(env["ATLAS_QWEN4EXP_FP8_MHC"], "0");
    assert!(
        lines[0].contains("2 user overrides preserved"),
        "{}",
        lines[0]
    );
}

#[test]
fn fp8_checkpoint_on_strix_gets_the_lossless_fp8_mtp_recipe() {
    for win in [false, true] {
        let host = Host {
            targets_resolved: STRIX,
            serving_mode_set: false,
            windows: win,
            host_mem_kb: if win { None } else { Some(BIG_HOST_KB) },
        };
        let r = run_host(&host, FP8_ID, &[]);
        let a = &r.args;
        assert_eq!(a.gpu_memory_utilization, 0.85, "win={win}");
        assert_eq!(a.kv_cache_dtype.as_deref(), Some("bf16"), "win={win}");
        assert_eq!(a.lm_head_dtype, "bf16", "win={win}");
        assert_eq!(a.attn_proj_dtype, "bf16", "win={win}");
        assert_eq!(a.max_seq_len, 40960, "win={win}");
        assert_eq!(a.max_prefill_tokens, 4096, "win={win}");
        assert_eq!(a.max_batch_size, 8, "win={win}");
        assert_eq!(a.ssm_cache_slots, 8, "win={win}");
        assert_eq!(a.ssm_checkpoint_interval, 2048, "win={win}");
        assert!(a.enable_prefix_caching, "win={win}");
        assert_eq!(a.request_timeout, 0, "win={win}");
        assert!(a.speculative && !a.dflash, "win={win}");
        assert_eq!(a.no_fast_load, win, "win={win}");
        assert_eq!(r.env["ATLAS_QWEN4EXP_MOE_TC"], "1", "win={win}");
        for (k, v) in [
            ("ATLAS_QWEN4EXP_FP8_GDN", "0"),
            ("ATLAS_QWEN4EXP_FP8_MHC", "0"),
            ("ATLAS_FP32_GATE", "1"),
            ("ATLAS_QWEN4EXP_MTP_BF16_ATTN", "1"),
            ("ATLAS_QWEN4EXP_MTP_BF16_ROUTER", "1"),
        ] {
            assert_eq!(r.env.get(k).map(String::as_str), Some(v), "{k} win={win}");
        }
        assert!(
            r.lines[0].contains("mode=fp8, spec=mtp"),
            "win={win}: {}",
            r.lines[0]
        );
        assert!(
            r.lines[1].contains("recipe=fp8-mtp"),
            "win={win}: {}",
            r.lines[1]
        );
    }
}

#[test]
fn fp8_strix_recipe_still_honors_explicit_attention_choice() {
    let host = Host {
        targets_resolved: STRIX,
        serving_mode_set: false,
        windows: false,
        host_mem_kb: Some(BIG_HOST_KB),
    };
    let r = run_host(&host, FP8_ID, &["--attn-proj-dtype", "nvfp4"]);
    assert_eq!(r.args.attn_proj_dtype, "nvfp4");
    assert!(r.lines[1].contains("kept ["), "{}", r.lines[1]);
}

#[test]
fn gb10_fp8_recipe_is_unchanged_by_the_strix_fp8_recipe() {
    let r = run_on("gb10/qwen4-35b-a3b/nvfp4", FP8_ID, &[]);
    assert_eq!(r.args.gpu_memory_utilization, 0.85);
    assert_eq!(r.args.max_seq_len, 65536);
    assert_eq!(r.args.ssm_cache_slots, 128);
    assert!(!r.args.speculative && !r.args.dflash);
    assert!(r.lines[1].contains("recipe=fp8)"), "{}", r.lines[1]);
    assert!(!r.env.contains_key("ATLAS_QWEN4EXP_MOE_TC"));
    assert!(!r.env.contains_key("ATLAS_QWEN4EXP_FP8_GDN"));
}

#[test]
fn gb10_build_is_unchanged_by_the_strix_profile() {
    let r = run_on("gb10/qwen4-35b-a3b/nvfp4", NVFP4_ID, &[]);
    // Still the sparkrun DFlash2 recipe, and none of the AMD levers.
    assert!(r.args.dflash && !r.args.speculative && !r.args.no_fast_load);
    assert_eq!(r.args.lm_head_dtype, "fp8");
    assert_eq!(r.args.max_seq_len, 131072);
    assert!(r.lines[0].starts_with("Qwen4-35B-A3B GB10 defaults applied"));
    assert!(r.lines[1].starts_with("Qwen4-35B-A3B GB10 CLI defaults (recipe=nvfp4-dflash2)"));
    for k in [
        "ATLAS_FFN_SMALLM",
        "ATLAS_HIP_MOE_GROUPED_MIN_TOKENS",
        "ATLAS_QWEN4EXP_FP8_GDN",
        "ATLAS_DFLASH_OPTION_B",
    ] {
        assert!(!r.env.contains_key(k), "{k}");
    }
    assert_eq!(
        r.env["ATLAS_DFLASH_BATCH_DEPTH"],
        "2:5,4:3,8:3,16:2,32:2,48:1"
    );
}

#[test]
fn every_strix_table_entry_is_a_real_serve_arg() {
    let matches = Cli::command()
        .try_get_matches_from(["spark", "serve", NVFP4_ID])
        .unwrap();
    let user_set = cli::user_set_in(&matches);
    for (id, _) in strix::NVFP4
        .iter()
        .chain(strix::NVFP4_WINDOWS)
        .chain(strix::FP8)
    {
        assert!(!user_set(id), "{id}");
    }
}
