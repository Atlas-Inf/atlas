// SPDX-License-Identifier: AGPL-3.0-only

//! Four-GPU GB10 auto-profile for DeepSeek-V4.1-Flash (`deepseek_v41`).
//!
//! Applied from `main` strictly BEFORE the Tokio runtime is built, while the
//! process is still single-threaded, so `set_var` cannot race a concurrent
//! `getenv`. Every entry is installed via `set_if_unset`: an explicit user
//! `ATLAS_*` (including `=0`) always wins. Opt out entirely with
//! `ATLAS_DSV41_NO_DEFAULTS=1`.

use crate::cli::{Cli, Command, ServeArgs};
use crate::main_modules::serve_phases::{load_model_config, resolve_model_dir};

type Lever = (&'static str, &'static str);

const COMMON: &[Lever] = &[
    ("ATLAS_DSV41_PDL", "1"),
    ("ATLAS_GLM_CMD_RDMA", "1"),
    ("ATLAS_PLE_FAULT_POOL", "1"),
    ("ATLAS_EP_PROTOCOL", "v2"),
    ("ATLAS_MARCONI_EXACT", "1"),
    ("ATLAS_EXACT_DIRECT", "1"),
    ("ATLAS_GLM_PC_EVICT", "1"),
    ("ATLAS_GLM_PC_BRANCH", "1"),
    ("ATLAS_GLM_PC_BRANCH_MIN", "2048"),
    ("ATLAS_MAX_BODY_BYTES", "268435456"),
    ("ATLAS_DECODE_SHARE_MAX_CHUNK", "6144"),
    ("ATLAS_DECODE_TIME_SHARE", "0.05"),
    ("ATLAS_PREFILL_BURST", "1"),
    ("ATLAS_PREFILL_CODISPATCH", "1"),
    ("ATLAS_PREFILL_CODISPATCH_SETTLE_MS", "3"),
    ("ATLAS_PREFILL_CODISPATCH_WINDOW_MS", "20"),
    ("ATLAS_PREFILL_QUEUE_FIRST_CHUNK", "1"),
];

const SPECULATIVE: &[Lever] = &[
    ("ATLAS_DSV41_DRAFT", "1"),
    ("ATLAS_DFLASH_TREE", "16"),
    ("ATLAS_MTP_MAX_SEQS", "16"),
    ("ATLAS_MTP_DFLASH_CTX_SCOPED", "1"),
    ("ATLAS_MTP_GATE_FORCE", "1"),
    ("ATLAS_MTP_DCUT_RATIO", "0.75"),
    ("ATLAS_DSV41_COPY_MATCH", "6"),
    ("ATLAS_DSV41_COPY_REPLY_MATCH", "8"),
];

fn ladder_for(num_drafts: usize) -> String {
    let d = num_drafts.max(1);
    format!(
        "1:{d},2:{},4:{},8:{},16:{}",
        d.min(5),
        d.min(5),
        d.min(5),
        d.min(2)
    )
}

fn is_dsv41(args: &ServeArgs) -> bool {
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
        && let Ok((config, _)) = load_model_config(&dir)
    {
        return config.model_type == "deepseek_v41";
    }
    args.kernel_target.as_deref() == Some("deepseek-v4.1-flash")
        || name_hint.to_lowercase().contains("deepseek-v4.1-flash")
}

fn apply(
    vars: &[(&str, String)],
    get: impl Fn(&str) -> Option<std::ffi::OsString>,
    mut set: impl FnMut(&str, &str),
) -> (usize, usize) {
    let mut set_n = 0;
    let mut kept_n = 0;
    for (k, v) in vars {
        if get(k).is_none() {
            set(k, v);
            set_n += 1;
        } else {
            kept_n += 1;
        }
    }
    (set_n, kept_n)
}

const THREE_RANK: &[Lever] = &[
    ("ATLAS_DSV41_ROWS", "32768"),
    ("ATLAS_DSV41_ENGRAM_CACHE_ROWS", "262144"),
    ("ATLAS_DSV41_GRAPH_MAX_GRAPHS", "512"),
    ("ATLAS_DSV41_MULTI_GRAPH_MAX_GRAPHS", "1024"),
    ("ATLAS_OOM_WATCHDOG_MB", "1024"),
    ("NCCL_MAX_NCHANNELS", "1"),
    ("NCCL_MIN_NCHANNELS", "1"),
    ("NCCL_BUFFSIZE", "524288"),
    ("NCCL_P2P_DISABLE", "1"),
    ("NCCL_SHM_DISABLE", "1"),
];

const THREE_RANK_SPECULATIVE: &[Lever] = &[
    ("ATLAS_DFLASH_TREE_COST", "24.0,4.2,3.6,6.0"),
    ("ATLAS_DSV41_GATE_MS", "24.0,4.2"),
];

/// Bound glibc per-thread arena hoarding and disable its dynamic 32 MiB
/// `mmap` threshold ratchet on 3-Spark unified-memory deployments so evicted
/// Marconi aux snapshots and request buffers return promptly to Linux instead
/// of pushing unified RAM into swap.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn tune_glibc_allocator_for_tp3() {
    const M_TRIM_THRESHOLD: i32 = -1;
    const M_MMAP_THRESHOLD: i32 = -3;
    const M_ARENA_MAX: i32 = -8;
    const THRESHOLD_BYTES: i32 = 128 * 1024;
    const MAX_ARENAS: i32 = 4;

    unsafe extern "C" {
        fn mallopt(param: i32, value: i32) -> i32;
    }

    // SAFETY: called from `main` strictly before the Tokio runtime or worker
    // threads exist; `mallopt` is a standard glibc tuning entry point.
    unsafe {
        if std::env::var_os("MALLOC_ARENA_MAX").is_none() {
            mallopt(M_ARENA_MAX, MAX_ARENAS);
        }
        if std::env::var_os("MALLOC_MMAP_THRESHOLD_").is_none() {
            mallopt(M_MMAP_THRESHOLD, THRESHOLD_BYTES);
        }
        if std::env::var_os("MALLOC_TRIM_THRESHOLD_").is_none() {
            mallopt(M_TRIM_THRESHOLD, THRESHOLD_BYTES);
        }
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn tune_glibc_allocator_for_tp3() {}

fn is_three_rank(args: &ServeArgs) -> bool {
    args.ep_size == 3 || (args.ep_size <= 1 && args.world_size == 3)
}

fn build_vars(
    speculative: bool,
    num_drafts: usize,
    three_rank: bool,
) -> Vec<(&'static str, String)> {
    let mut vars: Vec<(&'static str, String)> =
        COMMON.iter().map(|&(k, v)| (k, v.to_string())).collect();
    if three_rank {
        vars.extend(THREE_RANK.iter().map(|&(k, v)| (k, v.to_string())));
    }
    if speculative {
        vars.extend(SPECULATIVE.iter().map(|&(k, v)| (k, v.to_string())));
        if three_rank {
            vars.extend(
                THREE_RANK_SPECULATIVE
                    .iter()
                    .map(|&(k, v)| (k, v.to_string())),
            );
        }
        vars.push(("ATLAS_MTP_K_LADDER", ladder_for(num_drafts)));
    }
    vars
}

/// Apply GB10 defaults for DeepSeek-V4.1-Flash when serving on GB10 CUDA.
pub(crate) fn maybe_apply(cli: &Cli) -> Option<String> {
    if !atlas_kernels::TARGETS_RESOLVED
        .split(',')
        .any(|t| t.starts_with("gb10/"))
    {
        return None;
    }
    let Command::Serve(args) = &cli.command else {
        return None;
    };
    if args.check_kernels || std::env::var_os("ATLAS_DSV41_NO_DEFAULTS").is_some() {
        return None;
    }
    if !is_dsv41(args) {
        return None;
    }
    let num_drafts = args.num_drafts.unwrap_or(7);
    let three_rank = is_three_rank(args);
    if three_rank {
        tune_glibc_allocator_for_tp3();
    }
    let vars = build_vars(args.speculative, num_drafts, three_rank);
    let (set_n, kept_n) = apply(
        &vars,
        |k| std::env::var_os(k),
        // SAFETY: called from `main` before the Tokio runtime exists.
        |k, v| unsafe { std::env::set_var(k, v) },
    );
    Some(format!(
        "DeepSeek-V4.1-Flash GB10 defaults applied (speculative={}, drafts={num_drafts}, tp3={three_rank}, {set_n} defaults set, {kept_n} user overrides preserved)",
        args.speculative
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn speculative_defaults_include_tree_and_ladder() {
        let vars = build_vars(true, 7, false);
        let map: HashMap<_, _> = vars.into_iter().collect();
        assert_eq!(map["ATLAS_DFLASH_TREE"], "16");
        assert_eq!(map["ATLAS_MTP_K_LADDER"], "1:7,2:5,4:5,8:5,16:2");
        assert_eq!(map["ATLAS_MTP_DCUT_RATIO"], "0.75");
        assert_eq!(map["ATLAS_DECODE_SHARE_MAX_CHUNK"], "6144");
        assert_eq!(map["ATLAS_DECODE_TIME_SHARE"], "0.05");
        assert_eq!(map["ATLAS_PREFILL_CODISPATCH"], "1");
        assert_eq!(map["ATLAS_PREFILL_QUEUE_FIRST_CHUNK"], "1");
        assert_eq!(map["ATLAS_GLM_PC_EVICT"], "1");
        assert_eq!(map["ATLAS_GLM_PC_BRANCH"], "1");
        assert_eq!(map["ATLAS_GLM_PC_BRANCH_MIN"], "2048");
        assert_eq!(map["ATLAS_MAX_BODY_BYTES"], "268435456");
        assert!(!map.contains_key("ATLAS_RDMA_TOPOLOGY"));
        assert!(!map.contains_key("ATLAS_DSV41_ROWS"));
    }

    #[test]
    fn three_rank_defaults_select_32k_rows_without_forcing_ring() {
        let vars = build_vars(true, 7, true);
        let map: HashMap<_, _> = vars.into_iter().collect();
        assert!(!map.contains_key("ATLAS_RDMA_TOPOLOGY"));
        assert_eq!(map["ATLAS_DSV41_ROWS"], "32768");
        assert_eq!(map["ATLAS_DSV41_ENGRAM_CACHE_ROWS"], "262144");
        assert_eq!(map["ATLAS_DSV41_GRAPH_MAX_GRAPHS"], "512");
        assert_eq!(map["ATLAS_DSV41_MULTI_GRAPH_MAX_GRAPHS"], "1024");
        assert_eq!(map["ATLAS_DFLASH_TREE_COST"], "24.0,4.2,3.6,6.0");
        assert_eq!(map["ATLAS_DSV41_GATE_MS"], "24.0,4.2");
        assert!(!map.contains_key("ATLAS_MARCONI_PREFILL_ONLY"));
        assert_eq!(map["ATLAS_OOM_WATCHDOG_MB"], "1024");
        assert_eq!(map["NCCL_MAX_NCHANNELS"], "1");
        assert_eq!(map["NCCL_BUFFSIZE"], "524288");
        assert_eq!(map["ATLAS_DFLASH_TREE"], "16");
    }

    #[test]
    fn plain_defaults_omit_speculative_levers() {
        let vars = build_vars(false, 7, false);
        let map: HashMap<_, _> = vars.into_iter().collect();
        assert!(!map.contains_key("ATLAS_DFLASH_TREE"));
        assert!(!map.contains_key("ATLAS_MTP_K_LADDER"));
        assert_eq!(map["ATLAS_DSV41_PDL"], "1");
    }

    #[test]
    fn apply_preserves_user_overrides() {
        let env = std::cell::RefCell::new(HashMap::from([(
            "ATLAS_DFLASH_TREE".to_string(),
            "0".to_string(),
        )]));
        let vars = build_vars(true, 5, false);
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
        assert_eq!(env["ATLAS_DFLASH_TREE"], "0");
        assert_eq!(env["ATLAS_MTP_K_LADDER"], "1:5,2:5,4:5,8:5,16:2");
    }

    #[test]
    fn dsv41_tool_max_tokens_and_timeout_defaults_preserve_explicit_overrides() {
        use crate::cli::{
            DEFAULT_DSV41_TOOL_MAX_TOKENS, DEFAULT_REQUEST_TIMEOUT_SECS, DEFAULT_TOOL_MAX_TOKENS,
            resolve_request_timeout, resolve_tool_max_tokens,
        };
        assert_eq!(
            resolve_tool_max_tokens(None, "deepseek_v41"),
            DEFAULT_DSV41_TOOL_MAX_TOKENS
        );
        assert_eq!(resolve_tool_max_tokens(Some(4096), "deepseek_v41"), 4096);
        assert_eq!(
            resolve_tool_max_tokens(None, "qwen3_next"),
            DEFAULT_TOOL_MAX_TOKENS
        );
        assert_eq!(resolve_request_timeout(None, "deepseek_v41"), 0);
        assert_eq!(resolve_request_timeout(Some(120), "deepseek_v41"), 120);
        assert_eq!(
            resolve_request_timeout(None, "qwen3_next"),
            DEFAULT_REQUEST_TIMEOUT_SECS
        );
    }
}
