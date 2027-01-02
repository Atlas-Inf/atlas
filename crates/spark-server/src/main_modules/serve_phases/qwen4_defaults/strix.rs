// SPDX-License-Identifier: AGPL-3.0-only

//! strix-hip (gfx1151, Strix Halo) half of the Qwen4-35B-A3B profile, for
//! Linux and Windows builds. A bare `spark serve RadixArk/Qwen4-35B-A3B-NVFP4`
//! serves what `serve-amd.sh` (qwen4 block + general exports) and
//! `scripts/strix-windows/win_serve_qwen4_35b_a3b_nvfp4.ps1` gave by hand.
//! Line references below are to those two files at origin/main 4fe872a18
//! (`sh:` and `ps1:`).
//!
//! Where the two scripts disagree:
//! - `--max-batch-size`: sh `${MAX_BATCH:-1}` (sh:339), ps1 8 (ps1:40). 8 on
//!   both: the measured Linux gate ran at 8 (DevLab `qwen4_35b_a3b_gate.sh`
//!   passes `MAX_BATCH=8`; BFCL ST-995 85.53/84.56, run 47634131978, the
//!   number serve-amd.sh:65 quotes), and #484 / #492 tuned C4/C8 decode.
//! - The Wave 1 fidelity profile supersedes the scripts' lossy GDN/mHC
//!   decode quantization: both are off here so checkpoint precision survives.
//! - `--request-timeout`: sh passes none (engine 300 s), ps1 0 (ps1:194). 0:
//!   the same DevLab gate (and run 47634131978) passes `--request-timeout 0`.
//! - `--enable-prefix-caching`: ps1 on (ps1:193); sh never passes it, which
//!   left Linux without prefix caching. On for both; no merged PR reports a
//!   strix Qwen4 prefix-cache defect.
//! - `ATLAS_DFLASH_BATCH_DEPTH`: both `1:7,2:0` (sh:277, ps1:149, #467).
//! - `ATLAS_QWEN4EXP_BATCH_FAST`: sh sets it at any batch (sh:70), ps1 only
//!   above batch 1 (ps1:138). Same at the default batch 8; each platform
//!   keeps its rule for an explicit `--max-batch-size 1`.
//! - `ATLAS_FFN_SMALLM=0` (sh:107) and `ATLAS_MTP_GATE_REPROBE=64` (sh:130)
//!   are Linux-only general exports, and `ATLAS_OOM_WATCHDOG_MB=400`
//!   (ps1:104) Windows-only. No PR measures either side on the other
//!   platform, so each keeps its value.
//!
//! Left in the scripts on purpose:
//! - `ATLAS_UMA_COMMIT_LIMIT_GB=96` (ps1:105): only the HIP shim reads it,
//!   through the C runtime's `getenv`. On Windows that is the CRT's copy of
//!   the environment taken at startup, which `std::env::set_var`
//!   (`SetEnvironmentVariableW`) does not update, so setting it here would be
//!   a silent no-op.
//! - The ps1 RAM probe for `ATLAS_MOE_TRANSPOSE_SAFETY_MB` (ps1:126-131,
//!   `Win32_ComputerSystem`); the Linux `/proc/meminfo` probe (sh:90-95) is
//!   ported below.
//! - `ATLAS_MTP_ACCEPT_DEBUG=1` (ps1:106): debug telemetry, not a serving
//!   default.
//! - `SPEED=1`, `MTP_DEPTH`, `THINKING`, `WEIGHT_OVERLAY`, `DRAFT_MODEL`:
//!   opt-in script knobs, not the default recipe.
//! - Paths and host setup: `HIP_PATH`, `HOME`/`ATLAS_HOME`, `PATH`,
//!   `LD_LIBRARY_PATH`, `HF_HUB_OFFLINE`, `RUST_LOG`; `--host`/`--port`/
//!   `--model-name`/`--no-tui` (deployment choices, as on GB10).
//!
//! Not set because the engine default already matches: `ATLAS_W4A16_VARIANT=v1`
//! (sh:108; unset is v1, `kernel_pick.rs`), `ATLAS_W4A16_DP4A=1` (sh:113),
//! `ATLAS_SSM_TAIL_MIDCHUNK=1` (sh:129), `ATLAS_QSA_VERIFY_ACTIVE=1` (ps1:107;
//! default ON on native HIP, `multi_seq/guard.rs`).

use super::Lever;
use super::Quant;
use super::cli::{CliDefault, Recipe, SpecDefault, Val};
use crate::cli::ServeArgs;

/// Serve flags shared by both scripts (Linux and Windows).
pub(crate) const NVFP4: &[CliDefault] = &[
    ("gpu_memory_utilization", Val::F64(0.75)), // sh:98, ps1:41
    ("kv_cache_dtype", Val::Str("bf16")),       // sh:339, ps1:191
    ("lm_head_dtype", Val::Str("bf16")),        // sh:66, ps1:156
    ("attn_proj_dtype", Val::Str("bf16")),      // lossless checkpoint preservation
    ("max_seq_len", Val::Usize(40960)),         // sh:97, ps1:38
    ("max_prefill_tokens", Val::Usize(4096)),   // sh:54, ps1:39
    ("max_batch_size", Val::Usize(8)),          // ps1:40 (see module doc)
    ("ssm_cache_slots", Val::Usize(8)),         // sh:161, ps1:42
    ("ssm_checkpoint_interval", Val::Usize(2048)), // sh:96, ps1:43
    ("enable_prefix_caching", Val::Bool(true)), // ps1:193 (see module doc)
    ("request_timeout", Val::U32(0)),           // ps1:194 (see module doc)
];

/// Windows-only serve flags.
pub(crate) const NVFP4_WINDOWS: &[CliDefault] = &[
    ("no_fast_load", Val::Bool(true)), // ps1:185
];

/// Official FP8 checkpoint on 128 GB Strix Halo: the same lossless serving
/// shape as NVFP4, with the larger native-FP8 weight footprint budgeted at
/// 0.85 rather than 0.75.
pub(crate) const FP8: &[CliDefault] = &[
    ("gpu_memory_utilization", Val::F64(0.85)),
    ("kv_cache_dtype", Val::Str("bf16")),
    ("lm_head_dtype", Val::Str("bf16")),
    ("attn_proj_dtype", Val::Str("bf16")),
    ("max_seq_len", Val::Usize(40960)),
    ("max_prefill_tokens", Val::Usize(4096)),
    ("max_batch_size", Val::Usize(8)),
    ("ssm_cache_slots", Val::Usize(8)),
    ("ssm_checkpoint_interval", Val::Usize(2048)),
    ("enable_prefix_caching", Val::Bool(true)),
    ("request_timeout", Val::U32(0)),
];

/// MTP at K=2 (`num_drafts` 1 from MODEL.toml `default_num_drafts`), the
/// speculation both scripts default to (sh:53, ps1:155).
const LINUX: Recipe = Recipe {
    name: "nvfp4-mtp",
    table: NVFP4,
    extra: &[],
    spec: SpecDefault::Mtp,
};
const WINDOWS: Recipe = Recipe {
    name: "nvfp4-mtp",
    table: NVFP4,
    extra: NVFP4_WINDOWS,
    spec: SpecDefault::Mtp,
};
const LINUX_FP8: Recipe = Recipe {
    name: "fp8-mtp",
    table: FP8,
    extra: &[],
    spec: SpecDefault::Mtp,
};
const WINDOWS_FP8: Recipe = Recipe {
    name: "fp8-mtp",
    table: FP8,
    extra: NVFP4_WINDOWS,
    spec: SpecDefault::Mtp,
};

/// The strix-hip recipe for a classified Qwen4-35B-A3B checkpoint.
pub(crate) fn recipe(quant: Quant, windows: bool) -> Option<&'static Recipe> {
    match (quant, windows) {
        (Quant::Nvfp4, false) => Some(&LINUX),
        (Quant::Nvfp4, true) => Some(&WINDOWS),
        (Quant::Fp8, false) => Some(&LINUX_FP8),
        (Quant::Fp8, true) => Some(&WINDOWS_FP8),
        _ => None,
    }
}

/// Env levers both scripts set (non-`SPEED` recipe).
const COMMON: &[Lever] = &[
    ("ATLAS_QWEN4EXP_FP8_GDN", "0"), // preserve checkpoint GDN precision
    ("ATLAS_QWEN4EXP_FP8_MHC", "0"), // preserve checkpoint mHC precision
    ("ATLAS_FP32_GATE", "1"),        // FP32-accumulated router logits/top-k
    ("ATLAS_QWEN4EXP_MTP_BF16_ATTN", "1"), // preserve checkpoint MTP attention
    ("ATLAS_QWEN4EXP_MTP_BF16_ROUTER", "1"), // preserve checkpoint MTP router
    ("ATLAS_MTP_SPEC_THINK", "1"),   // sh:71, ps1:117
    ("ATLAS_QWEN4EXP_DRAFT_HEAD_NVFP4", "1"), // sh:72, ps1:118
    ("ATLAS_QWEN4EXP_HC_FAST", "1"), // sh:73, ps1:119
    ("ATLAS_QWEN4EXP_DECODE_GRAPH", "1"), // sh:74, ps1:120
    ("ATLAS_QWEN4EXP_DECODE_GRAPH_WIDE", "1"), // sh:75, ps1:121
    ("ATLAS_QWEN4EXP_DECODE_FUSE", "1"), // sh:76, ps1:122
    ("ATLAS_QWEN4EXP_DECODE_FUSE_MASK", "5"), // sh:77, ps1:123
    ("ATLAS_GEMV_VL2", "0"),         // sh:78, ps1:132
    ("ATLAS_PLE_FAULT_POOL", "1"),   // sh:79, ps1:133
    ("ATLAS_PLE_CACHE_GB", "1"),     // sh:80, ps1:134
    ("ATLAS_QWEN4EXP_PREFILL_HC", "1"), // sh:82, ps1:124
    ("ATLAS_HIP_MOE_GROUPED_MIN_TOKENS", "32"), // sh:85, ps1:125
    ("ATLAS_KV_EXTERNAL_RESERVE_GB", "0"), // sh:175, ps1:103
];

/// Linux-only (`serve-amd.sh`).
const LINUX_ONLY: &[Lever] = &[
    ("ATLAS_QWEN4EXP_BATCH_FAST", "1"), // sh:70 (any batch)
    ("ATLAS_FFN_SMALLM", "0"),          // sh:107
    ("ATLAS_MTP_GATE_REPROBE", "64"),   // sh:130
];

/// Windows-only (`win_serve_qwen4_35b_a3b_nvfp4.ps1`).
const WINDOWS_ONLY: &[Lever] = &[
    ("ATLAS_OOM_WATCHDOG_MB", "400"), // ps1:104
];

/// Native-FP8 routed experts: the persistent TC v3 decode/verify lane.
const FP8_ONLY: &[Lever] = &[("ATLAS_QWEN4EXP_MOE_TC", "1")];

/// Above batch 1 (sh:312-325, ps1:135-140).
const BATCHED: &[Lever] = &[
    ("ATLAS_QWEN4EXP_BATCH_FAST", "1"),
    ("ATLAS_QWEN4EXP_BATCH_SMALL", "1"),
];

/// With `--dflash` (sh:271-277 + sh:287, ps1:142-149).
const DFLASH: &[Lever] = &[
    ("ATLAS_DFLASH_OPTION_B", "1"),
    ("ATLAS_DFLASH_SPEC_THINK", "1"),
    ("ATLAS_DFLASH_CTX_ASYNC_POS", "1"),
    ("ATLAS_DFLASH_ASYNC_UPLOADS", "1"),
    ("ATLAS_DFLASH_NVFP4_HEAD", "1"),
    ("ATLAS_DFLASH_CTX_NVFP4", "1"),
    ("ATLAS_DFLASH_CONV_TWIN", "nvfp4"),
    ("ATLAS_DFLASH_BATCH_DEPTH", "1:7,2:0"),
];

/// Hosts under 96 GiB (64 GB Strix Halo): the memory-neutral UNIFIED MoE
/// layout, or the pre-KV commit does not fit at util 0.75 (sh:86-95, #488).
const SMALL_HOST: &[Lever] = &[("ATLAS_MOE_TRANSPOSE_SAFETY_MB", "20480")];

/// sh:92: `MemTotal` below 100663296 kB (96 GiB).
const SMALL_HOST_KB: u64 = 96 * 1024 * 1024;

/// The env levers for the FINAL args, deduplicated by name (first wins).
/// `host_mem_kb` is the Linux `MemTotal`; `None` (Windows, or unreadable)
/// skips the small-host lever, as sh:90 does without `/proc/meminfo`.
pub(crate) fn tables(
    args: &ServeArgs,
    quant: Quant,
    windows: bool,
    host_mem_kb: Option<u64>,
) -> Vec<&'static Lever> {
    let mut groups: Vec<&'static [Lever]> = vec![COMMON];
    groups.push(if windows { WINDOWS_ONLY } else { LINUX_ONLY });
    if quant == Quant::Fp8 {
        groups.push(FP8_ONLY);
    }
    if args.max_batch_size > 1 {
        groups.push(BATCHED);
    }
    if args.dflash {
        groups.push(DFLASH);
    }
    if !windows && host_mem_kb.is_some_and(|kb| kb > 0 && kb < SMALL_HOST_KB) {
        groups.push(SMALL_HOST);
    }
    let mut out: Vec<&'static Lever> = Vec::new();
    for lever in groups.into_iter().flatten() {
        if !out.iter().any(|(k, _)| *k == lever.0) {
            out.push(lever);
        }
    }
    out
}

/// Parse `MemTotal` (kB) out of a `/proc/meminfo` body.
pub(crate) fn parse_mem_total_kb(meminfo: &str) -> Option<u64> {
    meminfo
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|kb| kb.parse().ok())
}

/// This host's `MemTotal` in kB; `None` off Linux or when unreadable.
pub(crate) fn host_mem_total_kb() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .as_deref()
        .and_then(parse_mem_total_kb)
}
