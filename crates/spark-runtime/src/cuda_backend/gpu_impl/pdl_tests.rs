// SPDX-License-Identifier: AGPL-3.0-only

//! Source contract between each PDL target list and the kernels it serves.

use super::{PDL_TARGETS, PdlTarget, QWEN38_PDL_DECODE_KERNELS};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// `src` with its `//` and `/* */` comments removed.
fn without_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(at) = rest.find("//").into_iter().chain(rest.find("/*")).min() {
        out.push_str(&rest[..at]);
        let end = if rest[at..].starts_with("//") {
            rest[at..].find('\n')
        } else {
            rest[at..].find("*/").map(|end| end + 2)
        };
        rest = end.map_or("", |end| &rest[at + end..]);
    }
    out + rest
}

fn is_name(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Whether `signature` declares `name` as a `const unsigned char*
/// __restrict__` parameter: the form of every weight and scale argument.
fn weight_param(signature: &str, name: &str) -> bool {
    let params = signature.split_whitespace().collect::<Vec<_>>().join(" ");
    let decl = format!("const unsigned char* __restrict__ {name}");
    !name.is_empty()
        && name.chars().all(is_name)
        && params
            .match_indices(&decl)
            .any(|(at, _)| !params[at + decl.len()..].starts_with(is_name))
}

/// Whether a function body (the text after its `{`) waits before anything
/// else: `atlas_pdl_enter();`, or `atlas_pdl_enter_touch({w, ..}, {s, ..}, ..);`
/// (`_pair`: one pair per plane; `_tri`: one pair per projection), the same entry with discarded loads ahead
/// of its wait, which is safe only while every touched region is a weight
/// parameter of `signature` (a predecessor may still be writing anything else).
fn waits_first(signature: &str, body: &str) -> bool {
    // Local constexpr initializers are evaluated at compile time: they cannot
    // read activations a predecessor still writes. Everything else, including
    // an ordinary const initializer, must remain behind the dependency wait.
    let mut body = body.trim_start();
    while let Some(decl) = body.strip_prefix("constexpr ") {
        let Some((_, rest)) = decl.split_once(';') else {
            return false;
        };
        body = rest.trim_start();
    }
    let touch = body
        .strip_prefix("atlas_pdl_enter_touch(")
        .or_else(|| body.strip_prefix("atlas_pdl_enter_touch_pair("))
        .or_else(|| body.strip_prefix("atlas_pdl_enter_touch_tri("));
    if let Some(args) = touch {
        let call = args.split(");").next().unwrap_or("");
        let regions: Vec<&str> = call
            .split('{')
            .skip(1)
            .map(|region| region.split(',').next().unwrap_or("").trim())
            .collect();
        return regions.len() >= 2 && regions.iter().all(|r| weight_param(signature, r));
    }
    body.starts_with("atlas_pdl_enter();") || body.starts_with("atlas_pdl_enter_serial();")
}

/// Whether `src` defines a function `name` whose body waits first.
fn defines_waiting(src: &str, name: &str) -> bool {
    !name.is_empty()
        && src.match_indices(name).any(|(at, _)| {
            let rest = src[at + name.len()..].trim_start();
            !src[..at].ends_with(is_name)
                && rest.starts_with('(')
                && rest.split_once('{').is_some_and(|(signature, body)| {
                    !signature.contains(';') && waits_first(signature, body)
                })
        })
}

/// `(name, waits)` for every `__global__` kernel defined in comment-free
/// `src`. It waits when its first statement is `atlas_pdl_enter();`, or a call
/// of a function in `src` whose first statement that is (the grouped MXFP8
/// kernels enter through `mxfp8_gemv_tc_grouped`).
fn kernels(src: &str) -> Vec<(&str, bool)> {
    src.match_indices("__global__")
        .filter_map(|(at, _)| {
            let (signature, body) = src[at..].split_once('{')?;
            if signature.contains(';') {
                return None;
            }
            // The parameter list is the last `(` of the signature; an earlier
            // one belongs to `__launch_bounds__(…)`.
            let head = signature[..signature.rfind('(')?].trim_end();
            let name = &head[head.rfind(|c| !is_name(c)).map_or(0, |i| i + 1)..];
            let body = body.trim_start();
            let callee = &body[..body.find(|c| !is_name(c)).unwrap_or(body.len())];
            Some((
                name,
                waits_first(signature, body) || defines_waiting(src, callee),
            ))
        })
        .collect()
}

/// `[build] base_quant` of a quant dir's KERNEL.toml: the sibling it
/// composes on (the Qwen3.8-Flash-Next EXL3 dir sits on `nvfp4/`).
fn base_quant(quant: &Path) -> Option<String> {
    let toml = std::fs::read_to_string(quant.join("KERNEL.toml")).ok()?;
    toml.lines().find_map(|line| {
        let value = line
            .trim()
            .strip_prefix("base_quant")?
            .trim()
            .strip_prefix('=')?;
        Some(value.trim().trim_matches('"').to_owned())
    })
}

/// The kernel sources a quant dir serves: `common/`, then its base quant dir
/// if any, then itself, each overlaying the previous by file name
/// (atlas-kernels `collect_cu_files`). `true` marks a file from the target's
/// own dirs rather than `common/`.
fn served_sources(common: &Path, quant: &Path, local: Option<&Path>) -> Vec<(PathBuf, bool)> {
    let mut dirs = vec![(common.to_path_buf(), false)];
    if let Some(base) = base_quant(quant) {
        dirs.push((quant.parent().unwrap().join(base), true));
    }
    dirs.push((quant.to_path_buf(), true));
    // A `kernel_source` target's own quant dir overlays the borrowed one
    // (build.rs: target-local > kernel_source > common).
    dirs.extend(
        local
            .filter(|d| d.is_dir())
            .map(|d| (d.to_path_buf(), true)),
    );
    let mut files = BTreeMap::new();
    for (dir, own) in dirs {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            // `.cuh` too: a kernel may be defined in a header its `.cu` includes
            // (the GLM M16 MoE decode kernels are).
            if path.extension().is_some_and(|e| e == "cu" || e == "cuh") {
                files.insert(path.file_name().unwrap().to_owned(), (path, own));
            }
        }
    }
    files.into_values().collect()
}

/// The comment-free text of `path`, then of the namesakes it includes
/// (`#include "../../common/reshape_and_cache.cu"` in the GLM shadow of that
/// file): a shadow serves its namesake's kernels verbatim, under its own name.
fn with_namesakes(path: &Path) -> Vec<String> {
    let src = without_comments(&std::fs::read_to_string(path).unwrap());
    let mut texts = Vec::new();
    for line in src.lines() {
        let Some(inc) = line.trim().strip_prefix("#include \"") else {
            continue;
        };
        let inc = Path::new(inc.trim_end_matches('"'));
        if inc.file_name() == path.file_name() {
            texts.extend(with_namesakes(&path.parent().unwrap().join(inc)));
        }
    }
    texts.insert(0, src);
    texts
}

#[test]
fn parser_sees_direct_and_wrapped_waits() {
    let src = without_comments(
        r#"
// extern "C" __global__ void in_a_comment(int x) { atlas_pdl_enter(); }
/* __global__ void in_a_block(int x) {
   atlas_pdl_enter(); } */
extern "C" __global__ void declared(const float* a);
extern "C" __global__ void __launch_bounds__(W * 32) direct(const float* a) {
    // Entry order comment.
    atlas_pdl_enter();
    body<1>(a);
}
template <int NT>
__device__ __forceinline__ void wrapper(const float* a) {
    atlas_pdl_enter();
    body<NT>(a);
}
__device__ void not_a_wrapper(const float* a) { body<1>(a); atlas_pdl_enter(); }
template <bool PERSIST>
__device__ void constexpr_wrapper(const float* a) {
    constexpr int buffers = PERSIST ? 3 : 2;
    constexpr int lanes = buffers * 32;
    atlas_pdl_enter();
    body<lanes>(a);
}
extern "C" __global__ void wrapped_constexpr(const float* a) { constexpr_wrapper<true>(a); }
extern "C" __global__ void constexpr_then_runtime(const float* a) {
    constexpr int index = 0;
    const float value = a[index];
    atlas_pdl_enter();
}
extern "C" __global__ void ordinary_const(const float* a) {
    const int index = 0;
    atlas_pdl_enter();
}
extern "C" __global__ void wrapped(const float* a) { wrapper<2>(a); }
extern "C" __global__ void plain(const float* a) { not_a_wrapper(a); }
extern "C" __global__ void late(const float* a) {
    float x = a[0];
    atlas_pdl_enter();
}
extern "C" __global__ void other_name(const float* a) { rapper(a); }
extern "C" __global__ void touching(const float* a, const unsigned char* __restrict__ w,
                                    const unsigned char* __restrict__ ws) {
    atlas_pdl_enter_touch({w, 8u, 8u}, {ws, 1u, 1u}, 4u, blockIdx.x, 2u);
    body<1>(a);
}
extern "C" __global__ void touches_input(const unsigned char* __restrict__ w,
                                         const float* __restrict__ a) {
    atlas_pdl_enter_touch({w, 8u, 8u}, {a, 1u, 1u}, 4u, blockIdx.x, 2u);
}
extern "C" __global__ void touches_mutable(unsigned char* w, const unsigned char* __restrict__ s) {
    atlas_pdl_enter_touch({w, 8u, 8u}, {s, 1u, 1u}, 4u, blockIdx.x, 2u);
}
extern "C" __global__ void touches_prefix(const unsigned char* __restrict__ w_all) {
    atlas_pdl_enter_touch({w, 8u, 8u}, {w_all, 1u, 1u}, 4u, blockIdx.x, 2u);
}
extern "C" __global__ void pair(const unsigned char* __restrict__ w0,
                                const unsigned char* __restrict__ w1) {
    atlas_pdl_enter_touch_pair({w0, 8u, 8u}, {w0, 1u, 1u}, {w1, 8u, 8u}, {w1, 1u, 1u}, 4u, 0u, 2u);
    if (w0) { body<1>(w1); }
}
extern "C" __global__ void pair_input(const unsigned char* __restrict__ w0, const float* a) {
    atlas_pdl_enter_touch_pair({w0, 8u, 8u}, {w0, 1u, 1u}, {a, 8u, 8u}, {w0, 1u, 1u}, 4u, 0u, 2u);
}
extern "C" __global__ void tri(const unsigned char* __restrict__ w0,
                               const unsigned char* __restrict__ w1) {
    atlas_pdl_enter_touch_tri({w0, 8u, 0ull}, {w1, 1u, 0ull}, {w1, 8u, 0ull}, {w0, 1u, 0ull},
                              {w0, 8u, 0ull}, {w1, 1u, 0ull}, 1u, role(4u));
    body<1>(w0);
}
extern "C" __global__ void tri_input(const unsigned char* __restrict__ w0, float* a) {
    atlas_pdl_enter_touch_tri({w0, 8u, 0ull}, {w0, 1u, 0ull}, {w0, 8u, 0ull}, {w0, 1u, 0ull},
                              {a, 8u, 0ull}, {w0, 1u, 0ull}, 1u, role(4u));
}
"#,
    );
    assert_eq!(
        kernels(&src),
        [
            ("direct", true),
            ("wrapped_constexpr", true),
            ("constexpr_then_runtime", false),
            ("ordinary_const", false),
            ("wrapped", true),
            ("plain", false),
            ("late", false),
            ("other_name", false),
            ("touching", true),
            ("touches_input", false),
            ("touches_mutable", false),
            ("touches_prefix", false),
            ("pair", true),
            ("pair_input", false),
            ("tri", true),
            ("tri_input", false),
        ]
    );
}

/// The kernel tree a target compiles: its MODEL.toml `kernel_source`, else
/// its own dir (qwen3.8-27b builds qwen3.6-27b's .cu files).
fn kernel_source(gb10: &Path, model: &str) -> String {
    std::fs::read_to_string(gb10.join(model).join("MODEL.toml"))
        .ok()
        .and_then(|toml| {
            toml.lines().find_map(|line| {
                let value = line
                    .trim()
                    .strip_prefix("kernel_source")?
                    .trim()
                    .strip_prefix('=')?;
                Some(value.trim().trim_matches('"').to_owned())
            })
        })
        .unwrap_or_else(|| model.to_owned())
}

/// What a PDL target lists against what its sources define:
///
/// * every listed kernel is defined in every quant dir of the target, and
///   every copy of it waits first (one that does not would read its
///   predecessor's output early);
/// * a kernel of the target's own dirs that waits is listed (one that is not
///   pays the launch gap PDL exists to remove: the five-row KDA triple did,
///   at every width-5 verify step);
/// * a `common/` kernel that waits is listed by some PDL target. It need not
///   be listed by every target that serves it: without the launch attribute
///   its wait is a no-op, and each target opts its own decode chain in.
///   RDMA one-shot is launched directly by spark-comm with its own PDL policy.
#[test]
fn pdl_target_kernels_wait_exactly_when_listed() {
    let gb10 = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels/gb10");
    let listed_anywhere = |name: &str| PDL_TARGETS.iter().any(|t| t.lists(name));
    for target in PDL_TARGETS {
        let model_dir = gb10.join(target.model);
        let source_dir = gb10.join(kernel_source(&gb10, target.model));
        let own_quants: Vec<std::ffi::OsString> = std::fs::read_dir(&model_dir)
            .unwrap()
            .filter_map(|e| {
                let p = e.ok()?.path();
                p.is_dir().then(|| p.file_name().unwrap().to_os_string())
            })
            .collect();
        for quant in std::fs::read_dir(&source_dir).unwrap() {
            let quant = quant.unwrap().path();
            if !quant.is_dir() {
                continue;
            }
            if !own_quants.is_empty() && !own_quants.iter().any(|q| q == quant.file_name().unwrap())
            {
                continue;
            }
            let mut defined = Vec::new();
            let local = gb10.join(target.model).join(quant.file_name().unwrap());
            let local = (local != quant).then_some(local.as_path());
            for (path, own) in served_sources(&gb10.join("common"), &quant, local) {
                // An included namesake is another dir's source: as with
                // `common/`, its target opts its kernels in.
                for (i, src) in with_namesakes(&path).iter().enumerate() {
                    let own = own && i == 0;
                    for (name, waits) in kernels(src) {
                        let listed = target.lists(name);
                        assert!(
                            waits || !listed,
                            "{}: {name} is on the {} PDL list but does not wait on PDL entry",
                            path.display(),
                            target.model
                        );
                        assert!(
                            !waits
                                || listed
                                || (!own && listed_anywhere(name))
                                || name == "rdma_oneshot_bf16",
                            "{}: {name} waits on PDL entry but is not on the {} PDL list",
                            path.display(),
                            target.model
                        );
                        defined.push(name.to_owned());
                    }
                }
            }
            for listed in target.switches.iter().flat_map(|s| s.kernels) {
                assert!(
                    defined.iter().any(|name| name == listed),
                    "{listed} is listed, but {} defines no such kernel",
                    quant.display()
                );
            }
        }
    }
}

/// `common/` kernels of SparkGLM's drafter chain: the contract above accepts
/// them on any target's list, and only this one launches them.
#[test]
fn glm_lists_the_drafter_chain() {
    let glm = PDL_TARGETS
        .iter()
        .find(|t| t.model == "glm-5.3-flash")
        .unwrap();
    for name in [
        "dflash2_grouped_dynamic_causal_conv",
        "bf16_residual_add",
        "reshape_and_cache_flash",
    ] {
        assert!(glm.lists(name), "{name}");
    }
}

fn target(model: &str) -> &'static PdlTarget {
    PDL_TARGETS.iter().find(|t| t.model == model).unwrap()
}

/// The two Qwen3.8-27B switches are independent: the prefill switch alone
/// leaves the decode chain off PDL, the decode switch alone leaves the prefill
/// GEMMs off, and a kernel on both lists follows either.
#[test]
fn qwen38_prefill_and_decode_switches_are_independent() {
    let t = target("qwen3.8-27b");
    let only = |on: &'static str| move |name: &str| name == on;
    let prefill = only("ATLAS_QWEN38_PDL");
    let decode = only("ATLAS_QWEN38_PDL_DECODE");
    for (kernel, under_prefill, under_decode) in [
        ("dense_bf16mma_nvfp4", true, false),
        ("gdn_ba_gates_prefill", true, false),
        ("w8a16_gemv", false, true),
        ("gated_delta_rule_decode_f32", false, true),
        ("paged_decode_attn_splitk_fp8", false, true),
        ("bf16_residual_add", true, true),
        ("rope_forward_mrope_interleaved", true, true),
    ] {
        assert_eq!(
            t.pdl_kernel_with(kernel, prefill),
            under_prefill,
            "{kernel}"
        );
        assert_eq!(t.pdl_kernel_with(kernel, decode), under_decode, "{kernel}");
        assert!(
            !t.pdl_kernel_with(kernel, |_| false),
            "{kernel} with no switch"
        );
        assert!(t.pdl_kernel_with(kernel, |_| true), "{kernel} with both");
    }
}

/// The Qwen3.8-27B switches do nothing on another target, and every switch
/// belongs to one target (`configure_pdl` names the target it ignores).
#[test]
fn qwen38_switches_leave_other_targets_alone() {
    let qwen38 = |name: &str| name.starts_with("ATLAS_QWEN38_PDL");
    for model in ["glm-5.3-flash", "qwen3.8-flash-next"] {
        for kernel in QWEN38_PDL_DECODE_KERNELS {
            assert!(
                !target(model).pdl_kernel_with(kernel, qwen38),
                "{model}: {kernel}"
            );
        }
    }
    let names: Vec<&str> = PDL_TARGETS
        .iter()
        .flat_map(|t| t.switches.iter().map(|s| s.name))
        .collect();
    let mut unique = names.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), names.len(), "{names:?}");
}

/// The default Qwen3.8-27B single-token decode chain (FP8 KV, separate gated
/// norm, split SiLU) is on the decode list: a kernel dropped from it pays the
/// launch gap again, silently.
#[test]
fn qwen38_decode_list_covers_the_decode_chain() {
    for kernel in [
        "rms_norm_residual",
        "w8a16_gemv",
        "w4a16_gemv_sw",
        "dense_gemv_ba_gates",
        "causal_conv1d_update_l2norm_f32",
        "gated_delta_rule_decode_f32",
        "gated_rms_norm_f32_input",
        "residual_add_rms_norm",
        "w4a16_gemv_qg",
        "w4a16_gemv_dual",
        "rms_norm",
        "rope_forward_mrope_interleaved",
        "reshape_and_cache_flash_fp8",
        "paged_decode_attn_splitk_fp8",
        "paged_decode_attn_reduce_fp8",
        "sigmoid_gate_mul",
        "w4a16_gemv_dual_sw",
        "moe_silu_mul",
        "bf16_residual_add",
        "dense_gemv_bf16",
    ] {
        assert!(QWEN38_PDL_DECODE_KERNELS.contains(&kernel), "{kernel}");
    }
}
