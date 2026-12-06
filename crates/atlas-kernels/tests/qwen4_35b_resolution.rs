// SPDX-License-Identifier: AGPL-3.0-only

//! Target-resolution and contract pins for the dense `qwen4-35b` target
//! (`model_type = "qwen4_exp"`, `hidden_size = 5120`).
//!
//! Kept in its own integration test file so `tests/target_resolution.rs`
//! stays under the 500-LoC file-size cap.

use atlas_kernels::ModelTypeMatch;
use atlas_kernels::resolve::{ResolveCandidate, resolve_target};
use std::path::{Path, PathBuf};

fn hw_dir(hw: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/atlas-kernels is two levels below the workspace root")
        .join("kernels")
        .join(hw)
}

struct ParsedTarget {
    name: &'static str,
    type_matches: Vec<ModelTypeMatch>,
    match_names: Vec<&'static str>,
}

fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn parse_targets(hw: &str) -> Vec<ParsedTarget> {
    let dir = hw_dir(hw);
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{} readable: {e}", dir.display()))
        .filter_map(|e| {
            let e = e.ok()?;
            let name = e.file_name().to_string_lossy().to_string();
            e.path().join("MODEL.toml").exists().then_some(name)
        })
        .collect();
    names.sort();
    names
        .into_iter()
        .map(|name| {
            let path = dir.join(&name).join("MODEL.toml");
            let text = std::fs::read_to_string(&path).expect("readable MODEL.toml");
            let toml: toml::Value = toml::from_str(&text)
                .unwrap_or_else(|e| panic!("bad TOML in {}: {e}", path.display()));
            let type_matches = toml
                .get("model_types")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .map(|entry| ModelTypeMatch {
                            model_type: leak(
                                entry
                                    .get("model_type")
                                    .and_then(|v| v.as_str())
                                    .expect("model_type is a string"),
                            ),
                            hidden_size: entry
                                .get("hidden_size")
                                .and_then(|v| v.as_integer())
                                .map(|v| v as usize),
                        })
                        .collect()
                })
                .unwrap_or_default();
            let match_names = toml
                .get("model")
                .and_then(|m| m.get("match_names"))
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .map(|v| leak(v.as_str().expect("match_names entries are strings")))
                        .collect()
                })
                .unwrap_or_default();
            ParsedTarget {
                name: leak(&name),
                type_matches,
                match_names,
            }
        })
        .collect()
}

fn resolve_on(hw: &str, model_type: &str, hidden: usize, refs: &[&str]) -> Option<&'static str> {
    let parsed = parse_targets(hw);
    let cands: Vec<ResolveCandidate<'_>> = parsed
        .iter()
        .map(|t| ResolveCandidate {
            name: t.name,
            type_matches: &t.type_matches,
            match_names: &t.match_names,
        })
        .collect();
    resolve_target(&cands, model_type, hidden, refs)
        .unwrap_or_else(|e| panic!("{hw}: ({model_type}, {hidden}, {refs:?}) errored: {e}"))
        .map(|i| parsed[i].name)
}

#[test]
fn strix_hip_qwen4_35b_resolves_without_colliding_with_flash_next() {
    assert_eq!(
        resolve_on("strix-hip", "qwen4_exp", 5120, &["Qwen/Qwen4-35B"]),
        Some("qwen4-35b")
    );
    // Unique (model_type, hidden_size) pair resolves even without a name hint.
    assert_eq!(
        resolve_on("strix-hip", "qwen4_exp", 5120, &[]),
        Some("qwen4-35b")
    );
    assert_eq!(
        resolve_on(
            "strix-hip",
            "qwen4_exp",
            2560,
            &["nvidia/Qwen3.8-Flash-Next-NVFP4"]
        ),
        Some("qwen3.8-flash-next")
    );
}

#[test]
fn strix_hip_qwen4_35b_declares_moe_persist_marker_absent() {
    let root = hw_dir("strix-hip").join("qwen4-35b");
    assert!(
        !root.join("nvfp4/moe_persist_marker.cu").exists(),
        "dense qwen4-35b must not ship moe_persist_marker.cu"
    );
    let text = std::fs::read_to_string(root.join("MODEL.toml")).expect("readable MODEL.toml");
    let toml: toml::Value = toml::from_str(&text).expect("valid TOML");
    let absent = toml
        .get("expected_absent")
        .and_then(|v| v.get("moe_persist_marker"))
        .and_then(|v| v.get("moe_w4a16_k64_strides_m_tiles"));
    assert!(
        absent.is_some(),
        "strix-hip/qwen4-35b/MODEL.toml must declare expected_absent.moe_persist_marker"
    );
}

#[test]
fn gb10_qwen4_35b_resolves_without_colliding_with_flash_next() {
    assert_eq!(
        resolve_on("gb10", "qwen4_exp", 5120, &["Qwen/Qwen4-35B"]),
        Some("qwen4-35b")
    );
    assert_eq!(
        resolve_on("gb10", "qwen4_exp", 5120, &[]),
        Some("qwen4-35b")
    );
    assert_eq!(
        resolve_on(
            "gb10",
            "qwen4_exp",
            2560,
            &["nvidia/Qwen3.8-Flash-Next-NVFP4"]
        ),
        Some("qwen3.8-flash-next")
    );
}

#[test]
fn gb10_qwen4_35b_declares_moe_persist_marker_absent() {
    let root = hw_dir("gb10").join("qwen4-35b");
    assert!(
        !root.join("nvfp4/moe_persist_marker.cu").exists(),
        "dense qwen4-35b must not ship moe_persist_marker.cu"
    );
    let text = std::fs::read_to_string(root.join("MODEL.toml")).expect("readable MODEL.toml");
    let toml: toml::Value = toml::from_str(&text).expect("valid TOML");
    let absent = toml
        .get("expected_absent")
        .and_then(|v| v.get("moe_persist_marker"))
        .and_then(|v| v.get("moe_w4a16_k64_strides_m_tiles"));
    assert!(
        absent.is_some(),
        "gb10/qwen4-35b/MODEL.toml must declare expected_absent.moe_persist_marker"
    );
}
