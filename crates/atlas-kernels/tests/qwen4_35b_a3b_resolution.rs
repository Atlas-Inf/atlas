// SPDX-License-Identifier: AGPL-3.0-only

//! Target-resolution pins for `qwen4-35b-a3b`
//! (`model_type = "qwen4_exp"`, `hidden_size = 2048`) on both `strix-hip` and `gb10`.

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
    hf_id: Option<&'static str>,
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
            let hf_id = toml
                .get("model")
                .and_then(|m| m.get("hf_id"))
                .and_then(|v| v.as_str())
                .map(leak);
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
                hf_id,
                type_matches,
                match_names,
            }
        })
        .collect()
}

fn parsed_targets(hw: &str) -> Vec<ParsedTarget> {
    parse_targets(hw)
}

fn resolve_on_parsed(
    hw: &str,
    parsed: &[ParsedTarget],
    model_type: &str,
    hidden: usize,
    refs: &[&str],
) -> Option<&'static str> {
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
fn qwen4_35b_a3b_resolves_cleanly_on_strix_hip_and_gb10() {
    for hw in ["strix-hip", "gb10"] {
        let parsed = parsed_targets(hw);
        for model_ref in [
            "nvidia/Qwen4-35B-A3B-NVFP4",
            "nvidia/Qwen4-35B-A3B-FP4-Local",
            "Qwen/Qwen4-35B-A3B-FP8",
            "RadixArk/Qwen4-35B-A3B-NVFP4",
        ] {
            assert_eq!(
                resolve_on_parsed(hw, &parsed, "qwen4_exp", 2048, &[model_ref]),
                Some("qwen4-35b-a3b"),
                "{hw}: {model_ref}"
            );
        }
        assert_eq!(
            resolve_on_parsed(hw, &parsed, "qwen4_exp", 2048, &[]),
            Some("qwen4-35b-a3b")
        );
        assert_eq!(
            resolve_on_parsed(
                hw,
                &parsed,
                "qwen4_exp",
                2560,
                &["nvidia/Qwen3.8-Flash-Next-NVFP4"],
            ),
            Some("qwen3.8-flash-next")
        );
        let qwen4 = parsed
            .iter()
            .find(|t| t.name == "qwen4-35b-a3b")
            .expect("qwen4-35b-a3b target");
        assert_eq!(
            qwen4.hf_id,
            Some("nvidia/Qwen4-35B-A3B-NVFP4"),
            "{hw} hf_id"
        );
    }
}
