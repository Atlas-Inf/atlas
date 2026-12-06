// SPDX-License-Identifier: AGPL-3.0-only

//! Split out of `config.rs` for file-size budget. Parser for a model family.

#![allow(unused_imports)]

use anyhow::{Context, Result};
use serde_json::Value;

use super::super::{ModelConfig, QuantLayerSpec, QuantizationConfig};

pub fn parse_quantization_config(raw: &serde_json::Value) -> Option<QuantizationConfig> {
    let qc_raw = raw.get("quantization_config")?;
    // NVIDIA ModelOpt's sibling `hf_quant_config.json` (merged into the
    // `quantization_config` slot by `merge_sidecar_quant_config`) nests the
    // quant fields one level deep under a `"quantization"` object and never
    // emits a `quant_method` key — the scheme is implied by
    // `producer.name == "modelopt"`:
    //
    //   { "producer": { "name": "modelopt", ... },
    //     "quantization": { "quant_algo": "NVFP4",
    //                       "exclude_modules": ["lm_head", ...] } }
    //
    // Read at the top level this parses to all-empty and returns `None`,
    // which silently drops the checkpoint into tensor-name heuristics — for
    // a ModelOpt NVFP4 checkpoint (no `.weight_packed`, `.mixer.`-prefixed
    // Nemotron modules) those mis-detect as `Bf16Raw` and limp into a
    // runtime BF16->NVFP4 requant path, degrading a fully-calibrated NVFP4
    // release. `normalize_modelopt_sidecar` lifts the nested object and
    // synthesizes `quant_method` so the rest of this parser sees the
    // canonical flat shape. Already-flat configs pass through unchanged.
    let canonical = normalize_modelopt_sidecar(qc_raw);
    let qc = &canonical;

    // Either scheme may set any of these top-level strings:
    //   quant_method     — scheme name; both schemes set this.
    //   quant_algo       — ModelOpt-specific label (e.g. "NVFP4"). Also
    //                      propagated when producer.name=="modelopt".
    //   format           — compressed-tensors only
    //                      (e.g. "nvfp4-pack-quantized").
    let quant_method = qc
        .get("quant_method")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_string();
    let quant_algo = qc
        .get("quant_algo")
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            // ModelOpt dumps sometimes put quant_algo under
            // `config_groups.group_0.weights.type` as `"float"` with a
            // `num_bits` sibling. Mine those for a best-effort label.
            let group = qc.get("config_groups")?.get("group_0")?;
            let weights = group.get("weights")?;
            let bits = weights.get("num_bits")?.as_u64()?;
            let ty = weights.get("type")?.as_str()?;
            match (bits, ty) {
                (4, "float") => Some("NVFP4"),
                (8, "float") => Some("FP8"),
                _ => None,
            }
        })
        .unwrap_or("")
        .to_string();
    let format = qc
        .get("format")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_string();

    // Ignore list: ModelOpt calls it `ignore`, compressed-tensors calls
    // it `ignore` too at the top level but also has `targets` inside
    // `config_groups`. Collect anything useful from both places.
    let mut ignore_modules: Vec<String> = Vec::new();
    if let Some(arr) = qc.get("ignore").and_then(serde_json::Value::as_array) {
        for v in arr {
            if let Some(s) = v.as_str() {
                ignore_modules.push(s.to_string());
            }
        }
    }
    // compressed-tensors can also use `exclude_modules` (vLLM-style).
    if let Some(arr) = qc
        .get("exclude_modules")
        .and_then(serde_json::Value::as_array)
    {
        for v in arr {
            if let Some(s) = v.as_str()
                && !ignore_modules.contains(&s.to_string())
            {
                ignore_modules.push(s.to_string());
            }
        }
    }

    // HF's native FP8 block-quant spells the ignore list
    // `modules_to_not_convert`, and lists every excluded module LITERALLY
    // rather than as a glob — Qwen3.8-Flash-Next-FP8 ships 943 of them.
    // Missing this reads as "nothing is excluded", which would have the
    // loader expect a scale sibling next to every norm and embedding.
    if let Some(arr) = qc
        .get("modules_to_not_convert")
        .and_then(serde_json::Value::as_array)
    {
        for v in arr {
            if let Some(s) = v.as_str()
                && !ignore_modules.iter().any(|m| m == s)
            {
                ignore_modules.push(s.to_string());
            }
        }
    }

    // Block-scaled FP8 carries a 2-D block grid; a `[128, 128]` weight_block_size
    // means one scale per 128x128 tile, so the sibling is
    // [ceil(rows/128), ceil(cols/128)] rather than per-tensor or per-row.
    let weight_block_size: Vec<usize> = qc
        .get("weight_block_size")
        .and_then(serde_json::Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64().map(|n| n as usize))
                .collect()
        })
        .unwrap_or_default();

    // NVFP4 scales along the INPUT dim in groups (ModelOpt writes
    // `group_size`, typically 16) rather than over a 2-D tile.
    // Top level for a flattened ModelOpt payload; nested under
    // `config_groups.*.weights` for compressed-tensors, which is how the
    // NVFP4 repacks of Qwen3.8-Flash-Next declare it.
    let group_size = qc
        .get("group_size")
        .and_then(serde_json::Value::as_u64)
        .or_else(|| {
            qc.get("config_groups")?
                .as_object()?
                .values()
                .find_map(|g| g.get("weights")?.get("group_size")?.as_u64())
        })
        .unwrap_or(0) as usize;

    // ModelOpt MIXED_PRECISION dumps carry a `quantized_layers` object mapping
    // module path -> {"quant_algo": "...", "group_size": N}. This is the
    // authoritative per-component scheme: nvidia/Qwen3.8-Flash-Next-NVFP4 uses
    // it to declare NVFP4 routed experts, an FP8 PLE table, and an FP8_PB_WO
    // MTP block in one checkpoint — none of which the top-level
    // `quant_algo: "MIXED_PRECISION"` label can express.
    let mut quantized_layers = std::collections::BTreeMap::new();
    if let Some(obj) = qc.get("quantized_layers").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            let Some(algo) = v.get("quant_algo").and_then(|a| a.as_str()) else {
                continue;
            };
            // Enntity/atlas stores the encoding as a plain string with ""
            // for absent; keep Option but normalize absent -> Some("") so
            // MXFP8 entries (field-less) match the `Some("")` consumers and
            // the #199 parse test's 438-count.
            let weight_scale_encoding = Some(
                v.get("weight_scale_encoding")
                    .and_then(|e| e.as_str())
                    .unwrap_or_default()
                    .to_string(),
            );
            let weight_block_size = v
                .get("weight_block_size")
                .and_then(|b| b.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|d| d.as_u64().map(|d| d as usize))
                        .collect()
                })
                .unwrap_or_default();
            quantized_layers.insert(
                k.clone(),
                QuantLayerSpec {
                    quant_algo: algo.to_string(),
                    group_size: v.get("group_size").and_then(|g| g.as_u64()).unwrap_or(0) as usize,
                    weight_scale_encoding,
                    weight_block_size,
                },
            );
        }
    }

    // ModelOpt's HF-standard `config_groups` spelling carries the same fact
    // as `quantized_layers`, but keyed by group: each group's `targets` are
    // the module prefixes and its `weights.num_bits/type/group_size` are the
    // scheme. RadixArk/Qwen4-35B-A3B-NVFP4 uses this form (NVFP4 experts +
    // an FP8 PLE table) while its explicit `quantized_layers` map lives in
    // the sibling hf_quant_config.json. Keep the explicit map authoritative
    // and synthesize only entries the config itself does not already carry.
    if let Some(groups) = qc.get("config_groups").and_then(|g| g.as_object()) {
        for group in groups.values() {
            let Some(weights) = group.get("weights") else {
                continue;
            };
            let algo = match (
                weights.get("num_bits").and_then(|b| b.as_u64()),
                weights.get("type").and_then(|t| t.as_str()),
            ) {
                (Some(4), Some("float")) => "NVFP4",
                (Some(8), Some("float")) => "FP8",
                _ => continue,
            };
            let group_size = weights
                .get("group_size")
                .and_then(|g| g.as_u64())
                .unwrap_or(0) as usize;
            let Some(targets) = group.get("targets").and_then(|t| t.as_array()) else {
                continue;
            };
            for target in targets.iter().filter_map(|t| t.as_str()) {
                quantized_layers
                    .entry(target.to_string())
                    .or_insert(QuantLayerSpec {
                        quant_algo: algo.to_string(),
                        group_size,
                        weight_scale_encoding: Some(String::new()),
                        weight_block_size: Vec::new(),
                    });
            }
        }
    }

    // An empty quant_method with empty ignore list is not a real quant
    // config — skip so callers can fall through to heuristic detection.
    if quant_method.is_empty()
        && quant_algo.is_empty()
        && ignore_modules.is_empty()
        && quantized_layers.is_empty()
    {
        return None;
    }

    Some(QuantizationConfig {
        quant_method,
        quant_algo,
        format,
        ignore_modules,
        weight_block_size,
        group_size,
        quantized_layers,
        // EXL3 carries fields (bits/head_bits/codebook/...) that no other
        // scheme uses; parse them only for an exl3 block so every other
        // checkpoint keeps `None` and pays nothing. Case-insensitive to
        // match `QuantizationConfig::is_exl3`.
        exl3: qc
            .get("quant_method")
            .and_then(Value::as_str)
            .is_some_and(|m| m.eq_ignore_ascii_case("exl3"))
            .then(|| super::exl3::parse_exl3_config(qc).map_err(|m| m.to_string())),
    })
}

/// Flatten a ModelOpt-style `hf_quant_config.json` payload into the canonical
/// shape the rest of [`parse_quantization_config`] reads.
///
/// Two transforms, both no-ops on an already-canonical (HF-standard) block:
///   1. If the payload has a nested `"quantization"` object, lift it to the
///      top level (ModelOpt nests `quant_algo` / `exclude_modules` there).
///   2. If no `quant_method` is present but `producer.name == "modelopt"`,
///      synthesize `quant_method = "modelopt"` so downstream config-first
///      dispatch (`detect_quant_format`, `detect_nvfp4_variant`) recognizes
///      the scheme. An explicit `quant_method` is never overwritten.
fn normalize_modelopt_sidecar(qc_raw: &serde_json::Value) -> serde_json::Value {
    // (1) Lift nested `quantization` object if present.
    let mut canonical = match qc_raw.get("quantization") {
        Some(serde_json::Value::Object(inner)) => serde_json::Value::Object(inner.clone()),
        _ => qc_raw.clone(),
    };

    let Some(obj) = canonical.as_object_mut() else {
        return canonical;
    };

    // (2) Synthesize `quant_method` from `producer.name` when absent.
    let has_method = obj
        .get("quant_method")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|s| !s.is_empty());
    if !has_method {
        let producer_modelopt = qc_raw
            .get("producer")
            .and_then(|p| p.get("name"))
            .and_then(serde_json::Value::as_str)
            .is_some_and(|n| n.eq_ignore_ascii_case("modelopt"));
        if producer_modelopt {
            obj.insert(
                "quant_method".to_string(),
                serde_json::Value::String("modelopt".to_string()),
            );
        }
    }

    canonical
}

#[cfg(test)]
mod tests {
    use super::{normalize_modelopt_sidecar, parse_quantization_config};

    /// The exact `hf_quant_config.json` schema shipped by
    /// `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4`, wrapped by
    /// `merge_sidecar_quant_config` into the `quantization_config` slot.
    #[test]
    fn modelopt_sidecar_nested_schema_preserves_exclusions() {
        let raw = serde_json::json!({
            "quantization_config": {
                "producer": { "name": "modelopt", "version": "0.29.0" },
                "quantization": {
                    "quant_algo": "NVFP4",
                    "kv_cache_quant_algo": "FP8",
                    "group_size": 16,
                    "exclude_modules": [
                        "lm_head",
                        "backbone.layers.4.mixer.in_proj",
                        "backbone.layers.0.mixer.conv1d"
                    ]
                }
            }
        });
        let qc = parse_quantization_config(&raw)
            .expect("ModelOpt nested sidecar must yield a QuantizationConfig");
        assert_eq!(qc.quant_method, "modelopt");
        assert_eq!(qc.quant_algo, "NVFP4");
        assert_eq!(qc.ignore_modules.len(), 3);
        assert!(qc.ignore_modules.iter().any(|m| m == "lm_head"));
        assert!(
            qc.ignore_modules
                .iter()
                .any(|m| m == "backbone.layers.4.mixer.in_proj")
        );
        assert!(
            qc.ignore_modules
                .iter()
                .any(|m| m == "backbone.layers.0.mixer.conv1d")
        );
    }

    /// An already-flat HF-standard block (compressed-tensors) must be
    /// unaffected by the ModelOpt normalization.
    #[test]
    fn flat_compressed_tensors_block_is_not_normalized() {
        let raw = serde_json::json!({
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "nvfp4-pack-quantized",
                "ignore": ["lm_head"]
            }
        });
        let flat = &raw["quantization_config"];
        assert_eq!(normalize_modelopt_sidecar(flat), flat.clone());

        let qc = parse_quantization_config(&raw).expect("flat block must still parse");
        assert_eq!(qc.quant_method, "compressed-tensors");
        assert_eq!(qc.format, "nvfp4-pack-quantized");
        assert_eq!(qc.ignore_modules, vec!["lm_head".to_string()]);
    }

    /// ModelOpt mixed-precision sidecar (Super-120B) — nested, no
    /// `exclude_modules`. Must still resolve `quant_method = modelopt`.
    #[test]
    fn modelopt_mixed_precision_sidecar_parses_without_exclusions() {
        let raw = serde_json::json!({
            "quantization_config": {
                "producer": { "name": "modelopt", "version": "0.43.0" },
                "quantization": {
                    "quant_algo": "MIXED_PRECISION",
                    "kv_cache_quant_algo": "FP8"
                }
            }
        });
        let qc = parse_quantization_config(&raw)
            .expect("mixed-precision sidecar must yield a QuantizationConfig");
        assert_eq!(qc.quant_method, "modelopt");
        assert_eq!(qc.quant_algo, "MIXED_PRECISION");
        assert!(qc.ignore_modules.is_empty());
    }

    /// RadixArk/Qwen4-35B-A3B-NVFP4 uses HF's `config_groups` spelling rather
    /// than an explicit `quantized_layers` map. The targets still have to
    /// become per-component specs: group 0 is NVFP4 experts and group 1 the
    /// FP8 PLE n-gram table.
    #[test]
    fn modelopt_config_group_targets_become_quantized_layers() {
        let target = |i: usize| format!("model.language_model.layers.{i}.mlp.experts");
        let raw = serde_json::json!({
            "quantization_config": {
                "quant_method": "modelopt",
                "config_groups": {
                    "group_0": {
                        "targets": [target(0), target(1)],
                        "weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16},
                        "input_activations": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16}
                    },
                    "group_1": {
                        "targets": ["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"],
                        "weights": {"dynamic": false, "num_bits": 8, "type": "float"},
                        "input_activations": {"dynamic": false, "num_bits": 8, "type": "float"}
                    }
                },
                "ignore": ["lm_head"]
            }
        });
        let qc = parse_quantization_config(&raw).expect("config_groups must parse");
        assert_eq!(qc.quant_algo, "NVFP4");
        assert_eq!(qc.quantized_layers.len(), 3);
        for i in 0..2 {
            let spec = &qc.quantized_layers[&target(i)];
            assert_eq!(spec.quant_algo, "NVFP4");
            assert_eq!(spec.group_size, 16);
        }
        let ple =
            &qc.quantized_layers["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"];
        assert_eq!(ple.quant_algo, "FP8");
        assert_eq!(ple.group_size, 0);
    }

    /// An explicit per-layer entry wins over a config-group target of the same
    /// name; the synthesis fills gaps and must not overwrite the more specific
    /// ModelOpt sidecar spelling.
    #[test]
    fn explicit_quantized_layers_win_over_config_groups() {
        let path = "model.language_model.layers.0.mlp.experts";
        let raw = serde_json::json!({
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    path: {"quant_algo": "W4A16_NVFP4", "group_size": 16, "weight_scale_encoding": "csf"}
                },
                "config_groups": {
                    "group_0": {
                        "targets": [path],
                        "weights": {"num_bits": 4, "type": "float", "group_size": 16}
                    }
                }
            }
        });
        let qc = parse_quantization_config(&raw).expect("must parse");
        let spec = &qc.quantized_layers[path];
        assert_eq!(spec.quant_algo, "W4A16_NVFP4");
        assert_eq!(spec.weight_scale_encoding.as_deref(), Some("csf"));
    }

    /// nvidia/Qwen3.8-Flash-Next-NVFP4: flat ModelOpt block, `MIXED_PRECISION`
    /// top label, and a `quantized_layers` map that must survive into the
    /// config — it is the only place the per-component schemes are declared.
    #[test]
    fn modelopt_mixed_precision_quantized_layers_map_parses() {
        let raw = serde_json::json!({
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "producer": { "name": "modelopt" },
                "quantized_layers": {
                    "model.language_model.layers.3.mlp.experts": {
                        "quant_algo": "NVFP4", "group_size": 16
                    },
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {
                        "quant_algo": "FP8"
                    },
                    "mtp.layers.0.mlp.experts": {
                        "quant_algo": "FP8_PB_WO", "group_size": 128
                    }
                }
            }
        });
        let qc = parse_quantization_config(&raw).expect("must parse");
        assert_eq!(qc.quant_algo, "MIXED_PRECISION");
        assert_eq!(qc.quantized_layers.len(), 3);
        let exp = &qc.quantized_layers["model.language_model.layers.3.mlp.experts"];
        assert_eq!(exp.quant_algo, "NVFP4");
        assert_eq!(exp.group_size, 16);
        assert_eq!(
            qc.quantized_layers["mtp.layers.0.mlp.experts"].quant_algo,
            "FP8_PB_WO"
        );
        // Entries without a group_size still parse, at 0.
        assert_eq!(
            qc.quantized_layers["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"]
                .group_size,
            0
        );
    }
}
