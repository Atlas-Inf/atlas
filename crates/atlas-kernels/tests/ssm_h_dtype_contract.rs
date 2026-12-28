// SPDX-License-Identifier: AGPL-3.0-only

//! Pins the HIP BF16 conversion shim and the per-target contract for the
//! optional `ssm_h_dtype` converters. PR #526 added unconditional probes for
//! the BF16 pair; targets that intentionally do not compile the converter must
//! declare both directions or the fail-closed boot audit rejects the model.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn hip_bf16_compat_shims_scalar_and_packed_round_to_nearest() {
    let compat = workspace_root().join("crates/atlas-kernels/hip/compat/cuda_bf16.h");
    let src = std::fs::read_to_string(compat).expect("HIP bf16 compatibility header");
    assert!(
        src.contains("__float2bfloat16_rn(const float a)"),
        "HIP compat must provide the scalar CUDA spelling used by ssm_h_dtype.cu"
    );
    assert!(
        src.contains("__floats2bfloat162_rn(const float a, const float b)"),
        "HIP compat must keep the packed CUDA spelling"
    );
}

#[test]
fn expected_absent_ssm_h_dtype_declares_all_four_converters() {
    let root = workspace_root();
    let kernels = root.join("kernels");
    let mut checked = 0usize;
    let mut strix_hip_checked = 0usize;
    let mut strix_checked = 0usize;
    let mut offenders = Vec::new();

    for hw in std::fs::read_dir(&kernels).expect("kernels directory") {
        let hw = hw.expect("hardware entry").path();
        if !hw.is_dir() {
            continue;
        }
        let hw_name = hw.file_name().unwrap().to_string_lossy().into_owned();
        for model in std::fs::read_dir(&hw).expect("hardware model directory") {
            let model = model.expect("model entry").path();
            let model_toml = model.join("MODEL.toml");
            if !model_toml.is_file() {
                continue;
            }
            let text = std::fs::read_to_string(&model_toml).expect("MODEL.toml");
            let parsed: toml::Value = toml::from_str(&text).expect("parse MODEL.toml");
            let Some(entries) = parsed
                .get("expected_absent")
                .and_then(toml::Value::as_table)
                .and_then(|tables| tables.get("ssm_h_dtype"))
                .and_then(toml::Value::as_table)
            else {
                continue;
            };

            checked += 1;
            if hw_name == "strix-hip" {
                strix_hip_checked += 1;
            }
            if hw_name == "strix" {
                strix_checked += 1;
            }

            let declared: BTreeSet<&str> = entries.keys().map(String::as_str).collect();
            let required: BTreeSet<&str> = [
                "ssm_h_state_f16_to_f32",
                "ssm_h_state_f32_to_f16",
                "ssm_h_state_f32_to_bf16",
                "ssm_h_state_bf16_to_f32",
            ]
            .into_iter()
            .collect();
            let missing: BTreeSet<&str> = required.difference(&declared).copied().collect();
            if !missing.is_empty() {
                offenders.push(format!(
                    "{}: missing {:?}",
                    model_toml.strip_prefix(&root).unwrap().display(),
                    missing
                ));
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "incomplete [expected_absent.ssm_h_dtype] contract:\n{}",
        offenders.join("\n")
    );
    assert!(
        strix_hip_checked >= 6,
        "non-vacuity guard: expected at least 6 strix-hip targets, checked {strix_hip_checked}"
    );
    assert!(
        strix_checked >= 1,
        "non-vacuity guard: expected at least 1 strix target, checked {strix_checked}"
    );
    assert!(checked >= strix_hip_checked + strix_checked);
}
