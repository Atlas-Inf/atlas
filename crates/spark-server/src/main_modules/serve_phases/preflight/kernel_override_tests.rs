// SPDX-License-Identifier: AGPL-3.0-only

use std::borrow::Cow;
use std::fs;

use super::apply_kernel_dir_overrides;

static A: &[u8] = b"embedded-a";
static B: &[u8] = b"embedded-b";
const EMBEDDED: &[(&str, &[u8])] = &[("argmax_bf16", A), ("gemm", B)];

#[test]
fn exact_stem_overrides_and_leaves_others_borrowed() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("argmax_bf16.fatbin"), b"override").unwrap();
    let (merged, names) = apply_kernel_dir_overrides(dir.path(), EMBEDDED).unwrap();
    assert_eq!(names, ["argmax_bf16"]);
    assert_eq!(merged[0].1.as_ref(), b"override");
    assert!(matches!(merged[0].1, Cow::Owned(_)));
    assert_eq!(merged[1].1.as_ref(), B);
    assert!(matches!(merged[1].1, Cow::Borrowed(_)));
}

#[test]
fn target_prefix_stem_overrides() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("t0__argmax_bf16.fatbin"), b"override").unwrap();
    let (_, names) = apply_kernel_dir_overrides(dir.path(), EMBEDDED).unwrap();
    assert_eq!(names, ["argmax_bf16"]);
}

#[test]
fn ignores_non_kernel_files() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("notes.txt"), b"ignore").unwrap();
    fs::create_dir(dir.path().join("nested.fatbin")).unwrap();
    fs::write(dir.path().join("argmax_bf16.fatbin"), b"override").unwrap();
    let (merged, _) = apply_kernel_dir_overrides(dir.path(), EMBEDDED).unwrap();
    assert_eq!(merged[0].1.as_ref(), b"override");
}

#[test]
fn missing_and_empty_dirs_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing");
    assert!(apply_kernel_dir_overrides(&missing, EMBEDDED).is_err());
    assert!(apply_kernel_dir_overrides(dir.path(), EMBEDDED).is_err());
}

#[test]
fn zero_byte_file_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("argmax_bf16.fatbin"), b"").unwrap();
    let err = apply_kernel_dir_overrides(dir.path(), EMBEDDED).unwrap_err();
    assert!(err.to_string().contains("empty kernel override file"));
}

#[test]
fn unknown_module_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("bogus.fatbin"), b"override").unwrap();
    let err = apply_kernel_dir_overrides(dir.path(), EMBEDDED).unwrap_err();
    assert!(err.to_string().contains("does not match"));
}

#[test]
fn duplicate_module_fails_closed() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("argmax_bf16.fatbin"), b"one").unwrap();
    fs::write(dir.path().join("t0__argmax_bf16.fatbin"), b"two").unwrap();
    let err = apply_kernel_dir_overrides(dir.path(), EMBEDDED).unwrap_err();
    assert!(err.to_string().contains("ambiguous kernel override"));
}
