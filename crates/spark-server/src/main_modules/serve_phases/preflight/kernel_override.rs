// SPDX-License-Identifier: AGPL-3.0-only

//! Optional runtime overlay for compiled kernel module blobs.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

const KERNEL_EXTENSIONS: [&str; 3] = ["fatbin", "co", "ptx"];
type KernelBlobs = Vec<(&'static str, Cow<'static, [u8]>)>;

fn module_stem(file_stem: &str) -> &str {
    let bytes = file_stem.as_bytes();
    if bytes.len() > 3 && bytes[0] == b't' {
        let mut pos = 1;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos > 1 && bytes[pos..].starts_with(b"__") {
            return &file_stem[pos + 2..];
        }
    }
    file_stem
}

/// Merge compiled kernel files from `dir` over the embedded module set.
pub(crate) fn apply_kernel_dir_overrides(
    dir: &Path,
    embedded: &[(&'static str, &'static [u8])],
) -> Result<(KernelBlobs, Vec<&'static str>)> {
    ensure!(
        dir.is_dir(),
        "kernel override dir does not exist: {}",
        dir.display()
    );
    let module_names: BTreeSet<&'static str> = embedded.iter().map(|(name, _)| *name).collect();
    let mut entries = Vec::new();
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("read kernel override dir {}", dir.display()))?
    {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        let ext_matches = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| KERNEL_EXTENSIONS.contains(&ext));
        if ext_matches {
            entries.push(path);
        }
    }
    entries.sort();
    ensure!(
        !entries.is_empty(),
        "kernel override dir contains no .fatbin/.co/.ptx files: {}",
        dir.display()
    );

    let mut overrides: BTreeMap<&'static str, Vec<u8>> = BTreeMap::new();
    for path in entries {
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .with_context(|| {
                format!(
                    "kernel override file has non-UTF-8 stem: {}",
                    path.display()
                )
            })?;
        let stripped = module_stem(stem);
        let Some(&module) = module_names.get(stripped) else {
            bail!(
                "kernel override file {} does not match any embedded kernel module",
                path.display()
            );
        };
        let bytes = std::fs::read(&path)
            .with_context(|| format!("read kernel override {}", path.display()))?;
        ensure!(
            !bytes.is_empty(),
            "empty kernel override file: {}",
            path.display()
        );
        ensure!(
            !overrides.contains_key(module),
            "ambiguous kernel override for module {module} in {}",
            dir.display()
        );
        overrides.insert(module, bytes);
    }

    let merged = embedded
        .iter()
        .map(|(name, blob)| {
            let blob = match overrides.get(name) {
                Some(bytes) => Cow::Owned(bytes.clone()),
                None => Cow::Borrowed(*blob),
            };
            (*name, blob)
        })
        .collect();
    Ok((merged, overrides.keys().copied().collect()))
}

#[cfg(test)]
#[path = "kernel_override_tests.rs"]
mod tests;
