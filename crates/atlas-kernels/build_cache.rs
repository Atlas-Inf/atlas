// SPDX-License-Identifier: AGPL-3.0-only

//! Persistent content-addressed kernel object cache.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use sha2::{Digest, Sha256};

pub const CACHE_SCHEMA: u32 = 1;

pub struct CacheKeyInputs<'a> {
    pub source: &'a Path,
    pub workspace_root: &'a Path,
    pub mirror_root: Option<&'a Path>,
    pub include_paths: &'a [PathBuf],
    pub compat_dir: Option<&'a Path>,
    pub compiler_id: Option<&'a str>,
    pub target_os: &'a str,
    pub output_ext: &'a str,
    pub arch: &'a str,
    pub extra_flags: &'a [String],
    pub extra_nvcc_flags: Option<&'a str>,
    pub no_strict: bool,
    pub is_hip: bool,
}

pub struct KeyResult {
    pub key: String,
    pub workspace_deps: Vec<PathBuf>,
}

pub fn compute_key(inputs: &CacheKeyInputs<'_>) -> std::io::Result<Option<KeyResult>> {
    let Some(compiler_id) = inputs.compiler_id.filter(|id| !id.trim().is_empty()) else {
        return Ok(None);
    };
    let canonical_root = canonical(inputs.workspace_root);
    let canonical_mirror = inputs.mirror_root.map(canonical);
    let mut closure = BTreeSet::new();
    let mut unresolved_raw = BTreeSet::new();
    expand(
        inputs.source,
        inputs.include_paths,
        &mut closure,
        &mut unresolved_raw,
    )?;

    let mut digest = Sha256::new();
    digest.update(b"atlas-kernel-cache\0");
    digest.update(CACHE_SCHEMA.to_le_bytes());
    field(&mut digest, b"compiler", compiler_id.as_bytes());
    field(&mut digest, b"target-os", inputs.target_os.as_bytes());
    field(&mut digest, b"output-ext", inputs.output_ext.as_bytes());
    field(&mut digest, b"arch", inputs.arch.as_bytes());
    digest.update(b"\0flags\0");
    for flag in inputs.extra_flags {
        bytes_with_len(&mut digest, flag.as_bytes());
    }
    digest.update(b"\0extra-nvcc-flags\0");
    match inputs.extra_nvcc_flags {
        Some(value) => {
            digest.update([1]);
            bytes_with_len(&mut digest, value.as_bytes());
        }
        None => digest.update([0]),
    }
    digest.update(b"\0modes\0");
    digest.update([u8::from(inputs.no_strict), u8::from(inputs.is_hip)]);

    let mut workspace_deps = BTreeSet::new();
    if let Some(compat_dir) = inputs.compat_dir.filter(|_| inputs.is_hip) {
        digest.update(b"\0compat\0");
        for path in regular_files(compat_dir)? {
            let name = path
                .strip_prefix(compat_dir)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            bytes_with_len(&mut digest, name.as_bytes());
            let bytes = std::fs::read(&path)?;
            bytes_with_len(&mut digest, &bytes);
            let canonical_path = canonical(&path);
            if canonical_path.starts_with(&canonical_root) {
                workspace_deps.insert(canonical_path);
            }
        }
    }

    let unresolved: BTreeSet<String> = unresolved_raw
        .into_iter()
        .map(|(from, include)| {
            format!(
                "{} -> {include}",
                label(&from, &canonical_root, canonical_mirror.as_deref())
            )
        })
        .collect();

    digest.update(b"\0files\0");
    for path in &closure {
        let text = label(path, &canonical_root, canonical_mirror.as_deref());
        bytes_with_len(&mut digest, text.as_bytes());
        let bytes = std::fs::read(path)?;
        bytes_with_len(&mut digest, &bytes);
        if path.starts_with(&canonical_root) {
            workspace_deps.insert(path.clone());
        }
    }
    digest.update(b"\0unresolved\0");
    for entry in &unresolved {
        bytes_with_len(&mut digest, entry.as_bytes());
    }

    Ok(Some(KeyResult {
        key: format!("{:x}", digest.finalize()),
        workspace_deps: workspace_deps.into_iter().collect(),
    }))
}

pub fn default_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = non_empty_env("XDG_CACHE_HOME") {
        return Some(PathBuf::from(dir).join("atlas").join("kernel-cache"));
    }
    #[cfg(windows)]
    {
        if let Some(dir) = non_empty_env("LOCALAPPDATA") {
            return Some(PathBuf::from(dir).join("atlas").join("kernel-cache"));
        }
        if let Some(dir) = non_empty_env("USERPROFILE") {
            return Some(
                PathBuf::from(dir)
                    .join(".cache")
                    .join("atlas")
                    .join("kernel-cache"),
            );
        }
    }
    #[cfg(not(windows))]
    if let Some(dir) = non_empty_env("HOME") {
        return Some(
            PathBuf::from(dir)
                .join(".cache")
                .join("atlas")
                .join("kernel-cache"),
        );
    }
    None
}

pub fn cache_path(cache_dir: &Path, key: &str, ext: &str) -> PathBuf {
    cache_dir
        .join(&key[..2.min(key.len())])
        .join(format!("{key}.{ext}"))
}

pub fn try_restore(cache_dir: &Path, key: &str, ext: &str, dst: &Path) -> bool {
    let src = cache_path(cache_dir, key, ext);
    let valid = src
        .metadata()
        .map(|m| m.is_file() && m.len() > 0)
        .unwrap_or(false);
    valid && std::fs::copy(&src, dst).is_ok()
}

pub fn store_atomic(
    cache_dir: &Path,
    key: &str,
    ext: &str,
    compiled_file: &Path,
) -> std::io::Result<()> {
    if compiled_file.metadata()?.len() == 0 {
        return Ok(());
    }
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let final_path = cache_path(cache_dir, key, ext);
    let parent = final_path.parent().expect("cache path has a parent");
    std::fs::create_dir_all(parent)?;
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{key}.{ext}.tmp.{}.{}", std::process::id(), seq));
    let result =
        std::fs::copy(compiled_file, &tmp).and_then(|_| std::fs::rename(&tmp, &final_path));
    if let Err(err) = result {
        let _ = std::fs::remove_file(&tmp);
        #[cfg(windows)]
        if final_path.is_file() {
            return Ok(());
        }
        return Err(err);
    }
    Ok(())
}

fn expand(
    file: &Path,
    include_paths: &[PathBuf],
    out: &mut BTreeSet<PathBuf>,
    unresolved: &mut BTreeSet<(PathBuf, String)>,
) -> std::io::Result<()> {
    let canonical = canonical(file);
    if !out.insert(canonical.clone()) {
        return Ok(());
    }
    let text = std::fs::read_to_string(&canonical)?;
    let dir = canonical.parent().unwrap_or(Path::new("."));
    for include in quoted_includes(&text) {
        let relative = dir.join(&include);
        let target = if relative.exists() {
            Some(relative)
        } else {
            include_paths
                .iter()
                .map(|base| base.join(&include))
                .find(|path| path.exists())
        };
        match target {
            Some(target) => expand(&target, include_paths, out, unresolved)?,
            None => {
                unresolved.insert((canonical.clone(), include));
            }
        };
    }
    Ok(())
}

fn quoted_includes(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        let Some(rest) = trimmed.strip_prefix("#include") else {
            continue;
        };
        let rest = rest.trim_start();
        let Some(rest) = rest.strip_prefix('"') else {
            continue;
        };
        if let Some(end) = rest.find('"') {
            found.push(rest[..end].to_string());
        }
    }
    found
}

fn canonical(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

fn label(path: &Path, root: &Path, mirror_root: Option<&Path>) -> String {
    if let Ok(rel) = path.strip_prefix(root) {
        rel.to_string_lossy().replace('\\', "/")
    } else if let Some(rel) = mirror_root.and_then(|mirror| path.strip_prefix(mirror).ok()) {
        rel.to_string_lossy().replace('\\', "/")
    } else {
        path.to_string_lossy().replace('\\', "/")
    }
}

fn regular_files(root: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    if !root.is_dir() {
        return Ok(out);
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                out.push(path);
            }
        }
    }
    out.sort_by_key(|path| {
        path.strip_prefix(root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/")
    });
    Ok(out)
}

fn field(digest: &mut Sha256, name: &[u8], value: &[u8]) {
    digest.update(b"\0");
    digest.update(name);
    digest.update(b"\0");
    bytes_with_len(digest, value);
}

fn bytes_with_len(digest: &mut Sha256, bytes: &[u8]) {
    digest.update(bytes.len().to_le_bytes());
    digest.update(bytes);
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}
