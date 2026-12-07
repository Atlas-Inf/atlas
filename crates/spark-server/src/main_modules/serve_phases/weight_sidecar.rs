// SPDX-License-Identifier: AGPL-3.0-only

//! Weights that live in a checkpoint repo under a file name the safetensors
//! loader does not look for, read without copying or renaming anything:
//!
//! - `--weight-overlay <id>`: an overlay repo's `*.safetensors` (Inkling 2's
//!   Spark NVFP4 overlay ships `spark-nvfp4.safetensors`).
//! - a drafter shipped inside its target's repo: Inkling 2 Mini's DSpark
//!   drafter is `mtp.safetensors`, described by `config.json`'s `mtp_config`,
//!   so `--draft-model thinkingmachines/Inkling-2-Mini` serves it as is.
//!
//! Each file is presented to the loader as `model.safetensors` in a private
//! directory under the temp dir that holds one symlink to it.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// A directory whose only entry is `model.safetensors` -> `file`.
fn single_file_dir(file: &Path, tag: &str) -> Result<PathBuf> {
    let file = file
        .canonicalize()
        .with_context(|| format!("weight file {}", file.display()))?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&file, &mut h);
    let dir = std::env::temp_dir().join(format!(
        "atlas-{tag}-{:016x}-{}",
        std::hash::Hasher::finish(&h),
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let link = dir.join("model.safetensors");
    let _ = std::fs::remove_file(&link);
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&file, &link)
            .with_context(|| format!("link {} -> {}", link.display(), file.display()))?;
        Ok(dir)
    }
    #[cfg(not(unix))]
    {
        let _ = (&file, &link, dir);
        anyhow::bail!("a weight file outside model.safetensors* needs a Unix host")
    }
}

/// The `*.safetensors` files of an overlay directory, name-sorted.
fn safetensors_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("weight overlay {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    files.sort();
    anyhow::ensure!(
        !files.is_empty(),
        "weight overlay {} has no .safetensors file",
        dir.display()
    );
    Ok(files)
}

/// Resolve a `--weight-overlay` specifier to its `*.safetensors` files.
///
/// Accepts a single `.safetensors` file path, a local directory containing
/// `*.safetensors`, or a HuggingFace repo id (which needs no `config.json` —
/// the Enntity/Inkling-2-Mini-Spark-NVFP4 layout).
fn resolve_overlay_files(spec: &str, cache_dir: Option<&Path>) -> Result<Vec<PathBuf>> {
    let as_path = Path::new(spec);
    if as_path.is_file() {
        anyhow::ensure!(
            as_path.extension().is_some_and(|x| x == "safetensors"),
            "weight overlay file {} must end in .safetensors",
            as_path.display()
        );
        return Ok(vec![as_path.to_path_buf()]);
    }
    let dir = resolve_overlay_dir(spec, cache_dir)?;
    safetensors_files(&dir)
}

/// Peek only the safetensors JSON header of `file` and report whether any
/// tensor name starts with `prefix` (zero tensor bytes read).
fn safetensors_header_has_prefix(file: &Path, prefix: &str) -> Result<bool> {
    use std::io::Read;
    let mut f =
        std::fs::File::open(file).with_context(|| format!("open overlay {}", file.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .with_context(|| format!("read safetensors header length {}", file.display()))?;
    let hdr_len = u64::from_le_bytes(len_buf) as usize;
    anyhow::ensure!(
        hdr_len > 0 && hdr_len <= 64 * 1024 * 1024,
        "invalid safetensors header length {hdr_len} in {}",
        file.display()
    );
    let mut hdr_buf = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_buf)
        .with_context(|| format!("read safetensors header {}", file.display()))?;
    let hdr: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&hdr_buf)
        .with_context(|| format!("parse safetensors header {}", file.display()))?;
    Ok(hdr.keys().any(|k| k.starts_with(prefix)))
}

/// True when the base checkpoint should skip `mtp.*` tensors: either the model
/// does not use MTP (`base_skip`), or `--weight-overlay` supplies replacement
/// `mtp.*` weights (e.g. Qwen4's updated `1207` MTP tensors), avoiding both a
/// duplicate-key conflict in `WeightStore::absorb` and 1.7 GB of peak VRAM.
pub(crate) fn skip_mtp_overlay(base_skip: bool, args: &crate::cli::ServeArgs) -> Result<bool> {
    if base_skip {
        return Ok(true);
    }
    let Some(id) = args.weight_overlay.as_deref() else {
        return Ok(false);
    };
    let files = resolve_overlay_files(id, args.cache_dir.as_deref())
        .with_context(|| format!("resolve --weight-overlay {id}"))?;
    for file in &files {
        if safetensors_header_has_prefix(file, "mtp.")? {
            tracing::info!(
                "weight overlay {id}: replacing checkpoint mtp.* weights from {}",
                file.display()
            );
            return Ok(true);
        }
    }
    Ok(false)
}

/// Resolve a `--weight-overlay` specifier to a local directory.
///
/// Unlike `resolve_model_dir`, an overlay repo needs no `config.json` — the
/// Enntity/Inkling-2-Mini-Spark-NVFP4 repo ships only
/// `spark-nvfp4.safetensors` + reports — so a HuggingFace id resolves straight
/// to its `refs/main` snapshot and `safetensors_files` does the validation.
fn resolve_overlay_dir(spec: &str, cache_dir: Option<&Path>) -> Result<PathBuf> {
    let as_path = Path::new(spec);
    if as_path.is_dir() {
        return Ok(as_path.to_path_buf());
    }
    crate::model_resolver::hf_snapshot_dir(spec, cache_dir)
}

/// Load `--weight-overlay` (when given) into `store`.
pub(crate) fn absorb_weight_overlay(
    args: &crate::cli::ServeArgs,
    store: &mut spark_runtime::weights::WeightStore,
    gpu: &dyn spark_runtime::gpu::GpuBackend,
) -> Result<()> {
    let Some(id) = args.weight_overlay.as_deref() else {
        return Ok(());
    };
    let files = resolve_overlay_files(id, args.cache_dir.as_deref())
        .with_context(|| format!("resolve --weight-overlay {id}"))?;
    for file in files {
        let mut loader = spark_runtime::weights::SafetensorsLoader::new();
        loader.peak_memory_multiplier = None;
        let overlay = loader
            .load_file(&file, gpu, 0)
            .with_context(|| format!("load weight overlay {}", file.display()))?;
        tracing::info!(
            "weight overlay {id}: {} tensors from {}",
            overlay.len(),
            file.display()
        );
        store.absorb(overlay)?;
    }
    Ok(())
}

/// A drafter shipped inside its target's checkpoint: the drafter config
/// (`config.json`'s `mtp_config` plus the tokenizer's vocab size) and the
/// directory to load its weights from, when `dir` is such a checkpoint.
pub(crate) fn embedded_drafter(dir: &Path, config_json: &str) -> Result<Option<(String, PathBuf)>> {
    let raw: serde_json::Value =
        serde_json::from_str(config_json).context("Parsing drafter config.json")?;
    let Some(mtp) = raw.get("mtp_config").and_then(|m| m.as_object()) else {
        return Ok(None);
    };
    let weights = dir.join("mtp.safetensors");
    if !weights.exists() {
        return Ok(None);
    }
    let vocab = raw
        .pointer("/text_config/unpadded_vocab_size")
        .and_then(|v| v.as_u64())
        .context("a checkpoint with an mtp_config drafter needs text_config.unpadded_vocab_size")?;
    let mut config = mtp.clone();
    config.insert("vocab_size".into(), vocab.into());
    tracing::info!(
        "DFlash: drafter is the checkpoint's own mtp.safetensors (mtp_config, vocab {vocab})"
    );
    Ok(Some((
        serde_json::Value::Object(config).to_string(),
        single_file_dir(&weights, "drafter")?,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_drafter_reads_mtp_config_and_vocab() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("mtp.safetensors"), b"x").unwrap();
        let cfg = r#"{"mtp_config":{"markov_head_type":"rnn_hidden","block_size":8},
                      "text_config":{"unpadded_vocab_size":201088}}"#;
        let (json, wdir) = embedded_drafter(dir.path(), cfg).unwrap().unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["vocab_size"], 201088);
        assert_eq!(v["block_size"], 8);
        assert!(wdir.join("model.safetensors").exists());
    }

    #[test]
    fn plain_drafter_is_not_embedded() {
        let dir = tempfile::tempdir().unwrap();
        assert!(
            embedded_drafter(dir.path(), r#"{"hidden_size":8}"#)
                .unwrap()
                .is_none()
        );
        // mtp_config without the weights file is not an embedded drafter either
        let cfg = r#"{"mtp_config":{},"text_config":{"unpadded_vocab_size":4}}"#;
        assert!(embedded_drafter(dir.path(), cfg).unwrap().is_none());
    }

    /// An overlay repo ships weights + reports but no config.json (the
    /// Enntity/Inkling-2-Mini-Spark-NVFP4 layout), so it resolves through
    /// `hf_snapshot_dir`, not `resolve_model_dir`.
    #[test]
    fn overlay_resolves_config_less_hf_snapshot() {
        let tmp = tempfile::tempdir().unwrap();
        let model_cache = tmp.path().join("models--Org--Overlay");
        let snapshot = model_cache.join("snapshots").join("abc");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(model_cache.join("refs")).unwrap();
        std::fs::write(model_cache.join("refs/main"), "abc").unwrap();
        std::fs::write(snapshot.join("spark-nvfp4.safetensors"), b"w").unwrap();

        let dir = resolve_overlay_dir("Org/Overlay", Some(tmp.path())).unwrap();
        assert_eq!(dir, snapshot);
        let files = safetensors_files(&dir).unwrap();
        assert_eq!(files, vec![snapshot.join("spark-nvfp4.safetensors")]);

        // The model resolver still demands config.json — the reason the
        // overlay gets its own resolver.
        assert!(crate::model_resolver::resolve_model_dir("Org/Overlay", Some(tmp.path())).is_err());
    }

    #[test]
    fn overlay_accepts_single_safetensors_file_and_detects_mtp_prefix() {
        let tmp = tempfile::tempdir().unwrap();
        let mtp_file = tmp.path().join("mtp_1207.safetensors");
        let hdr = br#"{"mtp.fc_hidden.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#;
        let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(hdr);
        bytes.extend_from_slice(&[0u8; 2]);
        std::fs::write(&mtp_file, &bytes).unwrap();

        let files = resolve_overlay_files(mtp_file.to_str().unwrap(), None).unwrap();
        assert_eq!(files, vec![mtp_file.clone()]);
        assert!(safetensors_header_has_prefix(&mtp_file, "mtp.").unwrap());
        assert!(!safetensors_header_has_prefix(&mtp_file, "model.").unwrap());

        let other = tmp.path().join("other.safetensors");
        let hdr2 = br#"{"spark.w":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#;
        let mut b2 = (hdr2.len() as u64).to_le_bytes().to_vec();
        b2.extend_from_slice(hdr2);
        b2.extend_from_slice(&[0u8; 2]);
        std::fs::write(&other, &b2).unwrap();
        assert!(!safetensors_header_has_prefix(&other, "mtp.").unwrap());
    }
}
