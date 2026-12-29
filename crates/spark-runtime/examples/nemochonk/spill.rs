// SPDX-License-Identifier: AGPL-3.0-only
//! Whole recurrent checkpoints. Reuse Atlas tier positional I/O, with one
//! immutable, checksummed record per prompt instead of a global swap file.
//! The directory must be private: KV is as sensitive as the original prompt.
use super::*;
use atlas_tier::pio::{read_exact_at, write_all_at};
use std::{
    fs::{self, File, OpenOptions},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    path::PathBuf,
};
const CHUNK: usize = 8 << 20;
pub(super) struct Key {
    pub(super) scope: [u8; 32],
    pub(super) ids: Vec<u32>,
}
fn scope_id(scope: Option<&str>) -> [u8; 32] {
    Sha256::digest(scope.unwrap_or("").as_bytes()).into()
}
impl Key {
    pub(super) fn new(scope: Option<&str>, ids: &[u32]) -> Self {
        // MTP key at p also incorporates x[p+1]. Match that token but
        // recompute its target row. A closed thinking block can disappear
        // when the assistant reply is rendered back into the chat template.
        let n = if ids.ends_with(&[34, 35]) && ids.len() > 3 {
            ids.len() - 2
        } else {
            ids.len()
        };
        Self {
            scope: scope_id(scope),
            ids: ids[..n].to_vec(),
        }
    }
    pub(super) fn matches(&self, scope: Option<&str>, ids: &[u32]) -> usize {
        if self.scope == scope_id(scope) && ids.starts_with(&self.ids) {
            self.ids.len() - 1
        } else {
            0
        }
    }
}
pub(super) struct Disk {
    root: PathBuf,
    budget: u64,
    _lock: File,
}
fn name(scope: &[u8; 32], ids: &[u32]) -> String {
    let mut h = Sha256::new();
    h.update(scope);
    for &token in ids {
        h.update(token.to_le_bytes());
    }
    format!("{}-{:x}.kv", ids.len(), h.finalize())
}
fn segments(e: &Engine<'_>, i: usize, snap: P, n: usize) -> impl Iterator<Item = (P, usize)> {
    let row = e.kv_row_bytes();
    let copy = e.kv_copy_bytes(n);
    std::iter::once((snap, REC))
        .chain((0..9).map(move |j| (e.kv.offset((i * 9 + j) * e.cap as usize * row), copy)))
}
fn files(root: &Path) -> Result<Vec<(std::time::SystemTime, PathBuf, u64)>> {
    let mut rows = Vec::new();
    for row in fs::read_dir(root)? {
        let row = row?;
        let path = row.path();
        if row.file_type()?.is_file() && path.extension().is_some_and(|x| x == "kv") {
            let meta = row.metadata()?;
            rows.push((meta.modified()?, path, meta.len()));
        }
    }
    rows.sort_by_key(|r| r.0);
    Ok(rows)
}
impl Disk {
    pub fn open() -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("NANO_PREFIX_DIR") else {
            return Ok(None);
        };
        let budget = std::env::var("NANO_PREFIX_GB")?.parse::<u64>()?;
        ensure!((1..=1024).contains(&budget), "invalid NVMe budget");
        let ns = std::env::var("NANO_PREFIX_NAMESPACE")?;
        ensure!(
            ns.len() == 64 && ns.bytes().all(|v| v.is_ascii_hexdigit()),
            "invalid cache namespace"
        );
        let root = PathBuf::from(path).join("sparkchonk-v1").join(ns);
        ensure!(root.is_absolute(), "use an absolute disk path");
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&root)?;
        let meta = root.symlink_metadata()?;
        // SAFETY: geteuid has no arguments or preconditions.
        ensure!(
            meta.is_dir() && meta.uid() == unsafe { libc::geteuid() } && meta.mode() & 0o077 == 0,
            "cache namespace must be a private directory"
        );
        ensure!(
            atlas_tier::unsuitable_swap_fs(&root).is_none(),
            "use a local disk for prefix offload"
        );
        let lock = File::open(&root)?;
        lock.try_lock().context("cache in use")?;
        let disk = Self {
            root,
            budget: budget << 30,
            _lock: lock,
        };
        disk.trim(0)?;
        Ok(Some(disk))
    }
    fn trim(&self, extra: u64) -> Result<()> {
        let rows = files(&self.root)?;
        let mut total: u64 = rows.iter().map(|x| x.2).sum();
        for (_, path, n) in rows {
            if total + extra <= self.budget {
                break;
            }
            fs::remove_file(path)?;
            total -= n;
        }
        Ok(())
    }
    pub fn save(&self, e: &Engine<'_>, i: usize, snap: P, k: &Key) -> Result<()> {
        let n = k.ids.len() - 1;
        let size = (REC + 9 * e.kv_copy_bytes(n) + 32) as u64;
        if n == 0 || size > self.budget {
            return Ok(());
        }
        let key = name(&k.scope, &k.ids);
        let final_path = self.root.join(&key);
        if final_path.is_file() {
            return Ok(());
        }
        self.trim(size)?;
        let temp = self.root.join("incomplete");
        let _ = fs::remove_file(&temp);
        let f = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&temp)?;
        let mut buf = vec![0; CHUNK];
        let mut hash = Sha256::new();
        hash.update(&key);
        if e.fp8_kv {
            hash.update(b"fp8kv1");
        }
        let mut off = 0;
        let result = (|| -> Result<()> {
            for (ptr, len) in segments(e, i, snap, n) {
                for p in (0..len).step_by(CHUNK) {
                    let b = &mut buf[..(len - p).min(CHUNK)];
                    e.gpu.copy_d2h(ptr.offset(p), b)?;
                    hash.update(&*b);
                    write_all_at(&f, b, off)?;
                    off += b.len() as u64;
                }
            }
            write_all_at(&f, &hash.finalize(), off)?;
            f.sync_data()?;
            fs::rename(&temp, final_path)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(temp);
        }
        result
    }
    pub fn restore(&self, e: &Engine<'_>, i: usize, snap: P, k: &Key) -> Result<usize> {
        let mut lengths: Vec<usize> = files(&self.root)?
            .iter()
            .filter_map(|(_, path, _)| path.file_name()?.to_str()?.split_once('-')?.0.parse().ok())
            .filter(|&n| n > 1 && n <= k.ids.len())
            .collect();
        lengths.sort_unstable();
        lengths.dedup();
        for len in lengths.into_iter().rev() {
            let key = name(&k.scope, &k.ids[..len]);
            let path = self.root.join(&key);
            if !path.is_file() {
                continue;
            }
            let f = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&path)?;
            let n = len - 1;
            let mut buf = vec![0; CHUNK];
            let mut hash = Sha256::new();
            hash.update(key);
            if e.fp8_kv {
                hash.update(b"fp8kv1");
            }
            let mut off = 0;
            if f.metadata()?.len() != (REC + 9 * e.kv_copy_bytes(n) + 32) as u64 {
                fs::remove_file(path)?;
                bail!("wrong checkpoint length");
            }
            for (ptr, len) in segments(e, i, snap, n) {
                for p in (0..len).step_by(CHUNK) {
                    let b = &mut buf[..(len - p).min(CHUNK)];
                    read_exact_at(&f, b, off)?;
                    off += b.len() as u64;
                    hash.update(&*b);
                    e.gpu.copy_h2d(b, ptr.offset(p))?;
                }
            }
            let mut expected = [0u8; 32];
            read_exact_at(&f, &mut expected, off)?;
            if hash.finalize()[..] != expected {
                fs::remove_file(path)?;
                bail!("invalid checkpoint digest");
            }
            let _ = f.set_modified(std::time::SystemTime::now());
            return Ok(n);
        }
        Ok(0)
    }
}
#[test]
fn distinct_files() {
    let a = scope_id(Some("agent A"));
    assert_ne!(name(&a, &[1, 2]), name(&a, &[1, 3]));
    assert_ne!(name(&a, &[1, 2]), name(&scope_id(Some("agent B")), &[1, 2]));
}
