// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use std::path::PathBuf;

/// `bytes` in a scratch file, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str, bytes: &[u8]) -> Self {
        let path = std::env::temp_dir().join(format!("atlas-shard-{tag}-{}", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// THE UB CASE. The aligned window is rounded up past end-of-file, so its last
/// fragment is never written; only the bytes delivered may be seen.
#[test]
fn a_read_at_the_end_of_the_file_is_exactly_the_tensor() {
    let data: Vec<u8> = (0..251u8).cycle().take(5000).collect();
    let s = Scratch::new("tail", &data);
    for direct in [false, true] {
        let file = ShardFile::open(&s.0, direct).unwrap();
        assert_eq!(file.len(), 5000);
        assert_eq!(file.read(4900, 100).unwrap().as_ref(), &data[4900..]);
        assert_eq!(file.read(100, 512).unwrap().as_ref(), &data[100..612]);
        assert!(file.read(5000, 0).unwrap().as_ref().is_empty());
    }
}

/// A tensor the file cannot satisfy is an error, not whatever the allocator
/// handed back.
#[test]
fn a_read_past_the_end_is_refused() {
    let s = Scratch::new("past", &[7; 1024]);
    let file = ShardFile::open(&s.0, false).unwrap();
    let err = file.read(512, 4096).err().unwrap().to_string();
    assert!(err.contains("short read"), "{err}");
}

#[test]
fn a_missing_shard_is_named() {
    let err = ShardFile::open(Path::new("/nowhere/model-1.safetensors"), true);
    let err = format!("{:#}", err.err().unwrap());
    assert!(err.contains("/nowhere/model-1.safetensors"), "{err}");
}

#[test]
fn a_header_reads_from_the_start() {
    let s = Scratch::new("header", b"abcdefgh");
    let (mut reader, len) = open_header(&s.0).unwrap();
    let mut all = Vec::new();
    reader.read_to_end(&mut all).unwrap();
    assert_eq!((all.as_slice(), len), (&b"abcdefgh"[..], 8));
}
