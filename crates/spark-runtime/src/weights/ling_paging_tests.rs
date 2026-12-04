// SPDX-License-Identifier: AGPL-3.0-only

use super::{LingPageKind, LingPagingReader, contpte_reserve_plan, contpte_shifted_target};
use crate::weights::{DeferredTensor, WeightDtype};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Small dependency-free temporary directory used by the synthetic shard
/// tests. The production crate intentionally has no `tempfile` dependency.
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let serial = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("atlas-ling-paging-{}-{serial}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn shard(path: &std::path::Path, bytes: &[u8]) {
    let mut file = File::create(path).unwrap();
    // Synthetic safetensors-like prefix: an 8-byte header length followed
    // by a small header payload. DeferredTensor.offset is absolute, just as
    // the production loader records it.
    file.write_all(&8u64.to_le_bytes()).unwrap();
    file.write_all(b"{}      ").unwrap();
    file.write_all(bytes).unwrap();
}

fn tensor(path: &Path, offset: u64, shape: Vec<usize>, dtype: WeightDtype) -> DeferredTensor {
    DeferredTensor {
        path: path.to_path_buf(),
        offset,
        shape,
        dtype,
    }
}

#[test]
fn maps_a_shard_once_and_returns_the_exact_immutable_range() {
    let dir = TempDir::new();
    let path = dir.path().join("model-00001.safetensors");
    shard(&path, &[0x11, 0x22, 0x33, 0x44]);
    let t = tensor(&path, 16, vec![4], WeightDtype::FP8E4M3);
    let mut reader = LingPagingReader::new(1).unwrap();

    let first = reader.page(&t).unwrap();
    assert_eq!(first.kind(), LingPageKind::E4M3Weight);
    assert_eq!(first.bytes(), &[0x11, 0x22, 0x33, 0x44]);
    assert_eq!(reader.mapped_shards(), 1);

    let second = reader.e4m3_weight(&t).unwrap();
    assert_eq!(second.bytes(), first.bytes());
    assert_eq!(reader.mapped_shards(), 1);
}

#[test]
fn validates_bf16_and_f32_scale_ranges_without_conversion() {
    let dir = TempDir::new();
    let path = dir.path().join("model-00001.safetensors");
    let raw = [0x80, 0x3f, 0x00, 0x00, 0x80, 0x3f];
    shard(&path, &raw);
    let mut reader = LingPagingReader::new(1).unwrap();

    let bf16 = reader
        .bf16_scale(&tensor(&path, 16, vec![1], WeightDtype::BF16))
        .unwrap();
    assert_eq!(bf16.kind(), LingPageKind::Bf16Scale);
    assert_eq!(bf16.bytes(), &raw[..2]);
    let f32 = reader
        .f32_scale(&tensor(&path, 18, vec![1], WeightDtype::FP32))
        .unwrap();
    assert_eq!(f32.kind(), LingPageKind::F32Scale);
    assert_eq!(f32.bytes(), &raw[2..6]);
}

#[test]
fn rejects_unsupported_dtype_and_out_of_bounds_ranges() {
    let dir = TempDir::new();
    let path = dir.path().join("model-00001.safetensors");
    shard(&path, &[0; 4]);
    let mut reader = LingPagingReader::new(1).unwrap();

    assert!(
        reader
            .page(&tensor(&path, 16, vec![4], WeightDtype::Int32))
            .is_err()
    );
    assert!(
        reader
            .page(&tensor(&path, 16, vec![5], WeightDtype::FP8E4M3))
            .is_err()
    );
    assert_eq!(reader.mapped_shards(), 0);
}

#[test]
fn enforces_the_shard_mapping_bound() {
    let dir = TempDir::new();
    let first = dir.path().join("model-00001.safetensors");
    let second = dir.path().join("model-00002.safetensors");
    shard(&first, &[1]);
    shard(&second, &[2]);
    let mut reader = LingPagingReader::new(1).unwrap();
    reader
        .page(&tensor(&first, 16, vec![1], WeightDtype::FP8E4M3))
        .unwrap();
    assert!(
        reader
            .page(&tensor(&second, 16, vec![1], WeightDtype::FP8E4M3))
            .is_err()
    );
    assert_eq!(reader.mapped_shards(), 1);
}

#[test]
fn rejects_a_zero_mapping_bound() {
    assert!(LingPagingReader::new(0).is_err());
}

#[test]
fn contpte_shifted_span_fits_inside_guard_for_all_page_alignments() {
    for page_size in [4096usize, 16384, 65536] {
        let plan = contpte_reserve_plan(10_000_123, page_size).unwrap();
        assert_eq!(plan.align, 2 * 1024 * 1024);
        assert_eq!(plan.mapped_len % page_size, 0);
        assert!(plan.mapped_len >= 10_000_123);

        let base = 0x1000_0000_0000usize;
        for step in [0usize, 1, 15, 16, 17, plan.align / page_size - 1] {
            let guard_addr = base + step * page_size;
            let target = contpte_shifted_target(guard_addr, plan.align, page_size);
            assert!(target >= guard_addr);
            assert!(target + plan.mapped_len <= guard_addr + plan.reserve_len);
            assert_eq!(target % plan.align, page_size);
            assert_eq!(target % (16 * page_size), page_size);
        }
    }
    assert!(contpte_reserve_plan(4096, 0).is_err());
    assert!(contpte_reserve_plan(4096, 3000).is_err());
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[test]
fn shifts_mapping_base_off_arm64_contpte_boundary() {
    let dir = TempDir::new();
    let path = dir.path().join("model-00001.safetensors");
    shard(&path, &[0x11, 0x22, 0x33, 0x44]);
    let mut reader = LingPagingReader::new(1).unwrap();
    let page = reader
        .e4m3_weight(&tensor(&path, 16, vec![4], WeightDtype::FP8E4M3))
        .unwrap();
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let align = (2 * 1024 * 1024).max(page_size * 32);
    let base_addr = (page.host_ptr() as usize) - 16;
    assert_eq!(base_addr % (16 * page_size), page_size);
    assert_eq!(base_addr % align, page_size);
    assert_eq!(page.bytes(), &[0x11, 0x22, 0x33, 0x44]);
}
