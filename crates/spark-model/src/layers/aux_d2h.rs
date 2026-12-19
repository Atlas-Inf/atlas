// SPDX-License-Identifier: AGPL-3.0-only

//! Aux-snapshot readback through a reused page-locked stage
//! (`ATLAS_QWEN4EXP_AUX_PINNED=1`, default off).
//!
//! A prefix-cache checkpoint of a qwen4_exp prompt reads every QSA layer's
//! pooled indexer keys and the PLE conv carry back to the host -- 12 x ~1 MB
//! and ~0.4 MB at 16K. Into pageable memory those copies ran at 0.23-0.40 GB/s
//! on the pair (`cuMemcpyDtoHAsync`, 3.2-4.4 ms each; nsys `sqpf-p3s7-r0`,
//! two saves on the TTFT path: ~45 ms each), against ~0.03 ms for a 1 MB copy
//! into page-locked memory. Here the copy lands in one page-locked stage per
//! thread (grown, never shrunk) and is copied on into the caller's buffer.
//! Same bytes, same ordering (the copy is still enqueued on `stream` and
//! synchronised before the host reads it).

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use std::cell::Cell;

/// `ATLAS_QWEN4EXP_AUX_PINNED=1`.
pub fn requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("ATLAS_QWEN4EXP_AUX_PINNED").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

/// Copies below this stay pageable: the stage's extra host copy would cost
/// more than it saves.
const MIN_BYTES: usize = 64 << 10;
/// Cap the thread-local pinned stage at 8 MiB: large enough for peak DMA
/// throughput while avoiding multi-tens-of-ms `cuMemAllocHost` churn on
/// 30-130 MiB Marconi aux blobs.
const MAX_STAGE: usize = 8 << 20;

thread_local! {
    /// `(ptr, bytes)` of this thread's page-locked stage.
    static STAGE: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
}

/// `src` -> `dst`, ordered after the work already on `stream`, as
/// `GpuBackend::copy_d2h_on_stream` (which it is when the switch is off).
pub fn copy(gpu: &dyn GpuBackend, src: DevicePtr, dst: &mut [u8], stream: u64) -> Result<()> {
    copy_via(gpu, src, dst, stream, requested())
}

/// Unconditionally stage `>= MIN_BYTES` D2H readbacks through the thread-local
/// page-locked buffer (used by `deepseek_v41` Marconi snapshots, where 105 MB
/// of compressed/window aux state drops from ~211 ms pageable to ~20 ms pinned).
pub fn copy_pinned(
    gpu: &dyn GpuBackend,
    src: DevicePtr,
    dst: &mut [u8],
    stream: u64,
) -> Result<()> {
    copy_via(gpu, src, dst, stream, true)
}

/// Append `bytes` from device `src` onto `dst` via the capped pinned stage,
/// avoiding the redundant zero-fill of `Vec::resize(len + bytes, 0)`.
pub fn copy_pinned_append(
    gpu: &dyn GpuBackend,
    src: DevicePtr,
    bytes: usize,
    dst: &mut Vec<u8>,
    stream: u64,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    if bytes < MIN_BYTES {
        let off = dst.len();
        dst.resize(off + bytes, 0);
        return gpu.copy_d2h_on_stream(src, &mut dst[off..], stream);
    }
    let chunk_cap = bytes.min(MAX_STAGE);
    let ptr = stage(gpu, chunk_cap)?;
    dst.reserve(bytes);
    let mut off = 0usize;
    while off < bytes {
        let n = (bytes - off).min(chunk_cap);
        let staged = unsafe { std::slice::from_raw_parts_mut(ptr, n) };
        gpu.copy_d2h_on_stream(src.offset(off), staged, stream)?;
        dst.extend_from_slice(staged);
        off += n;
    }
    Ok(())
}

/// Unconditionally stage `>= MIN_BYTES` H2D restores through the thread-local
/// page-locked buffer for fast Marconi aux restore.
pub fn copy_h2d_pinned(
    gpu: &dyn GpuBackend,
    src: &[u8],
    dst: DevicePtr,
    stream: u64,
) -> Result<()> {
    if src.len() < MIN_BYTES {
        return gpu.copy_h2d_async(src, dst, stream);
    }
    let chunk_cap = src.len().min(MAX_STAGE);
    let ptr = stage(gpu, chunk_cap)?;
    let mut off = 0usize;
    while off < src.len() {
        let n = (src.len() - off).min(chunk_cap);
        let staged = unsafe { std::slice::from_raw_parts_mut(ptr, n) };
        staged.copy_from_slice(&src[off..off + n]);
        gpu.copy_h2d_async_retained(staged, dst.offset(off), stream)?;
        gpu.synchronize(stream)?;
        off += n;
    }
    Ok(())
}

fn copy_via(
    gpu: &dyn GpuBackend,
    src: DevicePtr,
    dst: &mut [u8],
    stream: u64,
    pinned: bool,
) -> Result<()> {
    if !pinned || dst.len() < MIN_BYTES {
        return gpu.copy_d2h_on_stream(src, dst, stream);
    }
    let chunk_cap = dst.len().min(MAX_STAGE);
    let ptr = stage(gpu, chunk_cap)?;
    let mut off = 0usize;
    while off < dst.len() {
        let n = (dst.len() - off).min(chunk_cap);
        // SAFETY: `stage` returned a live page-locked allocation of at least
        // `chunk_cap >= n` bytes, owned by this thread and idle across calls.
        let staged = unsafe { std::slice::from_raw_parts_mut(ptr, n) };
        gpu.copy_d2h_on_stream(src.offset(off), staged, stream)?;
        dst[off..off + n].copy_from_slice(staged);
        off += n;
    }
    Ok(())
}

/// This thread's stage, at least `bytes` (capped by `MAX_STAGE`). Every copy
/// through it is synchronous, so the old stage is idle when it is replaced.
fn stage(gpu: &dyn GpuBackend, bytes: usize) -> Result<*mut u8> {
    let want_min = bytes.min(MAX_STAGE);
    let (ptr, size) = STAGE.with(Cell::get);
    if size >= want_min {
        return Ok(ptr as *mut u8);
    }
    if ptr != 0 {
        gpu.free_host_pinned(ptr as *mut u8, size)?;
        STAGE.with(|s| s.set((0, 0)));
    }
    let want = want_min.next_power_of_two().min(MAX_STAGE);
    let p = gpu.alloc_host_pinned(want)?;
    STAGE.with(|s| s.set((p as usize, want)));
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spark_runtime::gpu::mock::MockGpuBackend;

    /// The staged copy returns the device bytes, below and above the
    /// threshold, and reuses the stage once it is big enough.
    #[test]
    fn staged_copy_returns_the_device_bytes() {
        let gpu = MockGpuBackend::new();
        for n in [100usize, MIN_BYTES, 3 * MIN_BYTES + 7, 2 * MIN_BYTES] {
            let want: Vec<u8> = (0..n).map(|i| (i * 31 % 251) as u8).collect();
            let src = gpu.alloc(n).unwrap();
            gpu.copy_h2d(&want, src).unwrap();
            let mut got = vec![0u8; n];
            copy_via(&gpu, src, &mut got, 0, true).unwrap();
            assert_eq!(got, want, "{n} bytes");
        }
        assert_eq!(
            STAGE.with(Cell::get).1,
            (3 * MIN_BYTES + 7).next_power_of_two()
        );
    }

    /// On CUDA: the staged copy returns the same bytes as the pageable one,
    /// and the time of each for a checkpoint's worth of QSA blobs (12 x
    /// 1.025 MB) -- `--ignored --nocapture` on a GB10.
    #[test]
    #[ignore]
    fn staged_copy_matches_pageable_on_cuda() {
        let set = atlas_kernels::ptx_for_exact_target("qwen3.8-flash-next", "nvfp4")
            .expect("build with ATLAS_TARGET_MODEL='*'");
        let gpu = spark_runtime::cuda_backend::AtlasCudaBackend::new(0, &set.modules)
            .expect("CUDA backend");
        let g: &dyn GpuBackend = &gpu;
        let stream = g.default_stream();
        let n = 1_025 * 1024;
        let want: Vec<u8> = (0..n).map(|i| (i * 7 % 253) as u8).collect();
        let src = g.alloc(n).unwrap();
        g.copy_h2d(&want, src).unwrap();
        for pinned in [false, true, false, true] {
            let t = std::time::Instant::now();
            for _ in 0..12 {
                let mut got = vec![0u8; n];
                copy_via(g, src, &mut got, stream, pinned).unwrap();
                assert!(got == want, "pinned={pinned}: bytes differ");
            }
            println!(
                "12 x {n} B aux readback, pinned={pinned}: {:.3} ms",
                t.elapsed().as_secs_f64() * 1e3
            );
        }
    }
}
