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
use std::cell::{Cell, RefCell};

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

/// Copies below this stay pageable for single-shot non-batched helpers.
const MIN_BYTES: usize = 64 << 10;
/// Cap the thread-local pinned stage at 16 MiB: large enough to batch ~40
/// layers of 128 KB window D2H/H2D transfers into 1-2 stream syncs instead of 52.
const MAX_STAGE: usize = 16 << 20;

struct PendingD2h {
    dst: *mut u8,
    stage_off: usize,
    len: usize,
}

thread_local! {
    /// `(ptr, bytes)` of this thread's page-locked stage.
    static STAGE: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    /// Write cursor inside `STAGE` for batched async H2D uploads (reset on sync).
    static H2D_CURSOR: Cell<usize> = const { Cell::new(0) };
    /// Write cursor inside `STAGE` for batched async D2H readbacks (reset on sync).
    static D2H_CURSOR: Cell<usize> = const { Cell::new(0) };
    /// Whether callers have entered an explicit batched D2H scope (`collect_aux_states_into`).
    static D2H_BATCHING: Cell<bool> = const { Cell::new(false) };
    /// Queued pinned-stage -> destination host copies drained on stream sync.
    static D2H_PENDING: RefCell<Vec<PendingD2h>> = const { RefCell::new(Vec::new()) };
}

fn flush_h2d_stage(gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
    if H2D_CURSOR.with(Cell::get) > 0 {
        gpu.synchronize(stream)?;
        H2D_CURSOR.with(|c| c.set(0));
    }
    Ok(())
}

fn flush_d2h_stage(gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
    let cursor = D2H_CURSOR.with(Cell::get);
    if cursor == 0 {
        return Ok(());
    }
    let sync_res = gpu.synchronize(stream);
    let stage_ptr = STAGE.with(Cell::get).0 as *const u8;
    D2H_CURSOR.with(|c| c.set(0));
    D2H_PENDING.with(|q| {
        let mut q = q.borrow_mut();
        if sync_res.is_ok() {
            for item in q.drain(..) {
                // SAFETY: `sync_res.is_ok()` guarantees every `copy_d2h_async` into
                // `STAGE[stage_off..stage_off+len)` completed on `stream`, and callers
                // keep `dst` allocated until `finish_d2h_batch` returns.
                unsafe {
                    std::ptr::copy_nonoverlapping(stage_ptr.add(item.stage_off), item.dst, item.len);
                }
            }
        } else {
            q.clear();
        }
    });
    sync_res
}

/// Enter a batched pinned D2H scope (must be paired with [`finish_d2h_batch`]).
pub fn begin_d2h_batch(gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
    flush_h2d_stage(gpu, stream)?;
    flush_d2h_stage(gpu, stream)?;
    D2H_BATCHING.with(|b| b.set(true));
    Ok(())
}

/// Synchronize and drain all queued batched pinned D2H copies.
pub fn finish_d2h_batch(gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
    D2H_BATCHING.with(|b| b.set(false));
    flush_d2h_stage(gpu, stream)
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
/// Inside a [`begin_d2h_batch`]..[`finish_d2h_batch`] scope, queues async D2H
/// copies into the 16 MiB ring and syncs only on wrap/finish (~52 syncs -> ~2).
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
    flush_h2d_stage(gpu, stream)?;
    if D2H_BATCHING.with(Cell::get) {
        if dst.capacity() < dst.len() + bytes {
            // Reallocation would invalidate any pending raw pointer into `dst`.
            flush_d2h_stage(gpu, stream)?;
            dst.reserve(bytes);
        }
        let dst_start = dst.len();
        // SAFETY: `dst.capacity() >= dst_start + bytes`; every byte in
        // `[dst_start..dst_start + bytes)` is written by `flush_d2h_stage`
        // before `finish_d2h_batch` returns to the caller.
        unsafe {
            dst.set_len(dst_start + bytes);
        }
        let dst_base = unsafe { dst.as_mut_ptr().add(dst_start) };
        let ptr = stage(gpu, MAX_STAGE)?;
        let cap = STAGE.with(Cell::get).1;
        let mut off = 0usize;
        while off < bytes {
            let mut cursor = D2H_CURSOR.with(Cell::get);
            let mut avail = cap.saturating_sub(cursor);
            let rem = bytes - off;
            if avail < rem.min(cap) && cursor > 0 {
                flush_d2h_stage(gpu, stream)?;
                cursor = 0;
                avail = cap;
            }
            let n = rem.min(avail);
            let staged = unsafe { std::slice::from_raw_parts_mut(ptr.add(cursor), n) };
            gpu.copy_d2h_async(src.offset(off), staged, stream)?;
            D2H_CURSOR.with(|c| c.set(cursor + n));
            D2H_PENDING.with(|q| {
                q.borrow_mut().push(PendingD2h {
                    dst: unsafe { dst_base.add(off) },
                    stage_off: cursor,
                    len: n,
                });
            });
            off += n;
        }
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
/// page-locked ring buffer, syncing only when the 16 MiB stage wraps instead of
/// once per layer (~52 syncs -> ~2 syncs on DeepSeek-V4.1 32K warm replay).
pub fn copy_h2d_pinned(
    gpu: &dyn GpuBackend,
    src: &[u8],
    dst: DevicePtr,
    stream: u64,
) -> Result<()> {
    flush_d2h_stage(gpu, stream)?;
    if src.len() < MIN_BYTES {
        return gpu.copy_h2d_async(src, dst, stream);
    }
    let ptr = stage(gpu, MAX_STAGE)?;
    let cap = STAGE.with(Cell::get).1;
    let mut off = 0usize;
    while off < src.len() {
        let mut cursor = H2D_CURSOR.with(Cell::get);
        let mut avail = cap.saturating_sub(cursor);
        let rem = src.len() - off;
        if avail < rem.min(cap) && cursor > 0 {
            gpu.synchronize(stream)?;
            cursor = 0;
            H2D_CURSOR.with(|c| c.set(0));
            avail = cap;
        }
        let n = rem.min(avail);
        // SAFETY: `[cursor .. cursor + n)` is unused in the current ring epoch
        // and remains untouched until `flush_h2d_stage` or wrap syncs `stream`.
        let staged = unsafe { std::slice::from_raw_parts_mut(ptr.add(cursor), n) };
        staged.copy_from_slice(&src[off..off + n]);
        gpu.copy_h2d_async_retained(staged, dst.offset(off), stream)?;
        H2D_CURSOR.with(|c| c.set(cursor + n));
        off += n;
    }
    Ok(())
}

/// Synchronize any pending batched H2D aux copies before reusing `STAGE` or
/// returning from an aux restore batch.
pub fn finish_h2d_batch(gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
    flush_h2d_stage(gpu, stream)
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
    flush_h2d_stage(gpu, stream)?;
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
