// SPDX-License-Identifier: AGPL-3.0-only

//! Kernel registry and typed `KernelLaunch` dispatcher for [`super::intel_backend::IntelGpuBackend`].

use std::ffi::c_void;

use anyhow::{Result, bail};

use crate::gpu::KernelHandle;

pub(crate) mod ffi;
pub(crate) mod ffi_w3;
mod registry;
mod vision;
mod wave2;
mod wave3;

pub(crate) use ffi::atlas_intel_gemm_bf16_n;
pub(crate) use registry::{KernelId, resolve_kernel, trap_name};

#[inline]
pub(crate) unsafe fn p_u64(params: &[*mut c_void], i: usize) -> u64 {
    unsafe { *(params[i] as *const u64) }
}
#[inline]
pub(crate) unsafe fn p_u32(params: &[*mut c_void], i: usize) -> u32 {
    unsafe { *(params[i] as *const u32) }
}
#[inline]
pub(crate) unsafe fn p_i32(params: &[*mut c_void], i: usize) -> i32 {
    unsafe { *(params[i] as *const i32) }
}
#[inline]
pub(crate) unsafe fn p_f32(params: &[*mut c_void], i: usize) -> f32 {
    unsafe { *(params[i] as *const f32) }
}

pub(crate) fn dispatch_launch(
    ctx: *mut c_void,
    kernel: KernelHandle,
    grid: [u32; 3],
    params: &[*mut c_void],
) -> Result<()> {
    let pm = prof_mode();
    if pm == 0 {
        return dispatch_launch_inner(ctx, kernel, grid, params);
    }
    let Some(id) = KernelId::from_handle(kernel) else {
        return dispatch_launch_inner(ctx, kernel, grid, params);
    };
    if pm == 1 {
        unsafe {
            crate::intel_backend::atlas_intel_sync(ctx);
        }
    }
    let t0 = std::time::Instant::now();
    dispatch_launch_inner(ctx, kernel, grid, params)?;
    if pm == 1 {
        unsafe {
            crate::intel_backend::atlas_intel_sync(ctx);
        }
    }
    prof_record(id, t0.elapsed().as_nanos() as u64);
    Ok(())
}

fn dispatch_launch_inner(
    ctx: *mut c_void,
    kernel: KernelHandle,
    grid: [u32; 3],
    params: &[*mut c_void],
) -> Result<()> {
    let Some(id) = KernelId::from_handle(kernel) else {
        bail!(
            "IntelGpuBackend::launch: unknown kernel handle {}",
            kernel.0
        );
    };
    if id == KernelId::UnimplementedTrap {
        bail!(
            "IntelGpuBackend::launch: invoked trapped unimplemented kernel {}",
            trap_name(kernel)
        );
    }
    static TRACE_SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let trace_sync =
        *TRACE_SYNC.get_or_init(|| std::env::var("ATLAS_INTEL_TRACE_SYNC").as_deref() == Ok("1"));
    if trace_sync {
        let p = |i: usize| {
            if params.len() > i && !params[i].is_null() {
                unsafe { *(params[i] as *const u64) }
            } else {
                0
            }
        };
        eprintln!(
            "[INTEL_LAUNCH] {id:?} grid={grid:?} n={} p=[0x{:x}, 0x{:x}, 0x{:x}, 0x{:x}]",
            params.len(),
            p(0),
            p(1),
            p(2),
            p(3)
        );
    }
    if let Some(rc) = unsafe { wave2::dispatch_wave2(ctx, id, grid, params) } {
        if rc != 0 {
            bail!("IntelGpuBackend::launch({id:?}) failed with code {rc}");
        }
        if trace_sync {
            let s_rc = unsafe { crate::intel_backend::atlas_intel_sync(ctx) };
            if s_rc != 0 {
                bail!("IntelGpuBackend::sync({id:?}) failed {s_rc}");
            }
        }
        return Ok(());
    }
    if let Some(rc) = unsafe { wave3::dispatch_wave3(ctx, id, grid, params) } {
        if rc != 0 {
            bail!("IntelGpuBackend::launch({id:?}) failed with code {rc}");
        }
        if trace_sync {
            let s_rc = unsafe { crate::intel_backend::atlas_intel_sync(ctx) };
            if s_rc != 0 {
                bail!("IntelGpuBackend::sync({id:?}) failed {s_rc}");
            }
        }
        return Ok(());
    }
    if let Some(rc) = unsafe { vision::dispatch(ctx, id, params) } {
        if rc != 0 {
            bail!("IntelGpuBackend::launch({id:?}) failed with code {rc}");
        }
        return Ok(());
    }
    let rc = unsafe {
        match id {
            KernelId::RmsNorm => ffi::atlas_intel_rms_norm_bf16(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                grid[0].max(1),
                p_u32(params, 3),
                p_f32(params, 4),
            ),
            KernelId::W4a16Gemv => ffi::atlas_intel_w4a16_gemv(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
                p_f32(params, 3),
            ),
            KernelId::DenseGemmBf16 => ffi::atlas_intel_gemm_bf16(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u32(params, 3).into(),
                p_u32(params, 4).into(),
                p_u32(params, 5).into(),
            ),
            KernelId::PleGate => ffi::atlas_intel_ple_gate(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u64(params, 5),
                p_u64(params, 6),
                p_u64(params, 7),
                grid[0],
                p_u32(params, 8),
                p_u32(params, 9),
                p_f32(params, 10),
            ),
            KernelId::PleConv => ffi::atlas_intel_ple_conv(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
                p_u32(params, 8),
            ),
            KernelId::PleAddHighway => ffi::atlas_intel_ple_add_highway(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u32(params, 2),
            ),
            KernelId::QsaBlockPool => ffi::atlas_intel_qsa_block_pool(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u32(params, 3),
                grid[0],
                p_u32(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
                p_f32(params, 7),
                p_f32(params, 8),
            ),
            KernelId::QsaQprep => ffi::atlas_intel_qsa_qprep(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                grid[0],
                p_u32(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
                p_f32(params, 6),
                p_f32(params, 7),
            ),
            KernelId::QsaScore => ffi::atlas_intel_qsa_score(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                grid[0],
                p_u32(params, 3),
                p_u32(params, 4),
            ),
            KernelId::HcExpand => ffi::atlas_intel_hc_expand(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                grid[0],
                p_u32(params, 2),
                p_u32(params, 3),
            ),
            KernelId::HcPre => ffi::atlas_intel_hc_collapse(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u64(params, 5),
                p_u64(params, 6),
                grid[0],
                p_u32(params, 7),
                p_u32(params, 8),
                p_u32(params, 9),
                p_f32(params, 10),
            ),
            KernelId::HcHead => ffi::atlas_intel_hc_collapse(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                0,
                p_u64(params, 4),
                0,
                grid[0],
                p_u32(params, 5),
                p_u32(params, 6),
                p_u32(params, 7),
                p_f32(params, 8),
            ),
            KernelId::HcPost => ffi::atlas_intel_hc_post(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                grid[0],
                p_u32(params, 4),
                p_u32(params, 5),
            ),
            KernelId::HcPreStage => ffi::atlas_intel_hc_pre_stage(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                grid[0],
                p_u32(params, 3),
                p_u32(params, 4),
                p_f32(params, 5),
                0,
            ),
            KernelId::HcPreStageBf16 => ffi::atlas_intel_hc_pre_stage(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                grid[0],
                p_u32(params, 3),
                p_u32(params, 4),
                p_f32(params, 5),
                1,
            ),
            KernelId::HcPreDown => ffi::atlas_intel_hc_pre_down(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u32(params, 3),
                p_u32(params, 4),
                p_u32(params, 5),
                p_u32(params, 6),
            ),
            KernelId::HcPreFinish => ffi::atlas_intel_hc_pre_finish(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                p_u64(params, 5),
                grid[0],
                p_u32(params, 6),
                p_u32(params, 7),
                p_u32(params, 8),
            ),
            KernelId::HcSiluScale => ffi::atlas_intel_hc_silu_scale(
                ctx,
                p_u64(params, 0),
                p_u32(params, 1),
                p_f32(params, 2),
            ),
            KernelId::HcPreMix => ffi::atlas_intel_hc_pre_mix(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u64(params, 2),
                p_u64(params, 3),
                p_u64(params, 4),
                grid[0],
                p_u32(params, 5),
                p_u32(params, 6),
                p_f32(params, 7),
            ),
            KernelId::HcTransposeBf16 => ffi::atlas_intel_hc_transpose_bf16(
                ctx,
                p_u64(params, 0),
                p_u64(params, 1),
                p_u32(params, 2),
                p_u32(params, 3),
            ),
            _ => unreachable!("handled by wave2 or wave3"),
        }
    };
    if rc != 0 {
        bail!("IntelGpuBackend::launch({id:?}) failed with code {rc}");
    }
    if trace_sync {
        let s_rc = unsafe { crate::intel_backend::atlas_intel_sync(ctx) };
        if s_rc != 0 {
            bail!("IntelGpuBackend::sync({id:?}) failed {s_rc}");
        }
    }
    Ok(())
}

struct ProfState {
    mode: u8, // 0=off, 1=sync_gpu, 2=async_submit
    calls: u64,
    by_id: std::collections::BTreeMap<u64, (u64, u64)>, // id -> (count, total_ns)
}
static PROF: std::sync::OnceLock<std::sync::Mutex<ProfState>> = std::sync::OnceLock::new();
fn prof_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if std::env::var("ATLAS_INTEL_PROFILE").as_deref() == Ok("1") {
            1
        } else if std::env::var("ATLAS_INTEL_PROFILE_ASYNC").as_deref() == Ok("1") {
            2
        } else {
            0
        }
    })
}
fn prof_record(id: KernelId, ns: u64) {
    let m = PROF.get_or_init(|| {
        std::sync::Mutex::new(ProfState {
            mode: prof_mode(),
            calls: 0,
            by_id: std::collections::BTreeMap::new(),
        })
    });
    let mut g = m.lock().unwrap();
    g.calls += 1;
    let e = g.by_id.entry(id as u64).or_insert((0, 0));
    e.0 += 1;
    e.1 += ns;
    if g.calls % 2000 == 0 {
        let mut rows: Vec<(u64, u64, u64)> =
            g.by_id.iter().map(|(&k, &(c, t))| (t, c, k)).collect();
        rows.sort_by(|a, b| b.0.cmp(&a.0));
        let tot: u64 = rows.iter().map(|r| r.0).sum();
        eprintln!(
            "[INTEL_PROF mode={} calls={} total={:.2}ms]",
            g.mode,
            g.calls,
            tot as f64 / 1e6
        );
        for (t, c, k) in rows.iter().take(18) {
            let kid = KernelId::from_handle(KernelHandle(*k));
            eprintln!(
                "  {:32?} calls={:5} total={:8.2}ms avg={:7.1}us ({:5.1}%)",
                kid,
                c,
                *t as f64 / 1e6,
                (*t as f64 / *c as f64) / 1e3,
                100.0 * (*t as f64) / (tot.max(1) as f64)
            );
        }
        g.by_id.clear();
    }
}

pub(crate) fn graph_begin_capture(ctx: *mut c_void) -> Result<()> {
    let rc = unsafe { ffi::atlas_intel_graph_begin_capture(ctx) };
    if rc != 0 {
        bail!("atlas_intel_graph_begin_capture failed: {rc}");
    }
    Ok(())
}

pub(crate) fn graph_end_capture(ctx: *mut c_void) -> Result<crate::gpu::GraphHandle> {
    let mut handle = 0u64;
    let rc = unsafe { ffi::atlas_intel_graph_end_capture(ctx, &mut handle) };
    if rc != 0 {
        bail!("atlas_intel_graph_end_capture failed: {rc}");
    }
    Ok(crate::gpu::GraphHandle(handle))
}

pub(crate) fn graph_abort_capture(ctx: *mut c_void) {
    unsafe { ffi::atlas_intel_graph_abort_capture(ctx) };
}

pub(crate) fn graph_launch(ctx: *mut c_void, graph: crate::gpu::GraphHandle) -> Result<()> {
    let rc = unsafe { ffi::atlas_intel_graph_launch(ctx, graph.0) };
    if rc != 0 {
        bail!("atlas_intel_graph_launch failed: {rc}");
    }
    Ok(())
}

pub(crate) fn graph_destroy(graph: crate::gpu::GraphHandle) -> Result<()> {
    unsafe { ffi::atlas_intel_graph_destroy(graph.0) };
    Ok(())
}
