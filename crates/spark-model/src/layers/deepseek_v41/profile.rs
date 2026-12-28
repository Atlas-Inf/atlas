// SPDX-License-Identifier: AGPL-3.0-only

//! Where a token's time goes, stage by stage (`ATLAS_DSV41_PROFILE=1`, debug
//! only). Each stage is bracketed by a stream synchronize, so the figures
//! are GPU time plus the host's, and the run is slower for it.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::Result;
use spark_runtime::gpu::GpuBackend;

struct Totals {
    stages: BTreeMap<&'static str, (Duration, u64)>,
    tokens: u64,
    /// When the last layer last finished a pass.
    left: Option<Instant>,
    /// Start of the current pass (to detect & dump long prefill passes immediately).
    pass_start: Option<Instant>,
}

static LIVE_ON: AtomicBool = AtomicBool::new(false);

fn env_enabled() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    *ENV.get_or_init(|| std::env::var("ATLAS_DSV41_PROFILE").is_ok_and(|v| v == "1"))
}

fn totals_lock() -> &'static Mutex<Totals> {
    static STATE: OnceLock<Mutex<Totals>> = OnceLock::new();
    STATE.get_or_init(|| {
        Mutex::new(Totals {
            stages: BTreeMap::new(),
            tokens: 0,
            left: None,
            pass_start: None,
        })
    })
}

fn totals() -> Option<&'static Mutex<Totals>> {
    if env_enabled() || LIVE_ON.load(Ordering::Relaxed) {
        Some(totals_lock())
    } else {
        None
    }
}

/// Whether `ATLAS_DSV41_PROFILE=1` or live `/run/atlas-carveout/profile` stage profiling is active.
pub(crate) fn active() -> bool {
    totals().is_some()
}

/// Run `body` as stage `name`.
pub(super) fn stage<T>(
    gpu: &dyn GpuBackend,
    stream: u64,
    name: &'static str,
    body: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let Some(totals) = totals() else {
        return body();
    };
    gpu.synchronize(stream)?;
    let began = Instant::now();
    let out = body()?;
    gpu.synchronize(stream)?;
    let mut totals = totals.lock().expect("profile");
    let entry = totals.stages.entry(name).or_default();
    entry.0 += began.elapsed();
    entry.1 += 1;
    Ok(out)
}

/// The start of a stage that ends at [`end`].
pub(super) fn begin(gpu: &dyn GpuBackend, stream: u64) -> Result<Option<Instant>> {
    if totals().is_none() {
        return Ok(None);
    }
    gpu.synchronize(stream)?;
    Ok(Some(Instant::now()))
}

/// The end of stage `name`, begun at `began`.
pub(super) fn end(
    gpu: &dyn GpuBackend,
    stream: u64,
    name: &'static str,
    began: Option<Instant>,
) -> Result<()> {
    let (Some(totals), Some(began)) = (totals(), began) else {
        return Ok(());
    };
    gpu.synchronize(stream)?;
    let mut totals = totals.lock().expect("profile");
    let entry = totals.stages.entry(name).or_default();
    entry.0 += began.elapsed();
    entry.1 += 1;
    Ok(())
}

/// A pass is entering the first layer: what has passed since the last one
/// left the last layer is the engine's own time around the layers (the
/// head, the sampling, the scheduler, the ranks' commands), stage "between
/// passes". A gap of seconds is the wait for a request, and is not counted.
pub(super) fn pass_begins() {
    if !env_enabled() {
        let want = Path::new("/run/atlas-carveout/profile").exists();
        let prev = LIVE_ON.swap(want, Ordering::Relaxed);
        if want != prev && let Ok(mut t) = totals_lock().lock() {
            t.stages.clear();
            t.tokens = 0;
            t.left = None;
            t.pass_start = None;
        }
    }
    let Some(totals) = totals() else {
        return;
    };
    let mut totals = totals.lock().expect("profile");
    totals.pass_start = Some(Instant::now());
    if let Some(gap) = totals.left.take().map(|left| left.elapsed())
        && gap < Duration::from_secs(1)
    {
        let entry = totals.stages.entry("between passes").or_default();
        entry.0 += gap;
        entry.1 += 1;
    }
}

/// A pass has left the last layer.
pub(super) fn pass_ends(gpu: &dyn GpuBackend, stream: u64) -> Result<()> {
    let Some(totals) = totals() else {
        return Ok(());
    };
    gpu.synchronize(stream)?;
    let mut totals = totals.lock().expect("profile");
    let now = Instant::now();
    if let Some(start) = totals.pass_start.take()
        && now.duration_since(start) >= Duration::from_millis(120)
        && !totals.stages.is_empty()
    {
        let all: Duration = totals.stages.values().map(|(t, _)| *t).sum();
        let mut lines: Vec<String> = totals
            .stages
            .iter()
            .map(|(name, (time, calls))| {
                format!(
                    "{name} {:.1} ms ({:.1}%, {calls} calls)",
                    time.as_secs_f64() * 1e3,
                    100.0 * time.as_secs_f64() / all.as_secs_f64().max(1e-9)
                )
            })
            .collect();
        lines.sort_by(|a, b| {
            let share = |s: &String| -> f64 {
                s.split('(')
                    .nth(1)
                    .and_then(|r| r.split('%').next())
                    .and_then(|p| p.parse().ok())
                    .unwrap_or(0.0)
            };
            share(b).total_cmp(&share(a))
        });
        tracing::info!(
            "deepseek_v41 prefill-pass profile, {:.1} ms total ({:.1} ms wall): {}",
            all.as_secs_f64() * 1e3,
            now.duration_since(start).as_secs_f64() * 1e3,
            lines.join("; ")
        );
        totals.stages.clear();
        totals.tokens = 0;
    }
    totals.left = Some(now);
    Ok(())
}

/// A token has left the last layer: every `EVERY` of them, log the stages.
pub(super) fn token_done() {
    const EVERY: u64 = 256;
    let Some(totals) = totals() else {
        return;
    };
    let mut totals = totals.lock().expect("profile");
    totals.tokens += 1;
    if totals.tokens % EVERY != 0 {
        return;
    }
    let all: Duration = totals.stages.values().map(|(t, _)| *t).sum();
    let mut lines: Vec<String> = totals
        .stages
        .iter()
        .map(|(name, (time, calls))| {
            format!(
                "{name} {:.2} ms/token ({:.0}%, {calls} calls)",
                time.as_secs_f64() * 1e3 / EVERY as f64,
                100.0 * time.as_secs_f64() / all.as_secs_f64().max(1e-9)
            )
        })
        .collect();
    lines.sort_by(|a, b| {
        let share = |s: &String| -> f64 {
            s.split('(')
                .nth(1)
                .and_then(|r| r.split('%').next())
                .and_then(|p| p.parse().ok())
                .unwrap_or(0.0)
        };
        share(b).total_cmp(&share(a))
    });
    tracing::info!(
        "deepseek_v41 profile, {EVERY} tokens, {:.1} ms/token in stages: {}",
        all.as_secs_f64() * 1e3 / EVERY as f64,
        lines.join("; ")
    );
    totals.stages.clear();
}
