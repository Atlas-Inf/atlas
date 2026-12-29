// SPDX-License-Identifier: AGPL-3.0-only
//! Optional CUDA event breakdown. Only time eager prompt chunks, outside graph capture.
//! A stream interval includes stalls between submissions, not just device compute.
use super::*;
use std::{cell::RefCell, collections::BTreeMap};
unsafe extern "C" {
    fn cuEventCreate(event: *mut u64, flags: u32) -> i32;
    fn cuEventRecord(event: u64, stream: u64) -> i32;
    fn cuEventSynchronize(event: u64) -> i32;
    fn cuEventElapsedTime(ms: *mut f32, start: u64, end: u64) -> i32;
    fn cuEventDestroy_v2(event: u64) -> i32;
}
struct Event(u64);
impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: this is the only owner of the successfully created event.
        unsafe {
            cuEventDestroy_v2(self.0);
        }
    }
}
struct Trace {
    stream: u64,
    events: Vec<(&'static str, Event)>,
}
thread_local! {static TRACE:RefCell<Option<Trace>>=const{RefCell::new(None)};}
pub fn mark(label: &'static str) -> Result<()> {
    TRACE.with_borrow_mut(|cell| {
        if let Some(t) = cell {
            let mut e = 0;
            // SAFETY: the trace belongs to this thread's active Atlas stream.
            unsafe {
                ensure!(cuEventCreate(&mut e, 0) == 0, "event allocation failed");
                let event = Event(e);
                ensure!(cuEventRecord(event.0, t.stream) == 0, "event record failed");
                t.events.push((label, event));
            }
        }
        Ok(())
    })
}
pub fn run(rows: u32, stream: u64, execute: impl FnOnce() -> Result<()>) -> Result<()> {
    let mode = std::env::var("NANO_PROFILE").unwrap_or_default();
    if mode != "2" && (rows <= 8 || mode != "1") {
        return execute();
    }
    TRACE.set(Some(Trace {
        stream,
        events: Vec::new(),
    }));
    let result = mark("setup")
        .and_then(|_| execute())
        .and_then(|_| mark("end"));
    let trace = TRACE.take().context("missing trace")?;
    result?;
    let mut totals = BTreeMap::<&str, f64>::new();
    // SAFETY: events stay alive for the entire calculation and are recorded in stream order.
    unsafe {
        ensure!(
            cuEventSynchronize(trace.events.last().context("empty trace")?.1.0) == 0,
            "trace sync failed"
        );
        for p in trace.events.windows(2) {
            let mut ms = 0.;
            ensure!(
                cuEventElapsedTime(&mut ms, p[0].1.0, p[1].1.0) == 0,
                "invalid timing"
            );
            *totals.entry(p[0].0).or_default() += f64::from(ms);
        }
    }
    eprintln!("{}", json!({"rows":rows,"interval_ms":totals}));
    Ok(())
}
