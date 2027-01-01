// SPDX-License-Identifier: AGPL-3.0-only

//! Kernel registry mapping Atlas `(module, func_name)` lookups onto Intel B70 `KernelId`.

use crate::gpu::KernelHandle;

use std::sync::{Mutex, OnceLock};

static TRAP_NAMES: OnceLock<Mutex<Vec<String>>> = OnceLock::new();

pub(crate) fn register_trap(module: &str, func_name: &str) -> KernelHandle {
    let mut vec = TRAP_NAMES
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .unwrap();
    let idx = vec.len() as u64;
    vec.push(format!("{module}::{func_name}"));
    KernelHandle(10_000 + idx)
}

pub(crate) fn trap_name(handle: KernelHandle) -> String {
    if handle.0 >= 10_000 {
        let idx = (handle.0 - 10_000) as usize;
        if let Some(m) = TRAP_NAMES.get() {
            if let Some(name) = m.lock().unwrap().get(idx) {
                return name.clone();
            }
        }
    }
    format!("handle({})", handle.0)
}

mod ids;
mod resolve;

pub(crate) use ids::KernelId;
pub(crate) use resolve::resolve_kernel;
