// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use spark_runtime::gpu::GraphHandle;
use std::collections::HashMap;

pub(crate) struct DecodeGraphCache {
    enabled: bool,
    graphs: HashMap<(u32, bool), GraphHandle>,
}

fn graph_enabled(fast_nv4: bool, debug_sync: bool, env: Option<&str>) -> bool {
    fast_nv4 && !debug_sync && env != Some("0")
}

impl DecodeGraphCache {
    pub(crate) fn new(fast_nv4: bool, debug_sync: bool) -> Self {
        let env = std::env::var("NANO_CUDA_GRAPH").ok();
        Self {
            enabled: graph_enabled(fast_nv4, debug_sync, env.as_deref()),
            graphs: HashMap::new(),
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn destroy(&mut self, gpu: &dyn GpuBackend) {
        for (_, handle) in self.graphs.drain() {
            let _ = gpu.destroy_graph(handle);
        }
    }

    pub(crate) fn run_or_capture<F>(
        &mut self,
        gpu: &dyn GpuBackend,
        stream: u64,
        key: (u32, bool),
        mut record_body: F,
    ) -> Result<bool>
    where
        F: FnMut() -> Result<()>,
    {
        if !self.enabled {
            record_body()?;
            return Ok(false);
        }
        if let Some(&handle) = self.graphs.get(&key) {
            gpu.launch_graph(handle, stream)?;
            return Ok(true);
        }
        gpu.synchronize(stream)?;
        if let Err(e) = gpu.begin_capture(stream) {
            tracing::warn!(
                lanes = key.0,
                indexed = key.1,
                error = %e,
                "NemoChonk CUDA graph begin_capture failed; falling back to eager"
            );
            self.enabled = false;
            record_body()?;
            return Ok(false);
        }
        if let Err(e) = record_body() {
            gpu.abort_capture_if_active(stream);
            return Err(e);
        }
        match gpu.end_capture(stream) {
            Ok(handle) => {
                tracing::info!(
                    lanes = key.0,
                    indexed = key.1,
                    "NemoChonk CUDA decode graph captured"
                );
                self.graphs.insert(key, handle);
                gpu.launch_graph(handle, stream)?;
                Ok(true)
            }
            Err(e) => {
                tracing::warn!(
                    lanes = key.0,
                    indexed = key.1,
                    error = %e,
                    "NemoChonk CUDA graph end_capture failed; falling back to eager"
                );
                gpu.abort_capture_if_active(stream);
                self.enabled = false;
                record_body()?;
                Ok(false)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructor_disables_unsupported_or_debug_backends() {
        assert!(!DecodeGraphCache::new(false, false).is_enabled());
        assert!(!DecodeGraphCache::new(false, true).is_enabled());
        assert!(!DecodeGraphCache::new(true, true).is_enabled());
    }

    #[test]
    fn enable_rule_matrix() {
        assert!(graph_enabled(true, false, None));
        assert!(graph_enabled(true, false, Some("1")));
        assert!(!graph_enabled(true, false, Some("0")));
        assert!(!graph_enabled(true, true, None));
        assert!(!graph_enabled(false, false, None));
    }
}
