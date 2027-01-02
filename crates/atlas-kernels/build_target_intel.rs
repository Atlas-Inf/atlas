// SPDX-License-Identifier: AGPL-3.0-only

use super::ComputeTarget;

/// Intel oneAPI / SYCL AOT target (`vendor = "intel"`).
/// Device code is compiled AOT for Xe2 (`bmg`) into `libatlas_intel.so`;
/// atlas-kernels only emits the `MODEL.toml` target metadata (`all_ptx_sets()`).
pub(super) struct IntelTarget;

impl ComputeTarget for IntelTarget {
    fn source_extension(&self) -> &str {
        "sycl"
    }
    fn output_extension(&self) -> &str {
        "spv"
    }
    fn uses_cuda_module_api(&self) -> bool {
        true
    }
    fn compile(
        &self,
        _source: &std::path::Path,
        output: &std::path::Path,
        _arch: &str,
        _extra_flags: &[String],
    ) -> Result<(), String> {
        std::fs::write(output, b"INTEL_BMG_AOT\0").map_err(|e| e.to_string())
    }
    fn compiler_id(&self) -> Option<String> {
        Some("intel-oneapi-icpx-bmg".into())
    }
}
