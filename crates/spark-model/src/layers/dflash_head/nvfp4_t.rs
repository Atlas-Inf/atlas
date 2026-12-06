// SPDX-License-Identifier: AGPL-3.0-only

//! gfx1151 `ATLAS_DFLASH_NVFP4_T` support: transpose each drafter NVFP4 twin
//! to the `[K/2, N]` / `[K/16, N]` layout the main model's WMMA GEMM reads.

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::BlockDiffusionDraftHead;
use crate::layers::ops;
use crate::weight_map::QuantizedWeight;

impl BlockDiffusionDraftHead {
    /// gfx1151 default (`ATLAS_DFLASH_NVFP4_T=0` opts out): transpose each
    /// layer's seven NVFP4 twins to the `[K/2, N]` / `[K/16, N]` layout the main
    /// model's WMMA GEMM reads, freeing the native copies (no extra resident
    /// bytes). On the native layout `w4a16_gemv_batch16` is dot2-issue-bound
    /// near 50 GB/s; `m128_f16a` / its m32 twin on the transposed copy run the
    /// Ripple drafter shapes 15-38% faster at M = 16 (DevLab kbench 43394490022:
    /// gate/up 1597 vs 1884 us, down 786 vs 1263, q 804 vs 993), DFlash2 steady
    /// decode +5% / +9% in two A/B rounds with byte-identical greedy probes.
    /// The F16 dequant is exact where batch16 sums in a different order, so
    /// draft tokens can move; the verifier still decides every output token.
    /// Not with the tensor-core tiers (their callers index the native layout).
    pub(super) fn install_nvfp4_t(&mut self, gpu: &dyn GpuBackend) -> Result<()> {
        let kernel = ops::w4a16_m128_kernel(gpu);
        if kernel.0 == 0
            || self.twins.nvfp4_tc
            || !matches!(self.quant, super::DflashQuantization::Nvfp4Weights)
        {
            tracing::info!(
                "DFlash NVFP4 transposed WMMA: off (needs the w4a16_gemm_t_m128_f16a kernel, the \
                 drafter NVFP4 twins, and ATLAS_DFLASH_NVFP4_TC off)"
            );
            return Ok(());
        }
        let h = self.hidden_size;
        let q_dim = self.num_q_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let inter = self.intermediate_size;
        for layer in &mut self.layers {
            for (twin, n, k) in [
                (&mut layer.q_proj_nvfp4, q_dim, h),
                (&mut layer.k_proj_nvfp4, kv_dim, h),
                (&mut layer.v_proj_nvfp4, kv_dim, h),
                (&mut layer.o_proj_nvfp4, h, q_dim),
                (&mut layer.gate_proj_nvfp4, inter, h),
                (&mut layer.up_proj_nvfp4, inter, h),
                (&mut layer.down_proj_nvfp4, h, inter),
            ] {
                let Some(native) = twin.as_ref() else {
                    anyhow::bail!("ATLAS_DFLASH_NVFP4_T: a drafter NVFP4 twin is missing");
                };
                let t = native.transpose_for_gemm(gpu, n, k)?;
                gpu.synchronize(0)?;
                gpu.free(native.weight)?;
                gpu.free(native.weight_scale)?;
                *twin = Some(t);
            }
        }
        self.twins.nvfp4_t = Some(kernel);
        Ok(())
    }

    /// `out[m, n] = input[m, k] · Wᵀ` from a transposed NVFP4 twin
    /// (`ATLAS_DFLASH_NVFP4_T`), any row count.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn nvfp4_t_rows(
        &self,
        gpu: &dyn GpuBackend,
        kernel: spark_runtime::gpu::KernelHandle,
        w: &QuantizedWeight,
        input: DevicePtr,
        out: DevicePtr,
        m: u32,
        n: u32,
        k: u32,
        stream: u64,
    ) -> Result<()> {
        ops::w4a16_gemm_n128_m128(gpu, kernel, input, w, out, m, n, k, stream)
    }
}
