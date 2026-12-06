// SPDX-License-Identifier: AGPL-3.0-only

use super::BlockDiffusionDraftHead;
use anyhow::Result;

impl BlockDiffusionDraftHead {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_staged_projection(
        &self,
        batch_size: u32,
        src: spark_runtime::gpu::DevicePtr,
        weight: &crate::weight_map::DenseWeight,
        weight_fp8: &Option<crate::weight_map::Fp8DenseWeight>,
        weight_nvfp4: &Option<crate::weight_map::QuantizedWeight>,
        weight_mx: Option<&crate::weight_map::Mxfp8Weight>,
        dst: spark_runtime::gpu::DevicePtr,
        n_out: u32,
        k_in: u32,
        ctx: &crate::layer::ForwardContext,
        stream: u64,
    ) -> Result<()> {
        let total_rows = batch_size
            .checked_mul(self.gamma as u32)
            .ok_or_else(|| anyhow::anyhow!("DFlash staged projection row overflow"))?;
        // ATLAS_DFLASH_NVFP4_TC: the serial block takes the same twin on the
        // tensor-core tiers, so the staged rows do too (32-row pieces).
        if self.twins.nvfp4_tc
            && let Some(weight) = weight_nvfp4
            && self.nvfp4_tc_rows(ctx.gpu, weight, src, dst, total_rows, n_out, k_in, stream)?
        {
            return Ok(());
        }
        if let Some(kernel) = self.twins.nvfp4_t
            && let Some(weight) = weight_nvfp4
        {
            return self.nvfp4_t_rows(
                ctx.gpu, kernel, weight, src, dst, total_rows, n_out, k_in, stream,
            );
        }
        // Mirror the serial per-sequence choice (`drafter_gemm` at m = gamma):
        // NVFP4 only when gamma <= 8, else the FP8/BF16 dense arm. Keying on
        // total_rows sent gamma=8 DFlash2 through NVFP4 weights while its
        // serial layer ran BF16 (reiner job 307 parity: 88.5 % draft tokens).
        // On non-Lightning generic DFlash, past `nvfp4_skinny_max_m()` rows
        // (e.g. `ATLAS_DFLASH_SKINNY_MAX_M=16`, or wide C=16..48 proposes of
        // 128..384 rows), let cuBLASLt BF16 Tensor Cores serve all [B*gamma]
        // rows in ONE GEMM instead of looping 16-row skinny waves.
        if matches!(self.quant, super::DflashQuantization::Nvfp4Weights)
            && super::nvfp4::drafter_nvfp4_tier(self.gamma as u32).is_some()
            && (self.startup.native_batch_authoritative || total_rows <= Self::nvfp4_skinny_max_m())
            && let Some(weight) = weight_nvfp4
        {
            let kernel = match total_rows {
                1..=4 => self.kernels.w4a16_gemv_batch4,
                5..=8 => self.kernels.w4a16_gemv_batch8,
                _ => self.kernels.w4a16_gemv_batch16,
            };
            if kernel.0 != 0 {
                let wave = super::nvfp4::drafter_nvfp4_wave(
                    kernel,
                    total_rows,
                    k_in,
                    self.startup.native_batch_authoritative,
                );
                let mut row = 0u32;
                while row < total_rows {
                    let rows = (total_rows - row).min(wave);
                    crate::layers::ops::w4a16_gemv_batchm(
                        ctx.gpu,
                        kernel,
                        src.offset(row as usize * k_in as usize * 2),
                        weight,
                        dst.offset(row as usize * n_out as usize * 2),
                        rows,
                        n_out,
                        k_in,
                        stream,
                    )?;
                    row += rows;
                }
                return Ok(());
            }
        }
        // BF16/FP8 fallback: one GEMM over all [B*gamma] rows — a per-sequence
        // loop would re-read the weight B times.
        self.drafter_gemm_rows(
            ctx.gpu,
            weight,
            weight_fp8,
            weight_nvfp4,
            weight_mx,
            src,
            dst,
            total_rows,
            n_out,
            k_in,
            stream,
        )
    }
}
