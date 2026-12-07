// SPDX-License-Identifier: AGPL-3.0-only

//! Drafter LM-head twin installation and dispatch (`ATLAS_DFLASH_NVFP4_HEAD`,
//! `ATLAS_DFLASH_MXFP8_HEAD`, `ATLAS_DFLASH_HEAD_TGEMM`, and
//! `ATLAS_DFLASH_HEAD_CUTLASS_W4A4`).

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::BlockDiffusionDraftHead;
use super::twins::env_on;
use crate::weight_map::{DenseWeight, QuantizedWeight};

impl BlockDiffusionDraftHead {
    /// Share the target's already-resident padded transposed NVFP4 `lm_head`
    /// twin with this drafter (and any `--draft-model-alt` head) when
    /// `ATLAS_DFLASH_HEAD_TGEMM=1`, enabling fast tile-GEMM logits on wide
    /// batched proposes (`m >= 32`) with zero extra VRAM.
    pub fn set_lm_head_nvfp4_t(&mut self, twin: (QuantizedWeight, u32), gpu: &dyn GpuBackend) {
        if let Some(alt) = self.alt.as_deref_mut() {
            alt.set_lm_head_nvfp4_t(twin, gpu);
        }
        if !env_on("ATLAS_DFLASH_HEAD_TGEMM") || self.lm_head_nvfp4.is_none() {
            return;
        }
        let k = crate::layers::tgemm_kernel(gpu);
        if k.0 != 0 {
            self.twins.lm_head_nvfp4_t = Some((twin.0, twin.1, k));
            tracing::info!(
                "DFlash LM head: shared target padded NVFP4 twin active for wide batched propose (vocab={}, ldb={})",
                self.vocab_size,
                twin.1
            );
        }
    }

    /// Drafter-owned twin of a BF16 shared lm_head, or load-time CUTLASS SFB
    /// for a target NVFP4 head (`ATLAS_DFLASH_HEAD_CUTLASS_W4A4=1`).
    pub(super) fn install_head_twin(&mut self, gpu: &dyn GpuBackend) -> Result<()> {
        if let Some(nvfp4) = self.lm_head_nvfp4.as_ref() {
            if env_on("ATLAS_DFLASH_HEAD_CUTLASS_W4A4")
                && self.vocab_size.is_multiple_of(128)
                && !nvfp4.input_scale.is_null()
            {
                let mut bytes = [0u8; 4];
                gpu.copy_d2h(nvfp4.input_scale, &mut bytes)?;
                let in_scale = f32::from_le_bytes(bytes);
                if in_scale.is_finite() && in_scale > 0.0 {
                    use spark_runtime::cutlass::{Nvfp4WeightSfb, nvfp4_sf_bytes, pack_weight_sfb};
                    let (n, k) = (self.vocab_size, self.hidden_size);
                    let sfb = gpu.alloc(nvfp4_sf_bytes(n, k))?;
                    let stream = gpu.default_stream();
                    match pack_weight_sfb(
                        nvfp4.weight_scale.0,
                        sfb.0,
                        n as u32,
                        k as u32,
                        true,
                        stream,
                    ) {
                        Ok(()) => {
                            gpu.synchronize(stream)?;
                            self.twins.lm_head_cutlass = Some((
                                Nvfp4WeightSfb {
                                    packed: nvfp4.weight.0,
                                    sfb: sfb.0,
                                },
                                in_scale,
                            ));
                            tracing::info!(
                                "DFlash LM head: CUTLASS SM120 W4A4 SFB packed for wide batched propose (vocab={n}, h={k})"
                            );
                        }
                        Err(e) => {
                            gpu.free(sfb)?;
                            tracing::warn!("DFlash LM head CUTLASS SFB pack skipped: {e:#}");
                        }
                    }
                }
            }
            return Ok(());
        }
        if self.lm_head_shared.0 == 0 {
            return Ok(());
        }
        let head = DenseWeight {
            weight: self.lm_head_shared,
        };
        let (vocab, h) = (self.vocab_size, self.hidden_size);
        // Batch-gated pair: `lm_head_hot` (n >= 4) may coexist with the
        // full-vocab NVFP4 twin (n < 4); do not early-return on the hot
        // install.
        self.install_hot_vocab_head(gpu)?;
        if env_on("ATLAS_DFLASH_NVFP4_HEAD") {
            let stream = gpu.default_stream();
            self.twins.lm_head_q4 = Some(crate::weight_map::quantize_to_nvfp4(
                &head,
                vocab,
                h,
                gpu,
                gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?,
                gpu.kernel(
                    "quantize_nvfp4",
                    crate::weight_loader::glm5_mode::weight_quantizer()?,
                )?,
                stream,
            )?);
            gpu.synchronize(stream)?;
        } else if env_on("ATLAS_DFLASH_MXFP8_HEAD") {
            self.twins.lm_head_mx = Some(self.quantize_mxfp8(gpu, &head, vocab, h)?);
            gpu.synchronize(gpu.default_stream())?;
        }
        Ok(())
    }

    /// Drafter logits `out[rows, vocab] = input[rows, H] · lm_headᵀ` for a
    /// BF16 shared head: the NVFP4 twin on the tensor-core tiers (32-row
    /// pieces: the NVFP4 head read twice still beats one BF16 read), else the
    /// MXFP8 twin (≤32 rows), else the BF16 head.
    pub(super) fn project_head(
        &self,
        gpu: &dyn GpuBackend,
        input: DevicePtr,
        out: DevicePtr,
        rows: u32,
        stream: u64,
    ) -> Result<()> {
        let (vocab, h) = (self.vocab_size as u32, self.hidden_size as u32);
        if let Some(q4) = self.twins.lm_head_q4.as_ref()
            && self.nvfp4_rows(gpu, q4, input, out, rows, vocab, h, stream)?
        {
            return Ok(());
        }
        if let Some(mx) = self.twins.lm_head_mx.as_ref()
            && self.mxfp8_rows(gpu, mx, input, out, rows, vocab, h, stream)?
        {
            return Ok(());
        }
        let head = DenseWeight {
            weight: self.lm_head_shared,
        };
        self.drafter_dense_gemm(gpu, input, &head, out, rows, vocab, h, stream)
    }
}
