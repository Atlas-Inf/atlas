// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

/// Kernel family used by the native path.
#[derive(Clone, Copy)]
pub struct LingMlaKernels {
    pub rms_norm: KernelHandle,
    /// Ling's body-diagonal MRoPE; unlike Qwen3.6 it maps H/W/T by
    /// contiguous frequency sections after the adjacent-pair reshape.
    pub ling_mrope: KernelHandle,
    pub q_rope_extract: KernelHandle,
    pub q_rope_writeback: KernelHandle,
    pub cache_write: KernelHandle,
    pub q_absorb: KernelHandle,
    pub q_absorb_nvfp4: KernelHandle,
    pub v_up_nvfp4: KernelHandle,
    pub decode: KernelHandle,
    pub decode_merge: KernelHandle,
    pub v_up: KernelHandle,
    pub gather: KernelHandle,
    pub expand: KernelHandle,
    pub prefill_attention: KernelHandle,
    pub prefill_partial: KernelHandle,
    pub tile_merge: KernelHandle,
    pub sigmoid_gate: KernelHandle,
}

impl LingMlaKernels {
    /// Resolve the BF16 family used by the pinned Ling checkpoint.
    pub fn load(gpu: &dyn GpuBackend) -> Result<Self> {
        let latent = |name| gpu.kernel("ling_mla_latent", name);
        Ok(Self {
            rms_norm: gpu.kernel("ling_norm", "ling_rms_norm")?,
            ling_mrope: gpu.kernel("ling_mrope", "ling_mrope_rope_bf16")?,
            q_rope_extract: gpu.kernel("mla_absorbed", "mla_q_rope_extract_batched")?,
            q_rope_writeback: gpu.kernel("mla_absorbed", "mla_q_rope_writeback_batched")?,
            cache_write: latent("ling_latent_cache_write")?,
            q_absorb: latent("ling_q_absorb")?,
            q_absorb_nvfp4: latent("ling_q_absorb_nvfp4")?,
            v_up_nvfp4: latent("ling_v_up_nvfp4")?,
            decode: latent("ling_latent_decode")?,
            decode_merge: latent("ling_latent_decode_merge")?,
            v_up: latent("ling_v_up")?,
            gather: latent("ling_latent_gather")?,
            expand: latent("ling_latent_expand")?,
            prefill_attention: gpu.kernel("ling_mla_prefill", "ling_mla_prefill_rows128")?,
            prefill_partial: gpu.kernel("ling_mla_prefill", "ling_mla_prefill_rows128_part")?,
            tile_merge: latent("ling_prompt_tile_merge")?,
            sigmoid_gate: gpu.kernel("residual_add", "sigmoid_gate_mul_head_broadcast")?,
        })
    }
}

/// Upload the pinned text RoPE frequency table. The returned allocation must
/// stay live for the lifetime of the layer weights.
pub fn alloc_rope_inv_freq(gpu: &dyn GpuBackend, config: LingMlaConfig) -> Result<DevicePtr> {
    config.validate()?;
    let pairs = config.qk_rope_head_dim / 2;
    let mut bytes = Vec::with_capacity(pairs * std::mem::size_of::<f32>());
    for i in 0..pairs {
        let exponent = (2 * i) as f64 / config.qk_rope_head_dim as f64;
        let freq = (config.rope_theta as f64).powf(-exponent) as f32;
        bytes.extend_from_slice(&freq.to_ne_bytes());
    }
    let table = gpu.alloc(bytes.len())?;
    gpu.copy_h2d(&bytes, table)?;
    Ok(table)
}
