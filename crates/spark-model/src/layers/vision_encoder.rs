// SPDX-License-Identifier: AGPL-3.0-only

//! Qwen3-VL vision encoder: 27-block ViT + DeepStack mergers.
//!
//! Processes patch embeddings (BF16) through a ViT backbone, extracts
//! intermediate hidden states at deepstack indices [8, 16, 24, 27], applies
//! 2×2 spatial merges + 2-layer MLPs, and concatenates the four outputs.
//! Result: [num_patches, out_hidden_size=2048] BF16 ready for LLM embedding.

use spark_runtime::gpu::{DevicePtr, KernelHandle};

pub(crate) mod glm;
pub(crate) use glm::{
    GlmCapacity, GlmVisionBlockWeights, GlmVisionEncoder, GlmVisionMergerWeights, GlmVisionWeights,
};

/// A multi-rank GLM-5 world: its tower holds the processor's budgets and its
/// workers no vision weights. A single rank keeps its bounded tower.
fn glm_budget_tower(config: &atlas_core::config::ModelConfig) -> bool {
    config.tp_world_size.max(config.ep_world_size) > 1
}

/// Whether the encoding rank of `config`'s world borrows its tower's scratch
/// from the model's arena instead of holding it: the budget tower, whose
/// scratch is sized for a whole video group and idle between encodes.
pub(crate) fn glm_lends_scratch(config: &atlas_core::config::ModelConfig) -> bool {
    glm_budget_tower(config)
}

/// Whether this rank only receives encoded vision rows: a worker of a GLM-5
/// multi-rank world. Rank 0 encodes every item and broadcasts its rows
/// (`EP_CMD_VISION_STATE`), so a worker loads no vision weights and allocates
/// only the row buffer. Decided from the configuration alone, so the weight
/// loader and the model builder agree.
pub fn vision_receive_only(config: &atlas_core::config::ModelConfig) -> bool {
    config.vision.as_ref().is_some_and(|v| v.is_glm5_next)
        && glm_budget_tower(config)
        && (config.tp_rank != 0 || config.ep_rank != 0)
}

pub(super) const IMAGE_PAD_TOKEN: u32 = 151_655;
pub const IMAGE_PAD_TOKEN_ID: u32 = IMAGE_PAD_TOKEN;

/// Fallback `<|video_pad|>` id, used when the checkpoint's config declares
/// none. Qwen3-VL's video token sits directly after its image token, and the
/// same holds for Qwen3.6/3.8 (248056 / 248057) — but a checkpoint that
/// declares its own always wins, exactly as for the image token.
pub const VIDEO_PAD_TOKEN_ID: u32 = IMAGE_PAD_TOKEN + 1;

/// Flattened per-patch pixel dimension `C × temporal_patch_size × patch_size²`
/// = 3 × 2 × 16 × 16 for this ViT. It is baked into the encoder, not read from
/// config: `buf_f32` is allocated at `p_max × PATCH_DIM × 4` and the
/// patch-embed GEMM is issued with `K = PATCH_DIM`.
///
/// The host side computes the same quantity from `vision_config`
/// (`vision_preprocess::preprocess_image`), so a checkpoint declaring a
/// different `patch_size`/`temporal_patch_size` produces a pixel buffer of a
/// DIFFERENT length. Every use of this constant that touches a host slice must
/// therefore check the length rather than assume it — see `patch_embed`.
pub(crate) const PATCH_DIM: usize = 1536;

/// A ViT projection weight, in the checkpoint's native precision. BF16 is a
/// raw pointer; the quantized arms carry everything the scratch dequant needs.
#[derive(Debug, Clone, Copy)]
pub enum VitWeight {
    Bf16(DevicePtr),
    /// E4M3 + E8M0 per-32-input scales (FP4-Local `attn.qkv`/`attn.proj`).
    Mxfp8(crate::layers::ops::Mxfp8Proj),
    /// Packed E2M1 + E4M3 per-16 scales + one F32 global (FP4-Local
    /// `mlp.linear_fc*`/`merger.linear_fc*`).
    Nvfp4 {
        packed: DevicePtr,
        scales: DevicePtr,
        global: f32,
        n: u32,
        k: u32,
    },
}

impl VitWeight {
    /// BF16 bytes this weight expands to (`n * k * 2`).
    pub fn bf16_bytes(&self) -> usize {
        match self {
            VitWeight::Bf16(_) => 0,
            VitWeight::Mxfp8(p) => p.n as usize * p.k as usize * 2,
            VitWeight::Nvfp4 { n, k, .. } => *n as usize * *k as usize * 2,
        }
    }
}

pub struct ViTBlock {
    pub norm1_w: DevicePtr,
    pub norm1_b: DevicePtr,
    pub qkv_w: VitWeight,
    pub qkv_b: DevicePtr,
    pub proj_w: VitWeight,
    pub proj_b: DevicePtr,
    pub norm2_w: DevicePtr,
    pub norm2_b: DevicePtr,
    pub fc1_w: VitWeight,
    pub fc1_b: DevicePtr,
    pub fc2_w: VitWeight,
    pub fc2_b: DevicePtr,
}

pub struct MergerLayer {
    pub norm_w: DevicePtr,
    pub norm_b: DevicePtr,
    pub fc1_w: VitWeight,
    pub fc1_b: DevicePtr,
    pub fc2_w: VitWeight,
    pub fc2_b: DevicePtr,
}

pub struct VisionEncoder {
    pub(crate) glm: Option<Box<GlmVisionEncoder>>,
    pub patch_embed_w: DevicePtr,      // [1152, 1536] BF16
    pub patch_embed_b: DevicePtr,      // [1152] BF16
    pub pos_embed: DevicePtr,          // [2304, 1152] BF16 (untouched, kept for reference)
    pub blocks: Vec<ViTBlock>,         // 27 blocks
    pub deepstack: Vec<MergerLayer>,   // 3 deepstack mergers
    pub deepstack_indexes: Vec<usize>, // [8, 16, 24] (1-indexed, after Nth block)
    pub merger: MergerLayer,           // final merger (after block 27)
    /// Ling's `disable_merger_proj` path returns the spatially merged ViT
    /// stream directly.  The ordinary Qwen tower keeps this false and runs
    /// the LayerNorm + MLP merger below.
    pub(crate) raw_spatial_merge: bool,
    // kernel handles
    k_gemm: KernelHandle, // vision_gemm_bias: C[M,N] = A[M,K]@B[N,K]^T + bias
    k_gemm_pipelined: KernelHandle, // dense_gemm_bf16_pipelined (tensor-core, ~40×; no bias)
    k_add_bias: KernelHandle, // vision_add_bias: C += bias[n] (fuses bias for the TC path)
    k_norm: KernelHandle, // vision_layer_norm (biased, in-place)
    k_norm_to: KernelHandle, // vision_layer_norm_to (same bits, src → dst, 256 threads)
    k_add: KernelHandle,  // vision_add_inplace
    k_gelu: KernelHandle, // vision_gelu (in-place)
    k_attn: KernelHandle, // vision_attention_rope (legacy SDPA — ATLAS_VISION_ATTN_LEGACY=1)
    k_rope_deint: KernelHandle, // vit_rope_deinterleave (rope + head-contig Qr/Kr + V transpose)
    k_softmax: KernelHandle, // vit_softmax_rows (parallel row softmax)
    k_scatter_head: KernelHandle, // vit_scatter_head (contig → interleaved O slot)
    k_flash72: KernelHandle, // vit_flash_attention_d72 (fused all-head attention, head_dim 72)
    k_gemm_epi: KernelHandle, // dense_gemm_bf16_pipelined_epi (bias [+GELU] [+residual] epilogue)
    k_gemm_f32: KernelHandle, // dense_gemm_bf16_f32out (raw QKᵀ scores, f32 out)
    k_merge: KernelHandle, // vision_spatial_merge (2×2)
    k_f32_bf16: KernelHandle, // vision_f32_to_bf16
    k_copy: KernelHandle, // vision_bf16_copy
    k_nvfp4_dq: KernelHandle, // dequant_nvfp4_to_bf16 (native vision NVFP4)
    k_mx8_dq: KernelHandle, // mxfp8_proj_dequant (native vision MXFP8)
    // config
    pub hidden_size: usize,        // 1152
    pub num_heads: usize,          // 16
    pub head_dim: usize,           // 72
    pub spatial_merge_size: usize, // 2
    pub out_hidden_size: usize,    // 2048
    pub intermediate_size: usize,  // 4304
    pub p_max: usize,              // 6400 (80×80 patches for 1280×1280 image)
    // num_grid_per_side = sqrt(num_position_embeddings) = 48 for Qwen3-VL/3.6.
    pub num_grid_per_side: usize,
    // pre-allocated scratch buffers
    pub buf_f32: DevicePtr,           // [p_max × 1536] f32  — pixel upload
    pub buf_h1: DevicePtr,            // [p_max × 1152] bf16 — active hidden
    pub buf_h2: DevicePtr,            // [p_max × 1152] bf16 — residual
    pub buf_wide: DevicePtr,          // [p_max × 4304] bf16 — QKV/MLP scratch
    pub buf_merge_in: DevicePtr,      // [p_max/4 × 4608] bf16
    pub buf_merge_fc1: DevicePtr,     // [p_max/4 × 4608] bf16
    pub buf_out: DevicePtr,           // [p_max × 2048] bf16 — final output
    pub buf_pos_resampled: DevicePtr, // [p_max × 1152] bf16 — per-image interp pos_embed
    pub buf_rope_cos: DevicePtr,      // [p_max × head_dim] bf16 — per-image rotary cos
    pub buf_rope_sin: DevicePtr,      // [p_max × head_dim] bf16 — per-image rotary sin
    // GEMM-based ViT SDPA scratch (reused across the per-head loop within one image).
    pub buf_qr: DevicePtr, // [H × p_max × head_dim] bf16 — rotated Q, head-contiguous
    pub buf_kr: DevicePtr, // [H × p_max × head_dim] bf16 — rotated K, head-contiguous
    pub buf_vt: DevicePtr, // [H × head_dim × p_max] bf16 — transposed V, head-contiguous
    pub buf_scores: DevicePtr, // [attn_max × attn_max] f32  — per-head raw QKᵀ
    pub buf_probs: DevicePtr, // [attn_max × attn_max] bf16 — per-head softmax probs
    pub buf_o_stage: DevicePtr, // [p_max × head_dim] bf16 — per-head GEMM2 output staging
    /// Vision-owned BF16 expansion scratch for quantized weights — sized for
    /// the largest projection (~10 MB), NOT shared with the LM buffers.
    pub buf_vit_dq: DevicePtr,
    // host-side prep state
    pos_embed_host_f32: Vec<f32>, // [num_position_embeddings × hidden_size] row-major
    rope_inv_freq: Vec<f32>,      // [head_dim / 4] frequencies
}

pub(crate) mod enc_impl;
pub use enc_impl::init::derive_max_patches;

#[cfg(all(test, feature = "cuda"))]
#[path = "vision_encoder/glm_oracle_tests.rs"]
mod glm_oracle_tests;

#[cfg(all(test, feature = "cuda"))]
#[path = "vision_encoder/glm_attention_gpu_tests.rs"]
mod glm_attention_gpu_tests;
#[cfg(all(test, feature = "cuda"))]
#[path = "vision_encoder/vit_flash72_gpu_tests.rs"]
mod vit_flash72_gpu_tests;
#[cfg(all(test, feature = "cuda"))]
#[path = "vision_encoder/vit_layer_norm_gpu_tests.rs"]
mod vit_layer_norm_gpu_tests;

#[cfg(test)]
mod receive_only_tests {
    use super::vision_receive_only;
    use atlas_core::config::{ModelConfig, VisionConfig};

    fn glm_vision() -> VisionConfig {
        VisionConfig {
            is_bailing_vl: false,
            is_glm5_next: true,
            in_channels: 3,
            depth: 1,
            hidden_size: 64,
            num_heads: 1,
            patch_size: 14,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            intermediate_size: 64,
            out_hidden_size: 64,
            projection_intermediate_size: 64,
            rms_norm_eps: 1e-5,
            swiglu_limit: 10.0,
            deepstack_visual_indexes: Vec::new(),
            image_pad_token_id: 0,
            video_pad_token_id: 0,
            image_start_token_id: 0,
            image_end_token_id: 0,
            video_start_token_id: 0,
            video_end_token_id: 0,
            max_pixels: None,
            token_budgets: Default::default(),
            min_pixels: None,
            video_pixels: None,
            is_qwen3vl_video: false,
            is_inkling2: false,
            omni: None,
            deepseek_v41: None,
        }
    }

    #[test]
    fn only_a_glm_worker_skips_the_vision_weights() {
        let mut c = ModelConfig::qwen3_next_80b_nvfp4();
        (c.tp_world_size, c.ep_world_size) = (4, 4);
        c.tp_rank = 1;
        c.ep_rank = 1;
        assert!(!vision_receive_only(&c), "no vision config");
        c.vision = Some(glm_vision());
        assert!(vision_receive_only(&c));
        c.tp_rank = 0;
        c.ep_rank = 0;
        assert!(!vision_receive_only(&c), "rank 0 encodes");
        c.ep_rank = 1;
        assert!(vision_receive_only(&c), "an orthogonal-mesh worker");
        (c.tp_world_size, c.ep_world_size) = (2, 2);
        assert!(vision_receive_only(&c), "a pair worker only receives too");
        (c.tp_world_size, c.ep_world_size) = (1, 1);
        assert!(!vision_receive_only(&c), "a single rank keeps its tower");
        (c.tp_world_size, c.ep_world_size) = (4, 4);
        c.vision.as_mut().unwrap().is_glm5_next = false;
        assert!(!vision_receive_only(&c), "other towers keep their weights");
    }

    #[test]
    fn a_receive_only_rank_does_not_load_the_tower() {
        use crate::weight_loader::ModelWeightLoader;
        use crate::weight_loader::glm5::Glm5WeightLoader;
        let mut c = ModelConfig::qwen3_next_80b_nvfp4();
        (c.tp_world_size, c.ep_world_size) = (4, 4);
        c.vision = Some(glm_vision());
        assert!(Glm5WeightLoader.dead_namespaces(&c).is_empty(), "rank 0");
        (c.tp_rank, c.ep_rank) = (1, 1);
        assert_eq!(
            Glm5WeightLoader.dead_namespaces(&c),
            ["model.visual.", "model.language_model.visual."]
        );
    }
}
