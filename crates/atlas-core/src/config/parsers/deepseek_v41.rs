// SPDX-License-Identifier: AGPL-3.0-only

//! Parser for DeepSeek-V4.1 (DeepSeek-V4.1-Flash, `DeepseekV41ForCausalLM`).
//!
//! V4.1 keeps V4's MLA-with-one-latent-head attention, grouped low-rank output,
//! mHC and sqrtsoftplus MoE, so the shared fields go through V4's parse. It is
//! its own family because the attention cache changes meaning, not just size:
//!
//! - every layer attends over a 128-token sliding window; layers with a
//!   compress ratio (2 or 1 here, 4/128 in V4) add compressed history on top;
//! - only `kv_source_layer_ids` write compressed KV and index keys, and every
//!   later compressing layer reads the most recent source's cache;
//! - only `index_source_layer_ids` run the indexer, and the layers after one
//!   reuse its top-k; from `candidate_source_layer_id` on, top-k is two-level;
//! - Engram n-gram tables add a gated lookup into the residual stream;
//! - three DSpark draft stages follow the backbone and attend over the
//!   window only.
//!
//! Running a V4.1 checkpoint through V4 code would compress at the wrong
//! layers and read the wrong caches while still producing tokens, so the two
//! are kept apart by `model_type`. The config nests the text model under
//! `text_config` beside a `vision_config`.
//!
//! Reference: `inference/model.py` of deepseek-ai/DeepSeek-V4.1-Flash-1017 (MIT).

use anyhow::{Context, Result, ensure};

use super::super::{DeepseekV41VisionConfig, ModelConfig, VisionConfig, VisionTokenBudgets};
use super::deepseek_v4::parse_deepseek_family;

/// Default raw token ID of `<｜deepseek_image｜>` in DeepSeek-V4.1 checkpoints.
const DEFAULT_IMAGE_TOKEN_ID: u32 = 129_264;

pub fn parse_deepseek_v41(raw: &serde_json::Value) -> Result<ModelConfig> {
    let mut flat = raw
        .get("text_config")
        .and_then(serde_json::Value::as_object)
        .context("deepseek_v41 config missing text_config")?
        .clone();
    // Top-level fields (quantization_config, token ids) fill in what the text
    // config does not carry; the vision tower is not part of the text model.
    for (key, value) in raw.as_object().into_iter().flatten() {
        if key != "text_config" && key != "vision_config" {
            flat.entry(key.clone()).or_insert_with(|| value.clone());
        }
    }
    let window_theta = flat.get("rope_theta").and_then(serde_json::Value::as_f64);
    let json = serde_json::Value::Object(flat).to_string();
    let mut config = parse_deepseek_family(&json, "deepseek_v41")?;
    config.window_rope_theta = window_theta.context("deepseek_v41 config missing rope_theta")?;
    config.vision = parse_deepseek_v41_vision(raw, config.hidden_size)?;
    validate_shared_attention(&config)?;
    // The pad id needs the tokenizer; the table geometry does not.
    config.deepseek_v41_engram(0)?;
    debug_truncate_layers(&mut config);
    Ok(config)
}

/// `ATLAS_DSV41_DEBUG_LAYERS=<n>` (debug only, unset in serving): keep the
/// first `n` decoder layers, so a cut of the model fits one Spark. The
/// stream is collapsed after layer `n - 1` and goes through the real norm
/// and head, which is what DeepSeek's reference computes when it is built
/// with `n_layers = n`. The logits are not the model's.
fn debug_truncate_layers(config: &mut ModelConfig) {
    let keep = std::env::var("ATLAS_DSV41_DEBUG_LAYERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0 && n < config.num_hidden_layers);
    if let Some(n) = keep {
        eprintln!(
            "ATLAS_DSV41_DEBUG_LAYERS: keeping {n} of {} layers",
            config.num_hidden_layers
        );
        config.num_hidden_layers = n;
        config.layer_types.truncate(n);
        config.engram_layer_ids.retain(|&layer| layer < n);
        config
            .engram_num_embeddings
            .truncate(config.engram_layer_ids.len());
        config.kv_source_layer_ids.retain(|&layer| layer < n);
        config.index_source_layer_ids.retain(|&layer| layer < n);
        config.candidate_source_layer_id = config.candidate_source_layer_id.filter(|&l| l < n);
        config.num_mtp_modules = 0;
        config.compress_ratios.truncate(n);
    }
}

fn validate_shared_attention(c: &ModelConfig) -> Result<()> {
    let layers = c.num_hidden_layers;
    let ratios = &c.compress_ratios;
    ensure!(
        ratios.len() == layers + c.num_mtp_modules,
        "compress_ratios has {} entries; {layers} layers and {} DSpark stages need {}",
        ratios.len(),
        c.num_mtp_modules,
        layers + c.num_mtp_modules
    );
    ensure!(
        ratios[layers..].iter().all(|&r| r == 0),
        "DSpark stages attend over the sliding window only; compress_ratios must be 0 past layer {}",
        layers - 1
    );
    for (name, sources) in [
        ("kv_source_layer_ids", &c.kv_source_layer_ids),
        ("index_source_layer_ids", &c.index_source_layer_ids),
    ] {
        ensure!(
            sources.windows(2).all(|w| w[0] < w[1])
                && sources.iter().all(|&l| l < layers && ratios[l] > 0),
            "{name} must be increasing compressing layers below {layers}"
        );
    }
    for layer in (0..layers).filter(|&l| ratios[l] > 0) {
        for (what, source) in [
            ("compressed KV", c.kv_source_layer(layer)),
            ("top-k", c.index_source_layer(layer)),
        ] {
            let source = source.with_context(|| {
                format!("layer {layer} compresses but no earlier layer produces its {what}")
            })?;
            ensure!(
                ratios[source] == ratios[layer],
                "layer {layer} compresses {}:1 but would read its {what} from layer {source}, \
                 which compresses {}:1",
                ratios[layer],
                ratios[source]
            );
        }
    }
    if let Some(source) = c.candidate_source_layer_id {
        ensure!(
            c.index_source_layer_ids.contains(&source),
            "candidate_source_layer_id {source} is not an index source"
        );
        ensure!(
            c.candidate_topk_blocks > 0 && c.candidate_block_size > 0,
            "candidate block filtering needs candidate_topk_blocks and candidate_block_size"
        );
    }
    ensure!(
        c.index_n_heads > 0 && c.index_head_dim > 0 && c.index_topk > 0,
        "the indexer needs index_n_heads, index_head_dim and index_topk"
    );
    if c.dspark_n_routed_experts > 0 {
        ensure!(
            (1..=c.dspark_n_routed_experts).contains(&c.dspark_num_experts_per_tok),
            "dspark_num_experts_per_tok must be in 1..={}",
            c.dspark_n_routed_experts
        );
    }
    Ok(())
}

impl ModelConfig {
    /// The layer whose compressed KV `layer` attends over: the most recent
    /// `kv_source_layer_ids` entry at or before it, or the layer itself when
    /// the config declares no sources (DeepSeek-V4). `None` for a layer that
    /// does not compress.
    pub fn kv_source_layer(&self, layer: usize) -> Option<usize> {
        if self.compress_ratios.get(layer).copied().unwrap_or(0) == 0 {
            return None;
        }
        if self.kv_source_layer_ids.is_empty() {
            return Some(layer);
        }
        self.kv_source_layer_ids
            .iter()
            .rev()
            .find(|&&s| s <= layer)
            .copied()
    }

    /// The layer whose indexer top-k `layer` reuses: the most recent
    /// `index_source_layer_ids` entry at or before it. `None` for a layer that
    /// does not compress, or when the config declares no index sources.
    pub fn index_source_layer(&self, layer: usize) -> Option<usize> {
        if self.compress_ratios.get(layer).copied().unwrap_or(0) == 0 {
            return None;
        }
        self.index_source_layer_ids
            .iter()
            .rev()
            .find(|&&s| s <= layer)
            .copied()
    }
}

fn parse_deepseek_v41_vision(
    raw: &serde_json::Value,
    text_hidden: usize,
) -> Result<Option<VisionConfig>> {
    let Some(vc) = raw
        .get("vision_config")
        .and_then(serde_json::Value::as_object)
    else {
        return Ok(None);
    };
    let u = |key: &str, default: usize| -> usize {
        vc.get(key)
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(default)
    };
    let depth = u("num_hidden_layers", 0);
    if depth == 0 {
        return Ok(None);
    }
    let hidden = u("hidden_size", 1024);
    let heads = u("num_attention_heads", 16);
    let patch_size = u("patch_size", 14);
    let downsample_ratio = u("downsample_ratio", 3);
    let intermediate_size = u("intermediate_size", 2816);
    let max_image_tokens = u("max_image_tokens", 1024);
    let min_pixels = u("min_pixels", 544 * 544);
    let max_wh_ratio = vc
        .get("max_wh_ratio")
        .and_then(serde_json::Value::as_u64)
        .map(|v| v as usize);
    let rope_theta = vc
        .get("rope_theta")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(10_000.0);
    ensure!(
        heads > 0 && hidden.is_multiple_of(heads) && (hidden / heads).is_multiple_of(4),
        "deepseek_v41 vision head width {hidden}/{heads} must be a multiple of 4 (2D RoPE)"
    );
    ensure!(
        patch_size > 0 && downsample_ratio > 0 && max_image_tokens >= 4,
        "deepseek_v41 vision geometry patch={patch_size} downsample={downsample_ratio} max_tokens={max_image_tokens}"
    );
    let image_token_id = raw
        .get("image_token_id")
        .or_else(|| raw.get("text_config").and_then(|t| t.get("image_token_id")))
        .and_then(serde_json::Value::as_u64)
        .map(|v| v as u32)
        .unwrap_or(DEFAULT_IMAGE_TOKEN_ID);
    Ok(Some(VisionConfig {
        is_bailing_vl: false,
        is_glm5_next: false,
        is_qwen3vl_video: false,
        is_inkling2: false,
        in_channels: 3,
        depth,
        hidden_size: hidden,
        num_heads: heads,
        patch_size,
        temporal_patch_size: 1,
        spatial_merge_size: downsample_ratio,
        intermediate_size,
        out_hidden_size: text_hidden,
        projection_intermediate_size: text_hidden,
        rms_norm_eps: 1e-6,
        swiglu_limit: 0.0,
        deepstack_visual_indexes: Vec::new(),
        image_pad_token_id: image_token_id,
        video_pad_token_id: 0,
        image_start_token_id: 0,
        image_end_token_id: 0,
        video_start_token_id: 0,
        video_end_token_id: 0,
        max_pixels: None,
        token_budgets: VisionTokenBudgets {
            image: (1, max_image_tokens),
            video: (0, 0),
        },
        min_pixels: Some(min_pixels),
        video_pixels: None,
        omni: None,
        deepseek_v41: Some(DeepseekV41VisionConfig {
            rope_theta,
            max_image_tokens,
            min_pixels,
            max_wh_ratio,
        }),
    }))
}

#[cfg(test)]
#[path = "deepseek_v41_tests.rs"]
mod tests;
