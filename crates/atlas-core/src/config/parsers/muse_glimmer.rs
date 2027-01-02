// SPDX-License-Identifier: AGPL-3.0-only

//! Muse Glimmer 1.5 configuration parser (`model_type: muse_glimmer`).
//!
//! Dense 52-layer transformer with 39 sliding-window RoPE layers and 13
//! full-attention NoPE layers, gated attention, weightless per-head Q/K RMS
//! norm, centered pre/post sublayer norms, and a vanilla final norm. The
//! checkpoint wraps the text config in `text_config`.

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use super::super::{LayerType, ModelConfig, finalize_config};

fn required<'a>(raw: &'a Value, key: &str) -> Result<&'a Value> {
    raw.get(key)
        .with_context(|| format!("muse_glimmer config missing required field `{key}`"))
}

fn usize_field(raw: &Value, key: &str) -> Result<usize> {
    required(raw, key)?
        .as_u64()
        .with_context(|| format!("muse_glimmer `{key}` must be an unsigned integer"))
        .map(|v| v as usize)
}

fn f64_field(raw: &Value, key: &str) -> Result<f64> {
    required(raw, key)?
        .as_f64()
        .with_context(|| format!("muse_glimmer `{key}` must be numeric"))
}

fn bool_field(raw: &Value, key: &str) -> Result<bool> {
    required(raw, key)?
        .as_bool()
        .with_context(|| format!("muse_glimmer `{key}` must be a boolean"))
}

pub(crate) fn parse_muse_glimmer(raw: &Value) -> Result<ModelConfig> {
    let tc = raw
        .get("text_config")
        .context("muse_glimmer config missing text_config")?;

    let hidden_size = usize_field(tc, "hidden_size")?;
    let num_hidden_layers = usize_field(tc, "num_hidden_layers")?;
    let num_attention_heads = usize_field(tc, "num_attention_heads")?;
    let num_key_value_heads = usize_field(tc, "num_key_value_heads")?;
    let head_dim = usize_field(tc, "head_dim")?;
    let intermediate_size = usize_field(tc, "intermediate_size")?;
    let vocab_size = usize_field(tc, "vocab_size")?;
    let sliding_window = usize_field(tc, "sliding_window")?;

    ensure!(hidden_size > 0, "muse_glimmer hidden_size must be non-zero");
    ensure!(
        num_hidden_layers > 0,
        "muse_glimmer num_hidden_layers must be non-zero"
    );
    ensure!(
        num_attention_heads > 0 && num_key_value_heads > 0 && head_dim > 0,
        "muse_glimmer attention dimensions must be non-zero"
    );
    ensure!(
        num_attention_heads.is_multiple_of(num_key_value_heads),
        "muse_glimmer num_attention_heads must be divisible by num_key_value_heads"
    );
    ensure!(
        sliding_window > 0,
        "muse_glimmer sliding_window must be non-zero"
    );
    ensure!(
        !bool_field(tc, "attention_bias")?,
        "muse_glimmer attention_bias must be false"
    );
    ensure!(
        !bool_field(tc, "tie_word_embeddings")?,
        "muse_glimmer tie_word_embeddings must be false"
    );
    ensure!(
        tc.get("hidden_activation")
            .and_then(Value::as_str)
            .unwrap_or("silu")
            == "silu",
        "muse_glimmer hidden_activation must be silu"
    );

    let layer_types = tc
        .get("layer_types")
        .and_then(Value::as_array)
        .context("muse_glimmer text_config missing layer_types")?;
    ensure!(
        layer_types.len() == num_hidden_layers,
        "muse_glimmer layer_types length {} != num_hidden_layers {num_hidden_layers}",
        layer_types.len()
    );
    let mut sliding_attention_layers = Vec::new();
    for (i, kind) in layer_types.iter().enumerate() {
        match kind
            .as_str()
            .context("muse_glimmer layer_types entry must be a string")?
        {
            "sliding_attention" => sliding_attention_layers.push(i),
            "full_attention" => {}
            other => anyhow::bail!("muse_glimmer layer_types[{i}] unknown: {other}"),
        }
    }
    ensure!(
        !sliding_attention_layers.is_empty(),
        "muse_glimmer must have at least one sliding layer"
    );

    let rope_theta = tc
        .get("rope_parameters")
        .and_then(|r| r.get("rope_theta"))
        .and_then(Value::as_f64)
        .context("muse_glimmer text_config missing rope_parameters.rope_theta")?;
    let layer_rope_theta = tc
        .get("layer_rope_theta")
        .and_then(Value::as_array)
        .context("muse_glimmer text_config missing layer_rope_theta")?;
    ensure!(
        layer_rope_theta.len() == num_hidden_layers,
        "muse_glimmer layer_rope_theta length {} != num_hidden_layers {num_hidden_layers}",
        layer_rope_theta.len()
    );
    for (i, theta) in layer_rope_theta.iter().enumerate() {
        let theta = theta
            .as_f64()
            .with_context(|| format!("muse_glimmer layer_rope_theta[{i}] must be numeric"))?;
        let is_sliding = sliding_attention_layers.contains(&i);
        if is_sliding {
            ensure!(
                theta > 0.0 && (theta - rope_theta).abs() < 1e-6,
                "muse_glimmer sliding layer {i} must use the global rope_theta"
            );
        } else {
            ensure!(
                theta == 0.0,
                "muse_glimmer full-attention layer {i} must be NoPE"
            );
        }
    }

    let mut config = ModelConfig::qwen3_next_80b_nvfp4();
    config.model_type = "muse_glimmer".to_string();
    config.nested_config = true;
    config.weight_prefix = "model.language_model".to_string();
    config.hidden_size = hidden_size;
    config.num_hidden_layers = num_hidden_layers;
    config.intermediate_size = intermediate_size;
    config.vocab_size = vocab_size;
    config.num_attention_heads = num_attention_heads;
    config.num_key_value_heads = num_key_value_heads;
    config.head_dim = head_dim;
    config.max_position_embeddings = usize_field(tc, "max_position_embeddings")?;
    config.rope_theta = rope_theta;
    config.partial_rotary_factor = 1.0;
    config.rms_norm_eps = f64_field(tc, "rms_norm_eps")?;
    config.post_norm_eps = f64_field(tc, "post_norm_eps")?;
    config.sliding_window = sliding_window as u32;
    config.sliding_attention_layers = sliding_attention_layers;
    config.layer_types = vec![LayerType::FullAttention; num_hidden_layers];
    config.full_attention_interval = 1;
    config.attn_gated = true;
    config.qk_norm_type = "per_head".to_string();
    config.qk_scale_factor = f64_field(tc, "qk_scale_factor")? as f32;
    config.final_logit_softcapping = f64_field(tc, "final_logit_softcapping")? as f32;
    config.output_multiplier = f64_field(tc, "output_multiplier")? as f32;
    config.final_norm_vanilla = true;
    config.embed_scale = 0.0;
    config.tie_word_embeddings = false;
    config.bos_token_id = usize_field(tc, "bos_token_id")? as u32;
    config.eos_token_id = match tc.get("eos_token_id") {
        Some(Value::Number(n)) => n
            .as_u64()
            .context("muse_glimmer eos_token_id must be an unsigned integer")?
            as u32,
        Some(Value::Array(ids)) => {
            ids.first()
                .and_then(Value::as_u64)
                .context("muse_glimmer eos_token_id array must be non-empty")? as u32
        }
        _ => anyhow::bail!("muse_glimmer eos_token_id must be an integer or non-empty array"),
    };
    config.num_experts = 0;
    config.num_experts_per_tok = 1;
    config.moe_intermediate_size = 0;
    config.shared_expert_intermediate_size = 0;
    config.mtp_num_hidden_layers = 0;
    config.num_mtp_modules = 0;
    config.mtp_transformer_layers = 0;
    config.linear_num_key_heads = 0;
    config.linear_key_head_dim = 0;
    config.linear_num_value_heads = 0;
    config.linear_value_head_dim = 0;
    config.linear_conv_kernel_dim = 0;
    config.vision = None;

    ensure!(
        config.final_logit_softcapping > 0.0,
        "muse_glimmer final_logit_softcapping must be positive"
    );
    ensure!(
        config.output_multiplier > 0.0,
        "muse_glimmer output_multiplier must be positive"
    );
    ensure!(
        config.qk_scale_factor > 0.0,
        "muse_glimmer qk_scale_factor must be positive"
    );
    ensure!(
        config.post_norm_eps > 0.0,
        "muse_glimmer post_norm_eps must be positive"
    );

    finalize_config(&mut config, raw)?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn config() -> Value {
        json!({
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "num_hidden_layers": 4,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "intermediate_size": 19968,
                "vocab_size": 202048,
                "max_position_embeddings": 1048576,
                "sliding_window": 2048,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "final_logit_softcapping": 20.0,
                "output_multiplier": 0.19611613513818404,
                "attention_bias": false,
                "tie_word_embeddings": false,
                "hidden_activation": "silu",
                "bos_token_id": 200000,
                "eos_token_id": 200001,
                "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0]
            }
        })
    }

    #[test]
    fn parses_published_shape() {
        let c = parse_muse_glimmer(&config()).unwrap();
        assert_eq!(c.model_type, "muse_glimmer");
        assert_eq!(c.weight_prefix, "model.language_model");
        assert_eq!(c.sliding_attention_layers, vec![0, 1, 2]);
        assert_eq!(c.layer_types.len(), 4);
        assert!(c.attn_gated);
        assert!(c.final_norm_vanilla);
        assert!((c.qk_scale_factor - 3.87).abs() < 1e-6);
        assert!((c.output_multiplier - 0.196_116_13).abs() < 1e-7);
        assert_eq!(c.post_norm_eps, 1e-8);
    }

    #[test]
    fn rejects_full_layer_rope() {
        let mut raw = config();
        raw["text_config"]["layer_rope_theta"][3] = json!(500000.0);
        assert!(parse_muse_glimmer(&raw).is_err());
    }

    #[test]
    fn rejects_sliding_layer_nope() {
        let mut raw = config();
        raw["text_config"]["layer_rope_theta"][0] = json!(0.0);
        assert!(parse_muse_glimmer(&raw).is_err());
    }

    #[test]
    fn parses_official_config_when_present() {
        let Ok(text) = std::fs::read_to_string("/tmp/glimmer-meta/config.json") else {
            return;
        };
        let raw: Value = serde_json::from_str(&text).unwrap();
        let c = parse_muse_glimmer(&raw).unwrap();
        assert_eq!(c.hidden_size, 6656);
        assert_eq!(c.num_hidden_layers, 52);
        assert_eq!(c.sliding_attention_layers.len(), 39);
        assert_eq!(c.num_attention_heads, 32);
        assert_eq!(c.num_key_value_heads, 2);
        assert_eq!(c.head_dim, 128);
        assert_eq!(c.vocab_size, 202048);
    }

    #[test]
    fn serde_defaults_keep_other_models_unchanged() {
        let c: ModelConfig = serde_json::from_value(json!({"hidden_size": 1})).unwrap();
        assert_eq!(c.output_multiplier, 1.0);
        assert_eq!(c.qk_scale_factor, 1.0);
        assert!(!c.final_norm_vanilla);
        assert_eq!(c.post_norm_eps, 0.0);
    }
}
