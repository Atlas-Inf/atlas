// SPDX-License-Identifier: AGPL-3.0-only

//! NemoChonk `params.json` parser: Mistral-shaped JSON, hybrid GDP/MoE topology.

use anyhow::{Context, Result};

use super::super::{LayerType, ModelConfig, QuantizationConfig, finalize_config};

fn usize_field(raw: &serde_json::Value, key: &str) -> Result<usize> {
    raw.get(key)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .with_context(|| format!("params.json missing integer `{key}`"))
}

fn f64_field(raw: &serde_json::Value, key: &str) -> Result<f64> {
    raw.get(key)
        .and_then(|v| v.as_f64())
        .with_context(|| format!("params.json missing number `{key}`"))
}

fn hybrid_layer_types(pattern: &str) -> Result<Vec<LayerType>> {
    let layer_types: Vec<LayerType> = pattern
        .chars()
        .map(|c| match c {
            'M' => Ok(Some(LayerType::LinearAttention)),
            '*' => Ok(Some(LayerType::FullAttention)),
            '-' | 'E' => Ok(None),
            other => anyhow::bail!("unsupported hybrid_layer_pattern character `{other}`"),
        })
        .collect::<Result<Vec<Option<LayerType>>>>()?
        .into_iter()
        .flatten()
        .collect();
    anyhow::ensure!(!layer_types.is_empty(), "hybrid_layer_pattern is empty");
    Ok(layer_types)
}

pub(crate) fn parse_nemochonk_params(raw: &serde_json::Value) -> Result<ModelConfig> {
    let pattern = raw
        .get("hybrid_layer_pattern")
        .and_then(|v| v.as_str())
        .context("params.json missing string `hybrid_layer_pattern`")?;
    let layer_types = hybrid_layer_types(pattern)?;
    let gdp = raw.get("gdp").context("params.json missing `gdp`")?;
    let moe = raw.get("moe").context("params.json missing `moe`")?;
    let mtp = raw.get("mtp").context("params.json missing `mtp`")?;

    let mut config = ModelConfig::qwen3_next_80b_nvfp4();
    config.num_hidden_layers = 0;
    config.intermediate_size = 0;
    config.vocab_size = 0;
    config.num_attention_heads = 0;
    config.num_key_value_heads = 0;
    config.head_dim = 0;
    config.num_experts = 0;
    config.num_experts_per_tok = 1;
    config.moe_intermediate_size = 0;
    config.shared_expert_intermediate_size = 0;
    config.mtp_num_hidden_layers = 0;
    config.linear_num_key_heads = 0;
    config.linear_key_head_dim = 0;
    config.linear_num_value_heads = 0;
    config.linear_value_head_dim = 0;
    config.linear_conv_kernel_dim = 0;
    config.partial_rotary_factor = 1.0;
    config.attn_gated = false;
    config.vision = None;

    config.model_type = "nemochonk_nano".to_string();
    config.hidden_size = usize_field(raw, "dim")?;
    config.num_hidden_layers = layer_types.len();
    config.layer_types = layer_types;
    config.intermediate_size = usize_field(raw, "hidden_dim")?;
    config.vocab_size = usize_field(raw, "vocab_size")?;
    config.num_attention_heads = usize_field(raw, "n_heads")?;
    config.num_key_value_heads = usize_field(raw, "n_kv_heads")?;
    config.head_dim = usize_field(raw, "head_dim")?;
    config.max_position_embeddings = usize_field(raw, "max_position_embeddings")?;
    config.rope_theta = f64_field(raw, "rope_theta")?;
    config.rms_norm_eps = f64_field(raw, "norm_eps")?;
    config.num_experts = usize_field(moe, "num_experts")?;
    config.num_experts_per_tok = usize_field(moe, "num_experts_per_tok")?;
    config.moe_intermediate_size = usize_field(moe, "expert_hidden_dim")?;
    config.shared_expert_intermediate_size = usize_field(moe, "expert_hidden_dim")?;
    config.linear_num_key_heads = usize_field(gdp, "n_qk_heads")?;
    config.linear_key_head_dim = usize_field(gdp, "qk_head_dim")?;
    config.linear_num_value_heads = usize_field(gdp, "n_v_heads")?;
    config.linear_value_head_dim = usize_field(gdp, "v_head_dim")?;
    config.linear_conv_kernel_dim = usize_field(gdp, "conv_kernel_size")?;
    config.mtp_num_hidden_layers = usize_field(mtp, "n_layers")?;
    config.tie_word_embeddings = raw
        .get("tied_embeddings")
        .and_then(|v| v.as_bool())
        .context("params.json missing boolean `tied_embeddings`")?;
    config.bos_token_id = 1;
    config.eos_token_id = 2;

    let mxfp4_experts = moe.get("experts_fake_quant").and_then(|v| v.as_str()) == Some("mxfp4")
        || raw
            .get("converted")
            .and_then(|c| c.get("PackMxfp4RoutedExperts"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
    if mxfp4_experts {
        config.quantization_config = Some(QuantizationConfig {
            quant_method: "mxfp4".to_string(),
            quant_algo: String::new(),
            format: String::new(),
            ignore_modules: Vec::new(),
            weight_block_size: Vec::new(),
            group_size: 0,
            quantized_layers: Default::default(),
            exl3: None,
        });
    }

    finalize_config(&mut config, raw)?;
    Ok(config)
}
