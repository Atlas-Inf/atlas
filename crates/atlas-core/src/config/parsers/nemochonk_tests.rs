// SPDX-License-Identifier: AGPL-3.0-only

use super::mistral::parse_mistral_params;
use super::nemochonk::parse_nemochonk_params;
use crate::config::LayerType;

const NEMOCHONK_PARAMS: &str = include_str!("nemochonk_test_params.json");

#[test]
fn parses_real_nemochonk_nano_params() {
    let raw: serde_json::Value = serde_json::from_str(NEMOCHONK_PARAMS).unwrap();
    let config = parse_nemochonk_params(&raw).unwrap();

    assert_eq!(config.model_type, "nemochonk_nano");
    assert_eq!(config.hidden_size, 3072);
    assert_eq!(config.num_hidden_layers, 40);
    assert_eq!(config.layer_types.len(), 40);
    assert_eq!(
        config
            .layer_types
            .iter()
            .filter(|&&t| t == LayerType::LinearAttention)
            .count(),
        32
    );
    assert_eq!(
        config
            .layer_types
            .iter()
            .filter(|&&t| t == LayerType::FullAttention)
            .count(),
        8
    );
    assert_eq!(config.layer_types[0], LayerType::LinearAttention);
    assert_eq!(config.layer_types[3], LayerType::FullAttention);
    assert_eq!(
        [3, 7, 12, 17, 22, 27, 32, 36]
            .into_iter()
            .map(|i| config.layer_types[i])
            .collect::<Vec<_>>(),
        vec![LayerType::FullAttention; 8]
    );
    assert_eq!(config.intermediate_size, 12288);
    assert_eq!(config.vocab_size, 262144);
    assert_eq!(config.num_attention_heads, 16);
    assert_eq!(config.num_key_value_heads, 1);
    assert_eq!(config.head_dim, 256);
    assert_eq!(config.max_position_embeddings, 1048576);
    assert_eq!(config.rope_theta, 10000.0);
    assert_eq!(config.rms_norm_eps, 1e-5);
    assert_eq!(config.num_experts, 512);
    assert_eq!(config.num_experts_per_tok, 10);
    assert_eq!(config.moe_intermediate_size, 4096);
    assert_eq!(config.shared_expert_intermediate_size, 4096);
    assert_eq!(config.linear_num_key_heads, 24);
    assert_eq!(config.linear_key_head_dim, 128);
    assert_eq!(config.linear_num_value_heads, 24);
    assert_eq!(config.linear_value_head_dim, 64);
    assert_eq!(config.linear_conv_kernel_dim, 4);
    assert_eq!(config.mtp_num_hidden_layers, 1);
    assert!(!config.tie_word_embeddings);
    assert_eq!(config.bos_token_id, 1);
    assert_eq!(config.eos_token_id, 2);
    assert!(config.vision.is_none());
    assert_eq!(
        config.quantization_config.as_ref().unwrap().quant_method,
        "mxfp4"
    );
}

#[test]
fn mistral_dispatch_detects_nemochonk_shape() {
    let config = parse_mistral_params(NEMOCHONK_PARAMS).unwrap();
    assert_eq!(config.model_type, "nemochonk_nano");
}

#[test]
fn regular_mistral_params_still_parse_as_mistral() {
    let params = r#"{
        "dim": 512,
        "n_layers": 2,
        "head_dim": 64,
        "hidden_dim": 1024,
        "n_heads": 8,
        "n_kv_heads": 2,
        "vocab_size": 32000,
        "tied_embeddings": false,
        "max_position_embeddings": 8192,
        "rope_theta": 10000.0,
        "norm_eps": 0.000001
    }"#;
    let config = parse_mistral_params(params).unwrap();
    assert_eq!(config.model_type, "mistral");
    assert_eq!(config.num_hidden_layers, 2);
}
