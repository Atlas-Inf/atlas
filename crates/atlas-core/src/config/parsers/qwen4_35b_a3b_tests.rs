// SPDX-License-Identifier: AGPL-3.0-only

//! Config parser pin for the released `Qwen/Qwen4-35B-A3B` (`model_type = "qwen4_moe"`).

use crate::config::parse_config;

#[test]
fn qwen4_35b_a3b_config_parses_as_qwen4_exp() {
    let raw = include_str!("../../../test_data/qwen4_35b_a3b_config.json");
    let c = parse_config(raw).expect("Qwen4-35B-A3B config.json must parse");
    assert_eq!(c.model_type, "qwen4_exp");
    assert_eq!(c.hidden_size, 2048);
    assert_eq!(c.num_hidden_layers, 40);
    assert_eq!(c.layer_types.len(), 40);
    assert_eq!(c.num_experts, 256);
    assert_eq!(c.num_experts_per_tok, 8);
    assert_eq!(c.moe_intermediate_size, 512);
    assert_eq!(c.shared_expert_intermediate_size, 512);
    assert_eq!(c.num_attention_heads, 16);
    assert_eq!(c.num_key_value_heads, 2);
    assert_eq!(c.head_dim, 256);
    assert_eq!(c.linear_num_key_heads, 16);
    assert_eq!(c.linear_num_value_heads, 32);
    assert_eq!(c.hc_mult, 4);
    assert_eq!(c.hc_lowrank, 256);
    assert_eq!(c.ngram_size, 3);
    assert_eq!(c.heads_per_ngram, 8);
    assert_eq!(c.ple_embed_dim, 2048);
    assert_eq!(c.ple_layer_ids, vec![2]);
    assert_eq!(c.max_position_embeddings, 1_048_576);
    assert_eq!(c.mtp_num_hidden_layers, 1);
    assert!(c.vision.is_some());
    assert!(c.gdn_norm_sigmoid);
    assert!(c.attn_gated);
}
