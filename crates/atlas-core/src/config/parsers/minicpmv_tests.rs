// SPDX-License-Identifier: AGPL-3.0-only

use serde_json::{Value, json};

use crate::config::parse_config;

/// `openbmb/MiniCPM-V-4.7-35B-A3B`'s config.json, minus fields nothing reads.
fn checkpoint() -> Value {
    json!({
        "architectures": ["MiniCPMV4_7ForConditionalGeneration"],
        "model_type": "minicpmv4_7",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "attn_output_gate": true,
            "head_dim": 256,
            "hidden_size": 2048,
            "layer_types": (0..40)
                .map(|i| if i % 4 == 3 { "full_attention" } else { "linear_attention" })
                .collect::<Vec<_>>(),
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "max_position_embeddings": 262144,
            "moe_intermediate_size": 512,
            "mtp_num_hidden_layers": 1,
            "num_attention_heads": 16,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 40,
            "num_key_value_heads": 2,
            "partial_rotary_factor": 0.25,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default"
            },
            "shared_expert_intermediate_size": 512,
            "vocab_size": 248144
        },
        "insert_layer_id": 6,
        "downsample_mode": "16x",
        "mrope_mode": "canvas",
        "vision_config": {
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152,
            "image_size": 980,
            "intermediate_size": 4304,
            "layer_norm_eps": 1e-6,
            "num_attention_heads": 16,
            "num_channels": 3,
            "num_hidden_layers": 27,
            "patch_size": 14
        },
        "image_token_id": 248056,
        "video_token_id": 248057,
        "image_start_id": 248078,
        "image_end_id": 248079,
        "slice_start_id": 248088,
        "slice_end_id": 248089,
        "newline_id": 198
    })
}

fn error(config: &Value) -> String {
    format!("{:#}", parse_config(&config.to_string()).unwrap_err())
}

#[test]
fn the_text_model_is_the_qwen_35b_under_its_own_type() {
    let c = parse_config(&checkpoint().to_string()).unwrap();
    // Not `holo3_1_moe`, which the shared image token id and the missing MTP
    // head would otherwise select.
    assert_eq!(c.model_type, "minicpmv4_7");
    assert_eq!((c.hidden_size, c.num_hidden_layers), (2048, 40));
    assert_eq!((c.num_experts, c.vocab_size), (256, 248_144));
    assert!(c.attn_gated && c.norm_topk_prob && c.mrope_interleaved);
    assert_eq!(c.mrope_section, [11, 11, 10]);
    assert_eq!(c.rope_theta, 1e7);
    assert_eq!(c.partial_rotary_factor, 0.25);
    assert_eq!(c.mtp_num_hidden_layers, 0, "no mtp.* tensor ships");
}

#[test]
fn the_vision_tower_is_read_from_the_checkpoint() {
    let v = parse_config(&checkpoint().to_string())
        .unwrap()
        .vision
        .unwrap();
    assert_eq!((v.depth, v.hidden_size, v.num_heads), (27, 1152, 16));
    assert_eq!((v.patch_size, v.temporal_patch_size), (14, 1));
    assert_eq!(v.spatial_merge_size, 4);
    assert_eq!((v.intermediate_size, v.out_hidden_size), (4304, 2048));
    assert_eq!(
        (v.image_pad_token_id, v.video_pad_token_id),
        (248_056, 248_057)
    );
    assert_eq!(
        (v.image_start_token_id, v.image_end_token_id),
        (248_078, 248_079)
    );
    let m = v.minicpmv.unwrap();
    assert_eq!((m.insert_layer, m.position_side), (6, 70));
    assert_eq!(
        (m.slice_start_token_id, m.slice_end_token_id),
        (248_088, 248_089)
    );
    assert_eq!((m.newline_token_id, m.max_slice_nums), (198, 9));
}

#[test]
fn an_unimplemented_mode_or_a_missing_field_is_refused() {
    for (key, value) in [("downsample_mode", "4x"), ("mrope_mode", "default")] {
        let mut c = checkpoint();
        c[key] = json!(value);
        assert!(error(&c).contains(key), "{}", error(&c));
    }
    let mut c = checkpoint();
    c.as_object_mut().unwrap().remove("slice_end_id");
    assert!(error(&c).contains("slice_end_id"));
    let mut c = checkpoint();
    c["insert_layer_id"] = json!(27);
    assert!(error(&c).contains("insert_layer_id"));
}
