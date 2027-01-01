// SPDX-License-Identifier: AGPL-3.0-only
use super::*;

#[test]
fn routed_moe_models_take_the_prefill_transpose() {
    assert!(runs_prefill_transpose(&ModelConfig::qwen3_next_80b_nvfp4()));
}

#[test]
fn glm5_next_keeps_its_n_major_routed_experts() {
    let config = ModelConfig {
        model_type: "glm5_next".into(),
        ..ModelConfig::qwen3_next_80b_nvfp4()
    };
    assert!(config.num_experts > 0);
    assert!(!runs_prefill_transpose(&config));
}

#[test]
fn dense_models_skip_the_prefill_transpose() {
    let config = ModelConfig {
        num_experts: 0,
        ..ModelConfig::qwen3_next_80b_nvfp4()
    };
    assert!(!runs_prefill_transpose(&config));
}

/// Hybrid used to be budgeted at two copies of the experts. Qwen4 with 35 GB
/// free then got a layout of the same size without hybrid's batched verify.
#[test]
fn hybrid_needs_room_for_one_copy_of_the_experts() {
    let gb = |x: f64| (x * (1u64 << 30) as f64) as usize;
    // Qwen4-35B-A3B: 16.9 GB a copy, 2 GB kept clear.
    let pick = |free| pick_expert_layout(gb(free), gb(2.0), gb(16.9), gb(11.2), gb(0.6));
    assert_eq!(pick(68.3), ExpertLayout::Hybrid);
    assert_eq!(pick(35.1), ExpertLayout::Hybrid);
    assert_eq!(pick(19.0), ExpertLayout::Hybrid);
    assert_eq!(pick(18.8), ExpertLayout::GateUp);
    assert_eq!(pick(13.3), ExpertLayout::GateUp);
    assert_eq!(pick(13.1), ExpertLayout::Unified);
    assert_eq!(pick(2.7), ExpertLayout::Unified);
    assert_eq!(pick(2.5), ExpertLayout::None);
}
