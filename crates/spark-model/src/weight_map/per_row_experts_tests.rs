// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use spark_runtime::gpu::mock::MockGpuBackend;
use spark_runtime::weights::WeightTensor;

const EXPERTS: usize = 3;

/// `EXPERTS` experts of FP8 projections, each scale `[rows, cols]` as `scale`
/// maps the weight's row count.
fn checkpoint(
    gpu: &MockGpuBackend,
    config: &ModelConfig,
    scale: fn(usize) -> Vec<usize>,
) -> WeightStore {
    let (inter, h) = (config.moe_intermediate_size, config.hidden_size);
    let mut store = WeightStore::empty();
    let mut put = |name: String, shape: Vec<usize>, dtype: WeightDtype| {
        let bytes = shape.iter().product::<usize>() * dtype.byte_size();
        let ptr = gpu.alloc(bytes).unwrap();
        store
            .insert(name, WeightTensor { ptr, shape, dtype })
            .unwrap();
    };
    for e in 0..EXPERTS {
        for (proj, n, k) in [
            ("gate_proj", inter, h),
            ("up_proj", inter, h),
            ("down_proj", h, inter),
        ] {
            let prefix = format!("m.mlp.experts.{e}.{proj}");
            put(format!("{prefix}.weight"), vec![n, k], WeightDtype::FP8E4M3);
            put(
                format!("{prefix}.weight_scale"),
                scale(n),
                WeightDtype::BF16,
            );
        }
    }
    store
}

fn config() -> ModelConfig {
    let mut config = ModelConfig::qwen3_next_80b_nvfp4();
    (config.hidden_size, config.moe_intermediate_size) = (512, 256);
    config.num_experts = EXPERTS;
    config
}

#[test]
fn every_source_is_released_once() {
    let (gpu, config) = (MockGpuBackend::new(), config());
    let store = checkpoint(&gpu, &config, |n| vec![n, 1]);
    assert!(is_per_row(&store, "m.mlp", &config));
    let k = gpu
        .kernel("quantize_nvfp4", "quantize_bf16_to_nvfp4")
        .unwrap();
    let qctx = QuantizeCtx {
        absmax_k: k,
        quantize_k: k,
        stream: 0,
    };
    let experts = load(&store, "m.mlp", EXPERTS, &gpu, &config, qctx).unwrap();
    assert_eq!(experts.len(), EXPERTS);
    // Weight and scale of three projections per expert.
    assert_eq!(store.reclaimed_count(), EXPERTS * 3 * 2);
    assert_eq!(gpu.invalid_free_count(), 0);
}

#[test]
fn a_block_scaled_checkpoint_keeps_its_own_loader() {
    let (gpu, config) = (MockGpuBackend::new(), config());
    let store = checkpoint(&gpu, &config, |n| vec![n / 128, 2]);
    assert!(!is_per_row(&store, "m.mlp", &config));
}
