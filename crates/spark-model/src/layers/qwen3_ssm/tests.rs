// SPDX-License-Identifier: AGPL-3.0-only

//! Extracted piecewise from `qwen3_ssm/mod.rs` (500-LoC cap).

use super::*;
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::mock::MockGpuBackend;

#[test]
fn test_ssm_state_allocation_sizes() {
    let config = ModelConfig::qwen3_next_80b_nvfp4();
    let nv = config.linear_num_value_heads; // 32
    let vd = config.linear_value_head_dim; // 128
    let nk = config.linear_num_key_heads; // 16
    let kd = config.linear_key_head_dim; // 128
    let d_conv = config.linear_conv_kernel_dim; // 4

    let h_bytes = nv * vd * kd * 4;
    assert_eq!(h_bytes, 32 * 128 * 128 * 4); // 2 MB

    // conv_dim = 2*key_dim + value_dim = 2*2048 + 4096 = 8192
    let conv_dim = nk * kd * 2 + nv * vd;
    let conv_bytes = conv_dim * d_conv * 4;
    assert_eq!(conv_bytes, 8192 * 4 * 4); // 128 KB

    // Verify allocations
    let gpu = MockGpuBackend::new();
    let h_state = gpu.alloc(h_bytes).unwrap();
    let conv_state = gpu.alloc(conv_bytes).unwrap();
    assert!(!h_state.is_null());
    assert!(!conv_state.is_null());
}

// ── Batched-verify QKVZ/out_proj dispatch on native-FP8-GDN checkpoints ──
//
// Regression tests for the CUDA_ERROR_ILLEGAL_ADDRESS at the FIRST n>=2
// batched MTP verify (ks=[4,3] ⇒ R=7) on nvidia/Qwen3.6-27B-NVFP4: the
// qwen35_dense.rs native-FP8 GDN arm leaves the dense/NVFP4 QKVZ and
// out_proj slots NULL (`qkvz_fp8w`/`out_proj_fp8w` are the only live
// weights), and `decode_batched_inner`'s fp8w arms stopped at
// num_tokens <= 4 — so R > 4 fell through to `dense_gemm`/`w4a16_gemm`
// on the NULL slots, destroying the CUDA context (sticky 700).
// Localized on hardware via ATLAS_K4_DIAG=1: "CUDA error after GDN phase
// `2+3:qkvz_proj+deinterleave`".

use crate::layer::TransformerLayer;
use crate::weight_map::WeightQuantFormat;
use spark_runtime::buffers::BufferArena;

/// Wire a layer exactly like the qwen35_dense.rs native-FP8 GDN arm:
/// dense QKVZ slot NULL, out_proj a null QuantizedWeight, no NVFP4 fields;
/// `with_qkvz_fp8w` / `with_out_fp8w` control the block-scaled FP8 pair.
fn native_fp8_gdn_layer(
    gpu: &MockGpuBackend,
    config: &ModelConfig,
    with_qkvz_fp8w: bool,
    with_out_fp8w: bool,
) -> Qwen3SsmLayer {
    let h = config.hidden_size;
    let qkvz_size = config.ssm_qkvz_size();
    let value_dim = config.linear_num_value_heads * config.linear_value_head_dim;
    let dw = |bytes: usize| DenseWeight {
        weight: gpu.alloc(bytes).unwrap(),
    };
    let ssm = SsmWeights {
        in_proj_qkvz: DenseWeight {
            weight: DevicePtr::NULL,
        },
        in_proj_ba: dw(config.ssm_ba_size() * h * 2),
        conv1d: dw(
            (2 * config.linear_num_key_heads * config.linear_key_head_dim + value_dim)
                * config.linear_conv_kernel_dim
                * 2,
        ),
        a_log: dw(config.linear_num_value_heads * 4),
        dt_bias: dw(config.linear_num_value_heads * 4),
        norm: dw(config.linear_value_head_dim * 2),
        out_proj: QuantizedWeight::null(),
    };
    let mut layer = Qwen3SsmLayer::new_sequential(
        dw(h * 2),
        ssm,
        dw(h * 2),
        FfnComponent::None,
        None,
        None,
        None,
        config,
        gpu,
    )
    .unwrap();
    let fp8 = |n: usize, k: usize| Fp8Weight {
        weight: gpu.alloc(n * k).unwrap(),
        row_scale: gpu.alloc((n / 128) * (k / 128) * 4).unwrap(),
        n: n as u32,
        k: k as u32,
        scale_format: WeightQuantFormat::Fp8BlockScaled,
    };
    layer.set_fp8_decode_weights(
        with_qkvz_fp8w.then(|| fp8(qkvz_size, h)),
        with_out_fp8w.then(|| fp8(h, value_dim)),
    );
    layer
}

/// SSM state with `n_inter` pool-style intermediates (enough for K=4).
fn mk_state(gpu: &MockGpuBackend, layer: &Qwen3SsmLayer, n_inter: usize) -> SsmLayerState {
    let h_bytes = layer.h_state_bytes;
    let conv_bytes = layer.conv_state_bytes;
    // One contiguous slab per family, mirroring the ssm_pool layout.
    let h_slab = gpu.alloc(h_bytes * n_inter).unwrap();
    let conv_slab = gpu.alloc(conv_bytes * n_inter).unwrap();
    SsmLayerState {
        h_state: gpu.alloc(h_bytes).unwrap(),
        conv_state: gpu.alloc(conv_bytes).unwrap(),
        h_state_checkpoint: None,
        conv_state_checkpoint: None,
        h_state_intermediates: (0..n_inter).map(|i| h_slab.offset(i * h_bytes)).collect(),
        kda_records: spark_runtime::gpu::DevicePtr::NULL,
        conv_state_intermediates: (0..n_inter)
            .map(|i| conv_slab.offset(i * conv_bytes))
            .collect(),
        gdn_commit_qkv: DevicePtr(0),
        gdn_commit_gb: DevicePtr(0),
        gdn_commit_pending: false,
        gdn_fuse_n: DevicePtr::NULL,
        h_is_f16: false,
        h_is_bf16: false,
        h_prefill_stage: None,
        ple: None,
    }
}

/// Drive the batched verify body at ragged ks through `decode_verify_multi`
/// (the verify_e.rs entry point) and return the result.
pub(super) fn run_batched_verify(
    gpu: &MockGpuBackend,
    config: &ModelConfig,
    layer: &Qwen3SsmLayer,
    ks: &[usize],
) -> anyhow::Result<()> {
    let buffers = BufferArena::new(config, 64, 4096, 16, 32, gpu).unwrap();
    let dispatch = crate::layers::ops::GemmDispatch::defaults();
    let derived = crate::layers::ops::DerivedWeights::new();
    let levers = crate::layers::ops::ModelLevers::defaults();
    let stats = crate::layers::ops::ModelStats::new();
    let ctx = ForwardContext {
        ssm_batch: None,
        dispatch: &dispatch,
        derived: &derived,
        levers: &levers,
        stats: &stats,
        buffers: &buffers,
        gpu,
        config,
        attn_metadata: None,
        profile: false,
        comm: None,
        graph_capture: false,
        gdn_exact_replay: false,
        token_ids: None,
        host_token_ids: None,
        routed_lora_layers: None,
        midchunk_capture: None,
        // Merge-interaction (#334/#335 stack): this main-side helper postdates
        // #335's base. `Fold` is the documented default and inert on verify
        // paths (they bail via `reject_decode_lora` before the fold) — same
        // convention as `layer/tests.rs`.
        moe_lora_route: crate::layer::MoeLoraRoute::Fold,
    };
    let kv_config = spark_runtime::kv_cache::KvCacheConfig {
        block_size: 16,
        num_kv_heads: 2,
        head_dim: 128,
        num_layers: config.num_hidden_layers,
        dtype: spark_runtime::kv_cache::KvCacheDtype::Bf16,
        layer_dtypes: vec![],
        layer_dims: vec![],
        cache_blocks_per_seq: None,
    };
    let mut kv = spark_runtime::kv_cache::PagedKvCache::new(kv_config, 8, gpu).unwrap();
    let mut states_own: Vec<SsmLayerState> = ks.iter().map(|_| mk_state(gpu, layer, 4)).collect();
    let mut states: Vec<&mut (dyn LayerState + 'static)> = states_own
        .iter_mut()
        .map(|s| s as &mut (dyn LayerState + 'static))
        .collect();
    layer.decode_verify_multi(
        buffers.hidden_states(),
        buffers.residual(),
        ks.len(),
        ks,
        &mut states,
        &mut kv,
        DevicePtr::NULL, // no staged WY tables → per-sequence GDN loop
        &ctx,
        0,
    )
}

/// POSITIVE: R = 4+3 = 7 on an fp8w-only layer must dispatch the
/// block-scaled W8A16 GEMM for BOTH projections and succeed. Before the
/// fix this fell through to `dense_gemm`/`w4a16_gemm` on NULL slots
/// (device 700 in production; here the fail-fast guards turn it into Err,
/// so `is_ok` is the load-bearing assertion).
#[test]
fn native_fp8_gdn_batched_verify_r7_dispatches_w8a16_gemv() {
    let config = ModelConfig::qwen3_next_80b_nvfp4();
    let gpu = MockGpuBackend::new();
    let layer = native_fp8_gdn_layer(&gpu, &config, true, true);
    run_batched_verify(&gpu, &config, &layer, &[4, 3]).unwrap();
    // Pin the arm identity at R=7: the batched `w8a16_gemv_*` arm sits AHEAD
    // of the `num_tokens > 4 → w8a16_gemm*` fallback for 5..=16 rows. Under
    // the mock every kernel resolves, so `fp8_verify_gemv_tier` picks the
    // M<=8 tier: the `w8a16_gemv_batch8_dyn_vl2_n2` twin (16 outputs/block,
    // grid [ceil(N/16),1,1], preferred over `_dyn_vl2`'s 8 since #156) unless
    // ATLAS_GEMV_VL2=0, else `w8a16_gemv_batch8` (grid [ceil(N/4),1,1]).
    // Block is [256,1,1] either way. The vl2 lookups are only issued on
    // atlas_hip (the twins exist only in strix-hip), so every other build
    // takes the batch8 arm.
    // QKVZ N=12288, out_proj N=2048.
    let per_block = if cfg!(atlas_scale) && crate::layers::ops::gemv_vl2_enabled() {
        16
    } else {
        4
    };
    let launches = (0..gpu.launch_count()).count();
    assert!(launches > 0);
    let seen = gpu_launch_grids(&gpu);
    assert!(
        seen.contains(&([12288 / per_block, 1, 1], [256, 1, 1])),
        "QKVZ batched w8a16 GEMV launch missing; grids seen: {seen:?}"
    );
    assert!(
        seen.contains(&([2048 / per_block, 1, 1], [256, 1, 1])),
        "out_proj batched w8a16 GEMV launch missing; grids seen: {seen:?}"
    );
}

/// POSITIVE (existing behavior guard): uniform R = 2+2 = 4 keeps the
/// M<=4 `w8a16_gemv_batch4` arm working.
#[test]
fn native_fp8_gdn_batched_verify_r4_still_ok() {
    let config = ModelConfig::qwen3_next_80b_nvfp4();
    let gpu = MockGpuBackend::new();
    let layer = native_fp8_gdn_layer(&gpu, &config, true, true);
    run_batched_verify(&gpu, &config, &layer, &[2, 2]).unwrap();
}

/// NEGATIVE: no QKVZ weight in ANY form at R=7 must fail fast with the
/// dispatch error — never launch `dense_gemm` on the NULL dense slot
/// (that launch is the production context-killer).
#[test]
fn batched_verify_null_qkvz_fails_fast() {
    let config = ModelConfig::qwen3_next_80b_nvfp4();
    let gpu = MockGpuBackend::new();
    let layer = native_fp8_gdn_layer(&gpu, &config, false, false);
    let err = run_batched_verify(&gpu, &config, &layer, &[4, 3])
        .expect_err("NULL QKVZ slot must be refused, not launched");
    assert!(
        format!("{err:#}").contains("batched GDN QKVZ dispatch"),
        "wrong error: {err:#}"
    );
}

/// NEGATIVE: QKVZ fp8w present but out_proj missing in every form at R=7
/// must fail fast on the out_proj guard.
#[test]
fn batched_verify_null_out_proj_fails_fast() {
    let config = ModelConfig::qwen3_next_80b_nvfp4();
    let gpu = MockGpuBackend::new();
    let layer = native_fp8_gdn_layer(&gpu, &config, true, false);
    let err = run_batched_verify(&gpu, &config, &layer, &[4, 3])
        .expect_err("null out_proj must be refused, not launched");
    assert!(
        format!("{err:#}").contains("batched GDN out_proj dispatch"),
        "wrong error: {err:#}"
    );
}

// ── PLE carry refusal on the hc multi-seq decode path ──
//
// `decode_multi_seq_inner_hc` runs the PLE injection only when the layer
// carries BOTH the highway and PLE (`self.hc.is_some() && self.ple.is_some()`),
// and then requires every ACTIVE row's `SsmLayerState` to own a `ple` carry:
// a padding row (`i >= active_seqs`) may skip, an active one may not. The
// refusal is the guard against a scheduler that pushed a carry-less dummy for
// a live sequence — silently dropping the n-gram injection for that row.

/// NEGATIVE: an ACTIVE row (row 0 of 1) whose state has `ple: None` (what
/// `mk_state` builds) must be refused with the "no PLE carry" bail, naming
/// the row — never silently skipped as if it were padding.
#[test]
fn active_row_without_ple_carry_is_refused() {
    let gpu = MockGpuBackend::new();
    let config = ModelConfig::qwen3_next_80b_nvfp4();
    let mut layer = native_fp8_gdn_layer(&gpu, &config, true, true);
    // The bail runs only under hc + ple; attach both the way the loader's
    // `attach::attach_hc` / `attach::attach_ple` do (pointers never
    // dereferenced — the refusal happens before any kernel launch).
    layer.set_hc_weights(crate::layers::qwen3_attention::HcWeights {
        attn: crate::layers::qwen3_attention::HcSiteWeights {
            hc_fn: DevicePtr::NULL,
            hc_fn_bf16: DevicePtr::NULL,
            hc_base: DevicePtr::NULL,
            hc_scale: DevicePtr::NULL,
            lowrank: None,
        },
        ffn: crate::layers::qwen3_attention::HcSiteWeights {
            hc_fn: DevicePtr::NULL,
            hc_fn_bf16: DevicePtr::NULL,
            hc_base: DevicePtr::NULL,
            hc_scale: DevicePtr::NULL,
            lowrank: None,
        },
        head: None,
        hc_mult: 4,
        sinkhorn_iters: 0,
        hc_eps: config.rms_norm_eps as f32,
        is_first_model_layer: false,
        is_last_model_layer: false,
    });
    let dw = |bytes: usize| DenseWeight {
        weight: gpu.alloc(bytes).unwrap(),
    };
    let ple = crate::layers::ple::PleLayer::new(
        crate::layers::ple::PleIdDims {
            ngram_size: 3,
            heads_per_ngram: 8,
            multipliers: vec![1, 3, 5],
            head_vocab_sizes: vec![7; 16],
            head_offsets: vec![0; 16],
            eos_token_id: config.eos_token_id,
        },
        80, // 16 ngram heads x 80 = the 1280 embed width below
        1280,
        4,
        4,
        3,
        config.rms_norm_eps as f32,
        crate::layers::ple::PleWeights {
            key_proj: dw(2),
            value_proj: dw(2),
            norm_key: dw(2),
            norm_query: dw(2),
            norm_conv: dw(2),
            conv1d: dw(2),
        },
        crate::layers::ngram_embed::NgramTable::Bf16(dw(2)),
        1,
        1,
        None,
        None,
        &gpu,
    )
    .unwrap();
    layer.set_ple(ple);

    let mut st = mk_state(&gpu, &layer, 1); // ple: None by construction
    let mut states: Vec<&mut (dyn LayerState + 'static)> = vec![&mut st];
    let buffers = BufferArena::new(&config, 64, 4096, 16, 32, &gpu).unwrap();
    let dispatch = crate::layers::ops::GemmDispatch::defaults();
    let derived = crate::layers::ops::DerivedWeights::new();
    let levers = crate::layers::ops::ModelLevers::defaults();
    let stats = crate::layers::ops::ModelStats::new();
    let ctx = ForwardContext {
        dispatch: &dispatch,
        derived: &derived,
        levers: &levers,
        stats: &stats,
        buffers: &buffers,
        gpu: &gpu,
        config: &config,
        attn_metadata: None,
        profile: false,
        comm: None,
        graph_capture: false,
        gdn_exact_replay: false,
        token_ids: None,
        host_token_ids: Some(&[42]),
        ssm_batch: None,
        routed_lora_layers: None,
        midchunk_capture: None,
        moe_lora_route: crate::layer::MoeLoraRoute::Fold,
    };
    let err = layer
        .decode_multi_seq_inner_hc(
            DevicePtr::NULL,
            1, // num_seqs
            1, // active_seqs
            &mut states,
            &ctx,
            0,
        )
        .expect_err("active row without a PLE carry must be refused, not skipped");
    let msg = format!("{err:#}");
    assert!(msg.contains("row 0"), "unexpected error: {msg}");
    assert!(msg.contains("no PLE carry"), "unexpected error: {msg}");
}

/// Grid/block pairs of every launch recorded by the mock.
pub(super) fn gpu_launch_grids(gpu: &MockGpuBackend) -> Vec<([u32; 3], [u32; 3])> {
    gpu.launches_snapshot()
        .into_iter()
        .map(|l| (l.grid, l.block))
        .collect()
}

// ── Batched decode/verify QKVZ weight-copy dispatch (M>8) ──
//
// nsys on b508679e4 (unsloth/Qwen3.8-27B-NVFP4) showed the batched verify
// QKVZ taking the pre-dequanted FP8 PREFILL copy at every M>8:
// `fp8_fp8_gemm_ldmab` 42.58 ms/step = 26.3% of the whole step at C=8,
// +1.762 GB/step (+77.8%) of weight traffic over the NVFP4 twin that sits at
// the same dispatch site. The decision is a pure function of the row count,
// which weight copies the layer holds, and the kill switch — so it is pinned
// here directly rather than through a mock launch, whose one shared kernel
// handle cannot tell `fp8_gemm_n128` from `w4a16_gemm_t_k64`.

use super::trait_decode_batched::qkvz_verify_nvfp4_wins;

/// Below and AT the threshold the FP8 arm must still win: M<=8 is exactly the
/// range the weight-streaming NVFP4 GEMVs (`w4a16_gemv_batch2/3/4/8`) cover,
/// and the FP8 tile GEMM is the measured-better fallback for the shapes that
/// reach it there. This is the assertion that keeps the fix additive.
#[test]
fn qkvz_verify_keeps_fp8_at_and_below_the_threshold() {
    for m in 1..=8 {
        assert!(
            !qkvz_verify_nvfp4_wins(m, true, true, true, false),
            "M={m} must keep the FP8 arm"
        );
    }
}

/// Above the threshold, with both copies present, the NVFP4 twin wins — the
/// C=4/8/16 verify widths (R = Σ ks) are all here.
#[test]
fn qkvz_verify_takes_nvfp4_above_the_threshold() {
    for m in [9, 12, 16, 32, 64, 65, 128, 512] {
        assert!(
            qkvz_verify_nvfp4_wins(m, true, true, true, false),
            "M={m} must take the NVFP4 arm"
        );
    }
}

/// The kill switch (`ATLAS_NO_QKVZ_NVFP4_DECODE`) restores the FP8 choice at
/// every row count — the A/B must be able to reproduce today's behaviour
/// verbatim, not approximately.
#[test]
fn qkvz_verify_kill_switch_restores_the_fp8_arm() {
    for m in [9, 16, 32, 128, 512] {
        assert!(
            !qkvz_verify_nvfp4_wins(m, true, true, true, true),
            "kill switch must restore the FP8 arm at M={m}"
        );
    }
}

/// No NVFP4 twin (native-FP8-GDN builds, where `qkvz_nvfp4_t` is None): the
/// arm must decline so the chain reaches the w8a16/FP8 arms it already had.
/// Diverting to a None weight is the NULL-slot dispatch bug this file's other
/// tests exist for.
#[test]
fn qkvz_verify_declines_without_the_nvfp4_twin() {
    for m in [9, 32, 512] {
        assert!(!qkvz_verify_nvfp4_wins(m, true, false, true, false));
    }
}

/// No tile GEMM linked for this target (`deep_k_gemm` resolves to a 0 handle):
/// the arm must decline rather than hand `ms_proj_gemm` a NULL kernel. Launching
/// a 0 handle is the sticky-context-loss class this dispatcher already carries
/// three NULL-slot regression tests for.
#[test]
fn qkvz_verify_declines_without_a_tile_gemm() {
    for m in [9, 32, 512] {
        assert!(!qkvz_verify_nvfp4_wins(m, true, true, false, false));
    }
}

/// No pre-dequanted FP8 copy: the predicate must decline even though NVFP4 is
/// present. This arm exists ONLY to divert the FP8 arm; on builds without that
/// copy the chain's own NVFP4 arm (`w4a16_gemm_n128_m128_v2` at the wide
/// DFlash verify) is unmeasured against `ms_proj_gemm` and must not be moved.
#[test]
fn qkvz_verify_declines_without_the_fp8_copy() {
    for m in [9, 17, 32, 512] {
        assert!(
            !qkvz_verify_nvfp4_wins(m, false, true, true, false),
            "M={m}: no FP8 copy means nothing to divert"
        );
    }
}

/// The threshold is SHARED with the out_proj arm — both projections make the
/// same trade on the same rows. Pins that the QKVZ predicate flips at exactly
/// the row count out_proj's `num_tokens > VERIFY_TGEMM_MIN_TOKENS` flips at,
/// so the two cannot drift apart silently.
#[test]
fn qkvz_and_out_proj_share_one_threshold() {
    let flip = (1..=64)
        .find(|&m| qkvz_verify_nvfp4_wins(m, true, true, true, false))
        .expect("predicate must turn on somewhere in 1..=64");
    assert_eq!(
        flip,
        super::trait_decode_batched::VERIFY_TGEMM_MIN_TOKENS + 1,
        "QKVZ must flip at the shared out_proj threshold"
    );
}

// ── Fused generic-K verify conv (strix port, lever #3) ──
//
// `decode_batched_conv_gdn`'s K=3/K=4 arms issue K-1 `copy_d2d_async`
// conv-state snapshots per SSM layer per verify step on the per-token
// fallback, and ZERO when `gdn_verify_fused_conv_kn` serves them (the
// kernel writes every rollback snapshot inline). `MockGpuBackend` counts
// copy calls and resolves every kernel to the same 0xDEAD handle, so the
// d2d delta between a contiguous and a deliberately non-contiguous
// intermediates layout is exactly the conv-snapshot traffic — nothing else
// in the K=4 body copies.

/// Drive `decode_batched` (the per-sequence `GdnStates::Single` entry the
/// K=4 scheduler verify hits) on one SSM layer and return how many d2d
/// copies the call issued.
fn single_verify_k4_d2d(
    gpu: &MockGpuBackend,
    config: &ModelConfig,
    layer: &Qwen3SsmLayer,
    state: &mut SsmLayerState,
) -> usize {
    let buffers = BufferArena::new(config, 64, 4096, 16, 32, gpu).unwrap();
    let dispatch = crate::layers::ops::GemmDispatch::defaults();
    let derived = crate::layers::ops::DerivedWeights::new();
    let levers = crate::layers::ops::ModelLevers::defaults();
    let stats = crate::layers::ops::ModelStats::new();
    let ctx = ForwardContext {
        ssm_batch: None,
        dispatch: &dispatch,
        derived: &derived,
        levers: &levers,
        stats: &stats,
        buffers: &buffers,
        gpu,
        config,
        attn_metadata: None,
        profile: false,
        comm: None,
        graph_capture: false,
        gdn_exact_replay: false,
        token_ids: None,
        host_token_ids: None,
        routed_lora_layers: None,
        midchunk_capture: None,
        moe_lora_route: crate::layer::MoeLoraRoute::Fold,
    };
    let kv_config = spark_runtime::kv_cache::KvCacheConfig {
        block_size: 16,
        num_kv_heads: 2,
        head_dim: 128,
        num_layers: config.num_hidden_layers,
        dtype: spark_runtime::kv_cache::KvCacheDtype::Bf16,
        layer_dtypes: vec![],
        layer_dims: vec![],
        cache_blocks_per_seq: None,
    };
    let mut kv = spark_runtime::kv_cache::PagedKvCache::new(kv_config, 8, gpu).unwrap();
    let mut block_table = vec![0u32; 8];
    let mut disk_block_ids = Vec::new();
    let mut disk_last_offloaded = Vec::new();
    let before = gpu.d2d_count();
    layer
        .decode_batched(
            buffers.hidden_states(),
            buffers.residual(),
            4,
            state,
            &mut kv,
            0,
            &mut block_table,
            &mut disk_block_ids,
            &mut disk_last_offloaded,
            &ctx,
            0,
        )
        .unwrap();
    gpu.d2d_count() - before
}

#[test]
fn fused_conv_k4_skips_conv_snapshot_copies() {
    let config = ModelConfig::qwen3_next_80b_nvfp4();
    let gpu = MockGpuBackend::new();
    let layer = native_fp8_gdn_layer(&gpu, &config, true, true);

    // Pool-contiguous intermediates (mk_state) → fused arm: no snapshot
    // copies. Under the mock every kernel resolves, so the fused arm is
    // eligible; the win is visible purely as zero conv-state d2d calls.
    let mut contig = mk_state(&gpu, &layer, 4);
    let fused = single_verify_k4_d2d(&gpu, &config, &layer, &mut contig);

    // Non-contiguous intermediates → fail closed to the per-token conv
    // loop with its K-1 = 3 snapshot copies. NOTE: the mock bump-allocates
    // sequentially, so four `alloc(conv_bytes)` calls would come out
    // contiguous; assign them out of order to break the stride check.
    let mut nc = mk_state(&gpu, &layer, 4);
    let conv_bytes = layer.conv_state_bytes;
    let slabs: Vec<DevicePtr> = (0..4).map(|_| gpu.alloc(conv_bytes).unwrap()).collect();
    nc.conv_state_intermediates = vec![slabs[2], slabs[0], slabs[3], slabs[1]];
    let fallback = single_verify_k4_d2d(&gpu, &config, &layer, &mut nc);

    assert_eq!(
        fallback - fused,
        3,
        "fused arm must remove exactly the K-1 conv snapshots: fused={fused} fallback={fallback}"
    );
}

#[test]
fn gdn_defer_active_gates_on_lever_band_and_handles() {
    let h = |v: u64| spark_runtime::gpu::KernelHandle(v);
    for k in [5usize, 8, 9, 12, 16] {
        assert!(Qwen3SsmLayer::gdn_defer_active(true, k, h(1), h(1)));
        assert!(!Qwen3SsmLayer::gdn_defer_active(false, k, h(1), h(1)));
        assert!(!Qwen3SsmLayer::gdn_defer_active(true, k, h(0), h(1)));
        assert!(!Qwen3SsmLayer::gdn_defer_active(true, k, h(1), h(0)));
    }
    for k in [1usize, 4, 17] {
        assert!(!Qwen3SsmLayer::gdn_defer_active(true, k, h(1), h(1)));
    }
}
