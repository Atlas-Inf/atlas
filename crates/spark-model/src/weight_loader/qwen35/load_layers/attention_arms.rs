// SPDX-License-Identifier: AGPL-3.0-only
//
// Helper for the non-FP8 FullAttention arm of `load_layers`. Handles the
// CompressedTensors NVFP4 / Standard / Fp8Dequanted / Bf16Raw variants
// — anything but the native-FP8 (block-scaled-on-disk) path which stays
// inline because it owns enough closures to fight extraction.

use anyhow::{Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::GpuBackend;
use spark_runtime::kv_cache::KvCacheDtype;
use spark_runtime::weights::WeightStore;

use crate::layer::TransformerLayer;
use crate::layers::{FfnComponent, Qwen3AttentionLayer};
use crate::tp_shard::{TpShardKind, load_qkvo_tp, shard_dense_bf16, shard_quantized_nvfp4};
use crate::weight_map::{
    AttentionWeights, DenseWeight, Nvfp4Variant, dense_auto, free_loader_source, load_kv_scales,
    quantize_to_nvfp4, quantize_to_nvfp4_scaled_by, quantized_auto,
};

/// `ATLAS_QWEN4EXP_FP8_QSA=1`: keep BF16 for prefill and attach a 128x128
/// block-scaled FP8 E4M3 copy of q/k/v/o for decode (`w8a16_gemv` at M=1,
/// `w8a16_gemv_batch4/8` at M=2..8) — 550 MB of QSA weights read as 275 MB.
fn fp8_qsa_enabled() -> bool {
    matches!(
        std::env::var("ATLAS_QWEN4EXP_FP8_QSA").as_deref(),
        Ok("1") | Ok("true")
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_full_attention_nvfp4(
    layer_idx: usize,
    store: &WeightStore,
    lp: &str,
    gpu: &dyn GpuBackend,
    variant: Nvfp4Variant,
    config: &ModelConfig,
    h: usize,
    absmax_k: spark_runtime::gpu::KernelHandle,
    quantize_k: spark_runtime::gpu::KernelHandle,
    stream: u64,
    layer_kv_dtype: KvCacheDtype,
    attn_idx: usize,
    input_norm: DenseWeight,
    post_attn_norm: DenseWeight,
    ffn: FfnComponent,
) -> Result<Box<dyn TransformerLayer>> {
    let p = format!("{lp}.self_attn");
    let tp_rank = config.tp_rank;
    let tp_size = config.tp_world_size.max(1);
    let i = layer_idx;

    let (attn, q_nvfp4, k_nvfp4, v_nvfp4, o_dense_bf16) = match variant {
        Nvfp4Variant::CompressedTensors => {
            let group_size = 16usize;
            let load_nvfp4 = |name: &str,
                              full_n: usize,
                              full_k: usize,
                              kind: TpShardKind|
             -> Result<crate::weight_map::QuantizedWeight> {
                let prefix = format!("{p}.{name}");
                // Mixed-precision compressed-tensors checkpoints (lovedheart
                // AgentWorld-35B-NVFP4) NVFP4-pack the MoE experts but keep
                // attention q/k/v/o as block-scaled FP8 (`.weight` FP8E4M3 + 2D
                // `.weight_scale`, no `.weight_packed`). When the pack metadata
                // is absent, dequant per-tensor and runtime-quantize to NVFP4
                // (mirrors the Standard arm) instead of failing on the missing
                // `weight_packed`.
                let src = if store.contains(&format!("{prefix}.weight_packed")) {
                    quantized_auto(store, &prefix, gpu, variant)?
                } else {
                    crate::weight_map::ensure_checkpoint_shape(
                        store,
                        &format!("{prefix}.weight"),
                        full_n,
                        full_k,
                        if config.attn_gated && name == "q_proj" {
                            "attn_output_gate doubles q rows"
                        } else {
                            "attention projection dims from the config"
                        },
                    )?;
                    let dense_bf16 = dense_auto(store, &format!("{prefix}.weight"), gpu)?;
                    quantize_to_nvfp4(
                        &dense_bf16,
                        full_n,
                        full_k,
                        gpu,
                        absmax_k,
                        quantize_k,
                        stream,
                    )?
                };
                if tp_size == 1 {
                    return Ok(src);
                }
                let sharded = shard_quantized_nvfp4(
                    &src, full_n, full_k, kind, tp_rank, tp_size, group_size, gpu,
                )?;
                gpu.free(src.weight)?;
                gpu.free(src.weight_scale)?;
                Ok(sharded)
            };
            let [q, k, v, o] = load_qkvo_tp(config, load_nvfp4)?;
            let dummy = DenseWeight {
                weight: spark_runtime::gpu::DevicePtr::NULL,
            };
            let (k_scale, v_scale) = load_kv_scales(store, &p, gpu);
            let attn = AttentionWeights {
                q_proj: dummy,
                k_proj: dummy,
                v_proj: dummy,
                o_proj: o,
                q_norm: dense_auto(store, &format!("{p}.q_norm.weight"), gpu)?,
                k_norm: dense_auto(store, &format!("{p}.k_norm.weight"), gpu)?,
                q_norm_full: None,
                k_norm_full: None,
                k_scale,
                v_scale,
            };
            (attn, Some(q), Some(k), Some(v), None)
        }
        Nvfp4Variant::Standard | Nvfp4Variant::Fp8Dequanted | Nvfp4Variant::Bf16Raw => {
            tracing::info!("Layer {i}: loading attention projections ({variant:?})");
            let keep_bf16 = config.attn_proj_bf16;
            let load_bf16_then_nvfp4 =
                |name: &str,
                 full_n: usize,
                 full_k: usize,
                 kind: TpShardKind|
                 -> Result<(DenseWeight, crate::weight_map::QuantizedWeight)> {
                    crate::weight_map::ensure_checkpoint_shape(
                        store,
                        &format!("{p}.{name}.weight"),
                        full_n,
                        full_k,
                        if config.attn_gated && name == "q_proj" {
                            "attn_output_gate doubles q rows"
                        } else {
                            "attention projection dims from the config"
                        },
                    )?;
                    let src = dense_auto(store, &format!("{p}.{name}.weight"), gpu)?;
                    let (sharded_ptr, local_n, local_k) =
                        shard_dense_bf16(src.weight, full_n, full_k, kind, tp_rank, tp_size, gpu)?;
                    let sharded = DenseWeight {
                        weight: sharded_ptr,
                    };
                    // TQ+ weight pre-rotation: apply canonical Rademacher rotation
                    // S2·H·S1 to Q/K/V columns per-head BEFORE quantization. When
                    // active (TQ_PLUS_WEIGHT_ROTATION=1) the runtime wht_bf16_inplace
                    // launches on Q/K/V become redundant. O projection skipped (the
                    // input-side rotation needs a transpose). hd=128 only — 256/512
                    // sign arrays not yet vendored.
                    if super::tq_plus_weight_rotation::weight_rotation_enabled()
                        && (name == "q_proj" || name == "k_proj" || name == "v_proj")
                        && config.head_dim == 128
                    {
                        let n_heads = local_n / config.head_dim;
                        if n_heads * config.head_dim == local_n && n_heads > 0 {
                            let _ =
                                super::tq_plus_weight_rotation::apply_canonical_rotation_inplace(
                                    gpu,
                                    sharded_ptr,
                                    local_k,
                                    n_heads,
                                    config.head_dim,
                                    stream,
                                );
                            tracing::info!(
                                "TQ+ weight rotation applied: {name} ({n_heads}h × {}hd)",
                                config.head_dim
                            );
                        }
                    }
                    // The full matrix sets the global scale, so a TP shard holds
                    // exactly the NVFP4 bytes of the matching TP=1 rows. With
                    // checkpoint-preserving BF16 attention there is no consumer
                    // for the 4-bit copy, so do not allocate or compute it.
                    let q = if keep_bf16 {
                        crate::weight_map::QuantizedWeight::null()
                    } else {
                        quantize_to_nvfp4_scaled_by(
                            &sharded,
                            local_n,
                            local_k,
                            (src.weight, full_n * full_k),
                            gpu,
                            absmax_k,
                            quantize_k,
                            stream,
                        )?
                    };
                    // Under TP the dense copy handed to the layer must be this
                    // rank's shard: the dense arms (`--attn-proj-dtype bf16`, the
                    // prefill fallbacks, `o_dense_bf16`) size their GEMMs with the
                    // TP-local head count, so the full-width source would make
                    // rank 1 compute rank 0's heads. TP=1 keeps the source as is.
                    if sharded_ptr != src.weight {
                        free_loader_source(store, gpu, &format!("{p}.{name}.weight"), src)?;
                        return Ok((sharded, q));
                    }
                    Ok((src, q))
                };
            if !keep_bf16 {
                tracing::info!("Layer {i}: BF16 → NVFP4 (TP-aware)");
            }
            let [
                (q_dense, q_nvfp4),
                (k_dense, k_nvfp4),
                (v_dense, v_nvfp4),
                (o_dense, o_nvfp4),
            ] = load_qkvo_tp(config, load_bf16_then_nvfp4)?;
            // `--attn-proj-dtype bf16`: hand the layer no NVFP4 Q/K/V/O so
            // its dense arms run on the resident BF16 sources; O uses
            // `o_dense_bf16`, which takes precedence in decode and prefill.
            if keep_bf16 {
                tracing::info!(
                    "Layer {i}: attention Q/K/V/O kept at checkpoint BF16 (--attn-proj-dtype bf16)"
                );
            } else {
                tracing::info!(
                    "Layer {i}: Q/K/V/O quantized, {:.1} GB free",
                    gpu.free_memory()? as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }

            let (k_scale, v_scale) = load_kv_scales(store, &p, gpu);

            let attn = AttentionWeights {
                q_proj: q_dense,
                k_proj: k_dense,
                v_proj: v_dense,
                o_proj: o_nvfp4,
                q_norm: dense_auto(store, &format!("{p}.q_norm.weight"), gpu)?,
                k_norm: dense_auto(store, &format!("{p}.k_norm.weight"), gpu)?,
                q_norm_full: None,
                k_norm_full: None,
                k_scale,
                v_scale,
            };
            if keep_bf16 || fp8_qsa_enabled() {
                // FP8_QSA drops the NVFP4 decode copies (the FP8 copy takes
                // that slot) and keeps `o_dense` for BF16 prefill.
                (attn, None, None, None, Some(o_dense))
            } else {
                (attn, Some(q_nvfp4), Some(k_nvfp4), Some(v_nvfp4), None)
            }
        }
    };

    let mut layer = Qwen3AttentionLayer::new(
        input_norm,
        attn,
        post_attn_norm,
        ffn,
        attn_idx,
        q_nvfp4,
        k_nvfp4,
        v_nvfp4,
        gpu,
        layer_kv_dtype,
        config.fp8_kv_calibration_tokens,
        config,
    )?;
    if let Some(o_dense) = o_dense_bf16 {
        layer.set_o_dense_bf16(o_dense);
    }

    let num_heads = config.num_attention_heads;
    let num_kv_heads = config.num_key_value_heads;
    let head_dim = config.head_dim;
    let gated = config.attn_gated;
    let q_proj_n = if gated {
        num_heads * head_dim * 2
    } else {
        num_heads * head_dim
    };
    if fp8_qsa_enabled()
        && let Some(ref o_bf16) = o_dense_bf16
    {
        // ATLAS_QWEN4EXP_FP8_QSA=1: 128x128 block-scaled FP8 decode copy of
        // Q/K/V/O. Prefill hides them (`fp8w_decode_only`) and keeps the
        // BF16 GEMMs; the NVFP4 decode/transposed copies were never attached.
        let kv_dim = num_kv_heads * head_dim;
        let q_in = num_heads * head_dim;
        ensure!(
            q_proj_n.is_multiple_of(128)
                && kv_dim.is_multiple_of(128)
                && h.is_multiple_of(128)
                && q_in.is_multiple_of(128),
            "ATLAS_QWEN4EXP_FP8_QSA: dims {q_proj_n}/{kv_dim}/{h}/{q_in} must be \
             multiples of 128 for block scales"
        );
        let qbs = gpu.kernel(
            "quantize_bf16_to_fp8_blockscaled",
            "quantize_bf16_to_fp8_blockscaled",
        )?;
        let qf = crate::weight_map::quantize_to_fp8_blockscaled(
            &layer.attn.q_proj,
            q_proj_n,
            h,
            gpu,
            qbs,
            stream,
        )?;
        let kf = crate::weight_map::quantize_to_fp8_blockscaled(
            &layer.attn.k_proj,
            kv_dim,
            h,
            gpu,
            qbs,
            stream,
        )?;
        let vf = crate::weight_map::quantize_to_fp8_blockscaled(
            &layer.attn.v_proj,
            kv_dim,
            h,
            gpu,
            qbs,
            stream,
        )?;
        let of = crate::weight_map::quantize_to_fp8_blockscaled(o_bf16, h, q_in, gpu, qbs, stream)?;
        layer.set_fp8_qsa_decode_weights(qf, kf, vf, of);
        tracing::info!(
            "Layer {i}: ATLAS_QWEN4EXP_FP8_QSA=1: quantized QSA full-attention \
             Q/K/V/O to 128x128 block-scaled FP8 for decode (BF16 kept for prefill)"
        );
    }
    if let Some(ref qw) = q_nvfp4 {
        let qt = qw.transpose_for_gemm(gpu, q_proj_n, h)?;
        let kt = k_nvfp4
            .as_ref()
            .unwrap()
            .transpose_for_gemm(gpu, num_kv_heads * head_dim, h)?;
        let vt = v_nvfp4
            .as_ref()
            .unwrap()
            .transpose_for_gemm(gpu, num_kv_heads * head_dim, h)?;
        let ot = layer
            .attn
            .o_proj
            .transpose_for_gemm(gpu, h, num_heads * head_dim)?;
        layer.set_prefill_weights(Some(qt), Some(kt), Some(vt), Some(ot));
    }
    // Native-HIP (atlas_hip) lacks the FP8 *prefill* GEMM kernels
    // (fp8_gemm_n128 / fp8_gemm_t_blockscaled are inline-PTX, not yet
    // WMMA-ported). Skip the FP8→FP8 predequant so q/k/v/o prefill falls to
    // the NVFP4 w4a16 WMMA path (`w4a16_gemm_t_m128` arms in
    // cache_skip_qkv.rs / paged_qkv.rs / paged_oproj.rs). SCALE/NVIDIA keep
    // FP8 prefill. Mirrors the sibling guard in linear_attn_arms.rs.
    if !cfg!(atlas_hip) {
        layer.predequant_for_prefill(gpu, config, stream)?;
    }

    Ok(Box::new(layer))
}
