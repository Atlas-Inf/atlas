// SPDX-License-Identifier: AGPL-3.0-only

//! Muse Glimmer 1.5 weight loader.
//!
//! Strict text bring-up uses the checkpoint's NVFP4 MLP, attention, and
//! lm_head weights directly. Q and output-gate projection rows are interleaved
//! in their packed NVFP4 representation, preserving the checkpoint bytes
//! exactly. The embedding table is dequantized and row-normalized once at load
//! time, matching the reference's weightless post-embedding RMSNorm.

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kv_cache::KvCacheDtype;
use spark_runtime::weights::WeightStore;

use super::ModelWeightLoader;
use crate::layer::TransformerLayer;
use crate::layers::dense_ffn::DenseFfnWeights;
use crate::layers::ops;
use crate::layers::{DenseFfnLayer, FfnActivation, FfnComponent, Qwen3AttentionLayer};
use crate::weight_map::{
    AttentionWeights, DenseWeight, MtpWeights, QuantizeCtx, QuantizedWeight, dense,
    dequant_nvfp4_to_bf16, detect_nvfp4_variant, quantized_any,
};

pub struct MuseGlimmerWeightLoader;

impl ModelWeightLoader for MuseGlimmerWeightLoader {
    fn supports_tp(&self) -> bool {
        false
    }

    fn dead_namespaces(&self, _config: &ModelConfig) -> Vec<String> {
        // Text-only bring-up: the vision tower is not loaded yet.
        vec![
            "model.vision_tower".to_string(),
            "model.vision_adapter".to_string(),
            "model.vision_projection".to_string(),
        ]
    }

    fn load_layers(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
        layer_kv_dtypes: &[KvCacheDtype],
    ) -> Result<Vec<Box<dyn TransformerLayer>>> {
        ensure!(
            layer_kv_dtypes.len() == config.num_hidden_layers,
            "muse_glimmer requires one KV dtype per layer"
        );
        let variant = detect_nvfp4_variant(store, config);
        tracing::info!("Muse Glimmer NVFP4 variant: {variant:?}");
        let stream = gpu.default_stream();
        let qctx = QuantizeCtx {
            absmax_k: gpu.kernel("quantize_nvfp4", "nvfp4_global_absmax")?,
            quantize_k: gpu.kernel("quantize_nvfp4", "quantize_bf16_to_nvfp4")?,
            stream,
        };
        let h = config.hidden_size;
        let hd = config.head_dim;
        let nq = config.num_attention_heads;
        let nkv = config.num_key_value_heads;
        let inter = config.intermediate_size;
        let mut layers: Vec<Box<dyn TransformerLayer>> =
            Vec::with_capacity(config.num_hidden_layers);

        for i in 0..config.num_hidden_layers {
            let lp = format!("{}.layers.{i}", config.weight_prefix);
            let input_norm = dense(store, &format!("{lp}.input_layernorm.weight"))?;
            let pre_ffn_norm = dense(store, &format!("{lp}.pre_feedforward_layernorm.weight"))?;
            let post_attn_norm = dense(store, &format!("{lp}.post_attention_layernorm.weight"))?;
            let post_ffn_norm = dense(store, &format!("{lp}.post_feedforward_layernorm.weight"))?;

            let p = format!("{lp}.self_attn");
            let q = quantized_any(
                store,
                &format!("{p}.q_proj"),
                nq * hd,
                h,
                gpu,
                variant,
                qctx,
            )?;
            let g = quantized_any(
                store,
                &format!("{p}.gate_proj"),
                nq * hd,
                h,
                gpu,
                variant,
                qctx,
            )?;
            let qg = interleave_q_gate_nvfp4(&q, &g, nq, hd, h, gpu)?;
            reclaim_nvfp4_source(store, gpu, &format!("{p}.q_proj"))?;
            reclaim_nvfp4_source(store, gpu, &format!("{p}.gate_proj"))?;
            let k = quantized_any(
                store,
                &format!("{p}.k_proj"),
                nkv * hd,
                h,
                gpu,
                variant,
                qctx,
            )?;
            let v = quantized_any(
                store,
                &format!("{p}.v_proj"),
                nkv * hd,
                h,
                gpu,
                variant,
                qctx,
            )?;
            let o = quantized_any(
                store,
                &format!("{p}.o_proj"),
                h,
                nq * hd,
                gpu,
                variant,
                qctx,
            )?;

            // Muse's Q/K RMSNorm is weightless. Atlas's offset-from-1 norm
            // kernel computes x * (1 + w); a zero weight is the identity.
            let zero = gpu.alloc(hd * 2)?;
            gpu.memset(zero, 0, hd * 2)?;
            let q_norm = DenseWeight { weight: zero };
            let k_norm = DenseWeight { weight: zero };
            let null_dense = DenseWeight {
                weight: DevicePtr::NULL,
            };
            let attn = AttentionWeights {
                q_proj: null_dense,
                k_proj: null_dense,
                v_proj: null_dense,
                o_proj: o,
                q_norm,
                k_norm,
                q_norm_full: None,
                k_norm_full: None,
                k_scale: 1.0,
                v_scale: 1.0,
            };

            let gate_proj = quantized_any(
                store,
                &format!("{lp}.mlp.gate_proj"),
                inter,
                h,
                gpu,
                variant,
                qctx,
            )?;
            let up_proj = quantized_any(
                store,
                &format!("{lp}.mlp.up_proj"),
                inter,
                h,
                gpu,
                variant,
                qctx,
            )?;
            let down_proj = quantized_any(
                store,
                &format!("{lp}.mlp.down_proj"),
                h,
                inter,
                gpu,
                variant,
                qctx,
            )?;
            // gfx1151 has no FP4 MMA: multi-row passes run W4A16 on transposed
            // twins (the zero-spill AMD WMMA m128 GEMM) instead of scalar W4A16.
            let hip = cfg!(atlas_hip);
            let twin = |w: &QuantizedWeight, n, k| -> Result<Option<QuantizedWeight>> {
                Ok(if hip {
                    Some(w.transpose_for_gemm(gpu, n, k)?)
                } else {
                    None
                })
            };
            let ffn = DenseFfnLayer::new_with_activation(
                DenseFfnWeights {
                    gate_proj_t: twin(&gate_proj, inter, h)?,
                    up_proj_t: twin(&up_proj, inter, h)?,
                    down_proj_t: twin(&down_proj, h, inter)?,
                    gate_proj,
                    up_proj,
                    down_proj,
                },
                FfnActivation::SiLU,
                gpu,
                "muse_glimmer",
            )?;

            let mut layer = Qwen3AttentionLayer::new(
                input_norm,
                attn,
                pre_ffn_norm,
                FfnComponent::Dense(ffn),
                i,
                Some(qg),
                Some(k),
                Some(v),
                gpu,
                layer_kv_dtypes[i],
                config.fp8_kv_calibration_tokens,
                config,
            )?;
            if !cfg!(atlas_intel) {
                let qt = qg.transpose_for_gemm(gpu, 2 * nq * hd, h)?;
                let kt = k.transpose_for_gemm(gpu, nkv * hd, h)?;
                let vt = v.transpose_for_gemm(gpu, nkv * hd, h)?;
                let ot = o.transpose_for_gemm(gpu, h, nq * hd)?;
                layer.set_prefill_weights(Some(qt), Some(kt), Some(vt), Some(ot));
            }
            if !cfg!(atlas_hip) && !cfg!(atlas_intel) {
                layer.predequant_for_prefill(gpu, config, stream)?;
            }
            layer.set_post_sublayer_norms(post_attn_norm, post_ffn_norm);
            layer.set_post_norm_eps(config.post_norm_eps as f32);
            layer.set_attn_scale_override(config.qk_scale_factor / (hd as f32).sqrt());
            if config.sliding_attention_layers.contains(&i) {
                layer.set_sliding_window(Some(config.sliding_window));
                layer.set_rope_overrides(config.rope_theta as f32, hd as u32);
            } else {
                layer.set_sliding_window(None);
                layer.set_rope_disabled(true);
            }
            layers.push(Box::new(layer));
        }
        Ok(layers)
    }

    fn load_embedding(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        let prefix = format!("{}.embed_tokens", config.weight_prefix);
        let emb =
            dequant_nvfp4_to_bf16(store, &prefix, config.vocab_size, config.hidden_size, gpu)?;
        // The reference normalizes every looked-up embedding row with a
        // weightless RMSNorm. Normalize the table once at load time.
        let zero = gpu.alloc(config.hidden_size * 2)?;
        gpu.memset(zero, 0, config.hidden_size * 2)?;
        let stream = gpu.default_stream();
        ops::rms_norm(
            gpu,
            gpu.kernel("norm", "rms_norm")?,
            emb.weight,
            &DenseWeight { weight: zero },
            emb.weight,
            config.vocab_size as u32,
            config.hidden_size as u32,
            config.rms_norm_eps as f32,
            stream,
        )?;
        gpu.synchronize(stream)?;
        gpu.free(zero)?;
        reclaim_nvfp4_source(store, gpu, &prefix)?;
        Ok(emb)
    }

    fn load_final_norm(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        _gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        dense(store, &format!("{}.norm.weight", config.weight_prefix))
    }

    fn load_lm_head(
        &self,
        store: &WeightStore,
        _config: &ModelConfig,
        _gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        dense(store, "lm_head.weight")
    }

    fn load_mtp_weights(
        &self,
        _store: &WeightStore,
        _config: &ModelConfig,
        _gpu: &dyn GpuBackend,
    ) -> Result<Option<MtpWeights>> {
        Ok(None)
    }
}

/// Free the packed NVFP4 source tensors after a projection has been
/// dequantized to its BF16 runtime copy. The store keeps the metadata entry,
/// but its buffer is returned immediately; on the 32 GB B70 those otherwise
/// dead attention/embedding sources decide whether the model leaves room for
/// KV cache.
fn reclaim_nvfp4_source(store: &WeightStore, gpu: &dyn GpuBackend, prefix: &str) -> Result<()> {
    for suffix in [
        "weight",
        "weight_scale",
        "weight_scale_2",
        "input_scale",
        "weight_packed",
        "weight_global_scale",
    ] {
        let name = format!("{prefix}.{suffix}");
        if store.contains(&name) {
            store.reclaim(gpu, &name)?;
        }
    }
    Ok(())
}

/// Interleave packed NVFP4 Q and output-gate rows as `[Q_0 | G_0 | ...]` per
/// head. Muse's checkpoint gives both projections the identical scalar
/// `weight_scale_2` in every layer, so copying the packed nibbles and E4M3
/// block scales is exact — no dequant/requant round trip.
fn interleave_q_gate_nvfp4(
    q: &QuantizedWeight,
    g: &QuantizedWeight,
    heads: usize,
    hd: usize,
    h: usize,
    gpu: &dyn GpuBackend,
) -> Result<QuantizedWeight> {
    ensure!(
        q.weight_scale_2 == g.weight_scale_2,
        "muse q/gate NVFP4 scale mismatch: {} vs {}",
        q.weight_scale_2,
        g.weight_scale_2
    );
    const GROUP: usize = 16;
    let rows_per_head = hd;
    let packed_row = h / 2;
    let scale_row = h / GROUP;
    let head_packed = rows_per_head * packed_row;
    let head_scale = rows_per_head * scale_row;
    let weight = gpu
        .alloc(2 * heads * head_packed)
        .context("allocate interleaved q/gate NVFP4 weights")?;
    let scales = gpu
        .alloc(2 * heads * head_scale)
        .context("allocate interleaved q/gate NVFP4 scales")?;
    let stream = gpu.default_stream();
    for (src, dst, pitch, width) in [
        (q.weight, weight, 2 * head_packed, head_packed),
        (
            g.weight,
            weight.offset(head_packed),
            2 * head_packed,
            head_packed,
        ),
        (q.weight_scale, scales, 2 * head_scale, head_scale),
        (
            g.weight_scale,
            scales.offset(head_scale),
            2 * head_scale,
            head_scale,
        ),
    ] {
        gpu.copy_d2d_2d_async(src, width, dst, pitch, width, heads, stream)?;
    }
    gpu.synchronize(stream)?;
    Ok(QuantizedWeight {
        weight,
        weight_scale: scales,
        weight_scale_2: q.weight_scale_2,
        input_scale: DevicePtr::NULL,
        weight_scale_2_vec: DevicePtr::NULL,
    })
}
