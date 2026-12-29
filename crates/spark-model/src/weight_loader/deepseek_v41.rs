// SPDX-License-Identifier: AGPL-3.0-only

//! DeepSeek-V4.1 weight loader: the 1017 release as published, nothing
//! requantized. The layers are `layers::deepseek_v41`.

use anyhow::Result;
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::GpuBackend;
use spark_runtime::kv_cache::KvCacheDtype;
use spark_runtime::weights::WeightStore;

use super::ModelWeightLoader;
use crate::layer::TransformerLayer;
use crate::weight_map::{DenseWeight, MtpWeights, dense, dense_auto};

pub struct DeepSeekV41WeightLoader;

impl ModelWeightLoader for DeepSeekV41WeightLoader {
    /// Attention runs whole on every rank; the routed experts are what is
    /// split, so more than one Spark is expert-parallel (`--ep-size`).
    fn supports_tp(&self) -> bool {
        false
    }

    fn load_layers(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
        _layer_kv_dtypes: &[KvCacheDtype],
    ) -> Result<Vec<Box<dyn TransformerLayer>>> {
        crate::layers::deepseek_v41::layer::load_layers(store, config, gpu)
    }

    /// Skip vision weights when the config has no vision tower or on non-zero
    /// worker ranks (which receive encoded embeddings from rank 0); skip draft
    /// stages unless requested (`ATLAS_DSV41_DRAFT`); skip layers past a debug
    /// cut (`ATLAS_DSV41_DEBUG_LAYERS`).
    fn dead_namespaces(&self, config: &ModelConfig) -> Vec<String> {
        let mut dead: Vec<String> = Vec::new();
        let is_worker = config.ep_rank > 0 || config.tp_rank > 0;
        if is_worker || config.vision.as_ref().is_none_or(|v| !v.is_deepseek_v41()) {
            dead.extend(["vision.", "aligner.", "image_"].map(String::from));
        }
        if !crate::layers::deepseek_v41::draft_seq::requested() {
            dead.push("mtp.".to_string());
        }
        dead.extend((config.num_hidden_layers..128).map(|layer| format!("layers.{layer}.")));
        dead
    }

    fn load_vision_encoder(
        &self,
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<Option<crate::layers::VisionTower>> {
        if config.vision.as_ref().is_none_or(|v| !v.is_deepseek_v41()) {
            return Ok(None);
        }
        let is_worker = config.ep_rank > 0 || config.tp_rank > 0;
        let tower = if is_worker {
            crate::deepseek_v41_vision::DeepseekV41VisionTower::new_recv_only(config, gpu)?
        } else {
            crate::deepseek_v41_vision::DeepseekV41VisionTower::new(store, config, gpu)?
        };
        Ok(Some(crate::layers::VisionTower::DeepseekV41(Box::new(
            tower,
        ))))
    }

    /// The layers keep their attention cache themselves, per sequence
    /// (`layers::deepseek_v41::SeqState`, budgeted via `aux_bytes_per_token`),
    /// and nothing reads the paged pool's device buffers, so every layer takes
    /// `(0, 0)` and skips unused K/V device allocations while keeping full
    /// logical block bookkeeping.
    fn kv_layer_dims(&self, config: &ModelConfig) -> Vec<(usize, usize)> {
        vec![(0, 0); config.num_hidden_layers]
    }

    fn load_embedding(
        &self,
        store: &WeightStore,
        _config: &ModelConfig,
        _gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        dense(store, "embed.weight")
    }

    fn load_final_norm(
        &self,
        store: &WeightStore,
        _config: &ModelConfig,
        gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        // The release's norm weights are the scale itself, and the model
        // applies them with `rms_norm_vanilla`.
        dense_auto(store, "norm.weight", gpu)
    }

    fn load_lm_head(
        &self,
        store: &WeightStore,
        _config: &ModelConfig,
        _gpu: &dyn GpuBackend,
    ) -> Result<DenseWeight> {
        dense(store, "head.weight")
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
