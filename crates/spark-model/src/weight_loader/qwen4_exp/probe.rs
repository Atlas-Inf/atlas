// SPDX-License-Identifier: AGPL-3.0-only

//! Pre-flight namespace audit for `qwen4_exp`.
//!
//! Runs BEFORE any upload and reports what the store actually holds, grouped
//! the way `bench/qwen4_exp/ns_audit.py` groups it. The point is that a
//! missing family should be named at load time — a loader that silently skips
//! one produces a model that runs and is wrong, which on this codebase has
//! repeatedly cost more time than a hard failure would have.

use anyhow::{Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::weights::WeightStore;

/// What the store holds, per family the loader cares about.
#[derive(Debug, Default, Clone, Copy)]
pub struct NamespaceReport {
    pub layers: usize,
    pub gdn_layers: usize,
    pub attn_layers: usize,
    pub expert_tensors: usize,
    /// Layers with the dense `mlp.gate_proj` projection (the `num_experts == 0`
    /// arm; a MoE layer never carries it).
    pub dense_tensors: usize,
    /// `config.num_experts`, kept for `ensure_loadable` to pick its FFN kind.
    pub num_experts: usize,
    /// First layer lacking the declared FFN kind (`usize::MAX` when none).
    pub ffn_missing_at: usize,
    pub hc_tensors: usize,
    pub indexer_tensors: usize,
    pub ple_shards: usize,
    pub vision_tensors: usize,
    pub has_embed: bool,
    pub has_lm_head: bool,
    /// Per-layer norms, which this architecture should NOT have.
    pub stray_layer_norms: usize,
}

/// A projection is present in the dense/NVFP4 layout (`.weight`), the compressed-tensors
/// one (`.weight_packed`), or the EXL3 one (`.trellis`).
fn has_linear(store: &WeightStore, stem: &str) -> bool {
    store.contains(&format!("{stem}.weight"))
        || store.contains(&format!("{stem}.weight_packed"))
        || store.contains(&format!("{stem}.trellis"))
}

/// The n-gram tables are deferred (served from NVMe), which `contains` does not see.
fn has_table(store: &WeightStore, name: &str) -> bool {
    store.contains(name) || store.deferred(name).is_some()
}

pub fn audit_namespace(store: &WeightStore, config: &ModelConfig) -> NamespaceReport {
    let mut r = NamespaceReport {
        layers: config.num_hidden_layers,
        num_experts: config.num_experts,
        ffn_missing_at: usize::MAX,
        ..Default::default()
    };
    let pfx = if config.weight_prefix.is_empty() {
        "model".to_string()
    } else {
        config.weight_prefix.clone()
    };
    r.has_embed = store.contains(&format!("{pfx}.embed_tokens.weight"));
    r.has_lm_head = has_linear(store, "lm_head");

    // Under EP a rank holds only its own experts, so probe its first one.
    let first_expert = config.local_expert_range().0;
    for i in 0..config.num_hidden_layers {
        let lp = config.layer_prefix(i);
        if has_linear(store, &format!("{lp}.linear_attn.in_proj_qkv")) {
            r.gdn_layers += 1;
        }
        if has_linear(store, &format!("{lp}.self_attn.q_proj")) {
            r.attn_layers += 1;
        }
        if has_linear(store, &format!("{lp}.self_attn.indexer.index_qk_proj")) {
            r.indexer_tensors += 1;
        }
        if store.contains(&format!("{lp}.attn_hyper_connection.hc_norm.weight")) {
            r.hc_tensors += 1;
        }
        if store.contains(&format!("{lp}.mlp_hyper_connection.hc_norm.weight")) {
            r.hc_tensors += 1;
        }
        let has_routed = has_linear(store, &format!("{lp}.mlp.experts.{first_expert}.gate_proj"));
        if has_routed {
            r.expert_tensors += 1;
        }
        let has_dense = has_linear(store, &format!("{lp}.mlp.gate_proj"));
        if has_dense {
            r.dense_tensors += 1;
        }
        let declared_ok = if config.num_experts > 0 {
            has_routed
        } else {
            has_dense
        };
        if !declared_ok && r.ffn_missing_at == usize::MAX {
            r.ffn_missing_at = i;
        }
        if store.contains(&format!("{lp}.input_layernorm.weight"))
            || store.contains(&format!("{lp}.post_attention_layernorm.weight"))
        {
            r.stray_layer_norms += 1;
        }
    }

    for &l in &config.ple_layer_ids {
        let lp = config.layer_prefix(l);
        let base = format!("{lp}.ple.ple_embedding.ngram_embedding");
        let parts = if config.split_ngram_parts > 0 {
            config.split_ngram_parts
        } else {
            0
        };
        let before = r.ple_shards;
        for s in 0..parts {
            if has_table(store, &format!("{base}.shard_{s}.weight"))
                || has_table(store, &format!("{base}.shard_{s}.trellis"))
            {
                r.ple_shards += 1;
            }
        }
        // EXL3 ships the whole table as one deferred `.trellis` tensor: count it as all shards present.
        if r.ple_shards == before && has_table(store, &format!("{base}.trellis")) {
            r.ple_shards += parts;
        }
    }

    for b in 0..64usize {
        if store.contains(&format!("model.visual.blocks.{b}.attn.qkv.weight"))
            || has_linear(store, &format!("model.visual.blocks.{b}.attn.q_proj"))
        {
            r.vision_tensors += 1;
        }
    }
    r
}

impl NamespaceReport {
    pub fn log(&self) {
        tracing::info!(
            "qwen4_exp namespace: {}/{} GDN + {} full-attention layers, \
             {} MoE blocks, {} hc blocks, {} indexers, {} PLE shards, \
             {} ViT blocks, embed={} lm_head={}",
            self.gdn_layers,
            self.layers,
            self.attn_layers,
            self.expert_tensors,
            self.hc_tensors,
            self.indexer_tensors,
            self.ple_shards,
            self.vision_tensors,
            self.has_embed,
            self.has_lm_head,
        );
        if self.stray_layer_norms == 0 {
            tracing::info!(
                "qwen4_exp: no per-layer input/post-attention norms, as expected — \
                 this architecture keeps normalization inside the \
                 hyper-connection blocks"
            );
        }
    }

    /// Refuse before uploading ~75 GB if the store is not what we think.
    pub fn ensure_loadable(&self) -> Result<()> {
        ensure!(
            self.has_embed && self.has_lm_head,
            "qwen4_exp: embed_tokens={} lm_head={} — checkpoint is not the \
             expected multimodal layout (is `weight_prefix` set to \
             `model.language_model`?)",
            self.has_embed,
            self.has_lm_head,
        );
        ensure!(
            self.gdn_layers + self.attn_layers == self.layers,
            "qwen4_exp: {} GDN + {} full-attention = {} but the config declares \
             {} layers — every layer must resolve to exactly one mixer",
            self.gdn_layers,
            self.attn_layers,
            self.gdn_layers + self.attn_layers,
            self.layers,
        );
        if self.num_experts > 0 {
            ensure!(
                self.expert_tensors == self.layers,
                "qwen4_exp: {} of {} layers have routed experts — a layer whose \
                 experts silently fail to resolve would route into nothing \
                 (first missing: layer {})",
                self.expert_tensors,
                self.layers,
                self.ffn_missing_at,
            );
        } else {
            ensure!(
                self.dense_tensors == self.layers,
                "qwen4_exp: {} of {} layers have the dense FFN (mlp.gate/\
                 up/down_proj) the config declares with num_experts=0 — a layer \
                 missing it would resolve to nothing (first missing: layer {})",
                self.dense_tensors,
                self.layers,
                self.ffn_missing_at,
            );
        }
        // A stray norm means the architecture is NOT what this loader assumes
        // and the mHC reading is wrong. Better to stop than to load 75 GB
        // against a mistaken model of the model.
        ensure!(
            self.stray_layer_norms == 0,
            "qwen4_exp: {} layer(s) carry input/post-attention norms, which \
             this architecture should not have — normalization is supposed to \
             live inside the hyper-connection blocks. The mHC reading of this \
             checkpoint is wrong; refusing rather than loading on a bad premise",
            self.stray_layer_norms,
        );
        Ok(())
    }
}

#[cfg(test)]
#[path = "probe_tests.rs"]
mod tests;
