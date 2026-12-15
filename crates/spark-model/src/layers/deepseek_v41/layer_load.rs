// SPDX-License-Identifier: AGPL-3.0-only

//! Layer construction for DeepSeek-V4.1 (`load_layers`).

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::GpuBackend;
use spark_runtime::weights::WeightStore;

use super::super::block::{Block, BlockKernels, Candidates, Handoff, Scratch, Shape, Shared};
use super::super::draft_seq;
use super::super::engram::{Engram, EngramWeights, held_columns};
use super::super::engram_table::{EngramHash, EngramTable, Prefetcher};
use super::super::gemm::{GemmWeights, gemms};
use super::super::parts::Held;
use super::super::shape::{batch_rows, ladder};
use super::super::tail;
use super::super::weights::BlockWeights;
use super::{Ahead, Layer, Lookup, Target};
use crate::layer::TransformerLayer;

/// Every layer of the model, from either release (FP8+MXFP4) or EXL3 weights.
pub fn load_layers(
    store: &WeightStore,
    config: &ModelConfig,
    gpu: &dyn GpuBackend,
) -> Result<Vec<Box<dyn TransformerLayer>>> {
    let shape = Shape::from_config(config)?;
    let layers = config.num_hidden_layers;
    let held = Held::of_rank(config.ep_rank, config.ep_world_size.max(1))?;
    let stream = gpu.default_stream();
    let positions = match config.max_seq_len {
        0 => config.max_position_embeddings,
        served => served.min(config.max_position_embeddings),
    };
    let scratch = Scratch::alloc_rows(gpu, &shape, positions, batch_rows(), held)?;
    let shared = Shared {
        shape,
        held,
        kernels: BlockKernels::load(gpu)?,
        scratch: Arc::new(scratch),
        handoff: Arc::new(std::sync::Mutex::new(Handoff::default())),
    };
    ensure!(
        config.window_rope_theta > 0.0 && config.rope_theta > 0.0,
        "deepseek_v41: no rotary bases"
    );
    let window = ladder(gpu, config, shape.rope, 0, config.window_rope_theta)?;
    let compressed = ladder(
        gpu,
        config,
        shape.rope,
        config.yarn_original_max_position_embeddings,
        config.rope_theta,
    )?;
    let targets: &[usize] = match draft_seq::requested() {
        true => &config.dspark_target_layer_ids,
        false => &[],
    };
    let mean = match targets {
        [] => None,
        _ => Some((
            gpu.kernel("dsv41_draft", "dsv41_stream_mean")?,
            gpu.kernel("dsv41_draft", "dsv41_stream_mean_ring")?,
        )),
    };
    let geometry = config.deepseek_v41_engram(config.engram_pad_id)?;
    let ced_split = tail::ced_enabled()
        .then_some(config.candidate_source_layer_id)
        .flatten();
    tracing::info!(
        "DeepSeek-V4.1: {layers} layers, parts {:?} of every wide projection, key sources {:?}, index sources {:?}, Engram at {:?}, CED split {:?}",
        held.range(),
        config.kv_source_layer_ids,
        config.index_source_layer_ids,
        config.engram_layer_ids,
        ced_split
    );
    let mut tables: Vec<Arc<EngramTable>> = Vec::new();
    if let Some(geometry) = &geometry {
        for (index, &layer) in config.engram_layer_ids.iter().enumerate() {
            tables.push(Arc::new(EngramTable::open(
                store,
                gpu,
                layer,
                EngramHash::new(geometry, index),
                geometry.num_embeddings[index],
            )?));
        }
    }
    let token_map = || {
        config
            .engram_token_map
            .clone()
            .context("deepseek_v41: the Engram token map was not derived from the tokenizer")
    };
    let per_row: Vec<usize> = config
        .kv_source_layer_ids
        .iter()
        .chain(&config.engram_layer_ids)
        .copied()
        .collect();
    let mut out: Vec<Box<dyn TransformerLayer>> = Vec::with_capacity(layers);
    for layer in 0..layers {
        let ratio = config.compress_ratios.get(layer).copied().unwrap_or(0);
        let compresses = match config.kv_source_layer_ids.contains(&layer) {
            true => ratio,
            false => 0,
        };
        let index_source = config.index_source_layer_ids.contains(&layer);
        let candidates = match config.candidate_source_layer_id {
            Some(source) if source == layer => Candidates::Source,
            Some(source) if index_source && source < layer => Candidates::Reader,
            _ => Candidates::None,
        };
        let layer_tail = tail::ced_rows_of_layer(layer, layers, &per_row, ced_split);
        let ced_kv = ced_split == Some(layer);
        let owns = layer_tail.is_none()
            && tail::ced_rows_of_layer(layers - 1, layers, &per_row, ced_split).is_some();
        let weights = BlockWeights::load(
            store,
            gpu,
            &shared.kernels.parts,
            &shape,
            layer,
            compresses,
            index_source,
            held,
            owns && gemms(),
            true,
            stream,
        )
        .with_context(|| format!("layer {layer}"))?;
        let gemm = match gemms() {
            false => None,
            true => Some(
                GemmWeights::load(gpu, &shape, &weights, held, stream)
                    .with_context(|| format!("layer {layer}: GEMM operands"))?,
            ),
        };
        let block = Block {
            index: layer,
            ratio,
            candidates,
            freqs: if ratio == 0 { window } else { compressed },
            weights,
            tensor_cores: gemm.is_some(),
            gemm,
            shared: shared.clone(),
        };
        let lookup = match config
            .engram_layer_ids
            .iter()
            .position(|&l| l == layer)
            .filter(|&index| index < tables.len())
        {
            Some(index) => {
                let weights = EngramWeights::load(store, gpu, layer, &shape, held, stream)?;
                let table = tables[index].clone();
                ensure!(
                    table.hash.columns() == weights.columns,
                    "layer {layer}: Engram hashes {} rows a token and projects {}",
                    table.hash.columns(),
                    weights.columns
                );
                Some(Lookup {
                    engram: Engram::new(gpu, shared.kernels, &shape, held, weights)?,
                    table,
                    token_map: token_map()?,
                })
            }
            None => None,
        };
        let ahead = match (layer, tables.first()) {
            (0, Some(table)) => Some(Ahead {
                columns: held_columns(table.hash.columns(), held),
                tables: tables.clone(),
                prefetcher: Prefetcher::start()?,
                token_map: token_map()?,
            }),
            _ => None,
        };
        out.push(Box::new(Layer {
            block,
            lookup,
            ahead,
            compresses,
            first: layer == 0,
            last: layer + 1 == layers,
            tail: layer_tail,
            ced_kv,
            owns,
            replicates: layer_tail.is_some()
                && layer > 0
                && tail::ced_rows_of_layer(layer - 1, layers, &per_row, ced_split).is_none(),
            target: targets.iter().position(|&l| l == layer).zip(mean).map(
                |(index, (mean, mean_ring))| Target {
                    index,
                    of: targets.len(),
                    stages: config.num_mtp_modules,
                    mean,
                    mean_ring,
                },
            ),
        }));
    }
    Ok(out)
}
