// SPDX-License-Identifier: AGPL-3.0-only

//! Layer construction for DeepSeek-V4.1 (`load_layers`).

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::WeightStore;

use super::super::block::{Block, BlockKernels, Candidates, Handoff, Scratch, Shape, Shared};
use super::super::draft_seq;
use super::super::engram::{Engram, EngramBufs, EngramWeights, held_columns};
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
    let mut handoff = Handoff::default();
    if gemms() && !config.index_source_layer_ids.is_empty() && shape.index_topk > 0 {
        handoff.table(gpu, batch_rows(), shape.index_topk, stream)?;
    }
    if gemms() && config.candidate_source_layer_id.is_some() && shape.candidate_block_size > 0 {
        let cols = scratch.max_groups.div_ceil(shape.candidate_block_size);
        let flag_rows = batch_rows().min(super::super::cache_recipe::WINDOW);
        handoff.flags(gpu, flag_rows, cols, stream)?;
    }
    let shared = Shared {
        shape,
        held,
        kernels: BlockKernels::load(gpu)?,
        scratch: Arc::new(scratch),
        handoff: Arc::new(std::sync::Mutex::new(handoff)),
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
            let hash = EngramHash::new(geometry, index);
            let cols = held_columns(hash.columns(), held);
            tables.push(Arc::new(EngramTable::open(
                store,
                gpu,
                layer,
                hash,
                geometry.num_embeddings[index],
                cols,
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
    let mut built: Vec<Layer> = Vec::with_capacity(layers);
    // Engram layers run sequentially (never concurrently); share one 236 MiB
    // scratch set across all Engram layers instead of allocating per layer.
    let mut engram_bufs: Option<EngramBufs> = None;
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
        let wo_b_whole =
            owns && gemms() && (!held.is_three() || !super::super::cqsp64::disabled_by_env());
        let weights = BlockWeights::load(
            store,
            gpu,
            &shared.kernels.parts,
            &shape,
            layer,
            compresses,
            index_source,
            held,
            wo_b_whole,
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
            attn_l2pf: [(DevicePtr::NULL, 0); 4],
            ffn_l2pf: [(DevicePtr::NULL, 0); 4],
            next_l2pf: [(DevicePtr::NULL, 0); 4],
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
                let bufs = match engram_bufs {
                    Some(b) => b,
                    None => {
                        let b = Engram::alloc_bufs(gpu, held, &weights)?;
                        engram_bufs = Some(b);
                        b
                    }
                };
                Some(Lookup {
                    engram: Engram::new_with_bufs(shared.kernels, &shape, held, weights, bufs),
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
        built.push(Layer {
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
            state_pool: std::sync::Mutex::new(Vec::new()),
        });
    }
    let part = held.first;
    let part_heads = held.heads_range(shape.heads, shape.o_groups, part).len();
    let part_groups = held.group_range(shape.o_groups, part).len();
    let woa_bytes =
        part_groups * shape.o_rank * (shape.heads / shape.o_groups * super::super::ops::HEAD_DIM);
    let wob_bytes = shape.hidden * part_groups * shape.o_rank;
    let gate_bytes = shape.experts * shape.hidden * 2;
    let sh_bytes = held.part_even(shape.inter) * shape.hidden;
    for l in &mut built {
        if let Some(l1) = l.block.weights.l1.as_ref() {
            let opt = |s: Option<super::super::weights::Slice>, n| {
                s.map_or((DevicePtr::NULL, 0), |w| (w.data, n))
            };
            let eff_heads = if held.is_three() && held.first > 0 {
                part_heads.saturating_sub(l1.wq_b_qtail_heads)
            } else {
                part_heads
            };
            let eff_wqb = eff_heads * super::super::ops::HEAD_DIM * shape.q_rank;
            let qtail_pf = l1.wq_b_qtail.map_or((DevicePtr::NULL, 0), |[r1, _]| {
                (
                    r1.data,
                    l1.wq_b_qtail_heads * super::super::ops::HEAD_DIM * shape.q_rank,
                )
            });
            l.block.attn_l2pf = [
                opt(l1.wq_b[part], eff_wqb),
                opt(l1.wo_a[part], woa_bytes),
                opt(l1.wo_b_columns[part], wob_bytes),
                qtail_pf,
            ];
            let gate = l1.gate_l2.unwrap_or(l.block.weights.moe.gate);
            let [s1, s3, s2] = l1.shared[part].map_or([(DevicePtr::NULL, 0); 3], |sh| {
                [
                    (sh[0].data, sh_bytes),
                    (sh[1].data, sh_bytes),
                    (sh[2].data, sh_bytes),
                ]
            });
            l.block.ffn_l2pf = [(gate, gate_bytes), s1, s3, s2];
        }
    }
    for i in 0..built.len().saturating_sub(1) {
        let next = built[i + 1].block.weights.l1.as_ref().map(|l1| {
            let wqa_bytes = l1.wq_a_rows * shape.hidden;
            let wkv_bytes = l1.wkv_rows * shape.hidden;
            let eff_heads = if held.is_three() && held.first > 0 {
                part_heads.saturating_sub(l1.wq_b_qtail_heads)
            } else {
                part_heads
            };
            let eff_wqb = eff_heads * super::super::ops::HEAD_DIM * shape.q_rank;
            let wqb = l1.wq_b[part].map_or((DevicePtr::NULL, 0), |w| (w.data, eff_wqb));
            let qtail_pf = l1.wq_b_qtail.map_or((DevicePtr::NULL, 0), |[r1, _]| {
                (
                    r1.data,
                    l1.wq_b_qtail_heads * super::super::ops::HEAD_DIM * shape.q_rank,
                )
            });
            [
                (l1.wq_a.data, wqa_bytes),
                (l1.wkv.data, wkv_bytes),
                wqb,
                qtail_pf,
            ]
        });
        if let Some(ranges) = next {
            built[i].block.next_l2pf = ranges;
        }
    }
    Ok(built
        .into_iter()
        .map(|l| Box::new(l) as Box<dyn TransformerLayer>)
        .collect())
}
