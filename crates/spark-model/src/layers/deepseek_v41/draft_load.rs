// SPDX-License-Identifier: AGPL-3.0-only

//! A rank's part of the draft head from a checkpoint (`draft.rs`).

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::weights::{WeightDtype, WeightStore};

use super::super::block::{Block, BlockKernels, Candidates, Handoff, Scratch, Shape, Shared};
use super::super::cache_recipe::WINDOW;
use super::super::draft_ops::{DraftKernels, Markov};
use super::super::l3;
use super::super::ops::HEAD_DIM;
use super::super::parts::{Held, PARTS};
use super::super::seen::Seen;
use super::super::shape::ladder;
use super::super::weights::{BlockWeights, Parted, Slice, fp8_held, row_part, tensor};
use super::{BLOCK_ROOM, Buffers, Draft, MAX_BATCH, WORD};
use crate::layers::ops::mxfp8_quantize;
use crate::weight_map::Mxfp8Weight;

impl Draft {
    /// This rank's part of the draft head, from `store`. `embed` and `head`
    /// are the model's own.
    pub fn load(
        store: &WeightStore,
        config: &ModelConfig,
        gpu: &dyn GpuBackend,
        embed: DevicePtr,
        head: DevicePtr,
    ) -> Result<Self> {
        let main = Shape::from_config(config)?;
        let shape = Shape {
            experts: match config.dspark_n_routed_experts {
                0 => main.experts,
                experts => experts,
            },
            top_k: match config.dspark_num_experts_per_tok {
                0 => main.top_k,
                top_k => top_k,
            },
            ..main
        };
        let (stages, rows, targets) = (
            config.num_mtp_modules,
            config.dspark_block_size,
            config.dspark_target_layer_ids.len(),
        );
        let (hidden, vocab) = (shape.hidden, config.vocab_size);
        ensure!(
            stages > 0 && (1..=BLOCK_ROOM).contains(&rows) && targets > 0,
            "deepseek_v41: a draft head of {stages} stages, blocks of {rows} and {targets} target layers"
        );
        ensure!(
            vocab.is_multiple_of(PARTS) && hidden.is_multiple_of(PARTS * 32),
            "deepseek_v41: a head of [{vocab}, {hidden}] does not split in {PARTS} parts"
        );
        let held = Held::of_rank(config.ep_rank, config.ep_world_size.max(1))?;
        let stream = gpu.default_stream();
        let kernels = BlockKernels::load(gpu)?;
        let positions = match config.max_seq_len {
            0 => config.max_position_embeddings,
            served => served.min(config.max_position_embeddings),
        };
        let shared = Shared {
            shape,
            held,
            kernels,
            scratch: Arc::new(Scratch::alloc_rows(
                gpu,
                &shape,
                positions + BLOCK_ROOM,
                BLOCK_ROOM,
                held,
            )?),
            handoff: Arc::new(std::sync::Mutex::new(Handoff::default())),
        };
        // A stage attends over a window only, which is not YaRN-scaled.
        let freqs = ladder(gpu, config, shape.rope, 0, config.window_rope_theta)?;
        let blocks = (0..stages)
            .map(|stage| {
                let name = format!("mtp.{stage}");
                let weights = BlockWeights::load_named(
                    store,
                    gpu,
                    &kernels.parts,
                    &shape,
                    &name,
                    0,
                    false,
                    held,
                    false,
                    true,
                    stream,
                )
                .with_context(|| name.clone())?;
                Ok(Block {
                    index: config.num_hidden_layers + stage,
                    ratio: 0,
                    candidates: Candidates::None,
                    freqs,
                    weights,
                    gemm: None,
                    // A draft is checked, not kept: the fast form.
                    tensor_cores: true,
                    shared: shared.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let main_proj = fp8_held(store, gpu, "mtp.0.main_proj", held)?;
        ensure!(
            main_proj.n == hidden && main_proj.k == targets * hidden,
            "mtp.0.main_proj [{}, {}]",
            main_proj.n,
            main_proj.k
        );
        let mut main_proj_l1: Parted = [None; PARTS];
        let part_h = hidden / PARTS;
        let wide = targets * hidden;
        if l3::enabled() && part_h.is_multiple_of(8) && wide.is_multiple_of(64) {
            for part in held.range() {
                main_proj_l1[part] = Some(l3::alloc_l1_fp8(
                    gpu,
                    &kernels.l3,
                    row_part(&main_proj, part),
                    part_h,
                    wide,
                    stream,
                )?);
            }
            gpu.synchronize(stream)?;
        }
        let last = format!("mtp.{}", stages - 1);
        // The Markov head, whole on every rank: a rank reads its part of
        // the vocabulary's rows of `head`, and any token's of `embed`.
        let markov = {
            let rank = config.dspark_markov_rank;
            let table = |name: &str| -> Result<DevicePtr> {
                let name = format!("{last}.markov_head.{name}.weight");
                ensure!(
                    store.get(&name)?.num_elements() == vocab * rank,
                    "{name}: not [{vocab}, {rank}]"
                );
                tensor(store, &name, WeightDtype::BF16)
            };
            // What `dsv41_markov_round` takes: a lane reads eight values.
            ensure!(
                (1..=256).contains(&rank) && rank.is_multiple_of(8),
                "deepseek_v41: a Markov head of rank {rank}"
            );
            Markov {
                embed: table("embed")?,
                head: table("head")?,
                vocab,
                rank,
            }
        };
        let bf16 = |values: usize| gpu.alloc(values * 2);
        let copies = shape.hc.copies;
        let max_rows = MAX_BATCH * rows;
        let (draft_b, conf_b) = Buffers::read_layout(max_rows);
        let read = Seen::alloc(gpu, draft_b + conf_b)?;
        let buffers = Buffers {
            word: Seen::alloc(gpu, WORD)?,
            step_token: gpu.alloc(4)?,
            batch_tokens: gpu.alloc(MAX_BATCH * 4)?,
            batch_idx_meta: gpu.alloc(MAX_BATCH * 8)?,
            means: bf16(WINDOW * targets * hidden)?,
            means_q: gpu.alloc(l3::L3_DECODE_MAX_M * wide)?,
            means_sf: gpu.alloc(l3::L3_DECODE_MAX_M * (wide / 32))?,
            projected: bf16(WINDOW * hidden)?,
            main: bf16(WINDOW * hidden)?,
            main_normed: bf16(WINDOW * hidden)?,
            keys: bf16(WINDOW * HEAD_DIM)?,
            keys_normed: bf16(WINDOW * HEAD_DIM)?,
            recv: bf16(WINDOW * hidden)?,
            embeds: bf16(max_rows * hidden)?,
            streams: bf16(max_rows * copies * hidden)?,
            pre: gpu.alloc(max_rows * copies * 4)?,
            x: bf16(max_rows * hidden)?,
            normed: bf16(max_rows * hidden)?,
            logits: gpu.alloc(held.count * max_rows * vocab / PARTS * 4)?,
            found: gpu.alloc(held.count * MAX_BATCH * markov.bytes())?,
            winners: gpu.alloc(max_rows * PARTS * 8)?,
            drafts: read.at,
            conf: read.at.offset(draft_b),
            read,
        };
        // Pre-fill noise token embeddings in rows 1..rows of every batch slot once at load.
        let noise_src = embed.offset(config.dspark_noise_token_id as usize * hidden * 2);
        for slot in 0..MAX_BATCH {
            for row in 1..rows {
                gpu.copy_d2d(
                    noise_src,
                    buffers.embeds.offset((slot * rows + row) * hidden * 2),
                    hidden * 2,
                )?;
            }
        }
        let own = DraftKernels::load(gpu)?;
        let conf_name = format!("{last}.confidence_head.proj.weight");
        let conf_w = match config.ep_rank {
            0 => {
                let src = tensor(store, &conf_name, WeightDtype::BF16)?;
                let bytes = (hidden + markov.rank) * 2;
                let dst = gpu.alloc(bytes)?;
                gpu.copy_d2d(src, dst, bytes)?;
                store.reclaim(gpu, &conf_name)?;
                Some(dst)
            }
            _ => None,
        };
        let (first_h, rows_h) = (held.first * vocab / PARTS, held.count * vocab / PARTS);
        let bf16_head = head.offset(first_h * hidden * 2);
        let quantize = gpu.kernel("mxfp8_gemv", "mxfp8_quantize_bf16")?;
        let head_fp8 = {
            let fp8 = Mxfp8Weight::alloc(gpu, rows_h, hidden)?;
            mxfp8_quantize(
                gpu, quantize, bf16_head, fp8.data, fp8.scales, rows_h, hidden, stream,
            )?;
            gpu.synchronize(stream)?;
            fp8
        };
        let markov_head_fp8 = if markov.rank.is_multiple_of(32) {
            let fp8 = Mxfp8Weight::alloc(gpu, rows_h, markov.rank)?;
            let src = markov.head.offset(first_h * markov.rank * 2);
            mxfp8_quantize(
                gpu,
                quantize,
                src,
                fp8.data,
                fp8.scales,
                rows_h,
                markov.rank,
                stream,
            )?;
            gpu.synchronize(stream)?;
            Some(fp8)
        } else {
            None
        };
        let head_fp4_l3 =
            if l3::enabled() && (vocab / PARTS).is_multiple_of(16) && hidden.is_multiple_of(64) {
                let data = gpu.alloc(rows_h * hidden / 2)?;
                let scales = gpu.alloc(rows_h * hidden / 32)?;
                super::super::draft_ops::quantize_fp4_l3(
                    gpu, &own, bf16_head, data, scales, rows_h, hidden, stream,
                )?;
                gpu.synchronize(stream)?;
                Some(Slice { data, scales })
            } else {
                None
            };
        Ok(Self {
            shape,
            held,
            kernels,
            own,
            stages: blocks,
            main_proj,
            main_proj_l1,
            main_norm: tensor(store, "mtp.0.main_norm.weight", WeightDtype::BF16)?,
            norm: tensor(store, &format!("{last}.norm.weight"), WeightDtype::BF16)?,
            embed,
            head: head_fp8,
            head_fp4_l3,
            conf_w,
            markov,
            markov_head_fp8,
            rows,
            targets,
            buffers,
            graphs: crate::model::verify_pieces::Pieces::new(
                "dsv41_draft",
                "(seq, rows)",
                32,
                true,
            ),
        })
    }
}
