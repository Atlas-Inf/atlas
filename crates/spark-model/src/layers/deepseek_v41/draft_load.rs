// SPDX-License-Identifier: AGPL-3.0-only

//! A rank's part of the draft head from a checkpoint (`draft.rs`).

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use atlas_core::config::ModelConfig;
use spark_runtime::gpu::{DevicePtr, GpuBackend};
use spark_runtime::kernel_args::KernelLaunch;
use spark_runtime::weights::{WeightDtype, WeightStore};

use super::super::block::{Block, BlockKernels, Candidates, Handoff, Scratch, Shape, Shared};
use super::super::cache_recipe::WINDOW;
use super::super::draft_ops::{DraftKernels, Markov};
use super::super::gemm::{self, GemmWeights};
use super::super::head::HeadFp6;
use super::super::l3;
use super::super::ops::HEAD_DIM;
use super::super::parts::{Held, PARTS};
use super::super::seen::Seen;
use super::super::shape::ladder;
use super::super::weights::{BlockWeights, Parted, Slice, fp8_held_range, tensor};
use super::{BLOCK_ROOM, Buffers, Draft, MAX_BATCH, MAX_BATCH_WIDE_ROWS, MAX_SINGLE_ROWS, WORD};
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
        let held = Held::of_rank(config.ep_rank, config.ep_world_size.max(1))?;
        ensure!(
            held.range()
                .all(|p| held.vocab_range(vocab, p).len().is_multiple_of(16))
                && hidden.is_multiple_of(PARTS * 32),
            "deepseek_v41: a head of [{vocab}, {hidden}] does not split in {} parts",
            held.total
        );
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
            scratch: Arc::new(Scratch::alloc_draft(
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
                let gemm = gemm::gemms()
                    .then(|| GemmWeights::load(gpu, &shape, &weights, held, stream))
                    .transpose()?;
                Ok(Block {
                    index: config.num_hidden_layers + stage,
                    ratio: 0,
                    candidates: Candidates::None,
                    freqs,
                    weights,
                    gemm,
                    // A draft is checked, not kept: the fast form.
                    tensor_cores: true,
                    shared: shared.clone(),
                    attn_l2pf: [(DevicePtr::NULL, 0); 4],
                    ffn_l2pf: [(DevicePtr::NULL, 0); 4],
                    next_l2pf: [(DevicePtr::NULL, 0); 4],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let main_held = held.held_padded_row_range(hidden, 16);
        let main_proj = fp8_held_range(store, gpu, "mtp.0.main_proj", main_held)?;
        ensure!(
            main_proj.n == hidden && main_proj.k == targets * hidden,
            "mtp.0.main_proj [{}, {}]",
            main_proj.n,
            main_proj.k
        );
        let mut main_proj_l1: Parted = [None; PARTS];
        let wide = targets * hidden;
        if l3::enabled()
            && held
                .range()
                .all(|p| held.padded_row_range(hidden, 16, p).len().is_multiple_of(8))
            && wide.is_multiple_of(64)
        {
            for part in held.range() {
                let r = held.padded_row_range(hidden, 16, part);
                main_proj_l1[part] = Some(l3::alloc_l1_fp8(
                    gpu,
                    &kernels.l3,
                    main_proj.rows_from(r.start),
                    r.len(),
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
        let max_rows = (MAX_BATCH * rows)
            .max(MAX_BATCH * MAX_BATCH_WIDE_ROWS)
            .max(MAX_SINGLE_ROWS);
        let v_range = held.held_vocab_range(vocab);
        let (first_h, rows_h) = (v_range.start, v_range.len());
        let max_cands = markov.candidates_for(markov.max_share(held));
        let max_m_bytes = max_cands * 8;
        let projected_width = held.total * held.padded_row_stride(hidden, 16);
        let (draft_b, conf_b) = Buffers::read_layout(max_rows);
        let read = Seen::alloc(gpu, draft_b + conf_b)?;
        let buffers = Buffers {
            word: Seen::alloc(gpu, WORD)?,
            step_token: gpu.alloc(4)?,
            batch_tokens: gpu.alloc(MAX_BATCH * 4)?,
            batch_idx_meta: gpu.alloc(MAX_BATCH * 8)?,
            means: bf16(WINDOW * targets * hidden)?,
            means_q: gpu.alloc(WINDOW * wide)?,
            means_sf: gpu.alloc(WINDOW * (wide / 32))?,
            projected: bf16(WINDOW * projected_width)?,
            main: bf16(WINDOW * hidden)?,
            main_normed: bf16(WINDOW * hidden)?,
            keys: bf16(WINDOW * HEAD_DIM)?,
            keys_normed: bf16(WINDOW * HEAD_DIM)?,
            recv: bf16(WINDOW * projected_width)?,
            embeds: bf16(max_rows * hidden)?,
            embeds_batch7: bf16(MAX_BATCH * MAX_BATCH_WIDE_ROWS * hidden)?,
            embeds_single: bf16(MAX_SINGLE_ROWS * hidden)?,
            streams: bf16(max_rows * copies * hidden)?,
            pre: gpu.alloc(max_rows * copies * 4)?,
            x: bf16(max_rows * hidden)?,
            normed: bf16(max_rows * hidden)?,
            logits: gpu.alloc(rows_h * max_rows * 4)?,
            found: gpu.alloc(held.count * MAX_BATCH * max_m_bytes)?,
            winners: gpu.alloc(max_rows * PARTS * 8)?,
            drafts: read.at,
            conf: read.at.offset(draft_b),
            tree_found: gpu.alloc(
                held.count
                    * super::super::draft_tree_dsv41::TREE_MAX_PARENTS
                    * max_cands
                    * super::super::draft_tree_dsv41::TREE_REC_BYTES,
            )?,
            tree_winners: Seen::alloc(
                gpu,
                PARTS
                    * super::super::draft_tree_dsv41::TREE_MAX_PARENTS
                    * super::super::draft_tree_dsv41::TREE_REC_BYTES,
            )?,
            tree_parents: gpu.alloc(super::super::draft_tree_dsv41::TREE_MAX_PARENTS * 4)?,
            read,
        };
        // Pre-fill noise token embeddings in rows 1..rows of every batch slot and 1..MAX_SINGLE_ROWS.
        let noise_src = embed.offset(config.dspark_noise_token_id as usize * hidden * 2);
        for slot in 0..MAX_BATCH {
            for row in 1..rows {
                gpu.copy_d2d(
                    noise_src,
                    buffers.embeds.offset((slot * rows + row) * hidden * 2),
                    hidden * 2,
                )?;
            }
            for row in 1..MAX_BATCH_WIDE_ROWS {
                gpu.copy_d2d(
                    noise_src,
                    buffers
                        .embeds_batch7
                        .offset((slot * MAX_BATCH_WIDE_ROWS + row) * hidden * 2),
                    hidden * 2,
                )?;
            }
        }
        for row in 1..MAX_SINGLE_ROWS {
            gpu.copy_d2d(
                noise_src,
                buffers.embeds_single.offset(row * hidden * 2),
                hidden * 2,
            )?;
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
        let head_fp6 = if l3::enabled() && rows_h.is_multiple_of(16) && hidden.is_multiple_of(64) {
            Some(HeadFp6::build(gpu, bf16_head, rows_h, hidden, stream)?)
        } else {
            None
        };
        let head_fp4 = if head_fp6.is_some() {
            let tiles = (rows_h / 16) * (hidden / 64);
            let data = gpu.alloc(tiles * 512)?;
            let scales = gpu.alloc(tiles * 32)?;
            let qk = gpu.kernel("dsv41_l3", "dsv41_quantize_fp4_l3")?;
            KernelLaunch::new(gpu, qk)
                .grid([(rows_h / 16) as u32, (hidden / 64) as u32, 1])
                .block([32, 1, 1])
                .arg_ptr(bf16_head)
                .arg_ptr(data)
                .arg_ptr(scales)
                .arg_u32(rows_h as u32)
                .arg_u32(hidden as u32)
                .launch(stream)?;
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
            head_fp6,
            head_fp4,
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
            tree_head_graphs: crate::model::verify_pieces::Pieces::new(
                "dsv41_draft_tree",
                "(seq, rows)",
                32,
                true,
            ),
            tree_tail_graphs: crate::model::verify_pieces::Pieces::new(
                "dsv41_draft_tail",
                "rows",
                8,
                true,
            ),
            last_tree: std::sync::Mutex::new(None),
        })
    }

    /// Project `sc.act_q/act_sf` (`[rows, hidden]`) through fast MXFP4 draft head
    /// (`84 MB/rank`, falling back to shared `head_fp6`).
    pub(in super::super) fn project_head_l3(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        logits: impl Fn(usize) -> DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let hidden = self.shape.hidden;
        let sc = &self.stages[0].shared.scratch.l3;
        let mut tile_off = 0usize;
        if let Some(fp4) = self.head_fp4 {
            for part in self.held.range() {
                let part_n = self.held.vocab_range(self.markov.vocab, part).len();
                let part_tiles = (part_n / 16) * (hidden / 64);
                super::super::draft_ops::fp4_gemv_mx(
                    gpu,
                    &self.own,
                    sc.act_q,
                    sc.act_sf,
                    fp4.data.offset(tile_off * 512),
                    fp4.scales.offset(tile_off * 32),
                    logits(part),
                    rows,
                    part_n,
                    hidden,
                    part_n,
                    stream,
                )?;
                tile_off += part_tiles;
            }
            return Ok(());
        }
        let Some(fp6) = self.head_fp6 else {
            return Ok(());
        };
        for part in self.held.range() {
            let part_n = self.held.vocab_range(self.markov.vocab, part).len();
            let part_tiles = (part_n / 16) * (hidden / 64);
            super::super::draft_ops::fp6_gemv_mx(
                gpu,
                &self.own,
                sc.act_q,
                sc.act_sf,
                fp6.lo.offset(tile_off * 512),
                fp6.hi.offset(tile_off * 256),
                fp6.sf.offset(tile_off * 32),
                logits(part),
                rows,
                part_n,
                hidden,
                part_n,
                stream,
            )?;
            tile_off += part_tiles;
        }
        Ok(())
    }
}
