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
use super::super::gemm::{self, GemmWeights};
use super::super::head::{HeadFp4, HeadFp6};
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
        let mut blocks = (0..stages)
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
        let max_m_bytes = max_cands * 16;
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
            winners: gpu.alloc(max_rows * PARTS * 16)?,
            margins: gpu.alloc(max_rows * 4)?,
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
            local_cands: gpu.alloc(
                held.total
                    * max_rows
                    * super::super::draft_ops_batch::MARKOV_LOCAL_K
                    * 8,
            )?,
            tree_local_out: Seen::alloc(
                gpu,
                super::super::draft_ops_batch::TREE_LOCAL_OUT_BYTES,
            )?,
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
        let want_head_fp4_cert = std::env::var("ATLAS_DSV41_HEAD_FP4").as_deref() == Ok("1");
        let head_fp4_cert = if want_head_fp4_cert
            && l3::enabled()
            && rows_h.is_multiple_of(16)
            && hidden.is_multiple_of(64)
        {
            Some(HeadFp4::build(gpu, bf16_head, rows_h, hidden, stream)?)
        } else {
            None
        };
        let head_fp4 = head_fp4_cert.map(|c| Slice {
            data: c.data,
            scales: c.sf,
        });
        let need_fp6 = !want_head_fp4_cert || Self::prefer_fp6_head(true);
        let head_fp6 = if need_fp6
            && l3::enabled()
            && rows_h.is_multiple_of(16)
            && hidden.is_multiple_of(64)
        {
            Some(HeadFp6::build(gpu, bf16_head, rows_h, hidden, stream)?)
        } else {
            None
        };
        // Skip the 228 MiB/rank FP8 head table when SM121 MXFP6/MXFP4 heads
        // are built: neither `Draft` (`has_fast_head()`) nor `HeadPick` (`fp4`/`fp6`)
        // ever touches `head_fp8`.
        let head_fp8 = if head_fp4.is_some() || head_fp6.is_some() {
            Mxfp8Weight {
                data: DevicePtr::NULL,
                scales: DevicePtr::NULL,
                tiled: false,
            }
        } else {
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
        // Populate L2 prefetch ranges on the 3 DSpark stages (mirroring `layer_load.rs`)
        // so DSpark RDMA gathers/AllReduces warm the next projection & draft LM head in L2.
        {
            let part = held.first;
            let part_heads = held.heads_range(shape.heads, shape.o_groups, part).len();
            let part_groups = held.group_range(shape.o_groups, part).len();
            let woa_bytes =
                part_groups * shape.o_rank * (shape.heads / shape.o_groups * HEAD_DIM);
            let wob_bytes = shape.hidden * part_groups * shape.o_rank;
            let gate_bytes = shape.experts * shape.hidden * 2;
            let sh_bytes = held.part_even(shape.inter) * shape.hidden;
            for blk in &mut blocks {
                if let Some(l1) = blk.weights.l1.as_ref() {
                    let opt = |s: Option<Slice>, n| s.map_or((DevicePtr::NULL, 0), |w| (w.data, n));
                    let eff_heads = if held.is_three() && held.first > 0 {
                        part_heads.saturating_sub(l1.wq_b_qtail_heads)
                    } else {
                        part_heads
                    };
                    let eff_wqb = eff_heads * HEAD_DIM * shape.q_rank;
                    let qtail_pf = l1.wq_b_qtail.map_or((DevicePtr::NULL, 0), |[r1, _]| {
                        (r1.data, l1.wq_b_qtail_heads * HEAD_DIM * shape.q_rank)
                    });
                    blk.attn_l2pf = [
                        opt(l1.wq_b[part], eff_wqb),
                        opt(l1.wo_a[part], woa_bytes),
                        opt(l1.wo_b_columns[part], wob_bytes),
                        qtail_pf,
                    ];
                    let gate = l1.gate_l2.unwrap_or(blk.weights.moe.gate);
                    let [s1, s3, s2] = l1.shared[part].map_or([(DevicePtr::NULL, 0); 3], |sh| {
                        [
                            (sh[0].data, sh_bytes),
                            (sh[1].data, sh_bytes),
                            (sh[2].data, sh_bytes),
                        ]
                    });
                    blk.ffn_l2pf = [(gate, gate_bytes), s1, s3, s2];
                }
            }
            for i in 0..blocks.len().saturating_sub(1) {
                let next = blocks[i + 1].weights.l1.as_ref().map(|l1| {
                    let wqa_bytes = l1.wq_a_rows * shape.hidden;
                    let wkv_bytes = l1.wkv_rows * shape.hidden;
                    let eff_heads = if held.is_three() && held.first > 0 {
                        part_heads.saturating_sub(l1.wq_b_qtail_heads)
                    } else {
                        part_heads
                    };
                    let eff_wqb = eff_heads * HEAD_DIM * shape.q_rank;
                    let wqb = l1.wq_b[part].map_or((DevicePtr::NULL, 0), |w| (w.data, eff_wqb));
                    let qtail_pf = l1.wq_b_qtail.map_or((DevicePtr::NULL, 0), |[r1, _]| {
                        (r1.data, l1.wq_b_qtail_heads * HEAD_DIM * shape.q_rank)
                    });
                    [
                        (l1.wq_a.data, wqa_bytes),
                        (l1.wkv.data, wkv_bytes),
                        wqb,
                        qtail_pf,
                    ]
                });
                if let Some(ranges) = next {
                    blocks[i].next_l2pf = ranges;
                }
            }
            if let Some(last_blk) = blocks.last_mut() {
                let tiles = (rows_h / 16) * (hidden / 64);
                let head_pf = if let Some(fp4) = head_fp4 {
                    (fp4.data, (tiles * 512).min(8 * 1024 * 1024))
                } else if let Some(fp6) = head_fp6 {
                    (fp6.lo, (tiles * 512).min(8 * 1024 * 1024))
                } else {
                    (DevicePtr::NULL, 0)
                };
                last_blk.next_l2pf = [head_pf, (DevicePtr::NULL, 0), (DevicePtr::NULL, 0), (DevicePtr::NULL, 0)];
            }
        }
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
            head_bf16: head,
            head: head_fp8,
            head_fp6,
            head_fp4_cert,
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
            chain_tail_graphs: crate::model::verify_pieces::Pieces::new(
                "dsv41_draft_chain_tail",
                "(start, rows)",
                8,
                true,
            ),
            batch_graphs: crate::model::verify_pieces::Pieces::new(
                "dsv41_draft_batch",
                "(batch, rows, m_rounds)",
                32,
                true,
            ),
            last_tree: std::sync::Mutex::new(None),
            last_linear_feats: std::sync::Mutex::new(Vec::new()),
        })
    }

    /// Draft LM-head precision policy (`ATLAS_DSV41_DRAFT_HEAD`: `fp4` default,
    /// `tree_fp6` for FP6 on single-seq tree + FP4 on batch, `fp6` everywhere).
    fn prefer_fp6_head(is_tree: bool) -> bool {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Mode {
            Fp4,
            TreeFp6,
            Fp6,
        }
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        match *MODE.get_or_init(|| match std::env::var("ATLAS_DSV41_DRAFT_HEAD").as_deref() {
            Ok("fp6") => Mode::Fp6,
            Ok("tree_fp6") => Mode::TreeFp6,
            _ => Mode::Fp4,
        }) {
            Mode::Fp4 => false,
            Mode::TreeFp6 => is_tree,
            Mode::Fp6 => true,
        }
    }

    /// Project `sc.act_q/act_sf` (`[rows, hidden]`) through fast MXFP4 draft head
    /// (`84 MB/rank`, falling back to shared `head_fp6`), honoring `ATLAS_DSV41_DRAFT_HEAD`.
    pub(in super::super) fn project_head_l3(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        logits: impl Fn(usize) -> DevicePtr,
        stream: u64,
    ) -> Result<()> {
        self.project_head_l3_mode(gpu, rows, false, logits, stream)
    }

    /// Like [`Self::project_head_l3`] with explicit `is_tree` selector.
    pub(in super::super) fn project_head_l3_mode(
        &self,
        gpu: &dyn GpuBackend,
        rows: usize,
        is_tree: bool,
        logits: impl Fn(usize) -> DevicePtr,
        stream: u64,
    ) -> Result<()> {
        let hidden = self.shape.hidden;
        let sc = &self.stages[0].shared.scratch.l3;
        let mut tile_off = 0usize;
        let use_fp6 = Self::prefer_fp6_head(is_tree) && self.head_fp6.is_some();
        if !use_fp6 && let Some(fp4) = self.head_fp4 {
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
