// SPDX-License-Identifier: AGPL-3.0-only

//! DeepSeek-V4.1 exact speculative tree verification & commit on
//! [`TransformerModel`].

use anyhow::{Context, Result, bail, ensure};
use parking_lot::Mutex;
use spark_runtime::gpu::DevicePtr;

use super::super::super::decode_pieces::{RunPos, run_pos};
use super::super::super::dsv41_pieces::Dsv41PieceKey;
use super::super::super::types::TransformerModel;
use crate::layer::ForwardContext;
use crate::layers::deepseek_v41::layer::{Dsv41TreePlan, Layer as Dsv41Layer};
use crate::speculative::draft_tree::{DraftTree, MAX_ROWS};
use crate::traits::SequenceState;

struct Dsv41PendingTree {
    slot_idx: usize,
    pre_len: usize,
    tokens_len: usize,
    plan: Dsv41TreePlan,
}

static DSV41_PENDING_TREE: Mutex<Option<Dsv41PendingTree>> = Mutex::new(None);

impl TransformerModel {
    pub(super) fn dsv41_tree_supported(&self) -> bool {
        self.config.model_type == "deepseek_v41"
            && self.lora.is_none()
            && self.proposer.is_some()
            && !self.layers.is_empty()
            && self.layers[0]
                .as_any()
                .is_some_and(|a| a.is::<Dsv41Layer>())
    }

    pub(super) fn decode_verify_dflash_tree_dsv41(
        &self,
        tree: &DraftTree,
        seq: &mut SequenceState,
    ) -> Result<Vec<u32>> {
        let plan = Dsv41TreePlan::build(tree, seq.seq_len)?;
        let k = plan.rows;
        ensure!(
            (2..=MAX_ROWS).contains(&k),
            "dsv41 tree verify: rows={k} not in 2..={MAX_ROWS}"
        );
        let stream = self.gpu.default_stream();
        let h = self.config.hidden_size;
        let bf16 = 2usize;
        let hidden = self.buffers.hidden_states();
        for (t, &tok) in plan.tokens.iter().enumerate() {
            self.embed(tok, hidden.offset(t * h * bf16), stream)?;
        }
        let token_ids = {
            let ptr = self.buffers.token_ids();
            if !ptr.is_null() {
                let bytes: Vec<u8> = plan.tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
                self.gpu.copy_h2d_async(&bytes, ptr, stream)?;
                Some(ptr)
            } else {
                None
            }
        };

        let l0 = self.layers[0]
            .as_any()
            .and_then(|a| a.downcast_ref::<Dsv41Layer>())
            .context("dsv41 tree verify: layer 0 is not DeepSeek-V4.1")?;
        let swa_floor = Dsv41Layer::swa_floor_of(seq.layer_states[0].as_ref()).unwrap_or(0);
        let meta_dev = l0.stage_tree_meta(self.gpu.as_ref(), &plan, swa_floor, stream)?;

        let ctx = ForwardContext {
            ssm_batch: None,
            buffers: &self.buffers,
            gpu: self.gpu.as_ref(),
            config: &self.config,
            dispatch: &self.dispatch,
            derived: &self.derived,
            levers: &self.levers,
            stats: &self.stats,
            attn_metadata: None,
            profile: false,
            comm: self.comm_ref(),
            graph_capture: false,
            gdn_exact_replay: false,
            token_ids,
            host_token_ids: Some(&plan.tokens),
            routed_lora_layers: None,
            midchunk_capture: None,
            moe_lora_route: self.decode_moe_route(),
        };

        let use_graphs = self.dsv41_pieces_admitted(k, &ctx);
        let n_layers = self.layers.len();
        let mut i = 0usize;
        while i < n_layers {
            if use_graphs
                && let Some(end) =
                    self.dsv41_tree_piece_run(i, &plan, meta_dev, swa_floor, seq, &ctx, stream)?
            {
                i = end;
                continue;
            }
            let layer = self.layers[i]
                .as_any()
                .and_then(|a| a.downcast_ref::<Dsv41Layer>())
                .with_context(|| format!("dsv41 tree verify: layer {i} is not DeepSeek-V4.1"))?;
            let next_graphed = use_graphs
                && i + 1 < n_layers
                && self.layers[i + 1]
                    .as_any()
                    .and_then(|a| a.downcast_ref::<Dsv41Layer>())
                    .is_some_and(|next| next.is_tree_graph_capturable(&plan));
            let defer = if i + 1 < n_layers && !next_graphed {
                self.layers[i + 1]
                    .as_any()
                    .and_then(|a| a.downcast_ref::<Dsv41Layer>())
                    .is_some_and(|next| next.can_accept_deferred_expand(k))
            } else {
                false
            };
            layer.forward_tree(
                hidden,
                &plan,
                meta_dev,
                defer,
                seq.layer_states[i].as_mut(),
                &ctx,
                stream,
            )?;
            i += 1;
        }

        let normed = self.buffers.norm_output();
        self.final_norm_rows(hidden, normed, k as u32, stream)?;
        let argmax_out = self.buffers.scratch();
        let picked = self.head_picks_in_shares(normed, k, stream)?;
        if picked.is_none() {
            if !self.head_rows_in_shares(normed, k, stream)? {
                self.lm_head_batched(normed, k as u32, self.buffers.logits(), stream)?;
            }
            let vocab = self.config.vocab_size;
            if k > 1 && self.fast_argmax.is_none() && self.argmax_batch_kernel.0 != 0 {
                crate::layers::ops::argmax_bf16_batch(
                    self.gpu.as_ref(),
                    self.argmax_batch_kernel,
                    self.buffers.logits(),
                    argmax_out,
                    vocab as u32,
                    k as u32,
                    vocab as u32,
                    stream,
                )?;
            } else {
                for t in 0..k {
                    let logits_t = self.buffers.logits().offset(t * vocab * bf16);
                    let out_t = argmax_out.offset(t * 4);
                    self.verify_argmax_row(logits_t, out_t, vocab as u32, stream)?;
                }
            }
        }

        let pre_len = seq.seq_len;
        let tokens_len = seq.tokens.len();
        self.gpu.synchronize(stream)?;
        let mut buf = vec![0u8; k * 4];
        self.gpu.copy_d2h(picked.unwrap_or(argmax_out), &mut buf)?;
        let argmax: Vec<u32> = buf
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        for &tok in &plan.tokens {
            seq.tokens.push(tok);
        }
        seq.seq_len += k;
        *DSV41_PENDING_TREE.lock() = Some(Dsv41PendingTree {
            slot_idx: seq.slot_idx,
            pre_len,
            tokens_len,
            plan,
        });
        Ok(argmax)
    }

    /// Execute a maximal contiguous run of pure-GPU tree-verify layers as ONE
    /// CUDA graph in `self.dsv41_pieces`. Returns `Ok(Some(end))` when handled.
    #[allow(clippy::too_many_arguments)]
    fn dsv41_tree_piece_run(
        &self,
        layer_idx: usize,
        plan: &Dsv41TreePlan,
        meta_dev: DevicePtr,
        swa_floor: usize,
        seq: &mut SequenceState,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<Option<usize>> {
        let get_layer = |i: usize| self.layers.get(i)?.as_any()?.downcast_ref::<Dsv41Layer>();
        let end = match run_pos(
            |i| get_layer(i).is_some_and(|l| l.is_tree_graph_capturable(plan)),
            layer_idx,
            self.layers.len(),
        ) {
            RunPos::Start(end) => end,
            RunPos::Eager | RunPos::Inside => return Ok(None),
        };
        let first = get_layer(layer_idx).expect("checked capturable");
        let mut win_hash = 0xcbf2_9ce4_8422_2325u64;
        for li in layer_idx..end {
            let Some(wp) = Dsv41Layer::window_ptr_of(seq.layer_states[li].as_ref()) else {
                return Ok(None);
            };
            if Dsv41Layer::swa_floor_of(seq.layer_states[li].as_ref()) != Some(swa_floor)
                || !get_layer(li).is_some_and(|l| l.ratio() == first.ratio())
            {
                return Ok(None);
            }
            win_hash ^= wp;
            win_hash = win_hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let has_reader_indexer =
            (layer_idx..end).any(|li| get_layer(li).is_some_and(|l| l.has_indexer()));
        let Some(run) = first.tree_graph_run_params(plan, has_reader_indexer) else {
            return Ok(None);
        };
        let mut means_ptrs = Vec::with_capacity(end - layer_idx);
        for li in layer_idx..end {
            let l = get_layer(li).expect("checked capturable");
            let mp =
                l.prep_tree_graphed(seq.layer_states[li].as_mut(), self.gpu.as_ref(), stream)?;
            if let Some((ptr, _)) = mp {
                win_hash ^= ptr.0;
                win_hash = win_hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            means_ptrs.push(mp);
        }
        self.sync_dsv41_freed_gen();
        if run.stride_bucket > 0 {
            win_hash ^= run.index_keys_data.0;
            win_hash = win_hash.wrapping_mul(0x0000_0100_0000_01b3);
            win_hash ^= run.index_keys_scales.0;
            win_hash = win_hash.wrapping_mul(0x0000_0100_0000_01b3);
            win_hash ^= run.flags.0;
            win_hash = win_hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let rows = plan.rows;
        let key: Dsv41PieceKey = (
            win_hash,
            (1usize << 16) | (layer_idx << 8) | end,
            rows,
            (run.keys_bucket << 24) | run.stride_bucket,
            run.compressed.0,
            run.table.0,
        );
        first.join_l2pf_bg(self.gpu.as_ref(), stream)?;
        self.dsv41_pieces
            .run_with(key, self.gpu.as_ref(), ctx.comm, stream, |comm| {
                let ctx = ForwardContext {
                    comm,
                    midchunk_capture: None,
                    ..*ctx
                };
                let mut prev_deferred = false;
                for (offset, li) in (layer_idx..end).enumerate() {
                    let l = get_layer(li).expect("checked capturable");
                    let can_defer = li + 1 < end
                        && get_layer(li + 1)
                            .is_some_and(|next| next.can_accept_deferred_expand(rows));
                    prev_deferred = l.forward_tree_graphed(
                        rows,
                        run,
                        meta_dev,
                        means_ptrs[offset],
                        prev_deferred,
                        can_defer,
                        seq.layer_states[li].as_ref(),
                        &ctx,
                        stream,
                    )?;
                }
                first.join_l2pf_bg(self.gpu.as_ref(), stream)?;
                Ok(())
            })?;
        Ok(Some(end))
    }

    pub(super) fn commit_dflash_tree_dsv41(
        &self,
        seq: &mut SequenceState,
        path: &[usize],
    ) -> Result<()> {
        let Some(p) = DSV41_PENDING_TREE.lock().take() else {
            bail!("dsv41 tree commit without a pending tree verify");
        };
        ensure!(
            p.slot_idx == seq.slot_idx && !path.is_empty() && path[0] == 0,
            "dsv41 tree commit: invalid slot or path {path:?}"
        );
        let stream = self.gpu.default_stream();
        let l0 = self.layers[0]
            .as_any()
            .and_then(|a| a.downcast_ref::<Dsv41Layer>())
            .context("dsv41 tree commit: layer 0 is not DeepSeek-V4.1")?;
        let path_dev = l0.stage_tree_commit_path(self.gpu.as_ref(), path, stream)?;
        l0.commit_tree_windows_batch(
            self.gpu.as_ref(),
            &seq.layer_states,
            path_dev,
            p.plan.position,
            path.len(),
            stream,
        )?;
        for (i, layer) in self.layers.iter().enumerate() {
            let dl = layer
                .as_any()
                .and_then(|a| a.downcast_ref::<Dsv41Layer>())
                .with_context(|| format!("dsv41 tree commit: layer {i} is not DeepSeek-V4.1"))?;
            dl.commit_tree(
                &p.plan,
                path,
                path_dev,
                false,
                seq.layer_states[i].as_mut(),
                self.gpu.as_ref(),
                stream,
            )?;
        }
        seq.tokens.truncate(p.tokens_len);
        for &r in path {
            seq.tokens.push(p.plan.tokens[r]);
        }
        seq.seq_len = p.pre_len + path.len();
        Ok(())
    }
}
