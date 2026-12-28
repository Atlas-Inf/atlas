// SPDX-License-Identifier: AGPL-3.0-only

//! Piecewise CUDA-graph capture of DeepSeek-V4.1-Flash pure-GPU layer runs
//! (30 of 40 layers across 8 contiguous runs: `[3..8)`, `[9..14)`, `[15..20)`,
//! `[21..24)`, `[25..28)`, `[29..32)`, `[33..36)`, `[37..40)`).
//!
//! Collectives (4-rank RDMA one-shot AllReduce and Gather) are captured inside
//! the graphs (`capture_collectives = true`), so each contiguous run replays as
//! ONE CUDA graph launch with ZERO host-launch bubbles. Disabled when
//! `ATLAS_DSV41_NO_GRAPHS=1` or when `--profile 1` is active.

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::decode_pieces::{RunPos, run_pos};
use super::types::TransformerModel;
use super::verify_pieces::Pieces;
use crate::layer::ForwardContext;
use crate::layers::deepseek_v41::draft::graph::graphs_disabled;
use crate::layers::deepseek_v41::layer::Layer as Dsv41Layer;
use crate::layers::deepseek_v41::profile;
use crate::traits::SequenceState;

/// `(seq_key, first_layer, rows, keys_bucket, compressed_ptr, table_ptr)`.
pub(crate) type Dsv41PieceKey = (u64, usize, usize, usize, u64, u64);
/// `(layer_run, r_total, n, max_keys_bucket, any_k_gt_1, first_has_pending)`.
pub(crate) type Dsv41MultiPieceKey = (usize, usize, usize, usize, bool, bool);

/// Model-wide DeepSeek-V4.1 piecewise graph cache (evicted per sequence on
/// `free_sequence_dispatch`, with LRU eviction once `budget` fills).
pub(crate) fn new_cache() -> Pieces<Dsv41PieceKey> {
    let budget = std::env::var("ATLAS_DSV41_GRAPH_MAX_GRAPHS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    Pieces::new(
        "dsv41",
        "(seq, layer, rows, keys, compressed, table)",
        budget,
        true,
    )
    .with_lru_eviction()
}

/// Pointer-independent multi-seq piecewise graph cache for `C = 2..=16`
/// (with LRU eviction once `budget` fills).
pub(crate) fn new_multi_cache() -> Pieces<Dsv41MultiPieceKey> {
    let budget = std::env::var("ATLAS_DSV41_MULTI_GRAPH_MAX_GRAPHS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1024);
    Pieces::new(
        "dsv41_multi",
        "(run, r_total, n, keys, k_gt_1, pending)",
        budget,
        true,
    )
    .with_lru_eviction()
}

impl TransformerModel {
    /// Whether this single-sequence step (`1 <= rows <= 16`) can use DeepSeek-V4.1
    /// piecewise CUDA graphs.
    pub(in crate::model) fn dsv41_pieces_admitted(
        &self,
        rows: usize,
        ctx: &ForwardContext,
    ) -> bool {
        self.config.model_type == "deepseek_v41"
            && (1..=crate::layers::deepseek_v41::l3::L3_DECODE_MAX_M).contains(&rows)
            && !graphs_disabled()
            && !self.profile
            && !ctx.profile
            && !profile::active()
            && self.lora.is_none()
            && ctx.midchunk_capture.is_none()
    }

    fn dsv41_layer(&self, i: usize) -> Option<&Dsv41Layer> {
        self.layers.get(i)?.as_any()?.downcast_ref::<Dsv41Layer>()
    }

    /// Run a maximal contiguous run of pure-GPU DeepSeek-V4.1 layers starting
    /// at `layer_idx`. Returns `Ok(true)` if handled (either run start or inside
    /// a run already executed), `Ok(false)` if `layer_idx` should run eagerly.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::model) fn dsv41_piece_run(
        &self,
        layer_idx: usize,
        hidden: DevicePtr,
        rows: usize,
        seq: &mut SequenceState,
        position: usize,
        uploaded_positions: &mut Option<usize>,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        let end = match run_pos(
            |i| {
                self.dsv41_layer(i)
                    .is_some_and(|l| l.is_graph_capturable(rows, position))
            },
            layer_idx,
            self.layers.len(),
        ) {
            RunPos::Eager => return Ok(false),
            RunPos::Inside => return Ok(true),
            RunPos::Start(end) => end,
        };
        let mut win_hash = 0xcbf2_9ce4_8422_2325u64;
        for li in layer_idx..end {
            let Some(wp) = Dsv41Layer::window_ptr_of(seq.layer_states[li].as_ref()) else {
                return Ok(false);
            };
            win_hash ^= wp;
            win_hash = win_hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let seq_key = win_hash;
        let first = self.dsv41_layer(layer_idx).expect("checked capturable");
        let Some(swa_floor) = Dsv41Layer::swa_floor_of(seq.layer_states[layer_idx].as_ref()) else {
            return Ok(false);
        };
        // Every layer in the run must share the same `swa_floor` and ratio.
        if !(layer_idx..end).all(|li| {
            Dsv41Layer::swa_floor_of(seq.layer_states[li].as_ref()) == Some(swa_floor)
                && self
                    .dsv41_layer(li)
                    .is_some_and(|l| l.ratio() == first.ratio())
        }) {
            return Ok(false);
        }
        let has_reader_indexer =
            (layer_idx..end).any(|li| self.dsv41_layer(li).is_some_and(|l| l.has_indexer()));
        let Some(run) = first.graph_run_params(position, rows, has_reader_indexer) else {
            return Ok(false);
        };
        let first_upload = uploaded_positions.is_none();
        if first_upload || *uploaded_positions != Some(swa_floor) {
            first.upload_step_meta(
                self.gpu.as_ref(),
                position,
                rows,
                swa_floor,
                first_upload,
                stream,
            )?;
            *uploaded_positions = Some(swa_floor);
        }
        for li in layer_idx..end {
            let l = self.dsv41_layer(li).expect("checked capturable");
            l.bookkeep_graphed(
                seq.layer_states[li].as_mut(),
                position,
                rows,
                self.gpu.as_ref(),
                stream,
            )?;
        }
        // Evict stale graphs only if any `SeqState` actually freed GPU memory
        // (recycled pooled states keep identical device pointers and live graphs).
        self.sync_dsv41_freed_gen();
        let mut seq_key = seq_key;
        if run.stride_bucket > 0 {
            seq_key ^= run.index_keys_data.0;
            seq_key = seq_key.wrapping_mul(0x0000_0100_0000_01b3);
            seq_key ^= run.index_keys_scales.0;
            seq_key = seq_key.wrapping_mul(0x0000_0100_0000_01b3);
            seq_key ^= run.flags.0;
            seq_key = seq_key.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let key: Dsv41PieceKey = (
            seq_key,
            (layer_idx << 8) | end,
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
                for li in layer_idx..end {
                    let l = self.dsv41_layer(li).expect("checked capturable");
                    let can_defer = li + 1 < end
                        && self
                            .dsv41_layer(li + 1)
                            .is_some_and(|next| next.can_accept_deferred_expand(rows));
                    prev_deferred = l.forward_graphed(
                        hidden,
                        rows,
                        run,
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
        Ok(true)
    }

    /// Clear `dsv41_pieces` at most once per `FREED_STATE_GEN` increment
    /// (shared across linear and tree graph paths to prevent double clears).
    pub(in crate::model) fn sync_dsv41_freed_gen(&self) {
        static SEEN_FREED_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let freed_gen = crate::layers::deepseek_v41::state::freed_state_generation();
        if SEEN_FREED_GEN.swap(freed_gen, std::sync::atomic::Ordering::AcqRel) != freed_gen {
            self.dsv41_pieces.clear(self.gpu.as_ref());
        }
    }

    /// Evict every DeepSeek-V4.1 piecewise CUDA graph if any sequence state
    /// actually freed GPU memory (pooled states retain their live graphs).
    pub(in crate::model) fn dsv41_evict_seq(&self, _seq: &SequenceState) {}

    /// Run a maximal contiguous run of pure-GPU DeepSeek-V4.1 layers in
    /// multi-seq verify (`C >= 2`, `4 <= r_total <= 64`) as ONE pointer-
    /// independent CUDA graph (staged via bank-0 coherent `multi_meta`).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::model) fn dsv41_multi_piece_run(
        &self,
        layer_idx: usize,
        r_total: usize,
        ks: &[usize],
        off: &[usize],
        start_positions: &[usize],
        seqs: &mut [&mut SequenceState],
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<bool> {
        if self.config.model_type != "deepseek_v41"
            || graphs_disabled()
            || self.profile
            || ctx.profile
            || profile::active()
            || self.lora.is_some()
            || ctx.midchunk_capture.is_some()
        {
            return Ok(false);
        }
        let end = match run_pos(
            |i| {
                self.dsv41_layer(i)
                    .is_some_and(|l| l.is_multi_graph_capturable(r_total, ks, start_positions))
            },
            layer_idx,
            self.layers.len(),
        ) {
            RunPos::Eager => return Ok(false),
            RunPos::Inside => return Ok(true),
            RunPos::Start(end) => end,
        };
        let first = self.dsv41_layer(layer_idx).expect("checked capturable");
        let n = seqs.len();
        let k_max = ks.iter().copied().max().unwrap_or(1);
        let slot_stride = crate::layers::deepseek_v41::cache_recipe::WINDOW + k_max;
        let max_keys_bucket = first.multi_keys_bucket(ks, start_positions)?;
        // All layers in the run must share the same compression ratio for `max_keys_bucket`.
        if !(layer_idx..end).all(|li| {
            self.dsv41_layer(li)
                .is_some_and(|l| l.ratio() == first.ratio())
        }) || !first.has_multi_handoff(r_total, ks, off)
        {
            return Ok(false);
        }
        first.prepare_multi_graph_meta(self.gpu.as_ref(), layer_idx..end, stream)?;
        for li in layer_idx..end {
            let l = self.dsv41_layer(li).expect("checked capturable");
            let mut refs: Vec<&mut (dyn crate::layer::LayerState + 'static)> = seqs
                .iter_mut()
                .map(|s| s.layer_states[li].as_mut())
                .collect();
            if !l.prep_multi_graphed(
                self.gpu.as_ref(),
                &mut refs,
                ks,
                off,
                start_positions,
                r_total,
                slot_stride,
                stream,
            )? {
                return Ok(false);
            }
        }
        let streams = ctx.buffers.hc_streams();
        let prev_pending =
            first.take_pending_expand_for_multi(self.gpu.as_ref(), r_total, streams, stream)?;
        let any_k_gt_1 = ks.iter().any(|&kr| kr > 1);
        let key: Dsv41MultiPieceKey = (
            (layer_idx << 8) | end,
            r_total,
            n,
            max_keys_bucket,
            any_k_gt_1,
            prev_pending,
        );
        first.join_l2pf_bg(self.gpu.as_ref(), stream)?;
        self.dsv41_multi_pieces
            .run_with(key, self.gpu.as_ref(), ctx.comm, stream, |comm| {
                let ctx = ForwardContext {
                    comm,
                    midchunk_capture: None,
                    ..*ctx
                };
                let mut prev = prev_pending;
                for li in layer_idx..end {
                    let l = self.dsv41_layer(li).expect("checked capturable");
                    let defer = li + 1 < end;
                    prev = l.forward_multi_graphed(
                        r_total,
                        n,
                        max_keys_bucket,
                        any_k_gt_1,
                        prev,
                        defer,
                        &ctx,
                        stream,
                    )?;
                }
                first.join_l2pf_bg(self.gpu.as_ref(), stream)?;
                Ok(())
            })?;
        first.mark_multi_graph_meta_launched(self.gpu.as_ref(), stream)?;
        Ok(true)
    }
}
