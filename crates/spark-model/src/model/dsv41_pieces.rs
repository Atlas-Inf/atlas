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

/// Model-wide DeepSeek-V4.1 piecewise graph cache (evicted per sequence on
/// `free_sequence_dispatch`).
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
                    .is_some_and(|l| l.is_graph_capturable(rows))
            },
            layer_idx,
            self.layers.len(),
        ) {
            RunPos::Eager => return Ok(false),
            RunPos::Inside => return Ok(true),
            RunPos::Start(end) => end,
        };
        let Some(seq_key) = seq
            .layer_states
            .first()
            .and_then(|st| Dsv41Layer::seq_id_of(st.as_ref()))
        else {
            return Ok(false);
        };
        let first = self.dsv41_layer(layer_idx).expect("checked capturable");
        let Some(swa_floor) = Dsv41Layer::swa_floor_of(seq.layer_states[layer_idx].as_ref()) else {
            return Ok(false);
        };
        // Every layer in the run must share the same `swa_floor` (always true in 1214).
        if !(layer_idx..end)
            .all(|li| Dsv41Layer::swa_floor_of(seq.layer_states[li].as_ref()) == Some(swa_floor))
        {
            return Ok(false);
        }
        let Some((compressed, table, keys_bucket)) = first.graph_run_params(position, rows) else {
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
        let key: Dsv41PieceKey = (seq_key, layer_idx, rows, keys_bucket, compressed.0, table.0);
        self.dsv41_pieces
            .run_with(key, self.gpu.as_ref(), ctx.comm, stream, |comm| {
                let ctx = ForwardContext {
                    comm,
                    midchunk_capture: None,
                    ..*ctx
                };
                for li in layer_idx..end {
                    let l = self.dsv41_layer(li).expect("checked capturable");
                    l.forward_graphed(
                        hidden,
                        rows,
                        keys_bucket,
                        seq.layer_states[li].as_ref(),
                        compressed,
                        table,
                        &ctx,
                        stream,
                    )?;
                }
                Ok(())
            })?;
        Ok(true)
    }

    /// Evict every DeepSeek-V4.1 piecewise CUDA graph owned by `seq` before its
    /// per-layer buffers are freed.
    pub(in crate::model) fn dsv41_evict_seq(&self, seq: &SequenceState) {
        if self.config.model_type != "deepseek_v41" {
            return;
        }
        if let Some(seq_key) = seq
            .layer_states
            .first()
            .and_then(|st| Dsv41Layer::seq_id_of(st.as_ref()))
        {
            self.dsv41_pieces
                .evict(self.gpu.as_ref(), |k| k.0 == seq_key);
        }
    }
}
