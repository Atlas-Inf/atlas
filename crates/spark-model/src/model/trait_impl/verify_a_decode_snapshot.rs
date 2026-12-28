// SPDX-License-Identifier: AGPL-3.0-only

//! Phase-C decode-time SSM boundary snapshot save/restore (the
//! decode-rollback ring), split out of `verify_a.rs`.

use anyhow::Result;

use super::super::super::ssm_batched_copy::{StateCopy, run_ssm_state_copies};
use super::super::super::types::TransformerModel;
use crate::traits::SequenceState;

impl TransformerModel {
    pub(in crate::model::trait_impl) fn checkpoint_ssm_states_dispatch(
        &self,
        seq: &mut SequenceState,
    ) -> Result<()> {
        use crate::layer::SsmLayerState;

        if self.ssm_pool.defer_only() {
            return Ok(());
        }

        let stream = self.gpu.default_stream();
        let mut h_plan = Vec::with_capacity(self.ssm_pool.num_ssm_layers);
        let mut conv_plan = Vec::with_capacity(self.ssm_pool.num_ssm_layers);
        for (i, layer_state) in seq.layer_states.iter_mut().enumerate() {
            if self.config.layer_type(i) == atlas_core::config::LayerType::LinearAttention {
                let ssm = layer_state
                    .as_any_mut()
                    .downcast_mut::<SsmLayerState>()
                    .ok_or_else(|| anyhow::anyhow!("Expected SsmLayerState at layer {i}"))?;
                let h_bytes = self.ssm_pool.h_stored_bytes;
                let conv_bytes = self.config.ssm_conv_state_bytes();
                if ssm.h_state_checkpoint.is_none() {
                    ssm.h_state_checkpoint = Some(self.gpu.alloc(h_bytes)?);
                }
                if ssm.conv_state_checkpoint.is_none() {
                    ssm.conv_state_checkpoint = Some(self.gpu.alloc(conv_bytes)?);
                }
                h_plan.push(StateCopy {
                    src: ssm.h_state,
                    dst: ssm.h_state_checkpoint.unwrap(),
                    bytes: h_bytes,
                });
                conv_plan.push(StateCopy {
                    src: ssm.conv_state,
                    dst: ssm.conv_state_checkpoint.unwrap(),
                    bytes: conv_bytes,
                });
            }
        }
        run_ssm_state_copies(self.gpu.as_ref(), &h_plan, &conv_plan, stream)?;
        self.gpu.synchronize(stream)?;
        Ok(())
    }

    /// Phase-C decode-time boundary snapshot save.
    ///
    /// Copies the sequence's live SSM state (the active `SsmStatePool`
    /// slot `seq.slot_idx`) into the decode-rollback ring slot
    /// `(seq.slot_idx, ring_slot)` of [`SsmSnapshotPool`]. Reuses the
    /// same D2D copy primitive Marconi and MTP verify use (SSOT). The
    /// copies run on the default stream so they are ordered after the
    /// decode that produced this boundary token and before any later
    /// decode that would overwrite the pool slot.
    pub(in crate::model::trait_impl) fn save_decode_ssm_snapshot_dispatch(
        &self,
        seq: &SequenceState,
        ring_slot: usize,
    ) -> Result<()> {
        if !self.ssm_snapshots.decode_rollback_enabled() {
            anyhow::bail!("save_decode_ssm_snapshot: decode-rollback region not allocated");
        }
        let stream = self.gpu.default_stream();
        self.ssm_snapshots.save_decode(
            seq.slot_idx,
            ring_slot,
            &self.ssm_pool,
            self.gpu.as_ref(),
            stream,
        )
    }

    /// Phase-C decode-time boundary snapshot restore.
    ///
    /// Inverse of [`Self::save_decode_ssm_snapshot_dispatch`]: copies the
    /// ring snapshot `(seq.slot_idx, ring_slot)` back into the live
    /// `SsmStatePool` slot, undoing every recurrent update the dropped
    /// degenerate tail applied.
    pub(in crate::model::trait_impl) fn restore_decode_ssm_snapshot_dispatch(
        &self,
        seq: &SequenceState,
        ring_slot: usize,
    ) -> Result<()> {
        if !self.ssm_snapshots.decode_rollback_enabled() {
            anyhow::bail!("restore_decode_ssm_snapshot: decode-rollback region not allocated");
        }
        let stream = self.gpu.default_stream();
        self.ssm_snapshots.restore_decode(
            seq.slot_idx,
            ring_slot,
            &self.ssm_pool,
            self.gpu.as_ref(),
            stream,
        )
    }
}
