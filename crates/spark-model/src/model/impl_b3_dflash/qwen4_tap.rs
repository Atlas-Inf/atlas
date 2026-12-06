// SPDX-License-Identifier: AGPL-3.0-only
// Ported from Enntity/atlas 7727f826f (AGPL-3.0-only)

use anyhow::Result;

use crate::model::types::TransformerModel;

impl TransformerModel {
    /// On `qwen4_exp` (4-stream low-rank mHC), DFlash2 drafters trained on
    /// `Qwen4-35B-A3B` expect each tapped layer's output as the next layer's
    /// mixed `hc_pre` read-out row rather than the unweighted 4-stream mean.
    /// Set `ATLAS_QWEN4EXP_DFLASH_TAP=mean` to revert to the 4-stream mean.
    pub(in crate::model) fn qwen4_dflash_use_next_pre(&self) -> bool {
        if self.config.model_type != "qwen4_exp" || self.config.hc_mult <= 1 {
            return false;
        }
        static USE_NEXT_PRE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *USE_NEXT_PRE.get_or_init(|| {
            std::env::var("ATLAS_QWEN4EXP_DFLASH_TAP")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref()
                != Some("mean")
        })
    }

    /// Compute `rows` next-layer `hc_pre` readout rows starting at `row0` into
    /// `arena.norm_output()`. Returns `Ok(Some(ptr))` when the next layer
    /// produced the readout, `Ok(None)` to fall back to stream-mean contraction.
    pub(in crate::model) fn qwen4_dflash_next_pre_into_norm(
        &self,
        layer_idx: usize,
        arena: &spark_runtime::buffers::BufferArena,
        row0: usize,
        rows: usize,
        stream: u64,
    ) -> Result<Option<spark_runtime::gpu::DevicePtr>> {
        if rows == 0 || !self.qwen4_dflash_use_next_pre() {
            return Ok(None);
        }
        let Some(next_layer) = self.layers.get(layer_idx + 1) else {
            return Ok(None);
        };
        anyhow::ensure!(
            crate::layers::ops::qwen4exp_prefill_seam::peek_pending().is_none(),
            "DFlash next-layer hc_pre readout at layer {layer_idx} requires finalized hc_streams"
        );
        let h = self.config.hidden_size;
        let hc = self.config.hc_mult;
        let tmp = arena.norm_output();
        let hc_rows = if rows <= 128 {
            self.levers.qwen4exp_hc_rows()
        } else {
            0
        };
        let ran = next_layer.hc_attn_pre_readout(
            self.gpu.as_ref(),
            arena.hc_streams().offset(row0 * hc * h * 4),
            tmp,
            arena.hc_post(),
            arena.hc_comb(),
            arena.hc_lowrank_scratch(),
            rows as u32,
            h as u32,
            self.config.rms_norm_eps as f32,
            hc_rows,
            stream,
        )?;
        Ok(ran.then_some(tmp))
    }
}
