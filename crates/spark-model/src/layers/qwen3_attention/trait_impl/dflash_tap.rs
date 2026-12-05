// SPDX-License-Identifier: AGPL-3.0-only
// Ported from Enntity/atlas 7727f826f (AGPL-3.0-only)

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend};

use super::super::Qwen3AttentionLayer;

impl Qwen3AttentionLayer {
    /// Collapse `num_rows` mHC highway rows at `streams` through this layer's
    /// attention-site pre-mixer into BF16 `[num_rows, hidden_size]` at `y_out`.
    /// Returns `Ok(true)` when this layer carries low-rank mHC weights and
    /// populated `y_out`, `Ok(false)` otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dflash_hc_pre_readout(
        &self,
        gpu: &dyn GpuBackend,
        streams: DevicePtr,
        y_out: DevicePtr,
        post_out: DevicePtr,
        comb_out: DevicePtr,
        scratch: DevicePtr,
        num_rows: u32,
        hidden_size: u32,
        norm_eps: f32,
        hc_rows: u32,
        stream: u64,
    ) -> Result<bool> {
        let Some(ref hc) = self.hc else {
            return Ok(false);
        };
        if hc.attn.lowrank.is_none() {
            return Ok(false);
        }
        crate::layers::ops::hc_pre_site_rows(
            gpu,
            self.hc_pre_k,
            streams,
            &hc.attn,
            hc,
            y_out,
            post_out,
            comb_out,
            scratch,
            num_rows,
            hidden_size,
            norm_eps,
            hc_rows,
            stream,
        )?;
        Ok(true)
    }
}
