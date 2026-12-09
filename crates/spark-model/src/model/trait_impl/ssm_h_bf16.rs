// SPDX-License-Identifier: AGPL-3.0-only

//! qwen4_exp BF16 GDN h-state edges (`h_is_bf16`): the FP32 -> BF16 narrow at
//! decode/verify entry and the BF16 -> FP32 widen at prefill resumption.
//! Extracted from `meta.rs` — same scratch + `copy_d2d_async` pattern as the
//! FP16 twins there; both run strictly outside CUDA-graph capture on
//! `default_stream()`.

use anyhow::{Result, bail};

use super::super::types::TransformerModel;
use crate::layer::SsmLayerState;
use crate::traits::SequenceState;

impl TransformerModel {
    /// Whether this sequence's SSM h-state is stored BF16 (qwen4_exp
    /// `h_is_bf16`). Read from the layer state — the single source of truth.
    pub(super) fn seq_ssm_h_is_bf16(&self, seq: &SequenceState) -> bool {
        seq.layer_states
            .iter()
            .find_map(|ls| ls.as_any().downcast_ref::<SsmLayerState>())
            .is_some_and(|s| s.h_is_bf16)
    }

    /// Narrow this sequence's SSM h-state to BF16 (qwen4_exp `h_is_bf16`),
    /// once. Same contract as `ssm_h_to_f16_dispatch`: called at decode and
    /// verify entry points OUTSIDE the CUDA-graph region, on
    /// `default_stream()`, and a no-op unless the arm resolved
    /// (`self.qwen4exp_h_bf16`).
    pub(crate) fn ssm_h_to_bf16_dispatch(&self, seq: &mut SequenceState) -> Result<()> {
        let stream = self.gpu.default_stream();
        if !self.qwen4exp_h_bf16 || self.ssm_pool.num_ssm_layers == 0 {
            return Ok(());
        }
        let h_bytes = self.ssm_pool.h_bytes;
        let bf16_bytes = h_bytes / 2;
        let mut pending = false;
        for ls in seq.layer_states.iter() {
            if let Some(s) = ls.as_any().downcast_ref::<SsmLayerState>()
                && !s.h_is_bf16
            {
                pending = true;
                break;
            }
        }
        if !pending {
            return Ok(());
        }
        if self.ssm_h_f32_to_bf16_kernel.0 == 0 {
            bail!(
                "qwen4_exp BF16 h-state: ssm_h_dtype::ssm_h_state_f32_to_bf16 did not resolve                  on this target — refusing to run the BF16 decode kernels over an FP32 pool"
            );
        }
        let scratch = match self.ssm_h_bf16_scratch.get() {
            Some(p) => *p,
            None => {
                let p = self.gpu.alloc(h_bytes)?;
                let _ = self.ssm_h_bf16_scratch.set(p);
                p
            }
        };
        for ls in seq.layer_states.iter_mut() {
            let Some(s) = ls.as_any_mut().downcast_mut::<SsmLayerState>() else {
                continue;
            };
            if s.h_is_bf16 {
                continue;
            }
            crate::layers::ops::ssm_h_state_f32_to_bf16(
                self.gpu.as_ref(),
                self.ssm_h_f32_to_bf16_kernel,
                s.h_state,
                scratch,
                (h_bytes / 4) as u64,
                stream,
            )?;
            self.gpu
                .copy_d2d_async(scratch, s.h_state, bf16_bytes, stream)?;
            s.h_is_bf16 = true;
        }
        Ok(())
    }

    /// Widen this sequence's SSM h-state back to FP32 (the decode -> prefill
    /// edge of `h_is_bf16`). The inverse of `ssm_h_to_bf16_dispatch`, through
    /// the same scratch: BF16 (first `h_bytes / 2` of the slot) -> FP32
    /// scratch -> FP32 slot. Idempotent; no-op when the arm is off or the
    /// sequence is already FP32.
    pub(crate) fn ssm_h_bf16_to_f32_dispatch(&self, seq: &mut SequenceState) -> Result<()> {
        let stream = self.gpu.default_stream();
        if !self.qwen4exp_h_bf16 || self.ssm_pool.num_ssm_layers == 0 {
            return Ok(());
        }
        let h_bytes = self.ssm_pool.h_bytes;
        let mut pending = false;
        for ls in seq.layer_states.iter() {
            if let Some(s) = ls.as_any().downcast_ref::<SsmLayerState>()
                && s.h_is_bf16
            {
                pending = true;
                break;
            }
        }
        if !pending {
            return Ok(());
        }
        if self.ssm_h_bf16_to_f32_kernel.0 == 0 {
            bail!(
                "qwen4_exp BF16 h-state: ssm_h_dtype::ssm_h_state_bf16_to_f32 did not resolve                  on this target — refusing to run the FP32 prefill kernels over a BF16 slot"
            );
        }
        let scratch = match self.ssm_h_bf16_scratch.get() {
            Some(p) => *p,
            None => {
                let p = self.gpu.alloc(h_bytes)?;
                let _ = self.ssm_h_bf16_scratch.set(p);
                p
            }
        };
        for ls in seq.layer_states.iter_mut() {
            let Some(s) = ls.as_any_mut().downcast_mut::<SsmLayerState>() else {
                continue;
            };
            if !s.h_is_bf16 {
                continue;
            }
            crate::layers::ops::ssm_h_state_bf16_to_f32(
                self.gpu.as_ref(),
                self.ssm_h_bf16_to_f32_kernel,
                s.h_state,
                scratch,
                (h_bytes / 4) as u64,
                stream,
            )?;
            self.gpu
                .copy_d2d_async(scratch, s.h_state, h_bytes, stream)?;
            s.h_is_bf16 = false;
        }
        Ok(())
    }
}
