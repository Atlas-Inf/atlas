// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

/// Pinned Ling-3.2-air KDA geometry.  These values are also the geometry
/// assumed by Atlas's `kda_recurrent_bf16` and gated-norm kernels.
pub const LING_KDA_HIDDEN_SIZE: usize = 2560;
pub const LING_KDA_HEADS: usize = 32;
pub const LING_KDA_HEAD_DIM: usize = 128;
pub const LING_KDA_PROJECTION_SIZE: usize = LING_KDA_HEADS * LING_KDA_HEAD_DIM;
pub const LING_KDA_CONV_WIDTH: usize = 4;
pub const LING_KDA_LOWER_BOUND: f32 = -5.0;
pub const LING_KDA_RMS_EPS: f32 = 1.0e-6;

/// Runtime knobs which are part of the checkpoint's KDA contract.
#[derive(Debug, Clone, Copy)]
pub struct LingKdaConfig {
    pub lower_bound: f32,
    pub rms_norm_eps: f32,
}

impl LingKdaConfig {
    pub const fn pinned() -> Self {
        Self {
            lower_bound: LING_KDA_LOWER_BOUND,
            rms_norm_eps: LING_KDA_RMS_EPS,
        }
    }

    pub(super) fn validate(self) -> Result<()> {
        ensure!(
            self.lower_bound == LING_KDA_LOWER_BOUND,
            "Ling KDA requires lower_bound={LING_KDA_LOWER_BOUND}, got {}",
            self.lower_bound
        );
        ensure!(
            self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.0,
            "Ling KDA RMS epsilon must be finite and positive, got {}",
            self.rms_norm_eps
        );
        Ok(())
    }
}
