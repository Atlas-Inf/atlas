// SPDX-License-Identifier: AGPL-3.0-only

//! Ling-VL decode position, split out of `decode_a.rs` (LoC budget).

use super::super::types::TransformerModel;
use crate::traits::SequenceState;

impl TransformerModel {
    /// Generated text uses the same rotary position on all three axes.
    pub(in crate::model) fn decode_position(&self, seq: &SequenceState) -> u32 {
        if self.config.model_type != "bailing_moe_v3_vl" || seq.vision.grids.is_empty() {
            return seq.seq_len as u32;
        }
        let prompt_len = seq.prompt_len.min(seq.tokens.len());
        let prompt = &seq.tokens[..prompt_len];
        let grids = &seq.vision.grids;
        let owned = seq.vision.owned_images;
        let base = if owned > 0 && seq.vision.grid_base < grids.len() {
            seq.vision.grid_base
        } else {
            0
        };
        let hi = if owned > 0 {
            base.saturating_add(owned).min(grids.len())
        } else {
            grids.len()
        };
        let (image_pad, video_pad) = self.vision_pad_ids();
        let delta = crate::model::trait_impl::prefill_b::upload_meta::mrope_pos::ling_rope_delta(
            prompt, grids, base, hi, image_pad, video_pad,
        );
        (seq.seq_len as i32 + delta).max(0) as u32
    }
}
