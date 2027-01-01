// SPDX-License-Identifier: AGPL-3.0-only

//! MiniCPM-V 4.7 (`model_type: minicpmv4_7`).
//!
//! The text model is Qwen3.6-35B-A3B's (`qwen3_5_moe_text`), parsed by that
//! family's arm; [`apply_minicpmv`] adds what is MiniCPM's own: the vision
//! tower's shape and the marker tokens its canvas MRoPE is anchored on.

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use crate::config::{MiniCpmVisionConfig, ModelConfig, VisionConfig};

/// `MiniCPMV4_6ImageProcessor.max_slice_nums`: the reference's value for a
/// checkpoint whose `preprocessor_config.json` declares none.
pub const MINICPMV_MAX_SLICE_NUMS: usize = 9;

pub(crate) fn apply_minicpmv(config: &mut ModelConfig, raw: &Value) -> Result<()> {
    ensure!(
        config.mrope_interleaved && config.mrope_section.iter().sum::<usize>() > 0,
        "minicpmv4_7 needs text_config.rope_parameters.mrope_interleaved and mrope_section"
    );
    // Declared (1), but the released checkpoints carry no `mtp.*` tensor.
    config.mtp_num_hidden_layers = 0;
    config.vision = Some(vision(raw, config.hidden_size)?);
    Ok(())
}

fn vision(raw: &Value, text_hidden: usize) -> Result<VisionConfig> {
    let vc = raw
        .get("vision_config")
        .context("minicpmv4_7 config missing vision_config")?;
    let n = |obj: &Value, key: &str| -> Result<usize> {
        obj.get(key)
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .with_context(|| format!("minicpmv4_7 `{key}` missing or not an unsigned integer"))
    };
    let id = |key: &str| -> Result<u32> { Ok(u32::try_from(n(raw, key)?)?) };
    for (key, supported) in [("downsample_mode", "16x"), ("mrope_mode", "canvas")] {
        let declared = raw.get(key).and_then(Value::as_str);
        ensure!(
            declared == Some(supported),
            "minicpmv4_7 {key} {declared:?} is not implemented (only {supported:?})"
        );
    }
    let act = vc.get("hidden_act").and_then(Value::as_str);
    ensure!(
        act == Some("gelu_pytorch_tanh"),
        "minicpmv4_7 vision hidden_act {act:?} is not implemented"
    );
    let (depth, insert_layer) = (n(vc, "num_hidden_layers")?, n(raw, "insert_layer_id")?);
    ensure!(
        insert_layer < depth,
        "minicpmv4_7 insert_layer_id {insert_layer} is not one of the {depth} vision layers"
    );
    let (image_size, patch_size) = (n(vc, "image_size")?, n(vc, "patch_size")?);
    ensure!(
        patch_size > 0 && image_size.is_multiple_of(patch_size),
        "minicpmv4_7 vision image_size {image_size} is not a multiple of patch_size {patch_size}"
    );
    Ok(VisionConfig {
        is_bailing_vl: false,
        is_glm5_next: false,
        is_qwen3vl_video: false,
        is_inkling2: false,
        minicpmv: Some(MiniCpmVisionConfig {
            insert_layer,
            position_side: image_size / patch_size,
            slice_start_token_id: id("slice_start_id")?,
            slice_end_token_id: id("slice_end_id")?,
            newline_token_id: id("newline_id")?,
            max_slice_nums: MINICPMV_MAX_SLICE_NUMS,
        }),
        in_channels: n(vc, "num_channels")?,
        depth,
        hidden_size: n(vc, "hidden_size")?,
        num_heads: n(vc, "num_attention_heads")?,
        patch_size,
        temporal_patch_size: 1,
        // `16x`: a 2x2 merge inside the tower and another after it.
        spatial_merge_size: 4,
        intermediate_size: n(vc, "intermediate_size")?,
        out_hidden_size: text_hidden,
        projection_intermediate_size: 0,
        rms_norm_eps: vc
            .get("layer_norm_eps")
            .and_then(Value::as_f64)
            .context("minicpmv4_7 vision_config missing layer_norm_eps")?,
        swiglu_limit: 0.0,
        deepstack_visual_indexes: Vec::new(),
        image_pad_token_id: id("image_token_id")?,
        video_pad_token_id: id("video_token_id")?,
        image_start_token_id: id("image_start_id")?,
        image_end_token_id: id("image_end_id")?,
        video_start_token_id: 0,
        video_end_token_id: 0,
        max_pixels: None,
        token_budgets: Default::default(),
        min_pixels: None,
        video_pixels: None,
        omni: None,
    })
}

#[cfg(test)]
#[path = "minicpmv_tests.rs"]
mod tests;
