// SPDX-License-Identifier: AGPL-3.0-only

//! Which PTX module a checkpoint's vision tower needs from the kernel target.

/// Return the PTX module that implements the checkpoint's vision tower.
///
/// Qwen-shaped towers use the historical `vision_encoder` module name. GLM-
/// 5.3 ships `glm_vision_encoder`; DeepSeek-V4.1 ships `dsv41_vision`.
pub(super) fn required_vision_module(is_glm5_next: bool, is_deepseek_v41: bool) -> &'static str {
    if is_glm5_next {
        "glm_vision_encoder"
    } else if is_deepseek_v41 {
        "dsv41_vision"
    } else {
        "vision_encoder"
    }
}

pub(super) fn target_has_required_vision_module(
    is_glm5_next: bool,
    is_deepseek_v41: bool,
    modules: &[(&str, &[u8])],
) -> bool {
    let required = required_vision_module(is_glm5_next, is_deepseek_v41);
    modules.iter().any(|(name, _)| *name == required)
}
