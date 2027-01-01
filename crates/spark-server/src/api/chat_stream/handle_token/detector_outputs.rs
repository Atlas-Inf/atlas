// SPDX-License-Identifier: AGPL-3.0-only
//! Drain a token's detector-output events into delta events (extracted;
//! identical content). Stops early when a guard cancelled the response.

use super::*;

pub(super) fn drain_detector_outputs(
    state: &mut StreamState,
    ctx: &StreamCtx,
    outputs: Vec<tool_parser::DetectorOutput>,
    deltas: &mut DeltaVec,
) {
    for output in outputs {
        match output {
            tool_parser::DetectorOutput::Content(text) => {
                if let Some(events_out) = detector_content_arm(state, ctx, &text) {
                    deltas.extend(events_out);
                    // One token can yield text before, inside and after a
                    // literal marker (Enntity/atlas fbda04d1); drain every
                    // event unless a guard actually cancelled this response.
                    if state.stop_string_triggered {
                        return;
                    }
                }
            }
            tool_parser::DetectorOutput::ToolCall(mut tc, tc_idx) => {
                handle_complete_tool_call(state, ctx, &mut tc, tc_idx, deltas);
            }
            tool_parser::DetectorOutput::ToolCallStart {
                id: tc_id,
                name,
                idx,
            } => {
                handle_tool_call_start(state, ctx, tc_id, name, idx, deltas);
            }
            tool_parser::DetectorOutput::ToolCallDelta { args, idx } => {
                handle_tool_call_delta(state, ctx, args, idx, deltas);
            }
            tool_parser::DetectorOutput::ToolCallArgsFragment { fragment, idx } => {
                handle_tool_call_args_fragment(state, ctx, fragment, idx, deltas);
            }
            tool_parser::DetectorOutput::ToolCallEnd { idx } => {
                handle_tool_call_end(state, ctx, idx, deltas);
            }
        }
        if state.guard_stop == Some(atlas_tool_guard::GUARD_STOP) {
            deltas.clear();
            return;
        }
    }
}
