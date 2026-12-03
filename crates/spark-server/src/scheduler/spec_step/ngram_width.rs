// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

/// The width a lane would draft at this step: admission-gated, adaptive
/// for the eager (HY4 DFly) lane, `0` when the lane may not speculate.
/// Shared by the solo propose and the batched multi-lane propose planner.
pub(super) fn planned_width_choice(
    model: &dyn Model,
    a: &ActiveSeq,
    max_chain: usize,
    lanes: usize,
) -> crate::scheduler::hy4_width::WidthChoice {
    if model.eager_prompt_lookup()
        && !super::admission::ngram(a, true, model.verify_context_limit())
    {
        return crate::scheduler::hy4_width::WidthChoice::terminal(0, 0, lanes);
    }
    let count = draft_count(max_chain, model.verify_context_limit(), a.seq.seq_len);
    // Adaptive draft depth (HY4 DFly only): the width is re-priced every
    // step from the sequence's decayed per-position acceptance and the
    // online verify-cost fit. The width may only narrow below
    // `--num-drafts`, never deepen past it: deeper depths are unvalidated
    // (live A/B showed acceptance collapsing to 0-1 of 7 at width 7), and
    // `count` already carries the context-slack bound.
    if model.eager_prompt_lookup() {
        crate::scheduler::hy4_width::plan_width(&a.spec_adapt.survival, count, lanes)
    } else {
        crate::scheduler::hy4_width::WidthChoice::terminal(count, count, lanes)
    }
}

/// The width a lane would draft at this step, including its width-0 probe
/// state. Shared by the solo propose and the batched multi-lane planner.
pub(super) fn planned_width(
    model: &dyn Model,
    a: &mut ActiveSeq,
    max_chain: usize,
    lanes: usize,
) -> usize {
    let choice = planned_width_choice(model, a, max_chain, lanes);
    crate::scheduler::hy4_width::finish_width_choice(choice, &mut a.spec_adapt.hy4_width)
}
