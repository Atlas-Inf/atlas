// SPDX-License-Identifier: AGPL-3.0-only

use super::step_self_spec;
use crate::scheduler::cancel_test_model::{SCRIPT, Script, TestModel, VerifyScript};
use crate::scheduler::sched_ctx::SchedCtx;
use crate::scheduler::test_support::test_seq;
use std::sync::Arc;

/// Without its rollback the recurrent state keeps the rejected drafts, so the
/// request cannot go on: every later token would be computed from them.
#[test]
fn a_failed_rollback_ends_the_request_with_an_error() {
    let rows = [41, 43, 44]
        .map(|t| {
            let mut row = vec![0.0; 2048];
            row[t] = 12.0;
            row
        })
        .to_vec();
    SCRIPT.with(|s| *s.borrow_mut() = Some(Script { rows, cursor: 0 }));
    let model = TestModel {
        tokens: vec![],
        host_logits: false,
        cancel_after_sampling: None,
        cancel_after_row_commit: None,
        verify: Some(Arc::new(VerifyScript {
            self_spec_bad_rollback: true,
            ..Default::default()
        })),
    };
    let sched = SchedCtx::for_test();
    let ctx = sched.verify_logits_ctx(None, None, None, None);
    let (mut a, _rx) = test_seq(vec![], 50, None, 8);
    a.finished = false;
    a.min_tokens = 0;
    let mut active = [a];
    // Drafts 41, 41; the second row picks 43, so one draft is rejected.
    step_self_spec(&model, &mut active, &sched, 2, &ctx);
    assert_eq!(active[0].output_tokens, [41, 41, 43]);
    assert!(active[0].finished && active[0].engine_error.is_some());
}
