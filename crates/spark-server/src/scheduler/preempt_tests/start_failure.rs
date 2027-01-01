// SPDX-License-Identifier: AGPL-3.0-only

//! A request that cannot start fails alone.

use super::queue_first_chunk::{Tick, request};
use super::*;

/// The newest running request used to be ended "to make room" for one whose
/// client had already been told it failed, so both were lost.
#[test]
fn a_request_without_a_slot_does_not_end_a_running_one() {
    let model = PreemptStubModel {
        no_free_slot: true,
        ..Default::default()
    };
    let mut t = Tick::new(&model, false, false);
    let (running, mut running_rx) = active_seq(8, 2);
    t.active.push(running);
    let (req, mut refused_rx) = request(40);
    t.admit(vec![req]);
    assert_eq!(t.active.len(), 1, "the running request goes on");
    assert!(running_rx.try_recv().is_err(), "and hears nothing");
    let refused = refused_rx.try_recv().expect("the new request is answered");
    assert!(refused.is_err(), "with the failure");
}
