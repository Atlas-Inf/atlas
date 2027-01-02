// SPDX-License-Identifier: AGPL-3.0-only
//! The default-stream work that must be ordered after a verify commit still
//! in flight on the secondary stream. Split out of `prefill_stream_tests.rs`
//! (500-LoC cap).

use super::*;

/// The default stream waits on the secondary event, then `then` happens.
fn after_commit(order: &[Order], secondary_event: u64, then: &Order) -> bool {
    let wait = Order::Wait(DEFAULT, secondary_event);
    let at = |o| order.iter().position(|x| x == o);
    matches!((at(&wait), at(then)), (Some(w), Some(t)) if w < t)
}

/// A verify commit folds its accepted rows into the SSM slot on the secondary
/// stream. The head orders its next decode after it in the scheduler
/// (`sync_secondary`); no wire command carries that, so the worker orders
/// its own plain decode.
#[test]
fn the_worker_orders_a_plain_decode_after_the_verify_commit() {
    for ep in [1, 2] {
        let mut f = Fixture::new(2, ep, 1);
        let event = f.model.secondary_event;
        // Command word 0 is token 0: a plain decode in the addressed slot.
        let err = f.model.ep_worker_dispatch_cmd(0, &mut f.seq).unwrap_err();
        assert!(format!("{err:#}").contains("stream fixture"), "{err:#}");
        assert!(after_commit(&f.order(), event, &Order::Decode), "EP{ep}");
    }
}

/// A verify step that finishes a sequence commits on the secondary stream and
/// the sequence is freed (or its slot compacted) straight away: the zero and
/// the slot copy on the default stream must come after that commit.
#[test]
fn freeing_and_compacting_a_slot_come_after_the_verify_commit() {
    // Slot 1 must be an unowned live slot, not the pool's reserved dummy.
    let f = Fixture::with_slots(1, 1, 0, 2);
    let event = f.model.secondary_event;
    let mut seq = f.model.alloc_sequence().unwrap();
    f.order();
    f.model.free_sequence(&mut seq).unwrap();
    // The zero is synced on the host right after it is issued.
    assert!(after_commit(&f.order(), event, &Order::Sync(DEFAULT)));

    let mut seq = f.model.alloc_sequence().unwrap();
    let to = seq.slot_idx + 1;
    f.order();
    assert!(f.model.compact_sequence(&mut seq, to).unwrap());
    // Likewise the slot copy.
    assert!(after_commit(&f.order(), event, &Order::Sync(DEFAULT)));
}

#[test]
fn a_failed_commit_wait_releases_the_compaction_target_for_retry() {
    let f = Fixture::with_slots(1, 1, 0, 2);
    let mut seq = f.model.alloc_sequence().unwrap();
    let original = seq.slot_idx;
    let target = original + 1;
    assert!(f.model.ssm_pool.slot_is_free(target));
    f.order();
    f.fail_next_wait();
    let error = f.model.compact_sequence(&mut seq, target).unwrap_err();
    assert!(error.to_string().contains("injected stream wait failure"));
    assert_eq!(
        f.order(),
        vec![Order::Wait(DEFAULT, f.model.secondary_event)]
    );
    assert_eq!(seq.slot_idx, original);
    assert!(!f.model.ssm_pool.slot_is_free(original));
    assert!(
        f.model.ssm_pool.slot_is_free(target),
        "failed wait leaked the claimed target"
    );
    assert!(f.model.compact_sequence(&mut seq, target).unwrap());
    assert_eq!(seq.slot_idx, target);
    assert!(f.model.ssm_pool.slot_is_free(original));
    assert!(!f.model.ssm_pool.slot_is_free(target));
    f.model.free_sequence(&mut seq).unwrap();
    assert!(f.model.ssm_pool.slot_is_free(target));
}

/// Compaction moves a live reply to another slot while it decodes. The states
/// it saved for a rollback must come along: the new slot's previous owner
/// saved its own there, and the old slot's next owner will too.
#[test]
fn rollback_states_follow_a_compacted_sequence() {
    let f = Fixture::with_ssm_slots(2);
    let m = &f.model;
    assert!(m.decode_rollback_ring_slots() > 0);
    let bytes = m.ssm_pool.h_stored_bytes;
    let live = |slot| m.ssm_pool.h_state(0, slot);
    let fill = |slot, v| m.gpu.memset(live(slot), v, bytes).unwrap();
    let state = |slot| {
        let mut b = vec![0u8; bytes];
        m.gpu.copy_d2h(live(slot), &mut b).unwrap();
        b
    };

    let mut gone = m.alloc_sequence().unwrap();
    let mut kept = m.alloc_sequence().unwrap();
    let (to, from) = (gone.slot_idx, kept.slot_idx);
    fill(to, 0xA);
    m.save_decode_ssm_snapshot(&gone, 0).unwrap();
    fill(from, 0xB);
    m.save_decode_ssm_snapshot(&kept, 0).unwrap();

    m.free_sequence(&mut gone).unwrap();
    assert!(m.compact_sequence(&mut kept, to).unwrap());
    // The vacated slot goes to a new request, which saves its own state.
    let next = m.alloc_sequence().unwrap();
    assert_eq!(next.slot_idx, from);
    fill(from, 0xC);
    m.save_decode_ssm_snapshot(&next, 0).unwrap();

    fill(to, 0xFF);
    m.restore_decode_ssm_snapshot(&kept, 0).unwrap();
    assert_eq!(
        state(to),
        vec![0xB; bytes],
        "another request's state came back"
    );
    fill(from, 0xFF);
    m.restore_decode_ssm_snapshot(&next, 0).unwrap();
    assert_eq!(state(from), vec![0xC; bytes]);
}
