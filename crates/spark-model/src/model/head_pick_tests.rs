// SPDX-License-Identifier: AGPL-3.0-only

use super::{HOLD_FIRST, HOLD_MOST, Hold, SETTLED, StepReadTracker};

fn steps(hold: &mut Hold, held: u32) {
    (0..held).for_each(|_| hold.held_a_step());
}

#[test]
fn a_read_step_holds_the_picks_off_twice_as_long_each_time() {
    let mut hold = Hold::default();
    assert!(hold.want);
    // Single isolated read (e.g. one-shot `</think>` mask) keeps picking.
    hold.was_read();
    assert!(hold.want);
    // A second read right away (sampled request) triggers the first hold.
    hold.was_read();
    assert!(!hold.want);
    steps(&mut hold, HOLD_FIRST - 1);
    assert!(!hold.want);
    steps(&mut hold, 1);
    assert!(hold.want);
    // Read on the first try again: twice as long, up to the most.
    hold.was_read();
    steps(&mut hold, 2 * HOLD_FIRST - 1);
    assert!(!hold.want);
    steps(&mut hold, 1);
    assert!(hold.want);
    (0..20).for_each(|_| hold.was_read());
    assert_eq!(hold.left, HOLD_MOST);
    // Picks that nobody reads: the next isolated read stays on, then a repeat costs HOLD_FIRST.
    steps(&mut hold, HOLD_MOST);
    (0..SETTLED).for_each(|_| hold.picked_a_step());
    hold.was_read();
    assert!(hold.want);
    hold.was_read();
    assert_eq!(hold.left, HOLD_FIRST);
}

#[test]
fn multi_seq_per_sequence_reads_accumulate_to_trigger_holdoff() {
    let tracker = StepReadTracker::new();
    // C=4 batch (total_rows=16), reading 4 rows per sequence:
    // seq 0 alone (4/16) is not substantial, seq 1 (8/16) crosses half and triggers once,
    // seq 2 and seq 3 are deduplicated within the same step.
    assert!(!tracker.record(1, 4, 16));
    assert!(tracker.record(1, 4, 16));
    assert!(!tracker.record(1, 4, 16));
    assert!(!tracker.record(1, 4, 16));

    // C=3 batch (total_rows=12), reading 4 rows per sequence:
    // seq 0 (4/12) < half, seq 1 (8/12) >= half triggers once.
    tracker.reset();
    assert!(!tracker.record(2, 4, 12));
    assert!(tracker.record(2, 4, 12));
    assert!(!tracker.record(2, 4, 12));

    // Single isolated read in a C=4 greedy batch (4/16) does NOT trigger hold-off.
    tracker.reset();
    assert!(!tracker.record(3, 4, 16));
}
