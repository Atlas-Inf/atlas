// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

fn curve(drafted: usize, accepted: usize, steps: usize) -> DraftSurvival {
    let mut s = DraftSurvival::default();
    for _ in 0..steps {
        s.record(drafted, accepted);
    }
    s
}

/// Hazard of a position with no evidence: the prior plus the full bonus.
fn unobserved() -> f32 {
    (DEFAULT_PARAMS.prior_h + DEFAULT_PARAMS.ucb).min(1.0)
}

#[test]
fn record_observes_only_reached_positions() {
    let s = curve(7, 2, 60);
    // Positions 0 and 1 always accepted, 2 always rejected, 3.. never reached.
    assert!(s.hazard(0) > 0.95 && s.hazard(1) > 0.95);
    assert!(s.hazard(2) < 0.2);
    assert!((s.hazard(3) - unobserved()).abs() < 1e-6);
}

#[test]
fn unobserved_positions_drift_back_to_the_prior() {
    let mut s = curve(7, 0, 60);
    assert!(s.hazard(0) < 0.2);
    for _ in 0..600 {
        s.record(0, 0);
    }
    assert!((s.hazard(0) - unobserved()).abs() < 0.02);
}

#[test]
fn predictable_text_verifies_wide_and_prose_narrow() {
    let counting = curve(7, 7, 60);
    let prose = curve(7, 1, 60);
    assert_eq!(best([&counting].into_iter(), 7), 7);
    assert!(best([&prose].into_iter(), 7) <= 3);
    // The batch shares one width: four prose owners narrow it at least as
    // far as one, since every extra row costs more with more owners.
    let four = [&prose, &prose, &prose, &prose];
    assert!(best(four.into_iter(), 7) <= best([&prose].into_iter(), 7));
}

#[test]
fn width_respects_the_cap() {
    let counting = curve(7, 7, 60);
    assert_eq!(best([&counting].into_iter(), 3), 3);
}

#[test]
fn a_full_accept_reopens_the_width() {
    // Bursty text: rejections at the fourth draft narrowed the width to
    // three, then a verify of three drafts accepted all three.
    let mut s = curve(7, 3, 20);
    assert!(best([&s].into_iter(), 7) <= 3);
    s.record(3, 3);
    assert!(best([&s].into_iter(), 7) > 3);
}

#[test]
fn eight_owners_stay_within_the_row_budget() {
    let counting = curve(7, 7, 60);
    let eight = [&counting; 8];
    // 8 owners x 4 rows is the widest batch the 32-row budget admits.
    assert_eq!(best(eight.into_iter(), 7), 3);
}

#[test]
fn width_params_parse_with_an_optional_burst_floor() {
    assert_eq!(parse_params(None), DEFAULT_PARAMS);
    assert_eq!(parse_params(Some("garbage")), DEFAULT_PARAMS);
    // Four values keep the production burst floor.
    let four = parse_params(Some("0.98, 0.6, 3, 0.2"));
    assert_eq!((four.prior_h, four.burst_h), (0.6, DEFAULT_PARAMS.burst_h));
    // A fifth sets it; 0 turns it off.
    let five = parse_params(Some("0.98,0.6,3,0.2,0"));
    assert_eq!((five.prior_h, five.burst_h), (0.6, 0.0));
}

#[test]
fn the_chain_step_costs_track_its_measured_steps() {
    // Median rank-0 step interval by (owners, rows), cells with ten or more
    // verifies (4x1m-tp4, four and eight streams, 2026-10-18).
    for (owners, rows, ms) in [
        (1, 3, 32.1),
        (2, 2, 40.8),
        (2, 3, 47.8),
        (2, 4, 52.8),
        (3, 8, 99.0),
        (4, 3, 73.6),
        (4, 4, 83.3),
        (4, 8, 117.5),
        (5, 6, 119.3),
        (6, 5, 125.8),
        (7, 4, 125.6),
        (8, 4, 132.1),
    ] {
        let fit = chain_step_ms(owners, rows);
        assert!(
            (fit - ms).abs() / ms < 0.06,
            "{owners} x {rows}: fit {fit} vs measured {ms}"
        );
    }
    // The chain's default 32-row verify budget, and the lone two-row path.
    assert!(chain_step_ms(8, 4).is_finite() && chain_step_ms(8, 5).is_infinite());
    assert!(chain_step_ms(1, 2) > chain_step_ms(1, 3));
    // A step costs more with every owner and every row.
    for n in 1..8 {
        assert!(chain_step_ms(n + 1, 3) > chain_step_ms(n, 3));
        assert!(chain_step_ms(n, 4) > chain_step_ms(n, 3));
    }
}

#[test]
fn batch_depth_keeps_long_blocks_at_two_and_eight_rows_past_two() {
    // Alone: the drafter's depth.
    assert_eq!(batch_depth(15, 1, [15].into_iter()), 15);
    // Two DSpine sequences keep 16-row blocks; with a DFlash2 one, 7.
    assert_eq!(batch_depth(15, 2, [15, 15].into_iter()), 15);
    assert_eq!(batch_depth(15, 2, [15, 7].into_iter()), 7);
    assert_eq!(batch_depth(15, 2, [15, 3].into_iter()), 7);
    // Past two sequences, 8 rows each.
    assert_eq!(batch_depth(15, 8, [15; 8].into_iter()), 7);
    // A 7-draft drafter (DFlash2) is unchanged at every width.
    for n in 1..=8 {
        assert_eq!(batch_depth(7, n, [7, 2].into_iter()), 7);
    }
}

#[test]
fn an_operator_table_bounds_two_sequences_too() {
    use super::batch_depth_with;
    // No table: two sequences keep the drafter's block.
    assert_eq!(batch_depth_with(7, 2, [7, 7].into_iter(), None), 7);
    assert_eq!(batch_depth_with(15, 2, [15, 15].into_iter(), None), 15);
    // A table's entry for two narrows them: 4 rows each, 8 in the verify.
    assert_eq!(batch_depth_with(7, 2, [7, 7].into_iter(), Some(3)), 3);
    assert_eq!(batch_depth_with(15, 2, [15, 15].into_iter(), Some(7)), 7);
    // Never to nothing (0 means no speculation, decided by `spec_width_ok`).
    assert_eq!(batch_depth_with(7, 2, [7, 7].into_iter(), Some(0)), 1);
    // One sequence is the drafter's own depth whatever the table says.
    assert_eq!(batch_depth_with(7, 1, [7].into_iter(), Some(3)), 7);
}

#[test]
fn wide_batches_narrow_then_decode_plain() {
    use super::{WIDE_DEPTHS, depth_for, parse_depths};
    assert_eq!(depth_for(&WIDE_DEPTHS, 8), 7);
    assert_eq!(depth_for(&WIDE_DEPTHS, 9), 3);
    assert_eq!(depth_for(&WIDE_DEPTHS, 16), 3);
    assert_eq!(depth_for(&WIDE_DEPTHS, 17), 0);
    assert_eq!(depth_for(&WIDE_DEPTHS, 64), 0);
    for &(n, d) in &WIDE_DEPTHS[..2] {
        assert!(
            n * (d + 1) <= 128,
            "{n} sequences of {d} drafts exceed one verify"
        );
    }
    assert_eq!(parse_depths(Some("8:7,64:2")), Some(vec![(8, 7), (64, 2)]));
    assert_eq!(depth_for(&[(8, 7), (64, 2)], 99), 2);
    assert_eq!(parse_depths(Some("")), None);
}

#[test]
fn a_pair_has_dead_rows_only_with_its_switch_on() {
    // Off the chain with the switch off: no lane, and owners share a width.
    assert_eq!(LiveLane::of(false, false), None);
    assert_eq!(LiveLane::of(false, true), Some(LiveLane::Pair));
    // This process is a pair (no ranks recorded): without the switch its
    // owners are never given dead rows.
    assert!(!on_chain());
    if !crate::scheduler::dflash_pair_live::enabled() {
        let (sure, unsure) = ([-0.001; 7], [-2.5; 7]);
        let owners: [&[f32]; 2] = [&sure, &unsure];
        assert_eq!(choose_live(owners.iter().copied(), 7), None);
    }
}

#[test]
fn the_chain_keeps_its_own_costs_whatever_the_pairs_switch() {
    assert_eq!(LiveLane::of(true, false), Some(LiveLane::Chain));
    assert_eq!(LiveLane::of(true, true), Some(LiveLane::Chain));
}

#[test]
fn lone_step_ms_table_parses_seven_positive_costs_only() {
    assert_eq!(
        super::parse_step_ms(Some("60, 62,64,70,75,71,73")),
        Some([60.0, 62.0, 64.0, 70.0, 75.0, 71.0, 73.0])
    );
    assert_eq!(
        super::parse_step_ms(Some("60:62:64:70:75:71:73")),
        Some([60.0, 62.0, 64.0, 70.0, 75.0, 71.0, 73.0])
    );
    assert_eq!(super::parse_step_ms(Some("60,62,64")), None);
    assert_eq!(super::parse_step_ms(Some("60,62,64,70,75,71,0")), None);
    assert_eq!(super::parse_step_ms(Some("a,62,64,70,75,71,73")), None);
    assert_eq!(super::parse_step_ms(None), None);
}
