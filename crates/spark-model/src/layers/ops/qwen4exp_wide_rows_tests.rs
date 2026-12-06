// SPDX-License-Identifier: AGPL-3.0-only

use super::{WIDE_MIN_ROWS, next_chunk};

fn plan(rows: u32, present: [bool; 2], narrow: u32) -> Vec<(u32, Option<usize>)> {
    let mut out = Vec::new();
    let mut left = rows;
    while left > 0 {
        let c = next_chunk(left, present, narrow);
        assert!(c.0 >= 1 && c.0 <= left);
        out.push(c);
        left -= c.0;
    }
    out
}

#[test]
fn narrow_rows_keep_the_narrow_kernel() {
    for rows in 1..=WIDE_MIN_ROWS {
        assert_eq!(plan(rows, [true, true], 8), vec![(rows, None)]);
    }
    assert_eq!(plan(8, [true, true], 4), vec![(4, None), (4, None)]);
}

#[test]
fn wide_rows_take_the_narrowest_covering_tier() {
    assert_eq!(plan(9, [true, true], 8), vec![(9, Some(0))]);
    assert_eq!(plan(16, [true, true], 8), vec![(16, Some(0))]);
    assert_eq!(plan(17, [true, true], 8), vec![(17, Some(1))]);
    assert_eq!(plan(32, [true, true], 8), vec![(32, Some(1))]);
    assert_eq!(plan(40, [true, true], 8), vec![(32, Some(1)), (8, None)]);
    assert_eq!(
        plan(50, [true, true], 8),
        vec![(32, Some(1)), (18, Some(1))]
    );
}

#[test]
fn missing_tiers_fall_back() {
    assert_eq!(
        plan(32, [true, false], 8),
        vec![(16, Some(0)), (16, Some(0))]
    );
    assert_eq!(plan(12, [false, true], 8), vec![(12, Some(1))]);
    assert_eq!(
        plan(20, [false, false], 8),
        vec![(8, None), (8, None), (4, None)]
    );
    assert_eq!(
        plan(10, [false, false], 4),
        vec![(4, None), (4, None), (2, None)]
    );
}
