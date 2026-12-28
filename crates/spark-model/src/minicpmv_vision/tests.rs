// SPDX-License-Identifier: AGPL-3.0-only

use super::{pad_rows, position_cell, position_rows};

/// `bucketize(arange(size) / size, arange(1/70, 1, 1/70), right=True)` from
/// torch, as `size` followed by its `size` cells.
const CELLS: &str = include_str!("testdata/position_cells.txt");

#[test]
fn position_cells_match_the_reference() {
    let mut sizes = 0;
    for line in CELLS.lines() {
        let mut v = line.split(' ').map(|v| v.parse::<usize>().unwrap());
        let size = v.next().unwrap();
        let want: Vec<usize> = v.collect();
        let got: Vec<usize> = (0..size).map(|i| position_cell(i, size, 70)).collect();
        assert_eq!(got, want, "size {size}");
        sizes += 1;
    }
    assert_eq!(sizes, 64);
}

#[test]
fn position_rows_index_the_table_by_row_then_column() {
    // A 2x2 table of one-value rows, read by a 2x4 grid.
    let table = [0u8, 0, 1, 0, 2, 0, 3, 0];
    let rows = position_rows(&table, 2, (2, 4));
    let got: Vec<u8> = rows.iter().step_by(2).copied().collect();
    assert_eq!(got, [0, 0, 1, 1, 2, 2, 3, 3]);
}

#[test]
fn rows_are_padded_with_zeros() {
    assert_eq!(pad_rows(&[1, 2, 3, 4], 2, 3), [1, 2, 0, 3, 4, 0]);
    assert_eq!(pad_rows(&[1, 2, 3, 4], 2, 2), [1, 2, 3, 4]);
}
