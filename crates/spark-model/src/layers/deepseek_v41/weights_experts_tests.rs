// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

/// The slab takes tensor `i` as expert `i / 6`, projection `i % 6 / 2`
/// (`w1`, `w3`, `w2`), scale after weight; the list has to be in that order.
#[test]
fn tensors_are_listed_as_the_slab_takes_them() {
    let list = expert_tensors("layers.7", 2, 1536, 4096);
    assert_eq!(list.len(), 12);
    for (i, t) in list.iter().enumerate() {
        let (expert, w) = (i / 6, ["w1", "w3", "w2"][i % 6 / 2]);
        let tensor = ["weight", "scale"][i % 2];
        assert_eq!(
            t.name,
            format!("layers.7.ffn.experts.{expert}.{w}.{tensor}")
        );
        let (rows, columns, axis) = match w {
            "w2" => (4096, 1536, SliceAxis::Cols),
            _ => (1536, 4096, SliceAxis::Rows),
        };
        // FP4 is half a byte an element, a scale a byte for 32 of them.
        let row_bytes = columns / if i % 2 == 0 { 2 } else { 32 };
        assert_eq!((t.rows, t.row_bytes, t.axis), (rows, row_bytes, axis));
    }
}
