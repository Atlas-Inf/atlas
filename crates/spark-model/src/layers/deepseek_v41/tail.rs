// SPDX-License-Identifier: AGPL-3.0-only

//! The late layers of a prefill on the rows that matter.
//!
//! After the last layer that produces compressed keys, a layer leaves two
//! things behind: its window, which is the keys of the chunk's last 128
//! positions, and the stream of the rows the layers after it read. The last
//! layer's stream is read at one row, the chunk's last. So layer `L` of
//! `layers` needs correct outputs for the rows the next layer runs, and
//! keys for 128 rows before those, which come from its inputs and not from
//! its outputs: it runs the last `128 * (layers - L)` rows of a prompt, and
//! the first 128 of them, which attend over keys it never made, leave
//! outputs nothing reads. Nothing that is read changes.
//!
//! A prompt comes in chunks, and those rows are counted from its end, not
//! a chunk's: a chunk with more of the prompt after it than a layer's rows
//! is not run by that layer at all ([`before`] says how much comes after).
//!
//! That is true only while nothing reads the last layer's other rows. A
//! request that wants the logits of every prompt position does, so the
//! prefill that serves it runs every row ([`whole`]); and the layers that
//! feed something else per row (key sources and the layers before them,
//! Engram layers) are never cut short ([`rows_of_layer`]).
//!
//! Only the rank that serves the request knows which kind it is, and the
//! ranks must run the same rows: the first layer of every chunk has rank 0
//! tell the others (`Layer::agree_on_rows`), and the layers after it go by
//! what was said.

use std::cell::Cell;

use super::cache_recipe::WINDOW;

thread_local! {
    static WHOLE: Cell<bool> = const { Cell::new(false) };
    static AFTER: Cell<usize> = const { Cell::new(0) };
}

/// Says how much of a prompt comes after the chunk until dropped.
pub struct Before {
    was: usize,
}

/// The chunk the prefill on this thread runs, until the guard drops, has
/// `tokens` more of its prompt after it.
pub fn before(tokens: usize) -> Before {
    Before {
        was: AFTER.with(|a| a.replace(tokens)),
    }
}

impl Drop for Before {
    fn drop(&mut self) {
        AFTER.with(|a| a.set(self.was));
    }
}

/// Keeps every row of the prefills on this thread until dropped.
pub struct Whole {
    was: bool,
}

/// Run every row of every layer for the prefills on this thread until the
/// guard drops: for a pass whose every row's final stream is read.
pub fn whole() -> Whole {
    Whole {
        was: WHOLE.with(|w| w.replace(true)),
    }
}

impl Drop for Whole {
    fn drop(&mut self) {
        WHOLE.with(|w| w.set(self.was));
    }
}

/// Whether Causal Encoder-Decoder (CED) prefill is enabled (DeepSeek-V4.1
/// §2.2 / §3.2.2): encoder layers 0..split run all prompt rows, layer `split`
/// computes global compressed/index KV on `0..from`, and decoder layers
/// `split..layers` replay only the final 128-token window. Set
/// `ATLAS_DSV41_EXACT_PREFILL=1` or `ATLAS_DSV41_NO_TAIL=1` to run exact
/// 40-layer prefill.
pub fn ced_enabled() -> bool {
    std::env::var_os("ATLAS_DSV41_EXACT_PREFILL").is_none()
        && std::env::var_os("ATLAS_DSV41_NO_TAIL").is_none()
}

/// The rows of a chunk's end layer `layer` of `layers` may run alone, if it
/// may: `per_row` are the layers something reads at every row.
/// `ATLAS_DSV41_NO_TAIL` runs every row everywhere.
pub fn rows_of_layer(layer: usize, layers: usize, per_row: &[usize]) -> Option<usize> {
    let free = per_row.iter().all(|&l| l < layer);
    (free && std::env::var_os("ATLAS_DSV41_NO_TAIL").is_none()).then_some(WINDOW * (layers - layer))
}

/// Tail window for `layer` when CED is active (`Some(WINDOW)` for every
/// decoder layer `>= ced_split`, `None` for encoder layers), falling back to
/// exact [`rows_of_layer`] when CED is disabled or `ced_split` is absent.
pub fn ced_rows_of_layer(
    layer: usize,
    layers: usize,
    per_row: &[usize],
    ced_split: Option<usize>,
) -> Option<usize> {
    if let Some(split) = ced_split.filter(|_| ced_enabled()) {
        (layer >= split).then_some(WINDOW)
    } else {
        rows_of_layer(layer, layers, per_row)
    }
}

/// Whether a pass on this thread is one that reads every row ([`whole`]).
pub fn whole_here() -> bool {
    WHOLE.with(Cell::get)
}

/// How many tokens come after the chunk on this thread ([`before`]).
pub fn after_here() -> usize {
    AFTER.with(Cell::get)
}

/// Where in a chunk of `tokens` rows a layer that may run the last `tail`
/// of a prompt alone starts, in a pass that reads every row (`whole`) or
/// does not, with `after` tokens still to follow: `tokens` when it runs none.
pub fn first_row_after(tail: Option<usize>, tokens: usize, whole: bool, after: usize) -> usize {
    match tail {
        Some(tail) if !whole => (tokens + after).saturating_sub(tail).min(tokens),
        _ => 0,
    }
}

/// Where in a chunk of `tokens` rows a layer that may run the last `tail`
/// of a prompt alone starts, in a pass that reads every row (`whole`) or
/// does not: `tokens` when it runs none of the chunk.
pub fn first_row(tail: Option<usize>, tokens: usize, whole: bool) -> usize {
    first_row_after(tail, tokens, whole, AFTER.with(Cell::get))
}

#[cfg(test)]
mod tests {
    use super::{before, first_row, rows_of_layer, whole, whole_here};

    #[test]
    fn a_late_layer_runs_the_rows_the_layers_after_it_read() {
        let per_row = [1, 2, 8, 14, 20];
        // Up to the last layer something reads per row, every row.
        assert_eq!(rows_of_layer(20, 40, &per_row), None);
        assert_eq!(rows_of_layer(3, 40, &per_row), None);
        // After it, a window more for each layer still to come.
        assert_eq!(rows_of_layer(39, 40, &per_row), Some(128));
        assert_eq!(rows_of_layer(21, 40, &per_row), Some(19 * 128));
        let tail = rows_of_layer(38, 40, &per_row);
        assert_eq!(first_row(tail, 8192, false), 8192 - 256);
        // A chunk shorter than the tail runs whole.
        assert_eq!(first_row(tail, 100, false), 0);
        assert_eq!(first_row(None, 8192, false), 0);
        // And a pass that reads every row runs every row.
        assert_eq!(first_row(tail, 8192, true), 0);
    }

    #[test]
    fn the_rows_are_counted_from_the_prompts_end() {
        let tail = Some(256);
        // With a chunk still to come, 100 of its 256 are this chunk's.
        {
            let _more = before(156);
            assert_eq!(first_row(tail, 8192, false), 8192 - 100);
            assert_eq!(first_row(tail, 8192, true), 0);
        }
        // With more than that to come, none are.
        {
            let _more = before(4096);
            assert_eq!(first_row(tail, 8192, false), 8192);
        }
        assert_eq!(first_row(tail, 8192, false), 8192 - 256);
    }

    #[test]
    fn a_pass_that_reads_every_row_says_so_until_it_ends() {
        assert!(!whole_here());
        {
            let _all = whole();
            assert!(whole_here());
            {
                let _nested = whole();
            }
            assert!(whole_here());
        }
        assert!(!whole_here());
    }
}
