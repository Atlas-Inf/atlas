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
    static INPASS_CUT: Cell<usize> = const { Cell::new(0) };
}

/// Captures an in-pass `tail_cut` window ring at `cut` during a single
/// unsplit DeepSeek-V4.1 prefill pass until dropped.
pub struct InpassCut {
    was: usize,
}

pub fn inpass_cut(cut: usize) -> InpassCut {
    InpassCut {
        was: INPASS_CUT.with(|c| c.replace(cut)),
    }
}

impl Drop for InpassCut {
    fn drop(&mut self) {
        INPASS_CUT.with(|c| c.set(self.was));
    }
}

pub fn inpass_cut_here() -> Option<usize> {
    let c = INPASS_CUT.with(Cell::get);
    (c > 0).then_some(c)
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

/// Tokens remaining after a chunk ending at `end_token` of a `total`-token
/// prompt before the next checkpoint or prompt end that needs the 128-row
/// decoder window populated. Capping `after` to an upcoming `tail_cut` or
/// `branch_at` guarantees the preceding chunk populates trailing window rows
/// even when `checkpoint - prev_chunk_end < WINDOW`.
pub fn checkpoint_after(
    end_token: usize,
    total: usize,
    bs: usize,
    tail_cut: Option<usize>,
    branch_at: Option<usize>,
) -> usize {
    let is_prompt_tail = bs > 0 && {
        let tail_tok = (total.saturating_sub(1) / bs) * bs;
        end_token == tail_tok || (tail_tok >= bs && end_token == tail_tok - bs)
    };
    if end_token >= total || is_prompt_tail || branch_at == Some(end_token) {
        return 0;
    }
    let mut target = total;
    if let Some(cut) = tail_cut.filter(|&c| c > end_token && c < target) {
        target = cut;
    }
    if let Some(at) = branch_at.filter(|&a| a > end_token && a < target) {
        target = at;
    }
    target.saturating_sub(end_token)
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
    use super::{
        before, checkpoint_after, first_row, first_row_after, rows_of_layer, whole, whole_here,
    };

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

    #[test]
    fn checkpoint_after_caps_preceding_chunk_to_tail_and_branch_cuts() {
        // total=18528, bs=16 -> tail_tok=18512, tail_cut=18496.
        // Chunk ending at 18432 sits 64 tokens before tail_cut (96 before total):
        // decoder must run the last 64 rows so [18368..18496) has a full 128-row window.
        let after = checkpoint_after(18_432, 18_528, 16, Some(18_496), None);
        assert_eq!(after, 64);
        assert_eq!(first_row_after(Some(128), 6144, false, after), 6144 - 64);
        // At tail_cut and total, after is 0.
        assert_eq!(checkpoint_after(18_496, 18_528, 16, Some(18_496), None), 0);
        assert_eq!(checkpoint_after(18_528, 18_528, 16, Some(18_496), None), 0);
        // An earlier branch checkpoint takes precedence over tail_cut.
        assert_eq!(
            checkpoint_after(18_432, 22_000, 16, Some(21_968), Some(18_480)),
            48
        );
        assert_eq!(
            checkpoint_after(18_480, 22_000, 16, Some(21_968), Some(18_480)),
            0
        );
    }
}
