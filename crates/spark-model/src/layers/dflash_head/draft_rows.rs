// SPDX-License-Identifier: AGPL-3.0-only

//! Which rows of a drafter's `[anchor, mask, ..]` block are its drafts.
//!
//! A DFlash mask row predicts its own position, so drafts start at row 1 and
//! the anchor row repeats what row 1 predicts. A `sample_from_anchor` drafter
//! (DSpark, vLLM's `dspark` speculator) predicts each row's successor: the
//! anchor row is the first draft, and the first row the Markov head biases.

use super::BlockDiffusionDraftHead;

impl BlockDiffusionDraftHead {
    /// The row holding the first draft.
    pub(super) fn first_draft_row(&self) -> usize {
        usize::from(!self.sample_from_anchor)
    }

    /// The leading rows that predict the token after the anchor.
    pub(super) fn next_token_rows(&self) -> std::ops::Range<usize> {
        0..(self.first_draft_row() + 1).min(self.gamma)
    }

    /// The block's rows with the drafts first, in the order they are verified.
    pub(super) fn verify_order(&self) -> impl Iterator<Item = usize> {
        verify_order(self.gamma, self.first_draft_row())
    }
}

pub(super) fn verify_order(gamma: usize, first: usize) -> impl Iterator<Item = usize> {
    (first..gamma).chain(0..first)
}

#[cfg(test)]
mod tests {
    use super::verify_order;

    #[test]
    fn the_anchor_row_goes_last_unless_it_is_a_draft() {
        assert_eq!(verify_order(4, 1).collect::<Vec<_>>(), [1, 2, 3, 0]);
        assert_eq!(verify_order(4, 0).collect::<Vec<_>>(), [0, 1, 2, 3]);
    }
}
