// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
#[test]
fn exact_scope_and_lookahead() {
    let k = Key::new(Some("a"), &[1, 5, 7, 9]);
    assert_eq!(k.matches(Some("a"), &[1, 5, 7, 9, 2]), 3);
    assert_eq!(k.matches(Some("a"), &[1, 5, 7, 9]), 3);
    assert_eq!(k.matches(Some("a"), &[1, 5, 7, 8]), 0);
    assert_eq!(k.matches(Some("a"), &[1, 5]), 0);
    assert_eq!(k.matches(Some("b"), &[1, 5, 7, 9]), 0);
    assert_eq!(k.matches(None, &[1, 5, 7, 9]), 0);
}
#[test]
fn partial_chat_template() {
    // An intentionally closed thought may disappear from the next chat turn.
    let k = Key::new(None, &[1, 123, 4, 34, 35]);
    assert_eq!(k.matches(None, &[1, 123, 4, 235, 2, 3]), 2);
}
