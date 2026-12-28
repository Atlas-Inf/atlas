// SPDX-License-Identifier: AGPL-3.0-only
use super::{retire::retained, *};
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
#[test]
fn vision_prefix_keys_match_same_image_and_isolate_different_images() {
    let mk = |fill: u8| {
        let mut img = vision::Image {
            rows: 2,
            cols: 2,
            patches: None,
            patches_b64: Some("".into()),
            hash: None,
            digest: Some([fill; 32]),
            raw: None,
        };
        img.patches_b64 = None;
        img
    };
    let turn1_text = [1, 100, 101, 4];
    let turn2_ids = [1, 100, 101, 4, 200, 2, 3, 10, 13, 4];
    let turn3_ids = [1, 100, 101, 4, 200, 2, 3, 10, 13, 4, 201, 2, 3, 10, 13, 4];

    let k1 = Key::new(Some("omp"), &turn1_text);
    let img_a = mk(1);
    let img_b = mk(2);
    let key2_a = vision::cache_key(&turn2_ids, std::slice::from_ref(&img_a)).unwrap();
    let key2_b = vision::cache_key(&turn2_ids, std::slice::from_ref(&img_b)).unwrap();
    // Adding first image after text-only turn reuses the full text prefix.
    assert_eq!(k1.matches(Some("omp"), &key2_a), 3);

    // Same image on next turn reuses everything through turn 2 (including image A).
    let k2_a = Key::new(Some("omp"), &key2_a);
    let key3_ab = vision::cache_key(&turn3_ids, &[mk(1), mk(2)]).unwrap();
    let key3_bb = vision::cache_key(&turn3_ids, &[mk(2), mk(2)]).unwrap();
    assert_eq!(k2_a.matches(Some("omp"), &key3_ab), turn2_ids.len() - 1);
    // Different image with identical dimensions never falsely hits.
    assert_eq!(k2_a.matches(Some("omp"), &key2_b), 0);
    assert_eq!(k2_a.matches(Some("omp"), &key3_bb), 0);
}
#[test]
fn tick_carries_cancelled_tags() {
    let parse = |line: &str| serde_json::from_str::<Tick>(line);
    assert!(parse(r#"{"tick":[]}"#).unwrap().cancel.is_empty());
    assert_eq!(
        parse(r#"{"tick":[],"cancel":[3,5]}"#).unwrap().cancel,
        [3, 5]
    );
    assert!(parse(r#"{"tick":[],"stop":[3]}"#).is_err());
}
#[test]
fn a_retired_prompt_keeps_only_computed_kv() {
    // Finished, or cancelled while decoding or after its checkpoint: all of it.
    assert_eq!(retained(100, 0, 99), 100);
    assert_eq!(retained(100, 40, 99), 100);
    // A closed thought ends the key two tokens before the prompt does.
    assert_eq!(retained(98, 0, 99), 98);
    // Cancelled during prefill: the checkpoint it resumed from, or nothing.
    assert_eq!(retained(100, 40, 40), 41);
    assert_eq!(retained(100, 40, 98), 41);
    assert_eq!(retained(100, 0, 98), 0);
    // The kept key still matches the turn that wrote the older checkpoint.
    let turn = [1, 5, 7, 9, 2, 8];
    let mut key = Key::new(None, &turn);
    let cached = Key::new(None, &turn[..4]).matches(None, &turn);
    key.ids
        .truncate(retained(key.ids.len(), cached, cached + 1));
    assert_eq!(key.matches(None, &turn), cached);
    assert_eq!(key.matches(None, &turn[..4]), cached);
}
