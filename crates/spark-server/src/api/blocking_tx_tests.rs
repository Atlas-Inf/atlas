// SPDX-License-Identifier: AGPL-3.0-only

use super::StopWatch;

/// Token `t` decodes to byte `t`; incomplete UTF-8 is held, as the tokenizer does.
fn watch(stops: &[&str]) -> Option<StopWatch> {
    let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
    StopWatch::new(
        &stops,
        Box::new(|toks, _prefix, read| {
            let bytes: Vec<u8> = toks[*read..].iter().map(|&t| t as u8).collect();
            match String::from_utf8(bytes) {
                Ok(s) => {
                    *read = toks.len();
                    s
                }
                Err(_) => String::new(),
            }
        }),
    )
}

/// Output length at which `text` stops, one token per byte.
fn stops_at(w: &mut StopWatch, text: &str) -> Option<usize> {
    let toks: Vec<u32> = text.bytes().map(u32::from).collect();
    (1..=toks.len()).find(|&n| w.hit(&toks[..n], false))
}

#[test]
fn ends_on_the_token_that_completes_the_first_stop() {
    let mut w = watch(&["", "zzz", "seven eight"]).unwrap();
    assert_eq!(stops_at(&mut w, "six seven eight nine"), Some(15));
    let mut w = watch(&["é!"]).unwrap();
    assert_eq!(stops_at(&mut w, "one\u{e9}! ok"), Some(6));
    let mut w = watch(&["abd"]).unwrap();
    assert_eq!(stops_at(&mut w, "ab abc"), None);
    assert!(watch(&[""]).is_none());
}

#[test]
fn reasoning_never_matches_nor_joins_content() {
    let mut w = watch(&["END"]).unwrap();
    let toks: Vec<u32> = "ENDEN".bytes().map(u32::from).collect();
    for n in 1..=toks.len() {
        assert!(!w.hit(&toks[..n], true));
    }
    let toks: Vec<u32> = "ENDEND".bytes().map(u32::from).collect();
    assert!(!w.hit(&toks, false), "the content is only the final D");
}

#[test]
fn a_rollback_decodes_again_from_the_content_start() {
    let mut w = watch(&["abc"]).unwrap();
    let toks = |s: &str| s.bytes().map(u32::from).collect::<Vec<u32>>();
    assert!(!w.hit(&toks("xxab"), false));
    assert!(!w.hit(&toks("xy"), false));
    assert!(!w.hit(&toks("xyc"), false));
    assert!(w.hit(&toks("xycabc"), false));
}
