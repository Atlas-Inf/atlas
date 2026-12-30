// SPDX-License-Identifier: AGPL-3.0-only

//! Random replies through the item tracker, read back the way a client does.

use super::*;
use serde_json::{Value, json};

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }
}

/// One item as `(kind, call id, name, text or arguments)`.
type Read = (String, String, String, String);

fn read(item: &Value) -> Read {
    let field = |k: &str| item[k].as_str().unwrap_or_default().to_string();
    let kind = field("type");
    let text = match kind.as_str() {
        "function_call" => field("arguments"),
        "message" => item["content"][0]["text"].as_str().unwrap().into(),
        _ => item["summary"][0]["text"].as_str().unwrap().into(),
    };
    (kind, field("call_id"), field("name"), text)
}

fn text_delta(kind: &str, text: String) -> StreamDelta {
    let token_ids = vec![];
    match kind {
        "reasoning" => StreamDelta::Reasoning { text, token_ids },
        _ => StreamDelta::Content { text, token_ids },
    }
}

fn call(index: usize) -> StreamDelta {
    StreamDelta::ToolCallStart {
        index,
        id: format!("call_{index}"),
        name: format!("tool_{index}"),
    }
}

fn args(index: usize, fragment: &str) -> StreamDelta {
    StreamDelta::ToolCallArgs {
        index,
        fragment: fragment.into(),
        token_ids: vec![],
    }
}

/// Checks the framing of every event and returns the finished items.
fn client(events: &[Ev]) -> Vec<Read> {
    let (mut items, mut ids) = (Vec::new(), std::collections::BTreeSet::new());
    // The open item: its id, and the text its deltas have added up to.
    let mut open: Option<(String, String)> = None;
    for (seq, ev) in events.iter().enumerate() {
        let ev = serde_json::to_value(ev).unwrap();
        let kind = ev["type"].as_str().unwrap().to_string();
        assert_eq!(ev["sequence_number"], json!(seq), "{ev}");
        assert_eq!(ev["output_index"], json!(items.len()), "{ev}");
        if kind == "response.output_item.added" {
            assert!(open.is_none(), "opened over another item: {ev}");
            let id = ev["item"]["id"].as_str().unwrap().to_string();
            assert!(ids.insert(id.clone()), "id used twice: {ev}");
            open = Some((id, String::new()));
            continue;
        }
        let (id, text) = open
            .as_mut()
            .unwrap_or_else(|| panic!("no open item: {ev}"));
        if kind == "response.output_item.done" {
            assert_eq!(ev["item"]["id"], json!(id));
            let item = read(&ev["item"]);
            assert_eq!(&item.3, text, "{ev}");
            items.push(item);
            open = None;
            continue;
        }
        assert_eq!(ev["item_id"], json!(id), "{ev}");
        match kind.rsplit_once('.').unwrap().1 {
            "delta" => text.push_str(ev["delta"].as_str().unwrap()),
            "done" => {
                let whole = [&ev["text"], &ev["arguments"], &ev["part"]["text"]];
                let whole = whole.iter().find_map(|v| v.as_str()).unwrap();
                assert_eq!(whole, text, "{ev}");
            }
            _ => {}
        }
    }
    assert!(open.is_none(), "an item was left open");
    items
}

#[test]
fn every_item_of_a_reply_reaches_the_client() {
    for seed in 1..=2_000u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut items = StreamItems::new("resp_t".into(), 0);
        let (mut events, mut want) = (Vec::new(), Vec::<Read>::new());
        let mut calls = 0;
        for _ in 0..rng.below(12) {
            if rng.below(2) == 0 {
                items.on_delta(call(calls), &mut events);
                let mut whole = String::new();
                for _ in 0..rng.below(4) {
                    let fragment = ["{\"a\":", "1}", ""][rng.below(3)];
                    whole.push_str(fragment);
                    items.on_delta(args(calls, fragment), &mut events);
                }
                let (id, name) = (format!("call_{calls}"), format!("tool_{calls}"));
                want.push(("function_call".into(), id, name, whole));
                calls += 1;
            } else {
                let kind = ["message", "reasoning"][rng.below(2)];
                let text = ["\n", "é", "word ", ""][rng.below(4)];
                items.on_delta(text_delta(kind, text.into()), &mut events);
                match want.last_mut() {
                    _ if text.is_empty() => {}
                    Some(last) if last.0 == kind => last.3.push_str(text),
                    _ => want.push((kind.into(), "".into(), "".into(), text.into())),
                }
            }
        }
        items.close(&mut events);
        assert_eq!(client(&events), want, "seed {seed}");
        let done = items.done.iter().map(|i| serde_json::to_value(i).unwrap());
        let done: Vec<Read> = done.map(|i| read(&i)).collect();
        assert_eq!(done, want, "seed {seed}: the terminal response");
    }
}

/// A call an error cut short must not look finished: a client would run it.
#[test]
fn an_error_leaves_the_half_written_call_unfinished() {
    let mut items = StreamItems::new("resp_t".into(), 0);
    let mut events = Vec::new();
    items.on_delta(call(0), &mut events);
    items.on_delta(args(0, "{\"path\":\"/"), &mut events);
    let message = "boom".to_string();
    items.on_delta(StreamDelta::Error { message }, &mut events);
    assert!(matches!(&items.end, Some(End::Failed(m)) if m == "boom"));
    assert!(items.done.is_empty());
    let is_done = |ev: &Ev| matches!(ev, Ev::OutputItemDone { .. });
    assert!(!events.iter().any(is_done));
}

#[test]
fn a_refusal_names_the_message_it_is_about() {
    let mut items = StreamItems::new("resp_t".into(), 0);
    let mut events = Vec::new();
    items.on_delta(text_delta("reasoning", "hm".into()), &mut events);
    items.on_delta(text_delta("message", "I can't.".into()), &mut events);
    let text = "I can't.".to_string();
    items.on_delta(StreamDelta::Refusal { text }, &mut events);
    let ev = serde_json::to_value(events.last().unwrap()).unwrap();
    assert_eq!(ev["type"], "response.refusal.delta");
    assert_eq!(ev["item_id"], "msg_resp_t_1");
    assert_eq!(ev["output_index"], 1);
}
