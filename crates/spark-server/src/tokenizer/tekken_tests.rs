// SPDX-License-Identifier: AGPL-3.0-only

use super::{load_tekken_tokenizer, tekken_vocab_size};
use base64::Engine as _;
use serde_json::json;

fn write_test_tekken() -> tempfile::NamedTempFile {
    let mut vocab = Vec::new();
    for rank in 0u8..=u8::MAX {
        vocab.push(json!({
            "rank": rank,
            "token_bytes": base64::engine::general_purpose::STANDARD.encode([rank]),
        }));
    }
    for (rank, bytes) in [(256u32, b"ab".as_slice()), (257, b"abc".as_slice())] {
        vocab.push(json!({
            "rank": rank,
            "token_bytes": base64::engine::general_purpose::STANDARD.encode(bytes),
        }));
    }
    let document = json!({
        "config": {
            "pattern": "\\S+|\\s+",
            "default_vocab_size": 262,
            "default_num_special_tokens": 4,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": [
            {"rank": 0, "token_str": "<s>", "is_control": true},
            {"rank": 1, "token_str": "</s>", "is_control": true},
            {"rank": 2, "token_str": "[INST]", "is_control": true},
            {"rank": 3, "token_str": "[THINK]", "is_control": false},
        ],
    });
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), serde_json::to_vec(&document).unwrap()).unwrap();
    file
}

#[test]
fn tekken_loads_byte_level_bpe_and_special_tokens() {
    let file = write_test_tekken();
    let tokenizer = load_tekken_tokenizer(file.path()).unwrap();

    assert_eq!(tokenizer.get_vocab_size(true), 262);
    assert_eq!(tokenizer.token_to_id("[INST]"), Some(2));
    assert_eq!(tokenizer.token_to_id("a"), Some(101));
    assert_eq!(tokenizer.id_to_token(2).as_deref(), Some("[INST]"));
    assert_eq!(tokenizer.id_to_token(101).as_deref(), Some("a"));

    let encoding = tokenizer.encode("abc", false).unwrap();
    assert_eq!(encoding.get_ids(), &[261]);
    let encoding = tokenizer.encode("[INST]abc", false).unwrap();
    assert_eq!(encoding.get_ids(), &[2, 261]);
    assert_eq!(tokenizer.decode(&[261], false).unwrap(), "abc");
    assert_eq!(tokenizer.decode(&[2, 261], false).unwrap(), "[INST]abc");
    assert_eq!(tokenizer.decode(&[2, 261], true).unwrap(), "abc");
    assert_eq!(tokenizer.decode(&[3, 261], true).unwrap(), "[THINK]abc");
}

#[test]
fn tekken_decode_skip_special_tokens_honors_is_control() {
    let file = write_test_tekken();
    let tokenizer = load_tekken_tokenizer(file.path()).unwrap();
    assert_eq!(tokenizer.decode(&[2, 3], false).unwrap(), "[INST][THINK]");
    assert_eq!(tokenizer.decode(&[2, 3], true).unwrap(), "[THINK]");
}

#[test]
fn tekken_vocab_size_reads_default_vocab_size() {
    let file = write_test_tekken();
    assert_eq!(tekken_vocab_size(file.path()), Some(262));
}

#[test]
fn chat_tokenizer_falls_back_to_tekken_json() {
    let file = write_test_tekken();
    let dir = tempfile::tempdir().unwrap();
    std::fs::copy(file.path(), dir.path().join("tekken.json")).unwrap();

    let tokenizer = crate::tokenizer::ChatTokenizer::from_model_dir(
        dir.path(),
        1,
        true,
        "nemochonk_nano",
        "",
        None,
        false,
        false,
    )
    .unwrap();
    assert_eq!(tokenizer.encode("[INST]abc").unwrap(), vec![2, 261]);
}
