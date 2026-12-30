// SPDX-License-Identifier: AGPL-3.0-only

//! Native loader for Mistral Tekken (`tekken.json`) tokenizers.
//!
//! Tekken is tiktoken byte-level BPE with special tokens numbered before the
//! regular vocabulary. HuggingFace `tokenizers` has no importer for the JSON
//! shape, so this reconstructs the byte-level vocabulary and merge table.

use anyhow::{Context, Result};
use base64::Engine as _;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

#[derive(Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<TekkenToken>,
    special_tokens: Option<Vec<TekkenSpecialToken>>,
}

#[derive(Deserialize)]
struct TekkenConfig {
    pattern: String,
    default_vocab_size: u32,
    default_num_special_tokens: u32,
}

#[derive(Deserialize)]
struct TekkenToken {
    rank: u32,
    token_bytes: String,
}

#[derive(Deserialize, Clone)]
struct TekkenSpecialToken {
    rank: u32,
    token_str: String,
    is_control: bool,
}

fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=u8::MAX {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        out[b as usize] = char::from_u32(c).expect("GPT-2 byte table is valid Unicode");
    }
    out
}

fn byte_level(bytes: &[u8], table: &[char; 256]) -> String {
    bytes.iter().map(|&b| table[b as usize]).collect()
}

fn reconstruct_merges(
    entries: &[(u32, Vec<u8>)],
    table: &[char; 256],
) -> Result<Vec<(String, String)>> {
    let ranks: HashMap<&[u8], u32> = entries
        .iter()
        .map(|(rank, bytes)| (bytes.as_slice(), *rank))
        .collect();
    let mut merges = Vec::with_capacity(entries.len().saturating_sub(256));
    for &(rank, ref token) in entries {
        if token.len() < 2 {
            continue;
        }
        let mut pieces: Vec<(usize, usize)> = (0..token.len()).map(|i| (i, i + 1)).collect();
        while pieces.len() > 2 {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..pieces.len() - 1 {
                let concat = &token[pieces[i].0..pieces[i + 1].1];
                let Some(&pair_rank) = ranks.get(concat) else {
                    continue;
                };
                if pair_rank < rank && best.is_none_or(|(_, best_rank)| pair_rank < best_rank) {
                    best = Some((i, pair_rank));
                }
            }
            let (index, _) = best
                .with_context(|| format!("tekken merge reconstruction stalled at rank {rank}"))?;
            pieces[index].1 = pieces[index + 1].1;
            pieces.remove(index + 1);
        }
        let left = &token[pieces[0].0..pieces[0].1];
        let right = &token[pieces[1].0..pieces[1].1];
        merges.push((byte_level(left, table), byte_level(right, table)));
    }
    Ok(merges)
}

fn read_tekken(path: &Path) -> Result<TekkenFile> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("failed to read tekken tokenizer {}", path.display()))?;
    serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse tekken tokenizer {}", path.display()))
}

fn special_tokens(file: &TekkenFile) -> Result<Vec<TekkenSpecialToken>> {
    let count = file.config.default_num_special_tokens as usize;
    let mut by_rank: Vec<Option<TekkenSpecialToken>> = vec![None; count];
    for token in file.special_tokens.clone().unwrap_or_default() {
        let rank = token.rank as usize;
        anyhow::ensure!(
            rank < count,
            "tekken special token rank {} out of range",
            token.rank
        );
        anyhow::ensure!(
            by_rank[rank].is_none(),
            "duplicate tekken special rank {rank}"
        );
        by_rank[rank] = Some(token);
    }
    Ok(by_rank
        .into_iter()
        .enumerate()
        .map(|(rank, token)| {
            token.unwrap_or(TekkenSpecialToken {
                rank: rank as u32,
                token_str: format!("<SPECIAL_{rank}>"),
                is_control: true,
            })
        })
        .collect())
}

pub(crate) fn load_tekken_tokenizer(path: &Path) -> Result<Tokenizer> {
    let file = read_tekken(path)?;
    let special_count = file.config.default_num_special_tokens;
    let regular_count = file
        .config
        .default_vocab_size
        .checked_sub(special_count)
        .context("tekken default_vocab_size is smaller than its special-token count")?;
    let table = bytes_to_unicode();
    let mut entries = Vec::with_capacity(file.vocab.len());
    for token in &file.vocab {
        if token.rank >= regular_count {
            continue;
        }
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&token.token_bytes)
            .with_context(|| format!("invalid tekken token_bytes at rank {}", token.rank))?;
        entries.push((token.rank, bytes));
    }
    entries.sort_by_key(|(rank, _)| *rank);
    anyhow::ensure!(
        entries.len() == regular_count as usize,
        "tekken vocabulary has {} entries below the regular-token bound, expected {regular_count}",
        entries.len()
    );

    let mut vocab = tokenizers::models::bpe::Vocab::default();
    for (rank, bytes) in &entries {
        vocab.insert(byte_level(bytes, &table), special_count + rank);
    }
    let specials = special_tokens(&file)?;
    for special in &specials {
        anyhow::ensure!(
            !vocab.contains_key(&special.token_str),
            "tekken special token {} collides with regular vocabulary",
            special.token_str
        );
        vocab.insert(special.token_str.clone(), special.rank);
    }
    let merges = reconstruct_merges(&entries, &table)?;
    let model = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .map_err(|e| anyhow::anyhow!("failed to build tekken BPE: {e}"))?;
    let mut tokenizer = Tokenizer::new(model);
    let split = Split::new(
        SplitPattern::Regex(file.config.pattern.clone()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| anyhow::anyhow!("invalid tekken pre-tokenization regex: {e}"))?;
    tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
        split.into(),
        ByteLevel::new(false, false, false).into(),
    ])));
    tokenizer.with_decoder(Some(ByteLevel::new(false, false, false)));
    tokenizer
        .add_special_tokens(specials.into_iter().map(|token| {
            AddedToken::from(token.token_str, token.is_control)
                .single_word(false)
                .lstrip(false)
                .rstrip(false)
                .normalized(false)
        }))
        .map_err(|e| anyhow::anyhow!("failed to register tekken special tokens: {e}"))?;
    Ok(tokenizer)
}

pub(crate) fn tekken_vocab_size(path: &Path) -> Option<usize> {
    let file = read_tekken(path).ok()?;
    Some(file.config.default_vocab_size as usize)
}

#[cfg(test)]
#[path = "tekken_tests.rs"]
mod tests;
