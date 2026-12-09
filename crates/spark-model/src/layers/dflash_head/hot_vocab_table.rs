// SPDX-License-Identifier: AGPL-3.0-only

//! The frequency-ranked 49,152-token hot-vocab table for Qwen4-35B-A3B.
//!
//! `hot_vocab_qwen4_49k.bin` is the strictly-ascending `u32` token-id list
//! from `Alssndr0/qwen4-35b-a3b-spark-vllm`'s `files/data/hot49152_mix.pt`
//! (Apache-2.0 — a pure list of token IDs built from coding-agent/Python/Rust
//! token frequencies; it contains no text). Upstream notice: "Qwen4-35B-A3B
//! spark/vLLM draft vocabulary — hot49152_mix". The IDs are stored here as
//! unsigned LEB128 deltas (`ids[i] - ids[i-1]`), which packs the 196,608-byte
//! i64 list into ~49 KB.

/// Length of the Qwen4-35B-A3B frequency-ranked hot-vocab table.
pub(super) const QWEN4_HOT49K_LEN: usize = 49_152;

/// Decode the packed hot49k table. `Ok(Some(ids))` iff `vocab_size` is a
/// Qwen4-35B-A3B vocabulary (`248_077` padded to `248_320` on some builds);
/// `Ok(None)` on any other vocabulary so non-Qwen4 drafters keep their
/// prefix+tail table.
pub(super) fn decode_qwen4_hot49k(vocab_size: usize) -> anyhow::Result<Option<Vec<u32>>> {
    if vocab_size != 248_077 && vocab_size != 248_320 {
        return Ok(None);
    }
    const BLOB: &[u8] = include_bytes!("hot_vocab_qwen4_49k.bin");
    let mut ids = Vec::with_capacity(QWEN4_HOT49K_LEN);
    let mut prev: u32 = 0;
    let mut shift = 0u32;
    let mut cur: u32 = 0;
    for &b in BLOB {
        cur |= ((b & 0x7f) as u32).checked_shl(shift).unwrap_or(0);
        if b & 0x80 == 0 {
            let id = prev
                .checked_add(cur)
                .ok_or_else(|| anyhow::anyhow!("hot49k delta overflow"))?;
            anyhow::ensure!(
                id > prev || (ids.is_empty() && id == 0),
                "hot49k not strictly ascending at {}",
                ids.len()
            );
            anyhow::ensure!(
                (id as usize) < vocab_size,
                "hot49k id {id} >= vocab {vocab_size}"
            );
            ids.push(id);
            prev = id;
            cur = 0;
            shift = 0;
        } else {
            shift += 7;
            anyhow::ensure!(shift < 32, "hot49k delta too wide");
        }
    }
    anyhow::ensure!(shift == 0, "hot49k truncated LEB128");
    anyhow::ensure!(
        ids.len() == QWEN4_HOT49K_LEN,
        "hot49k len {} != {QWEN4_HOT49K_LEN}",
        ids.len()
    );
    Ok(Some(ids))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_all_49152_strictly_ascending() {
        let ids = decode_qwen4_hot49k(248_077).unwrap().unwrap();
        assert_eq!(ids.len(), 49_152);
        assert_eq!(ids[0], 0);
        assert_eq!(*ids.last().unwrap(), 248_076);
        assert!(ids.windows(2).all(|w| w[0] < w[1]));
        // All 33 Qwen special tail tokens are covered.
        for t in 248_044u32..=248_076 {
            assert!(ids.binary_search(&t).is_ok(), "missing special {t}");
        }
    }

    #[test]
    fn padded_vocab_also_served() {
        assert!(decode_qwen4_hot49k(248_320).unwrap().is_some());
    }

    #[test]
    fn other_vocabs_decline() {
        assert!(decode_qwen4_hot49k(151_936).unwrap().is_none());
        assert!(decode_qwen4_hot49k(32_000).unwrap().is_none());
    }
}
