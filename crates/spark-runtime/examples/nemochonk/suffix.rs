// SPDX-License-Identifier: AGPL-3.0-only
//! Fast per-lane n-gram consensus suffix cache for zero-draft Tier-0 speculation.
//! Strictly scoped to a single lane's own prompt + generated tokens (no cross-session state).
use std::collections::HashMap;

const MAX_POS: usize = 4;
/// Index at most the trailing 32K prompt tokens + all generated output to keep prompt
/// ingestion under ~1 ms even on 262K-1M prompts.
const MAX_PROMPT_INDEX: usize = 32768;

#[derive(Clone, Copy, Default)]
struct SmallPos {
    pos: [u32; MAX_POS],
    len: u8,
}

impl SmallPos {
    #[inline]
    fn push(&mut self, p: u32) {
        let n = self.len as usize;
        if n < MAX_POS {
            self.pos[n] = p;
            self.len = (n + 1) as u8;
        } else {
            self.pos[0] = self.pos[1];
            self.pos[1] = self.pos[2];
            self.pos[2] = self.pos[3];
            self.pos[3] = p;
        }
    }

    #[inline]
    fn slice(&self) -> &[u32] {
        &self.pos[..self.len as usize]
    }
}

#[inline]
fn hash2(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | (b as u64)
}

#[inline]
fn hash3(a: u32, b: u32, c: u32) -> u64 {
    let mut h = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = h.rotate_left(27).wrapping_add(c as u64);
    h.wrapping_mul(0x94d0_49bb_1331_11eb)
}

#[inline]
fn hash4(a: u32, b: u32, c: u32, d: u32) -> u64 {
    let mut h = hash3(a, b, c);
    h ^= (d as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h.rotate_left(31).wrapping_mul(0xbf58_476d_1ce4_e5b9)
}

pub(super) struct SuffixCache {
    tokens: Vec<u32>,
    idx4: HashMap<u64, SmallPos>,
    idx3: HashMap<u64, SmallPos>,
    idx2: HashMap<u64, SmallPos>,
}

impl SuffixCache {
    pub(super) fn from_prompt(prompt: &[u32]) -> Self {
        let start = prompt.len().saturating_sub(MAX_PROMPT_INDEX);
        let tail = &prompt[start..];
        let cap = tail.len().min(8192);
        let mut cache = Self {
            tokens: Vec::with_capacity(tail.len() + 256),
            idx4: HashMap::with_capacity(cap),
            idx3: HashMap::with_capacity(cap),
            idx2: HashMap::with_capacity(cap / 2),
        };
        for &tok in tail {
            cache.push(tok);
        }
        cache
    }

    #[inline]
    pub(super) fn push(&mut self, tok: u32) {
        let pos = self.tokens.len();
        self.tokens.push(tok);
        if pos >= 1 {
            let k2 = hash2(self.tokens[pos - 1], tok);
            self.idx2.entry(k2).or_default().push(pos as u32);
        }
        if pos >= 2 {
            let k3 = hash3(self.tokens[pos - 2], self.tokens[pos - 1], tok);
            self.idx3.entry(k3).or_default().push(pos as u32);
        }
        if pos >= 3 {
            let k4 = hash4(
                self.tokens[pos - 3],
                self.tokens[pos - 2],
                self.tokens[pos - 1],
                tok,
            );
            self.idx4.entry(k4).or_default().push(pos as u32);
        }
    }

    #[inline]
    pub(super) fn tail_slice(&self, max_len: usize) -> &[u32] {
        let start = self.tokens.len().saturating_sub(max_len);
        &self.tokens[start..]
    }

    /// Propose up to `max_k` (<= 15) high-confidence continuation tokens from exact prior
    /// suffix matches in this lane's own token history. Returns `(tokens, match_ngram_len)`.
    pub(super) fn propose(&self, max_k: usize) -> (Vec<u32>, usize) {
        let n = self.tokens.len();
        let max_k = max_k.min(15);
        if n < 4 || max_k < 2 {
            return (Vec::new(), 0);
        }
        let end = n - 1;

        // 1. 4-gram+ longest exact match (checks backward up to 8 tokens to rank longest first).
        let k4 = hash4(
            self.tokens[end - 3],
            self.tokens[end - 2],
            self.tokens[end - 1],
            self.tokens[end],
        );
        if let Some(sp) = self.idx4.get(&k4) {
            let mut best_len = 0usize;
            let mut best_pos: [usize; MAX_POS] = [0; MAX_POS];
            let mut best_cnt = 0usize;
            for &p_u32 in sp.slice() {
                let p = p_u32 as usize;
                if p >= end || p + 1 >= n || p < 3 {
                    continue;
                }
                if self.tokens[p] != self.tokens[end]
                    || self.tokens[p - 1] != self.tokens[end - 1]
                    || self.tokens[p - 2] != self.tokens[end - 2]
                    || self.tokens[p - 3] != self.tokens[end - 3]
                {
                    continue;
                }
                let mut mlen = 4usize;
                while mlen < 12 && p >= mlen && self.tokens[p - mlen] == self.tokens[end - mlen] {
                    mlen += 1;
                }
                if mlen > best_len {
                    best_len = mlen;
                    best_pos[0] = p;
                    best_cnt = 1;
                } else if mlen == best_len && best_cnt < MAX_POS {
                    best_pos[best_cnt] = p;
                    best_cnt += 1;
                }
            }
            if best_cnt > 0 {
                // If multiple longest matches tie, prefer their unanimous prefix when >= 2;
                // otherwise take the most recent longest match (last entry in SmallPos).
                let out = self.consensus_or_recent(&best_pos[..best_cnt], max_k, true);
                if out.len() >= 2 {
                    return (out, best_len);
                }
            }
        }

        // 2. 3-gram exact match.
        let k3 = hash3(self.tokens[end - 2], self.tokens[end - 1], self.tokens[end]);
        if let Some(sp) = self.idx3.get(&k3) {
            let mut cands = [0usize; MAX_POS];
            let mut cnt = 0usize;
            for &p_u32 in sp.slice() {
                let p = p_u32 as usize;
                if p >= end || p + 1 >= n || p < 2 {
                    continue;
                }
                if self.tokens[p] == self.tokens[end]
                    && self.tokens[p - 1] == self.tokens[end - 1]
                    && self.tokens[p - 2] == self.tokens[end - 2]
                {
                    cands[cnt] = p;
                    cnt += 1;
                }
            }
            if cnt == 1 {
                let p = cands[0];
                let avail = (end - p).min(max_k.min(5));
                if avail >= 2 {
                    return (self.tokens[p + 1..p + 1 + avail].to_vec(), 3);
                }
            } else if cnt >= 2 {
                // Require consensus across the matches (or across the 2 most recent) for >= 2 tokens.
                let out = self.consensus_or_recent(&cands[..cnt], max_k.min(7), false);
                if out.len() >= 2 {
                    return (out, 3);
                }
            }
        }

        // 3. 2-gram strict consensus match (>= 2 prior occurrences agreeing on >= 2 tokens).
        let k2 = hash2(self.tokens[end - 1], self.tokens[end]);
        if let Some(sp) = self.idx2.get(&k2) {
            let mut cands = [0usize; MAX_POS];
            let mut cnt = 0usize;
            for &p_u32 in sp.slice() {
                let p = p_u32 as usize;
                if p >= end || p + 1 >= n || p < 1 {
                    continue;
                }
                if self.tokens[p] == self.tokens[end] && self.tokens[p - 1] == self.tokens[end - 1]
                {
                    cands[cnt] = p;
                    cnt += 1;
                }
            }
            if cnt >= 2 {
                let out = self.consensus_or_recent(&cands[..cnt], max_k.min(5), false);
                if out.len() >= 2 {
                    return (out, 2);
                }
            }
        }

        (Vec::new(), 0)
    }

    fn consensus_or_recent(
        &self,
        positions: &[usize],
        max_k: usize,
        fallback_recent: bool,
    ) -> Vec<u32> {
        let end = self.tokens.len() - 1;
        if positions.len() == 1 {
            let p = positions[0];
            let avail = (end - p).min(max_k);
            return self.tokens[p + 1..p + 1 + avail].to_vec();
        }
        // Compute unanimous continuation across all matched positions.
        let mut out = Vec::with_capacity(max_k);
        for step in 1..=max_k {
            let mut agreed: Option<u32> = None;
            let mut ok = true;
            for &p in positions {
                if p + step > end {
                    ok = false;
                    break;
                }
                let tok = self.tokens[p + step];
                match agreed {
                    None => agreed = Some(tok),
                    Some(prev) if prev != tok => {
                        ok = false;
                        break;
                    }
                    _ => {}
                }
            }
            if ok && let Some(tok) = agreed {
                out.push(tok);
            } else {
                break;
            }
        }
        if out.len() >= 2 || !fallback_recent {
            return out;
        }
        // For >= 4-gram matches, even if older occurrence diverged, the most recent occurrence
        // is usually a fresh copy-paste/code repeat.
        let p = *positions.last().unwrap();
        let avail = (end - p).min(max_k.min(4));
        self.tokens[p + 1..p + 1 + avail].to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposes_longest_4gram_and_consensus_2gram() {
        let mut sc = SuffixCache::from_prompt(&[10, 20, 30, 40, 50, 60, 70, 80, 99]);
        for &t in &[10, 20, 30, 40] {
            sc.push(t);
        }
        let (prop, mlen) = sc.propose(7);
        assert_eq!(mlen, 4);
        assert_eq!(prop, vec![50, 60, 70, 80, 99, 10, 20]);

        // Unanimous 2-gram across two prior occurrences.
        let mut sc2 = SuffixCache::from_prompt(&[1, 2, 3, 4, 5, 9, 1, 2, 3, 4, 5, 8, 1, 2]);
        let (prop2, mlen2) = sc2.propose(5);
        assert_eq!(mlen2, 2);
        assert_eq!(prop2, vec![3, 4, 5]);
        // Divergent 2-gram (and no 3-gram match) must NOT propose.
        let sc3 = SuffixCache::from_prompt(&[1, 2, 3, 4, 9, 1, 2, 7, 8, 10, 1, 2]);
        let (prop3, _) = sc3.propose(5);
        assert!(prop3.is_empty());
        sc2.push(3);
    }
}
