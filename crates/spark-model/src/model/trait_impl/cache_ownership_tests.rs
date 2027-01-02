// SPDX-License-Identifier: AGPL-3.0-only

//! Random turns through the real prefill, cache and free entry points, against
//! a model of what the prefix cache must hold: every whole block a turn
//! published stays matchable until it is evicted, however later turns that
//! share it end, and every block has exactly as many owners as hold it.

use super::fixture::{CALLER, Fixture};
use crate::model::block_mgmt::alloc_block_evicting;
use crate::traits::{Model, SequenceState};
use spark_runtime::kv_cache::{KvCacheConfig, KvCacheDtype, PagedKvCache};
use std::collections::BTreeSet;

pub(super) const BS: usize = 4;
/// The fixture's prefill arena.
const MAX_CHUNK: usize = 8;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }
}

struct Turn {
    /// The prompt, then the reply this turn will decode.
    tokens: Vec<u32>,
    prompt: usize,
    prefilled: usize,
    seq: SequenceState,
}

/// Few distinct blocks, so turns keep sharing prefixes and diverging.
fn conversation(rng: &mut Rng) -> Vec<u32> {
    let len = 6 + rng.below(26);
    let mut tokens = Vec::new();
    while tokens.len() < len {
        let id = rng.below(2) as u32;
        tokens.extend([id, id + 2, id, id + 4]);
    }
    tokens.truncate(len);
    tokens
}

fn publish(published: &mut BTreeSet<Vec<u32>>, tokens: &[u32]) {
    for end in (BS..=tokens.len()).step_by(BS) {
        published.insert(tokens[..end].to_vec());
    }
}

pub(super) fn fixture(blocks: usize) -> Fixture {
    let mut f = Fixture::with_tail_split(1, 1, 0);
    f.disable_capture();
    f.model.config.layer_types = vec![atlas_core::config::LayerType::FullAttention];
    let config = KvCacheConfig {
        block_size: BS,
        num_kv_heads: 1,
        head_dim: 512,
        num_layers: 1,
        dtype: KvCacheDtype::Bf16,
        layer_dtypes: vec![],
        layer_dims: vec![],
        cache_blocks_per_seq: None,
    };
    *f.model.kv_cache.lock() = PagedKvCache::new(config, blocks, f.model.gpu.as_ref()).unwrap();
    f
}

#[test]
fn a_published_block_stays_matchable_however_other_turns_end() {
    random_turns(128, true);
}

/// Too few blocks for the turns: prefills evict, or fail for want of a block.
#[test]
fn every_block_keeps_its_owners_when_the_pool_runs_out() {
    random_turns(14, false);
}

fn random_turns(pool: usize, roomy: bool) {
    for seed in 1..=300u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let f = fixture(pool);
        let cache = &f.model.prefix_cache;
        let mut published = BTreeSet::new();
        let mut live: Vec<Turn> = Vec::new();
        let mut log = Vec::new();
        for step in 0..40 {
            let start = live.len() < 3 && step < 30;
            if start && (live.is_empty() || rng.below(3) == 0) {
                let tokens = conversation(&mut rng);
                let prompt = 5 + rng.below(tokens.len() - 5);
                log.push(format!("start {tokens:?} prompt {prompt}"));
                let seq = Fixture::sequence();
                live.push(Turn {
                    tokens,
                    prompt,
                    prefilled: 0,
                    seq,
                });
            } else if !live.is_empty() {
                let i = rng.below(live.len());
                let t = &mut live[i];
                if t.prefilled < t.prompt && rng.below(6) > 0 {
                    let left = t.prompt - t.prefilled;
                    let mut len = left.min(MAX_CHUNK);
                    // The fixture prefills several tokens at a time, no single one.
                    if left - len == 1 {
                        len -= 1;
                    }
                    let last = len == left;
                    log.push(format!("prefill {i}: {len} at {}", t.prefilled));
                    let r = f.model.prefill_chunk(
                        &t.tokens[..t.prompt],
                        &mut t.seq,
                        t.prefilled,
                        len,
                        last,
                        CALLER,
                    );
                    t.prefilled += len;
                    match r {
                        Ok(_) if last => publish(&mut published, &t.tokens[..t.prompt]),
                        Ok(_) => {}
                        // A single uncached token, or no block left: the turn ends.
                        Err(_) => {
                            log.push(format!("  failed; free {i}"));
                            let mut t = live.swap_remove(i);
                            f.model.free_sequence(&mut t.seq).unwrap();
                        }
                    }
                } else {
                    let mut t = live.swap_remove(i);
                    if t.prefilled == t.prompt {
                        while t.seq.block_table.len() * BS < t.tokens.len() {
                            let mut kv = f.model.kv_cache.lock();
                            let (cache, gpu) = (cache.as_ref(), f.model.gpu.as_ref());
                            let at = t.seq.block_table.len();
                            match alloc_block_evicting(&mut kv, cache, gpu, at) {
                                Some(block) => t.seq.block_table.push(block),
                                None => break,
                            }
                        }
                        // The reply stops where the blocks did.
                        t.tokens.truncate(t.seq.block_table.len() * BS);
                        t.seq.tokens = t.tokens.clone();
                        t.seq.seq_len = t.tokens.len();
                        // An engine error or a swap-out frees without caching.
                        if rng.below(3) > 0 {
                            log.push(format!("finish {i}"));
                            f.model.cache_sequence(&t.seq);
                            publish(&mut published, &t.tokens);
                        } else {
                            log.push(format!("free {i} uncached"));
                        }
                    } else {
                        log.push(format!("cancel {i}"));
                    }
                    f.model.free_sequence(&mut t.seq).unwrap();
                }
            }
            // Every live turn owns its blocks, and nobody else's are free.
            let kv = f.model.kv_cache.lock();
            let mut holders = vec![0; pool];
            for block in live.iter().flat_map(|t| &t.seq.block_table) {
                holders[*block as usize] += 1;
            }
            for (block, &held) in holders.iter().enumerate() {
                let refs = kv.ref_count(block as u32);
                let owned = refs == held || refs == held + 1; // + the cache's
                assert!(
                    owned,
                    "seed {seed}: block {block} has {refs}, held {held}: {log:#?}"
                );
            }
            let used = (0..pool as u32).filter(|&b| kv.ref_count(b) > 0).count();
            assert_eq!(kv.num_free_blocks(), pool - used, "seed {seed}: {log:#?}");
            drop(kv);
            for path in published.iter().filter(|_| roomy) {
                let matched = cache.peek_matched_tokens(path, BS, 0);
                assert_eq!(matched, path.len(), "seed {seed}: {path:?} after {log:#?}");
            }
        }
        for mut t in live {
            f.model.free_sequence(&mut t.seq).unwrap();
        }
        // Nobody is left: every node goes, and takes its block with it.
        let evicted = cache.evict(usize::MAX);
        let mut kv = f.model.kv_cache.lock();
        f.model.apply_evicted(evicted, &mut kv);
        assert_eq!(cache.stats().0, 0, "seed {seed}: {log:#?}");
        assert_eq!(kv.num_free_blocks(), pool, "seed {seed}: {log:#?}");
    }
}
