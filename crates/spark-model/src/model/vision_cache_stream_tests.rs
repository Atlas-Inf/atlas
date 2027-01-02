// SPDX-License-Identifier: AGPL-3.0-only

//! The per-chunk encode on a real model with a recording mock backend: when it
//! may rewrite the shared encoder buffer, and how long a sequence keeps its
//! pixels.

// The real model and recording layer of `prefill_stream_tests`.
#[allow(clippy::duplicate_mod)]
#[path = "trait_impl/prefill_stream_test_fixture.rs"]
mod fixture;

use fixture::{CALLER, DEFAULT, Fixture, Order};

use crate::layers::vision_encoder::IMAGE_PAD_TOKEN_ID as PAD;
use crate::layers::vision_encoder::glm::test_tower;
use crate::layers::{VisionEncoder, VisionTower};
use crate::traits::Model;

/// A single-rank fixture with the tiny GLM tower and one staged 64-row image
/// whose placeholders sit at positions 4..68 of a 72-token prompt.
fn staged() -> (Fixture, Vec<u32>) {
    let mut f = Fixture::new(1, 1, 0);
    let tower = VisionEncoder::new_glm(
        Some(test_tower::weights()),
        &test_tower::config(),
        test_tower::capacity(),
        f.model.gpu.as_ref(),
    )
    .unwrap();
    f.model.vision_encoder = Some(VisionTower::Qwen(Box::new(tower)));
    let item = test_tower::image(16);
    f.seq.vision.grids = vec![(1, 8, 8)];
    f.seq.vision.hashes = vec![item.content_hash];
    f.seq.vision.items = vec![item];
    f.seq.vision.deferred = true;
    let tokens: Vec<u32> = [1, 2, 3, 4]
        .into_iter()
        .chain(std::iter::repeat_n(PAD, 64))
        .chain([5, 6, 7, 8])
        .collect();
    (f, tokens)
}

#[test]
fn a_chunk_encode_waits_for_the_prefill_stream_before_rewriting_buf_out() {
    // The previous chunk's splice copies out of `buf_out` on the prefill
    // stream (another sequence's, once image prompts interleave); the encoder
    // writes `buf_out` on the default stream. Draining only the default
    // stream would let the encode overwrite rows a queued splice still reads.
    let (mut f, tokens) = staged();
    f.seq.prefix_lookup_applied = true;
    f.order();
    f.model
        .vision_encode_chunk_items(&mut f.seq, &tokens, 0, tokens.len(), CALLER)
        .unwrap();
    let order = f.order();
    assert_eq!(
        order.first(),
        Some(&Order::Sync(CALLER)),
        "the prefill stream drains before the encode: {order:?}"
    );
    assert!(
        order.contains(&Order::Sync(DEFAULT)),
        "the rows complete before the splice"
    );
    assert_eq!(f.seq.vision.rows_encoded, 64);
}

#[test]
fn no_chunk_encodes_before_the_chunk_zero_lookup() {
    // Chunk 0's items are encoded inside its prefix lookup, once the cached
    // prefix is known; a batched path that embeds before its lookup must not
    // encode them early under an unresolved `computed_from`.
    let (mut f, tokens) = staged();
    f.order();
    f.model
        .vision_encode_chunk_items(&mut f.seq, &tokens, 0, tokens.len(), CALLER)
        .unwrap();
    assert!(f.order().is_empty(), "nothing launched or drained");
    assert_eq!(f.seq.vision.rows_encoded, 0);
}

#[test]
fn the_pixels_are_released_once_the_last_prompt_chunk_succeeds() {
    // A sequence keeps decoding for minutes after its prefill; its staged
    // images (tens of MB per still, far more per video) must not ride along.
    let (mut f, _) = staged();
    f.seq.vision.deferred = false;
    let text = [1, 2, 3, 4];
    f.model
        .prefill_chunk(&text, &mut f.seq, 0, text.len(), true, CALLER)
        .unwrap();
    assert!(f.seq.vision.items.is_empty());
}

#[test]
fn a_glm_prefill_encodes_per_chunk_even_with_the_prefix_cache_off() {
    // Per-chunk encoding is what keeps two image prompts from sharing
    // `buf_out` across ticks; it must not depend on caching (this fixture's
    // prefix cache is `NoPrefixCaching`). An eager encode here would put
    // every row in `buf_out` at chunk 0 for later chunks to read.
    let (mut f, _) = staged();
    f.model.config.vision = Some(test_tower::config());
    f.seq.vision = Default::default();
    let image = test_tower::image(16);
    f.order();
    f.model
        .prepare_vision_embed_deferred_dispatch(&mut f.seq, vec![image])
        .unwrap();
    assert!(f.seq.vision.deferred);
    assert_eq!(f.seq.vision.rows_encoded, 0, "nothing encoded yet");
    assert_eq!(f.seq.vision.grids, vec![(1, 8, 8)]);
}

#[test]
fn every_tower_encodes_per_chunk_not_at_admission() {
    // A Qwen tower encoded at admission into the shared `buf_out`: a long
    // prompt's rows then waited there for its last chunk, and an image prompt
    // admitted meanwhile overwrote them (the long prompt answered about the
    // other image). The tower type must not matter.
    let (mut f, _) = staged();
    let mut qwen = test_tower::config();
    qwen.is_glm5_next = false;
    f.model.config.vision = Some(qwen);
    f.seq.vision = Default::default();
    let image = test_tower::image(16);
    f.order();
    f.model
        .prepare_vision_embed_deferred_dispatch(&mut f.seq, vec![image])
        .unwrap();
    assert!(f.seq.vision.deferred);
    assert_eq!(f.seq.vision.rows_encoded, 0, "nothing encoded at admission");
    assert!(f.order().is_empty(), "no encoder launch at admission");
}

#[test]
fn every_tower_keys_its_vision_prompts_for_the_prefix_cache() {
    // The key is content hashes over the placeholder runs, and both MRoPE
    // walkers position a prefill that starts after a cached image from the
    // whole prompt: nothing about it is GLM's. A Qwen image prompt was
    // uncached (every turn of a 75K-token conversation re-prefilled ~22 s).
    let (mut f, tokens) = staged();
    let mut qwen = test_tower::config();
    qwen.is_glm5_next = false;
    f.model.config.vision = Some(qwen);
    f.model.prefix_cache = Box::new(spark_runtime::radix_tree::RadixTree::new());
    f.model.stamp_vision_cache_key(&tokens, &mut f.seq);
    assert_eq!(f.seq.vision_cache_key.len(), tokens.len());
    assert!(
        f.model.pc_key(&f.seq, &tokens).is_some(),
        "the prompt is cacheable"
    );
}

#[test]
fn a_chunk_over_the_output_window_fails_alone_before_any_launch() {
    // Every rank derives a chunk's rows from the same grids, so a chunk that
    // would overrun `buf_out` must fail request-locally on each of them
    // before the encode, the stream drain or any collective — never as an
    // out-of-bounds write on one rank and a hang on the other.
    for (tp, rank) in [(1, 0), (2, 0), (2, 1)] {
        let (mut f, _) = staged();
        let mut f2 = Fixture::new(tp, 1, rank);
        f2.model.vision_encoder = f.model.vision_encoder.take();
        let window = f2.model.vision_encoder.as_ref().unwrap().output_rows();
        let side = 130; // 16900 rows past the GLM tower's 16384-row window
        assert!(side * side > window);
        f2.seq.vision.grids = vec![(1, side, side)];
        f2.seq.vision.hashes = vec![1];
        if rank == 0 {
            f2.seq.vision.items = std::mem::take(&mut f.seq.vision.items);
        }
        f2.seq.vision.deferred = true;
        f2.seq.prefix_lookup_applied = true;
        let tokens: Vec<u32> = [1, 2]
            .into_iter()
            .chain(std::iter::repeat_n(PAD, side * side))
            .chain([3])
            .collect();
        f2.order();
        let err = f2
            .model
            .vision_encode_chunk_items(&mut f2.seq, &tokens, 0, tokens.len(), CALLER)
            .unwrap_err();
        assert!(
            crate::request_local::is_request_local(&err),
            "tp={tp} rank={rank}: {err:#}"
        );
        assert!(format!("{err:#}").contains("output window"), "{err:#}");
        assert!(f2.order().is_empty(), "tp={tp} rank={rank}: nothing ran");
        assert_eq!(f2.seq.vision.rows_encoded, 0);
    }
}

#[test]
fn a_worker_waits_for_the_heads_encode_as_an_idle_receive() {
    // The head encodes (about 20 s per 2048^2 image) while the worker, which
    // holds no pixels, waits for the head's agreement word: a timed wait
    // marked the communicator unhealthy past 30 s. The worker takes that
    // word as an idle receive; the order of collectives is unchanged.
    let (_, tokens) = staged();
    let mut w = Fixture::new(2, 1, 1);
    let tower = VisionEncoder::new_glm(
        Some(test_tower::weights()),
        &test_tower::config(),
        test_tower::capacity(),
        w.model.gpu.as_ref(),
    )
    .unwrap();
    w.model.vision_encoder = Some(VisionTower::Qwen(Box::new(tower)));
    w.seq.vision.grids = vec![(1, 8, 8)];
    w.seq.vision.hashes = vec![1];
    w.seq.vision.deferred = true;
    w.seq.prefix_lookup_applied = true;
    assert_eq!(w.idle_receives(), 0);
    w.model
        .vision_encode_chunk_items(&mut w.seq, &tokens, 0, tokens.len(), CALLER)
        .unwrap();
    assert_eq!(w.idle_receives(), 1, "the agreement's rank-0 word");
    assert_eq!(w.seq.vision.rows_encoded, 64);
}

#[test]
fn a_chunk_over_a_cached_head_splices_without_rows() {
    // Issue 180 on a warm cache: item 0 (4 rows, pads 1..5) is cached whole
    // and the prefix reaches 40, inside item 1 (64 rows, pads 6..70). The
    // chunk [0, 40) computes nothing and the window is empty; it failed
    // "vision pad overlay exceeds the resident window" on every rank.
    let (mut f, _) = staged();
    let tokens: Vec<u32> = [1]
        .into_iter()
        .chain(std::iter::repeat_n(PAD, 4))
        .chain([2])
        .chain(std::iter::repeat_n(PAD, 64))
        .chain([3])
        .collect();
    f.seq.vision.grids = vec![(1, 2, 2), (1, 8, 8)];
    f.seq.vision.computed_from = 40;
    f.seq.vision.skip_rows = 4;
    f.seq.vision.rows_encoded = 0;
    f.seq.vision.rows_base = 0;
    let hidden = f.model.buffers.hidden_states();
    f.model
        .splice_vision_rows(&f.seq, &tokens, 0, 40, hidden, CALLER)
        .expect("a cached head needs no rows");
    // The computed tail needs item 1's rows: refused without them, never
    // left as raw token embeddings.
    let err = f
        .model
        .splice_vision_rows(&f.seq, &tokens, 40, tokens.len() - 40, hidden, CALLER)
        .unwrap_err();
    assert!(crate::request_local::is_request_local(&err));
    f.seq.vision.skip_rows = 0;
    f.seq.vision.grids = vec![(1, 8, 8)];
    let one: Vec<u32> = tokens[5..].to_vec();
    assert!(
        f.model
            .splice_vision_rows(&f.seq, &one, 35, one.len() - 35, hidden, CALLER)
            .is_err(),
        "no skip, no rows: still refused"
    );
}

#[test]
fn a_head_without_pixels_fails_instead_of_splicing_stale_rows() {
    // The head was told apart from a worker by holding pixels, so a head
    // whose items were gone skipped the encode and spliced whatever
    // `buf_out` held. It is told apart by rank now, and fails request-locally
    // (through the agreement on a multi-rank world).
    for tp in [1, 2] {
        let mut f = Fixture::new(tp, 1, 0);
        let tower = VisionEncoder::new_glm(
            Some(test_tower::weights()),
            &test_tower::config(),
            test_tower::capacity(),
            f.model.gpu.as_ref(),
        )
        .unwrap();
        f.model.vision_encoder = Some(VisionTower::Qwen(Box::new(tower)));
        let (_, tokens) = staged();
        f.seq.vision.grids = vec![(1, 8, 8)];
        f.seq.vision.hashes = vec![1];
        f.seq.vision.deferred = true;
        f.seq.prefix_lookup_applied = true;
        let err = f
            .model
            .vision_encode_chunk_items(&mut f.seq, &tokens, 0, tokens.len(), CALLER)
            .unwrap_err();
        assert!(
            crate::request_local::is_request_local(&err),
            "tp={tp}: {err:#}"
        );
        assert!(format!("{err:#}").contains("no pixels"), "tp={tp}: {err:#}");
        assert_eq!(f.seq.vision.rows_encoded, 0);
    }
}

#[test]
fn a_vision_sequence_releases_its_prompt_not_its_reply() {
    // Its reply is never cached (decode positions differ from a re-prefill's
    // MRoPE positions), so the radix references it holds when freed are its
    // prompt's, in key form. Releasing over the reply would drop references
    // it never took from a node another request's prompt put on the same
    // key and tokens (the next turn re-sending this reply).
    let (mut f, tokens) = staged();
    f.model.prefix_cache = Box::new(spark_runtime::radix_tree::RadixTree::new());
    f.model.stamp_vision_cache_key(&tokens, &mut f.seq);
    let key = f.seq.vision_cache_key.clone();
    f.seq.hold_radix(tokens.len()); // its prompt's insert
    f.seq.tokens = tokens.iter().copied().chain([9, 10, 11]).collect();
    assert_eq!(&*f.model.radix_held_tokens(&f.seq), &key[..]);
}

#[test]
fn a_placeholder_the_key_does_not_cover_is_never_cached() {
    // A prompt with more placeholders than its items have rows (a pasted
    // `<|image_pad|>` string) cannot be keyed: it neither looks up nor
    // inserts, as every vision prompt did before.
    let (mut f, mut tokens) = staged();
    f.model.prefix_cache = Box::new(spark_runtime::radix_tree::RadixTree::new());
    tokens.push(PAD);
    f.model.stamp_vision_cache_key(&tokens, &mut f.seq);
    assert!(f.seq.vision_cache_key.is_empty());
    assert!(f.model.pc_key(&f.seq, &tokens).is_none());
    // Text alone is its own key, keyed or not.
    assert_eq!(
        f.model.pc_key(&f.seq, &tokens[..4]).as_deref(),
        Some(&tokens[..4])
    );
}

#[test]
fn a_cache_hit_encodes_only_what_the_prefill_computes() {
    // The image (64 rows, pads 4..68) lies wholly in a cached prefix of 68:
    // the hit skips the ViT and the computed tail needs no rows.
    let (mut f, tokens) = staged();
    f.order();
    f.model
        .vision_resolve_deferred(&mut f.seq, &tokens, 68, tokens.len(), CALLER)
        .unwrap();
    // An encode drains the prefill stream before it writes `buf_out`.
    assert!(!f.order().contains(&Order::Sync(CALLER)), "nothing encoded");
    assert_eq!((f.seq.vision.skip_rows, f.seq.vision.rows_encoded), (64, 0));
    let hidden = f.model.buffers.hidden_states();
    f.model
        .splice_vision_rows(&f.seq, &tokens, 68, 4, hidden, CALLER)
        .unwrap();

    // A prefix ending inside the image (40): the image is encoded whole and
    // the computed pads 40..68 read its own rows 36..64.
    let (mut f, tokens) = staged();
    f.model
        .vision_resolve_deferred(&mut f.seq, &tokens, 40, tokens.len(), CALLER)
        .unwrap();
    assert_eq!((f.seq.vision.skip_rows, f.seq.vision.rows_encoded), (0, 64));
    let plan = crate::model::trait_impl::prefill_b::embed_chunk::vision_splice_plan(
        &tokens,
        40,
        tokens.len() - 40,
        |t| t == PAD,
        0,
        0,
        40,
        f.seq.vision.rows_base,
        f.seq.vision.rows_encoded,
    )
    .unwrap();
    let rows: Vec<usize> = plan.iter().map(|&(_, row)| row).collect();
    assert_eq!(rows, (36..64).collect::<Vec<_>>());
}
