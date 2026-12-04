// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

#[test]
fn verify_checkpoint_discards_rejected_cache_rows_and_replays_only_the_prefix() {
    for accepted in [1, 2, 4] {
        let m = model();
        let stream = m.default_stream();
        let mut seq = m.alloc_sequence().unwrap();
        m.prefill(&[1, 2], &mut seq, stream).unwrap();
        m.checkpoint_ssm_states(&mut seq).unwrap();
        m.decode_verify(&[3, 4, 5, 6], &mut seq, stream).unwrap();
        seq.tokens.truncate(2 + accepted);
        seq.seq_len = seq.tokens.len();
        m.commit_accepted_prefix(&mut seq, accepted, 4).unwrap();
        {
            let requests = m.borrow_dependent().requests.lock();
            let data = requests[&seq.slot_idx].borrow_dependent();
            assert_eq!(data.history, seq.tokens);
            assert_eq!(data.layers[0].attn.committed_len(), seq.seq_len);
        }
        m.checkpoint_ssm_states(&mut seq).unwrap();
        m.decode_verify(&[7, 8], &mut seq, stream).unwrap();
        seq.seq_len -= 1;
        seq.tokens.pop();
        m.commit_accepted_prefix(&mut seq, 1, 2).unwrap();
        assert_eq!(seq.tokens.last(), Some(&7));
    }
}

#[test]
fn invalid_verify_commit_requires_checkpoint_and_an_exact_accepted_prefix() {
    let m = model();
    let stream = m.default_stream();
    let mut seq = m.alloc_sequence().unwrap();
    assert!(m.commit_accepted_prefix(&mut seq, 1, 1).is_err());
    m.checkpoint_ssm_states(&mut seq).unwrap();
    m.decode_verify(&[1, 2], &mut seq, stream).unwrap();
    for (accepted, rows) in [(0, 2), (3, 2), (1, 0), (1, 3), (1, 2)] {
        assert!(m.commit_accepted_prefix(&mut seq, accepted, rows).is_err());
        assert_eq!(seq.tokens, [1, 2]);
    }
    seq.tokens.pop();
    seq.seq_len -= 1;
    m.commit_accepted_prefix(&mut seq, 1, 2).unwrap();
    assert_eq!(
        m.borrow_dependent().requests.lock()[&seq.slot_idx]
            .borrow_dependent()
            .history,
        [1]
    );
}

#[test]
fn multi_row_prefill_and_verify_preserve_history_and_expose_all_logits() {
    let m = model();
    let stream = m.default_stream();
    let mut seq = m.alloc_sequence().unwrap();
    assert!(
        m.prefill_chunk(&[1, 2, 3, 4], &mut seq, 0, 2, false, stream)
            .unwrap()
            .is_null()
    );
    assert_eq!(seq.seq_len, 2);
    assert_eq!(
        m.prefill_chunk(&[1, 2, 3, 4], &mut seq, 2, 2, true, stream)
            .unwrap(),
        m.logits_buffer_ptr()
    );
    let ids = m.decode_verify(&[5, 6], &mut seq, stream).unwrap();
    assert_eq!(ids.len(), 2);
    assert_eq!(m.logits_buffer_ptr(), m.borrow_dependent().multi.logits);
    assert_eq!(seq.tokens, [1, 2, 3, 4, 5, 6]);
    let requests = m.borrow_dependent().requests.lock();
    let data = requests[&seq.slot_idx].borrow_dependent();
    assert_eq!(data.history, seq.tokens);
    assert_eq!(data.layers[0].attn.committed_len(), 6);
    drop(requests);
    m.decode(7, &mut seq, stream).unwrap();
    assert_eq!(m.logits_buffer_ptr(), m.borrow_dependent().logits);
}

#[test]
fn verify_rejects_empty_invalid_or_over_capacity_before_state_advances() {
    let m = model();
    let stream = m.default_stream();
    let mut seq = m.alloc_sequence().unwrap();
    for tokens in [vec![], vec![1, 64], vec![1; 9]] {
        assert!(m.decode_verify(&tokens, &mut seq, stream).is_err());
        assert_eq!(seq.seq_len, 0);
        assert!(
            m.borrow_dependent().requests.lock()[&seq.slot_idx]
                .borrow_dependent()
                .history
                .is_empty()
        );
    }
    m.prefill(&[1, 2], &mut seq, stream).unwrap();
    seq.seq_len = 1;
    assert!(m.decode_verify(&[3, 4], &mut seq, stream).is_err());
    assert_eq!(
        m.borrow_dependent().requests.lock()[&seq.slot_idx]
            .borrow_dependent()
            .history,
        [1, 2]
    );
}

#[test]
fn logits_are_skipped_on_nonfinal_chunks_and_single_sequence_capacity_is_enforced() {
    let m = model();
    let stream = m.default_stream();
    let mut seq = m.alloc_sequence().unwrap();
    let first = m
        .prefill_chunk(&[1, 2, 3], &mut seq, 0, 2, false, stream)
        .unwrap();
    assert!(first.is_null());
    assert_eq!(
        m.borrow_dependent()
            .head_rows
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    let last = m
        .prefill_chunk(&[1, 2, 3], &mut seq, 2, 1, true, stream)
        .unwrap();
    assert!(!last.is_null());
    assert_eq!(
        m.borrow_dependent()
            .head_rows
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );
    assert!(
        m.decode_verify(&[4, 5, 6, 7, 8, 9], &mut seq, stream)
            .is_err()
    );
    assert_eq!(seq.seq_len, 3);
}

#[test]
fn chunk_aligned_prefix_cache_saves_nonfinal_boundaries_and_restores_across_requests() {
    let mut m = model();
    m.enable_prefix_caching().unwrap();
    let stream = m.default_stream();

    // Turn 1: prefill [1, 2, 3, 4, 5, 6] in 2-token chunks ([0..2], [2..4], [4..6]).
    // Non-final chunk [2..4] is the last non-final chunk boundary (4 + 2 >= 6),
    // so prefix_cache saves snapshot [1, 2, 3, 4] at pos=4.
    let mut s1 = m.alloc_sequence().unwrap();
    assert!(
        m.prefill_chunk(&[1, 2, 3, 4, 5, 6], &mut s1, 0, 2, false, stream)
            .unwrap()
            .is_null()
    );
    assert!(
        m.prefill_chunk(&[1, 2, 3, 4, 5, 6], &mut s1, 2, 2, false, stream)
            .unwrap()
            .is_null()
    );
    assert!(
        !m.prefill_chunk(&[1, 2, 3, 4, 5, 6], &mut s1, 4, 2, true, stream)
            .unwrap()
            .is_null()
    );
    assert_eq!(s1.cached_prefix_tokens, 0);
    assert_eq!(m.borrow_dependent().prefix_cache.lock().len(), 1);
    assert_eq!(
        m.borrow_dependent().prefix_cache.lock()[0]
            .borrow_dependent()
            .history,
        [1, 2, 3, 4]
    );
    m.free_sequence(&mut s1).unwrap();

    // Turn 2: [1, 2, 3, 4, 7, 8] hits the 4-token snapshot at chunk 0, skips
    // chunks [0..2] and [2..4], and only computes [4..6] ([7, 8]).
    let mut s2 = m.alloc_sequence().unwrap();
    assert!(
        m.prefill_chunk(&[1, 2, 3, 4, 7, 8], &mut s2, 0, 2, false, stream)
            .unwrap()
            .is_null()
    );
    assert_eq!(s2.cached_prefix_tokens, 2);
    assert_eq!(s2.seq_len, 2);
    // Underlying request state was restored directly to pos=4 at chunk 0.
    assert_eq!(m.borrow_dependent().restored_len(s2.slot_idx), 4);
    assert!(
        m.prefill_chunk(&[1, 2, 3, 4, 7, 8], &mut s2, 2, 2, false, stream)
            .unwrap()
            .is_null()
    );
    assert_eq!(s2.cached_prefix_tokens, 4);
    assert_eq!(s2.seq_len, 4);
    assert!(
        !m.prefill_chunk(&[1, 2, 3, 4, 7, 8], &mut s2, 4, 2, true, stream)
            .unwrap()
            .is_null()
    );
    assert_eq!(s2.tokens, [1, 2, 3, 4, 7, 8]);
    assert_eq!(
        m.borrow_dependent().requests.lock()[&s2.slot_idx]
            .borrow_dependent()
            .history,
        [1, 2, 3, 4, 7, 8]
    );
    assert_eq!(
        m.borrow_dependent().requests.lock()[&s2.slot_idx]
            .borrow_dependent()
            .layers[0]
            .attn
            .committed_len(),
        6
    );
    m.free_sequence(&mut s2).unwrap();
}

#[test]
fn prefix_cache_synchronizes_worker_rank_via_save_and_restore_wire_commands() {
    let gpu = MockGpuBackend::new();
    let weights = store(&gpu);
    let mut c = config();
    c.tp_world_size = 2;
    c.ep_world_size = 2;
    c.tp_rank = 1;
    c.ep_rank = 1;
    let comm = Arc::new(StopComm(Mutex::new(Vec::new()), 1));
    let m = Hy4Model::new(c, weights, Box::new(gpu), Some(comm), 32, 2, 2).unwrap();
    let mut seq = m.alloc_sequence().unwrap();
    let slot = seq.slot_idx as u32;
    m.borrow_dependent()
        .requests
        .lock()
        .get_mut(&seq.slot_idx)
        .unwrap()
        .with_dependent_mut(|_, data| {
            data.history = vec![11, 12, 13, 14];
        });

    let write_cmd = |words: [u32; 4]| {
        m.borrow_owner()
            .gpu
            .copy_h2d(
                &words
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
                m.borrow_dependent().command,
            )
            .unwrap();
    };
    write_cmd([super::prefix_cache::PREFIX_SAVE, slot, 4, 0]);
    assert!(m.ep_worker_step(&mut []).unwrap());
    assert_eq!(m.borrow_dependent().prefix_cache.lock().len(), 1);
    m.free_sequence(&mut seq).unwrap();

    let mut seq2 = m.alloc_sequence().unwrap();
    let slot2 = seq2.slot_idx as u32;
    write_cmd([super::prefix_cache::PREFIX_RESTORE, slot2, 4, 0]);
    assert!(m.ep_worker_step(&mut []).unwrap());
    let requests = m.borrow_dependent().requests.lock();
    let data = requests[&seq2.slot_idx].borrow_dependent();
    assert_eq!(data.history, [11, 12, 13, 14]);
    drop(requests);
    m.free_sequence(&mut seq2).unwrap();
}

#[test]
fn multi_sequence_decode_and_verify_batched_advance_and_rollback_slots_independently() {
    let gpu = MockGpuBackend::new();
    let weights = store(&gpu);
    let m = Hy4Model::new(config(), weights, Box::new(gpu), None, 32, 2, 2).unwrap();
    let stream = m.default_stream();
    let mut s0 = m.alloc_sequence().unwrap();
    let mut s1 = m.alloc_sequence().unwrap();
    m.prefill(&[1, 2], &mut s0, stream).unwrap();
    m.prefill(&[3, 4, 5], &mut s1, stream).unwrap();

    // Shared-trunk decode_batch across 2 sequences.
    let logits = m
        .decode_batch(&[6, 7], &mut [&mut s0, &mut s1], stream)
        .unwrap();
    assert_eq!(logits, m.borrow_dependent().batch_logits);
    assert_eq!(s0.tokens, [1, 2, 6]);
    assert_eq!(s1.tokens, [3, 4, 5, 7]);

    // Shared-trunk decode_verify_batched across 2 sequences with independent rollback.
    assert!(m.can_batch_verify(&[3, 2]));
    m.checkpoint_ssm_states(&mut s0).unwrap();
    m.checkpoint_ssm_states(&mut s1).unwrap();
    let picks = m
        .decode_verify_batched(
            &[8, 9, 10, 11, 12],
            &[3, 2],
            &mut [&mut s0, &mut s1],
            stream,
        )
        .unwrap();
    assert_eq!(picks.len(), 5);
    assert_eq!(m.logits_buffer_ptr(), m.borrow_dependent().multi.logits);

    // s0 accepts 2 of 3 rows; s1 accepts all 2 rows.
    s0.tokens.pop();
    s0.seq_len -= 1;
    m.commit_accepted_prefix(&mut s0, 2, 3).unwrap();
    m.commit_accepted_prefix(&mut s1, 2, 2).unwrap();
    let requests = m.borrow_dependent().requests.lock();
    assert_eq!(
        requests[&s0.slot_idx].borrow_dependent().history,
        [1, 2, 6, 8, 9]
    );
    assert_eq!(
        requests[&s0.slot_idx].borrow_dependent().layers[0]
            .attn
            .committed_len(),
        5
    );
    assert_eq!(
        requests[&s1.slot_idx].borrow_dependent().history,
        [3, 4, 5, 7, 11, 12]
    );
    assert_eq!(
        requests[&s1.slot_idx].borrow_dependent().layers[0]
            .attn
            .committed_len(),
        6
    );
}
