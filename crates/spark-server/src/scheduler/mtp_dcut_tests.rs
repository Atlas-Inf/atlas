// SPDX-License-Identifier: AGPL-3.0-only

//! Tests for [`super`] (`mtp_dcut`). A sibling file via `#[path]` — the
//! `ssm_reserve.rs`/`ssm_reserve_tests.rs` idiom — so `mtp_dcut.rs` stays
//! under the 500-line cap; module position (child of `mtp_dcut`) is
//! unchanged, so `super::*` paths are untouched.
use super::*;

#[test]
fn ratio_one_retains_full_depth() {
    let c: Vec<Vec<f32>> = vec![vec![-0.1, -2.0, -3.0]; 4];
    let refs: Vec<&[f32]> = c.iter().map(|v| v.as_slice()).collect();
    assert_eq!(select(&refs, 3, 32, 1.0), vec![3, 3, 3, 3]);
}

#[test]
fn zero_ratio_keeps_the_mandatory_first_draft() {
    let c: Vec<Vec<f32>> = vec![vec![-0.1, -0.2, -0.3]; 4];
    let refs: Vec<&[f32]> = c.iter().map(|v| v.as_slice()).collect();
    assert_eq!(select(&refs, 3, 32, 0.0), vec![1, 1, 1, 1]);
}

#[test]
fn budget_spent_on_the_confident_sequence() {
    // seq 0 is confident throughout, seq 1 collapses after its first draft.
    let c = [vec![-0.01f32, -0.02, -0.03], vec![-3.0f32, -4.0, -5.0]];
    let refs: Vec<&[f32]> = c.iter().map(|v| v.as_slice()).collect();
    // 2 sequences x 2 prunable depths = 4 candidates; ratio 0.5 keeps 2,
    // both of which belong to seq 0.
    assert_eq!(select(&refs, 3, 32, 0.5), vec![3, 1]);
}

#[test]
fn retained_set_is_always_a_prefix() {
    let c = [vec![-0.1f32, -9.0, -0.001], vec![-0.2f32, -0.2, -0.2]];
    let refs: Vec<&[f32]> = c.iter().map(|v| v.as_slice()).collect();
    let r = select(&refs, 3, 32, 0.5);
    // Depth-3 of seq 0 has a WORSE survival score than depth-2 despite its
    // own high confidence, because survival is the prefix product.
    assert!(r[0] <= 2, "prefix product must dominate the local value");
    assert!(r.iter().all(|&k| (1..=3).contains(&k)));
}

#[test]
fn row_budget_is_never_exceeded() {
    let c: Vec<Vec<f32>> = vec![vec![-0.001, -0.001, -0.001]; 8];
    let refs: Vec<&[f32]> = c.iter().map(|v| v.as_slice()).collect();
    // 8 sequences, budget 24 rows: 16 committed, 8 spare -> 8 extra depths.
    let r = select(&refs, 3, 24, 1.0);
    let rows: usize = r.iter().map(|k| k + 1).sum();
    assert!(rows <= 24, "rows={rows}");
}

#[test]
fn missing_confidences_are_never_pruned() {
    let empty: Vec<f32> = Vec::new();
    let c = [vec![-5.0f32, -5.0, -5.0], empty];
    let refs: Vec<&[f32]> = c.iter().map(|v| v.as_slice()).collect();
    assert_eq!(select(&refs, 3, 32, 0.5), vec![1, 3]);
}

#[test]
fn chunk_ranges_reproduce_the_uniform_caps() {
    // Every default-ladder-reachable shape is a SINGLE chunk — true under
    // the old 64-row budget too, so the 96 and 128 widenings are
    // default-inert.
    assert_eq!(chunk_ranges(&[4; 8], 32), vec![(0, 8)]);
    assert_eq!(chunk_ranges(&[3; 8], 32), vec![(0, 8)]);
    // The 16:2 default rung: [3; 16] = 48 rows, one chunk.
    assert_eq!(chunk_ranges(&[3; 16], 32), vec![(0, 16)]);
    assert_eq!(chunk_ranges(&[2; 16], 32), vec![(0, 16)]);
    // The 32:1 rung: one chunk up to n=32 (R = 64).
    assert_eq!(chunk_ranges(&[2; 17], 32), vec![(0, 17)]);
    assert_eq!(chunk_ranges(&[2; 32], 32), vec![(0, 32)]);
}

#[test]
fn chunk_ranges_seq_cap_derives_from_the_row_budget() {
    // Depth above n=8 (env-ladder / ragged-D-Cut shapes) is no longer
    // serialized into 8-wide chunks: the row budget is the only bound.
    // rows=3: 128/3 = 42 seqs — 16:2, 24:2, 32:2 are each ONE chunk
    // (sequence count is separately bounded by the model, 32 here).
    assert_eq!(chunk_ranges(&[3; 21], 32), vec![(0, 21)]);
    assert_eq!(chunk_ranges(&[3; 24], 32), vec![(0, 24)]);
    assert_eq!(chunk_ranges(&[3; 32], 32), vec![(0, 32)]);
    // ... and at most VERIFY_WY_TABLE_SEQS (32) sequences a chunk.
    assert_eq!(chunk_ranges(&[3; 42], 32), vec![(0, 32), (32, 42)]);
    assert_eq!(chunk_ranges(&[2; 64], 32), vec![(0, 32), (32, 64)]);
    // rows=4: 128/4 = 32 seqs.
    assert_eq!(chunk_ranges(&[4; 9], 32), vec![(0, 9)]);
    assert_eq!(chunk_ranges(&[4; 32], 32), vec![(0, 32)]);
    assert_eq!(chunk_ranges(&[4; 33], 32), vec![(0, 32), (32, 33)]);
    // rows=2: 128/2 = 64 rows' worth, but 32 sequences a verify.
    assert_eq!(
        chunk_ranges(&[2; 65], 32),
        vec![(0, 32), (32, 64), (64, 65)]
    );
    // rows=8 (DFlash2 γ=8): the job-376 C=16 shape — 16 seqs = 128 rows
    // hits the new budget dead on (was a 12+4 split at 96).
    assert_eq!(chunk_ranges(&[8; 16], 32), vec![(0, 16)]);
    assert_eq!(chunk_ranges(&[8; 17], 32), vec![(0, 16), (16, 17)]);
    // rows=3 with 10 seqs (the old (0,8),(8,10) split): one chunk.
    assert_eq!(chunk_ranges(&[3; 10], 32), vec![(0, 10)]);
}

#[test]
fn chunk_ranges_respect_model_sequence_bound() {
    assert_eq!(chunk_ranges(&[2; 33], 64), vec![(0, 33)]);
    assert_eq!(chunk_ranges(&[2; 64], 64), vec![(0, 64)]);
    assert_eq!(chunk_ranges(&[2; 65], 64), vec![(0, 64), (64, 65)]);
    assert_eq!(chunk_ranges(&[3; 64], 64), vec![(0, 42), (42, 64)]);
    assert_eq!(chunk_ranges(&[4; 64], 64), vec![(0, 32), (32, 64)]);
}

#[test]
fn chunk_ranges_respect_the_row_budget_when_ragged() {
    // Deepest-first, mixed depths: rows must never exceed the budget per
    // chunk.
    let ks = vec![4, 4, 4, 4, 4, 3, 3, 2, 2, 2];
    for (lo, hi) in chunk_ranges(&ks, 32) {
        let rows: usize = ks[lo..hi].iter().sum();
        assert!(rows <= VERIFY_ROW_BUDGET, "rows={rows}");
        assert!(hi > lo);
    }
}

// Env-independent as long as the test process does not set
// ATLAS_MTP_DCUT_MAX_SEQS (CI does not) — same pattern as the ladder
// default-shape test.
#[test]
fn dcut_width_cap_default_is_the_measured_win_regime() {
    // 8 = the C=8 regime where ratio 0.75 measured +2.6%; pruning at the
    // 16:2 rung's n=16 measured -9% (fixer r2 leg D), so `plan` must
    // return the uniform shape for any wider batch.
    assert_eq!(dcut_width_cap(), 8);
}

/// The seam `plan` builds on: the canonical assignment consumes exactly
/// the multiset `select` produced, so Σ rows — and therefore the row
/// budget, `chunk_ranges` and the `record` telemetry — is untouched,
/// while the batch comes out slot-ascending / depth-descending. `plan`
/// itself needs live `ActiveSeq`s (GPU-backed `SequenceState`); this
/// pins the arithmetic it delegates.
#[test]
fn canonical_assignment_preserves_the_selected_row_total() {
    use spark_model::speculative::verify_key::verify_batch_order;
    // A confidence spread that prunes raggedly: seq 0 collapses, seq 3 is
    // confident throughout.
    let c = [
        vec![-0.01f32, -6.0, -7.0],
        vec![-0.01f32, -0.02, -4.0],
        vec![-0.01f32, -5.0, -6.0],
        vec![-0.01f32, -0.02, -0.03],
    ];
    let refs: Vec<&[f32]> = c.iter().map(|v| v.as_slice()).collect();
    let retained = select(&refs, 3, VERIFY_ROW_BUDGET, 0.5);
    let ks: Vec<usize> = retained.iter().map(|r| r + 1).collect();
    assert!(ks.iter().any(|&k| k != ks[0]), "the case must be ragged");
    // Pool slots deliberately out of batch order, as they are after
    // sequences finish and the pool fragments.
    let slots = [5usize, 0, 7, 2];
    let (order, depths) = verify_batch_order(&slots, &ks, true);
    assert_eq!(
        depths.iter().sum::<usize>(),
        ks.iter().sum::<usize>(),
        "Σ rows must survive the re-pairing — the row budget depends on it"
    );
    let placed: Vec<usize> = order.iter().map(|&i| slots[i]).collect();
    assert!(placed.windows(2).all(|w| w[0] < w[1]), "{placed:?}");
    assert!(depths.windows(2).all(|w| w[0] >= w[1]), "{depths:?}");
    // Every assigned depth stays inside the audited 2..=4 row envelope
    // (`can_batch_verify`, `gdn_decode_wy{2,3,4}`).
    assert!(depths.iter().all(|k| (2..=4).contains(k)));
    // Chunking sees the same shape it always did.
    assert_eq!(chunk_ranges(&depths, 32), vec![(0, 4)]);
}

#[test]
fn ratio_snaps_to_a_bucket() {
    // Pure snapping arithmetic, no env: BUCKETS = [0.25, 0.50, 0.65, 0.75, 0.85, 0.90, 1.0].
    let nearest = |raw: f32| {
        *BUCKETS
            .iter()
            .min_by(|a, b| (*a - raw).abs().partial_cmp(&(*b - raw).abs()).unwrap())
            .unwrap()
    };
    assert_eq!(nearest(0.6), 0.65);
    assert_eq!(nearest(0.55), 0.50);
    assert_eq!(nearest(0.9), 0.90);
    assert_eq!(nearest(0.96), 1.0);
    assert_eq!(nearest(0.1), 0.25);
}

/// The C=2 rung PRUNES — so "skip the planner below a width threshold and
/// keep the uniform shape" is NOT a hoist, it is a behaviour change.
///
/// At C=2 the ladder gives `ladder_nd = 3` (rows = 4), which puts the batch
/// inside D-Cut's engagement envelope (`ladder_nd >= 2`, `n <= 8`). With the
/// default ratio 0.75 the 2x2 = 4 prunable positions keep 3, so exactly one
/// sequence loses its deepest draft and the plan is the RAGGED `{3, 2}`
/// retained multiset — verify rows `{4, 3}`, R = 7 instead of the uniform 8.
/// Anything that bypasses the planner at n = 2 therefore verifies one MORE
/// row per step than the shipped path, and produces a different graph key.
#[test]
fn width_two_is_inside_the_pruning_envelope_and_is_not_uniform() {
    // Both sequences confident, seq 1 slightly less so at its deepest draft.
    let c = [vec![-0.01f32, -0.02, -0.03], vec![-0.01f32, -0.02, -0.40]];
    let refs: Vec<&[f32]> = c.iter().map(|v| v.as_slice()).collect();
    let retained = select(&refs, 3, VERIFY_ROW_BUDGET, 0.75);
    assert_eq!(
        retained,
        vec![3, 2],
        "ratio 0.75 drops exactly one position"
    );
    let rows: Vec<usize> = retained.iter().map(|r| r + 1).collect();
    assert_ne!(rows, vec![4, 4], "the n=2 plan is NOT the uniform shape");
    assert_eq!(rows.iter().sum::<usize>(), 7);
    // ...and the row saving is real: one fewer verify row than uniform.
    assert_eq!(
        chunk_ranges(&rows, 32),
        vec![(0, 2)],
        "still a single chunk"
    );
}

/// The width gate reverts the ASSIGNMENT below
/// `verify_key::CANONICAL_KEY_MIN_WIDTH`, NOT the pruning. Composed exactly
/// as `plan` composes it (`select` → gate → `verify_batch_order`), because
/// `plan` itself needs GPU-backed `ActiveSeq`s.
///
/// At n=2 the ragged `{4, 3}` row multiset — D-Cut's whole row saving, R=7
/// against the uniform 8 — survives untouched, and each sequence keeps the
/// depth its own confidence earned. Under the canonical arm the deepest row
/// count would move to the LOWEST slot instead, which at this width buys a
/// key-space collapse from 2 keys to 1 and measured -2.4% at C=2.
#[test]
fn below_the_gate_the_pairing_is_legacy_but_the_pruning_is_kept() {
    use spark_model::speculative::verify_key::{canonical_assignment, verify_batch_order};
    let c = [vec![-0.01f32, -0.02, -0.03], vec![-0.01f32, -0.02, -0.40]];
    let refs: Vec<&[f32]> = c.iter().map(|v| v.as_slice()).collect();
    let ks: Vec<usize> = select(&refs, 3, VERIFY_ROW_BUDGET, 0.75)
        .iter()
        .map(|r| r + 1)
        .collect();
    assert_eq!(ks, vec![4, 3]);
    // Seq 0 (the deeper one) sits on the HIGHER pool slot, so the two arms
    // disagree — the case the gate is actually deciding.
    let slots = [5usize, 0];
    assert!(!canonical_assignment(slots.len()));

    let (order, depths) = verify_batch_order(&slots, &ks, canonical_assignment(slots.len()));
    let paired: Vec<(usize, usize)> = order.iter().map(|&i| (slots[i], ks[i])).collect();
    assert_eq!(
        depths.iter().sum::<usize>(),
        7,
        "the row saving must survive the gate — this is not a D-Cut kill switch"
    );
    assert_eq!(
        paired,
        vec![(5, 4), (0, 3)],
        "each sequence keeps the depth its confidence earned"
    );
    assert_eq!(depths, vec![4, 3]);
    assert_eq!(chunk_ranges(&depths, 32), vec![(0, 2)]);

    // The canonical arm re-pairs: deepest onto the lowest slot.
    let (c_order, c_depths) = verify_batch_order(&slots, &ks, true);
    let c_paired: Vec<(usize, usize)> = c_order
        .iter()
        .zip(&c_depths)
        .map(|(&i, &k)| (slots[i], k))
        .collect();
    assert_eq!(c_paired, vec![(0, 4), (5, 3)]);
    assert_ne!(c_paired, paired);
    assert_eq!(c_depths.iter().sum::<usize>(), 7);
}

/// A sequence's drafts cap its depth: the confidence stop leaves fewer than
/// the ladder depth, a decode row riding the verify holds none.
#[test]
fn capped_select_never_deepens_past_the_drafts_held() {
    let c: Vec<Vec<f32>> = vec![vec![-0.01, -0.01, -0.01]; 3];
    let refs: Vec<&[f32]> = c.iter().map(|v| v.as_slice()).collect();
    assert_eq!(
        select_capped(&refs, &[3, 1, 0], VERIFY_ROW_BUDGET, 1.0),
        vec![3, 1, 0]
    );
    // Ratio 0.75 over the 2 rankable positions (the full sequence's depths
    // 2 and 3) keeps round(1.5) = 2: nothing is pruned, nothing is invented.
    assert_eq!(
        select_capped(&refs, &[3, 1, 0], VERIFY_ROW_BUDGET, 0.75),
        vec![3, 1, 0]
    );
}

#[test]
fn capped_select_at_uniform_caps_is_select() {
    let c = [
        vec![-0.01f32, -6.0, -7.0],
        vec![-0.01f32, -0.02, -4.0],
        vec![-0.01f32, -0.02, -0.03],
    ];
    let refs: Vec<&[f32]> = c.iter().map(|v| v.as_slice()).collect();
    for ratio in [0.25, 0.5, 0.75, 1.0] {
        assert_eq!(
            select_capped(&refs, &[3, 3, 3], VERIFY_ROW_BUDGET, ratio),
            select(&refs, 3, VERIFY_ROW_BUDGET, ratio)
        );
    }
}

/// Canonical pairing moves the deepest row count onto the lowest slot. When
/// that slot's sequence holds fewer drafts, the pairing is not a prefix of
/// its drafts: the batch keeps each sequence's own depth instead.
#[test]
fn a_cap_the_canonical_pairing_would_break_keeps_own_depths() {
    // Slot 0 holds one draft, slot 1 three.
    let (order, ks, canonical) = assign(&[0, 1], &[1, 3], &[1, 3], true);
    assert!(!canonical);
    assert_eq!(order, vec![1, 0], "deepest first");
    assert_eq!(ks, vec![4, 2]);
    // Caps that admit the pairing keep it.
    let (order, ks, canonical) = assign(&[0, 1], &[3, 3], &[1, 3], true);
    assert!(canonical);
    assert_eq!(order, vec![0, 1]);
    assert_eq!(ks, vec![4, 2]);
}

/// A decode row (no drafts) is one row wherever it lands.
#[test]
fn a_decode_row_is_planned_at_one_row() {
    let (_, ks, canonical) = assign(&[0, 1], &[3, 0], &[3, 0], true);
    assert!(canonical);
    assert_eq!(ks, vec![4, 1]);
    // On the lower slot the canonical pairing would hand it four rows.
    let (order, ks, canonical) = assign(&[1, 0], &[3, 0], &[3, 0], true);
    assert!(!canonical);
    assert_eq!((order, ks), (vec![0, 1], vec![4, 1]));
    assert_eq!(chunk_ranges(&[4, 2, 1], 32), vec![(0, 3)], "one chunk");
}

#[test]
fn select_adaptive_drops_dead_rows_and_buckets_wide_totals() {
    let cfg = AdaptiveConfig {
        tau: 0.20,
        base_ms: 18.0,
        moe_ms: 0.34,
        wide_cliff: 3.5,
        bucket: 4,
        max_rows: 0,
    };
    // 8 sequences: 4 hot (~0.92/step), 4 uncertain (~0.50 -> 0.25 -> 0.125 dead).
    let hot = [0.92f32.ln(); 5];
    let cold = [0.50f32.ln(); 5];
    let confs: Vec<&[f32]> = vec![&hot, &hot, &hot, &hot, &cold, &cold, &cold, &cold];
    let caps = [5usize; 8];
    let ret = select_adaptive(&confs, &caps, VERIFY_ROW_BUDGET, cfg);
    let total_rows: usize = ret.iter().map(|r| r + 1).sum();
    // Hot sequences must get deeper verification than uncertain ones.
    assert!(ret[0] >= 4 && ret[3] >= 4, "hot seqs kept deep: {ret:?}");
    assert!(ret[4] <= 2 && ret[7] <= 2, "cold seqs pruned: {ret:?}");
    // Above M=16, total verify rows must snap strictly to bucket multiples (4).
    assert!(
        total_rows <= 16 || total_rows.is_multiple_of(4),
        "total_rows={total_rows} must be bucket-aligned ({ret:?})"
    );
    // C=2 snaps to even buckets (<= 16), avoiding ragged odd shapes.
    let c2_ret = select_adaptive(&[&hot, &cold], &[5, 5], VERIFY_ROW_BUDGET, cfg);
    let c2_rows: usize = c2_ret.iter().map(|r| r + 1).sum();
    assert!(c2_rows.is_multiple_of(2), "C=2 rows={c2_rows} must be even ({c2_ret:?})");
    // All-dead batch drops to mandatory depth-1 only (M=16).
    let dead = [0.15f32.ln(); 5];
    let dead_confs: Vec<&[f32]> = vec![&dead; 8];
    let dead_ret = select_adaptive(&dead_confs, &caps, VERIFY_ROW_BUDGET, cfg);
    assert_eq!(dead_ret, vec![1; 8]);
}

#[test]
fn select_dead_rows_keeps_live_and_buckets_up_with_padding() {
    // 8 seqs: 3 hot (all 5 survive >= 0.65), 5 cold (only draft 0 live -> 1).
    // Live rows = 3*6 + 5*2 = 28 -> bucket-up r_target = 28 (4-aligned above 16).
    let hot = [0.95f32.ln(); 5];
    let cold = [0.15f32.ln(); 5];
    let confs: Vec<&[f32]> = vec![&hot, &hot, &hot, &cold, &cold, &cold, &cold, &cold];
    let caps = [5usize; 8];
    let (ks_drafts, live) = select_dead_rows_with(&confs, &caps, 0.20, true, 0.62);
    assert_eq!(live, vec![5, 5, 5, 1, 1, 1, 1, 1]);
    let r_total: usize = ks_drafts.iter().map(|d| d + 1).sum();
    assert_eq!(r_total, 28, "28 live rows must stay at 4-aligned bucket 28");
    for i in 0..8 {
        assert!(live[i] <= ks_drafts[i] && ks_drafts[i] <= caps[i]);
    }
    // 26 live rows snaps to 28 (not 32!).
    let mid2 = [0.95f32.ln(), 0.95f32.ln(), 0.95f32.ln(), 0.10f32.ln(), 0.10f32.ln()];
    let confs26: Vec<&[f32]> = vec![&hot, &hot, &mid2, &cold, &cold, &cold, &cold, &cold];
    let (ks26, live26) = select_dead_rows_with(&confs26, &caps, 0.20, false, 0.62);
    assert_eq!(live26.iter().map(|d| d + 1).sum::<usize>(), 26);
    assert_eq!(ks26.iter().map(|d| d + 1).sum::<usize>(), 28);
    // C=4 tau mode holds 17 live rows down to 16 when the 17th row has surv < 0.55.
    let c4_hi = [0.95f32.ln(); 5];
    let c4_edge = [0.95f32.ln(), 0.95f32.ln(), 0.95f32.ln(), 0.50f32.ln(), 0.10f32.ln()];
    let c4_lo = [0.95f32.ln(), 0.10f32.ln(), 0.10f32.ln(), 0.10f32.ln(), 0.10f32.ln()];
    // Unclamped live: 5 + 4 + 1 + 1 = 11 drafts -> 15 rows; try 5 + 5 + 3 + 0 ->
    // 5 + 4 + 3 + 1 = 13 drafts -> 17 rows, with 17th row surv = 0.95^3 * 0.50 = 0.429 < 0.55.
    let c4_mid3 = [0.95f32.ln(), 0.95f32.ln(), 0.95f32.ln(), 0.10f32.ln(), 0.10f32.ln()];
    let (ks4, live4) =
        select_dead_rows_with(&[&c4_hi, &c4_edge, &c4_mid3, &c4_lo], &[5; 4], 0.32, false, 0.465);
    assert_eq!(live4.iter().map(|d| d + 1).sum::<usize>(), 16);
    assert_eq!(ks4.iter().map(|d| d + 1).sum::<usize>(), 16);
    // C=2 with 1 hot (7 live) + 1 cold (1 live) -> live_total = 10 -> buckets to 12 (not 16!).
    let hot7 = [0.95f32.ln(); 7];
    let cold7 = [0.10f32.ln(); 7];
    let (ks2, live2) = select_dead_rows_with(&[&hot7, &cold7], &[7, 7], 0.15, true, 0.62);
    assert_eq!(live2, vec![7, 1]);
    let r2: usize = ks2.iter().map(|d| d + 1).sum();
    assert_eq!(r2, 12, "10 live rows at C=2 must snap to 12, avoiding M=16");
    // C=2 with 2 cold streams -> live_total = 4 -> snaps to 8 (avoids M=9..16 half-tile cliff!).
    let (ks2c, live2c) = select_dead_rows_with(&[&cold7, &cold7], &[7, 7], 0.15, true, 0.62);
    assert_eq!(live2c, vec![1, 1]);
    let r2c: usize = ks2c.iter().map(|d| d + 1).sum();
    assert_eq!(r2c, 8, "4 live rows at C=2 must snap to 8");
    // C=8 marginal throughput under measured 248 GB/s TP=3 physics (base=17.5, moe=0.99)
    // prunes mediocre tails (surv[1]=0.375) cleanly down to M_live=16 (fast L1 path!),
    // while keeping hot streams (0.95^j) at full depth.
    let med = [0.75f32.ln(), 0.50f32.ln(), 0.60f32.ln(), 0.60f32.ln(), 0.60f32.ln()];
    let med_confs: Vec<&[f32]> = vec![&med; 8];
    let (_, live_med) = select_dead_rows_with(&med_confs, &caps, 0.20, true, 0.99);
    let live_med_rows: usize = live_med.iter().map(|d| d + 1).sum();
    assert!(
        live_med_rows <= 20,
        "TP=3 physics optimizer must prune low-survival C=8 tails, got live_rows={live_med_rows} ({live_med:?})"
    );
    // Optional straggler-fair floor still preserves depth-2 when explicitly enabled.
    let (_, live_fair) =
        select_dead_rows_physics(&med_confs, &caps, 0.20, true, 17.5, 0.99, 0.46, 0.25);
    assert!(
        live_fair.iter().all(|&d| d >= 2),
        "explicit fair_floor=0.25 must preserve depth-2 when surv[1]=0.375 ({live_fair:?})"
    );
}
