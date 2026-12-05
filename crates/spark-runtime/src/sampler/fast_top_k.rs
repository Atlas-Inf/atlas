// SPDX-License-Identifier: AGPL-3.0-only

//! `ATLAS_SAMPLER_FAST_TOPK`: the single-pass top-k selection over a scaled
//! logits row (moved out of `sample_impl.rs` to keep it under the 500-LoC
//! cap).

/// Largest top_k the single-pass selection serves (its insertion is O(k)).
pub(super) const FAST_TOP_K_MAX: usize = 1024;

/// `ATLAS_SAMPLER_FAST_TOPK=0` restores the full collect-and-select path.
pub(super) fn fast_top_k_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ATLAS_SAMPLER_FAST_TOPK").map_or(true, |v| v != "0"))
}

/// The `k` best finite `logit / temperature` values of `raw`, as `(id, value)`
/// sorted value-descending then id-ascending (`draw`'s order). `None` when at
/// most `k` are finite. Ids arrive ascending, so a later equal value never
/// displaces an earlier one, and it enters below every equal value already
/// kept: both match the total order's lower-id tie-break.
pub(super) fn top_k_scaled(raw: &[f32], k: usize, temperature: f32) -> Option<Vec<(u32, f32)>> {
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    let mut finite = 0usize;
    for (i, &v) in raw.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        finite += 1;
        let x = v / temperature;
        if top.len() == k {
            // Full: only a strictly greater value enters.
            if x <= top[k - 1].1 {
                continue;
            }
            top.pop();
        }
        // First slot whose value is strictly below `x`.
        let at = top.partition_point(|&(_, y)| y >= x);
        top.insert(at, (i as u32, x));
    }
    (finite > k).then_some(top)
}

#[cfg(test)]
mod tests {
    use super::super::SamplingParams;
    use super::super::sample_impl::draw;
    use super::top_k_scaled;

    fn old_select(raw: &[f32], k: usize, t: f32) -> Vec<(u32, f32)> {
        let mut logits: Vec<(u32, f32)> = raw
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, v)| (i as u32, v / t))
            .collect();
        let cmp = |a: &(u32, f32), b: &(u32, f32)| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        };
        logits.select_nth_unstable_by(k, cmp);
        logits.truncate(k);
        logits.sort_unstable_by(cmp);
        logits
    }

    #[test]
    fn single_pass_matches_select_and_sort() {
        let mut s: u64 = 0x2545F4914F6CDD1D;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for trial in 0..300 {
            let n = 500 + (next() % 5000) as usize;
            // Coarse values force many exact ties (BF16-like); some -inf/NaN.
            let raw: Vec<f32> = (0..n)
                .map(|_| match next() % 50 {
                    0 => f32::NEG_INFINITY,
                    1 => f32::NAN,
                    _ => ((next() % 64) as f32 - 32.0) * 0.25,
                })
                .collect();
            let k = 1 + (next() % 64) as usize;
            let t = [0.3f32, 0.7, 1.0, 1.3][trial % 4];
            let fast = top_k_scaled(&raw, k, t).expect("more than k finite");
            let old = old_select(&raw, k, t);
            assert_eq!(fast.len(), old.len());
            for (a, b) in fast.iter().zip(&old) {
                assert_eq!(a.0, b.0, "trial {trial}");
                assert_eq!(a.1.to_bits(), b.1.to_bits(), "trial {trial}");
            }
        }
    }

    #[test]
    fn declines_when_at_most_k_finite() {
        let raw = [1.0f32, f32::NEG_INFINITY, 2.0, f32::NAN];
        assert!(top_k_scaled(&raw, 2, 0.7).is_none());
        assert!(top_k_scaled(&raw, 1, 0.7).is_some());
    }

    #[test]
    fn whole_pick_unchanged_with_seed() {
        // Same seed, same params: the fast path and the old path pick the same id.
        let mut s: u64 = 99;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let raw: Vec<f32> = (0..20000)
            .map(|_| ((next() % 400) as f32) * 0.05 - 10.0)
            .collect();
        let mut params = SamplingParams::greedy(16);
        params.temperature = 0.7;
        params.top_k = 20;
        params.top_p = 0.8;
        for seed in 0..200u64 {
            let fast = draw(
                top_k_scaled(&raw, 20, 0.7).unwrap(),
                &params,
                Some(seed),
                None,
            );
            let all: Vec<(u32, f32)> = raw
                .iter()
                .enumerate()
                .map(|(i, v)| (i as u32, v / 0.7))
                .collect();
            let old = draw(all, &params, Some(seed), None);
            assert_eq!(fast, old, "seed {seed}");
        }
    }
}
