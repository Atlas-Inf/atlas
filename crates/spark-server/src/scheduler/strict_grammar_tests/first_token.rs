// SPDX-License-Identifier: AGPL-3.0-only

//! The first token obeys the request like every later one: its bans, bias,
//! seed and logprobs (it is sampled outside the per-step decode loop).

use super::tool_or_json_branch::{Row, model};
use crate::scheduler::sample_step::{FirstTokenParams, sample_first_token, step_seed};
use crate::scheduler::sched_ctx::SchedCtx;
use spark_runtime::gpu::DevicePtr;

pub(super) fn greedy_first(suppress_ids: &[u32]) -> FirstTokenParams<'_> {
    FirstTokenParams {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        top_n_sigma: 0.0,
        min_p: 0.0,
        suppress_ids,
        logit_bias: &[],
        tools_present: false,
        seed: None,
        top_logprobs: None,
    }
}

fn first(p: &FirstTokenParams) -> (u32, Option<crate::api::TokenLogprobs>) {
    let levers = SchedCtx::for_test().levers.sampling();
    sample_first_token(&model(), DevicePtr::NULL, p, None, &levers).unwrap()
}

#[test]
fn a_ban_or_bias_applies_to_the_first_token() {
    let _row = Row::new(&[(65, 8.0), (66, 5.0)]);
    let pick = |logit_bias: &[(u32, f32)], tools_present| {
        let p = FirstTokenParams {
            logit_bias,
            tools_present,
            ..greedy_first(&[])
        };
        first(&p).0
    };
    assert_eq!(pick(&[], false), 65);
    assert_eq!(pick(&[(65, f32::NEG_INFINITY)], false), 66);
    assert_eq!(pick(&[(65, -100.0)], true), 66);
    assert_eq!(pick(&[(66, 4.0)], false), 66);
    // With tools the vec may hold the opener nudge: boosts wait for token two.
    assert_eq!(pick(&[(66, 4.0)], true), 65);
}

#[test]
fn a_seed_reproduces_the_first_token() {
    let _row = Row::new(&[]);
    let pick = |seed| {
        let p = FirstTokenParams {
            temperature: 1.0,
            seed: Some(seed),
            ..greedy_first(&[])
        };
        first(&p).0
    };
    assert!((0..8).all(|seed| pick(seed) == pick(seed)));
    assert!((1..8).any(|seed| pick(seed) != pick(0)));
}

#[test]
fn nearby_seeds_share_no_draws() {
    let draws = |seed: u64| (0..64).map(move |i| step_seed(Some(seed), i).unwrap());
    let all: std::collections::HashSet<u64> = (0..64).flat_map(draws).collect();
    assert_eq!(all.len(), 64 * 64);
    assert_eq!(step_seed(None, 3), None);
}

#[test]
fn the_first_token_carries_its_logprobs() {
    let _row = Row::new(&[(65, 8.0), (66, 7.0)]);
    let p = FirstTokenParams {
        top_logprobs: Some(2),
        ..greedy_first(&[])
    };
    let (tok, lp) = first(&p);
    let lp = lp.unwrap();
    assert_eq!((tok, lp.token_id), (65, 65));
    let top: Vec<u32> = lp.top.iter().map(|t| t.0).collect();
    assert_eq!(top, [65, 66]);
    assert!((lp.logprob - lp.top[1].1 - 1.0).abs() < 1e-3);
}
