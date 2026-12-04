// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

fn cold_survival() -> DraftSurvival {
    let mut survival = DraftSurvival::default();
    for _ in 0..40 {
        survival.record(7, 0);
    }
    survival
}

fn hot_survival() -> DraftSurvival {
    let mut survival = DraftSurvival::default();
    for _ in 0..40 {
        survival.record(7, 7);
    }
    survival
}

#[test]
fn seeded_verify_fit_recovers_prior() {
    let fit = CostFit::seeded(VERIFY_PRIOR_BASE_MS, VERIFY_PRIOR_ROW_MS);
    let (base, row) = fit.coefficients();
    assert!((base - VERIFY_PRIOR_BASE_MS).abs() < 1.0, "base {base}");
    assert!((row - VERIFY_PRIOR_ROW_MS).abs() < 0.2, "row {row}");
}

#[test]
fn seeded_propose_fit_recovers_prior() {
    let fit = CostFit::seeded(PROPOSE_PRIOR_BASE_MS, PROPOSE_PRIOR_DRAFT_MS);
    let (base, draft) = fit.coefficients();
    assert!((base - PROPOSE_PRIOR_BASE_MS).abs() < 1.0, "base {base}");
    assert!(
        (draft - PROPOSE_PRIOR_DRAFT_MS).abs() < 0.2,
        "draft {draft}"
    );
}

#[test]
fn fit_tracks_live_samples() {
    let mut fit = CostFit::seeded(VERIFY_PRIOR_BASE_MS, VERIFY_PRIOR_ROW_MS);
    // Live distribution far from the prior: 40 ms fixed + 8 ms/row.
    for rows in [2, 4, 6, 8] {
        for _ in 0..200 {
            fit.add(rows as f64, 40.0 + 8.0 * rows as f64);
        }
    }
    let (base, row) = fit.coefficients();
    assert!((base - 40.0).abs() < 6.0, "base {base}");
    assert!((row - 8.0).abs() < 1.0, "row {row}");
}

#[test]
fn degenerate_fit_falls_back_to_prior() {
    let fit = CostFit {
        prior_base_ms: VERIFY_PRIOR_BASE_MS,
        prior_row_ms: VERIFY_PRIOR_ROW_MS,
        w: 1.0,
        sx: 3.0,
        sxx: 9.0,
        sy: 90.0,
        sxy: 270.0,
    };
    let (base, row) = fit.coefficients();
    assert_eq!((base, row), (VERIFY_PRIOR_BASE_MS, VERIFY_PRIOR_ROW_MS));
}

#[test]
fn cost_samples_do_not_retrain_without_online_fit_opt_in() {
    if online_cost_fit_enabled() {
        return;
    }
    let before_verify = verify_fit().lock().unwrap().coefficients();
    let before_propose = propose_fit().lock().unwrap().coefficients();
    record_verify_cost(6, 200.0);
    record_propose_cost(5, 1, 200.0);
    record_propose_cost(5, 1, 200.0);
    assert_eq!(verify_fit().lock().unwrap().coefficients(), before_verify);
    assert_eq!(propose_fit().lock().unwrap().coefficients(), before_propose);
}

#[test]
fn predictable_text_widens_unpredictable_narrows() {
    // Survival curves are content-independent here: what matters is that
    // the chooser is monotone in acceptance. High conditional acceptance
    // (hot burst) must not pick a narrower width than low acceptance.
    let hot = hot_survival();
    let cold = cold_survival();
    let wide = choose_width(&hot, &mut WidthState::default(), 7, 1);
    let narrow = choose_width(&cold, &mut WidthState::default(), 7, 1);
    assert!(wide > narrow, "wide {wide} narrow {narrow}");
    assert!(wide <= 7 && narrow <= 7);
}

#[test]
fn width_respects_cap_and_lanes() {
    let survival = hot_survival();
    assert!(choose_width(&survival, &mut WidthState::default(), 2, 1) <= 2);
    assert!(choose_width(&survival, &mut WidthState::default(), 0, 1) == 0);
    // Sharing the fixed cost across lanes never narrows the choice.
    assert!(
        choose_width(&survival, &mut WidthState::default(), 7, 4)
            >= choose_width(&survival, &mut WidthState::default(), 7, 1) - 1
    );
}

#[test]
fn measured_cost_prior_narrows_low_survival_prose_to_width_two() {
    let mut survival = DraftSurvival::default();
    for _ in 0..10 {
        for accepted in [0, 1, 0, 1, 0, 2] {
            survival.record(5, accepted);
        }
    }
    let (best, _) = nonzero_width_for_cost(
        &survival,
        5,
        1,
        VERIFY_PRIOR_BASE_MS,
        VERIFY_PRIOR_ROW_MS,
        PROPOSE_PRIOR_BASE_MS,
        PROPOSE_PRIOR_DRAFT_MS,
    );
    assert_eq!(best, 2);
}

#[test]
fn proposal_cost_makes_zero_acceptance_serial() {
    let survival = cold_survival();
    let (economic, best_nonzero, spec_score, serial_score) = economic_width_for_cost(
        &survival,
        5,
        1,
        VERIFY_PRIOR_BASE_MS,
        VERIFY_PRIOR_ROW_MS,
        PROPOSE_PRIOR_BASE_MS,
        PROPOSE_PRIOR_DRAFT_MS,
        SERIAL_PRIOR_MS,
        1.0,
    );
    assert_eq!(economic, 0);
    assert_eq!(best_nonzero, 1);
    assert!(serial_score > spec_score);
}

#[test]
fn high_acceptance_remains_speculative_and_wide() {
    let survival = hot_survival();
    let (economic, best_nonzero, spec_score, serial_score) = economic_width_for_cost(
        &survival,
        5,
        1,
        VERIFY_PRIOR_BASE_MS,
        VERIFY_PRIOR_ROW_MS,
        PROPOSE_PRIOR_BASE_MS,
        PROPOSE_PRIOR_DRAFT_MS,
        SERIAL_PRIOR_MS,
        1.0,
    );
    assert_eq!(economic, 5);
    assert_eq!(best_nonzero, 5);
    assert!(spec_score > serial_score);
}

fn synthesized_survival(hazards: [u32; 5], steps: u32) -> DraftSurvival {
    let mut survival = DraftSurvival::default();
    for step in 0..steps {
        let mut accepted = 0usize;
        for (j, &hazard) in hazards.iter().enumerate() {
            if ((step as usize * 31 + j * 17) % 100) < hazard as usize {
                accepted += 1;
            } else {
                break;
            }
        }
        survival.record(5, accepted);
    }
    survival
}

#[test]
fn posterior_mean_excludes_ucb_and_burst_floor() {
    let mut survival = DraftSurvival::default();
    for _ in 0..10 {
        survival.record(5, 1);
    }
    survival.record(1, 1);
    assert!(
        survival.expected(5) > survival.expected_posterior(5),
        "biased {} posterior {}",
        survival.expected(5),
        survival.expected_posterior(5)
    );
}

#[test]
fn below_width_one_break_even_selects_serial() {
    let survival = synthesized_survival([40, 30, 20, 10, 10], 300);
    let (economic, best_nonzero, spec_score, serial_score) = economic_width_for_cost(
        &survival,
        5,
        1,
        VERIFY_PRIOR_BASE_MS,
        VERIFY_PRIOR_ROW_MS,
        PROPOSE_PRIOR_BASE_MS,
        PROPOSE_PRIOR_DRAFT_MS,
        SERIAL_PRIOR_MS,
        1.0,
    );
    assert_eq!(economic, 0);
    assert_eq!(best_nonzero, 1);
    assert!(serial_score > spec_score);
}

#[test]
fn above_width_one_break_even_remains_narrowly_speculative() {
    let survival = synthesized_survival([60, 30, 20, 10, 10], 300);
    let (economic, best_nonzero, spec_score, serial_score) = economic_width_for_cost(
        &survival,
        5,
        1,
        VERIFY_PRIOR_BASE_MS,
        VERIFY_PRIOR_ROW_MS,
        PROPOSE_PRIOR_BASE_MS,
        PROPOSE_PRIOR_DRAFT_MS,
        SERIAL_PRIOR_MS,
        1.0,
    );
    assert_eq!(economic, 1);
    assert_eq!(best_nonzero, 1);
    assert!(spec_score > serial_score);
}

#[test]
fn width_zero_periodically_probes_best_nonzero_width() {
    let mut state = WidthState::default();
    for _ in 0..3 {
        assert_eq!(apply_probe(0, 2, &mut state, 3), (0, false));
    }
    assert_eq!(apply_probe(0, 2, &mut state, 3), (2, true));
    assert_eq!(state.serial_steps, 0);
    assert_eq!(apply_probe(2, 2, &mut state, 3), (2, false));
    assert_eq!(state.serial_steps, 0);
}
