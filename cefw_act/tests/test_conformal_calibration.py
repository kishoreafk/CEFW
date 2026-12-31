"""Unit tests for weighted conformal calibration, exact propensities, and shared cutoffs."""

from __future__ import annotations

import numpy as np
import pytest

from cefw_act.acquisition.conformal_shortlist import (
    ConformalShortlistTracker,
    compute_degree_cutoff,
    compute_density_ratio_weights,
    make_group_ids,
    weighted_conformal_quantile,
)
from cefw_act.acquisition.witness_policy import (
    select_batch_greedy_diverse,
    select_batch_with_eps_floor,
)


def test_make_group_ids_shared_degree_cutoff():
    """Shared deg_cutoff assigns identical degree thresholds to cal_genes and cand_genes."""
    cal_anc = np.array([0, 0, 1, 1, 0, 1])
    cal_deg = np.array([2, 4, 6, 8, 10, 12])  # median = 7.0
    cand_anc = np.array([0, 0, 1, 1])
    cand_deg = np.array([5, 7, 8, 20])  # separate median = 7.5 vs shared 7.0; also test shifted pool

    cutoff = compute_degree_cutoff(cal_deg)
    assert cutoff == pytest.approx(7.0)

    cal_g, names = make_group_ids(cal_anc, cal_deg, deg_threshold=cutoff)
    cand_g, _ = make_group_ids(cand_anc, cand_deg, deg_threshold=cutoff)

    # Low degree is <= 7.0
    assert cal_g.tolist() == [1, 1, 3, 2, 0, 2]
    assert cand_g.tolist() == [1, 1, 2, 2]
    assert names == {0: "EUR_high_deg", 1: "EUR_low_deg", 2: "SAS_high_deg", 3: "SAS_low_deg"}

    # Strongly shifted candidate degrees: shared cutoff=7.0 keeps all shifted candidates as high_deg (low_deg=0)
    shifted_cand_deg = np.array([9, 12, 18, 25])
    cand_g_shared, _ = make_group_ids(cand_anc, shifted_cand_deg, deg_threshold=cutoff)
    assert cand_g_shared.tolist() == [0, 0, 2, 2]
    # Omitting deg_threshold must raise ValueError rather than silently fitting on the passed split
    with pytest.raises(ValueError, match="deg_threshold must be explicitly supplied"):
        make_group_ids(cand_anc, shifted_cand_deg)


@pytest.mark.parametrize("sampling_mode", ["greedy_floor", "exact_pi"])
@pytest.mark.parametrize("batch_size,eps_greedy", [(5, 0.20), (4, 0.10), (1, 0.15)])
def test_select_batch_with_eps_floor_monte_carlo(sampling_mode: str, batch_size: int, eps_greedy: float):
    """Logged inclusion probabilities match empirical Monte Carlo selection frequencies."""
    scores = np.array([5.0, 4.2, 3.8, 3.1, 2.5, 2.0, 1.5, 1.0, 0.5, 0.1, -0.2, -0.8])
    m = len(scores)
    rng = np.random.default_rng(12345)
    n_trials = 15000

    counts = np.zeros(m, dtype=np.float64)
    logged_sum = np.zeros(m, dtype=np.float64)
    logged_cnt = np.zeros(m, dtype=np.float64)

    for _ in range(n_trials):
        chosen, pi_sel = select_batch_with_eps_floor(
            scores, batch_size=batch_size, eps_greedy=eps_greedy, temperature=0.5,
            rng=rng, sampling_mode=sampling_mode,
        )
        assert len(chosen) == batch_size
        assert len(np.unique(chosen)) == batch_size
        assert np.all((pi_sel > 0.0) & (pi_sel <= 1.0 + 1e-12))
        counts[chosen] += 1.0
        logged_sum[chosen] += pi_sel
        logged_cnt[chosen] += 1.0

    emp_freq = counts / float(n_trials)
    mask = logged_cnt > 0
    mean_logged = logged_sum[mask] / logged_cnt[mask]
    assert np.allclose(emp_freq[mask], mean_logged, atol=0.015)

    # Check exact deterministic/uniform formula for greedy_floor when n_explore >= 1
    if sampling_mode == "greedy_floor" and int(round(batch_size * eps_greedy)) >= 1:
        n_exp = int(round(batch_size * eps_greedy))
        n_exploit = batch_size - n_exp
        chosen, pi_sel = select_batch_with_eps_floor(
            scores, batch_size=batch_size, eps_greedy=eps_greedy, temperature=0.5,
            rng=np.random.default_rng(0), sampling_mode="greedy_floor",
        )
        assert np.allclose(pi_sel[:n_exploit], 1.0)
        assert np.allclose(pi_sel[n_exploit:], float(n_exp) / float(m - n_exploit))


@pytest.mark.parametrize("batch_size,eps_greedy", [(5, 0.20), (4, 0.10), (1, 0.25)])
def test_select_batch_greedy_diverse_monte_carlo(batch_size: int, eps_greedy: float):
    """Logged first-draw probabilities in select_batch_greedy_diverse match empirical frequencies."""
    scores = np.array([5.0, 4.9, 4.5, 3.8, 3.2, 2.7, 2.1, 1.6, 1.1, 0.6, 0.2, -0.3])
    dst_nodes = np.array([10, 10, 10, 20, 20, 30, 30, 40, 50, 60, 70, 80])
    m = len(scores)
    rng = np.random.default_rng(54321)
    n_trials = 15000

    first_counts = np.zeros(m, dtype=np.float64)
    logged_sum = np.zeros(m, dtype=np.float64)
    logged_cnt = np.zeros(m, dtype=np.float64)

    for _ in range(n_trials):
        chosen, pi_sel = select_batch_greedy_diverse(
            scores, dst_nodes, batch_size=batch_size, eps_greedy=eps_greedy, temperature=0.5,
            rng=rng, diversity_rho=0.5,
        )
        assert len(chosen) == batch_size
        assert len(np.unique(chosen)) == batch_size
        assert np.all((pi_sel >= eps_greedy / float(m) - 1e-12) & (pi_sel <= 1.0 + 1e-12))
        i0 = int(chosen[0])
        first_counts[i0] += 1.0
        logged_sum[i0] += pi_sel[0]
        logged_cnt[i0] += 1.0

    emp_freq = first_counts / float(n_trials)
    mask = logged_cnt > 0
    mean_logged = logged_sum[mask] / logged_cnt[mask]
    assert np.allclose(emp_freq[mask], mean_logged, atol=0.015)


def test_select_batch_invalid_sampling_mode():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="Unsupported sampling_mode"):
        select_batch_with_eps_floor(np.array([1.0, 2.0]), 1, 0.1, 0.5, rng, sampling_mode="bad")


@pytest.mark.parametrize("n_g", [10, 20, 40])
@pytest.mark.parametrize("gamma", [0.80, 0.95])
def test_no_tv_decay_collapse_under_uniform_age(n_g: int, gamma: float):
    """Uniform calibration age across rounds t=0..10 must never collapse q to 1.0 for n_g >= 10."""
    alpha = 0.10
    rng = np.random.default_rng(42 + n_g)

    # 4 strata each of size n_g, scores strictly bounded below 1.0
    cal_groups = np.repeat(np.arange(4, dtype=np.int64), n_g)
    cand_groups = np.repeat(np.arange(4, dtype=np.int64), 25)
    n_cal = len(cal_groups)
    n_cand = len(cand_groups)

    cal_logits = rng.normal(0.0, 1.2, size=n_cal)
    cal_labels = (rng.random(n_cal) < 1.0 / (1.0 + np.exp(-cal_logits))).astype(np.int64)
    cand_logits = rng.normal(0.0, 1.2, size=n_cand)
    cand_labels = (rng.random(n_cand) < 1.0 / (1.0 + np.exp(-cand_logits))).astype(np.int64)

    cal_ids = np.arange(n_cal, dtype=np.int64)
    cand_ids = np.arange(n_cal, n_cal + n_cand, dtype=np.int64)  # strictly disjoint

    tracker = ConformalShortlistTracker(
        alpha=alpha, eps_min=0.05, tv_gamma=gamma, use_mvcp=False, use_mondrian_tv=True, min_mondrian_group_n=10
    )
    tracker.reset(n_cal)

    for t in range(0, 11):
        if t > 0:
            tracker.update_propensity_weights(cal_ids, cand_ids[:5], np.full(5, 0.01), round_idx=t)
        snap = tracker.calibrate_and_evaluate(
            cal_logits, cal_labels, cal_groups, cand_logits, cand_labels, cand_groups, round_idx=t
        )
        assert snap.q_global < 1.0, f"q_global collapsed to 1.0 at t={t}, n_g={n_g}, gamma={gamma}"
        assert np.all(snap.q_per_node < 1.0), f"q_per_node collapsed to 1.0 at t={t}, n_g={n_g}, gamma={gamma}"

        # Direct weighted_conformal_quantile check with normalized uniform-age weights
        scores = np.linspace(0.05, 0.85, n_g)
        w_unif = np.full(n_g, gamma ** t, dtype=np.float64)
        w_norm = w_unif / float(np.mean(w_unif))
        q = weighted_conformal_quantile(scores, w_norm, alpha=alpha, test_weight=1.0)
        assert q < 1.0
        assert q == pytest.approx(scores[-1] if n_g == 10 else scores[int(np.ceil((1 - alpha) * (n_g + 1))) - 1])


def test_propensity_no_hardcoded_eps_min_clamp_and_optional_max_weight():
    """Small valid exploration propensities O(1/|U_t|) are not distorted by eps_min=0.05."""
    cal_ids = np.arange(50, dtype=np.int64)
    small_p = 0.002  # e.g., 1 / 500

    tracker_unbounded = ConformalShortlistTracker(alpha=0.10, eps_min=0.05, max_weight=None)
    tracker_unbounded.reset(len(cal_ids))
    tracker_unbounded.update_propensity_weights(
        cal_ids, np.array([3]), np.array([small_p]), round_idx=1, pool_size=500
    )
    # 0.5 * 1.0 + 0.5 * (1 / 0.002) = 250.5 (not clamped to 0.5 * 1 + 0.5 * 20 = 10.5!)
    assert tracker_unbounded._cal_round_weights[3] == pytest.approx(250.5)

    tracker_bounded = ConformalShortlistTracker(alpha=0.10, eps_min=0.05, max_weight=50.0)
    tracker_bounded.reset(len(cal_ids))
    tracker_bounded.update_propensity_weights(
        cal_ids, np.array([3]), np.array([small_p]), round_idx=1, pool_size=500
    )
    assert tracker_bounded._cal_round_weights[3] == pytest.approx(0.5 * 1.0 + 0.5 * 50.0)


def test_disjoint_pools_use_covariate_density_ratio_weighting():
    """When cal_genes and cand_genes are disjoint, unlabeled (logit, group) density ratios weight cal_genes."""
    rng = np.random.default_rng(7)
    n_cal, n_cand = 200, 200
    cal_ids = np.arange(n_cal, dtype=np.int64)
    cand_ids = np.arange(n_cal, n_cal + n_cand, dtype=np.int64)

    cal_groups = np.repeat(np.arange(4, dtype=np.int64), n_cal // 4)
    cand_groups = np.repeat(np.arange(4, dtype=np.int64), n_cand // 4)
    # Covariate shift: candidate logits shifted right compared to calibration logits
    cal_logits = rng.normal(-1.0, 1.0, size=n_cal)
    cand_logits = rng.normal(1.5, 1.0, size=n_cand)

    tracker = ConformalShortlistTracker(alpha=0.10, use_mvcp=False, use_mondrian_tv=True)
    tracker.reset(n_cal)
    tracker.update_propensity_weights(
        cal_ids, cand_ids[:10], np.full(10, 0.05), round_idx=1,
        cal_logits=cal_logits, cal_groups=cal_groups,
        cand_logits=cand_logits, cand_groups=cand_groups,
    )
    expected_w = compute_density_ratio_weights(cal_logits, cal_groups, cand_logits, cand_groups)
    assert np.allclose(tracker._cal_round_weights, expected_w)
    # Higher-logit cal points should receive higher density-ratio weight under rightward shift
    assert tracker._cal_round_weights[cal_logits > 0.0].mean() > tracker._cal_round_weights[cal_logits < -1.5].mean()


def test_mvcp_and_mondrian_ess_gated_shrinkage_and_finite_sample_denom():
    """Shrinkage toward q_base applies only when ESS < threshold; large ESS uses exact q_g."""
    tracker = ConformalShortlistTracker(alpha=0.10, use_mvcp=True, min_mondrian_group_n=10)
    sc_g0 = np.linspace(0.05, 0.50, 30)
    sc_g1 = np.linspace(0.20, 0.80, 30)
    cal_scores = np.concatenate([sc_g0, sc_g1])
    cal_groups = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    cand_groups = np.array([0, 1], dtype=np.int64)
    q_base = 0.70

    # Uniform weights: ESS = 30 >= 15 -> NO shrinkage toward q_base
    w_unif = np.ones(60, dtype=np.float64)
    q_mvcp = tracker._compute_mvcp_quantiles(cal_scores, w_unif, cal_groups, cand_groups, q_base)
    expected_q0 = weighted_conformal_quantile(sc_g0, np.ones(30), 0.10, test_weight=1.0)
    expected_q1 = weighted_conformal_quantile(sc_g1, np.ones(30), 0.10, test_weight=1.0)
    assert q_mvcp[0] == pytest.approx(expected_q0)
    assert q_mvcp[1] == pytest.approx(expected_q1)

    # Skewed weights on group 0 so ESS < 15 -> shrinkage toward q_base (0.70 > expected_q0)
    w_skew = np.ones(60, dtype=np.float64)
    w_skew[0] = 100.0  # ESS on group 0 drops well below 15
    q_mvcp_skew = tracker._compute_mvcp_quantiles(cal_scores, w_skew, cal_groups, cand_groups, q_base)
    q0_unshrunk = weighted_conformal_quantile(sc_g0, w_skew[:30], 0.10, test_weight=1.0)
    assert q_mvcp_skew[0] > q0_unshrunk
    assert q_mvcp_skew[0] <= q_base


def test_density_ratio_adaptive_bins_and_eb_shrinkage_exchangeable_vs_shifted():
    """Exchangeable small pools shrink weights toward 1.0 (high Kish ESS); shifted pools preserve strong reweighting."""
    rng = np.random.default_rng(2026)
    n_cal, n_cand = 400, 200
    cal_g = rng.integers(0, 4, size=n_cal)
    cand_g = rng.integers(0, 4, size=n_cand)
    cal_l = rng.normal(0.0, 1.0, size=n_cal)
    cand_l_iid = rng.normal(0.0, 1.0, size=n_cand)

    w_iid = compute_density_ratio_weights(
        cal_l, cal_g, cand_l_iid, cand_g, adaptive_bins=True, eb_shrinkage=True
    )
    ess_iid = float((w_iid.sum() ** 2) / max(float((w_iid ** 2).sum()), 1e-12))
    # Under i.i.d. exchangeability, EB shrinkage keeps Kish ESS close to n_cal (well above 90%)
    assert ess_iid >= 0.90 * n_cal
    assert float(np.std(w_iid)) < 0.25

    # Under genuine covariate shift, weights still strongly upweight the shifted region
    cand_l_shift = rng.normal(1.8, 1.0, size=n_cand)
    w_shift = compute_density_ratio_weights(
        cal_l, cal_g, cand_l_shift, cand_g, adaptive_bins=True, eb_shrinkage=True
    )
    assert float(w_shift[cal_l > 0.5].mean()) > 1.5 * float(w_shift[cal_l < -0.5].mean())

    # Positive temperature scale invariance is preserved
    w_shift_scaled = compute_density_ratio_weights(
        3.7 * cal_l, cal_g, 3.7 * cand_l_shift, cand_g, adaptive_bins=True, eb_shrinkage=True
    )
    assert np.allclose(w_shift, w_shift_scaled, atol=1e-12)

