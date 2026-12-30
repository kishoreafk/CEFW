"""Unit and statistical verification tests for density-ratio conformal tracking and stochastic batch sampling."""

from __future__ import annotations

import inspect
import numpy as np
import pytest

from cefw_act.acquisition.conformal_shortlist import (
    ConformalShortlistTracker,
    compute_density_ratio_weights,
    make_group_ids,
    sigmoid,
    weighted_conformal_quantile,
)
from cefw_act.acquisition.witness_policy import (
    select_batch_greedy_diverse,
    select_batch_with_eps_floor,
)
from cefw_act.scripts.eval_g3_conformal_sweep import replay_trace_config


def test_weighted_conformal_quantile_no_uniform_decay_collapse():
    """Uniformly scaled weights (e.g. gamma^15 at n=125) must not collapse q to 1.0."""
    rng = np.random.default_rng(42)
    n_g = 125
    scores = rng.uniform(0.05, 0.85, size=n_g)
    w_unit = np.ones(n_g, dtype=np.float64)
    w_decayed = np.full(n_g, 0.80 ** 15, dtype=np.float64)

    q_unit = weighted_conformal_quantile(scores, w_unit, alpha=0.10, test_weight=1.0)
    q_decayed = weighted_conformal_quantile(scores, w_decayed, alpha=0.10, test_weight=1.0)

    assert q_unit < 1.0
    assert np.isclose(q_decayed, q_unit, atol=1e-12)
    # Genuine tiny sample size (n=5, alpha=0.10 => 0.9*(5+1)=5.4 > 5) still returns 1.0
    assert weighted_conformal_quantile(scores[:5], np.ones(5), alpha=0.10, test_weight=1.0) == 1.0


def test_15_round_horizon_stability_no_shortlist_collapse():
    """15-round episode with tv_gamma=0.80 and n_g=125 keeps q_global < 1.0, avoids 100% shortlist collapse, and keeps coverage near 1 - alpha."""
    rng = np.random.default_rng(2026)
    alpha = 0.10
    n_cal = 500   # 4 strata x 125
    n_cand = 500
    group_names = {
        0: "EUR_high_deg",
        1: "EUR_low_deg",
        2: "SAS_high_deg",
        3: "SAS_low_deg",
    }

    # Strict disjoint split of calibration and candidate pools
    cal_anc = np.array([0] * 250 + [1] * 250, dtype=np.int64)
    cand_anc = np.array([0] * 250 + [1] * 250, dtype=np.int64)

    cal_deg = np.tile(np.array([1, 5], dtype=np.int64), n_cal // 2)
    cand_deg = np.tile(np.array([1, 5], dtype=np.int64), n_cand // 2)

    # Well-calibrated logits + true labels
    cal_logits = rng.normal(0.0, 2.2, size=n_cal)
    cand_logits = rng.normal(0.0, 2.2, size=n_cand)
    cal_labels = (rng.random(n_cal) < sigmoid(cal_logits)).astype(np.int64)
    cand_labels = (rng.random(n_cand) < sigmoid(cand_logits)).astype(np.int64)

    cp = ConformalShortlistTracker(
        alpha=alpha,
        eps_min=0.05,
        tv_gamma=0.80,
        use_mvcp=False,
        use_mondrian_tv=True,
    )
    cp.reset(n_cal)

    coverages = []
    for t in range(16):  # rounds 0..15
        if t > 0:
            # Simulate active-learning queries adding edges and shifting candidate logits slightly
            queried_idx = rng.choice(n_cand, size=20, replace=False)
            cand_deg[queried_idx] += 1
            cand_logits[queried_idx] += rng.normal(0.08, 0.15, size=len(queried_idx))

        deg_thresh = float(np.median(cal_deg))
        cal_groups, _ = make_group_ids(cal_anc, cal_deg, deg_threshold=deg_thresh)
        cand_groups, _ = make_group_ids(cand_anc, cand_deg, deg_threshold=deg_thresh)

        cp.update_density_ratio_weights(
            cal_logits, cal_groups, cand_logits, cand_groups,
            round_idx=t, cal_degrees=cal_deg, cand_degrees=cand_deg,
        )
        snap = cp.calibrate_and_evaluate(
            cal_logits, cal_labels, cal_groups,
            cand_logits, cand_labels, cand_groups,
            round_idx=t, group_names=group_names,
        )
        coverages.append(snap.empirical_coverage)
        assert snap.q_global < 1.0, f"q_global collapsed to 1.0 at round {t}"
        assert np.all(snap.q_per_node < 1.0), f"Stratum quantile collapsed to 1.0 at round {t}"
        assert snap.shortlist_size < n_cand, f"Shortlist collapsed to 100% at round {t}"

    # Empirical coverage across rounds stays near nominal 1 - alpha = 0.90
    mean_cov = float(np.mean(coverages))
    assert 0.85 <= mean_cov <= 0.95, f"Mean empirical coverage {mean_cov:.4f} drifted far from 0.90"


def test_disjoint_calibration_weights_update_and_zero_label_leakage():
    """Calibration weights update non-trivially across rounds for disjoint pools, stay in [0.25, 4.0], and ignore labels."""
    rng = np.random.default_rng(7)
    n_cal, n_cand = 200, 200
    cal_anc = rng.integers(0, 2, size=n_cal)
    cand_anc = rng.integers(0, 2, size=n_cand)
    cal_deg = rng.integers(1, 6, size=n_cal)
    cand_deg = rng.integers(1, 6, size=n_cand)
    cal_logits = rng.normal(0.0, 1.5, size=n_cal)
    cand_logits = rng.normal(0.0, 1.5, size=n_cand)

    deg_thresh = float(np.median(cal_deg))
    cal_g, _ = make_group_ids(cal_anc, cal_deg, deg_threshold=deg_thresh)
    cand_g, _ = make_group_ids(cand_anc, cand_deg, deg_threshold=deg_thresh)

    cp = ConformalShortlistTracker(alpha=0.10, tv_gamma=0.80, use_mvcp=False, use_mondrian_tv=True)
    cp.reset(n_cal)

    w0 = cp.update_density_ratio_weights(
        cal_logits, cal_g, cand_logits, cand_g,
        round_idx=0, cal_degrees=cal_deg, cand_degrees=cand_deg,
    )
    assert np.all(w0 >= 0.25) and np.all(w0 <= 4.0)

    # Shift candidate pool (higher logits & higher degrees, disjoint from calibration pool)
    cand_logits_shifted = cand_logits + 1.5
    cand_deg_shifted = cand_deg + 4
    cand_g_shifted, _ = make_group_ids(cand_anc, cand_deg_shifted, deg_threshold=deg_thresh)

    w1 = cp.update_density_ratio_weights(
        cal_logits, cal_g, cand_logits_shifted, cand_g_shifted,
        round_idx=1, cal_degrees=cal_deg, cand_degrees=cand_deg_shifted,
    )
    assert np.all(w1 >= 0.25) and np.all(w1 <= 4.0)
    assert not np.allclose(w1, 1.0), "Calibration weights remained trivial all-1.0"
    assert not np.allclose(w1, w0), "Calibration weights failed to adapt to covariate shift"
    assert np.any(cp._cal_last_updated_round == 1), "Round tags did not update for active calibration region"

    # Scale invariance of density ratio under positive temperature scaling T_scorer
    w_scaled = compute_density_ratio_weights(
        cal_logits / 2.5, cal_g, cand_logits_shifted / 2.5, cand_g_shifted,
        cal_degrees=cal_deg, cand_degrees=cand_deg_shifted,
    )
    w_unscaled = compute_density_ratio_weights(
        cal_logits, cal_g, cand_logits_shifted, cand_g_shifted,
        cal_degrees=cal_deg, cand_degrees=cand_deg_shifted,
    )
    assert np.allclose(w_scaled, w_unscaled, atol=1e-12)


@pytest.mark.parametrize("selector_kind", ["eps_floor", "greedy_diverse"])
def test_monte_carlo_batch_sampling_matches_reported_pi(selector_kind: str):
    """Empirical first-draw frequencies match returned chosen_pi[0] within sampling tolerance and obey chosen_pi >= eps / m."""
    rng = np.random.default_rng(12345)
    scores = np.array([3.0, 2.2, 1.5, 0.8, 0.3, -0.2, -0.8, -1.5, -2.0, -2.5], dtype=np.float64)
    dst_nodes = np.array([10, 10, 11, 11, 12, 12, 13, 13, 14, 14], dtype=np.int64)
    m = len(scores)
    batch_size = 4
    eps_greedy = 0.15
    temperature = 0.7
    n_trials = 25000

    first_draw_counts = np.zeros(m, dtype=np.int64)
    reported_first_pi = np.full(m, np.nan, dtype=np.float64)
    min_pi_floor = eps_greedy / float(m)

    for _ in range(n_trials):
        if selector_kind == "eps_floor":
            chosen, chosen_pi = select_batch_with_eps_floor(
                scores, batch_size, eps_greedy, temperature, rng
            )
        else:
            chosen, chosen_pi = select_batch_greedy_diverse(
                scores, dst_nodes, batch_size, eps_greedy, temperature, rng, diversity_rho=0.5
            )

        assert len(chosen) == batch_size
        assert len(np.unique(chosen)) == batch_size, "Duplicate query selected in batch"
        assert np.all(chosen_pi >= min_pi_floor - 1e-12), (
            f"Reported pi {chosen_pi.min()} fell below eps/m = {min_pi_floor}"
        )
        i0 = int(chosen[0])
        first_draw_counts[i0] += 1
        if np.isnan(reported_first_pi[i0]):
            reported_first_pi[i0] = chosen_pi[0]
        else:
            assert np.isclose(reported_first_pi[i0], chosen_pi[0], atol=1e-12)

    assert not np.any(np.isnan(reported_first_pi)), "Every item should be drawn at least once"
    emp_freq = first_draw_counts / float(n_trials)
    # 5-sigma binomial tolerance: sqrt(p*(1-p)/N) <= 0.5 / sqrt(25000) = 0.00316 -> 5*se <= 0.016
    max_abs_err = float(np.max(np.abs(emp_freq - reported_first_pi)))
    assert max_abs_err < 0.015, (
        f"[{selector_kind}] Empirical first-draw freq diverged from reported pi: max_err={max_abs_err:.5f}"
    )


def test_greedy_diverse_applies_diversity_rho_on_subsequent_draws():
    """Verify diversity_rho < 1 reduces second-draw probability of selecting another edge on the same gene."""
    scores = np.array([5.0, 5.0, 4.5, 4.5], dtype=np.float64)
    dst_nodes = np.array([100, 100, 200, 200], dtype=np.int64)
    n_trials = 4000

    rng_div = np.random.default_rng(99)
    same_gene_div = 0
    for _ in range(n_trials):
        chosen, chosen_pi = select_batch_greedy_diverse(
            scores, dst_nodes, batch_size=2, eps_greedy=0.05, temperature=0.3, rng=rng_div, diversity_rho=0.2
        )
        assert np.all(chosen_pi >= 0.05 / len(scores) - 1e-12)
        if dst_nodes[chosen[0]] == dst_nodes[chosen[1]]:
            same_gene_div += 1

    rng_nodiv = np.random.default_rng(99)
    same_gene_nodiv = 0
    for _ in range(n_trials):
        chosen, _ = select_batch_greedy_diverse(
            scores, dst_nodes, batch_size=2, eps_greedy=0.05, temperature=0.3, rng=rng_nodiv, diversity_rho=1.0
        )
        if dst_nodes[chosen[0]] == dst_nodes[chosen[1]]:
            same_gene_nodiv += 1

    assert same_gene_div < same_gene_nodiv - 200


def test_make_group_ids_clean_signature_and_round_refresh():
    """make_group_ids has no unused is_conflict_obs parameter and reflects newly revealed edges."""
    sig = inspect.signature(make_group_ids)
    assert "is_conflict_obs" not in sig.parameters
    assert list(sig.parameters.keys()) == ["node_ancestry", "obs_degree", "deg_threshold"]

    num_nodes = 10
    ancestry = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
    cal_idx = np.array([0, 1, 2, 5, 6], dtype=np.int64)
    cand_idx = np.array([3, 4, 7, 8, 9], dtype=np.int64)

    # Round 0 observed edges
    obs_dst_0 = np.array([0, 0, 0, 1, 2, 5, 5, 5, 6, 3, 7], dtype=np.int64)
    deg_0 = np.bincount(obs_dst_0, minlength=num_nodes)
    thresh_0 = float(np.median(deg_0[cal_idx]))
    cand_g0, _ = make_group_ids(ancestry[cand_idx], deg_0[cand_idx], deg_threshold=thresh_0)

    # Round 1: reveal new edges incident to candidate nodes 3 and 7
    obs_dst_1 = np.concatenate([obs_dst_0, np.array([3, 3, 3, 7, 7, 7], dtype=np.int64)])
    deg_1 = np.bincount(obs_dst_1, minlength=num_nodes)
    thresh_1 = float(np.median(deg_1[cal_idx]))
    cand_g1, _ = make_group_ids(ancestry[cand_idx], deg_1[cand_idx], deg_threshold=thresh_1)

    assert not np.array_equal(cand_g0, cand_g1), "Mondrian candidate groups did not refresh with new edges"
    # Nodes 3 (EUR) and 7 (SAS) transitioned from low_deg (1, 3) to high_deg (0, 2)
    assert cand_g0[0] == 1 and cand_g1[0] == 0
    assert cand_g0[2] == 3 and cand_g1[2] == 2


def test_offline_replay_matches_online_coverage_and_shortlist_size():
    """Offline replay in eval_g3_conformal_sweep matches online coverage and shortlist size within 1e-3."""
    rng = np.random.default_rng(31415)
    n_cal, n_cand = 200, 200
    gamma = 0.80
    alpha = 0.10
    strata_names = {
        0: "CSA_depleted_high_deg",
        1: "CSA_depleted_low_deg",
        2: "CSA_covered_high_deg",
        3: "CSA_covered_low_deg",
    }

    cal_anc = rng.integers(0, 2, size=n_cal)
    cand_anc = rng.integers(0, 2, size=n_cand)
    cal_deg = rng.integers(1, 5, size=n_cal)
    cand_deg = rng.integers(1, 5, size=n_cand)
    cal_logits = rng.normal(0.0, 2.0, size=n_cal)
    cand_logits = rng.normal(0.0, 2.0, size=n_cand)
    cal_y = (rng.random(n_cal) < sigmoid(cal_logits)).astype(np.int64)
    cand_y = (rng.random(n_cand) < sigmoid(cand_logits)).astype(np.int64)

    cp = ConformalShortlistTracker(
        alpha=alpha, eps_min=0.05, tv_gamma=gamma, use_mvcp=False, use_mondrian_tv=True
    )
    cp.reset(n_cal)

    online_rounds = []
    trace_rounds = []
    cal_g0, cand_g0 = None, None
    for t in range(6):
        if t > 0:
            q_idx = rng.choice(n_cand, size=15, replace=False)
            cand_deg[q_idx] += 2
            cand_logits[q_idx] += rng.normal(0.25, 0.2, size=len(q_idx))
        deg_thresh = float(np.median(cal_deg))
        cal_g, _ = make_group_ids(cal_anc, cal_deg, deg_threshold=deg_thresh)
        cand_g, _ = make_group_ids(cand_anc, cand_deg, deg_threshold=deg_thresh)
        if t == 0:
            cal_g0, cand_g0 = cal_g.copy(), cand_g.copy()

        cp.update_density_ratio_weights(
            cal_logits, cal_g, cand_logits, cand_g,
            round_idx=t, cal_degrees=cal_deg, cand_degrees=cand_deg,
        )
        snap = cp.calibrate_and_evaluate(
            cal_logits, cal_y, cal_g, cand_logits, cand_y, cand_g,
            round_idx=t, group_names=strata_names,
        )
        online_rounds.append({
            "round": t,
            "empirical_coverage": snap.empirical_coverage,
            "shortlist_size": snap.shortlist_size,
            "cal_weights": cp.cal_weights.copy(),
        })
        trace_rounds.append({
            "round": t,
            "cal_logits": [round(float(x), 5) for x in cal_logits],
            "cand_logits": [round(float(x), 5) for x in cand_logits],
            "cal_groups": cal_g.astype(int).tolist(),
            "cand_groups": cand_g.astype(int).tolist(),
            "cal_degrees": cal_deg.astype(int).tolist(),
            "cand_degrees": cand_deg.astype(int).tolist(),
            "cal_weights": [round(float(x), 6) for x in cp.cal_weights],
            "queried_dst_genes": [],
            "pi_sel": [],
        })

    trace = {
        "T_scorer": 1.0,
        "tv_gamma": gamma,
        "cal_gene_ids": list(range(n_cal)),
        "cal_y": cal_y.tolist(),
        "cand_y": cand_y.tolist(),
        "cal_groups": cal_g0.tolist(),
        "cand_groups": cand_g0.tolist(),
        "rounds": trace_rounds,
    }

    rep = replay_trace_config(trace, strata_names, use_t_scorer=False, gamma=gamma, alpha_eff=alpha)
    assert len(rep["rounds"]) == len(online_rounds)
    for rr, oo in zip(rep["rounds"], online_rounds):
        assert abs(rr["cov"] - oo["empirical_coverage"]) < 1e-3
        assert abs(rr["shortlist_size"] - oo["shortlist_size"]) <= 1e-3
        assert np.allclose(rr["cal_weights"], oo["cal_weights"], atol=1e-4)
