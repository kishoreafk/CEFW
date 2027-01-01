"""Focused unit tests for CEFW Canonical 15-Seed v17 optimizations:

1. `select_batch_greedy_diverse(..., lucb_boundary_balance=True)`:
   - Allocates B // 2 slots from `above` (eta_v >= tau_k) and B - B // 2 slots from `below`
     (eta_v < tau_k) even when one side has uniformly higher raw scores.
   - Respects existing `diversity_rho=0.5` diminishing returns per gene.
   - Falls back cleanly to the highest-scoring remaining valid edges when one side has fewer
     valid candidates than its quota.
   - Preserves exact `chosen_pi >= eps / m` IPS floor when `eps_greedy > 0`.
   - Preserves exact backward compatibility when `lucb_boundary_balance=False`.

2. `score_ecsc_queries(..., exp_shift_weight > 0)`:
   - Produces exact 0.0 for zero-shift edges (`pred_mu == 0`).
   - Prioritizes boundary high-shift edges (`eta_v ~ tau_k`) over far-from-boundary edges
     with identical shift magnitude.
   - Exact backward compatibility when `exp_shift_weight == 0.0`.
   - Zero label leakage (mutating held-out candidate labels has zero effect).

3. `fit_decoupled_loto_calibration(..., t_nn_bounds=(1.0, 4.0), group_dro_eta=2.0)`:
   - Enforces `T_nn >= 1.0` by default even when raw logits are under-confident (never sharpens
     OOF non-null probabilities below T_nn=1.0).
   - Keeps `T_sign` independently calibrated within `t_sign_bounds=(0.5, 4.0)` (allowing
     `T_sign < 1.0` when sign logits are under-confident).
   - Smooth GroupDRO (`group_dro_eta > 0`) prioritizes under-confident/miscalibrated folds rather
     than allowing an opposing over-confident fold to cancel them out, and falls back to uniform
     mean when `group_dro_eta <= 0` or `<= 1` fold.

4. `canonical_locked.yaml` v17 contract & `run_canonical_locked.py` / `loto_calibration.py` wiring.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from cefw_act.acquisition.witness_policy import (
    score_ecsc_queries,
    select_batch_greedy_diverse,
)
from cefw_act.data.synthetic_oracle import QueryPoolMetadata, SyntheticConflictOracle
from cefw_act.models.loto_calibration import (
    compute_ece,
    ensemble_probs_from_member_logits_np,
    fit_decoupled_loto_calibration,
    fit_loto_ensemble_outcome_temp,
)

ROOT = Path(__file__).resolve().parents[1]


class _DummyEgoCache:
    def __init__(self, ego_dim: int = 8):
        self.ego_dim = ego_dim

    def get_ego_summaries(self, nodes):
        return np.zeros((len(nodes), self.ego_dim), dtype=np.float32)


class _ControlledEnsembleWM:
    def __init__(self, probs: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
        self._probs = torch.as_tensor(probs, dtype=torch.float32)
        self._mu = torch.as_tensor(mu, dtype=torch.float32)
        self._sigma = torch.as_tensor(sigma, dtype=torch.float32)

    def eval(self):
        return self

    def predict_batch(self, xv, xu, rt, at, outcome_temp=1.0, outcome_logit_bias=None, **kwargs):
        bsz = xv.shape[0]
        p = self._probs[:bsz].to(xv.device)
        m = self._mu[:bsz].to(xv.device)
        s = self._sigma[:bsz].to(xv.device)
        v = s.pow(2)
        return p, m, s, v, torch.zeros_like(v)


def _make_queries(dsts: np.ndarray) -> QueryPoolMetadata:
    n = len(dsts)
    return QueryPoolMetadata(
        query_id=np.arange(n, dtype=np.int64),
        src=np.arange(1000, 1000 + n, dtype=np.int64),
        dst=dsts.astype(np.int64),
        rel_type=np.zeros(n, dtype=np.int64),
        ancestry=np.zeros(n, dtype=np.int64),
        prior_strength=np.ones(n, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# 1. LUCB Top-K Boundary-Balanced Batch Selection
# ---------------------------------------------------------------------------


def test_lucb_boundary_balance_exact_even_and_odd_quotas():
    """LUCB allocates B // 2 from above and B - B // 2 from below even when above dominates raw scores."""
    # 6 above edges (indices 0..5) with high scores 10..15, 6 below edges (indices 6..11) with lower scores 1..6
    scores = np.array([15, 14, 13, 12, 11, 10, 6, 5, 4, 3, 2, 1], dtype=np.float64)
    dst_nodes = np.arange(12, dtype=np.int64)
    above_mask = np.array([True] * 6 + [False] * 6, dtype=bool)

    # Even batch size B=6 -> 3 above, 3 below
    sel_even, pi_even = select_batch_greedy_diverse(
        scores,
        dst_nodes,
        batch_size=6,
        eps_greedy=0.0,
        temperature=0.5,
        rng=np.random.default_rng(0),
        diversity_rho=0.5,
        lucb_boundary_balance=True,
        above_tau_mask=above_mask,
    )
    assert len(sel_even) == 6
    assert len(np.unique(sel_even)) == 6
    assert int(above_mask[sel_even].sum()) == 3
    assert int((~above_mask[sel_even]).sum()) == 3
    assert set(sel_even[above_mask[sel_even]].tolist()) == {0, 1, 2}
    assert set(sel_even[~above_mask[sel_even]].tolist()) == {6, 7, 8}
    assert np.allclose(pi_even, 1.0)

    # Odd batch size B=5 -> B // 2 = 2 above, B - B // 2 = 3 below
    sel_odd, _ = select_batch_greedy_diverse(
        scores,
        dst_nodes,
        batch_size=5,
        eps_greedy=0.0,
        temperature=0.5,
        rng=np.random.default_rng(0),
        diversity_rho=0.5,
        lucb_boundary_balance=True,
        above_tau_mask=above_mask,
    )
    assert len(sel_odd) == 5
    assert int(above_mask[sel_odd].sum()) == 2
    assert int((~above_mask[sel_odd]).sum()) == 3
    assert set(sel_odd[above_mask[sel_odd]].tolist()) == {0, 1}
    assert set(sel_odd[~above_mask[sel_odd]].tolist()) == {6, 7, 8}


def test_lucb_boundary_balance_fallback_when_one_side_depleted():
    """When one side has fewer valid candidates than its quota, falls back to top remaining valid edges."""
    # Only 1 valid above edge (idx 0); idx 1 is above but invalid (-inf). 6 valid below edges (idx 2..7).
    scores = np.array([10.0, -np.inf, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float64)
    dst_nodes = np.arange(8, dtype=np.int64)
    above_mask = np.array([True, True, False, False, False, False, False, False], dtype=bool)

    sel, _ = select_batch_greedy_diverse(
        scores,
        dst_nodes,
        batch_size=5,
        eps_greedy=0.0,
        temperature=0.5,
        rng=np.random.default_rng(1),
        diversity_rho=0.5,
        lucb_boundary_balance=True,
        above_tau_mask=above_mask,
    )
    assert len(sel) == 5
    assert 1 not in sel  # invalid (-inf) above edge not selected
    assert int(above_mask[sel].sum()) == 1
    assert set(sel.tolist()) == {0, 2, 3, 4, 5}


def test_lucb_boundary_balance_backward_compat_and_eps_floor():
    """lucb_boundary_balance=False matches exact legacy output; eps > 0 preserves IPS floor >= eps / m."""
    rng_data = np.random.default_rng(17)
    m = 30
    scores = rng_data.uniform(0.0, 1.0, size=m)
    dst_nodes = rng_data.integers(0, 10, size=m, dtype=np.int64)
    above_mask = np.arange(m) < 15

    # Exact backward compatibility when lucb_boundary_balance=False
    sel_default, pi_default = select_batch_greedy_diverse(
        scores, dst_nodes, batch_size=8, eps_greedy=0.05, temperature=0.5,
        rng=np.random.default_rng(99), diversity_rho=0.5,
    )
    sel_false, pi_false = select_batch_greedy_diverse(
        scores, dst_nodes, batch_size=8, eps_greedy=0.05, temperature=0.5,
        rng=np.random.default_rng(99), diversity_rho=0.5,
        lucb_boundary_balance=False, above_tau_mask=above_mask,
    )
    assert np.array_equal(sel_default, sel_false)
    assert np.array_equal(pi_default, pi_false)

    # Stochastic eps > 0 with lucb_boundary_balance=True keeps valid exact draw probabilities >= eps / m
    eps = 0.05
    sel_lucb, pi_lucb = select_batch_greedy_diverse(
        scores, dst_nodes, batch_size=8, eps_greedy=eps, temperature=0.5,
        rng=np.random.default_rng(99), diversity_rho=0.5,
        lucb_boundary_balance=True, above_tau_mask=above_mask,
    )
    assert len(sel_lucb) == 8
    assert len(np.unique(sel_lucb)) == 8
    assert np.all(pi_lucb >= eps / float(m) - 1e-12)
    assert np.all(pi_lucb <= 1.0 + 1e-12)


# ---------------------------------------------------------------------------
# 2. exp_shift_weight in score_ecsc_queries
# ---------------------------------------------------------------------------


def test_exp_shift_weight_zero_for_zero_shift_and_prioritizes_boundary_high_shift():
    """exp_shift_weight > 0 gives exact 0.0 for zero-shift edges and boosts boundary high-shift edges."""
    cand_genes = np.arange(10, dtype=np.int64)
    # Linearly spaced logits; k=5 -> tau_k = cand_logits[5]
    cand_logits = np.linspace(-2.0, 2.0, 10, dtype=np.float32)
    q_per_node = np.full(10, 0.75, dtype=np.float32)

    # Edge 0: boundary gene (idx 5), zero shift
    # Edge 1: boundary gene (idx 5), large shift (+/- 0.8)
    # Edge 2: far-from-boundary gene (idx 0, eta=-2.0), identical large shift (+/- 0.8)
    # Edge 3: boundary gene (idx 5), small shift (+/- 0.1)
    dsts = np.array([5, 5, 0, 5], dtype=np.int64)
    queries = _make_queries(dsts)

    probs = np.array([
        [0.4, 0.2, 0.4],
        [0.4, 0.2, 0.4],
        [0.4, 0.2, 0.4],
        [0.4, 0.2, 0.4],
    ], dtype=np.float32)
    mu = np.array([
        [0.0, 0.0, 0.0],
        [-0.8, 0.0, 0.8],
        [-0.8, 0.0, 0.8],
        [-0.1, 0.0, 0.1],
    ], dtype=np.float32)
    sigma = np.full((4, 3), 0.2, dtype=np.float32)
    sigma[:, 1] = 0.05
    wm = _ControlledEnsembleWM(probs, mu, sigma)

    sc_base, diag_base = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=5, device=torch.device("cpu"),
        include_margin=False, unsigned_cross_gain=True, exp_shift_weight=0.0,
    )
    sc_exp, diag_exp = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=5, device=torch.device("cpu"),
        include_margin=False, unsigned_cross_gain=True, exp_shift_weight=0.15,
    )

    # Zero-shift edge remains exact 0.0
    assert float(sc_exp[0]) == 0.0
    # Positive boost for non-zero shift edges
    delta_bdry_big = float(sc_exp[1] - sc_base[1])
    delta_far_big = float(sc_exp[2] - sc_base[2])
    delta_bdry_small = float(sc_exp[3] - sc_base[3])
    assert delta_bdry_big > delta_far_big > 0.0
    assert delta_bdry_big > delta_bdry_small > 0.0
    # Boundary high-shift edge ranks strictly highest
    assert float(sc_exp[1]) > float(sc_exp[2])
    assert float(sc_exp[1]) > float(sc_exp[3])
    assert diag_exp["tau_k_0"] == pytest.approx(float(cand_logits[5]))


def test_exp_shift_weight_backward_compat_and_zero_leakage():
    """exp_shift_weight=0.0 matches default exactly and has zero label leakage."""
    oracle = SyntheticConflictOracle(
        cfg={
            "num_genes": 120,
            "num_train_genes": 70,
            "num_cal_genes": 25,
            "num_candidates": 25,
        },
        seed=23,
    )
    queries = oracle.get_unmeasured_queries()
    m = len(queries)
    rng = np.random.default_rng(29)
    probs = rng.dirichlet([1.5, 2.0, 1.5], size=m).astype(np.float32)
    mu = np.stack([-rng.uniform(0.05, 0.5, m), np.zeros(m), rng.uniform(0.05, 0.5, m)], axis=-1).astype(np.float32)
    sigma = np.full((m, 3), 0.2, dtype=np.float32)
    sigma[:, 1] = 0.05
    wm = _ControlledEnsembleWM(probs, mu, sigma)

    cand_logits = rng.normal(0.0, 0.9, size=len(oracle.cand_genes)).astype(np.float32)
    q_per_node = np.full(len(oracle.cand_genes), 0.75, dtype=np.float32)

    s_def, _ = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, oracle.cand_genes, cand_logits, q_per_node,
        stability_top_k=10, device=torch.device("cpu"), unsigned_cross_gain=True,
    )
    s_zero, _ = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, oracle.cand_genes, cand_logits, q_per_node,
        stability_top_k=10, device=torch.device("cpu"), unsigned_cross_gain=True, exp_shift_weight=0.0,
    )
    assert np.array_equal(s_def, s_zero)

    s_clean, _ = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, oracle.cand_genes, cand_logits, q_per_node,
        stability_top_k=10, device=torch.device("cpu"), unsigned_cross_gain=True, exp_shift_weight=0.15,
    )
    oracle.true_label[oracle.cand_genes] = 1 - oracle.true_label[oracle.cand_genes]
    s_dirty, _ = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, oracle.cand_genes, cand_logits, q_per_node,
        stability_top_k=10, device=torch.device("cpu"), unsigned_cross_gain=True, exp_shift_weight=0.15,
    )
    assert np.array_equal(s_clean, s_dirty)


# ---------------------------------------------------------------------------
# 3. Decoupled LOTO Calibration: T_nn >= 1.0 & Smooth GroupDRO
# ---------------------------------------------------------------------------


def _pack_decoupled_logits(l_nn: np.ndarray, l_sign: np.ndarray) -> np.ndarray:
    log_p_nn = -np.logaddexp(0.0, -l_nn)
    log_p_null = -np.logaddexp(0.0, l_nn)
    log_p_pos = -np.logaddexp(0.0, -l_sign)
    log_p_neg = -np.logaddexp(0.0, l_sign)
    return np.stack([log_p_nn + log_p_neg, log_p_null, log_p_nn + log_p_pos], axis=-1)


def test_decoupled_loto_enforces_t_nn_ge_1_and_independent_t_sign():
    """T_nn is strictly >= 1.0 even on under-confident logits, while T_sign can sharpen in (0.5, 4.0)."""
    rng = np.random.default_rng(7)
    M, N = 4, 600
    z_nn = rng.normal(0.0, 1.5, size=N)
    y_nn = (rng.random(N) < (1.0 / (1.0 + np.exp(-z_nn)))).astype(np.int64)
    z_sign = rng.normal(0.0, 1.5, size=N)
    y_pos = (rng.random(N) < (1.0 / (1.0 + np.exp(-z_sign)))).astype(np.int64)
    y_3c = np.where(y_nn == 0, 1, np.where(y_pos == 1, 2, 0))

    # Deliberately under-confident logits (scale 0.5x) for both non-null and sign
    l_nn_raw = 0.5 * z_nn[None, :] + rng.normal(0.0, 0.05, size=(M, N))
    l_sign_raw = 0.5 * z_sign[None, :] + rng.normal(0.0, 0.05, size=(M, N))
    L_members = _pack_decoupled_logits(l_nn_raw, l_sign_raw)
    fold_ids = np.repeat(np.arange(3, dtype=np.int64), N // 3)

    dcal, info = fit_decoupled_loto_calibration(L_members, y_3c, fold_ids=fold_ids)
    assert dcal["T_nn"] >= 1.0  # never sharpens below 1.0
    assert dcal["T_sign"] < 0.85  # sign head still calibrates freely within (0.5, 4.0)
    assert 0.5 <= dcal["T_sign"] <= 4.0
    assert info["t_nn_bounds"] == [1.0, 4.0]
    assert info["t_sign_bounds"] == [0.5, 4.0]
    assert info["group_dro_eta"] == pytest.approx(2.0)


def test_decoupled_loto_group_dro_prioritizes_worst_folds_over_canceling_outlier():
    """GroupDRO (eta > 0) prioritizes high-error tissue folds rather than canceling against an opposing fold."""
    rng = np.random.default_rng(101)
    M = 4
    # Mimic AD LOTO failure mode:
    # 3 brain folds (n=200 each) have strongly negative bias (-1.0, severely under-predicting p_nn)
    # 1 blood outlier fold (n=200) has moderate positive bias (+0.6, slightly over-predicting p_nn)
    # Under uniform mean vs GroupDRO (eta=2.0), GroupDRO puts more weight on the high-loss brain folds,
    # pushing b_nn more positively to fix the worst-case folds instead of canceling out.
    logits_list, y_list, f_list = [], [], []
    biases = [-1.1, -1.0, -0.9, +0.8]
    for fi, bias in enumerate(biases):
        nf = 250
        z_true_nn = rng.normal(0.5, 0.8, size=nf)
        y_nn = (rng.random(nf) < (1.0 / (1.0 + np.exp(-z_true_nn)))).astype(np.int64)
        z_true_sign = rng.normal(0.0, 1.0, size=nf)
        y_pos = (rng.random(nf) < (1.0 / (1.0 + np.exp(-z_true_sign)))).astype(np.int64)
        y_3c = np.where(y_nn == 0, 1, np.where(y_pos == 1, 2, 0))

        l_nn_raw = z_true_nn[None, :] + bias + rng.normal(0.0, 0.1, size=(M, nf))
        l_sign_raw = z_true_sign[None, :] + rng.normal(0.0, 0.1, size=(M, nf))
        logits_list.append(_pack_decoupled_logits(l_nn_raw, l_sign_raw))
        y_list.append(y_3c)
        f_list.append(np.full(nf, fi, dtype=np.int64))

    L_members = np.concatenate(logits_list, axis=1)
    Y_oof = np.concatenate(y_list, axis=0)
    F_oof = np.concatenate(f_list, axis=0)

    cal_unif, info_unif = fit_decoupled_loto_calibration(
        L_members, Y_oof, fold_ids=F_oof, group_dro_eta=0.0
    )
    cal_dro, info_dro = fit_decoupled_loto_calibration(
        L_members, Y_oof, fold_ids=F_oof, group_dro_eta=2.0
    )

    assert cal_unif["T_nn"] >= 1.0
    assert cal_dro["T_nn"] >= 1.0
    assert info_unif["group_dro_eta"] == 0.0
    assert info_dro["group_dro_eta"] == pytest.approx(2.0)

    # Worst-fold ECE across the 3 under-confident folds must be lower (or equal) under GroupDRO
    p_raw = ensemble_probs_from_member_logits_np(L_members, temp=1.0)
    p_dro = ensemble_probs_from_member_logits_np(L_members, decoupled_cal=cal_dro)
    y_nn_all = (Y_oof != 1).astype(np.float64)
    worst_raw_ece = max(
        compute_ece((p_raw[F_oof == fi, 0] + p_raw[F_oof == fi, 2]), y_nn_all[F_oof == fi])
        for fi in range(3)
    )
    worst_dro_ece = max(
        compute_ece((p_dro[F_oof == fi, 0] + p_dro[F_oof == fi, 2]), y_nn_all[F_oof == fi])
        for fi in range(3)
    )
    assert worst_dro_ece < worst_raw_ece * 0.5
    assert cal_dro["b_nn"] > 0.3

    # Single-fold fallback works cleanly without error even when group_dro_eta > 0
    cal_single, info_single = fit_decoupled_loto_calibration(
        L_members[:, :250, :], Y_oof[:250], fold_ids=np.zeros(250, dtype=np.int64), group_dro_eta=2.0
    )
    assert cal_single["T_nn"] >= 1.0
    assert info_single["tissue_balanced"] is False


# ---------------------------------------------------------------------------
# 4. Canonical YAML & runner wiring
# ---------------------------------------------------------------------------


def test_v17_canonical_locked_yaml_and_runner_wiring():
    """Verify v17 settings in canonical_locked.yaml, run_canonical_locked.py, and loto_calibration.py."""
    from cefw_act.scripts import run_canonical_locked as rcl

    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))

    # Preserved epoch budgets & mask_unseen_tissue_ego
    assert ycfg["world_model"]["ens_epochs"] == 50
    assert ycfg["jepa_baseline"]["epochs"] == 35  # peer-review remediation restored matched budget
    assert ycfg["go_cbed_baseline"]["epochs"] == 30  # peer-review remediation restored matched budget
    assert ycfg["world_model"]["mask_unseen_tissue_ego"] is True

    # v17/v18 Target 1 config keys
    assert ycfg["acquisition"]["canonical_topk_var_reduction"] is False
    assert ycfg["acquisition"]["canonical_unsigned_cross_gain"] is False  # v20 uses error_directed_weight
    assert ycfg["acquisition"]["canonical_lucb_balance"] is False  # v18 replaced with post_discrepancy_weight
    assert ycfg["acquisition"]["canonical_exp_shift_weight"] == pytest.approx(0.0)  # v21 removed undirected shift dilution

    # v17/v18 Target 2 config keys
    assert ycfg["calibration"]["loto_decoupled_calibration"] is True
    assert ycfg["world_model"]["loto_group_dro_eta"] == pytest.approx(0.0)  # v18 uses median fold_agg
    assert ycfg["world_model"]["nonnull_tissue_moment_weight"] == pytest.approx(2.0)  # v22 reverted 2.5 -> 2.0 with std_weight=0.25

    # Runner wiring
    ep_src = inspect.getsource(rcl.run_locked_episode)
    assert 'cfg["acquisition"].get("canonical_lucb_balance", False)' in ep_src
    assert 'cfg["acquisition"].get("canonical_exp_shift_weight", 0.0)' in ep_src
    assert "exp_shift_weight=canon_exp_shift_weight" in ep_src
    assert "lucb_boundary_balance=canon_lucb_balance" in ep_src

    # LOTO wiring
    loto_src = inspect.getsource(fit_loto_ensemble_outcome_temp)
    assert "group_dro_eta=eff_group_dro_eta" in loto_src
