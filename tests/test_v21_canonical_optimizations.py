"""Unit tests for CEFW Canonical 15-Seed v21 optimizations:
1. `fit_decoupled_loto_calibration(..., eb_shrink_b=True)` in `loto_calibration.py`:
   - Exact backward compatibility when `eb_shrink_b` is omitted or `False`.
   - Inter-fold sign-disagreement Empirical-Bayes shrinkage toward `0.0` using full `var_b`.
   - Same-sign inter-fold standard-error shrinkage using `var_b / len(fold_bs)`.
   - Strict G_0 LOTO OOF non-degradation revert gate reverting `(T_nn, b_nn)` to `(1.0, 0.0)`.
   - `fit_info` diagnostics (`eb_shrink_b`, `eb_shrink_b_factor`, `oof_gate_reverted`) and
     empty / non-median fallback handling.
2. `score_ecsc_queries(..., shortlist_agree_weight=3.0, shortlist_agree_misclass_focus=True)`:
   - Exact backward compatibility when `shortlist_agree_misclass_focus` is omitted or `False`.
   - Prioritizes misclassified boundary genes (FN below tau_k with high p_in_post, FP above
     tau_k with low p_in_post) by ~3-4x over already-correctly-placed boundary genes.
   - Preserves exact zero-gain on wrong-direction shifts and near-zero gain on far-away genes.
   - Zero oracle/label leakage.
3. `canonical_locked.yaml` v21 configuration, preserved passing targets, and runner/LOTO wiring.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from cefw_act.acquisition.witness_policy import score_ecsc_queries
from cefw_act.data.synthetic_oracle import QueryPoolMetadata
from cefw_act.models.loto_calibration import (
    fit_decoupled_loto_calibration,
    fit_loto_ensemble_outcome_temp,
)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_fold_logits(
    fold_biases: list[float],
    n_per_fold: int = 160,
    n_members: int = 3,
    t_scale: float = 1.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic multi-fold 3-class member logits where each fold f has true log-odds
    l_true = l_pred / t_scale + fold_biases[f], so fold f's optimal b_nn is ~fold_biases[f]."""
    rng = np.random.default_rng(seed)
    all_lm = []
    all_y = []
    all_f = []
    for fid, b_shift in enumerate(fold_biases):
        # True non-null log-odds
        z_true = rng.normal(0.5, 1.0, size=n_per_fold)
        p_nn_true = 1.0 / (1.0 + np.exp(-z_true))
        y_nn = (rng.uniform(0.0, 1.0, size=n_per_fold) < p_nn_true).astype(np.int64)
        # Sign log-odds
        s_true = rng.normal(0.0, 1.0, size=n_per_fold)
        p_pos_true = 1.0 / (1.0 + np.exp(-s_true))
        y_pos = (rng.uniform(0.0, 1.0, size=n_per_fold) < p_pos_true).astype(np.int64)
        # 3-class index: 0=-1, 1=null, 2=+1
        y_3c = np.where(y_nn == 0, 1, np.where(y_pos == 1, 2, 0)).astype(np.int64)

        # Raw predicted non-null log-odds shifted by -b_shift and scaled by t_scale
        l_nn_raw = t_scale * (z_true - b_shift)
        # Construct 3-class logits such that logaddexp(l0, l2) - l1 == l_nn_raw and l2 - l0 == s_true
        # Let l0 = -0.5 * s_true, l2 = +0.5 * s_true => logaddexp(l0, l2) = log(2*cosh(0.5*s_true))
        l0_base = -0.5 * s_true
        l2_base = 0.5 * s_true
        lse_02 = np.logaddexp(l0_base, l2_base)
        l1_base = lse_02 - l_nn_raw

        lm_f = np.zeros((n_members, n_per_fold, 3), dtype=np.float64)
        for m in range(n_members):
            noise = rng.normal(0.0, 0.05, size=(n_per_fold, 3))
            lm_f[m, :, 0] = l0_base + noise[:, 0]
            lm_f[m, :, 1] = l1_base + noise[:, 1]
            lm_f[m, :, 2] = l2_base + noise[:, 2]

        all_lm.append(lm_f)
        all_y.append(y_3c)
        all_f.append(np.full(n_per_fold, fid, dtype=np.int64))

    return (
        np.concatenate(all_lm, axis=1),
        np.concatenate(all_y, axis=0),
        np.concatenate(all_f, axis=0),
    )


class _StubEgoCache:
    def __init__(self, feat_dim: int = 8):
        self.feat_dim = feat_dim

    def get_ego_summaries(self, nodes):
        arr = np.asarray(nodes, dtype=np.int64)
        out = np.zeros((len(arr), self.feat_dim), dtype=np.float32)
        out[:, 0] = arr.astype(np.float32)
        return out


class _StubDeterministicWM:
    """Deterministic stub ensemble WM returning pre-specified (probs, mu, sigma) per query."""

    def __init__(self, probs: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
        self._probs = torch.tensor(probs, dtype=torch.float32)
        self._mu = torch.tensor(mu, dtype=torch.float32)
        self._sigma = torch.tensor(sigma, dtype=torch.float32)
        self._cursor = 0

    def eval(self):
        self._cursor = 0
        return self

    def predict_batch(self, xv, xu, rt, at, outcome_temp=1.0, outcome_logit_bias=None, decoupled_cal=None):
        bsz = xv.shape[0]
        s = self._cursor
        e = s + bsz
        self._cursor = e
        p = self._probs[s:e].to(xv.device)
        mu = self._mu[s:e].to(xv.device)
        sig = self._sigma[s:e].to(xv.device)
        return p, mu, sig, None, None


# ---------------------------------------------------------------------------
# 1. fit_decoupled_loto_calibration(..., eb_shrink_b=True)
# ---------------------------------------------------------------------------


def test_eb_shrink_b_backward_compatibility_and_fallbacks():
    """eb_shrink_b=False (default) is bit-for-bit identical; empty & auto fold_agg fall back cleanly."""
    lm, y_3c, fids = _make_fold_logits([-0.6, -0.2, 0.05, 0.5], seed=11)

    cal_def, info_def = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="median"
    )
    cal_false, info_false = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="median", eb_shrink_b=False
    )
    assert cal_def == cal_false
    assert info_def == info_false
    assert info_false["eb_shrink_b"] is False
    assert info_false["eb_shrink_b_factor"] is None
    assert info_false["oof_gate_reverted"] is False

    # Empty input
    cal_empty, info_empty = fit_decoupled_loto_calibration(
        np.zeros((2, 0, 3)), np.zeros(0, dtype=np.int64), fold_agg="median", eb_shrink_b=True
    )
    assert cal_empty == {"T_nn": 1.0, "b_nn": 0.0, "T_sign": 1.0}
    assert info_empty["eb_shrink_b"] is True
    assert info_empty["eb_shrink_b_factor"] is None
    assert info_empty["oof_gate_reverted"] is False

    # fold_agg="auto" does not apply median EB shrinkage
    cal_auto_f, info_auto_f = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="auto", eb_shrink_b=False
    )
    cal_auto_t, info_auto_t = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="auto", eb_shrink_b=True
    )
    assert cal_auto_f == cal_auto_t
    assert info_auto_t["eb_shrink_b"] is True
    assert info_auto_t["eb_shrink_b_factor"] is None
    assert info_auto_t["oof_gate_reverted"] is False


def test_eb_shrink_b_sign_disagreement_shrinks_strongly_toward_zero():
    """When held-out tissues disagree in sign (like AD-NS), full cross-tissue variance var_b
    shrinks b_nn strongly toward 0.0."""
    # Mirrors AD-NS LOTO OOF: 3 negative folds and 1 positive fold -> sign disagreement
    lm, y_3c, fids = _make_fold_logits([-0.65, -0.35, -0.15, +0.75], n_per_fold=220, t_scale=1.6, seed=101)

    cal_raw, info_raw = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="median", eb_shrink_b=False
    )
    cal_eb, info_eb = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="median", eb_shrink_b=True
    )

    assert abs(cal_raw["b_nn"]) > 0.10, f"Expected non-trivial median b_nn, got {cal_raw}"
    assert info_eb["eb_shrink_b"] is True
    assert info_eb["eb_shrink_b_factor"] is not None
    assert 0.0 <= info_eb["eb_shrink_b_factor"] < 0.5, (
        f"Expected strong sign-disagreement shrinkage factor < 0.5, got {info_eb['eb_shrink_b_factor']}"
    )
    assert abs(cal_eb["b_nn"]) < abs(cal_raw["b_nn"]) * 0.6


def test_eb_shrink_b_same_sign_uses_se_squared_and_preserves_signal():
    """When all observed tissue folds agree in sign, noise_b = var_b / K preserves most of
    the transferable global intercept shift without reverting."""
    lm, y_3c, fids = _make_fold_logits([+0.55, +0.65, +0.75, +0.85], n_per_fold=220, t_scale=1.3, seed=202)

    cal_raw, _ = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="median", eb_shrink_b=False
    )
    cal_eb, info_eb = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="median", eb_shrink_b=True
    )

    assert cal_raw["b_nn"] > 0.4
    assert info_eb["eb_shrink_b"] is True
    assert info_eb["eb_shrink_b_factor"] is not None
    assert info_eb["eb_shrink_b_factor"] > 0.85, (
        f"Expected light SE-based shrinkage (> 0.85) on consistent positive folds, got {info_eb['eb_shrink_b_factor']}"
    )
    assert 0.0 < cal_eb["b_nn"] <= cal_raw["b_nn"]
    assert info_eb["oof_gate_reverted"] is False
    assert info_eb["obj_after"] < info_eb["obj_before"]


def test_eb_shrink_b_oof_non_degradation_gate_reverts_to_identity():
    """If the shrunk median (T_nn, b_nn) does not improve pooled G_0 LOTO OOF objective,
    the strict OOF gate must revert (T_nn, b_nn) to identity (1.0, 0.0)."""
    # Construct 3 folds where:
    # - Folds 0 & 1 have well-scaled varying logits (pinning fold opt T_nn = 1.0) with slight bias b ~ +0.4
    # - Fold 2 has severe overconfident false positives (l_nn = +4.5, y_nn = 0 -> fold opt b = -1.5)
    # Median picks (T_nn = 1.0, b_nn ~ +0.4); with T_nn = 1.0 pinned, any positive b_nn hurts Fold 2's
    # BCE far more than it helps Folds 0 & 1, so pooled OOF strictly degrades and the gate must revert.
    rng = np.random.default_rng(404)
    n_f = 160
    all_lm, all_y, all_f = [], [], []
    for fid in range(3):
        if fid < 2:
            z_true = rng.normal(0.0, 2.5, size=n_f)
            p_nn_true = 1.0 / (1.0 + np.exp(-z_true))
            y_nn = (rng.uniform(0.0, 1.0, size=n_f) < p_nn_true).astype(np.int64)
            # Underconfident logits (0.5 * z_true) strictly pin fold optimal T_nn to lower bound 1.0
            l_nn_val = 0.5 * z_true - 0.6
        else:
            y_nn = np.zeros(n_f, dtype=np.int64)
            l_nn_val = np.full(n_f, 4.5, dtype=np.float64)
        y_3c = np.where(y_nn == 0, 1, np.where(rng.uniform(0.0, 1.0, size=n_f) < 0.5, 2, 0)).astype(np.int64)
        l1_val = np.log(2.0) - l_nn_val
        lm_f = np.zeros((3, n_f, 3), dtype=np.float64)
        lm_f[:, :, 1] = l1_val[None, :]
        all_lm.append(lm_f)
        all_y.append(y_3c)
        all_f.append(np.full(n_f, fid, dtype=np.int64))

    lm_deg = np.concatenate(all_lm, axis=1)
    y_deg = np.concatenate(all_y, axis=0)
    f_deg = np.concatenate(all_f, axis=0)

    _, info_deg_raw = fit_decoupled_loto_calibration(
        lm_deg, y_deg, fold_ids=f_deg, group_dro_eta=0.0, fold_agg="median", eb_shrink_b=False, l2_reg=0.0
    )
    assert info_deg_raw["obj_after"] > info_deg_raw["obj_before"], (
        f"Test setup requires raw median to degrade pooled OOF; got {info_deg_raw}"
    )

    cal_deg_eb, info_deg_eb = fit_decoupled_loto_calibration(
        lm_deg, y_deg, fold_ids=f_deg, group_dro_eta=0.0, fold_agg="median", eb_shrink_b=True, l2_reg=0.0
    )
    assert info_deg_eb["oof_gate_reverted"] is True
    assert cal_deg_eb["T_nn"] == pytest.approx(1.0)
    assert cal_deg_eb["b_nn"] == pytest.approx(0.0)
    assert info_deg_eb["obj_after"] == pytest.approx(info_deg_eb["obj_before"])


# ---------------------------------------------------------------------------
# 2. score_ecsc_queries(..., shortlist_agree_misclass_focus=True)
# ---------------------------------------------------------------------------


def test_shortlist_agree_misclass_focus_backward_compat():
    """Omitted vs False are bit-for-bit identical; when shortlist_agree_weight==0, True has no effect."""
    cand_genes = np.arange(10, 20, dtype=np.int64)
    cand_logits = np.linspace(-1.0, 1.0, 10).astype(np.float32)
    q_per_node = np.full(10, 0.85, dtype=np.float32)
    queries = QueryPoolMetadata(
        query_id=np.arange(4, dtype=np.int64),
        src=np.array([100, 101, 102, 103], dtype=np.int64),
        dst=np.array([13, 14, 15, 16], dtype=np.int64),
        rel_type=np.zeros(4, dtype=np.int64),
        ancestry=np.zeros(4, dtype=np.int64),
        prior_strength=np.ones(4, dtype=np.float32),
    )
    probs = np.array([[0.1, 0.2, 0.7]] * 4, dtype=np.float32)
    mu = np.array([[-0.3, 0.0, 0.8]] * 4, dtype=np.float32)
    sigma = np.array([[0.1, 0.0, 0.1]] * 4, dtype=np.float32)
    device = torch.device("cpu")

    sc_def, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=5, device=device,
        use_tau_cal=True, tau_seed=7, shortlist_agree_weight=3.0,
    )
    sc_false, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=5, device=device,
        use_tau_cal=True, tau_seed=7, shortlist_agree_weight=3.0,
        shortlist_agree_misclass_focus=False,
    )
    np.testing.assert_allclose(sc_def, sc_false, atol=0.0, rtol=0.0)

    # When shortlist_agree_weight == 0.0, shortlist_agree_misclass_focus=True has zero effect
    sc_w0_f, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=5, device=device,
        use_tau_cal=True, tau_seed=7, shortlist_agree_weight=0.0,
        shortlist_agree_misclass_focus=False,
    )
    sc_w0_t, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=5, device=device,
        use_tau_cal=True, tau_seed=7, shortlist_agree_weight=0.0,
        shortlist_agree_misclass_focus=True,
    )
    np.testing.assert_allclose(sc_w0_f, sc_w0_t, atol=0.0, rtol=0.0)


def test_shortlist_agree_misclass_focus_prioritizes_misclassified_boundary_genes():
    """Misclassified boundary genes (FN below tau_k with high p_in_post; FP above tau_k with
    low p_in_post) receive ~3-4x higher agree_gain than already-correctly-placed boundary genes,
    while wrong-direction shifts get exact 0.0 and far-away genes get near-zero gain."""
    # 10 candidate genes, stability_top_k = 5
    # Sorted logits: [-5.0, -4.0, -3.0, -0.02, -0.02, 0.02, 0.02, 0.02, 4.0, 5.0]
    # Top-5 threshold tau_k = 0.02; gene 17 stays at 0.02 as anchor so mu_tau_post = 0.02.
    cand_genes = np.arange(10, 20, dtype=np.int64)
    cand_logits = np.array(
        [-5.0, -4.0, -3.0, -0.02, -0.02, 0.02, 0.02, 0.02, 4.0, 5.0],
        dtype=np.float32,
    )
    q_per_node = np.full(10, 0.50, dtype=np.float32)  # margin term = 0

    # Queries:
    # q0 -> gene 13 (eta=-0.02 < tau_k, misclassified FN): strong upward shift (+1.5) -> p_in_post ~ 1, i_curr = 0
    # q1 -> gene 15 (eta=+0.02 >= tau_k, already-correct TP): strong upward shift (+1.5) -> p_in_post ~ 1, i_curr = 1
    # q2 -> gene 16 (eta=+0.02 >= tau_k, misclassified FP): strong downward shift (-1.5) -> p_in_post ~ 0, i_curr = 1
    # q3 -> gene 14 (eta=-0.02 < tau_k, already-correct TN): strong downward shift (-1.5) -> p_in_post ~ 0, i_curr = 0
    # q4 -> gene 10 (eta=-5.0, far below tau_k): upward shift (+0.8) -> still far from tau_k -> exp_di ~ 0
    # q5 -> gene 13 (same FN gene, wrong-direction downward shift -0.8): p_in_post > 0.5 but exp_di < 0 -> agree_gain == 0
    # Note: to keep q0's gene 13 strongly positive in posterior, give q0 +1.8 and q5 -0.3 so sum_mu(13) = +1.5.
    queries = QueryPoolMetadata(
        query_id=np.arange(6, dtype=np.int64),
        src=np.array([100, 101, 102, 103, 104, 105], dtype=np.int64),
        dst=np.array([13, 15, 16, 14, 10, 13], dtype=np.int64),
        rel_type=np.zeros(6, dtype=np.int64),
        ancestry=np.zeros(6, dtype=np.int64),
        prior_strength=np.ones(6, dtype=np.float32),
    )
    probs = np.array([
        [0.0, 0.0, 1.0],  # q0: deterministic +1
        [0.0, 0.0, 1.0],  # q1: deterministic +1
        [1.0, 0.0, 0.0],  # q2: deterministic -1
        [1.0, 0.0, 0.0],  # q3: deterministic -1
        [0.0, 0.0, 1.0],  # q4: deterministic +1 (far gene)
        [1.0, 0.0, 0.0],  # q5: deterministic -1 (wrong direction on FN gene 13)
    ], dtype=np.float32)
    mu = np.array([
        [0.0, 0.0, 1.8],   # q0
        [0.0, 0.0, 1.5],   # q1
        [-1.5, 0.0, 0.0],  # q2
        [-1.5, 0.0, 0.0],  # q3
        [0.0, 0.0, 0.8],   # q4 (far away: -5.0 + 0.8 = -4.2 << 0.02)
        [-0.3, 0.0, 0.0],  # q5 (wrong direction on gene 13)
    ], dtype=np.float32)
    sigma = np.full((6, 3), 0.15, dtype=np.float32)
    sigma[:, 1] = 0.0
    device = torch.device("cpu")

    def _run(agree_w: float, misclass: bool) -> np.ndarray:
        sc, _ = score_ecsc_queries(
            _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
            cand_genes, cand_logits, q_per_node, stability_top_k=5, device=device,
            fallback_sigma=0.25, include_margin=False, use_tau_cal=True, tau_seed=19,
            shortlist_agree_weight=agree_w,
            shortlist_agree_misclass_focus=misclass,
        )
        return sc

    sc_base = _run(0.0, False)
    sc_unfocused = _run(3.0, False)
    sc_focused = _run(3.0, True)

    gain_unfocused = sc_unfocused - sc_base
    gain_focused = sc_focused - sc_base

    # 1) FN (q0) vs already-correct TP (q1): focused gain gives ~3-4x priority to misclassified FN
    assert gain_focused[0] > 0.0
    assert gain_focused[1] > 0.0
    ratio_fn_tp = float(gain_focused[0] / gain_focused[1])
    assert ratio_fn_tp > 2.8, f"Expected >= 2.8x priority for misclassified FN over TP, got {ratio_fn_tp:.3f}"
    assert gain_focused[1] < gain_unfocused[1] * 0.45

    # 2) FP (q2) vs already-correct TN (q3): focused gain gives ~3-4x priority to misclassified FP
    assert gain_focused[2] > 0.0
    assert gain_focused[3] > 0.0
    ratio_fp_tn = float(gain_focused[2] / gain_focused[3])
    assert ratio_fp_tn > 2.8, f"Expected >= 2.8x priority for misclassified FP over TN, got {ratio_fp_tn:.3f}"
    assert gain_focused[3] < gain_unfocused[3] * 0.45

    # 3) Far-away gene (q4): boundary kernel keeps gain near-zero
    assert gain_focused[4] < 1e-4, f"Expected near-zero gain on far-away gene, got {gain_focused[4]}"

    # 4) Wrong-direction shift on FN gene (q5): exact 0.0 agree_gain
    assert gain_focused[5] == pytest.approx(0.0, abs=1e-7)


# ---------------------------------------------------------------------------
# 3. canonical_locked.yaml v21 config & runner / LOTO wiring
# ---------------------------------------------------------------------------


def test_v21_canonical_locked_yaml_and_wiring():
    """Verify v21 canonical_locked.yaml parameters, preserved passing targets, and code wiring."""
    from cefw_act.scripts import run_canonical_locked as rcl

    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))

    # Preserved passing sections (base_scorer, conformal, epoch budgets)
    assert ycfg["base_scorer"]["epochs"] == 35
    assert ycfg["base_scorer"]["num_ensemble_members"] == 3
    assert ycfg["base_scorer"]["use_structural_gbdt_scorer"] is True
    assert ycfg["conformal"]["alpha"] == pytest.approx(0.10)
    assert ycfg["conformal"]["tv_gamma"] == pytest.approx(0.80)
    assert ycfg["conformal"]["pac_delta"] == pytest.approx(0.012)
    assert ycfg["jepa_baseline"]["epochs"] == 35  # peer-review remediation restored matched budget
    assert ycfg["go_cbed_baseline"]["epochs"] == 30  # peer-review remediation restored matched budget

    # Target 1: world_model & calibration settings
    wm = ycfg["world_model"]
    assert wm["epochs"] == 30  # v22 trimmed det baseline 40 -> 30
    assert wm["ens_epochs"] == 50
    assert wm["loto_epochs"] == 20
    assert wm["outcome_unweighted_ce"] is True
    assert ycfg["calibration"]["loto_decoupled_calibration"] is True
    assert wm["loto_decoupled_fold_agg"] == "median"
    assert wm["loto_decoupled_eb_shrink"] is True
    assert wm["loto_group_dro_eta"] == pytest.approx(0.0)
    assert wm["mask_unseen_tissue_ego"] is True
    assert wm["vrex_outcome_weight"] == pytest.approx(2.5)
    assert wm["nonnull_tissue_moment_weight"] == pytest.approx(2.0)  # v22 reverted 2.5 -> 2.0
    assert wm["nonnull_tissue_std_weight"] == pytest.approx(0.25)  # v22 reverted 0.20 -> 0.25

    # Target 2: acquisition settings
    acq = ycfg["acquisition"]
    assert acq["canonical_error_directed_weight"] == pytest.approx(0.0)
    assert acq["canonical_shortlist_agree_weight"] == pytest.approx(5.0)  # v24 increased 4.0 -> 5.0
    assert acq["canonical_shortlist_agree_misclass_focus"] is True
    assert acq["canonical_use_tau_cal"] is True
    assert acq["canonical_include_margin"] is True  # v23 restored v21 foundation
    assert acq["canonical_unsigned_cross_gain"] is False
    assert acq["canonical_topk_var_reduction"] is False
    assert acq["canonical_lucb_balance"] is False
    assert acq["canonical_post_discrepancy_weight"] == pytest.approx(0.0)
    assert acq["canonical_exp_shift_weight"] == pytest.approx(0.0)
    assert acq["canonical_temperature"] == pytest.approx(0.18)  # v24 sharpened 0.20 -> 0.18
    assert acq["canonical_diversity_rho"] == pytest.approx(0.75)  # v24 adjusted 0.68 -> 0.75

    # LOTO wiring
    loto_src = inspect.getsource(fit_loto_ensemble_outcome_temp)
    assert 'wm_cfg.get("loto_decoupled_eb_shrink", False)' in loto_src
    assert "eb_shrink_b=eff_decoupled_eb_shrink" in loto_src

    # Runner wiring strictly inside cefw_canonical (baselines untouched)
    ep_src = inspect.getsource(rcl.run_locked_episode)
    assert 'cfg["acquisition"].get("canonical_shortlist_agree_misclass_focus", False)' in ep_src
    assert "shortlist_agree_misclass_focus=canon_shortlist_agree_misclass_focus" in ep_src
    assert ep_src.count("shortlist_agree_misclass_focus=") == 1
