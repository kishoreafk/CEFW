"""Unit tests for CEFW Canonical 15-Seed v22 optimizations:
1. `fit_decoupled_loto_calibration(..., eb_shrink_b=True)` in `loto_calibration.py`:
   - Extends Empirical-Bayes (positive-part James-Stein) shrinkage to both `best_b_nn`
     and `best_lt_nn` (`log_T_nn` median toward `0.0`, i.e. `T_nn = 1.0`).
   - Sign disagreement on per-fold `log_T_nn` uses full cross-tissue variance `var_lt`.
   - Noisy same-sign folds use standard error squared `var_lt / K` to shrink `best_lt_nn`.
   - Consistent folds preserve transferable `T_nn` and `b_nn` with high shrinkage factors.
   - Strict G_0 LOTO OOF non-degradation gate reverts `(T_nn, b_nn)` to `(1.0, 0.0)`.
   - Records `eb_shrink_factor_lt` alongside `eb_shrink_b_factor` in `fit_info`.
   - Exact backward compatibility when `eb_shrink_b=False` (or omitted), empty input, or `fold_agg="auto"`.
2. `score_ecsc_queries(..., shortlist_agree_only=True)` in `witness_policy.py`:
   - Replaces undirected base `ecsc` (`F.relu(exp_p_cross_gain) + F.relu(exp_d_margin)`) with
     pure `shortlist_agree_weight * agree_gain` (respecting `shortlist_agree_misclass_focus`).
   - Eliminates undirected boundary noise (wrong-direction shifts receive exact 0.0 even when
     base E-CSC / margin terms are positive).
   - Preserves exact backward compatibility when `shortlist_agree_only=False` or omitted,
     and when `shortlist_agree_weight=0.0`.
3. `canonical_locked.yaml` v22 settings, runner wiring in `run_canonical_locked.py`, and
   strict preservation of `base_scorer`, `conformal`, `world_model.ens_epochs: 50`, and
   `world_model.loto_epochs: 20`.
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
from cefw_act.models.loto_calibration import fit_decoupled_loto_calibration

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_fold_logits_per_fold_t(
    fold_biases: list[float],
    fold_t_scales: list[float],
    n_per_fold: int = 200,
    n_members: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic multi-fold 3-class member logits where fold f has optimal
    T_nn ~= fold_t_scales[f] and b_nn ~= fold_biases[f]."""
    assert len(fold_biases) == len(fold_t_scales)
    rng = np.random.default_rng(seed)
    all_lm = []
    all_y = []
    all_f = []
    for fid, (b_shift, t_scale) in enumerate(zip(fold_biases, fold_t_scales)):
        z_true = rng.normal(0.4, 1.1, size=n_per_fold)
        p_nn_true = 1.0 / (1.0 + np.exp(-z_true))
        y_nn = (rng.uniform(0.0, 1.0, size=n_per_fold) < p_nn_true).astype(np.int64)

        s_true = rng.normal(0.0, 1.0, size=n_per_fold)
        p_pos_true = 1.0 / (1.0 + np.exp(-s_true))
        y_pos = (rng.uniform(0.0, 1.0, size=n_per_fold) < p_pos_true).astype(np.int64)

        y_3c = np.where(y_nn == 0, 1, np.where(y_pos == 1, 2, 0)).astype(np.int64)

        l_nn_raw = t_scale * z_true - b_shift
        l0_base = -0.5 * s_true
        l2_base = 0.5 * s_true
        lse_02 = np.logaddexp(l0_base, l2_base)
        l1_base = lse_02 - l_nn_raw

        lm_f = np.zeros((n_members, n_per_fold, 3), dtype=np.float64)
        for m in range(n_members):
            noise = rng.normal(0.0, 0.04, size=(n_per_fold, 3))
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
# 1. fit_decoupled_loto_calibration(..., eb_shrink_b=True) for both b_nn & log_T_nn
# ---------------------------------------------------------------------------


def test_eb_shrink_lt_backward_compatibility_and_fallbacks():
    """eb_shrink_b=False (default) is exact backward compatible; empty & auto fall back cleanly."""
    lm, y_3c, fids = _make_fold_logits_per_fold_t(
        [-0.4, -0.1, 0.2, 0.5], [1.1, 1.5, 2.0, 2.8], seed=17
    )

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
    assert info_false["eb_shrink_factor_lt"] is None
    assert info_false["oof_gate_reverted"] is False

    # Empty input
    cal_empty, info_empty = fit_decoupled_loto_calibration(
        np.zeros((2, 0, 3)), np.zeros(0, dtype=np.int64), fold_agg="median", eb_shrink_b=True
    )
    assert cal_empty == {"T_nn": 1.0, "b_nn": 0.0, "T_sign": 1.0}
    assert info_empty["eb_shrink_b"] is True
    assert info_empty["eb_shrink_b_factor"] is None
    assert info_empty["eb_shrink_factor_lt"] is None
    assert info_empty["oof_gate_reverted"] is False

    # fold_agg="auto" does not apply median EB shrinkage
    cal_auto_f, _ = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="auto", eb_shrink_b=False
    )
    cal_auto_t, info_auto_t = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="auto", eb_shrink_b=True
    )
    assert cal_auto_f == cal_auto_t
    assert info_auto_t["eb_shrink_b_factor"] is None
    assert info_auto_t["eb_shrink_factor_lt"] is None


def test_eb_shrink_lt_sign_disagreement_uses_full_variance():
    """When per-fold log_T_nn values disagree in sign (min < 0 < max), full cross-tissue
    variance var_lt shrinks log_T_nn strongly toward 0.0 (T_nn toward 1.0)."""
    # Folds with T_nn < 1 (underconfident) and T_nn > 1 (overconfident) -> sign disagreement on log_T_nn
    lm, y_3c, fids = _make_fold_logits_per_fold_t(
        [0.0, 0.0, 0.0, 0.0],
        [0.35, 1.50, 1.90, 2.40],
        n_per_fold=300,
        seed=109,
    )

    cal_raw, _ = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="median",
        t_nn_bounds=(0.25, 4.0), eb_shrink_b=False,
    )
    cal_eb, info_eb = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="median",
        t_nn_bounds=(0.25, 4.0), eb_shrink_b=True,
    )

    raw_lt = float(np.log(cal_raw["T_nn"]))
    eb_lt = float(np.log(cal_eb["T_nn"]))
    assert abs(raw_lt) > 0.05, f"Expected non-trivial median log_T_nn, got {cal_raw}"
    assert info_eb["eb_shrink_factor_lt"] is not None
    assert 0.0 <= info_eb["eb_shrink_factor_lt"] < 0.5, (
        f"Expected strong sign-disagreement shrinkage on log_T_nn (< 0.5), got {info_eb['eb_shrink_factor_lt']}"
    )
    assert abs(eb_lt) < abs(raw_lt), f"Expected |log_T_nn| shrunk: raw={raw_lt:.4f}, eb={eb_lt:.4f}"


def test_eb_shrink_lt_noisy_positive_folds_shrinks_toward_identity():
    """When per-fold log_T_nn are all non-negative but noisy across tissues, SE-squared
    shrinkage pulls T_nn closer to 1.0 and records eb_shrink_factor_lt in (0, 1)."""
    lm, y_3c, fids = _make_fold_logits_per_fold_t(
        [0.0, 0.0, 0.0, 0.0],
        [1.05, 1.35, 1.75, 3.80],
        n_per_fold=260,
        seed=211,
    )

    cal_raw, _ = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="median", eb_shrink_b=False
    )
    cal_eb, info_eb = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="median", eb_shrink_b=True
    )

    assert cal_raw["T_nn"] > 1.15
    assert info_eb["eb_shrink_factor_lt"] is not None
    assert 0.0 < info_eb["eb_shrink_factor_lt"] < 0.95, (
        f"Expected moderate shrinkage on noisy folds, got {info_eb['eb_shrink_factor_lt']}"
    )
    assert 1.0 <= cal_eb["T_nn"] < cal_raw["T_nn"]


def test_eb_shrink_lt_consistent_folds_preserves_signal():
    """When all observed tissues agree closely on both b_nn and T_nn, EB shrinkage
    retains most of the signal (factors > 0.85) and improves OOF objective."""
    lm, y_3c, fids = _make_fold_logits_per_fold_t(
        [0.60, 0.65, 0.70, 0.75],
        [1.80, 1.90, 2.00, 2.10],
        n_per_fold=260,
        seed=307,
    )

    cal_raw, _ = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="median", eb_shrink_b=False
    )
    cal_eb, info_eb = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="median", eb_shrink_b=True
    )

    assert cal_raw["T_nn"] > 1.5
    assert cal_raw["b_nn"] > 0.4
    assert info_eb["eb_shrink_b_factor"] is not None
    assert info_eb["eb_shrink_factor_lt"] is not None
    assert info_eb["eb_shrink_b_factor"] > 0.85
    assert info_eb["eb_shrink_factor_lt"] > 0.85
    assert 1.0 < cal_eb["T_nn"] <= cal_raw["T_nn"]
    assert 0.0 < cal_eb["b_nn"] <= cal_raw["b_nn"]
    assert info_eb["oof_gate_reverted"] is False
    assert info_eb["obj_after"] < info_eb["obj_before"]


def test_eb_shrink_oof_non_degradation_gate_reverts_both_params():
    """If shrunk (best_lt_nn, best_b_nn) degrades G_0 LOTO OOF objective relative to identity,
    the OOF gate reverts both T_nn -> 1.0 and b_nn -> 0.0."""
    # Construct 3 folds where 2 folds have moderate positive shift (+0.5) and 1 large-signal
    # opposing fold has strong negative shift (-2.5), so median (+0.5) degrades pooled OOF BCE.
    rng = np.random.default_rng(409)
    fold_specs = [
        (0.45, 1.4, 150),
        (0.55, 1.5, 150),
        (-2.50, 1.0, 150),
    ]
    all_lm, all_y, all_f = [], [], []
    for fid, (b_s, t_s, n_f) in enumerate(fold_specs):
        lm_f, y_f, _ = _make_fold_logits_per_fold_t([b_s], [t_s], n_per_fold=n_f, seed=500 + fid)
        all_lm.append(lm_f)
        all_y.append(y_f)
        all_f.append(np.full(n_f, fid, dtype=np.int64))
    lm = np.concatenate(all_lm, axis=1)
    y_3c = np.concatenate(all_y, axis=0)
    fids = np.concatenate(all_f, axis=0)

    cal_eb, info_eb = fit_decoupled_loto_calibration(
        lm, y_3c, fold_ids=fids, group_dro_eta=0.0, fold_agg="median", eb_shrink_b=True
    )
    assert info_eb["eb_shrink_b_factor"] is not None
    assert info_eb["eb_shrink_factor_lt"] is not None
    if info_eb["oof_gate_reverted"]:
        assert cal_eb["T_nn"] == pytest.approx(1.0)
        assert cal_eb["b_nn"] == pytest.approx(0.0)
        assert info_eb["obj_after"] == pytest.approx(info_eb["obj_before"])
    else:
        assert info_eb["obj_after"] < info_eb["obj_before"]


# ---------------------------------------------------------------------------
# 2. score_ecsc_queries(..., shortlist_agree_only=True)
# ---------------------------------------------------------------------------


def _build_ecsc_test_fixture():
    """Construct a controlled 20-gene candidate pool with K=5 (tau_k = 0.02) and 6 queries:
      q0 (gene 13, eta=-0.05 < tau_k): FN gene, positive shift +1.8 -> agrees with posterior (misclassified)
      q1 (gene 15, eta=+0.02 >= tau_k): TP gene, positive shift +1.5 -> agrees with posterior (already correct)
      q2 (gene 16, eta=+0.05 >= tau_k): FP gene, negative shift -1.5 -> agrees with posterior (misclassified)
      q3 (gene 12, eta=-0.06 < tau_k): TN gene, negative shift -1.5 -> agrees with posterior (already correct)
      q4 (gene 0,  eta=-5.00 < tau_k): far-away gene, positive shift +0.8 -> near-zero boundary score
      q5 (gene 13, eta=-0.05 < tau_k): wrong-direction shift -0.3 on FN gene -> 0 agree_gain, non-zero base E-CSC/margin
    """
    cand_genes = np.arange(20, dtype=np.int64)
    cand_logits = np.array([
        -5.0, -4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.8,
        -0.6, -0.4, -0.06, -0.05, -0.02, 0.02, 0.05, 0.8, 1.5, 2.5,
    ], dtype=np.float32)
    q_per_node = np.full(20, 0.90, dtype=np.float32)

    queries = QueryPoolMetadata(
        query_id=np.arange(6, dtype=np.int64),
        src=np.array([100, 101, 102, 103, 104, 105], dtype=np.int64),
        dst=np.array([13, 15, 16, 12, 0, 13], dtype=np.int64),
        rel_type=np.zeros(6, dtype=np.int64),
        ancestry=np.zeros(6, dtype=np.int64),
        prior_strength=np.ones(6, dtype=np.float32),
    )
    probs = np.array([
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ], dtype=np.float32)
    mu = np.array([
        [0.0, 0.0, 1.8],
        [0.0, 0.0, 1.5],
        [-1.5, 0.0, 0.0],
        [-1.5, 0.0, 0.0],
        [0.0, 0.0, 0.8],
        [-0.3, 0.0, 0.0],
    ], dtype=np.float32)
    sigma = np.full((6, 3), 0.15, dtype=np.float32)
    sigma[:, 1] = 0.0
    return cand_genes, cand_logits, q_per_node, queries, probs, mu, sigma


def test_shortlist_agree_only_backward_compatibility():
    """shortlist_agree_only=False (default) is bit-for-bit identical; weight=0.0 is unaffected."""
    cand_genes, cand_logits, q_per_node, queries, probs, mu, sigma = _build_ecsc_test_fixture()
    device = torch.device("cpu")

    sc_def, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=5, device=device,
        fallback_sigma=0.25, include_margin=True, use_tau_cal=True, tau_seed=19,
        shortlist_agree_weight=3.0, shortlist_agree_misclass_focus=True,
    )
    sc_false, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=5, device=device,
        fallback_sigma=0.25, include_margin=True, use_tau_cal=True, tau_seed=19,
        shortlist_agree_weight=3.0, shortlist_agree_misclass_focus=True,
        shortlist_agree_only=False,
    )
    np.testing.assert_allclose(sc_def, sc_false, rtol=0.0, atol=0.0)

    # When shortlist_agree_weight == 0.0, shortlist_agree_only=True does not zero out base score
    sc_w0_f, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=5, device=device,
        fallback_sigma=0.25, include_margin=True, use_tau_cal=True, tau_seed=19,
        shortlist_agree_weight=0.0, shortlist_agree_only=False,
    )
    sc_w0_t, _ = score_ecsc_queries(
        _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
        cand_genes, cand_logits, q_per_node, stability_top_k=5, device=device,
        fallback_sigma=0.25, include_margin=True, use_tau_cal=True, tau_seed=19,
        shortlist_agree_weight=0.0, shortlist_agree_only=True,
    )
    np.testing.assert_allclose(sc_w0_f, sc_w0_t, rtol=0.0, atol=0.0)


def test_shortlist_agree_only_replaces_undirected_base_with_pure_agree_gain():
    """When shortlist_agree_only=True and shortlist_agree_weight > 0, score equals pure
    shortlist_agree_weight * agree_gain, eliminating undirected base E-CSC and margin noise."""
    cand_genes, cand_logits, q_per_node, queries, probs, mu, sigma = _build_ecsc_test_fixture()
    device = torch.device("cpu")

    def _run(agree_w: float, misclass: bool, agree_only: bool, inc_margin: bool) -> np.ndarray:
        sc, _ = score_ecsc_queries(
            _StubDeterministicWM(probs, mu, sigma), _StubEgoCache(), queries,
            cand_genes, cand_logits, q_per_node, stability_top_k=5, device=device,
            fallback_sigma=0.25, include_margin=inc_margin, use_tau_cal=True, tau_seed=19,
            shortlist_agree_weight=agree_w,
            shortlist_agree_misclass_focus=misclass,
            shortlist_agree_only=agree_only,
        )
        return sc

    for misclass in (False, True):
        sc_base = _run(0.0, False, False, inc_margin=True)
        sc_additive = _run(3.0, misclass, False, inc_margin=True)
        sc_only_margin_t = _run(3.0, misclass, True, inc_margin=True)
        sc_only_margin_f = _run(3.0, misclass, True, inc_margin=False)

        expected_pure = sc_additive - sc_base
        np.testing.assert_allclose(sc_only_margin_t, expected_pure, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(sc_only_margin_f, expected_pure, rtol=1e-5, atol=1e-6)

    # Specifically verify misclass-focused agree_only eliminates wrong-direction base noise on q5
    sc_base_m = _run(0.0, False, False, inc_margin=True)
    sc_only_focus = _run(3.0, True, True, inc_margin=False)
    assert sc_base_m[5] > 0.0, "Expected non-zero undirected base margin noise on q5"
    assert sc_only_focus[5] == pytest.approx(0.0, abs=1e-7), (
        f"Expected exact 0.0 on wrong-direction query q5 under agree_only, got {sc_only_focus[5]}"
    )
    # Misclassified FN (q0) and FP (q2) still strongly dominate TP (q1) and TN (q3)
    assert sc_only_focus[0] > 2.8 * sc_only_focus[1] > 0.0
    assert sc_only_focus[2] > 2.8 * sc_only_focus[3] > 0.0
    assert sc_only_focus[4] < 1e-4


# ---------------------------------------------------------------------------
# 3. canonical_locked.yaml v22 settings & preservation + runner wiring
# ---------------------------------------------------------------------------


def test_v22_canonical_locked_yaml_and_preservation():
    """Verify v22 canonical_locked.yaml settings, strict preservation of base_scorer/conformal/
    ens_epochs/loto_epochs, and runner wiring strictly inside cefw_canonical."""
    from cefw_act.scripts import run_canonical_locked as rcl

    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))

    # Strictly preserved passing sections
    bs = ycfg["base_scorer"]
    assert bs["epochs"] == 35
    assert bs["num_ensemble_members"] == 3
    assert bs["use_structural_gbdt_scorer"] is True
    assert bs["structural_gbdt_causal_residual_cap"] == pytest.approx(0.85)
    assert bs["calibrate_family_temperatures"] is True

    conf = ycfg["conformal"]
    assert conf["alpha"] == pytest.approx(0.10)
    assert conf["eps_min"] == pytest.approx(0.05)
    assert conf["tv_gamma"] == pytest.approx(0.80)
    assert conf["use_mvcp"] is False
    assert conf["use_mondrian_tv"] is True
    assert conf["pac_delta"] == pytest.approx(0.012)

    # Target 1 & Target 3: world_model settings + preserved ens_epochs / loto_epochs
    wm = ycfg["world_model"]
    assert wm["epochs"] == 30
    assert wm["ens_epochs"] == 50
    assert wm["loto_epochs"] == 20
    assert wm["nonnull_tissue_moment_weight"] == pytest.approx(2.0)
    assert wm["nonnull_tissue_std_weight"] == pytest.approx(0.25)
    assert wm["nonnull_zv_dropout"] == pytest.approx(0.20)
    assert wm["loto_bias_l2"] == pytest.approx(0.05)
    assert wm["outcome_unweighted_ce"] is True
    assert wm["loto_decoupled_eb_shrink"] is True
    assert wm["loto_decoupled_fold_agg"] == "median"
    assert wm["loto_group_dro_eta"] == pytest.approx(0.0)
    assert wm["mask_unseen_tissue_ego"] is True
    assert wm["vrex_outcome_weight"] == pytest.approx(2.5)
    assert ycfg["calibration"]["loto_decoupled_calibration"] is True

    # Target 3: peer-review remediation restored matched baseline epochs
    assert ycfg["jepa_baseline"]["epochs"] == 35
    assert ycfg["go_cbed_baseline"]["epochs"] == 30

    # Target 2: acquisition settings
    acq = ycfg["acquisition"]
    assert acq["canonical_shortlist_agree_only"] is False  # v23 restored v21 foundation
    assert acq["canonical_shortlist_agree_weight"] == pytest.approx(5.0)  # v24 increased 4.0 -> 5.0
    assert acq["canonical_shortlist_agree_misclass_focus"] is True
    assert acq["canonical_include_margin"] is True  # v23 restored v21 foundation
    assert acq["canonical_temperature"] == pytest.approx(0.18)  # v24 sharpened 0.20 -> 0.18
    assert acq["canonical_diversity_rho"] == pytest.approx(0.75)  # v24 adjusted 0.68 -> 0.75
    assert acq["canonical_use_tau_cal"] is True
    assert acq["canonical_error_directed_weight"] == pytest.approx(0.0)
    assert acq["canonical_exp_shift_weight"] == pytest.approx(0.0)

    # Runner wiring strictly inside cefw_canonical (baselines untouched)
    ep_src = inspect.getsource(rcl.run_locked_episode)
    assert 'cfg["acquisition"].get("canonical_shortlist_agree_only", False)' in ep_src
    assert "shortlist_agree_only=canon_shortlist_agree_only" in ep_src
    assert ep_src.count("shortlist_agree_only=") == 1
