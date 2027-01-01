"""Focused unit tests for CEFW Canonical 15-Seed v18 optimizations:

1. `score_ecsc_queries(..., post_discrepancy_weight=0.5)`:
   - Favors genuine posterior Top-K movers (`D_gene(v)` high) for both entering and exiting
     genes over stable genes with identical per-edge shift magnitude.
   - Returns exact 0.0 on zero-shift edges (`pred_mu == 0`).
   - Preserves exact backward compatibility when `post_discrepancy_weight == 0.0`.
   - Zero oracle label leakage (mutating held-out candidate labels has zero effect).

2. `fit_decoupled_loto_calibration(..., fold_agg="median")`:
   - Resists a single opposite-sign outlier tissue fold (matching the majority tissues instead
     of being pulled by the outlier).
   - Enforces `T_nn >= 1.0` while keeping `T_sign` independently calibrated in `(0.5, 4.0)`.
   - Preserves exact backward compatibility under `fold_agg="auto"`, handles `< 2` folds
     gracefully, and rejects invalid `fold_agg` values.

3. `canonical_locked.yaml` v18 contract & `run_canonical_locked.py` / `loto_calibration.py`
   wiring while keeping base scorer, conformal, and epoch settings intact.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from cefw_act.acquisition.witness_policy import score_ecsc_queries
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


def _pack_decoupled_logits(l_nn: np.ndarray, l_sign: np.ndarray) -> np.ndarray:
    log_p_nn = -np.logaddexp(0.0, -l_nn)
    log_p_null = -np.logaddexp(0.0, l_nn)
    log_p_pos = -np.logaddexp(0.0, -l_sign)
    log_p_neg = -np.logaddexp(0.0, l_sign)
    return np.stack([log_p_nn + log_p_neg, log_p_null, log_p_nn + log_p_pos], axis=-1)


# ---------------------------------------------------------------------------
# 1. post_discrepancy_weight in score_ecsc_queries
# ---------------------------------------------------------------------------


def test_post_discrepancy_weight_favors_genuine_movers_and_zero_on_zero_shift():
    """post_discrepancy_weight=0.5 boosts high-D_gene(v) entering/exiting movers and yields exact 0.0 on zero-shift."""
    cand_genes = np.arange(10, dtype=np.int64)
    # Sorted logits; k_ref=5 -> tau_k = cand_logits[5] = 0.2
    # Above Top-5: genes 5..9 (logits 0.2, 0.8, 1.4, 2.0, 2.6)
    # Below Top-5: genes 0..4 (logits -2.6, -2.0, -1.4, -0.8, -0.2)
    cand_logits = np.array([-2.6, -2.0, -1.4, -0.8, -0.2, 0.2, 0.8, 1.4, 2.0, 2.6], dtype=np.float32)
    q_per_node = np.full(10, 0.75, dtype=np.float32)

    # Edge 0: gene 4 (currently below tau_k=-0.2 < 0.2), zero shift -> must stay exact 0.0
    # Edge 1: gene 4 (currently below), strong positive shift (+1.5 with p=0.8) -> genuine entering mover (high D_gene)
    # Edge 2: gene 0 (deep below, -2.6), identical shift (+1.5 with p=0.8) -> stays below (low D_gene)
    # Edge 3: gene 5 (currently above, +0.2), strong negative shift (-1.5 with p=0.8) -> genuine exiting mover (high D_gene)
    # Edge 4: gene 9 (deep above, +2.6), identical shift (-1.5 with p=0.8) -> stays above (low D_gene)
    dsts = np.array([4, 4, 0, 5, 9], dtype=np.int64)
    queries = _make_queries(dsts)

    probs = np.array([
        [0.0, 0.2, 0.8],
        [0.0, 0.2, 0.8],
        [0.0, 0.2, 0.8],
        [0.8, 0.2, 0.0],
        [0.8, 0.2, 0.0],
    ], dtype=np.float32)
    mu = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.5],
        [0.0, 0.0, 1.5],
        [-1.5, 0.0, 0.0],
        [-1.5, 0.0, 0.0],
    ], dtype=np.float32)
    sigma = np.full((5, 3), 0.15, dtype=np.float32)
    sigma[:, 1] = 0.05
    wm = _ControlledEnsembleWM(probs, mu, sigma)

    sc_base, _ = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=5, device=torch.device("cpu"), fallback_sigma=0.15,
        include_margin=False, unsigned_cross_gain=True, post_discrepancy_weight=0.0,
    )
    sc_post, _ = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=5, device=torch.device("cpu"), fallback_sigma=0.15,
        include_margin=False, unsigned_cross_gain=True, post_discrepancy_weight=0.5,
    )

    # Zero-shift edge remains exact 0.0
    assert float(sc_post[0]) == 0.0

    # Discrepancy boost is strictly larger for genuine entering mover (gene 4) than deep-below non-mover (gene 0)
    boost_entering = float(sc_post[1] - sc_base[1])
    boost_deep_below = float(sc_post[2] - sc_base[2])
    assert boost_entering > boost_deep_below >= 0.0
    assert boost_entering > 0.2
    assert float(sc_post[1]) > float(sc_post[2])

    # Discrepancy boost is strictly larger for genuine exiting mover (gene 5) than deep-above non-mover (gene 9)
    boost_exiting = float(sc_post[3] - sc_base[3])
    boost_deep_above = float(sc_post[4] - sc_base[4])
    assert boost_exiting > boost_deep_above >= 0.0
    assert boost_exiting > 0.2
    assert float(sc_post[3]) > float(sc_post[4])


def test_post_discrepancy_weight_backward_compat_and_zero_leakage():
    """post_discrepancy_weight=0.0 matches default exactly and uses zero oracle labels."""
    oracle = SyntheticConflictOracle(
        cfg={
            "num_genes": 120,
            "num_train_genes": 70,
            "num_cal_genes": 25,
            "num_candidates": 25,
        },
        seed=31,
    )
    queries = oracle.get_unmeasured_queries()
    m = len(queries)
    rng = np.random.default_rng(37)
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
        exp_shift_weight=0.15,
    )
    s_zero, _ = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, oracle.cand_genes, cand_logits, q_per_node,
        stability_top_k=10, device=torch.device("cpu"), unsigned_cross_gain=True,
        exp_shift_weight=0.15, post_discrepancy_weight=0.0,
    )
    assert np.array_equal(s_def, s_zero)

    # Zero oracle label leakage
    s_clean, _ = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, oracle.cand_genes, cand_logits, q_per_node,
        stability_top_k=10, device=torch.device("cpu"), unsigned_cross_gain=True,
        exp_shift_weight=0.15, post_discrepancy_weight=0.5,
    )
    oracle.true_label[oracle.cand_genes] = 1 - oracle.true_label[oracle.cand_genes]
    s_dirty, _ = score_ecsc_queries(
        wm, _DummyEgoCache(), queries, oracle.cand_genes, cand_logits, q_per_node,
        stability_top_k=10, device=torch.device("cpu"), unsigned_cross_gain=True,
        exp_shift_weight=0.15, post_discrepancy_weight=0.5,
    )
    assert np.array_equal(s_clean, s_dirty)


# ---------------------------------------------------------------------------
# 2. Median Fold Aggregation in fit_decoupled_loto_calibration
# ---------------------------------------------------------------------------


def test_decoupled_loto_median_resists_single_outlier_tissue_fold():
    """fold_agg='median' matches the 3 majority brain folds instead of being pulled by 1 extreme blood outlier."""
    rng = np.random.default_rng(2026)
    M = 4
    # 3 majority tissues (brain) under-predict p_nn (bias ~ -0.6 -> optimal b_nn ~ +0.6)
    # 1 extreme outlier tissue (blood) severely over-predicts p_nn (bias = +2.2 -> huge loss, optimal b_nn ~ -1.5)
    biases = [-0.65, -0.60, -0.55, +2.20]
    logits_list, y_list, f_list = [], [], []
    for fi, bias in enumerate(biases):
        nf = 300
        z_true_nn = rng.normal(0.0, 0.8, size=nf)
        y_nn = (rng.random(nf) < (1.0 / (1.0 + np.exp(-z_true_nn)))).astype(np.int64)
        z_true_sign = rng.normal(0.0, 1.0, size=nf)
        y_pos = (rng.random(nf) < (1.0 / (1.0 + np.exp(-z_true_sign)))).astype(np.int64)
        y_3c = np.where(y_nn == 0, 1, np.where(y_pos == 1, 2, 0))

        l_nn_raw = z_true_nn[None, :] + bias + rng.normal(0.0, 0.08, size=(M, nf))
        l_sign_raw = z_true_sign[None, :] + rng.normal(0.0, 0.08, size=(M, nf))
        logits_list.append(_pack_decoupled_logits(l_nn_raw, l_sign_raw))
        y_list.append(y_3c)
        f_list.append(np.full(nf, fi, dtype=np.int64))

    L_members = np.concatenate(logits_list, axis=1)
    Y_oof = np.concatenate(y_list, axis=0)
    F_oof = np.concatenate(f_list, axis=0)

    cal_med, info_med = fit_decoupled_loto_calibration(
        L_members, Y_oof, fold_ids=F_oof, group_dro_eta=0.0, fold_agg="median"
    )
    cal_dro, _ = fit_decoupled_loto_calibration(
        L_members, Y_oof, fold_ids=F_oof, group_dro_eta=2.0, fold_agg="auto"
    )

    assert info_med["fold_agg"] == "median"
    assert cal_med["T_nn"] >= 1.0
    # Median b_nn aligns with the 3 majority folds (~+0.6), whereas GroupDRO is pulled negative by the outlier
    assert cal_med["b_nn"] > 0.35
    assert cal_med["b_nn"] > cal_dro["b_nn"] + 0.3

    # On the 3 majority folds, median calibration achieves much lower ECE than GroupDRO
    maj_mask = F_oof < 3
    y_nn_maj = (Y_oof[maj_mask] != 1).astype(np.float64)
    p_med = ensemble_probs_from_member_logits_np(L_members[:, maj_mask, :], decoupled_cal=cal_med)
    p_dro = ensemble_probs_from_member_logits_np(L_members[:, maj_mask, :], decoupled_cal=cal_dro)
    ece_med = compute_ece(p_med[:, 0] + p_med[:, 2], y_nn_maj)
    ece_dro = compute_ece(p_dro[:, 0] + p_dro[:, 2], y_nn_maj)
    assert ece_med < 0.05
    assert ece_med < ece_dro * 0.5


def test_decoupled_loto_median_t_nn_ge_1_and_auto_backward_compat():
    """fold_agg='median' enforces T_nn >= 1.0 & independent T_sign; fold_agg='auto' matches exact default."""
    rng = np.random.default_rng(13)
    M, N = 4, 600
    z_nn = rng.normal(0.0, 1.4, size=N)
    y_nn = (rng.random(N) < (1.0 / (1.0 + np.exp(-z_nn)))).astype(np.int64)
    z_sign = rng.normal(0.0, 1.4, size=N)
    y_pos = (rng.random(N) < (1.0 / (1.0 + np.exp(-z_sign)))).astype(np.int64)
    y_3c = np.where(y_nn == 0, 1, np.where(y_pos == 1, 2, 0))

    # Under-confident logits (scale 0.5x) across 3 agreeing folds
    l_nn_raw = 0.5 * z_nn[None, :] + rng.normal(0.0, 0.05, size=(M, N))
    l_sign_raw = 0.5 * z_sign[None, :] + rng.normal(0.0, 0.05, size=(M, N))
    L_members = _pack_decoupled_logits(l_nn_raw, l_sign_raw)
    fold_ids = np.repeat(np.arange(3, dtype=np.int64), N // 3)

    cal_med, info_med = fit_decoupled_loto_calibration(
        L_members, y_3c, fold_ids=fold_ids, group_dro_eta=0.0, fold_agg="median"
    )
    assert cal_med["T_nn"] >= 1.0
    assert 0.5 <= cal_med["T_sign"] < 0.85
    assert info_med["fold_agg"] == "median"

    # Exact backward compatibility when fold_agg="auto" vs omitted default
    cal_def, info_def = fit_decoupled_loto_calibration(
        L_members, y_3c, fold_ids=fold_ids, group_dro_eta=2.0
    )
    cal_auto, info_auto = fit_decoupled_loto_calibration(
        L_members, y_3c, fold_ids=fold_ids, group_dro_eta=2.0, fold_agg="auto"
    )
    assert cal_def == cal_auto
    assert info_def == info_auto

    # Single-fold fallback works cleanly without error
    cal_one, info_one = fit_decoupled_loto_calibration(
        L_members[:, :200, :], y_3c[:200], fold_ids=np.zeros(200, dtype=np.int64),
        group_dro_eta=0.0, fold_agg="median",
    )
    assert cal_one["T_nn"] >= 1.0
    assert info_one["tissue_balanced"] is False

    # Invalid fold_agg raises ValueError
    with pytest.raises(ValueError, match="Unsupported fold_agg"):
        fit_decoupled_loto_calibration(L_members, y_3c, fold_ids=fold_ids, fold_agg="invalid")


# ---------------------------------------------------------------------------
# 3. Canonical YAML v18 contract & runner / LOTO wiring
# ---------------------------------------------------------------------------


def test_v18_canonical_locked_yaml_and_wiring():
    """Verify v18 canonical_locked.yaml keys, preserved settings, and runner/LOTO wiring."""
    from cefw_act.scripts import run_canonical_locked as rcl

    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))

    # Preserved base scorer, conformal, and epoch settings
    assert ycfg["base_scorer"]["epochs"] == 35
    assert ycfg["base_scorer"]["num_ensemble_members"] == 3
    assert ycfg["base_scorer"]["use_structural_gbdt_scorer"] is True
    assert ycfg["conformal"]["alpha"] == pytest.approx(0.10)
    assert ycfg["conformal"]["tv_gamma"] == pytest.approx(0.80)
    assert ycfg["conformal"]["pac_delta"] == pytest.approx(0.012)
    assert ycfg["world_model"]["ens_epochs"] == 50
    assert ycfg["world_model"]["loto_epochs"] == 20
    assert ycfg["jepa_baseline"]["epochs"] == 35  # peer-review remediation restored matched budget
    assert ycfg["go_cbed_baseline"]["epochs"] == 30  # peer-review remediation restored matched budget
    assert ycfg["world_model"]["mask_unseen_tissue_ego"] is True

    # v18 Target 1 config keys
    acq = ycfg["acquisition"]
    assert acq["canonical_unsigned_cross_gain"] is False  # v20 uses error_directed_weight
    assert acq["canonical_include_margin"] is True  # v23 restored v21 foundation
    assert acq["canonical_topk_var_reduction"] is False
    assert acq["canonical_exp_shift_weight"] == pytest.approx(0.0)  # v21 removed undirected shift dilution
    assert acq["canonical_lucb_balance"] is False
    assert acq["canonical_post_discrepancy_weight"] == pytest.approx(0.0)  # v19 replaced with shortlist_agree_weight
    assert acq["canonical_temperature"] == pytest.approx(0.18)  # v24 sharpened 0.20 -> 0.18
    assert acq["canonical_diversity_rho"] == pytest.approx(0.75)  # v24 adjusted 0.68 -> 0.75
    # Shared baseline defaults remain intact
    assert acq["temperature"] == pytest.approx(0.5)

    # v18/v19/v20/v21/v22 Target 2 config keys
    assert ycfg["calibration"]["loto_decoupled_calibration"] is True
    assert ycfg["world_model"]["nonnull_tissue_moment_weight"] == pytest.approx(2.0)  # v22 reverted 2.5 -> 2.0 with std_weight=0.25
    assert ycfg["world_model"]["loto_group_dro_eta"] == pytest.approx(0.0)
    assert ycfg["world_model"]["loto_decoupled_fold_agg"] == "median"

    # Runner wiring strictly inside cefw_canonical
    ep_src = inspect.getsource(rcl.run_locked_episode)
    assert 'cfg["acquisition"].get("canonical_post_discrepancy_weight", 0.0)' in ep_src
    assert 'cfg["acquisition"].get("canonical_temperature")' in ep_src
    assert 'cfg["acquisition"].get("canonical_diversity_rho")' in ep_src
    assert "post_discrepancy_weight=canon_post_discrepancy_weight" in ep_src
    assert "diversity_rho=canon_div_rho" in ep_src

    # LOTO wiring
    loto_src = inspect.getsource(fit_loto_ensemble_outcome_temp)
    assert 'wm_cfg.get("loto_decoupled_fold_agg", "auto")' in loto_src
    assert "fold_agg=eff_decoupled_fold_agg" in loto_src
