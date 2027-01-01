"""Tests for CEFW Canonical 15-Seed v24 optimizations:
1. Centered non-null logit L2 penalty (`_nonnull_logit_l2_penalty(o_logits, centered=True)`):
   - Shift-invariant to adding a constant to `logit_nn` (zero penalty on uniform prior logit,
     positive penalty on logit variance).
   - Matches v23 uncentered behavior identically when `centered=False`.
   - `vmap`-safe FP32 execution and end-to-end propagation through `train_cefw_world_model`,
     `train_cefw_ensemble`, and `_train_loto_fold_ensemble_vmap`.
2. Centered decoupled LOTO temperature scaling (`fit_decoupled_loto_calibration(..., center_temp=True)`):
   - Records `mu_nn` strictly from `G_0` OOF logits in `decoupled_cal`.
   - Preserves mean predicted `p_nn` under `T_nn > 1` without requiring large `b_nn`.
   - Exact NumPy vs PyTorch parity (`_decoupled_cal_probs_np` vs `_decoupled_cal_probs_torch`
     and `ensemble_probs_from_member_logits_np` vs `ensemble_outcome_probs_from_logits`).
   - Exact backward compatibility when `center_temp=False` or `"mu_nn"` is absent/None.
3. Posterior-tau alpha alignment (`score_ecsc_queries(..., shortlist_agree_post_tau_alpha=0.75)`):
   - Shifts `tau_agree` closer to `mu_tau_post` as `alpha` increases from `0.5` to `0.75`.
   - Exact backward compatibility with v23 at `alpha=0.5`.
4. `canonical_locked.yaml` v24 schema/values, strict preservation of passing v22/v23 settings,
   and runner + LOTO wiring.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import torch
import yaml
from torch.func import vmap

from cefw_act.acquisition.witness_policy import score_ecsc_queries
from cefw_act.data.synthetic_oracle import QueryPoolMetadata
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWWorldModel,
    _decoupled_cal_probs_torch,
    _nonnull_logit_l2_penalty,
    ensemble_outcome_probs_from_logits,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.models.loto_calibration import (
    _decoupled_cal_probs_np,
    _train_loto_fold_ensemble_vmap,
    ensemble_probs_from_member_logits_np,
    fit_decoupled_loto_calibration,
    fit_loto_ensemble_outcome_temp,
)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Centered non-null logit L2 penalty
# ---------------------------------------------------------------------------


def test_nonnull_logit_l2_penalty_centered_shift_invariance_and_backward_compat():
    """centered=True is shift-invariant to constant non-null prior offset, zero on constant
    logit_nn, positive on logit variance, and centered=False matches v23 uncentered L2."""
    # Uniform non-null prior logit (e.g. p_nn ≈ 0.70 -> logit_nn ≈ +0.85) with zero variance
    o_const = torch.tensor(
        [
            [0.0, -0.85, -10.0],
            [0.0, -0.85, -10.0],
            [0.0, -0.85, -10.0],
            [0.0, -0.85, -10.0],
        ],
        dtype=torch.float32,
    )
    pen_centered_const = _nonnull_logit_l2_penalty(o_const, centered=True)
    pen_uncentered_const = _nonnull_logit_l2_penalty(o_const, centered=False)
    assert float(pen_centered_const.item()) == pytest.approx(0.0, abs=1e-7)
    assert float(pen_uncentered_const.item()) > 0.70  # (~0.85^2 = 0.7225)

    # Non-constant logits with variance
    torch.manual_seed(42)
    o_var = torch.randn(32, 3, dtype=torch.float32) * 1.5
    o_shifted = o_var.clone()
    # Subtracting a constant c from o[:, 1] adds +c to logit_nn = logaddexp(o_0, o_2) - o_1
    o_shifted[:, 1] = o_shifted[:, 1] - 1.25

    pen_c1 = _nonnull_logit_l2_penalty(o_var, centered=True)
    pen_c2 = _nonnull_logit_l2_penalty(o_shifted, centered=True)
    assert float(pen_c1.item()) > 0.0
    assert torch.allclose(pen_c1, pen_c2, atol=1e-6), (
        f"Centered penalty must be shift-invariant: {pen_c1.item()} vs {pen_c2.item()}"
    )

    # Default centered=False matches explicit centered=False and v23 uncentered formula
    pen_def = _nonnull_logit_l2_penalty(o_var)
    pen_false = _nonnull_logit_l2_penalty(o_var, centered=False)
    logit_nn = torch.logaddexp(o_var[:, 0], o_var[:, 2]) - o_var[:, 1]
    assert torch.allclose(pen_def, pen_false, atol=1e-7)
    assert torch.allclose(pen_def, logit_nn.pow(2).mean(), atol=1e-7)
    assert torch.allclose(pen_c1, (logit_nn - logit_nn.mean()).pow(2).mean(), atol=1e-7)

    # vmap compatibility check (batched across M=3 ensemble members)
    o_batch = torch.randn(3, 16, 3, dtype=torch.float32)
    vmapped_pen = vmap(lambda x: _nonnull_logit_l2_penalty(x, centered=True))(o_batch)
    assert vmapped_pen.shape == (3,)
    for m_idx in range(3):
        ref = _nonnull_logit_l2_penalty(o_batch[m_idx], centered=True)
        assert torch.allclose(vmapped_pen[m_idx], ref, atol=1e-6)


def test_nonnull_logit_l2_centered_propagates_in_training():
    """Smoke-test that nonnull_logit_l2_centered=True runs cleanly in deterministic and vmap ensemble training."""
    rng = np.random.default_rng(7)
    n_tr, n_va, d = 48, 16, 16

    def _make_replay(n: int) -> Dict[str, np.ndarray]:
        o = rng.choice([-1, 0, 1], size=n, p=[0.35, 0.30, 0.35]).astype(np.int64)
        return {
            "cls_xv": rng.normal(size=(n, d)).astype(np.float32),
            "cls_xu": rng.normal(size=(n, d)).astype(np.float32),
            "cls_rel": np.zeros(n, dtype=np.int64),
            "cls_anc": np.zeros(n, dtype=np.int64),
            "cls_outcome": o,
            "cls_src": rng.choice([10, 11], size=n).astype(np.int64),
            "tr_xv": rng.normal(size=(n, d)).astype(np.float32),
            "tr_xv_full": rng.normal(size=(n, d)).astype(np.float32),
            "tr_xu": rng.normal(size=(n, d)).astype(np.float32),
            "tr_rel": np.zeros(n, dtype=np.int64),
            "tr_anc": np.zeros(n, dtype=np.int64),
            "tr_outcome": o,
            "tr_delta_eta": rng.normal(scale=0.1, size=n).astype(np.float32),
        }

    tr_data = _make_replay(n_tr)
    va_data = _make_replay(n_va)
    cfg = {
        "epochs": 2,
        "ens_epochs": 2,
        "batch_size": 16,
        "ens_batch_size": 16,
        "ens_eval_every": 2,
        "lr": 1e-3,
        "use_amp": False,
        "nonnull_logit_l2": 0.02,
        "nonnull_logit_l2_centered": True,
        "outcome_unweighted_ce": True,
    }
    device = torch.device("cpu")
    wm = CEFWWorldModel(ego_dim=d, embed_dim=16, hidden_dim=32, decoupled_nonnull_outcome_head=True)
    wm, _ = train_cefw_world_model(wm, tr_data, va_data, cfg, device)
    assert wm is not None

    ens = CEFWProbabilisticEnsemble(
        ego_dim=d, num_members=2, embed_dim=16, hidden_dim=32, decoupled_nonnull_outcome_head=True
    )
    ens, _ = train_cefw_ensemble(ens, tr_data, va_data, cfg, device, base_seed=42)
    assert ens is not None


# ---------------------------------------------------------------------------
# 2. Centered decoupled LOTO temperature scaling
# ---------------------------------------------------------------------------


def test_fit_decoupled_loto_calibration_center_temp_preserves_mean_and_backward_compat():
    """center_temp=True stores mu_nn from G_0 OOF logits, allows T_nn > 1 on overconfident
    non-null logits with mean p_nn ≈ 0.70 without requiring large b_nn, maintains NumPy/Torch
    parity, and preserves exact backward compatibility when center_temp=False or mu_nn is absent."""
    rng = np.random.default_rng(123)
    n_folds = 4
    n_per_fold = 150
    n_total = n_folds * n_per_fold
    M = 3

    # True log-odds centered around +0.85 (empirical non-null rate ≈ 0.70)
    true_l_nn = 0.85 + rng.normal(0.0, 0.8, size=n_total)
    p_nn_true = 1.0 / (1.0 + np.exp(-true_l_nn))
    y_nn = (rng.uniform(size=n_total) < p_nn_true).astype(np.int64)
    y_sign = rng.choice([0, 2], size=n_total)
    y_idx = np.where(y_nn == 1, y_sign, 1).astype(np.int64)
    fold_ids = np.repeat(np.arange(n_folds, dtype=np.int64), n_per_fold)

    # Overconfident model logits: mean matches true_l_nn (~+0.85) but spread is 2.2x too wide!
    mu_true = float(np.mean(true_l_nn))
    overconf_l_nn = mu_true + 2.2 * (true_l_nn - mu_true)
    # Build 3-class member logits [M, N, 3] with exact l_nn = logaddexp(l_0, l_2) - l_1
    logits_m = np.zeros((M, n_total, 3), dtype=np.float64)
    for m_i in range(M):
        l_nn_m = overconf_l_nn + rng.normal(0.0, 0.05, size=n_total)
        l_sign_m = rng.normal(0.0, 0.5, size=n_total)
        # Choose l_0, l_2 so logaddexp(l_0, l_2) = 0 and l_2 - l_0 = l_sign_m, then l_1 = -l_nn_m
        l_0 = -np.logaddexp(0.0, l_sign_m)
        l_2 = l_0 + l_sign_m
        logits_m[m_i, :, 0] = l_0
        logits_m[m_i, :, 1] = -l_nn_m
        logits_m[m_i, :, 2] = l_2

    # Centered fit
    cal_c, info_c = fit_decoupled_loto_calibration(
        logits_m,
        y_idx,
        fold_ids=fold_ids,
        l2_reg=0.05,
        fold_agg="median",
        eb_shrink_b=True,
        center_temp=True,
    )
    assert "mu_nn" in cal_c
    assert info_c["center_temp"] is True
    assert cal_c["mu_nn"] == pytest.approx(float(np.mean(overconf_l_nn)), abs=0.05)
    # Centered temp should unpin T_nn > 1.2 while keeping |b_nn| very small!
    assert cal_c["T_nn"] > 1.2, f"Expected centered T_nn > 1.2 on 2.2x overconfident logits, got {cal_c}"
    assert abs(cal_c["b_nn"]) < 0.25, f"Expected small |b_nn| with centered temp, got {cal_c}"

    # Verify mean predicted p_nn stays closely aligned with empirical non-null rate
    probs_c_np = ensemble_probs_from_member_logits_np(logits_m, decoupled_cal=cal_c)
    p_nn_c = probs_c_np[:, 0] + probs_c_np[:, 2]
    assert abs(float(p_nn_c.mean()) - float(y_nn.mean())) < 0.03

    # Exact NumPy vs PyTorch parity with mu_nn present
    probs_c_torch = ensemble_outcome_probs_from_logits(
        torch.from_numpy(logits_m.astype(np.float32)), decoupled_cal=cal_c
    ).numpy()
    np.testing.assert_allclose(probs_c_np, probs_c_torch, atol=1e-6)

    # Uncentered fit (center_temp=False) omits mu_nn and uses legacy formula
    cal_u, info_u = fit_decoupled_loto_calibration(
        logits_m,
        y_idx,
        fold_ids=fold_ids,
        l2_reg=0.05,
        fold_agg="median",
        eb_shrink_b=True,
        center_temp=False,
    )
    assert "mu_nn" not in cal_u
    assert info_u["center_temp"] is False
    assert info_u["mu_nn"] is None

    # Explicit mu_nn=None matches absent mu_nn identically in both NumPy and Torch
    cal_none = dict(cal_u)
    cal_none["mu_nn"] = None  # type: ignore[assignment]
    p_u_np = _decoupled_cal_probs_np(logits_m, cal_u)
    p_none_np = _decoupled_cal_probs_np(logits_m, cal_none)
    np.testing.assert_allclose(p_u_np, p_none_np, atol=1e-12)

    lm_t = torch.from_numpy(logits_m.astype(np.float32))
    p_u_t = _decoupled_cal_probs_torch(lm_t, cal_u).numpy()
    p_none_t = _decoupled_cal_probs_torch(lm_t, cal_none).numpy()
    np.testing.assert_allclose(p_u_t, p_none_t, atol=1e-7)
    np.testing.assert_allclose(p_u_np, p_u_t, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Posterior-tau alpha alignment in score_ecsc_queries
# ---------------------------------------------------------------------------


class _StubDeterministicWM:
    """Minimal deterministic WM stub returning fixed (probs, mu, sigma) per query."""

    def __init__(self, probs: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
        self._probs = torch.tensor(probs, dtype=torch.float32)
        self._mu = torch.tensor(mu, dtype=torch.float32)
        self._sigma = torch.tensor(sigma, dtype=torch.float32)

    def eval(self):
        return self

    def predict_batch(self, xv, xu, rt, at, outcome_temp=1.0, outcome_logit_bias=None, decoupled_cal=None):
        n = xv.shape[0]
        return self._probs[:n], self._mu[:n], self._sigma[:n], None, None


class _StubEgoCache:
    def get_ego_summaries(self, node_ids):
        return np.zeros((len(node_ids), 8), dtype=np.float32)


def test_shortlist_agree_post_tau_alpha_shifts_tau_agree_and_matches_v23_at_half():
    """shortlist_agree_post_tau_alpha=0.5 matches v23 exactly, while alpha=0.75 shifts
    tau_agree closer to mu_tau_post (favoring genes near mu_tau_post over genes near tau_k)."""
    device = torch.device("cpu")
    # 10 candidate genes, top-k = 3.
    # Initial logits: top-3 are [2.8, 2.4, 1.6] -> tau_k = 1.6.
    # After predicted shifts: eta_post_mu = [3.8, 3.0, 2.7, 2.75, 2.4, 0.5, ...] -> mu_tau_post = 2.75.
    # At alpha=0.5: tau_agree = 2.175; at alpha=0.75: tau_agree = 2.4625.
    # Gene 1 (eta=2.4 -> 3.0, p_in_post > 0.5) starts above 2.175 but below 2.4625, so alpha=0.75
    # gives a strictly larger shortlist-agreement crossing gain than alpha=0.5.
    cand_genes = np.arange(10, dtype=np.int64)
    cand_logits = np.array([2.8, 2.4, 1.6, 1.5, 1.4, 0.5, 0.4, 0.3, 0.2, 0.1], dtype=np.float32)
    queries = QueryPoolMetadata(
        query_id=np.arange(5, dtype=np.int64),
        src=np.full(5, 100, dtype=np.int64),
        dst=np.array([0, 1, 2, 3, 4], dtype=np.int64),
        rel_type=np.zeros(5, dtype=np.int64),
        ancestry=np.zeros(5, dtype=np.int64),
        prior_strength=np.ones(5, dtype=np.float32),
    )
    probs = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    mu = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.6],
            [0.0, 0.0, 1.1],
            [0.0, 0.0, 1.25],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    sigma = np.full((5, 3), 0.15, dtype=np.float32)
    q_per_node = np.full(10, 0.9, dtype=np.float32)

    wm = _StubDeterministicWM(probs, mu, sigma)
    ego = _StubEgoCache()

    sc_default, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=3, device=device, fallback_sigma=0.15,
        include_margin=False, use_tau_cal=False,
        shortlist_agree_weight=5.0,
        shortlist_agree_misclass_focus=True,
        shortlist_agree_only=True,
        shortlist_agree_post_tau=True,
    )
    sc_half, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=3, device=device, fallback_sigma=0.15,
        include_margin=False, use_tau_cal=False,
        shortlist_agree_weight=5.0,
        shortlist_agree_misclass_focus=True,
        shortlist_agree_only=True,
        shortlist_agree_post_tau=True,
        shortlist_agree_post_tau_alpha=0.5,
    )
    sc_075, _ = score_ecsc_queries(
        wm, ego, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=3, device=device, fallback_sigma=0.15,
        include_margin=False, use_tau_cal=False,
        shortlist_agree_weight=5.0,
        shortlist_agree_misclass_focus=True,
        shortlist_agree_only=True,
        shortlist_agree_post_tau=True,
        shortlist_agree_post_tau_alpha=0.75,
    )

    # Exact v23 backward compatibility at alpha=0.5
    np.testing.assert_allclose(sc_default, sc_half, atol=1e-7)

    # Moving tau_agree from 2.175 -> 2.4625 boosts q1 (eta=2.4 -> 3.0, crossing 2.4625)
    assert sc_half[1] > 0.0
    assert sc_075[1] > sc_half[1], f"Expected alpha=0.75 to boost gene near mu_tau_post: {sc_075[1]} vs {sc_half[1]}"


# ---------------------------------------------------------------------------
# 4. canonical_locked.yaml v24 schema/values & preservation + wiring
# ---------------------------------------------------------------------------


def test_v24_canonical_locked_yaml_and_wiring():
    """Verify all v24 canonical_locked.yaml settings, strict preservation of passing v22/v23
    settings, and runner + LOTO wiring."""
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

    assert ycfg["jepa_baseline"]["epochs"] == 15
    assert ycfg["go_cbed_baseline"]["epochs"] == 15

    # Target 1: v24 world_model settings + preserved v22 settings
    wm = ycfg["world_model"]
    assert wm["epochs"] == 30
    assert wm["ens_epochs"] == 50
    assert wm["loto_epochs"] == 20
    assert wm["nonnull_s_dropout"] == pytest.approx(0.0)
    assert wm["outcome_label_smoothing"] == pytest.approx(0.02)
    assert wm["nonnull_logit_l2"] == pytest.approx(0.0)  # v25 reverted 0.02 -> 0.0
    assert wm["nonnull_logit_l2_centered"] is False  # v25 reverted true -> false
    assert wm["loto_decoupled_center_temp"] is True
    assert wm["outcome_unweighted_ce"] is True
    assert wm["nonnull_tissue_moment_weight"] == pytest.approx(2.0)
    assert wm["nonnull_tissue_std_weight"] == pytest.approx(0.25)
    assert wm["nonnull_zv_dropout"] == pytest.approx(0.20)
    assert wm["loto_bias_l2"] == pytest.approx(0.05)
    assert wm["loto_decoupled_eb_shrink"] is True
    assert wm["loto_decoupled_fold_agg"] == "median"
    assert wm["mask_unseen_tissue_ego"] is True
    assert wm["vrex_outcome_weight"] == pytest.approx(2.5)
    assert ycfg["calibration"]["loto_decoupled_calibration"] is True

    # Target 2: v24 acquisition settings
    acq = ycfg["acquisition"]
    assert acq["canonical_shortlist_agree_only"] is False
    assert acq["canonical_include_margin"] is True
    assert acq["canonical_shortlist_agree_misclass_focus"] is True
    assert acq["canonical_use_tau_cal"] is True
    assert acq["canonical_shortlist_agree_post_tau"] is True
    assert acq["canonical_shortlist_agree_post_tau_alpha"] == pytest.approx(0.5)  # v25 restored 0.75 -> 0.5
    assert acq["canonical_shortlist_agree_weight"] == pytest.approx(4.0)  # v25 restored 5.0 -> 4.0
    assert acq["canonical_diversity_rho"] == pytest.approx(0.55)  # v25 reduced 0.75 -> 0.55
    assert acq["canonical_temperature"] == pytest.approx(0.22)  # v25 adjusted 0.18 -> 0.22

    # Runner wiring strictly inside cefw_canonical + LOTO center_temp
    ep_src = inspect.getsource(rcl.run_locked_episode)
    assert 'cfg["acquisition"].get("canonical_shortlist_agree_post_tau_alpha", 0.5)' in ep_src
    assert "shortlist_agree_post_tau_alpha=canon_shortlist_agree_post_tau_alpha" in ep_src
    assert ep_src.count("shortlist_agree_post_tau_alpha=") == 1

    seed_src = inspect.getsource(rcl._worker_canonical_seed)
    assert 'cfg["world_model"].get("loto_decoupled_center_temp", False)' in seed_src
    assert "decoupled_center_temp=loto_decoupled_center_temp" in seed_src

    # LOTO wiring
    loto_fit_src = inspect.getsource(fit_loto_ensemble_outcome_temp)
    assert 'wm_cfg.get("loto_decoupled_center_temp", False)' in loto_fit_src
    assert "center_temp=eff_decoupled_center_temp" in loto_fit_src

    loto_vmap_src = inspect.getsource(_train_loto_fold_ensemble_vmap)
    assert 'fold_cfg.get("nonnull_logit_l2_centered", False)' in loto_vmap_src
    assert '"nonnull_logit_l2_centered": nonnull_logit_l2_centered' in loto_vmap_src
