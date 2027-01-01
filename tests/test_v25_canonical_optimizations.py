"""Tests for CEFW Canonical 15-Seed v25 optimizations:
1. Centered decoupled LOTO temperature scaling with sharpening bounds (`t_nn_bounds=(0.5, 4.0)`):
   - Recovers `T_nn < 1.0` on synthetically underconfident `G_0` OOF logits.
   - Reduces non-null ECE and NLL while preserving `mean(p_nn)` via `center_temp=True`.
   - Still recovers `T_nn > 1.0` on synthetically overconfident `G_0` OOF logits.
   - Keeps default `t_nn_bounds=(1.0, 4.0)` strictly backward compatible (pinning `T_nn >= 1.0`).
2. `canonical_locked.yaml` v25 schema/values and strict preservation of all 4 passing sections
   (`base_scorer`, `conformal`, `delta_head`, and epoch budgets).
3. `fit_loto_ensemble_outcome_temp` and `run_canonical_locked.py` wiring of `loto_t_nn_min` /
   `decoupled_t_nn_min` (with `None` defaulting to `(1.0, 4.0)`).
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import yaml

from cefw_act.models.loto_calibration import (
    compute_3class_cal_metrics,
    ensemble_probs_from_member_logits_np,
    fit_decoupled_loto_calibration,
    fit_loto_ensemble_outcome_temp,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_member_logits(
    l_nn_base: np.ndarray,
    rng: np.random.Generator,
    num_members: int = 3,
) -> np.ndarray:
    """Build [M, N, 3] member logits whose non-null log-odds match l_nn_base (+ tiny member noise)."""
    n_total = len(l_nn_base)
    logits_m = np.zeros((num_members, n_total, 3), dtype=np.float64)
    for m_i in range(num_members):
        l_nn_m = l_nn_base + rng.normal(0.0, 0.04, size=n_total)
        l_sign_m = rng.normal(0.0, 0.5, size=n_total)
        l_0 = -np.logaddexp(0.0, l_sign_m)
        l_2 = l_0 + l_sign_m
        logits_m[m_i, :, 0] = l_0
        logits_m[m_i, :, 1] = -l_nn_m
        logits_m[m_i, :, 2] = l_2
    return logits_m


# ---------------------------------------------------------------------------
# 1. Centered decoupled LOTO sharpening (T_nn < 1.0) & backward compatibility
# ---------------------------------------------------------------------------


def test_fit_decoupled_loto_calibration_sharpens_underconfident_logits_and_preserves_mean():
    """With center_temp=True and t_nn_bounds=(0.5, 4.0), fit_decoupled_loto_calibration recovers
    T_nn < 1.0 on synthetically underconfident G_0 OOF logits, reduces ECE and NLL while preserving
    mean(p_nn), and keeps default t_nn_bounds=(1.0, 4.0) backward compatible."""
    rng = np.random.default_rng(2025)
    n_folds = 4
    n_per_fold = 200
    n_total = n_folds * n_per_fold

    # True log-odds centered around +0.85 (empirical non-null rate ~0.70, matching AD-NS)
    true_l_nn = 0.85 + rng.normal(0.0, 1.35, size=n_total)
    p_nn_true = 1.0 / (1.0 + np.exp(-true_l_nn))
    y_nn = (rng.uniform(size=n_total) < p_nn_true).astype(np.int64)
    y_sign = rng.choice([0, 2], size=n_total)
    y_idx = np.where(y_nn == 1, y_sign, 1).astype(np.int64)
    fold_ids = np.repeat(np.arange(n_folds, dtype=np.int64), n_per_fold)

    # Underconfident model logits: mean matches true_l_nn, but spread is compressed by 0.55x
    # (so optimal sharpening temperature T_nn is ~0.55 < 1.0).
    mu_true = float(np.mean(true_l_nn))
    underconf_l_nn = mu_true + 0.55 * (true_l_nn - mu_true)
    logits_m = _make_synthetic_member_logits(underconf_l_nn, rng, num_members=3)

    # Raw (uncalibrated) metrics
    raw_probs = ensemble_probs_from_member_logits_np(logits_m, temp=1.0)
    raw_metrics = compute_3class_cal_metrics(raw_probs, y_idx)

    # Default bounds (1.0, 4.0) cannot sharpen -> T_nn pinned at 1.0
    cal_default, info_default = fit_decoupled_loto_calibration(
        logits_m,
        y_idx,
        fold_ids=fold_ids,
        l2_reg=0.05,
        fold_agg="median",
        eb_shrink_b=True,
        center_temp=True,
    )
    assert info_default["t_nn_bounds"] == [1.0, 4.0]
    assert cal_default["T_nn"] == pytest.approx(1.0, abs=1e-6)

    # v25 bounds (0.5, 4.0) unlock centered sharpening T_nn < 1.0
    cal_sharp, info_sharp = fit_decoupled_loto_calibration(
        logits_m,
        y_idx,
        fold_ids=fold_ids,
        l2_reg=0.05,
        t_nn_bounds=(0.5, 4.0),
        fold_agg="median",
        eb_shrink_b=True,
        center_temp=True,
    )
    assert info_sharp["t_nn_bounds"] == [0.5, 4.0]
    assert info_sharp["center_temp"] is True
    assert info_sharp["oof_gate_reverted"] is False
    assert "mu_nn" in cal_sharp
    assert 0.5 <= cal_sharp["T_nn"] < 0.90, f"Expected sharpened T_nn < 0.90, got {cal_sharp}"

    sharp_probs = ensemble_probs_from_member_logits_np(logits_m, decoupled_cal=cal_sharp)
    sharp_metrics = compute_3class_cal_metrics(sharp_probs, y_idx)

    # Reduces NLL and ECE while preserving mean(p_nn)
    assert sharp_metrics["nll_3c"] < raw_metrics["nll_3c"], (
        f"Expected sharpening to reduce NLL: {sharp_metrics['nll_3c']} vs {raw_metrics['nll_3c']}"
    )
    assert sharp_metrics["ece_nn"] < raw_metrics["ece_nn"], (
        f"Expected sharpening to reduce ece_nn: {sharp_metrics['ece_nn']} vs {raw_metrics['ece_nn']}"
    )
    assert sharp_metrics["ece_3c"] <= raw_metrics["ece_3c"], (
        f"Expected sharpening not to worsen ece_3c: {sharp_metrics['ece_3c']} vs {raw_metrics['ece_3c']}"
    )
    p_nn_sharp = sharp_probs[:, 0] + sharp_probs[:, 2]
    assert abs(float(p_nn_sharp.mean()) - float(y_nn.mean())) < 0.03


def test_fit_decoupled_loto_calibration_softens_overconfident_logits_with_v25_bounds():
    """With t_nn_bounds=(0.5, 4.0), overconfident logits (e.g. T2D) still cleanly recover T_nn > 1.0."""
    rng = np.random.default_rng(77)
    n_folds = 4
    n_per_fold = 150
    n_total = n_folds * n_per_fold

    true_l_nn = 0.85 + rng.normal(0.0, 0.8, size=n_total)
    p_nn_true = 1.0 / (1.0 + np.exp(-true_l_nn))
    y_nn = (rng.uniform(size=n_total) < p_nn_true).astype(np.int64)
    y_sign = rng.choice([0, 2], size=n_total)
    y_idx = np.where(y_nn == 1, y_sign, 1).astype(np.int64)
    fold_ids = np.repeat(np.arange(n_folds, dtype=np.int64), n_per_fold)

    mu_true = float(np.mean(true_l_nn))
    overconf_l_nn = mu_true + 2.2 * (true_l_nn - mu_true)
    logits_m = _make_synthetic_member_logits(overconf_l_nn, rng, num_members=3)

    cal_soft, info_soft = fit_decoupled_loto_calibration(
        logits_m,
        y_idx,
        fold_ids=fold_ids,
        l2_reg=0.05,
        t_nn_bounds=(0.5, 4.0),
        fold_agg="median",
        eb_shrink_b=True,
        center_temp=True,
    )
    assert info_soft["t_nn_bounds"] == [0.5, 4.0]
    assert cal_soft["T_nn"] > 1.2, f"Expected softening T_nn > 1.2 on overconfident logits, got {cal_soft}"


# ---------------------------------------------------------------------------
# 2. canonical_locked.yaml v25 values & strict preservation + runner/LOTO wiring
# ---------------------------------------------------------------------------


def test_v25_canonical_locked_yaml_and_wiring():
    """Verify all v25 canonical_locked.yaml settings, strict preservation of all 4 passing
    sections, and clean wiring of loto_t_nn_min in LOTO calibration and runner."""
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

    assert ycfg["jepa_baseline"]["epochs"] == 35
    assert ycfg["go_cbed_baseline"]["epochs"] == 30

    # Target 1: v25 world_model settings
    wm = ycfg["world_model"]
    assert wm["epochs"] == 30
    assert wm["ens_epochs"] == 50
    assert wm["loto_epochs"] == 20
    assert wm["nonnull_logit_l2"] == pytest.approx(0.0)
    assert wm["nonnull_logit_l2_centered"] is False
    assert wm["nonnull_s_dropout"] == pytest.approx(0.0)
    assert wm["outcome_label_smoothing"] == pytest.approx(0.02)
    assert wm["loto_decoupled_center_temp"] is True
    assert wm["loto_t_nn_min"] == pytest.approx(1.0)  # camera-ready non-sharpening OOD LOTO lock
    assert wm["outcome_unweighted_ce"] is True
    assert wm["nonnull_tissue_moment_weight"] == pytest.approx(2.0)
    assert wm["nonnull_tissue_std_weight"] == pytest.approx(0.25)
    assert wm["nonnull_zv_dropout"] == pytest.approx(0.20)
    assert wm["loto_bias_l2"] == pytest.approx(0.05)
    assert wm["loto_decoupled_eb_shrink"] is True
    assert wm["loto_decoupled_fold_agg"] == "median"
    assert wm["mask_unseen_tissue_ego"] is True
    assert wm["vrex_outcome_weight"] == pytest.approx(2.5)
    assert wm["wide_delta_head"] is True
    assert wm["calibrate_delta_scale"] is True
    assert ycfg["calibration"]["loto_decoupled_calibration"] is True

    # Target 2: v25 acquisition settings
    acq = ycfg["acquisition"]
    assert acq["canonical_shortlist_agree_post_tau"] is True
    assert acq["canonical_shortlist_agree_post_tau_alpha"] == pytest.approx(0.5)
    assert acq["canonical_shortlist_agree_weight"] == pytest.approx(4.0)
    assert acq["canonical_shortlist_agree_misclass_focus"] is True
    assert acq["canonical_shortlist_agree_only"] is False
    assert acq["canonical_include_margin"] is True
    assert acq["canonical_use_tau_cal"] is True
    assert acq["canonical_diversity_rho"] == pytest.approx(0.55)
    assert acq["canonical_temperature"] == pytest.approx(0.22)

    # Signature & wiring checks
    sig_dec = inspect.signature(fit_decoupled_loto_calibration)
    assert sig_dec.parameters["t_nn_bounds"].default == (1.0, 4.0)

    sig_loto = inspect.signature(fit_loto_ensemble_outcome_temp)
    assert "decoupled_t_nn_min" in sig_loto.parameters
    assert sig_loto.parameters["decoupled_t_nn_min"].default is None

    loto_fit_src = inspect.getsource(fit_loto_ensemble_outcome_temp)
    assert 'wm_cfg.get("loto_t_nn_min", None)' in loto_fit_src
    assert "t_nn_bounds=eff_t_nn_bounds" in loto_fit_src

    seed_src = inspect.getsource(rcl._worker_canonical_seed)
    assert 'cfg["world_model"].get("loto_t_nn_min", None)' in seed_src
    assert "decoupled_t_nn_min=" in seed_src
