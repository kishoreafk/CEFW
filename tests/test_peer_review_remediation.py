"""Unit tests for the Peer-Review Remediation & Evaluation Integrity fixes."""

from __future__ import annotations

import copy
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from scipy.stats import ttest_rel, wilcoxon

from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWWorldModel,
    evaluate_cefw_ensemble,
    evaluate_cefw_world_model,
)
from cefw_act.models.loto_calibration import fit_loto_ensemble_outcome_temp
from cefw_act.scripts import run_canonical_locked as rcl

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_YAML = ROOT / "cefw_act/configs/canonical_locked.yaml"


def _make_synthetic_val_data(n: int = 24, ego_dim: int = 16, zero_var_delta: bool = False) -> dict:
    rng = np.random.default_rng(12345)
    outcomes = np.array([-1, 0, 1] * (n // 3), dtype=np.int64)
    if zero_var_delta:
        delta_eta = np.zeros(n, dtype=np.float32)
    else:
        delta_eta = rng.normal(loc=0.0, scale=0.25, size=n).astype(np.float32)
    return {
        "cls_xv": rng.normal(size=(n, ego_dim)).astype(np.float32),
        "cls_xu": rng.normal(size=(n, ego_dim)).astype(np.float32),
        "cls_rel": rng.integers(0, 4, size=n, dtype=np.int64),
        "cls_anc": rng.integers(0, 2, size=n, dtype=np.int64),
        "cls_outcome": outcomes.copy(),
        "tr_xv": rng.normal(size=(n, ego_dim)).astype(np.float32),
        "tr_xv_full": rng.normal(size=(n, ego_dim)).astype(np.float32),
        "tr_xu": rng.normal(size=(n, ego_dim)).astype(np.float32),
        "tr_rel": rng.integers(0, 4, size=n, dtype=np.int64),
        "tr_anc": rng.integers(0, 2, size=n, dtype=np.int64),
        "tr_outcome": outcomes.copy(),
        "tr_delta_eta": delta_eta,
    }


def test_matched_baseline_epochs_and_v25_reverted() -> None:
    cfg = yaml.safe_load(CANONICAL_YAML.read_text())

    # 1. Restored matched baseline epoch budgets (>= CEFW world_model.epochs)
    wm_epochs = cfg["world_model"]["epochs"]
    assert wm_epochs == 30
    assert cfg["jepa_baseline"]["epochs"] == 35
    assert cfg["jepa_baseline"]["epochs"] >= wm_epochs
    assert cfg["go_cbed_baseline"]["epochs"] == 30
    assert cfg["go_cbed_baseline"]["epochs"] >= wm_epochs

    # 2. v25 hyperparameter-tuning changes reverted to v24 (e005cd7)
    wm = cfg["world_model"]
    assert "loto_t_nn_min" not in wm
    assert wm["nonnull_logit_l2"] == pytest.approx(0.02)
    assert wm["nonnull_logit_l2_centered"] is True

    acq = cfg["acquisition"]
    assert acq["canonical_shortlist_agree_weight"] == pytest.approx(5.0)
    assert acq["canonical_shortlist_agree_post_tau_alpha"] == pytest.approx(0.75)
    assert acq["canonical_temperature"] == pytest.approx(0.18)
    assert acq["canonical_diversity_rho"] == pytest.approx(0.75)

    # 3. v25 LOTO sharpening parameter reverted
    sig = inspect.signature(fit_loto_ensemble_outcome_temp)
    assert "decoupled_t_nn_min" not in sig.parameters


def test_evaluate_world_model_and_ensemble_delta_nrmse() -> None:
    torch.manual_seed(7)
    device = torch.device("cpu")
    ego_dim = 16
    val_data = _make_synthetic_val_data(n=24, ego_dim=ego_dim, zero_var_delta=False)
    expected_std = float(np.std(val_data["tr_delta_eta"]))

    det_wm = CEFWWorldModel(ego_dim=ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4).to(device)
    det_res = evaluate_cefw_world_model(det_wm, val_data, device, use_amp=False)
    assert "delta_true_std" in det_res
    assert "delta_nrmse" in det_res
    assert det_res["delta_true_std"] == pytest.approx(round(expected_std, 4))
    assert det_res["delta_nrmse"] == pytest.approx(
        round(det_res["delta_rmse"] / max(expected_std, 1e-8), 4), abs=1e-3
    )

    ens_wm = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=4
    ).to(device)
    ens_res = evaluate_cefw_ensemble(ens_wm, val_data, device, use_amp=False)
    assert "delta_true_std" in ens_res
    assert "delta_nrmse" in ens_res
    assert ens_res["delta_true_std"] == pytest.approx(round(expected_std, 4))
    assert ens_res["delta_nrmse"] == pytest.approx(
        round(ens_res["delta_rmse"] / max(expected_std, 1e-8), 4), abs=1e-3
    )

    # Zero-variance edge case does not divide by zero or produce NaN/Inf
    val_zero = _make_synthetic_val_data(n=24, ego_dim=ego_dim, zero_var_delta=True)
    det_zero = evaluate_cefw_world_model(det_wm, val_zero, device, use_amp=False)
    ens_zero = evaluate_cefw_ensemble(ens_wm, val_zero, device, use_amp=False)
    assert det_zero["delta_true_std"] == 0.0
    assert ens_zero["delta_true_std"] == 0.0
    assert np.isfinite(det_zero["delta_nrmse"])
    assert np.isfinite(ens_zero["delta_nrmse"])


def test_disable_causal_caps_override_and_cli_wiring() -> None:
    base_cfg = yaml.safe_load(CANONICAL_YAML.read_text())

    # Default (False) preserves locked caps
    cfg_kept = copy.deepcopy(base_cfg)
    rcl.apply_disable_causal_caps(cfg_kept, False)
    assert cfg_kept["base_scorer"]["structural_gbdt_causal_residual_cap"] == pytest.approx(0.85)
    assert cfg_kept["base_scorer"]["sign_mlp_causal_logit_cap"] == pytest.approx(1.10)

    # Enabled (True) zeroes both caps cleanly
    cfg_uncapped = copy.deepcopy(base_cfg)
    rcl.apply_disable_causal_caps(cfg_uncapped, True)
    assert cfg_uncapped["base_scorer"]["structural_gbdt_causal_residual_cap"] == pytest.approx(0.0)
    assert cfg_uncapped["base_scorer"]["sign_mlp_causal_logit_cap"] == pytest.approx(0.0)

    main_src = inspect.getsource(rcl.main)
    assert "--disable-causal-caps" in main_src
    assert '"causal_caps_disabled": bool(args.disable_causal_caps)' in main_src


def test_aggregate_timing_breakdown_and_standalone_cefw_runtime() -> None:
    per_seed = {
        "42": {
            "timing": {
                "base_scorer_sec": 10.0,
                "cefw_wm_sec": 30.0,
                "loto_sec": 20.0,
                "jepa_train_sec": 15.0,
                "go_cbed_train_sec": 12.0,
                "u0_audit_sec": 5.0,
                "policy_episode_sec": {
                    "random": 1.0,
                    "entropy": 1.5,
                    "cefw_canonical": 4.0,
                },
                "seed_total_sec": 98.5,
            }
        },
        "123": {
            "timing": {
                "base_scorer_sec": 12.0,
                "cefw_wm_sec": 34.0,
                "loto_sec": 22.0,
                "jepa_train_sec": 17.0,
                "go_cbed_train_sec": 14.0,
                "u0_audit_sec": 6.0,
                "policy_episode_sec": {
                    "random": 1.0,
                    "entropy": 1.5,
                    "cefw_canonical": 6.0,
                },
                "seed_total_sec": 113.5,
            }
        },
    }
    # Per-seed standalone CEFW: seed 42 = 10+30+20+4 = 64.0, seed 123 = 12+34+22+6 = 74.0
    # Mean = 69.0, Total = 138.0, Dual-GPU scaled = 138.0 / 2 = 69.0
    tb_2gpu = rcl.aggregate_timing_breakdown(per_seed, elapsed_sec=110.0, num_devices_used=2)
    assert tb_2gpu["num_seeds"] == 2
    assert tb_2gpu["num_devices_used"] == 2
    assert tb_2gpu["elapsed_sec"] == pytest.approx(110.0)
    assert tb_2gpu["cefw_standalone_seed_sec"] == pytest.approx(69.0)
    assert tb_2gpu["cefw_standalone_total_seed_sec"] == pytest.approx(138.0)
    assert tb_2gpu["cefw_standalone_elapsed_sec"] == pytest.approx(69.0)
    assert tb_2gpu["cefw_standalone_elapsed_sec"] < tb_2gpu["elapsed_sec"]
    assert tb_2gpu["stage_mean_sec"]["base_scorer_sec"] == pytest.approx(11.0)
    assert tb_2gpu["stage_mean_sec"]["cefw_wm_sec"] == pytest.approx(32.0)
    assert tb_2gpu["stage_mean_sec"]["loto_sec"] == pytest.approx(21.0)
    assert tb_2gpu["stage_mean_sec"]["jepa_train_sec"] == pytest.approx(16.0)
    assert tb_2gpu["stage_mean_sec"]["go_cbed_train_sec"] == pytest.approx(13.0)
    assert tb_2gpu["stage_mean_sec"]["u0_audit_sec"] == pytest.approx(5.5)
    assert tb_2gpu["policy_episode_mean_sec"]["cefw_canonical"] == pytest.approx(5.0)

    # Single-GPU scaling equals total seed standalone time
    tb_1gpu = rcl.aggregate_timing_breakdown(per_seed, elapsed_sec=212.0, num_devices_used=1)
    assert tb_1gpu["cefw_standalone_elapsed_sec"] == pytest.approx(138.0)

    # Empty per_seed handled cleanly
    tb_empty = rcl.aggregate_timing_breakdown({}, elapsed_sec=0.0, num_devices_used=2)
    assert tb_empty["num_seeds"] == 0
    assert tb_empty["cefw_standalone_elapsed_sec"] == 0.0


def test_compute_canonical_summary_full_6_policies_and_paired_stats() -> None:
    policies = ["random", "entropy", "bald", "go_cbed", "jepa", "cefw_canonical"]

    def _make_ep(aussc: float, final_j50: float, t50w: int, t50w_prec: float, sl: float, mcov: float, mincov: float, direct_t50w: bool = True) -> dict:
        ep = {
            "aussc_jaccard50": aussc,
            "final_jaccard50": final_j50,
            "final_top50_witness_precision": t50w_prec,
            "mean_shortlist_size": sl,
            "mean_coverage": mcov,
            "min_coverage": mincov,
            "rounds": [{"round": 5, "cum_top50_witnesses": t50w}],
        }
        if direct_t50w:
            ep["cum_top50_witnesses"] = t50w
        return ep

    per_seed = {
        "1": {
            "j50_0": 0.76,
            "wm_audit": {
                "ens_val": {"delta_rmse": 0.06, "delta_true_std": 0.12, "delta_nrmse": 0.50, "recall_at_10": 0.90},
                "jepa_val": {"recall_at_10": 0.45},
            },
            "policies": {
                "random": _make_ep(0.76, 0.77, 4, 0.0267, 290.0, 0.95, 0.94),
                "entropy": _make_ep(0.75, 0.76, 5, 0.0333, 292.0, 0.95, 0.94, direct_t50w=False),
                "bald": _make_ep(0.76, 0.77, 4, 0.0267, 291.0, 0.95, 0.94),
                "go_cbed": _make_ep(0.77, 0.78, 5, 0.0333, 291.5, 0.95, 0.94),
                "jepa": _make_ep(0.755, 0.765, 4, 0.0267, 291.0, 0.95, 0.94),
                "cefw_canonical": _make_ep(0.80, 0.82, 7, 0.0467, 294.0, 0.96, 0.95),
            },
        },
        "2": {
            "j50_0": 0.78,
            "wm_audit": {
                "ens_val": {"delta_rmse": 0.08, "delta_true_std": 0.16, "delta_nrmse": 0.50, "recall_at_10": 0.92},
                "jepa_val": {"recall_at_10": 0.47},
            },
            "policies": {
                "random": _make_ep(0.78, 0.79, 5, 0.0333, 292.0, 0.96, 0.95),
                "entropy": _make_ep(0.76, 0.77, 6, 0.0400, 294.0, 0.96, 0.95),
                "bald": _make_ep(0.77, 0.78, 5, 0.0333, 293.0, 0.96, 0.95),
                "go_cbed": _make_ep(0.78, 0.79, 6, 0.0400, 293.5, 0.96, 0.95),
                "jepa": _make_ep(0.765, 0.775, 5, 0.0333, 293.0, 0.96, 0.95),
                "cefw_canonical": _make_ep(0.82, 0.84, 9, 0.0600, 296.0, 0.97, 0.96),
            },
        },
        "3": {
            "j50_0": 0.77,
            "wm_audit": {
                "ens_val": {"delta_rmse": 0.07, "delta_true_std": 0.14, "delta_nrmse": 0.50, "recall_at_10": 0.91},
                "jepa_val": {"recall_at_10": 0.46},
            },
            "policies": {
                "random": _make_ep(0.77, 0.78, 4, 0.0267, 291.0, 0.955, 0.945),
                "entropy": _make_ep(0.75, 0.76, 6, 0.0400, 293.0, 0.955, 0.945),
                "bald": _make_ep(0.765, 0.775, 4, 0.0267, 292.0, 0.955, 0.945),
                "go_cbed": _make_ep(0.775, 0.785, 5, 0.0333, 292.5, 0.955, 0.945),
                "jepa": _make_ep(0.76, 0.77, 4, 0.0267, 292.0, 0.955, 0.945),
                "cefw_canonical": _make_ep(0.79, 0.81, 8, 0.0533, 295.0, 0.965, 0.955),
            },
        },
    }

    summary = rcl.compute_canonical_summary(per_seed, policies)
    assert summary["round0_jaccard50_mean"] == pytest.approx(0.77)

    wm_s = summary["wm_audit_summary"]
    assert wm_s["ens_delta_rmse"] == pytest.approx(0.07)
    assert wm_s["ens_delta_true_std"] == pytest.approx(0.14)
    assert wm_s["ens_delta_nrmse"] == pytest.approx(0.50)
    assert wm_s["ens_recall_at_10"] == pytest.approx(0.91)
    assert wm_s["jepa_recall_at_10"] == pytest.approx(0.46)
    assert wm_s["delta_r10_vs_jepa"] == pytest.approx(0.45)

    pol_s = summary["policy_summary"]
    assert set(pol_s.keys()) == set(policies)
    assert pol_s["cefw_canonical"]["aussc_jaccard50_mean"] == pytest.approx(0.8033, abs=1e-4)
    assert pol_s["cefw_canonical"]["cum_top50_witnesses_mean"] == pytest.approx(8.0)
    assert pol_s["cefw_canonical"]["mean_shortlist_size_mean"] == pytest.approx(295.0)
    assert pol_s["entropy"]["cum_top50_witnesses_mean"] == pytest.approx(5.67, abs=0.01)

    paired = summary["paired_cefw_vs_entropy"]
    cefw_arr = np.array([0.80, 0.82, 0.79])
    ent_arr = np.array([0.75, 0.76, 0.75])
    assert paired["n_seeds"] == 3
    assert paired["mean_diff"] == pytest.approx(round(float(np.mean(cefw_arr - ent_arr)), 4))
    assert paired["ttest_p"] == pytest.approx(float(ttest_rel(cefw_arr, ent_arr).pvalue))
    assert paired["wilcoxon_p"] == pytest.approx(float(wilcoxon(cefw_arr - ent_arr).pvalue))
    assert (paired["wins"], paired["ties"], paired["losses"]) == (3, 0, 0)

    # All-ties edge case
    tied_seed = copy.deepcopy(per_seed)
    for sr in tied_seed.values():
        sr["policies"]["cefw_canonical"]["aussc_jaccard50"] = sr["policies"]["entropy"]["aussc_jaccard50"]
    tied_summary = rcl.compute_canonical_summary(tied_seed, policies)
    tied_paired = tied_summary["paired_cefw_vs_entropy"]
    assert tied_paired["mean_diff"] == 0.0
    assert tied_paired["ttest_p"] == 1.0
    assert tied_paired["wilcoxon_p"] is None
    assert (tied_paired["wins"], tied_paired["ties"], tied_paired["losses"]) == (0, 3, 0)
