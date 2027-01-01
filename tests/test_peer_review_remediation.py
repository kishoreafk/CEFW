"""Tests for Peer-Review Remediation & Evaluation Integrity PR.

Verifies all 4 mandatory scientific-integrity fixes:
1. Matched neural baseline epoch budgets in canonical_locked.yaml (jepa=35, go_cbed=30)
   and standalone CEFW runtime reporting in run_canonical_locked.py.
2. Normalized RMSE (`delta_nrmse`) and `delta_true_std` returned by both
   `evaluate_cefw_world_model` and `evaluate_cefw_ensemble`.
3. `--disable-causal-caps` CLI override zeroes `structural_gbdt_causal_residual_cap`
   and `sign_mlp_causal_logit_cap` cleanly without modifying YAML files.
4. `summarize_canonical_run` computes `round0_jaccard50_mean`, `wm_audit_summary`,
   full 6-policy `policy_summary` (`t50W`, `SL Size`, etc.), `paired_cefw_vs_entropy`
   (`mean_diff`, `t_pvalue`, `wilcoxon_pvalue`, `wins/ties/losses`), and
   `timing_breakdown` (`cefw_standalone_elapsed_sec`).
"""

from __future__ import annotations

import argparse
import copy
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWWorldModel,
    evaluate_cefw_ensemble,
    evaluate_cefw_world_model,
)
from cefw_act.scripts import run_canonical_locked as rcl


ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_val_data(seed: int = 0, n_cls: int = 60, n_tr: int = 80, ego_dim: int = 32) -> dict:
    rng = np.random.default_rng(seed)
    cls_outcome = rng.choice([-1, 0, 1], size=n_cls, p=[0.25, 0.45, 0.30]).astype(np.int64)
    tr_outcome = rng.choice([-1, 0, 1], size=n_tr, p=[0.30, 0.35, 0.35]).astype(np.int64)
    tr_delta_eta = rng.normal(loc=0.0, scale=0.4, size=n_tr).astype(np.float32)
    tr_delta_eta[tr_outcome == 0] = 0.0
    return {
        "cls_xv": rng.normal(size=(n_cls, ego_dim)).astype(np.float32),
        "cls_xu": rng.normal(size=(n_cls, ego_dim)).astype(np.float32),
        "cls_rel": rng.integers(0, 4, size=n_cls, dtype=np.int64),
        "cls_anc": rng.integers(0, 2, size=n_cls, dtype=np.int64),
        "cls_outcome": cls_outcome,
        "tr_xv": rng.normal(size=(n_tr, ego_dim)).astype(np.float32),
        "tr_xv_full": rng.normal(size=(n_tr, ego_dim)).astype(np.float32),
        "tr_xu": rng.normal(size=(n_tr, ego_dim)).astype(np.float32),
        "tr_rel": rng.integers(0, 4, size=n_tr, dtype=np.int64),
        "tr_anc": rng.integers(0, 2, size=n_tr, dtype=np.int64),
        "tr_outcome": tr_outcome,
        "tr_delta_eta": tr_delta_eta,
    }


def test_canonical_locked_yaml_has_matched_baseline_epoch_budgets() -> None:
    cfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))
    assert cfg["jepa_baseline"]["epochs"] == 35
    assert cfg["go_cbed_baseline"]["epochs"] == 30
    assert cfg["jepa_baseline"]["epochs"] >= cfg["world_model"]["epochs"]
    assert cfg["go_cbed_baseline"]["epochs"] >= cfg["world_model"]["epochs"]


def test_evaluators_return_delta_true_std_and_delta_nrmse() -> None:
    torch.manual_seed(42)
    device = torch.device("cpu")
    ego_dim = 32
    val_data = _make_synthetic_val_data(seed=42, ego_dim=ego_dim)
    expected_std = float(np.std(val_data["tr_delta_eta"]))
    assert expected_std > 0.05

    det_wm = CEFWWorldModel(ego_dim=ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4).to(device)
    det_res = evaluate_cefw_world_model(det_wm, val_data, device, use_amp=False)
    assert "delta_true_std" in det_res
    assert "delta_nrmse" in det_res
    assert det_res["delta_true_std"] == pytest.approx(round(expected_std, 4), abs=1e-4)
    assert det_res["delta_nrmse"] == pytest.approx(
        det_res["delta_rmse"] / max(expected_std, 1e-8), abs=1e-3
    )

    ens_wm = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim, num_members=3, embed_dim=16, hidden_dim=32, num_rel_types=4
    ).to(device)
    ens_res = evaluate_cefw_ensemble(ens_wm, val_data, device, use_amp=False)
    assert "delta_true_std" in ens_res
    assert "delta_nrmse" in ens_res
    assert ens_res["delta_true_std"] == pytest.approx(round(expected_std, 4), abs=1e-4)
    assert ens_res["delta_nrmse"] == pytest.approx(
        ens_res["delta_rmse"] / max(expected_std, 1e-8), abs=1e-3
    )


def test_disable_causal_caps_cli_override_zeroes_both_caps() -> None:
    base_cfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))
    assert base_cfg["base_scorer"]["structural_gbdt_causal_residual_cap"] > 0.0
    assert base_cfg["base_scorer"]["sign_mlp_causal_logit_cap"] > 0.0

    # Default (disabled=False): caps remain untouched and overrides stay empty
    cfg_default = copy.deepcopy(base_cfg)
    args_default = argparse.Namespace(
        primary_gamma=None,
        use_mvcp=None,
        use_mondrian_tv=None,
        loto_epochs=None,
        loto_class_prior_bias=None,
        go_lr=None,
        go_epochs=None,
        go_beta_kl=None,
        disable_causal_caps=False,
    )
    _, overrides_default = rcl.resolve_canonical_config(cfg_default, args_default)
    assert overrides_default == {}
    assert cfg_default["base_scorer"]["structural_gbdt_causal_residual_cap"] == base_cfg["base_scorer"]["structural_gbdt_causal_residual_cap"]
    assert cfg_default["base_scorer"]["sign_mlp_causal_logit_cap"] == base_cfg["base_scorer"]["sign_mlp_causal_logit_cap"]

    # With --disable-causal-caps: both caps are zeroed and recorded in overrides
    cfg_uncapped = copy.deepcopy(base_cfg)
    args_uncapped = argparse.Namespace(
        primary_gamma=None,
        use_mvcp=None,
        use_mondrian_tv=None,
        loto_epochs=None,
        loto_class_prior_bias=None,
        go_lr=None,
        go_epochs=None,
        go_beta_kl=None,
        disable_causal_caps=True,
    )
    _, overrides_uncapped = rcl.resolve_canonical_config(cfg_uncapped, args_uncapped)
    assert cfg_uncapped["base_scorer"]["structural_gbdt_causal_residual_cap"] == 0.0
    assert cfg_uncapped["base_scorer"]["sign_mlp_causal_logit_cap"] == 0.0
    assert overrides_uncapped["disable_causal_caps"] is True
    assert overrides_uncapped["structural_gbdt_causal_residual_cap"] == 0.0
    assert overrides_uncapped["sign_mlp_causal_logit_cap"] == 0.0

    # Verify CLI argument and metadata wiring exist in main()
    main_src = inspect.getsource(rcl.main)
    assert "--disable-causal-caps" in main_src
    assert '"causal_caps_disabled"' in main_src
    assert '"timing_breakdown"' in main_src
    assert '"summary"' in main_src


def test_summarize_canonical_run_computes_all_peer_review_metrics() -> None:
    policies = ["random", "entropy", "bald", "go_cbed", "jepa", "cefw_canonical"]

    def _make_ep(aussc: float, fin_j50: float, t50w: int, sl: float, cov: float) -> dict:
        return {
            "aussc_jaccard50": aussc,
            "final_jaccard50": fin_j50,
            "final_top50_witness_precision": round(t50w / 150.0, 4),
            "mean_shortlist_size": sl,
            "mean_coverage": cov,
            "min_coverage": round(cov - 0.02, 4),
            "rounds": [{"round": 0, "cum_top50_witnesses": 0}, {"round": 5, "cum_top50_witnesses": t50w}],
        }

    per_seed = {
        "42": {
            "j50_0": 0.76,
            "wm_audit": {
                "ens_val": {"delta_rmse": 0.06, "delta_true_std": 0.30, "delta_nrmse": 0.20, "recall_at_10": 0.90},
                "jepa_val": {"recall_at_10": 0.50},
            },
            "policies": {
                "random": _make_ep(0.76, 0.77, 2, 290.0, 0.93),
                "entropy": _make_ep(0.75, 0.78, 5, 292.0, 0.94),
                "bald": _make_ep(0.76, 0.79, 4, 291.0, 0.93),
                "go_cbed": _make_ep(0.77, 0.80, 3, 289.0, 0.94),
                "jepa": _make_ep(0.75, 0.78, 3, 290.0, 0.93),
                "cefw_canonical": _make_ep(0.81, 0.86, 8, 293.0, 0.95),
            },
            "timing": {
                "base_scorer_sec": 10.0,
                "loto_sec": 20.0,
                "cefw_wm_sec": 30.0,
                "jepa_train_sec": 12.0,
                "go_cbed_train_sec": 8.0,
                "u0_audit_sec": 2.0,
                "policy_episode_sec": {
                    "random": 1.0, "entropy": 1.5, "bald": 3.0, "go_cbed": 2.5, "jepa": 2.0, "cefw_canonical": 4.0
                },
                "cefw_standalone_seed_sec": 64.0,
                "total_seed_sec": 100.0,
            },
        },
        "123": {
            "j50_0": 0.78,
            "wm_audit": {
                "ens_val": {"delta_rmse": 0.08, "delta_true_std": 0.20, "delta_nrmse": 0.40, "recall_at_10": 0.94},
                "jepa_val": {"recall_at_10": 0.46},
            },
            "policies": {
                "random": _make_ep(0.78, 0.79, 4, 294.0, 0.95),
                "entropy": _make_ep(0.77, 0.80, 7, 296.0, 0.94),
                "bald": _make_ep(0.78, 0.81, 6, 295.0, 0.95),
                "go_cbed": _make_ep(0.79, 0.82, 5, 293.0, 0.94),
                "jepa": _make_ep(0.77, 0.80, 5, 294.0, 0.95),
                "cefw_canonical": _make_ep(0.83, 0.88, 10, 297.0, 0.96),
            },
            "timing": {
                "base_scorer_sec": 12.0,
                "loto_sec": 18.0,
                "cefw_wm_sec": 30.0,
                "jepa_train_sec": 14.0,
                "go_cbed_train_sec": 10.0,
                "u0_audit_sec": 2.0,
                "policy_episode_sec": {
                    "random": 1.0, "entropy": 1.5, "bald": 3.0, "go_cbed": 2.5, "jepa": 2.0, "cefw_canonical": 6.0
                },
                "cefw_standalone_seed_sec": 66.0,
                "total_seed_sec": 100.0,
            },
        },
        "2026": {
            "j50_0": 0.77,
            "wm_audit": {
                "ens_val": {"delta_rmse": 0.07, "delta_true_std": 0.25, "delta_nrmse": 0.28, "recall_at_10": 0.92},
                "jepa_val": {"recall_at_10": 0.48},
            },
            "policies": {
                "random": _make_ep(0.77, 0.78, 3, 292.0, 0.94),
                "entropy": _make_ep(0.79, 0.81, 6, 294.0, 0.94),
                "bald": _make_ep(0.77, 0.80, 5, 293.0, 0.94),
                "go_cbed": _make_ep(0.78, 0.81, 4, 291.0, 0.94),
                "jepa": _make_ep(0.76, 0.79, 4, 292.0, 0.94),
                "cefw_canonical": _make_ep(0.79, 0.85, 9, 295.0, 0.95),
            },
            "timing": {
                "base_scorer_sec": 11.0,
                "loto_sec": 19.0,
                "cefw_wm_sec": 30.0,
                "jepa_train_sec": 13.0,
                "go_cbed_train_sec": 9.0,
                "u0_audit_sec": 2.0,
                "policy_episode_sec": {
                    "random": 1.0, "entropy": 1.5, "bald": 3.0, "go_cbed": 2.5, "jepa": 2.0, "cefw_canonical": 5.0
                },
                "cefw_standalone_seed_sec": 65.0,
                "total_seed_sec": 100.0,
            },
        },
    }

    summary = rcl.summarize_canonical_run(per_seed, policies, elapsed_sec=1200.0)
    assert summary["round0_jaccard50_mean"] == pytest.approx(0.77, abs=1e-4)
    assert summary["round0_jaccard50_std"] > 0.0

    wm = summary["wm_audit_summary"]
    assert wm["ens_delta_rmse"] == pytest.approx(0.07, abs=1e-4)
    assert wm["ens_delta_true_std"] == pytest.approx(0.25, abs=1e-4)
    assert wm["ens_delta_nrmse"] == pytest.approx((0.20 + 0.40 + 0.28) / 3.0, abs=1e-4)
    assert wm["ens_recall_at_10"] == pytest.approx(0.92, abs=1e-4)
    assert wm["jepa_recall_at_10"] == pytest.approx(0.48, abs=1e-4)
    assert wm["delta_r10_vs_jepa"] == pytest.approx(0.44, abs=1e-4)

    ps = summary["policy_summary"]
    assert set(ps.keys()) == set(policies)
    assert ps["cefw_canonical"]["cum_top50_witnesses_mean"] == pytest.approx(9.0, abs=1e-4)
    assert ps["cefw_canonical"]["mean_shortlist_size_mean"] == pytest.approx(295.0, abs=1e-2)
    assert ps["entropy"]["cum_top50_witnesses_mean"] == pytest.approx(6.0, abs=1e-4)

    paired = summary["paired_cefw_vs_entropy"]
    assert paired["mean_diff"] == pytest.approx(0.04, abs=1e-4)
    assert 0.0 <= paired["t_pvalue"] <= 1.0
    assert 0.0 <= paired["wilcoxon_pvalue"] <= 1.0
    assert (paired["wins"], paired["ties"], paired["losses"]) == (2, 1, 0)

    tb = summary["timing_breakdown"]
    assert tb["mean_cefw_standalone_seed_sec"] == pytest.approx(65.0, abs=1e-4)
    assert tb["mean_total_seed_sec"] == pytest.approx(100.0, abs=1e-4)
    assert tb["cefw_standalone_fraction"] == pytest.approx(0.65, abs=1e-4)
    assert tb["cefw_standalone_elapsed_sec"] == pytest.approx(780.0, abs=1e-2)
    assert tb["mean_policy_episode_sec"]["cefw_canonical"] == pytest.approx(5.0, abs=1e-4)

    # Zero-variance paired edge case (all ties) must not raise or return NaN
    tied_seed = copy.deepcopy(per_seed)
    for sr in tied_seed.values():
        sr["policies"]["cefw_canonical"]["aussc_jaccard50"] = sr["policies"]["entropy"]["aussc_jaccard50"]
    tied_summary = rcl.summarize_canonical_run(tied_seed, policies, elapsed_sec=100.0)
    assert tied_summary["paired_cefw_vs_entropy"]["t_pvalue"] == 1.0
    assert tied_summary["paired_cefw_vs_entropy"]["wilcoxon_pvalue"] == 1.0
    assert tied_summary["paired_cefw_vs_entropy"]["ties"] == 3
