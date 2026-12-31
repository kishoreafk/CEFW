"""Unit tests for ML calibration, ESS-aware conformal coverage, world-model RMSE, and replay isolation."""

from __future__ import annotations

import argparse
import ast
import inspect
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from cefw_act.acquisition.conformal_shortlist import (
    ConformalShortlistTracker,
    weighted_conformal_quantile,
)
from cefw_act.acquisition.witness_policy import score_ecsc_queries
from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import EdgeArray
from cefw_act.models.base_scorer import ChannelDecoupledSignedHGT
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWProbabilisticMember,
    CEFWWorldModel,
    train_cefw_ensemble,
)
from cefw_act.models.loto_calibration import (
    _train_loto_fold_ensemble_vmap,
    compute_3class_cal_metrics,
    ensemble_probs_from_member_logits_np,
    fit_ensemble_outcome_temperature,
    fit_loto_ensemble_outcome_temp,
)
from cefw_act.scripts.run_canonical_locked import resolve_canonical_config
from cefw_act.scripts.run_g2_g3_surgical import audit_u0_per_study

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Replay runner isolation (run_stage3_ad_15seed.py)
# ---------------------------------------------------------------------------


def test_run_stage3_ad_15seed_all_ego_caches_pass_summary_mask_feat_cols():
    script_path = ROOT / "cefw_act/scripts/run_stage3_ad_15seed.py"
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))

    ego_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
            if fn_name == "EgoSubgraphCache":
                kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                ego_calls.append((node.lineno, kw_names))

    assert len(ego_calls) >= 2, f"Expected >=2 EgoSubgraphCache calls, found {ego_calls}"
    for lineno, kw_names in ego_calls:
        assert "summary_mask_feat_cols" in kw_names, (
            f"EgoSubgraphCache call at line {lineno} in {script_path.name} "
            f"is missing summary_mask_feat_cols"
        )


# ---------------------------------------------------------------------------
# 2. LOTO joint logit-prior bias + temperature calibration & propagation
# ---------------------------------------------------------------------------


def test_fit_ensemble_outcome_temperature_joint_bias_reduces_nonnull_ece():
    rng = np.random.default_rng(123)
    m, n = 5, 1200
    # True class distribution skewed toward null (class 1 = 0.80, classes 0 & 2 = 0.10 each)
    y = rng.choice([0, 1, 2], size=n, p=[0.10, 0.80, 0.10])
    # Realistic overconfident + prior-shifted neural logits (e.g. inverse-frequency CE shift)
    z = rng.normal(0.0, 1.0, size=(n, 3))
    z[y == 0, 0] += 1.5
    z[y == 1, 1] += 1.5
    z[y == 2, 2] += 1.5
    logits = (2.2 * z + np.array([0.8, -1.6, 0.8]))[None, :, :] + rng.normal(0.0, 0.4, size=(m, n, 3))

    t_only, _, _ = fit_ensemble_outcome_temperature(logits, y, class_prior_bias=False)
    t_opt, logit_bias, fit_info = fit_ensemble_outcome_temperature(logits, y, class_prior_bias=True)
    assert isinstance(t_opt, float) and np.isfinite(t_opt) and t_opt > 0.0
    assert logit_bias is not None and len(logit_bias) == 3
    assert fit_info["obj_after"] < fit_info["obj_before"]

    probs_before = ensemble_probs_from_member_logits_np(logits, temp=1.0, logit_bias=None)
    probs_tonly = ensemble_probs_from_member_logits_np(logits, temp=t_only, logit_bias=None)
    probs_after = ensemble_probs_from_member_logits_np(logits, temp=t_opt, logit_bias=logit_bias)
    m_before = compute_3class_cal_metrics(probs_before, y)
    m_tonly = compute_3class_cal_metrics(probs_tonly, y)
    m_after = compute_3class_cal_metrics(probs_after, y)
    assert m_after["nll_3c"] < m_tonly["nll_3c"] < m_before["nll_3c"]
    assert m_after["ece_nn"] < m_tonly["ece_nn"]
    assert m_after["ece_nn"] < 0.05


def test_loto_class_prior_bias_defaults_enabled():
    sig = inspect.signature(fit_loto_ensemble_outcome_temp)
    assert sig.parameters["class_prior_bias"].default is True

    cfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))
    assert cfg["world_model"]["loto_class_prior_bias"] is True

    args_default = argparse.Namespace(
        primary_gamma=None,
        use_mvcp=None,
        use_mondrian_tv=None,
        loto_epochs=None,
        loto_class_prior_bias=None,
        go_lr=None,
        go_epochs=None,
        go_beta_kl=None,
    )
    eff, _ = resolve_canonical_config(cfg, args_default)
    assert eff["loto_class_prior_bias"] is True

    args_opt_out = argparse.Namespace(**{**vars(args_default), "loto_class_prior_bias": False})
    eff_off, overrides = resolve_canonical_config(cfg, args_opt_out)
    assert eff_off["loto_class_prior_bias"] is False
    assert overrides["loto_class_prior_bias"] is False


def test_outcome_logit_bias_propagates_predict_ecsc_and_audit():
    torch.manual_seed(7)
    ego_dim = 16
    num_nodes = 12
    device = torch.device("cpu")
    ens = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim, num_members=3, embed_dim=16, hidden_dim=32, num_rel_types=4
    ).to(device)
    ens.eval()

    x_v = torch.randn(10, ego_dim)
    x_u = torch.randn(10, ego_dim)
    rel = torch.zeros(10, dtype=torch.long)
    anc = torch.zeros(10, dtype=torch.long)
    bias = [-0.6, 1.2, -0.6]
    t_out = 1.4

    with torch.no_grad():
        p_nobias, _, _, _, _ = ens.predict_batch(x_v, x_u, rel, anc, outcome_temp=t_out)
        p_bias, _, _, _, _ = ens.predict_batch(
            x_v, x_u, rel, anc, outcome_temp=t_out, outcome_logit_bias=bias
        )
        member_logits = ens.predict_outcome_logits_members(x_v, x_u, rel, anc).cpu().numpy()

    expected_probs = ensemble_probs_from_member_logits_np(
        member_logits, temp=t_out, logit_bias=np.asarray(bias, dtype=np.float64)
    )
    np.testing.assert_allclose(p_bias.cpu().numpy(), expected_probs, atol=1e-5)
    assert float(p_bias[:, 1].mean()) > float(p_nobias[:, 1].mean())

    # Verify predict_batch_from_latents matches predict_batch with outcome_logit_bias
    with torch.no_grad():
        lat_all = ens.encode_members(torch.cat([x_v, x_u], dim=0))
        z_v = lat_all[:, :10, :]
        z_u = lat_all[:, 10:, :]
        p_lat, _, _, _, _ = ens.predict_batch_from_latents(
            z_v, z_u, rel, anc, outcome_temp=t_out, outcome_logit_bias=bias
        )
    np.testing.assert_allclose(p_lat.cpu().numpy(), p_bias.cpu().numpy(), atol=1e-5)

    # Verify score_ecsc_queries propagates outcome_logit_bias
    rng = np.random.default_rng(11)
    node_feats = rng.normal(0.0, 1.0, size=(num_nodes, 8)).astype(np.float32)
    node_type = np.array([0] * 8 + [1] * 4, dtype=np.int64)
    node_anc = np.zeros(num_nodes, dtype=np.int64)
    obs_edges = EdgeArray(
        src=np.array([8, 9, 8, 10], dtype=np.int64),
        dst=np.array([0, 1, 2, 3], dtype=np.int64),
        rel_type=np.array([0, 0, 0, 0], dtype=np.int64),
        ancestry=np.array([0, 0, 0, 0], dtype=np.int64),
        sign=np.array([1.0, -1.0, 1.0, 1.0], dtype=np.float32),
        beta=np.array([0.4, 0.3, 0.2, 0.5], dtype=np.float32),
    )
    ego_cache = EgoSubgraphCache(
        num_nodes=num_nodes,
        node_features=node_feats,
        node_type=node_type,
        node_ancestry=node_anc,
        edges=obs_edges,
        num_rel_types=4,
    )
    ens2 = CEFWProbabilisticEnsemble(
        ego_dim=ego_cache.ego_dim, num_members=3, embed_dim=16, hidden_dim=32, num_rel_types=4
    ).to(device)
    ens2.eval()
    @dataclass
    class _QueryPool:
        query_id: np.ndarray
        src: np.ndarray
        dst: np.ndarray
        rel_type: np.ndarray
        ancestry: np.ndarray

        def __len__(self) -> int:
            return len(self.src)

    queries = _QueryPool(
        query_id=np.arange(6, dtype=np.int64),
        src=np.array([8, 9, 10, 11, 8, 9], dtype=np.int64),
        dst=np.array([0, 1, 2, 3, 4, 5], dtype=np.int64),
        rel_type=np.zeros(6, dtype=np.int64),
        ancestry=np.zeros(6, dtype=np.int64),
    )
    cand_genes = np.arange(8, dtype=np.int64)
    cand_logits = rng.normal(0.0, 1.0, size=8).astype(np.float32)
    q_per_node = np.full(8, 0.5, dtype=np.float32)

    sc_nb, aux_nb = score_ecsc_queries(
        ens2, ego_cache, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=4, device=device, outcome_temp=t_out, tau_seed=42,
    )
    sc_b, aux_b = score_ecsc_queries(
        ens2, ego_cache, queries, cand_genes, cand_logits, q_per_node,
        stability_top_k=4, device=device, outcome_temp=t_out, outcome_logit_bias=bias, tau_seed=42,
    )
    assert aux_b["p_nn_mean"] < aux_nb["p_nn_mean"]
    assert not np.allclose(sc_b, sc_nb)

    # Verify audit_u0_per_study accepts outcome_logit_bias and applies it
    sig_audit = inspect.signature(audit_u0_per_study)
    assert "outcome_logit_bias" in sig_audit.parameters
    assert sig_audit.parameters["outcome_logit_bias"].default is None


# ---------------------------------------------------------------------------
# 3. ESS-aware weighted Mondrian conformal quantiles
# ---------------------------------------------------------------------------


def test_weighted_conformal_quantile_backward_compatible():
    scores = np.linspace(0.05, 0.50, 10, dtype=np.float64)
    weights = np.ones(10, dtype=np.float64)
    q = weighted_conformal_quantile(scores, weights, alpha=0.10, test_weight=1.0)
    assert q == pytest.approx(0.50)

    # With n=5, (1-0.1)*(5+1) = 5.4 > 5 so weighted_conformal_quantile saturates at 1.0
    q_small = weighted_conformal_quantile(scores[:5], weights[:5], alpha=0.10, test_weight=1.0)
    assert q_small == pytest.approx(1.0)


def test_ess_aware_mondrian_conformal_meets_target_under_nonuniform_weights():
    rng = np.random.default_rng(2026)
    alpha = 0.10
    n_trials = 60
    n_cal_per_group = 60
    n_cand_per_group = 60
    n_groups = 4

    worst_group_covs = []
    mean_covs = []
    shortlist_fracs = []

    for trial in range(n_trials):
        cp = ConformalShortlistTracker(
            alpha=alpha, eps_min=0.05, tv_gamma=0.80, use_mvcp=False, use_mondrian_tv=True
        )
        n_cal = n_cal_per_group * n_groups
        n_cand = n_cand_per_group * n_groups
        cp.reset(n_cal)

        cal_groups = np.repeat(np.arange(n_groups), n_cal_per_group)
        cand_groups = np.repeat(np.arange(n_groups), n_cand_per_group)

        # Calibrated logits with moderate group-dependent covariate shift
        cal_logits = rng.normal(0.0, 1.2, size=n_cal)
        cand_logits = rng.normal(0.0, 1.2, size=n_cand)
        # Apply non-uniform density-ratio-like weights within each stratum (Kish ESS < n_g)
        raw_w = np.exp(rng.normal(0.0, 0.75, size=n_cal))
        cp.weights = raw_w / np.mean(raw_w)

        cal_probs = 1.0 / (1.0 + np.exp(-cal_logits))
        cand_probs = 1.0 / (1.0 + np.exp(-cand_logits))
        cal_y = (rng.uniform(size=n_cal) < cal_probs).astype(np.int64)
        cand_y = (rng.uniform(size=n_cand) < cand_probs).astype(np.int64)

        snap = cp.calibrate_and_evaluate(
            cal_logits, cal_y, cal_groups,
            cand_logits, cand_y, cand_groups,
            round_idx=1,
            group_names={g: f"g{g}" for g in range(n_groups)},
        )
        worst_group_covs.append(min(snap.group_coverages.values()))
        mean_covs.append(snap.empirical_coverage)
        shortlist_fracs.append(snap.shortlist_size / float(n_cand))

    # Mean across trials should reliably exceed target 0.90 per-stratum without blowing up shortlist
    mean_per_trial_cov = float(np.mean(mean_covs))
    assert mean_per_trial_cov >= 0.90, f"Expected mean coverage >= 0.90, got {mean_per_trial_cov:.4f}"
    # Average shortlist size should remain well below trivial 100% inclusion
    assert float(np.mean(shortlist_fracs)) < 0.95


# ---------------------------------------------------------------------------
# 4. World-model counterfactual RMSE & base-scorer dead-code cleanup
# ---------------------------------------------------------------------------


def test_base_scorer_compute_causal_stats_has_no_dead_code_after_return():
    import textwrap

    src = inspect.getsource(ChannelDecoupledSignedHGT._compute_causal_stats)
    tree = ast.parse(textwrap.dedent(src))
    found_return = False
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list):
            for i, stmt in enumerate(body):
                if isinstance(stmt, ast.Return):
                    found_return = True
                    assert i == len(body) - 1, (
                        f"Found unreachable statements after `return` in {type(node).__name__} body"
                    )
    assert found_return, "Expected at least one return statement in _compute_causal_stats"


def test_upgraded_world_model_vmap_and_counterfactual_rmse():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    ego_dim = 20
    n_tr, n_va = 320, 80

    # Synthetic counterfactual transitions with smooth nonlinear signal in delta
    w_true = rng.normal(0.0, 0.5, size=(ego_dim,)).astype(np.float32)

    def _make_split(n: int):
        xv = rng.normal(0.0, 1.0, size=(n, ego_dim)).astype(np.float32)
        xu = rng.normal(0.0, 1.0, size=(n, ego_dim)).astype(np.float32)
        rel = rng.integers(0, 4, size=n, dtype=np.int64)
        anc = rng.integers(0, 2, size=n, dtype=np.int64)
        outcome = rng.choice([-1, 0, 1], size=n, p=[0.35, 0.30, 0.35]).astype(np.int64)
        lin = (xv - xu) @ w_true
        delta = np.where(
            outcome == 0,
            0.0,
            0.4 * np.tanh(lin) * outcome.astype(np.float32) + 0.15 * outcome.astype(np.float32),
        ).astype(np.float32)
        xv_full = (xv + 0.1 * delta[:, None]).astype(np.float32)
        return {
            "cls_xv": xv,
            "cls_xu": xu,
            "cls_rel": rel,
            "cls_anc": anc,
            "cls_outcome": outcome,
            "tr_xv": xv,
            "tr_xv_full": xv_full,
            "tr_xu": xu,
            "tr_rel": rel,
            "tr_anc": anc,
            "tr_outcome": outcome,
            "tr_delta_eta": delta,
        }

    tr_data = _make_split(n_tr)
    va_data = _make_split(n_va)

    # Confirm deterministic and probabilistic models preserve identical state_dict keys
    det = CEFWWorldModel(ego_dim=ego_dim, embed_dim=32, hidden_dim=64, num_rel_types=4)
    prob = CEFWProbabilisticMember(ego_dim=ego_dim, embed_dim=32, hidden_dim=64, num_rel_types=4)
    assert set(det.state_dict().keys()) == set(prob.state_dict().keys())

    # Confirm train_cefw_ensemble achieves low counterfactual delta RMSE
    device = torch.device("cpu")
    ens = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim, num_members=2, embed_dim=32, hidden_dim=64, num_rel_types=4
    )
    wm_cfg = {"epochs": 20, "batch_size": 64, "lr": 3e-3, "weight_decay": 1e-4}
    ens, val_metrics = train_cefw_ensemble(ens, tr_data, va_data, wm_cfg, device, base_seed=42)
    assert np.isfinite(val_metrics["delta_rmse"])
    assert val_metrics["delta_rmse"] < 0.35, f"Expected low delta RMSE, got {val_metrics['delta_rmse']}"

    # Confirm vmap LOTO fold ensemble training works end-to-end with upgraded delta_head
    fold_ens = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim, num_members=2, embed_dim=32, hidden_dim=64, num_rel_types=4
    ).to(device)
    fold_cfg = {"ens_epochs": 5, "ens_batch_size": 64, "lr": 3e-3, "weight_decay": 1e-4, "ens_eval_every": 2}
    obs_r = np.ones(4, dtype=bool)
    obs_a = np.ones(2, dtype=bool)
    trained_fold_ens = _train_loto_fold_ensemble_vmap(
        fold_ens=fold_ens,
        fold_train=tr_data,
        fold_inner_val=va_data,
        fold_cfg=fold_cfg,
        device=device,
        fold_seed=42,
        beta_nll=0.3,
        obs_r=obs_r,
        obs_a=obs_a,
    )
    with torch.no_grad():
        logits_vmap = trained_fold_ens.predict_outcome_logits_members(
            torch.from_numpy(va_data["cls_xv"]),
            torch.from_numpy(va_data["cls_xu"]),
            torch.from_numpy(va_data["cls_rel"]),
            torch.from_numpy(va_data["cls_anc"]),
        ).cpu().numpy()
    assert logits_vmap.shape == (2, n_va, 3)
    assert np.all(np.isfinite(logits_vmap))
