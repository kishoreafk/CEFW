"""Targeted unit tests for canonical 15-seed T2D & AD-NS benchmark gap optimizations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from scipy.stats import beta as beta_dist

from cefw_act.acquisition.conformal_shortlist import (
    ConformalShortlistTracker,
    vovk_pac_alpha,
)
from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.proxy_replay_v4 import CAUSAL_REL_TYPES
from cefw_act.data.synthetic_oracle import EdgeArray, REL_GENE_TISSUE
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    exact_counterfactual_logit_shifts,
    train_base_scorer,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWProbabilisticMember,
    CEFWWorldModel,
    _score_prob_member,
    train_cefw_ensemble,
)
from cefw_act.models.loto_calibration import (
    compute_3class_cal_metrics,
    ensemble_probs_from_member_logits_np,
    fit_ensemble_outcome_temperature,
)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Base scorer warmup, DropEdge, label smoothing, EMA, & flip-witness sensitivity
# ---------------------------------------------------------------------------


def test_base_scorer_canonical_regularization_and_flip_witness_sensitivity():
    rng = np.random.default_rng(42)
    num_genes = 60
    num_tissues = 6
    num_nodes = num_genes + num_tissues
    feat_dim = 16

    node_features = rng.normal(0.0, 1.0, size=(num_nodes, feat_dim)).astype(np.float32)
    node_type = np.zeros(num_nodes, dtype=np.int64)
    node_type[num_genes:] = 1
    node_anc = np.zeros(num_nodes, dtype=np.int64)

    # Plant a clean linear + signed-edge signal on train/val genes
    w_true = rng.normal(0.0, 1.0, size=feat_dim)
    raw_score = node_features[:num_genes] @ w_true
    labels = np.zeros(num_nodes, dtype=np.float32)
    labels[:num_genes] = (raw_score > np.median(raw_score)).astype(np.float32)

    srcs, dsts, rels, ancs, signs, betas = [], [], [], [], [], []
    for g in range(num_genes):
        t = num_genes + (g % num_tissues)
        srcs.append(t)
        dsts.append(g)
        rels.append(REL_GENE_TISSUE)
        ancs.append(0)
        signs.append(1.0 if labels[g] > 0.5 else -1.0)
        betas.append(0.8)
    edges = EdgeArray(
        src=np.array(srcs, dtype=np.int64),
        dst=np.array(dsts, dtype=np.int64),
        rel_type=np.array(rels, dtype=np.int64),
        ancestry=np.array(ancs, dtype=np.int64),
        sign=np.array(signs, dtype=np.float32),
        beta=np.array(betas, dtype=np.float32),
    )

    tr_fit = np.arange(0, 40, dtype=np.int64)
    tr_val = np.arange(40, 60, dtype=np.int64)
    cfg = {
        "lr": 0.002,
        "weight_decay": 0.02,
        "epochs": 15,
        "batch_size": 16,
        "warmup_epochs": 3,
        "drop_edge_rate": 0.15,
        "label_smoothing": 0.05,
        "ema_decay": 0.90,
        "early_stopping_patience": 10,
        "selection_metric": "val_auroc_bce",
        "use_amp": False,
    }
    torch.manual_seed(42)
    model = ChannelDecoupledSignedHGT(
        in_dim=feat_dim, hidden_dim=32, num_heads=4, num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES, dropout=0.30,
    )
    model, metrics = train_base_scorer(
        model, node_features, node_type, edges, tr_fit, tr_val, labels, cfg, torch.device("cpu")
    )
    assert np.isfinite(metrics["val_bce"])
    assert 0.5 <= metrics["val_auroc"] <= 1.0
    assert metrics["lr_final"] < metrics["lr_start"]
    assert "best_used_ema" in metrics

    # Verify signed-edge flip-witness sensitivity is strictly preserved
    ego = EgoSubgraphCache(
        num_nodes=num_nodes,
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_anc,
        edges=edges,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
    )
    d_pos = exact_counterfactual_logit_shifts(
        model, ego, [0, 1, 2],
        extra_edges=[(num_genes, REL_GENE_TISSUE, 0, 1.0, 1.2)] * 3,
        device=torch.device("cpu"),
    )
    d_neg = exact_counterfactual_logit_shifts(
        model, ego, [0, 1, 2],
        extra_edges=[(num_genes, REL_GENE_TISSUE, 0, -1.0, 1.2)] * 3,
        device=torch.device("cpu"),
    )
    assert float(np.max(np.abs(d_pos - d_neg))) > 1e-3


# ---------------------------------------------------------------------------
# 2. World-model ensemble lambda_delta, label smoothing, and RMSE selection
# ---------------------------------------------------------------------------


def test_world_model_delta_head_shape_and_rmse_checkpoint_scoring():
    det = CEFWWorldModel(ego_dim=32, embed_dim=64, hidden_dim=128, num_rel_types=4)
    prob = CEFWProbabilisticMember(ego_dim=32, embed_dim=64, hidden_dim=128, num_rel_types=4)
    assert det.delta_head[0].in_features == 176
    assert prob.delta_head[0].in_features == 176

    base_vm = {
        "spearman_rho": 0.80,
        "spearman_rho_expected": 0.65,
        "recall_at_10": 0.70,
        "outcome_acc": 0.75,
        "delta_rmse": 0.08,
        "val_nll": 0.10,
        "val_ece": 0.05,
    }
    worse_rmse = {**base_vm, "delta_rmse": 0.17}
    worse_nll = {**base_vm, "val_nll": 0.30}
    worse_ece = {**base_vm, "val_ece": 0.15}
    assert _score_prob_member(base_vm) > _score_prob_member(worse_rmse) + 0.10
    assert _score_prob_member(base_vm) > _score_prob_member(worse_nll)
    assert _score_prob_member(base_vm) > _score_prob_member(worse_ece)


def test_train_cefw_ensemble_lambda_delta_and_label_smoothing():
    rng = np.random.default_rng(7)
    ego_dim = 24

    def _make_replay(n: int) -> dict:
        xv = rng.normal(0.0, 1.0, size=(n, ego_dim)).astype(np.float32)
        xu = rng.normal(0.0, 1.0, size=(n, ego_dim)).astype(np.float32)
        o = rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n, p=[0.35, 0.30, 0.35])
        rel = np.zeros(n, dtype=np.int64)
        anc = np.zeros(n, dtype=np.int64)
        # Clean learnable delta_eta from xv[:, 0] * o
        delta = (0.3 * o.astype(np.float32) * np.tanh(xv[:, 0])).astype(np.float32)
        xv_full = xv + 0.1 * o[:, None].astype(np.float32)
        return {
            "cls_xv": xv,
            "cls_xu": xu,
            "cls_rel": rel,
            "cls_anc": anc,
            "cls_outcome": o,
            "tr_xv": xv,
            "tr_xv_full": xv_full,
            "tr_xu": xu,
            "tr_rel": rel,
            "tr_anc": anc,
            "tr_outcome": o,
            "tr_delta_eta": delta,
        }

    tr_data = _make_replay(120)
    va_data = _make_replay(40)
    ens = CEFWProbabilisticEnsemble(ego_dim=ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=4)
    cfg = {
        "lr": 0.005,
        "weight_decay": 0.001,
        "ens_epochs": 15,
        "ens_batch_size": 32,
        "ens_eval_every": 5,
        "lambda_delta": 4.0,
        "lambda_nll": 0.75,
        "lambda_ce": 1.5,
        "lambda_var": 0.5,
        "outcome_label_smoothing": 0.08,
        "use_amp": False,
    }
    ens, audit = train_cefw_ensemble(ens, tr_data, va_data, cfg, torch.device("cpu"), base_seed=7, beta_nll=0.5)
    assert np.isfinite(audit["delta_rmse"])
    assert audit["delta_rmse"] < 0.25
    assert audit["beta_nll"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 3. Tissue-balanced LOTO + L2 / Empirical Bayes tissue-variance shrinkage
# ---------------------------------------------------------------------------


def test_tissue_balanced_loto_prevents_dominant_tissue_bias_on_unseen_tissues():
    rng = np.random.default_rng(2026)
    M = 5
    # Mirror AD observed tissue imbalance:
    # - Fold 0 (dominant non-target tissue, e.g. blood): n=1600, overconfident p_nn (~0.85 vs true 0.70)
    # - Fold 1 & 2 (brain tissues): n=500 each, slightly underconfident p_nn (~0.62 vs true 0.70)
    # - Unseen U_0 (held-out brain tissues): n=1000, same distribution as brain tissues
    def _gen_fold(n: int, null_logit_shift: float):
        y = rng.choice([0, 1, 2], size=n, p=[0.35, 0.30, 0.35])
        base = rng.normal(0.0, 0.8, size=(n, 3))
        base[y == 0, 0] += 1.4
        base[y == 1, 1] += 1.4
        base[y == 2, 2] += 1.4
        base[:, 1] += null_logit_shift
        logits = base[None, :, :] + rng.normal(0.0, 0.25, size=(M, n, 3))
        return logits, y

    l0, y0 = _gen_fold(1600, null_logit_shift=-1.4)  # blood: strongly over-predicts non-null
    l1, y1 = _gen_fold(500, null_logit_shift=+0.45)  # brain_cortex: mildly under-predicts non-null
    l2, y2 = _gen_fold(500, null_logit_shift=+0.45)  # brain_cerebellum: mildly under-predicts non-null
    l_u0, y_u0 = _gen_fold(1000, null_logit_shift=+0.45)  # unseen brain U_0

    L_oof = np.concatenate([l0, l1, l2], axis=1)
    Y_oof = np.concatenate([y0, y1, y2], axis=0)
    F_oof = np.concatenate([np.zeros(len(y0), dtype=np.int64), np.ones(len(y1), dtype=np.int64), np.full(len(y2), 2, dtype=np.int64)])

    # Baseline: sample-pooled LOTO without tissue balancing or shrinkage
    t_pool, b_pool, _ = fit_ensemble_outcome_temperature(
        L_oof, Y_oof, class_prior_bias=True, fold_ids=None, bias_l2=1e-4, tissue_variance_shrinkage=False
    )
    # New: macro tissue-balanced + L2 + Empirical Bayes tissue-variance shrinkage
    t_bal, b_bal, info_bal = fit_ensemble_outcome_temperature(
        L_oof, Y_oof, class_prior_bias=True, fold_ids=F_oof, bias_l2=0.05, tissue_variance_shrinkage=True
    )

    assert info_bal["tissue_balanced"] is True
    assert info_bal["bias_shrinkage"] is not None
    # Sample-pooled LOTO gets dragged into positive NULL bias by dominant fold 0
    assert b_pool is not None and b_bal is not None
    assert b_bal[1] < b_pool[1]

    m_u0_pool = compute_3class_cal_metrics(
        ensemble_probs_from_member_logits_np(l_u0, temp=t_pool, logit_bias=b_pool), y_u0
    )
    m_u0_bal = compute_3class_cal_metrics(
        ensemble_probs_from_member_logits_np(l_u0, temp=t_bal, logit_bias=b_bal), y_u0
    )
    assert m_u0_bal["ece_nn"] < m_u0_pool["ece_nn"]


# ---------------------------------------------------------------------------
# 4. Vovk PAC finite-sample conformal calibration & YAML config contract
# ---------------------------------------------------------------------------


def test_vovk_pac_alpha_and_conformal_tracker_coverage():
    a_small = vovk_pac_alpha(alpha=0.10, ess=80.0, delta=0.05)
    a_large = vovk_pac_alpha(alpha=0.10, ess=400.0, delta=0.05)
    assert 0.0 < a_small < a_large < 0.10
    # Verify Beta CDF bound is satisfied
    assert beta_dist.cdf(0.90, (1.0 - a_small) * 80.0, a_small * 80.0 + 1.0) <= 0.05 + 1e-4

    # Default tracker preserves backward-compatible defaults
    default_cp = ConformalShortlistTracker()
    assert default_cp.adaptive_density_ratio is False
    assert default_cp.pac_delta is None

    # Multi-seed finite-sample Mondrian coverage check with adaptive_density_ratio=True & pac_delta=0.05
    min_cov = 1.0
    for seed in range(15):
        rng = np.random.default_rng(100 + seed)
        n_cal, n_cand = 360, 360
        cal_g = rng.integers(0, 4, size=n_cal)
        cand_g = rng.integers(0, 4, size=n_cand)
        cal_l = rng.normal(0.0, 1.2, size=n_cal)
        cand_l = rng.normal(0.0, 1.2, size=n_cand)
        cal_y = (rng.random(n_cal) < 1.0 / (1.0 + np.exp(-cal_l))).astype(np.int64)
        cand_y = (rng.random(n_cand) < 1.0 / (1.0 + np.exp(-cand_l))).astype(np.int64)

        cp = ConformalShortlistTracker(
            alpha=0.10, tv_gamma=0.80, use_mvcp=False, use_mondrian_tv=True,
            adaptive_density_ratio=True, pac_delta=0.05,
        )
        cp.reset(n_cal)
        cp.update_density_ratio_weights(cal_l, cal_g, cand_l, cand_g, round_idx=0)
        snap = cp.calibrate_and_evaluate(cal_l, cal_y, cal_g, cand_l, cand_y, cand_g, round_idx=0)
        assert snap.q_global < 1.0
        min_cov = min(min_cov, snap.empirical_coverage)
    assert min_cov >= 0.90


def test_canonical_locked_yaml_has_gap_closing_settings():
    cfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))
    assert cfg["base_scorer"]["warmup_epochs"] == 5
    assert cfg["base_scorer"]["drop_edge_rate"] > 0.0
    assert cfg["base_scorer"]["label_smoothing"] > 0.0
    assert cfg["base_scorer"]["ema_decay"] > 0.0
    assert cfg["world_model"]["lambda_delta"] >= 3.0
    assert cfg["world_model"]["outcome_label_smoothing"] > 0.0
    assert cfg["world_model"]["loto_tissue_balanced"] is True
    assert cfg["world_model"]["loto_tissue_variance_shrinkage"] is True
    assert cfg["conformal"]["alpha"] == pytest.approx(0.10)
    assert cfg["conformal"]["adaptive_density_ratio"] is True
    assert cfg["conformal"]["pac_delta"] == pytest.approx(0.012)
