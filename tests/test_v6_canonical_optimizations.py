"""Focused unit tests for v6 canonical 15-seed T2D & AD-NS pipeline optimizations."""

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
    EnsembleBaseScorer,
    exact_counterfactual_logit_shifts,
    pairwise_auc_ranking_loss,
    predict_logits,
    predict_mc_dropout_probs,
    train_base_scorer,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWProbabilisticMember,
    CEFWWorldModel,
    _apply_tissue_context_dropout,
    _vmap_cross_entropy,
    train_cefw_ensemble,
)
from cefw_act.models.loto_calibration import (
    compute_3class_cal_metrics,
    ensemble_probs_from_member_logits_np,
    fit_ensemble_outcome_temperature,
)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Prior-preserving label smoothing & tissue-context dropout (U0 ECE)
# ---------------------------------------------------------------------------


def test_prior_preserving_label_smoothing_avoids_null_bias():
    # Class distribution mirroring G_0: [0.35, 0.30, 0.35] (p_nonnull = 0.70)
    prior = torch.tensor([0.35, 0.30, 0.35], dtype=torch.float32)
    ce_w = 1.0 / (3.0 * prior)  # inverse-frequency class weights

    # Logits that already predict exact empirical prior [0.35, 0.30, 0.35]
    logits = torch.log(prior).unsqueeze(0).repeat(100, 1)
    y = torch.tensor([0] * 35 + [1] * 30 + [2] * 35, dtype=torch.long)

    # Check gradient wrt NULL logit under uniform vs prior-preserving smoothing
    l_unif = logits.clone().detach().requires_grad_(True)
    loss_unif = _vmap_cross_entropy(l_unif, y, weight=ce_w, label_smoothing=0.08, prior_probs=None)
    loss_unif.backward()

    l_prior = logits.clone().detach().requires_grad_(True)
    loss_prior = _vmap_cross_entropy(l_prior, y, weight=ce_w, label_smoothing=0.08, prior_probs=prior)
    loss_prior.backward()

    # With uniform smoothing + inv-freq weights, NULL gets stronger downward gradient (pushes NULL logit UP)
    # Prior-preserving smoothing reduces that spurious NULL pull strictly closer to 0.
    assert abs(float(l_prior.grad[:, 1].sum())) < abs(float(l_unif.grad[:, 1].sum()))

    # Tissue-context dropout leaves tensors unchanged in eval mode or rate=0, and perturbs toward batch mean in train
    xu = torch.randn(32, 16)
    assert torch.equal(_apply_tissue_context_dropout(xu, 0.2, training=False), xu)
    assert torch.equal(_apply_tissue_context_dropout(xu, 0.0, training=True), xu)
    torch.manual_seed(0)
    xu_drop = _apply_tissue_context_dropout(xu, 0.5, training=True)
    assert not torch.equal(xu_drop, xu)
    # Every modified coordinate must equal the batch mean for that feature column
    diff_mask = (xu_drop - xu).abs() > 1e-6
    assert bool(diff_mask.any())
    col_means = xu.mean(dim=0, keepdim=True).expand_as(xu)
    assert torch.allclose(xu_drop[diff_mask], col_means[diff_mask], atol=1e-6)


# ---------------------------------------------------------------------------
# 2. LOTO nonnull Brier calibration & damped Empirical Bayes shrinkage
# ---------------------------------------------------------------------------


def test_loto_nonnull_brier_and_damped_shrinkage_preserves_bias_on_heterogeneous_folds():
    rng = np.random.default_rng(123)
    M = 5

    def _gen_fold(n: int, null_shift: float):
        y = rng.choice([0, 1, 2], size=n, p=[0.35, 0.30, 0.35])
        base = rng.normal(0.0, 1.4, size=(n, 3))
        base[y == 0, 0] += 2.2
        base[y == 1, 1] += 2.2
        base[y == 2, 2] += 2.2
        base[:, 1] += null_shift
        logits = base[None, :, :] + rng.normal(0.0, 0.3, size=(M, n, 3))
        return logits, y

    # 3-fold AD-like heterogeneity: 1 blood fold over-predicting nonnull, 2 brain folds under-predicting nonnull
    l0, y0 = _gen_fold(1600, null_shift=-0.9)   # blood
    l1, y1 = _gen_fold(800, null_shift=+0.75)   # brain_cortex
    l2, y2 = _gen_fold(800, null_shift=+0.75)   # brain_cerebellum
    l_u0, y_u0 = _gen_fold(1000, null_shift=+0.75)  # unseen U_0 brain tissues

    L_oof = np.concatenate([l0, l1, l2], axis=1)
    Y_oof = np.concatenate([y0, y1, y2], axis=0)
    F_oof = np.concatenate([
        np.zeros(len(y0), dtype=np.int64),
        np.ones(len(y1), dtype=np.int64),
        np.full(len(y2), 2, dtype=np.int64),
    ])

    t_opt, b_opt, info = fit_ensemble_outcome_temperature(
        L_oof,
        Y_oof,
        class_prior_bias=True,
        fold_ids=F_oof,
        bias_l2=0.01,
        tissue_variance_shrinkage=True,
        nonnull_brier_weight=0.5,
    )
    assert info["tissue_balanced"] is True
    assert info["nonnull_brier_weight"] == pytest.approx(0.5)
    assert info["bias_shrinkage"] is not None
    # Damped shrinkage must NEVER collapse all shrinkage factors to 0.0
    assert min(info["bias_shrinkage"]) >= 0.35
    assert b_opt is not None
    assert float(np.linalg.norm(b_opt)) > 1e-3

    m_raw = compute_3class_cal_metrics(ensemble_probs_from_member_logits_np(l_u0, temp=1.0), y_u0)
    m_cal = compute_3class_cal_metrics(
        ensemble_probs_from_member_logits_np(l_u0, temp=t_opt, logit_bias=b_opt), y_u0
    )
    assert m_cal["ece_nn"] < m_raw["ece_nn"]
    assert m_cal["ece_nn"] < 0.06


# ---------------------------------------------------------------------------
# 3. Faithful heteroscedastic regression, delta_scale calibration & early stopping
# ---------------------------------------------------------------------------


def test_faithful_heteroscedastic_delta_scale_and_early_stopping():
    rng = np.random.default_rng(19)
    ego_dim = 24

    def _make_replay(n: int) -> dict:
        xv = rng.normal(0.0, 1.0, size=(n, ego_dim)).astype(np.float32)
        xu = rng.normal(0.0, 1.0, size=(n, ego_dim)).astype(np.float32)
        o = rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n, p=[0.35, 0.30, 0.35])
        rel = np.zeros(n, dtype=np.int64)
        anc = np.zeros(n, dtype=np.int64)
        # Larger heteroscedastic shifts to exercise faithful regression & scale calibration
        delta = (0.45 * o.astype(np.float32) * (0.5 + np.tanh(xv[:, 0]))).astype(np.float32)
        xv_full = xv + 0.15 * o[:, None].astype(np.float32)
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

    tr_data = _make_replay(160)
    va_data = _make_replay(48)
    cal_data = _make_replay(48)

    # Verify delta_head[0].in_features == 176 invariant is preserved
    det = CEFWWorldModel(ego_dim=32, embed_dim=64, hidden_dim=128, num_rel_types=4)
    prob = CEFWProbabilisticMember(ego_dim=32, embed_dim=64, hidden_dim=128, num_rel_types=4)
    assert det.delta_head[0].in_features == 176
    assert prob.delta_head[0].in_features == 176

    ens = CEFWProbabilisticEnsemble(ego_dim=ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=4)
    cfg = {
        "lr": 0.005,
        "weight_decay": 0.001,
        "ens_epochs": 25,
        "ens_batch_size": 32,
        "ens_eval_every": 5,
        "ens_early_stopping_patience": 10,
        "lambda_delta": 4.0,
        "lambda_nll": 0.75,
        "lambda_ce": 1.5,
        "lambda_var": 0.5,
        "outcome_label_smoothing": 0.02,
        "tissue_context_dropout": 0.20,
        "faithful_heteroscedastic": True,
        "calibrate_delta_scale": True,
        "use_amp": False,
    }
    ens, audit = train_cefw_ensemble(
        ens, tr_data, va_data, cfg, torch.device("cpu"), base_seed=19, beta_nll=0.3, cal_data=cal_data
    )
    assert audit["eval_split"] == "cal_data"
    assert audit["beta_nll"] == pytest.approx(0.3)
    assert 0.75 <= audit["delta_scale"] <= 1.60
    assert 1 <= audit["epochs_run"] <= 25
    assert np.isfinite(audit["delta_rmse"])
    assert audit["delta_rmse"] < 0.35


# ---------------------------------------------------------------------------
# 4. Pairwise AUC loss, feature dropout, warmup EMA, & EnsembleBaseScorer
# ---------------------------------------------------------------------------


def test_pairwise_auc_loss_and_ensemble_base_scorer_end_to_end():
    # Pairwise AUC loss is smaller for well-ordered logits than inverted logits
    y = torch.tensor([1.0, 1.0, 0.0, 0.0])
    good_logits = torch.tensor([2.0, 1.5, -1.5, -2.0])
    bad_logits = torch.tensor([-2.0, -1.5, 1.5, 2.0])
    assert float(pairwise_auc_ranking_loss(good_logits, y)) < float(pairwise_auc_ranking_loss(bad_logits, y))
    # Single-class batch returns 0.0 safely
    assert float(pairwise_auc_ranking_loss(good_logits, torch.ones(4))) == 0.0

    rng = np.random.default_rng(77)
    num_genes = 64
    num_tissues = 6
    num_nodes = num_genes + num_tissues
    feat_dim = 16

    node_features = rng.normal(0.0, 1.0, size=(num_nodes, feat_dim)).astype(np.float32)
    node_type = np.zeros(num_nodes, dtype=np.int64)
    node_type[num_genes:] = 1
    node_anc = np.zeros(num_nodes, dtype=np.int64)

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
        betas.append(0.9)
    edges = EdgeArray(
        src=np.array(srcs, dtype=np.int64),
        dst=np.array(dsts, dtype=np.int64),
        rel_type=np.array(rels, dtype=np.int64),
        ancestry=np.array(ancs, dtype=np.int64),
        sign=np.array(signs, dtype=np.float32),
        beta=np.array(betas, dtype=np.float32),
    )

    tr_fit = np.arange(0, 44, dtype=np.int64)
    tr_val = np.arange(44, 64, dtype=np.int64)
    cfg = {
        "lr": 0.002,
        "weight_decay": 0.02,
        "epochs": 12,
        "batch_size": 16,
        "warmup_epochs": 3,
        "drop_edge_rate": 0.15,
        "feature_dropout": 0.15,
        "label_smoothing": 0.05,
        "auc_loss_weight": 0.35,
        "ema_decay": 0.90,
        "early_stopping_patience": 8,
        "selection_metric": "val_auroc_bce",
        "num_ensemble_members": 3,
        "use_amp": False,
    }
    torch.manual_seed(77)
    base_m = ChannelDecoupledSignedHGT(
        in_dim=feat_dim, hidden_dim=32, num_heads=4, num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES, dropout=0.30,
    )
    ens_scorer, metrics = train_base_scorer(
        base_m, node_features, node_type, edges, tr_fit, tr_val, labels, cfg, torch.device("cpu")
    )
    assert isinstance(ens_scorer, EnsembleBaseScorer)
    assert len(ens_scorer.members) == 3
    assert metrics["num_ensemble_members"] == 3
    assert len(metrics["member_val_aurocs"]) == 3
    assert all(not p.requires_grad for p in ens_scorer.parameters())
    assert 0.5 <= metrics["val_auroc"] <= 1.0

    # Verify predict_logits, predict_mc_dropout_probs, and exact_counterfactual_logit_shifts work cleanly
    logits_out, emb_out = predict_logits(
        ens_scorer, node_features, node_type, edges, tr_val, torch.device("cpu"), use_amp=False
    )
    assert logits_out.shape == (len(tr_val),)
    assert emb_out.shape == (len(tr_val), 32)
    mc_p = predict_mc_dropout_probs(
        ens_scorer, node_features, node_type, edges, tr_val, torch.device("cpu"),
        mc_samples=4, seed=7, use_amp=False,
    )
    assert mc_p.shape == (4, len(tr_val))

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
        ens_scorer, ego, [0, 1, 2],
        extra_edges=[(num_genes, REL_GENE_TISSUE, 0, 1.0, 1.2)] * 3,
        device=torch.device("cpu"),
    )
    d_neg = exact_counterfactual_logit_shifts(
        ens_scorer, ego, [0, 1, 2],
        extra_edges=[(num_genes, REL_GENE_TISSUE, 0, -1.0, 1.2)] * 3,
        device=torch.device("cpu"),
    )
    assert float(np.max(np.abs(d_pos - d_neg))) > 1e-3


# ---------------------------------------------------------------------------
# 5. Tightened PAC conformal coverage & v6 canonical_locked.yaml contract
# ---------------------------------------------------------------------------


def test_pac_delta_0025_tightens_coverage_and_v6_yaml_contract():
    a_05 = vovk_pac_alpha(alpha=0.10, ess=80.0, delta=0.05)
    a_025 = vovk_pac_alpha(alpha=0.10, ess=80.0, delta=0.025)
    assert 0.0 < a_025 < a_05 < 0.10
    assert beta_dist.cdf(0.90, (1.0 - a_025) * 80.0, a_025 * 80.0 + 1.0) <= 0.025 + 1e-4

    min_cov = 1.0
    for seed in range(15):
        rng = np.random.default_rng(200 + seed)
        n_cal, n_cand = 360, 360
        cal_g = rng.integers(0, 4, size=n_cal)
        cand_g = rng.integers(0, 4, size=n_cand)
        cal_l = rng.normal(0.0, 1.2, size=n_cal)
        cand_l = rng.normal(0.0, 1.2, size=n_cand)
        cal_y = (rng.random(n_cal) < 1.0 / (1.0 + np.exp(-cal_l))).astype(np.int64)
        cand_y = (rng.random(n_cand) < 1.0 / (1.0 + np.exp(-cand_l))).astype(np.int64)

        cp = ConformalShortlistTracker(
            alpha=0.10, tv_gamma=0.80, use_mvcp=False, use_mondrian_tv=True,
            adaptive_density_ratio=True, pac_delta=0.025,
        )
        cp.reset(n_cal)
        cp.update_density_ratio_weights(cal_l, cal_g, cand_l, cand_g, round_idx=0)
        snap = cp.calibrate_and_evaluate(cal_l, cal_y, cal_g, cand_l, cand_y, cand_g, round_idx=0)
        assert snap.q_global < 1.0
        min_cov = min(min_cov, snap.empirical_coverage)
    assert min_cov >= 0.90

    cfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))
    assert cfg["base_scorer"]["auc_loss_weight"] > 0.0
    assert cfg["base_scorer"]["feature_dropout"] > 0.0
    assert cfg["base_scorer"]["num_ensemble_members"] >= 3
    assert cfg["base_scorer"]["epochs"] >= 35
    assert cfg["world_model"]["beta_nll"] == pytest.approx(0.3)
    assert cfg["world_model"]["faithful_heteroscedastic"] is True
    assert cfg["world_model"]["calibrate_delta_scale"] is True
    assert cfg["world_model"]["outcome_label_smoothing"] == pytest.approx(0.05)  # v23 increased 0.02 -> 0.05
    assert cfg["world_model"]["tissue_context_dropout"] == pytest.approx(0.0)
    assert cfg["world_model"]["loto_nonnull_brier_weight"] > 0.0
    assert cfg["world_model"]["ens_epochs"] >= 50
    assert cfg["world_model"]["ens_early_stopping_patience"] > 0
    assert cfg["conformal"]["pac_delta"] == pytest.approx(0.012)
