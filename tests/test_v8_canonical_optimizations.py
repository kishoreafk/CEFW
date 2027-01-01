"""Focused unit tests for v8 canonical 15-seed T2D & AD-NS pipeline optimizations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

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
    predict_logits,
    train_base_scorer,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWProbabilisticMember,
    CEFWWorldModel,
    _CosineLogitHead,
    _vrex_outcome_penalty,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.models.loto_calibration import (
    compute_3class_cal_metrics,
    ensemble_probs_from_member_logits_np,
    fit_ensemble_outcome_temperature,
)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Per-stratum Vovk PAC conformal coverage & safe global fallback
# ---------------------------------------------------------------------------


def test_per_stratum_vovk_pac_multiplicity_and_global_fallback():
    # Default constructor remains backward-compatible (pac_delta=None, adaptive_density_ratio=False)
    cp_default = ConformalShortlistTracker()
    assert cp_default.pac_delta is None
    assert cp_default.adaptive_density_ratio is False
    assert cp_default.alpha == pytest.approx(0.10)

    # Multi-stratum Bonferroni Vovk PAC tightens per-stratum alpha_g strictly for smaller strata
    a_single = vovk_pac_alpha(0.10, ess=80.0, delta=0.025)
    a_bonf2 = vovk_pac_alpha(0.10, ess=80.0, delta=0.025 / 2.0)
    assert 0.0 < a_bonf2 < a_single < 0.10

    # Small stratum (< min_mondrian_group_n) falls back cleanly to q_global
    rng = np.random.default_rng(2026)
    n_cal = 205
    cal_g = np.array([0] * 100 + [1] * 100 + [2] * 5, dtype=np.int64)
    cal_l = rng.normal(0.0, 1.2, size=n_cal)
    cal_y = (rng.random(n_cal) < 1.0 / (1.0 + np.exp(-cal_l))).astype(np.int64)
    cand_g = np.array([0] * 40 + [1] * 40 + [2] * 10, dtype=np.int64)
    cand_l = rng.normal(0.0, 1.2, size=len(cand_g))
    cand_y = (rng.random(len(cand_g)) < 1.0 / (1.0 + np.exp(-cand_l))).astype(np.int64)

    cp = ConformalShortlistTracker(
        alpha=0.10,
        tv_gamma=0.80,
        use_mvcp=False,
        use_mondrian_tv=True,
        min_mondrian_group_n=10,
        adaptive_density_ratio=True,
        pac_delta=0.025,
    )
    cp.reset(n_cal)
    cp.update_density_ratio_weights(cal_l, cal_g, cand_l, cand_g, round_idx=0)
    snap = cp.calibrate_and_evaluate(cal_l, cal_y, cal_g, cand_l, cand_y, cand_g, round_idx=0)
    assert snap.q_global < 1.0
    # Stratum 2 (n_g=5 < 10) must fall back to q_global
    assert np.allclose(snap.q_per_node[cand_g == 2], snap.q_global, atol=1e-4)

    # Across 15 seeds (2-stratum AD-like split), per-stratum PAC maintains >= 0.90 min coverage
    min_cov = 1.0
    for seed in range(15):
        rng_s = np.random.default_rng(2026 + seed)
        n_c, n_t = 360, 360
        cg = rng_s.integers(0, 2, size=n_c)
        tg = rng_s.integers(0, 2, size=n_t)
        cl = rng_s.normal(0.0, 1.2, size=n_c)
        tl = rng_s.normal(0.0, 1.2, size=n_t)
        cy = (rng_s.random(n_c) < 1.0 / (1.0 + np.exp(-cl))).astype(np.int64)
        ty = (rng_s.random(n_t) < 1.0 / (1.0 + np.exp(-tl))).astype(np.int64)
        tr = ConformalShortlistTracker(
            alpha=0.10,
            tv_gamma=0.80,
            use_mvcp=False,
            use_mondrian_tv=True,
            adaptive_density_ratio=True,
            pac_delta=0.025,
        )
        tr.reset(n_c)
        tr.update_density_ratio_weights(cl, cg, tl, tg, round_idx=0)
        sn = tr.calibrate_and_evaluate(cl, cy, cg, tl, ty, tg, round_idx=0)
        assert sn.q_global < 1.0
        min_cov = min(min_cov, sn.empirical_coverage)
    assert min_cov >= 0.90


# ---------------------------------------------------------------------------
# 2. V-REx tissue-invariant outcome penalty, Cosine logit head, & GroupDRO LOTO
# ---------------------------------------------------------------------------


def test_vrex_outcome_penalty_and_cosine_logit_head_invariance():
    # Equal per-tissue losses -> exact 0.0 V-REx variance penalty
    losses_eq = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], requires_grad=True)
    w_ones = torch.ones_like(losses_eq)
    tids = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    pen_eq = _vrex_outcome_penalty(losses_eq, w_ones, tids, num_tissues=3)
    assert float(pen_eq.item()) == pytest.approx(0.0, abs=1e-6)

    # Heterogeneous tissue losses [0.5, 1.5, 2.5] -> Var = 2/3, with valid gradients
    losses_het = torch.tensor([0.5, 0.5, 1.5, 1.5, 2.5, 2.5], requires_grad=True)
    pen_het = _vrex_outcome_penalty(losses_het, w_ones, tids, num_tissues=3)
    assert float(pen_het.item()) == pytest.approx(2.0 / 3.0, rel=1e-5)
    pen_het.backward()
    assert losses_het.grad is not None
    # Higher-loss tissue gets positive gradient (pulled down); lower-loss tissue gets negative gradient
    assert float(losses_het.grad[4].item()) > 0.0
    assert float(losses_het.grad[0].item()) < 0.0

    # Single tissue or None -> safe 0.0
    assert float(_vrex_outcome_penalty(losses_het.detach(), w_ones, None, num_tissues=0).item()) == 0.0
    assert float(_vrex_outcome_penalty(losses_het.detach(), w_ones, torch.zeros(6, dtype=torch.long), 1).item()) == 0.0

    # Cosine logit head is strictly invariant to positive feature norm scaling (prevents OOD shrinkage)
    torch.manual_seed(11)
    head = _CosineLogitHead(in_features=32, out_features=3, init_scale=8.0)
    x = torch.randn(16, 32)
    out_1x = head(x)
    out_small = head(0.05 * x)
    out_large = head(20.0 * x)
    assert torch.allclose(out_1x, out_small, atol=1e-5)
    assert torch.allclose(out_1x, out_large, atol=1e-5)


def test_group_dro_loto_calibration_handles_opposing_tissue_biases():
    rng = np.random.default_rng(321)
    M = 5

    def _gen_fold(n: int, null_shift: float):
        y = rng.choice([0, 1, 2], size=n, p=[0.35, 0.30, 0.35])
        base = rng.normal(0.0, 1.3, size=(n, 3))
        base[y == 0, 0] += 2.1
        base[y == 1, 1] += 2.1
        base[y == 2, 2] += 2.1
        base[:, 1] += null_shift
        logits = base[None, :, :] + rng.normal(0.0, 0.25, size=(M, n, 3))
        return logits, y

    # 1 opposing blood fold + 2 brain folds; unseen U_0 brain tissue has strong positive null_shift
    l0, y0 = _gen_fold(1600, null_shift=-0.85)
    l1, y1 = _gen_fold(700, null_shift=+0.80)
    l2, y2 = _gen_fold(700, null_shift=+0.80)
    l_u0, y_u0 = _gen_fold(1000, null_shift=+0.80)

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
        group_dro_eta=2.0,
    )
    assert info["group_dro_eta"] == pytest.approx(2.0)
    assert b_opt is not None
    assert t_opt > 0.5
    m_raw = compute_3class_cal_metrics(ensemble_probs_from_member_logits_np(l_u0, temp=1.0), y_u0)
    m_cal = compute_3class_cal_metrics(
        ensemble_probs_from_member_logits_np(l_u0, temp=t_opt, logit_bias=b_opt), y_u0
    )
    assert m_cal["ece_nn"] < m_raw["ece_nn"]
    assert m_cal["ece_nn"] < 0.06


# ---------------------------------------------------------------------------
# 3. Wide residual delta_head (in_features==176) & val-RMSE-weighted ensemble
# ---------------------------------------------------------------------------


def test_wide_delta_head_invariants_vrex_and_weighted_ensemble():
    # delta_head[0].in_features == 176 invariant MUST hold for both default and wide_delta_head=True
    for wide in (False, True):
        for cos in (False, True):
            det = CEFWWorldModel(
                ego_dim=32, embed_dim=64, hidden_dim=128, num_rel_types=4,
                use_cosine_outcome_head=cos, wide_delta_head=wide,
            )
            prob = CEFWProbabilisticMember(
                ego_dim=32, embed_dim=64, hidden_dim=128, num_rel_types=4,
                use_cosine_outcome_head=cos, wide_delta_head=wide,
            )
            assert det.delta_head[0].in_features == 176
            assert prob.delta_head[0].in_features == 176

    # Verify exact weighted Gaussian-mixture aggregation in CEFWProbabilisticEnsemble
    torch.manual_seed(5)
    ens_check = CEFWProbabilisticEnsemble(
        ego_dim=16, num_members=3, embed_dim=16, hidden_dim=32, num_rel_types=4,
        use_cosine_outcome_head=True, wide_delta_head=True,
    )
    xv = torch.randn(10, 16)
    xu = torch.randn(10, 16)
    rel = torch.zeros(10, dtype=torch.long)
    anc = torch.zeros(10, dtype=torch.long)
    p_unif, mu_unif, sig_unif, val_unif, vep_unif = ens_check.predict_batch(xv, xu, rel, anc, use_amp=False)
    ens_check.set_member_weights([1.0, 1.0, 1.0])
    p_eq, mu_eq, sig_eq, val_eq, vep_eq = ens_check.predict_batch(xv, xu, rel, anc, use_amp=False)
    assert torch.allclose(p_unif, p_eq, atol=1e-5)
    assert torch.allclose(mu_unif, mu_eq, atol=1e-5)
    assert torch.allclose(sig_unif, sig_eq, atol=1e-5)

    # Non-uniform weight putting 100% mass on member 0 matches member 0 with zero epistemic variance
    ens_check.set_member_weights([1.0, 0.0, 0.0])
    _, mu_w0, _, _, vep_w0 = ens_check.predict_batch(xv, xu, rel, anc, use_amp=False)
    assert float(vep_w0.abs().max().item()) < 1e-6
    assert not torch.allclose(mu_w0, mu_unif, atol=1e-5)

    # End-to-end training with V-REx + Cosine head + wide delta_head + val-RMSE weighted ensemble
    rng = np.random.default_rng(42)
    ego_dim = 24

    def _make_replay(n: int) -> dict:
        xv_a = rng.normal(0.0, 1.0, size=(n, ego_dim)).astype(np.float32)
        xu_a = rng.normal(0.0, 1.0, size=(n, ego_dim)).astype(np.float32)
        o_a = rng.choice(np.array([-1, 0, 1], dtype=np.int64), size=n, p=[0.35, 0.30, 0.35])
        rel_a = np.zeros(n, dtype=np.int64)
        anc_a = np.zeros(n, dtype=np.int64)
        src_a = rng.choice(np.array([100, 101, 102], dtype=np.int64), size=n)
        delta_a = (0.4 * o_a.astype(np.float32) * (0.5 + np.tanh(xv_a[:, 0]))).astype(np.float32)
        xv_full_a = xv_a + 0.15 * o_a[:, None].astype(np.float32)
        return {
            "cls_src": src_a,
            "cls_xv": xv_a,
            "cls_xu": xu_a,
            "cls_rel": rel_a,
            "cls_anc": anc_a,
            "cls_outcome": o_a,
            "tr_src": src_a,
            "tr_xv": xv_a,
            "tr_xv_full": xv_full_a,
            "tr_xu": xu_a,
            "tr_rel": rel_a,
            "tr_anc": anc_a,
            "tr_outcome": o_a,
            "tr_delta_eta": delta_a,
        }

    tr_d, va_d, cal_d = _make_replay(160), _make_replay(48), _make_replay(48)
    cfg = {
        "lr": 0.004,
        "weight_decay": 0.001,
        "epochs": 15,
        "polish_epochs": 5,
        "ens_epochs": 20,
        "ens_batch_size": 32,
        "ens_eval_every": 5,
        "ens_early_stopping_patience": 10,
        "lambda_delta": 6.0,
        "lambda_nll": 0.75,
        "lambda_ce": 1.5,
        "lambda_var": 0.5,
        "outcome_label_smoothing": 0.02,
        "tissue_context_dropout": 0.0,
        "vrex_outcome_weight": 1.5,
        "faithful_heteroscedastic": True,
        "calibrate_delta_scale": True,
        "weighted_ensemble_members": True,
        "use_amp": False,
    }
    det_m = CEFWWorldModel(
        ego_dim=ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4,
        use_cosine_outcome_head=True, wide_delta_head=True,
    )
    det_m, det_logs = train_cefw_world_model(det_m, tr_d, va_d, cfg, torch.device("cpu"), cal_data=cal_d)
    assert np.isfinite(det_logs["delta_rmse"])

    ens_m = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim, num_members=3, embed_dim=16, hidden_dim=32, num_rel_types=4,
        use_cosine_outcome_head=True, wide_delta_head=True,
    )
    ens_m, audit = train_cefw_ensemble(
        ens_m, tr_d, va_d, cfg, torch.device("cpu"), base_seed=42, beta_nll=0.3, cal_data=cal_d
    )
    assert ens_m.member_weights is not None
    assert float(np.sum(ens_m.member_weights)) == pytest.approx(1.0, abs=1e-5)
    assert len(audit["member_val_rmse"]) == 3
    # Lowest val_rmse member must receive highest weight
    assert int(np.argmin(audit["member_val_rmse"])) == int(np.argmax(ens_m.member_weights))


# ---------------------------------------------------------------------------
# 4. Feature-skip ChannelDecoupledSignedHGT, weighted EnsembleBaseScorer & v8 YAML
# ---------------------------------------------------------------------------


def test_feature_skip_hgt_parity_weighted_ensemble_and_v8_yaml_contract():
    rng = np.random.default_rng(99)
    num_genes = 64
    num_tissues = 6
    num_nodes = num_genes + num_tissues
    feat_dim = 20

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

    # 1) Exact structural-cache counterfactual parity for ChannelDecoupledSignedHGT(use_feature_skip=True)
    torch.manual_seed(99)
    m_skip = ChannelDecoupledSignedHGT(
        in_dim=feat_dim, hidden_dim=32, num_heads=4, num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES, dropout=0.25, use_feature_skip=True,
    )
    m_skip.eval()
    ego = EgoSubgraphCache(
        num_nodes=num_nodes,
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_anc,
        edges=edges,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
    )
    extra_pos = [(num_genes, REL_GENE_TISSUE, 0, 1.0, 1.2)] * 3
    extra_neg = [(num_genes, REL_GENE_TISSUE, 0, -1.0, 1.2)] * 3
    d_fast = exact_counterfactual_logit_shifts(
        m_skip, ego, [0, 1, 2], extra_edges=extra_pos, device=torch.device("cpu"), use_amp=False
    )
    # Direct full-graph logit difference on perturbed edges must match fast structural-cache shift
    base_l, _ = predict_logits(m_skip, node_features, node_type, edges, np.array([0, 1, 2]), torch.device("cpu"), use_amp=False)
    for idx_i, g_id in enumerate([0, 1, 2]):
        pert_edges = EdgeArray(
            src=np.append(edges.src, num_genes),
            dst=np.append(edges.dst, g_id),
            rel_type=np.append(edges.rel_type, REL_GENE_TISSUE),
            ancestry=np.append(edges.ancestry, 0),
            sign=np.append(edges.sign, np.float32(1.0)),
            beta=np.append(edges.beta, np.float32(1.2)),
        )
        pert_l, _ = predict_logits(m_skip, node_features, node_type, pert_edges, np.array([g_id]), torch.device("cpu"), use_amp=False)
        assert d_fast[idx_i] == pytest.approx(float(pert_l[0] - base_l[idx_i]), abs=1e-4)

    # 2) Bagged + val-AUROC-weighted EnsembleBaseScorer end-to-end
    tr_fit = np.arange(0, 44, dtype=np.int64)
    tr_val = np.arange(44, 64, dtype=np.int64)
    cfg = {
        "lr": 0.002,
        "weight_decay": 0.02,
        "epochs": 10,
        "batch_size": 16,
        "warmup_epochs": 2,
        "drop_edge_rate": 0.15,
        "feature_dropout": 0.15,
        "label_smoothing": 0.05,
        "auc_loss_weight": 0.35,
        "ema_decay": 0.90,
        "early_stopping_patience": 6,
        "selection_metric": "val_auroc_bce",
        "num_ensemble_members": 3,
        "ensemble_bootstrap_frac": 0.85,
        "val_auroc_weighted_ensemble": True,
        "use_amp": False,
    }
    ens_scorer, metrics = train_base_scorer(
        m_skip, node_features, node_type, edges, tr_fit, tr_val, labels, cfg, torch.device("cpu")
    )
    assert isinstance(ens_scorer, EnsembleBaseScorer)
    assert ens_scorer.member_weights is not None
    assert all(getattr(m, "use_feature_skip", False) for m in ens_scorer.members)
    assert float(ens_scorer.member_weights.sum().item()) == pytest.approx(1.0, abs=1e-5)
    assert len(metrics["member_weights"]) == 3

    # Exact weighted counterfactual logit-shift parity & flip-witness sensitivity
    d_ens_pos = exact_counterfactual_logit_shifts(
        ens_scorer, ego, [0, 1, 2], extra_edges=extra_pos, device=torch.device("cpu"), use_amp=False
    )
    d_ens_neg = exact_counterfactual_logit_shifts(
        ens_scorer, ego, [0, 1, 2], extra_edges=extra_neg, device=torch.device("cpu"), use_amp=False
    )
    assert float(np.max(np.abs(d_ens_pos - d_ens_neg))) > 1e-3
    w_np = ens_scorer.member_weights.cpu().numpy()
    manual_pos = sum(
        w_np[i] * exact_counterfactual_logit_shifts(
            m, ego, [0, 1, 2], extra_edges=extra_pos, device=torch.device("cpu"), use_amp=False
        )
        for i, m in enumerate(ens_scorer.members)
    )
    np.testing.assert_allclose(d_ens_pos, manual_pos, atol=1e-5)

    # 3) v8 canonical_locked.yaml contract
    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))
    assert ycfg["base_scorer"]["use_feature_skip"] is True
    assert ycfg["base_scorer"]["num_ensemble_members"] >= 3
    assert ycfg["base_scorer"]["epochs"] == 35
    assert ycfg["base_scorer"]["early_stopping_patience"] == 9
    assert ycfg["base_scorer"]["ensemble_bootstrap_frac"] == pytest.approx(0.85)
    assert ycfg["base_scorer"]["val_auroc_weighted_ensemble"] is True
    assert ycfg["world_model"]["tissue_context_dropout"] == pytest.approx(0.0)
    assert ycfg["world_model"]["vrex_outcome_weight"] > 0.0
    assert ycfg["world_model"]["use_cosine_outcome_head"] is True
    assert ycfg["world_model"]["loto_group_dro_eta"] == pytest.approx(0.0)  # v18 uses median fold_agg
    assert ycfg["world_model"]["wide_delta_head"] is True
    assert ycfg["world_model"]["lambda_delta"] >= 6.0
    assert ycfg["world_model"]["weighted_ensemble_members"] is True
    assert ycfg["conformal"]["alpha"] == pytest.approx(0.10)
    assert ycfg["conformal"]["use_mondrian_tv"] is True
    assert ycfg["conformal"]["pac_delta"] == pytest.approx(0.012)
