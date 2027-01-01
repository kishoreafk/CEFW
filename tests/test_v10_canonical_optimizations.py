"""Tests for v10 peer-reviewed zero-leakage canonical optimizations:
1. GBDTSIGNScorer exact O(1)-hop counterfactual parity (< 1e-4), bit-identical zero-leakage isolation
   under cal_genes/cand_genes mutation, and 3-way simplex-constrained EnsembleBaseScorer integration.
2. Tissue-embedding dropout (outcome_zu_dropout) & inter-tissue manifold mixup (outcome_zu_mixup_alpha)
   strictly inside outcome_head during training (eval deterministic, delta_head untouched, vmap-safe).
3. Ridge-regularized affine delta_scale / delta_bias calibration strictly on val_data (NULL stays 0.0).
4. canonical_locked.yaml v10 contract (reverted v9 world-model flags + v10 runtime & accuracy settings).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch
from torch.func import functional_call, stack_module_state, vmap
import yaml

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import (
    EdgeArray,
    NODE_DISEASE,
    NODE_GENE,
    NODE_TISSUE,
    REL_GENE_DISEASE,
    REL_GENE_GENE,
    REL_GENE_TISSUE,
)
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    EnsembleBaseScorer,
    GBDTSIGNScorer,
    _fit_auroc_blend_weights_simplex,
    build_full_graph_tensors,
    exact_counterfactual_logit_shifts,
    filter_inductive_edges,
    predict_logits,
    train_base_scorer,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWWorldModel,
    _fit_ridge_affine_delta_calibration,
    _perturb_outcome_zu,
    train_cefw_ensemble,
    train_cefw_world_model,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_graph(seed: int = 101, n_genes: int = 90, n_tissues: int = 4, feat_dim: int = 10):
    rng = np.random.default_rng(seed)
    n_total = n_genes + n_tissues + 1
    x = rng.normal(0.0, 1.0, size=(n_total, feat_dim)).astype(np.float32)
    node_type = np.zeros(n_total, dtype=np.int64)
    node_type[:n_genes] = NODE_GENE
    node_type[n_genes : n_genes + n_tissues] = NODE_TISSUE
    node_type[-1] = NODE_DISEASE

    n_struct = 240
    s_src = rng.integers(0, n_genes, size=n_struct, dtype=np.int64)
    s_dst = rng.integers(0, n_genes, size=n_struct, dtype=np.int64)
    mask_ns = s_src != s_dst
    s_src, s_dst = s_src[mask_ns], s_dst[mask_ns]
    s_rel = np.full(len(s_src), REL_GENE_GENE, dtype=np.int64)
    s_anc = np.zeros(len(s_src), dtype=np.int64)
    s_sign = np.ones(len(s_src), dtype=np.float32)
    s_beta = rng.uniform(0.1, 0.6, size=len(s_src)).astype(np.float32)

    n_causal = 140
    c_src = rng.integers(n_genes, n_total, size=n_causal, dtype=np.int64)
    c_dst = rng.integers(0, n_genes, size=n_causal, dtype=np.int64)
    c_rel = np.where(c_src == n_total - 1, REL_GENE_DISEASE, REL_GENE_TISSUE).astype(np.int64)
    c_anc = rng.integers(0, 2, size=n_causal, dtype=np.int64)
    c_sign = rng.choice([-1.0, 1.0], size=n_causal).astype(np.float32)
    c_beta = rng.uniform(0.2, 0.9, size=n_causal).astype(np.float32)

    edges = EdgeArray(
        src=np.concatenate([s_src, c_src]),
        dst=np.concatenate([s_dst, c_dst]),
        rel_type=np.concatenate([s_rel, c_rel]),
        ancestry=np.concatenate([s_anc, c_anc]),
        sign=np.concatenate([s_sign, c_sign]),
        beta=np.concatenate([s_beta, c_beta]),
    )
    logits_true = (
        1.1 * x[:n_genes, 0]
        - 0.9 * x[:n_genes, 1]
        + 0.7 * (x[:n_genes, 2] > 0).astype(np.float32)
        + rng.normal(0.0, 0.35, size=n_genes)
    )
    labels = np.zeros(n_total, dtype=np.float32)
    labels[:n_genes] = (logits_true > np.median(logits_true)).astype(np.float32)
    return x, node_type, edges, labels, n_genes, n_tissues


def _make_synthetic_replay_dataset(
    seed: int = 19, n: int = 120, ego_dim: int = 24, n_tissues: int = 4, dst_offset: int = 0
) -> dict:
    rng = np.random.default_rng(seed)
    x_v = rng.normal(0.0, 1.0, size=(n, ego_dim)).astype(np.float32)
    x_u = rng.normal(0.0, 1.0, size=(n, ego_dim)).astype(np.float32)
    src_nodes = rng.integers(1000, 1000 + n_tissues, size=n, dtype=np.int64)
    dst_nodes = rng.integers(dst_offset, dst_offset + 60, size=n, dtype=np.int64)
    rel_type = rng.choice([REL_GENE_TISSUE, REL_GENE_DISEASE], size=n).astype(np.int64)
    ancestry = rng.integers(0, 2, size=n, dtype=np.int64)
    lin_out = 0.6 * x_v[:, 0] - 0.5 * x_u[:, 1]
    outcome = np.where(lin_out > 0.35, 1, np.where(lin_out < -0.35, -1, 0)).astype(np.int64)
    delta = (
        0.18 * x_v[:, 0]
        - 0.12 * x_u[:, 0]
        + 0.10 * (outcome == 1).astype(np.float32)
        - 0.10 * (outcome == -1).astype(np.float32)
        + 0.04 * (outcome != 0).astype(np.float32)
        + rng.normal(0.0, 0.02, size=n)
    ).astype(np.float32)
    delta = np.where(outcome == 0, 0.0, delta).astype(np.float32)
    x_v_full = (x_v + 0.05 * delta[:, None]).astype(np.float32)
    return {
        "cls_xv": x_v,
        "cls_xu": x_u,
        "cls_rel": rel_type,
        "cls_anc": ancestry,
        "cls_outcome": outcome,
        "cls_src": src_nodes,
        "cls_dst": dst_nodes,
        "tr_xv": x_v,
        "tr_xv_full": x_v_full,
        "tr_xu": x_u,
        "tr_rel": rel_type,
        "tr_anc": ancestry,
        "tr_outcome": outcome,
        "tr_delta_eta": delta,
        "tr_src": src_nodes,
        "tr_dst": dst_nodes,
    }


def test_gbdt_sign_scorer_counterfactual_parity_zero_leakage_and_3way_ensemble():
    """Verify GBDTSIGNScorer O(1)-hop parity (<1e-4), bit-identical zero-leakage, and 3-way ensemble."""
    x, node_type, edges, labels, n_genes, n_tissues = _make_synthetic_graph(seed=109, n_genes=90, n_tissues=4, feat_dim=10)
    device = torch.device("cpu")
    tr_genes = np.arange(0, 48, dtype=np.int64)
    va_genes = np.arange(48, 66, dtype=np.int64)
    cal_cand_genes = np.arange(66, n_genes, dtype=np.int64)

    ego = EgoSubgraphCache(
        num_nodes=len(node_type),
        node_features=x,
        node_type=node_type,
        node_ancestry=np.zeros(len(node_type), dtype=np.int64),
        edges=edges,
        num_rel_types=4,
    )

    # 1. Standalone GBDTSIGNScorer fit + exact O(1)-hop counterfactual parity (< 1e-4)
    tr_edges = filter_inductive_edges(edges, node_type, tr_genes)
    va_edges = filter_inductive_edges(edges, node_type, np.union1d(tr_genes, va_genes))
    g_tr = build_full_graph_tensors(x, node_type, tr_edges, device)
    g_va = build_full_graph_tensors(x, node_type, va_edges, device)

    gbdt_m = GBDTSIGNScorer(in_dim=x.shape[1], hidden_dim=32, num_rel_types=4, num_ancestries=2).to(device)
    tr_f = gbdt_m.precompute_graph_features(
        g_tr["x"], g_tr["node_type"], g_tr["edge_src"], g_tr["edge_dst"],
        g_tr["edge_rel"], g_tr["edge_anc"], g_tr["edge_sign"], g_tr["edge_beta"],
    )
    va_f = gbdt_m.precompute_graph_features(
        g_va["x"], g_va["node_type"], g_va["edge_src"], g_va["edge_dst"],
        g_va["edge_rel"], g_va["edge_anc"], g_va["edge_sign"], g_va["edge_beta"],
    )
    gbdt_info, va_logits = gbdt_m.fit_from_precomputed(tr_f, tr_genes, labels, val_feats=va_f, val_genes=va_genes, seed=42)
    gbdt_m.freeze()
    assert va_logits is not None and va_logits.shape == (len(va_genes),)
    assert np.isfinite(va_logits).all()
    assert 0.0 <= gbdt_info["gbdt_lin_alpha"] <= 1.0

    dst_nodes = [0, 1, 2, 3, 4]
    t0 = n_genes
    extra_edges = [
        (t0, REL_GENE_TISSUE, 0, 1.0, 0.75),
        (t0 + 1, REL_GENE_TISSUE, 1, -1.0, 0.60),
        (n_genes + n_tissues, REL_GENE_DISEASE, 0, 1.0, 0.85),
        None,
        (t0, REL_GENE_TISSUE, 0, -1.0, 0.50),
    ]
    fast_shifts = exact_counterfactual_logit_shifts(
        gbdt_m, ego, dst_nodes, extra_edges=extra_edges, device=device, use_amp=False
    )
    base_logits, _ = predict_logits(gbdt_m, x, node_type, edges, np.asarray(dst_nodes, dtype=np.int64), device, use_amp=False)
    for i, (dst_v, ex) in enumerate(zip(dst_nodes, extra_edges)):
        if ex is None:
            assert float(fast_shifts[i]) == pytest.approx(0.0, abs=1e-6)
        else:
            src_u, rel_r, anc_a, sgn, bta = ex
            pert_edges = EdgeArray(
                src=np.append(edges.src, src_u),
                dst=np.append(edges.dst, dst_v),
                rel_type=np.append(edges.rel_type, rel_r),
                ancestry=np.append(edges.ancestry, anc_a),
                sign=np.append(edges.sign, sgn),
                beta=np.append(edges.beta, bta),
            )
            pert_logits, _ = predict_logits(gbdt_m, x, node_type, pert_edges, np.asarray([dst_v], dtype=np.int64), device, use_amp=False)
            exact_diff = float(pert_logits[0] - base_logits[i])
            assert float(fast_shifts[i]) == pytest.approx(exact_diff, abs=1e-4)

    # 2. 3-way simplex blend helper picks optimal convex combination on tr_val
    rng = np.random.default_rng(7)
    y_bin = rng.integers(0, 2, size=100).astype(np.float64)
    l_good = np.where(y_bin > 0.5, 1.5, -1.5) + rng.normal(0.0, 0.4, size=100)
    l_bad = rng.normal(0.0, 1.0, size=100)
    l_mid = 0.5 * l_good + rng.normal(0.0, 0.8, size=100)
    w3 = _fit_auroc_blend_weights_simplex([l_bad, l_mid, l_good], y_bin, grid_steps=20)
    assert w3.shape == (3,)
    assert np.all(w3 >= -1e-9)
    assert float(w3.sum()) == pytest.approx(1.0, abs=1e-6)
    assert w3[2] > w3[0]

    # 3. 3-way HGT + SIGN-MLP + GBDTSIGNScorer EnsembleBaseScorer integration & exact weighted parity
    cfg = {
        "hidden_dim": 32,
        "num_heads": 2,
        "dropout": 0.2,
        "feature_dropout": 0.1,
        "lr": 0.005,
        "weight_decay": 0.01,
        "epochs": 6,
        "batch_size": 32,
        "early_stopping_patience": 4,
        "selection_metric": "val_auroc_bce",
        "use_feature_skip": True,
        "num_ensemble_members": 2,
        "ensemble_bootstrap_frac": 0.85,
        "val_auroc_weighted_ensemble": True,
        "use_sign_mlp_ensemble": True,
        "sign_mlp_num_members": 2,
        "sign_mlp_epochs": 6,
        "sign_mlp_lr": 0.005,
        "sign_mlp_weight_decay": 0.02,
        "sign_mlp_dropout": 0.2,
        "use_gbdt_sign_scorer": True,
        "use_amp": False,
    }
    torch.manual_seed(123)
    hgt_a = ChannelDecoupledSignedHGT(in_dim=x.shape[1], hidden_dim=32, num_heads=2, use_feature_skip=True)
    ens_a, metrics_a = train_base_scorer(hgt_a, x, node_type, edges, tr_genes, va_genes, labels, cfg, device)
    assert isinstance(ens_a, EnsembleBaseScorer)
    assert metrics_a["num_hgt_members"] == 2
    assert metrics_a["num_sign_members"] == 2
    assert metrics_a["num_gbdt_members"] == 1
    assert metrics_a["num_ensemble_members"] == 5
    assert isinstance(ens_a.members[-1], GBDTSIGNScorer)
    assert sum(metrics_a["member_weights"]) == pytest.approx(1.0, abs=1e-3)
    assert (
        metrics_a["hgt_blend_weight"] + metrics_a["sign_blend_weight"] + metrics_a["gbdt_blend_weight"]
    ) == pytest.approx(1.0, abs=1e-3)

    d_ens = exact_counterfactual_logit_shifts(ens_a, ego, dst_nodes, extra_edges=extra_edges, device=device, use_amp=False)
    w_np = ens_a.member_weights.cpu().numpy()
    manual_d = sum(
        w_np[i] * exact_counterfactual_logit_shifts(m, ego, dst_nodes, extra_edges=extra_edges, device=device, use_amp=False)
        for i, m in enumerate(ens_a.members)
    )
    np.testing.assert_allclose(d_ens, manual_d, atol=1e-5)

    # 4. Strict zero-leakage isolation: mutating cal/cand features & labels produces bit-identical model & weights
    x_pert = x.copy()
    x_pert[cal_cand_genes] = -777.0
    labels_pert = labels.copy()
    labels_pert[cal_cand_genes] = 1.0 - labels_pert[cal_cand_genes]

    torch.manual_seed(123)
    hgt_b = ChannelDecoupledSignedHGT(in_dim=x.shape[1], hidden_dim=32, num_heads=2, use_feature_skip=True)
    ens_b, metrics_b = train_base_scorer(hgt_b, x_pert, node_type, edges, tr_genes, va_genes, labels_pert, cfg, device)
    assert metrics_b["member_weights"] == metrics_a["member_weights"]
    assert metrics_b["gbdt_blend_weight"] == metrics_a["gbdt_blend_weight"]
    assert metrics_b["gbdt_lin_alpha"] == metrics_a["gbdt_lin_alpha"]

    logits_va_a, _ = predict_logits(ens_a, x, node_type, va_edges, va_genes, device, use_amp=False)
    logits_va_b, _ = predict_logits(ens_b, x, node_type, va_edges, va_genes, device, use_amp=False)
    np.testing.assert_array_equal(logits_va_a, logits_va_b)


def test_outcome_zu_dropout_and_mixup_isolated_to_outcome_head_training_and_vmap_safe():
    """Verify outcome_zu_dropout & outcome_zu_mixup_alpha affect outcome_head only during training,
    keep eval deterministic, leave delta_head untouched, and are 100% vmap-safe."""
    torch.manual_seed(41)
    wm = CEFWWorldModel(
        ego_dim=16,
        embed_dim=32,
        hidden_dim=64,
        num_rel_types=4,
        dropout=0.0,  # disable MLP dropout so only z_u perturbation causes stochasticity
        use_cosine_outcome_head=True,
        wide_delta_head=True,
        outcome_zu_dropout=0.35,
        outcome_zu_mixup_alpha=0.30,
    )
    z_v = torch.randn(16, 32)
    z_u = torch.randn(16, 32)
    rel = torch.full((16,), REL_GENE_TISSUE, dtype=torch.long)
    anc = torch.zeros(16, dtype=torch.long)
    out = torch.full((16,), 2, dtype=torch.long)

    # 1. Eval mode is 100% deterministic
    wm.eval()
    l_eval_1 = wm.predict_outcome_logits(z_v, z_u, rel, anc)
    l_eval_2 = wm.predict_outcome_logits(z_v, z_u, rel, anc)
    torch.testing.assert_close(l_eval_1, l_eval_2)

    # 2. Train mode perturbs outcome_head logits stochastically, while delta_head/rollout stays untouched
    wm.train()
    torch.manual_seed(1)
    l_tr_1 = wm.predict_outcome_logits(z_v, z_u, rel, anc)
    torch.manual_seed(2)
    l_tr_2 = wm.predict_outcome_logits(z_v, z_u, rel, anc)
    assert not torch.allclose(l_tr_1, l_tr_2)

    # rollout / delta_head must be completely deterministic when dropout=0.0 (never sees z_u perturbation!)
    torch.manual_seed(1)
    zp_1, d_1 = wm.rollout(z_v, z_u, rel, anc, out)
    torch.manual_seed(2)
    zp_2, d_2 = wm.rollout(z_v, z_u, rel, anc, out)
    torch.testing.assert_close(zp_1, zp_2)
    torch.testing.assert_close(d_1, d_2)

    # 3. Direct vmap safety of _perturb_outcome_zu
    z_batched = torch.randn(3, 16, 32, requires_grad=True)
    z_pert = vmap(lambda z: _perturb_outcome_zu(z, 0.35, 0.30, training=True), randomness="different")(z_batched)
    assert z_pert.shape == (3, 16, 32)
    assert not torch.allclose(z_pert[0], z_pert[1])
    z_pert.sum().backward()
    assert z_batched.grad is not None and torch.isfinite(z_batched.grad).all()

    # 4. End-to-end training of deterministic & vmap probabilistic ensemble with outcome_zu_dropout/mixup
    tr = _make_synthetic_replay_dataset(seed=61, n=96, ego_dim=16, dst_offset=0)
    va = _make_synthetic_replay_dataset(seed=62, n=40, ego_dim=16, dst_offset=100)
    wm_cfg = {
        "lr": 0.003,
        "weight_decay": 1e-3,
        "epochs": 6,
        "ens_epochs": 6,
        "ens_eval_every": 3,
        "batch_size": 32,
        "ens_batch_size": 32,
        "wide_delta_head": True,
        "use_cosine_outcome_head": True,
        "vrex_outcome_weight": 2.5,
        "outcome_zu_dropout": 0.35,
        "outcome_zu_mixup_alpha": 0.30,
        "use_amp": False,
    }
    det_m = CEFWWorldModel(
        ego_dim=16, embed_dim=32, hidden_dim=64, num_rel_types=4,
        use_cosine_outcome_head=True, wide_delta_head=True,
        outcome_zu_dropout=0.35, outcome_zu_mixup_alpha=0.30,
    )
    _, det_val = train_cefw_world_model(det_m, tr, va, wm_cfg, torch.device("cpu"))
    assert np.isfinite(det_val["delta_rmse"])

    ens_m = CEFWProbabilisticEnsemble(
        ego_dim=16, num_members=3, embed_dim=32, hidden_dim=64, num_rel_types=4,
        use_cosine_outcome_head=True, wide_delta_head=True,
        outcome_zu_dropout=0.35, outcome_zu_mixup_alpha=0.30,
    )
    ens_m, ens_val = train_cefw_ensemble(ens_m, tr, va, wm_cfg, torch.device("cpu"), base_seed=42)
    assert np.isfinite(ens_val["delta_rmse"])


def test_ridge_affine_delta_calibration_on_val_data_and_null_invariance():
    """Verify ridge-regularized affine calibration (a * mu + b) shrinks toward (1, 0), removes bias,
    is strictly fit on val_data, and keeps NULL outcome shift identically 0.0."""
    rng = np.random.default_rng(77)
    mu_raw = rng.normal(0.0, 0.25, size=200)
    # True target has scale 1.25 and systematic offset +0.08
    y_true = 1.25 * mu_raw + 0.08 + rng.normal(0.0, 0.02, size=200)

    a_hat, b_hat = _fit_ridge_affine_delta_calibration(mu_raw, y_true, ridge_a=1e-2, ridge_b=1e-2)
    assert 0.75 <= a_hat <= 1.60
    assert -0.25 <= b_hat <= 0.25
    assert a_hat > 1.10
    assert b_hat > 0.05
    rmse_before = float(np.sqrt(np.mean((mu_raw - y_true) ** 2)))
    rmse_after = float(np.sqrt(np.mean((a_hat * mu_raw + b_hat - y_true) ** 2)))
    assert rmse_after < rmse_before * 0.4

    # When predictions are already unbiased, stays near (1.0, 0.0)
    a_id, b_id = _fit_ridge_affine_delta_calibration(mu_raw, mu_raw)
    assert a_id == pytest.approx(1.0, abs=1e-6)
    assert b_id == pytest.approx(0.0, abs=1e-6)

    # Verify NULL outcome (col 1) remains identically 0.0 even when delta_bias != 0.0
    ens = CEFWProbabilisticEnsemble(ego_dim=16, num_members=2, embed_dim=32, hidden_dim=64, num_rel_types=4)
    ens.eval()
    xv = torch.randn(10, 16)
    xu = torch.randn(10, 16)
    rel = torch.full((10,), REL_GENE_TISSUE, dtype=torch.long)
    anc = torch.zeros(10, dtype=torch.long)
    _, mu_base, _, _, _ = ens.predict_batch(xv, xu, rel, anc, use_amp=False)
    ens.delta_scale = 1.2
    ens.delta_bias = 0.07
    _, mu_cal, _, _, _ = ens.predict_batch(xv, xu, rel, anc, use_amp=False)
    torch.testing.assert_close(mu_cal[:, 1], torch.zeros_like(mu_cal[:, 1]))
    torch.testing.assert_close(mu_cal[:, 0], mu_base[:, 0] * 1.2 + 0.07, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mu_cal[:, 2], mu_base[:, 2] * 1.2 + 0.07, atol=1e-5, rtol=1e-5)

    # End-to-end train_cefw_ensemble logs both delta_scale and delta_bias strictly from val_data
    tr = _make_synthetic_replay_dataset(seed=81, n=96, ego_dim=16, dst_offset=0)
    va = _make_synthetic_replay_dataset(seed=82, n=48, ego_dim=16, dst_offset=100)
    cal = _make_synthetic_replay_dataset(seed=83, n=40, ego_dim=16, dst_offset=200)
    cal_mut = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cal.items()}
    cal_mut["tr_delta_eta"] = cal_mut["tr_delta_eta"] + 50.0  # mutate cal_data only

    cfg = {
        "lr": 0.003,
        "weight_decay": 1e-3,
        "ens_epochs": 6,
        "ens_eval_every": 3,
        "ens_batch_size": 32,
        "calibrate_delta_scale": True,
        "weighted_ensemble_members": True,
        "use_amp": False,
    }
    torch.manual_seed(9)
    ens_a = CEFWProbabilisticEnsemble(ego_dim=16, num_members=2, embed_dim=32, hidden_dim=64, num_rel_types=4)
    ens_a, audit_a = train_cefw_ensemble(ens_a, tr, va, cfg, torch.device("cpu"), base_seed=42, cal_data=cal)

    torch.manual_seed(9)
    ens_b = CEFWProbabilisticEnsemble(ego_dim=16, num_members=2, embed_dim=32, hidden_dim=64, num_rel_types=4)
    ens_b, audit_b = train_cefw_ensemble(ens_b, tr, va, cfg, torch.device("cpu"), base_seed=42, cal_data=cal_mut)

    assert "delta_scale" in audit_a and "delta_bias" in audit_a
    assert audit_a["delta_scale"] == audit_b["delta_scale"]
    assert audit_a["delta_bias"] == audit_b["delta_bias"]


def test_v10_canonical_locked_yaml_contract():
    """Verify v10 canonical_locked.yaml settings."""
    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))
    # Reverted regressing v9 world-model flags
    assert ycfg["world_model"]["delta_raw_feature_skip"] is False
    assert ycfg["world_model"]["wm_ema_decay"] == pytest.approx(0.0)
    assert ycfg["world_model"]["tissue_balanced_outcome_ce"] is False
    assert ycfg["world_model"]["tissue_cal_reg_weight"] == pytest.approx(0.0)
    assert ycfg["world_model"]["tissue_coral_weight"] == pytest.approx(0.0)
    # Preserved v8/v9 wins
    assert ycfg["base_scorer"]["num_ensemble_members"] == 3
    assert ycfg["base_scorer"]["use_sign_mlp_ensemble"] is True
    assert ycfg["base_scorer"]["sign_mlp_num_members"] == 3
    assert ycfg["world_model"]["wide_delta_head"] is True
    assert ycfg["world_model"]["weighted_ensemble_members"] is True
    assert ycfg["world_model"]["faithful_heteroscedastic"] is True
    assert ycfg["world_model"]["beta_nll"] == pytest.approx(0.3)
    assert ycfg["world_model"]["use_cosine_outcome_head"] is True
    assert ycfg["world_model"]["calibrate_delta_scale"] is True
    # New v10 optimizations (v12 uses causal-invariant StructuralGBDTScorer)
    assert ycfg["base_scorer"]["use_gbdt_sign_scorer"] is False
    assert ycfg["base_scorer"]["use_smooth_linear_sign_scorer"] is False
    assert ycfg["base_scorer"]["use_structural_gbdt_scorer"] is True
    assert ycfg["world_model"]["outcome_zu_dropout"] == pytest.approx(0.35)
    assert ycfg["world_model"]["outcome_zu_mixup_alpha"] == pytest.approx(0.30)
    assert ycfg["world_model"]["vrex_outcome_weight"] == pytest.approx(2.5)
    assert ycfg["world_model"]["lambda_delta"] == pytest.approx(8.0)
    assert ycfg["world_model"]["ens_epochs"] == 50  # v15 runtime budget
    assert ycfg["world_model"]["ens_early_stopping_patience"] == 15
    assert ycfg["world_model"]["loto_epochs"] == 20
    assert ycfg["world_model"]["epochs"] == 30  # v22 trimmed det baseline 40 -> 30
    assert ycfg["jepa_baseline"]["epochs"] == 35  # peer-review remediation restored matched budget
