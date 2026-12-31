"""Tests for v9 peer-reviewed zero-leakage canonical optimizations:
1. Tissue-balanced outcome CE, CLOvE multi-domain calibration regularization, and Deep CORAL alignment.
2. Direct projected raw feature skip into delta_head (preserving in_features == 176), EMA weight averaging,
   and simplex-constrained NNLS convex stacking.
3. Heterogeneous HGT + SIGN Multi-Hop Tabular Residual MLP ensemble with exact O(1)-hop structural-cache
   counterfactual parity and strict tr_fit/tr_val inductive isolation.
4. canonical_locked.yaml v9 contract and dead counterfactual call removal in run_canonical_locked.py.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch
import yaml

from cefw_act.acquisition.witness_policy import score_cefw_act_queries, score_ecsc_queries
from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import (
    EdgeArray,
    NODE_DISEASE,
    NODE_GENE,
    NODE_TISSUE,
    QueryPoolMetadata,
    REL_GENE_DISEASE,
    REL_GENE_GENE,
    REL_GENE_TISSUE,
)
from cefw_act.models.base_scorer import (
    ChannelDecoupledSignedHGT,
    EnsembleBaseScorer,
    SIGNMultiHopScorer,
    exact_counterfactual_logit_shifts,
    predict_logits,
    train_base_scorer,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWWorldModel,
    _compute_tissue_sample_weights,
    _fit_convex_stacking_weights,
    _tissue_cal_reg_penalty,
    _tissue_coral_penalty,
    train_cefw_ensemble,
    train_cefw_world_model,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_replay_dataset(
    seed: int = 17, n: int = 120, ego_dim: int = 24, n_tissues: int = 4, dst_offset: int = 0
) -> dict:
    rng = np.random.default_rng(seed)
    x_v = rng.normal(0.0, 1.0, size=(n, ego_dim)).astype(np.float32)
    x_u = rng.normal(0.0, 1.0, size=(n, ego_dim)).astype(np.float32)
    # Imbalanced tissue counts to exercise tissue-balanced CE, CLOvE, and Deep CORAL
    probs_t = np.array([0.55, 0.25, 0.12, 0.08][:n_tissues], dtype=np.float64)
    probs_t /= probs_t.sum()
    src_nodes = rng.choice(np.arange(1000, 1000 + n_tissues, dtype=np.int64), size=n, p=probs_t)
    dst_nodes = rng.integers(dst_offset, dst_offset + 60, size=n, dtype=np.int64)
    rel_type = rng.choice([REL_GENE_TISSUE, REL_GENE_DISEASE], size=n).astype(np.int64)
    ancestry = rng.integers(0, 2, size=n, dtype=np.int64)
    # Outcome in {-1, 0, +1}
    lin_out = 0.6 * x_v[:, 0] - 0.5 * x_u[:, 1] + 0.3 * (src_nodes - 1001.5)
    outcome = np.where(lin_out > 0.4, 1, np.where(lin_out < -0.4, -1, 0)).astype(np.int64)
    # Delta depends strongly on raw features (x_v, x_u)
    delta = (
        0.15 * x_v[:, 0] - 0.12 * x_u[:, 0] + 0.08 * (outcome == 1).astype(np.float32)
        - 0.08 * (outcome == -1).astype(np.float32)
        + rng.normal(0.0, 0.02, size=n)
    ).astype(np.float32)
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


def _make_synthetic_graph(seed: int = 23, n_genes: int = 80, n_tissues: int = 4, feat_dim: int = 10):
    rng = np.random.default_rng(seed)
    n_total = n_genes + n_tissues + 1  # genes + tissues + 1 disease node
    x = rng.normal(0.0, 1.0, size=(n_total, feat_dim)).astype(np.float32)
    node_type = np.zeros(n_total, dtype=np.int64)
    node_type[:n_genes] = NODE_GENE
    node_type[n_genes : n_genes + n_tissues] = NODE_TISSUE
    node_type[-1] = NODE_DISEASE

    # Structural gene-gene edges
    n_struct = 220
    s_src = rng.integers(0, n_genes, size=n_struct, dtype=np.int64)
    s_dst = rng.integers(0, n_genes, size=n_struct, dtype=np.int64)
    mask_ns = s_src != s_dst
    s_src, s_dst = s_src[mask_ns], s_dst[mask_ns]
    s_rel = np.full(len(s_src), REL_GENE_GENE, dtype=np.int64)
    s_anc = np.zeros(len(s_src), dtype=np.int64)
    s_sign = np.ones(len(s_src), dtype=np.float32)
    s_beta = rng.uniform(0.1, 0.6, size=len(s_src)).astype(np.float32)

    # Causal tissue->gene and disease->gene edges
    n_causal = 120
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
    # Labels correlated with x[:, 0] + 1-hop structural neighbors
    logits_true = 1.2 * x[:n_genes, 0] - 0.8 * x[:n_genes, 1] + rng.normal(0.0, 0.4, size=n_genes)
    labels = np.zeros(n_total, dtype=np.float32)
    labels[:n_genes] = (logits_true > np.median(logits_true)).astype(np.float32)
    return x, node_type, edges, labels, n_genes, n_tissues


def test_tissue_balanced_ce_clove_and_coral_vmap_safe():
    """Verify tissue-balanced CE weights, CLOvE calibration penalty, and Deep CORAL penalty."""
    # 1. Tissue sample weights: rare tissue gets higher weight, mean == 1.0
    t_ids_imb = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.long)
    w = _compute_tissue_sample_weights(t_ids_imb, num_tissues=2)
    assert w is not None and w.shape == (8,)
    assert float(w.mean().item()) == pytest.approx(1.0, abs=1e-5)
    assert float(w[6].item()) > float(w[0].item())

    # Single-tissue edge case returns None
    assert _compute_tissue_sample_weights(torch.zeros(6, dtype=torch.long), num_tissues=1) is None

    # 2. CLOvE penalty: 0 when calibrated, > 0 when miscalibrated, vmap-safe + differentiable
    # Class 1 is NULL; classes 0 and 2 are non-null (p_nn = p0 + p2, y_nn = (cls_y != 1))
    t_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    out_y = torch.tensor([1, 1, 0, 2, 1, 1, 0, 2], dtype=torch.long)
    # Logits giving p_nn = p0 + p2 == 0.5 exactly: [-ln(2), 0, -ln(2)] -> exp = [0.5, 1.0, 0.5]
    cal_logits = torch.tensor([[-np.log(2.0), 0.0, -np.log(2.0)]] * 8, dtype=torch.float32, requires_grad=True)
    pen_zero = _tissue_cal_reg_penalty(cal_logits, out_y, t_ids, num_tissues=2, min_per_tissue=2)
    assert float(pen_zero.item()) == pytest.approx(0.0, abs=1e-6)

    # Miscalibrated logits: tissue 0 overconfident non-null, tissue 1 overconfident NULL
    bad_logits = torch.tensor(
        [[2.0, -3.0, 2.0]] * 4 + [[-2.0, 3.0, -2.0]] * 4,
        dtype=torch.float32,
        requires_grad=True,
    )
    pen_pos = _tissue_cal_reg_penalty(bad_logits, out_y, t_ids, num_tissues=2, min_per_tissue=2)
    assert float(pen_pos.item()) > 0.1
    pen_pos.backward()
    assert bad_logits.grad is not None and torch.isfinite(bad_logits.grad).all()

    # vmap safety for CLOvE
    batched_logits = torch.stack([cal_logits.detach(), bad_logits.detach()], dim=0)
    vmapped_clove = torch.func.vmap(
        lambda lg: _tissue_cal_reg_penalty(lg, out_y, t_ids, num_tissues=2, min_per_tissue=2)
    )(batched_logits)
    assert vmapped_clove.shape == (2,)
    assert float(vmapped_clove[0].item()) == pytest.approx(0.0, abs=1e-6)
    assert float(vmapped_clove[1].item()) > 0.1

    # 3. Deep CORAL penalty: 0 when identical across tissues, > 0 when shifted, vmap-safe + differentiable
    torch.manual_seed(7)
    base_h = torch.randn(4, 16)
    same_h = torch.cat([base_h, base_h], dim=0).requires_grad_(True)
    coral_zero = _tissue_coral_penalty(same_h, t_ids, num_tissues=2, min_per_tissue=3)
    assert float(coral_zero.item()) == pytest.approx(0.0, abs=1e-6)

    shift_h = torch.cat([base_h, base_h * 2.5 + 1.5], dim=0).requires_grad_(True)
    coral_pos = _tissue_coral_penalty(shift_h, t_ids, num_tissues=2, min_per_tissue=3)
    assert float(coral_pos.item()) > 0.05
    coral_pos.backward()
    assert shift_h.grad is not None and torch.isfinite(shift_h.grad).all()

    batched_h = torch.stack([same_h.detach(), shift_h.detach()], dim=0)
    vmapped_coral = torch.func.vmap(
        lambda hh: _tissue_coral_penalty(hh, t_ids, num_tissues=2, min_per_tissue=3)
    )(batched_h)
    assert vmapped_coral.shape == (2,)
    assert float(vmapped_coral[0].item()) == pytest.approx(0.0, abs=1e-6)
    assert float(vmapped_coral[1].item()) > 0.05


def test_delta_raw_feature_skip_ema_and_convex_stacking():
    """Verify delta_raw_feature_skip preserves in_features==176, EMA training, and NNLS convex stacking."""
    tr = _make_synthetic_replay_dataset(seed=31, n=120, ego_dim=24, dst_offset=0)
    va = _make_synthetic_replay_dataset(seed=32, n=48, ego_dim=24, dst_offset=100)
    cal = _make_synthetic_replay_dataset(seed=33, n=40, ego_dim=24, dst_offset=200)
    device = torch.device("cpu")

    # 1. Architectural invariant: delta_head[0].in_features == 176 even with delta_raw_feature_skip=True
    wm = CEFWWorldModel(ego_dim=24, embed_dim=64, hidden_dim=128, wide_delta_head=True, delta_raw_feature_skip=True)
    assert wm.delta_head[0].in_features == 176
    assert wm.delta_raw_skip is not None

    # Backward compatibility with x_v=None, x_u=None
    z_v = torch.randn(8, 64)
    z_u = torch.randn(8, 64)
    rel = torch.full((8,), REL_GENE_TISSUE, dtype=torch.long)
    anc = torch.zeros(8, dtype=torch.long)
    out = torch.full((8,), 2, dtype=torch.long)  # class 2 = positive non-null
    _, d_no_skip = wm.rollout(z_v, z_u, rel, anc, out)
    assert d_no_skip.shape == (8,) and torch.isfinite(d_no_skip).all()

    # Active gradient flow through delta_raw_skip when x_v/x_u are passed
    xv_t = torch.randn(8, 24)
    xu_t = torch.randn(8, 24)
    _, d_with_skip = wm.rollout(z_v, z_u, rel, anc, out, x_v=xv_t, x_u=xu_t)
    d_with_skip.sum().backward()
    skip_grad_norm = sum(float(p.grad.abs().sum().item()) for p in wm.delta_raw_skip.parameters() if p.grad is not None)
    assert skip_grad_norm > 0.0

    # 2. Deterministic & Ensemble training with v9 flags (tissue-balanced CE, CLOvE, CORAL, skip, EMA, NNLS)
    wm_cfg = {
        "lr": 0.003,
        "weight_decay": 1e-3,
        "epochs": 8,
        "ens_epochs": 8,
        "ens_eval_every": 4,
        "batch_size": 32,
        "ens_batch_size": 32,
        "wide_delta_head": True,
        "delta_raw_feature_skip": True,
        "wm_ema_decay": 0.92,
        "weighted_ensemble_members": True,
        "use_cosine_outcome_head": True,
        "vrex_outcome_weight": 1.0,
        "tissue_balanced_outcome_ce": True,
        "tissue_cal_reg_weight": 2.0,
        "tissue_coral_weight": 0.25,
        "use_amp": False,
    }
    det_wm = CEFWWorldModel(
        ego_dim=24, embed_dim=64, hidden_dim=128,
        use_cosine_outcome_head=True, wide_delta_head=True, delta_raw_feature_skip=True,
    )
    det_wm, det_val = train_cefw_world_model(det_wm, tr, va, wm_cfg, device, cal_data=cal)
    assert np.isfinite(det_val["delta_rmse"])

    ens_wm = CEFWProbabilisticEnsemble(
        ego_dim=24, num_members=3, embed_dim=64, hidden_dim=128,
        use_cosine_outcome_head=True, wide_delta_head=True, delta_raw_feature_skip=True,
    )
    assert all(m.delta_head[0].in_features == 176 for m in ens_wm.members)
    ens_wm, ens_val = train_cefw_ensemble(ens_wm, tr, va, wm_cfg, device, base_seed=42, cal_data=cal)
    assert np.isfinite(ens_val["delta_rmse"])
    assert "member_weights" in ens_val and len(ens_val["member_weights"]) == 3
    assert sum(ens_val["member_weights"]) == pytest.approx(1.0, abs=1e-3)

    # 3. Simplex-constrained NNLS convex stacking strictly beats individual complementary members
    rng = np.random.default_rng(101)
    y_true = rng.normal(0.0, 1.0, size=200)
    err = rng.normal(0.0, 0.5, size=200)
    # Member 0 and Member 1 have opposite errors; Member 2 is noisy
    member_preds = np.stack([
        y_true + err,
        y_true - err,
        y_true + rng.normal(0.0, 1.2, size=200),
    ], axis=0)
    w_nnls = _fit_convex_stacking_weights(member_preds, y_true)
    assert w_nnls.shape == (3,)
    assert np.all(w_nnls >= -1e-9)
    assert float(w_nnls.sum()) == pytest.approx(1.0, abs=1e-6)
    comb_pred = np.tensordot(w_nnls, member_preds, axes=([0], [0]))
    comb_rmse = float(np.sqrt(np.mean((comb_pred - y_true) ** 2)))
    best_indiv_rmse = min(float(np.sqrt(np.mean((member_preds[m] - y_true) ** 2))) for m in range(3))
    assert comb_rmse < best_indiv_rmse * 0.25  # Complementary errors nearly cancel out!

    # 4. Acquisition policies (score_cefw_act_queries & score_ecsc_queries) work with delta_raw_feature_skip=True
    x_g, nt_g, edges_g, _, n_genes, n_tissues = _make_synthetic_graph(seed=51, n_genes=30, n_tissues=3, feat_dim=6)
    node_anc_g = np.zeros(len(nt_g), dtype=np.int64)
    ego = EgoSubgraphCache(
        num_nodes=len(nt_g),
        node_features=x_g,
        node_type=nt_g,
        node_ancestry=node_anc_g,
        edges=edges_g,
        num_rel_types=4,
    )
    det_ego = CEFWWorldModel(ego_dim=ego.ego_dim, embed_dim=64, hidden_dim=128, delta_raw_feature_skip=True)
    ens_ego = CEFWProbabilisticEnsemble(ego_dim=ego.ego_dim, num_members=2, embed_dim=64, hidden_dim=128, delta_raw_feature_skip=True)
    queries = QueryPoolMetadata(
        query_id=np.arange(10, dtype=np.int64),
        src=np.full(10, n_genes, dtype=np.int64),
        dst=np.arange(10, dtype=np.int64),
        rel_type=np.full(10, REL_GENE_TISSUE, dtype=np.int64),
        ancestry=np.zeros(10, dtype=np.int64),
        prior_strength=np.ones(10, dtype=np.float32),
    )
    cand_genes = np.arange(10, dtype=np.int64)
    cand_logits = np.linspace(-1.0, 1.0, 10, dtype=np.float32)
    q_per_node = np.full(10, 0.2, dtype=np.float32)
    top_k_mask = np.ones(10, dtype=bool)
    sc_det, _ = score_cefw_act_queries(
        det_ego, ego, queries, cand_genes, cand_logits, q_per_node, top_k_mask, 0.2, device=device
    )
    sc_ens, _ = score_ecsc_queries(
        ens_ego, ego, queries, cand_genes, cand_logits, q_per_node, stability_top_k=5, device=device
    )
    assert sc_det.shape == (10,) and np.isfinite(sc_det).all()
    assert sc_ens.shape == (10,) and np.isfinite(sc_ens).all()


def test_sign_multihop_scorer_counterfactual_parity_and_inductive_isolation():
    """Verify SIGNMultiHopScorer exact structural-cache parity, hybrid ensemble, and strict tr_fit/tr_val isolation."""
    x, node_type, edges, labels, n_genes, n_tissues = _make_synthetic_graph(seed=73, n_genes=80, n_tissues=4, feat_dim=10)
    device = torch.device("cpu")
    ego = EgoSubgraphCache(
        num_nodes=len(node_type),
        node_features=x,
        node_type=node_type,
        node_ancestry=np.zeros(len(node_type), dtype=np.int64),
        edges=edges,
        num_rel_types=4,
    )

    # 1. Exact O(1)-hop structural-cache counterfactual parity for SIGNMultiHopScorer
    torch.manual_seed(11)
    sign_m = SIGNMultiHopScorer(in_dim=x.shape[1], hidden_dim=32, num_rel_types=4, num_ancestries=2, dropout=0.0).to(device)
    sign_m.freeze()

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
        sign_m, ego, dst_nodes, extra_edges=extra_edges, device=device, use_amp=False
    )
    base_logits, _ = predict_logits(sign_m, x, node_type, edges, np.asarray(dst_nodes, dtype=np.int64), device, use_amp=False)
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
            pert_logits, _ = predict_logits(sign_m, x, node_type, pert_edges, np.asarray([dst_v], dtype=np.int64), device, use_amp=False)
            exact_diff = float(pert_logits[0] - base_logits[i])
            assert float(fast_shifts[i]) == pytest.approx(exact_diff, abs=1e-4)

    # 2. Hybrid HGT + SIGN ensemble training & exact weighted counterfactual parity
    tr_genes = np.arange(0, 40, dtype=np.int64)
    va_genes = np.arange(40, 56, dtype=np.int64)
    cal_cand_genes = np.arange(56, n_genes, dtype=np.int64)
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
        "use_amp": False,
    }
    torch.manual_seed(99)
    hgt_a = ChannelDecoupledSignedHGT(in_dim=x.shape[1], hidden_dim=32, num_heads=2, use_feature_skip=True)
    ens_a, metrics_a = train_base_scorer(hgt_a, x, node_type, edges, tr_genes, va_genes, labels, cfg, device)
    assert isinstance(ens_a, EnsembleBaseScorer)
    assert metrics_a["num_hgt_members"] == 2
    assert metrics_a["num_sign_members"] == 2
    assert metrics_a["num_ensemble_members"] == 4
    assert 0.0 <= metrics_a["sign_blend_alpha"] <= 1.0
    assert sum(metrics_a["member_weights"]) == pytest.approx(1.0, abs=1e-3)

    # Exact weighted counterfactual parity across mixed HGT + SIGN members
    d_ens = exact_counterfactual_logit_shifts(ens_a, ego, dst_nodes, extra_edges=extra_edges, device=device, use_amp=False)
    w_np = ens_a.member_weights.cpu().numpy()
    manual_d = sum(
        w_np[i] * exact_counterfactual_logit_shifts(m, ego, dst_nodes, extra_edges=extra_edges, device=device, use_amp=False)
        for i, m in enumerate(ens_a.members)
    )
    np.testing.assert_allclose(d_ens, manual_d, atol=1e-5)

    # 3. Strict zero-leakage inductive isolation: perturbing cal/cand features & labels changes NOTHING
    x_pert = x.copy()
    x_pert[cal_cand_genes] = 999.0
    labels_pert = labels.copy()
    labels_pert[cal_cand_genes] = 1.0 - labels_pert[cal_cand_genes]

    torch.manual_seed(99)
    hgt_b = ChannelDecoupledSignedHGT(in_dim=x.shape[1], hidden_dim=32, num_heads=2, use_feature_skip=True)
    ens_b, metrics_b = train_base_scorer(hgt_b, x_pert, node_type, edges, tr_genes, va_genes, labels_pert, cfg, device)
    assert metrics_b["sign_blend_alpha"] == metrics_a["sign_blend_alpha"]
    assert metrics_b["member_weights"] == metrics_a["member_weights"]
    for ma, mb in zip(ens_a.members, ens_b.members):
        for (ka, va_p), (kb, vb_p) in zip(ma.state_dict().items(), mb.state_dict().items()):
            assert ka == kb
            torch.testing.assert_close(va_p, vb_p)


def test_v9_canonical_locked_yaml_contract():
    """Verify canonical_locked.yaml retains v9 hybrid HGT+SIGN-MLP + NNLS stacking and dead call removal."""
    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))
    assert ycfg["base_scorer"]["num_ensemble_members"] == 3
    assert ycfg["base_scorer"]["use_sign_mlp_ensemble"] is True
    assert ycfg["base_scorer"]["sign_mlp_num_members"] == 3
    assert ycfg["base_scorer"]["sign_mlp_epochs"] == 40
    # v10 reverted regressing v9 world-model flags to opt-in off while preserving NNLS stacking
    assert ycfg["world_model"]["tissue_balanced_outcome_ce"] is False
    assert ycfg["world_model"]["tissue_cal_reg_weight"] == pytest.approx(0.0)
    assert ycfg["world_model"]["tissue_coral_weight"] == pytest.approx(0.0)
    assert ycfg["world_model"]["delta_raw_feature_skip"] is False
    assert ycfg["world_model"]["wm_ema_decay"] == pytest.approx(0.0)
    assert ycfg["world_model"]["weighted_ensemble_members"] is True

    # Ensure dead duplicate exact_counterfactual_logit_shifts call before `if log_surr_corr:` is removed
    src_text = (ROOT / "cefw_act/scripts/run_canonical_locked.py").read_text(encoding="utf-8")
    assert src_text.count("exact_counterfactual_logit_shifts(") == 1
