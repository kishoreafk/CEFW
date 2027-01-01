"""Tests for v11 peer-reviewed zero-leakage canonical optimizations:
1. SmoothLinearSIGNScorer GPU-native nn.Linear exact O(1)-hop counterfactual parity (< 1e-4),
   bit-identical zero-leakage isolation under cal_genes/cand_genes mutation, and 3-way
   EnsembleBaseScorer integration with per-family tr_val temperature calibration.
2. Factorized tissue-invariant non-null outcome head (decoupled_nonnull_outcome_head=True):
   exact probability factorization (softmax(logits)[:, 1] == sigmoid(-logit_nn)), vmap safety,
   exact invariance of p_nn to high-dim b_prod perturbations, deterministic eval, and end-to-end
   world-model / ensemble / LOTO fold training.
3. canonical_locked.yaml v11 contract.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    SmoothLinearSIGNScorer,
    _fit_binary_logit_temperature,
    build_full_graph_tensors,
    exact_counterfactual_logit_shifts,
    filter_inductive_edges,
    predict_logits,
    train_base_scorer,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWWorldModel,
    train_cefw_ensemble,
    train_cefw_world_model,
)
from cefw_act.models.loto_calibration import _train_loto_fold_ensemble_vmap

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_graph(seed: int = 211, n_genes: int = 90, n_tissues: int = 4, feat_dim: int = 10):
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
        + 0.7 * x[:n_genes, 2]
        + rng.normal(0.0, 0.35, size=n_genes)
    )
    labels = np.zeros(n_total, dtype=np.float32)
    labels[:n_genes] = (logits_true > np.median(logits_true)).astype(np.float32)
    return x, node_type, edges, labels, n_genes, n_tissues


def _make_synthetic_replay_dataset(
    seed: int = 31, n: int = 120, ego_dim: int = 24, n_tissues: int = 4, dst_offset: int = 0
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


def test_smooth_linear_sign_scorer_parity_zero_leakage_and_temp_calibrated_3way_ensemble():
    """Verify SmoothLinearSIGNScorer native nn.Linear O(1)-hop parity (<1e-4),
    bit-identical zero-leakage isolation, and 3-way EnsembleBaseScorer with family temperatures."""
    x, node_type, edges, labels, n_genes, n_tissues = _make_synthetic_graph(
        seed=211, n_genes=90, n_tissues=4, feat_dim=10
    )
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

    # 1. Standalone SmoothLinearSIGNScorer fit + native nn.Linear + exact O(1)-hop parity (< 1e-4)
    tr_edges = filter_inductive_edges(edges, node_type, tr_genes)
    va_edges = filter_inductive_edges(edges, node_type, np.union1d(tr_genes, va_genes))
    g_tr = build_full_graph_tensors(x, node_type, tr_edges, device)
    g_va = build_full_graph_tensors(x, node_type, va_edges, device)

    smooth_m = SmoothLinearSIGNScorer(
        in_dim=x.shape[1], hidden_dim=32, num_rel_types=4, num_ancestries=2
    ).to(device)
    assert isinstance(smooth_m.linear, nn.Linear)
    assert smooth_m.linear.in_features == 5 * x.shape[1] + 6 + 4 + 4 * 2
    assert smooth_m.linear.out_features == 1

    tr_f = smooth_m.precompute_graph_features(
        g_tr["x"], g_tr["node_type"], g_tr["edge_src"], g_tr["edge_dst"],
        g_tr["edge_rel"], g_tr["edge_anc"], g_tr["edge_sign"], g_tr["edge_beta"],
    )
    va_f = smooth_m.precompute_graph_features(
        g_va["x"], g_va["node_type"], g_va["edge_src"], g_va["edge_dst"],
        g_va["edge_rel"], g_va["edge_anc"], g_va["edge_sign"], g_va["edge_beta"],
    )
    smooth_info, va_logits = smooth_m.fit_from_precomputed(
        tr_f, tr_genes, labels, val_feats=va_f, val_genes=va_genes, seed=42
    )
    smooth_m.freeze()
    assert va_logits is not None and va_logits.shape == (len(va_genes),)
    assert np.isfinite(va_logits).all()
    assert sum(smooth_info["c_weights"]) == pytest.approx(1.0, abs=1e-3)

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
        smooth_m, ego, dst_nodes, extra_edges=extra_edges, device=device, use_amp=False
    )
    base_logits, _ = predict_logits(
        smooth_m, x, node_type, edges, np.asarray(dst_nodes, dtype=np.int64), device, use_amp=False
    )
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
            pert_logits, _ = predict_logits(
                smooth_m, x, node_type, pert_edges, np.asarray([dst_v], dtype=np.int64), device, use_amp=False
            )
            exact_diff = float(pert_logits[0] - base_logits[i])
            assert float(fast_shifts[i]) == pytest.approx(exact_diff, abs=1e-4)

    # 2. Direct binary logit temperature calibration sanity check
    rng = np.random.default_rng(17)
    z_true = rng.normal(0.0, 1.2, size=300)
    p_true = 1.0 / (1.0 + np.exp(-z_true))
    y_sim = (rng.uniform(size=300) < p_true).astype(np.float64)
    z_overconf = 3.0 * z_true
    t_hat = _fit_binary_logit_temperature(z_overconf, y_sim, t_min=0.5, t_max=4.0)
    assert 1.5 <= t_hat <= 4.0

    # 3. 3-way HGT + SIGN-MLP + SmoothLinearSIGN EnsembleBaseScorer with calibrate_family_temperatures=True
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
        "use_gbdt_sign_scorer": False,
        "use_smooth_linear_sign_scorer": True,
        "calibrate_family_temperatures": True,
        "use_amp": False,
    }
    torch.manual_seed(123)
    hgt_a = ChannelDecoupledSignedHGT(in_dim=x.shape[1], hidden_dim=32, num_heads=2, use_feature_skip=True)
    ens_a, metrics_a = train_base_scorer(hgt_a, x, node_type, edges, tr_genes, va_genes, labels, cfg, device)
    assert isinstance(ens_a, EnsembleBaseScorer)
    assert metrics_a["num_hgt_members"] == 2
    assert metrics_a["num_sign_members"] == 2
    assert metrics_a["num_gbdt_members"] == 0
    assert metrics_a["num_smooth_linear_members"] == 1
    assert metrics_a["num_ensemble_members"] == 5
    assert isinstance(ens_a.members[-1], SmoothLinearSIGNScorer)
    assert ens_a.member_logit_scales is not None
    assert "family_temperatures" in metrics_a
    for fam_name in ("hgt", "sign", "smooth_linear"):
        assert fam_name in metrics_a["family_temperatures"]
        assert 0.5 <= metrics_a["family_temperatures"][fam_name] <= 4.0
    assert sum(metrics_a["member_weights"]) == pytest.approx(1.0, abs=1e-3)
    assert (
        metrics_a["hgt_blend_weight"]
        + metrics_a["sign_blend_weight"]
        + metrics_a["smooth_linear_blend_weight"]
    ) == pytest.approx(1.0, abs=1e-3)

    # Exact weighted + temperature-scaled counterfactual parity on 3-way ensemble
    d_ens = exact_counterfactual_logit_shifts(
        ens_a, ego, dst_nodes, extra_edges=extra_edges, device=device, use_amp=False
    )
    w_np = ens_a.member_weights.cpu().numpy()
    s_np = ens_a.member_logit_scales.cpu().numpy()
    manual_d = sum(
        (w_np[i] * s_np[i])
        * exact_counterfactual_logit_shifts(m, ego, dst_nodes, extra_edges=extra_edges, device=device, use_amp=False)
        for i, m in enumerate(ens_a.members)
    )
    np.testing.assert_allclose(d_ens, manual_d, atol=1e-5)

    # Also verify exact match against finite difference of predict_logits on the ensemble
    ens_base, _ = predict_logits(
        ens_a, x, node_type, edges, np.asarray(dst_nodes, dtype=np.int64), device, use_amp=False
    )
    for i, (dst_v, ex) in enumerate(zip(dst_nodes, extra_edges)):
        if ex is not None:
            src_u, rel_r, anc_a, sgn, bta = ex
            pert_edges = EdgeArray(
                src=np.append(edges.src, src_u),
                dst=np.append(edges.dst, dst_v),
                rel_type=np.append(edges.rel_type, rel_r),
                ancestry=np.append(edges.ancestry, anc_a),
                sign=np.append(edges.sign, sgn),
                beta=np.append(edges.beta, bta),
            )
            ens_pert, _ = predict_logits(
                ens_a, x, node_type, pert_edges, np.asarray([dst_v], dtype=np.int64), device, use_amp=False
            )
            assert float(d_ens[i]) == pytest.approx(float(ens_pert[0] - ens_base[i]), abs=1e-4)

    # 4. Strict zero-leakage isolation: mutating cal/cand features & labels gives bit-identical model & temps
    x_pert = x.copy()
    x_pert[cal_cand_genes] = -888.0
    labels_pert = labels.copy()
    labels_pert[cal_cand_genes] = 1.0 - labels_pert[cal_cand_genes]

    torch.manual_seed(123)
    hgt_b = ChannelDecoupledSignedHGT(in_dim=x.shape[1], hidden_dim=32, num_heads=2, use_feature_skip=True)
    ens_b, metrics_b = train_base_scorer(hgt_b, x_pert, node_type, edges, tr_genes, va_genes, labels_pert, cfg, device)
    assert metrics_b["member_weights"] == metrics_a["member_weights"]
    assert metrics_b["smooth_linear_blend_weight"] == metrics_a["smooth_linear_blend_weight"]
    assert metrics_b["family_temperatures"] == metrics_a["family_temperatures"]

    logits_va_a, _ = predict_logits(ens_a, x, node_type, va_edges, va_genes, device, use_amp=False)
    logits_va_b, _ = predict_logits(ens_b, x, node_type, va_edges, va_genes, device, use_amp=False)
    np.testing.assert_array_equal(logits_va_a, logits_va_b)


def test_decoupled_nonnull_outcome_head_factorization_invariance_vmap_and_training():
    """Verify decoupled_nonnull_outcome_head=True exact probability factorization,
    exact p_nn invariance to b_prod perturbations, vmap safety, deterministic eval,
    and end-to-end world-model / ensemble / LOTO fold training."""
    torch.manual_seed(53)
    wm = CEFWWorldModel(
        ego_dim=16,
        embed_dim=32,
        hidden_dim=64,
        num_rel_types=4,
        dropout=0.0,
        use_cosine_outcome_head=True,
        wide_delta_head=True,
        outcome_zu_dropout=0.35,
        outcome_zu_mixup_alpha=0.30,
        decoupled_nonnull_outcome_head=True,
    )
    assert wm.decoupled_nonnull_outcome_head is True
    assert wm.outcome_head is None
    assert wm.nonnull_head is not None and wm.nonnull_s_norm is not None and wm.sign_head is not None

    z_v = torch.randn(16, 32)
    z_u = torch.randn(16, 32)
    rel = torch.full((16,), REL_GENE_TISSUE, dtype=torch.long)
    anc = torch.zeros(16, dtype=torch.long)
    out = torch.full((16,), 2, dtype=torch.long)

    # 1. Eval determinism & exact probability factorization:
    #    softmax(logits)[:, 1] == sigmoid(-logit_nn)
    wm.eval()
    logits_1 = wm.predict_outcome_logits(z_v, z_u, rel, anc)
    logits_2 = wm.predict_outcome_logits(z_v, z_u, rel, anc)
    torch.testing.assert_close(logits_1, logits_2)

    b_prod, s_feats = wm._compat_features(z_v, z_u, rel, anc)
    r_e = wm.rel_emb(rel)
    a_e = wm.anc_emb(anc)
    nn_feat = torch.cat([z_v, r_e, a_e, wm.nonnull_s_norm(s_feats)], dim=-1)
    logit_nn = wm.nonnull_head(nn_feat).squeeze(-1)
    sign_feat = torch.cat([b_prod, b_prod.abs(), s_feats, r_e, a_e, z_v], dim=-1)
    logit_sign = wm.sign_head(sign_feat).squeeze(-1)

    probs = F.softmax(logits_1, dim=-1)
    torch.testing.assert_close(probs[:, 1], torch.sigmoid(-logit_nn), atol=1e-6, rtol=1e-6)
    p_nn = 1.0 - probs[:, 1]
    torch.testing.assert_close(p_nn, torch.sigmoid(logit_nn), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        probs[:, 2] / (probs[:, 0] + probs[:, 2]).clamp(min=1e-8),
        torch.sigmoid(logit_sign),
        atol=1e-5,
        rtol=1e-5,
    )

    # 2. Exact invariance of p_nn (and null logit) to arbitrary high-dim b_prod perturbations
    b_prod_ood = b_prod + 50.0 * torch.randn_like(b_prod)
    logits_orig = wm.predict_outcome_logits(z_v, z_u, rel, anc, compat_feats=(b_prod, s_feats))
    logits_ood = wm.predict_outcome_logits(z_v, z_u, rel, anc, compat_feats=(b_prod_ood, s_feats))
    probs_orig = F.softmax(logits_orig, dim=-1)
    probs_ood = F.softmax(logits_ood, dim=-1)
    torch.testing.assert_close(logits_orig[:, 1], logits_ood[:, 1], atol=0.0, rtol=0.0)
    torch.testing.assert_close(1.0 - probs_orig[:, 1], 1.0 - probs_ood[:, 1], atol=1e-6, rtol=0.0)
    # Sign probabilities MUST still respond to b_prod
    assert not torch.allclose(logits_orig[:, 2] - logits_orig[:, 0], logits_ood[:, 2] - logits_ood[:, 0])

    # 3. predict_outcome_logits_with_hidden matches predict_outcome_logits
    logits_wh, h_penult = wm.predict_outcome_logits_with_hidden(z_v, z_u, rel, anc)
    torch.testing.assert_close(logits_wh, logits_1)
    assert h_penult.shape == (16, 32)

    # 4. delta_head / rollout untouched by z_u perturbation
    wm.train()
    torch.manual_seed(1)
    zp_1, d_1 = wm.rollout(z_v, z_u, rel, anc, out)
    torch.manual_seed(2)
    zp_2, d_2 = wm.rollout(z_v, z_u, rel, anc, out)
    torch.testing.assert_close(zp_1, zp_2)
    torch.testing.assert_close(d_1, d_2)

    # 5. torch.func.vmap compatibility across M ensemble members (forward + backward)
    ens_m = CEFWProbabilisticEnsemble(
        ego_dim=16,
        num_members=3,
        embed_dim=32,
        hidden_dim=64,
        num_rel_types=4,
        use_cosine_outcome_head=True,
        wide_delta_head=True,
        outcome_zu_dropout=0.35,
        outcome_zu_mixup_alpha=0.30,
        decoupled_nonnull_outcome_head=True,
    )
    ens_m.eval()
    xv_in = torch.randn(12, 16)
    xu_in = torch.randn(12, 16)
    rel_in = torch.full((12,), REL_GENE_TISSUE, dtype=torch.long)
    anc_in = torch.zeros(12, dtype=torch.long)
    logits_m = ens_m.predict_outcome_logits_members(xv_in, xu_in, rel_in, anc_in, use_amp=False)
    assert logits_m.shape == (3, 12, 3)
    assert torch.isfinite(logits_m).all()

    raw_params, raw_buffers = stack_module_state(ens_m.members)
    params = {k: nn.Parameter(v.detach().clone()) for k, v in raw_params.items()}
    buffers = {k: v.detach().clone() for k, v in raw_buffers.items()}
    template = ens_m.members[0]
    template.train()

    def _vmap_logits(p, b):
        return functional_call(template, (p, b), (xv_in, xu_in, rel_in, anc_in), {"_mode": "outcome_logits_raw"})

    vm_out = vmap(_vmap_logits, in_dims=(0, 0), randomness="different")(params, buffers)
    assert vm_out.shape == (3, 12, 3)
    vm_out.sum().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
    template.eval()

    # 6. End-to-end training of deterministic WM, vmap ensemble, and LOTO fold vmap ensemble
    tr = _make_synthetic_replay_dataset(seed=71, n=96, ego_dim=16, dst_offset=0)
    va = _make_synthetic_replay_dataset(seed=72, n=40, ego_dim=16, dst_offset=100)
    wm_cfg = {
        "lr": 0.003,
        "weight_decay": 1e-3,
        "epochs": 6,
        "polish_epochs": 4,
        "ens_epochs": 6,
        "ens_eval_every": 3,
        "batch_size": 32,
        "ens_batch_size": 32,
        "wide_delta_head": True,
        "use_cosine_outcome_head": True,
        "decoupled_nonnull_outcome_head": True,
        "vrex_outcome_weight": 2.5,
        "outcome_zu_dropout": 0.35,
        "outcome_zu_mixup_alpha": 0.30,
        "use_amp": False,
    }
    det_m = CEFWWorldModel(
        ego_dim=16,
        embed_dim=32,
        hidden_dim=64,
        num_rel_types=4,
        use_cosine_outcome_head=True,
        wide_delta_head=True,
        outcome_zu_dropout=0.35,
        outcome_zu_mixup_alpha=0.30,
        decoupled_nonnull_outcome_head=True,
    )
    _, det_val = train_cefw_world_model(det_m, tr, va, wm_cfg, torch.device("cpu"))
    assert np.isfinite(det_val["delta_rmse"])

    ens_m, ens_val = train_cefw_ensemble(ens_m, tr, va, wm_cfg, torch.device("cpu"), base_seed=42)
    assert np.isfinite(ens_val["delta_rmse"])

    fold_ens = CEFWProbabilisticEnsemble(
        ego_dim=16,
        num_members=2,
        embed_dim=32,
        hidden_dim=64,
        num_rel_types=4,
        use_cosine_outcome_head=True,
        wide_delta_head=True,
        outcome_zu_dropout=0.35,
        outcome_zu_mixup_alpha=0.30,
        decoupled_nonnull_outcome_head=True,
    )
    fold_ens = _train_loto_fold_ensemble_vmap(
        fold_ens=fold_ens,
        fold_train=tr,
        fold_inner_val=va,
        fold_cfg=wm_cfg,
        device=torch.device("cpu"),
        fold_seed=101,
        beta_nll=0.3,
        obs_r=np.ones(4, dtype=bool),
        obs_a=np.ones(2, dtype=bool),
    )
    fold_logits = fold_ens.predict_outcome_logits_members(xv_in, xu_in, rel_in, anc_in, use_amp=False)
    assert fold_logits.shape == (2, 12, 3) and torch.isfinite(fold_logits).all()


def test_v11_canonical_locked_yaml_contract():
    """Verify canonical_locked.yaml v11 settings."""
    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))
    # Base scorer settings (v12 replaces SmoothLinearSIGNScorer with causal-invariant StructuralGBDTScorer)
    bs = ycfg["base_scorer"]
    assert bs["num_ensemble_members"] == 3
    assert bs["use_sign_mlp_ensemble"] is True
    assert bs["sign_mlp_num_members"] == 3
    assert bs["use_gbdt_sign_scorer"] is False
    assert bs["use_smooth_linear_sign_scorer"] is False
    assert bs["use_structural_gbdt_scorer"] is True
    assert bs["calibrate_family_temperatures"] is True

    # World model v11 settings: decoupled non-null outcome head + runtime tuning + preserved wins
    wm = ycfg["world_model"]
    assert wm["decoupled_nonnull_outcome_head"] is True
    assert wm["use_cosine_outcome_head"] is True
    assert wm["vrex_outcome_weight"] == pytest.approx(2.5)
    assert wm["outcome_zu_dropout"] == pytest.approx(0.35)
    assert wm["outcome_zu_mixup_alpha"] == pytest.approx(0.30)
    assert wm["wide_delta_head"] is True
    assert wm["weighted_ensemble_members"] is True
    assert wm["faithful_heteroscedastic"] is True
    assert wm["beta_nll"] == pytest.approx(0.3)
    assert wm["calibrate_delta_scale"] is True
    assert wm["lambda_delta"] == pytest.approx(8.0)
    assert wm["loto_group_dro_eta"] == pytest.approx(0.0)  # v18 uses median fold_agg
    assert wm["ens_epochs"] == 50  # v15 runtime budget
    assert wm["ens_early_stopping_patience"] == 15
