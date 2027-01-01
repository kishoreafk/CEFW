"""Tests for v12 peer-reviewed zero-leakage canonical optimizations:
1. Causal-invariant StructuralGBDTScorer:
   - Strictly fits on tr_genes using ONLY structural SIGN features [x0, h1_mean, h1_max, h2_mean]
     (bit-identical zero-leakage isolation under cal_genes/cand_genes mutation, and zero dependence
     on causal edges).
   - Matches forward_subgraph vs compute_full_structural_cache + forward_causal_from_struct_cache
     within < 1e-5.
   - Returns exact 0.0 in exact_counterfactual_logit_shifts for causal edits (both standalone and
     inside 3-way EnsembleBaseScorer with HGT + SIGN-MLP), while falling back to exact
     forward_subgraph diff for structural edits.
   - Integrates cleanly with train_base_scorer 3-way simplex blending and calibrate_family_temperatures.
2. Strictly tissue-free nonnull_head (nonnull_head_tissue_free=True):
   - Exact zero sensitivity (max |p_nn(z_u1) - p_nn(z_u2)| < 1e-6) to changing tissue embedding z_u
     (proving 100% invariance to unseen U_0 tissues), while sign_head remains sensitive to z_u.
   - Exact probability factorization and vmap ensemble forward matching member-by-member forward
     (both forward and backward).
   - End-to-end deterministic WM (including outcome-head polish), ensemble, and LOTO fold training.
3. canonical_locked.yaml v12 contract (use_structural_gbdt_scorer, nonnull_head_tissue_free, pac_delta=0.015).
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
    StructuralGBDTScorer,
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


def _make_synthetic_graph(seed: int = 212, n_genes: int = 90, n_tissues: int = 4, feat_dim: int = 10):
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
    seed: int = 32, n: int = 120, ego_dim: int = 24, n_tissues: int = 4, dst_offset: int = 0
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


def test_structural_gbdt_scorer_zero_leakage_cache_parity_and_exact_zero_causal_shifts():
    """Verify StructuralGBDTScorer zero-leakage fit, O(1) structural cache parity (<1e-5),
    exact 0.0 causal counterfactual shifts (standalone + 3-way ensemble), and structural edit fallback."""
    x, node_type, edges, labels, n_genes, n_tissues = _make_synthetic_graph(
        seed=212, n_genes=90, n_tissues=4, feat_dim=10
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

    # 1. Standalone StructuralGBDTScorer fit + structural-only feature matrix
    tr_edges = filter_inductive_edges(edges, node_type, tr_genes)
    va_edges = filter_inductive_edges(edges, node_type, np.union1d(tr_genes, va_genes))
    g_tr = build_full_graph_tensors(x, node_type, tr_edges, device)
    g_va = build_full_graph_tensors(x, node_type, va_edges, device)
    g_full = build_full_graph_tensors(x, node_type, edges, device)

    scorer = StructuralGBDTScorer(
        in_dim=x.shape[1], hidden_dim=32, num_rel_types=4, num_ancestries=2
    ).to(device)
    tr_f = scorer.precompute_graph_features(
        g_tr["x"], g_tr["node_type"], g_tr["edge_src"], g_tr["edge_dst"],
        g_tr["edge_rel"], g_tr["edge_anc"], g_tr["edge_sign"], g_tr["edge_beta"],
    )
    va_f = scorer.precompute_graph_features(
        g_va["x"], g_va["node_type"], g_va["edge_src"], g_va["edge_dst"],
        g_va["edge_rel"], g_va["edge_anc"], g_va["edge_sign"], g_va["edge_beta"],
    )
    # Must ONLY contain structural keys (no causal keys)
    assert set(tr_f.keys()) == {"x0", "h_struct_raw", "node_type"}

    info, va_logits = scorer.fit_from_precomputed(
        tr_f, tr_genes, labels, val_feats=va_f, val_genes=va_genes, seed=42
    )
    scorer.freeze()
    assert va_logits is not None and va_logits.shape == (len(va_genes),)
    assert np.isfinite(va_logits).all()
    assert info["hgb_blend_weight"] in (0.0, 0.25, 0.5, 0.75, 1.0)

    # 2. Exact parity: forward_subgraph vs compute_full_structural_cache + forward_causal_from_struct_cache (< 1e-5)
    dst_nodes = [0, 1, 2, 3, 4, 15, 30]
    center_t = torch.tensor(dst_nodes, dtype=torch.long, device=device)
    sub_logits, sub_h = scorer.forward_subgraph(
        g_full["x"], g_full["node_type"], g_full["edge_src"], g_full["edge_dst"],
        g_full["edge_rel"], g_full["edge_anc"], g_full["edge_sign"], g_full["edge_beta"],
        center_idx=center_t,
    )
    assert sub_h.shape == (len(dst_nodes), 32)

    h0, h_struct = scorer.compute_full_structural_cache(
        g_full["x"], g_full["node_type"], g_full["edge_src"], g_full["edge_dst"],
        g_full["edge_rel"], g_full["edge_anc"], g_full["edge_sign"], g_full["edge_beta"],
    )
    assert h_struct.shape == (len(node_type),)
    empty_i = torch.zeros(0, dtype=torch.long, device=device)
    empty_f = torch.zeros(0, dtype=torch.float32, device=device)
    cached_logits = scorer.forward_causal_from_struct_cache(
        h0, h_struct, g_full["node_type"], center_t,
        empty_i, empty_i, empty_i, empty_i, empty_f, empty_f,
    )
    torch.testing.assert_close(cached_logits, sub_logits, atol=1e-5, rtol=1e-5)

    # 3. Exact 0.0 counterfactual shift for ALL causal edits (standalone)
    t0 = n_genes
    causal_edits = [
        (t0, REL_GENE_TISSUE, 0, 1.0, 0.75),
        (t0 + 1, REL_GENE_TISSUE, 1, -1.0, 0.60),
        (n_genes + n_tissues, REL_GENE_DISEASE, 0, 1.0, 0.85),
        None,
        (t0, REL_GENE_TISSUE, 0, -1.0, 0.50),
        (t0 + 2, REL_GENE_TISSUE, 1, 1.0, 0.90),
        (n_genes + n_tissues, REL_GENE_DISEASE, 0, -1.0, 0.40),
    ]
    causal_shifts = exact_counterfactual_logit_shifts(
        scorer, ego, dst_nodes, extra_edges=causal_edits, device=device, use_amp=False
    )
    np.testing.assert_array_equal(causal_shifts, np.zeros(len(dst_nodes), dtype=np.float32))

    # Also verify exact finite-difference via predict_logits is 0.0 for causal edits
    base_logits, _ = predict_logits(
        scorer, x, node_type, edges, np.asarray(dst_nodes, dtype=np.int64), device, use_amp=False
    )
    src_u, rel_r, anc_a, sgn, bta = causal_edits[0]
    pert_causal_edges = EdgeArray(
        src=np.append(edges.src, src_u),
        dst=np.append(edges.dst, dst_nodes[0]),
        rel_type=np.append(edges.rel_type, rel_r),
        ancestry=np.append(edges.ancestry, anc_a),
        sign=np.append(edges.sign, sgn),
        beta=np.append(edges.beta, bta),
    )
    pert_causal_logits, _ = predict_logits(
        scorer, x, node_type, pert_causal_edges, np.asarray([dst_nodes[0]], dtype=np.int64), device, use_amp=False
    )
    assert float(pert_causal_logits[0] - base_logits[0]) == pytest.approx(0.0, abs=1e-6)

    # 4. Structural edit fallback matches exact forward_subgraph diff
    struct_edits = [(5, REL_GENE_GENE, 0, 1.0, 0.5), None, (6, REL_GENE_GENE, 0, 1.0, 0.4)]
    struct_dst = [0, 1, 2]
    struct_shifts = exact_counterfactual_logit_shifts(
        scorer, ego, struct_dst, extra_edges=struct_edits, device=device, use_amp=False
    )
    assert float(struct_shifts[1]) == pytest.approx(0.0, abs=1e-6)
    pert_s0 = EdgeArray(
        src=np.append(edges.src, 5),
        dst=np.append(edges.dst, 0),
        rel_type=np.append(edges.rel_type, REL_GENE_GENE),
        ancestry=np.append(edges.ancestry, 0),
        sign=np.append(edges.sign, 1.0),
        beta=np.append(edges.beta, 0.5),
    )
    ps0_logits, _ = predict_logits(
        scorer, x, node_type, pert_s0, np.asarray([0], dtype=np.int64), device, use_amp=False
    )
    assert float(struct_shifts[0]) == pytest.approx(float(ps0_logits[0] - base_logits[0]), abs=1e-5)

    # 5. 3-way HGT + SIGN-MLP + StructuralGBDTScorer EnsembleBaseScorer with calibrate_family_temperatures=True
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
        "use_smooth_linear_sign_scorer": False,
        "use_structural_gbdt_scorer": True,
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
    assert metrics_a["num_smooth_linear_members"] == 0
    assert metrics_a["num_structural_gbdt_members"] == 1
    assert metrics_a["num_ensemble_members"] == 5
    assert isinstance(ens_a.members[-1], StructuralGBDTScorer)
    assert ens_a.member_logit_scales is not None
    assert "structural_gbdt_val_auroc" in metrics_a
    assert "structural_gbdt_blend_weight" in metrics_a
    assert "family_temperatures" in metrics_a
    for fam_name in ("hgt", "sign", "structural_gbdt"):
        assert fam_name in metrics_a["family_temperatures"]
        assert 0.5 <= metrics_a["family_temperatures"][fam_name] <= 4.0
    assert (
        metrics_a["hgt_blend_weight"]
        + metrics_a["sign_blend_weight"]
        + metrics_a["structural_gbdt_blend_weight"]
    ) == pytest.approx(1.0, abs=1e-3)

    # Inside EnsembleBaseScorer, StructuralGBDTScorer contributes exact 0.0 to causal shifts
    d_ens = exact_counterfactual_logit_shifts(
        ens_a, ego, dst_nodes, extra_edges=causal_edits, device=device, use_amp=False
    )
    w_np = ens_a.member_weights.cpu().numpy()
    s_np = ens_a.member_logit_scales.cpu().numpy()
    # Sum over ONLY non-StructuralGBDTScorer members must match full ensemble shift identically!
    manual_non_struct = sum(
        (w_np[i] * s_np[i])
        * exact_counterfactual_logit_shifts(m, ego, dst_nodes, extra_edges=causal_edits, device=device, use_amp=False)
        for i, m in enumerate(ens_a.members)
        if not isinstance(m, StructuralGBDTScorer)
    )
    np.testing.assert_allclose(d_ens, manual_non_struct, atol=1e-5)

    # 6. Strict zero-leakage isolation: mutating cal/cand features & labels gives bit-identical model & temps
    x_pert = x.copy()
    x_pert[cal_cand_genes] = -777.0
    labels_pert = labels.copy()
    labels_pert[cal_cand_genes] = 1.0 - labels_pert[cal_cand_genes]

    torch.manual_seed(123)
    hgt_b = ChannelDecoupledSignedHGT(in_dim=x.shape[1], hidden_dim=32, num_heads=2, use_feature_skip=True)
    ens_b, metrics_b = train_base_scorer(hgt_b, x_pert, node_type, edges, tr_genes, va_genes, labels_pert, cfg, device)
    assert metrics_b["member_weights"] == metrics_a["member_weights"]
    assert metrics_b["structural_gbdt_blend_weight"] == metrics_a["structural_gbdt_blend_weight"]
    assert metrics_b["family_temperatures"] == metrics_a["family_temperatures"]

    logits_va_a, _ = predict_logits(ens_a, x, node_type, va_edges, va_genes, device, use_amp=False)
    logits_va_b, _ = predict_logits(ens_b, x, node_type, va_edges, va_genes, device, use_amp=False)
    np.testing.assert_array_equal(logits_va_a, logits_va_b)


def test_nonnull_head_tissue_free_exact_zu_invariance_vmap_and_training():
    """Verify nonnull_head_tissue_free=True produces exact zero sensitivity of p_nn to z_u
    (< 1e-6), keeps sign_head sensitive to z_u, matches member-by-member vs vmap forward,
    and trains cleanly end-to-end (WM + polish, ensemble, LOTO fold)."""
    torch.manual_seed(61)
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
        nonnull_head_tissue_free=True,
    )
    assert wm.decoupled_nonnull_outcome_head is True
    assert wm.nonnull_head_tissue_free is True
    assert wm.outcome_head is None
    assert wm.nonnull_s_norm is None
    assert wm.nonnull_head is not None and wm.sign_head is not None
    assert wm.nonnull_head[0].normalized_shape == (32 + 16 + 8,)

    z_v = torch.randn(16, 32)
    z_u1 = torch.randn(16, 32)
    z_u2 = torch.randn(16, 32) * 10.0 + 25.0  # Extreme OOD unseen tissue embedding
    rel = torch.full((16,), REL_GENE_TISSUE, dtype=torch.long)
    anc = torch.zeros(16, dtype=torch.long)

    wm.eval()
    logits_1 = wm.predict_outcome_logits(z_v, z_u1, rel, anc)
    logits_2 = wm.predict_outcome_logits(z_v, z_u2, rel, anc)

    probs_1 = F.softmax(logits_1, dim=-1)
    probs_2 = F.softmax(logits_2, dim=-1)
    p_nn_1 = 1.0 - probs_1[:, 1]
    p_nn_2 = 1.0 - probs_2[:, 1]

    # Exact zero sensitivity of p_nn (and null logit) to changing tissue embedding z_u
    max_pnn_diff = float((p_nn_1 - p_nn_2).abs().max().item())
    assert max_pnn_diff < 1e-6
    torch.testing.assert_close(logits_1[:, 1], logits_2[:, 1], atol=0.0, rtol=0.0)

    # sign_head MUST remain sensitive to z_u
    assert not torch.allclose(logits_1[:, 2] - logits_1[:, 0], logits_2[:, 2] - logits_2[:, 0])

    # Exact factorization check: nonnull_head takes ONLY [z_v, r_e, a_e]
    r_e = wm.rel_emb(rel)
    a_e = wm.anc_emb(anc)
    logit_nn = wm.nonnull_head(torch.cat([z_v, r_e, a_e], dim=-1)).squeeze(-1)
    torch.testing.assert_close(probs_1[:, 1], torch.sigmoid(-logit_nn), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(p_nn_1, torch.sigmoid(logit_nn), atol=1e-6, rtol=1e-6)

    # predict_outcome_logits_with_hidden matches predict_outcome_logits
    logits_wh, h_penult = wm.predict_outcome_logits_with_hidden(z_v, z_u1, rel, anc)
    torch.testing.assert_close(logits_wh, logits_1)
    assert h_penult.shape == (16, 32)

    # vmap ensemble forward matches member-by-member forward + backward works
    ens_m = CEFWProbabilisticEnsemble(
        ego_dim=16,
        num_members=3,
        embed_dim=32,
        hidden_dim=64,
        num_rel_types=4,
        dropout=0.0,
        use_cosine_outcome_head=True,
        wide_delta_head=True,
        outcome_zu_dropout=0.35,
        outcome_zu_mixup_alpha=0.30,
        decoupled_nonnull_outcome_head=True,
        nonnull_head_tissue_free=True,
    )
    assert ens_m.nonnull_head_tissue_free is True
    ens_m.eval()

    xv_in = torch.randn(12, 16)
    xu_in1 = torch.randn(12, 16)
    xu_in2 = torch.randn(12, 16) * 15.0 - 10.0
    rel_in = torch.full((12,), REL_GENE_TISSUE, dtype=torch.long)
    anc_in = torch.zeros(12, dtype=torch.long)

    vmap_logits_1 = ens_m.predict_outcome_logits_members(xv_in, xu_in1, rel_in, anc_in, use_amp=False)
    vmap_logits_2 = ens_m.predict_outcome_logits_members(xv_in, xu_in2, rel_in, anc_in, use_amp=False)
    assert vmap_logits_1.shape == (3, 12, 3)

    # Member-by-member parity against vmap
    member_logits = []
    for m in ens_m.members:
        zv_m = m.encode(xv_in)
        zu_m = m.encode(xu_in1)
        member_logits.append(m.predict_outcome_logits(zv_m, zu_m, rel_in, anc_in))
    stacked_member_logits = torch.stack(member_logits, dim=0)
    torch.testing.assert_close(vmap_logits_1, stacked_member_logits, atol=1e-5, rtol=1e-5)

    # Ensemble p_nn is also strictly invariant to unseen tissue x_u
    ens_pnn_1 = 1.0 - F.softmax(vmap_logits_1, dim=-1)[:, :, 1]
    ens_pnn_2 = 1.0 - F.softmax(vmap_logits_2, dim=-1)[:, :, 1]
    assert float((ens_pnn_1 - ens_pnn_2).abs().max().item()) < 1e-6

    # vmap backward check
    raw_params, raw_buffers = stack_module_state(ens_m.members)
    params = {k: nn.Parameter(v.detach().clone()) for k, v in raw_params.items()}
    buffers = {k: v.detach().clone() for k, v in raw_buffers.items()}
    template = ens_m.members[0]
    template.train()

    def _vmap_logits(p, b):
        return functional_call(template, (p, b), (xv_in, xu_in1, rel_in, anc_in), {"_mode": "outcome_logits_raw"})

    vm_out = vmap(_vmap_logits, in_dims=(0, 0), randomness="different")(params, buffers)
    assert vm_out.shape == (3, 12, 3)
    vm_out.sum().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values())
    template.eval()

    # End-to-end training: deterministic WM (with polish), vmap ensemble, and LOTO fold vmap ensemble
    tr = _make_synthetic_replay_dataset(seed=81, n=96, ego_dim=16, dst_offset=0)
    va = _make_synthetic_replay_dataset(seed=82, n=40, ego_dim=16, dst_offset=100)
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
        "nonnull_head_tissue_free": True,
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
        nonnull_head_tissue_free=True,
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
        nonnull_head_tissue_free=True,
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
    fold_logits = fold_ens.predict_outcome_logits_members(xv_in, xu_in1, rel_in, anc_in, use_amp=False)
    assert fold_logits.shape == (2, 12, 3) and torch.isfinite(fold_logits).all()


def test_v12_canonical_locked_yaml_contract():
    """Verify canonical_locked.yaml loads cleanly with all v12 flags."""
    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))

    bs = ycfg["base_scorer"]
    assert bs["num_ensemble_members"] == 3
    assert bs["use_sign_mlp_ensemble"] is True
    assert bs["sign_mlp_num_members"] == 3
    assert bs["use_gbdt_sign_scorer"] is False
    assert bs["use_smooth_linear_sign_scorer"] is False
    assert bs["use_structural_gbdt_scorer"] is True
    assert bs["calibrate_family_temperatures"] is True

    wm = ycfg["world_model"]
    assert wm["decoupled_nonnull_outcome_head"] is True
    assert wm["nonnull_head_tissue_free"] is False  # v13 reverted tissue-free nonnull_head in favor of nonnull_zv_dropout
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

    cf = ycfg["conformal"]
    assert cf["alpha"] == pytest.approx(0.10)
    assert cf["adaptive_density_ratio"] is True
    assert cf["use_mondrian_tv"] is True
    assert cf["pac_delta"] == pytest.approx(0.012)
