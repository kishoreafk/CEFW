"""Unit tests for v13 zero-leakage canonical optimizations:

1. Bounded smooth causal readout in SIGNMultiHopScorer (causal_logit_cap > 0):
   - Exact parity between forward_subgraph and compute_full_structural_cache + forward_causal_from_struct_cache.
   - Bounded counterfactual shift magnitude under large causal perturbations.
2. GAM-style StructuralGBDTScorer (causal_residual_cap > 0) + structural logit caching:
   - Exact parity between forward_subgraph, forward_causal_from_struct_cache, and exact_counterfactual_logit_shifts.
   - Structural logit cache hit verification (zero redundant predict_proba calls on identical structural graph).
   - Strict zero-leakage fit (tr_genes only for StandardScaler + causal_linear; tr_val only for gamma/hgb_blend_weight).
3. Cross-disease U0 outcome ECE:
   - CEFWWorldModel / CEFWProbabilisticEnsemble with nonnull_zv_dropout > 0 (vmap compatibility + eval determinism).
   - fit_ensemble_outcome_temperature with nonnull_ece_weight > 0 (soft-binned Gaussian kernel ECE penalty).
4. canonical_locked.yaml v13 contract (preserving pac_delta=0.015).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
import torch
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
    SIGNMultiHopScorer,
    StructuralGBDTScorer,
    exact_counterfactual_logit_shifts,
    train_base_scorer,
)
from cefw_act.models.edit_world_model import (
    CEFWProbabilisticEnsemble,
    CEFWWorldModel,
)
from cefw_act.models.loto_calibration import (
    _soft_binned_nonnull_ece,
    _train_loto_fold_ensemble_vmap,
    compute_ece,
    ensemble_probs_from_member_logits_np,
    fit_ensemble_outcome_temperature,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_graph(
    seed: int = 13,
    n_genes: int = 120,
    n_tissues: int = 10,
    in_dim: int = 12,
) -> Tuple[np.ndarray, np.ndarray, EdgeArray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_total = n_genes + n_tissues + 1
    x = rng.normal(0.0, 1.0, size=(n_total, in_dim)).astype(np.float32)
    node_type = np.full(n_total, NODE_GENE, dtype=np.int64)
    node_type[n_genes : n_genes + n_tissues] = NODE_TISSUE
    node_type[-1] = NODE_DISEASE

    # Structural signal + causal signal for labels
    w_struct = rng.normal(0.0, 0.8, size=(in_dim,)).astype(np.float32)
    struct_score = x[:n_genes] @ w_struct

    srcs, dsts, rels, ancs, signs, betas = [], [], [], [], [], []
    # Structural PPI edges
    for g in range(n_genes):
        for _ in range(3):
            nb = int(rng.integers(0, n_genes))
            if nb != g:
                srcs.append(nb); dsts.append(g); rels.append(REL_GENE_GENE)
                ancs.append(0); signs.append(1.0); betas.append(0.5)
    # Causal gene-tissue edges correlated with label
    causal_score = np.zeros(n_genes, dtype=np.float32)
    for g in range(n_genes):
        for _ in range(2):
            t_id = n_genes + int(rng.integers(0, n_tissues))
            sgn = 1.0 if (struct_score[g] + rng.normal(0.0, 1.2)) > 0 else -1.0
            bt = float(rng.uniform(0.3, 1.2))
            srcs.append(t_id); dsts.append(g); rels.append(REL_GENE_TISSUE)
            ancs.append(0); signs.append(sgn); betas.append(bt)
            causal_score[g] += sgn * bt

    logits_true = 0.7 * struct_score + 0.9 * causal_score + rng.normal(0.0, 0.3, size=n_genes)
    labels = np.zeros(n_total, dtype=np.float32)
    labels[:n_genes] = (logits_true > np.median(logits_true)).astype(np.float32)

    edges = EdgeArray(
        src=np.array(srcs, dtype=np.int64),
        dst=np.array(dsts, dtype=np.int64),
        rel_type=np.array(rels, dtype=np.int64),
        ancestry=np.array(ancs, dtype=np.int64),
        sign=np.array(signs, dtype=np.float32),
        beta=np.array(betas, dtype=np.float32),
    )
    perm = rng.permutation(n_genes)
    tr_genes = np.sort(perm[:70]).astype(np.int64)
    val_genes = np.sort(perm[70:100]).astype(np.int64)
    cand_genes = np.sort(perm[100:]).astype(np.int64)
    return x, node_type, edges, labels, tr_genes, val_genes, cand_genes


def test_sign_multihop_causal_logit_cap_parity_and_bounded_shifts():
    """SIGNMultiHopScorer with causal_logit_cap > 0 preserves exact structural-cache parity
    and bounds counterfactual logit shifts under extreme causal edge perturbations."""
    device = torch.device("cpu")
    x_np, nt_np, edges, _, tr_genes, _, _ = _make_synthetic_graph(seed=101, n_genes=80)
    ego_cache = EgoSubgraphCache(
        num_nodes=len(nt_np),
        node_features=x_np,
        node_type=nt_np,
        node_ancestry=np.zeros(len(nt_np), dtype=np.int64),
        edges=edges,
        num_rel_types=4,
    )

    torch.manual_seed(7)
    cap = 0.75
    capped = SIGNMultiHopScorer(
        in_dim=x_np.shape[1],
        hidden_dim=32,
        num_rel_types=4,
        num_ancestries=2,
        dropout=0.0,
        causal_logit_cap=cap,
    ).to(device)
    # Amplify readout weights to stress-test bounding
    with torch.no_grad():
        capped.signed_readout_rel.weight.fill_(5.0)
        capped.conflict_readout.weight.fill_(3.0)
    capped.eval()

    uncapped = SIGNMultiHopScorer(
        in_dim=x_np.shape[1],
        hidden_dim=32,
        num_rel_types=4,
        num_ancestries=2,
        dropout=0.0,
        causal_logit_cap=0.0,
    ).to(device)
    uncapped.load_state_dict(capped.state_dict())
    uncapped.eval()

    x_t = torch.from_numpy(x_np)
    nt_t = torch.from_numpy(nt_np)
    e_src = torch.from_numpy(edges.src)
    e_dst = torch.from_numpy(edges.dst)
    e_rel = torch.from_numpy(edges.rel_type)
    e_anc = torch.from_numpy(edges.ancestry)
    e_sgn = torch.from_numpy(edges.sign)
    e_bt = torch.from_numpy(edges.beta)

    # 1. Exact parity between forward_subgraph and compute_full_structural_cache + forward_causal_from_struct_cache
    dst_list = tr_genes[:16].tolist()
    dst_t = torch.tensor(dst_list, dtype=torch.long)
    full_logits, _ = capped.forward_subgraph(
        x_t, nt_t, e_src, e_dst, e_rel, e_anc, e_sgn, e_bt, center_idx=dst_t
    )
    h0, h_struct = capped.compute_full_structural_cache(
        x_t, nt_t, e_src, e_dst, e_rel, e_anc, e_sgn, e_bt
    )
    base_c, _ = ego_cache.extract_causal_1hop_tensors(dst_list, capped.causal_rel_types, device=device)
    cached_logits = capped.forward_causal_from_struct_cache(
        h0, h_struct, nt_t, dst_t,
        base_c["c_src_global"], base_c["c_dst_local"],
        base_c["c_rel"], base_c["c_anc"], base_c["c_sign"], base_c["c_beta"],
    )
    assert torch.allclose(full_logits, cached_logits, atol=1e-5), (
        f"Max diff: {(full_logits - cached_logits).abs().max().item()}"
    )

    # 2. Extreme causal perturbation produces bounded shift vs unbounded spike when uncapped
    t_node = 80
    huge_extra = [(t_node, REL_GENE_TISSUE, 0, 1.0, 25.0) for _ in dst_list]
    d_capped = exact_counterfactual_logit_shifts(
        capped, ego_cache, dst_list, extra_edges=huge_extra, device=device, use_amp=False
    )
    d_uncapped = exact_counterfactual_logit_shifts(
        uncapped, ego_cache, dst_list, extra_edges=huge_extra, device=device, use_amp=False
    )
    assert np.all(np.isfinite(d_capped))
    assert float(np.max(np.abs(d_capped))) < 0.25 * float(np.max(np.abs(d_uncapped))), (
        f"Expected capped shifts ({np.max(np.abs(d_capped)):.3f}) << uncapped ({np.max(np.abs(d_uncapped)):.3f})"
    )


def test_structural_gbdt_causal_residual_parity_cache_and_zero_leakage():
    """StructuralGBDTScorer with causal_residual_cap > 0:
    1) Exact parity across forward_subgraph, forward_causal_from_struct_cache, and exact_counterfactual_logit_shifts.
    2) Structural logit cache hits with zero redundant predict_proba calls on identical structural graph.
    3) Strict zero-leakage fit (isolated to tr_genes / tr_val).
    """
    device = torch.device("cpu")
    x_np, nt_np, edges, labels, tr_genes, val_genes, cand_genes = _make_synthetic_graph(seed=202, n_genes=120)
    ego_cache = EgoSubgraphCache(
        num_nodes=len(nt_np),
        node_features=x_np,
        node_type=nt_np,
        node_ancestry=np.zeros(len(nt_np), dtype=np.int64),
        edges=edges,
        num_rel_types=4,
    )

    x_t = torch.from_numpy(x_np)
    nt_t = torch.from_numpy(nt_np)
    e_src = torch.from_numpy(edges.src)
    e_dst = torch.from_numpy(edges.dst)
    e_rel = torch.from_numpy(edges.rel_type)
    e_anc = torch.from_numpy(edges.ancestry)
    e_sgn = torch.from_numpy(edges.sign)
    e_bt = torch.from_numpy(edges.beta)

    cap = 0.85
    scorer = StructuralGBDTScorer(
        in_dim=x_np.shape[1],
        hidden_dim=32,
        num_rel_types=4,
        num_ancestries=2,
        gbdt_max_iter=30,
        causal_residual_cap=cap,
    ).to(device)
    feats = scorer.precompute_graph_features(x_t, nt_t, e_src, e_dst, e_rel, e_anc, e_sgn, e_bt)
    metrics, val_logits = scorer.fit_from_precomputed(
        feats, tr_genes, labels, val_feats=feats, val_genes=val_genes, seed=42
    )
    scorer.freeze()
    assert val_logits is not None and np.all(np.isfinite(val_logits))
    assert "causal_gamma" in metrics
    # Ensure non-zero gamma for testing counterfactual parity (even if val AUROC tied on tiny graph)
    if float(scorer.causal_gamma.item()) == 0.0:
        scorer.causal_gamma.fill_(0.5)

    # 1. Exact parity between forward_subgraph and compute_full_structural_cache + forward_causal_from_struct_cache
    dst_list = cand_genes[:12].tolist()
    dst_t = torch.tensor(dst_list, dtype=torch.long)
    full_all, _ = scorer.forward_subgraph(x_t, nt_t, e_src, e_dst, e_rel, e_anc, e_sgn, e_bt)
    full_sub = full_all[dst_t]
    h0, h_struct = scorer.compute_full_structural_cache(x_t, nt_t, e_src, e_dst, e_rel, e_anc, e_sgn, e_bt)
    base_c, _ = ego_cache.extract_causal_1hop_tensors(dst_list, scorer.causal_rel_types, device=device)
    cached_sub = scorer.forward_causal_from_struct_cache(
        h0, h_struct, nt_t, dst_t,
        base_c["c_src_global"], base_c["c_dst_local"],
        base_c["c_rel"], base_c["c_anc"], base_c["c_sign"], base_c["c_beta"],
    )
    assert torch.allclose(full_sub, cached_sub, atol=1e-5)

    # 2. Exact counterfactual shift parity against manual perturbed forward_subgraph
    t_node = 120
    extra_edges = [(t_node, REL_GENE_TISSUE, 0, 1.0, 2.0) for _ in dst_list]
    fast_deltas = exact_counterfactual_logit_shifts(
        scorer, ego_cache, dst_list, extra_edges=extra_edges, device=device, use_amp=False
    )
    assert np.all(np.isfinite(fast_deltas))
    assert float(np.max(np.abs(fast_deltas))) <= 2.0 * cap * float(scorer.causal_gamma.item()) + 1e-5
    for idx_i, (g_id, ex) in enumerate(zip(dst_list, extra_edges)):
        pert_edges = EdgeArray(
            src=np.append(edges.src, ex[0]),
            dst=np.append(edges.dst, g_id),
            rel_type=np.append(edges.rel_type, ex[1]),
            ancestry=np.append(edges.ancestry, ex[2]),
            sign=np.append(edges.sign, ex[3]),
            beta=np.append(edges.beta, ex[4]),
        )
        pert_all, _ = scorer.forward_subgraph(
            x_t, nt_t,
            torch.from_numpy(pert_edges.src), torch.from_numpy(pert_edges.dst),
            torch.from_numpy(pert_edges.rel_type), torch.from_numpy(pert_edges.ancestry),
            torch.from_numpy(pert_edges.sign), torch.from_numpy(pert_edges.beta),
        )
        manual_delta = float((pert_all[g_id] - full_all[g_id]).item())
        assert abs(fast_deltas[idx_i] - manual_delta) < 1e-5

    # 3. Structural logit cache hit verification (zero redundant predict_proba calls)
    scorer.clear_structural_cache()
    orig_predict_proba = scorer._gbdt.predict_proba
    call_count = {"n": 0}

    def _counting_predict_proba(X):
        call_count["n"] += 1
        return orig_predict_proba(X)

    scorer._gbdt.predict_proba = _counting_predict_proba
    # First call: cache miss -> 1 call
    scorer.forward_subgraph(x_t.clone(), nt_t, e_src.clone(), e_dst.clone(), e_rel, e_anc, e_sgn, e_bt)
    assert call_count["n"] == 1
    # Second call with NEW tensor objects and DIFFERENT causal edges, SAME structural edges -> cache HIT!
    e_sgn_flipped = -e_sgn
    scorer.forward_subgraph(x_t.clone(), nt_t, e_src.clone(), e_dst.clone(), e_rel, e_anc, e_sgn_flipped, e_bt)
    assert call_count["n"] == 1, f"Expected cache hit (1 call), got {call_count['n']}"
    # compute_full_structural_cache on same structural graph -> cache HIT!
    scorer.compute_full_structural_cache(x_t.clone(), nt_t, e_src.clone(), e_dst.clone(), e_rel, e_anc, e_sgn, e_bt)
    assert call_count["n"] == 1, f"Expected cache hit (1 call), got {call_count['n']}"
    # Modifying x_t (structural feature change) -> cache MISS -> 2 calls
    x_mod = x_t.clone()
    x_mod[0, 0] += 1.0
    scorer.forward_subgraph(x_mod, nt_t, e_src.clone(), e_dst.clone(), e_rel, e_anc, e_sgn, e_bt)
    assert call_count["n"] == 2

    # 4. Strict zero-leakage check: corrupting cand_genes features/labels does not change fit
    x_corrupt = x_np.copy()
    x_corrupt[cand_genes] = 999.0
    labels_corrupt = labels.copy()
    labels_corrupt[cand_genes] = 1.0 - labels_corrupt[cand_genes]
    # Keep structural edges restricted to tr_genes/val_genes so cand_genes never enter their neighborhoods
    keep_tr = np.isin(edges.dst, tr_genes) & (np.isin(edges.src, tr_genes) | (nt_np[edges.src] != NODE_GENE))
    edges_tr = EdgeArray(
        src=edges.src[keep_tr], dst=edges.dst[keep_tr], rel_type=edges.rel_type[keep_tr],
        ancestry=edges.ancestry[keep_tr], sign=edges.sign[keep_tr], beta=edges.beta[keep_tr],
    )
    s_clean = StructuralGBDTScorer(
        in_dim=x_np.shape[1], hidden_dim=32, num_rel_types=4, num_ancestries=2,
        gbdt_max_iter=25, causal_residual_cap=cap,
    )
    s_dirty = StructuralGBDTScorer(
        in_dim=x_np.shape[1], hidden_dim=32, num_rel_types=4, num_ancestries=2,
        gbdt_max_iter=25, causal_residual_cap=cap,
    )
    f_clean = s_clean.precompute_graph_features(
        torch.from_numpy(x_np), nt_t,
        torch.from_numpy(edges_tr.src), torch.from_numpy(edges_tr.dst),
        torch.from_numpy(edges_tr.rel_type), torch.from_numpy(edges_tr.ancestry),
        torch.from_numpy(edges_tr.sign), torch.from_numpy(edges_tr.beta),
    )
    f_dirty = s_dirty.precompute_graph_features(
        torch.from_numpy(x_corrupt), nt_t,
        torch.from_numpy(edges_tr.src), torch.from_numpy(edges_tr.dst),
        torch.from_numpy(edges_tr.rel_type), torch.from_numpy(edges_tr.ancestry),
        torch.from_numpy(edges_tr.sign), torch.from_numpy(edges_tr.beta),
    )
    _, vl_clean = s_clean.fit_from_precomputed(f_clean, tr_genes, labels, val_feats=f_clean, val_genes=val_genes, seed=7)
    _, vl_dirty = s_dirty.fit_from_precomputed(f_dirty, tr_genes, labels_corrupt, val_feats=f_dirty, val_genes=val_genes, seed=7)
    assert torch.allclose(s_clean.causal_linear.weight, s_dirty.causal_linear.weight, atol=0.0)
    assert torch.allclose(s_clean.causal_linear.bias, s_dirty.causal_linear.bias, atol=0.0)
    assert float(s_clean.causal_gamma.item()) == float(s_dirty.causal_gamma.item())
    assert vl_clean is not None and vl_dirty is not None and np.allclose(vl_clean, vl_dirty, atol=0.0)


def test_train_base_scorer_v13_flags_end_to_end():
    """train_base_scorer wires sign_mlp_causal_logit_cap and structural_gbdt_causal_residual_cap cleanly."""
    device = torch.device("cpu")
    x_np, nt_np, edges, labels, tr_genes, val_genes, _ = _make_synthetic_graph(seed=303, n_genes=100)
    base = ChannelDecoupledSignedHGT(
        in_dim=x_np.shape[1], hidden_dim=16, num_heads=2, num_node_types=4,
        num_rel_types=4, num_ancestries=2, dropout=0.1, use_feature_skip=True,
    )
    cfg = {
        "epochs": 2,
        "batch_size": 32,
        "lr": 1e-3,
        "num_ensemble_members": 1,
        "use_sign_mlp_ensemble": True,
        "sign_mlp_num_members": 1,
        "sign_mlp_epochs": 2,
        "sign_mlp_causal_logit_cap": 0.75,
        "use_structural_gbdt_scorer": True,
        "structural_gbdt_max_iter": 20,
        "structural_gbdt_causal_residual_cap": 0.85,
        "calibrate_family_temperatures": True,
        "use_amp": False,
    }
    torch.manual_seed(11)
    ens, metrics = train_base_scorer(base, x_np, nt_np, edges, tr_genes, val_genes, labels, cfg, device)
    assert isinstance(ens, EnsembleBaseScorer)
    sign_members = [m for m in ens.members if isinstance(m, SIGNMultiHopScorer)]
    sgbdt_members = [m for m in ens.members if isinstance(m, StructuralGBDTScorer)]
    assert len(sign_members) == 1 and sign_members[0].causal_logit_cap == pytest.approx(0.75)
    assert len(sgbdt_members) == 1 and sgbdt_members[0].causal_residual_cap == pytest.approx(0.85)
    assert np.isfinite(metrics["val_auroc"])


def test_nonnull_zv_dropout_eval_determinism_and_vmap_training():
    """CEFWWorldModel / CEFWProbabilisticEnsemble with nonnull_zv_dropout > 0 is eval-deterministic,
    stochastic on nonnull_head in train mode, and fully torch.func.vmap compatible."""
    device = torch.device("cpu")
    ego_dim = 24
    wm = CEFWWorldModel(
        ego_dim=ego_dim,
        embed_dim=16,
        hidden_dim=32,
        num_rel_types=4,
        dropout=0.0,
        decoupled_nonnull_outcome_head=True,
        nonnull_head_tissue_free=False,
        nonnull_zv_dropout=0.25,
    ).to(device)
    assert wm.nonnull_zv_dropout == pytest.approx(0.25)

    torch.manual_seed(5)
    xv = torch.randn(16, ego_dim)
    xu = torch.randn(16, ego_dim)
    rel = torch.zeros(16, dtype=torch.long)
    anc = torch.zeros(16, dtype=torch.long)

    # Eval determinism
    wm.eval()
    with torch.no_grad():
        zv = wm.encode(xv)
        zu = wm.encode(xu)
        l1 = wm.predict_outcome_logits(zv, zu, rel, anc)
        l2 = wm.predict_outcome_logits(zv, zu, rel, anc)
    assert torch.allclose(l1, l2, atol=0.0)

    # Train-mode stochasticity from nonnull_zv_dropout (all other dropouts are 0.0)
    wm.train()
    torch.manual_seed(10)
    lt1 = wm.predict_outcome_logits(zv, zu, rel, anc)
    torch.manual_seed(11)
    lt2 = wm.predict_outcome_logits(zv, zu, rel, anc)
    assert not torch.allclose(lt1[:, 1], lt2[:, 1], atol=1e-6), "Expected nonnull_zv_dropout to perturb train logits"

    # vmap training compatibility in _train_loto_fold_ensemble_vmap
    rng = np.random.default_rng(77)
    n_s = 32
    dummy_data = {
        "cls_xv": rng.normal(0, 1, size=(n_s, ego_dim)).astype(np.float32),
        "cls_xu": rng.normal(0, 1, size=(n_s, ego_dim)).astype(np.float32),
        "cls_rel": np.zeros(n_s, dtype=np.int64),
        "cls_anc": np.zeros(n_s, dtype=np.int64),
        "cls_outcome": rng.choice([-1, 0, 1], size=n_s).astype(np.int64),
        "tr_xv": rng.normal(0, 1, size=(n_s, ego_dim)).astype(np.float32),
        "tr_xv_full": rng.normal(0, 1, size=(n_s, ego_dim)).astype(np.float32),
        "tr_xu": rng.normal(0, 1, size=(n_s, ego_dim)).astype(np.float32),
        "tr_rel": np.zeros(n_s, dtype=np.int64),
        "tr_anc": np.zeros(n_s, dtype=np.int64),
        "tr_outcome": rng.choice([-1, 0, 1], size=n_s).astype(np.int64),
        "tr_delta_eta": rng.normal(0, 0.2, size=n_s).astype(np.float32),
    }
    ens = CEFWProbabilisticEnsemble(
        ego_dim=ego_dim,
        num_members=2,
        embed_dim=16,
        hidden_dim=32,
        num_rel_types=4,
        decoupled_nonnull_outcome_head=True,
        nonnull_head_tissue_free=False,
        nonnull_zv_dropout=0.25,
    )
    assert ens.nonnull_zv_dropout == pytest.approx(0.25)
    trained_ens = _train_loto_fold_ensemble_vmap(
        fold_ens=ens,
        fold_train=dummy_data,
        fold_inner_val=dummy_data,
        fold_cfg={"ens_epochs": 2, "ens_batch_size": 16, "ens_eval_every": 2, "use_amp": False},
        device=device,
        fold_seed=19,
        beta_nll=0.3,
        obs_r=np.ones(4, dtype=bool),
        obs_a=np.ones(2, dtype=bool),
    )
    logits_m = trained_ens.predict_outcome_logits_members(xv, xu, rel, anc, use_amp=False)
    assert logits_m.shape == (2, 16, 3) and torch.isfinite(logits_m).all()


def test_loto_soft_binned_nonnull_ece_penalty():
    """_soft_binned_nonnull_ece and fit_ensemble_outcome_temperature with nonnull_ece_weight > 0."""
    # Sanity check on _soft_binned_nonnull_ece
    p_perf = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.8, 0.8, 0.8, 0.8, 0.8])
    y_perf = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    assert _soft_binned_nonnull_ece(p_perf, y_perf) < 0.02
    assert _soft_binned_nonnull_ece(np.full(10, 0.9), np.zeros(10)) > 0.8

    # Synthetic miscalibrated multi-fold OOF logits (over-confident + biased toward NULL)
    rng = np.random.default_rng(123)
    M, N = 3, 240
    fold_ids = np.repeat(np.arange(4, dtype=np.int64), N // 4)
    y_idx = rng.choice([0, 1, 2], size=N, p=[0.35, 0.30, 0.35]).astype(np.int64)
    # Build logits that systematically under-predict non-null (class 1 boosted) and are over-sharp
    base = rng.normal(0.0, 0.4, size=(M, N, 3))
    for i in range(N):
        base[:, i, y_idx[i]] += 2.0
    base[:, :, 1] += 1.4  # systematic under-prediction of non-null

    p_before = ensemble_probs_from_member_logits_np(base, temp=1.0)
    ece_before = compute_ece(p_before[:, 0] + p_before[:, 2], (y_idx != 1).astype(np.float64))

    t_opt, bias_opt, info = fit_ensemble_outcome_temperature(
        base,
        y_idx,
        class_prior_bias=True,
        fold_ids=fold_ids,
        bias_l2=0.01,
        tissue_variance_shrinkage=True,
        nonnull_brier_weight=1.5,
        nonnull_ece_weight=1.0,
        group_dro_eta=2.0,
    )
    assert np.isfinite(t_opt) and t_opt >= 0.5
    assert bias_opt is not None and np.all(np.isfinite(bias_opt))
    assert info["nonnull_ece_weight"] == pytest.approx(1.0)
    assert info["nonnull_brier_weight"] == pytest.approx(1.5)

    p_after = ensemble_probs_from_member_logits_np(base, temp=t_opt, logit_bias=bias_opt)
    ece_after = compute_ece(p_after[:, 0] + p_after[:, 2], (y_idx != 1).astype(np.float64))
    assert ece_after < ece_before, f"Expected non-null ECE to improve: {ece_before} -> {ece_after}"


def test_v13_canonical_locked_yaml_contract():
    """Verify canonical_locked.yaml retains v13 flags updated for v14."""
    ycfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text(encoding="utf-8"))

    bs = ycfg["base_scorer"]
    assert bs["use_sign_mlp_ensemble"] is True
    assert bs["sign_mlp_causal_logit_cap"] == pytest.approx(1.10)
    assert bs["use_structural_gbdt_scorer"] is True
    assert bs["structural_gbdt_causal_residual_cap"] == pytest.approx(0.85)

    wm = ycfg["world_model"]
    assert wm["decoupled_nonnull_outcome_head"] is True
    assert wm["nonnull_head_tissue_free"] is False
    assert wm["nonnull_zv_dropout"] == pytest.approx(0.20)  # v22 increased 0.15 -> 0.20
    assert wm["loto_nonnull_brier_weight"] == pytest.approx(1.0)
    assert wm["loto_nonnull_ece_weight"] == pytest.approx(0.75)
    assert wm["loto_group_dro_eta"] == pytest.approx(0.0)  # v18 uses median fold_agg

    cf = ycfg["conformal"]
    assert cf["pac_delta"] == pytest.approx(0.012)
