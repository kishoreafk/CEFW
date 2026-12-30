"""Automated verification tests for native EgoSubgraphCache masking and gene-disjoint replay splits."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import (
    ANC_EUR,
    NODE_GENE,
    NODE_TISSUE,
    REL_GENE_DISEASE,
    REL_GENE_GENE,
    REL_GENE_TISSUE,
    EdgeArray,
)
from cefw_act.models.base_scorer import ChannelDecoupledSignedHGT
from cefw_act.models.replay_dataset import build_masked_edge_replay_data

CAUSAL_REL_TYPES = (REL_GENE_TISSUE, REL_GENE_DISEASE)


ROOT = Path(__file__).resolve().parents[1]


def _make_ad_like_graph(
    esm2_pca_dim: int = 0,
    num_genes: int = 60,
    num_tissues: int = 6,
    seed: int = 123,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, EdgeArray, Tuple[int, int, int], int]:
    """Construct an AD-schema-compatible graph with static self-count shortcut columns.

    Matches RealADv4Oracle feature layout:
      core_dim = 10 + 6 + 8 + 16 + esm2_pca_dim
      feat_dim = core_dim + 5
      dim 9            = obs_t_counts (z-scored)
      dim core_dim + 3 = node_ancestry (= obs_t_counts <= 1)
      dim core_dim + 4 = log1p(obs_deg) normalized
    """
    rng = np.random.default_rng(seed)
    num_nodes = num_genes + num_tissues
    core_dim = 10 + 6 + 8 + 16 + esm2_pca_dim
    feat_dim = core_dim + 5

    node_type = np.zeros(num_nodes, dtype=np.int64)
    node_type[:num_genes] = NODE_GENE
    node_type[num_genes:] = NODE_TISSUE

    src_list, dst_list, rel_list, anc_list, sign_list, beta_list = [], [], [], [], [], []
    obs_t_counts = np.zeros(num_genes, dtype=np.int64)

    # Observed gene-tissue edges (each gene gets 0..3 random tissue edges)
    for g in range(num_genes):
        k = int(rng.integers(0, min(4, num_tissues + 1)))
        if k > 0:
            chosen_t = rng.choice(np.arange(num_genes, num_nodes), size=k, replace=False)
            for t in chosen_t:
                src_list.append(int(t))
                dst_list.append(int(g))
                rel_list.append(REL_GENE_TISSUE)
                anc_list.append(ANC_EUR)
                sign_list.append(float(rng.choice([-1.0, 1.0])))
                beta_list.append(float(rng.uniform(0.25, 1.8)))
                obs_t_counts[g] += 1

    # Add dense PPI gene-gene edges so train and val genes are 1-hop neighbors
    for g in range(num_genes):
        for offset in (1, 2, 3):
            g2 = (g + offset) % num_genes
            src_list.extend([g, g2])
            dst_list.extend([g2, g])
            rel_list.extend([REL_GENE_GENE, REL_GENE_GENE])
            anc_list.extend([ANC_EUR, ANC_EUR])
            sign_list.extend([1.0, 1.0])
            beta_list.extend([0.55, 0.55])

    edges = EdgeArray(
        src=np.array(src_list, dtype=np.int64),
        dst=np.array(dst_list, dtype=np.int64),
        rel_type=np.array(rel_list, dtype=np.int64),
        ancestry=np.array(anc_list, dtype=np.int64),
        sign=np.array(sign_list, dtype=np.float32),
        beta=np.array(beta_list, dtype=np.float32),
    )

    node_ancestry = np.zeros(num_nodes, dtype=np.int64)
    node_ancestry[:num_genes] = (obs_t_counts <= 1).astype(np.int64)

    node_features = rng.normal(0.0, 1.0, size=(num_nodes, feat_dim)).astype(np.float32)
    # Inject exact static count shortcuts
    mean_c = float(obs_t_counts.mean())
    std_c = max(float(obs_t_counts.std()), 1e-6)
    node_features[:num_genes, 9] = (obs_t_counts.astype(np.float32) - mean_c) / std_c
    node_features[:, core_dim:core_dim + 3] = 0.0
    for i in range(num_nodes):
        node_features[i, core_dim + node_type[i]] = 1.0
        node_features[i, core_dim + 3] = float(node_ancestry[i])
    obs_deg = np.bincount(edges.dst, minlength=num_nodes).astype(np.float32)
    node_features[:, core_dim + 4] = np.log1p(obs_deg) / max(float(np.log1p(obs_deg).max()), 1.0)

    mask_cols = (9, core_dim + 3, core_dim + 4)
    return node_features, node_type, node_ancestry, edges, mask_cols, num_genes


@pytest.mark.parametrize("esm2_pca_dim", [0, 32])
def test_dynamic_column_masking_and_unmasked_2hop_tensors(esm2_pca_dim: int) -> None:
    """Self-count cols and dynamic neighbor-mean offsets are zeroed in all summary methods,
    while extract_local_2hop_tensors stays unmasked and ego_dim is preserved."""
    node_features, node_type, node_ancestry, edges, mask_cols, num_genes = _make_ad_like_graph(
        esm2_pca_dim=esm2_pca_dim
    )
    cache_unmasked = EgoSubgraphCache(
        num_nodes=node_features.shape[0],
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=edges,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
    )
    cache_masked = EgoSubgraphCache(
        num_nodes=node_features.shape[0],
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=edges,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        summary_mask_feat_cols=mask_cols,
    )

    assert cache_masked.ego_dim == cache_unmasked.ego_dim
    expected_offset = cache_masked.feat_dim + cache_masked.rel_stat_dim
    expected_cols = tuple(list(mask_cols) + [expected_offset + c for c in mask_cols])
    assert cache_masked.summary_mask_cols == expected_cols

    if esm2_pca_dim == 0:
        assert cache_masked.feat_dim == 45
        assert cache_masked.summary_mask_cols == (9, 43, 44, 94, 128, 129)
    else:
        assert cache_masked.feat_dim == 77
        assert cache_masked.summary_mask_cols == (9, 75, 76, 126, 192, 193)

    # Pick a gene that has at least one causal edge
    gt_idx = int(np.where(edges.rel_type == REL_GENE_TISSUE)[0][0])
    s_ex = int(edges.src[gt_idx])
    d_ex = int(edges.dst[gt_idx])
    r_ex = int(edges.rel_type[gt_idx])
    a_ex = int(edges.ancestry[gt_idx])

    # 1. get_ego_summaries
    all_summaries = cache_masked.get_ego_summaries(list(range(node_features.shape[0])))
    assert all_summaries.shape == (node_features.shape[0], cache_masked.ego_dim)
    assert np.all(all_summaries[:, expected_cols] == 0.0)

    # 2. get_masked_summary
    masked_vec = cache_masked.get_masked_summary(d_ex, s_ex, r_ex, a_ex)
    assert masked_vec.shape == (cache_masked.ego_dim,)
    assert np.all(masked_vec[list(expected_cols)] == 0.0)

    # 3. get_augmented_summary
    aug_vec = cache_masked.get_augmented_summary(d_ex, num_genes, REL_GENE_TISSUE, ANC_EUR, 1.0, 1.2)
    assert aug_vec.shape == (cache_masked.ego_dim,)
    assert np.all(aug_vec[list(expected_cols)] == 0.0)

    # 4. get_swapped_summary
    swap_vec = cache_masked.get_swapped_summary(
        d_ex,
        skip_edge=(s_ex, r_ex, a_ex),
        extra_edge=(s_ex, r_ex, a_ex, -float(edges.sign[gt_idx]), float(edges.beta[gt_idx])),
    )
    assert swap_vec.shape == (cache_masked.ego_dim,)
    assert np.all(swap_vec[list(expected_cols)] == 0.0)

    # Unmasked columns must match the unmasked cache exactly
    keep_mask = np.ones(cache_masked.ego_dim, dtype=bool)
    keep_mask[list(expected_cols)] = False
    unmasked_swap = cache_unmasked.get_swapped_summary(
        d_ex,
        skip_edge=(s_ex, r_ex, a_ex),
        extra_edge=(s_ex, r_ex, a_ex, -float(edges.sign[gt_idx]), float(edges.beta[gt_idx])),
    )
    np.testing.assert_allclose(swap_vec[keep_mask], unmasked_swap[keep_mask], atol=0.0)

    # 5. extract_local_2hop_tensors MUST stay unmasked for frozen base scorer
    t_unmasked = cache_unmasked.extract_local_2hop_tensors([d_ex])
    t_masked = cache_masked.extract_local_2hop_tensors([d_ex])
    assert torch.equal(t_unmasked["x"], t_masked["x"])
    # Verify non-zero static feature values are preserved in extract_local_2hop_tensors
    assert float(t_masked["x"][:, list(mask_cols)].abs().sum().item()) > 0.0


def test_skip_edge_filters_both_1hop_and_2hop() -> None:
    """skip_edge must exclude matching edges during both 1-hop (in_adj[node_id]) and 2-hop (in_adj[s]) traversal."""
    # Construct small graph:
    #   node 0 (center gene), node 1 (neighbor gene), node 2 (tissue), node 3 (other tissue)
    #   2 -> 0 (REL_GENE_TISSUE, sign=+1, beta=1.0)  [1-hop edge to skip]
    #   1 -> 0 (REL_GENE_TISSUE, sign=+1, beta=0.8)  [1-hop causal neighbor s=1]
    #   2 -> 1 (REL_GENE_TISSUE, sign=+1, beta=1.5)  [2-hop edge matching skip_edge=(2, REL_GENE_TISSUE, 0)]
    #   3 -> 1 (REL_GENE_TISSUE, sign=-1, beta=0.5)  [2-hop edge NOT matching skip_edge]
    feat_dim = 8
    node_features = np.ones((4, feat_dim), dtype=np.float32)
    node_type = np.array([NODE_GENE, NODE_GENE, NODE_TISSUE, NODE_TISSUE], dtype=np.int64)
    node_ancestry = np.zeros(4, dtype=np.int64)

    edges = EdgeArray(
        src=np.array([2, 1, 2, 3], dtype=np.int64),
        dst=np.array([0, 0, 1, 1], dtype=np.int64),
        rel_type=np.array([REL_GENE_TISSUE, REL_GENE_TISSUE, REL_GENE_TISSUE, REL_GENE_TISSUE], dtype=np.int64),
        ancestry=np.array([ANC_EUR, ANC_EUR, ANC_EUR, ANC_EUR], dtype=np.int64),
        sign=np.array([1.0, 1.0, 1.0, -1.0], dtype=np.float32),
        beta=np.array([1.0, 0.8, 1.5, 0.5], dtype=np.float32),
    )
    # Reference graph where edges matching (src=2, rel=REL_GENE_TISSUE, anc=ANC_EUR) are completely absent
    edges_without_skip = EdgeArray(
        src=np.array([1, 3], dtype=np.int64),
        dst=np.array([0, 1], dtype=np.int64),
        rel_type=np.array([REL_GENE_TISSUE, REL_GENE_TISSUE], dtype=np.int64),
        ancestry=np.array([ANC_EUR, ANC_EUR], dtype=np.int64),
        sign=np.array([1.0, -1.0], dtype=np.float32),
        beta=np.array([0.8, 0.5], dtype=np.float32),
    )

    cache_full = EgoSubgraphCache(4, node_features, node_type, node_ancestry, edges, num_rel_types=4)
    cache_ref = EgoSubgraphCache(4, node_features, node_type, node_ancestry, edges_without_skip, num_rel_types=4)

    # Check _compute_node_summary via get_masked_summary
    masked_sum = cache_full.get_masked_summary(dst_node=0, src_node=2, rel_type=REL_GENE_TISSUE, ancestry=ANC_EUR)
    ref_sum = cache_ref.get_ego_summaries([0])[0]
    np.testing.assert_allclose(masked_sum, ref_sum, atol=1e-6)

    # Check extract_local_2hop_tensors excludes 1-hop (2->0) while preserving distinct edge (2->1)
    edges_without_1hop = EdgeArray(
        src=np.array([1, 2, 3], dtype=np.int64),
        dst=np.array([0, 1, 1], dtype=np.int64),
        rel_type=np.array([REL_GENE_TISSUE, REL_GENE_TISSUE, REL_GENE_TISSUE], dtype=np.int64),
        ancestry=np.array([ANC_EUR, ANC_EUR, ANC_EUR], dtype=np.int64),
        sign=np.array([1.0, 1.0, -1.0], dtype=np.float32),
        beta=np.array([0.8, 1.5, 0.5], dtype=np.float32),
    )
    cache_ref_1hop = EgoSubgraphCache(4, node_features, node_type, node_ancestry, edges_without_1hop, num_rel_types=4)
    t_masked = cache_full.extract_local_2hop_tensors([0], skip_edges=[(2, REL_GENE_TISSUE, ANC_EUR)])
    t_ref = cache_ref_1hop.extract_local_2hop_tensors([0])
    assert t_masked["edge_src"].numel() == t_ref["edge_src"].numel() == 3
    assert torch.equal(t_masked["edge_beta"], t_ref["edge_beta"])
    assert torch.equal(t_masked["edge_sign"], t_ref["edge_sign"])


@pytest.mark.parametrize("tissue_matched_neg", [False, True])
def test_gene_disjoint_replay_split_and_determinism(tissue_matched_neg: bool) -> None:
    """build_masked_edge_replay_data partitions destination genes deterministically with zero overlap."""
    node_features, node_type, node_ancestry, edges, mask_cols, num_genes = _make_ad_like_graph(
        esm2_pca_dim=0, num_genes=80, num_tissues=6, seed=7
    )
    cache = EgoSubgraphCache(
        num_nodes=node_features.shape[0],
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=edges,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        summary_mask_feat_cols=mask_cols,
    )
    scorer = ChannelDecoupledSignedHGT(
        in_dim=node_features.shape[1],
        hidden_dim=32,
        num_heads=2,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        dropout=0.0,
    )
    scorer.freeze()
    allowed = np.arange(num_genes, dtype=np.int64)
    device = torch.device("cpu")

    tr1, va1 = build_masked_edge_replay_data(
        edges, cache, scorer, allowed,
        tissue_range=(num_genes, node_features.shape[0]),
        node_ancestry=node_ancestry, device=device, seed=42,
        max_pos_edges=200, neg_null_ratio=0.35, val_frac=0.25,
        include_counterfactual_flips=True, tissue_matched_neg=tissue_matched_neg,
    )
    tr2, va2 = build_masked_edge_replay_data(
        edges, cache, scorer, allowed,
        tissue_range=(num_genes, node_features.shape[0]),
        node_ancestry=node_ancestry, device=device, seed=42,
        max_pos_edges=200, neg_null_ratio=0.35, val_frac=0.25,
        include_counterfactual_flips=True, tissue_matched_neg=tissue_matched_neg,
    )

    # Zero overlap across dst_genes, cls_dst (positives + negatives), and tr_dst (positives + flips + nulls)
    assert len(tr1["cls_dst"]) > 0 and len(va1["cls_dst"]) > 0
    assert len(tr1["tr_dst"]) > 0 and len(va1["tr_dst"]) > 0
    assert set(tr1["dst_genes"]).isdisjoint(set(va1["dst_genes"]))
    assert set(tr1["cls_dst"]).isdisjoint(set(va1["cls_dst"]))
    assert set(tr1["tr_dst"]).isdisjoint(set(va1["tr_dst"]))
    assert set(tr1["cls_dst"]).issubset(set(tr1["dst_genes"]))
    assert set(tr1["tr_dst"]).issubset(set(tr1["dst_genes"]))
    assert set(va1["cls_dst"]).issubset(set(va1["dst_genes"]))
    assert set(va1["tr_dst"]).issubset(set(va1["dst_genes"]))

    # Exact deterministic reproducibility for fixed seed
    for k in tr1:
        np.testing.assert_array_equal(tr1[k], tr2[k])
    for k in va1:
        np.testing.assert_array_equal(va1[k], va2[k])

    # Every summary tensor in both splits has masked shortcut columns identically zeroed
    mcols = list(cache.summary_mask_cols)
    for split in (tr1, va1):
        for key in ("cls_xv", "cls_xu", "tr_xv", "tr_xv_full", "tr_xu"):
            assert np.all(split[key][:, mcols] == 0.0)


def test_train_summaries_invariant_to_validation_edge_deletion_and_perturbation() -> None:
    """Deleting or perturbing any validation edge in obs_edges produces bitwise-identical tr_data."""
    node_features, node_type, node_ancestry, edges, mask_cols, num_genes = _make_ad_like_graph(
        esm2_pca_dim=0, num_genes=60, num_tissues=6, seed=99
    )
    scorer = ChannelDecoupledSignedHGT(
        in_dim=node_features.shape[1],
        hidden_dim=32,
        num_heads=2,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        dropout=0.0,
    )
    scorer.freeze()
    allowed = np.arange(num_genes, dtype=np.int64)
    device = torch.device("cpu")

    cache_orig = EgoSubgraphCache(
        num_nodes=node_features.shape[0],
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=edges,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        summary_mask_feat_cols=mask_cols,
    )
    tr_orig, va_orig = build_masked_edge_replay_data(
        edges, cache_orig, scorer, allowed,
        tissue_range=(num_genes, node_features.shape[0]),
        node_ancestry=node_ancestry, device=device, seed=42,
        max_pos_edges=200, neg_null_ratio=0.35, val_frac=0.25,
    )

    val_genes = va_orig["dst_genes"]
    val_edge_mask = (edges.rel_type == REL_GENE_TISSUE) & np.isin(edges.dst, val_genes)
    assert val_edge_mask.sum() > 0

    # 1. Delete all validation target-relation edges
    edges_deleted = edges.subset(np.where(~val_edge_mask)[0])
    cache_deleted = EgoSubgraphCache(
        num_nodes=node_features.shape[0],
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=edges_deleted,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        summary_mask_feat_cols=mask_cols,
    )
    tr_del, _ = build_masked_edge_replay_data(
        edges_deleted, cache_deleted, scorer, allowed,
        tissue_range=(num_genes, node_features.shape[0]),
        node_ancestry=node_ancestry, device=device, seed=42,
        max_pos_edges=200, neg_null_ratio=0.35, val_frac=0.25,
    )

    for key in ("cls_xv", "cls_xu", "tr_xv", "tr_xv_full", "tr_xu", "tr_delta_eta", "cls_dst", "tr_dst"):
        np.testing.assert_array_equal(tr_orig[key], tr_del[key])

    # 2. Perturb signs and betas of all validation target-relation edges
    edges_pert = edges.subset(np.arange(len(edges)))
    edges_pert.sign[val_edge_mask] *= -1.0
    edges_pert.beta[val_edge_mask] *= 2.5
    cache_pert = EgoSubgraphCache(
        num_nodes=node_features.shape[0],
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=edges_pert,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        summary_mask_feat_cols=mask_cols,
    )
    tr_pert, _ = build_masked_edge_replay_data(
        edges_pert, cache_pert, scorer, allowed,
        tissue_range=(num_genes, node_features.shape[0]),
        node_ancestry=node_ancestry, device=device, seed=42,
        max_pos_edges=200, neg_null_ratio=0.35, val_frac=0.25,
    )

    for key in ("cls_xv", "cls_xu", "tr_xv", "tr_xv_full", "tr_xu", "tr_delta_eta", "cls_dst", "tr_dst"):
        np.testing.assert_array_equal(tr_orig[key], tr_pert[key])


def test_ad_self_count_shortcut_eliminated_below_095_auc() -> None:
    """Verify native AD self-count masking removes the dim 9 / dim 43 / dim 44 shortcut.

    On a pure-noise AD-like graph where edges are assigned randomly, an unmasked cache
    leaks `obs_t_counts - masked_edge_count` and achieves near-1.0 validation AUC,
    whereas native EgoSubgraphCache masking yields realistic AUC < 0.95.
    """
    node_features, node_type, node_ancestry, edges, mask_cols, num_genes = _make_ad_like_graph(
        esm2_pca_dim=0, num_genes=240, num_tissues=6, seed=2026
    )
    scorer = ChannelDecoupledSignedHGT(
        in_dim=node_features.shape[1],
        hidden_dim=16,
        num_heads=2,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        dropout=0.0,
    )
    scorer.freeze()
    allowed = np.arange(num_genes, dtype=np.int64)
    device = torch.device("cpu")

    def eval_nonnull_auc(summary_mask_feat_cols):
        cache = EgoSubgraphCache(
            num_nodes=node_features.shape[0],
            node_features=node_features,
            node_type=node_type,
            node_ancestry=node_ancestry,
            edges=edges,
            num_rel_types=4,
            causal_rel_types=CAUSAL_REL_TYPES,
            summary_mask_feat_cols=summary_mask_feat_cols,
        )
        tr, va = build_masked_edge_replay_data(
            edges, cache, scorer, allowed,
            tissue_range=(num_genes, node_features.shape[0]),
            node_ancestry=node_ancestry, device=device, seed=42,
            max_pos_edges=800, neg_null_ratio=0.35, val_frac=0.25,
            include_counterfactual_flips=False,
        )
        X_tr = np.concatenate([tr["cls_xv"], tr["cls_xu"]], axis=1)
        y_tr = (tr["cls_outcome"] != 0).astype(np.int64)
        X_va = np.concatenate([va["cls_xv"], va["cls_xu"]], axis=1)
        y_va = (va["cls_outcome"] != 0).astype(np.int64)
        clf = LogisticRegression(max_iter=500, random_state=42)
        clf.fit(X_tr, y_tr)
        p_va = clf.predict_proba(X_va)[:, 1]
        return float(roc_auc_score(y_va, p_va))

    auc_unmasked = eval_nonnull_auc(None)
    auc_masked = eval_nonnull_auc(mask_cols)
    assert auc_unmasked > 0.95, f"Expected unmasked shortcut AUC > 0.95, got {auc_unmasked:.4f}"
    assert auc_masked < 0.95, f"Expected masked validation AUC < 0.95, got {auc_masked:.4f}"


def test_summary_mask_feat_cols_validation() -> None:
    """Out-of-range summary_mask_feat_cols indices raise ValueError."""
    node_features, node_type, node_ancestry, edges, _, _ = _make_ad_like_graph(
        esm2_pca_dim=0, num_genes=10, num_tissues=2, seed=5
    )
    with pytest.raises(ValueError):
        EgoSubgraphCache(
            num_nodes=node_features.shape[0],
            node_features=node_features,
            node_type=node_type,
            node_ancestry=node_ancestry,
            edges=edges,
            num_rel_types=4,
            summary_mask_feat_cols=[-1],
        )
    with pytest.raises(ValueError):
        EgoSubgraphCache(
            num_nodes=node_features.shape[0],
            node_features=node_features,
            node_type=node_type,
            node_ancestry=node_ancestry,
            edges=edges,
            num_rel_types=4,
            summary_mask_feat_cols=[node_features.shape[1]],
        )


def test_no_legacy_proxy_or_private_summary_calls_remain() -> None:
    """Ensure AD_LEAK_COLS, MaskedEgoCacheProxy, and external _compute_node_summary calls are removed."""
    files_to_check = [
        ROOT / "cefw_act/models/replay_dataset.py",
        ROOT / "cefw_act/scripts/run_v4_gates.py",
        ROOT / "cefw_act/scripts/run_g2_g3_surgical.py",
        ROOT / "cefw_act/scripts/run_stage3_ad_15seed.py",
        ROOT / "cefw_act/scripts/run_canonical_locked.py",
        ROOT / "cefw_act/scripts/run_ad_noshortcut_check.py",
    ]
    for path in files_to_check:
        text = path.read_text()
        assert "AD_LEAK_COLS" not in text, f"Hardcoded AD_LEAK_COLS found in {path}"
        assert "MaskedEgoCacheProxy" not in text, f"Duplicated MaskedEgoCacheProxy found in {path}"
        assert "_compute_node_summary" not in text, f"Private _compute_node_summary call found in {path}"
