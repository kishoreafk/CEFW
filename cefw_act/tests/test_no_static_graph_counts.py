"""Regression tests verifying removal of graph-derived counts from static node features.

Ensures:
  1. EgoSubgraphCache computes identical dynamic degree and observed tissue counts
     across get_ego_summaries, get_masked_summary, and get_augmented_summary before
     and after add_edges (including when incoming degree exceeds max_neighbors_hop1).
  2. RealT2Dv4Oracle and RealADv4Oracle exclude static obs_deg, obs_t_counts, and
     edge-derived gene node_ancestry across esm2_pca_dim = 0 and esm2_pca_dim = 32.
  3. Zero static-vs-dynamic count gap across get_masked_summary, get_augmented_summary,
     and get_ego_summaries for both T2D and AD under esm2_pca_dim = 0 and 32.
  4. No script in cefw_act/scripts/ defines AD_LEAK_COLS or MaskedEgoCacheProxy.
  5. ChannelDecoupledSignedHGT and all world models run cleanly with the updated
     oracle.feature_dim and ego_cache.ego_dim.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.proxy_replay_v3 import load_gtex_v10_matrix
from cefw_act.data.proxy_replay_v4 import (
    CAUSAL_REL_TYPES,
    REL_GENE_CTX,
    RealADv4Oracle,
    RealT2Dv4Oracle,
    load_esm2_lookup,
)
from cefw_act.data.synthetic_oracle import (
    ANC_EUR,
    ANC_SAS,
    EdgeArray,
    NODE_DISEASE,
    NODE_GENE,
    NODE_TISSUE,
    REL_GENE_DISEASE,
    REL_GENE_GENE,
    REL_GENE_TISSUE,
)
from cefw_act.models.base_scorer import ChannelDecoupledSignedHGT
from cefw_act.models.baselines_wm import EMAGraphJEPA, VariationalEIGProxy
from cefw_act.models.edit_world_model import CEFWProbabilisticEnsemble, CEFWWorldModel

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "cefw_act" / "cache"


def _make_stub_primekg_cache(num_genes: int, seed: int = 42) -> dict:
    """Deterministic PrimeKG cache fixture for fast testing without edges.csv."""
    rng = np.random.default_rng(seed)
    pkg_deg_feats = rng.uniform(0.0, 2.0, size=(num_genes, 6)).astype(np.float32)
    ppi_pairs = [(i, (i + 1) % num_genes) for i in range(min(num_genes, 60))]
    num_ctx = 6
    ctx_edges = [(i % num_ctx, i, "pathway") for i in range(min(num_genes, 60))]
    return {
        "n_raw_edges": 100,
        "n_stripped_t2d_edges": 0,
        "n_stripped_ad_edges": 0,
        "genes_matched_primekg": num_genes,
        "pkg_deg_feats": pkg_deg_feats,
        "ppi_pairs": ppi_pairs,
        "num_ctx_nodes": num_ctx,
        "ctx_edges": ctx_edges,
    }


def _build_real_oracle(disease: str, esm2_pca_dim: int, max_genes: int = 1200):
    esm2_map = load_esm2_lookup(CACHE_DIR / "esm2_650m") if esm2_pca_dim > 0 else None
    pkg_cache = _make_stub_primekg_cache(max_genes, seed=42)
    if disease == "t2d":
        return RealT2Dv4Oracle(
            overlay_dir=CACHE_DIR / "faim_overlays",
            primekg_dir=CACHE_DIR / "primekg_meta",
            gtex_path=CACHE_DIR / "gtex_v10_median_tpm.gct.gz",
            esm2_map=esm2_map,
            esm2_pca_dim=esm2_pca_dim,
            seed=42,
            max_genes=max_genes,
            num_candidates=100,
            num_cal_genes=150,
            primekg_cache=pkg_cache,
        )
    return RealADv4Oracle(
        ad_overlay_dir=CACHE_DIR / "ad_overlays",
        gnomad_path=CACHE_DIR / "faim_overlays" / "gnomad_v41_primekg_genes.parquet",
        primekg_dir=CACHE_DIR / "primekg_meta",
        gtex_path=CACHE_DIR / "gtex_v10_median_tpm.gct.gz",
        esm2_map=esm2_map,
        esm2_pca_dim=esm2_pca_dim,
        seed=42,
        max_genes=max_genes,
        num_candidates=100,
        num_cal_genes=150,
        primekg_cache=pkg_cache,
    )


def test_ego_cache_dynamic_counts_exact_before_and_after_add_edges():
    """Verify get_ego_summaries, get_masked_summary, and get_augmented_summary match
    identically before and after add_edges, including when degree > max_neighbors_hop1.
    """
    rng = np.random.default_rng(7)
    num_genes = 20
    num_tissues = 6
    num_nodes = num_genes + num_tissues + 1
    feat_dim = 12
    node_features = rng.normal(size=(num_nodes, feat_dim)).astype(np.float32)
    node_type = np.zeros(num_nodes, dtype=np.int64)
    node_type[num_genes : num_genes + num_tissues] = NODE_TISSUE
    node_type[-1] = NODE_DISEASE
    node_ancestry = np.zeros(num_nodes, dtype=np.int64)
    node_ancestry[num_genes + 3 : num_genes + num_tissues] = ANC_SAS

    # Give gene 0 more than max_h1=4 incoming edges (5 PPI + 2 tissue edges)
    target_gene = 0
    src = [1, 2, 3, 4, 5, num_genes + 0, num_genes + 1]
    dst = [target_gene] * len(src)
    rel = [REL_GENE_GENE] * 5 + [REL_GENE_TISSUE] * 2
    anc = [ANC_EUR] * 7
    sgn = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0]
    beta = [0.5, 0.5, 0.5, 0.5, 0.5, 1.2, 0.9]
    edges_0 = EdgeArray(
        np.array(src, dtype=np.int64),
        np.array(dst, dtype=np.int64),
        np.array(rel, dtype=np.int64),
        np.array(anc, dtype=np.int64),
        np.array(sgn, dtype=np.float32),
        np.array(beta, dtype=np.float32),
    )

    cache = EgoSubgraphCache(
        num_nodes=num_nodes,
        node_features=node_features,
        node_type=node_type,
        node_ancestry=node_ancestry,
        edges=edges_0,
        num_rel_types=4,
        max_neighbors_hop1=4,
        max_neighbors_hop2=4,
        causal_rel_types=CAUSAL_REL_TYPES,
    )

    new_t = num_genes + 4
    summary_before = cache.get_ego_summaries([target_gene])[0].copy()
    aug_before = cache.get_augmented_summary(target_gene, new_t, REL_GENE_TISSUE, ANC_SAS, 1.0, 1.5)

    # Check dynamic degree and tissue counts before and after hypothetical augmentation
    np.testing.assert_allclose(summary_before[-2], np.log1p(7), atol=1e-6)
    np.testing.assert_allclose(summary_before[-1], np.log1p(2), atol=1e-6)
    np.testing.assert_allclose(aug_before[-2], np.log1p(8), atol=1e-6)
    np.testing.assert_allclose(aug_before[-1], np.log1p(3), atol=1e-6)

    # Now mutate the cache via add_edges and compare
    new_edge = EdgeArray(
        np.array([new_t], dtype=np.int64),
        np.array([target_gene], dtype=np.int64),
        np.array([REL_GENE_TISSUE], dtype=np.int64),
        np.array([ANC_SAS], dtype=np.int64),
        np.array([1.0], dtype=np.float32),
        np.array([1.5], dtype=np.float32),
    )
    cache.add_edges(new_edge)

    summary_after = cache.get_ego_summaries([target_gene])[0]
    masked_after = cache.get_masked_summary(target_gene, new_t, REL_GENE_TISSUE, ANC_SAS)

    np.testing.assert_allclose(aug_before, summary_after, atol=1e-6)
    np.testing.assert_allclose(masked_after, summary_before, atol=1e-6)


@pytest.mark.parametrize("disease", ["t2d", "ad"])
@pytest.mark.parametrize("esm2_pca_dim", [0, 32])
def test_oracle_and_ego_cache_no_static_vs_dynamic_count_gap(disease: str, esm2_pca_dim: int):
    """Verify clean static features and zero static-vs-dynamic count gap across esm2_pca_dim."""
    oracle = _build_real_oracle(disease, esm2_pca_dim=esm2_pca_dim, max_genes=1200)
    oracle.assert_no_leakage()

    expected_feat_dim = (47 if disease == "t2d" else 39) + esm2_pca_dim + 4
    assert oracle.feature_dim == expected_feat_dim
    assert oracle.node_features.shape == (oracle.num_nodes, expected_feat_dim)

    if disease == "ad":
        # Gene node_ancestry must not be edge-derived
        assert np.all(oracle.node_ancestry[: oracle.num_genes] == 0)
        # Held-out tissues retain intrinsic ANC_SAS metadata
        for i in range(len(oracle.obs_tissues), len(oracle.all_tissues)):
            assert oracle.node_ancestry[oracle.tissue_offset + i] == ANC_SAS

    # Static node_features must not encode obs_deg or obs_t_counts
    obs_deg = np.bincount(oracle.obs_edges_0.dst, minlength=oracle.num_nodes).astype(np.float32)
    log_deg = np.log1p(obs_deg[: oracle.num_genes])
    t_mask = (oracle.obs_edges_0.rel_type == REL_GENE_TISSUE) & (oracle.obs_edges_0.dst < oracle.num_genes)
    obs_t_counts = np.bincount(oracle.obs_edges_0.dst[t_mask], minlength=oracle.num_genes).astype(np.float32)
    for col in range(oracle.feature_dim):
        v = oracle.node_features[: oracle.num_genes, col]
        if float(v.std()) > 1e-6:
            r_deg = abs(float(np.corrcoef(v, log_deg)[0, 1]))
            r_tc = abs(float(np.corrcoef(v, obs_t_counts)[0, 1]))
            assert r_deg < 0.90, f"{disease} esm2={esm2_pca_dim} col {col} leaks obs_deg (|r|={r_deg:.4f})"
            assert r_tc < 0.90, f"{disease} esm2={esm2_pca_dim} col {col} leaks obs_t_counts (|r|={r_tc:.4f})"

    ego = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges,
        num_rel_types=4,
        max_neighbors_hop1=32,
        max_neighbors_hop2=16,
        causal_rel_types=CAUSAL_REL_TYPES,
    )

    # Pick an unmeasured non-null query edge from U_0 to test augment -> add_edges -> mask cycle
    q_pool = oracle.get_unmeasured_queries()
    nn_idx = np.where(oracle._oracle_outcome[q_pool.query_id] != 0)[0]
    assert len(nn_idx) > 0
    qi = int(nn_idx[0])
    qid = int(q_pool.query_id[qi])
    s = int(q_pool.src[qi])
    d = int(q_pool.dst[qi])
    r = int(q_pool.rel_type[qi])
    a = int(q_pool.ancestry[qi])
    sg = float(oracle._oracle_outcome[qid])
    bt = float(oracle._oracle_beta[qid])

    pre = ego.get_ego_summaries([d])[0].copy()
    aug = ego.get_augmented_summary(d, s, r, a, sg, bt)

    # Static prefix is strictly invariant (no static-vs-dynamic count gap)
    np.testing.assert_array_equal(pre[: ego.feat_dim], aug[: ego.feat_dim])

    new_edges, _ = oracle.query(np.array([qid], dtype=np.int64))
    ego.add_edges(new_edges)
    post = ego.get_ego_summaries([d])[0]
    masked = ego.get_masked_summary(d, s, r, a)

    # Exact consistency across all three summary methods before and after add_edges
    np.testing.assert_allclose(aug, post, atol=1e-6)
    np.testing.assert_allclose(masked, pre, atol=1e-6)
    np.testing.assert_array_equal(post[: ego.feat_dim], pre[: ego.feat_dim])
    np.testing.assert_array_equal(masked[: ego.feat_dim], pre[: ego.feat_dim])

    # Dynamic degree & tissue counts increment by 1 when adding a new held-out tissue edge
    deg_before = np.expm1(float(pre[-2]))
    deg_after = np.expm1(float(post[-2]))
    assert pytest.approx(deg_after - deg_before, abs=1e-4) == 1.0
    if oracle.node_type[s] == NODE_TISSUE:
        tc_before = np.expm1(float(pre[-1]))
        tc_after = np.expm1(float(post[-1]))
        assert pytest.approx(tc_after - tc_before, abs=1e-4) == 1.0

    # Verify ChannelDecoupledSignedHGT and all world models run cleanly with new dims
    device = torch.device("cpu")
    scorer = ChannelDecoupledSignedHGT(
        in_dim=oracle.feature_dim,
        hidden_dim=32,
        num_heads=4,
        num_rel_types=4,
        causal_rel_types=CAUSAL_REL_TYPES,
        dropout=0.1,
    )
    sub = ego.extract_local_2hop_tensors([d], device=device)
    logits, _ = scorer.forward_subgraph(
        sub["x"], sub["node_type"], sub["edge_src"], sub["edge_dst"],
        sub["edge_rel"], sub["edge_anc"], sub["edge_sign"], sub["edge_beta"],
        center_idx=sub["center_idx"],
    )
    assert logits.shape == (1,) and torch.isfinite(logits).all()

    xv_t = torch.from_numpy(ego.get_ego_summaries([d, d])).to(device)
    xu_t = torch.from_numpy(ego.get_ego_summaries([s, s])).to(device)
    rt_t = torch.tensor([r, r], dtype=torch.long, device=device)
    at_t = torch.tensor([a, a], dtype=torch.long, device=device)

    det_wm = CEFWWorldModel(ego_dim=ego.ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4)
    ens_wm = CEFWProbabilisticEnsemble(ego_dim=ego.ego_dim, num_members=2, embed_dim=16, hidden_dim=32, num_rel_types=4)
    jepa = EMAGraphJEPA(ego_dim=ego.ego_dim, embed_dim=16, hidden_dim=32, num_rel_types=4)
    go_m = VariationalEIGProxy(ego_dim=ego.ego_dim, latent_dim=16, hidden_dim=32, num_rel_types=4)

    with torch.no_grad():
        out_det = det_wm.predict_outcome_logits(det_wm.encode(xv_t), det_wm.encode(xu_t), rt_t, at_t)
        assert out_det.shape == (2, 3) and torch.isfinite(out_det).all()
        ens_probs, ens_mu, ens_sigma, ens_al, ens_ep = ens_wm.predict_batch(xv_t, xu_t, rt_t, at_t)
        assert ens_probs.shape == (2, 3) and ens_mu.shape == (2, 3) and ens_sigma.shape == (2, 3)
        assert torch.isfinite(ens_probs).all() and torch.isfinite(ens_ep).all() and torch.isfinite(ens_al).all()
        z_jepa = jepa.encode(xv_t)
        assert z_jepa.shape == (2, 16) and torch.isfinite(z_jepa).all()
        go_eig, go_probs = go_m.compute_eig_scores(xv_t, xu_t, rt_t, at_t)
        assert go_eig.shape == (2,) and go_probs.shape == (2, 3) and np.isfinite(go_eig).all()


def test_no_script_defines_ad_leak_cols_or_masked_proxy():
    """Ensure no benchmark script defines AD_LEAK_COLS, MaskedEgoCacheProxy, or _mask_replay_dict."""
    scripts_dir = ROOT / "cefw_act" / "scripts"
    forbidden = ("AD_LEAK_COLS", "MaskedEgoCacheProxy", "_mask_replay_dict")
    for py_file in sorted(scripts_dir.glob("*.py")):
        text = py_file.read_text()
        for token in forbidden:
            assert token not in text, f"Forbidden legacy mask token {token!r} found in {py_file.name}"
