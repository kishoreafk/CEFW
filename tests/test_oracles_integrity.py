"""End-to-end split-integrity, deduplication, fit-transform isolation, and post-query tests across all 5 oracles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cefw_act.data.inductive_pipeline import zscore_train_only as _zscore_train_only
from cefw_act.data.proxy_replay import RealT2DProxyReplayOracle
from cefw_act.data.proxy_replay_ad import RealADPrimeKGReplayOracle
from cefw_act.data.proxy_replay_v3 import RealT2DPrimeKGReplayOracle, load_gtex_v10_matrix
from cefw_act.data.proxy_replay_v4 import (
    RealADv4Oracle,
    RealT2Dv4Oracle,
    fit_train_only_esm2_pca,
)
from cefw_act.data.split_verifier import verify_oracle_integrity
from cefw_act.data.synthetic_oracle import EdgeArray, REL_GENE_TISSUE, SyntheticConflictOracle
from tests.conftest import write_synthetic_ad_bundle, write_synthetic_t2d_bundle


def _build_all_real_oracles(t2d_bundle: dict, ad_bundle: dict, seed: int = 42):
    t2d_v2 = RealT2DProxyReplayOracle(
        overlay_dir=t2d_bundle["overlay_dir"],
        seed=seed,
        max_genes=80,
        num_candidates=20,
        num_cal_genes=20,
    )
    t2d_v3 = RealT2DPrimeKGReplayOracle(
        overlay_dir=t2d_bundle["overlay_dir"],
        primekg_dir=t2d_bundle["primekg_dir"],
        gtex_path=t2d_bundle["gtex_path"],
        seed=seed,
        max_genes=80,
        num_candidates=20,
        num_cal_genes=20,
    )
    ad_v3 = RealADPrimeKGReplayOracle(
        ad_overlay_dir=ad_bundle["ad_overlay_dir"],
        gnomad_path=ad_bundle["gnomad_path"],
        primekg_dir=ad_bundle["primekg_dir"],
        gtex_path=ad_bundle["gtex_path"],
        seed=seed,
        max_genes=80,
        num_candidates=20,
        num_cal_genes=20,
    )
    rng = np.random.default_rng(seed + 99)
    esm2_map = {g: rng.normal(0.0, 1.0, size=(32,)).astype(np.float16) for g in t2d_v3.gene_ids}
    t2d_v4 = RealT2Dv4Oracle(
        overlay_dir=t2d_bundle["overlay_dir"],
        primekg_dir=t2d_bundle["primekg_dir"],
        gtex_path=t2d_bundle["gtex_path"],
        esm2_map=esm2_map,
        esm2_pca_dim=8,
        seed=seed,
        max_genes=80,
        num_candidates=20,
        num_cal_genes=20,
    )
    ad_v4 = RealADv4Oracle(
        ad_overlay_dir=ad_bundle["ad_overlay_dir"],
        gnomad_path=ad_bundle["gnomad_path"],
        primekg_dir=ad_bundle["primekg_dir"],
        gtex_path=ad_bundle["gtex_path"],
        esm2_map=esm2_map,
        esm2_pca_dim=8,
        seed=seed,
        max_genes=80,
        num_candidates=20,
        num_cal_genes=20,
    )
    return [t2d_v2, t2d_v3, ad_v3, t2d_v4, ad_v4]


def test_deterministic_seed_splitting_synthetic_and_real(synthetic_t2d_bundle, synthetic_ad_bundle):
    cfg = {
        "num_genes": 120,
        "num_tissues": 40,
        "num_diseases": 30,
        "num_full_edges": 1200,
        "feature_dim": 20,
        "num_train_genes": 60,
        "num_cal_genes": 30,
        "num_candidates": 30,
    }
    s1 = SyntheticConflictOracle(cfg, seed=7)
    s2 = SyntheticConflictOracle(cfg, seed=7)
    s3 = SyntheticConflictOracle(cfg, seed=8)
    assert np.array_equal(s1.train_genes, s2.train_genes)
    assert np.array_equal(s1.cal_genes, s2.cal_genes)
    assert np.array_equal(s1.cand_genes, s2.cand_genes)
    assert not np.array_equal(s1.cand_genes, s3.cand_genes)

    o1 = RealT2Dv4Oracle(
        overlay_dir=synthetic_t2d_bundle["overlay_dir"],
        primekg_dir=synthetic_t2d_bundle["primekg_dir"],
        gtex_path=synthetic_t2d_bundle["gtex_path"],
        seed=11,
        max_genes=80,
        num_candidates=20,
        num_cal_genes=20,
    )
    o2 = RealT2Dv4Oracle(
        overlay_dir=synthetic_t2d_bundle["overlay_dir"],
        primekg_dir=synthetic_t2d_bundle["primekg_dir"],
        gtex_path=synthetic_t2d_bundle["gtex_path"],
        seed=11,
        max_genes=80,
        num_candidates=20,
        num_cal_genes=20,
    )
    o3 = RealT2Dv4Oracle(
        overlay_dir=synthetic_t2d_bundle["overlay_dir"],
        primekg_dir=synthetic_t2d_bundle["primekg_dir"],
        gtex_path=synthetic_t2d_bundle["gtex_path"],
        seed=12,
        max_genes=80,
        num_candidates=20,
        num_cal_genes=20,
    )
    assert np.array_equal(o1.train_genes, o2.train_genes)
    assert np.array_equal(o1.cal_genes, o2.cal_genes)
    assert np.array_equal(o1.cand_genes, o2.cand_genes)
    assert not np.array_equal(o1.cand_genes, o3.cand_genes)


def test_prejoin_deduplication_and_duplicate_target_id_rejection(tmp_path: Path):
    t2d_dup = write_synthetic_t2d_bundle(tmp_path / "t2d_dup", n_genes=80, inject_ot_dup=True, inject_pan_dup=True)
    ad_dup = write_synthetic_ad_bundle(tmp_path / "ad_dup", n_genes=80, inject_ot_dup=True)

    oracles = _build_all_real_oracles(t2d_dup, ad_dup, seed=42)
    for oracle in oracles:
        assert len(oracle.gene_ids) == len(set(oracle.gene_ids))
        oracle.assert_no_leakage()

        # Injecting a duplicate targetId into oracle.gene_ids must fail deterministically
        saved_gid = oracle.gene_ids[1]
        oracle.gene_ids[1] = oracle.gene_ids[0]
        with pytest.raises(AssertionError, match="duplicate targetId"):
            oracle.assert_no_leakage()
        oracle.gene_ids[1] = saved_gid


def test_all_oracles_reject_shared_gene_across_splits(small_synthetic_oracle, synthetic_t2d_bundle, synthetic_ad_bundle):
    all_oracles = [small_synthetic_oracle] + _build_all_real_oracles(synthetic_t2d_bundle, synthetic_ad_bundle, seed=42)
    for oracle in all_oracles:
        oracle.assert_no_leakage()
        orig_cal = oracle.cal_genes.copy()
        oracle.cal_genes = np.sort(np.unique(np.concatenate([oracle.cal_genes, oracle.train_genes[:1]])))
        with pytest.raises(AssertionError, match="split overlap"):
            oracle.assert_no_leakage()
        oracle.cal_genes = orig_cal


def test_real_oracles_heldout_tissue_exclusion_and_injection_failure(synthetic_t2d_bundle, synthetic_ad_bundle):
    real_oracles = _build_all_real_oracles(synthetic_t2d_bundle, synthetic_ad_bundle, seed=42)
    for oracle in real_oracles:
        oracle.assert_no_leakage()
        # Pick the first held-out tissue node ID
        heldout_tid = oracle.tissue_offset + len(oracle.obs_tissues)
        train_g = int(oracle.train_genes[0])
        cal_g = int(oracle.cal_genes[0])

        # Inject a held-out tissue edge onto train_genes -> must fail deterministically
        orig_obs = oracle.obs_edges
        leaked_train = EdgeArray(
            src=np.array([heldout_tid], dtype=np.int64),
            dst=np.array([train_g], dtype=np.int64),
            rel_type=np.array([REL_GENE_TISSUE], dtype=np.int64),
            ancestry=np.array([int(oracle.node_ancestry[heldout_tid])], dtype=np.int64),
            sign=np.array([1.0], dtype=np.float32),
            beta=np.array([0.8], dtype=np.float32),
        )
        oracle.obs_edges = orig_obs.concat(leaked_train)
        with pytest.raises(AssertionError, match="HELD-OUT TISSUE LEAKAGE"):
            oracle.assert_no_leakage()

        # Inject a held-out tissue edge onto cal_genes -> must fail deterministically
        leaked_cal = EdgeArray(
            src=np.array([heldout_tid], dtype=np.int64),
            dst=np.array([cal_g], dtype=np.int64),
            rel_type=np.array([REL_GENE_TISSUE], dtype=np.int64),
            ancestry=np.array([int(oracle.node_ancestry[heldout_tid])], dtype=np.int64),
            sign=np.array([-1.0], dtype=np.float32),
            beta=np.array([0.8], dtype=np.float32),
        )
        oracle.obs_edges = orig_obs.concat(leaked_cal)
        with pytest.raises(AssertionError, match="HELD-OUT TISSUE LEAKAGE"):
            oracle.assert_no_leakage()
        oracle.obs_edges = orig_obs


def test_post_query_invariants_and_leaked_candidate_edge_detection(
    small_synthetic_oracle, synthetic_t2d_bundle, synthetic_ad_bundle
):
    all_oracles = [small_synthetic_oracle] + _build_all_real_oracles(synthetic_t2d_bundle, synthetic_ad_bundle, seed=42)
    for oracle in all_oracles:
        oracle.reset_closed_loop()
        q_pool = oracle.get_unmeasured_queries()
        assert len(q_pool) >= 4

        # Select both a non-null and a null query if available
        nn_ids = np.where(oracle._oracle_outcome != 0)[0]
        null_ids = np.where(oracle._oracle_outcome == 0)[0]
        assert len(nn_ids) >= 2
        batch = np.array([nn_ids[0], null_ids[0]], dtype=np.int64) if len(null_ids) > 0 else nn_ids[:2]

        new_edges, info = oracle.query(batch)
        assert info["num_queried"] == len(batch)
        assert len(new_edges) == info["num_revealed_non_null"]
        oracle.assert_no_leakage()

        # Re-querying an already revealed edge must fail
        with pytest.raises(AssertionError):
            oracle.query(batch[:1])

        # Injecting an unqueried candidate edge into obs_edges must fail assert_no_leakage
        unq_idx = int(nn_ids[1])
        leaked_cand = EdgeArray(
            src=np.array([int(oracle._q_src[unq_idx])], dtype=np.int64),
            dst=np.array([int(oracle._q_dst[unq_idx])], dtype=np.int64),
            rel_type=np.array([int(oracle._q_rel[unq_idx])], dtype=np.int64),
            ancestry=np.array([int(oracle._q_anc[unq_idx])], dtype=np.int64),
            sign=np.array([1.0], dtype=np.float32),
            beta=np.array([0.75], dtype=np.float32),
        )
        orig_obs = oracle.obs_edges
        oracle.obs_edges = orig_obs.concat(leaked_cand)
        with pytest.raises(AssertionError, match="LEAKAGE DETECTED"):
            oracle.assert_no_leakage()
        oracle.obs_edges = orig_obs

        # Reset restores clean initial state
        oracle.reset_closed_loop()
        assert oracle.round_idx == 0
        assert len(oracle.obs_edges) == len(oracle.obs_edges_0)
        verify_oracle_integrity(oracle)


def test_fit_transform_isolation_train_only_normalization_and_pca(synthetic_t2d_bundle):
    rng = np.random.default_rng(77)
    x = rng.normal(2.0, 3.0, size=(80, 12)).astype(np.float32)
    train_idx = np.arange(0, 40, dtype=np.int64)
    heldout_idx = np.arange(40, 80, dtype=np.int64)

    x_pert = x.copy()
    x_pert[heldout_idx] += 5000.0
    z1 = _zscore_train_only(x, train_idx)
    z2 = _zscore_train_only(x_pert, train_idx)
    assert np.allclose(z1[train_idx], z2[train_idx], atol=1e-6)

    # ESM-2 train-only PCA isolation
    gids = [f"ENSG{i:011d}" for i in range(80)]
    esm_a = {g: rng.normal(0.0, 1.0, size=(32,)).astype(np.float16) for g in gids}
    esm_b = {g: (v.copy() if i < 40 else (v + 50.0).astype(np.float16)) for i, (g, v) in enumerate(esm_a.items())}
    p1, _ = fit_train_only_esm2_pca(gids, train_idx, esm_a, n_components=8, seed=42)
    p2, _ = fit_train_only_esm2_pca(gids, train_idx, esm_b, n_components=8, seed=42)
    assert np.allclose(p1[train_idx], p2[train_idx], atol=1e-5)

    # End-to-end RealT2Dv4Oracle GTEx PCA + ESM-2 PCA isolation
    base_o = RealT2Dv4Oracle(
        overlay_dir=synthetic_t2d_bundle["overlay_dir"],
        primekg_dir=synthetic_t2d_bundle["primekg_dir"],
        gtex_path=synthetic_t2d_bundle["gtex_path"],
        seed=42,
        max_genes=80,
        num_candidates=20,
        num_cal_genes=20,
    )
    gtex_mat, gtex_tissues, t_to_col = load_gtex_v10_matrix(synthetic_t2d_bundle["gtex_path"], base_o.gene_ids)
    gtex_pert = gtex_mat.copy()
    held_genes = np.concatenate([base_o.cal_genes, base_o.cand_genes])
    gtex_pert[held_genes] += 100.0

    o_clean = RealT2Dv4Oracle(
        overlay_dir=synthetic_t2d_bundle["overlay_dir"],
        primekg_dir=synthetic_t2d_bundle["primekg_dir"],
        gtex_path=synthetic_t2d_bundle["gtex_path"],
        seed=42,
        max_genes=80,
        num_candidates=20,
        num_cal_genes=20,
        primekg_cache=base_o.primekg_meta,
        gtex_cache=(gtex_mat, gtex_tissues, t_to_col),
    )
    o_pert = RealT2Dv4Oracle(
        overlay_dir=synthetic_t2d_bundle["overlay_dir"],
        primekg_dir=synthetic_t2d_bundle["primekg_dir"],
        gtex_path=synthetic_t2d_bundle["gtex_path"],
        seed=42,
        max_genes=80,
        num_candidates=20,
        num_cal_genes=20,
        primekg_cache=base_o.primekg_meta,
        gtex_cache=(gtex_pert, gtex_tissues, t_to_col),
    )
    # Train-gene GTEx gene PCA-8 (cols 23:31) and tissue-aligned PCA-16 (cols 31:47) must be unaffected
    assert np.allclose(
        o_clean.node_features[o_clean.train_genes, 23:47],
        o_pert.node_features[o_pert.train_genes, 23:47],
        atol=1e-5,
    )
