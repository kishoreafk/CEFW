"""Regression tests for Track 1B strict split, inductive preprocessing, and calibration leakage isolation.

Covers:
  1. `fit_tissue_pca_zscore` and `fit_inductive_gtex_features` held-out tissue + non-tr_fit isolation.
  2. `fit_apply_log1p_max_scale` and `obs_deg` train-only max-normalization with safe clipping.
  3. `aggregate_train_only_node_features` invariance to non-tr_fit gene perturbations.
  4. `split_train_genes_three_way` single-source `oracle.tr_fit` ownership.
  5. Runtime `verify_oracle_integrity` pass/fail checks on injected split overlaps and edge leaks.
  6. Static AST audits across all 5 data oracles, all 12 runner scripts, and all 9 multi-GPU workers.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from cefw_act.data.inductive_pipeline import (
    aggregate_train_only_node_features,
    fit_inductive_gtex_features,
)
from cefw_act.data.split_transforms import (
    apply_log1p_max_scale,
    fit_apply_log1p_max_scale,
    fit_log1p_max_scale,
    fit_tissue_pca_zscore,
    split_gene_indices,
)
from cefw_act.data.split_verifier import verify_oracle_integrity
from cefw_act.data.splits import split_train_genes_three_way
from cefw_act.data.synthetic_oracle import EdgeArray, REL_GENE_TISSUE, SyntheticConflictOracle

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "cefw_act" / "data"
SCRIPTS_DIR = REPO_ROOT / "cefw_act" / "scripts"

ALL_FIVE_ORACLE_FILES = [
    "proxy_replay.py",
    "proxy_replay_ad.py",
    "proxy_replay_v3.py",
    "proxy_replay_v4.py",
    "synthetic_oracle.py",
]

ALL_TWELVE_RUNNERS = [
    "run_g2_g3_surgical.py",
    "run_canonical_locked.py",
    "run_ad_noshortcut_check.py",
    "run_v4_gates.py",
    "run_stage1_sanity.py",
    "run_stage2_synthetic.py",
    "run_stage3_proxy_replay.py",
    "run_stage3_v3_primekg.py",
    "run_stage3_v3_1_mondrian.py",
    "run_stage3_v3_2_t2d_15seed.py",
    "run_stage3_ad_15seed.py",
    "diag_ad_ecsc.py",
]

EXPECTED_MULTI_GPU_WORKERS = {
    ("run_g2_g3_surgical.py", "_run_surgical_seed"),
    ("run_v4_gates.py", "_run_g1_seed"),
    ("run_v4_gates.py", "_run_g2_seed"),
    ("run_stage3_v3_2_t2d_15seed.py", "_run_stage3_t2d_seed"),
    ("run_stage2_synthetic.py", "_run_stage2_seed"),
    ("run_stage3_ad_15seed.py", "_run_stage3_ad_seed"),
    ("run_stage3_proxy_replay.py", "_run_stage3_proxy_seed"),
    ("run_stage3_v3_1_mondrian.py", "_run_stage3_v3_1_seed"),
    ("run_stage3_v3_primekg.py", "_run_stage3_v3_seed"),
}


def _make_small_synthetic_oracle(seed: int = 42) -> SyntheticConflictOracle:
    cfg = {
        "num_genes": 120,
        "num_tissues": 10,
        "num_diseases": 10,
        "num_full_edges": 1200,
        "num_train_genes": 72,
        "num_cal_genes": 24,
        "num_candidates": 24,
        "feature_dim": 20,
        "hide_sas_rate": 0.60,
        "hide_eur_tissue_rate": 0.35,
        "hide_low_deg_boost": 0.15,
        "conflict_candidate_frac": 0.35,
        "null_pool_ratio": 0.35,
        "viability_target_prev": 0.42,
        "oracle_noise_std": 0.15,
    }
    return SyntheticConflictOracle(cfg, seed=seed)


# ---------------------------------------------------------------------------
# 1. Held-out tissue & non-tr_fit gene isolation in tissue PCA & GTEx pipeline
# ---------------------------------------------------------------------------


def test_fit_tissue_pca_zscore_excludes_heldout_tissues_and_non_tr_fit_genes():
    rng = np.random.default_rng(7)
    n_genes, n_tissues = 80, 14
    gtex = np.abs(rng.normal(2.0, 1.0, size=(n_genes, n_tissues))).astype(np.float32)
    splits = split_gene_indices(n_genes, num_candidates=16, num_cal_genes=16, rng=np.random.default_rng(11))

    obs_cols = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int64)
    heldout_cols = np.array([10, 11, 12, 13], dtype=np.int64)

    # Perturb BOTH held-out GTEx tissue columns AND all non-tr_fit genes (tr_val, cal_genes, cand_genes)
    gtex_pert = gtex.copy()
    gtex_pert[:, heldout_cols] = rng.uniform(50.0, 500.0, size=(n_genes, len(heldout_cols))).astype(np.float32)
    non_fit = np.concatenate([splits.tr_val, splits.cal_genes, splits.cand_genes])
    gtex_pert[non_fit, :] = rng.uniform(100.0, 900.0, size=(len(non_fit), n_tissues)).astype(np.float32)

    proj_a, params_a = fit_tissue_pca_zscore(
        gtex, splits.tr_fit, n_components=6, seed=42, obs_tissue_idx=obs_cols
    )
    proj_b, params_b = fit_tissue_pca_zscore(
        gtex_pert, splits.tr_fit, n_components=6, seed=42, obs_tissue_idx=obs_cols
    )
    proj_c, params_c = fit_tissue_pca_zscore(
        gtex_pert, splits.tr_fit, n_components=6, seed=42, exclude_tissue_idx=heldout_cols
    )

    # Bit-identical fitted parameters and observed-tissue projections
    np.testing.assert_array_equal(params_a.mean, params_b.mean)
    np.testing.assert_array_equal(params_a.pca.components_, params_b.pca.components_)
    np.testing.assert_array_equal(params_a.zscore.mean, params_b.zscore.mean)
    np.testing.assert_array_equal(params_a.zscore.std, params_b.zscore.std)
    np.testing.assert_array_equal(proj_a[obs_cols], proj_b[obs_cols])

    # exclude_tissue_idx produces identical results to obs_tissue_idx
    np.testing.assert_array_equal(proj_b, proj_c)
    np.testing.assert_array_equal(params_b.pca.components_, params_c.pca.components_)

    # Rejects specifying both obs_tissue_idx and exclude_tissue_idx
    with pytest.raises(ValueError, match="at most one"):
        fit_tissue_pca_zscore(
            gtex, splits.tr_fit, n_components=4, obs_tissue_idx=obs_cols, exclude_tissue_idx=heldout_cols
        )


def test_fit_inductive_gtex_features_bit_identical_under_heldout_and_eval_gene_perturbation():
    rng = np.random.default_rng(19)
    n_genes, n_tissues = 90, 12
    gtex = np.abs(rng.normal(1.5, 0.8, size=(n_genes, n_tissues))).astype(np.float32)
    gtex_tissues = [f"GTEX_T{i}" for i in range(n_tissues)]
    t_to_col = {t: i for i, t in enumerate(gtex_tissues)}
    eqtl_to_gtex = {f"eqtl_{i}": f"GTEX_T{i}" for i in range(n_tissues)}
    obs_tissues = [f"eqtl_{i}" for i in range(9)]
    heldout_tissues = [f"eqtl_{i}" for i in range(9, 12)]

    splits = split_gene_indices(n_genes, num_candidates=18, num_cal_genes=18, rng=np.random.default_rng(23))
    non_fit = np.concatenate([splits.tr_val, splits.cal_genes, splits.cand_genes])

    gtex_pert = gtex.copy()
    gtex_pert[:, 9:12] = rng.uniform(200.0, 800.0, size=(n_genes, 3)).astype(np.float32)
    gtex_pert[non_fit, :] = rng.uniform(100.0, 400.0, size=(len(non_fit), n_tissues)).astype(np.float32)

    t_pca1, g_pca1, gt_pca1, p1 = fit_inductive_gtex_features(
        gtex, gtex_tissues, t_to_col, splits.tr_fit, obs_tissues, heldout_tissues, eqtl_to_gtex,
        seed=42, tissue_pca_dim=6, gene_pca_dim=4, return_params=True,
    )
    t_pca2, g_pca2, gt_pca2, p2 = fit_inductive_gtex_features(
        gtex_pert, gtex_tissues, t_to_col, splits.tr_fit, obs_tissues, heldout_tissues, eqtl_to_gtex,
        seed=42, tissue_pca_dim=6, gene_pca_dim=4, return_params=True,
    )

    np.testing.assert_array_equal(p1["tissue_pca_params"].mean, p2["tissue_pca_params"].mean)
    np.testing.assert_array_equal(
        p1["tissue_pca_params"].pca.components_, p2["tissue_pca_params"].pca.components_
    )
    np.testing.assert_array_equal(
        p1["gene_pca8_params"].pca.components_, p2["gene_pca8_params"].pca.components_
    )
    np.testing.assert_array_equal(
        p1["gene_t_pca16_zscore_params"].mean, p2["gene_t_pca16_zscore_params"].mean
    )
    np.testing.assert_array_equal(
        p1["gene_t_pca16_zscore_params"].std, p2["gene_t_pca16_zscore_params"].std
    )
    np.testing.assert_array_equal(t_pca1[:9], t_pca2[:9])
    np.testing.assert_array_equal(g_pca1[splits.tr_fit], g_pca2[splits.tr_fit])
    np.testing.assert_array_equal(gt_pca1[splits.tr_fit], gt_pca2[splits.tr_fit])


# ---------------------------------------------------------------------------
# 2. Train-only obs_deg log1p max-normalization & safe clipping
# ---------------------------------------------------------------------------


def test_fit_apply_log1p_max_scale_isolates_non_tr_fit_and_clips():
    deg = np.array([1, 3, 5, 7, 2, 4, 1000, 5000, 99999], dtype=np.float32)
    tr_fit = np.array([0, 1, 2, 3], dtype=np.int64)

    deg_pert = deg.copy()
    deg_pert[4:] = np.array([50, 900, 12345, 888888, 9999999], dtype=np.float32)

    scaled1, scale1 = fit_apply_log1p_max_scale(deg, tr_fit)
    scaled2, scale2 = fit_apply_log1p_max_scale(deg_pert, tr_fit)

    assert scale1 == scale2 == fit_log1p_max_scale(deg, tr_fit)
    np.testing.assert_array_equal(scaled1[tr_fit], scaled2[tr_fit])
    np.testing.assert_array_equal(scaled1, apply_log1p_max_scale(deg, scale1))
    assert float(scaled1.min()) >= 0.0
    assert float(scaled1.max()) <= 1.0
    assert float(scaled2.max()) <= 1.0


def test_synthetic_oracle_obs_deg_scale_computed_strictly_on_tr_fit():
    oracle = _make_small_synthetic_oracle(seed=42)
    obs_deg = np.bincount(oracle.obs_edges_0.dst, minlength=oracle.num_nodes).astype(np.float32)
    expected_scale = max(float(np.log1p(obs_deg[oracle.tr_fit]).max()), 1.0)
    assert oracle.obs_deg_scale == expected_scale

    deg_col = oracle.node_features[:, oracle.feature_dim - 1]
    assert float(deg_col.min()) >= 0.0
    assert float(deg_col.max()) <= 1.0
    expected_col = np.clip(np.log1p(obs_deg) / expected_scale, 0.0, 1.0).astype(np.float32)
    np.testing.assert_array_equal(deg_col, expected_col)


# ---------------------------------------------------------------------------
# 3. Non-gene node feature aggregation invariance to non-tr_fit genes
# ---------------------------------------------------------------------------


def test_aggregate_train_only_node_features_bit_identical_under_eval_perturbation():
    rng = np.random.default_rng(31)
    num_genes = 20
    num_nodes = 25  # 0..19 genes, 20..21 obs tissues, 22 heldout tissue, 23 eur panel, 24 ctx
    core_dim = 8

    splits = split_gene_indices(num_genes, num_candidates=4, num_cal_genes=4, rng=np.random.default_rng(5))
    nf1 = np.zeros((num_nodes, core_dim + 2), dtype=np.float32)
    nf1[:num_genes, :core_dim] = rng.normal(0.0, 1.0, size=(num_genes, core_dim)).astype(np.float32)

    nf2 = nf1.copy()
    non_fit = np.concatenate([splits.tr_val, splits.cal_genes, splits.cand_genes])
    nf2[non_fit, :core_dim] = 999.0

    # Edges connecting tissues/EUR/ctx to both tr_fit and non-tr_fit genes
    src = np.array([20, 20, 21, 21, 23, 23], dtype=np.int64)
    dst = np.array(
        [splits.tr_fit[0], splits.cal_genes[0], splits.tr_fit[1], splits.cand_genes[0], splits.tr_fit[2], splits.tr_val[0]],
        dtype=np.int64,
    )
    edges = EdgeArray(
        src=src,
        dst=dst,
        rel_type=np.full(len(src), REL_GENE_TISSUE, dtype=np.int64),
        ancestry=np.zeros(len(src), dtype=np.int64),
        sign=np.ones(len(src), dtype=np.float32),
        beta=np.ones(len(src), dtype=np.float32),
    )
    tissue_to_nid = {"t0": 20, "t1": 21, "t_ho": 22}
    ctx_genes = {24: [int(splits.tr_fit[0]), int(splits.cal_genes[0]), int(splits.cand_genes[0])]}

    for nf in (nf1, nf2):
        aggregate_train_only_node_features(
            node_features=nf,
            obs_edges_0=edges,
            train_genes=splits.tr_fit,
            num_genes=num_genes,
            core_dim=core_dim,
            tissue_to_nid=tissue_to_nid,
            obs_tissues=["t0", "t1"],
            heldout_tissues=["t_ho"],
            tissue_core_end=core_dim,
            ctx_genes=ctx_genes,
            eur_panel_id=23,
            eur_core_end=core_dim,
        )

    np.testing.assert_array_equal(nf1[num_genes:], nf2[num_genes:])


# ---------------------------------------------------------------------------
# 4. Single-source oracle.tr_fit ownership in split_train_genes_three_way
# ---------------------------------------------------------------------------


def test_split_train_genes_three_way_preserves_oracle_tr_fit_ownership():
    oracle = _make_small_synthetic_oracle(seed=42)
    fit1, vsel1, tcal1 = split_train_genes_three_way(
        oracle.train_genes, seed=42, tr_fit=oracle.tr_fit, tr_val=oracle.tr_val
    )
    fit2, vsel2, tcal2 = split_train_genes_three_way(
        oracle.train_genes, seed=42, tr_fit=oracle.tr_fit, tr_val=oracle.tr_val
    )

    np.testing.assert_array_equal(fit1, oracle.tr_fit)
    np.testing.assert_array_equal(fit1, fit2)
    np.testing.assert_array_equal(vsel1, vsel2)
    np.testing.assert_array_equal(tcal1, tcal2)
    assert set(vsel1.tolist()) | set(tcal1.tolist()) == set(oracle.tr_val.tolist())
    assert set(vsel1.tolist()).isdisjoint(set(tcal1.tolist()))
    assert set(fit1.tolist()).isdisjoint(set(vsel1.tolist()) | set(tcal1.tolist()))

    # Overlapping tr_fit/tr_val raises immediately
    bad_val = np.concatenate([oracle.tr_val, oracle.tr_fit[:1]])
    with pytest.raises(ValueError, match="Split overlap"):
        split_train_genes_three_way(oracle.train_genes, seed=42, tr_fit=oracle.tr_fit, tr_val=bad_val)


# ---------------------------------------------------------------------------
# 5. Runtime verify_oracle_integrity checks on injected split overlap
# ---------------------------------------------------------------------------


def test_verify_oracle_integrity_detects_injected_tr_fit_overlap():
    oracle = _make_small_synthetic_oracle(seed=42)
    verify_oracle_integrity(oracle, train_fit_genes=oracle.tr_fit, val_genes=oracle.tr_val)

    # Inject overlap between tr_fit and cal_genes
    bad_fit = np.concatenate([oracle.tr_fit, oracle.cal_genes[:1]])
    with pytest.raises(AssertionError, match="split overlap"):
        verify_oracle_integrity(oracle, train_fit_genes=bad_fit, val_genes=oracle.tr_val)


# ---------------------------------------------------------------------------
# 6. Static AST audits across all 5 data oracles and all 12 runners / 9 workers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("oracle_file", ALL_FIVE_ORACLE_FILES)
def test_data_oracle_static_no_global_obs_deg_max_and_tr_fit_aggregation(oracle_file):
    src = (DATA_DIR / oracle_file).read_text(encoding="utf-8")
    assert "np.log1p(obs_deg).max()" not in src, (
        f"{oracle_file} still normalizes obs_deg by global max instead of tr_fit"
    )
    tree = ast.parse(src, filename=oracle_file)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
            if fn == "aggregate_train_only_node_features":
                for kw in node.keywords:
                    if kw.arg == "train_genes":
                        val_src = ast.unparse(kw.value)
                        assert val_src == "self.tr_fit", (
                            f"{oracle_file}:{node.lineno} passes train_genes={val_src} "
                            "instead of self.tr_fit to aggregate_train_only_node_features"
                        )
    assert "verify_oracle_integrity" in src, f"{oracle_file} must invoke verify_oracle_integrity"


@pytest.mark.parametrize("script_name", ALL_TWELVE_RUNNERS)
def test_runner_static_no_seed_101_no_contiguous_slice_and_tr_fit_allowed(script_name):
    src = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=script_name)

    assert "seed + 101" not in src, f"{script_name} still contains independent `seed + 101` re-split"
    assert "permutation(oracle.train_genes)" not in src, (
        f"{script_name} still re-permutes oracle.train_genes instead of reusing oracle.tr_fit/tr_val"
    )
    assert "oracle.train_genes[:" not in src, f"{script_name} still contiguously slices oracle.train_genes"
    assert "verify_oracle_integrity" in src, f"{script_name} must enforce verify_oracle_integrity"

    # Every assignment to `allowed` must strictly use oracle.tr_fit (zero cal_genes / tr_val leak)
    allowed_assigns = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "allowed" in targets:
                allowed_assigns += 1
                val_src = ast.unparse(node.value)
                assert val_src == "oracle.tr_fit", (
                    f"{script_name}:{node.lineno} sets allowed = {val_src}; expected oracle.tr_fit"
                )
    assert allowed_assigns >= 1, f"Expected at least one `allowed = oracle.tr_fit` in {script_name}"


def test_all_nine_multi_gpu_workers_enforce_verifier_and_tr_fit_isolation():
    found_workers = set()
    for script_name in ALL_TWELVE_RUNNERS:
        src = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=script_name)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("_run_"):
                found_workers.add((script_name, node.name))
                fn_src = ast.get_source_segment(src, node) or ""
                assert "verify_oracle_integrity" in fn_src, (
                    f"Multi-GPU worker {script_name}:{node.name} missing verify_oracle_integrity guard"
                )
                assert "seed + 101" not in fn_src, (
                    f"Multi-GPU worker {script_name}:{node.name} contains seed + 101 re-split"
                )
                assert "allowed = oracle.tr_fit" in fn_src, (
                    f"Multi-GPU worker {script_name}:{node.name} must set allowed = oracle.tr_fit"
                )
                assert "forbidden_genes" in fn_src, (
                    f"Multi-GPU worker {script_name}:{node.name} must pass forbidden_genes"
                )

    assert found_workers == EXPECTED_MULTI_GPU_WORKERS
