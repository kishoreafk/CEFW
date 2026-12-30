"""Automated unit and static tests for shared split guards and gene-level replay isolation.

Runs deterministically on CPU without GPU hardware or external biological caches.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from cefw_act.data.ego_cache import EgoSubgraphCache
from cefw_act.data.synthetic_oracle import REL_GENE_TISSUE, SyntheticConflictOracle
from cefw_act.models.base_scorer import SignedHGTScorer
from cefw_act.models.calibration import (
    fit_loto_outcome_temp,
    fit_loto_outcome_temp_matched,
)
from cefw_act.models.replay_dataset import build_masked_edge_replay_data
from cefw_act.models.split_guards import validate_allowed_genes, validate_gene_splits

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "cefw_act" / "scripts"

EXPECTED_GUARDED_SCRIPTS = [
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


def _make_small_synthetic_oracle(seed: int = 42) -> SyntheticConflictOracle:
    cfg = {
        "num_genes": 120,
        "num_tissues": 12,
        "num_diseases": 12,
        "num_full_edges": 1400,
        "num_train_genes": 72,
        "num_cal_genes": 24,
        "num_candidates": 24,
        "feature_dim": 20,
        "hide_sas_rate": 0.65,
        "hide_eur_tissue_rate": 0.35,
        "hide_low_deg_boost": 0.15,
        "conflict_candidate_frac": 0.35,
        "null_pool_ratio": 0.35,
        "viability_target_prev": 0.42,
        "oracle_noise_std": 0.15,
    }
    oracle = SyntheticConflictOracle(cfg, seed=seed)
    # Expose obs_tissues for LOTO calibration compatibility
    oracle.obs_tissues = [f"tissue_{i}" for i in range(oracle.num_tissues)]
    return oracle


@pytest.fixture(scope="module")
def small_env():
    torch.manual_seed(42)
    oracle = _make_small_synthetic_oracle(seed=42)
    ego_cache = EgoSubgraphCache(
        num_nodes=oracle.num_nodes,
        node_features=oracle.node_features,
        node_type=oracle.node_type,
        node_ancestry=oracle.node_ancestry,
        edges=oracle.obs_edges_0,
        num_rel_types=4,
        max_neighbors_hop1=16,
        max_neighbors_hop2=8,
    )
    scorer = SignedHGTScorer(
        in_dim=oracle.feature_dim,
        hidden_dim=16,
        num_heads=2,
        num_rel_types=4,
        dropout=0.0,
    )
    scorer.eval()
    return oracle, ego_cache, scorer, torch.device("cpu")


# ---------------------------------------------------------------------------
# 1. Shared split-validation helper tests
# ---------------------------------------------------------------------------


def test_validate_gene_splits_accepts_disjoint():
    validate_gene_splits(
        np.array([0, 1, 2]),
        np.array([3, 4, 5]),
        np.array([6, 7, 8]),
    )


@pytest.mark.parametrize(
    "train,cal,cand,expected_pair",
    [
        ([0, 1, 2], [2, 3, 4], [5, 6, 7], "train_genes & cal_genes"),
        ([0, 1, 2], [3, 4, 5], [1, 6, 7], "train_genes & cand_genes"),
        ([0, 1, 2], [3, 4, 5], [4, 6, 7], "cal_genes & cand_genes"),
    ],
)
def test_validate_gene_splits_rejects_pairwise_overlaps(train, cal, cand, expected_pair):
    with pytest.raises(ValueError, match=expected_pair):
        validate_gene_splits(train, cal, cand)


def test_validate_allowed_genes_guard():
    # Backward-compatible when forbidden_genes is None
    out = validate_allowed_genes([1, 2, 3], forbidden_genes=None, context="test")
    assert np.array_equal(out, np.array([1, 2, 3], dtype=np.int64))

    # Passes when disjoint
    out2 = validate_allowed_genes([1, 2, 3], forbidden_genes=[4, 5], context="test")
    assert np.array_equal(out2, np.array([1, 2, 3], dtype=np.int64))

    # Raises immediately on overlap
    with pytest.raises(ValueError, match="test: allowed genes intersect forbidden_genes"):
        validate_allowed_genes([1, 2, 3], forbidden_genes=[3, 4, 5], context="test")


# ---------------------------------------------------------------------------
# 2. Replay dataset split-guard & gene-grouped splitting tests
# ---------------------------------------------------------------------------


def test_replay_rejects_cal_and_cand_genes(small_env):
    oracle, ego_cache, scorer, device = small_env
    forbidden = np.concatenate([oracle.cal_genes, oracle.cand_genes])
    tissue_range = (oracle.tissue_offset, oracle.disease_offset)

    # Leakage via cal_genes must raise ValueError
    leaked_cal = np.concatenate([oracle.train_genes, oracle.cal_genes[:1]])
    with pytest.raises(ValueError, match="build_masked_edge_replay_data"):
        build_masked_edge_replay_data(
            oracle.obs_edges_0,
            ego_cache,
            scorer,
            leaked_cal,
            tissue_range=tissue_range,
            node_ancestry=oracle.node_ancestry,
            device=device,
            seed=42,
            max_pos_edges=200,
            forbidden_genes=forbidden,
        )

    # Leakage via cand_genes must raise ValueError
    leaked_cand = np.concatenate([oracle.train_genes, oracle.cand_genes[:1]])
    with pytest.raises(ValueError, match="build_masked_edge_replay_data"):
        build_masked_edge_replay_data(
            oracle.obs_edges_0,
            ego_cache,
            scorer,
            leaked_cand,
            tissue_range=tissue_range,
            node_ancestry=oracle.node_ancestry,
            device=device,
            seed=42,
            max_pos_edges=200,
            forbidden_genes=forbidden,
        )


def test_replay_backward_compatible_without_forbidden_genes(small_env):
    oracle, ego_cache, scorer, device = small_env
    tr_data, va_data = build_masked_edge_replay_data(
        oracle.obs_edges_0,
        ego_cache,
        scorer,
        oracle.train_genes,
        tissue_range=(oracle.tissue_offset, oracle.disease_offset),
        node_ancestry=oracle.node_ancestry,
        device=device,
        seed=42,
        max_pos_edges=120,
    )
    assert len(tr_data["cls_outcome"]) > 0
    assert len(va_data["cls_outcome"]) > 0


@pytest.mark.parametrize("include_flips", [True, False])
@pytest.mark.parametrize("tissue_matched_neg", [True, False])
def test_replay_gene_grouped_splitting_zero_gene_overlap(
    small_env, include_flips, tissue_matched_neg
):
    oracle, ego_cache, scorer, device = small_env
    forbidden = np.concatenate([oracle.cal_genes, oracle.cand_genes])
    tr_data, va_data = build_masked_edge_replay_data(
        oracle.obs_edges_0,
        ego_cache,
        scorer,
        oracle.train_genes,
        tissue_range=(oracle.tissue_offset, oracle.disease_offset),
        node_ancestry=oracle.node_ancestry,
        device=device,
        seed=123,
        max_pos_edges=400,
        neg_null_ratio=0.35,
        val_frac=0.25,
        include_counterfactual_flips=include_flips,
        tissue_matched_neg=tissue_matched_neg,
        forbidden_genes=forbidden,
    )

    tr_cls_genes = set(int(g) for g in tr_data["cls_dst"].tolist())
    va_cls_genes = set(int(g) for g in va_data["cls_dst"].tolist())
    tr_tr_genes = set(int(g) for g in tr_data["tr_dst"].tolist())
    va_tr_genes = set(int(g) for g in va_data["tr_dst"].tolist())

    tr_all_genes = tr_cls_genes | tr_tr_genes
    va_all_genes = va_cls_genes | va_tr_genes

    assert len(tr_all_genes) > 0
    assert len(va_all_genes) > 0
    # Zero destination-gene overlap between train and val across pos, neg, and flip records
    assert tr_cls_genes.isdisjoint(va_cls_genes)
    assert tr_tr_genes.isdisjoint(va_tr_genes)
    assert tr_all_genes.isdisjoint(va_all_genes)

    # All genes strictly inside train_genes; zero overlap with cal_genes or cand_genes
    train_set = set(int(g) for g in oracle.train_genes.tolist())
    forbidden_set = set(int(g) for g in forbidden.tolist())
    assert (tr_all_genes | va_all_genes).issubset(train_set)
    assert (tr_all_genes | va_all_genes).isdisjoint(forbidden_set)


def test_replay_gene_grouped_splitting_deterministic(small_env):
    oracle, ego_cache, scorer, device = small_env
    forbidden = np.concatenate([oracle.cal_genes, oracle.cand_genes])
    kwargs = dict(
        obs_edges=oracle.obs_edges_0,
        ego_cache=ego_cache,
        scorer=scorer,
        allowed_dst_genes=oracle.train_genes,
        tissue_range=(oracle.tissue_offset, oracle.disease_offset),
        node_ancestry=oracle.node_ancestry,
        device=device,
        seed=99,
        max_pos_edges=150,
        neg_null_ratio=0.30,
        val_frac=0.20,
        forbidden_genes=forbidden,
    )
    tr_1, va_1 = build_masked_edge_replay_data(**kwargs)
    tr_2, va_2 = build_masked_edge_replay_data(**kwargs)
    for key in tr_1:
        assert np.array_equal(tr_1[key], tr_2[key]), f"Non-deterministic train key: {key}"
        assert np.array_equal(va_1[key], va_2[key]), f"Non-deterministic val key: {key}"


# ---------------------------------------------------------------------------
# 3. Shared LOTO calibration guard tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("loto_fn", [fit_loto_outcome_temp, fit_loto_outcome_temp_matched])
def test_loto_calibration_rejects_forbidden_genes(small_env, loto_fn):
    oracle, ego_cache, _, device = small_env
    forbidden = np.concatenate([oracle.cal_genes, oracle.cand_genes])
    wm_cfg = {"ens_batch_size": 32, "lr": 0.0025, "weight_decay": 0.001}

    leaked_cal = np.concatenate([oracle.train_genes, oracle.cal_genes[:1]])
    with pytest.raises(ValueError, match=loto_fn.__name__):
        loto_fn(
            oracle,
            ego_cache,
            leaked_cal,
            wm_cfg,
            device,
            seed=42,
            max_pos_edges=100,
            loto_epochs=1,
            forbidden_genes=forbidden,
        )

    leaked_cand = np.concatenate([oracle.train_genes, oracle.cand_genes[:1]])
    with pytest.raises(ValueError, match=loto_fn.__name__):
        loto_fn(
            oracle,
            ego_cache,
            leaked_cand,
            wm_cfg,
            device,
            seed=42,
            max_pos_edges=100,
            loto_epochs=1,
            forbidden_genes=forbidden,
        )


@pytest.mark.parametrize("loto_fn", [fit_loto_outcome_temp, fit_loto_outcome_temp_matched])
def test_loto_calibration_runs_with_strict_train_genes(small_env, loto_fn):
    oracle, ego_cache, _, device = small_env
    forbidden = np.concatenate([oracle.cal_genes, oracle.cand_genes])
    wm_cfg = {"ens_batch_size": 32, "lr": 0.0025, "weight_decay": 0.001}

    t_out, audit = loto_fn(
        oracle,
        ego_cache,
        oracle.train_genes,
        wm_cfg,
        device,
        seed=42,
        max_pos_edges=250,
        loto_epochs=1,
        forbidden_genes=forbidden,
    )
    assert np.isfinite(t_out) and t_out > 0.0
    assert "T_out_loto" in audit


# ---------------------------------------------------------------------------
# 4. SyntheticConflictOracle t=0 witness-edge symmetry tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [42, 123, 2026])
def test_synthetic_oracle_t0_witness_edge_symmetry(seed):
    oracle = _make_small_synthetic_oracle(seed=seed)
    validate_gene_splits(oracle.train_genes, oracle.cal_genes, oracle.cand_genes)

    train_set = set(int(g) for g in oracle.train_genes.tolist())
    cal_set = set(int(g) for g in oracle.cal_genes.tolist())
    cand_set = set(int(g) for g in oracle.cand_genes.tolist())

    force_hide_idx = np.where(oracle.all_force_hide == 1)[0]
    assert len(force_hide_idx) > 0

    cal_force = [i for i in force_hide_idx if int(oracle.full_edges.dst[i]) in cal_set]
    cand_force = [i for i in force_hide_idx if int(oracle.full_edges.dst[i]) in cand_set]
    train_force = [i for i in force_hide_idx if int(oracle.full_edges.dst[i]) in train_set]

    assert len(cal_force) > 0
    assert len(cand_force) > 0
    assert len(train_force) > 0

    # 0% of force-hidden witness edges revealed at t=0 for BOTH cal_genes and cand_genes
    cal_revealed = sum(not bool(oracle.is_hidden_0[i]) for i in cal_force)
    cand_revealed = sum(not bool(oracle.is_hidden_0[i]) for i in cand_force)
    train_revealed = sum(not bool(oracle.is_hidden_0[i]) for i in train_force)

    assert cal_revealed == 0, f"cal_genes revealed {cal_revealed}/{len(cal_force)} witness edges at t=0"
    assert cand_revealed == 0, f"cand_genes revealed {cand_revealed}/{len(cand_force)} witness edges at t=0"
    assert train_revealed > 0, "Expected ~30% of train_genes force-hidden witness edges revealed at t=0"

    # Cross-check directly against obs_edges_0 edge keys as well
    obs0_keys = set(
        zip(
            oracle.obs_edges_0.src.tolist(),
            oracle.obs_edges_0.dst.tolist(),
            oracle.obs_edges_0.rel_type.tolist(),
            oracle.obs_edges_0.ancestry.tolist(),
        )
    )
    for idx in cal_force + cand_force:
        key = (
            int(oracle.full_edges.src[idx]),
            int(oracle.full_edges.dst[idx]),
            int(oracle.full_edges.rel_type[idx]),
            int(oracle.full_edges.ancestry[idx]),
        )
        assert key not in obs0_keys


# ---------------------------------------------------------------------------
# 5. Static AST compliance tests across all 11 run_*.py scripts + diag_ad_ecsc.py
# ---------------------------------------------------------------------------


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _expr_references_attr(node: ast.AST, attr_name: str) -> bool:
    return any(
        isinstance(sub, ast.Attribute) and sub.attr == attr_name
        for sub in ast.walk(node)
    )


def test_all_runner_scripts_present():
    run_scripts = sorted(p.name for p in SCRIPTS_DIR.glob("run_*.py"))
    expected_runs = sorted(s for s in EXPECTED_GUARDED_SCRIPTS if s.startswith("run_"))
    assert run_scripts == expected_runs
    assert (SCRIPTS_DIR / "diag_ad_ecsc.py").is_file()


@pytest.mark.parametrize("script_name", EXPECTED_GUARDED_SCRIPTS)
def test_script_enforces_split_guards_and_no_cal_leakage(script_name):
    script_path = SCRIPTS_DIR / script_name
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))

    # 1) No local duplicate definition of LOTO calibration functions
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            assert node.name not in (
                "fit_loto_outcome_temp",
                "fit_loto_outcome_temp_matched",
            ), f"{script_name} should import {node.name} from cefw_act.models.calibration"

    # 2) Assignment to `allowed` must never reference `cal_genes` or `cand_genes`
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            target_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "allowed" in target_names:
                assert not _expr_references_attr(node.value, "cal_genes"), (
                    f"{script_name}:{node.lineno} assigns cal_genes into `allowed`"
                )
                assert not _expr_references_attr(node.value, "cand_genes"), (
                    f"{script_name}:{node.lineno} assigns cand_genes into `allowed`"
                )

    # 3) Every replay and LOTO calibration call must pass `forbidden_genes` and never pass `cal_genes` as allowed
    guarded_calls = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name in (
                "build_masked_edge_replay_data",
                "fit_loto_outcome_temp",
                "fit_loto_outcome_temp_matched",
            ):
                guarded_calls += 1
                kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                assert "forbidden_genes" in kw_names, (
                    f"{script_name}:{node.lineno} calls {name} without forbidden_genes"
                )
                # Check positional allowed argument (idx 3 for replay, idx 2 for LOTO)
                allowed_arg_idx = 3 if name == "build_masked_edge_replay_data" else 2
                if len(node.args) > allowed_arg_idx:
                    arg_expr = node.args[allowed_arg_idx]
                    assert not _expr_references_attr(arg_expr, "cal_genes"), (
                        f"{script_name}:{node.lineno} passes cal_genes into {name}"
                    )
                for kw in node.keywords:
                    if kw.arg in ("allowed_dst_genes", "allowed_genes"):
                        assert not _expr_references_attr(kw.value, "cal_genes"), (
                            f"{script_name}:{node.lineno} passes cal_genes into {name}"
                        )

    assert guarded_calls >= 1, f"Expected at least one replay/LOTO call in {script_name}"
