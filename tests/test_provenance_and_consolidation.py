"""Unit tests for Wave 3 helper consolidation shims and report provenance checks."""

from __future__ import annotations

import copy
import importlib
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cefw_act import provenance as prov_mod
from cefw_act import seeding as canonical_seeding
from cefw_act.data import split_transforms as canonical_transforms
from cefw_act.data import split_verifier as canonical_verifier
from cefw_act.data.synthetic_oracle import EdgeArray


REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = REPO_ROOT / "cefw_act" / "reports"


# ---------------------------------------------------------------------------
# 1. Single-source shim delegation, DeprecationWarning, and parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shim_name,expected_target",
    [
        ("cefw_act.reproducibility", "cefw_act.seeding"),
        ("cefw_act.data.splits", "cefw_act.data.split_verifier"),
        ("cefw_act.models.split_guards", "cefw_act.data.split_verifier"),
        ("cefw_act.data.inductive_pipeline", "cefw_act.data.split_transforms"),
    ],
)
def test_shim_modules_emit_deprecation_warning_on_import(
    shim_name: str, expected_target: str
) -> None:
    mod = importlib.import_module(shim_name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        importlib.reload(mod)
    dep_msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_msgs, f"{shim_name} did not emit DeprecationWarning on reload"
    assert any(expected_target in msg for msg in dep_msgs), (
        f"Expected {expected_target!r} in DeprecationWarning for {shim_name}, got: {dep_msgs}"
    )


def test_seeding_shim_delegation_and_rng_parity() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import cefw_act.reproducibility as repro_shim

    assert repro_shim.make_policy_rng is canonical_seeding.make_policy_rng
    assert repro_shim.split_train_val_genes is canonical_seeding.split_train_val_genes

    rng_a = canonical_seeding.make_policy_rng(42, "cefw_canonical")
    rng_b = repro_shim.make_policy_rng(42, "cefw_canonical")
    assert np.array_equal(rng_a.random(16), rng_b.random(16))

    genes = np.arange(100, dtype=np.int64)
    fit_a, val_a = canonical_seeding.split_train_val_genes(genes, seed=7, fit_fraction=0.8)
    fit_b, val_b = repro_shim.split_train_val_genes(genes, seed=7, fit_fraction=0.8)
    assert np.array_equal(fit_a, fit_b)
    assert np.array_equal(val_a, val_b)
    assert len(set(fit_a.tolist()) & set(val_a.tolist())) == 0


def test_split_verifier_shims_delegation_and_three_way_ownership_parity() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import cefw_act.data.splits as splits_shim
        import cefw_act.models.split_guards as guards_shim

    assert splits_shim.assert_disjoint_splits is canonical_verifier.assert_disjoint_splits
    assert splits_shim.split_train_genes_three_way is canonical_verifier.split_train_genes_three_way
    assert splits_shim.assert_disjoint_replay_splits is canonical_verifier.assert_disjoint_replay_splits
    assert guards_shim.validate_gene_splits is canonical_verifier.validate_gene_splits
    assert guards_shim.validate_allowed_genes is canonical_verifier.validate_allowed_genes

    train_genes = np.arange(60, dtype=np.int64)
    tr_fit_owned = np.arange(0, 40, dtype=np.int64)
    tr_val_owned = np.arange(40, 60, dtype=np.int64)

    f1, v1, c1 = canonical_verifier.split_train_genes_three_way(
        train_genes, seed=123, tr_fit=tr_fit_owned, tr_val=tr_val_owned
    )
    f2, v2, c2 = splits_shim.split_train_genes_three_way(
        train_genes, seed=123, tr_fit=tr_fit_owned, tr_val=tr_val_owned
    )
    assert np.array_equal(f1, tr_fit_owned)
    assert np.array_equal(f1, f2)
    assert np.array_equal(v1, v2)
    assert np.array_equal(c1, c2)

    # Preserve ValueError semantics on overlaps
    with pytest.raises(ValueError, match="overlap"):
        splits_shim.assert_disjoint_splits(a=np.array([1, 2]), b=np.array([2, 3]))
    with pytest.raises(ValueError, match="leakage"):
        guards_shim.validate_gene_splits([0, 1], [1, 2], [3, 4])
    with pytest.raises(ValueError, match="forbidden"):
        guards_shim.validate_allowed_genes([0, 1, 2], forbidden_genes=[2, 3], context="test")


def test_inductive_pipeline_shim_delegation_and_transform_parity() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import cefw_act.data.inductive_pipeline as ind_shim

    for fn_name in (
        "zscore_train_only",
        "train_only_median_threshold",
        "train_only_quantile_labels",
        "split_gene_universe",
        "select_inductive_gene_universe",
        "cap_primekg_context_edges",
        "fit_inductive_gtex_features",
        "aggregate_train_only_node_features",
    ):
        assert getattr(ind_shim, fn_name) is getattr(canonical_transforms, fn_name), fn_name

    rng = np.random.default_rng(19)
    x = rng.normal(3.0, 2.0, size=(40, 6)).astype(np.float32)
    train_idx = np.arange(25, dtype=np.int64)

    z_ind = ind_shim.zscore_train_only(x, train_idx, clip=5.0)
    z_can, _ = canonical_transforms.fit_apply_zscore(x, train_idx, clip=5.0)
    assert np.array_equal(z_ind, z_can)

    # 0-column edge case preserved
    x_empty = np.zeros((10, 0), dtype=np.float32)
    assert ind_shim.zscore_train_only(x_empty, np.arange(5)).shape == (10, 0)

    vals = rng.uniform(0.0, 10.0, size=40)
    assert ind_shim.train_only_median_threshold(vals, train_idx) == canonical_transforms.fit_median_threshold(
        vals, train_idx
    )
    lbl_ind, thr_ind = ind_shim.train_only_quantile_labels(vals, train_idx, q=0.7)
    lbl_can, thr_can = canonical_transforms.fit_apply_quantile_threshold(vals, train_idx, q=0.7, op=">=")
    assert thr_ind == thr_can
    assert np.array_equal(lbl_ind, lbl_can)

    # Bit-for-bit RNG parity for split_gene_universe vs split_gene_indices(val_frac=0.0)
    tr_a, cal_a, cand_a = ind_shim.split_gene_universe(50, 10, 10, np.random.default_rng(99))
    sp_b = canonical_transforms.split_gene_indices(50, 10, 10, np.random.default_rng(99), val_frac=0.0)
    assert np.array_equal(tr_a, sp_b.train_genes)
    assert np.array_equal(cal_a, sp_b.cal_genes)
    assert np.array_equal(cand_a, sp_b.cand_genes)

    # Verify fit_tissue_pca_zscore and fit_apply_log1p_max_scale remain intact on canonical module
    gtex_mat = rng.uniform(0.0, 5.0, size=(30, 8)).astype(np.float32)
    t_pca, _ = canonical_transforms.fit_tissue_pca_zscore(
        gtex_mat, np.arange(20), n_components=4, seed=42, obs_tissue_idx=np.arange(6)
    )
    assert t_pca.shape == (8, 4)
    scaled, scale = canonical_transforms.fit_apply_log1p_max_scale(vals, train_idx)
    assert scaled.shape == vals.shape and scale >= 1.0


def test_no_raw_np_random_seed_in_stage1_or_multi_gpu() -> None:
    for rel in ("cefw_act/scripts/run_stage1_sanity.py", "cefw_act/multi_gpu.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "np.random.seed(" not in src, f"Found raw np.random.seed in {rel}"
        assert "seed_all" in src, f"Expected canonical seed_all in {rel}"


# ---------------------------------------------------------------------------
# 2. Provenance metadata generation and schema validation
# ---------------------------------------------------------------------------


def test_build_provenance_populates_git_commit_and_input_hashes(tmp_path: Path) -> None:
    sample_in = tmp_path / "input.json"
    sample_in.write_text('{"ok": true}', encoding="utf-8")
    prov = prov_mod.build_provenance(
        script_name="cefw_act/scripts/analyze_canonical_locked.py",
        input_files=[sample_in],
        repo_root=REPO_ROOT,
    )
    assert isinstance(prov["git_commit"], str) and len(prov["git_commit"]) >= 7
    assert prov["git_commit"] != "unknown"
    assert isinstance(prov["git_dirty"], bool)
    assert isinstance(prov["generated_at"], str) and "T" in prov["generated_at"]
    assert prov["script_name"] == "cefw_act/scripts/analyze_canonical_locked.py"
    assert len(prov["input_files"]) == 1
    assert prov["input_file_sha256"][prov["input_files"][0]] == prov_mod.compute_file_sha256(sample_in)


def test_committed_summaries_pass_provenance_and_schema_validation() -> None:
    canonical_path = REPORTS_DIR / "canonical_locked_summary.json"
    rigor_path = REPORTS_DIR / "v4_rigor_stats_summary.json"

    ok, errs_map = prov_mod.check_provenance_files([canonical_path, rigor_path])
    assert ok, f"Committed summaries failed provenance validation: {errs_map}"

    for p in (canonical_path, rigor_path):
        data = json.loads(p.read_text(encoding="utf-8"))
        assert "provenance" in data
        assert data["provenance"]["git_commit"] not in ("", "unknown")
        paired = prov_mod._iter_paired_test_dicts(data)
        assert len(paired) > 0
        for loc, td in paired:
            assert td["ci_method"] == "BCa", f"{p.name}:{loc} missing BCa"
            assert "wilcoxon_p_holm" in td, f"{p.name}:{loc} missing wilcoxon_p_holm"
            assert "wilcoxon_p_bh" in td, f"{p.name}:{loc} missing wilcoxon_p_bh"


def _make_valid_summary_fixture() -> dict:
    return {
        "t2d": {
            "wm_summary": {
                "delta_r10_vs_jepa": {
                    "mean_diff": 0.75,
                    "ci95_lo": 0.70,
                    "ci95_hi": 0.80,
                    "ci_method": "BCa",
                    "wtl": "15/0/0",
                    "wilcoxon_p": 0.000061,
                    "wilcoxon_p_holm": 0.001,
                    "wilcoxon_p_bh": 0.0005,
                }
            }
        },
        "provenance": {
            "git_commit": "bd22239000000000000000000000000000000000",
            "git_dirty": False,
            "generated_at": "2026-12-31T00:00:00+00:00",
            "script_name": "cefw_act/scripts/analyze_canonical_locked.py",
            "input_files": ["cefw_act/reports/canon_t2d_15seed.json"],
        },
    }


def test_validator_rejects_stale_or_incomplete_fixtures() -> None:
    valid = _make_valid_summary_fixture()
    assert prov_mod.validate_summary_provenance(valid) == []

    # 1. Missing provenance block (pre-fix cbd237b fixture)
    stale = copy.deepcopy(valid)
    del stale["provenance"]
    errs = prov_mod.validate_summary_provenance(stale)
    assert any("provenance" in e for e in errs)

    # 2. Missing/unknown git_commit
    no_commit = copy.deepcopy(valid)
    no_commit["provenance"]["git_commit"] = "unknown"
    errs = prov_mod.validate_summary_provenance(no_commit)
    assert any("git_commit" in e for e in errs)

    # 3. Missing ci_method
    no_ci = copy.deepcopy(valid)
    del no_ci["t2d"]["wm_summary"]["delta_r10_vs_jepa"]["ci_method"]
    errs = prov_mod.validate_summary_provenance(no_ci)
    assert any("ci_method" in e for e in errs)

    # 4. Missing wilcoxon_p_holm
    no_holm = copy.deepcopy(valid)
    del no_holm["t2d"]["wm_summary"]["delta_r10_vs_jepa"]["wilcoxon_p_holm"]
    errs = prov_mod.validate_summary_provenance(no_holm)
    assert any("wilcoxon_p_holm" in e for e in errs)

    # 5. Missing wilcoxon_p_bh
    no_bh = copy.deepcopy(valid)
    del no_bh["t2d"]["wm_summary"]["delta_r10_vs_jepa"]["wilcoxon_p_bh"]
    errs = prov_mod.validate_summary_provenance(no_bh)
    assert any("wilcoxon_p_bh" in e for e in errs)


def test_check_provenance_cli_flags_pass_on_valid_and_fail_on_stale(tmp_path: Path) -> None:
    stale_path = tmp_path / "stale_summary.json"
    stale = _make_valid_summary_fixture()
    del stale["provenance"]
    del stale["t2d"]["wm_summary"]["delta_r10_vs_jepa"]["wilcoxon_p_holm"]
    stale_path.write_text(json.dumps(stale), encoding="utf-8")

    # 1. analyze_canonical_locked.py --check-provenance
    p_ok = subprocess.run(
        [sys.executable, str(REPO_ROOT / "cefw_act/scripts/analyze_canonical_locked.py"), "--check-provenance"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert p_ok.returncode == 0, p_ok.stderr

    p_bad = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "cefw_act/scripts/analyze_canonical_locked.py"),
            "--check-provenance",
            str(stale_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert p_bad.returncode == 1
    assert "provenance" in p_bad.stderr.lower()

    # 2. compute_v4_rigor_stats.py --check-provenance
    r_ok = subprocess.run(
        [sys.executable, str(REPO_ROOT / "cefw_act/scripts/compute_v4_rigor_stats.py"), "--check-provenance"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert r_ok.returncode == 0, r_ok.stderr

    r_bad = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "cefw_act/scripts/compute_v4_rigor_stats.py"),
            "--check-provenance",
            str(stale_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert r_bad.returncode == 1
    assert "wilcoxon_p_holm" in r_bad.stderr

    # 3. python -m cefw_act.provenance --check-provenance
    m_ok = subprocess.run(
        [sys.executable, "-m", "cefw_act.provenance", "--check-provenance"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert m_ok.returncode == 0, m_ok.stderr
