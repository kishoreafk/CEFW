"""Tests for deterministic policy RNG seeding and permuted train-val splits."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cefw_act.reproducibility import make_policy_rng, split_train_val_genes

SCRIPTS_DIR = ROOT / "cefw_act" / "scripts"

EXPECTED_POLICY_RNG_SCRIPTS = [
    "run_canonical_locked.py",
    "run_v4_gates.py",
    "run_g2_g3_surgical.py",
    "run_stage2_synthetic.py",
    "run_stage3_proxy_replay.py",
    "run_stage3_v3_primekg.py",
    "run_stage3_v3_1_mondrian.py",
    "run_stage3_v3_2_t2d_15seed.py",
    "run_stage3_ad_15seed.py",
    "diag_ad_ecsc.py",
]

EXPECTED_SPLIT_SCRIPTS = [
    "run_stage1_sanity.py",
    "run_stage2_synthetic.py",
    "run_stage3_proxy_replay.py",
]


def _draw_in_subprocess(hash_seed: str, seed: int, policy_name: str) -> dict:
    code = (
        "import json, sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "from cefw_act.reproducibility import make_policy_rng; "
        f"rng = make_policy_rng({seed!r}, {policy_name!r}); "
        "print(json.dumps({'floats': rng.random(12).tolist(), "
        "'ints': rng.integers(0, 100000, size=12).tolist()}))"
    )
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = hash_seed
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout.strip())


def test_make_policy_rng_cross_process_determinism() -> None:
    """Identical (seed, policy_name) yields identical draws across PYTHONHASHSEED values."""
    policies = ["random", "entropy", "cefw_canonical", "cefw_v4_ecsc"]
    for policy in policies:
        out_a = _draw_in_subprocess("1", 42, policy)
        out_b = _draw_in_subprocess("987654321", 42, policy)
        out_c = _draw_in_subprocess("2026", 42, policy)
        assert out_a == out_b == out_c


def test_make_policy_rng_distinct_across_policies_and_seeds() -> None:
    """Different policy names or different seeds produce distinct RNG streams."""
    draw_random = make_policy_rng(42, "random").random(10)
    draw_entropy = make_policy_rng(42, "entropy").random(10)
    draw_seed_123 = make_policy_rng(123, "random").random(10)

    assert not np.array_equal(draw_random, draw_entropy)
    assert not np.array_equal(draw_random, draw_seed_123)
    assert np.array_equal(draw_random, make_policy_rng(42, "random").random(10))


def test_split_train_val_genes_permuted_and_disjoint() -> None:
    """split_train_val_genes returns disjoint, deterministically permuted fit/val splits."""
    train_genes = np.arange(100, dtype=np.int64)
    original_copy = train_genes.copy()

    tr_fit_1, tr_val_1 = split_train_val_genes(train_genes, seed=42, fit_fraction=0.8)
    tr_fit_2, tr_val_2 = split_train_val_genes(train_genes, seed=42, fit_fraction=0.8)

    # Does not mutate caller's array
    assert np.array_equal(train_genes, original_copy)

    # Deterministic for same seed
    assert np.array_equal(tr_fit_1, tr_fit_2)
    assert np.array_equal(tr_val_1, tr_val_2)

    # Exact sizes and disjoint partition
    assert len(tr_fit_1) == 80
    assert len(tr_val_1) == 20
    assert set(tr_fit_1.tolist()).isdisjoint(set(tr_val_1.tolist()))
    assert sorted(tr_fit_1.tolist() + tr_val_1.tolist()) == train_genes.tolist()

    # Permuted (not contiguous index slice) and matches default_rng(seed + 101)
    assert not np.array_equal(tr_fit_1, train_genes[:80])
    assert not np.array_equal(tr_val_1, train_genes[80:])
    expected_perm = np.random.default_rng(42 + 101).permutation(train_genes)
    assert np.array_equal(tr_fit_1, expected_perm[:80])
    assert np.array_equal(tr_val_1, expected_perm[80:])


def test_split_train_val_genes_validation_errors() -> None:
    """split_train_val_genes raises ValueError on invalid lengths or empty splits."""
    with pytest.raises(ValueError):
        split_train_val_genes(np.array([], dtype=np.int64), seed=42)

    with pytest.raises(ValueError):
        split_train_val_genes(np.array([7], dtype=np.int64), seed=42)

    with pytest.raises(ValueError):
        split_train_val_genes(np.arange(10).reshape(2, 5), seed=42)

    with pytest.raises(ValueError):
        split_train_val_genes(np.arange(10), seed=42, fit_fraction=0.0)

    with pytest.raises(ValueError):
        split_train_val_genes(np.arange(10), seed=42, fit_fraction=1.0)

    with pytest.raises(ValueError):
        split_train_val_genes(np.arange(10), seed=42, fit_fraction=float("nan"))

    # len=3 with fit_fraction=0.1 -> int(0.3) == 0 (empty fit split)
    with pytest.raises(ValueError):
        split_train_val_genes(np.arange(3), seed=42, fit_fraction=0.1)


def test_no_banned_hash_seeding_or_train_genes_slicing_in_scripts() -> None:
    """Scan cefw_act/scripts/*.py for banned hash() seeding or direct train_genes[: slicing."""
    script_files = sorted(SCRIPTS_DIR.glob("*.py"))
    assert script_files, f"No scripts found under {SCRIPTS_DIR}"

    hash_seeding_violations = []
    direct_slice_violations = []

    for path in script_files:
        src = path.read_text(encoding="utf-8")
        # Ensure every script still parses cleanly
        ast.parse(src, filename=str(path))

        for lineno, line in enumerate(src.splitlines(), start=1):
            if re.search(r"\bhash\s*\(", line):
                hash_seeding_violations.append(f"{path.name}:{lineno}: {line.strip()}")
            if re.search(r"train_genes\s*\[\s*:", line):
                direct_slice_violations.append(f"{path.name}:{lineno}: {line.strip()}")

    assert not hash_seeding_violations, (
        "Found banned hash(...) usage in cefw_act/scripts:\n" + "\n".join(hash_seeding_violations)
    )
    assert not direct_slice_violations, (
        "Found banned direct train_genes[: slicing in cefw_act/scripts:\n"
        + "\n".join(direct_slice_violations)
    )


def test_expected_scripts_use_reproducibility_helpers() -> None:
    """Verify all target scripts call make_policy_rng / split_train_val_genes."""
    for name in EXPECTED_POLICY_RNG_SCRIPTS:
        src = (SCRIPTS_DIR / name).read_text(encoding="utf-8")
        assert "make_policy_rng" in src, f"{name} does not use make_policy_rng"

    for name in EXPECTED_SPLIT_SCRIPTS:
        src = (SCRIPTS_DIR / name).read_text(encoding="utf-8")
        assert "split_train_val_genes" in src, f"{name} does not use split_train_val_genes"
