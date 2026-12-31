"""Tests for Kaggle notebook auto-discovery packaging and Dual-T4 manifests."""

from __future__ import annotations

import ast
import base64
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from cefw_act.scripts import (
    kaggle_bundle_utils,
    make_canonical_kaggle_nb,
    make_surgical_kaggle_nb,
    make_v4_kaggle_nb,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CEFW_ROOT = REPO_ROOT / "cefw_act"

CORE_REQUIRED_MODULES = [
    "__init__.py",
    "multi_gpu.py",
    "reproducibility.py",
    "seeding.py",
    "acquisition/__init__.py",
    "acquisition/conformal_shortlist.py",
    "acquisition/witness_policy.py",
    "configs/canonical_locked.yaml",
    "configs/proxy_replay.yaml",
    "configs/synthetic.yaml",
    "data/__init__.py",
    "data/ego_cache.py",
    "data/inductive_pipeline.py",
    "data/primekg_strip.py",
    "data/proxy_replay.py",
    "data/proxy_replay_ad.py",
    "data/proxy_replay_v3.py",
    "data/proxy_replay_v4.py",
    "data/split_transforms.py",
    "data/split_verifier.py",
    "data/splits.py",
    "data/synthetic_oracle.py",
    "data/universe_selection.py",
    "models/__init__.py",
    "models/amp_utils.py",
    "models/base_scorer.py",
    "models/baselines_wm.py",
    "models/calibration.py",
    "models/edit_world_model.py",
    "models/factorized.py",
    "models/loto_calibration.py",
    "models/replay_dataset.py",
    "models/split_guards.py",
    "scripts/kaggle_bundle_utils.py",
    "scripts/run_canonical_locked.py",
    "scripts/run_g2_g3_surgical.py",
    "scripts/run_v4_gates.py",
]


def test_all_55_kaggle_manifests_specify_dual_t4():
    manifests = sorted(CEFW_ROOT.glob("kaggle_*/kernel-metadata.json"))
    assert len(manifests) == 55, f"Expected 55 Kaggle manifests, found {len(manifests)}"

    for manifest_path in manifests:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict), f"Manifest is not a JSON object: {manifest_path}"
        assert data.get("machine_shape") == "NvidiaTeslaT4X2", (
            f"{manifest_path} has machine_shape={data.get('machine_shape')!r}, expected 'NvidiaTeslaT4X2'"
        )
        assert data.get("enable_gpu") is True, (
            f"{manifest_path} has enable_gpu={data.get('enable_gpu')!r}, expected True"
        )
        assert isinstance(data.get("code_file"), str) and data["code_file"].endswith(".ipynb"), (
            f"{manifest_path} has invalid code_file={data.get('code_file')!r}"
        )


def test_discover_code_files_finds_all_non_test_modules_and_configs():
    discovered = kaggle_bundle_utils.discover_code_files(CEFW_ROOT)

    # Deterministic sorted order with POSIX separators
    assert discovered == sorted(discovered)
    assert len(discovered) == len(set(discovered))
    assert all("\\" not in rel for rel in discovered)

    # Must include every core module and YAML config
    for rel in CORE_REQUIRED_MODULES:
        assert rel in discovered, f"Missing expected module/config in auto-discovery: {rel}"

    # Must include every non-test .py and .yaml/.yml file under cefw_act/
    expected_from_walk = []
    for p in CEFW_ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(CEFW_ROOT).parts
        if any(
            part in {"__pycache__", "tests", "reports"} or part.startswith(("kaggle_", "."))
            for part in rel_parts[:-1]
        ):
            continue
        if p.name.startswith(".") or p.suffix == ".pyc":
            continue
        if p.suffix.lower() in {".py", ".yaml", ".yml"}:
            expected_from_walk.append(p.relative_to(CEFW_ROOT).as_posix())
    expected_from_walk.sort()
    assert discovered == expected_from_walk

    # Must strictly exclude tests, pycache, .pyc, reports, and kaggle_*/ directories
    for rel in discovered:
        parts = rel.split("/")
        dir_parts = parts[:-1]
        assert "__pycache__" not in dir_parts
        assert "tests" not in dir_parts
        assert "reports" not in dir_parts
        assert not any(part.startswith("kaggle_") for part in dir_parts)
        assert not rel.endswith(".pyc")


def test_discover_code_files_dynamic_new_module_and_exclusions(tmp_path):
    pkg = tmp_path / "cefw_act"
    (pkg / "models").mkdir(parents=True)
    (pkg / "configs").mkdir(parents=True)
    (pkg / "tests").mkdir(parents=True)
    (pkg / "__pycache__").mkdir(parents=True)
    (pkg / "kaggle_demo").mkdir(parents=True)
    (pkg / "reports").mkdir(parents=True)

    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "models" / "brand_new_module.py").write_text("X = 1\n", encoding="utf-8")
    (pkg / "configs" / "new_cfg.yaml").write_text("seed: 42\n", encoding="utf-8")
    (pkg / "configs" / "alt_cfg.yml").write_text("seed: 7\n", encoding="utf-8")

    # Artifacts that must be excluded
    (pkg / "tests" / "test_ignore.py").write_text("assert True\n", encoding="utf-8")
    (pkg / "__pycache__" / "brand_new_module.cpython-312.pyc").write_bytes(b"\x00\x01")
    (pkg / "models" / "stale.pyc").write_bytes(b"\x00\x01")
    (pkg / "kaggle_demo" / "helper.py").write_text("Y = 2\n", encoding="utf-8")
    (pkg / "reports" / "summary.yaml").write_text("ok: true\n", encoding="utf-8")
    (pkg / "models" / "weights.parquet").write_bytes(b"PAR1")

    discovered = kaggle_bundle_utils.discover_code_files(pkg)
    assert discovered == [
        "__init__.py",
        "configs/alt_cfg.yml",
        "configs/new_cfg.yaml",
        "models/brand_new_module.py",
    ]

    b64 = kaggle_bundle_utils.pack_cefw_tar_b64(root=pkg)
    raw = base64.b64decode(b64)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        names = sorted(tf.getnames())
    assert names == [
        "cefw_act/__init__.py",
        "cefw_act/configs/alt_cfg.yml",
        "cefw_act/configs/new_cfg.yaml",
        "cefw_act/models/brand_new_module.py",
    ]


@pytest.mark.parametrize(
    "bundler_mod,script_name,nb_name,cmd_args,out_json,runner_import",
    [
        (
            make_canonical_kaggle_nb,
            "make_canonical_kaggle_nb.py",
            "run_canonical.ipynb",
            "--task t2d --seeds 42 123",
            "canonical.json",
            "cefw_act.scripts.run_canonical_locked",
        ),
        (
            make_v4_kaggle_nb,
            "make_v4_kaggle_nb.py",
            "run_v4_gate.ipynb",
            "--gate g0 --seeds 42 123",
            "v4_g0.json",
            "cefw_act.scripts.run_v4_gates",
        ),
        (
            make_surgical_kaggle_nb,
            "make_surgical_kaggle_nb.py",
            "run_surgical.ipynb",
            "--task t2d --seeds 42 123",
            "surgical.json",
            "cefw_act.scripts.run_g2_g3_surgical",
        ),
    ],
)
def test_all_three_bundlers_use_autodiscovery_and_extract_cleanly(
    tmp_path, bundler_mod, script_name, nb_name, cmd_args, out_json, runner_import
):
    # Bundler module exports auto-discovered CODE_FILES matching kaggle_bundle_utils
    expected_code_files = kaggle_bundle_utils.discover_code_files(CEFW_ROOT)
    assert bundler_mod.CODE_FILES == expected_code_files

    script_path = CEFW_ROOT / "scripts" / script_name
    script_src = script_path.read_text(encoding="utf-8")
    assert "kaggle_bundle_utils" in script_src

    out_dir = tmp_path / script_name.replace(".py", "")
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--out-dir",
            str(out_dir),
            "--nb-name",
            nb_name,
            "--cmd-args",
            cmd_args,
            "--out-json",
            out_json,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0

    meta = json.loads((out_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["machine_shape"] == "NvidiaTeslaT4X2"
    assert meta["enable_gpu"] is True

    nb = json.loads((out_dir / nb_name).read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 2
    cell0_src = "".join(nb["cells"][0]["source"])
    cell1_src = "".join(nb["cells"][1]["source"])
    ast.parse(cell0_src)
    ast.parse(cell1_src)
    assert "--num-gpus" in cell1_src
    assert "torch.cuda.device_count()" in cell1_src

    # Extract embedded base64 tar.gz into a clean directory
    match = re.search(r'base64\.b64decode\("([A-Za-z0-9+/=]+)"\)', cell0_src)
    assert match is not None, f"No base64 archive found in {script_name} cell 0"
    raw = base64.b64decode(match.group(1))
    # Keep archive compact (< 2 MB)
    assert len(raw) < 2 * 1024 * 1024

    extract_dir = tmp_path / f"extracted_{script_name.replace('.py', '')}"
    extract_dir.mkdir()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        names = sorted(tf.getnames())
        tf.extractall(extract_dir, filter="data")

    expected_archive_names = sorted(f"cefw_act/{rel}" for rel in expected_code_files)
    assert names == expected_archive_names

    # Verify importing cefw_act, previously missing modules, and the target runner
    # succeeds in a clean Python subprocess with PYTHONPATH pointing ONLY to extract_dir
    import_check = (
        "import importlib; "
        "mods = ["
        "'cefw_act', "
        "'cefw_act.multi_gpu', "
        "'cefw_act.seeding', "
        "'cefw_act.reproducibility', "
        "'cefw_act.models.amp_utils', "
        "'cefw_act.models.factorized', "
        "'cefw_act.models.loto_calibration', "
        "'cefw_act.models.calibration', "
        "'cefw_act.models.split_guards', "
        "'cefw_act.data.inductive_pipeline', "
        "'cefw_act.data.split_transforms', "
        "'cefw_act.data.splits', "
        "'cefw_act.data.split_verifier', "
        "'cefw_act.data.primekg_strip', "
        "'cefw_act.data.universe_selection', "
        f"'{runner_import}'"
        "]; "
        "[importlib.import_module(m) for m in mods]; "
        "print('OK', len(mods))"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(extract_dir)
    res = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(extract_dir)!r}); {import_check}"],
        cwd=str(extract_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, (
        f"Clean import failed for {script_name}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    assert "OK 16" in res.stdout
