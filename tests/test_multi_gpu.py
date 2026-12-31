"""Tests for cefw_act.multi_gpu worker pool, runner CLI flags, Kaggle generators, and ESM-2 sharding."""

from __future__ import annotations

import ast
import base64
import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cefw_act.multi_gpu import (
    PoolResult,
    WorkerExecutionError,
    configure_worker_threads,
    format_device_banner,
    gpu_telemetry_dict,
    merge_gpu_telemetry,
    resolve_worker_devices,
    run_multi_gpu_pool,
    seed_worker_rng,
)


# ---------------------------------------------------------------------------
# Top-level picklable worker functions for spawn multiprocessing tests
# ---------------------------------------------------------------------------

def _parity_worker(seed: int, device: torch.device, shared: dict, worker_cfg: dict) -> dict:
    """Deterministic numerical workload exercising Python/NumPy/Torch RNG + shared cache."""
    seed_worker_rng(seed, device)
    py_val = random.random()
    np_vec = np.random.randn(8).astype(np.float64)
    w = torch.tensor(shared["weights"], dtype=torch.float32, device=device)
    x = torch.randn(4, w.shape[0], dtype=torch.float32, device=device)
    y = (x @ w).sum().item()
    # Small sleep so 2 workers actually overlap and both pull from the queue
    time.sleep(0.05)
    return {
        "seed": seed,
        "py_val": py_val,
        "np_sum": float(np_vec.sum()),
        "torch_out": float(y),
        "pid": os.getpid(),
        "threads": torch.get_num_threads(),
        "shared_tag": shared["tag"],
        "cfg_tag": worker_cfg["mode"],
    }


def _failing_worker(seed: int, device: torch.device, shared: dict, worker_cfg: dict) -> dict:
    seed_worker_rng(seed, device)
    if seed == worker_cfg["fail_seed"]:
        raise ValueError(f"intentional failure on seed {seed}")
    time.sleep(0.2)
    return {"seed": seed, "ok": True}


# ---------------------------------------------------------------------------
# Device resolution & telemetry unit tests
# ---------------------------------------------------------------------------

def test_resolve_worker_devices_cpu_only():
    with mock.patch("torch.cuda.is_available", return_value=False), \
         mock.patch("torch.cuda.device_count", return_value=0):
        assert resolve_worker_devices(5, num_gpus=None) == ["cpu"]
        assert resolve_worker_devices(5, num_gpus=2) == ["cpu"]
        assert resolve_worker_devices(5, num_gpus=0) == ["cpu"]


def test_resolve_worker_devices_dual_gpu():
    with mock.patch("torch.cuda.is_available", return_value=True), \
         mock.patch("torch.cuda.device_count", return_value=2):
        assert resolve_worker_devices(5, num_gpus=None) == ["cuda:0", "cuda:1"]
        assert resolve_worker_devices(1, num_gpus=None) == ["cuda:0"]
        assert resolve_worker_devices(5, num_gpus=1) == ["cuda:0"]
        assert resolve_worker_devices(5, num_gpus=2) == ["cuda:0", "cuda:1"]
        assert resolve_worker_devices(5, num_gpus=4) == ["cuda:0", "cuda:1"]
        assert resolve_worker_devices(5, num_gpus=0) == ["cpu"]


def test_configure_worker_threads():
    orig = torch.get_num_threads()
    try:
        t = configure_worker_threads(2)
        expected = max(1, (os.cpu_count() or 1) // 2)
        assert t == expected
        assert torch.get_num_threads() == expected
    finally:
        torch.set_num_threads(orig)


def test_telemetry_and_merge():
    r1 = PoolResult(
        results=["a", "b"],
        visible_gpu_count=2,
        num_devices_used=2,
        devices=["cuda:0", "cuda:1"],
        device_names={"cuda:0": "Tesla T4", "cuda:1": "Tesla T4"},
        per_gpu_peak_vram_gb={"cuda:0": 2.1, "cuda:1": 2.4},
        peak_vram_gb=2.4,
        used_multiprocessing=True,
    )
    r2 = PoolResult(
        results=["c"],
        visible_gpu_count=2,
        num_devices_used=2,
        devices=["cuda:0", "cuda:1"],
        device_names={"cuda:0": "Tesla T4", "cuda:1": "Tesla T4"},
        per_gpu_peak_vram_gb={"cuda:0": 2.8, "cuda:1": 1.9},
        peak_vram_gb=2.8,
        used_multiprocessing=True,
    )
    t1 = gpu_telemetry_dict(r1)
    assert t1["num_gpus_used"] == 2
    assert t1["num_gpus_visible"] == 2
    assert t1["peak_vram_gb"] == 2.4
    assert t1["device"] == "2x Tesla T4"

    merged = merge_gpu_telemetry([r1, r2])
    assert merged["peak_vram_gb"] == 2.8
    assert merged["per_gpu_peak_vram_gb"] == {"cuda:0": 2.8, "cuda:1": 2.4}
    assert merged["num_gpus_used"] == 2

    banner = format_device_banner(["cpu"])
    assert "CPU-only" in banner


# ---------------------------------------------------------------------------
# In-process fallback & real spawn worker pool parity tests
# ---------------------------------------------------------------------------

def test_in_process_fallback_single_device_and_single_seed():
    shared = {"weights": np.ones((4, 3), dtype=np.float32), "tag": "fallback"}
    res_single_dev = run_multi_gpu_pool(
        items=[42, 123],
        worker_fn=_parity_worker,
        shared_data=shared,
        worker_cfg={"mode": "single-dev"},
        _devices_override=["cpu"],
    )
    assert res_single_dev.used_multiprocessing is False
    assert [r["seed"] for r in res_single_dev.results] == [42, 123]
    assert res_single_dev.results[0]["pid"] == os.getpid()

    res_single_seed = run_multi_gpu_pool(
        items=[42],
        worker_fn=_parity_worker,
        shared_data=shared,
        worker_cfg={"mode": "single-seed"},
        _devices_override=["cpu", "cpu"],
    )
    assert res_single_seed.used_multiprocessing is False
    assert [r["seed"] for r in res_single_seed.results] == [42]
    assert res_single_seed.results[0]["pid"] == os.getpid()


def test_spawn_worker_pool_parity_and_dynamic_queue():
    seeds = [42, 123, 2026, 777, 999]
    rng = np.random.default_rng(0)
    shared = {
        "weights": rng.standard_normal((4, 3)).astype(np.float32),
        "tag": "parity-check",
    }

    serial = run_multi_gpu_pool(
        items=seeds,
        worker_fn=_parity_worker,
        shared_data=shared,
        worker_cfg={"mode": "parity"},
        _devices_override=["cpu"],
    )
    parallel = run_multi_gpu_pool(
        items=seeds,
        worker_fn=_parity_worker,
        shared_data=shared,
        worker_cfg={"mode": "parity"},
        _devices_override=["cpu", "cpu"],
    )

    assert serial.used_multiprocessing is False
    assert parallel.used_multiprocessing is True
    assert [r["seed"] for r in parallel.results] == seeds

    # Verify both spawned workers actually ran (2 distinct child PIDs, neither is parent)
    child_pids = {r["pid"] for r in parallel.results}
    assert os.getpid() not in child_pids
    assert len(child_pids) == 2

    # Verify CPU thread cap was applied inside workers and bit-for-bit parity holds
    expected_threads = max(1, (os.cpu_count() or 1) // 2)
    for par_r, ser_r in zip(parallel.results, serial.results):
        assert par_r["threads"] == expected_threads
        assert par_r["shared_tag"] == "parity-check"
        assert par_r["cfg_tag"] == "parity"
        assert par_r["py_val"] == ser_r["py_val"]
        assert par_r["np_sum"] == ser_r["np_sum"]
        assert par_r["torch_out"] == ser_r["torch_out"]


def test_spawn_worker_pool_error_propagation_and_cleanup():
    with pytest.raises(WorkerExecutionError) as exc_info:
        run_multi_gpu_pool(
            items=[1, 2, 3, 4],
            worker_fn=_failing_worker,
            worker_cfg={"fail_seed": 2},
            _devices_override=["cpu", "cpu"],
        )
    msg = str(exc_info.value)
    assert "item_idx=1" in msg
    assert "intentional failure on seed 2" in msg
    assert "Traceback" in msg


# ---------------------------------------------------------------------------
# End-to-end Stage 2 synthetic parity test (serial vs 2-worker spawn pool)
# ---------------------------------------------------------------------------

def test_stage2_synthetic_end_to_end_parity():
    code = """
import yaml
from cefw_act.multi_gpu import configure_worker_threads, run_multi_gpu_pool
from cefw_act.scripts.run_stage2_synthetic import _run_stage2_seed

with open("cefw_act/configs/synthetic.yaml") as f:
    tiny_cfg = yaml.safe_load(f)

tiny_cfg["oracle"].update({
    "num_genes": 120,
    "num_tissues": 40,
    "num_diseases": 40,
    "num_full_edges": 1200,
    "num_train_genes": 60,
    "num_cal_genes": 30,
    "num_candidates": 30,
    "feature_dim": 12,
})
tiny_cfg["ego_cache"].update({"max_neighbors_hop1": 8, "max_neighbors_hop2": 6})
tiny_cfg["base_scorer"].update({"hidden_dim": 16, "num_heads": 2, "epochs": 3})
tiny_cfg["world_model"].update({"embed_dim": 16, "hidden_dim": 32, "epochs": 3})
tiny_cfg["jepa_baseline"].update({"embed_dim": 16, "hidden_dim": 32, "epochs": 3})
tiny_cfg["go_cbed_baseline"].update({"latent_dim": 8, "hidden_dim": 16, "epochs": 3})
tiny_cfg["acquisition"].update({"rounds": 2, "batch_size": 4, "stability_top_k": 10})

# Match CPU thread count so CPU OpenMP reduction order matches spawned 2-worker pool
configure_worker_threads(2)
seeds = [42, 123]
worker_cfg = {"cfg": tiny_cfg, "policies": ["random", "cefw_act"]}

serial = run_multi_gpu_pool(
    items=seeds,
    worker_fn=_run_stage2_seed,
    worker_cfg=worker_cfg,
    _devices_override=["cpu"],
)
parallel = run_multi_gpu_pool(
    items=seeds,
    worker_fn=_run_stage2_seed,
    worker_cfg=worker_cfg,
    _devices_override=["cpu", "cpu"],
)
assert serial.used_multiprocessing is False
assert parallel.used_multiprocessing is True
assert parallel.results == serial.results
"""
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


# ---------------------------------------------------------------------------
# Kaggle notebook generators & kaggle_gpu_run tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "script_name,nb_name,cmd_args,out_json",
    [
        ("make_canonical_kaggle_nb.py", "run_canonical.ipynb", "--task t2d --seeds 42 123", "canonical.json"),
        ("make_v4_kaggle_nb.py", "run_v4_gate.ipynb", "--gate g0 --seeds 42 123", "v4_g0.json"),
        ("make_surgical_kaggle_nb.py", "run_surgical.ipynb", "--task t2d --seeds 42 123", "surgical.json"),
    ],
)
def test_kaggle_nb_generators_dual_t4_and_bundle(tmp_path, script_name, nb_name, cmd_args, out_json):
    script = ROOT / "cefw_act" / "scripts" / script_name
    out_dir = tmp_path / script_name.replace(".py", "")
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--out-dir", str(out_dir),
            "--nb-name", nb_name,
            "--cmd-args", cmd_args,
            "--out-json", out_json,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0

    meta = json.loads((out_dir / "kernel-metadata.json").read_text())
    assert meta["machine_shape"] == "NvidiaTeslaT4X2"

    nb = json.loads((out_dir / nb_name).read_text())
    assert len(nb["cells"]) == 2
    cell0_src = "".join(nb["cells"][0]["source"])
    cell1_src = "".join(nb["cells"][1]["source"])

    # Both cells must be valid Python syntax
    ast.parse(cell0_src)
    ast.parse(cell1_src)

    # Cell 0 must log device_count and per-GPU VRAM
    assert "torch.cuda.device_count()" in cell0_src
    assert "total_memory" in cell0_src

    # Embedded tarball must contain cefw_act/multi_gpu.py
    m = re.search(r'base64\.b64decode\("([A-Za-z0-9+/=]+)"\)', cell0_src)
    assert m is not None, "Could not find base64 tarball in cell 0"
    raw = base64.b64decode(m.group(1))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        names = set(tf.getnames())
    assert "cefw_act/multi_gpu.py" in names

    # Override --machine-shape NvidiaTeslaT4
    out_dir_1x = tmp_path / (script_name.replace(".py", "") + "_1x")
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--out-dir", str(out_dir_1x),
            "--nb-name", nb_name,
            "--cmd-args", cmd_args,
            "--out-json", out_json,
            "--machine-shape", "NvidiaTeslaT4",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    meta_1x = json.loads((out_dir_1x / "kernel-metadata.json").read_text())
    assert meta_1x["machine_shape"] == "NvidiaTeslaT4"


def test_make_esm2_notebook_dual_t4_and_legacy_modes(tmp_path):
    script = ROOT / "cefw_act" / "scripts" / "make_esm2_notebook.py"

    # Default merged dual-T4 mode
    out_dual = tmp_path / "esm2_dual"
    subprocess.run(
        [sys.executable, str(script), "--out-dir", str(out_dual)],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads((out_dual / "kernel-metadata.json").read_text())
    assert meta["machine_shape"] == "NvidiaTeslaT4X2"
    assert meta["code_file"] == "extract_esm2.ipynb"

    nb = json.loads((out_dual / "extract_esm2.ipynb").read_text())
    cell1_src = "".join(nb["cells"][0]["source"])
    cell2_src = "".join(nb["cells"][1]["source"])
    ast.parse(cell1_src)
    ast.parse(cell2_src)
    assert "torch.cuda.device_count()" in cell1_src
    assert "all_records[0::2]" in cell2_src
    assert "all_records[1::2]" in cell2_src
    assert 'mp.get_context("spawn")' in cell2_src
    assert "/kaggle/working/esm2_650m_embeddings.npy" in cell2_src
    assert "/kaggle/working/esm2_650m_meta.parquet" in cell2_src
    assert 'assert not np.isnan' in cell2_src
    assert 'assert not np.isinf' in cell2_src

    # Verify the interleaved shard split + gene_id sort produces exact parity
    all_records = [
        {"gene_id": f"ENSG{100 - i:04d}", "used_len": 50 + (i * 7) % 100}
        for i in range(25)
    ]
    all_records.sort(key=lambda r: (r["used_len"], r["gene_id"]))
    s0, s1 = all_records[0::2], all_records[1::2]
    merged = s0 + s1
    order_merged = np.argsort([r["gene_id"] for r in merged])
    order_single = np.argsort([r["gene_id"] for r in all_records])
    assert [merged[i]["gene_id"] for i in order_merged] == [all_records[i]["gene_id"] for i in order_single]

    # Legacy manual 2-shard mode
    out_legacy = tmp_path / "esm2_legacy"
    subprocess.run(
        [
            sys.executable, str(script),
            "--out-dir", str(out_legacy),
            "--num-shards", "2",
            "--shard-idx", "1",
            "--machine-shape", "NvidiaTeslaT4",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    meta_leg = json.loads((out_legacy / "kernel-metadata.json").read_text())
    assert meta_leg["machine_shape"] == "NvidiaTeslaT4"
    assert meta_leg["code_file"] == "extract_esm2_s1.ipynb"


def test_kaggle_gpu_run_resolve_shape():
    # Import resolve_shape without requiring kaggle/websocket packages to be installed
    src = (ROOT / "cefw_act" / "scripts" / "kaggle_gpu_run.py").read_text()
    mod = ast.parse(src)
    ns: dict = {}
    for node in mod.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "MACHINE_SHAPE_ALIASES":
                    exec(compile(ast.Module(body=[node], type_ignores=[]), "<ast>", "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in ("normalize_machine_shape", "resolve_shape"):
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<ast>", "exec"), ns)

    resolve_shape = ns["resolve_shape"]
    assert resolve_shape({"enable_gpu": True}, None) == "NvidiaTeslaT4X2"
    assert resolve_shape({"enable_gpu": True, "machine_shape": "NvidiaTeslaT4"}, None) == "NvidiaTeslaT4"
    assert resolve_shape({"enable_gpu": True, "machine_shape": "NvidiaTeslaT4"}, "t4x2") == "NvidiaTeslaT4X2"
    assert resolve_shape({"enable_gpu": True}, "dual-t4") == "NvidiaTeslaT4X2"
    assert resolve_shape({"enable_gpu": True}, "t4") == "NvidiaTeslaT4"
    assert resolve_shape({"enable_gpu": True}, "cpu") == ""
    assert resolve_shape({"enable_gpu": False, "enable_tpu": True}, None) == "TpuV5E8"
    assert resolve_shape({"enable_gpu": False}, None) == ""


@pytest.mark.parametrize(
    "script_name",
    [
        "run_canonical_locked.py",
        "run_v4_gates.py",
        "run_g2_g3_surgical.py",
        "run_ad_noshortcut_check.py",
        "run_stage1_sanity.py",
        "run_stage2_synthetic.py",
        "run_stage3_proxy_replay.py",
        "run_stage3_ad_15seed.py",
        "run_stage3_v3_2_t2d_15seed.py",
        "run_stage3_v3_primekg.py",
        "run_stage3_v3_1_mondrian.py",
    ],
)
def test_runner_scripts_expose_num_gpus_flag(script_name):
    script = ROOT / "cefw_act" / "scripts" / script_name
    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--num-gpus" in proc.stdout
