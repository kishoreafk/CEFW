"""Wave 2A regression tests: runner contracts, YAML-first CLI, multi-GPU wiring, thread caps, IPC cache, and VRAM guards."""

from __future__ import annotations

import ast
import builtins
import inspect
import json
import os
import shutil
import subprocess
import sys
from collections import namedtuple
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cefw_act.acquisition.conformal_shortlist import make_group_ids
from cefw_act.data.synthetic_oracle import EdgeArray
from cefw_act.models.base_scorer import (
    SignedHGTScorer,
    _FULL_GRAPH_CACHE,
    clear_full_graph_cache,
    predict_mc_dropout_probs,
    train_base_scorer,
)
from cefw_act.models.baselines_wm import (
    EMAGraphJEPA,
    VariationalEIGProxy,
    online_update_go_cbed,
    train_ema_jepa_baseline,
)
from cefw_act.models.edit_world_model import train_cefw_ensemble, train_cefw_world_model
from cefw_act.multi_gpu import (
    _THREAD_ENV_VARS,
    _select_cache_base_dir,
    configure_worker_threads,
    run_multi_gpu_pool,
)
from cefw_act.scripts.run_canonical_locked import resolve_canonical_config
from cefw_act.scripts.runner_utils import (
    build_conformal_groups,
    cleanup_cuda_and_cache,
    resolve_yaml_first_config,
    safe_online_update_go_cbed,
)


# ---------------------------------------------------------------------------
# 1. Static AST contract checks across all runner scripts
# ---------------------------------------------------------------------------

_BUILTINS = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__"}

_ALL_RUNNERS = [
    "cefw_act/scripts/diag_ad_ecsc.py",
    "cefw_act/scripts/run_ad_noshortcut_check.py",
    "cefw_act/scripts/run_canonical_locked.py",
    "cefw_act/scripts/run_g2_g3_surgical.py",
    "cefw_act/scripts/run_stage1_sanity.py",
    "cefw_act/scripts/run_stage2_synthetic.py",
    "cefw_act/scripts/run_stage3_ad_15seed.py",
    "cefw_act/scripts/run_stage3_proxy_replay.py",
    "cefw_act/scripts/run_stage3_v3_1_mondrian.py",
    "cefw_act/scripts/run_stage3_v3_2_t2d_15seed.py",
    "cefw_act/scripts/run_stage3_v3_primekg.py",
    "cefw_act/scripts/run_v4_gates.py",
    "cefw_act/scripts/runner_utils.py",
]

_MULTI_GPU_RUNNERS = [
    "cefw_act/scripts/run_ad_noshortcut_check.py",
    "cefw_act/scripts/run_canonical_locked.py",
    "cefw_act/scripts/run_g2_g3_surgical.py",
    "cefw_act/scripts/run_stage2_synthetic.py",
    "cefw_act/scripts/run_stage3_ad_15seed.py",
    "cefw_act/scripts/run_stage3_proxy_replay.py",
    "cefw_act/scripts/run_stage3_v3_1_mondrian.py",
    "cefw_act/scripts/run_stage3_v3_2_t2d_15seed.py",
    "cefw_act/scripts/run_stage3_v3_primekg.py",
    "cefw_act/scripts/run_v4_gates.py",
]


class _UndefinedNameChecker(ast.NodeVisitor):
    def __init__(self) -> None:
        self.scopes = [set(_BUILTINS)]
        self.undef: list[tuple[int, str]] = []

    def _extract_names(self, node: ast.AST, out: set[str]) -> None:
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for e in node.elts:
                self._extract_names(e, out)
        elif isinstance(node, ast.Starred):
            self._extract_names(node.value, out)

    def _collect_local_defs(self, body: list[ast.stmt]) -> set[str]:
        defs: set[str] = set()

        def walk_stmt(stmts: list[ast.stmt]) -> None:
            for s in stmts:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    defs.add(s.name)
                elif isinstance(s, ast.Import):
                    for a in s.names:
                        defs.add(a.asname or a.name.split(".")[0])
                elif isinstance(s, ast.ImportFrom):
                    for a in s.names:
                        if a.name != "*":
                            defs.add(a.asname or a.name)
                elif isinstance(s, ast.Assign):
                    for t in s.targets:
                        self._extract_names(t, defs)
                elif isinstance(s, (ast.AnnAssign, ast.AugAssign)):
                    self._extract_names(s.target, defs)
                elif isinstance(s, (ast.For, ast.AsyncFor)):
                    self._extract_names(s.target, defs)
                    walk_stmt(s.body)
                    walk_stmt(s.orelse)
                elif isinstance(s, (ast.With, ast.AsyncWith)):
                    for item in s.items:
                        if item.optional_vars is not None:
                            self._extract_names(item.optional_vars, defs)
                    walk_stmt(s.body)
                elif isinstance(s, (ast.If, ast.While)):
                    walk_stmt(s.body)
                    walk_stmt(s.orelse)
                elif isinstance(s, ast.Try):
                    walk_stmt(s.body)
                    for h in s.handlers:
                        if h.name:
                            defs.add(h.name)
                        walk_stmt(h.body)
                    walk_stmt(s.orelse)
                    walk_stmt(s.finalbody)
                elif isinstance(s, ast.NamedExpr):
                    self._extract_names(s.target, defs)

        walk_stmt(body)
        return defs

    def _is_defined(self, name: str) -> bool:
        return any(name in s for s in reversed(self.scopes))

    def visit_Module(self, node: ast.Module) -> None:
        self.scopes[-1].update(self._collect_local_defs(node.body))
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for d in node.decorator_list:
            self.visit(d)
        for d in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
            self.visit(d)
        if node.returns is not None:
            self.visit(node.returns)
        local: set[str] = set()
        for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            local.add(a.arg)
            if a.annotation is not None:
                self.visit(a.annotation)
        if node.args.vararg is not None:
            local.add(node.args.vararg.arg)
        if node.args.kwarg is not None:
            local.add(node.args.kwarg.arg)
        local.update(self._collect_local_defs(node.body))
        self.scopes.append(local)
        for stmt in node.body:
            self.visit(stmt)
        self.scopes.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        local = {a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
        if node.args.vararg is not None:
            local.add(node.args.vararg.arg)
        if node.args.kwarg is not None:
            local.add(node.args.kwarg.arg)
        self.scopes.append(local)
        self.visit(node.body)
        self.scopes.pop()

    def _visit_comp(self, generators: list[ast.comprehension], elts: list[ast.expr]) -> None:
        local: set[str] = set()
        self.scopes.append(local)
        for g in generators:
            self.visit(g.iter)
            self._extract_names(g.target, local)
            for cond in g.ifs:
                self.visit(cond)
        for e in elts:
            self.visit(e)
        self.scopes.pop()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comp(node.generators, [node.key, node.value])

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and not self._is_defined(node.id):
            self.undef.append((node.lineno, node.id))


@pytest.mark.parametrize("rel_path", _ALL_RUNNERS)
def test_runner_has_no_undefined_names(rel_path: str):
    path = ROOT / rel_path
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    checker = _UndefinedNameChecker()
    checker.visit(tree)
    assert checker.undef == [], f"Undefined names in {rel_path}: {checker.undef}"


@pytest.mark.parametrize("rel_path", _MULTI_GPU_RUNNERS)
def test_multi_seed_runner_wires_multi_gpu_pool(rel_path: str):
    src = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, rel_path)
    called_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called_names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called_names.add(node.func.attr)
    assert "add_num_gpus_arg" in called_names, f"{rel_path} missing add_num_gpus_arg call"
    assert "run_multi_gpu_pool" in called_names, f"{rel_path} missing run_multi_gpu_pool call"


@pytest.mark.parametrize("rel_path", _ALL_RUNNERS)
def test_runner_call_sites_match_target_signatures(rel_path: str):
    target_sigs = {
        "make_group_ids": inspect.signature(make_group_ids),
        "online_update_go_cbed": inspect.signature(online_update_go_cbed),
        "train_cefw_world_model": inspect.signature(train_cefw_world_model),
        "train_cefw_ensemble": inspect.signature(train_cefw_ensemble),
        "train_ema_jepa_baseline": inspect.signature(train_ema_jepa_baseline),
        "train_base_scorer": inspect.signature(train_base_scorer),
    }
    tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"), rel_path)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn_name = node.func.id if isinstance(node.func, ast.Name) else None
        if fn_name not in target_sigs:
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            continue
        sig = target_sigs[fn_name]
        dummy_args = [object() for _ in node.args]
        dummy_kwargs = {k.arg: object() for k in node.keywords if k.arg is not None}
        sig.bind(*dummy_args, **dummy_kwargs)


# ---------------------------------------------------------------------------
# 2. YAML-first CLI resolution & shared runner helpers
# ---------------------------------------------------------------------------

def test_canonical_locked_yaml_first_cli_defaults():
    import argparse
    from cefw_act.scripts import run_canonical_locked as rcl

    cfg = yaml.safe_load((ROOT / "cefw_act/configs/canonical_locked.yaml").read_text())
    main_src = inspect.getsource(rcl.main)
    assert 'add_argument("--primary-gamma", type=float, default=None)' in main_src
    assert 'add_argument("--loto-epochs", type=int, default=None)' in main_src
    assert 'add_argument("--go-epochs", type=int, default=None)' in main_src

    # Without explicit flags, YAML values (loto_epochs=20, tv_gamma=0.80) must be active
    args_default = argparse.Namespace(
        primary_gamma=None, loto_epochs=None, go_epochs=None,
        use_mvcp=None, use_mondrian_tv=None, go_lr=None, go_beta_kl=None,
    )
    eff, overrides = resolve_canonical_config(cfg, args_default)
    assert eff["loto_epochs"] == cfg["world_model"]["loto_epochs"] == 20
    assert eff["tv_gamma"] == pytest.approx(0.80)
    assert eff["go_epochs"] == cfg["go_cbed_baseline"]["epochs"] == 30
    assert overrides == {}

    # Explicit flags override YAML values and are recorded in overrides
    args_override = argparse.Namespace(
        primary_gamma=0.90, loto_epochs=48, go_epochs=20,
        use_mvcp=None, use_mondrian_tv=None, go_lr=None, go_beta_kl=None,
    )
    eff2, overrides2 = resolve_canonical_config(cfg, args_override)
    assert eff2["loto_epochs"] == 48
    assert eff2["tv_gamma"] == pytest.approx(0.90)
    assert eff2["go_epochs"] == 20
    assert overrides2 == {"primary_gamma": 0.90, "loto_epochs": 48, "go_epochs": 20}


def test_runner_utils_conformal_groups_and_yaml_resolver():
    anc = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
    deg = np.array([1.0, 5.0, 2.0, 8.0, 3.0, 6.0], dtype=np.float32)
    cal_g, cand_g, g_names, thr = build_conformal_groups(
        anc, deg, np.array([0, 1, 2, 3]), np.array([4, 5])
    )
    assert cal_g.shape == (4,)
    assert cand_g.shape == (2,)
    assert set(g_names.keys()) == {0, 1, 2, 3}
    assert thr == pytest.approx(float(np.median(deg[:4])))

    class _Args:
        alpha = None
        epochs = 12

    res, ov = resolve_yaml_first_config(
        {"a": {"alpha": 0.1, "epochs": 35}},
        _Args(),
        [
            ("alpha", ("a", "alpha"), 0.2, float, "alpha"),
            ("epochs", ("a", "epochs"), 20, int, "epochs"),
        ],
    )
    assert res == {"alpha": pytest.approx(0.1), "epochs": 12}
    assert ov == {"epochs": 12}


# ---------------------------------------------------------------------------
# 3. Trainer config propagation (ema_momentum, lr_schedule, online_update_go_cbed)
# ---------------------------------------------------------------------------

def test_ema_jepa_honors_cfg_ema_momentum():
    rng = np.random.default_rng(7)
    n, d = 24, 10
    data = {
        "tr_xv": rng.standard_normal((n, d)).astype(np.float32),
        "tr_xv_full": rng.standard_normal((n, d)).astype(np.float32),
        "tr_xu": rng.standard_normal((n, d)).astype(np.float32),
        "tr_rel": rng.integers(0, 3, size=n, dtype=np.int64),
        "tr_anc": rng.integers(0, 2, size=n, dtype=np.int64),
        "tr_outcome": rng.choice([-1, 0, 1], size=n).astype(np.int64),
        "tr_delta_eta": rng.standard_normal(n).astype(np.float32),
        "cls_xv": rng.standard_normal((n, d)).astype(np.float32),
        "cls_xu": rng.standard_normal((n, d)).astype(np.float32),
        "cls_rel": rng.integers(0, 3, size=n, dtype=np.int64),
        "cls_anc": rng.integers(0, 2, size=n, dtype=np.int64),
        "cls_outcome": rng.choice([-1, 0, 1], size=n).astype(np.int64),
    }
    model = EMAGraphJEPA(ego_dim=d, embed_dim=8, hidden_dim=16, ema_momentum=0.996)
    trained, _ = train_ema_jepa_baseline(
        model,
        data,
        data,
        {"epochs": 2, "batch_size": 12, "lr": 0.002, "ema_momentum": 0.91},
        torch.device("cpu"),
    )
    assert trained.ema_momentum == pytest.approx(0.91)


def test_online_update_go_cbed_with_and_without_post_xv():
    rng = np.random.default_rng(11)
    d = 10
    model = VariationalEIGProxy(ego_dim=d, latent_dim=8, hidden_dim=16, num_rel_types=3)
    xv = rng.standard_normal((6, d)).astype(np.float32)
    xu = rng.standard_normal((6, d)).astype(np.float32)
    rel = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    anc = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    out = np.array([-1, 0, 1, 1, -1, 0], dtype=np.int64)

    with pytest.warns(UserWarning, match="post_xv"):
        safe_online_update_go_cbed(model, xv, xu, rel, anc, out, steps=2, post_xv=None)

    post_xv = rng.standard_normal((6, d)).astype(np.float32)
    safe_online_update_go_cbed(model, xv, xu, rel, anc, out, steps=2, post_xv=post_xv)


# ---------------------------------------------------------------------------
# 4. Multi-GPU /dev/shm guard, BLAS/OMP/interop thread caps & env restoration
# ---------------------------------------------------------------------------

def test_select_cache_base_dir_defaults_to_tmp_and_guards_shm(monkeypatch):
    monkeypatch.delenv("CEFW_MULTI_GPU_USE_SHM", raising=False)
    default_dir = _select_cache_base_dir()
    assert default_dir != "/dev/shm"

    Usage = namedtuple("Usage", ["total", "used", "free"])

    # Insufficient free space in /dev/shm -> falls back to /tmp
    with mock.patch("cefw_act.multi_gpu.Path.is_dir", return_value=True), \
         mock.patch("os.access", return_value=True), \
         mock.patch.object(shutil, "disk_usage", return_value=Usage(10**9, 9 * 10**8, 10**8)):
        low_dir = _select_cache_base_dir(use_shm=True, required_bytes=500 * 1024 * 1024)
        assert low_dir != "/dev/shm"

    # Sufficient free space in /dev/shm and explicitly enabled -> selects /dev/shm
    with mock.patch("cefw_act.multi_gpu.Path.is_dir", return_value=True), \
         mock.patch("os.access", return_value=True), \
         mock.patch.object(shutil, "disk_usage", return_value=Usage(10**10, 10**9, 9 * 10**9)):
        ok_dir = _select_cache_base_dir(use_shm=True, required_bytes=100 * 1024 * 1024)
        assert ok_dir == "/dev/shm"


def test_configure_worker_threads_caps_blas_omp_and_interop(monkeypatch):
    orig_threads = torch.get_num_threads()
    saved_env = {k: os.environ.get(k) for k in _THREAD_ENV_VARS}
    try:
        with mock.patch("torch.set_num_interop_threads", side_effect=RuntimeError("already initialized")):
            threads = configure_worker_threads(2)
        expected = max(1, (os.cpu_count() or 1) // 2)
        assert threads == expected
        assert torch.get_num_threads() == expected
        for var in _THREAD_ENV_VARS:
            assert os.environ.get(var) == str(expected)
    finally:
        torch.set_num_threads(orig_threads)
        for var, val in saved_env.items():
            if val is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = val


def _env_inspect_worker(item: int, device: torch.device, shared: dict, worker_cfg: dict) -> dict:
    return {
        "item": item,
        "env": {var: os.environ.get(var) for var in _THREAD_ENV_VARS},
        "torch_threads": torch.get_num_threads(),
    }


def test_run_multi_gpu_pool_propagates_thread_env_and_restores_parent():
    saved_env = {k: os.environ.get(k) for k in _THREAD_ENV_VARS}
    try:
        os.environ["OMP_NUM_THREADS"] = "99"
        os.environ.pop("OPENBLAS_NUM_THREADS", None)
        res = run_multi_gpu_pool(
            items=[1, 2],
            worker_fn=_env_inspect_worker,
            _devices_override=["cpu", "cpu"],
        )
        assert res.used_multiprocessing is True
        expected = str(max(1, (os.cpu_count() or 1) // 2))
        for r in res.results:
            for var in _THREAD_ENV_VARS:
                assert r["env"][var] == expected
        # Parent env must be restored after spawn
        assert os.environ.get("OMP_NUM_THREADS") == "99"
        assert "OPENBLAS_NUM_THREADS" not in os.environ
    finally:
        for var, val in saved_env.items():
            if val is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = val


# ---------------------------------------------------------------------------
# 5. VRAM guards in base_scorer.py (MC-dropout minibatch fallback + cache clear)
# ---------------------------------------------------------------------------

def _make_tiny_graph(n_nodes: int = 16, n_edges: int = 32, feat_dim: int = 8):
    rng = np.random.default_rng(123)
    x = rng.standard_normal((n_nodes, feat_dim)).astype(np.float32)
    node_type = np.zeros(n_nodes, dtype=np.int64)
    edges = EdgeArray(
        src=rng.integers(0, n_nodes, size=n_edges, dtype=np.int64),
        dst=rng.integers(0, n_nodes, size=n_edges, dtype=np.int64),
        rel_type=rng.integers(0, 3, size=n_edges, dtype=np.int64),
        ancestry=rng.integers(0, 2, size=n_edges, dtype=np.int64),
        sign=rng.choice([-1.0, 1.0], size=n_edges).astype(np.float32),
        beta=rng.uniform(0.1, 1.0, size=n_edges).astype(np.float32),
    )
    return x, node_type, edges


def test_predict_mc_dropout_probs_minibatch_fallback_and_empty_indices():
    x, node_type, edges = _make_tiny_graph()
    model = SignedHGTScorer(in_dim=x.shape[1], hidden_dim=16, num_heads=2, dropout=0.1)
    model.eval()
    dev = torch.device("cpu")
    idx = np.array([0, 3, 5, 7], dtype=np.int64)

    # Empty indices must return (mc_samples, 0) in both paths
    empty_full = predict_mc_dropout_probs(
        model, x, node_type, edges, np.array([], dtype=np.int64), dev, mc_samples=4, max_full_graph_edges=1000
    )
    empty_mb = predict_mc_dropout_probs(
        model, x, node_type, edges, np.array([], dtype=np.int64), dev, mc_samples=4, max_full_graph_edges=1
    )
    assert empty_full.shape == (4, 0)
    assert empty_mb.shape == (4, 0)

    # Trigger minibatch fallback via max_full_graph_edges < len(edges)
    clear_full_graph_cache()
    probs_mb = predict_mc_dropout_probs(
        model, x, node_type, edges, idx, dev,
        mc_samples=4, seed=42, batch_size=2, max_full_graph_edges=1,
    )
    assert probs_mb.shape == (4, 4)
    assert np.all(np.isfinite(probs_mb))
    assert np.all((probs_mb >= 0.0) & (probs_mb <= 1.0))
    # Minibatch path must not populate _FULL_GRAPH_CACHE
    assert len(_FULL_GRAPH_CACHE) == 0


def test_clear_full_graph_cache_calls_cuda_empty_cache():
    _FULL_GRAPH_CACHE[("dummy",)] = {"g": {}, "split_edges": None}
    with mock.patch("torch.cuda.is_available", return_value=True), \
         mock.patch("torch.cuda.empty_cache") as mock_empty:
        cleanup_cuda_and_cache()
    assert len(_FULL_GRAPH_CACHE) == 0
    mock_empty.assert_called_once()


# ---------------------------------------------------------------------------
# 6. Lightweight snapshot_download in make_esm2_notebook.py
# ---------------------------------------------------------------------------

def test_make_esm2_notebook_uses_lightweight_snapshot_download(tmp_path):
    script = ROOT / "cefw_act" / "scripts" / "make_esm2_notebook.py"
    out_dir = tmp_path / "esm2_nb"
    subprocess.run(
        [sys.executable, str(script), "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    nb = json.loads((out_dir / "extract_esm2.ipynb").read_text())
    cell2_src = "".join(nb["cells"][1]["source"])
    ast.parse(cell2_src)
    assert "snapshot_download" in cell2_src

    # Verify parent dual-GPU cache-warming block does NOT invoke AutoModel.from_pretrained
    dual_block_start = cell2_src.index("if NUM_SHARDS == 1 and n_gpus >= 2")
    spawn_start = cell2_src.index('mp.get_context("spawn")', dual_block_start)
    parent_warm_block = cell2_src[dual_block_start:spawn_start]
    assert "AutoModel.from_pretrained" not in parent_warm_block
