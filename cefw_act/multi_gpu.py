"""Shared process-level multi-GPU seed and shard worker pool for CEFW-Act.

Optimizes dual-T4 Kaggle runtimes (2x 16 GB VRAM, 4 vCPUs, ~30 GB RAM) by
dispatching independent seeds or shards across ``cuda:0`` and ``cuda:1`` via
``torch.multiprocessing`` with the ``spawn`` start method:

  - Inspects ``torch.cuda.device_count()`` and defaults to all visible CUDA
    devices up to the number of work items (configurable via ``--num-gpus``).
  - Falls back cleanly to in-process single-device execution with zero
    multiprocessing overhead when ``<= 1`` device or ``<= 1`` work item is used.
  - Serializes shared read-only datasets (``primekg_meta``, ``gtex_c``,
    ``esm2_map``) once to a fast temporary disk cache (preferring ``/dev/shm``)
    so each persistent worker loads them once at startup without re-parsing
    CSV/Parquet files.
  - Pulls items from a dynamic work queue to prevent straggler imbalance.
  - Isolates RNG state per seed on the worker's assigned CUDA device and caps
    per-worker CPU threads to avoid oversubscribing Kaggle's 4 vCPUs.
  - Terminates the pool cleanly and surfaces full worker tracebacks if any
    worker fails, and always merges results in deterministic input order.
"""

from __future__ import annotations

import argparse
import os
import pickle
import queue
import random
import shutil
import tempfile
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.multiprocessing as mp


class WorkerExecutionError(RuntimeError):
    """Raised in the parent process when a spawned worker fails."""

    def __init__(
        self,
        message: str,
        *,
        device: str = "",
        item_index: Optional[int] = None,
        worker_traceback: str = "",
    ) -> None:
        super().__init__(message)
        self.device = device
        self.item_index = item_index
        self.worker_traceback = worker_traceback


@dataclass
class PoolResult:
    """Results and multi-GPU telemetry returned by ``run_multi_gpu_pool``."""

    results: List[Any]
    visible_gpu_count: int
    num_devices_used: int
    devices: List[str]
    device_names: Dict[str, str] = field(default_factory=dict)
    per_gpu_peak_vram_gb: Dict[str, float] = field(default_factory=dict)
    peak_vram_gb: float = 0.0
    used_multiprocessing: bool = False


def add_num_gpus_arg(parser: argparse.ArgumentParser) -> None:
    """Register the standard optional ``--num-gpus`` CLI flag."""
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=None,
        help=(
            "Max CUDA devices to use in the worker pool. "
            "Defaults to all visible CUDA GPUs up to the number of work items. "
            "Pass 1 to force single-GPU in-process execution, or 0 for CPU-only."
        ),
    )


def resolve_worker_devices(
    num_items: int,
    num_gpus: Optional[int] = None,
) -> List[str]:
    """Determine the list of PyTorch device strings to use for ``num_items``."""
    if num_gpus is not None and num_gpus < 0:
        raise ValueError(f"--num-gpus must be >= 0, got {num_gpus}")

    visible = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if num_gpus == 0:
        return ["cpu"]
    if visible == 0:
        return ["cpu"]

    cap = visible if num_gpus is None else min(num_gpus, visible)
    n_workers = max(1, min(cap, max(1, int(num_items))))
    return [f"cuda:{i}" for i in range(n_workers)]


def seed_worker_rng(seed: int, device: torch.device) -> None:
    """Isolate Python, NumPy, CPU Torch, and assigned-device CUDA RNG state."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(device)
        torch.cuda.manual_seed(seed)


_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

DEFAULT_SHM_SAFETY_MARGIN_BYTES = 512 * 1024 * 1024  # 512 MiB


def _clear_scorer_full_graph_cache() -> None:
    """Release cached full-graph GPU tensors between work items if loaded."""
    try:
        from cefw_act.models.base_scorer import clear_full_graph_cache

        clear_full_graph_cache()
    except Exception:  # noqa: BLE001
        pass


def configure_worker_threads(num_workers: int) -> int:
    """Cap per-worker CPU, BLAS/OpenMP, and Torch interop threads to avoid oversubscribing host vCPUs."""
    cpu_cnt = os.cpu_count() or 1
    threads = max(1, cpu_cnt // max(1, int(num_workers)))
    threads_str = str(threads)
    for var in _THREAD_ENV_VARS:
        os.environ[var] = threads_str
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch raises RuntimeError if interop threads are already initialized
        pass
    return threads


def get_device_name(device_str: str) -> str:
    """Return a human-readable name for a device string."""
    dev = torch.device(device_str)
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = 0 if dev.index is None else dev.index
        return torch.cuda.get_device_name(idx)
    return "CPU-only"


def format_device_banner(devices: Optional[Sequence[str]] = None) -> str:
    """Format a startup summary logging visible GPU count, names, and VRAM."""
    cuda_avail = torch.cuda.is_available()
    visible = torch.cuda.device_count() if cuda_avail else 0
    if not cuda_avail or visible == 0:
        return "CUDA: False | visible_gpus=0 | device=CPU-only"
    parts = []
    for i in range(visible):
        name = torch.cuda.get_device_name(i)
        vram = torch.cuda.get_device_properties(i).total_memory / 1e9
        parts.append(f"cuda:{i}={name} ({vram:.2f} GB)")
    active = f" | active={list(devices)}" if devices is not None else ""
    return f"CUDA: True | visible_gpus={visible} | " + ", ".join(parts) + active


def gpu_telemetry_dict(pool_res: PoolResult) -> Dict[str, Any]:
    """Build JSON-serializable GPU telemetry fields (backward-compatible)."""
    dev_names = pool_res.device_names
    first_dev = pool_res.devices[0] if pool_res.devices else "cpu"
    first_name = dev_names.get(first_dev, "CPU-only")
    if len(pool_res.devices) <= 1:
        device_label = first_name
    else:
        unique_names = sorted(set(dev_names.values()))
        if len(unique_names) == 1:
            device_label = f"{len(pool_res.devices)}x {unique_names[0]}"
        else:
            device_label = ", ".join(f"{d}:{dev_names.get(d, d)}" for d in pool_res.devices)
    return {
        "peak_vram_gb": round(float(pool_res.peak_vram_gb), 4),
        "per_gpu_peak_vram_gb": {
            k: round(float(v), 4) for k, v in pool_res.per_gpu_peak_vram_gb.items()
        },
        "num_gpus_visible": int(pool_res.visible_gpu_count),
        "num_gpus_used": int(pool_res.num_devices_used),
        "devices_used": list(pool_res.devices),
        "device_names": dict(dev_names),
        "device": device_label,
    }


def merge_gpu_telemetry(pool_results: Sequence[PoolResult]) -> Dict[str, Any]:
    """Merge GPU telemetry across multiple ``PoolResult`` calls (e.g., multi-disease runs)."""
    if not pool_results:
        return gpu_telemetry_dict(
            PoolResult(
                results=[],
                visible_gpu_count=torch.cuda.device_count() if torch.cuda.is_available() else 0,
                num_devices_used=0,
                devices=[],
            )
        )
    per_gpu: Dict[str, float] = {}
    dev_names: Dict[str, str] = {}
    devices: List[str] = []
    for pr in pool_results:
        for d in pr.devices:
            if d not in devices:
                devices.append(d)
        for d, name in pr.device_names.items():
            dev_names[d] = name
        for d, vram in pr.per_gpu_peak_vram_gb.items():
            per_gpu[d] = max(per_gpu.get(d, 0.0), float(vram))
    merged = PoolResult(
        results=[],
        visible_gpu_count=max(pr.visible_gpu_count for pr in pool_results),
        num_devices_used=len(devices),
        devices=devices,
        device_names=dev_names,
        per_gpu_peak_vram_gb=per_gpu,
        peak_vram_gb=max(per_gpu.values(), default=0.0),
        used_multiprocessing=any(pr.used_multiprocessing for pr in pool_results),
    )
    return gpu_telemetry_dict(merged)


def _select_cache_base_dir(
    *,
    use_shm: Optional[bool] = None,
    required_bytes: int = 0,
    safety_margin_bytes: int = DEFAULT_SHM_SAFETY_MARGIN_BYTES,
) -> str:
    """Select base directory for shared IPC cache.

    Defaults to disk-backed ``/tmp`` (or ``tempfile.gettempdir()``) to avoid
    duplicating ``shared_data`` in RAM-backed ``/dev/shm`` on 30 GB Kaggle
    Dual-T4 instances. Uses ``/dev/shm`` only when explicitly requested
    (``use_shm=True`` or ``CEFW_MULTI_GPU_USE_SHM=1``) and free bytes exceed
    ``required_bytes + safety_margin_bytes``.
    """
    if use_shm is None:
        use_shm = os.environ.get("CEFW_MULTI_GPU_USE_SHM", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
    if use_shm:
        shm = Path("/dev/shm")
        if shm.is_dir() and os.access(str(shm), os.W_OK):
            try:
                free_bytes = shutil.disk_usage(str(shm)).free
                needed = max(0, int(required_bytes)) + max(0, int(safety_margin_bytes))
                if free_bytes >= needed:
                    return str(shm)
            except OSError:
                pass
    tmp = Path("/tmp")
    if tmp.is_dir() and os.access(str(tmp), os.W_OK):
        return str(tmp)
    return tempfile.gettempdir()


def _worker_main(
    device_str: str,
    worker_id: int,
    num_workers: int,
    worker_fn: Callable[[Any, torch.device, Any, Any], Any],
    shared_cache_path: Optional[str],
    worker_cfg: Any,
    task_queue: Any,
    result_queue: Any,
    ready_barrier: Any = None,
) -> None:
    """Entry point for each persistent spawned worker process."""
    cur_idx: Optional[int] = None
    try:
        configure_worker_threads(num_workers)
        device = torch.device(device_str)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)
        dev_name = get_device_name(device_str)

        shared_data = None
        if shared_cache_path is not None:
            with open(shared_cache_path, "rb") as f:
                shared_data = pickle.load(f)

        if ready_barrier is not None:
            try:
                ready_barrier.wait(timeout=30.0)
            except Exception:
                pass

        while True:
            task = task_queue.get()
            if task is None:
                break
            cur_idx, item = task
            res = worker_fn(item, device, shared_data, worker_cfg)
            _clear_scorer_full_graph_cache()
            result_queue.put(("ok", cur_idx, device_str, res))
            cur_idx = None

        peak_vram_gb = 0.0
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
            peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        result_queue.put(("stats", worker_id, device_str, peak_vram_gb, dev_name))
    except BaseException as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        try:
            result_queue.put(("error", cur_idx, device_str, repr(exc), tb))
        except Exception:  # noqa: BLE001
            pass


def run_multi_gpu_pool(
    items: Sequence[Any],
    worker_fn: Callable[[Any, torch.device, Any, Any], Any],
    *,
    shared_data: Any = None,
    worker_cfg: Any = None,
    num_gpus: Optional[int] = None,
    on_result: Optional[Callable[[int, Any, Any, str], None]] = None,
    use_shm: Optional[bool] = None,
    _devices_override: Optional[Sequence[str]] = None,
) -> PoolResult:
    """Execute ``worker_fn(item, device, shared_data, worker_cfg)`` across GPUs.

    When only 1 device or <= 1 work item is active, runs in-process with zero
    multiprocessing or serialization overhead. Otherwise launches one persistent
    ``spawn`` worker per device pulling from a dynamic work queue, and returns
    results in the exact order of ``items``.
    """
    items_list = list(items)
    visible = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if _devices_override is not None:
        devices = list(_devices_override)
    else:
        devices = resolve_worker_devices(len(items_list), num_gpus=num_gpus)

    if not items_list:
        dev_names = {d: get_device_name(d) for d in devices}
        return PoolResult(
            results=[],
            visible_gpu_count=visible,
            num_devices_used=len(devices),
            devices=devices,
            device_names=dev_names,
            per_gpu_peak_vram_gb={d: 0.0 for d in devices},
            peak_vram_gb=0.0,
            used_multiprocessing=False,
        )

    # Clean single-device / single-item in-process fallback (no spawn overhead)
    if len(devices) <= 1 or len(items_list) <= 1:
        dev_str = devices[0]
        device = torch.device(dev_str)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)
        results: List[Any] = []
        for idx, item in enumerate(items_list):
            res = worker_fn(item, device, shared_data, worker_cfg)
            _clear_scorer_full_graph_cache()
            results.append(res)
            if on_result is not None:
                on_result(idx, item, res, dev_str)
        peak_vram_gb = 0.0
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
            peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        dev_name = get_device_name(dev_str)
        return PoolResult(
            results=results,
            visible_gpu_count=visible,
            num_devices_used=1,
            devices=[dev_str],
            device_names={dev_str: dev_name},
            per_gpu_peak_vram_gb={dev_str: peak_vram_gb},
            peak_vram_gb=peak_vram_gb,
            used_multiprocessing=False,
        )

    # Multi-device spawn worker pool
    # Ensure spawned workers share a deterministic hash seed (e.g. for hash(policy) RNG offsets)
    os.environ.setdefault("PYTHONHASHSEED", "0")
    num_workers = len(devices)
    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()
    ready_barrier = ctx.Barrier(num_workers)

    for idx, item in enumerate(items_list):
        task_queue.put((idx, item))
    for _ in range(num_workers):
        task_queue.put(None)

    tmp_dir_ctx = tempfile.TemporaryDirectory(
        prefix="cefw_shared_",
        dir=_select_cache_base_dir(use_shm=use_shm),
    )
    procs: List[Any] = []
    try:
        shared_cache_path: Optional[str] = None
        if shared_data is not None:
            shared_cache_path = os.path.join(tmp_dir_ctx.name, "shared_data.pkl")
            with open(shared_cache_path, "wb") as f:
                pickle.dump(shared_data, f, protocol=pickle.HIGHEST_PROTOCOL)

        worker_threads = max(1, (os.cpu_count() or 1) // max(1, num_workers))
        saved_thread_env = {var: os.environ.get(var) for var in _THREAD_ENV_VARS}
        try:
            for var in _THREAD_ENV_VARS:
                os.environ[var] = str(worker_threads)
            for wid, dev_str in enumerate(devices):
                p = ctx.Process(
                    target=_worker_main,
                    args=(
                        dev_str,
                        wid,
                        num_workers,
                        worker_fn,
                        shared_cache_path,
                        worker_cfg,
                        task_queue,
                        result_queue,
                        ready_barrier,
                    ),
                )
                p.start()
                procs.append(p)
        finally:
            for var, prev_val in saved_thread_env.items():
                if prev_val is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = prev_val

        ordered_results: List[Any] = [None] * len(items_list)
        received_items = 0
        received_stats = 0
        per_gpu_vram: Dict[str, float] = {d: 0.0 for d in devices}
        device_names: Dict[str, str] = {}

        while received_items < len(items_list) or received_stats < num_workers:
            try:
                msg = result_queue.get(timeout=0.5)
            except queue.Empty:
                # Check if any worker died unexpectedly without sending an error message
                for wid, p in enumerate(procs):
                    if not p.is_alive() and p.exitcode not in (None, 0):
                        raise WorkerExecutionError(
                            f"Worker {wid} on {devices[wid]} exited unexpectedly with code {p.exitcode}",
                            device=devices[wid],
                        )
                continue

            kind = msg[0]
            if kind == "ok":
                _, idx, dev_str, res = msg
                ordered_results[idx] = res
                received_items += 1
                if on_result is not None:
                    on_result(idx, items_list[idx], res, dev_str)
            elif kind == "stats":
                _, _wid, dev_str, vram_gb, dev_name = msg
                per_gpu_vram[dev_str] = max(per_gpu_vram.get(dev_str, 0.0), float(vram_gb))
                device_names[dev_str] = dev_name
                received_stats += 1
            elif kind == "error":
                _, err_idx, err_dev, err_repr, err_tb = msg
                raise WorkerExecutionError(
                    f"Worker failed on {err_dev} (item_idx={err_idx}): {err_repr}\n{err_tb}",
                    device=str(err_dev),
                    item_index=err_idx,
                    worker_traceback=str(err_tb),
                )

        for p in procs:
            p.join(timeout=10.0)

        for d in devices:
            device_names.setdefault(d, get_device_name(d))

        return PoolResult(
            results=ordered_results,
            visible_gpu_count=visible,
            num_devices_used=num_workers,
            devices=devices,
            device_names=device_names,
            per_gpu_peak_vram_gb=per_gpu_vram,
            peak_vram_gb=max(per_gpu_vram.values(), default=0.0),
            used_multiprocessing=True,
        )
    except BaseException:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=5.0)
        raise
    finally:
        try:
            task_queue.close()
            result_queue.close()
        except Exception:  # noqa: BLE001
            pass
        tmp_dir_ctx.cleanup()
