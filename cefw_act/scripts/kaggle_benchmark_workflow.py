#!/usr/bin/env python3
"""Helper CLI for the GitHub Actions Kaggle GPU Benchmark workflow.

Provides safe, testable subcommands invoked by ``.github/workflows/main.yml``:
  - ``validate``: Pre-flight validation of secrets and workflow inputs.
  - ``prepare``:  Generates ``kernel-metadata.json`` (Dual-T4 default) and a
                  self-contained ``cefw_benchmark_runner.py`` script.
  - ``push``:     Pushes the kernel via ``kaggle kernels push`` with automatic
                  fallback if the installed Kaggle CLI rejects ``machine_shape``.
  - ``poll``:     Polls ``kaggle kernels status`` until completion or failure.
  - ``download``: Downloads kernel outputs via ``kaggle kernels output``.
  - ``verify``:   Validates downloaded metrics/reports (non-empty, finite,
                  PASS status) and publishes a concise ``$GITHUB_STEP_SUMMARY``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_SCRIPT = "scripts/run_stage1_sanity.py"
DEFAULT_KERNEL_TITLE = "CEFW GPU Benchmark"
DEFAULT_MACHINE_SHAPE = "NvidiaTeslaT4X2"
DEFAULT_SLEEP_TIME = 30
DEFAULT_TIMEOUT_MINUTES = 45
DEFAULT_REPO = "kishoreafk/CEFW"
RUNNER_FILENAME = "cefw_benchmark_runner.py"
METRICS_FILENAME = "benchmark_metrics.json"

MACHINE_SHAPE_ALIASES: Dict[str, str] = {
    "t4x2": "NvidiaTeslaT4X2",
    "dual-t4": "NvidiaTeslaT4X2",
    "dual_t4": "NvidiaTeslaT4X2",
    "2xt4": "NvidiaTeslaT4X2",
    "nvidiateslat4x2": "NvidiaTeslaT4X2",
    "t4": "NvidiaTeslaT4",
    "t4x1": "NvidiaTeslaT4",
    "single-t4": "NvidiaTeslaT4",
    "single_t4": "NvidiaTeslaT4",
    "nvidiateslat4": "NvidiaTeslaT4",
    "p100": "NvidiaTeslaP100",
    "nvidiateslap100": "NvidiaTeslaP100",
    "l4": "NvidiaL4X1",
    "l4x1": "NvidiaL4X1",
    "nvidial4x1": "NvidiaL4X1",
    "cpu": "cpu",
    "none": "cpu",
    "off": "cpu",
}

_SCRIPT_RE = re.compile(r"^scripts/[A-Za-z0-9_/-]+\.py$")
_GIT_REF_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,49}$")
_SHAPE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_UNSAFE_ARG_TOKENS = ("`", "$(", ";", "|", "&", ">", "<", "\n", "\r", "\x00")


def slugify(text: str) -> str:
    """Convert a display title into a valid Kaggle kernel slug."""
    s = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return (s[:50].rstrip("-")) or "cefw-gpu-benchmark"


def normalize_machine_shape(shape: str) -> str:
    """Normalize accelerator aliases (e.g. ``dual-t4`` -> ``NvidiaTeslaT4X2``)."""
    raw = str(shape or "").strip()
    if not raw:
        return DEFAULT_MACHINE_SHAPE
    return MACHINE_SHAPE_ALIASES.get(raw.lower(), raw)


def is_cpu_shape(shape: str) -> bool:
    """Return True if the normalized machine shape represents CPU-only mode."""
    return normalize_machine_shape(shape).lower() == "cpu"


def parse_script_args(raw_args: str) -> List[str]:
    """Validate and split optional CLI arguments for the target benchmark script."""
    text = str(raw_args or "").strip()
    if not text:
        return []
    for bad in _UNSAFE_ARG_TOKENS:
        if bad in text:
            raise ValueError(
                f"Unsafe character sequence {bad!r} in script_args. "
                "Pass plain CLI flags/values only."
            )
    try:
        tokens = shlex.split(text)
    except ValueError as exc:
        raise ValueError(f"Invalid script_args quoting: {exc}") from exc
    return tokens


def validate_inputs(
    *,
    kaggle_username: str,
    kaggle_key: str,
    script: str,
    script_args: str = "",
    git_ref: str = "",
    default_git_ref: str = "",
    kernel_title: str = DEFAULT_KERNEL_TITLE,
    kernel_slug: str = "",
    machine_shape: str = DEFAULT_MACHINE_SHAPE,
    sleep_time: str = str(DEFAULT_SLEEP_TIME),
    timeout_minutes: str = str(DEFAULT_TIMEOUT_MINUTES),
    repo: str = DEFAULT_REPO,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate all secrets and inputs, returning a normalized config dict."""
    errors: List[str] = []

    username = str(kaggle_username or "").strip()
    key = str(kaggle_key or "").strip()
    if not username:
        errors.append(
            "Missing required secret KAGGLE_USERNAME. "
            "Configure KAGGLE_USERNAME and KAGGLE_KEY in GitHub Actions secrets."
        )
    if not key:
        errors.append(
            "Missing required secret KAGGLE_KEY. "
            "Configure KAGGLE_USERNAME and KAGGLE_KEY in GitHub Actions secrets."
        )

    target_script = str(script or DEFAULT_SCRIPT).strip() or DEFAULT_SCRIPT
    if not _SCRIPT_RE.match(target_script) or ".." in target_script:
        errors.append(
            f"Invalid script input {target_script!r}. "
            "Provide a relative path under cefw_act/scripts/ (e.g. scripts/run_stage1_sanity.py)."
        )
    elif repo_root is not None:
        script_path = Path(repo_root) / "cefw_act" / target_script
        if not script_path.is_file():
            errors.append(f"Target script not found at cefw_act/{target_script}.")

    parsed_args: List[str] = []
    try:
        parsed_args = parse_script_args(script_args)
    except ValueError as exc:
        errors.append(str(exc))

    resolved_ref = str(git_ref or "").strip() or str(default_git_ref or "").strip()
    if not resolved_ref:
        errors.append("Missing git_ref and default GITHUB_SHA.")
    elif (
        not _GIT_REF_RE.match(resolved_ref)
        or ".." in resolved_ref
        or resolved_ref.startswith("-")
    ):
        errors.append(f"Invalid git_ref {resolved_ref!r}.")

    title = str(kernel_title or DEFAULT_KERNEL_TITLE).strip() or DEFAULT_KERNEL_TITLE
    if len(title) > 100 or any(ch in title for ch in ("\n", "\r", "\x00")):
        errors.append(f"Invalid kernel_title {title!r}.")

    slug = str(kernel_slug or "").strip()
    if slug:
        if not _SLUG_RE.match(slug):
            errors.append(
                f"Invalid kernel_slug {slug!r}. Must match ^[a-z0-9][a-z0-9-]{{0,49}}$."
            )
    else:
        slug = slugify(title)

    raw_shape = str(machine_shape or DEFAULT_MACHINE_SHAPE).strip() or DEFAULT_MACHINE_SHAPE
    if not _SHAPE_RE.match(raw_shape):
        errors.append(f"Invalid machine_shape {raw_shape!r}.")
        norm_shape = DEFAULT_MACHINE_SHAPE
    else:
        norm_shape = normalize_machine_shape(raw_shape)

    sleep_str = str(sleep_time or DEFAULT_SLEEP_TIME).strip() or str(DEFAULT_SLEEP_TIME)
    if not re.match(r"^[1-9][0-9]*$", sleep_str):
        errors.append(f"Invalid sleep_time {sleep_str!r}. Must be a positive integer.")
        sleep_val = DEFAULT_SLEEP_TIME
    else:
        sleep_val = int(sleep_str)
        if sleep_val > 600:
            errors.append(f"sleep_time {sleep_val} exceeds maximum of 600 seconds.")

    timeout_str = str(timeout_minutes or DEFAULT_TIMEOUT_MINUTES).strip() or str(
        DEFAULT_TIMEOUT_MINUTES
    )
    if not re.match(r"^[1-9][0-9]*$", timeout_str):
        errors.append(
            f"Invalid timeout_minutes {timeout_str!r}. Must be a positive integer."
        )
        timeout_val = DEFAULT_TIMEOUT_MINUTES
    else:
        timeout_val = int(timeout_str)
        if timeout_val > 720:
            errors.append(f"timeout_minutes {timeout_val} exceeds maximum of 720 minutes.")

    repo_clean = str(repo or DEFAULT_REPO).strip() or DEFAULT_REPO
    if not _REPO_RE.match(repo_clean):
        errors.append(f"Invalid repository {repo_clean!r}.")

    if errors:
        raise ValueError("\n".join(errors))

    return {
        "kaggle_username": username,
        "script": target_script,
        "script_args": parsed_args,
        "script_args_json": json.dumps(parsed_args),
        "git_ref": resolved_ref,
        "kernel_title": title,
        "kernel_slug": slug,
        "kernel_id": f"{username}/{slug}",
        "machine_shape": norm_shape,
        "enable_gpu": not is_cpu_shape(norm_shape),
        "sleep_time": sleep_val,
        "timeout_minutes": timeout_val,
        "repository": repo_clean,
    }


def build_kernel_metadata(
    *,
    kaggle_username: str,
    kernel_slug: str,
    kernel_title: str,
    machine_shape: str = DEFAULT_MACHINE_SHAPE,
    code_file: str = RUNNER_FILENAME,
    include_machine_shape: bool = True,
) -> Dict[str, Any]:
    """Build a ``kernel-metadata.json`` payload for ``kaggle kernels push``."""
    norm_shape = normalize_machine_shape(machine_shape)
    enable_gpu = not is_cpu_shape(norm_shape)
    meta: Dict[str, Any] = {
        "id": f"{kaggle_username}/{kernel_slug}",
        "title": kernel_title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": enable_gpu,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    if enable_gpu and include_machine_shape and norm_shape:
        meta["machine_shape"] = norm_shape
    return meta


def render_runner_script(
    *,
    repository: str,
    git_ref: str,
    script: str,
    script_args: Sequence[str] = (),
    expected_machine_shape: str = DEFAULT_MACHINE_SHAPE,
) -> str:
    """Render a self-contained Python runner script for execution inside Kaggle.

    All configuration values are embedded via ``json.dumps`` to avoid any code
    or shell injection.
    """
    config_json = json.dumps(
        {
            "repository": repository,
            "git_ref": git_ref,
            "script": script,
            "script_args": list(script_args),
            "expected_machine_shape": expected_machine_shape,
        },
        indent=2,
    )
    return f'''#!/usr/bin/env python3
"""Self-contained CEFW Kaggle GPU benchmark runner generated by GitHub Actions."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CONFIG = json.loads({config_json!r})

REQUIRED_PACKAGES = [
    ("yaml", "pyyaml"),
    ("psutil", "psutil"),
    ("polars", "polars"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("pandas", "pandas"),
    ("pyarrow", "pyarrow"),
    ("matplotlib", "matplotlib"),
    ("requests", "requests"),
]


def collect_gpu_topology() -> dict:
    info = {{
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
        "cpu_count": os.cpu_count() or 1,
        "expected_machine_shape": CONFIG["expected_machine_shape"],
    }}
    try:
        import torch

        info["torch_version"] = getattr(torch, "__version__", "unknown")
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        cuda_ok = bool(torch.cuda.is_available())
        n_gpus = int(torch.cuda.device_count()) if cuda_ok else 0
        info["cuda_available"] = cuda_ok
        info["device_count"] = n_gpus
        for idx in range(n_gpus):
            props = torch.cuda.get_device_properties(idx)
            info["devices"].append(
                {{
                    "index": idx,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / (1024 ** 3), 2),
                }}
            )
    except Exception as exc:
        info["torch_error"] = str(exc)
    return info


def clone_exact_commit(repo_url: str, git_ref: str, dest: Path) -> str:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    # Try shallow fetch of exact commit SHA / ref first
    subprocess.run(["git", "init"], cwd=str(dest), check=True)
    subprocess.run(["git", "remote", "add", "origin", repo_url], cwd=str(dest), check=True)
    fetch = subprocess.run(
        ["git", "fetch", "--depth", "1", "origin", git_ref],
        cwd=str(dest),
        check=False,
    )
    if fetch.returncode == 0:
        subprocess.run(["git", "checkout", "FETCH_HEAD"], cwd=str(dest), check=True)
    else:
        # Fallback to full clone when server disallows shallow fetch of a ref
        shutil.rmtree(dest)
        subprocess.run(["git", "clone", repo_url, str(dest)], check=True)
        subprocess.run(["git", "checkout", git_ref], cwd=str(dest), check=True)

    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(dest),
        capture_output=True,
        text=True,
        check=True,
    )
    return rev.stdout.strip()


def ensure_dependencies() -> list[str]:
    missing = [
        pip_name
        for import_name, pip_name in REQUIRED_PACKAGES
        if importlib.util.find_spec(import_name) is None
    ]
    if missing:
        print(f"[runner] Installing missing packages: {{missing}}", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", *missing],
            check=True,
        )
    else:
        print("[runner] All required Python dependencies are already installed.", flush=True)
    return missing


def main() -> int:
    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    repo_dir = Path(tempfile.gettempdir()) / "cefw_repo"
    reports_export_dir = work_dir / "cefw_reports"
    metrics_path = work_dir / "{METRICS_FILENAME}"
    log_path = work_dir / "benchmark_runner.log"

    gpu_info = collect_gpu_topology()
    print(
        f"[runner] CUDA available={{gpu_info['cuda_available']}} "
        f"| device_count={{gpu_info['device_count']}} "
        f"| cpus={{gpu_info['cpu_count']}} "
        f"| expected_shape={{gpu_info['expected_machine_shape']}}",
        flush=True,
    )
    for dev in gpu_info["devices"]:
        print(
            f"  cuda:{{dev['index']}} -> {{dev['name']}} ({{dev['total_memory_gb']:.2f}} GB VRAM)",
            flush=True,
        )

    t_start = time.perf_counter()
    resolved_commit = ""
    installed_packages: list[str] = []
    exit_code = 1
    error_message = ""
    copied_reports: list[str] = []
    parsed_reports: dict[str, object] = {{}}

    try:
        repo_url = f"https://github.com/{{CONFIG['repository']}}.git"
        print(f"[runner] Cloning {{repo_url}} @ {{CONFIG['git_ref']}} into {{repo_dir}}", flush=True)
        resolved_commit = clone_exact_commit(repo_url, CONFIG["git_ref"], repo_dir)
        print(f"[runner] Checked out commit {{resolved_commit}}", flush=True)

        installed_packages = ensure_dependencies()

        script_rel = CONFIG["script"]
        script_path = repo_dir / "cefw_act" / script_rel
        if not script_path.is_file():
            raise FileNotFoundError(f"Target script not found: {{script_path}}")

        reports_dir = repo_dir / "cefw_act" / "reports"
        before_mtimes = {{
            p.relative_to(reports_dir).as_posix(): p.stat().st_mtime
            for p in reports_dir.rglob("*")
            if p.is_file()
        }} if reports_dir.exists() else {{}}

        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{{repo_dir}}{{os.pathsep}}{{existing_pp}}" if existing_pp else str(repo_dir)
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [sys.executable, str(script_path), *CONFIG["script_args"]]
        print(f"[runner] Executing: {{cmd}}", flush=True)

        with open(log_path, "w", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_f.write(line)
            exit_code = proc.wait()

        if reports_dir.exists():
            reports_export_dir.mkdir(parents=True, exist_ok=True)
            for p in sorted(reports_dir.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(reports_dir).as_posix()
                prev = before_mtimes.get(rel)
                if prev is None or p.stat().st_mtime > prev:
                    dst = reports_export_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dst)
                    copied_reports.append(rel)
                    if p.suffix.lower() == ".json":
                        try:
                            parsed_reports[rel] = json.loads(p.read_text(encoding="utf-8"))
                        except Exception as exc:
                            parsed_reports[rel] = {{"_parse_error": str(exc)}}

        if exit_code != 0:
            error_message = f"Benchmark script exited with non-zero code {{exit_code}}"
    except Exception as exc:
        error_message = f"{{type(exc).__name__}}: {{exc}}"
        print(f"[runner] ERROR: {{error_message}}", flush=True)
    finally:
        duration_sec = round(time.perf_counter() - t_start, 3)
        status = "PASS" if exit_code == 0 and not error_message else "FAIL"
        payload = {{
            "status": status,
            "exit_code": exit_code,
            "error": error_message,
            "repository": CONFIG["repository"],
            "git_ref": CONFIG["git_ref"],
            "resolved_commit": resolved_commit,
            "script": CONFIG["script"],
            "script_args": CONFIG["script_args"],
            "duration_sec": duration_sec,
            "gpu_topology": gpu_info,
            "installed_packages": installed_packages,
            "reports_exported": copied_reports,
            "reports": parsed_reports,
        }}
        metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[runner] Wrote structured metrics to {{metrics_path}} (status={{status}}, duration={{duration_sec}}s)", flush=True)

    return 0 if exit_code == 0 and not error_message else (exit_code or 1)


if __name__ == "__main__":
    raise SystemExit(main())
'''


def prepare_kernel_bundle(
    staging_dir: Path,
    *,
    kaggle_username: str,
    kernel_slug: str,
    kernel_title: str,
    repository: str,
    git_ref: str,
    script: str,
    script_args: Sequence[str] = (),
    machine_shape: str = DEFAULT_MACHINE_SHAPE,
) -> Tuple[Path, Path]:
    """Write ``kernel-metadata.json`` and ``cefw_benchmark_runner.py`` to ``staging_dir``."""
    staging_dir = Path(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    meta = build_kernel_metadata(
        kaggle_username=kaggle_username,
        kernel_slug=kernel_slug,
        kernel_title=kernel_title,
        machine_shape=machine_shape,
        code_file=RUNNER_FILENAME,
        include_machine_shape=True,
    )
    meta_path = staging_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    runner_src = render_runner_script(
        repository=repository,
        git_ref=git_ref,
        script=script,
        script_args=script_args,
        expected_machine_shape=normalize_machine_shape(machine_shape),
    )
    runner_path = staging_dir / RUNNER_FILENAME
    runner_path.write_text(runner_src, encoding="utf-8")
    return meta_path, runner_path


def _extract_kernel_id_from_push_output(output: str, fallback_id: str) -> str:
    """Extract authoritative ``owner/slug`` from ``kaggle kernels push`` stdout."""
    match = re.search(
        r"https?://(?:www\.)?kaggle\.com/(?:code/)?([A-Za-z0-9_-]+/[A-Za-z0-9_-]+)",
        output or "",
    )
    if match:
        return match.group(1)
    return fallback_id


def push_kernel(
    staging_dir: Path,
    *,
    run_cmd: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str:
    """Push a prepared kernel directory via ``kaggle kernels push``.

    If the installed Kaggle CLI rejects ``machine_shape`` (or reports an
    unrecognized metadata field), removes ``machine_shape`` and retries once.
    Returns the authoritative ``owner/slug`` kernel id.
    """
    staging_dir = Path(staging_dir)
    meta_path = staging_dir / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fallback_id = str(meta["id"])

    cmd = ["kaggle", "kernels", "push", "-p", str(staging_dir)]
    res = run_cmd(cmd, capture_output=True, text=True, check=False)
    combined = f"{res.stdout or ''}\n{res.stderr or ''}".strip()

    if res.returncode != 0 and "machine_shape" in meta:
        lower = combined.lower()
        if any(
            token in lower
            for token in (
                "machine_shape",
                "machineshape",
                "unexpected",
                "unknown",
                "invalid",
                "unrecognized",
            )
        ):
            print(
                "::warning::Kaggle CLI rejected machine_shape metadata; "
                "retrying push without machine_shape (GPU remains enabled).",
                flush=True,
            )
            meta.pop("machine_shape", None)
            meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            res = run_cmd(cmd, capture_output=True, text=True, check=False)
            combined = f"{res.stdout or ''}\n{res.stderr or ''}".strip()

    if res.stdout:
        print(res.stdout, flush=True)
    if res.returncode != 0:
        if res.stderr:
            print(res.stderr, file=sys.stderr, flush=True)
        raise RuntimeError(
            f"kaggle kernels push failed (exit {res.returncode}): {combined[:500]}"
        )

    return _extract_kernel_id_from_push_output(combined, fallback_id)


def parse_kernel_status(output: str) -> str:
    """Parse ``kaggle kernels status`` output into a normalized state string.

    Returns one of: ``queued``, ``running``, ``complete``, ``error``,
    ``cancelled``, or ``unknown``.
    """
    text = str(output or "").strip().lower()
    if not text:
        return "unknown"

    # Match enum forms like KernelWorkerStatus.COMPLETE or quoted "complete"
    patterns = [
        (r"\bcomplete\b|kernelworkerstatus\.complete", "complete"),
        (r"\berror\b|kernelworkerstatus\.error", "error"),
        (
            r"\bcancel_?acknowledged\b|\bcancelled\b|\bcanceled\b|kernelworkerstatus\.cancel",
            "cancelled",
        ),
        (r"\brunning\b|kernelworkerstatus\.running", "running"),
        (r"\bqueued\b|\bnew\b|kernelworkerstatus\.queued", "queued"),
    ]
    for pat, state in patterns:
        if re.search(pat, text):
            return state
    return "unknown"


def poll_kernel(
    kernel_id: str,
    *,
    sleep_time: int = DEFAULT_SLEEP_TIME,
    timeout_minutes: int = DEFAULT_TIMEOUT_MINUTES,
    run_cmd: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> str:
    """Poll ``kaggle kernels status`` until terminal state or timeout."""
    deadline = monotonic_fn() + max(timeout_minutes, 1) * 60
    consecutive_errors = 0
    last_state = "unknown"

    while True:
        res = run_cmd(
            ["kaggle", "kernels", "status", kernel_id],
            capture_output=True,
            text=True,
            check=False,
        )
        combined = f"{res.stdout or ''}\n{res.stderr or ''}".strip()
        if res.returncode != 0:
            consecutive_errors += 1
            print(
                f"[poll] Warning: status check failed ({consecutive_errors}/5): {combined[:300]}",
                flush=True,
            )
            if consecutive_errors >= 5:
                raise RuntimeError(
                    f"kaggle kernels status failed 5 consecutive times: {combined[:400]}"
                )
        else:
            consecutive_errors = 0
            last_state = parse_kernel_status(combined)
            print(f"[poll] {kernel_id} -> {last_state} ({combined.splitlines()[0] if combined else ''})", flush=True)
            if last_state == "complete":
                return "complete"
            if last_state == "error":
                raise RuntimeError(f"Kaggle kernel {kernel_id} ended in ERROR state: {combined}")
            if last_state == "cancelled":
                raise RuntimeError(
                    f"Kaggle kernel {kernel_id} was cancelled: {combined}"
                )

        if monotonic_fn() >= deadline:
            raise TimeoutError(
                f"Timed out after {timeout_minutes}m waiting for Kaggle kernel "
                f"{kernel_id} (last state: {last_state})."
            )
        sleep_fn(sleep_time)


def download_kernel_output(
    kernel_id: str,
    out_dir: Path,
    *,
    run_cmd: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> List[Path]:
    """Download Kaggle kernel outputs into ``out_dir`` via ``kaggle kernels output``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_cmd(
        ["kaggle", "kernels", "output", kernel_id, "-p", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.stdout:
        print(res.stdout, flush=True)
    if res.returncode != 0:
        if res.stderr:
            print(res.stderr, file=sys.stderr, flush=True)
        raise RuntimeError(
            f"kaggle kernels output failed (exit {res.returncode}): "
            f"{(res.stderr or res.stdout or '')[:400]}"
        )
    return sorted(p for p in out_dir.rglob("*") if p.is_file())


def _find_non_finite_values(obj: Any, path: str = "$") -> List[str]:
    """Recursively find NaN/Inf numeric values or stringified NaN/Inf tokens."""
    issues: List[str] = []
    if isinstance(obj, bool):
        return issues
    if isinstance(obj, (int, float)):
        if not math.isfinite(obj):
            issues.append(f"{path}={obj!r}")
    elif isinstance(obj, str):
        if obj.strip().lower() in {"nan", "inf", "-inf", "+inf", "infinity", "-infinity"}:
            issues.append(f"{path}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            issues.extend(_find_non_finite_values(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            issues.extend(_find_non_finite_values(item, f"{path}[{idx}]"))
    return issues


def _is_in_cloned_repo(path: Path, out_dir: Path) -> bool:
    """Return True if ``path`` lies under a ``cefw_repo/`` subdirectory of ``out_dir``."""
    try:
        rel_parts = path.relative_to(out_dir).parts
    except ValueError:
        return False
    return "cefw_repo" in rel_parts[:-1]


def verify_outputs(
    out_dir: Path,
    *,
    summary_path: Optional[Path] = None,
    poll_outcome: str = "success",
    print_summary: bool = True,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Verify downloaded Kaggle outputs and optionally write a Markdown summary.

    Defensively ignores files under any ``cefw_repo/`` subdirectory so historical
    committed reports from a cloned repository are never treated as current-run
    outputs. Always renders the Markdown summary and prints it to stdout when
    ``print_summary`` is True, in addition to writing ``summary_path`` if given.

    Returns ``(ok, errors, summary_data)``.
    """
    out_dir = Path(out_dir)
    errors: List[str] = []
    metrics_data: Dict[str, Any] = {}

    if poll_outcome != "success":
        errors.append(f"Kaggle kernel polling did not succeed (outcome={poll_outcome}).")

    if not out_dir.exists():
        errors.append(f"Output directory does not exist: {out_dir}")
        output_files: List[Path] = []
    else:
        all_files = sorted(p for p in out_dir.rglob("*") if p.is_file())
        output_files = [p for p in all_files if not _is_in_cloned_repo(p, out_dir)]
        if not output_files:
            errors.append(f"No output files were downloaded into {out_dir}.")

    metrics_file = out_dir / METRICS_FILENAME
    if not metrics_file.is_file():
        errors.append(f"Missing expected structured metrics file: {METRICS_FILENAME}")
    elif metrics_file.stat().st_size == 0:
        errors.append(f"Structured metrics file is empty: {METRICS_FILENAME}")
    else:
        try:
            loaded = json.loads(metrics_file.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict) or not loaded:
                errors.append(f"{METRICS_FILENAME} must contain a non-empty JSON object.")
            else:
                metrics_data = loaded
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in {METRICS_FILENAME}: {exc}")

    if metrics_data:
        if metrics_data.get("exit_code") != 0:
            errors.append(
                f"Benchmark script exited with non-zero exit_code={metrics_data.get('exit_code')!r} "
                f"(error={metrics_data.get('error')!r})."
            )
        if str(metrics_data.get("status", "")).upper() != "PASS":
            errors.append(
                f"Benchmark metrics status is {metrics_data.get('status')!r}, expected 'PASS'."
            )
        non_finite = _find_non_finite_values(metrics_data, METRICS_FILENAME)
        if non_finite:
            errors.append(
                f"Non-finite values detected in {METRICS_FILENAME}: {', '.join(non_finite[:10])}"
            )

        # Check embedded reports if any
        reports = metrics_data.get("reports")
        if isinstance(reports, dict):
            for rep_name, rep_val in reports.items():
                if not rep_val:
                    errors.append(f"Empty report payload for {rep_name}.")
                elif isinstance(rep_val, dict):
                    if "_parse_error" in rep_val:
                        errors.append(f"Failed to parse report {rep_name}: {rep_val['_parse_error']}")
                    rep_status = str(rep_val.get("status", "")).upper()
                    if rep_status in {"FAIL", "ERROR"}:
                        errors.append(f"Report {rep_name} reported status={rep_status}.")

    # Also validate current-run standalone JSON outputs outside cefw_repo/
    for jf in output_files:
        if jf.suffix.lower() != ".json" or jf.name in {METRICS_FILENAME, "kernel-metadata.json"}:
            continue
        if jf.stat().st_size == 0:
            errors.append(f"Empty JSON output file: {jf.relative_to(out_dir).as_posix()}")
            continue
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in {jf.relative_to(out_dir).as_posix()}: {exc}")
            continue
        if not data:
            errors.append(f"Empty JSON object/list in {jf.relative_to(out_dir).as_posix()}")
            continue
        nf = _find_non_finite_values(data, jf.relative_to(out_dir).as_posix())
        if nf:
            errors.append(
                f"Non-finite values detected in {jf.relative_to(out_dir).as_posix()}: {', '.join(nf[:10])}"
            )
        if isinstance(data, dict) and str(data.get("status", "")).upper() in {"FAIL", "ERROR"}:
            errors.append(
                f"Output report {jf.relative_to(out_dir).as_posix()} reported status={data.get('status')!r}."
            )

    ok = len(errors) == 0

    md = format_step_summary(
        ok=ok,
        errors=errors,
        metrics=metrics_data,
        files=output_files,
        out_dir=out_dir,
    )
    if print_summary:
        print(md, flush=True)

    if summary_path is not None:
        summary_path = Path(summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(md)

    return ok, errors, metrics_data


def format_step_summary(
    *,
    ok: bool,
    errors: Sequence[str],
    metrics: Dict[str, Any],
    files: Sequence[Path],
    out_dir: Path,
) -> str:
    """Render a concise Markdown summary suitable for ``$GITHUB_STEP_SUMMARY``."""
    gpu = metrics.get("gpu_topology") if isinstance(metrics.get("gpu_topology"), dict) else {}
    devices = gpu.get("devices") if isinstance(gpu.get("devices"), list) else []
    gpu_desc = (
        ", ".join(
            f"{d.get('name', 'GPU')} ({d.get('total_memory_gb', '?')} GB)"
            for d in devices
            if isinstance(d, dict)
        )
        or ("CUDA unavailable (CPU)" if gpu else "unknown")
    )
    badge = "PASS" if ok else "FAIL"
    lines = [
        f"## Kaggle GPU Benchmark Summary ({badge})",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Verification | **{badge}** |",
        f"| Script | `{metrics.get('script', 'unknown')}` |",
        f"| Git Ref / Commit | `{metrics.get('git_ref', 'unknown')}` (`{str(metrics.get('resolved_commit', ''))[:12] or 'n/a'}`) |",
        f"| Requested Shape | `{gpu.get('expected_machine_shape', 'unknown')}` |",
        f"| GPU Topology | {gpu.get('device_count', 0)} device(s): {gpu_desc} |",
        f"| Duration | {metrics.get('duration_sec', 'n/a')} s |",
        f"| Exit Code | `{metrics.get('exit_code', 'n/a')}` |",
        f"| Downloaded Files | {len(files)} |",
        "",
    ]

    reports = metrics.get("reports")
    if isinstance(reports, dict) and reports:
        lines.append("### Report Verdicts")
        lines.append("")
        for name, rep in sorted(reports.items()):
            if isinstance(rep, dict):
                status = rep.get("status", "n/a")
                lines.append(f"- `{name}`: status=`{status}`")
        lines.append("")

    if errors:
        lines.append("### Verification Errors")
        lines.append("")
        for err in errors:
            lines.append(f"- {err}")
        lines.append("")

    return "\n".join(lines) + "\n"


def _write_github_output(values: Dict[str, Any]) -> None:
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if not gh_out:
        return
    with open(gh_out, "a", encoding="utf-8") as f:
        for k, v in values.items():
            text = str(v)
            if "\n" in text:
                raise ValueError(f"Refusing to write multiline value for GITHUB_OUTPUT key {k!r}")
            f.write(f"{k}={text}\n")


def _cmd_validate(args: argparse.Namespace) -> int:
    cfg = validate_inputs(
        kaggle_username=os.environ.get("KAGGLE_USERNAME", ""),
        kaggle_key=os.environ.get("KAGGLE_KEY", ""),
        script=os.environ.get("INPUT_SCRIPT", DEFAULT_SCRIPT),
        script_args=os.environ.get("INPUT_SCRIPT_ARGS", ""),
        git_ref=os.environ.get("INPUT_GIT_REF", ""),
        default_git_ref=os.environ.get("GITHUB_SHA", ""),
        kernel_title=os.environ.get("INPUT_KERNEL_TITLE", DEFAULT_KERNEL_TITLE),
        kernel_slug=os.environ.get("INPUT_KERNEL_SLUG", ""),
        machine_shape=os.environ.get("INPUT_MACHINE_SHAPE", DEFAULT_MACHINE_SHAPE),
        sleep_time=os.environ.get("INPUT_SLEEP_TIME", str(DEFAULT_SLEEP_TIME)),
        timeout_minutes=os.environ.get("INPUT_TIMEOUT_MINUTES", str(DEFAULT_TIMEOUT_MINUTES)),
        repo=os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO),
        repo_root=Path(args.repo_root),
    )
    _write_github_output(
        {
            "script": cfg["script"],
            "script_args_json": cfg["script_args_json"],
            "git_ref": cfg["git_ref"],
            "kernel_title": cfg["kernel_title"],
            "kernel_slug": cfg["kernel_slug"],
            "kernel_id": cfg["kernel_id"],
            "machine_shape": cfg["machine_shape"],
            "enable_gpu": str(cfg["enable_gpu"]).lower(),
            "sleep_time": str(cfg["sleep_time"]),
            "timeout_minutes": str(cfg["timeout_minutes"]),
            "repository": cfg["repository"],
        }
    )
    print(
        f"Pre-flight validation passed: script=cefw_act/{cfg['script']} "
        f"ref={cfg['git_ref']} shape={cfg['machine_shape']} kernel={cfg['kernel_id']}",
        flush=True,
    )
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    script_args = json.loads(os.environ.get("SCRIPT_ARGS_JSON", "[]"))
    meta_path, runner_path = prepare_kernel_bundle(
        Path(args.staging_dir),
        kaggle_username=os.environ["KAGGLE_USERNAME"].strip(),
        kernel_slug=os.environ["KERNEL_SLUG"].strip(),
        kernel_title=os.environ["KERNEL_TITLE"].strip(),
        repository=os.environ.get("TARGET_REPOSITORY", DEFAULT_REPO).strip(),
        git_ref=os.environ["TARGET_GIT_REF"].strip(),
        script=os.environ["TARGET_SCRIPT"].strip(),
        script_args=script_args,
        machine_shape=os.environ.get("MACHINE_SHAPE", DEFAULT_MACHINE_SHAPE).strip(),
    )
    print(f"Prepared Kaggle bundle: {meta_path} and {runner_path}", flush=True)
    return 0


def _cmd_push(args: argparse.Namespace) -> int:
    kernel_id = push_kernel(Path(args.staging_dir))
    _write_github_output({"kernel_id": kernel_id})
    print(f"Pushed Kaggle kernel: {kernel_id}", flush=True)
    return 0


def _cmd_poll(args: argparse.Namespace) -> int:
    kernel_id = os.environ["KERNEL_ID"].strip()
    sleep_time = int(os.environ.get("SLEEP_TIME", str(DEFAULT_SLEEP_TIME)))
    timeout_minutes = int(os.environ.get("TIMEOUT_MINUTES", str(DEFAULT_TIMEOUT_MINUTES)))
    state = poll_kernel(kernel_id, sleep_time=sleep_time, timeout_minutes=timeout_minutes)
    print(f"Kaggle kernel {kernel_id} finished with state={state}", flush=True)
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    kernel_id = os.environ["KERNEL_ID"].strip()
    files = download_kernel_output(kernel_id, Path(args.out_dir))
    print(f"Downloaded {len(files)} file(s) from {kernel_id} into {args.out_dir}", flush=True)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    summary_env = os.environ.get("GITHUB_STEP_SUMMARY")
    summary_path = Path(summary_env) if summary_env else None
    poll_outcome = os.environ.get("POLL_OUTCOME", "success")
    ok, errors, _ = verify_outputs(
        Path(args.out_dir),
        summary_path=summary_path,
        poll_outcome=poll_outcome,
    )
    if not ok:
        for err in errors:
            print(f"::error::{err}", flush=True)
        return 1
    print("Benchmark output and metrics verification passed.", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CEFW Kaggle GPU Benchmark workflow helper")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate secrets and workflow inputs")
    p_val.add_argument("--repo-root", default=".", help="Path to repository root")
    p_val.set_defaults(func=_cmd_validate)

    p_prep = sub.add_parser("prepare", help="Prepare Kaggle kernel-metadata.json and runner")
    p_prep.add_argument("--staging-dir", required=True, help="Directory for staged kernel files")
    p_prep.set_defaults(func=_cmd_prepare)

    p_push = sub.add_parser("push", help="Push Kaggle kernel with machine_shape fallback")
    p_push.add_argument("--staging-dir", required=True, help="Directory containing staged kernel")
    p_push.set_defaults(func=_cmd_push)

    p_poll = sub.add_parser("poll", help="Poll Kaggle kernel status until completion")
    p_poll.set_defaults(func=_cmd_poll)

    p_dl = sub.add_parser("download", help="Download Kaggle kernel outputs")
    p_dl.add_argument("--out-dir", required=True, help="Directory to save downloaded outputs")
    p_dl.set_defaults(func=_cmd_download)

    p_ver = sub.add_parser("verify", help="Verify downloaded outputs and publish summary")
    p_ver.add_argument("--out-dir", required=True, help="Directory containing downloaded outputs")
    p_ver.set_defaults(func=_cmd_verify)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"::error::{exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
