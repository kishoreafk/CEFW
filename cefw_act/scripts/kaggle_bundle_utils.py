"""Shared auto-discovery and tar+base64 packaging helpers for Kaggle notebooks.

Dynamically discovers all required Python modules (``.py``) and YAML configs
(``.yaml``, ``.yml``) under ``cefw_act/`` while excluding transient artifacts,
tests, generated reports, and ``kaggle_*`` output directories so generated
notebooks never drift from the package tree or fail with ``ModuleNotFoundError``.
"""

from __future__ import annotations

import base64
import io
import os
import tarfile
from pathlib import Path
from typing import Optional, Sequence

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MACHINE_SHAPE = "NvidiaTeslaT4X2"

EXCLUDED_DIR_NAMES = frozenset(
    {
        "__pycache__",
        "tests",
        "reports",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".git",
    }
)
EXCLUDED_DIR_PREFIXES = ("kaggle_", ".")
INCLUDED_SUFFIXES = frozenset({".py", ".yaml", ".yml"})


def _is_excluded_dir(name: str) -> bool:
    return name in EXCLUDED_DIR_NAMES or any(
        name.startswith(prefix) for prefix in EXCLUDED_DIR_PREFIXES
    )


def discover_code_files(root: Optional[Path] = None) -> list[str]:
    """Return sorted POSIX relative paths of all source/config files under ``root``.

    Includes ``.py``, ``.yaml``, and ``.yml`` files under ``cefw_act/`` and
    excludes ``__pycache__``, ``*.pyc``, ``tests/``, ``reports/``, hidden
    directories, and ``kaggle_*/`` directories.
    """
    base = Path(root).resolve() if root is not None else PACKAGE_ROOT
    discovered: list[str] = []

    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if not _is_excluded_dir(d))
        cur_dir = Path(dirpath)
        for fname in sorted(filenames):
            if fname.startswith(".") or fname.endswith(".pyc"):
                continue
            fpath = cur_dir / fname
            if fpath.suffix.lower() not in INCLUDED_SUFFIXES:
                continue
            if not fpath.is_file():
                continue
            rel = fpath.relative_to(base).as_posix()
            discovered.append(rel)

    discovered.sort()
    return discovered


CODE_FILES: list[str] = discover_code_files()


def pack_cefw_tar_b64(
    root: Optional[Path] = None,
    code_files: Optional[Sequence[str]] = None,
) -> str:
    """Pack discovered ``cefw_act`` source/config files into a base64 ``.tar.gz``."""
    base = Path(root).resolve() if root is not None else PACKAGE_ROOT
    rel_paths = (
        discover_code_files(base)
        if code_files is None
        else sorted(Path(rel).as_posix() for rel in code_files)
    )
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in rel_paths:
            p = base / rel
            if p.is_file():
                tf.add(str(p), arcname=f"cefw_act/{rel}")
    return base64.b64encode(buf.getvalue()).decode("ascii")
