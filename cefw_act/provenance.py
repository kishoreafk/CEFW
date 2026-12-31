"""Git-commit provenance metadata and summary-report schema validator for CEFW-Act."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union


REPO_ROOT = Path(__file__).resolve().parents[1]


def get_git_commit(repo_root: Optional[Path] = None) -> str:
    """Return the current HEAD git commit hash, or ``'unknown'`` if unavailable."""
    cwd = Path(repo_root) if repo_root is not None else REPO_ROOT
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        commit = proc.stdout.strip()
        return commit if commit else "unknown"
    except Exception:
        return "unknown"


def is_git_dirty(repo_root: Optional[Path] = None) -> Optional[bool]:
    """Return whether the git working tree has uncommitted modifications."""
    cwd = Path(repo_root) if repo_root is not None else REPO_ROOT
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return bool(proc.stdout.strip())
    except Exception:
        return None


def compute_file_sha256(path: Union[str, Path]) -> Optional[str]:
    """Compute SHA-256 hex digest of ``path`` if it exists as a regular file."""
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_input_path(path: Union[str, Path], repo_root: Path) -> str:
    p = Path(path)
    try:
        return p.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def build_provenance(
    script_name: str,
    input_files: Sequence[Union[str, Path]] = (),
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build a JSON-serializable provenance block for benchmark summary artifacts."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    formatted_inputs: List[str] = []
    input_hashes: Dict[str, str] = {}
    for raw_path in input_files:
        p = Path(raw_path)
        label = _format_input_path(p, root)
        formatted_inputs.append(label)
        digest = compute_file_sha256(p)
        if digest is not None:
            input_hashes[label] = digest

    return {
        "git_commit": get_git_commit(root),
        "git_dirty": is_git_dirty(root),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "script_name": str(script_name),
        "input_files": formatted_inputs,
        "input_file_sha256": input_hashes,
    }


def _iter_paired_test_dicts(obj: Any, prefix: str = "") -> List[Tuple[str, Mapping[str, Any]]]:
    """Recursively collect all paired statistical test dicts containing ``wilcoxon_p``."""
    found: List[Tuple[str, Mapping[str, Any]]] = []
    if isinstance(obj, Mapping):
        if "wilcoxon_p" in obj:
            found.append((prefix or "<root>", obj))
            return found
        for key, val in obj.items():
            if key == "provenance":
                continue
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            found.extend(_iter_paired_test_dicts(val, child_prefix))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            child_prefix = f"{prefix}[{idx}]"
            found.extend(_iter_paired_test_dicts(item, child_prefix))
    return found


def validate_summary_provenance(
    report: Mapping[str, Any],
    *,
    require_git_commit: bool = True,
) -> List[str]:
    """Validate provenance metadata and required statistical keys in a summary report.

    Returns a list of human-readable error strings (empty list means valid).
    """
    errors: List[str] = []
    if not isinstance(report, Mapping):
        return ["Report root must be a JSON object."]

    prov = report.get("provenance")
    if not isinstance(prov, Mapping):
        errors.append("Missing required top-level 'provenance' object.")
    else:
        git_commit = prov.get("git_commit")
        if not isinstance(git_commit, str) or not git_commit.strip():
            errors.append("Missing or empty 'provenance.git_commit'.")
        elif require_git_commit and git_commit.strip().lower() == "unknown":
            errors.append("'provenance.git_commit' must be a resolved commit hash, not 'unknown'.")

        generated_at = prov.get("generated_at")
        if not isinstance(generated_at, str) or not generated_at.strip():
            errors.append("Missing or empty 'provenance.generated_at'.")

        script_name = prov.get("script_name")
        if not isinstance(script_name, str) or not script_name.strip():
            errors.append("Missing or empty 'provenance.script_name'.")

        input_files = prov.get("input_files")
        if not isinstance(input_files, list) or len(input_files) == 0:
            errors.append("Missing or empty 'provenance.input_files' list.")

    paired_tests = _iter_paired_test_dicts(report)
    if not paired_tests:
        errors.append("Report contains no paired Wilcoxon statistical test entries.")
    else:
        for loc, test_dict in paired_tests:
            ci_method = test_dict.get("ci_method")
            if not isinstance(ci_method, str) or not ci_method.strip():
                errors.append(f"{loc}: missing required 'ci_method' (expected e.g. 'BCa').")
            for adj_key in ("wilcoxon_p_holm", "wilcoxon_p_bh"):
                val = test_dict.get(adj_key)
                if not isinstance(val, (int, float)) or isinstance(val, bool):
                    errors.append(f"{loc}: missing numeric '{adj_key}'.")
                elif not (0.0 <= float(val) <= 1.0):
                    errors.append(f"{loc}: '{adj_key}'={val} is outside [0.0, 1.0].")

    return errors


def check_provenance_files(
    paths: Sequence[Union[str, Path]],
    *,
    require_git_commit: bool = True,
) -> Tuple[bool, Dict[str, List[str]]]:
    """Validate one or more summary JSON files on disk."""
    errors_by_path: Dict[str, List[str]] = {}
    all_ok = True
    for raw_path in paths:
        p = Path(raw_path)
        key = str(p)
        if not p.is_file():
            errors_by_path[key] = [f"File not found: {p}"]
            all_ok = False
            continue
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            errors_by_path[key] = [f"Failed to parse JSON: {exc}"]
            all_ok = False
            continue
        errs = validate_summary_provenance(payload, require_git_commit=require_git_commit)
        errors_by_path[key] = errs
        if errs:
            all_ok = False
    return all_ok, errors_by_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Validate CEFW summary report provenance & statistical schema.")
    ap.add_argument(
        "--check-provenance",
        action="store_true",
        help="Validate the provided summary JSON report path(s).",
    )
    ap.add_argument(
        "paths",
        nargs="*",
        help="Summary JSON path(s) to validate (defaults to canonical_locked_summary.json and v4_rigor_stats_summary.json).",
    )
    args = ap.parse_args(argv)

    default_reports = REPO_ROOT / "cefw_act" / "reports"
    target_paths = (
        [Path(p) for p in args.paths]
        if args.paths
        else [
            default_reports / "canonical_locked_summary.json",
            default_reports / "v4_rigor_stats_summary.json",
        ]
    )
    ok, errors_by_path = check_provenance_files(target_paths)
    for path_str, errs in errors_by_path.items():
        if errs:
            print(f"[FAIL] {path_str}: {len(errs)} error(s)", file=sys.stderr)
            for msg in errs[:10]:
                print(f"  - {msg}", file=sys.stderr)
            if len(errs) > 10:
                print(f"  ... and {len(errs) - 10} more error(s)", file=sys.stderr)
        else:
            print(f"[PASS] {path_str}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
