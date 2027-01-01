"""Unit tests for Phase 4 Camera-Ready Bundle & Documentation Hygiene."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from cefw_act.scripts.build_camera_ready_bundle import build_camera_ready_bundle

ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
EXPECTED_RUNS = (
    "t2d_capped",
    "t2d_uncapped",
    "ad_capped",
    "ad_uncapped",
    "ibd_capped",
    "ibd_uncapped",
)
EXPECTED_FIGURES = (
    "fig1_acquisition_dualview.png",
    "fig2_anticollapse_and_nrmse.png",
    "fig3_conformal_pareto.png",
    "fig4_blind_ibd_generalization.png",
)


def test_camera_ready_summary_json_schema_and_values() -> None:
    summary_path = ROOT / "reports" / "camera_ready_summary.json"
    assert summary_path.is_file(), f"Missing {summary_path}"

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    runs = data["runs"]
    for rk in EXPECTED_RUNS:
        assert rk in runs, f"Missing run {rk} in camera_ready_summary.json"
        pols = runs[rk]["policies"]
        for pol in ("random", "entropy", "bald", "go_cbed", "jepa", "cefw_canonical"):
            assert pol in pols
            assert len(pols[pol]["rounds_mean"]) == 6
            assert len(pols[pol]["rounds_std"]) == 6

    pareto = data["phase2_pareto"]
    assert pareto["max_replay_err"] == 0.0
    assert len(pareto["t2d"]) == 8
    assert len(pareto["ad"]) == 8
    assert len(pareto["cross_disease_mean"]) == 8


def test_camera_ready_tables_md_sections() -> None:
    tables_path = ROOT / "reports" / "camera_ready_tables.md"
    assert tables_path.is_file(), f"Missing {tables_path}"

    text = tables_path.read_text(encoding="utf-8")
    for needle in (
        "T2D",
        "AD-NS",
        "Blind IBD",
        "Conformal Efficiency–Coverage Pareto",
        "max_replay_err = 0.000000e+00",
        "Top-50 Witness Gene Case Studies",
        "0.1029",
        "1.0469",
        "0.9209",
    ):
        assert needle in text, f"Expected {needle!r} in reports/camera_ready_tables.md"


def test_camera_ready_figures_valid_pngs() -> None:
    fig_dir = ROOT / "reports" / "figures"
    for fname in EXPECTED_FIGURES:
        fpath = fig_dir / fname
        assert fpath.is_file(), f"Missing figure {fpath}"
        raw = fpath.read_bytes()
        assert len(raw) > 10 * 1024, f"Figure {fname} unexpectedly small ({len(raw)} bytes)"
        assert raw.startswith(PNG_MAGIC), f"Figure {fname} missing valid PNG header"


def test_readme_documentation_hygiene() -> None:
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "crispr/perturbation target prioritization" not in readme_text.lower()
    assert "functional genomics" in readme_text.lower()
    assert "0.1029" in readme_text
    assert "reports/camera_ready_tables.md" in readme_text
    for fname in EXPECTED_FIGURES:
        assert f"reports/figures/{fname}" in readme_text


def test_build_camera_ready_bundle_reproduces_in_tmp_path(tmp_path: Path) -> None:
    # Direct Python API invocation
    api_dir = tmp_path / "api_out"
    outputs = build_camera_ready_bundle(api_dir)
    assert outputs["summary_json"].is_file()
    assert outputs["tables_md"].is_file()
    for key in ("fig1", "fig2", "fig3", "fig4"):
        raw = outputs[key].read_bytes()
        assert len(raw) > 10 * 1024
        assert raw.startswith(PNG_MAGIC)

    # Subprocess CLI invocation
    cli_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cefw_act.scripts.build_camera_ready_bundle",
            "--out-dir",
            str(cli_dir),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[camera-ready] wrote summary_json:" in proc.stdout
    assert (cli_dir / "camera_ready_summary.json").read_text(encoding="utf-8") == (
        ROOT / "reports" / "camera_ready_summary.json"
    ).read_text(encoding="utf-8")
    assert (cli_dir / "camera_ready_tables.md").read_text(encoding="utf-8") == (
        ROOT / "reports" / "camera_ready_tables.md"
    ).read_text(encoding="utf-8")
    for fname in EXPECTED_FIGURES:
        fpath = cli_dir / "figures" / fname
        assert fpath.is_file()
        assert fpath.stat().st_size > 10 * 1024
        assert fpath.read_bytes().startswith(PNG_MAGIC)
