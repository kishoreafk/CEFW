"""Unit tests for GitHub Actions workflows and Kaggle benchmark workflow helpers."""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import pytest
import yaml

from cefw_act.scripts import kaggle_benchmark_workflow as kbw

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
MAIN_WORKFLOW_PATH = WORKFLOWS_DIR / "main.yml"
STITCH_WORKFLOW_PATH = WORKFLOWS_DIR / "auto-approve-stitch-pr.yml"


def _load_yaml(path: Path) -> Dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{path} did not parse to a YAML mapping"
    return data


def _get_on_block(workflow: Dict[str, Any]) -> Dict[str, Any]:
    # PyYAML 1.1 parses unquoted `on:` as boolean True
    if "on" in workflow:
        return workflow["on"]
    if True in workflow:
        return workflow[True]
    raise AssertionError("Workflow is missing top-level 'on' trigger block")


def _iter_run_blocks(workflow: Dict[str, Any]) -> List[str]:
    runs: List[str] = []
    for job in (workflow.get("jobs") or {}).values():
        for step in job.get("steps") or []:
            if "run" in step:
                runs.append(str(step["run"]))
    return runs


# ---------------------------------------------------------------------------
# 1. .github/workflows/main.yml validation
# ---------------------------------------------------------------------------


def test_main_workflow_yaml_structure_permissions_and_inputs():
    wf = _load_yaml(MAIN_WORKFLOW_PATH)
    ci_wf = _load_yaml(WORKFLOWS_DIR / "ci.yml")
    on_block = _get_on_block(wf)

    # workflow_run trigger chained to CEFW Split Integrity & Pytest CI completion
    assert "workflow_run" in on_block
    wf_run = on_block["workflow_run"]
    assert wf_run["workflows"] == [ci_wf["name"]]
    assert wf_run["workflows"] == ["CEFW Split Integrity & Pytest CI"]
    assert wf_run["types"] == ["completed"]

    # workflow_dispatch trigger preserved with expected inputs and defaults
    assert "workflow_dispatch" in on_block
    inputs = on_block["workflow_dispatch"]["inputs"]
    for key in (
        "script",
        "script_args",
        "git_ref",
        "kernel_title",
        "kernel_slug",
        "machine_shape",
        "sleep_time",
        "timeout_minutes",
    ):
        assert key in inputs, f"Missing workflow_dispatch input {key!r}"

    assert inputs["script"]["default"] == "scripts/run_stage1_sanity.py"
    assert inputs["script_args"]["default"] == ""
    assert inputs["git_ref"]["default"] == ""
    assert inputs["kernel_title"]["default"] == "CEFW GPU Benchmark"
    assert inputs["kernel_slug"]["default"] == ""
    assert inputs["machine_shape"]["default"] == "NvidiaTeslaT4X2"
    assert inputs["sleep_time"]["default"] == "30"
    assert inputs["timeout_minutes"]["default"] == "45"
    assert wf.get("permissions") == {"contents": "read"}

    # Concurrency configured so back-to-back main merges queue cleanly
    conc = wf.get("concurrency")
    assert isinstance(conc, dict)
    assert conc.get("group") == "kaggle-gpu-benchmark"
    assert conc.get("cancel-in-progress") is False

    # Job-level if: guard allows workflow_dispatch or successful main push workflow_run
    job = wf["jobs"]["kaggle-benchmark"]
    job_if = str(job.get("if", ""))
    assert "github.event_name == 'workflow_dispatch'" in job_if
    assert "github.event.workflow_run.conclusion == 'success'" in job_if
    assert "github.event.workflow_run.head_branch == 'main'" in job_if
    assert "github.event.workflow_run.event == 'push'" in job_if

    # Checkout and validate steps propagate workflow_run.head_sha
    steps = job["steps"]
    checkout_step = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@v4"))
    assert checkout_step.get("with", {}).get("ref") == "${{ github.event.workflow_run.head_sha || github.sha }}"

    validate_step = next(s for s in steps if s.get("id") == "validate")
    assert (
        validate_step["env"]["INPUT_GIT_REF"]
        == "${{ inputs.git_ref || github.event.workflow_run.head_sha || '' }}"
    )


def test_validate_inputs_workflow_run_defaults_with_empty_dispatch_inputs():
    head_sha = "abcdef0123456789abcdef0123456789abcdef01"
    cfg = kbw.validate_inputs(
        kaggle_username="testuser",
        kaggle_key="secret-key",
        script="",
        script_args="",
        git_ref=head_sha,
        default_git_ref="0000000000000000000000000000000000000000",
        kernel_title="",
        kernel_slug="",
        machine_shape="",
        sleep_time="",
        timeout_minutes="",
        repo="kishoreafk/CEFW",
        repo_root=REPO_ROOT,
    )
    assert cfg["script"] == "scripts/run_stage1_sanity.py"
    assert cfg["script_args"] == []
    assert cfg["git_ref"] == head_sha
    assert cfg["kernel_title"] == "CEFW GPU Benchmark"
    assert cfg["kernel_slug"] == "cefw-gpu-benchmark"
    assert cfg["machine_shape"] == "NvidiaTeslaT4X2"
    assert cfg["sleep_time"] == 30
    assert cfg["timeout_minutes"] == 45


def test_main_workflow_steps_and_no_unsafe_interpolation():
    raw_text = MAIN_WORKFLOW_PATH.read_text(encoding="utf-8")
    wf = _load_yaml(MAIN_WORKFLOW_PATH)

    assert "KevKibe/kaggle-script-action" not in raw_text

    # No direct ${{ inputs.* }} interpolation inside run: shell scripts
    for run_script in _iter_run_blocks(wf):
        assert "${{ inputs." not in run_script, (
            f"Unsafe direct inputs interpolation in run block: {run_script}"
        )
        assert "${{ secrets." not in run_script, (
            f"Unsafe direct secrets interpolation in run block: {run_script}"
        )

    steps = wf["jobs"]["kaggle-benchmark"]["steps"]
    uses_list = [s.get("uses", "") for s in steps]
    runs_joined = "\n".join(_iter_run_blocks(wf))

    assert any(u.startswith("actions/upload-artifact@v4") for u in uses_list)
    for subcmd in ("validate", "prepare", "push", "poll", "download", "verify"):
        assert f"kaggle_benchmark_workflow.py {subcmd}" in runs_joined


# ---------------------------------------------------------------------------
# 2. .github/workflows/auto-approve-stitch-pr.yml validation
# ---------------------------------------------------------------------------


def test_auto_approve_stitch_pr_workflow_structure_and_guards():
    wf = _load_yaml(STITCH_WORKFLOW_PATH)
    on_block = _get_on_block(wf)

    assert "pull_request" in on_block
    pr_types = set(on_block["pull_request"]["types"])
    assert {"opened", "reopened", "synchronize", "ready_for_review"} <= pr_types

    # Permissions must include contents: write, pull-requests: write, and checks: read
    perms = wf.get("permissions")
    assert perms == {"contents": "write", "pull-requests": "write", "checks": "read"}

    # Concurrency configured per PR to prevent noisy races on synchronize
    conc = wf.get("concurrency")
    assert isinstance(conc, dict)
    assert "github.event.pull_request.number" in str(conc.get("group", ""))
    assert conc.get("cancel-in-progress") is True

    jobs = wf.get("jobs") or {}
    assert len(jobs) == 1
    job = next(iter(jobs.values()))
    job_if = str(job.get("if", ""))
    assert "google-labs-stitch[bot]" in job_if
    assert "!github.event.pull_request.draft" in job_if
    assert "github.event.pull_request.head.repo.full_name == github.repository" in job_if

    step = job["steps"][0]
    env = step.get("env") or {}
    assert env.get("GH_TOKEN") == "${{ secrets.GH_TOKEN || github.token }}"
    assert env.get("PR_URL") == "${{ github.event.pull_request.html_url }}"
    assert env.get("HEAD_SHA") == "${{ github.event.pull_request.head.sha }}"
    assert env.get("CURRENT_JOB") == "${{ github.job }}"

    run_script = str(step.get("run", ""))
    assert "${{" not in run_script, "Avoid direct expression interpolation in run script"
    assert 'gh pr review "$PR_URL" --approve' in run_script
    assert 'gh pr merge "$PR_URL" --auto --squash --delete-branch' in run_script
    assert 'gh pr merge "$PR_URL" --squash --delete-branch' in run_script

    # Must NOT deadlock by calling `gh pr checks ... --watch` on itself
    assert "gh pr checks" not in run_script
    assert "--watch" not in run_script

    # Must poll commit check-runs and exclude the current job (approve-and-merge / approve)
    assert "check-runs" in run_script
    assert "approve-and-merge" in run_script
    assert '"approve"' in run_script
    for failing_conclusion in (
        "failure",
        "timed_out",
        "cancelled",
        "action_required",
        "startup_failure",
    ):
        assert failing_conclusion in run_script
    for passing_conclusion in ("success", "neutral", "skipped"):
        assert passing_conclusion in run_script
    assert "autoMergeRequest" in run_script
    assert "MERGED" in run_script
    assert "CLOSED" in run_script


def _run_stitch_workflow_script(
    tmp_path: Path,
    *,
    check_run_responses: List[Dict[str, Any]],
    pr_state: str = "OPEN",
    auto_merge_enabled_on_poll: bool = False,
) -> tuple[subprocess.CompletedProcess[str], List[str]]:
    """Execute the bash script from auto-approve-stitch-pr.yml with a mocked `gh` CLI."""
    import os
    import shutil
    import stat

    if not shutil.which("bash") or not shutil.which("jq"):
        pytest.skip("bash and jq are required to execute the workflow shell script")

    wf = _load_yaml(STITCH_WORKFLOW_PATH)
    run_script = str(wf["jobs"]["approve-and-merge"]["steps"][0]["run"])

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log_file = tmp_path / "gh_calls.log"
    state_file = tmp_path / "poll_idx.txt"
    responses_file = tmp_path / "responses.json"
    responses_file.write_text(json.dumps(check_run_responses), encoding="utf-8")
    state_file.write_text("0", encoding="utf-8")

    fake_gh = bin_dir / "gh"
    fake_gh.write_text(
        f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path

args = sys.argv[1:]
log_file = Path({str(log_file)!r})
state_file = Path({str(state_file)!r})
responses_file = Path({str(responses_file)!r})

with log_file.open("a", encoding="utf-8") as fh:
    fh.write(" ".join(args) + "\\n")

if args[:2] == ["pr", "view"]:
    if "state" in args:
        idx = int(state_file.read_text(encoding="utf-8").strip())
        if idx > 0 and {pr_state!r} != "OPEN":
            print({pr_state!r})
        else:
            print("OPEN")
        sys.exit(0)
    if "autoMergeRequest" in args:
        idx = int(state_file.read_text(encoding="utf-8").strip())
        if idx > 0 and {auto_merge_enabled_on_poll!r}:
            print("true")
        else:
            print("false")
        sys.exit(0)

if args[:2] == ["pr", "review"]:
    print("Approved")
    sys.exit(0)

if args[:2] == ["pr", "merge"]:
    if "--auto" in args:
        print("Auto-merge is not allowed for this repository", file=sys.stderr)
        sys.exit(1)
    print("Merged")
    sys.exit(0)

if args[:1] == ["api"]:
    responses = json.loads(responses_file.read_text(encoding="utf-8"))
    idx = int(state_file.read_text(encoding="utf-8").strip())
    resp = responses[min(idx, len(responses) - 1)]
    state_file.write_text(str(idx + 1), encoding="utf-8")
    print(json.dumps(resp))
    sys.exit(0)

print(f"Unexpected gh invocation: {{args}}", file=sys.stderr)
sys.exit(2)
""",
        encoding="utf-8",
    )
    fake_gh.chmod(fake_gh.stat().st_mode | stat.S_IEXEC)

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env.get('PATH', '')}",
            "GH_TOKEN": "test-token",
            "PR_URL": "https://github.com/kishoreafk/CEFW/pull/42",
            "HEAD_SHA": "deadbeef1234567890",
            "GITHUB_REPOSITORY": "kishoreafk/CEFW",
            "CURRENT_JOB": "approve-and-merge",
            "POLL_INTERVAL_SECONDS": "1",
            "INITIAL_GRACE_SECONDS": "1",
            "MAX_WAIT_SECONDS": "5",
        }
    )

    proc = subprocess.run(
        ["bash", "-c", run_script],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    calls = (
        log_file.read_text(encoding="utf-8").splitlines()
        if log_file.exists()
        else []
    )
    return proc, calls


def test_auto_approve_fallback_excludes_self_and_merges_when_other_checks_pass(
    tmp_path: Path,
):
    proc, calls = _run_stitch_workflow_script(
        tmp_path,
        check_run_responses=[
            {
                "check_runs": [
                    {"name": "approve-and-merge", "status": "in_progress", "conclusion": None},
                    {"name": "pytest", "status": "in_progress", "conclusion": None},
                ]
            },
            {
                "check_runs": [
                    {"name": "approve-and-merge", "status": "in_progress", "conclusion": None},
                    {"name": "pytest", "status": "completed", "conclusion": "success"},
                ]
            },
        ],
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert any("pr review" in c and "--approve" in c for c in calls)
    assert any("pr merge" in c and "--auto" in c for c in calls)
    assert any("pr merge" in c and "--auto" not in c and "--squash" in c for c in calls)


def test_auto_approve_fallback_exits_nonzero_on_failed_other_check(tmp_path: Path):
    proc, calls = _run_stitch_workflow_script(
        tmp_path,
        check_run_responses=[
            {
                "check_runs": [
                    {"name": "approve-and-merge", "status": "in_progress", "conclusion": None},
                    {"name": "pytest", "status": "completed", "conclusion": "failure"},
                ]
            }
        ],
    )
    assert proc.returncode != 0
    assert "pytest=failure" in proc.stdout
    assert not any("pr merge" in c and "--auto" not in c for c in calls)


def test_auto_approve_fallback_merges_after_grace_period_when_only_self_check_exists(
    tmp_path: Path,
):
    proc, calls = _run_stitch_workflow_script(
        tmp_path,
        check_run_responses=[
            {
                "check_runs": [
                    {"name": "approve-and-merge", "status": "in_progress", "conclusion": None},
                    {"name": "approve", "status": "in_progress", "conclusion": None},
                ]
            }
        ],
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "grace period" in proc.stdout
    assert any("pr merge" in c and "--auto" not in c and "--squash" in c for c in calls)


def test_auto_approve_fallback_exits_cleanly_if_pr_merged_during_polling(
    tmp_path: Path,
):
    proc, calls = _run_stitch_workflow_script(
        tmp_path,
        check_run_responses=[
            {
                "check_runs": [
                    {"name": "approve-and-merge", "status": "in_progress", "conclusion": None},
                    {"name": "pytest", "status": "in_progress", "conclusion": None},
                ]
            }
        ],
        pr_state="MERGED",
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert not any("pr merge" in c and "--auto" not in c for c in calls)


# ---------------------------------------------------------------------------
# 3. cefw_act/scripts/kaggle_benchmark_workflow.py unit tests
# ---------------------------------------------------------------------------


def test_validate_inputs_happy_path_and_aliases():
    cfg = kbw.validate_inputs(
        kaggle_username="testuser",
        kaggle_key="secret-key",
        script="scripts/run_stage1_sanity.py",
        script_args="--num-gpus 2 --tag fast",
        git_ref="",
        default_git_ref="0123456789abcdef0123456789abcdef01234567",
        kernel_title="CEFW Dual T4 Benchmark",
        kernel_slug="",
        machine_shape="dual-t4",
        sleep_time="20",
        timeout_minutes="60",
        repo="kishoreafk/CEFW",
        repo_root=REPO_ROOT,
    )
    assert cfg["script"] == "scripts/run_stage1_sanity.py"
    assert cfg["script_args"] == ["--num-gpus", "2", "--tag", "fast"]
    assert cfg["git_ref"] == "0123456789abcdef0123456789abcdef01234567"
    assert cfg["kernel_slug"] == "cefw-dual-t4-benchmark"
    assert cfg["kernel_id"] == "testuser/cefw-dual-t4-benchmark"
    assert cfg["machine_shape"] == "NvidiaTeslaT4X2"
    assert cfg["enable_gpu"] is True
    assert cfg["sleep_time"] == 20
    assert cfg["timeout_minutes"] == 60


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"kaggle_username": ""}, "KAGGLE_USERNAME"),
        ({"kaggle_key": ""}, "KAGGLE_KEY"),
        ({"script": "../evil.py"}, "Invalid script"),
        ({"script": "scripts/does_not_exist_xyz.py"}, "not found"),
        ({"script_args": "--flag $(whoami)"}, "Unsafe character"),
        ({"script_args": "--flag; rm -rf /"}, "Unsafe character"),
        ({"git_ref": "main..evil"}, "Invalid git_ref"),
        ({"git_ref": "--upload-pack=evil"}, "Invalid git_ref"),
        ({"kernel_slug": "UPPER_BAD"}, "Invalid kernel_slug"),
        ({"sleep_time": "0"}, "Invalid sleep_time"),
        ({"timeout_minutes": "-5"}, "Invalid timeout_minutes"),
    ],
)
def test_validate_inputs_rejects_invalid_and_unsafe_values(overrides, match):
    base = dict(
        kaggle_username="testuser",
        kaggle_key="secret-key",
        script="scripts/run_stage1_sanity.py",
        script_args="",
        git_ref="abcdef123456",
        default_git_ref="abcdef123456",
        kernel_title="CEFW GPU Benchmark",
        kernel_slug="",
        machine_shape="NvidiaTeslaT4X2",
        sleep_time="30",
        timeout_minutes="45",
        repo="kishoreafk/CEFW",
        repo_root=REPO_ROOT,
    )
    base.update(overrides)
    with pytest.raises(ValueError, match=match):
        kbw.validate_inputs(**base)


def test_prepare_kernel_bundle_metadata_and_valid_runner_ast(tmp_path: Path):
    meta_path, runner_path = kbw.prepare_kernel_bundle(
        tmp_path,
        kaggle_username="alice",
        kernel_slug="cefw-stage1",
        kernel_title="CEFW Stage 1",
        repository="kishoreafk/CEFW",
        git_ref="deadbeef1234",
        script="scripts/run_stage1_sanity.py",
        script_args=["--seed", "42"],
        machine_shape="NvidiaTeslaT4X2",
    )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "alice/cefw-stage1"
    assert meta["title"] == "CEFW Stage 1"
    assert meta["code_file"] == kbw.RUNNER_FILENAME
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4X2"

    runner_src = runner_path.read_text(encoding="utf-8")
    # Must be syntactically valid Python
    ast.parse(runner_src)
    assert "torch.cuda.device_count()" in runner_src
    assert "deadbeef1234" in runner_src
    assert "scripts/run_stage1_sanity.py" in runner_src

    # CPU mode disables GPU and omits machine_shape
    cpu_meta = kbw.build_kernel_metadata(
        kaggle_username="alice",
        kernel_slug="cefw-cpu",
        kernel_title="CEFW CPU",
        machine_shape="cpu",
    )
    assert cpu_meta["enable_gpu"] is False
    assert "machine_shape" not in cpu_meta


def test_push_kernel_retries_without_machine_shape_on_cli_rejection(tmp_path: Path):
    meta_path, _ = kbw.prepare_kernel_bundle(
        tmp_path,
        kaggle_username="alice",
        kernel_slug="cefw-stage1",
        kernel_title="CEFW Stage 1",
        repository="kishoreafk/CEFW",
        git_ref="deadbeef1234",
        script="scripts/run_stage1_sanity.py",
        machine_shape="NvidiaTeslaT4X2",
    )

    calls: List[Dict[str, Any]] = []

    def fake_run(cmd, capture_output=True, text=True, check=False):
        current_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        calls.append({"cmd": cmd, "has_machine_shape": "machine_shape" in current_meta})
        if len(calls) == 1:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="400 Bad Request: unknown field machine_shape"
            )
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="Kernel version 1 successfully pushed. Please check progress at https://www.kaggle.com/code/alice/cefw-stage1",
            stderr="",
        )

    kernel_id = kbw.push_kernel(tmp_path, run_cmd=fake_run)
    assert kernel_id == "alice/cefw-stage1"
    assert len(calls) == 2
    assert calls[0]["has_machine_shape"] is True
    assert calls[1]["has_machine_shape"] is False
    final_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert final_meta["enable_gpu"] is True
    assert "machine_shape" not in final_meta


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('alice/cefw has status "queued"', "queued"),
        ('alice/cefw has status "running"', "running"),
        ('alice/cefw has status "complete"', "complete"),
        ('alice/cefw has status "KernelWorkerStatus.COMPLETE"', "complete"),
        ('alice/cefw has status "error"', "error"),
        ('alice/cefw has status "cancelAcknowledged"', "cancelled"),
        ('alice/cefw has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"', "cancelled"),
    ],
)
def test_parse_kernel_status(raw, expected):
    assert kbw.parse_kernel_status(raw) == expected


def test_poll_kernel_transitions_and_error_handling():
    states = iter(
        [
            subprocess.CompletedProcess([], 0, stdout='alice/k has status "queued"', stderr=""),
            subprocess.CompletedProcess([], 0, stdout='alice/k has status "running"', stderr=""),
            subprocess.CompletedProcess([], 0, stdout='alice/k has status "complete"', stderr=""),
        ]
    )
    slept: List[float] = []
    clock = [0.0]

    def fake_sleep(sec: float) -> None:
        slept.append(sec)
        clock[0] += sec

    res = kbw.poll_kernel(
        "alice/k",
        sleep_time=10,
        timeout_minutes=5,
        run_cmd=lambda *a, **kw: next(states),
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: clock[0],
    )
    assert res == "complete"
    assert slept == [10, 10]

    # Error state raises RuntimeError
    with pytest.raises(RuntimeError, match="ERROR state"):
        kbw.poll_kernel(
            "alice/k",
            sleep_time=5,
            timeout_minutes=5,
            run_cmd=lambda *a, **kw: subprocess.CompletedProcess(
                [], 0, stdout='alice/k has status "error"', stderr=""
            ),
            sleep_fn=lambda _: None,
            monotonic_fn=lambda: 0.0,
        )

    # Cancelled state raises RuntimeError
    with pytest.raises(RuntimeError, match="cancelled"):
        kbw.poll_kernel(
            "alice/k",
            sleep_time=5,
            timeout_minutes=5,
            run_cmd=lambda *a, **kw: subprocess.CompletedProcess(
                [], 0, stdout='alice/k has status "cancelAcknowledged"', stderr=""
            ),
            sleep_fn=lambda _: None,
            monotonic_fn=lambda: 0.0,
        )

    # Timeout raises TimeoutError
    t_now = [0.0]

    def advance_sleep(sec: float) -> None:
        t_now[0] += sec

    with pytest.raises(TimeoutError, match="Timed out"):
        kbw.poll_kernel(
            "alice/k",
            sleep_time=60,
            timeout_minutes=1,
            run_cmd=lambda *a, **kw: subprocess.CompletedProcess(
                [], 0, stdout='alice/k has status "running"', stderr=""
            ),
            sleep_fn=advance_sleep,
            monotonic_fn=lambda: t_now[0],
        )


def test_verify_outputs_pass_and_summary(tmp_path: Path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    summary = tmp_path / "summary.md"

    metrics = {
        "status": "PASS",
        "exit_code": 0,
        "error": "",
        "script": "scripts/run_stage1_sanity.py",
        "git_ref": "abcdef123456",
        "resolved_commit": "abcdef1234567890",
        "duration_sec": 12.34,
        "gpu_topology": {
            "cuda_available": True,
            "device_count": 2,
            "expected_machine_shape": "NvidiaTeslaT4X2",
            "devices": [
                {"index": 0, "name": "Tesla T4", "total_memory_gb": 15.0},
                {"index": 1, "name": "Tesla T4", "total_memory_gb": 15.0},
            ],
        },
        "reports": {
            "stage1_verdict.json": {
                "status": "PASS",
                "metrics": {"rollout_2000_cold_sec": 0.42, "val_effective_rank": 31.5},
            }
        },
    }
    (out_dir / kbw.METRICS_FILENAME).write_text(json.dumps(metrics), encoding="utf-8")

    ok, errors, _ = kbw.verify_outputs(out_dir, summary_path=summary)
    assert ok is True
    assert errors == []
    md = summary.read_text(encoding="utf-8")
    assert "PASS" in md
    assert "Tesla T4" in md
    assert "stage1_verdict.json" in md


def test_verify_outputs_rejects_nan_fail_and_missing(tmp_path: Path):
    # 1. Missing files
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    ok, errors, _ = kbw.verify_outputs(empty_dir)
    assert ok is False
    assert any("Missing expected structured metrics file" in e for e in errors)

    # 2. NaN metric value
    nan_dir = tmp_path / "nan"
    nan_dir.mkdir()
    (nan_dir / kbw.METRICS_FILENAME).write_text(
        '{"status": "PASS", "exit_code": 0, "duration_sec": 1.0, "reports": {"r.json": {"val": NaN}}}',
        encoding="utf-8",
    )
    ok, errors, _ = kbw.verify_outputs(nan_dir)
    assert ok is False
    assert any("Non-finite values" in e for e in errors)

    # 3. Report status FAIL
    fail_dir = tmp_path / "fail"
    fail_dir.mkdir()
    (fail_dir / kbw.METRICS_FILENAME).write_text(
        json.dumps(
            {
                "status": "PASS",
                "exit_code": 0,
                "duration_sec": 2.0,
                "reports": {"stage1_verdict.json": {"status": "FAIL", "metrics": {"x": 1.0}}},
            }
        ),
        encoding="utf-8",
    )
    ok, errors, _ = kbw.verify_outputs(fail_dir)
    assert ok is False
    assert any("status=FAIL" in e for e in errors)


def test_render_runner_clones_repo_outside_kaggle_working():
    runner_src = kbw.render_runner_script(
        repository="kishoreafk/CEFW",
        git_ref="deadbeef1234",
        script="scripts/run_stage1_sanity.py",
        script_args=["--seed", "7"],
        expected_machine_shape="NvidiaTeslaT4X2",
    )
    ast.parse(runner_src)
    assert "import tempfile" in runner_src
    assert 'work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()' in runner_src
    assert 'repo_dir = Path(tempfile.gettempdir()) / "cefw_repo"' in runner_src
    assert 'work_dir / "cefw_repo"' not in runner_src
    assert 'reports_export_dir = work_dir / "cefw_reports"' in runner_src
    assert f'metrics_path = work_dir / "{kbw.METRICS_FILENAME}"' in runner_src
    assert 'log_path = work_dir / "benchmark_runner.log"' in runner_src


def test_verify_outputs_ignores_cefw_repo_historical_reports_but_catches_real_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    summary = tmp_path / "summary.md"

    metrics = {
        "status": "PASS",
        "exit_code": 0,
        "error": "",
        "script": "scripts/run_stage1_sanity.py",
        "git_ref": "abcdef123456",
        "resolved_commit": "abcdef1234567890",
        "duration_sec": 18.5,
        "gpu_topology": {
            "cuda_available": True,
            "device_count": 2,
            "expected_machine_shape": "NvidiaTeslaT4X2",
            "devices": [
                {"index": 0, "name": "Tesla T4", "total_memory_gb": 14.74},
                {"index": 1, "name": "Tesla T4", "total_memory_gb": 14.74},
            ],
        },
        "reports": {
            "stage1_verdict.json": {"status": "PASS", "metrics": {"rollout_sec": 0.41}},
        },
    }
    (out_dir / kbw.METRICS_FILENAME).write_text(json.dumps(metrics), encoding="utf-8")

    # Current-run passing report under cefw_reports/
    reports_dir = out_dir / "cefw_reports"
    reports_dir.mkdir()
    (reports_dir / "stage1_verdict.json").write_text(
        json.dumps({"status": "PASS", "metrics": {"rollout_sec": 0.41}}),
        encoding="utf-8",
    )

    # Historical committed FAIL / NaN / malformed reports inside cefw_repo/ must be ignored
    hist_reports = out_dir / "cefw_repo" / "cefw_act" / "reports"
    hist_reports.mkdir(parents=True)
    (hist_reports / "old_fail_verdict.json").write_text(
        json.dumps({"status": "FAIL", "reason": "historical"}),
        encoding="utf-8",
    )
    (hist_reports / "old_nan_verdict.json").write_text(
        '{"status": "PASS", "metric": NaN}',
        encoding="utf-8",
    )
    (hist_reports / "old_corrupt.json").write_text("{not-json", encoding="utf-8")

    ok, errors, _ = kbw.verify_outputs(out_dir, summary_path=summary)
    assert ok is True
    assert errors == []

    # Summary is both written to summary_path and printed to stdout
    stdout = capsys.readouterr().out
    md = summary.read_text(encoding="utf-8")
    for text in (stdout, md):
        assert "## Kaggle GPU Benchmark Summary (PASS)" in text
        assert "Tesla T4" in text
        assert "scripts/run_stage1_sanity.py" in text
        assert "abcdef123456" in text
        assert "18.5 s" in text
        assert "stage1_verdict.json" in text
        assert "| Downloaded Files | 2 |" in text

    # A real FAIL report under cefw_reports/ must still fail verification
    (reports_dir / "stage1_verdict.json").write_text(
        json.dumps({"status": "FAIL", "metrics": {"rollout_sec": 0.41}}),
        encoding="utf-8",
    )
    ok_fail, errors_fail, _ = kbw.verify_outputs(out_dir)
    assert ok_fail is False
    assert any("cefw_reports/stage1_verdict.json" in e and "FAIL" in e for e in errors_fail)

    # Restoring cefw_reports/ to PASS but setting benchmark_metrics.json to FAIL must still fail
    (reports_dir / "stage1_verdict.json").write_text(
        json.dumps({"status": "PASS", "metrics": {"rollout_sec": 0.41}}),
        encoding="utf-8",
    )
    metrics_fail = dict(metrics, status="FAIL", exit_code=1, error="boom")
    (out_dir / kbw.METRICS_FILENAME).write_text(json.dumps(metrics_fail), encoding="utf-8")
    ok_mfail, errors_mfail, _ = kbw.verify_outputs(out_dir)
    assert ok_mfail is False
    assert any("exit_code=1" in e for e in errors_mfail)
    assert any("expected 'PASS'" in e for e in errors_mfail)


def test_cli_verify_prints_summary_to_stdout_without_github_step_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / kbw.METRICS_FILENAME).write_text(
        json.dumps(
            {
                "status": "PASS",
                "exit_code": 0,
                "error": "",
                "script": "scripts/run_stage1_sanity.py",
                "git_ref": "main",
                "resolved_commit": "1234567890abcdef",
                "duration_sec": 9.25,
                "gpu_topology": {
                    "cuda_available": True,
                    "device_count": 2,
                    "expected_machine_shape": "NvidiaTeslaT4X2",
                    "devices": [
                        {"index": 0, "name": "Tesla T4", "total_memory_gb": 15.0},
                        {"index": 1, "name": "Tesla T4", "total_memory_gb": 15.0},
                    ],
                },
                "reports": {"stage1_verdict.json": {"status": "PASS"}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("POLL_OUTCOME", "success")

    rc = kbw.main(["verify", "--out-dir", str(out_dir)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "## Kaggle GPU Benchmark Summary (PASS)" in out
    assert "Tesla T4" in out
    assert "1234567890ab" in out
    assert "stage1_verdict.json" in out
    assert "Benchmark output and metrics verification passed." in out

