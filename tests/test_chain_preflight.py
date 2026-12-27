import errno
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("chain_pipeline", ROOT / "scripts/run_pipeline.py")
pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)


def check(tmp_path, monkeypatch, *cli):
    monkeypatch.setattr(sys, "argv", [
        "run_pipeline.py", "--repo-dir", str(ROOT), "--work-dir", str(tmp_path),
        "--run-tag", "trial", "--strict-git-sha", "1", *cli,
    ])
    pipeline.check_chain_state(pipeline.parse_args(), tmp_path, "trial")


@pytest.mark.parametrize("field", ["locked_repo_git_sha", "repo_git_sha"])
@pytest.mark.parametrize("override", [
    [], ["--strict-git-sha=0"], ["--strict-git-sha", "0"], ["--strict-git-sha=0", "--strict-git-sha=1"],
])
def test_chain_sha_uses_final_arguments_and_preserves_old_state(tmp_path, monkeypatch, field, override):
    p = tmp_path / "pipeline_state.json"
    data = json.dumps({"run_tag": "trial", field: "b" * 40}).encode()
    p.write_bytes(data)
    monkeypatch.setattr(pipeline, "_repo_git_sha", lambda repo: "a" * 40)
    if override and override[-1].endswith("0"):
        check(tmp_path, monkeypatch, *override)
    else:
        with pytest.raises(RuntimeError, match="refuses mixed commits"):
            check(tmp_path, monkeypatch, *override)
    assert p.read_bytes() == data
    assert list(tmp_path.iterdir()) == [p]


def test_chain_fresh_root_and_matching_lock_are_read_only(tmp_path, monkeypatch):
    check(tmp_path, monkeypatch)
    assert not list(tmp_path.iterdir())
    p = tmp_path / "pipeline_state.json"
    data = json.dumps({"run_tag": "trial", "locked_repo_git_sha": "a" * 40, "repo_git_sha": "b" * 40}).encode()
    p.write_bytes(data)
    monkeypatch.setattr(pipeline, "_repo_git_sha", lambda repo: "a" * 40)
    check(tmp_path, monkeypatch)
    assert p.read_bytes() == data


def test_chain_rechecks_transient_absence(tmp_path, monkeypatch):
    p = tmp_path / "pipeline_state.json"
    data = b'{"run_tag":"previous"}'
    monkeypatch.setattr(pipeline.time, "sleep", lambda delay: p.write_bytes(data))
    with pytest.raises(ValueError, match="conflicting with --run-tag"):
        check(tmp_path, monkeypatch)
    assert p.read_bytes() == data


@pytest.mark.parametrize("payload", [b"{", b"null", b"[]", b"\xff"])
def test_chain_invalid_existing_state_is_not_fresh(tmp_path, monkeypatch, payload):
    p = tmp_path / "pipeline_state.json"
    p.write_bytes(payload)
    with pytest.raises(ValueError):
        check(tmp_path, monkeypatch)
    assert p.read_bytes() == payload


@pytest.mark.parametrize("code", [errno.EIO, errno.EAGAIN, errno.ESTALE, errno.ETIMEDOUT])
def test_chain_retries_transient_reads_without_treating_io_as_absence(tmp_path, monkeypatch, code):
    p = tmp_path / "pipeline_state.json"
    p.write_text('{"run_tag":"trial"}', encoding="utf-8")
    original = Path.read_text
    attempts = []
    def unstable(path, *a, **kw):
        if path == p:
            attempts.append(1)
            if len(attempts) != 2:
                raise OSError(code, "unavailable")
        return original(path, *a, **kw)
    monkeypatch.setattr(Path, "read_text", unstable)
    monkeypatch.setattr(pipeline.time, "sleep", lambda delay: None)
    check(tmp_path, monkeypatch)
    assert len(attempts) == 2
    with pytest.raises(OSError):
        check(tmp_path, monkeypatch)
    assert 3 < len(attempts) < 20


@pytest.mark.parametrize("cli", [["--run-tag="], ["--work-dir", "other"]])
def test_chain_rejects_split_stage_targets(tmp_path, monkeypatch, cli):
    with pytest.raises(ValueError):
        check(tmp_path, monkeypatch, *cli)


@pytest.mark.parametrize("case", ["tag", "sha", "bad", "new", "matching", "baseline_only", "override"])
def test_chain_dispatch_checks_before_any_baseline(tmp_path, case, monkeypatch):
    src = (ROOT / "scripts/run_pipeline.sh").read_text(encoding="utf-8")
    helpers = src[src.index("_AS_EPOCH_FLOOR=''"):src.index("run_actionsketch_phase() {")]
    dispatch = src[src.rindex('if [ "${PIPELINE_ORDER}" = "baselines_first" ]; then'):]
    (tmp_path / "baselines/scripts").mkdir(parents=True)
    (tmp_path / "baselines/scripts/run_pipeline.sh").touch()
    work = tmp_path / "work"
    work.mkdir()
    p = work / "pipeline_state.json"
    state = {"run_tag": "previous" if case == "tag" else "trial"}
    if case in ("sha", "override"):
        for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                        "commit", "--allow-empty", "-qm", "fixture"], cwd=tmp_path, check=True)
        state["locked_repo_git_sha"] = "b" * 40
    if case == "matching":
        py = tmp_path / "baselines/.venv_train/bin/python"
        py.parent.mkdir(parents=True)
        py.write_bytes(b'#!/usr/bin/env bash\nexec "$TEST_PY" "$@"\n')
        py.chmod(0o755)
    if case != "new":
        p.write_bytes(b"{" if case in ("bad", "baseline_only") else json.dumps(state).encode())
    before = p.read_bytes() if p.exists() else None
    script = r'''set -euo pipefail
REPO_DIR="$PWD"
SCRIPT_DIR=$1
BASE_PY_BIN=$2
EFF_CHAIN_WORK_ROOT="$PWD/work"
EFF_RUN_TAG=trial
PIPELINE_ORDER=baselines_first
RUN_ACTIONSKETCH=$3
SHOULD_CHAIN_BASELINES=1
CMD=("$BASE_PY_BIN" -Bu "$SCRIPT_DIR/run_pipeline.py" --repo-dir "$REPO_DIR" --work-dir "$EFF_CHAIN_WORK_ROOT" --run-tag trial --strict-git-sha 1)
if [ "$4" = "override" ]; then CMD+=(--strict-git-sha=0); fi
if [ "$4" = "matching" ]; then export TEST_PY="$BASE_PY_BIN"; BASE_PY_BIN=false; fi
log_msg(){ echo "$*"; }
run_baselines_phase(){ echo BASELINE_STARTED; }
run_actionsketch_phase(){ echo AS_STARTED; }
''' + helpers + dispatch
    bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe") if os.name == "nt" else "bash"
    result = subprocess.run([bash, "--noprofile", "--norc", "-c", script, "test",
                             (ROOT / "scripts").as_posix(), Path(sys.executable).as_posix(),
                             "0" if case == "baseline_only" else "1", case], cwd=tmp_path,
                            capture_output=True, text=True, timeout=60)
    if case in ("tag", "sha", "bad"):
        assert result.returncode != 0 and "BASELINE_STARTED" not in result.stdout
        assert "AS_STARTED" not in result.stdout
        assert "ActionSketch preflight before baselines" in result.stderr
        assert {"tag": "conflicting with --run-tag", "sha": "refuses mixed commits",
                "bad": "Expecting property name"}[case] in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert "BASELINE_STARTED" in result.stdout
        assert ("AS_STARTED" in result.stdout) == (case != "baseline_only")
    assert (p.read_bytes() if p.exists() else None) == before
