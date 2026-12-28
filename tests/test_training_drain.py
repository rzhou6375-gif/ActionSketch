from __future__ import annotations

import importlib.util
import sys
import threading
import time
from pathlib import Path

import pytest


module_path = Path(__file__).resolve().parents[1] / "scripts" / "run_pipeline.py"
spec = importlib.util.spec_from_file_location("actionsketch_training_drain", module_path)
assert spec is not None and spec.loader is not None
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


def test_started_command_survives_cancel_and_log_silence(tmp_path, monkeypatch):
    cancel = threading.Event()
    release = tmp_path / "release"
    started = tmp_path / "started"
    log = tmp_path / "run.log"
    child = (
        "from pathlib import Path; import sys, time\n"
        "Path(sys.argv[1]).touch()\n"
        "for attempt in range(400):\n"
        "    if Path(sys.argv[2]).exists():\n"
        "        break\n"
        "    time.sleep(0.025)\n"
        "else:\n"
        "    raise RuntimeError('test did not release the child')\n"
        "print('finished', flush=True)\n"
    )
    killed = []
    errors = []
    monkeypatch.setattr(pipeline, "_terminate_proc_group", lambda *args, **kwargs: killed.append(args))

    def run():
        try:
            pipeline.run_streaming(
                [sys.executable, "-c", child, str(started), str(release)],
                cwd=tmp_path,
                log_path=log,
                stall_timeout_s=0.01,
                cancel_event=cancel,
            )
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.025)
        assert started.exists()
        cancel.set()
        while "Process is still running" not in log.read_text() and time.monotonic() < deadline:
            time.sleep(0.025)
        assert "Process is still running" in log.read_text()
        assert thread.is_alive()
    finally:
        release.touch()
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert not killed and not errors
    assert "\nfinished\n" in log.read_text()


def test_cancel_still_blocks_new_launch(tmp_path):
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(pipeline.JobCancelledError, match="before launch"):
        pipeline.run_streaming(
            [sys.executable, "-c", "raise AssertionError('should not run')"],
            cwd=tmp_path,
            log_path=tmp_path / "run.log",
            cancel_event=cancel,
        )


def test_previous_session_does_not_prove_worker_exit(tmp_path):
    runner = object.__new__(pipeline.ActionSketchH100Pipeline)
    runner.session_id = "old"
    runner.q_workers = tmp_path
    pipeline.atomic_write_json(tmp_path / "worker.json", {
        "worker_node_id": "worker", "session_id": "new", "status": "idle",
    })
    assert not runner._shared_train_worker_proven_dead("worker")


def test_prior_shared_training_prevents_new_primary(tmp_path):
    runner = object.__new__(pipeline.ActionSketchH100Pipeline)
    runner.cluster_dir = tmp_path
    claimed = tmp_path / "claimed"
    claimed.mkdir()
    claim = claimed / "training.json"
    pipeline.atomic_write_json(claim, {
        "session_id": "old", "job_id": "train", "cmd": ["scripts/train_gripper.py"],
    })
    with pytest.raises(RuntimeError, match="no verified exit"):
        runner._check_prior_claim(claim)
    assert claim.is_file()


@pytest.mark.parametrize("code", [0, 19])
def test_master_log_failure_keeps_real_exit_code(tmp_path, code):
    import os
    import shutil
    import subprocess

    src = (module_path.parent / "run_pipeline.sh").read_text()
    sink = src[src.index("write_master_log() {"):src.index("log_msg() {")]
    bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe") if os.name == "nt" else "bash"
    script = "set -eo pipefail\nMASTER_LOG=unused\ntee() { return 1; }\n" + sink
    script += "emit() { for ((i=0;i<25000;i++)); do echo child_output; done; return " + str(code) + "; }\n"
    script += "emit | write_master_log"
    result = subprocess.run([bash, "--noprofile", "--norc", "-c", script], cwd=tmp_path, timeout=30)
    assert result.returncode == code
