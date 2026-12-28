from __future__ import annotations

import contextlib
import errno
import importlib.util
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest


PIPELINE = Path(__file__).resolve().parents[1] / "scripts" / "run_pipeline.py"
SPEC = importlib.util.spec_from_file_location("actionsketch_dispatch_under_test", PIPELINE)
assert SPEC is not None and SPEC.loader is not None
pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.delenv("ACTIONSKETCH_ATTEMPT_UUID", raising=False)
    monkeypatch.delenv("_AS_PRE_BASELINE_EPOCH", raising=False)
    obj = object.__new__(pipeline.ActionSketchH100Pipeline)
    obj.work_dir = obj.repo_dir = obj.cluster_dir = tmp_path
    for name in ("pending", "claimed", "done", "workers"):
        directory = tmp_path / name
        directory.mkdir()
        setattr(obj, f"q_{name}", directory)
    obj.archive_dir = tmp_path / "archive"
    obj.state_path = tmp_path / "pipeline_state.json"
    obj.state = {}
    obj.args = SimpleNamespace(skip_egl_smoke=True, eval_deferred=True, prune_af_intermediate=True)
    obj.is_helper = False
    obj.worker_node_id = obj.session_id = obj.host_tag = "current"
    obj._alloc_job_id = "scheduler:allocation"
    obj._primary_epoch = 1
    obj._owns_primary_claim = True
    obj._primary_lease_lost = threading.Event()
    obj._active_child_procs_lock = threading.Lock()
    obj._active_child_procs = set()
    obj._cluster_hb_interval_s = 0.1
    obj._cluster_poll_s = 0.02
    obj._stale_claim_timeout_s = obj._primary_stale_timeout_s = 360.0
    obj._corrupt_pending_tries = {}
    obj._corrupt_done_tries = {}
    obj._job_seq = 0
    obj._bound_primary_session_id = ""
    obj._helper_bind_timeout_s = 0.5
    obj._redact_secrets = str
    obj._decode_job_token = str
    obj._encode_job_tokens = list
    obj._base_env = lambda **kwargs: {}
    obj.sync = SimpleNamespace(enabled=False)
    obj.gpu_slots = [["synthetic"]]
    obj.slot_size = 1

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected subprocess, process signal, or directory removal")

    def preserve_staged_dir(path, **kwargs):
        path = Path(path)
        assert path.parent == tmp_path and path.name.startswith(".eval.")
        path.rename(path.with_name(f"{path.name}.retired"))

    monkeypatch.setattr(pipeline, "run_streaming", forbidden)
    monkeypatch.setattr(pipeline, "_terminate_proc_group", forbidden)
    monkeypatch.setattr(pipeline, "shutil", SimpleNamespace(rmtree=preserve_staged_dir))
    return obj


def _set_primary(runner, session, epoch):
    doc = {
        "session_id": session,
        "worker_node_id": session,
        "epoch": epoch,
        "job_id": runner._alloc_job_id,
        "ts": time.time(),
    }
    pipeline.atomic_write_json(runner.cluster_dir / f"primary.epoch.{epoch}.claim", doc)
    pipeline.atomic_write_json(runner.cluster_dir / "primary.claim", doc)


@pytest.mark.parametrize("failure", ["once", "persistent", "lost"])
def test_first_claim_read_never_quarantines_io_failure(runner, monkeypatch, failure):
    pending = runner.q_pending / "50_000001_eval.json"
    pending.write_text(json.dumps({"session_id": runner.session_id, "job_id": "eval", "attempt_id": 1}))
    claimed = runner.q_claimed / "50_000001_eval.current.s0.json"
    rename = os.rename
    read = Path.read_text
    calls = []
    runner._corrupt_pending_tries[pending.name] = 2

    def read_fault(path, *args, **kwargs):
        if path == claimed:
            calls.append(path)
            if failure == "lost":
                raise FileNotFoundError(errno.ENOENT, "not visible")
            if failure == "persistent" or len(calls) == 1:
                raise OSError(errno.EIO, "temporary read failure")
        return read(path, *args, **kwargs)

    def no_rollback(src, dst):
        assert Path(src) != claimed
        return rename(src, dst)

    monkeypatch.setattr(os, "rename", no_rollback)
    monkeypatch.setattr(Path, "read_text", read_fault)
    result = runner._claim_next_pending_job(0, expected_session_id=runner.session_id)
    assert claimed.is_file() and not list(runner.q_pending.iterdir())
    if failure == "once":
        assert len(calls) == 2 and result[0]["job_id"] == "eval"
        assert result[1] == claimed and result[2].is_file()
        assert not runner._corrupt_pending_tries
    else:
        assert result is None and len(calls) == (1 if failure == "lost" else 3)
        assert runner._corrupt_pending_tries == {pending.name: 2}
        assert not claimed.with_suffix(".hb").exists()


def test_failed_heartbeat_replace_cleans_own_temp(runner, monkeypatch):
    heartbeat = runner.q_claimed / "job.hb"
    pipeline.atomic_write_json(heartbeat, {"sequence": 1})
    other_temp = heartbeat.with_name(".job.hb.tmp.other")
    other_temp.write_text("another writer", encoding="utf-8")
    replace_error = PermissionError(errno.EACCES, "heartbeat occupied by reader")

    def reject_replace(source, target):
        assert Path(target) == heartbeat
        assert json.loads(Path(source).read_text(encoding="utf-8")) == {"sequence": 2}
        raise replace_error

    monkeypatch.setattr(pipeline.os, "replace", reject_replace)
    with pytest.raises(PermissionError) as failure:
        pipeline.atomic_write_json(heartbeat, {"sequence": 2})

    assert failure.value is replace_error
    assert json.loads(heartbeat.read_text(encoding="utf-8")) == {"sequence": 1}
    assert list(runner.q_claimed.glob(".job.hb.tmp.*")) == [other_temp]


def test_dispatch_entry_and_terminal_write_recover_one_eio_each(runner, monkeypatch):
    _set_primary(runner, runner.session_id, runner._primary_epoch)
    epoch_path = runner.cluster_dir / "primary.epoch.1.claim"
    terminal = runner.cluster_dir / "PIPELINE_DONE.json"
    read_text = Path.read_text
    write_json = pipeline.atomic_write_json
    faults = []
    child_runs = []

    def read_once(path, *args, **kwargs):
        if path == epoch_path and "read" not in faults:
            faults.append("read")
            raise OSError(errno.EIO, "epoch read")
        return read_text(path, *args, **kwargs)

    def write_once(path, data):
        if path == terminal and "write" not in faults:
            faults.append("write")
            raise OSError(errno.EIO, "terminal write")
        return write_json(path, data)

    monkeypatch.setattr(Path, "read_text", read_once)
    monkeypatch.setattr(pipeline, "atomic_write_json", write_once)
    monkeypatch.setattr(pipeline, "run_streaming", lambda cmd, **kwargs: child_runs.append(cmd))
    runner._run_primary = lambda: runner._dispatch_parallel_jobs([{"job_id": "mock", "cmd": ["synthetic"]}])
    runner.run()

    assert faults == ["read", "write"] and child_runs == [["synthetic"]]
    assert json.loads(terminal.read_text(encoding="utf-8"))["ok"] is True
    assert not (runner.cluster_dir / "PIPELINE_FAILED.json").exists()
    assert not runner._primary_lease_lost.is_set()


def test_lease_retry_rechecks_pointer_and_detects_replacement(runner, monkeypatch):
    _set_primary(runner, runner.session_id, runner._primary_epoch)
    epoch_path = runner.cluster_dir / "primary.epoch.1.claim"
    read_text = Path.read_text

    def replace_during_read(path, *args, **kwargs):
        if path == epoch_path:
            _set_primary(runner, "replacement", 2)
            raise OSError(errno.EIO, "epoch read during takeover")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", replace_during_read)
    with pytest.raises(RuntimeError, match="Lost Primary lease"):
        runner._dispatch_parallel_jobs([{"job_id": "mock", "cmd": ["synthetic"]}])
    assert list(runner.q_pending.iterdir()) == []


def test_lease_retry_has_a_limit(runner, monkeypatch):
    _set_primary(runner, runner.session_id, runner._primary_epoch)
    read_text = Path.read_text
    reads = []

    def always_fail_epoch(path, *args, **kwargs):
        if path.name == "primary.epoch.1.claim":
            reads.append(path)
            raise OSError(errno.EIO, "persistent epoch failure")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", always_fail_epoch)
    with pytest.raises(OSError, match="persistent epoch failure"):
        runner._assert_still_primary()
    assert len(reads) == 3


@pytest.mark.parametrize("committed", [True, False])
def test_done_write_error_does_not_leave_conflicting_terminals(runner, monkeypatch, committed):
    _set_primary(runner, runner.session_id, runner._primary_epoch)
    runner._run_primary = lambda: None
    done = runner.cluster_dir / "PIPELINE_DONE.json"
    failed = runner.cluster_dir / "PIPELINE_FAILED.json"
    write_json = pipeline.atomic_write_json

    def write(path, data):
        if path != done:
            return write_json(path, data)
        if committed:
            write_json(path, data)
        raise OSError(errno.EIO, "terminal write")

    monkeypatch.setattr(pipeline, "atomic_write_json", write)
    if committed:
        runner.run()
    else:
        with pytest.raises(OSError, match="terminal write"):
            runner.run()
    assert done.exists() == committed
    assert failed.exists() != committed


def test_real_pipeline_failure_still_publishes_failed(runner):
    _set_primary(runner, runner.session_id, runner._primary_epoch)

    def fail():
        raise RuntimeError("stage failed")

    runner._run_primary = fail
    with pytest.raises(RuntimeError, match="stage failed"):
        runner.run()
    terminal = runner.cluster_dir / "PIPELINE_FAILED.json"
    assert json.loads(terminal.read_text(encoding="utf-8"))["error"] == "RuntimeError: stage failed"


@pytest.mark.parametrize("claim_read", [2, 3, 4, 5, 6])
def test_claim_eio_preserves_eval_and_healthy_sibling(runner, monkeypatch, claim_read):
    _set_primary(runner, runner.session_id, runner._primary_epoch)
    runner.gpu_slots.append(["synthetic-sibling"])
    output = runner.work_dir / "eval"
    claim_reads = []
    injected = threading.Event()
    sibling_started = threading.Event()
    sibling_finished = threading.Event()
    read_text = Path.read_text
    child_runs = []
    main_thread = threading.current_thread()
    sibling_proc = object()

    def read_once(path, *args, **kwargs):
        if path.parent == runner.q_claimed and "_eval." in path.name and threading.current_thread() is not main_thread:
            claim_reads.append(path)
            if len(claim_reads) == claim_read:
                injected.set()
                raise OSError(errno.EIO, "one owned claim read failure")
        return read_text(path, *args, **kwargs)

    def stream(cmd, **kwargs):
        child_runs.append(cmd[0])
        if cmd[0] == "eval":
            assert sibling_started.wait(2)
            (Path(cmd[-1]) / "result.txt").write_text("eval passed", encoding="utf-8")
            return
        with runner._active_child_procs_lock:
            runner._active_child_procs.add(sibling_proc)
        sibling_started.set()
        try:
            assert injected.wait(2)
            assert not kwargs["cancel_event"].is_set()
            sibling_finished.set()
        finally:
            with runner._active_child_procs_lock:
                runner._active_child_procs.remove(sibling_proc)

    monkeypatch.setattr(Path, "read_text", read_once)
    monkeypatch.setattr(pipeline, "run_streaming", stream)
    results = runner._dispatch_parallel_jobs([
        {"job_id": "eval", "cmd": ["eval", str(output)], "cleanup_eval_dir": str(output), "retries": 2},
        {"job_id": "sibling", "cmd": ["sibling"]},
    ])

    assert injected.is_set() and sibling_finished.is_set()
    assert sorted(child_runs) == ["eval", "sibling"]
    assert all(result["ok"] for result in results.values())
    assert (output / "result.txt").read_text(encoding="utf-8") == "eval passed"
    assert list(runner.q_claimed.iterdir()) == []


@pytest.mark.parametrize("loss", ["claim", "cancel"])
def test_claim_eio_then_revocation_does_not_commit_eval(runner, monkeypatch, loss):
    claim = runner.q_claimed / "eval.json"
    output = runner.work_dir / "eval"
    cancel = threading.Event()
    job = {"job_id": "eval", "session_id": runner.session_id, "attempt_id": 1,
           "cmd": ["eval", str(output)], "cleanup_eval_dir": str(output), "retries": 2}
    pipeline.atomic_write_json(claim, job)
    read_text = Path.read_text
    completed = []
    fault = []

    def read_then_lose_claim(path, *args, **kwargs):
        if path == claim and completed and not fault:
            fault.append(path)
            if loss == "claim":
                claim.unlink()
            else:
                cancel.set()
            raise OSError(errno.EIO, "claim read concurrent with cancellation")
        return read_text(path, *args, **kwargs)

    def stream(cmd, **kwargs):
        completed.append(cmd)
        (Path(cmd[-1]) / "result.txt").write_text("uncommitted", encoding="utf-8")

    monkeypatch.setattr(Path, "read_text", read_then_lose_claim)
    monkeypatch.setattr(pipeline, "run_streaming", stream)
    result = runner._execute_slot_job(job, 0, claimed_path=claim, cancel_event=cancel)

    assert len(fault) == len(completed) == 1
    assert isinstance(result["exc"], pipeline.JobCancelledError)
    assert not result["ok"] and not output.exists()


def test_unreadable_claim_prevents_done_publication_until_recovery(runner, monkeypatch):
    claim = runner.q_claimed / "eval.json"
    heartbeat = claim.with_suffix(".hb")
    result = {"job_id": "eval", "session_id": runner.session_id, "attempt_id": 1, "ok": True}
    pipeline.atomic_write_json(claim, result)
    pipeline.atomic_write_json(heartbeat, {})
    read_text = Path.read_text
    failures = []

    def temporarily_unavailable(path, *args, **kwargs):
        if path == claim and len(failures) < 3:
            failures.append(path)
            raise OSError(errno.EIO, "claim unavailable through retry budget")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", temporarily_unavailable)
    assert not runner._publish_done_and_release_claim("eval", claim, heartbeat, result)
    assert len(failures) == 3 and claim.is_file() and heartbeat.is_file()
    assert list(runner.q_done.iterdir()) == []
    assert runner._publish_done_and_release_claim("eval", claim, heartbeat, result)


@pytest.mark.parametrize("reclaims", [0, 2])
@pytest.mark.parametrize("stale_job", ["eval", "unreadable", "train_gripper.py"])
def test_reaper_consumes_done_published_while_waiting_for_lock(runner, monkeypatch, reclaims, stale_job):
    _set_primary(runner, runner.session_id, runner._primary_epoch)
    runner.gpu_slots = []
    runner._stale_claim_timeout_s = 0.03
    write_json = pipeline.atomic_write_json
    pending_attempts = []
    paths = {}
    mutex = threading.Lock()
    read_text = Path.read_text
    worker_finished = False

    @contextlib.contextmanager
    def job_lock(job_id):
        with mutex:
            yield

    def queue_for_remote_worker(path, payload):
        write_json(path, payload)
        if path.parent != runner.q_pending:
            return
        pending_attempts.append(payload["attempt_id"])
        assert len(pending_attempts) == 1
        paths["claim"] = path.rename(runner.q_claimed / f"{path.stem}.remote.s0.json")
        paths["heartbeat"] = paths["claim"].with_suffix(".hb")

    def read_claim(path, *args, **kwargs):
        if stale_job == "unreadable" and path == paths.get("claim") and not worker_finished:
            raise OSError(errno.EIO, "claim unreadable while checking staleness")
        return read_text(path, *args, **kwargs)

    @contextlib.contextmanager
    def worker_finishes_first(job_id):
        nonlocal worker_finished
        worker_finished = True
        runner._job_commit_flock = job_lock
        result = {"job_id": job_id, "session_id": runner.session_id, "attempt_id": 1, "ok": True, "producer": "first"}
        assert runner._publish_done_and_release_claim(job_id, paths["claim"], paths["heartbeat"], result)
        with job_lock(job_id):
            yield

    runner._job_commit_flock = worker_finishes_first
    monkeypatch.setattr(pipeline, "atomic_write_json", queue_for_remote_worker)
    monkeypatch.setattr(Path, "read_text", read_claim)
    job = {"job_id": "eval", "cmd": [stale_job], "reclaims": reclaims}
    result = runner._dispatch_parallel_jobs([job])["eval"]

    assert result["producer"] == "first"
    assert pending_attempts == [1]
    assert not paths["claim"].exists()


@pytest.mark.parametrize("old_status", ["DONE", "FAILED"])
def test_helper_ignores_early_terminal_from_replaced_primary(runner, monkeypatch, old_status):
    _set_primary(runner, runner.session_id, 2)
    runner.is_helper = True
    runner.gpu_slots = []
    old_terminal = runner.cluster_dir / f"PIPELINE_{old_status}.json"
    pipeline.atomic_write_json(old_terminal, {"session_id": "old", "epoch": 1, "job_id": runner._alloc_job_id,
                                              "ok": old_status == "DONE", "error": "historical failure"})
    write_json = pipeline.atomic_write_json
    bound = []

    def signal_after_bind(path, payload):
        write_json(path, payload)
        if path.parent == runner.q_workers and payload["status"] == "running":
            bound.append(payload["session_id"])
            write_json(runner.cluster_dir / "PIPELINE_DONE.json",
                       {"session_id": runner.session_id, "epoch": 2, "job_id": runner._alloc_job_id, "ok": True})

    monkeypatch.setattr(pipeline, "atomic_write_json", signal_after_bind)
    runner._run_helper_worker_loop()

    assert bound and all(session == runner.session_id for session in bound)


@pytest.mark.parametrize("status", ["DONE", "FAILED"])
def test_helper_honors_terminal_from_current_primary(runner, status):
    _set_primary(runner, runner.session_id, 2)
    runner.is_helper = True
    runner.gpu_slots = []
    terminal = runner.cluster_dir / f"PIPELINE_{status}.json"
    pipeline.atomic_write_json(terminal, {"session_id": runner.session_id, "epoch": 2, "job_id": runner._alloc_job_id,
                                          "ok": status == "DONE", "error": "current failure"})

    if status == "DONE":
        runner._run_helper_worker_loop()
    else:
        with pytest.raises(RuntimeError, match="Primary failed before bind: current failure"):
            runner._run_helper_worker_loop()
    assert list(runner.q_workers.iterdir()) == []


@pytest.fixture
def helper_clock(runner, monkeypatch):
    clock = SimpleNamespace(wall=time.time(), elapsed=0.0, on_sleep=lambda: None)

    def sleep(seconds):
        clock.elapsed += seconds
        clock.on_sleep()

    monkeypatch.setattr(pipeline, "time", SimpleNamespace(
        time=lambda: clock.wall + clock.elapsed,
        monotonic=lambda: clock.elapsed,
        sleep=sleep,
    ))
    runner.is_helper = True
    runner.gpu_slots = []
    runner._helper_bind_timeout_s = 4.0
    return clock


def _write_helper_terminal(runner, status, session, epoch, mtime):
    terminal = runner.cluster_dir / f"PIPELINE_{status}.json"
    pipeline.atomic_write_json(terminal, {
        "session_id": session,
        "epoch": epoch,
        "job_id": runner._alloc_job_id,
        "ok": status == "DONE",
        "error": f"{session} failure",
    })
    os.utime(terminal, (mtime, mtime))


def _late_helper_case(runner, clock, age, train, status="DONE", epoch=2, tag="trial"):
    runner.args.cluster_role = "auto"
    runner.args.train_only_no_egl = train
    runner.args.eval_deferred = False
    runner.args.run_tag = "trial"
    runner.args.allow_non_8gpu = False
    runner.slot_size = 8
    runner.is_helper = False
    runner._acquire_pipeline_lock()
    assert runner.is_helper and not runner._bound_primary_session_id
    _set_primary(runner, "finished", epoch)
    (runner.cluster_dir / "primary.claim").unlink()
    doc = {"session_id": "finished", "epoch": epoch, "job_id": runner._alloc_job_id,
           "run_tag": tag, "ok": status == "DONE", "error": "current failure" if status == "FAILED" else ""}
    path = runner.cluster_dir / f"PIPELINE_{status}.json"
    pipeline.atomic_write_json(path, doc)
    os.utime(path, (clock.wall - age, clock.wall - age))
    if status == "DONE":
        pipeline.atomic_write_json(runner.state_path, {
            "stage5": {"done": True, "deferred_eval": train}, "run_tag": tag, "train_only_no_egl": train,
            "delivery_status": "DELIVERY_DISABLED",
        })
        artifact = "TRAIN_ONLY_MANIFEST.json" if train else "FINAL_REPORT.json"
        pipeline.atomic_write_json(runner.work_dir / artifact, {
            "run_tag": tag, "mode": "train_only_no_egl" if train else "full", "compute_status": "COMPUTE_COMPLETE",
        })
    return path, doc


def _as_rank_one(monkeypatch, floor):
    monkeypatch.setenv("ARNOLD_ID", "1")
    monkeypatch.setenv("ARNOLD_TRIAL_ID", "same-allocation")
    monkeypatch.setenv("_AS_PRE_BASELINE_EPOCH", str(floor))


@pytest.mark.parametrize("train", [True, False])
@pytest.mark.parametrize("age", [5, 59, 60, 61, 3600])
def test_chained_late_helper_confirms_completed_session_before_egl(runner, monkeypatch, helper_clock, train, age):
    _as_rank_one(monkeypatch, 1)
    _late_helper_case(runner, helper_clock, age, train)
    runner.args.skip_egl_smoke = False
    runner._run_parallel_egl_smoke = lambda *args, **kw: pytest.fail("EGL before confirmed exit")
    runner._helper_bind_timeout_s = 600.0
    runner._cluster_poll_s = 1.0
    runner.run()
    assert helper_clock.elapsed == 0
    assert list(runner.q_workers.iterdir()) == []


def test_chained_late_helper_observes_actual_failed_session(runner, monkeypatch, helper_clock):
    _as_rank_one(monkeypatch, 1)
    _late_helper_case(runner, helper_clock, 90, False, "FAILED")
    with pytest.raises(RuntimeError, match="Primary failed before bind: current failure"):
        runner.run()
    assert helper_clock.elapsed == 0 and list(runner.q_workers.iterdir()) == []


@pytest.mark.parametrize("fault", ["old_epoch", "later_epoch", "different_tag", "wrong_live_claim", "bad_ok",
                                   "missing_epoch", "wrong_job", "unreadable_epoch", "bad_durable", "unknown_floor"])
def test_chained_helper_rejects_unproven_terminal(runner, monkeypatch, helper_clock, fault):
    _as_rank_one(monkeypatch, "unknown" if fault == "unknown_floor" else 2 if fault == "old_epoch" else 1)
    terminal, doc = _late_helper_case(runner, helper_clock, 10, True, tag="different" if fault == "different_tag" else "trial")
    epoch_file = runner.cluster_dir / "primary.epoch.2.claim"
    if fault == "later_epoch":
        pipeline.atomic_write_json(runner.cluster_dir / "primary.epoch.3.claim", dict(doc, session_id="next", epoch=3))
    elif fault == "wrong_live_claim":
        pipeline.atomic_write_json(runner.cluster_dir / "primary.claim", dict(doc, session_id="next", job_id="elsewhere"))
    elif fault == "bad_ok":
        pipeline.atomic_write_json(terminal, dict(doc, ok=False))
    elif fault == "missing_epoch":
        epoch_file.unlink()
    elif fault == "wrong_job":
        pipeline.atomic_write_json(terminal, dict(doc, job_id="elsewhere"))
    elif fault == "bad_durable":
        pipeline.atomic_write_json(epoch_file, dict(doc, session_id="previous"))
    elif fault == "unreadable_epoch":
        original_read = Path.read_text
        def read(path, *args, **kwargs):
            if path == epoch_file:
                raise OSError(errno.EIO, "unreadable epoch")
            return original_read(path, *args, **kwargs)
        monkeypatch.setattr(Path, "read_text", read)
    with pytest.raises(RuntimeError, match="Timed out waiting"):
        runner.run()
    assert helper_clock.elapsed == runner._helper_bind_timeout_s
    assert list(runner.q_workers.iterdir()) == []


@pytest.mark.parametrize("fault", ["none", "old", "mismatched_heartbeat", "bad_durable", "invalid_ok", "bad_tag"])
def test_chained_live_claim_cannot_bypass_terminal_checks(runner, monkeypatch, helper_clock, fault):
    _as_rank_one(monkeypatch, 1 if fault != "old" else 2)
    terminal, doc = _late_helper_case(runner, helper_clock, 100, False)
    _set_primary(runner, "finished", 2)
    hb = dict(doc, worker_node_id="finished", ts=helper_clock.wall)
    if fault == "mismatched_heartbeat":
        hb["run_tag"] = "different"
        terminal.unlink()
    if fault == "bad_durable":
        pipeline.atomic_write_json(runner.cluster_dir / "primary.epoch.2.claim", dict(doc, epoch=1))
    if fault == "invalid_ok":
        pipeline.atomic_write_json(terminal, dict(doc, ok=1))
    if fault == "bad_tag":
        pipeline.atomic_write_json(terminal, dict(doc, run_tag="wrong"))
    pipeline.atomic_write_json(runner.cluster_dir / "primary_heartbeat.json", hb)
    if fault == "none":
        runner.run()
        assert helper_clock.elapsed == 0
    elif fault in ("invalid_ok", "bad_tag"):
        def publish_after_bind():
            assert helper_clock.elapsed < 1.0
            if list(runner.q_workers.iterdir()):
                pipeline.atomic_write_json(terminal, doc)
                helper_clock.on_sleep = lambda: None
        helper_clock.on_sleep = publish_after_bind
        runner.run()
        assert 0 < helper_clock.elapsed < 1.0
    else:
        with pytest.raises(RuntimeError, match="Timed out waiting"):
            runner.run()
        assert helper_clock.elapsed == runner._helper_bind_timeout_s
    assert list(runner.q_workers.iterdir()) == []


@pytest.mark.parametrize("matching", [True, False])
@pytest.mark.parametrize("floor", ["", "1", "unknown"])
def test_explicit_attempt_roundtrip_without_precursor(runner, monkeypatch, helper_clock, matching, floor):
    monkeypatch.setenv("_AS_PRE_BASELINE_EPOCH", floor)
    monkeypatch.setenv("ACTIONSKETCH_ATTEMPT_UUID", "a" * 32)
    monkeypatch.setenv("ARNOLD_TRIAL_ID", "same-allocation")
    runner.args.cluster_role = "primary"
    runner.args.run_tag = "trial"
    runner.state["run_tag"] = "trial"
    runner.is_helper = False
    runner._acquire_pipeline_lock()
    try:
        runner._signal_cluster_exit(ok=True)
    finally:
        runner._lock_fh.close()
    done = runner.cluster_dir / "PIPELINE_DONE.json"
    assert json.loads(done.read_text())["attempt_uuid"] == "a" * 32
    os.utime(done, (helper_clock.wall - 3600,) * 2)
    (runner.cluster_dir / "primary.claim").unlink()
    monkeypatch.setenv("ACTIONSKETCH_ATTEMPT_UUID", ("a" if matching else "b") * 32)
    runner.args.cluster_role = "helper"
    runner.slot_size = 8
    runner._acquire_pipeline_lock()
    if matching:
        runner.run()
        assert helper_clock.elapsed == 0
    else:
        with pytest.raises(RuntimeError, match="Timed out waiting"):
            runner.run()
    assert list(runner.q_workers.iterdir()) == []


@pytest.mark.parametrize("guarded", [True, False])
@pytest.mark.parametrize("status", ["DONE", "FAILED"])
def test_bound_helper_without_job_env_checks_primary_job_against_epoch(runner, monkeypatch, helper_clock, guarded, status):
    _as_rank_one(monkeypatch, 1 if guarded else "")
    terminal, doc = _late_helper_case(runner, helper_clock, 5, False, status)
    terminal.unlink()
    _set_primary(runner, "finished", 2)
    pipeline.atomic_write_json(runner.cluster_dir / "primary_heartbeat.json", dict(doc, worker_node_id="finished", ts=helper_clock.wall))
    runner._alloc_job_id = ""
    def finish():
        assert helper_clock.elapsed < 1.0
        if list(runner.q_workers.iterdir()):
            pipeline.atomic_write_json(terminal, doc)
            (runner.cluster_dir / "primary.claim").unlink()
            helper_clock.on_sleep = lambda: None
    helper_clock.on_sleep = finish
    if status == "FAILED":
        with pytest.raises(RuntimeError, match="Primary failed: current failure"):
            runner.run()
    else:
        runner.run()
    assert helper_clock.elapsed < 1.0 and list(runner.q_workers.iterdir()) == []


def test_explicit_attempt_rejects_invalid_uuid(runner, monkeypatch):
    monkeypatch.setenv("ACTIONSKETCH_ATTEMPT_UUID", "not-a-uuid")
    runner.args.cluster_role = "helper"
    with pytest.raises(ValueError, match="ACTIONSKETCH_ATTEMPT_UUID"):
        runner._acquire_pipeline_lock()


@pytest.mark.parametrize("fault", ["new_epoch", "rebind_io"])
def test_bound_session_does_not_mistake_successor_for_its_own_terminal(runner, monkeypatch, helper_clock, fault):
    _as_rank_one(monkeypatch, 1)
    terminal, doc = _late_helper_case(runner, helper_clock, 100, False)
    terminal.unlink()
    _set_primary(runner, "finished", 2)
    heartbeat = runner.cluster_dir / "primary_heartbeat.json"
    pipeline.atomic_write_json(heartbeat, dict(doc, worker_node_id="finished", ts=helper_clock.wall))
    seen = []
    old_reader = Path.read_text
    def read(path, *args, **kwargs):
        if fault == "rebind_io" and path.name == "primary.epoch.3.claim" and not seen:
            seen.append(True)
            raise OSError(errno.ESTALE, "temporarily stale epoch")
        return old_reader(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read)
    def successor():
        assert helper_clock.elapsed < 1
        assert list(runner.q_workers.iterdir())
        if fault == "new_epoch" or seen:
            pipeline.atomic_write_json(terminal, doc)
            helper_clock.on_sleep = lambda: None
        _set_primary(runner, "successor", 3)
        pipeline.atomic_write_json(heartbeat, dict(doc, session_id="successor", worker_node_id="successor", epoch=3, ts=helper_clock.wall))
    helper_clock.on_sleep = successor
    runner.run()
    assert bool(seen) is (fault == "rebind_io")
    assert helper_clock.elapsed < 1 and list(runner.q_workers.iterdir()) == []


def test_helper_rebind_keeps_verified_job_and_tag_without_local_defaults(runner, monkeypatch, helper_clock):
    _as_rank_one(monkeypatch, 1)
    terminal, doc = _late_helper_case(runner, helper_clock, 5, False)
    terminal.unlink()
    runner.state_path.unlink()
    runner.args.run_tag = ""
    heartbeat = runner.cluster_dir / "primary_heartbeat.json"
    _set_primary(runner, "finished", 2)
    pipeline.atomic_write_json(heartbeat, dict(doc, worker_node_id="finished", ts=helper_clock.wall))
    runner._alloc_job_id = ""
    attempts = []
    next_doc = dict(doc, epoch=3, session_id="successor")
    def advance():
        assert helper_clock.elapsed < 1.0
        worker = next(runner.q_workers.glob("*.json"))
        attempts.append(json.loads(worker.read_text())["session_id"])
        if attempts[-1] == "finished":
            _set_primary(runner, "successor", 3)
            claim = dict(next_doc, worker_node_id="successor", ts=helper_clock.wall)
            for name in ("primary.epoch.3.claim", "primary.claim", "primary_heartbeat.json"):
                pipeline.atomic_write_json(runner.cluster_dir / name, claim)
        else:
            pipeline.atomic_write_json(terminal, next_doc)
            helper_clock.on_sleep = lambda: None
    helper_clock.on_sleep = advance
    runner.run()
    assert attempts == ["finished", "successor"]
    assert list(runner.q_workers.iterdir()) == []


@pytest.mark.parametrize("status", ["DONE", "FAILED"])
def test_old_session_rewrite_does_not_beat_new_primary(runner, monkeypatch, helper_clock, status):
    _as_rank_one(monkeypatch, 2)
    terminal, doc = _late_helper_case(runner, helper_clock, 5, False, status)
    _set_primary(runner, "finished", 2)
    runner._bound_primary_session_id = "finished"
    def during_wait():
        if helper_clock.elapsed < 1.5:
            pipeline.atomic_write_json(terminal, doc)
            os.utime(terminal, (helper_clock.wall + helper_clock.elapsed,) * 2)
        else:
            _set_primary(runner, "successor", 3)
            fresh = dict(doc, session_id="successor", epoch=3, ok=True, error="")
            pipeline.atomic_write_json(runner.cluster_dir / "PIPELINE_DONE.json", fresh)
            helper_clock.on_sleep = lambda: None
    helper_clock.on_sleep = during_wait
    runner.run()
    assert 1.5 <= helper_clock.elapsed < runner._helper_bind_timeout_s
    assert list(runner.q_workers.iterdir()) == []


@pytest.mark.parametrize("status", ["DONE", "FAILED"])
@pytest.mark.parametrize("mtime_offset", [-0.5, 0.5])
@pytest.mark.parametrize("old_claim", ["absent", "present", "prebound"])
@pytest.mark.parametrize("new_primary_after", [1.5, 3.5])
def test_helper_waits_for_primary_after_recent_terminal(runner, monkeypatch, helper_clock, status, mtime_offset, old_claim, new_primary_after):
    _set_primary(runner, "previous", 1)
    if old_claim == "absent":
        (runner.cluster_dir / "primary.claim").unlink()
    elif old_claim == "prebound":
        runner._bound_primary_session_id = "previous"
    _write_helper_terminal(runner, status, "previous", 1, helper_clock.wall + mtime_offset)
    pipeline.atomic_write_json(runner.state_path, {
        "stage5": {"done": True},
        "delivery_status": "DELIVERY_DISABLED",
    })
    pipeline.atomic_write_json(runner.work_dir / "FINAL_REPORT.json", {})
    bound = []
    write_json = pipeline.atomic_write_json

    def start_primary():
        if helper_clock.elapsed >= new_primary_after:
            _set_primary(runner, runner.session_id, 2)
            helper_clock.on_sleep = lambda: None

    def signal_after_bind(path, payload):
        write_json(path, payload)
        if path.parent == runner.q_workers and payload["status"] == "running":
            bound.append(payload["session_id"])
            if payload["session_id"] == runner.session_id:
                _write_helper_terminal(runner, "DONE", runner.session_id, 2, helper_clock.wall + helper_clock.elapsed)

    helper_clock.on_sleep = start_primary
    monkeypatch.setattr(pipeline, "atomic_write_json", signal_after_bind)
    runner._run_helper_worker_loop()

    assert bound and set(bound) == {runner.session_id}
    assert new_primary_after <= helper_clock.elapsed < runner._helper_bind_timeout_s


@pytest.mark.parametrize("status", ["DONE", "FAILED"])
@pytest.mark.parametrize("bind_timeout", [0.5, 4.0])
@pytest.mark.parametrize("release_during_grace", [False, True])
def test_helper_confirms_terminal_with_claim_at_end_of_grace(runner, helper_clock, status, bind_timeout, release_during_grace):
    _set_primary(runner, runner.session_id, 2)
    runner._helper_bind_timeout_s = bind_timeout
    _write_helper_terminal(runner, status, runner.session_id, 2, helper_clock.wall - 0.5)

    if release_during_grace:
        def release_claim():
            if helper_clock.elapsed >= 0.25:
                (runner.cluster_dir / "primary.claim").unlink()
                helper_clock.on_sleep = lambda: None

        helper_clock.on_sleep = release_claim

    if status == "DONE":
        runner._run_helper_worker_loop()
    else:
        with pytest.raises(RuntimeError, match=f"Primary failed before bind: {runner.session_id} failure"):
            runner._run_helper_worker_loop()

    assert helper_clock.elapsed == bind_timeout
    assert list(runner.q_workers.iterdir()) == []


def test_helper_rechecks_terminal_under_takeover_lock(runner, monkeypatch, helper_clock):
    _set_primary(runner, "previous", 1)
    (runner.cluster_dir / "primary.claim").unlink()
    _write_helper_terminal(runner, "FAILED", "previous", 1, helper_clock.wall - 0.5)
    takeover_happened = False
    lock_held = False
    bound = []
    max_epoch = runner._max_primary_epoch
    write_json = pipeline.atomic_write_json

    def replace_primary():
        nonlocal takeover_happened
        if not takeover_happened and helper_clock.elapsed >= runner._helper_bind_timeout_s:
            _set_primary(runner, runner.session_id, 2)
            takeover_happened = True

    @contextlib.contextmanager
    def takeover_lock(*, exclusive=True):
        nonlocal lock_held
        assert not exclusive and not lock_held
        replace_primary()
        lock_held = True
        try:
            yield
        finally:
            lock_held = False

    def max_epoch_during_takeover(**kwargs):
        observed = max_epoch(**kwargs)
        if not lock_held:
            replace_primary()
        return observed

    def signal_after_bind(path, payload):
        write_json(path, payload)
        if path.parent == runner.q_workers and payload["status"] == "running":
            bound.append(payload["session_id"])
            _write_helper_terminal(runner, "DONE", runner.session_id, 2, pipeline.time.time())

    monkeypatch.setattr(runner, "_primary_takeover_flock", takeover_lock)
    monkeypatch.setattr(runner, "_max_primary_epoch", max_epoch_during_takeover)
    monkeypatch.setattr(pipeline, "atomic_write_json", signal_after_bind)
    runner._run_helper_worker_loop()

    assert takeover_happened and bound and set(bound) == {runner.session_id}


@pytest.mark.parametrize("status", ["DONE", "FAILED"])
@pytest.mark.parametrize("publication", ["before_helper", "after_helper"])
def test_helper_handles_latest_terminal_after_primary_releases_claim(runner, helper_clock, status, publication):
    def finish_primary():
        _set_primary(runner, runner.session_id, 2)
        mtime = helper_clock.wall + (helper_clock.elapsed if publication == "after_helper" else -0.5)
        _write_helper_terminal(runner, status, runner.session_id, 2, mtime)
        (runner.cluster_dir / "primary.claim").unlink()

    if publication == "before_helper":
        finish_primary()
    else:
        _set_primary(runner, "previous", 1)
        (runner.cluster_dir / "primary.claim").unlink()
        other_status = "FAILED" if status == "DONE" else "DONE"
        _write_helper_terminal(runner, other_status, "previous", 1, helper_clock.wall - 0.5)

        def finish_after_wait():
            if helper_clock.elapsed >= 1.5:
                finish_primary()
                helper_clock.on_sleep = lambda: None

        helper_clock.on_sleep = finish_after_wait

    if status == "DONE":
        runner._run_helper_worker_loop()
    else:
        with pytest.raises(RuntimeError, match=f"Primary failed before bind: {runner.session_id} failure"):
            runner._run_helper_worker_loop()

    if publication == "before_helper":
        assert helper_clock.elapsed == runner._helper_bind_timeout_s
    else:
        assert 1.5 <= helper_clock.elapsed < runner._helper_bind_timeout_s
    assert list(runner.q_workers.iterdir()) == []


@pytest.mark.parametrize("status", ["DONE", "FAILED"])
@pytest.mark.parametrize("stale", ["old_timestamp", "old_epoch", "wrong_session"])
def test_helper_timeout_does_not_accept_stale_terminal(runner, helper_clock, status, stale):
    _set_primary(runner, runner.session_id, 2)
    (runner.cluster_dir / "primary.claim").unlink()
    session = "previous" if stale == "wrong_session" else runner.session_id
    epoch = 1 if stale == "old_epoch" else 2
    age = 61.0 if stale == "old_timestamp" else 0.5
    _write_helper_terminal(runner, status, session, epoch, helper_clock.wall - age)

    with pytest.raises(RuntimeError, match="Timed out waiting 4s for active fresh Primary"):
        runner._run_helper_worker_loop()

    assert helper_clock.elapsed == runner._helper_bind_timeout_s


def test_replaced_primary_cannot_prune_checkpoints_or_overwrite_state(runner):
    _set_primary(runner, "replacement", 2)
    checkpoint_dir = runner.work_dir / "gripper" / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    old = checkpoint_dir / "gripper_v2_step_100.pt"
    current = checkpoint_dir / "gripper_v2_step_200.pt"
    old.write_bytes(b"old")
    current.write_bytes(b"current")
    pipeline.atomic_write_json(runner.state_path, {"stage5": {"payload": "replacement"}})
    runner.state = {"stage5": {"payload": "old"}}

    with pytest.raises(RuntimeError, match="Lost Primary lease"):
        runner._prune_stage5_post_delivery(checkpoint_dir.parent, old)

    assert current.read_bytes() == b"current"
    assert json.loads(runner.state_path.read_text(encoding="utf-8"))["stage5"]["payload"] == "replacement"
