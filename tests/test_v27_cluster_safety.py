from __future__ import annotations

import ast
import json
import time
import traceback
from pathlib import Path, PurePosixPath
from types import SimpleNamespace


REPO = Path(__file__).resolve().parents[1]
PIPELINE = REPO / "scripts" / "run_pipeline.py"


def _extract(names, **deps):
    tree = ast.parse(PIPELINE.read_text(encoding="utf-8"))
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(fns) == len(names)
    scope = {**globals(), **deps}
    exec(compile(ast.Module(fns, []), str(PIPELINE), "exec"), scope)
    return scope


def test_primary_takeover_blocks_fast_22s_and_unreadable_heartbeat():
    class _Fake(PurePosixPath):
        files = set()
        docs = {}
        faults = set()

        def is_file(self):
            return str(self) in self.files

        def exists(self):
            return self.is_file()

        def stat(self):
            return SimpleNamespace(st_mtime=100.0 if self.name == "claim" else 1000.0)

        def read_text(self, **kw):
            if str(self) in self.faults:
                raise OSError(5, "simulated NAS error")
            return json.dumps(self.docs[str(self)])

        def unlink(self, **kw):
            pass

    holder = dict(worker_node_id="old", session_id="prior", host="A", ts=100.0, pid=999, job_id="old-job")
    _Fake.docs = {"claim": holder, "hb": dict(holder, ts=1000.0)}
    _Fake.files = {"claim", "hb"}
    noop = lambda *a, **kw: None
    env = _extract(
        {"_atomic_takeover_stale_primary"},
        os=SimpleNamespace(mkdir=noop),
        time=SimpleNamespace(time=lambda: 1022.5),
        atomic_write_json=noop,
        shutil=SimpleNamespace(rmtree=noop),
    )
    obj = SimpleNamespace(
        host_tag="B",
        worker_node_id="new",
        cluster_dir=_Fake("ctl"),
        _try_create_primary_claim_atomic=lambda *a: True,
        _primary_stale_timeout_s=360.0,
    )
    for allow_fast, fail_hb in [(False, False), (True, False), (False, True), (True, True)]:
        _Fake.faults = {"hb"} if fail_hb else set()
        assert (
            env["_atomic_takeover_stale_primary"](
                obj,
                _Fake("claim"),
                _Fake("hb"),
                b"",
                holder,
                allow_dead_job_takeover=allow_fast,
                expected_hb_ts=1000.0,
            )
            is False
        )

    _Fake.faults = set()
    _Fake.files = {"claim", "hb", "ctl/PIPELINE_FAILED.json"}
    _Fake.docs["ctl/PIPELINE_FAILED.json"] = {"session_id": "prior"}
    assert (
        env["_atomic_takeover_stale_primary"](
            obj,
            _Fake("claim"),
            _Fake("hb"),
            b"",
            holder,
            allow_dead_job_takeover=True,
            expected_hb_ts=1000.0,
        )
        is True
    )


def test_eval_deferred_first_stage_failure_rolls_back_for_start_stage_0_and_1():
    class _Fake(PurePosixPath):
        def is_file(self):
            return False

    noop = lambda *a, **kw: None

    def _fail():
        raise RuntimeError("simulated first stage failure")

    for start in (0, 1):
        writes = []

        def _log_mode(*a, **kw):
            writes.append(obj.state["train_only_no_egl"])

        env = _extract(
            {"_run_primary", "_validate_stage_preconditions", "_is_valid_sha256"},
            atomic_write_text=noop,
            atomic_write_json=_log_mode,
        )
        obj = SimpleNamespace(
            state={
                "run_tag": "test",
                "train_only_no_egl": True,
                "stage0": {"done": True, "stage0_fingerprint": "a" * 64},
                "stage1": {"done": True, "locked_planner_ckpt": str(REPO), "locked_planner_weights_sha256": "b" * 64},
                "stage2": {"done": True, "stage2_fingerprint": "c" * 64},
            },
            state_path=_Fake("state"),
            logs_dir=_Fake("/logs"),
            _active_child_log=None,
            args=SimpleNamespace(
                eval_deferred=True,
                train_only_no_egl=False,
                start_stage=start,
                only_stage=None,
                stop_after_stage=None,
            ),
            hf_sync=SimpleNamespace(preflight_verify=noop),
            _flush_pending_uploads=noop,
            _signal_cluster_exit=noop,
            _redact_secrets=str,
            _save_and_report=_log_mode,
            **{f"run_stage{i}": _fail for i in range(6)},
        )
        obj._validate_stage_preconditions = lambda n: env["_validate_stage_preconditions"](obj, n)
        try:
            env["_run_primary"](obj)
            raise AssertionError("expected failure")
        except RuntimeError as exc:
            assert "simulated first stage failure" in str(exc)
        assert writes == [True]


def test_round2_takeover_blocks_hidden_hb_and_unreadable_claim_and_midstage_deferred_atomic():
    class _Fake2(PurePosixPath):
        files = set()
        docs = {}
        faults = set()

        def is_file(self):
            return str(self) in self.files

        def exists(self):
            return self.is_file()

        def stat(self):
            return SimpleNamespace(st_mtime=100.0 if self.name == "claim" else 1000.0)

        def read_text(self, **kw):
            if str(self) in self.faults:
                raise OSError(5, "simulated NAS error")
            if str(self) not in self.docs:
                raise FileNotFoundError(str(self))
            return json.dumps(self.docs[str(self)])

        def unlink(self, **kw):
            pass

    holder = dict(worker_node_id="old", session_id="prior", host="A", ts=100.0, pid=999, job_id="old-job")
    _Fake2.docs = {"claim": holder, "hb": dict(holder, ts=1000.0)}
    _Fake2.files = {"claim"}
    _Fake2.faults = set()
    noop = lambda *a, **kw: None
    env = _extract(
        {"_atomic_takeover_stale_primary"},
        os=SimpleNamespace(mkdir=noop),
        time=SimpleNamespace(time=lambda: 1001.0),
        atomic_write_json=noop,
        shutil=SimpleNamespace(rmtree=noop),
    )
    obj = SimpleNamespace(
        host_tag="B",
        worker_node_id="new",
        cluster_dir=_Fake2("ctl"),
        _try_create_primary_claim_atomic=lambda *a: True,
        _primary_stale_timeout_s=360.0,
    )
    assert env["_atomic_takeover_stale_primary"](obj, _Fake2("claim"), _Fake2("hb"), b"", holder) is False

    _Fake2.files = {"claim", "hb"}
    _Fake2.faults = {"claim"}
    assert env["_atomic_takeover_stale_primary"](obj, _Fake2("claim"), _Fake2("hb"), b"", holder) is False

    class _FakeState(PurePosixPath):
        def is_file(self):
            return False

    writes = []

    def _rec_write(*a, **kw):
        writes.append(obj2.state["train_only_no_egl"])

    def _stage1_mid_save_then_fail():
        obj2._save_and_report("mid_stage1_report")
        raise RuntimeError("gate failed after mid-stage report")

    env2 = _extract(
        {"_run_primary", "_validate_stage_preconditions", "_is_valid_sha256"},
        atomic_write_text=noop,
        atomic_write_json=_rec_write,
    )
    obj2 = SimpleNamespace(
        state={
            "run_tag": "test",
            "train_only_no_egl": True,
            "stage0": {"done": True, "stage0_fingerprint": "a" * 64},
            "stage1": {"done": True, "locked_planner_ckpt": str(REPO), "locked_planner_weights_sha256": "b" * 64},
            "stage2": {"done": True, "stage2_fingerprint": "c" * 64},
        },
        state_path=_FakeState("state"),
        logs_dir=_FakeState("/logs"),
        _active_child_log=None,
        args=SimpleNamespace(
            eval_deferred=True,
            train_only_no_egl=False,
            start_stage=1,
            only_stage=None,
            stop_after_stage=None,
        ),
        hf_sync=SimpleNamespace(preflight_verify=noop),
        _flush_pending_uploads=noop,
        _signal_cluster_exit=noop,
        _redact_secrets=str,
        _save_and_report=_rec_write,
        run_stage0=noop,
        run_stage1=_stage1_mid_save_then_fail,
        run_stage2=noop,
        run_stage3=noop,
        run_stage4=noop,
        run_stage5=noop,
    )
    obj2._validate_stage_preconditions = lambda n: env2["_validate_stage_preconditions"](obj2, n)
    try:
        env2["_run_primary"](obj2)
        raise AssertionError("expected gate failure")
    except RuntimeError as exc:
        assert "gate failed after mid-stage report" in str(exc)
    assert writes == [True, True]


def test_r3_takeover_61s_pause_real_epoch_cas_and_cross_machine_deferred_byte_exact(tmp_path):
    import os
    import re
    import shutil
    import uuid

    now = [1000.0]
    state = {"lock": None, "owner.json": None, "order": [], "pause": True}
    prior = dict(worker_node_id="old", session_id="old", host="other", ts=1.0, pid=1)
    state["claim"] = prior.copy()

    class _Sim(PurePosixPath):
        def is_file(self):
            return state.get(self.name) is not None

        def exists(self):
            return self.is_file()

        def stat(self):
            return SimpleNamespace(st_mtime=state["lock"] if self.name.endswith("lockdir") else 1.0, st_ino=1)

        def read_text(self, **kw):
            if not self.is_file():
                raise FileNotFoundError(str(self))
            return json.dumps(state[self.name])

        def unlink(self, **kw):
            if self.name == "claim" and state["pause"]:
                state["pause"] = False
                now[0] += 61.0
                state["b_ok"] = _run("B")
            state[self.name] = None

    def _mkdir(name):
        if state["lock"] is not None:
            raise FileExistsError()
        state["lock"] = now[0]

    def _rename(*a):
        state.update({"lock": None, "owner.json": None})

    def _mark(p, doc):
        state[p.name] = doc

    def _retire(p, **kw):
        if str(p).endswith("lockdir"):
            _rename()

    env_tk = _extract(
        {"_atomic_takeover_stale_primary"},
        os=SimpleNamespace(mkdir=_mkdir, rename=_rename),
        time=SimpleNamespace(time=lambda: now[0], sleep=lambda *a: None),
        shutil=SimpleNamespace(rmtree=_retire),
        atomic_write_json=_mark,
        uuid=uuid,
    )

    def _run(label):
        def _create(p, payload):
            if p.is_file():
                return False
            state["claim"] = dict(worker_node_id=label, session_id=label, host=label, ts=now[0], pid=2)
            state["order"].append(label)
            return True

        runner = SimpleNamespace(
            host_tag=label,
            worker_node_id=label,
            cluster_dir=_Sim("/v"),
            _try_create_primary_claim_atomic=_create,
            _takeover_lock_stale_s=60.0,
            _primary_stale_timeout_s=360.0,
        )
        return env_tk["_atomic_takeover_stale_primary"](runner, _Sim("/v/claim"), _Sim("/v/hb"), b"", prior)

    a_ok = _run("A")
    assert a_ok is False and state["b_ok"] is True and state["order"] == ["B"]

    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    import run_pipeline as as_pipe

    cdir = tmp_path / "real_epoch_cas"
    cdir.mkdir()
    p_claim = cdir / "primary.claim"
    p_hb = cdir / "primary_heartbeat.json"
    ep1_doc = dict(worker_node_id="w_old", session_id="s_old", host="h_old", ts=1.0, pid=999999, epoch=1)
    (cdir / "primary.epoch.1.claim").write_text(json.dumps(ep1_doc), encoding="utf-8")
    p_claim.write_text(json.dumps(ep1_doc), encoding="utf-8")
    p_hb.write_text(json.dumps(dict(ep1_doc, ts=1.0)), encoding="utf-8")
    os.utime(p_claim, (1.0, 1.0))
    os.utime(p_hb, (1.0, 1.0))

    r_new = object.__new__(as_pipe.ActionSketchH100Pipeline)
    r_new.cluster_dir = cdir
    r_new.host_tag = "h_new"
    r_new.worker_node_id = "w_new"
    r_new.session_id = "s_new"
    r_new.is_helper = False
    r_new._owns_primary_claim = False
    r_new._primary_epoch = 0
    r_new._takeover_lock_stale_s = 60.0
    r_new._primary_stale_timeout_s = 360.0
    pay_new = json.dumps(dict(worker_node_id="w_new", session_id="s_new", host="h_new", ts=time.time(), pid=os.getpid())).encode("utf-8")
    assert r_new._atomic_takeover_stale_primary(p_claim, p_hb, pay_new, ep1_doc) is True
    assert r_new._primary_epoch == 2 and (cdir / "primary.epoch.2.claim").is_file()
    r_new._owns_primary_claim = True
    r_new._assert_still_primary()

    r_late = object.__new__(as_pipe.ActionSketchH100Pipeline)
    r_late.cluster_dir = cdir
    r_late.host_tag = "h_late"
    r_late.worker_node_id = "w_late"
    r_late.session_id = "s_late"
    r_late.is_helper = False
    r_late._owns_primary_claim = True
    r_late._primary_epoch = 1
    r_late._takeover_lock_stale_s = 60.0
    r_late._primary_stale_timeout_s = 360.0
    pay_late = json.dumps(dict(worker_node_id="w_late", session_id="s_late", host="h_late", ts=time.time(), pid=os.getpid())).encode("utf-8")
    assert r_late._atomic_takeover_stale_primary(p_claim, p_hb, pay_late, ep1_doc) is False
    assert json.loads(p_claim.read_text(encoding="utf-8"))["worker_node_id"] == "w_new"
    try:
        r_late._assert_still_primary()
        raise AssertionError("expected stale epoch 1 to fail primary assertion")
    except RuntimeError:
        pass

    q_cl = cdir / "claimed"
    q_dn = cdir / "done"
    q_cl.mkdir()
    q_dn.mkdir()
    r_new.q_claimed = q_cl
    r_new.q_done = q_dn
    cl_p = q_cl / "job1.claimed.json"
    hb_p = q_cl / "job1.claimed.hb"
    cl_p.write_text(json.dumps({"job_id": "j1", "session_id": "s_new", "attempt_id": 2}), encoding="utf-8")
    hb_p.write_text("{}", encoding="utf-8")
    assert r_new._publish_done_and_release_claim("j1", cl_p, hb_p, {"job_id": "j1", "session_id": "s_old", "attempt_id": 1, "ok": True}) is False
    assert cl_p.is_file()
    assert r_new._publish_done_and_release_claim("j1", cl_p, hb_p, {"job_id": "j1", "session_id": "s_new", "attempt_id": 2, "ok": True}) is True
    assert (q_dn / "s_new.j1.a2.json").is_file() and (not cl_p.is_file())

    for start_st in (0, 1):
        wd = tmp_path / f"cross_rebase_s{start_st}"
        wd.mkdir()
        (wd / "logs").mkdir()
        (wd / "runs" / "s1_ckpt").mkdir(parents=True)
        orig_doc = {
            "schema_version": 4,
            "run_tag": "tag_r3",
            "work_dir": "/remote_h100/work",
            "locked_repo_git_sha": "unknown",
            "train_only_no_egl": True,
            "stage0": {"done": True, "stage0_fingerprint": "a" * 64},
            "stage1": {"done": True, "locked_planner_ckpt": "/remote_h100/work/runs/s1_ckpt", "locked_planner_weights_sha256": "b" * 64},
            "stage2": {"done": True, "stage2_fingerprint": "c" * 64},
            "stage3": {"done": False},
            "stage4": {"done": False},
            "stage5": {"done": False},
            "pending_uploads": [],
            "blocked_missing_uploads": [],
            "uploaded_manifest": {},
            "uploaded_manifest_by_target": {},
            "events": [],
        }
        st_p = wd / "pipeline_state.json"
        orig_bytes = json.dumps(orig_doc, indent=2).encode("utf-8")
        st_p.write_bytes(orig_bytes)

        pr = object.__new__(as_pipe.ActionSketchH100Pipeline)
        pr.work_dir = wd
        pr.logs_dir = wd / "logs"
        pr.state_path = st_p
        pr.status_md_path = wd / "STATUS.md"
        pr.repo_dir = REPO
        pr.is_helper = False
        pr._owns_primary_claim = False
        pr._deferred_state_disk_freeze = False
        pr._active_child_log = None
        pr._active_stage_label = ""
        pr.hf_token = None
        pr.args = SimpleNamespace(
            run_tag="tag_r3",
            strict_git_sha=0,
            rebase_work_root="",
            eval_deferred=True,
            train_only_no_egl=False,
            start_stage=start_st,
            only_stage=None,
            stop_after_stage=None,
        )
        pr._get_repo_git_sha = lambda: "unknown"
        pr._assert_still_primary = lambda: None
        pr._render_status_md = lambda: None
        pr._redact_secrets = str
        pr._signal_cluster_exit = lambda **kw: None
        pr.hf_sync = SimpleNamespace(preflight_verify=lambda *a: None)
        pr.ms = SimpleNamespace(_redact=str)
        pr.sync = SimpleNamespace(enabled=False, upload_files_detailed=lambda *a, **kw: {"ok": True, "uploaded": [], "missing": [], "failed": [], "by_target": {}})
        pr.state = pr._load_or_init_state()
        assert st_p.read_bytes() == orig_bytes

        assert pr.state["work_dir"] == str(wd)

        def _mid_fail():
            pr._save_and_report("mid_stage_save")
            raise RuntimeError("boom_mid_stage")

        for si in range(6):
            setattr(pr, f"run_stage{si}", _mid_fail)
        try:
            pr._run_primary()
            raise AssertionError("expected boom_mid_stage")
        except RuntimeError as exc:
            assert "boom_mid_stage" in str(exc)
        assert st_p.read_bytes() == orig_bytes


def test_r32_orphan_epoch_enolck_staged_eval_retry_and_deferred_commit_eio(tmp_path, monkeypatch):
    import errno
    import os
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    import run_pipeline as as_pipe

    cdir = tmp_path / "orphan_ep"
    cdir.mkdir()
    p_claim = cdir / "primary.claim"
    p_hb = cdir / "primary_heartbeat.json"
    ep1 = dict(worker_node_id="w1", session_id="s1", host="h1", ts=1.0, pid=999999, epoch=1)
    ep2_stale = dict(worker_node_id="w2", session_id="s2", host="h2", ts=1.0, pid=999999, epoch=2)
    (cdir / "primary.epoch.1.claim").write_text(json.dumps(ep1), encoding="utf-8")
    ep2_p = cdir / "primary.epoch.2.claim"
    ep2_p.write_text(json.dumps(ep2_stale), encoding="utf-8")
    p_claim.write_text(json.dumps(ep1), encoding="utf-8")
    p_hb.write_text(json.dumps(dict(ep1, ts=1.0)), encoding="utf-8")
    for p in (p_claim, p_hb, ep2_p):
        os.utime(p, (1.0, 1.0))

    r_rec = object.__new__(as_pipe.ActionSketchH100Pipeline)
    r_rec.cluster_dir = cdir
    r_rec.host_tag = "h3"
    r_rec.worker_node_id = "w3"
    r_rec.session_id = "s3"
    r_rec.is_helper = False
    r_rec._owns_primary_claim = False
    r_rec._primary_epoch = 0
    r_rec._takeover_lock_stale_s = 60.0
    r_rec._primary_stale_timeout_s = 360.0
    pay3 = json.dumps(dict(worker_node_id="w3", session_id="s3", host="h3", ts=time.time(), pid=os.getpid())).encode("utf-8")
    assert r_rec._atomic_takeover_stale_primary(p_claim, p_hb, pay3, ep1) is True
    assert r_rec._primary_epoch == 3 and (cdir / "primary.epoch.3.claim").is_file()

    ep4_fresh = dict(worker_node_id="w4", session_id="s4", host="h4", ts=time.time(), pid=999999, epoch=4)
    (cdir / "primary.epoch.4.claim").write_text(json.dumps(ep4_fresh), encoding="utf-8")
    os.utime(p_claim, (1.0, 1.0))
    os.utime(p_hb, (1.0, 1.0))
    doc3 = json.loads(p_claim.read_text(encoding="utf-8"))
    doc3["ts"] = 1.0
    p_claim.write_text(json.dumps(doc3), encoding="utf-8")
    p_hb.write_text(json.dumps(doc3), encoding="utf-8")
    os.utime(p_claim, (1.0, 1.0))
    os.utime(p_hb, (1.0, 1.0))
    assert r_rec._atomic_takeover_stale_primary(p_claim, p_hb, pay3, doc3) is False

    fake_fcntl = SimpleNamespace(
        LOCK_EX=2,
        LOCK_UN=8,
        flock=lambda fd, op: (_ for _ in ()).throw(OSError(errno.ENOLCK, "no locks")),
    )
    monkeypatch.setattr(as_pipe, "fcntl", fake_fcntl)
    assert r_rec._atomic_takeover_stale_primary(p_claim, p_hb, pay3, doc3) is False
    monkeypatch.undo()

    wd_ev = tmp_path / "staged_retry"
    ev_dir = wd_ev / "eval_out"
    log_p = wd_ev / "eval.log"
    wd_ev.mkdir()
    r_ev = object.__new__(as_pipe.ActionSketchH100Pipeline)
    r_ev.work_dir = wd_ev
    r_ev.repo_dir = REPO
    r_ev.archive_dir = wd_ev / "archive"
    r_ev.archive_dir.mkdir()
    r_ev.q_claimed = wd_ev / "claimed"
    r_ev.q_claimed.mkdir()
    r_ev.gpu_slots = [[0]]
    r_ev.slot_size = 1
    r_ev.host_tag = "h_ev"
    r_ev.worker_node_id = "w_ev"
    r_ev.session_id = "s_ev"
    r_ev._cluster_hb_interval_s = 1.0
    r_ev._stale_claim_timeout_s = 60.0
    r_ev._primary_lease_lost = __import__("threading").Event()
    r_ev._active_child_procs_lock = __import__("threading").Lock()
    r_ev._active_child_procs = set()
    r_ev._base_env = lambda **kw: {}
    r_ev._redact_secrets = str
    calls = []

    def _fake_stream(cmd, **kw):
        calls.append(list(cmd))
        out_idx = cmd.index("--out") + 1
        out_d = Path(cmd[out_idx])
        if len(calls) == 1:
            raise RuntimeError("transient try1 crash")
        out_d.mkdir(parents=True, exist_ok=True)
        (out_d / "SIM_SUMMARY.json").write_text('{"ok": true}', encoding="utf-8")

    monkeypatch.setattr(as_pipe, "run_streaming", _fake_stream)
    res_ev = r_ev._execute_slot_job(
        {
            "job_id": "ev_j1",
            "session_id": "s_ev",
            "attempt_id": 2,
            "reclaims": 1,
            "kind": "python",
            "cmd": ["python", "eval.py", "--out", str(ev_dir)],
            "cwd": str(wd_ev),
            "log_path": str(log_p),
            "stage_label": "eval_test",
            "retries": 2,
            "cleanup_eval_dir": str(ev_dir),
        },
        slot_idx=0,
    )
    assert res_ev["ok"] is True and len(calls) == 2 and (ev_dir / "SIM_SUMMARY.json").is_file()
    monkeypatch.undo()

    for start_st in (0, 1):
        wd_eio = tmp_path / f"commit_eio_s{start_st}"
        wd_eio.mkdir()
        (wd_eio / "logs").mkdir()
        (wd_eio / "runs" / "s1_ckpt").mkdir(parents=True)
        orig_doc = {
            "schema_version": 4,
            "run_tag": "tag_eio",
            "work_dir": "/remote_h100/work",
            "locked_repo_git_sha": "unknown",
            "train_only_no_egl": True,
            "stage0": {"done": True, "stage0_fingerprint": "a" * 64},
            "stage1": {"done": True, "locked_planner_ckpt": "/remote_h100/work/runs/s1_ckpt", "locked_planner_weights_sha256": "b" * 64},
            "stage2": {"done": True, "stage2_fingerprint": "c" * 64},
            "stage3": {"done": False},
            "stage4": {"done": False},
            "stage5": {"done": False},
            "pending_uploads": [],
            "blocked_missing_uploads": [],
            "uploaded_manifest": {},
            "uploaded_manifest_by_target": {},
            "events": [],
        }
        st_p = wd_eio / "pipeline_state.json"
        orig_bytes = json.dumps(orig_doc, indent=2).encode("utf-8")
        st_p.write_bytes(orig_bytes)

        pr = object.__new__(as_pipe.ActionSketchH100Pipeline)
        pr.work_dir = wd_eio
        pr.logs_dir = wd_eio / "logs"
        pr.state_path = st_p
        pr.status_md_path = wd_eio / "STATUS.md"
        pr.repo_dir = REPO
        pr.is_helper = False
        pr._owns_primary_claim = False
        pr._deferred_state_disk_freeze = False
        pr._active_child_log = None
        pr._active_stage_label = ""
        pr.hf_token = None
        pr.args = SimpleNamespace(
            run_tag="tag_eio",
            strict_git_sha=0,
            rebase_work_root="",
            eval_deferred=True,
            train_only_no_egl=False,
            start_stage=start_st,
            only_stage=None,
            stop_after_stage=None,
        )
        pr._get_repo_git_sha = lambda: "unknown"
        pr._assert_still_primary = lambda: None
        pr._render_status_md = lambda: None
        pr._redact_secrets = str
        pr._signal_cluster_exit = lambda **kw: None
        pr.hf_sync = SimpleNamespace(preflight_verify=lambda *a: None)
        pr.ms = SimpleNamespace(_redact=str)
        pr.sync = SimpleNamespace(enabled=False, upload_files_detailed=lambda *a, **kw: {"ok": True, "uploaded": [], "missing": [], "failed": [], "by_target": {}})
        pr.state = pr._load_or_init_state()
        pr._write_state_if_unfrozen()
        assert st_p.read_bytes() == orig_bytes
        for si in range(6):
            setattr(pr, f"run_stage{si}", lambda: None)
        orig_awj = as_pipe.atomic_write_json
        eio_fired = {"n": 0}

        def _eio_first_commit(p, doc):
            if Path(p) == st_p and eio_fired["n"] == 0:
                eio_fired["n"] += 1
                raise OSError(5, "EIO on deferred commit")
            return orig_awj(p, doc)

        monkeypatch.setattr(as_pipe, "atomic_write_json", _eio_first_commit)
        try:
            pr._run_primary()
            raise AssertionError("expected EIO on commit")
        except OSError as exc:
            assert "EIO on deferred commit" in str(exc)
        monkeypatch.undo()
        assert st_p.read_bytes() == orig_bytes
        assert pr.state["train_only_no_egl"] is True
        assert pr._deferred_state_disk_freeze is True


def test_r34_shared_train_fail_closed_takeover_eval_lock_and_stage5_freeze(tmp_path):
    import contextlib
    import os
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    import run_pipeline as as_pipe

    wdir = tmp_path / "workers"
    wdir.mkdir()
    pr = object.__new__(as_pipe.ActionSketchH100Pipeline)
    pr.q_workers = wdir
    pr.host_tag = "node_a"
    pr.session_id = "sess_1"
    pr._primary_stale_timeout_s = 360.0

    (wdir / "w_empty.json").write_text("{}", encoding="utf-8")
    assert pr._shared_train_worker_proven_dead("w_empty") is False

    p_rem = wdir / "w_remote_stale.json"
    p_rem.write_text(
        json.dumps({"worker_node_id": "w_remote_stale", "session_id": "sess_1", "host": "node_b", "status": "running", "ts": 1.0}),
        encoding="utf-8",
    )
    os.utime(p_rem, (1.0, 1.0))
    assert pr._shared_train_worker_proven_dead("w_remote_stale") is False

    (wdir / "w_wrong_id.json").write_text(
        json.dumps({"worker_node_id": "other_id", "session_id": "sess_1", "status": "idle"}),
        encoding="utf-8",
    )
    assert pr._shared_train_worker_proven_dead("w_wrong_id") is False

    (wdir / "w_idle.json").write_text(
        json.dumps({"worker_node_id": "w_idle", "session_id": "sess_1", "status": "idle"}),
        encoding="utf-8",
    )
    assert pr._shared_train_worker_proven_dead("w_idle") is True

    (wdir / "w_other_sess.json").write_text(
        json.dumps({"worker_node_id": "w_other_sess", "session_id": "sess_0", "status": "running"}),
        encoding="utf-8",
    )
    assert pr._shared_train_worker_proven_dead("w_other_sess") is True

    direct_writes = []
    for i, ln in enumerate(PIPELINE.read_text(encoding="utf-8").splitlines(), 1):
        if "atomic_write_json(self.state_path" in ln:
            direct_writes.append((i, ln.strip()))
    assert len(direct_writes) == 6, f"Unexpected direct state_path writes: {direct_writes}"

    wd_ev = tmp_path / "lock_order"
    ev_dir = wd_ev / "eval_out"
    log_p = wd_ev / "eval.log"
    wd_ev.mkdir()
    r_ev = object.__new__(as_pipe.ActionSketchH100Pipeline)
    r_ev.work_dir = wd_ev
    r_ev.repo_dir = REPO
    r_ev.archive_dir = wd_ev / "archive"
    r_ev.archive_dir.mkdir()
    r_ev.q_claimed = wd_ev / "claimed"
    r_ev.q_claimed.mkdir()
    r_ev.gpu_slots = [[0]]
    r_ev.slot_size = 1
    r_ev.host_tag = "h_ev"
    r_ev.worker_node_id = "w_ev"
    r_ev.session_id = "s_ev"
    r_ev._cluster_hb_interval_s = 1.0
    r_ev._stale_claim_timeout_s = 60.0
    r_ev._primary_lease_lost = __import__("threading").Event()
    r_ev._active_child_procs_lock = __import__("threading").Lock()
    r_ev._active_child_procs = set()
    r_ev._base_env = lambda **kw: {}
    r_ev._redact_secrets = str
    lock_events = []

    @contextlib.contextmanager
    def _spy_takeover(exclusive=True):
        lock_events.append(("takeover", exclusive))
        yield

    @contextlib.contextmanager
    def _spy_commit(job_id):
        lock_events.append(("commit", job_id))
        yield

    r_ev._primary_takeover_flock = _spy_takeover
    r_ev._job_commit_flock = _spy_commit
    orig_rs = as_pipe.run_streaming

    def _ok_stream(cmd, **kw):
        out_d = Path(cmd[cmd.index("--out") + 1])
        out_d.mkdir(parents=True, exist_ok=True)
        (out_d / "SIM_SUMMARY.json").write_text('{"ok": true}', encoding="utf-8")

    as_pipe.run_streaming = _ok_stream
    try:
        res = r_ev._execute_slot_job(
            {
                "job_id": "ev_lock_j",
                "session_id": "s_ev",
                "attempt_id": 2,
                "reclaims": 1,
                "kind": "python",
                "cmd": ["python", "eval.py", "--out", str(ev_dir)],
                "cwd": str(wd_ev),
                "log_path": str(log_p),
                "stage_label": "eval_test",
                "retries": 1,
                "cleanup_eval_dir": str(ev_dir),
            },
            slot_idx=0,
        )
    finally:
        as_pipe.run_streaming = orig_rs
    assert res["ok"] is True
    assert lock_events == [("takeover", False), ("commit", "ev_lock_j")]
