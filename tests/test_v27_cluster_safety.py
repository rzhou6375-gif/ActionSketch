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

