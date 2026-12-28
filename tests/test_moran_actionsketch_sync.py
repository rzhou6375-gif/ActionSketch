from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from actionsketch import calvin_dataset, ckpt_io, schema
from baselines.ref_baselines import nastk

ROOT = Path(__file__).resolve().parents[1]


def test_actionsketch_ckpt_io_parallel_safetensors_and_gitattributes(tmp_path, monkeypatch):
    nas = tmp_path / "nas_model"
    nas.mkdir()
    for name in ("part1.safetensors", "part2.safetensors"):
        (nas / name).write_bytes(name.encode())
    (nas / ".gitattributes").write_text("*.safetensors filter=lfs\n", encoding="utf-8")
    (nas / "config.json").write_text("{}", encoding="utf-8")
    cache = tmp_path / "local_cache"
    monkeypatch.setenv("ACTIONSKETCH_NAS_PREFIXES", str(nas))
    monkeypatch.setenv("ACTIONSKETCH_LOCAL_CKPT_DIR", str(cache))
    monkeypatch.setenv("ACTIONSKETCH_STAGE_CKPT", "auto")
    monkeypatch.delenv("ACTIONSKETCH_REQUIRE_NASTK", raising=False)
    monkeypatch.delenv("ACTIONSKETCH_PREFER_MOUNT", raising=False)

    started = []
    both = threading.Barrier(2, timeout=5)

    def copy(args, timeout_s, stop=None):
        src = Path(args[2])
        started.append(src.name)
        both.wait()
        (Path(args[3]) / src.name).write_bytes(src.read_bytes())
        return 0

    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: "nastk")
    monkeypatch.setattr(ckpt_io, "run_nastk_copy", copy)

    local = ckpt_io.stage_ckpt_for_load(nas)
    assert (local / "part1.safetensors").read_bytes() == b"part1.safetensors"
    assert (local / "part2.safetensors").read_bytes() == b"part2.safetensors"
    assert (local / ".gitattributes").read_text(encoding="utf-8").startswith("*.safetensors")
    assert sorted(started) == ["part1.safetensors", "part2.safetensors"]


def test_actionsketch_ckpt_io_falls_back_to_mount_when_nastk_fails(tmp_path, monkeypatch):
    nas = tmp_path / "nas_model"
    nas.mkdir()
    (nas / "part1.safetensors").write_bytes(b"payload-one")
    (nas / "part2.safetensors").write_bytes(b"payload-two")
    cache = tmp_path / "local_cache"
    monkeypatch.setenv("ACTIONSKETCH_NAS_PREFIXES", str(nas))
    monkeypatch.setenv("ACTIONSKETCH_LOCAL_CKPT_DIR", str(cache))
    monkeypatch.setenv("ACTIONSKETCH_STAGE_CKPT", "auto")
    monkeypatch.setenv("ACTIONSKETCH_REQUIRE_NASTK", "0")
    monkeypatch.delenv("ACTIONSKETCH_PREFER_MOUNT", raising=False)

    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: "nastk")
    monkeypatch.setattr(ckpt_io, "run_nastk_copy", lambda *_a, **_k: 1)

    local = ckpt_io.stage_ckpt_for_load(nas)
    assert (local / "part1.safetensors").read_bytes() == b"payload-one"
    assert (local / "part2.safetensors").read_bytes() == b"payload-two"


def test_actionsketch_ckpt_io_parallel_worker_aborts_sibling_and_surfaces_real_error(tmp_path, monkeypatch):
    nas = tmp_path / "nas_model"
    nas.mkdir()
    (nas / "a.safetensors").write_bytes(b"aaa")
    (nas / "b.safetensors").write_bytes(b"bbb")
    cache = tmp_path / "local_cache"
    monkeypatch.setenv("ACTIONSKETCH_NAS_PREFIXES", str(nas))
    monkeypatch.setenv("ACTIONSKETCH_LOCAL_CKPT_DIR", str(cache))
    monkeypatch.setenv("ACTIONSKETCH_STAGE_CKPT", "auto")
    monkeypatch.setenv("ACTIONSKETCH_REQUIRE_NASTK", "1")

    sibling_aborted = threading.Event()
    started = threading.Barrier(2, timeout=5)

    def copy(args, timeout_s, stop=None):
        name = Path(args[2]).name
        started.wait()
        if name == "a.safetensors":
            raise ckpt_io.CkptStageError("boom")
        assert stop is not None and stop.wait(5.0)
        sibling_aborted.set()
        raise InterruptedError("cancelled")

    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: "nastk")
    monkeypatch.setattr(ckpt_io, "run_nastk_copy", copy)
    monkeypatch.setattr(ckpt_io, "_BASE_RUN_NASTK_COPY", copy)
    with pytest.raises(ckpt_io.CkptStageError, match="boom"):
        ckpt_io.stage_ckpt_for_load(nas)
    assert sibling_aborted.is_set()


def test_actionsketch_schema_swanlab_retries_async_and_tmp_fallback(tmp_path, monkeypatch, capsys):
    calls = []

    class FakeRun:
        def log(self, payload, step=None):
            pass

        def finish(self):
            pass

    def flaky_init(**kw):
        calls.append(dict(kw))
        if kw.get("mode") == "online" and len(calls) < 2:
            raise TimeoutError("HTTP 522 transient")
        return FakeRun()

    fake_sl = SimpleNamespace(
        __file__="/fake/swanlab/__init__.py",
        login=lambda **kw: None,
        init=flaky_init,
        get_run=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "swanlab", fake_sl)
    monkeypatch.setenv("SWANLAB_API_KEY", "sl_key_secret_999")
    monkeypatch.delenv("SWANLAB_MODE", raising=False)
    monkeypatch.setenv("SWANLAB_ASYNC", "1")
    monkeypatch.setenv("SWANLAB_LOG_DIR", str(tmp_path / "swanlog"))
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    from baselines.scripts.async_tracking import AsyncTracker

    logger = schema.OptionalWandbLogger(enabled=True, project="ActionSketch", run_name="af_v3_ep3", save_dir=tmp_path)
    assert isinstance(logger, AsyncTracker)
    logger.finish()
    assert [c["mode"] for c in calls] == ["online", "online"]
    assert calls[0]["id"] == calls[1]["id"]
    assert calls[0]["log_dir"] == str(tmp_path / "swanlog" / f"af_v3_ep3_{os.getpid()}")
    out = capsys.readouterr().out
    assert "state=initialized requested_mode=online" in out
    assert "sl_key_secret_999" not in out


def test_calvin_prefetch_default_is_8(monkeypatch):
    monkeypatch.delenv("ACTIONSKETCH_PREFETCH_FACTOR", raising=False)
    base = SimpleNamespace(
        train_window_indices=np.arange(16, dtype=np.int64),
        holdout_window_indices=np.array([], dtype=np.int64),
        win_cache_row_idx=np.arange(16, dtype=np.int64),
    )
    store = SimpleNamespace(base=base)
    loader = calvin_dataset.PrefetchedCalvinV8Loader(store, split="full", batch_size=4)
    assert loader.prefetch == 8
    monkeypatch.setenv("ACTIONSKETCH_PREFETCH_FACTOR", "12")
    loader2 = calvin_dataset.PrefetchedCalvinV8Loader(store, split="full", batch_size=4)
    assert loader2.prefetch == 12


def test_d791e506_predecessor_af_source_sha_is_accepted():
    assert len(schema.FROZEN_PREDECESSOR_V31_SOURCE_SHAS_V8) >= 2
    assert schema.is_accepted_completed_af_source_sha256_v8(
        schema.FROZEN_PREDECESSOR_V31_SOURCE_SHAS_V8[1], ROOT / "scripts"
    )


def test_actionsketch_nastk_tracks_hidden_temp_file_progress(tmp_path):
    stage = tmp_path / ".nastk_tmp_test"
    stage.mkdir()
    script = tmp_path / "copy_temp.py"
    script.write_text(
        "import os, pathlib, sys, time\n"
        "tmp = pathlib.Path(sys.argv[2]) / '.hidden.tmp'\n"
        "with tmp.open('wb', buffering=0) as out:\n"
        "    for _ in range(10):\n"
        "        out.write(b'q' * 16)\n"
        "        time.sleep(0.18)\n"
        "os.replace(tmp, pathlib.Path(sys.argv[2]) / sys.argv[1])\n",
        encoding="utf-8",
    )
    assert nastk.run_nastk_copy([sys.executable, str(script), "shard.safetensors", str(stage)], 1.2) == 0
    assert (stage / "shard.safetensors").read_bytes() == b"q" * 160


def test_resume_fresh_work_dir_autodetects_tag_and_data_dir(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copyfile(ROOT / "scripts/train_all.sh", scripts / "train_all.sh")
    real = (ROOT / "scripts/run_pipeline.sh").read_text(encoding="utf-8")
    short = real[: real.index('mkdir -p "${WORK_ROOT}/logs"')]
    short += '\nprintf "RES=%s|%s|%s\\n" "$RUN_TAG" "$_BASE_DATA_DIR" "$STRICT_GIT_SHA"\n'
    (scripts / "run_pipeline.sh").write_bytes(short.encode("utf-8"))

    orig_data = tmp_path / "work_h100" / "baselines_data"
    orig_data.mkdir(parents=True)
    fresh_work = tmp_path / "work_h100_w8p8_retry1"
    (fresh_work / ".fresh-layout").mkdir(parents=True)
    (fresh_work / "baselines_data").mkdir(parents=True)
    contract_p = fresh_work / "baselines_work" / "w8p8_retry1" / "contract.json"
    contract_p.parent.mkdir(parents=True)
    contract_p.write_text(json.dumps({"data_dir": orig_data.as_posix()}), encoding="utf-8")

    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() in ("PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP")
    }
    env.update(
        WORK_ROOT=fresh_work.as_posix(),
        PYTHON_BIN=Path(sys.executable).as_posix(),
    )
    bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe") if os.name == "nt" else "bash"
    res = subprocess.run(
        [bash, (scripts / "train_all.sh").as_posix(), "global"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert res.stdout.strip().splitlines()[-1] == f"RES=w8p8_retry1|{orig_data.as_posix()}|0"


def test_resume_global_restores_gpu_count_when_setup_env_clamps_to_1(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    build = tmp_path / "build"
    build.mkdir()
    (build / "setup_env.sh").write_text(
        '#!/usr/bin/env bash\nexport VISIBLE_GPU_COUNT=""\nexport NPROC_PER_NODE=1\nexport NUM_PROCESS=2\n',
        encoding="utf-8",
    )
    shutil.copyfile(ROOT / "scripts/train_all.sh", scripts / "train_all.sh")
    real = (ROOT / "scripts/run_pipeline.sh").read_text(encoding="utf-8")
    cut = real.index('RESOLVED_NASTK=""')
    mock_py = tmp_path / "mock_python"
    mock_py.write_text('#!/usr/bin/env bash\necho 8\n', encoding="utf-8")
    mock_py.chmod(0o755)
    body = real[:cut] + '\nprintf "GPUS=%s|%s|%s\\n" "$NUM_GPUS" "${NPROC_PER_NODE:-}" "${NUM_PROCESS:-}"\n'
    body = body.replace('baselines_venvs_ready() {', 'baselines_venvs_ready() { return 0; }\n_orig_bvr() {')
    body = body.replace('command -v nvidia-smi', 'false')
    (scripts / "run_pipeline.sh").write_bytes(body.encode("utf-8"))

    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() in ("PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP")
    }
    env.update(
        WORK_ROOT=(tmp_path / "work").as_posix(),
        ARNOLD_WORKER_NUM="2",
        PYTHON_BIN=mock_py.as_posix(),
    )
    bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe") if os.name == "nt" else "bash"
    res = subprocess.run(
        [bash, (scripts / "train_all.sh").as_posix(), "global"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert res.stdout.strip().splitlines()[-1] == "GPUS=8|8|16"
