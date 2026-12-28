import json
import os
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from ref_baselines import ckpt_io
from scripts import run_pipeline


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    nas.mkdir()
    source = nas / "model.pt"
    source.write_bytes(b"original")
    monkeypatch.setenv("AS_BASELINE_LOCAL_CKPT_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("AS_BASELINE_NAS_PREFIXES", str(nas))
    monkeypatch.setenv("AS_BASELINE_STAGE_CKPT", "auto")
    for name in ("AS_BASELINE_REQUIRE_NASTK", "AS_BASELINE_PREPARED_INPUTS", "AS_BASELINE_DIRECT_INPUTS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: None)
    return source


def test_prepared_file_uses_only_local_staging_and_preserves_ordinary_pin(inputs, monkeypatch):
    with ckpt_io.launch_checkpoint_pin():
        local = ckpt_io.stage_ckpt_for_load(inputs)
    monkeypatch.setenv("AS_BASELINE_PREPARED_INPUTS", json.dumps({str(inputs): str(local)}))
    monkeypatch.setattr(ckpt_io, "_collect_files", lambda *_: pytest.fail("re-enumerated source files"))
    monkeypatch.setattr(ckpt_io, "_copy_one_file", lambda *_: pytest.fail("copied twice"))
    monkeypatch.chdir(inputs.parent)
    assert ckpt_io.stage_ckpt_for_load(inputs.name) == local
    assert ckpt_io.unpin_ckpt_for_pid(local)
    stopped = Event()
    stopped.set()
    with pytest.raises(InterruptedError):
        ckpt_io.stage_ckpt_for_load(inputs, stop=stopped)


@pytest.mark.parametrize("bad", ["invalid", "list", "missing", "unrelated", "changed", "null", "truncated", "loop"])
def test_bad_or_stale_mappings_do_not_redirect_loads(inputs, monkeypatch, tmp_path, bad):
    with ckpt_io.launch_checkpoint_pin():
        local = ckpt_io.stage_ckpt_for_load(inputs)
    if bad == "changed":
        replacement = inputs.with_suffix(".new")
        replacement.write_bytes(b"replaced")
        os.replace(replacement, inputs)
    elif bad == "truncated":
        local.write_bytes(b"x")
    elif bad == "unrelated":
        other = inputs.parent / "other" / inputs.name
        other.parent.mkdir()
        other.write_bytes(b"not-mine")
        local = ckpt_io.stage_ckpt_for_load(other)
    elif bad == "loop":
        local = tmp_path / "loop.pt"
        resolve = Path.resolve

        def resolve_or_loop(self, *args, **kwargs):
            if self == local:
                raise RuntimeError("Symlink loop")
            return resolve(self, *args, **kwargs)

        monkeypatch.setattr(Path, "resolve", resolve_or_loop)
    elif bad == "missing":
        local = tmp_path / "missing.pt"
    values = {"invalid": "{", "list": "[]", "null": json.dumps({str(inputs): None})}
    monkeypatch.setenv("AS_BASELINE_PREPARED_INPUTS", values.get(bad, json.dumps({str(inputs): str(local)})))
    records = []
    stage = ckpt_io._stage

    def observed(path, **kwargs):
        records.append(path)
        return stage(path, **kwargs)

    monkeypatch.setattr(ckpt_io, "_stage", observed)
    assert ckpt_io.stage_ckpt_for_load(inputs).read_bytes() == inputs.read_bytes()
    assert records == [inputs]


def test_direct_input_cannot_override_strict_or_forced_load(inputs, monkeypatch):
    monkeypatch.setenv("AS_BASELINE_DIRECT_INPUTS", json.dumps([str(inputs)]))
    assert ckpt_io.stage_ckpt_for_load(inputs) == inputs
    local = ckpt_io.stage_ckpt_for_load(inputs, force=True)
    assert local != inputs and ckpt_io.stage_ckpt_for_load(inputs, allow_direct_fallback=False) == local
    monkeypatch.setenv("AS_BASELINE_PREPARED_INPUTS", json.dumps({str(inputs): str(local)}))
    monkeypatch.setenv("AS_BASELINE_REQUIRE_NASTK", "1")
    with pytest.raises(ckpt_io.CkptStageError):
        ckpt_io.stage_ckpt_for_load(inputs)


def test_model_setup_selection_and_shell_defaults(monkeypatch):
    args = SimpleNamespace(smoke=False)
    q = SimpleNamespace(env={"AS_BASELINE_BASE_VLM": "model"})
    monkeypatch.setenv("AS_BASELINE_STAGE_CKPT", "auto")
    assert not run_pipeline._stage_slow_models(args, q, False)
    q.env["AS_BASELINE_VLACT_CKPT"] = "weights"
    assert run_pipeline._stage_slow_models(args, q, False)
    assert not run_pipeline._stage_slow_models(SimpleNamespace(smoke=True), q, False)
    monkeypatch.setenv("AS_BASELINE_STAGE_CKPT", "0")
    assert not run_pipeline._stage_slow_models(args, q, False)
    assert run_pipeline._stage_slow_models(args, q, True)
    shell = Path(run_pipeline.__file__).with_suffix(".sh").read_text(encoding="utf-8")
    assert 'export AS_BASELINE_STAGE_CKPT="${AS_BASELINE_STAGE_CKPT:-auto}"' in shell
    assert 'export AS_BASELINE_STAGE_RESUME="${AS_BASELINE_STAGE_RESUME:-0}"' in shell


def test_base_models_optional_fallback_does_not_restage(inputs, monkeypatch, tmp_path):
    qwen = inputs.parent / "qwen"
    qwen.mkdir()
    (qwen / "model.json").write_bytes(b"{}")
    env = dict(AS_BASELINE_BASE_VLM=str(qwen), AS_BASELINE_VLACT_CKPT=str(inputs))
    q = SimpleNamespace(env=env, stop=Event())
    calls = []

    def fail(src, **kwargs):
        calls.append(src)
        raise ckpt_io.CkptStageError("cache full")

    monkeypatch.setattr(ckpt_io, "_stage", fail)
    with run_pipeline._local_slow_models(q, {}, tmp_dir=tmp_path):
        monkeypatch.setenv("AS_BASELINE_DIRECT_INPUTS", q.env["AS_BASELINE_DIRECT_INPUTS"])
        for path in (qwen, inputs):
            assert ckpt_io.stage_ckpt_for_load(path) == path
        assert sorted(calls) == sorted([qwen, inputs])
    assert q.env is env and not q.stop.is_set()


def test_nastk_targets_directory_and_skips_text_metadata(inputs, monkeypatch):
    calls = []
    for suffix in (".json", ".txt", ".md", ".jinja"):
        inputs.with_suffix(suffix).write_bytes(b"meta")

    def cp(args, timeout_s, stop):
        assert args[:2] == ["nastk", "cp"]
        assert Path(args[2]).is_absolute() and Path(args[3]).is_absolute()
        assert args[3].endswith(os.sep) and Path(args[3]).is_dir()
        calls.append(Path(args[2]))
        (Path(args[3]) / inputs.name).write_bytes(inputs.read_bytes())
        return 0

    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: "nastk")
    monkeypatch.setattr(ckpt_io, "_run_nastk_copy", cp)
    staged = ckpt_io.stage_ckpt_for_load(inputs.parent, stop=Event())
    assert calls == [inputs] and staged != inputs.parent
    for path in inputs.parent.iterdir():
        assert (staged / path.name).read_bytes() == path.read_bytes()
