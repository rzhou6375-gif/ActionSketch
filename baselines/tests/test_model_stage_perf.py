import json
import os
from pathlib import Path
from threading import Barrier, Lock

import pytest

from ref_baselines import ckpt_io


@pytest.fixture
def resume(tmp_path, monkeypatch):
    nas = tmp_path / "nas-private"
    source = nas / ".resume-2000"
    source.mkdir(parents=True)
    (source / "first.pt").write_bytes(b"first shard")
    (source / "second.pt").write_bytes(b"second shard")
    (source / "resume_meta.json").write_text('{"slot_format_version": 1}', encoding="utf-8")
    cache = tmp_path / "local-private"
    monkeypatch.setenv("AS_BASELINE_LOCAL_CKPT_DIR", str(cache))
    monkeypatch.setenv("AS_BASELINE_STAGE_CKPT", "auto")
    monkeypatch.setenv("AS_BASELINE_NAS_PREFIXES", str(nas))
    monkeypatch.delenv("AS_BASELINE_REQUIRE_NASTK", raising=False)
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: None)
    return source, cache


def _ready_path(cache, staged):
    return cache / "meta" / f"{staged.name.rsplit('_', 1)[1]}.ready.json"


def test_prepared_resume_pins_existing_snapshot_without_stage_or_allocation(resume, monkeypatch):
    source, cache = resume
    staged = ckpt_io.stage_ckpt_for_load(source)
    ready_path = _ready_path(cache, staged)
    assert "staged_files" not in json.loads(ready_path.read_text(encoding="utf-8"))
    (staged / "first.pt").write_bytes(b"wrong shard")
    with pytest.raises(ckpt_io.CkptStageError, match="active checkpoint"):
        ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)
    assert ckpt_io.unpin_ckpt_for_pid(staged)
    assert ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False) == staged
    assert (staged / "first.pt").read_bytes() == (source / "first.pt").read_bytes()
    assert len(json.loads(ready_path.read_text(encoding="utf-8"))["staged_files"]) == 3

    def unexpected(*args, **kwargs):
        pytest.fail("Prepared resume reopened NAS or entered the allocation path")

    monkeypatch.setattr(ckpt_io, "_collect_files", unexpected)
    monkeypatch.setattr(ckpt_io, "_pin_cache_hit", unexpected)
    def only_cache_root(path):
        assert Path(path) == cache
        return False

    monkeypatch.setattr(ckpt_io, "is_nas_path", only_cache_root)
    assert ckpt_io.pin_prepared_resume(source, staged, owner_pid=os.getpid()) == staged


def test_prepared_resume_requires_live_owner_and_matching_source(resume):
    source, _ = resume
    staged = ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)
    with pytest.raises(ckpt_io.CkptStageError, match="source"):
        ckpt_io.pin_prepared_resume(source.with_name(".resume-other"), staged, owner_pid=os.getpid())
    assert ckpt_io.unpin_ckpt_for_pid(staged)
    with pytest.raises(ckpt_io.CkptStageError, match="owner pin"):
        ckpt_io.pin_prepared_resume(source, staged, owner_pid=os.getpid())


def test_prepared_resume_rejects_same_size_local_replacement(resume):
    source, _ = resume
    staged = ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)
    victim = staged / "first.pt"
    changed = victim.with_name("modified.pt")
    changed.write_bytes(b"other shard")
    assert changed.stat().st_size == victim.stat().st_size
    os.replace(changed, victim)
    with pytest.raises(ckpt_io.CkptStageError, match="snapshot"):
        ckpt_io.pin_prepared_resume(source, staged, owner_pid=os.getpid())
    with pytest.raises(ckpt_io.CkptStageError, match="active checkpoint"):
        ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)
    assert ckpt_io.unpin_ckpt_for_pid(staged)
    assert ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False) == staged
    assert victim.read_bytes() == (source / "first.pt").read_bytes()


def test_strict_staging_preserves_default_fallback_but_never_uses_it(resume, monkeypatch):
    source, _ = resume

    def fail(*args, **kwargs):
        raise ckpt_io.CkptStageError("injected staging failure")

    with monkeypatch.context() as scope:
        scope.setattr(ckpt_io, "_stage", fail)
        assert ckpt_io.stage_ckpt_for_load(source) == source
        with pytest.raises(ckpt_io.CkptStageError, match="injected"):
            ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)
    monkeypatch.setenv("AS_BASELINE_STAGE_CKPT", "off")
    with pytest.raises(ckpt_io.CkptStageError, match="direct NAS"):
        ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)


def test_resume_copy_workers_are_bounded_and_do_not_reread_nas(resume, monkeypatch, capsys):
    source, _ = resume
    monkeypatch.setenv("AS_BASELINE_RESUME_STAGE_COPY_WORKERS", "2")
    copied = []
    active = set()
    peak = 0
    guard = Lock()
    both = Barrier(2, timeout=5)

    def copy(src, dst, signature, nastk_bin):
        nonlocal peak
        with guard:
            copied.append(src.name)
            active.add(src.name)
            peak = max(peak, len(active))
        if src.suffix == ".pt":
            both.wait()
        dst.write_bytes(src.read_bytes())
        with guard:
            active.remove(src.name)
        return "test copy"

    def unexpected_hash(path):
        pytest.fail(f"Fresh legacy resume performed extra SHA pass for {Path(path).name}")

    monkeypatch.setattr(ckpt_io, "_copy_one_file", copy)
    monkeypatch.setattr(ckpt_io, "_checkpoint_file_sha256", unexpected_hash)
    staged = ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=False)
    assert sorted(copied) == ["first.pt", "resume_meta.json", "second.pt"]
    assert peak == 2
    assert (staged / "second.pt").read_bytes() == (source / "second.pt").read_bytes()
    progress = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[CKPT_STAGE][PROGRESS]")]
    assert len(progress) >= 6
    assert all("private" not in line for line in progress)
