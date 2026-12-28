from concurrent.futures import ThreadPoolExecutor
import errno
from pathlib import Path
import re
import shutil
from threading import Event

import pytest

from actionsketch import ckpt_io


@pytest.fixture
def paths(tmp_path, monkeypatch):
    nas = tmp_path / "nas"
    nas.mkdir()
    source = nas / "weights.pt"
    source.write_bytes(b"weights")
    cache = tmp_path / "cache"
    monkeypatch.setenv("ACTIONSKETCH_NAS_PREFIXES", str(nas))
    monkeypatch.setenv("ACTIONSKETCH_LOCAL_CKPT_DIR", str(cache))
    monkeypatch.setenv("ACTIONSKETCH_LOCAL_CKPT_MAX_GB", "1")
    monkeypatch.setenv("ACTIONSKETCH_STAGE_CKPT", "auto")
    monkeypatch.setenv("ACTIONSKETCH_REQUIRE_NASTK", "0")
    monkeypatch.setenv("ACTIONSKETCH_PREFER_MOUNT", "0")
    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: None)
    usage = shutil.disk_usage(tmp_path)._replace(free=8 << 30)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage)
    return source.resolve(), cache


def test_auto_skips_oversized_source_before_opening_cache(paths, monkeypatch):
    source, cache = paths
    monkeypatch.setenv("ACTIONSKETCH_LOCAL_CKPT_MAX_GB", str(6 / (1 << 30)))
    monkeypatch.setattr(shutil, "disk_usage", lambda path: pytest.fail("Cache inspected for oversized source"))

    assert ckpt_io.stage_ckpt_for_load(source) == source
    assert source.read_bytes() == b"weights"
    assert not cache.exists()


def test_auto_enforces_total_cap_without_evicting_pinned_entry(paths, monkeypatch):
    source, cache = paths
    monkeypatch.setenv("ACTIONSKETCH_LOCAL_CKPT_MAX_GB", str(10 / (1 << 30)))
    monkeypatch.setattr(ckpt_io, "DEFAULT_EVICT_GRACE_S", 0)
    staged = ckpt_io.stage_ckpt_for_load(source)
    other = source.with_name("other.pt")
    other.write_bytes(b"other")

    assert staged != source
    assert ckpt_io.stage_ckpt_for_load(other) == other
    assert staged.read_bytes() == b"weights"
    assert list((cache / "entries").iterdir()) == [staged.parent]
    assert len(list((cache / "meta").glob("*.in_use.*"))) == 1


@pytest.mark.parametrize("mode", ["auto", "require", "always", "force"])
def test_insufficient_space_only_reads_source_in_auto(paths, monkeypatch, mode):
    source, cache = paths
    usage = shutil.disk_usage(source.parent)._replace(free=1 << 30)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage)
    monkeypatch.setattr(shutil, "copy2", lambda *args: pytest.fail("Copy started before capacity check"))

    if mode == "auto":
        assert ckpt_io.stage_ckpt_for_load(source) == source
    else:
        if mode == "require":
            monkeypatch.setenv("ACTIONSKETCH_REQUIRE_NASTK", "1")
        if mode == "always":
            monkeypatch.setenv("ACTIONSKETCH_STAGE_CKPT", "always")
        with pytest.raises(ckpt_io.CkptStageError, match="Insufficient local disk space"):
            ckpt_io.stage_ckpt_for_load(source, force=mode == "force")
    assert not list((cache / "entries").iterdir())


@pytest.mark.parametrize("error", [errno.ENOSPC, errno.EDQUOT])
@pytest.mark.parametrize("force", [False, True])
def test_cache_copy_capacity_error_cleans_partial_files(paths, monkeypatch, error, force):
    source, cache = paths

    def fail_copy(src, dest):
        Path(dest).write_bytes(b"partial")
        raise OSError(error, "cache write failed", dest)

    monkeypatch.setattr(shutil, "copy2", fail_copy)
    if force:
        with pytest.raises(ckpt_io.CkptStageError, match="cache write failed"):
            ckpt_io.stage_ckpt_for_load(source, force=True)
    else:
        assert ckpt_io.stage_ckpt_for_load(source) == source
    assert source.read_bytes() == b"weights"
    assert not list((cache / "entries").iterdir())
    assert not list((cache / "meta").iterdir())


def test_metadata_capacity_error_cleans_partial_ready_file(paths, monkeypatch):
    source, cache = paths
    write_text = Path.write_text

    def fail_ready(path, *args, **kwargs):
        if path.name.startswith(".nastk_tmp_ready_"):
            write_text(path, "partial", encoding="utf-8")
            raise OSError(errno.ENOSPC, "ready write failed", str(path))
        return write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_ready)
    assert ckpt_io.stage_ckpt_for_load(source) == source
    assert not list((cache / "entries").iterdir())
    assert not list((cache / "meta").iterdir())


@pytest.mark.parametrize("force", [False, True])
def test_nastk_capacity_error_is_not_retried(paths, monkeypatch, force):
    source, cache = paths
    calls = []

    def fail_nastk(cmd, timeout_s):
        calls.append(cmd)
        target = Path(cmd[-1]) / source.name
        target.write_bytes(b"partial")
        raise OSError(errno.ENOSPC, "cache write failed", str(target))

    monkeypatch.setattr(ckpt_io, "resolve_nastk_bin", lambda: "nastk")
    monkeypatch.setattr(ckpt_io, "run_nastk_copy", fail_nastk)
    if force:
        with pytest.raises(ckpt_io.CkptStageError, match="cache write failed") as failure:
            ckpt_io.stage_ckpt_for_load(source, force=True)
        assert failure.value.__cause__.errno == errno.ENOSPC
    else:
        assert ckpt_io.stage_ckpt_for_load(source) == source
    assert len(calls) == 1
    assert calls[0][:3] == ["nastk", "cp", str(source)]
    assert not list((cache / "entries").iterdir())
    assert not list((cache / "meta").iterdir())


@pytest.mark.parametrize("error", [OSError(errno.EIO, "checkpoint read failure"), FileNotFoundError("missing payload")])
def test_auto_propagates_noncapacity_source_failures(paths, monkeypatch, error):
    source, cache = paths

    def fail_copy(*args):
        raise error

    monkeypatch.setattr(shutil, "copy2", fail_copy)
    monkeypatch.setattr(ckpt_io.time, "sleep", lambda _: None)
    with pytest.raises((ckpt_io.CkptStageError, FileNotFoundError), match=re.escape(str(error))):
        ckpt_io.stage_ckpt_for_load(source)
    assert not list((cache / "entries").iterdir())


@pytest.mark.parametrize(("cap", "other_is_staged"), [(10, False), (12, True)])
def test_concurrent_stage_checks_reservations_without_waiting_for_copy(paths, monkeypatch, cap, other_is_staged):
    source, cache = paths
    other = source.with_name("other.pt")
    other.write_bytes(b"other")
    monkeypatch.setenv("ACTIONSKETCH_LOCAL_CKPT_MAX_GB", str(cap / (1 << 30)))
    copying = Event()
    finish = Event()
    real_copy = ckpt_io._copy_one_file

    def slow_copy(src, *args):
        if src == source:
            copying.set()
            assert finish.wait(10)
        return real_copy(src, *args)

    monkeypatch.setattr(ckpt_io, "_copy_one_file", slow_copy)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(ckpt_io.stage_ckpt_for_load, source)
        try:
            assert copying.wait(10)
            second = workers.submit(ckpt_io.stage_ckpt_for_load, other)
            second_path = second.result(timeout=5)
            assert (second_path != other) == other_is_staged
        finally:
            finish.set()
        first_path = first.result(timeout=5)
    assert first_path != source
    assert first_path.read_bytes() == b"weights"
    assert second_path.read_bytes() == b"other"
    assert not list((cache / "meta").glob("*.reserved"))


def test_auto_replaces_recent_unpinned_entry_at_cap(paths, monkeypatch):
    source, cache = paths
    monkeypatch.setenv("ACTIONSKETCH_LOCAL_CKPT_MAX_GB", str(10 / (1 << 30)))
    staged = ckpt_io.stage_ckpt_for_load(source)
    assert staged != source
    other = source.with_name("other.pt")
    other.write_bytes(b"other")
    monkeypatch.setattr(ckpt_io, "_pid_is_alive", lambda pid: False)

    replacement = ckpt_io.stage_ckpt_for_load(other)

    assert replacement != other
    assert replacement.read_bytes() == b"other"
    assert not staged.exists()
    assert list((cache / "entries").iterdir()) == [replacement.parent]


def test_stale_stage_is_reclaimed_without_removing_backup(paths, monkeypatch):
    source, cache = paths
    monkeypatch.setenv("ACTIONSKETCH_LOCAL_CKPT_MAX_GB", str(10 / (1 << 30)))
    key = "0123456789abcdef0123"
    temporary = cache / "entries" / f".stage_tmp_{key}_12345_abcdef12"
    backup = cache / "entries" / f".stage_old_{key}_12345_abcdef12"
    reservation = cache / "meta" / f"{key}.reserved"
    temporary.mkdir(parents=True)
    backup.mkdir()
    reservation.parent.mkdir()
    (temporary / "partial").write_bytes(b"partial")
    (backup / "backup").write_bytes(b"ok")
    reservation.write_text("2 7", encoding="ascii")

    with ckpt_io._key_lock(cache / ".locks" / f"{key}.lock"):
        assert ckpt_io.stage_ckpt_for_load(source) == source
        assert temporary.is_dir()
        assert reservation.is_file()

    staged = ckpt_io.stage_ckpt_for_load(source)
    assert staged != source
    assert not reservation.exists()
    assert not temporary.exists()
    assert (backup / "backup").read_bytes() == b"ok"
