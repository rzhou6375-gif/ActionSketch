from __future__ import annotations

import atexit
import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from threading import Event
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from baselines.ref_baselines.nastk import run_nastk_copy

_BASE_RUN_NASTK_COPY = run_nastk_copy

DEFAULT_NAS_PREFIXES: Tuple[str, ...] = ("/mnt/bn/",)
DEFAULT_LOCAL_CKPT_DIR = "/tmp/actionsketch_ckpt_cache"
DEFAULT_LOCAL_CKPT_MAX_GB = 250.0
DEFAULT_NASTK_TIMEOUT_S = 1800.0
DEFAULT_LOCK_TIMEOUT_S = 3600.0
DEFAULT_EVICT_GRACE_S = 300.0
_CACHE_CAPACITY_ERRNOS = (errno.ENOSPC, errno.EDQUOT)
_INTERNAL_NAMES = frozenset({".stage_ready.json", ".last_used"})
_ACTIVE_PIN_FILES: set[Path] = set()


def _cleanup_active_pins() -> None:
    for p in list(_ACTIVE_PIN_FILES):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
    _ACTIVE_PIN_FILES.clear()


atexit.register(_cleanup_active_pins)


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
    return pid == os.getpid()


def _pin_entry_for_pid(meta_root: Path, key: str) -> None:
    tmp_p = None
    try:
        meta_root.mkdir(parents=True, exist_ok=True)
        pin_p = meta_root / f"{key}.in_use.{os.getpid()}"
        tmp_p = meta_root / f".{key}.in_use.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        tmp_p.write_text(f"{os.getpid()}\n", encoding="utf-8")
        os.replace(str(tmp_p), str(pin_p))
        _ACTIVE_PIN_FILES.add(pin_p)
    except OSError as exc:
        error_type = _CkptCapacityError if exc.errno in _CACHE_CAPACITY_ERRNOS else CkptStageError
        raise error_type(f"Failed to pin local cache entry {key}: {exc}") from exc
    finally:
        if tmp_p is not None:
            try:
                tmp_p.unlink(missing_ok=True)
            except OSError:
                pass


def _has_live_pin(meta_root: Path, key: str) -> bool:
    if not meta_root.is_dir():
        return False
    prefix = f"{key}.in_use."
    for p in meta_root.glob(f"{prefix}*"):
        suf = p.name[len(prefix) :]
        if suf.isdigit():
            pid_v = int(suf)
            if _pid_is_alive(pid_v):
                return True
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
    return False


class CkptStageError(RuntimeError):
    pass


class _CkptCapacityError(CkptStageError):
    pass


class _NastkTransferError(CkptStageError):
    pass


def _check_stop(stop) -> None:
    if stop is not None and stop.is_set():
        raise InterruptedError("Checkpoint staging cancelled")


class _CombinedStop:
    def __init__(self, primary, secondary):
        self._primary = primary
        self._secondary = secondary

    def is_set(self) -> bool:
        return (self._primary is not None and self._primary.is_set()) or self._secondary.is_set()

    def wait(self, timeout=None) -> bool:
        if self.is_set():
            return True
        if self._primary is None:
            return self._secondary.wait(timeout)
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        while True:
            if self.is_set():
                return True
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                step = min(0.05, rem)
            else:
                step = 0.05
            if self._secondary.wait(step):
                return True


def _nas_prefixes() -> Tuple[str, ...]:
    raw = os.environ.get("ACTIONSKETCH_NAS_PREFIXES", "").strip()
    override = os.environ.get("ACTIONSKETCH_OVERRIDE_DEFAULT_NAS", "0").strip() == "1"
    out: List[str] = []
    if not override:
        out.extend(DEFAULT_NAS_PREFIXES)
    if raw:
        for p in raw.split(","):
            s = p.strip()
            if not s:
                continue
            norm = os.path.normpath(s)
            if not norm.endswith(os.sep):
                norm = norm + os.sep
            if norm not in out:
                out.append(norm)
    return tuple(out) if out else DEFAULT_NAS_PREFIXES


def is_nas_path(path: Union[str, Path]) -> bool:
    try:
        real = os.path.realpath(str(Path(path).expanduser()))
    except OSError:
        real = str(Path(path).expanduser())
    real_norm = os.path.normpath(real)
    real_slash = real_norm.replace("\\", "/")
    if os.name == "nt":
        real_slash = real_slash.lower()
    for pref in _nas_prefixes():
        pref_slash = os.path.normpath(pref).replace("\\", "/").rstrip("/")
        if os.name == "nt":
            pref_slash = pref_slash.lower()
        if not pref_slash:
            continue
        if real_slash == pref_slash or real_slash.startswith(pref_slash + "/"):
            return True
    return False


def resolve_nastk_bin() -> Optional[str]:
    env_bin = os.environ.get("NASTK_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file() and os.access(str(p), os.X_OK):
            return str(p)
        found = shutil.which(env_bin)
        if found:
            return found
    found = shutil.which("nastk")
    if found:
        return found
    for cand in (
        "/usr/local/bin/nastk",
        "/usr/bin/nastk",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _local_cache_root() -> Path:
    raw = os.environ.get("ACTIONSKETCH_LOCAL_CKPT_DIR", "").strip() or DEFAULT_LOCAL_CKPT_DIR
    cand = Path(raw).expanduser()
    if cand.is_symlink():
        raise CkptStageError(f"ACTIONSKETCH_LOCAL_CKPT_DIR must not be a symlink: {cand}")
    root = cand.resolve()
    if is_nas_path(cand) or is_nas_path(root):
        raise CkptStageError(f"ACTIONSKETCH_LOCAL_CKPT_DIR must be on local disk, not NAS: {root}")
    return root


def _collect_files(src: Path) -> Tuple[bool, List[Tuple[str, Path, int, int, int, int, int]]]:
    if src.is_file():
        real_f = Path(os.path.realpath(str(src)))
        st = real_f.stat()
        return False, [(src.name, real_f, int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns))]
    if not src.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {src}")

    entries: List[Tuple[str, Path, int, int, int, int, int]] = []
    visited_dirs: set[Tuple[int, int]] = set()
    root_st = src.stat()
    visited_dirs.add((int(root_st.st_dev), int(root_st.st_ino)))

    def _on_walk_err(err: OSError) -> None:
        raise CkptStageError(f"Error scanning checkpoint directory {src}: {err}") from err

    for root_s, dirnames, filenames in os.walk(str(src), followlinks=True, onerror=_on_walk_err):
        root_p = Path(root_s)
        kept_dirs: List[str] = []
        for d in sorted(dirnames):
            if d in (".cache", "__pycache__") or d.startswith(".nastk_tmp_"):
                continue
            dp = root_p / d
            if dp.is_symlink() and not dp.exists():
                raise FileNotFoundError(f"Broken directory symlink inside checkpoint: {dp}")
            try:
                dst_st = dp.stat()
            except OSError as exc:
                raise CkptStageError(f"Cannot stat checkpoint subdirectory {dp}: {exc}") from exc
            sig = (int(dst_st.st_dev), int(dst_st.st_ino))
            if sig in visited_dirs:
                continue
            visited_dirs.add(sig)
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            if fn in _INTERNAL_NAMES or fn.startswith(".nastk_tmp_"):
                continue
            fp = root_p / fn
            if fp.is_symlink() and not fp.exists():
                raise FileNotFoundError(f"Broken file symlink inside checkpoint: {fp}")
            real_f = Path(os.path.realpath(str(fp)))
            if not real_f.is_file():
                continue
            rel = fp.relative_to(src).as_posix()
            st = real_f.stat()
            entries.append(
                (rel, real_f, int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns))
            )
    entries.sort(key=lambda x: x[0])
    return True, entries


def _lock_timeout_s() -> float:
    try:
        return max(10.0, float(os.environ.get("ACTIONSKETCH_LOCK_TIMEOUT_S", str(DEFAULT_LOCK_TIMEOUT_S))))
    except ValueError:
        return DEFAULT_LOCK_TIMEOUT_S


@contextmanager
def _key_lock(lock_path: Path, *, nonblocking: bool = False) -> Iterator[bool]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    timeout_s = _lock_timeout_s()
    import socket

    local = sys.platform.startswith("linux")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) if local else None
    marker = lock_path.with_suffix(".lockdir")
    t0 = time.monotonic()
    acquired = False
    try:
        while True:
            try:
                if sock is None:
                    marker.mkdir()
                else:
                    sock.bind(b"\0ckpt-" + hashlib.sha256(os.fsencode(lock_path.resolve())).hexdigest().encode())
                acquired = True
                break
            except OSError as exc:
                if exc.errno != (errno.EADDRINUSE if local else errno.EEXIST):
                    raise
                if nonblocking:
                    yield False
                    return
                if time.monotonic() - t0 > timeout_s:
                    raise CkptStageError(f"Timed out after {timeout_s:.0f}s waiting for local staging lock {lock_path}")
                time.sleep(0.05)
        yield True
    finally:
        if sock is not None:
            sock.close()
        elif acquired:
            marker.rmdir()


def _dir_size_bytes(p: Path) -> int:
    total = 0
    if not p.is_dir():
        return 0
    for root_s, _dirs, files in os.walk(str(p)):
        for fn in files:
            try:
                total += (Path(root_s) / fn).stat().st_size
            except OSError:
                pass
    return total


def _local_cache_max_bytes() -> int:
    raw = os.environ.get("ACTIONSKETCH_LOCAL_CKPT_MAX_GB", str(DEFAULT_LOCAL_CKPT_MAX_GB))
    try:
        return max(0, int(float(raw) * (1 << 30)))
    except (ValueError, OverflowError):
        return int(DEFAULT_LOCAL_CKPT_MAX_GB * (1 << 30))


def _active_reservations(meta_root: Path, locks_root: Path, active_key: str) -> Dict[str, Tuple[int, int]]:
    reservations = {}
    for marker in meta_root.glob("*.reserved"):
        key = marker.stem
        if not re.fullmatch(r"[0-9a-f]{20}", key):
            continue
        key_lock = nullcontext(True) if key == active_key else _key_lock(locks_root / f"{key}.lock", nonblocking=True)
        with key_lock as acquired:
            if acquired:
                marker.unlink(missing_ok=True)
                continue
            value = marker.read_text(encoding="ascii") if not marker.is_symlink() else ""
            if not re.fullmatch(r"[0-9]+ [0-9]+", value):
                raise CkptStageError(f"Invalid checkpoint cache reservation: {marker}")
            existing, incoming = map(int, value.split())
            reservations[key] = (existing, incoming)
    return reservations


def _evict_lru_if_needed(
    cache_root: Path, needed_bytes: int, active_key: str, *, hard_cap_bytes: Optional[int] = None
) -> int:
    entries_root = cache_root / "entries"
    meta_root = cache_root / "meta"
    locks_root = cache_root / ".locks"
    max_bytes = max(1 << 30, _local_cache_max_bytes()) if hard_cap_bytes is None else hard_cap_bytes
    reservations = _active_reservations(meta_root, locks_root, active_key)
    reserved_bytes = sum(incoming for _, incoming in reservations.values())
    min_free_bytes = needed_bytes + reserved_bytes + (2 << 30)
    total_cache = sum(existing for existing, _ in reservations.values()) + reserved_bytes
    active_existing = 0
    candidates: List[Tuple[float, int, str, Path, bool]] = []
    if entries_root.is_dir() and not entries_root.is_symlink():
        for entry in entries_root.iterdir():
            if entry.is_symlink() or not entry.is_dir():
                continue
            temporary = re.fullmatch(r"\.stage_(tmp|old)_([0-9a-f]{20})_[0-9]+_[0-9a-f]{8}", entry.name)
            published = re.fullmatch(r".+_([0-9a-f]{20})", entry.name)
            key = temporary[2] if temporary else (published[1] if published else None)
            if key in reservations:
                continue
            size = _dir_size_bytes(entry)
            total_cache += size
            if key == active_key:
                active_existing += size
            is_staging = temporary is not None and temporary[1] == "tmp"
            if key is None or (not is_staging and (temporary or key == active_key)):
                continue
            last_used = meta_root / f"{key}.last_used"
            try:
                mtime = (last_used if not is_staging and last_used.exists() else entry).stat().st_mtime
            except OSError:
                mtime = 0.0
            candidates.append((mtime, size, key, entry, is_staging))
        candidates.sort(key=lambda candidate: candidate[0])

    for enforce_grace in (True, False):
        for mtime, size, key, entry, is_staging in candidates:
            if not entry.exists() or (enforce_grace and not is_staging and time.time() - mtime < DEFAULT_EVICT_GRACE_S):
                continue
            free_bytes = shutil.disk_usage(cache_root).free
            cap_satisfied = total_cache + needed_bytes <= max_bytes or (not enforce_grace and hard_cap_bytes is None)
            if free_bytes >= min_free_bytes and cap_satisfied:
                break
            key_lock = nullcontext(True) if key == active_key else _key_lock(locks_root / f"{key}.lock", nonblocking=True)
            with key_lock as acquired:
                if not acquired or entry.is_symlink() or _has_live_pin(meta_root, key):
                    continue
                last_used = meta_root / f"{key}.last_used"
                if enforce_grace and not is_staging:
                    try:
                        mtime = (last_used if last_used.exists() else entry).stat().st_mtime
                    except OSError:
                        mtime = 0.0
                    if time.time() - mtime < DEFAULT_EVICT_GRACE_S:
                        continue
                try:
                    shutil.rmtree(entry)
                except OSError:
                    continue
                if not entry.exists():
                    if not is_staging:
                        (meta_root / f"{key}.ready.json").unlink(missing_ok=True)
                        last_used.unlink(missing_ok=True)
                    total_cache -= size
                    if key == active_key:
                        active_existing -= size

    if hard_cap_bytes is not None and total_cache + needed_bytes > hard_cap_bytes:
        raise _CkptCapacityError(
            f"Local checkpoint cache limit under {cache_root}: "
            f"used={total_cache} bytes, checkpoint={needed_bytes} bytes, limit={hard_cap_bytes} bytes"
        )
    if needed_bytes > 0:
        free_after = shutil.disk_usage(cache_root).free
        required_bytes = needed_bytes + reserved_bytes + (1 << 30)
        if free_after < required_bytes:
            raise _CkptCapacityError(
                f"Insufficient local disk space under {cache_root}: free={free_after / (1 << 30):.2f} GiB, "
                f"need>={required_bytes / (1 << 30):.2f} GiB (checkpoint={needed_bytes / (1 << 30):.2f} GiB; "
                "override target via ACTIONSKETCH_LOCAL_CKPT_DIR)."
            )
    return active_existing


@contextmanager
def _reserve_cache_capacity(
    cache_root: Path, key: str, needed_bytes: int, hard_cap_bytes: Optional[int]
) -> Iterator[None]:
    allocation_lock = cache_root / ".locks" / "allocation.lock"
    reservation = cache_root / "meta" / f"{key}.reserved"
    with _key_lock(allocation_lock):
        existing = _evict_lru_if_needed(cache_root, needed_bytes, active_key=key, hard_cap_bytes=hard_cap_bytes)
        try:
            with reservation.open("x", encoding="ascii") as handle:
                handle.write(f"{existing} {needed_bytes}")
        except BaseException:
            reservation.unlink(missing_ok=True)
            raise
    try:
        yield
    finally:
        with _key_lock(allocation_lock):
            reservation.unlink(missing_ok=True)


def prune_unpinned_cache(cache_dir: Optional[Union[str, Path]] = None) -> Tuple[int, int]:
    if cache_dir is not None:
        cand = Path(cache_dir).expanduser()
        if cand.is_symlink():
            raise CkptStageError(f"Refusing symlink cache_dir: {cand}")
        cache_root = cand.resolve()
        if is_nas_path(cand) or is_nas_path(cache_root):
            raise CkptStageError(f"Refusing NAS cache_dir in prune_unpinned_cache: {cache_root}")
    else:
        cache_root = _local_cache_root()
    entries_root = cache_root / "entries"
    meta_root = cache_root / "meta"
    locks_root = cache_root / ".locks"
    if (
        not entries_root.is_dir()
        or entries_root.is_symlink()
        or not meta_root.is_dir()
        or meta_root.is_symlink()
        or not entries_root.resolve().is_relative_to(cache_root.resolve())
        or not meta_root.resolve().is_relative_to(cache_root.resolve())
    ):
        return (0, 0)
    entries_resolved = entries_root.resolve()
    removed_n = 0
    removed_b = 0
    for d in list(entries_root.iterdir()):
        if d.is_symlink() or not d.is_dir():
            continue
        if not d.resolve().is_relative_to(entries_resolved):
            continue
        if not re.fullmatch(r".+_[0-9a-f]{20}", d.name):
            continue
        key = d.name.rsplit("_", 1)[-1]
        lp = locks_root / f"{key}.lock"
        with _key_lock(lp, nonblocking=True) as got_lock:
            if not got_lock:
                continue
            if _has_live_pin(meta_root, key):
                continue
            sz = _dir_size_bytes(d)
            try:
                shutil.rmtree(d)
            except OSError:
                continue
            if not d.exists():
                (meta_root / f"{key}.ready.json").unlink(missing_ok=True)
                (meta_root / f"{key}.last_used").unlink(missing_ok=True)
                removed_n += 1
                removed_b += sz
    return (removed_n, removed_b)


def _stat_sig(p: Path) -> Tuple[int, int, int, int, int]:
    st = p.stat()
    return (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns))


def _copy_one_file(
    src_real: Path,
    dst_file: Path,
    expected_sig: Tuple[int, int, int, int, int],
    nastk_bin: Optional[str],
    *,
    stop=None,
) -> str:
    expected_size = int(expected_sig[2])
    require_nastk = os.environ.get("ACTIONSKETCH_REQUIRE_NASTK", "0").strip() == "1"
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst_file.parent / f".nastk_tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_target = tmp_dir / src_real.name
    try:
        timeout_s = max(30.0, float(os.environ.get("ACTIONSKETCH_NASTK_TIMEOUT_S", str(DEFAULT_NASTK_TIMEOUT_S))))
    except ValueError:
        timeout_s = DEFAULT_NASTK_TIMEOUT_S
    try:
        if nastk_bin is not None:
            last_err = ""
            attempts = 3 if require_nastk else 1
            for attempt in range(1, attempts + 1):
                _check_stop(stop)
                if tmp_target.is_dir():
                    shutil.rmtree(tmp_target, ignore_errors=True)
                elif tmp_target.exists():
                    tmp_target.unlink(missing_ok=True)
                if _stat_sig(src_real) != expected_sig:
                    raise CkptStageError(f"Source checkpoint file mutated before nastk cp: {src_real}")
                try:
                    cmd = [nastk_bin, "cp", str(src_real), str(tmp_dir) + os.sep]
                    if stop is not None and run_nastk_copy is _BASE_RUN_NASTK_COPY:
                        returncode = run_nastk_copy(cmd, timeout_s, stop)
                    else:
                        returncode = run_nastk_copy(cmd, timeout_s)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    if isinstance(exc, OSError) and exc.errno in _CACHE_CAPACITY_ERRNOS:
                        raise
                    if stop is not None and isinstance(exc, InterruptedError):
                        raise
                    last_err = f"{type(exc).__name__}: {exc}"
                    returncode = None
                _check_stop(stop)
                if returncode == 0:
                    if tmp_target.is_file() and not tmp_target.is_symlink() and tmp_target.stat().st_size == expected_size:
                        if _stat_sig(src_real) != expected_sig:
                            raise CkptStageError(f"Source checkpoint file mutated during nastk cp: {src_real}")
                        _check_stop(stop)
                        os.replace(str(tmp_target), str(dst_file))
                        return "nastk cp"
                    last_err = (
                        f"size mismatch or missing target after nastk cp: "
                        f"expected={expected_size}, target={tmp_target}"
                    )
                elif returncode is not None:
                    last_err = f"rc={returncode}"
                if attempt < attempts:
                    if stop is None:
                        time.sleep(float(attempt) * 1.5)
                    else:
                        stop.wait(float(attempt) * 1.5)
            if attempts == 1 and _stat_sig(src_real) != expected_sig:
                raise CkptStageError(f"Source checkpoint file mutated during nastk cp: {src_real}")
            err_cls = CkptStageError if require_nastk else _NastkTransferError
            raise err_cls(
                f"nastk cp failed after {attempts} attempts for {src_real} -> {tmp_target}: {last_err}"
            )
        if require_nastk and is_nas_path(src_real):
            raise CkptStageError(f"ACTIONSKETCH_REQUIRE_NASTK=1 but nastk binary not found for {src_real}")
        _check_stop(stop)
        if _stat_sig(src_real) != expected_sig:
            raise CkptStageError(f"Source checkpoint file mutated before local copy: {src_real}")
        for attempt in range(3):
            _check_stop(stop)
            try:
                shutil.copy2(str(src_real), str(tmp_target))
                break
            except OSError as exc:
                if attempt == 2 or exc.errno not in (errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN):
                    raise
                if stop is None:
                    time.sleep(0.5 * (attempt + 1))
                else:
                    stop.wait(0.5 * (attempt + 1))
        _check_stop(stop)
        if (not tmp_target.is_file()) or tmp_target.stat().st_size != expected_size:
            raise CkptStageError(f"Local copy size mismatch for {src_real} -> {tmp_target}")
        if _stat_sig(src_real) != expected_sig:
            raise CkptStageError(f"Source checkpoint file mutated during local copy: {src_real}")
        os.replace(str(tmp_target), str(dst_file))
        return "local copy"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


_BASE_COPY_ONE_FILE = _copy_one_file


def _touch_last_used(meta_root: Path, key: str) -> None:
    try:
        meta_root.mkdir(parents=True, exist_ok=True)
        lu = meta_root / f"{key}.last_used"
        lu.write_text(f"{time.time():.3f}\n", encoding="utf-8")
    except OSError:
        pass


def fast_verify_enabled() -> bool:
    return os.environ.get("ACTIONSKETCH_FAST_VERIFY", "1").strip() == "1"


def is_sha256_digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def published_file_sha256(path: Path) -> Optional[str]:
    receipt = path.parent / "COMPLETED.json"
    if not receipt.is_file():
        return None
    document = json.loads(receipt.read_text(encoding="utf-8"))
    files = document.get("files") if isinstance(document, dict) else None
    entry = files.get(path.name) if isinstance(files, dict) else None
    if entry is None:
        return None
    if not isinstance(entry, dict) or not is_sha256_digest(entry.get("sha256")) or entry.get("bytes") != path.stat().st_size:
        raise ValueError(f"Invalid or mismatched file receipt for {path}")
    return entry["sha256"]


def checkpoint_mmap_enabled(path: Path) -> bool:
    if not fast_verify_enabled():
        return False
    with path.open("rb") as checkpoint:
        return checkpoint.read(4) == b"PK\x03\x04"


def _stage_ckpt_for_load_impl(path: Union[str, Path], *, force: bool = False) -> Path:
    src_in = Path(path).expanduser()
    if not src_in.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {src_in}")
    src_real = Path(os.path.realpath(str(src_in)))
    require_nastk = os.environ.get("ACTIONSKETCH_REQUIRE_NASTK", "0").strip() == "1"
    mode = os.environ.get("ACTIONSKETCH_STAGE_CKPT", "0").strip().lower()
    if not force and not require_nastk and mode in ("0", "off", "false", "no"):
        return src_real

    is_dir, files = _collect_files(src_in)
    on_nas = (
        is_nas_path(src_in)
        or is_nas_path(src_real)
        or any(is_nas_path(f_real) for _rel, f_real, _d, _i, _sz, _mt, _ct in files)
    )
    if (not force) and mode in ("0", "off", "false", "no"):
        if require_nastk and on_nas:
            raise CkptStageError(f"Refusing ACTIONSKETCH_STAGE_CKPT={mode!r} while ACTIONSKETCH_REQUIRE_NASTK=1 on NAS path {src_real}")
        return src_real

    cache_root = _local_cache_root()
    entries_root = cache_root / "entries"
    if (not force) and (not on_nas):
        try:
            rel_cached = src_real.relative_to(entries_root)
        except ValueError:
            rel_cached = None
        if rel_cached is not None and rel_cached.parts and re.fullmatch(r".+_[0-9a-f]{20}", rel_cached.parts[0]):
            cached_key = rel_cached.parts[0].rsplit("_", 1)[-1]
            cached_meta = cache_root / "meta"
            with _key_lock(cache_root / ".locks" / f"{cached_key}.lock"):
                if not src_real.exists() or not (cached_meta / f"{cached_key}.ready.json").is_file():
                    raise CkptStageError(f"Incomplete local checkpoint entry: {src_real}")
                _touch_last_used(cached_meta, cached_key)
                _pin_entry_for_pid(cached_meta, cached_key)
            return src_real

    needs_stage = bool(force) or mode in ("1", "always", "true", "yes") or on_nas
    if not needs_stage:
        return src_real

    if (not force) and (not on_nas):
        try:
            src_real.relative_to(cache_root)
            return src_real
        except ValueError:
            pass
    hard_cap_bytes = _local_cache_max_bytes() if mode == "auto" and not force and not require_nastk and on_nas else None
    try:
        return _stage_into_cache(src_in, src_real, is_dir, files, cache_root, require_nastk, hard_cap_bytes)
    except (_CkptCapacityError, OSError) as exc:
        if hard_cap_bytes is None or (isinstance(exc, OSError) and exc.errno not in _CACHE_CAPACITY_ERRNOS):
            raise
        print(f"[CKPT_STAGE] Reading {src_real} directly: {exc}", flush=True)
        return src_real


def _stage_into_cache(
    src_in: Path,
    src_real: Path,
    is_dir: bool,
    files: List[Tuple[str, Path, int, int, int, int, int]],
    cache_root: Path,
    require_nastk: bool,
    hard_cap_bytes: Optional[int],
) -> Path:
    total_bytes = sum(sz for _rel, _f_real, _d, _i, sz, _mt, _ct in files)
    if hard_cap_bytes is not None and total_bytes > hard_cap_bytes:
        raise _CkptCapacityError(
            f"Checkpoint size {total_bytes} bytes exceeds local cache limit {hard_cap_bytes} bytes"
        )
    entries_root = cache_root / "entries"
    meta_root = cache_root / "meta"
    locks_root = cache_root / ".locks"
    for directory in (meta_root, entries_root, locks_root):
        if directory.is_symlink() or is_nas_path(directory):
            raise CkptStageError(f"Expected a local checkpoint cache directory: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
    manifest_rows = [
        {"rel": rel, "src": str(f_real), "dev": dev, "ino": ino, "size": sz, "mtime_ns": mt, "ctime_ns": ct}
        for rel, f_real, dev, ino, sz, mt, ct in files
    ]
    key_payload = json.dumps(
        {"src": str(src_real), "is_dir": is_dir, "files": manifest_rows},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    key = hashlib.sha256(key_payload).hexdigest()[:20]
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", src_in.name)[:48] or "ckpt"
    target_dir = entries_root / f"{safe_name}_{key}"
    result_path = target_dir if is_dir else (target_dir / src_in.name)
    ready_p = meta_root / f"{key}.ready.json"
    lock_p = locks_root / f"{key}.lock"

    with _key_lock(lock_p), ExitStack() as allocation:
        files_ok = False
        if ready_p.is_file():
            try:
                ready_doc = json.loads(ready_p.read_text(encoding="utf-8"))
                method_ok = (not require_nastk) or bool(ready_doc.get("used_nastk", False))
                files_ok = (
                    isinstance(ready_doc, dict)
                    and ready_doc.get("key") == key
                    and ready_doc.get("entry_name") == target_dir.name
                    and ready_doc.get("files") == manifest_rows
                    and method_ok
                    and all(
                        (target_dir / r["rel"]).is_file()
                        and (not (target_dir / r["rel"]).is_symlink())
                        and (not is_nas_path(target_dir / r["rel"]))
                        and (target_dir / r["rel"]).stat().st_size == int(r["size"])
                        for r in manifest_rows
                    )
                )
            except Exception:
                files_ok = False
        if files_ok:
            _touch_last_used(meta_root, key)
            _pin_entry_for_pid(meta_root, key)
            return result_path
        if _has_live_pin(meta_root, key):
            raise CkptStageError(f"Refusing to rebuild live-pinned cache entry: {target_dir}")
        allocation.enter_context(_reserve_cache_capacity(cache_root, key, total_bytes, hard_cap_bytes))
        stage_tmp = entries_root / f".stage_tmp_{key}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        backup_dir = entries_root / f".stage_old_{key}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        stage_tmp.mkdir(parents=True, exist_ok=False)
        swapped = False
        try:
            mounted = os.environ.get("ACTIONSKETCH_PREFER_MOUNT") == "1" and not require_nastk
            nastk_bin = None if mounted else resolve_nastk_bin()
            nastk_failed = Event()
            abort = Event()
            on_nas_any = any(is_nas_path(f_real) for _rel, f_real, _d, _i, _sz, _mt, _ct in files)
            workers = 2 if (on_nas_any and sum(Path(f[0]).suffix == ".safetensors" for f in files) > 1) else 1
            worker_stop = _CombinedStop(None, abort) if workers > 1 else None
            pass_stop = (worker_stop is not None) and (_copy_one_file is _BASE_COPY_ONE_FILE)
            t0 = time.monotonic()

            def _copy_entry(item):
                rel, f_real, dev, ino, sz, mt, ct = item
                dst_f = stage_tmp / rel
                nas = is_nas_path(f_real)
                metadata = dst_f.suffix in {".json", ".txt", ".md", ".jinja"} or dst_f.name == ".gitattributes"
                use_nastk = nas and (require_nastk or not metadata)
                sig = (dev, ino, sz, mt, ct)
                opts = {"stop": worker_stop} if pass_stop else {}
                try:
                    method = None
                    if use_nastk and nastk_bin is not None and not nastk_failed.is_set():
                        try:
                            method = _copy_one_file(f_real, dst_f, sig, nastk_bin, **opts)
                        except _NastkTransferError:
                            _check_stop(worker_stop)
                            nastk_failed.set()
                            print(
                                f"[WARN] [CKPT_STAGE] nastk failed for {dst_f.name}; continuing via mounted filesystem",
                                flush=True,
                            )
                    if method is None:
                        method = _copy_one_file(f_real, dst_f, sig, None, **opts)
                    return method, nas
                except BaseException:
                    abort.set()
                    raise

            if workers == 1:
                results = [_copy_entry(item) for item in files]
            else:
                pool = ThreadPoolExecutor(max_workers=workers)
                futures = []
                failed = False
                try:
                    futures = [pool.submit(_copy_entry, item) for item in files]
                    results = []
                    for f in as_completed(futures):
                        try:
                            results.append(f.result())
                        except BaseException:
                            failed = True
                            abort.set()
                            break
                except BaseException:
                    abort.set()
                    raise
                finally:
                    pool.shutdown(wait=True, cancel_futures=True)
                if failed:
                    non_abort_errs = []
                    abort_errs = []
                    for f in futures:
                        if f.cancelled():
                            continue
                        exc = f.exception()
                        if exc is None:
                            continue
                        if isinstance(exc, InterruptedError):
                            abort_errs.append(exc)
                        else:
                            non_abort_errs.append(exc)
                    if non_abort_errs:
                        raise non_abort_errs[0]
                    if abort_errs:
                        raise abort_errs[0]
            methods: set[str] = {m for m, _nas in results}
            used_nastk = all(m == "nastk cp" for m, nas in results if nas)

            ready_tmp = meta_root / f".nastk_tmp_ready_{key}_{os.getpid()}.json"
            pin_p = meta_root / f"{key}.in_use.{os.getpid()}"
            had_own_pin = pin_p.is_file()
            ready_backup = meta_root / f".ready_old_{key}_{os.getpid()}_{uuid.uuid4().hex[:8]}.json"
            old_ready_existed = ready_p.is_file() and not ready_p.is_symlink()
            ready_backed_up = False
            old_dir_moved = False
            new_dir_installed = False
            try:
                ready_tmp.write_text(
                    json.dumps(
                        {
                            "key": key,
                            "entry_name": target_dir.name,
                            "src": str(src_real),
                            "is_dir": is_dir,
                            "used_nastk": bool(used_nastk),
                            "files": manifest_rows,
                            "staged_ts": time.time(),
                        },
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                _pin_entry_for_pid(meta_root, key)
                if old_ready_existed:
                    shutil.copy2(str(ready_p), str(ready_backup))
                    ready_backed_up = True
                if target_dir.is_symlink():
                    target_dir.unlink(missing_ok=True)
                elif target_dir.exists():
                    os.replace(str(target_dir), str(backup_dir))
                    old_dir_moved = True
                os.replace(str(stage_tmp), str(target_dir))
                new_dir_installed = True
                os.replace(str(ready_tmp), str(ready_p))
                swapped = True
            except BaseException:
                if not had_own_pin:
                    try:
                        pin_p.unlink(missing_ok=True)
                    except OSError:
                        pass
                    _ACTIVE_PIN_FILES.discard(pin_p)
                if ready_backed_up and ready_backup.is_file():
                    try:
                        os.replace(str(ready_backup), str(ready_p))
                    except OSError:
                        pass
                elif (not old_ready_existed) and new_dir_installed:
                    ready_p.unlink(missing_ok=True)
                if old_dir_moved and backup_dir.exists():
                    if new_dir_installed and target_dir.exists():
                        try:
                            os.replace(str(target_dir), str(stage_tmp))
                        except OSError:
                            shutil.rmtree(target_dir, ignore_errors=True)
                    if not target_dir.exists():
                        try:
                            os.replace(str(backup_dir), str(target_dir))
                        except OSError:
                            pass
                elif (not old_dir_moved) and new_dir_installed and target_dir.exists():
                    shutil.rmtree(target_dir, ignore_errors=True)
                raise
            finally:
                ready_tmp.unlink(missing_ok=True)
                if swapped or (not ready_backed_up):
                    ready_backup.unlink(missing_ok=True)
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
        finally:
            if not swapped and stage_tmp.exists():
                shutil.rmtree(stage_tmp, ignore_errors=True)
        _touch_last_used(meta_root, key)
        dt = time.monotonic() - t0
        m_str = "+".join(sorted(methods)) if methods else "cached"
        print(
            f"[CKPT_STAGE] {m_str}: {src_real} -> {result_path} "
            f"({len(files)} file(s), {total_bytes / (1024 ** 2):.1f} MiB, {dt:.2f}s)",
            flush=True,
        )
        return result_path


def stage_ckpt_for_load(path: Union[str, Path], *, force: bool = False) -> Path:
    try:
        return _stage_ckpt_for_load_impl(path, force=force)
    except (FileNotFoundError, CkptStageError):
        raise
    except (OSError, ValueError, TypeError, AttributeError, subprocess.SubprocessError) as exc:
        raise CkptStageError(f"Checkpoint staging failed for {path}: {type(exc).__name__}: {exc}") from exc


def stage_shared_for_load(path: Union[str, Path], *, resume: bool = False) -> Path:
    flag = "ACTIONSKETCH_STAGE_RESUME" if resume else "ACTIONSKETCH_STAGE_CKPT"
    if os.environ.get(flag, "0").strip().lower() in ("0", "off", "false", "no"):
        target = Path(path).expanduser().resolve(strict=True)
        if os.environ.get("ACTIONSKETCH_REQUIRE_NASTK", "0") == "1" and is_nas_path(target):
            raise CkptStageError(f"Explicit ACTIONSKETCH_REQUIRE_NASTK=1 conflicts with {flag}=0")
        return target
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return stage_ckpt_for_load(path, force=resume)
    if int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != dist.get_world_size():
        # Each node has an independent cache. Its per-entry lock elects a single copier.
        return stage_ckpt_for_load(path, force=resume)
    message = [None, None]
    if dist.get_rank() == 0:
        try:
            message[0] = str(stage_ckpt_for_load(path, force=resume))
        except Exception as exc:
            message[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(message, src=0)
    if message[1]:
        raise CkptStageError(message[1])
    return Path(message[0])


def stage_resume_for_load(path: Union[str, Path]) -> Path:
    return stage_shared_for_load(path, resume=True)
