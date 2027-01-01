from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import datetime
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import random
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar
import urllib.error
import urllib.parse
import urllib.request
import uuid

import numpy as np

_SOURCE_ROOT = str(Path(__file__).resolve().parents[1])
if _SOURCE_ROOT not in sys.path:
    sys.path.insert(0, _SOURCE_ROOT)
from as_shared_guard import shared_guard, sync_fd


_T = TypeVar("_T")
_PENDING_RENAME_GUARD = threading.Lock() if os.name == "nt" else contextlib.nullcontext()


def _retry_cluster_io(operation: Callable[[], _T]) -> _T:
    for _ in range(2):
        try:
            return operation()
        except OSError as exc:
            transient = exc.errno in (errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN, errno.EINTR)
            if not transient and getattr(exc, "winerror", None) != 32:
                raise
            time.sleep(0.05)
    return operation()


def _repo_git_sha(repo_dir: Path) -> str:
    try:
        if (repo_dir / ".as-source-revision").is_file():
            return (repo_dir / ".as-source-revision").read_text().strip()
        r = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=15)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _check_state_identity(args, state_path, st, cur_sha):
    req_tag = args.run_tag.strip() if args.run_tag else ""
    if req_tag and st.get("run_tag") != req_tag:
        raise ValueError(
            f"Existing state at {state_path} belongs to run_tag={st.get('run_tag')!r}, "
            f"conflicting with --run-tag={req_tag!r}! Use a fresh --work-dir or matching --run-tag."
        )
    locked_sha = st.get("locked_repo_git_sha") or st.get("repo_git_sha")
    if locked_sha and cur_sha != "unknown" and locked_sha != cur_sha:
        msg = f"Repository git SHA changed since init: {locked_sha} -> {cur_sha}"
        if bool(args.strict_git_sha):
            raise RuntimeError(f"{msg} (--strict-git-sha=1 refuses mixed commits).")
        return msg
    return ""


def check_chain_state(args, chain_root, chain_tag):
    work_dir = _retry_cluster_io(lambda: Path(args.work_dir).resolve())
    if work_dir != _retry_cluster_io(lambda: Path(chain_root).resolve()) or args.run_tag.strip() != chain_tag:
        raise ValueError("Joint launch requires matching work directories and run tags for both phases.")
    state_path = work_dir / "pipeline_state.json"

    def read_state():
        try:
            return state_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            try:
                state_path.lstat()
            except FileNotFoundError:
                return None
            raise

    raw = _retry_cluster_io(read_state)
    if raw is None:
        time.sleep(0.2)
        raw = _retry_cluster_io(read_state)
        if raw is None:
            return
    st = json.loads(raw)
    if not isinstance(st, dict):
        raise ValueError(f"Expected a JSON object in {state_path}")
    cur_sha = _repo_git_sha(_retry_cluster_io(lambda: Path(args.repo_dir).resolve()))
    _check_state_identity(args, state_path, st, cur_sha)


SEEDS_9: Tuple[int, ...] = (
    202606,
    26,
    100202611,
    20000002,
    30000003,
    40000004,
    50000005,
    60000007,
    70000008,
)
SEEDS_3: Tuple[int, ...] = SEEDS_9[:3]

PLANNER_TRAIN_SEEDS: Tuple[int, ...] = (509, 1509, 2509)

ALLOWED_NSA_VALUES: Tuple[float, ...] = (1.0, 0.75)
STAGE4_P5_ALPHAS: Tuple[float, ...] = (0.85, 1.0, 1.15)
STAGE4_P0_ALPHAS: Tuple[float, ...] = (0.15, 0.35, 0.70, 1.0)
STAGE3_CATASTROPHIC_FLOOR_MEAN3: float = 4.65
TRAIN_ONLY_STAGE3_NAMES: Tuple[str, ...] = (
    "af_v3_17000",
    "af_v3_ep3",
    "af_v3_eef015",
)
TRAIN_ONLY_GRIPPER_P0P5_CFG: Dict[str, Any] = {
    "tag": "deferred_u3_online_p0_0to1_p5_0p5to1p2_ns0p75_1p0",
    "u3_online": True,
    "alpha_aug_mode": "online_range",
    "res_alpha_p0_range": [0.0, 1.0],
    "res_alpha_p5_range": [0.5, 1.2],
    "noise_scale_a_support": [0.75, 1.0],
    "supports_p0_off": True,
    "refine_p0": 1,
    "refine_p5": 1,
    "res_alpha_p0": 0.35,
    "res_alpha_p5": 1.0,
    "noise_scale_f": 1.0,
    "noise_scale_a_p0": 1.0,
    "noise_scale_a_p5": 1.0,
}


def _as_phase_flag(v: Any) -> Optional[int]:
    if isinstance(v, bool):
        return 1 if v else 0
    if isinstance(v, int) and v in (0, 1):
        return int(v)
    return None


def _p0p5_cfg_matches_ode(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    try:
        if b.get("alpha_aug_mode") == "online_range" and a.get("alpha_aug_mode") != "online_range":
            return False
        if a.get("alpha_aug_mode") == "online_range":
            ra5, rb5 = _as_phase_flag(a.get("refine_p5")), _as_phase_flag(b.get("refine_p5"))
            if ra5 != 1 or rb5 != 1:
                return False
            raw_af, raw_bf = a.get("noise_scale_f"), b.get("noise_scale_f")
            if isinstance(raw_af, bool) or isinstance(raw_bf, bool) or raw_af is None or raw_bf is None:
                return False
            vaf, vbf = float(raw_af), float(raw_bf)
            if (not math.isfinite(vaf)) or (not math.isfinite(vbf)) or abs(vaf - vbf) > 1e-9:
                return False
            nsa_sup_a = a.get("noise_scale_a_support")
            has_nsa_sup = isinstance(nsa_sup_a, list) and len(nsa_sup_a) > 0
            sup_vals = [float(x) for x in nsa_sup_a] if has_nsa_sup else []

            def _nsa_covered(raw_a_val: Any, raw_b_val: Any) -> bool:
                if isinstance(raw_b_val, bool) or raw_b_val is None:
                    return False
                vb_v = float(raw_b_val)
                if not math.isfinite(vb_v):
                    return False
                if has_nsa_sup:
                    return any(abs(vb_v - s) <= 1e-9 for s in sup_vals)
                if isinstance(raw_a_val, bool) or raw_a_val is None:
                    return False
                va_v = float(raw_a_val)
                return math.isfinite(va_v) and abs(va_v - vb_v) <= 1e-9

            if not _nsa_covered(a.get("noise_scale_a_p5"), b.get("noise_scale_a_p5")):
                return False
            if b.get("u3_online") is True and a.get("u3_online") is not True:
                return False
            if isinstance(b.get("noise_scale_a_support"), list):
                if (not has_nsa_sup) or any(
                    not any(abs(float(x) - s) <= 1e-9 for s in sup_vals) for x in b["noise_scale_a_support"]
                ):
                    return False
            p5_rng = a.get("res_alpha_p5_range")
            raw_b_a5 = b.get("res_alpha_p5")
            if isinstance(raw_b_a5, bool) or raw_b_a5 is None or (not isinstance(p5_rng, list)) or len(p5_rng) != 2:
                return False
            vb_a5 = float(raw_b_a5)
            if (not math.isfinite(vb_a5)) or vb_a5 < float(p5_rng[0]) - 1e-9 or vb_a5 > float(p5_rng[1]) + 1e-9:
                return False
            if b.get("alpha_aug_mode") == "online_range":
                bp0 = b.get("res_alpha_p0_range")
                bp5 = b.get("res_alpha_p5_range")
                ap0 = a.get("res_alpha_p0_range")
                if (
                    (not isinstance(ap0, list))
                    or (not isinstance(bp0, list))
                    or (not isinstance(bp5, list))
                    or len(ap0) != 2
                    or len(bp0) != 2
                    or len(bp5) != 2
                    or float(ap0[0]) > float(bp0[0]) + 1e-9
                    or float(ap0[1]) < float(bp0[1]) - 1e-9
                    or float(p5_rng[0]) > float(bp5[0]) + 1e-9
                    or float(p5_rng[1]) < float(bp5[1]) - 1e-9
                ):
                    return False
                if bool(b.get("supports_p0_off", False)) and a.get("supports_p0_off") is not True:
                    return False
            rb0 = _as_phase_flag(b.get("refine_p0"))
            if rb0 is None:
                return False
            if rb0 == 1:
                ra0 = _as_phase_flag(a.get("refine_p0"))
                if ra0 != 1:
                    return False
                if not _nsa_covered(a.get("noise_scale_a_p0"), b.get("noise_scale_a_p0")):
                    return False
                p0_rng = a.get("res_alpha_p0_range")
                raw_b_a0 = b.get("res_alpha_p0")
                if isinstance(raw_b_a0, bool) or raw_b_a0 is None or (not isinstance(p0_rng, list)) or len(p0_rng) != 2:
                    return False
                vb_a0 = float(raw_b_a0)
                if (not math.isfinite(vb_a0)) or vb_a0 < float(p0_rng[0]) - 1e-9 or vb_a0 > float(p0_rng[1]) + 1e-9:
                    return False
            elif rb0 == 0:
                if a.get("supports_p0_off") is not True:
                    return False
            return True
        for ik in ("refine_p0", "refine_p5"):
            ra, rb = _as_phase_flag(a.get(ik)), _as_phase_flag(b.get(ik))
            if ra is None or rb is None or ra != rb:
                return False
        for k in ("res_alpha_p0", "res_alpha_p5", "noise_scale_f", "noise_scale_a_p0", "noise_scale_a_p5"):
            raw_a, raw_b = a.get(k), b.get(k)
            if isinstance(raw_a, bool) or isinstance(raw_b, bool) or raw_a is None or raw_b is None:
                return False
            va = float(raw_a)
            vb = float(raw_b)
            if (not math.isfinite(va)) or (not math.isfinite(vb)) or abs(va - vb) > 1e-9:
                return False
        return True
    except Exception:
        return False

EXPECTED_UNIQUE_FRAMES: int = 674_909
EXPECTED_ORIG_CACHE_ROWS: int = 910_913
EXPECTED_FINE_PARENTS: int = 17_869
EXPECTED_TOTAL_WINDOWS: int = 893_016
EXPECTED_PARQUET_SHARDS: int = 147
EXPECTED_FRAME_BYTES: int = 200 * 200 * 3 + 84 * 84 * 3

FALLBACK_PLANNER_MS_ROOT = ""
FALLBACK_PLANNER_FILES: Tuple[str, ...] = (
    "COMPLETED.json",
    "chat_template.jinja",
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


class PipelineStop(SystemExit):
    pass


_STDOUT_LOCK = threading.Lock()
_PORT_LOCK = threading.Lock()
_RESERVED_PORTS: Dict[int, float] = {}
_EGL_UUID_MAP_CACHE: Optional[Dict[str, str]] = None
STAGE3_SELECTION_RULE_VERSION: int = 5


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _host_tag() -> str:
    raw = socket.gethostname() or "host"
    short = raw.split(".", 1)[0] if "." in raw else raw
    return re.sub(r"[^A-Za-z0-9._-]+", "_", short).strip("_") or "host"


def _host_ram_gib() -> Optional[float]:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for ln in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.startswith("MemTotal:"):
                    parts = ln.split()
                    if len(parts) >= 2:
                        return float(int(parts[1])) / 1048576.0
        except Exception:
            return None
    return None


def _pid_alive_local(pid: int) -> bool:
    p_i = int(pid)
    if p_i <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(p_i, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except Exception:
            return False
    try:
        import psutil

        return bool(psutil.pid_exists(p_i))
    except Exception:
        try:
            import ctypes

            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, p_i)
            if not h:
                return False
            try:
                code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return int(code.value) == 259
                return True
            finally:
                ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            return False


def _pick_free_local_port(preferred: int) -> int:
    def _port_free_dualstack(p: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s4:
            try:
                s4.bind(("0.0.0.0", p))
            except OSError:
                return False
        if getattr(socket, "has_ipv6", False):
            try:
                with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s6:
                    try:
                        s6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                    except OSError:
                        pass
                    s6.bind(("::", p))
            except OSError as exc:
                import errno as _errno

                if getattr(exc, "errno", None) not in (_errno.EAFNOSUPPORT, _errno.EADDRNOTAVAIL):
                    return False
        return True

    with _PORT_LOCK:
        now = time.monotonic()
        for k_p in [k for k, exp in _RESERVED_PORTS.items() if exp <= now]:
            _RESERVED_PORTS.pop(k_p, None)
        base = int(preferred) if 1024 <= int(preferred) <= 65000 else 29600
        for p in range(base, min(65500, base + 200)):
            if p in _RESERVED_PORTS:
                continue
            if _port_free_dualstack(p):
                _RESERVED_PORTS[p] = now + 30.0
                return p
        for _ in range(32):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("0.0.0.0", 0))
                p = int(s.getsockname()[1])
            if p not in _RESERVED_PORTS and _port_free_dualstack(p):
                _RESERVED_PORTS[p] = now + 30.0
                return p
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("0.0.0.0", 0))
            p = int(s.getsockname()[1])
            _RESERVED_PORTS[p] = now + 30.0
            return p


def _resolve_egl_device_id(gpu_token: str, fallback_idx: int) -> str:
    global _EGL_UUID_MAP_CACHE
    tok = str(gpu_token).strip()
    if tok.isdigit():
        return tok
    if _EGL_UUID_MAP_CACHE is None:
        _EGL_UUID_MAP_CACHE = {}
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                text=True,
                timeout=10,
            )
            for ln in out.splitlines():
                parts = [x.strip() for x in ln.split(",")]
                if len(parts) >= 2 and parts[0].isdigit():
                    _EGL_UUID_MAP_CACHE[parts[1]] = parts[0]
        except Exception:
            pass
    if tok in _EGL_UUID_MAP_CACHE:
        return _EGL_UUID_MAP_CACHE[tok]
    for k_u, v_i in _EGL_UUID_MAP_CACHE.items():
        if tok and (tok in k_u or k_u in tok):
            return v_i
    raise RuntimeError(
        f"Cannot map non-numeric CUDA device token {tok!r} to integer EGL device index via nvidia-smi "
        f"(known={list(_EGL_UUID_MAP_CACHE.keys())}); refusing fallback to avoid multi-slot EGL collision."
    )


def _canon_hash(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")
        os.replace(str(tmp), str(path))
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(str(tmp), str(path))


_SHA256_LARGE_CACHE_LOCK = threading.Lock()
_SHA256_LARGE_CACHE: Dict[Tuple[str, int, int, int], str] = {}


def sha256_file(path: Path, chunk_bytes: int = 8 << 20) -> str:
    try:
        st = path.stat()
    except OSError:
        st = None
    cache_key: Optional[Tuple[str, int, int, int]] = None
    if st is not None and int(st.st_size) >= (16 << 20):
        cache_key = (str(path.resolve()), int(st.st_size), int(st.st_mtime_ns), int(getattr(st, "st_ino", 0)))
        with _SHA256_LARGE_CACHE_LOCK:
            cached = _SHA256_LARGE_CACHE.get(cache_key)
        if cached is not None:
            return cached
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_bytes)
            if not b:
                break
            h.update(b)
    digest = h.hexdigest()
    if cache_key is not None:
        with _SHA256_LARGE_CACHE_LOCK:
            _SHA256_LARGE_CACHE[cache_key] = digest
    return digest


def _copy_with_digest(source, destination, digest) -> None:
    while True:
        block = source.read(8 << 20)
        if not block:
            return
        if destination.write(block) != len(block):
            raise OSError("Incomplete file write")
        if digest is not None:
            digest.update(block)


def _is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdefABCDEF" for c in val)


def _is_allowed_nsa(val: float) -> bool:
    return any(abs(float(val) - a) <= 1e-9 for a in ALLOWED_NSA_VALUES)


def _validate_stage4_p0p5_cfg(cfg: Dict[str, Any], label: str = "stage4_p0p5", *, allow_p5only: bool = False) -> None:
    if not isinstance(cfg, dict):
        raise ValueError(f"[{label}] locked_p0p5 must be a dict, got {type(cfg).__name__}")
    rp0 = int(cfg.get("refine_p0", 0))
    rp5 = int(cfg.get("refine_p5", 0))
    if rp5 != 1 or ((not allow_p5only) and rp0 != 1) or rp0 not in (0, 1):
        raise ValueError(f"[{label}] Invalid refine_p0/refine_p5 (allow_p5only={allow_p5only}): got {cfg}")
    a0 = float(cfg.get("res_alpha_p0", -1.0))
    a5 = float(cfg.get("res_alpha_p5", -1.0))
    n0 = float(cfg.get("noise_scale_a_p0", -1.0))
    n5 = float(cfg.get("noise_scale_a_p5", -1.0))
    nf = float(cfg.get("noise_scale_f", -1.0))
    if not (math.isfinite(a5) and a5 > 0.0):
        raise ValueError(f"[{label}] Invalid alpha_p5={a5} (must be > 0)")
    if rp0 == 1 and not (math.isfinite(a0) and a0 > 0.0):
        raise ValueError(f"[{label}] Invalid alpha_p0={a0} (must be > 0 when refine_p0=1)")
    if not _is_allowed_nsa(n5) or (rp0 == 1 and not _is_allowed_nsa(n0)):
        raise ValueError(
            f"[{label}] Forbidden noise_scale_a (p0={n0}, p5={n5})! Strictly restricted to {ALLOWED_NSA_VALUES}."
        )
    if not (math.isfinite(nf) and nf > 0.0):
        raise ValueError(f"[{label}] Invalid noise_scale_f={nf}")


def verify_non_colliding_seeds(seeds: Sequence[int], num_chains: int = 1000) -> None:
    vals = [int(s) for s in seeds]
    if len(set(vals)) != len(vals):
        raise ValueError(f"Duplicate eval seeds: {vals}")
    eff_repo = Path(__file__).resolve().parent.parent
    if (eff_repo / "actionsketch").is_dir() and str(eff_repo) not in sys.path:
        sys.path.insert(0, str(eff_repo))
    from actionsketch.schema import derive_chunk_stream_seeds_v8

    for v in vals:
        if not (0 <= v < (1 << 39)):
            raise ValueError(f"Eval seed {v} out of bijective 63-bit seed range [0, 2^39-1]!")
        s_tuple = derive_chunk_stream_seeds_v8(v, 0, 0, 0)
        if len(set(s_tuple)) != 4:
            raise ValueError(f"Stream seed collision on seed={v}: {s_tuple}")
    m63 = np.uint64((1 << 63) - 1)
    c1 = np.uint64(0xBF58476D1CE4E5B9)
    c2 = np.uint64(0x94D049BB133111EB)
    ci = np.arange(num_chains, dtype=np.uint64)[:, None, None] << np.uint64(14)
    si = np.arange(5, dtype=np.uint64)[None, :, None] << np.uint64(11)
    st = np.arange(0, 360, 10, dtype=np.uint64)[None, None, :] << np.uint64(2)
    off = (ci | si | st).reshape(-1)
    bs = (np.asarray(vals, dtype=np.uint64) << np.uint64(24))[:, None]
    streams = np.arange(4, dtype=np.uint64)[None, None, :]
    x = ((bs | off[None, :])[..., None] | streams).reshape(-1) & m63
    with np.errstate(over="ignore"):
        x = ((x ^ (x >> np.uint64(30))) * c1) & m63
        x = ((x ^ (x >> np.uint64(27))) * c2) & m63
        x = (x ^ (x >> np.uint64(31))) & m63
    if vals:
        ref0 = derive_chunk_stream_seeds_v8(vals[0], 0, 0, 0)
        if tuple(int(z) for z in x[:4]) != ref0:
            raise RuntimeError("Seed preflight vectorized check diverged from derive_chunk_stream_seeds_v8!")
    x.sort()
    if bool(np.any(x[1:] == x[:-1])):
        raise ValueError(f"Four-stream bijective63 RNG collision detected in eval seeds: {vals}")


def _archive_path_safe(path: Path, archive_root: Path, reason: str) -> Optional[Path]:
    if (not path.exists()) and (not path.is_symlink()):
        return None
    archive_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_reason = re.sub(r"[^A-Za-z0-9_.-]+", "_", reason)[:48]
    dst = archive_root / f"{path.name}_{safe_reason}_{ts}"
    suffix = 1
    while dst.exists() or dst.is_symlink():
        dst = archive_root / f"{path.name}_{safe_reason}_{ts}_{suffix}"
        suffix += 1
    shutil.move(str(path), str(dst))
    print(f"[ARCHIVE] Safely archived stale {path} -> {dst}", flush=True)
    return dst


def ensure_symlink_or_replace(
    src: Path,
    dst: Path,
    *,
    allow_replace: bool = False,
    archive_root: Optional[Path] = None,
) -> None:
    src_r = src.resolve(strict=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        try:
            if dst.resolve() == src_r:
                return
        except Exception:
            pass
        dst.unlink()
    elif dst.exists():
        if dst.resolve() == src_r:
            return
        if allow_replace:
            arch = archive_root if archive_root is not None else (dst.parent / "_archived_links")
            _archive_path_safe(dst, arch, "replaced_by_symlink")
        else:
            raise FileExistsError(f"Destination exists and differs from source: {dst} vs {src_r}")
    os.symlink(str(src_r), str(dst), target_is_directory=src_r.is_dir())


def _terminate_proc_group(proc: subprocess.Popen[Any], grace_s: float = 10.0) -> None:
    already_exited = proc.poll() is not None
    if os.name != "nt":
        pgid = proc.pid
        if not already_exited:
            try:
                pgid = os.getpgid(proc.pid)
            except Exception:
                pgid = proc.pid
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception:
            pass
        if not already_exited:
            try:
                proc.wait(timeout=grace_s)
            except Exception:
                pass
        else:
            time.sleep(min(0.5, float(grace_s)))
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            pass
        try:
            proc.wait(timeout=3.0)
        except Exception:
            pass
        return
    if already_exited:
        return
    try:
        proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=grace_s)
        return
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=3.0)
    except Exception:
        pass


class JobCancelledError(RuntimeError):
    pass


def run_streaming(
    cmd: Sequence[str],
    *,
    cwd: Path,
    log_path: Path,
    env: Optional[Dict[str, str]] = None,
    stage_label: str = "",
    stall_timeout_s: float = 5400.0,
    heartbeat_cb: Optional[Any] = None,
    heartbeat_interval_s: float = 900.0,
    cancel_event: Optional[threading.Event] = None,
    proc_registry: Optional[Tuple[threading.Lock, set[Any]]] = None,
) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError(f"[{stage_label}] Cancelled before launch.")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd_list = [str(x) for x in cmd]
    hdr = f"\n===== [{_utc_now()}] {stage_label} CMD =====\n{' '.join(cmd_list)}\nCWD={cwd}\n"
    try:
        print(hdr, flush=True)
    except OSError:
        pass
    full_env = os.environ.copy()
    for _dist_k in (
        "MASTER_ADDR",
        "MASTER_PORT",
        "NNODES",
        "NODE_RANK",
        "NPROC_PER_NODE",
        "NUM_PROCESS",
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
        "GROUP_WORLD_SIZE",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
    ):
        full_env.pop(_dist_k, None)
    if env:
        full_env.update(env)

    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(hdr)
        lf.flush()
        with proc_registry[0] if proc_registry is not None else contextlib.nullcontext():
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError(f"[{stage_label}] Cancelled before launch.")
            proc = subprocess.Popen(
                cmd_list,
                cwd=str(cwd),
                env=full_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                errors="replace",
                start_new_session=(os.name != "nt"),
            )
            if proc_registry is not None:
                proc_registry[1].add(proc)
        assert proc.stdout is not None
        line_q: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=512)
        discard_output = threading.Event()

        def _reader() -> None:
            assert proc.stdout is not None
            try:
                with proc.stdout:
                    while True:
                        try:
                            line = proc.stdout.readline()
                        except InterruptedError:
                            continue
                        except OSError as exc:
                            if exc.errno == errno.EBADF:
                                break
                            time.sleep(0.1)
                            continue
                        if not line:
                            break
                        if not discard_output.is_set():
                            with contextlib.suppress(queue.Full):
                                line_q.put_nowait(line)
            finally:
                while not discard_output.is_set():
                    try:
                        line_q.put(None, timeout=0.5)
                        break
                    except queue.Full:
                        continue

        t_rd = threading.Thread(target=_reader, daemon=True)
        t_rd.start()
        last_activity = time.monotonic()
        last_heartbeat = last_activity
        eof_seen = False
        exited_at: Optional[float] = None
        log_write_warned = False

        def _safe_print(message: str) -> None:
            try:
                print(message, flush=True)
            except OSError:
                pass

        def _safe_lf_write(text: str) -> None:
            nonlocal log_write_warned
            try:
                lf.write(text)
                lf.flush()
                log_write_warned = False
            except OSError as exc:
                if not log_write_warned:
                    _safe_print(f"[LOG WARN] {stage_label} log write error: {exc}")
                    log_write_warned = True

        def _tick() -> None:
            nonlocal last_activity, last_heartbeat
            now = time.monotonic()
            idle = now - last_activity
            if stall_timeout_s > 0.0 and idle >= stall_timeout_s and proc.poll() is None:
                _safe_lf_write(f"[{stage_label}] No output for {idle:.0f}s. Process is still running.\n")
                last_activity = now
            if heartbeat_cb is not None and heartbeat_interval_s > 0.0 and now - last_heartbeat >= heartbeat_interval_s:
                last_heartbeat = now
                try:
                    heartbeat_cb()
                except Exception as exc:
                    _safe_print(f"[HEARTBEAT WARN] {stage_label} heartbeat failed: {exc}")

        try:
            while not eof_seen:
                if proc.poll() is not None:
                    now = time.monotonic()
                    if exited_at is None:
                        exited_at = now
                    elif now - exited_at >= 15.0:
                        break
                try:
                    item = line_q.get(timeout=0.5)
                except queue.Empty:
                    _tick()
                    continue
                if item is None:
                    eof_seen = True
                    break
                last_activity = time.monotonic()
                with _STDOUT_LOCK:
                    try:
                        sys.stdout.write(item)
                        sys.stdout.flush()
                    except OSError:
                        pass
                _safe_lf_write(item)
                _tick()

            while proc.poll() is None:
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    _tick()
            rc = int(proc.returncode)
            _safe_lf_write(f"===== [{_utc_now()}] EXIT_CODE={rc} =====\n")
        except (PipelineStop, KeyboardInterrupt):
            _terminate_proc_group(proc)
            raise
        finally:
            discard_output.set()
            try:
                if proc.poll() is None:
                    proc.wait()
            except (PipelineStop, KeyboardInterrupt):
                _terminate_proc_group(proc)
                raise
            finally:
                if proc_registry is not None:
                    reg_lk, reg_set = proc_registry
                    with reg_lk:
                        reg_set.discard(proc)

    if rc != 0:
        raise RuntimeError(f"[{stage_label}] Command failed with exit code {rc}. See log: {log_path}")


def _egl_library_is_usable(lib_path: str, search_dirs: Sequence[str]) -> bool:
    lib_s = str(lib_path).strip()
    if not lib_s:
        return False
    lp = Path(lib_s)
    if lp.is_absolute():
        if not lp.is_file():
            return False
        if sys.platform.startswith("linux"):
            try:
                import ctypes

                ctypes.CDLL(str(lp))
            except OSError:
                return False
        return True
    for d in search_dirs:
        cand = Path(d) / lib_s
        if cand.is_file():
            if sys.platform.startswith("linux"):
                try:
                    import ctypes

                    ctypes.CDLL(str(cand))
                except OSError:
                    continue
            return True
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            ctypes.CDLL(lib_s)
            return True
        except OSError:
            return False
    return True


def _egl_icd_json_is_usable(json_path: Path, search_dirs: Sequence[str]) -> bool:
    if not json_path.is_file():
        return False
    try:
        doc = json.loads(json_path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, ValueError):
        return False
    icd = doc.get("ICD") if isinstance(doc, dict) else None
    lib_path = str(icd.get("library_path") or "").strip() if isinstance(icd, dict) else ""
    if not lib_path:
        return False
    return _egl_library_is_usable(lib_path, search_dirs)


def _resolve_egl_vendor_info() -> Tuple[str, str]:
    search_dirs: List[str] = []
    for d in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if d.strip() and d.strip() not in search_dirs:
            search_dirs.append(d.strip())
    for d in (
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64-nvidia",
        "/usr/lib64",
        "/usr/local/nvidia/lib64",
        "/lib/x86_64-linux-gnu",
        "/usr/lib/x86_64-linux-gnu/nvidia/current",
    ):
        if d not in search_dirs:
            search_dirs.append(d)
    preset = os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "").strip()
    if preset:
        parts = [p for p in preset.split(os.pathsep) if p]
        if parts and all(_egl_icd_json_is_usable(Path(p), search_dirs) for p in parts):
            is_mesa = all("mesa" in Path(p).name.lower() for p in parts)
            return preset, ("mesa" if is_mesa else "nvidia")
    vendor_dirs = (
        "/usr/share/glvnd/egl_vendor.d",
        "/etc/glvnd/egl_vendor.d",
        "/usr/local/share/glvnd/egl_vendor.d",
    )
    for d in vendor_dirs:
        p = Path(d) / "10_nvidia.json"
        if _egl_icd_json_is_usable(p, search_dirs):
            return str(p), "nvidia"
    for d in vendor_dirs:
        dp = Path(d)
        if dp.is_dir():
            for cand in sorted(dp.glob("*nvidia*.json")):
                if _egl_icd_json_is_usable(cand, search_dirs):
                    return str(cand), "nvidia"
    for d in search_dirs:
        for lib_name in ("libEGL_nvidia.so.0", "libEGL_nvidia.so"):
            lib_p = Path(d) / lib_name
            if _egl_library_is_usable(str(lib_p), search_dirs):
                try:
                    uid = os.getuid() if hasattr(os, "getuid") else 0
                    synth = Path(tempfile.gettempdir()) / f"actionsketch_10_nvidia_egl_{uid}.json"
                    payload = json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": str(lib_p)}}, indent=2) + "\n"
                    if (not synth.is_file()) or (synth.read_text(encoding="utf-8", errors="ignore") != payload):
                        tmp_s = synth.with_name(f".{synth.name}.tmp.{os.getpid()}")
                        tmp_s.write_text(payload, encoding="utf-8")
                        os.replace(str(tmp_s), str(synth))
                    return str(synth), "nvidia"
                except Exception:
                    break
    for d in vendor_dirs:
        p = Path(d) / "50_mesa.json"
        if _egl_icd_json_is_usable(p, search_dirs):
            return str(p), "mesa"
    for d in vendor_dirs:
        dp = Path(d)
        if dp.is_dir():
            for cand in sorted(dp.glob("*mesa*.json")):
                if _egl_icd_json_is_usable(cand, search_dirs):
                    return str(cand), "mesa"
    for d in search_dirs:
        for lib_name in ("libEGL_mesa.so.0", "libEGL_mesa.so"):
            lib_p = Path(d) / lib_name
            if _egl_library_is_usable(str(lib_p), search_dirs):
                try:
                    uid = os.getuid() if hasattr(os, "getuid") else 0
                    synth = Path(tempfile.gettempdir()) / f"actionsketch_50_mesa_egl_{uid}.json"
                    payload = json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": str(lib_p)}}, indent=2) + "\n"
                    if (not synth.is_file()) or (synth.read_text(encoding="utf-8", errors="ignore") != payload):
                        tmp_s = synth.with_name(f".{synth.name}.tmp.{os.getpid()}")
                        tmp_s.write_text(payload, encoding="utf-8")
                        os.replace(str(tmp_s), str(synth))
                    return str(synth), "mesa"
                except Exception:
                    break
    return "", "auto"


def _resolve_nvidia_egl_vendor_json() -> str:
    return _resolve_egl_vendor_info()[0]


def _apply_egl_worker_env(env: Dict[str, str], egl_device_id: str) -> Tuple[str, str]:
    vendor_json, backend = _resolve_egl_vendor_info()
    env["PYOPENGL_PLATFORM"] = "egl"
    if vendor_json:
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = vendor_json
    else:
        env.pop("__EGL_VENDOR_LIBRARY_FILENAMES", None)
    if backend == "mesa":
        env["EGL_PLATFORM"] = "surfaceless"
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"
        env.setdefault("LP_NUM_THREADS", "4")
        env.pop("EGL_VISIBLE_DEVICE", None)
        env.pop("EGL_VISIBLE_DEVICES", None)
    else:
        env["EGL_PLATFORM"] = "device"
        env["EGL_VISIBLE_DEVICE"] = str(egl_device_id)
        env["EGL_VISIBLE_DEVICES"] = str(egl_device_id)
    return vendor_json, backend


def _resolve_allowed_gpu_ids(num_gpus: int) -> List[str]:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        ids = [x.strip() for x in cvd.split(",") if x.strip()]
        if ids:
            return ids[:num_gpus]
    return [str(i) for i in range(max(1, int(num_gpus)))]


class ModelScopeSync:
    def __init__(
        self,
        *,
        repo_id: str,
        token: str,
        remote_prefix: str,
        work_dir: Path,
        enabled: bool = True,
    ) -> None:
        self.repo_id = repo_id.strip()
        self.token = token.strip()
        self.remote_prefix = remote_prefix.strip("/")
        self.work_dir = work_dir
        self.enabled = bool(enabled and self.token and self.repo_id)
        self._hub_api = None
        self._use_subprocess_hub_api = False
        self._prefer_folder_upload = True
        self._retry_sleep_scale = 1.0
        self._has_git_lfs = shutil.which("git-lfs") is not None
        if not self._has_git_lfs:
            try:
                r = subprocess.run(["git", "lfs", "version"], capture_output=True, timeout=15)
                self._has_git_lfs = (r.returncode == 0)
            except Exception:
                self._has_git_lfs = False
        if self.enabled:
            try:
                from modelscope.hub.api import HubApi

                api = HubApi()
                api.login(self.token)
                self._hub_api = api
                self._use_subprocess_hub_api = True
                print(f"[MS-SYNC] Initialized timed ModelScope HubApi for {self.repo_id}/{self.remote_prefix}", flush=True)
            except Exception as exc:
                print(
                    f"[MS-SYNC] HubApi unavailable ({self._redact(str(exc))}); git-lfs available={self._has_git_lfs}.",
                    flush=True,
                )
                if not self._has_git_lfs:
                    print(
                        "[MS-SYNC WARN] Neither modelscope HubApi nor git-lfs is available; disabling ModelScope upload.",
                        flush=True,
                    )
                    self.enabled = False

    def _redact(self, text: str) -> str:
        if not self.token:
            return text
        enc = urllib.parse.quote(self.token, safe="")
        return text.replace(self.token, "<REDACTED_MS_TOKEN>").replace(enc, "<REDACTED_MS_TOKEN>")

    def _remote_path(self, rel_path: str) -> str:
        rel_clean = rel_path.lstrip("/").replace("\\", "/")
        return f"{self.remote_prefix}/{rel_clean}" if self.remote_prefix else rel_clean

    def _run_timed_hub_subprocess(self, code: str, args: Sequence[str], timeout_s: float) -> None:
        env = os.environ.copy()
        env["_MS_HUB_TOKEN"] = self.token
        proc = subprocess.Popen(
            [sys.executable, "-B", "-c", code, *[str(a) for a in args]],
            cwd=str(self.work_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=(os.name != "nt"),
        )
        try:
            out, err = proc.communicate(timeout=float(timeout_s))
        except subprocess.TimeoutExpired as exc:
            _terminate_proc_group(proc, grace_s=5.0)
            raise TimeoutError(f"ModelScope HubApi subprocess timed out after {timeout_s:.0f}s") from exc
        except BaseException:
            _terminate_proc_group(proc, grace_s=5.0)
            raise
        if proc.returncode != 0:
            msg = self._redact((err or out or "")[-1200:])
            raise RuntimeError(f"ModelScope HubApi subprocess failed (rc={proc.returncode}): {msg}")

    def _upload_via_hub_api(
        self,
        local_path: Path,
        remote_path: str,
        msg: str,
        *,
        timeout_s: Optional[float] = None,
    ) -> None:
        if self._use_subprocess_hub_api:
            t_lim = float(timeout_s) if timeout_s is not None else (1800.0 if local_path.stat().st_size > (64 << 20) else 600.0)
            code = (
                "import os, sys\n"
                "from modelscope.hub.api import HubApi\n"
                "repo_id, lp, rp, msg = sys.argv[1:5]\n"
                "api = HubApi()\n"
                "api.login(os.environ['_MS_HUB_TOKEN'])\n"
                "api.upload_file(path_or_fileobj=lp, path_in_repo=rp, repo_id=repo_id, repo_type='model', revision='master', commit_message=msg)\n"
            )
            self._run_timed_hub_subprocess(code, [self.repo_id, str(local_path), remote_path, msg], timeout_s=t_lim)
            return
        assert self._hub_api is not None
        self._hub_api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=self.repo_id,
            repo_type="model",
            revision="master",
            commit_message=msg,
        )

    def _upload_folder_via_hub_api(
        self,
        pairs: Sequence[Tuple[Path, str]],
        msg: str,
        *,
        timeout_s: Optional[float] = None,
    ) -> None:
        if not pairs:
            return
        stage_dir = Path(tempfile.mkdtemp(prefix=f"_ms_stage_{os.getpid()}_", dir=str(self.work_dir)))
        try:
            max_sz = 0
            rel_prefix = self.remote_prefix
            all_under_prefix = bool(rel_prefix) and all(rp.startswith(rel_prefix + "/") for _, rp in pairs)
            path_in_repo = rel_prefix if all_under_prefix else ""
            for lp, full_rp in pairs:
                sz = lp.stat().st_size
                if sz > max_sz:
                    max_sz = sz
                sub_rel = full_rp[len(rel_prefix) + 1 :] if all_under_prefix else full_rp
                dst = stage_dir / sub_rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(str(lp), str(dst))
                except OSError:
                    shutil.copy2(str(lp), str(dst))
            if self._use_subprocess_hub_api:
                t_lim = float(timeout_s) if timeout_s is not None else (1800.0 if max_sz > (64 << 20) else 600.0)
                code = (
                    "import os, sys\n"
                    "from modelscope.hub.api import HubApi\n"
                    "repo_id, folder_p, path_in_repo, msg = sys.argv[1:5]\n"
                    "api = HubApi()\n"
                    "api.login(os.environ['_MS_HUB_TOKEN'])\n"
                    "kw = dict(repo_id=repo_id, folder_path=folder_p, repo_type='model', revision='master', commit_message=msg)\n"
                    "if path_in_repo:\n"
                    "    kw['path_in_repo'] = path_in_repo\n"
                    "api.upload_folder(**kw)\n"
                )
                self._run_timed_hub_subprocess(code, [self.repo_id, str(stage_dir), path_in_repo, msg], timeout_s=t_lim)
            else:
                assert self._hub_api is not None
                kw: Dict[str, Any] = {
                    "repo_id": self.repo_id,
                    "folder_path": str(stage_dir),
                    "repo_type": "model",
                    "revision": "master",
                    "commit_message": msg,
                }
                if path_in_repo:
                    kw["path_in_repo"] = path_in_repo
                self._hub_api.upload_folder(**kw)
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    def _upload_batch_via_git_lfs(self, pairs: Sequence[Tuple[Path, str]], msg: str) -> None:
        if not self._has_git_lfs:
            raise RuntimeError("git-lfs binary is not installed; cannot run git-lfs fallback uploader.")
        tmp_repo = self.work_dir / f"_ms_git_upload_tmp_{os.getpid()}"
        askpass_fd, askpass_str = tempfile.mkstemp(prefix="ms_askpass_", suffix=".sh", dir=str(self.work_dir))
        os.close(askpass_fd)
        askpass_path = Path(askpass_str)

        def _rm_ro(func, p, _exc):
            os.chmod(p, stat.S_IWRITE)
            func(p)

        try:
            askpass_path.write_text(
                "#!/bin/sh\n"
                "case \"$1\" in\n"
                "  *Username*|*username*) printf '%s\\n' 'oauth2' ;;\n"
                "  *) printf '%s\\n' \"$_MS_GIT_PASS\" ;;\n"
                "esac\n",
                encoding="utf-8",
            )
            os.chmod(askpass_path, 0o700)
            if tmp_repo.exists():
                shutil.rmtree(tmp_repo, onerror=_rm_ro)
            tmp_repo.parent.mkdir(parents=True, exist_ok=True)

            def _git(cwd: Path, gargs: Sequence[str], inp: Optional[bytes] = None, timeout_s: int = 600) -> bytes:
                env = os.environ.copy()
                env["GIT_LFS_SKIP_SMUDGE"] = "1"
                env["GIT_TERMINAL_PROMPT"] = "0"
                env["GIT_ASKPASS"] = str(askpass_path)
                env["_MS_GIT_PASS"] = self.token
                r = subprocess.run(
                    ["git"] + list(gargs),
                    cwd=str(cwd),
                    env=env,
                    input=inp,
                    capture_output=True,
                    timeout=timeout_s,
                )
                if r.returncode != 0:
                    err_s = self._redact(r.stderr.decode("utf-8", "replace")[:1000])
                    raise RuntimeError(f"git {gargs[0]} failed (rc={r.returncode}): {err_s}")
                return r.stdout

            remote = f"https://www.modelscope.cn/models/{self.repo_id}.git"
            _git(tmp_repo.parent, ["clone", "--depth", "1", "--filter=blob:none", "--no-checkout", remote, tmp_repo.name])
            _git(tmp_repo, ["config", "user.name", "actionsketch-h100"])
            _git(tmp_repo, ["config", "user.email", "actionsketch-h100@local"])
            head_sha = _git(tmp_repo, ["rev-parse", "HEAD"]).decode("ascii").strip()
            raw_tree = _git(tmp_repo, ["ls-tree", "-r", "-z", "HEAD"])
            entries: Dict[str, Tuple[str, str]] = {}
            for rec in raw_tree.split(b"\x00"):
                if not rec:
                    continue
                meta_b, path_b = rec.split(b"\t", 1)
                mode_s, type_s, sha_s = meta_b.decode("ascii").split(" ")
                if type_s == "blob":
                    entries[path_b.decode("utf-8")] = (mode_s, sha_s)

            lfs_oids: List[str] = []
            for local_path, remote_path in pairs:
                sz = local_path.stat().st_size
                if sz > 10 * 1024 * 1024:
                    digest = hashlib.sha256()
                    with tempfile.NamedTemporaryFile(dir=tmp_repo, delete=False) as staged:
                        with local_path.open("rb") as source:
                            _copy_with_digest(source, staged, digest)
                        if staged.tell() != sz:
                            raise RuntimeError(f"File size changed during LFS upload: {local_path}")
                    oid = digest.hexdigest()
                    lfs_dst = tmp_repo / ".git" / "lfs" / "objects" / oid[:2] / oid[2:4] / oid
                    lfs_dst.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staged.name, lfs_dst)
                    ptr = f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {sz}\n".encode("ascii")
                    blob_sha = _git(tmp_repo, ["hash-object", "-w", "--stdin"], inp=ptr).decode("ascii").strip()
                    lfs_oids.append(oid)
                else:
                    blob_sha = _git(tmp_repo, ["hash-object", "-w", str(local_path)]).decode("ascii").strip()
                entries[remote_path] = ("100644", blob_sha)

            index_payload = b"\x00".join(
                f"{entries[p][0]} {entries[p][1]}\t{p}".encode("utf-8") for p in sorted(entries.keys())
            ) + b"\x00"
            idx_p = tmp_repo / ".git" / "index"
            if idx_p.exists():
                idx_p.unlink()
            _git(tmp_repo, ["update-index", "-z", "--index-info"], inp=index_payload)
            new_tree = _git(tmp_repo, ["write-tree"]).decode("ascii").strip()
            new_commit = _git(tmp_repo, ["commit-tree", new_tree, "-p", head_sha, "-m", msg]).decode("ascii").strip()
            _git(tmp_repo, ["update-ref", "refs/heads/master", new_commit])
            for oid in lfs_oids:
                _git(tmp_repo, ["lfs", "push", "--object-id", "origin", oid], timeout_s=1800)
            _git(tmp_repo, ["push", "origin", "master"], timeout_s=600)
        finally:
            askpass_path.unlink(missing_ok=True)
            if tmp_repo.exists():
                shutil.rmtree(tmp_repo, onerror=_rm_ro)

    def upload_files_detailed(
        self,
        items: Sequence[Tuple[Path, str]],
        commit_message: str,
        *,
        retries: int = 3,
    ) -> Dict[str, Any]:
        if not self.enabled:
            return {"ok": False, "uploaded": [], "failed": [], "missing": []}
        missing_items: List[Tuple[str, str]] = []
        remaining: List[Tuple[Path, str, str]] = []
        for lp, rp in items:
            if lp.is_file():
                remaining.append((lp.resolve(), self._remote_path(rp), str(rp)))
            else:
                missing_items.append((str(lp), str(rp)))
        if missing_items:
            print(f"[MS-SYNC WARN] Missing local file(s) skipped: {missing_items}", flush=True)
        if not remaining:
            return {"ok": len(missing_items) == 0, "uploaded": [], "failed": [], "missing": missing_items}

        uploaded_rel: List[Tuple[str, str]] = []
        use_hub = (self._hub_api is not None) or self._use_subprocess_hub_api
        for attempt in range(1, max(1, int(retries)) + 1):
            if not remaining:
                break
            try:
                if use_hub:
                    if (
                        attempt == 1
                        and len(remaining) > 1
                        and self._prefer_folder_upload
                        and (self._use_subprocess_hub_api or hasattr(self._hub_api, "upload_folder"))
                    ):
                        try:
                            self._upload_folder_via_hub_api(
                                [(lp, full_rp) for lp, full_rp, _ in remaining],
                                commit_message,
                            )
                            uploaded_rel.extend((str(lp), orig_rp) for lp, _, orig_rp in remaining)
                            remaining = []
                            break
                        except Exception as f_exc:
                            print(
                                f"[MS-SYNC WARN] Single-commit folder upload fell back to per-file ({type(f_exc).__name__}: {self._redact(str(f_exc))})",
                                flush=True,
                            )
                    next_rem: List[Tuple[Path, str, str]] = []
                    for idx_r, (lp, full_rp, orig_rp) in enumerate(remaining):
                        try:
                            self._upload_via_hub_api(lp, full_rp, commit_message)
                            uploaded_rel.append((str(lp), orig_rp))
                        except Exception:
                            next_rem = remaining[idx_r:]
                            raise
                    remaining = next_rem
                    break
                else:
                    self._upload_batch_via_git_lfs([(lp, full_rp) for lp, full_rp, _ in remaining], commit_message)
                    uploaded_rel.extend((str(lp), orig_rp) for lp, _, orig_rp in remaining)
                    remaining = []
                    break
            except Exception as exc:
                if "next_rem" in locals() and next_rem:
                    remaining = next_rem
                print(
                    f"[MS-SYNC WARN] Upload attempt {attempt}/{retries} failed ({len(uploaded_rel)} ok, {len(remaining)} remaining; "
                    f"{type(exc).__name__}: {self._redact(str(exc))})",
                    flush=True,
                )
                if attempt == retries and use_hub and self._has_git_lfs and remaining:
                    try:
                        print(f"[MS-SYNC] Falling back to git-lfs batch uploader for {len(remaining)} remaining file(s)...", flush=True)
                        self._upload_batch_via_git_lfs([(lp, full_rp) for lp, full_rp, _ in remaining], commit_message)
                        uploaded_rel.extend((str(lp), orig_rp) for lp, _, orig_rp in remaining)
                        remaining = []
                        break
                    except Exception as exc2:
                        print(f"[MS-SYNC WARN] git-lfs fallback failed: {self._redact(str(exc2))}", flush=True)
                if attempt < retries:
                    time.sleep(min(15.0, 3.0 * attempt) * float(self._retry_sleep_scale))

        failed_list = [(str(lp), orig_rp) for lp, _, orig_rp in remaining]
        if uploaded_rel:
            print(
                f"[MS-SYNC OK] Uploaded {len(uploaded_rel)} file(s): {[rp for _, rp in uploaded_rel]}",
                flush=True,
            )
        return {
            "ok": (len(failed_list) == 0 and len(missing_items) == 0),
            "uploaded": uploaded_rel,
            "failed": failed_list,
            "missing": missing_items,
        }

    def upload_files(
        self,
        items: Sequence[Tuple[Path, str]],
        commit_message: str,
        *,
        retries: int = 3,
    ) -> Tuple[bool, List[Tuple[str, str]]]:
        res = self.upload_files_detailed(items, commit_message, retries=retries)
        return bool(res["ok"]), list(res["failed"]) + list(res["missing"])

    def download_file(
        self,
        remote_rel_path: str,
        local_dst: Path,
        *,
        expected_sha256: Optional[str] = None,
        validate_json: bool = False,
    ) -> Path:
        if not self.token:
            raise RuntimeError("MS_TOKEN is required to download fallback checkpoint from ModelScope.")
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        if local_dst.is_file():
            if expected_sha256 and sha256_file(local_dst) == expected_sha256:
                return local_dst
            if validate_json and not expected_sha256:
                try:
                    json.loads(local_dst.read_text(encoding="utf-8"))
                    return local_dst
                except Exception:
                    local_dst.unlink(missing_ok=True)
        url = f"https://www.modelscope.cn/models/{self.repo_id}/resolve/master/" + urllib.parse.quote(
            remote_rel_path.lstrip("/"), safe="/"
        )
        tmp = local_dst.with_name(f".{local_dst.name}.dl")
        allow_range = expected_sha256 is not None
        for attempt in range(1, 6):
            try:
                existing_sz = (tmp.stat().st_size if tmp.is_file() else 0) if allow_range else 0
                if not allow_range:
                    tmp.unlink(missing_ok=True)
                headers = {"Authorization": f"Bearer {self.token}"}
                if existing_sz > 0:
                    headers["Range"] = f"bytes={existing_sz}-"
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=180) as resp:
                    status = getattr(resp, "status", 200)
                    mode = "ab" if (existing_sz > 0 and status == 206) else "wb"
                    digest = hashlib.sha256() if expected_sha256 else None
                    if mode == "ab":
                        with tmp.open("rb") as partial:
                            for block in iter(lambda: partial.read(8 << 20), b""):
                                digest.update(block)
                    with tmp.open(mode) as out_f:
                        _copy_with_digest(resp, out_f, digest)
                if expected_sha256:
                    got = digest.hexdigest()
                    if got != expected_sha256:
                        tmp.unlink(missing_ok=True)
                        raise ValueError(f"SHA mismatch for {remote_rel_path}: {got} != {expected_sha256}")
                if validate_json:
                    json.loads(tmp.read_text(encoding="utf-8"))
                os.replace(str(tmp), str(local_dst))
                return local_dst
            except urllib.error.HTTPError as exc:
                if exc.code == 416 or not allow_range:
                    tmp.unlink(missing_ok=True)
                print(
                    f"[MS-DL WARN] Download {remote_rel_path} attempt {attempt}/5 HTTP {exc.code}",
                    flush=True,
                )
                time.sleep(min(30, 5 * attempt))
            except Exception as exc:
                if not allow_range:
                    tmp.unlink(missing_ok=True)
                print(
                    f"[MS-DL WARN] Download {remote_rel_path} attempt {attempt}/5 failed: {self._redact(str(exc))}",
                    flush=True,
                )
                time.sleep(min(30, 5 * attempt))
        raise RuntimeError(f"Failed to download {remote_rel_path} from ModelScope after 5 attempts.")


class HuggingFaceResultsSync:
    def __init__(
        self,
        *,
        repo_id: str,
        token: str,
        remote_prefix: str,
        work_dir: Path,
        enabled: bool = True,
        forbidden_repo_id: str = "",
    ) -> None:
        self.repo_id = repo_id.strip()
        self.token = token.strip()
        self.remote_prefix = remote_prefix.strip("/")
        self.work_dir = work_dir
        if enabled and self.repo_id and (not self.token):
            raise RuntimeError(
                f"--results-hf-repo={self.repo_id!r} requires HF_TOKEN environment variable "
                "(or pass --skip-hf-results-upload to disable remote monitoring)!"
            )
        self.enabled = bool(enabled and self.token and self.repo_id)
        self._hf_api = None
        self._use_subprocess_hf_api = False
        self._prefer_folder_upload = True
        self._retry_sleep_scale = 1.0
        self._preflight_done = False
        if self.enabled and forbidden_repo_id.strip() and self.repo_id.lower() == forbidden_repo_id.strip().lower():
            raise ValueError(
                f"Refusing to upload experiment outputs to public dataset repo {self.repo_id!r}! "
                "Specify a dedicated private --results-hf-repo."
            )
        if self.enabled:
            try:
                from huggingface_hub import HfApi

                self._hf_api = HfApi(token=self.token)
                self._use_subprocess_hf_api = True
                print(
                    f"[HF-MONITOR] Initialized timed private HF results sync -> {self.repo_id}/{self.remote_prefix}",
                    flush=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"--results-hf-repo={self.repo_id!r} enabled but huggingface_hub failed to initialize: {self._redact(str(exc))}"
                ) from exc

    @staticmethod
    def _parse_429_sleep_s(err_txt: str, attempt: int) -> float:
        m = re.search(
            r"(?:retry[-_ ]after|reset)\s*[:=]\s*(\d+(?:\.\d+)?)|;\s*t\s*=\s*(\d+(?:\.\d+)?)",
            err_txt,
            re.IGNORECASE,
        )
        if m:
            raw_v = m.group(1) or m.group(2)
            try:
                val = float(raw_v)
                if 1.0 <= val <= 360.0:
                    return val + random.uniform(2.0, 8.0)
            except Exception:
                pass
        return min(180.0, 35.0 * attempt) + random.uniform(1.0, 6.0)

    def preflight_verify(self, run_tag: str) -> None:
        if (not self.enabled) or (not self._use_subprocess_hf_api) or self._preflight_done:
            return
        probe_path = self.work_dir / f".hf_preflight_{os.getpid()}.json"
        remote_probe = self._remote_path("STARTUP_PREFLIGHT.json")
        try:
            atomic_write_json(
                probe_path,
                {
                    "run_tag": str(run_tag),
                    "utc": _utc_now(),
                    "status": "preflight_ok",
                },
            )
            code = (
                "import os, sys\n"
                "from huggingface_hub import HfApi\n"
                "repo_id, lp, rp, msg = sys.argv[1:5]\n"
                "api = HfApi(token=os.environ['_HF_RESULTS_TOKEN'])\n"
                "info = api.dataset_info(repo_id)\n"
                "if getattr(info, 'private', None) is not True:\n"
                "    raise RuntimeError(f'Results dataset repo {repo_id!r} must be PRIVATE (got private={getattr(info, \"private\", None)!r})!')\n"
                "api.upload_file(path_or_fileobj=lp, path_in_repo=rp, repo_id=repo_id, repo_type='dataset', revision='main', commit_message=msg)\n"
            )
            for attempt in range(1, 7):
                try:
                    self._run_timed_hf_subprocess(
                        code,
                        [self.repo_id, str(probe_path), remote_probe, f"[{run_tag}] Startup private-repo write preflight"],
                        timeout_s=60.0,
                    )
                    break
                except Exception as exc:
                    err_s = str(exc)
                    is_429 = ("429" in err_s) or ("Too Many Requests" in err_s) or ("rate limit" in err_s.lower())
                    if is_429 and attempt < 6:
                        wait_s = self._parse_429_sleep_s(err_s, attempt) * float(self._retry_sleep_scale)
                        print(f"[HF-MONITOR PREFLIGHT 429] Attempt {attempt}/6 rate-limited; sleeping {wait_s:.1f}s...", flush=True)
                        time.sleep(wait_s)
                        continue
                    raise
            self._preflight_done = True
            print(
                f"[HF-MONITOR PREFLIGHT OK] Verified private dataset + write access on {self.repo_id}/{remote_probe}",
                flush=True,
            )
        finally:
            probe_path.unlink(missing_ok=True)

    def _redact(self, text: str) -> str:
        if not self.token:
            return text
        enc = urllib.parse.quote(self.token, safe="")
        return text.replace(self.token, "<REDACTED_HF_TOKEN>").replace(enc, "<REDACTED_HF_TOKEN>")

    def _remote_path(self, rel_path: str) -> str:
        rel_clean = rel_path.lstrip("/").replace("\\", "/")
        return f"{self.remote_prefix}/{rel_clean}" if self.remote_prefix else rel_clean

    def _run_timed_hf_subprocess(self, code: str, args: Sequence[str], timeout_s: float) -> None:
        env = os.environ.copy()
        env["_HF_RESULTS_TOKEN"] = self.token
        env["HF_HUB_OFFLINE"] = "0"
        env["TRANSFORMERS_OFFLINE"] = "0"
        proc = subprocess.Popen(
            [sys.executable, "-B", "-c", code, *[str(a) for a in args]],
            cwd=str(self.work_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=(os.name != "nt"),
        )
        try:
            out, err = proc.communicate(timeout=float(timeout_s))
        except subprocess.TimeoutExpired as exc:
            _terminate_proc_group(proc, grace_s=5.0)
            raise TimeoutError(f"HF results upload subprocess timed out after {timeout_s:.0f}s") from exc
        except BaseException:
            _terminate_proc_group(proc, grace_s=5.0)
            raise
        if proc.returncode != 0:
            raw_err = err or out or ""
            is_429_raw = ("429" in raw_err) or ("Too Many Requests" in raw_err) or ("rate limit" in raw_err.lower())
            prefix_429 = "[HTTP_429_RATE_LIMIT] " if is_429_raw else ""
            msg = self._redact(raw_err[-1200:])
            raise RuntimeError(f"HF results upload subprocess failed (rc={proc.returncode}): {prefix_429}{msg}")

    def _upload_via_hf_api(
        self,
        local_path: Path,
        remote_path: str,
        msg: str,
        *,
        timeout_s: Optional[float] = None,
    ) -> None:
        if self._use_subprocess_hf_api:
            sz_b = int(local_path.stat().st_size)
            t_lim = (
                float(timeout_s)
                if timeout_s is not None
                else max(600.0, min(14400.0, 600.0 + float(sz_b) / float(2 << 20)))
            )
            code = (
                "import os, sys\n"
                "from huggingface_hub import HfApi\n"
                "repo_id, lp, rp, msg = sys.argv[1:5]\n"
                "api = HfApi(token=os.environ['_HF_RESULTS_TOKEN'])\n"
                "api.upload_file(path_or_fileobj=lp, path_in_repo=rp, repo_id=repo_id, repo_type='dataset', revision='main', commit_message=msg)\n"
            )
            self._run_timed_hf_subprocess(code, [self.repo_id, str(local_path), remote_path, msg], timeout_s=t_lim)
            return
        assert self._hf_api is not None
        self._hf_api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=self.repo_id,
            repo_type="dataset",
            revision="main",
            commit_message=msg,
        )

    def _upload_folder_via_hf_api(
        self,
        pairs: Sequence[Tuple[Path, str]],
        msg: str,
        *,
        timeout_s: Optional[float] = None,
    ) -> None:
        if not pairs:
            return
        stage_dir = Path(tempfile.mkdtemp(prefix=f"_hf_stage_{os.getpid()}_", dir=str(self.work_dir)))
        try:
            tot_sz = 0
            rel_prefix = self.remote_prefix
            all_under_prefix = bool(rel_prefix) and all(rp.startswith(rel_prefix + "/") for _, rp in pairs)
            path_in_repo = rel_prefix if all_under_prefix else ""
            for lp, full_rp in pairs:
                sz = int(lp.stat().st_size)
                tot_sz += sz
                sub_rel = full_rp[len(rel_prefix) + 1 :] if all_under_prefix else full_rp
                dst = stage_dir / sub_rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(str(lp), str(dst))
                except OSError:
                    shutil.copy2(str(lp), str(dst))
            if self._use_subprocess_hf_api:
                t_lim = (
                    float(timeout_s)
                    if timeout_s is not None
                    else max(600.0, min(14400.0, 600.0 + float(tot_sz) / float(2 << 20)))
                )
                code = (
                    "import os, sys\n"
                    "from huggingface_hub import HfApi\n"
                    "repo_id, folder_p, path_in_repo, msg = sys.argv[1:5]\n"
                    "api = HfApi(token=os.environ['_HF_RESULTS_TOKEN'])\n"
                    "kw = dict(repo_id=repo_id, folder_path=folder_p, repo_type='dataset', revision='main', commit_message=msg)\n"
                    "if path_in_repo:\n"
                    "    kw['path_in_repo'] = path_in_repo\n"
                    "api.upload_folder(**kw)\n"
                )
                self._run_timed_hf_subprocess(code, [self.repo_id, str(stage_dir), path_in_repo, msg], timeout_s=t_lim)
            else:
                assert self._hf_api is not None
                kw: Dict[str, Any] = {
                    "repo_id": self.repo_id,
                    "folder_path": str(stage_dir),
                    "repo_type": "dataset",
                    "revision": "main",
                    "commit_message": msg,
                }
                if path_in_repo:
                    kw["path_in_repo"] = path_in_repo
                self._hf_api.upload_folder(**kw)
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    def upload_files_detailed(
        self,
        items: Sequence[Tuple[Path, str]],
        commit_message: str,
        *,
        retries: int = 3,
    ) -> Dict[str, Any]:
        if not self.enabled:
            return {"ok": False, "uploaded": [], "failed": [], "missing": []}
        missing_items: List[Tuple[str, str]] = []
        remaining: List[Tuple[Path, str, str]] = []
        for lp, rp in items:
            if lp.is_file():
                remaining.append((lp.resolve(), self._remote_path(rp), str(rp)))
            else:
                missing_items.append((str(lp), str(rp)))
        if missing_items:
            print(f"[HF-MONITOR WARN] Missing local file(s) skipped: {missing_items}", flush=True)
        if not remaining:
            return {"ok": len(missing_items) == 0, "uploaded": [], "failed": [], "missing": missing_items}

        remaining.sort(key=lambda item: int(item[0].stat().st_size))
        uploaded_rel: List[Tuple[str, str]] = []
        max_attempts = max(1, int(retries))
        attempt = 0
        saw_429 = False
        while attempt < (max(max_attempts, 5) if saw_429 else max_attempts):
            attempt += 1
            if not remaining:
                break
            next_rem: Optional[List[Tuple[Path, str, str]]] = None
            try:
                small_rem = [x for x in remaining if int(x[0].stat().st_size) < (512 << 20)]
                large_rem = [x for x in remaining if int(x[0].stat().st_size) >= (512 << 20)]
                if (
                    len(small_rem) > 1
                    and self._prefer_folder_upload
                    and (self._use_subprocess_hf_api or hasattr(self._hf_api, "upload_folder"))
                ):
                    try:
                        self._upload_folder_via_hf_api(
                            [(lp, full_rp) for lp, full_rp, _ in small_rem],
                            commit_message,
                        )
                        uploaded_rel.extend((str(lp), orig_rp) for lp, _, orig_rp in small_rem)
                        remaining = list(large_rem)
                        if not remaining:
                            break
                    except Exception as f_exc:
                        f_str = str(f_exc)
                        is_429 = ("429" in f_str) or ("Too Many Requests" in f_str) or ("rate limit" in f_str.lower())
                        if is_429:
                            raise
                        print(
                            f"[HF-MONITOR WARN] Single-commit folder upload fell back to per-file ({type(f_exc).__name__}: {self._redact(f_str)})",
                            flush=True,
                        )
                next_rem: List[Tuple[Path, str, str]] = []
                first_file_exc: Optional[Exception] = None
                for idx_r, (lp, full_rp, orig_rp) in enumerate(remaining):
                    try:
                        self._upload_via_hf_api(lp, full_rp, commit_message)
                        uploaded_rel.append((str(lp), orig_rp))
                    except Exception as f_e:
                        fe_txt = str(f_e)
                        if ("429" in fe_txt) or ("Too Many Requests" in fe_txt) or ("rate limit" in fe_txt.lower()):
                            next_rem.extend(remaining[idx_r:])
                            raise
                        next_rem.append((lp, full_rp, orig_rp))
                        if first_file_exc is None:
                            first_file_exc = f_e
                remaining = next_rem
                if first_file_exc is not None:
                    raise first_file_exc
                break
            except Exception as exc:
                if next_rem is not None:
                    remaining = next_rem
                err_txt = str(exc)
                is_429 = ("429" in err_txt) or ("Too Many Requests" in err_txt) or ("rate limit" in err_txt.lower())
                if is_429:
                    saw_429 = True
                eff_max = max(max_attempts, 5) if saw_429 else max_attempts
                print(
                    f"[HF-MONITOR WARN] Upload attempt {attempt}/{eff_max} failed ({len(uploaded_rel)} ok, {len(remaining)} remaining; "
                    f"{type(exc).__name__}: {self._redact(err_txt)})",
                    flush=True,
                )
                if attempt < eff_max:
                    base_sleep = self._parse_429_sleep_s(err_txt, attempt) if is_429 else min(15.0, 3.0 * attempt)
                    time.sleep(base_sleep * float(self._retry_sleep_scale))

        failed_list = [(str(lp), orig_rp) for lp, _, orig_rp in remaining]
        if uploaded_rel:
            print(
                f"[HF-MONITOR OK] Uploaded {len(uploaded_rel)} file(s) to {self.repo_id}: {[rp for _, rp in uploaded_rel]}",
                flush=True,
            )
        return {
            "ok": (len(failed_list) == 0 and len(missing_items) == 0),
            "uploaded": uploaded_rel,
            "failed": failed_list,
            "missing": missing_items,
        }


class MultiTargetSync:
    def __init__(
        self,
        *,
        hf_sync: Optional[HuggingFaceResultsSync],
        ms_sync: Optional[ModelScopeSync],
    ) -> None:
        self.hf_sync = hf_sync
        self.ms_sync = ms_sync

    def _active_targets(self) -> List[Tuple[str, Any]]:
        out: List[Tuple[str, Any]] = []
        if self.hf_sync is not None and self.hf_sync.enabled:
            out.append(("hf", self.hf_sync))
        if self.ms_sync is not None and self.ms_sync.enabled:
            out.append(("ms", self.ms_sync))
        return out

    @property
    def enabled(self) -> bool:
        return len(self._active_targets()) > 0

    def target_descriptor(self) -> Dict[str, Any]:
        active = self._active_targets()
        if len(active) == 1 and active[0][0] == "ms":
            t = active[0][1]
            return {"repo_id": str(t.repo_id), "remote_prefix": str(t.remote_prefix)}
        return {
            name: {"repo_id": str(t.repo_id), "remote_prefix": str(t.remote_prefix)}
            for name, t in active
        }

    def upload_files_detailed(
        self,
        items: Sequence[Tuple[Path, str]],
        commit_message: str,
        *,
        retries: int = 3,
        uploaded_by_target: Optional[Dict[str, Dict[str, Any]]] = None,
        file_shas: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        active = self._active_targets()
        if not active:
            return {"ok": False, "uploaded": [], "failed": [], "missing": [], "by_target": {}}
        if len(active) == 1:
            t_name, target = active[0]
            r = target.upload_files_detailed(items, commit_message, retries=retries)
            r["by_target"] = {t_name: {"uploaded": list(r["uploaded"]), "failed": list(r["failed"]), "ok": bool(r["ok"])}}
            return r
        all_ok = True
        uploaded_sets: List[Dict[str, str]] = []
        failed_map: Dict[str, str] = {}
        missing_map: Dict[str, str] = {}
        by_target: Dict[str, Any] = {}
        ubt = uploaded_by_target or {}
        fshas = file_shas or {}
        for t_name, target in active:
            t_desc = {"repo_id": str(target.repo_id), "remote_prefix": str(target.remote_prefix)}
            t_hist = ubt.get(t_name, {}) if isinstance(ubt.get(t_name), dict) else {}
            send_items: List[Tuple[Path, str]] = []
            already_ok: Dict[str, str] = {}
            for lp, rp in items:
                rp_s = str(rp)
                cur_sha = fshas.get(rp_s)
                rec = t_hist.get(rp_s)
                if (
                    rp_s not in ("STATUS.md", "pipeline_state.json")
                    and cur_sha
                    and isinstance(rec, dict)
                    and rec.get("target") == t_desc
                    and rec.get("sha256") == cur_sha
                    and lp.is_file()
                ):
                    already_ok[rp_s] = str(lp.resolve())
                else:
                    send_items.append((lp, rp_s))
            if send_items:
                r = target.upload_files_detailed(send_items, commit_message, retries=retries)
            else:
                r = {"ok": True, "uploaded": [], "failed": [], "missing": []}
            all_ok = all_ok and bool(r["ok"])
            t_up_map = dict(already_ok)
            for lp_s, rp in r["uploaded"]:
                t_up_map[rp] = lp_s
            uploaded_sets.append(t_up_map)
            by_target[t_name] = {
                "uploaded": [(lp_s, rp) for rp, lp_s in t_up_map.items()],
                "failed": list(r["failed"]),
                "ok": bool(r["ok"]),
            }
            for lp_s, rp in r["failed"]:
                failed_map[rp] = lp_s
            for lp_s, rp in r["missing"]:
                missing_map[rp] = lp_s
        common_uploaded: List[Tuple[str, str]] = []
        if uploaded_sets:
            common_rps = set(uploaded_sets[0].keys())
            for us in uploaded_sets[1:]:
                common_rps &= set(us.keys())
            for rp in sorted(common_rps):
                common_uploaded.append((uploaded_sets[0][rp], rp))
        return {
            "ok": all_ok,
            "uploaded": common_uploaded,
            "failed": [(lp_s, rp) for rp, lp_s in failed_map.items()],
            "missing": [(lp_s, rp) for rp, lp_s in missing_map.items()],
            "by_target": by_target,
        }


def _write_log_tail_snapshot(log_path: Path, max_bytes: int = 262144) -> Optional[Path]:
    if not log_path.is_file():
        return None
    tail_path = log_path.with_name(f"{log_path.stem}.tail.log")
    sz = log_path.stat().st_size
    with log_path.open("rb") as f:
        if sz > max_bytes:
            f.seek(sz - max_bytes)
        data = f.read()
    tmp = tail_path.with_name(f".{tail_path.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(str(tmp), str(tail_path))
    return tail_path


def _load_chain_completed_map(
    eval_dir: Path,
    *,
    expected_seed: Optional[int] = None,
    expected_decode_mode: Optional[str] = None,
) -> Tuple[str, Dict[int, int]]:
    seq_sha, comp_map, _ = _load_chain_records_map(
        eval_dir,
        expected_seed=expected_seed,
        expected_decode_mode=expected_decode_mode,
    )
    return seq_sha, comp_map


def _load_chain_records_map(
    eval_dir: Path,
    *,
    expected_seed: Optional[int] = None,
    expected_decode_mode: Optional[str] = None,
) -> Tuple[str, Dict[int, int], Dict[int, List[Dict[str, Any]]]]:
    sum_p = eval_dir / "SIM_SUMMARY.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    run_id = str(summary.get("run_id", ""))
    seq_sha = str(summary.get("sequences_sha256", ""))
    if not run_id:
        raise ValueError(f"SIM_SUMMARY.json missing run_id in {eval_dir}")
    worker_files = sorted(eval_dir.glob(f"run_{run_id}_worker_*.json"))
    if not worker_files:
        raise FileNotFoundError(f"No worker JSONs for run_id={run_id} in {eval_dir}")
    out: Dict[int, int] = {}
    tr_out: Dict[int, List[Dict[str, Any]]] = {}
    for wf in worker_files:
        doc = json.loads(wf.read_text(encoding="utf-8"))
        if doc.get("run_id") != run_id or doc.get("sequences_sha256") != seq_sha:
            raise ValueError(f"Worker identity mismatch in {wf}")
        if expected_seed is not None:
            if ("seed" not in doc) or int(doc["seed"]) != int(expected_seed):
                raise ValueError(f"Worker seed missing/mismatch in {wf}: {doc.get('seed')!r} != {expected_seed}")
        if expected_decode_mode is not None:
            if ("decode_mode" not in doc) or doc.get("decode_mode") != expected_decode_mode:
                raise ValueError(f"Worker decode_mode missing/mismatch in {wf}: {doc.get('decode_mode')!r} != {expected_decode_mode}")
        chains = doc.get("chains") if "chains" in doc else doc.get("records", [])
        for c in chains:
            raw_ci = c.get("chain_index")
            raw_comp = c.get("completed")
            if isinstance(raw_ci, bool) or (not isinstance(raw_ci, int)):
                raise ValueError(f"Non-integer chain_index={raw_ci!r} in {wf}")
            if isinstance(raw_comp, bool) or (not isinstance(raw_comp, int)):
                raise ValueError(f"Non-integer completed={raw_comp!r} for chain {raw_ci} in {wf}")
            if raw_ci in out:
                raise ValueError(f"Duplicate chain_index={raw_ci} in {eval_dir}")
            if not (0 <= raw_comp <= 5):
                raise ValueError(f"Out-of-range completed={raw_comp} for chain {raw_ci} in {eval_dir}")
            out[raw_ci] = raw_comp
            raw_tr = c.get("task_results")
            if isinstance(raw_tr, list):
                tr_out[raw_ci] = [t for t in raw_tr if isinstance(t, dict)]
    return seq_sha, out, tr_out


def _validate_eval_summary_1000(
    summary: Dict[str, Any],
    label: str,
    *,
    eval_dir: Optional[Path] = None,
    expected_sequences_sha: Optional[str] = None,
    expected_identity: Optional[Dict[str, Any]] = None,
) -> Tuple[float, int]:
    num_chains = int(summary.get("num_chains", summary.get("eval_config", {}).get("num_chains", -1)))
    if num_chains != 1000:
        raise ValueError(f"[{label}] Expected exactly 1000 evaluated chains, got {num_chains}")
    avg_len = float(summary.get("avg_len", float("nan")))
    if not math.isfinite(avg_len):
        raise ValueError(f"[{label}] Non-finite avg_len={avg_len!r}")
    if expected_sequences_sha and str(summary.get("sequences_sha256", "")) != expected_sequences_sha:
        raise ValueError(
            f"[{label}] sequences_sha256 mismatch: {summary.get('sequences_sha256')!r} != {expected_sequences_sha!r}"
        )

    tot_comp: Optional[int] = None
    if eval_dir is not None:
        exp_seed_w = expected_identity.get("seed") if (expected_identity and expected_identity.get("kind") == "af") else None
        exp_dm_w = expected_identity.get("decode_mode") if (expected_identity and expected_identity.get("kind") == "planner") else None
        w_seq_sha, c_map = _load_chain_completed_map(
            eval_dir,
            expected_seed=exp_seed_w,
            expected_decode_mode=exp_dm_w,
        )
        if expected_sequences_sha and w_seq_sha != expected_sequences_sha:
            raise ValueError(f"[{label}] worker sequences_sha256 mismatch: {w_seq_sha} != {expected_sequences_sha}")
        if len(c_map) != 1000 or set(c_map.keys()) != set(range(1000)):
            raise ValueError(f"[{label}] worker chains failed exact [0..999] bijection (got {len(c_map)})")
        tot_comp = int(sum(c_map.values()))
        if "total_completed" in summary and summary["total_completed"] is not None:
            raw_tc = summary["total_completed"]
            if isinstance(raw_tc, bool) or (not isinstance(raw_tc, int)) or raw_tc != tot_comp:
                raise ValueError(
                    f"[{label}] SIM_SUMMARY total_completed={raw_tc!r} != worker sum {tot_comp}!"
                )
    else:
        if "total_completed" in summary and summary["total_completed"] is not None:
            raw_tc = summary["total_completed"]
            if isinstance(raw_tc, bool) or (not isinstance(raw_tc, int)):
                raise ValueError(f"[{label}] Non-integer total_completed={raw_tc!r}")
            tot_comp = raw_tc
        else:
            tot_comp = int(round(avg_len * 1000.0))

    if not (0 <= tot_comp <= 5000):
        raise ValueError(f"[{label}] Out-of-range total_completed={tot_comp}")
    if abs((tot_comp / 1000.0) - avg_len) > 5.01e-4:
        raise ValueError(
            f"[{label}] avg_len={avg_len} disagrees with total_completed={tot_comp} ({tot_comp / 1000.0:.4f})!"
        )

    if expected_identity:
        kind = expected_identity.get("kind")
        if kind == "planner":
            if summary.get("decode_mode") != expected_identity.get("decode_mode"):
                raise ValueError(
                    f"[{label}] decode_mode mismatch: {summary.get('decode_mode')!r} != {expected_identity.get('decode_mode')!r}"
                )
            exp_ghd = str(expected_identity.get("grip_hard_decode", "argmax_ge8"))
            got_ghd = str(summary.get("grip_hard_decode", "argmax_ge8"))
            if got_ghd != exp_ghd:
                raise ValueError(f"[{label}] planner grip_hard_decode mismatch: {got_ghd!r} != {exp_ghd!r}")
            exp_sha = expected_identity.get("model_safetensors_sha256")
            if exp_sha and summary.get("model_safetensors_sha256") != exp_sha:
                raise ValueError(
                    f"[{label}] planner weights SHA mismatch: {summary.get('model_safetensors_sha256')!r} != {exp_sha!r}"
                )
            exp_ckpt = expected_identity.get("checkpoint")
            if exp_ckpt:
                got_ckpt_p = Path(str(summary.get("checkpoint", "")))
                exp_ckpt_p = Path(str(exp_ckpt))
                if str(got_ckpt_p.resolve()) != str(exp_ckpt_p.resolve()):
                    if not (exp_sha and got_ckpt_p.name == exp_ckpt_p.name):
                        raise ValueError(
                            f"[{label}] planner checkpoint mismatch: {summary.get('checkpoint')!r} != {exp_ckpt!r}"
                        )
        elif kind == "planner_only_af_harness":
            mm_po = summary.get("model_meta") or {}
            ec_po = summary.get("eval_config") or {}
            if str(ec_po.get("eval_mode", "")) != "planner_only_p64_ge_0p5":
                raise ValueError(f"[{label}] expected eval_mode='planner_only_p64_ge_0p5', got {ec_po.get('eval_mode')!r}")
            if str(ec_po.get("grip_hard_decode", "")) != "p64_ge_0p5":
                raise ValueError(f"[{label}] expected grip_hard_decode='p64_ge_0p5', got {ec_po.get('grip_hard_decode')!r}")
            exp_p_sha = expected_identity.get("planner_weights_sha256")
            if exp_p_sha and mm_po.get("planner_weights_sha256") != exp_p_sha:
                raise ValueError(
                    f"[{label}] planner_only planner_weights_sha256 mismatch: {mm_po.get('planner_weights_sha256')!r} != {exp_p_sha!r}"
                )
        elif kind == "af":
            if int(summary.get("seed", -999999)) != int(expected_identity["seed"]):
                raise ValueError(f"[{label}] seed mismatch: {summary.get('seed')!r} != {expected_identity['seed']!r}")
            exp_sdv = expected_identity.get("seed_derivation_version")
            if exp_sdv and str(summary.get("seed_derivation_version", "")) != str(exp_sdv):
                raise ValueError(
                    f"[{label}] seed_derivation_version mismatch: {summary.get('seed_derivation_version')!r} != {exp_sdv!r}"
                )
            mm = summary.get("model_meta") or {}
            ec = summary.get("eval_config") or {}
            exp_ckpt_fsha = expected_identity.get("checkpoint_file_sha256")
            if exp_ckpt_fsha:
                got_fsha = mm.get("checkpoint_file_sha256")
                if got_fsha != exp_ckpt_fsha:
                    raise ValueError(f"[{label}] AF checkpoint_file_sha256 mismatch: {got_fsha!r} != {exp_ckpt_fsha!r}")
            exp_af_p = Path(str(expected_identity["af_ckpt"]))
            got_af_raw = str(mm.get("checkpoint", "") or "")
            got_af_p = Path(got_af_raw) if got_af_raw else None
            if got_af_p is None or str(got_af_p.resolve()) != str(exp_af_p.resolve()):
                if not (exp_ckpt_fsha and got_af_p is not None and got_af_p.name == exp_af_p.name):
                    raise ValueError(f"[{label}] AF checkpoint mismatch: {got_af_raw!r} != {str(exp_af_p.resolve())!r}")
            exp_af_sha = expected_identity.get("af_weights_sha256")
            if exp_af_sha:
                if mm.get("af_weights_sha256") != exp_af_sha:
                    raise ValueError(
                        f"[{label}] AF weights SHA mismatch: {mm.get('af_weights_sha256')!r} != {exp_af_sha!r}"
                    )
            if ec.get("use_ema") is not True:
                raise ValueError(f"[{label}] eval_config.use_ema must be True, got {ec.get('use_ema')!r}")
            if ec.get("action_step_fp64") is not True:
                raise ValueError(f"[{label}] eval_config.action_step_fp64 must be True, got {ec.get('action_step_fp64')!r}")
            if ec.get("p0_zero_noise") is not False:
                raise ValueError(f"[{label}] eval_config.p0_zero_noise must be False, got {ec.get('p0_zero_noise')!r}")
            if bool(expected_identity["refine_p0"]):
                eff_ns0 = float(ec.get("effective_noise_scale_a_p0", float("nan")))
                if (not math.isfinite(eff_ns0)) or abs(eff_ns0 - float(expected_identity["noise_scale_a_p0"])) > 1e-6:
                    raise ValueError(
                        f"[{label}] eval_config.effective_noise_scale_a_p0={eff_ns0!r} != {expected_identity['noise_scale_a_p0']!r}"
                    )
            for bk in ("refine_p0", "refine_p5", "gripper_dp_only"):
                if bool(ec.get(bk)) != bool(expected_identity[bk]):
                    raise ValueError(f"[{label}] eval_config.{bk}={ec.get(bk)!r} != expected {expected_identity[bk]!r}")
            for sk in ("ode_grid", "ode_solver"):
                if str(ec.get(sk, "")) != str(expected_identity[sk]):
                    raise ValueError(f"[{label}] eval_config.{sk}={ec.get(sk)!r} != expected {expected_identity[sk]!r}")
            for fk in ("res_alpha_p0", "res_alpha_p5", "noise_scale_f", "noise_scale_a_p0", "noise_scale_a_p5"):
                got_v = float(ec.get(fk, float("nan")))
                exp_v = float(expected_identity[fk])
                if (not math.isfinite(got_v)) or abs(got_v - exp_v) > 1e-6:
                    raise ValueError(f"[{label}] eval_config.{fk}={got_v!r} != expected {exp_v!r}")
            exp_g = expected_identity.get("gripper_ckpt") or ""
            got_g = str(ec.get("gripper_checkpoint", "") or "")
            if bool(exp_g) != bool(got_g):
                raise ValueError(f"[{label}] gripper_checkpoint presence mismatch: {got_g!r} vs {exp_g!r}")
            exp_g_sha = expected_identity.get("gripper_file_sha256")
            if exp_g:
                if ec.get("gripper_use_ema") is not True:
                    raise ValueError(f"[{label}] eval_config.gripper_use_ema must be True, got {ec.get('gripper_use_ema')!r}")
                if exp_g_sha:
                    g_meta = mm.get("gripper") or {}
                    if g_meta.get("gripper_file_sha256") != exp_g_sha:
                        raise ValueError(
                            f"[{label}] gripper_file_sha256 mismatch: {g_meta.get('gripper_file_sha256')!r} != {exp_g_sha!r}"
                        )
                if str(Path(got_g).resolve()) != str(Path(exp_g).resolve()):
                    if not (exp_g_sha and Path(got_g).name == Path(exp_g).name):
                        raise ValueError(f"[{label}] gripper_checkpoint path mismatch: {got_g!r} != {exp_g!r}")
            if exp_g or bool(expected_identity["gripper_dp_only"]):
                for fk in ("gripper_dp_margin", "gripper_tau_g"):
                    got_v = float(ec.get(fk, float("nan")))
                    exp_v = float(expected_identity[fk])
                    if (not math.isfinite(got_v)) or abs(got_v - exp_v) > 1e-6:
                        raise ValueError(f"[{label}] eval_config.{fk}={got_v!r} != expected {exp_v!r}")
                if str(ec.get("gripper_decode_mode", "")) != "dp":
                    raise ValueError(f"[{label}] expected gripper_decode_mode='dp', got {ec.get('gripper_decode_mode')!r}")
            exp_eval_src_sha = expected_identity.get("eval_source_files_sha256")
            if exp_eval_src_sha:
                if summary.get("eval_source_files_sha256") != exp_eval_src_sha:
                    raise ValueError(
                        f"[{label}] eval_source_files_sha256 mismatch: {summary.get('eval_source_files_sha256')!r} != {exp_eval_src_sha!r}"
                    )
            for str_k in ("sdpa_backend_eval", "soft_gate_mode", "gripper_phase_mode"):
                if str_k in expected_identity:
                    if str(ec.get(str_k, "")) != str(expected_identity[str_k]):
                        raise ValueError(f"[{label}] eval_config.{str_k}={ec.get(str_k)!r} != expected {expected_identity[str_k]!r}")
            for bool_k in (
                "compile_ode",
                "compile_dino",
                "compile_planner",
                "stale_vision",
                "freeze_future_ode",
                "disable_action_live_kv",
                "disable_action_future_read",
            ):
                if bool_k in expected_identity:
                    if ec.get(bool_k) is not bool(expected_identity[bool_k]):
                        raise ValueError(f"[{label}] eval_config.{bool_k}={ec.get(bool_k)!r} != expected {expected_identity[bool_k]!r}")
            if "antithetic_samples" in expected_identity:
                got_as = ec.get("antithetic_samples")
                if isinstance(got_as, bool) or (not isinstance(got_as, int)) or got_as != int(expected_identity["antithetic_samples"]):
                    raise ValueError(
                        f"[{label}] eval_config.antithetic_samples={got_as!r} != expected {expected_identity['antithetic_samples']!r}"
                    )
            if "antithetic_weight" in expected_identity:
                got_aw = float(ec.get("antithetic_weight", float("nan")))
                exp_aw = float(expected_identity["antithetic_weight"])
                if (not math.isfinite(got_aw)) or abs(got_aw - exp_aw) > 1e-9:
                    raise ValueError(f"[{label}] eval_config.antithetic_weight={got_aw!r} != expected {exp_aw!r}")
            if "action_lambda_override" in expected_identity:
                exp_alo = expected_identity["action_lambda_override"]
                got_alo = ec.get("action_lambda_override")
                if exp_alo is None:
                    if got_alo is not None:
                        raise ValueError(f"[{label}] eval_config.action_lambda_override={got_alo!r} != None")
                else:
                    if (not isinstance(got_alo, (int, float))) or isinstance(got_alo, bool) or abs(float(got_alo) - float(exp_alo)) > 1e-9:
                        raise ValueError(f"[{label}] eval_config.action_lambda_override={got_alo!r} != {exp_alo!r}")

    return round(tot_comp / 1000.0, 4), tot_comp


def compute_paired_bootstrap_across_seeds(
    cand_eval_dirs: Dict[str, str],
    ref_eval_dirs: Dict[str, str],
    seeds: Sequence[int],
    *,
    shared_single_ref: bool = False,
    n_boot: int = 10000,
    boot_seed: int = 20261222,
) -> Dict[str, Any]:
    seed_diff_matrix: List[np.ndarray] = []
    per_seed_delta: Dict[str, float] = {}
    ref_seq_sha: Optional[str] = None
    expected_cids: Optional[List[int]] = None
    total_rescued_subtasks = 0
    total_harmed_subtasks = 0
    total_rescued_chain_pairs = 0
    total_harmed_chain_pairs = 0
    total_tied_chain_pairs = 0
    shared_step_deltas: List[float] = []
    if shared_single_ref:
        if len(ref_eval_dirs) != 1:
            raise ValueError(f"shared_single_ref=True requires exactly 1 reference entry, got {len(ref_eval_dirs)}")
        shared_key = next(iter(ref_eval_dirs.keys()))
    else:
        shared_key = None
    for s in seeds:
        sk = str(int(s))
        if sk not in cand_eval_dirs:
            raise KeyError(f"Candidate missing seed {sk} for paired bootstrap!")
        if shared_single_ref:
            assert shared_key is not None
            r_key = shared_key
        else:
            if sk not in ref_eval_dirs:
                raise KeyError(f"Multi-seed reference missing matching seed {sk} for paired bootstrap!")
            r_key = sk
        c_sha, c_map, c_tr_map = _load_chain_records_map(Path(cand_eval_dirs[sk]))
        r_sha, r_map, r_tr_map = _load_chain_records_map(Path(ref_eval_dirs[r_key]))
        if c_sha != r_sha:
            raise ValueError(f"Sequence SHA mismatch on seed {sk}: {c_sha} != {r_sha}")
        if set(c_map.keys()) != set(r_map.keys()) or len(c_map) != 1000:
            raise ValueError(f"Chain ID set mismatch on seed {sk}: {len(c_map)} vs {len(r_map)}")
        cids = sorted(c_map.keys())
        if expected_cids is None:
            expected_cids = cids
        elif expected_cids != cids:
            raise ValueError(f"Chain ID ordering mismatch across seeds on seed {sk}")
        if ref_seq_sha is None:
            ref_seq_sha = c_sha
        elif ref_seq_sha != c_sha:
            raise ValueError("Sequence SHA changed across seeds!")
        s_diffs = np.asarray([float(c_map[ci] - r_map[ci]) for ci in cids], dtype=np.float64)
        for ci in cids:
            dv = int(c_map[ci] - r_map[ci])
            if dv > 0:
                total_rescued_chain_pairs += 1
                total_rescued_subtasks += dv
            elif dv < 0:
                total_harmed_chain_pairs += 1
                total_harmed_subtasks += (-dv)
            else:
                total_tied_chain_pairs += 1
            c_trs = c_tr_map.get(ci) or []
            r_trs = r_tr_map.get(ci) or []
            if c_trs and r_trs:
                c_by_si = {int(t.get("subtask_idx", -1)): t for t in c_trs if bool(t.get("success"))}
                r_by_si = {int(t.get("subtask_idx", -1)): t for t in r_trs if bool(t.get("success"))}
                for si_k in sorted(set(c_by_si.keys()) & set(r_by_si.keys())):
                    cs_v = c_by_si[si_k].get("steps")
                    rs_v = r_by_si[si_k].get("steps")
                    if isinstance(cs_v, (int, float)) and isinstance(rs_v, (int, float)):
                        shared_step_deltas.append(float(cs_v) - float(rs_v))
        per_seed_delta[sk] = round(float(s_diffs.mean()), 4)
        seed_diff_matrix.append(s_diffs)
    mat = np.stack(seed_diff_matrix, axis=0)
    chain_cluster_diffs = mat.mean(axis=0)
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, chain_cluster_diffs.size, size=(n_boot, chain_cluster_diffs.size))
    means = chain_cluster_diffs[idx].mean(axis=1)
    return {
        "bootstrap_method": "chain_clustered_paired",
        "n_seeds": len(seeds),
        "n_chain_clusters": int(chain_cluster_diffs.size),
        "n_seed_chain_pairs": int(mat.size),
        "sequences_sha256": ref_seq_sha,
        "delta_mean": round(float(chain_cluster_diffs.mean()), 4),
        "ci95_low": round(float(np.percentile(means, 2.5)), 4),
        "ci95_high": round(float(np.percentile(means, 97.5)), 4),
        "lcb95_onesided": round(float(np.percentile(means, 5.0)), 4),
        "mean_net_subtasks_per_seed": round(float(chain_cluster_diffs.sum()), 2),
        "total_net_subtasks_all_seeds": int(round(float(mat.sum()))),
        "rescued_subtasks_all_seeds": int(total_rescued_subtasks),
        "harmed_subtasks_all_seeds": int(total_harmed_subtasks),
        "seed_chain_pairs_rescued_tied_harmed": [
            int(total_rescued_chain_pairs),
            int(total_tied_chain_pairs),
            int(total_harmed_chain_pairs),
        ],
        "shared_success_subtask_pairs": int(len(shared_step_deltas)),
        "shared_success_mean_step_delta": (
            round(float(np.mean(shared_step_deltas)), 3) if shared_step_deltas else None
        ),
        "chain_cluster_wins_ties_losses": [
            int((chain_cluster_diffs > 0).sum()),
            int((chain_cluster_diffs == 0).sum()),
            int((chain_cluster_diffs < 0).sum()),
        ],
        "per_seed_delta": per_seed_delta,
    }


def extract_failure_artifacts(eval_dir: Path) -> Tuple[Optional[Path], Optional[Path], Dict[str, Any]]:
    sum_p = eval_dir / "SIM_SUMMARY.json"
    if not sum_p.is_file():
        return None, None, {}
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    run_id = str(summary.get("run_id", ""))
    if not run_id:
        raise ValueError(f"SIM_SUMMARY.json missing run_id at {sum_p}")
    worker_files = sorted(eval_dir.glob(f"run_{run_id}_worker_*.json"))
    if not worker_files:
        raise FileNotFoundError(f"No worker files found for run_id={run_id} in {eval_dir}")

    failed_chains: List[Dict[str, Any]] = []
    task_fail_counter: Counter[str] = Counter()
    subtask_idx_fail_counter: Counter[str] = Counter()
    seen_chain_ids = set()
    for wf in worker_files:
        doc = json.loads(wf.read_text(encoding="utf-8"))
        if doc.get("run_id") != run_id:
            continue
        chains = doc.get("chains") if "chains" in doc else doc.get("records", [])
        for c in chains:
            ci = int(c.get("chain_index", -1))
            seen_chain_ids.add(ci)
            comp = int(c.get("completed", 0))
            if comp < 5:
                t_res = c.get("task_results", [])
                failed_entry = None
                preceding_entry = None
                for idx_tr, tr in enumerate(t_res):
                    if not bool(tr.get("success", False)):
                        failed_entry = tr
                        if idx_tr > 0 and isinstance(t_res[idx_tr - 1], dict):
                            prev_tr = t_res[idx_tr - 1]
                            preceding_entry = {
                                "subtask_idx": prev_tr.get("subtask_idx"),
                                "task_name": prev_tr.get("task_name"),
                                "success": prev_tr.get("success"),
                                "steps": prev_tr.get("steps"),
                                "start_contacts_s0": prev_tr.get("start_contacts_s0"),
                                "physics": prev_tr.get("physics"),
                            }
                        break
                failed_task = str(failed_entry.get("task_name", "unknown")) if isinstance(failed_entry, dict) else "unknown"
                failed_si = int(failed_entry.get("subtask_idx", comp)) if isinstance(failed_entry, dict) else comp
                task_fail_counter[failed_task] += 1
                subtask_idx_fail_counter[f"subtask_{failed_si}"] += 1
                failed_chains.append(
                    {
                        "chain_index": ci,
                        "completed": comp,
                        "tasks": c.get("tasks", []),
                        "failed_subtask_idx": failed_si,
                        "failed_task_name": failed_task,
                        "failed_subtask_record": failed_entry,
                        "preceding_subtask_record": preceding_entry,
                        "all_task_results_summary": [
                            {
                                "subtask_idx": tr.get("subtask_idx"),
                                "task_name": tr.get("task_name"),
                                "success": tr.get("success"),
                                "steps": tr.get("steps"),
                            }
                            for tr in t_res
                        ],
                    }
                )
    expected_n = int(summary.get("num_chains", summary.get("eval_config", {}).get("num_chains", 1000)))
    if len(seen_chain_ids) != expected_n:
        raise ValueError(f"Worker chain count {len(seen_chain_ids)} != expected {expected_n} in {eval_dir}")
    failed_chains.sort(key=lambda r: int(r["chain_index"]))
    fail_doc = {
        "eval_dir": str(eval_dir),
        "run_id": run_id,
        "avg_len": summary.get("avg_len"),
        "sr": summary.get("sr", summary.get("success_rates")),
        "seed": summary.get("seed"),
        "total_chains": len(seen_chain_ids),
        "num_failed_chains": len(failed_chains),
        "per_task_fail_counts": dict(task_fail_counter.most_common()),
        "per_subtask_idx_fail_counts": dict(sorted(subtask_idx_fail_counter.items())),
        "failed_chains": failed_chains,
    }
    fail_json_path = eval_dir / "failed_chains_trajectories.json"
    atomic_write_json(fail_json_path, fail_doc)

    kf_tar_path: Optional[Path] = None
    kf_dir = eval_dir / f"fail_keyframes_{run_id}"
    jpgs = sorted(kf_dir.glob("*.jpg")) if kf_dir.is_dir() else []
    if jpgs:
        kf_tar_path = eval_dir / "fail_keyframes.tar.gz"
        tmp_tar = eval_dir / ".fail_keyframes.tar.gz.tmp"
        with tarfile.open(str(tmp_tar), "w:gz") as tf:
            for jp in jpgs:
                tf.add(str(jp), arcname=f"fail_keyframes_{run_id}/{jp.name}")
        os.replace(str(tmp_tar), str(kf_tar_path))

    return fail_json_path, kf_tar_path, {
        "num_failed_chains": len(failed_chains),
        "top_failed_tasks": task_fail_counter.most_common(5),
        "num_fail_keyframes": len(jpgs),
        "total_chains": len(seen_chain_ids),
    }


def _af_args_match_spec(
    d_args: Dict[str, Any],
    spec: Dict[str, Any],
    *,
    expected_det: Optional[bool] = None,
) -> bool:
    if not isinstance(d_args, dict) or not d_args:
        return False
    for req_k in (
        "lr",
        "min_lr",
        "beta2",
        "grad_clip",
        "action_lambda_min",
        "action_lambda_max",
        "action_lambda_full_prob",
        "action_lambda_emb_mode",
        "sigma_a_mode",
        "epochs",
        "total_steps",
        "route_mode",
        "action_target_mode",
        "action_lambda_mode",
        "action_loss_scale_mode",
        "num_layers",
        "d_action",
        "ffn_future",
        "ffn_action",
        "p_pair0",
        "p_diag",
        "snr_diag_prob",
        "uniform_diag_prob",
        "eef_cur_drop_prob",
        "hist_drop_prob",
        "m_d_drop_prob",
        "photometric_prob",
        "pad_static",
        "pad_wrist",
        "future_lambda_cond",
        "single_tau_cond",
        "dual_horizon_10_5",
        "use_grip_uncertainty_2d",
        "use_future_intent_kv",
        "use_action_live_vis_kv",
    ):
        if req_k not in d_args:
            return False
    fixed = dict(split="full", seed=2026, batch_size=16, warmup_steps=1000,
                 dino_train_precision="fp32", af_train_tf32=0, shared_continuous_tau=0,
                 use_lang_1d_pe=0, ode_grid="k4_front")
    if any(type(d_args.get(k)) is not type(v) or d_args[k] != v for k, v in fixed.items()):
        return False
    if expected_det is not None:
        want_det = bool(expected_det)
        if bool(d_args.get("deterministic_train", 0)) != want_det:
            return False
        if str(d_args.get("sdpa_backend", "default")) != ("math" if want_det else "default"):
            return False
        if bool(d_args.get("dino_compile_train", 1)) != (not want_det):
            return False
        if bool(d_args.get("fused_adamw", 1)) != (not want_det):
            return False
    str_checks = (
        ("action_lambda_emb_mode", "bell_log2"),
        ("sigma_a_mode", "unclipped_full"),
        ("route_mode", "route1_ttok"),
        ("action_target_mode", "aff6_unclipped"),
        ("action_lambda_mode", "wide_u_pos_v87"),
        ("action_loss_scale_mode", "two_sa_lambda_ref"),
    )
    for k, default_v in str_checks:
        if k in d_args and str(d_args.get(k)) != str(spec.get(k, default_v)):
            return False
    for bk, want_b in (
        ("future_lambda_cond", True),
        ("use_future_intent_kv", True),
        ("use_action_live_vis_kv", True),
        ("single_tau_cond", True),
        ("dual_horizon_10_5", True),
        ("use_grip_uncertainty_2d", True),
    ):
        if bk in d_args and bool(d_args.get(bk)) is not want_b:
            return False
    int_checks = (
        ("epochs", 3),
        ("total_steps", 0),
        ("num_layers", 5),
        ("d_action", 512),
        ("ffn_future", 1280),
        ("ffn_action", 1536),
        ("pad_static", 10),
        ("pad_wrist", 4),
        ("causal_offdiag_st", 0),
    )
    for k, default_v in int_checks:
        if k in d_args or int(spec.get(k, default_v)) != int(default_v):
            try:
                if int(d_args.get(k, default_v)) != int(spec.get(k, default_v)):
                    return False
            except Exception:
                return False
    for key, target in (("weight_decay", 0.01), ("ema_decay", 0.999), ("lambda_a", 1.0),
                        ("sigma_a_scale", 1.0), ("sigma_f", -1.0), ("action_lr_scale", 1.0),
                        ("prob_action_corrupt", 0.0)):
        value = d_args.get(key)
        if type(value) not in (int, float) or not math.isclose(value, target, rel_tol=0, abs_tol=1e-9):
            return False
    float_checks = (
        ("lr", 1e-4),
        ("min_lr", 2e-5),
        ("beta2", 0.95),
        ("grad_clip", 2.0),
        ("action_lambda_min", 0.5),
        ("action_lambda_max", 1.0),
        ("action_lambda_full_prob", 0.4),
        ("p_pair0", 0.5),
        ("p_diag", 0.30),
        ("snr_diag_prob", 0.0),
        ("uniform_diag_prob", 0.70),
        ("eef_cur_drop_prob", 0.0),
        ("hist_drop_prob", 0.15),
        ("m_d_drop_prob", 0.10),
        ("photometric_prob", 0.0),
    )
    for k, default_v in float_checks:
        if k in d_args:
            try:
                fv = float(d_args[k])
                if (not math.isfinite(fv)) or abs(fv - float(spec.get(k, default_v))) > 1e-9:
                    return False
            except Exception:
                return False
    return True


def _verify_af_ckpt_integrity(
    ckpt_path: Path,
    expected_step: Optional[int] = None,
    expected_spec: Optional[Dict[str, Any]] = None,
    expected_world_size: Optional[int] = None,
    expected_total_steps: Optional[int] = None,
    repo_dir: Optional[Path] = None,
    expected_det: Optional[bool] = None,
    allow_source_migration: bool = False,
) -> bool:
    if (not ckpt_path.is_file()) or ckpt_path.stat().st_size < 1024:
        return False
    eff_repo = repo_dir if repo_dir is not None else Path(__file__).resolve().parent.parent
    if (eff_repo / "actionsketch").is_dir() and str(eff_repo) not in sys.path:
        sys.path.insert(0, str(eff_repo))
    from actionsketch.ckpt_io import CkptStageError, checkpoint_mmap_enabled, stage_ckpt_for_load

    load_p = stage_ckpt_for_load(ckpt_path)
    try:
        import torch

        ck = torch.load(str(load_p), map_location="cpu", weights_only=False, mmap=checkpoint_mmap_enabled(load_p))
        if not isinstance(ck, dict):
            return False
        for req_k in ("model", "ema", "optimizer", "rng_ranks", "cfg", "step"):
            if req_k not in ck:
                return False
        if not isinstance(ck["model"], dict) or not ck["model"]:
            return False
        if not isinstance(ck["ema"], dict) or not isinstance(ck["optimizer"], dict):
            return False
        if (not isinstance(ck["ema"].get("shadow"), dict)) or len(ck["ema"]["shadow"]) == 0:
            return False
        step_v = int(ck.get("step", -1))
        if step_v < 0:
            return False
        if expected_step is not None and step_v != int(expected_step):
            return False
        if step_v > 0:
            opt_state = ck["optimizer"].get("state", {})
            if (not isinstance(opt_state, dict)) or len(opt_state) == 0:
                return False
            for _st_v in opt_state.values():
                if not isinstance(_st_v, dict):
                    return False
                if (
                    (not isinstance(_st_v.get("exp_avg"), torch.Tensor))
                    or (not isinstance(_st_v.get("exp_avg_sq"), torch.Tensor))
                    or ("step" not in _st_v)
                ):
                    return False
                _sv = _st_v["step"]
                if isinstance(_sv, torch.Tensor):
                    if _sv.ndim != 0 or (not torch.isfinite(_sv).all()):
                        return False
                    _s_val = float(_sv.item())
                elif isinstance(_sv, (int, float)) and (not isinstance(_sv, bool)):
                    _s_val = float(_sv)
                    if not math.isfinite(_s_val):
                        return False
                else:
                    return False
                if _s_val != float(step_v):
                    return False
        rng_ranks = ck["rng_ranks"]
        if not isinstance(rng_ranks, list):
            return False
        if expected_world_size is not None and len(rng_ranks) != int(expected_world_size):
            return False
        for r_idx, r_ent in enumerate(rng_ranks):
            if (not isinstance(r_ent, dict)) or int(r_ent.get("rank", -1)) != r_idx:
                return False
            _req_rng_keys = ("rng_aug", "rng_loss", "rng_eef", "rng_hist", "rng_phase")
            if step_v > 0:
                if not all((k in r_ent and r_ent[k] is not None) for k in _req_rng_keys):
                    return False
            elif any(k in r_ent for k in _req_rng_keys):
                if not all((k in r_ent and r_ent[k] is not None) for k in _req_rng_keys):
                    return False
        if step_v > 0 and expected_spec is not None:
            _dps = ck.get("dual_phase_stats")
            if not isinstance(_dps, dict):
                return False
            _p0_prob = float(expected_spec.get("p_pair0", 0.5))
            if _p0_prob > 0.0:
                if (type(_dps.get("n_pair0_total")) is not int) or _dps["n_pair0_total"] <= 0:
                    return False
                if (type(_dps.get("n_act_p0_total")) is not int) or _dps["n_act_p0_total"] <= 0:
                    return False
            if _p0_prob < 1.0:
                if (type(_dps.get("n_pair5_total")) is not int) or _dps["n_pair5_total"] <= 0:
                    return False
                if (type(_dps.get("n_act_p5_total")) is not int) or _dps["n_act_p5_total"] <= 0:
                    return False
        rc = ck.get("resume_contract")
        if step_v > 0:
            if not isinstance(rc, dict):
                return False
            for _rk in ("world_size", "total_steps", "steps_per_epoch"):
                if _rk not in rc or int(rc[_rk]) <= 0:
                    return False
        if isinstance(rc, dict):
            if expected_world_size is not None:
                if "world_size" not in rc or int(rc["world_size"]) != int(expected_world_size):
                    return False
            if expected_total_steps is not None:
                if "total_steps" not in rc or int(rc["total_steps"]) != int(expected_total_steps):
                    return False
            elif expected_step is not None and "total_steps" in rc and int(rc["total_steps"]) < int(expected_step):
                return False
        if repo_dir is not None:
            if (repo_dir / "actionsketch" / "schema.py").is_file() and (repo_dir / "scripts").is_dir():
                if ("schema_sha256" not in ck) or ("source_sha256" not in ck):
                    return False
                try:
                    if str(repo_dir) not in sys.path:
                        sys.path.insert(0, str(repo_dir))
                    from actionsketch.schema import (
                        SCHEMA_SHA256_V8,
                        compute_source_files_sha256_v8,
                        is_accepted_completed_af_source_sha256_v8,
                    )

                    if ck.get("schema_sha256") != SCHEMA_SHA256_V8:
                        return False
                    if bool(allow_source_migration):
                        if not is_accepted_completed_af_source_sha256_v8(ck.get("source_sha256"), repo_dir / "scripts"):
                            return False
                    else:
                        if ck.get("source_sha256") != compute_source_files_sha256_v8(repo_dir / "scripts"):
                            return False
                except Exception:
                    return False
        if expected_spec is not None:
            if not _af_args_match_spec(ck.get("args"), expected_spec, expected_det=expected_det):
                return False
            ck_cfg = ck.get("cfg")
            if not isinstance(ck_cfg, dict) or not ck_cfg:
                return False
            for ck_k, ck_exp in (
                ("num_layers", 5),
                ("d_action", 512),
                ("ffn_future", 1280),
                ("ffn_action", 1536),
                ("state_cond_dim", 19),
            ):
                if ck_k not in ck_cfg or int(ck_cfg[ck_k]) != ck_exp:
                    return False
            for ck_bk, ck_wb in (
                ("future_lambda_cond", True),
                ("action_lambda_cond", True),
                ("use_action_live_vis_kv", True),
                ("use_future_intent_kv", True),
                ("use_lang_1d_pe", False),
                ("single_tau_cond", True),
                ("dual_horizon_10_5", True),
                ("use_grip_uncertainty_2d", True),
            ):
                if ck_bk not in ck_cfg or bool(ck_cfg[ck_bk]) is not ck_wb:
                    return False
            if str(ck_cfg.get("route_mode")) != "route1_ttok":
                return False
            if str(ck_cfg.get("action_target_mode")) != "aff6_unclipped":
                return False
            if str(ck_cfg.get("action_lambda_emb_mode")) != str(
                expected_spec.get("action_lambda_emb_mode", "bell_log2")
            ):
                return False
        return True
    except CkptStageError:
        raise
    except Exception:
        return False


def _find_latest_valid_af_ckpt(
    run_dir: Path,
    max_step: int,
    archive_root: Path,
    expected_spec: Optional[Dict[str, Any]] = None,
    expected_world_size: Optional[int] = None,
    repo_dir: Optional[Path] = None,
    expected_det: Optional[bool] = None,
) -> Optional[Tuple[int, Path]]:
    cdir = run_dir / "checkpoints"
    if not cdir.is_dir():
        return None
    found: List[Tuple[int, Path]] = []
    for p in cdir.glob("ckpt_step_*.pt"):
        m = re.match(r"^ckpt_step_(\d+)\.pt$", p.name)
        if m:
            st = int(m.group(1))
            if st <= max_step:
                found.append((st, p))
    found.sort(key=lambda x: x[0], reverse=True)
    for st, p in found:
        if _verify_af_ckpt_integrity(
            p,
            expected_step=st,
            expected_spec=expected_spec,
            expected_world_size=expected_world_size,
            expected_total_steps=max_step,
            repo_dir=repo_dir,
            expected_det=expected_det,
        ):
            return st, p
        print(f"[Stage 3 RESUME WARN] Corrupted/mismatched AF checkpoint {p}; quarantining and falling back.", flush=True)
        _archive_path_safe(p, archive_root, "corrupt_af_ckpt")
    return None


def _has_valid_completed_planner_dcp(
    run_dir: Path,
    world_size: int,
    archive_root: Optional[Path] = None,
) -> bool:
    cdir = run_dir / "checkpoints"
    if not cdir.is_dir():
        return False
    candidates: List[Tuple[int, Path, Dict[str, Any]]] = []
    for p in sorted(cdir.iterdir()):
        if p.is_dir() and p.name.startswith("step-") and (p / "COMPLETED.json").is_file() and (p / "meta.json").is_file():
            try:
                cdoc = json.loads((p / "COMPLETED.json").read_text(encoding="utf-8"))
                candidates.append((int(cdoc["step"]), p, cdoc))
            except Exception:
                continue
    if not candidates:
        return False
    candidates.sort(key=lambda x: x[0], reverse=True)
    latest_json = cdir / "LATEST.json"
    lat_doc: Optional[Dict[str, Any]] = None
    if latest_json.is_file():
        try:
            lat_doc = json.loads(latest_json.read_text(encoding="utf-8"))
        except Exception:
            lat_doc = None
    for top_step, cand_p, cdoc in candidates:
        valid = False
        try:
            mdoc = json.loads((cand_p / "meta.json").read_text(encoding="utf-8"))
            c_sha = cdoc.get("contract_sha256")
            m_sha = mdoc.get("contract_sha256")
            succ_u = int(mdoc["successful_updates"])
            skip_u = int(mdoc["cumulative_skipped_steps"])
            dcp_dir = cand_p / "dcp"
            lat_ok = True
            if isinstance(lat_doc, dict) and int(lat_doc.get("step", -1)) == top_step and lat_doc.get("contract_sha256") != c_sha:
                lat_ok = False
            if (
                _is_valid_sha256(c_sha)
                and c_sha == m_sha
                and top_step > 0
                and top_step == int(mdoc.get("step", -2))
                and succ_u >= 0
                and skip_u >= 0
                and (succ_u + skip_u == top_step)
                and dcp_dir.is_dir()
                and (dcp_dir / ".metadata").is_file()
                and all((cand_p / f"rng_rank{r}.pt").is_file() for r in range(int(world_size)))
                and lat_ok
            ):
                valid = True
        except Exception:
            valid = False
        if valid:
            return True
        if archive_root is not None:
            print(f"[Stage 1 RESUME WARN] Corrupted newer DCP {cand_p}; quarantining and checking earlier checkpoints.", flush=True)
            _archive_path_safe(cand_p, archive_root, f"corrupt_planner_dcp_{cand_p.name}")
            if isinstance(lat_doc, dict) and int(lat_doc.get("step", -1)) == top_step:
                latest_json.unlink(missing_ok=True)
    return False


def _af_input_args(path, digest):
    args = ["--expected-af-checkpoint-sha256", digest]
    if os.environ.get("ACTIONSKETCH_FAST_VERIFY", "1") == "1":
        st = path.stat()
        key = (str(path.resolve()), st.st_size, st.st_mtime_ns, st.st_ino)
        with _SHA256_LARGE_CACHE_LOCK:
            if _SHA256_LARGE_CACHE.get(key) == digest:
                args.extend(["--expected-af-stat", str(st.st_size), str(st.st_mtime_ns)])
    return args


def _export_weights_match(directory, expected):
    weights = directory / "model.safetensors"
    if os.environ.get("ACTIONSKETCH_FAST_VERIFY", "1") == "1":
        entry = json.loads((directory / "COMPLETED.json").read_text(encoding="utf-8")).get("files", {}).get(weights.name, {})
        if entry.get("sha256") == expected and entry.get("bytes") == weights.stat().st_size > 0:
            return True
    return sha256_file(weights) == expected


def _read_planner_export_weights_sha(ckpt_dir: Path) -> str:
    comp_p = ckpt_dir / "COMPLETED.json"
    if comp_p.is_file():
        doc = json.loads(comp_p.read_text(encoding="utf-8"))
        sha = doc.get("files", {}).get("model.safetensors", {}).get("sha256")
        if _is_valid_sha256(sha):
            return str(sha)
    sf_p = ckpt_dir / "model.safetensors"
    if sf_p.is_file():
        eff_repo = Path(__file__).resolve().parent.parent
        if (eff_repo / "actionsketch").is_dir() and str(eff_repo) not in sys.path:
            sys.path.insert(0, str(eff_repo))
        from actionsketch.ckpt_io import stage_ckpt_for_load

        return sha256_file(stage_ckpt_for_load(sf_p))
    raise FileNotFoundError(f"Cannot resolve planner model.safetensors SHA in {ckpt_dir}")


def _check_stage2_decode_contract(pc: dict, ud: dict, n: int) -> None:
    contract = ud.get("uD_build_contract")
    if (not isinstance(contract, dict)
            or pc.get("grip_hard_decode") != "p64_ge_0p5"
            or contract.get("ref_grip_hard_decode") != "p64_ge_0p5"):
        raise ValueError("Stage 2 planner and u_D must both record p64_ge_0p5")
    if (pc.get("n_windows") != n or ud.get("n_windows") != n
            or not _is_valid_sha256(pc.get("row_sig_sha256"))
            or contract.get("ref_row_sig_sha256") != pc["row_sig_sha256"]
            or pc.get("parity_verified_exact_zero") is not True):
        raise ValueError("Stage 2 planner/u_D row count, signature or parity mismatch")


def _g_writer_record(path: Path, ancestor: str, steps: Sequence[int],
                     world: int, ode: dict, files: Sequence[Path]) -> bool:
    if not _is_valid_sha256(ancestor) or not path.is_file():
        return False
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return (
            doc.get("af_checkpoint_file_sha256") == ancestor
            and doc.get("world_size") == world
            and doc.get("use_proprio_width") is False and doc.get("u3_online") is True
            and doc.get("alpha_aug_mode") == "online_range"
            and _p0p5_cfg_matches_ode(doc.get("af_ode_contract"), ode)
            and all(doc["checkpoints"][f"step_{step:06d}"]["step"] == step for step in steps)
            and {f.name for f in files} == {f"gripper_v2_step_{step:06d}.pt" for step in steps}
            and _verified_g_files(files, doc.get("trained_file_sha256"))
        )
    except (ValueError, KeyError, TypeError, OSError, AttributeError):
        return False


def _copy_verified_atomically(source: Path, dest: Path, expected: str) -> None:
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".promote-", delete=False) as f:
        tmp = Path(f.name)
    try:
        digest = hashlib.sha256()
        with source.open("rb") as src, tmp.open("wb") as dst:
            _copy_with_digest(src, dst, digest)
        if not _is_valid_sha256(expected) or digest.hexdigest() != expected:
            raise RuntimeError(f"Copy mismatch: {source.name}")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _gripper_delivery_files(paths, summary, ancestor, *, just_trained):
    digests, stats = {}, {}
    if just_trained and os.environ.get("ACTIONSKETCH_FAST_VERIFY", "1") == "1":
        try:
            record = json.loads(summary.read_text(encoding="utf-8"))
            if (isinstance(record, dict) and record.get("af_checkpoint_file_sha256") == ancestor
                    and isinstance(record.get("trained_file_sha256"), dict)
                    and isinstance(record.get("trained_file_stat"), dict)):
                digests, stats = record["trained_file_sha256"], record["trained_file_stat"]
        except (OSError, ValueError):
            pass
    files = []
    for cp in paths:
        digest = digests.get(cp.name)
        if _is_valid_sha256(digest):
            info = cp.stat()
            if info.st_size <= 0 or stats.get(cp.name) != [info.st_size, info.st_mtime_ns]:
                digest = None
        else:
            digest = None
        files.append({"name": cp.name, "path": str(cp), "sha256": digest or sha256_file(cp)})
    return files


def _verified_g_files(paths: Sequence[Path], expected: dict) -> bool:
    if not paths or not isinstance(expected, dict) or len(paths) != len(expected):
        return False
    return all(
        p.is_file() and _is_valid_sha256(expected.get(p.name))
        and sha256_file(p) == expected[p.name] for p in paths
    )


def _planner_contract_status(
    run_dir: Path,
    *,
    preset_path: Path,
    lr: float,
    min_lr: float,
    tseed: int,
) -> Tuple[bool, str]:
    rc_p = run_dir / "RUN-CONTRACT.json"
    if not rc_p.is_file():
        return False, "missing_contract"
    try:
        rc_doc = json.loads(rc_p.read_text(encoding="utf-8"))
        rc = rc_doc.get("contract", rc_doc) if isinstance(rc_doc, dict) else None
        if not isinstance(rc, dict):
            return False, "read_or_schema_error"
    except Exception:
        return False, "read_or_schema_error"

    def _exact_int(d: Dict[str, Any], k: str) -> Optional[int]:
        v = d.get(k)
        return v if (type(v) is int) else None

    def _exact_float(d: Dict[str, Any], k: str) -> Optional[float]:
        v = d.get(k)
        if isinstance(v, bool) or (not isinstance(v, (int, float))):
            return None
        fv = float(v)
        return fv if math.isfinite(fv) else None

    try:
        if preset_path.is_file():
            pr = json.loads(preset_path.read_text(encoding="utf-8"))
            if "preset_sha256" in rc:
                if not isinstance(rc.get("preset_sha256"), str):
                    return False, "read_or_schema_error"
                if str(rc.get("preset_sha256")) != sha256_file(preset_path):
                    return False, "scientific_drift"
            tr = pr.get("training", {})
            rt = pr.get("runtime", {})
            pm = pr.get("prompt", {})
            dc = pr.get("dccm", {})
            for pr_k, rc_k in (
                ("warmup_steps", "warmup_steps"),
                ("epochs", "epochs"),
                ("world_size", "world_size"),
                ("micro_batch", "micro_batch"),
                ("gradient_accumulation", "gas"),
                ("global_batch", "global_batch"),
            ):
                if pr_k in tr:
                    ev = _exact_int(rc, rc_k)
                    if ev is None:
                        return False, "read_or_schema_error"
                    if ev != int(tr[pr_k]):
                        return False, "scientific_drift"
            for rk in ("allow_tf32", "deterministic"):
                if rk in rt:
                    if (rk not in rc) or (type(rc[rk]) is not bool):
                        return False, "read_or_schema_error"
                    if rc[rk] is not bool(rt[rk]):
                        return False, "scientific_drift"
            if "compile_blocks" in rt:
                cb_v = rc.get("compile_blocks_effective")
                if type(cb_v) is not bool:
                    return False, "read_or_schema_error"
                if cb_v is not bool(rt["compile_blocks"]):
                    return False, "scientific_drift"
            if "reduce_dtype" in rt:
                if not isinstance(rc.get("reduce_dtype"), str):
                    return False, "read_or_schema_error"
                if str(rc.get("reduce_dtype", "")) != str(rt["reduce_dtype"]):
                    return False, "scientific_drift"
            if "state_dropout" in pm:
                sd_v = _exact_float(rc, "state_dropout")
                if sd_v is None:
                    return False, "read_or_schema_error"
                if abs(sd_v - float(pm["state_dropout"])) > 1e-12:
                    return False, "scientific_drift"
            if isinstance(dc, dict) and dc:
                rc_dc = rc.get("dccm")
                if not isinstance(rc_dc, dict):
                    return False, "read_or_schema_error"
                for dk in ("coupling_budget", "interior_share", "alpha_interior", "alpha_boundary", "min_noise_scale", "min_simplex_weight"):
                    if dk in dc:
                        key = "coupling_budget_lambda" if dk == "coupling_budget" else dk
                        if key != dk and dk in rc_dc and key in rc_dc:
                            v_short = _exact_float(rc_dc, dk)
                            v_long = _exact_float(rc_dc, key)
                            if v_short is None or v_long is None or abs(v_short - v_long) > 1e-12:
                                return False, "read_or_schema_error"
                        dv = _exact_float(rc_dc, key if key in rc_dc else dk)
                        if dv is None:
                            return False, "read_or_schema_error"
                        if abs(dv - float(dc[dk])) > 1e-12:
                            return False, "scientific_drift"
                if "loss_mode" in dc:
                    if not isinstance(rc_dc.get("loss_mode"), str):
                        return False, "read_or_schema_error"
                    if str(rc_dc.get("loss_mode", "")) != str(dc["loss_mode"]):
                        return False, "scientific_drift"
                for bk in ("radial_beta_a", "radial_beta_b"):
                    if bk in dc:
                        bv = _exact_float(rc, bk)
                        if bv is None:
                            return False, "read_or_schema_error"
                        if abs(bv - float(dc[bk])) > 1e-12:
                            return False, "scientific_drift"
        pk_lr = _exact_float(rc, "peak_lr")
        mn_lr = _exact_float(rc, "min_lr")
        if pk_lr is None or mn_lr is None:
            return False, "read_or_schema_error"
        if abs(pk_lr - float(lr)) > 1e-12 or abs(mn_lr - float(min_lr)) > 1e-12:
            return False, "scientific_drift"
        ts_v = _exact_int(rc, "train_seed")
        if ts_v is None:
            return False, "read_or_schema_error"
        if ts_v != int(tseed):
            return False, "scientific_drift"
        return True, "ok"
    except Exception:
        return False, "read_or_schema_error"


def _planner_run_matches_normative_contract(
    run_dir: Path,
    *,
    preset_path: Path,
    lr: float,
    min_lr: float,
    tseed: int,
) -> bool:
    ok, _ = _planner_contract_status(run_dir, preset_path=preset_path, lr=lr, min_lr=min_lr, tseed=tseed)
    return ok


def _rebase_state_paths(obj: Any, old_root: str, new_root: str) -> Any:
    old_n = old_root.rstrip("/\\")
    new_n = new_root.rstrip("/\\")
    if not old_n or old_n == new_n:
        return obj
    if isinstance(obj, str):
        if obj == old_n:
            return new_n
        if obj.startswith(old_n + "/") or obj.startswith(old_n + "\\"):
            rest = obj[len(old_n) + 1 :]
            sep = "\\" if ("\\" in new_n and "/" not in new_n) else "/"
            return new_n + sep + rest.replace("\\", sep).replace("/", sep)
        return obj
    if isinstance(obj, list):
        return [_rebase_state_paths(x, old_n, new_n) for x in obj]
    if isinstance(obj, dict):
        return {k: _rebase_state_paths(v, old_n, new_n) for k, v in obj.items()}
    return obj


def _af_candidate_spec(
    *,
    name: str,
    design_label: str,
    epochs: int,
    total_steps: int,
    lr: float = 1e-4,
    min_lr: float = 2e-5,
    beta2: float = 0.95,
    grad_clip: float = 2.0,
    action_lambda_min: float = 0.5,
    action_lambda_max: float = 1.0,
    action_lambda_full_prob: float = 0.4,
    sigma_a_mode: str = "unclipped_full",
    action_lambda_emb_mode: str = "bell_log2",
    p_diag: float = 0.30,
    snr_diag_prob: float = 0.0,
    uniform_diag_prob: float = 0.70,
    causal_offdiag_st: int = 0,
    eef_cur_drop_prob: float = 0.0,
    hist_drop_prob: float = 0.15,
    m_d_drop_prob: float = 0.10,
    photometric_prob: float = 0.0,
    pad_static: int = 10,
    pad_wrist: int = 4,
) -> Dict[str, Any]:
    return {
        "name": name,
        "design_label": design_label,
        "epochs": int(epochs),
        "total_steps": int(total_steps),
        "lr": float(lr),
        "min_lr": float(min_lr),
        "beta2": float(beta2),
        "grad_clip": float(grad_clip),
        "action_lambda_min": float(action_lambda_min),
        "action_lambda_max": float(action_lambda_max),
        "action_lambda_full_prob": float(action_lambda_full_prob),
        "sigma_a_mode": str(sigma_a_mode),
        "action_lambda_emb_mode": str(action_lambda_emb_mode),
        "p_diag": float(p_diag),
        "snr_diag_prob": float(snr_diag_prob),
        "uniform_diag_prob": float(uniform_diag_prob),
        "causal_offdiag_st": int(causal_offdiag_st),
        "eef_cur_drop_prob": float(eef_cur_drop_prob),
        "hist_drop_prob": float(hist_drop_prob),
        "m_d_drop_prob": float(m_d_drop_prob),
        "photometric_prob": float(photometric_prob),
        "pad_static": int(pad_static),
        "pad_wrist": int(pad_wrist),
    }


def _af_spec_fingerprint(spec: Dict[str, Any], *, deterministic_train: Optional[bool] = None) -> str:
    keys = (
        "epochs",
        "total_steps",
        "lr",
        "min_lr",
        "beta2",
        "grad_clip",
        "action_lambda_min",
        "action_lambda_max",
        "action_lambda_full_prob",
        "sigma_a_mode",
        "action_lambda_emb_mode",
        "p_diag",
        "snr_diag_prob",
        "uniform_diag_prob",
        "eef_cur_drop_prob",
        "hist_drop_prob",
        "m_d_drop_prob",
        "photometric_prob",
        "pad_static",
        "pad_wrist",
    )
    payload: Dict[str, Any] = {
        "route_mode": "route1_ttok",
        "num_layers": 5,
        "d_action": 512,
        "ffn_future": 1280,
        "ffn_action": 1536,
        "state_cond_dim": 19,
        "single_tau_cond": True,
        "dual_horizon_10_5": True,
        "use_grip_uncertainty_2d": True,
        "action_target_mode": "aff6_unclipped",
        "action_lambda_mode": "wide_u_pos_v87",
        "action_loss_scale_mode": "two_sa_lambda_ref",
        "future_lambda_cond": True,
        "use_future_intent_kv": True,
        "use_action_live_vis_kv": True,
        "p_pair0": 0.5,
    }
    for k in keys:
        payload[k] = spec[k]
    payload["causal_offdiag_st"] = int(spec.get("causal_offdiag_st", 0))
    if deterministic_train is not None:
        payload["deterministic_train"] = bool(deterministic_train)
    return _canon_hash(payload)


def build_stage3_core_portfolio() -> List[Dict[str, Any]]:
    full_specs = [
        _af_candidate_spec(
            name="af_v3_17000",
            design_label="af_v31_dual10_5_bell_17000",
            epochs=3,
            total_steps=17000,
            min_lr=2e-5,
            p_diag=0.30,
            uniform_diag_prob=0.70,
            eef_cur_drop_prob=0.0,
            hist_drop_prob=0.15,
            m_d_drop_prob=0.10,
        ),
        _af_candidate_spec(
            name="af_v3_ep3",
            design_label="af_v31_dual10_5_bell_3ep",
            epochs=3,
            total_steps=0,
            min_lr=2e-5,
            p_diag=0.30,
            uniform_diag_prob=0.70,
            eef_cur_drop_prob=0.0,
            hist_drop_prob=0.15,
            m_d_drop_prob=0.10,
        ),
        _af_candidate_spec(
            name="af_v3_eef015",
            design_label="af_v31_dual10_5_bell_3ep_eef015",
            epochs=3,
            total_steps=0,
            min_lr=2e-5,
            p_diag=0.30,
            uniform_diag_prob=0.70,
            eef_cur_drop_prob=0.15,
            hist_drop_prob=0.15,
            m_d_drop_prob=0.10,
        ),
    ]
    sel_env = os.environ.get("AF_STAGE3_CANDIDATES", "").strip()
    if not sel_env:
        return full_specs
    wanted = [x.strip().lower() for x in sel_env.split(",") if x.strip()]
    by_n = {sp["name"]: sp for sp in full_specs}
    unknown = [w for w in wanted if w not in by_n]
    if unknown:
        raise ValueError(f"Unknown AF_STAGE3_CANDIDATES={unknown!r}; valid={list(by_n.keys())}")
    return [by_n[w] for w in wanted]


def _is_clean_af_candidate(rec: Dict[str, Any]) -> bool:
    sp = rec.get("spec") if isinstance(rec.get("spec"), dict) else {}
    return str(sp.get("action_lambda_emb_mode", "")) == "bell_log2"


def _candidate_max_seed_completed(rec: Dict[str, Any]) -> int:
    sc = rec.get("seed_completed")
    if isinstance(sc, dict) and sc:
        return max(int(v) for v in sc.values())
    ss = rec.get("seed_scores")
    if isinstance(ss, dict) and ss:
        return max(int(round(float(v) * 1000.0)) for v in ss.values())
    return 0


def _select_stage3_winner(
    cands: Sequence[Dict[str, Any]],
    *,
    near_tie_subtasks: int = 0,
    high_potential_seed_subtasks: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not cands:
        raise ValueError("Cannot select Stage 3 winner from empty candidate list")
    ordered = sorted(cands, key=lambda c: (-int(c["total_completed_3seeds"]), str(c.get("name", ""))))
    winner = ordered[0]
    best_tot = int(winner["total_completed_3seeds"])
    win_max_s = _candidate_max_seed_completed(winner)
    meta = {
        "rule_version": STAGE3_SELECTION_RULE_VERSION,
        "rule": "highest_mean3_deterministic_name_tiebreak",
        "screen": {"refine_p0": 1, "refine_p5": 1, "res_alpha_p0": 0.35,
                   "res_alpha_p5": 1.0, "noise_scale_a_p0": 1.0, "noise_scale_a_p5": 1.0,
                   "noise_scale_f": 1.0, "gripper": "off"},
        "raw_best_total_3seeds": int(best_tot),
        "raw_best_mean3": round(float(best_tot) / 3000.0, 4),
        "winner_name": str(winner["name"]),
        "winner_is_clean": _is_clean_af_candidate(winner),
        "winner_max_seed_completed": int(win_max_s),
    }
    return winner, meta


class ActionSketchH100Pipeline:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.repo_dir = Path(args.repo_dir).resolve()
        self.work_dir = Path(args.work_dir).resolve()
        self.logs_dir = self.work_dir / "logs"
        self.downloads_dir = self.work_dir / "downloads"
        self.raw_calvin_dir = self.work_dir / "raw_calvin"
        self.runs_dir = self.work_dir / "runs"
        self.archive_dir = self.runs_dir / "_archived"
        self.data_cache_dir = self.work_dir / "data_cache"
        self.cluster_dir = self.work_dir / "cluster_queue"
        self.q_pending = self.cluster_dir / "pending"
        self.q_claimed = self.cluster_dir / "claimed"
        self.q_done = self.cluster_dir / "done"
        self.q_workers = self.cluster_dir / "workers"
        self.state_path = self.work_dir / "pipeline_state.json"
        self.status_md_path = self.work_dir / "STATUS.md"
        self.host_tag = str(getattr(args, "host_tag_override", "") or "").strip() or _host_tag()
        self.worker_node_id = f"{self.host_tag}_p{os.getpid()}_{uuid.uuid4().hex[:6]}"
        self.is_helper: bool = False
        self._owns_primary_claim: bool = False
        self._primary_epoch: int = 0
        self._deferred_state_disk_freeze: bool = False
        self.session_id: str = f"sess_{self.worker_node_id}_{int(time.time())}"
        self._bound_primary_session_id: str = ""
        self._bound_primary_worker_id: str = ""
        self._primary_hb_stop = threading.Event()
        self._primary_lease_lost = threading.Event()
        self._primary_hb_thread: Optional[threading.Thread] = None
        self._active_child_procs_lock = threading.Lock()
        self._active_child_procs: set[Any] = set()
        self._stale_claim_timeout_s: float = 360.0
        self._primary_stale_timeout_s: float = 360.0
        self._takeover_lock_stale_s: float = 60.0
        self._cluster_poll_s: float = 1.0
        self._cluster_hb_interval_s: float = 15.0
        self._corrupt_pending_tries: Dict[str, int] = {}
        self._corrupt_done_tries: Dict[str, int] = {}
        self._host_ram_gib_override: Optional[float] = None
        self._job_seq: int = 0
        self._local_s1_lock = threading.Lock()
        self._local_s1_active: int = 0

        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.data_cache_dir.mkdir(parents=True, exist_ok=True)
        for qd in (self.cluster_dir, self.q_pending, self.q_claimed, self.q_done, self.q_workers):
            qd.mkdir(parents=True, exist_ok=True)

        num_gpus = int(args.num_gpus)
        if num_gpus < 1:
            raise ValueError(f"--num-gpus must be >= 1, got {num_gpus}")
        if (num_gpus < 8 or (num_gpus % 8) != 0) and (not bool(args.allow_non_8gpu)) and (not bool(getattr(args, "eval_deferred", False))):
            raise ValueError(
                f"Official H100 preset requires a multiple of 8 GPUs (8 or 16); got --num-gpus {num_gpus}. "
                "Pass --allow-non-8gpu (or --eval-deferred) only for non-8GPU evaluation or debugging."
            )
        self.slot_size = 8 if (num_gpus >= 8 and (num_gpus % 8) == 0) else num_gpus
        allowed_all = _resolve_allowed_gpu_ids(num_gpus)
        if len(allowed_all) < num_gpus:
            raise ValueError(
                f"CUDA_VISIBLE_DEVICES provides {len(allowed_all)} GPU(s), fewer than --num-gpus {num_gpus}."
            )
        self.allowed_all_gpus: List[str] = allowed_all[:num_gpus]
        self.gpu_slots: List[List[str]] = [
            self.allowed_all_gpus[i : i + self.slot_size]
            for i in range(0, len(self.allowed_all_gpus), self.slot_size)
        ]
        verify_non_colliding_seeds(SEEDS_9)

        self._acquire_pipeline_lock()
        try:
            self.python_exe = sys.executable
            self._active_child_log: Optional[Path] = None
            self._active_stage_label: str = ""
            self._heartbeat_interval_s: float = 900.0
            self.hf_token = os.environ.get("HF_TOKEN", "").strip() or None

            if self.is_helper:
                self.state: Dict[str, Any] = {}
                self.hf_sync = HuggingFaceResultsSync(
                    repo_id="", token="", remote_prefix="", work_dir=self.work_dir, enabled=False
                )
                self.ms = ModelScopeSync(
                    repo_id="", token="", remote_prefix="", work_dir=self.work_dir, enabled=False
                )
                self.sync = MultiTargetSync(hf_sync=self.hf_sync, ms_sync=self.ms)
                return

            self.state = self._load_or_init_state()
            self._init_primary_cluster_queue()
            self.hf_sync = HuggingFaceResultsSync(
                repo_id=str(getattr(args, "results_hf_repo", "") or ""),
                token=self.hf_token or "",
                remote_prefix=f"runs/{self.state['run_tag']}",
                work_dir=self.work_dir,
                enabled=(not bool(getattr(args, "skip_hf_results_upload", False))),
                forbidden_repo_id=str(getattr(args, "hf_repo_id", "") or ""),
            )
            self.ms = ModelScopeSync(
                repo_id=str(getattr(args, "ms_repo_id", "") or ""),
                token=os.environ.get("MS_TOKEN", ""),
                remote_prefix=f"h100_runs/{self.state['run_tag']}",
                work_dir=self.work_dir,
                enabled=(not bool(args.skip_ms_upload)),
            )
            self.sync = MultiTargetSync(hf_sync=self.hf_sync, ms_sync=self.ms)
        except BaseException:
            self.close()
            raise

    def _run_monitored(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path,
        log_path: Path,
        env: Optional[Dict[str, str]] = None,
        stage_label: str = "",
        stall_timeout_s: float = 5400.0,
    ) -> None:
        self._active_child_log = log_path
        self._active_stage_label = stage_label

        def _hb() -> None:
            if not self.sync.enabled:
                return
            tail_p = _write_log_tail_snapshot(log_path)
            hb_uploads: List[Tuple[Path, str]] = []
            if tail_p is not None:
                safe_lbl = re.sub(r"[^A-Za-z0-9._-]+", "_", stage_label or log_path.stem)
                hb_uploads.append((tail_p, f"logs/live_{safe_lbl}.tail.log"))
            self._save_and_report(f"Heartbeat {stage_label}", extra_uploads=hb_uploads, heartbeat_only=True)

        run_streaming(
            cmd,
            cwd=cwd,
            log_path=log_path,
            env=env,
            stage_label=stage_label,
            stall_timeout_s=stall_timeout_s,
            heartbeat_cb=(_hb if self.sync.enabled else None),
            heartbeat_interval_s=float(self._heartbeat_interval_s),
            cancel_event=self._primary_lease_lost,
            proc_registry=(self._active_child_procs_lock, self._active_child_procs),
        )
        if self._primary_lease_lost.is_set():
            raise JobCancelledError(f"[{stage_label}] Primary lease lost while running command.")
        self._active_child_log = None
        self._active_stage_label = ""

    def _try_create_primary_claim_atomic(self, claim_p: Path, payload: bytes) -> bool:
        tmp_p = claim_p.with_name(f".primary.claim.{self.worker_node_id}.tmp")
        try:
            fd = os.open(str(tmp_p), os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o644)
            try:
                if os.write(fd, payload) != len(payload):
                    raise OSError(errno.EIO, "Short primary claim write")
                sync_fd(fd)
            finally:
                os.close(fd)
            try:
                os.link(str(tmp_p), str(claim_p))
                return True
            except FileExistsError:
                return False
            except OSError:
                try:
                    fd2 = os.open(str(claim_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                    try:
                        if os.write(fd2, payload) != len(payload):
                            raise OSError(errno.EIO, "Short primary claim write")
                        sync_fd(fd2)
                    finally:
                        os.close(fd2)
                    return True
                except FileExistsError:
                    return False
        finally:
            tmp_p.unlink(missing_ok=True)

    @contextlib.contextmanager
    def _primary_takeover_guard(self, *, exclusive: bool = True):
        if not isinstance(self.cluster_dir, Path):
            yield
            return
        guard_path = self.cluster_dir / "primary.takeover"
        self.cluster_dir.mkdir(parents=True, exist_ok=True)
        with shared_guard(guard_path):
            yield

    def _max_primary_epoch(self, *, raise_on_io: bool = False) -> int:
        if not isinstance(self.cluster_dir, Path):
            return 0
        best = 0
        try:
            with os.scandir(self.cluster_dir) as entries:
                for p in entries:
                    m = re.fullmatch(r"primary\.epoch\.([0-9]+)\.claim", p.name)
                    if m:
                        best = max(best, int(m.group(1)))
        except OSError:
            if raise_on_io:
                raise
        return best

    def _assert_still_primary(self) -> None:
        if self.is_helper or (not self._owns_primary_claim):
            return
        _retry_cluster_io(self._check_primary_lease)

    def _check_primary_lease(self) -> None:
        claim_p = self.cluster_dir / "primary.claim"
        raw_txt = None
        last_fnf = None
        for _att in range(3):
            try:
                raw_txt = claim_p.read_text(encoding="utf-8")
                break
            except FileNotFoundError as exc:
                last_fnf = exc
                if _att < 2:
                    try:
                        os.listdir(str(self.cluster_dir))
                    except OSError:
                        pass
                    time.sleep(0.05)
        if raw_txt is None:
            raise RuntimeError(f"Lost Primary lease at {claim_p}: {last_fnf}") from last_fnf
        try:
            doc = json.loads(raw_txt)
        except (ValueError, TypeError) as exc:
            raise RuntimeError(f"Lost Primary lease at {claim_p}: {exc}") from exc
        if (not isinstance(doc, dict)) or doc.get("worker_node_id") != self.worker_node_id or doc.get("session_id") != self.session_id:
            raise RuntimeError(
                f"Lost Primary lease to {doc.get('worker_node_id') if isinstance(doc, dict) else type(doc).__name__} (expected {self.worker_node_id}); aborting to prevent split-brain!"
            )
        cur_ep = int(getattr(self, "_primary_epoch", 0) or 0)
        if cur_ep > 0 and isinstance(self.cluster_dir, Path):
            max_ep = self._max_primary_epoch(raise_on_io=True)
            if max_ep > cur_ep:
                raise RuntimeError(
                    f"Lost Primary lease to newer epoch {max_ep} (ours={cur_ep}); aborting to prevent split-brain!"
                )
            ep_p = self.cluster_dir / f"primary.epoch.{cur_ep}.claim"
            ep_raw = None
            ep_fnf = None
            for _att_ep in range(3):
                try:
                    ep_raw = ep_p.read_text(encoding="utf-8")
                    break
                except FileNotFoundError as exc:
                    ep_fnf = exc
                    if _att_ep < 2:
                        try:
                            os.listdir(str(self.cluster_dir))
                        except OSError:
                            pass
                        time.sleep(0.05)
            if ep_raw is None:
                raise RuntimeError(f"Lost Primary epoch claim {ep_p}: {ep_fnf}") from ep_fnf
            try:
                ep_doc = json.loads(ep_raw)
            except (ValueError, TypeError) as exc:
                raise RuntimeError(f"Lost Primary epoch claim {ep_p}: {exc}") from exc
            if (not isinstance(ep_doc, dict)) or ep_doc.get("worker_node_id") != self.worker_node_id or ep_doc.get("session_id") != self.session_id:
                raise RuntimeError(f"Lost Primary epoch {cur_ep} ownership; aborting to prevent split-brain!")

    def _acquire_pipeline_lock(self) -> None:
        cluster_role = str(getattr(self.args, "cluster_role", "auto") or "auto").strip().lower()
        if cluster_role not in ("auto", "primary", "helper"):
            raise ValueError(f"Unsupported --cluster-role={cluster_role!r}")

        detected_node_rank: Optional[int] = None
        for rank_env in (
            "ARNOLD_ID",
            "MLP_ROLE_INDEX",
            "BYTED_NODE_RANK",
            "PET_NODE_RANK",
            "NODE_RANK",
            "RANK",
            "SLURM_NODEID",
            "SLURM_PROCID",
            "GROUP_RANK",
            "OMPI_COMM_WORLD_RANK",
        ):
            raw_r = os.environ.get(rank_env, "").strip()
            if raw_r.isdigit():
                detected_node_rank = int(raw_r)
                break
        if cluster_role == "auto" and detected_node_rank is not None and detected_node_rank > 0:
            cluster_role = "helper"

        alloc_job_id = ""
        for jenv in ("ARNOLD_TRIAL_ID", "ARNOLD_JOB_ID", "BYTED_JOB_ID", "MLP_TASK_ID", "SLURM_JOB_ID", "VOLCANO_JOB_NAME"):
            jv = os.environ.get(jenv, "").strip()
            if jv:
                alloc_job_id = f"{jenv}:{jv}"
                break
        self._alloc_job_id = alloc_job_id
        self._attempt_uuid = os.environ.get("ACTIONSKETCH_ATTEMPT_UUID", "").strip()
        if self._attempt_uuid and not re.fullmatch(r"[0-9a-f]{32}", self._attempt_uuid):
            raise ValueError("ACTIONSKETCH_ATTEMPT_UUID must be a fresh 32-character lowercase hex UUID shared by this launch")

        if cluster_role == "helper":
            self.is_helper = True
            print(
                f"[CLUSTER] Started in HELPER role on host={self.host_tag} (node_rank={detected_node_rank}, job={alloc_job_id or 'none'}) "
                f"({len(self.gpu_slots)} x {self.slot_size}-GPU slot(s))",
                flush=True,
            )
            return

        claim_p = self.cluster_dir / "primary.claim"
        hb_p = self.cluster_dir / "primary_heartbeat.json"
        for _ in range(16):
            claim_doc_init = {
                "host": self.host_tag,
                "pid": os.getpid(),
                "worker_node_id": self.worker_node_id,
                "session_id": self.session_id,
                "job_id": alloc_job_id,
                "utc": _utc_now(),
                "ts": time.time(),
            }
            if self._attempt_uuid:
                claim_doc_init["attempt_uuid"] = self._attempt_uuid
            payload = json.dumps(claim_doc_init).encode("utf-8")
            init_won = False
            with self._primary_takeover_guard(exclusive=True):
                if not claim_p.is_file():
                    next_ep = self._max_primary_epoch() + 1
                    claim_doc_ep = dict(claim_doc_init, epoch=next_ep)
                    ep_bytes = json.dumps(claim_doc_ep).encode("utf-8")
                    ep_p = self.cluster_dir / f"primary.epoch.{next_ep}.claim"
                    if self._try_create_primary_claim_atomic(ep_p, ep_bytes):
                        if self._try_create_primary_claim_atomic(claim_p, ep_bytes):
                            self._primary_epoch = next_ep
                            init_won = True
                        elif self._max_primary_epoch() == next_ep:
                            atomic_write_json(claim_p, claim_doc_ep)
                            self._primary_epoch = next_ep
                            init_won = True
            if init_won:
                self.is_helper = False
                self._owns_primary_claim = True
                return
            holder: Dict[str, Any] = {}
            for _rd in range(6):
                try:
                    txt = claim_p.read_text(encoding="utf-8").strip()
                    if txt:
                        holder = json.loads(txt)
                        break
                except Exception:
                    pass
                time.sleep(0.2)
            hb_doc: Dict[str, Any] = {}
            hb_mtime_val = 0.0
            hb_io_err = False
            for _hb_r in range(3):
                try:
                    raw_hb_txt = hb_p.read_text(encoding="utf-8")
                    cand_hb = json.loads(raw_hb_txt)
                    if isinstance(cand_hb, dict):
                        hb_doc = cand_hb
                        hb_mtime_val = float(hb_p.stat().st_mtime)
                    else:
                        hb_io_err = True
                    break
                except FileNotFoundError:
                    if _hb_r < 2:
                        try:
                            os.listdir(str(self.cluster_dir))
                        except OSError:
                            pass
                        time.sleep(0.05)
                    continue
                except Exception:
                    hb_io_err = True
                    break
            if hb_io_err:
                time.sleep(0.3)
                continue
            holder_host = str(holder.get("host", ""))
            holder_pid = int(holder.get("pid", 0) or 0)
            last_ts = float(holder.get("ts", 0.0) or 0.0)
            if hb_doc.get("worker_node_id") == holder.get("worker_node_id") and holder.get("worker_node_id"):
                last_ts = max(last_ts, float(hb_doc.get("ts", 0.0) or 0.0), hb_mtime_val)
            try:
                claim_mtime_val = float(claim_p.stat().st_mtime)
                last_ts = max(last_ts, claim_mtime_val)
            except OSError:
                continue
            age_s = max(0.0, time.time() - last_ts)

            if (not holder_host) and age_s < self._primary_stale_timeout_s:
                time.sleep(0.3)
                continue

            if holder_host == self.host_tag:
                if holder_pid > 0 and _pid_alive_local(holder_pid):
                    self.close()
                    raise RuntimeError(
                        f"Another pipeline runner (pid={holder_pid}) on host {self.host_tag} already holds {claim_p}! Refusing concurrent execution."
                    )
                if self._atomic_takeover_stale_primary(claim_p, hb_p, payload, holder):
                    print(f"[CLUSTER] Replaced stale same-host primary claim (pid={holder_pid} dead).", flush=True)
                    self.is_helper = False
                    self._owns_primary_claim = True
                    return
                continue

            if holder_host and age_s < self._primary_stale_timeout_s:
                holder_job = str(holder.get("job_id", "") or "")
                if detected_node_rank == 0:
                    holder_sid = str(holder.get("session_id", "") or "")
                    holder_wid = str(holder.get("worker_node_id", "") or "")
                    has_terminal_proof = False
                    if holder_sid:
                        for term_name in ("PIPELINE_DONE.json", "PIPELINE_FAILED.json"):
                            tp = self.cluster_dir / term_name
                            try:
                                if tp.is_file():
                                    tdoc = json.loads(tp.read_text(encoding="utf-8"))
                                    if isinstance(tdoc, dict) and str(tdoc.get("session_id", "")) == holder_sid:
                                        has_terminal_proof = True
                                        break
                            except Exception:
                                pass
                    if has_terminal_proof:
                        if self._atomic_takeover_stale_primary(
                            claim_p,
                            hb_p,
                            payload,
                            holder,
                            allow_dead_job_takeover=True,
                            expected_hb_ts=float(hb_doc.get("ts", 0.0) or 0.0),
                        ):
                            print(
                                f"[CLUSTER] Replaced exited prior Primary ({holder_job or holder_host} -> {alloc_job_id or self.host_tag}) on rank-0 launch.",
                                flush=True,
                            )
                            self.is_helper = False
                            self._owns_primary_claim = True
                            return
                        continue
                    init_hb_ts = float(hb_doc.get("ts", 0.0) or 0.0)
                    init_hb_mt = hb_mtime_val
                    init_cl_mt = claim_mtime_val
                    wait_poll = min(2.0, max(0.05, float(self._cluster_poll_s)))
                    wait_deadline = time.monotonic() + max(1.0, float(self._primary_stale_timeout_s) - age_s + 2.0)
                    print(
                        f"[CLUSTER] Rank-0 launch observed prior Primary on {holder_host} (job={holder_job}, pid={holder_pid}, age={age_s:.1f}s); "
                        f"waiting up to {max(0.0, float(self._primary_stale_timeout_s) - age_s):.0f}s to distinguish live duplicate from preempted host.",
                        flush=True,
                    )
                    stale_ready = False
                    while time.monotonic() < wait_deadline:
                        time.sleep(wait_poll)
                        try:
                            cur_cl_txt = claim_p.read_text(encoding="utf-8").strip()
                            cur_cl = json.loads(cur_cl_txt) if cur_cl_txt else {}
                            cur_cl_mt = float(claim_p.stat().st_mtime)
                        except FileNotFoundError:
                            stale_ready = True
                            break
                        except Exception:
                            continue
                        if str(cur_cl.get("worker_node_id", "")) != holder_wid or str(cur_cl.get("session_id", "")) != holder_sid:
                            stale_ready = True
                            break
                        if holder_sid:
                            term_now = False
                            for term_name in ("PIPELINE_DONE.json", "PIPELINE_FAILED.json"):
                                tp = self.cluster_dir / term_name
                                try:
                                    if tp.is_file():
                                        tdoc = json.loads(tp.read_text(encoding="utf-8"))
                                        if isinstance(tdoc, dict) and str(tdoc.get("session_id", "")) == holder_sid:
                                            term_now = True
                                            break
                                except Exception:
                                    pass
                            if term_now:
                                stale_ready = True
                                break
                        cur_hb_ts = init_hb_ts
                        cur_hb_mt = init_hb_mt
                        try:
                            chb = json.loads(hb_p.read_text(encoding="utf-8"))
                            if isinstance(chb, dict) and str(chb.get("worker_node_id", "")) == holder_wid:
                                cur_hb_ts = float(chb.get("ts", 0.0) or 0.0)
                                cur_hb_mt = float(hb_p.stat().st_mtime)
                        except FileNotFoundError:
                            pass
                        except Exception:
                            continue
                        if cur_hb_ts > init_hb_ts + 1e-6 or cur_hb_mt > init_hb_mt + 1e-6 or cur_cl_mt > init_cl_mt + 1e-6:
                            self.close()
                            raise RuntimeError(
                                f"DUPLICATE_RANK0_PRIMARY_ACTIVE: Rank-0 launch observed advancing heartbeat from live Primary on {holder_host} "
                                f"(job={holder_job}, pid={holder_pid}); refusing split-brain!"
                            )
                        cur_last = max(float(cur_cl.get("ts", 0.0) or 0.0), cur_cl_mt, cur_hb_ts, cur_hb_mt)
                        if (time.time() - cur_last) >= float(self._primary_stale_timeout_s):
                            stale_ready = True
                            break
                    if stale_ready:
                        continue
                    self.close()
                    raise RuntimeError(
                        f"DUPLICATE_RANK0_PRIMARY_ACTIVE: Rank-0 launch refuses to take over or self-demote while prior Primary on {holder_host} "
                        f"(job={holder_job}, pid={holder_pid}, age={age_s:.1f}s < {self._primary_stale_timeout_s:.0f}s) has no terminal exit proof!"
                    )
                if cluster_role == "primary":
                    self.close()
                    raise RuntimeError(
                        f"Primary lease is held by active remote host {holder_host} (pid={holder_pid}, age={age_s:.1f}s)!"
                    )
                self.is_helper = True
                self._bound_primary_worker_id = str(holder.get("worker_node_id", ""))
                self._bound_primary_epoch = holder.get("epoch")
                self._bound_primary_session_id = str(holder.get("session_id", "")) if (
                    holder.get("attempt_uuid", "") == self._attempt_uuid and holder_job == alloc_job_id
                ) else ""
                print(
                    f"[CLUSTER] Detected active Primary on remote host={holder_host} (age={age_s:.1f}s) -> "
                    f"joining as HELPER worker on host={self.host_tag} ({len(self.gpu_slots)} x {self.slot_size}-GPU slot(s))",
                    flush=True,
                )
                return

            if self._atomic_takeover_stale_primary(claim_p, hb_p, payload, holder):
                self.is_helper = False
                self._owns_primary_claim = True
                return
        self.close()
        raise RuntimeError(f"Failed to negotiate primary/helper lease at {claim_p} after retries.")

    def _atomic_takeover_stale_primary(
        self,
        claim_p: Path,
        hb_p: Path,
        new_payload: bytes,
        expected_holder: Dict[str, Any],
        *,
        allow_dead_job_takeover: bool = False,
        expected_hb_ts: float = 0.0,
    ) -> bool:
        real_fs = isinstance(self.cluster_dir, Path) and hasattr(os, "open")
        lock_dir = self.cluster_dir / "primary.takeover.lockdir"
        owner_p = lock_dir / "owner.json"
        takeover_stale_s = float(getattr(self, "_takeover_lock_stale_s", 60.0))
        _uuid_mod = globals().get("uuid")
        takeover_nonce = _uuid_mod.uuid4().hex if _uuid_mod is not None else f"{self.worker_node_id}_{time.time()}"
        acquired = False
        lock_acquired_ts = 0.0
        owner_recorded = False
        takeover_guard = None
        if real_fs:
            takeover_guard = self._primary_takeover_guard(exclusive=True)
            try:
                takeover_guard.__enter__()
            except OSError:
                return False
        try:
            for _ in range(12):
                try:
                    os.mkdir(str(lock_dir))
                    lock_acquired_ts = float(time.time())
                    atomic_write_json(
                        owner_p,
                        {"worker_node_id": self.worker_node_id, "ts": lock_acquired_ts, "nonce": takeover_nonce},
                    )
                    try:
                        owner_recorded = bool(owner_p.is_file())
                    except OSError:
                        owner_recorded = False
                    acquired = True
                    break
                except FileExistsError:
                    try:
                        st_lk = lock_dir.stat()
                        lk_age = max(0.0, time.time() - float(st_lk.st_mtime))
                        if lk_age >= takeover_stale_s:
                            o_doc: Dict[str, Any] = {}
                            try:
                                o_doc = json.loads(owner_p.read_text(encoding="utf-8"))
                            except Exception:
                                pass
                            o_ts = float(o_doc.get("ts", 0.0) or 0.0)
                            if o_ts <= 0.0 or (time.time() - o_ts) >= takeover_stale_s:
                                stale_dir = self.cluster_dir / f"primary.takeover.stale.{self.worker_node_id}"
                                try:
                                    if lock_dir.stat().st_ino == st_lk.st_ino:
                                        os.rename(str(lock_dir), str(stale_dir))
                                        shutil.rmtree(stale_dir, ignore_errors=True)
                                except OSError:
                                    pass
                    except OSError:
                        pass
                    time.sleep(0.15)
            if not acquired:
                return False

            def _takeover_still_ours() -> bool:
                if (time.time() - lock_acquired_ts) >= (0.5 * takeover_stale_s):
                    return False
                if owner_recorded:
                    try:
                        if not owner_p.is_file():
                            return False
                        cur_own = json.loads(owner_p.read_text(encoding="utf-8"))
                        if (
                            not isinstance(cur_own, dict)
                            or cur_own.get("worker_node_id") != self.worker_node_id
                            or cur_own.get("nonce") != takeover_nonce
                        ):
                            return False
                    except Exception:
                        return False
                return True

            try:
                claim_exists = claim_p.is_file()
            except OSError:
                return False
            if not claim_exists:
                if not _takeover_still_ours():
                    return False
                if real_fs:
                    max_ep = 0
                    try:
                        for ep_f in self.cluster_dir.glob("primary.epoch.*.claim"):
                            parts = ep_f.name.split(".")
                            if len(parts) == 4 and parts[2].isdigit():
                                max_ep = max(max_ep, int(parts[2]))
                    except OSError:
                        return False
                    next_ep = max_ep + 1
                    try:
                        doc_np = json.loads(new_payload.decode("utf-8")) if new_payload else {}
                    except Exception:
                        doc_np = {}
                    doc_np["epoch"] = next_ep
                    ep_bytes = json.dumps(doc_np).encode("utf-8")
                    ep_p = self.cluster_dir / f"primary.epoch.{next_ep}.claim"
                    if not self._try_create_primary_claim_atomic(ep_p, ep_bytes):
                        return False
                    if (self.cluster_dir / f"primary.epoch.{next_ep + 1}.claim").exists():
                        return False
                    atomic_write_json(claim_p, doc_np)
                    self._primary_epoch = next_ep
                    return True
                return self._try_create_primary_claim_atomic(claim_p, new_payload)
            try:
                cur = json.loads(claim_p.read_text(encoding="utf-8"))
            except OSError:
                return False
            except Exception:
                cur = {}
            if not isinstance(cur, dict):
                cur = {}
            exp_wid = str(expected_holder.get("worker_node_id", ""))
            exp_sid = str(expected_holder.get("session_id", ""))
            if exp_wid and (cur.get("worker_node_id") != exp_wid or cur.get("session_id") != exp_sid):
                return False
            cur_host = str(cur.get("host", ""))
            cur_pid = int(cur.get("pid", 0) or 0)
            still_stale = False
            if cur_host == self.host_tag:
                still_stale = (cur_pid <= 0) or (not _pid_alive_local(cur_pid))
            else:
                last_ts = float(cur.get("ts", 0.0) or 0.0)
                try:
                    last_ts = max(last_ts, float(claim_p.stat().st_mtime))
                except OSError:
                    return False
                hb_doc_t = None
                hb_mtime_t = 0.0
                hb_found = False
                for _hb_i in range(3):
                    try:
                        raw_hb = hb_p.read_text(encoding="utf-8")
                        cand_hb = json.loads(raw_hb)
                        if not isinstance(cand_hb, dict):
                            return False
                        hb_mtime_t = float(hb_p.stat().st_mtime)
                        hb_doc_t = cand_hb
                        hb_found = True
                        break
                    except FileNotFoundError:
                        if _hb_i < 2:
                            _ld = getattr(os, "listdir", None)
                            if _ld is not None:
                                try:
                                    _ld(str(hb_p.parent))
                                except OSError:
                                    pass
                            _sl = getattr(time, "sleep", None)
                            if _sl is not None:
                                _sl(0.05)
                        continue
                    except Exception:
                        return False
                if hb_found and hb_doc_t is not None:
                    cur_wid = cur.get("worker_node_id")
                    if (not cur_wid) or hb_doc_t.get("worker_node_id") == cur_wid:
                        last_ts = max(last_ts, float(hb_doc_t.get("ts", 0.0) or 0.0), hb_mtime_t)
                still_stale = (time.time() - last_ts) >= float(self._primary_stale_timeout_s)
                if (not still_stale) and allow_dead_job_takeover:
                    cur_sid = str(cur.get("session_id", "") or "")
                    has_terminal_proof = False
                    if cur_sid:
                        for term_name in ("PIPELINE_DONE.json", "PIPELINE_FAILED.json"):
                            tp = self.cluster_dir / term_name
                            try:
                                if tp.is_file():
                                    tdoc = json.loads(tp.read_text(encoding="utf-8"))
                                    if isinstance(tdoc, dict) and str(tdoc.get("session_id", "")) == cur_sid:
                                        has_terminal_proof = True
                                        break
                            except Exception:
                                pass
                    hb_advanced = (
                        hb_found
                        and hb_doc_t is not None
                        and float(expected_hb_ts or 0.0) > 0.0
                        and float(hb_doc_t.get("ts", 0.0) or 0.0) > float(expected_hb_ts) + 1e-6
                    )
                    still_stale = (
                        has_terminal_proof
                        and (not hb_advanced)
                        and str(cur.get("worker_node_id", "")) == str(expected_holder.get("worker_node_id", ""))
                    )
            if not still_stale:
                return False
            if not _takeover_still_ours():
                return False
            if real_fs:
                cur_ep = int(cur.get("epoch", 0) or 0)
                max_ep = 0
                try:
                    for ep_f in self.cluster_dir.glob("primary.epoch.*.claim"):
                        parts = ep_f.name.split(".")
                        if len(parts) == 4 and parts[2].isdigit():
                            max_ep = max(max_ep, int(parts[2]))
                except OSError:
                    return False
                if max_ep > cur_ep:
                    ep_hi_p = self.cluster_dir / f"primary.epoch.{max_ep}.claim"
                    try:
                        ep_hi_doc = json.loads(ep_hi_p.read_text(encoding="utf-8"))
                        ep_hi_mtime = float(ep_hi_p.stat().st_mtime)
                    except OSError:
                        return False
                    except Exception:
                        ep_hi_doc = {}
                        try:
                            ep_hi_mtime = float(ep_hi_p.stat().st_mtime)
                        except OSError:
                            return False
                    ep_hi_host = str(ep_hi_doc.get("host", "") or "") if isinstance(ep_hi_doc, dict) else ""
                    ep_hi_pid = int(ep_hi_doc.get("pid", -1) or -1) if isinstance(ep_hi_doc, dict) else -1
                    ep_hi_ts = float(ep_hi_doc.get("ts", 0.0) or 0.0) if isinstance(ep_hi_doc, dict) else 0.0
                    ep_hi_stale = False
                    if ep_hi_host and ep_hi_host == self.host_tag:
                        ep_hi_stale = (ep_hi_pid <= 0) or (not _pid_alive_local(ep_hi_pid))
                    else:
                        ep_hi_stale = (time.time() - max(ep_hi_ts, ep_hi_mtime)) >= float(self._primary_stale_timeout_s)
                    if not ep_hi_stale:
                        return False
                next_ep = max(cur_ep, max_ep) + 1
                try:
                    doc_np = json.loads(new_payload.decode("utf-8")) if new_payload else {}
                except Exception:
                    doc_np = {}
                doc_np["epoch"] = next_ep
                ep_bytes = json.dumps(doc_np).encode("utf-8")
                ep_p = self.cluster_dir / f"primary.epoch.{next_ep}.claim"
                if not self._try_create_primary_claim_atomic(ep_p, ep_bytes):
                    return False
                if (self.cluster_dir / f"primary.epoch.{next_ep + 1}.claim").exists():
                    return False
                atomic_write_json(claim_p, doc_np)
                self._primary_epoch = next_ep
                return True
            claim_p.unlink(missing_ok=True)
            if not _takeover_still_ours():
                return False
            hb_p.unlink(missing_ok=True)
            if not _takeover_still_ours():
                return False
            return self._try_create_primary_claim_atomic(claim_p, new_payload)
        finally:
            if acquired:
                try:
                    if owner_p.is_file():
                        cur_o = json.loads(owner_p.read_text(encoding="utf-8"))
                        if cur_o.get("worker_node_id") == self.worker_node_id and cur_o.get("nonce") == takeover_nonce:
                            shutil.rmtree(lock_dir, ignore_errors=True)
                except Exception:
                    pass
            if takeover_guard is not None:
                takeover_guard.__exit__(None, None, None)

    def _check_prior_claim(self, path: Path) -> None:
        try:
            job = json.loads(_retry_cluster_io(lambda: path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return
        if not isinstance(job, dict) or self._is_shared_train_job(job):
            raise RuntimeError(f"Prior training claim {path.name} has no verified exit. Refusing concurrent writes.")

    def _init_primary_cluster_queue(self) -> None:
        with self._primary_takeover_guard(exclusive=True):
            self._assert_still_primary()
            for qd in (self.q_pending, self.q_claimed, self.q_done):
                for p in qd.glob("*"):
                    if p.is_file():
                        if qd == self.q_claimed and p.suffix == ".json":
                            self._check_prior_claim(p)
                        p.unlink(missing_ok=True)
            for sig_name in ("PIPELINE_DONE.json", "PIPELINE_FAILED.json"):
                (self.cluster_dir / sig_name).unlink(missing_ok=True)
        self._primary_lease_lost.clear()
        self._write_primary_heartbeat()
        self._primary_hb_stop.clear()

        def _hb_loop() -> None:
            while not self._primary_hb_stop.wait(timeout=max(0.1, float(self._cluster_hb_interval_s))):
                try:
                    self._write_primary_heartbeat()
                except OSError as exc:
                    with contextlib.suppress(OSError, ValueError):
                        print(f"[CLUSTER WARN] Primary heartbeat write failed: {exc}", flush=True)
                except Exception:
                    self._primary_lease_lost.set()
                    break

        self._primary_hb_thread = threading.Thread(target=_hb_loop, daemon=True)
        self._primary_hb_thread.start()

    def _write_primary_heartbeat(self) -> None:
        with self._primary_takeover_guard(exclusive=False):
            self._assert_still_primary()
            atomic_write_json(
                self.cluster_dir / "primary_heartbeat.json",
                {
                    "host": self.host_tag,
                    "pid": os.getpid(),
                    "worker_node_id": self.worker_node_id,
                    "session_id": self.session_id,
                    "epoch": int(getattr(self, "_primary_epoch", 0) or 0),
                    "run_tag": self.state.get("run_tag", ""),
                    "utc": _utc_now(),
                    "ts": time.time(),
                },
            )
            try:
                os.utime(str(self.cluster_dir / "primary.claim"), None)
            except OSError:
                pass

    @contextlib.contextmanager
    def _job_commit_guard(self, job_id: str):
        base_d = getattr(self, "cluster_dir", None)
        if not isinstance(base_d, Path):
            q_c = getattr(self, "q_claimed", None)
            base_d = q_c.parent if isinstance(q_c, Path) else None
        if not isinstance(base_d, Path):
            yield
            return
        lock_dir = base_d / "commit_locks"
        safe_jid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(job_id))[:80]
        lock_p = lock_dir / f"commit_{safe_jid}"
        lock_dir.mkdir(parents=True, exist_ok=True)
        with shared_guard(lock_p):
            yield

    def _is_shared_train_job(self, job_doc: Dict[str, Any]) -> bool:
        if job_doc.get("reclaim_stage1_dir") or job_doc.get("reclaim_af_dir"):
            return True
        cmd = job_doc.get("cmd") or ()
        return any(isinstance(tok, str) and tok.endswith("train_gripper.py") for tok in cmd)

    @staticmethod
    def _job_claim_matches(path: Path, job_id: str, attempt_id: int, session_id: str) -> bool:
        try:
            doc = json.loads(_retry_cluster_io(lambda: path.read_text(encoding="utf-8")))
            return (
                isinstance(doc, dict)
                and str(doc.get("job_id", "")) == job_id
                and int(doc.get("attempt_id", -1)) == attempt_id
                and (not session_id or str(doc.get("session_id", "")) == session_id)
            )
        except (FileNotFoundError, ValueError, TypeError, OverflowError):
            return False

    def _shared_train_worker_proven_dead(self, old_wid: Optional[str]) -> bool:
        if not old_wid:
            return False
        wf_old = self.q_workers / f"{old_wid}.json"
        try:
            if not wf_old.is_file():
                return False
            wdoc_old = json.loads(wf_old.read_text(encoding="utf-8"))
            if not isinstance(wdoc_old, dict):
                return False
            if str(wdoc_old.get("worker_node_id", "") or "") != str(old_wid):
                return False
            w_sid = str(wdoc_old.get("session_id", "") or "")
            if not w_sid:
                return False
            return w_sid == self.session_id and wdoc_old.get("status") == "idle"
        except (OSError, ValueError, TypeError):
            return False

    def _write_state_if_unfrozen(self) -> None:
        if not bool(getattr(self, "_deferred_state_disk_freeze", False)):
            atomic_write_json(self.state_path, self.state)

    def _active_helper_slot_count(self) -> int:
        total = 0
        now = time.time()
        for wf in self.q_workers.glob("*.json"):
            try:
                doc = json.loads(wf.read_text(encoding="utf-8"))
                if str(doc.get("session_id", "")) != self.session_id:
                    continue
                ts = max(float(doc.get("ts", 0.0) or 0.0), float(wf.stat().st_mtime))
                if (now - ts) < self._primary_stale_timeout_s:
                    total += max(1, int(doc.get("num_slots", 1)))
            except Exception:
                continue
        return total

    def _total_cluster_slots(self) -> int:
        return len(self.gpu_slots) + self._active_helper_slot_count()

    def _max_local_stage1_slots(self) -> int:
        if len(self.gpu_slots) < 2:
            return 1
        ram_gib = self._host_ram_gib_override if self._host_ram_gib_override is not None else _host_ram_gib()
        return 2 if (ram_gib is not None and float(ram_gib) >= 1000.0) else 1

    def _can_parallel_stage1(self) -> bool:
        return (self._max_local_stage1_slots() + self._active_helper_slot_count()) >= 2

    def _stop_active_commands(self) -> None:
        with self._active_child_procs_lock:
            active = tuple(self._active_child_procs)
        for proc in active:
            _terminate_proc_group(proc, grace_s=5.0)

    def _join_slot_threads(self, threads: Sequence[threading.Thread]) -> None:
        started = [thread for thread in threads if thread.ident is not None]
        try:
            for thread in started:
                thread.join()
        except (PipelineStop, KeyboardInterrupt):
            self._stop_active_commands()
            for thread in started:
                thread.join()
            raise

    def close(self) -> None:
        self._primary_hb_stop.set()
        if self._primary_hb_thread is not None:
            self._primary_hb_thread.join(timeout=3.0)
            self._primary_hb_thread = None
        if self._owns_primary_claim and (not self.is_helper):
            claim_p = self.cluster_dir / "primary.claim"
            hb_p = self.cluster_dir / "primary_heartbeat.json"
            try:
                with self._primary_takeover_guard(exclusive=True):
                    cur_ep = int(getattr(self, "_primary_epoch", 0) or 0)
                    no_newer_ep = (cur_ep == 0) or (self._max_primary_epoch() <= cur_ep)
                    if no_newer_ep and claim_p.is_file():
                        doc = json.loads(claim_p.read_text(encoding="utf-8"))
                        if doc.get("worker_node_id") == self.worker_node_id and doc.get("session_id") == self.session_id:
                            claim_p.unlink(missing_ok=True)
                            hb_p.unlink(missing_ok=True)
            except Exception:
                pass
            self._owns_primary_claim = False

    def _get_repo_git_sha(self) -> str:
        return _repo_git_sha(self.repo_dir)

    def _canonical_sequences_sha(self) -> Optional[str]:
        seq_p = self.repo_dir / "data" / "calvin" / "sequences_original1000.json"
        if seq_p.is_file():
            try:
                if str(self.repo_dir) not in sys.path:
                    sys.path.insert(0, str(self.repo_dir))
                from actionsketch.eval_utils import canonical_sequences_sha256, load_calvin_sequences_json

                seqs = load_calvin_sequences_json(seq_p)
                return canonical_sequences_sha256(seqs[:1000])
            except Exception:
                return sha256_file(seq_p)
        s0_sha = self.state.get("stage0", {}).get("sequences_sha256")
        if _is_valid_sha256(s0_sha):
            return str(s0_sha)
        return None

    def _load_or_init_state(self) -> Dict[str, Any]:
        cur_sha = self._get_repo_git_sha()
        if self.state_path.is_file():
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
            msg = _check_state_identity(self.args, self.state_path, st, cur_sha)
            st.setdefault("pending_uploads", [])
            st.setdefault("blocked_missing_uploads", [])
            st.setdefault("uploaded_manifest", {})
            st.setdefault("uploaded_manifest_by_target", {})
            st.setdefault("repo_git_sha_history", [])
            locked_sha = st.get("locked_repo_git_sha") or st.get("repo_git_sha")
            if msg:
                print(f"[WARN] {msg}", flush=True)
                st["repo_git_sha_history"].append({"utc": _utc_now(), "from": locked_sha, "to": cur_sha})
            st.setdefault("locked_repo_git_sha", cur_sha)
            explicit_rebase = str(getattr(self.args, "rebase_work_root", "") or "").strip()
            prev_wd = explicit_rebase or str(st.get("work_dir", "") or "").strip()
            cur_wd = str(self.work_dir)
            defer_disk_write = bool(getattr(self.args, "eval_deferred", False)) and bool(st.get("train_only_no_egl", False))
            if defer_disk_write:
                self._deferred_state_disk_freeze = True
            if prev_wd and prev_wd != cur_wd and (bool(explicit_rebase) or bool(getattr(self.args, "eval_deferred", False))):
                st = _rebase_state_paths(st, prev_wd, cur_wd)
                st["work_dir"] = cur_wd
                st.setdefault("work_dir_rebase_history", []).append(
                    {"utc": _utc_now(), "from": prev_wd, "to": cur_wd, "explicit": bool(explicit_rebase)}
                )
                if not defer_disk_write:
                    atomic_write_json(self.state_path, st)
                print(f"[REBASE] Rebased state work_dir paths: {prev_wd} -> {cur_wd}", flush=True)
            else:
                st.setdefault("work_dir", cur_wd)
            return st
        tag = self.args.run_tag.strip() if self.args.run_tag else f"h100_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        st = {
            "schema_version": 4,
            "run_tag": tag,
            "work_dir": str(self.work_dir),
            "locked_repo_git_sha": cur_sha,
            "repo_git_sha": cur_sha,
            "repo_git_sha_history": [],
            "created_utc": _utc_now(),
            "updated_utc": _utc_now(),
            "current_stage": "init",
            "policy": {
                "allow_stage3_best_on_miss": bool(self.args.allow_stage3_best_on_miss),
                "allow_fallback_outside_gate": bool(self.args.allow_fallback_outside_gate),
                "allow_p5only_fallback": bool(getattr(self.args, "allow_p5only_fallback", False)),
                "af_rescue_gain_margin": float(getattr(self.args, "af_rescue_gain_margin", 0.011)),
                "allowed_nsa_values": list(ALLOWED_NSA_VALUES),
            },
            "stage0": {"done": False},
            "stage1": {"done": False, "attempts": []},
            "stage2": {"done": False},
            "stage3": {"done": False, "candidates": []},
            "stage4": {"done": False, "step4a": [], "step4b": [], "step4c_seeds": {}},
            "stage5": {"done": False, "ckpts_eval": [], "decode_sweep": [], "final_9seed": {}},
            "pending_uploads": [],
            "blocked_missing_uploads": [],
            "uploaded_manifest": {},
            "uploaded_manifest_by_target": {},
            "events": [],
        }
        atomic_write_json(self.state_path, st)
        return st

    def _redact_secrets(self, text: str) -> str:
        out = self.ms._redact(text)
        out = self.hf_sync._redact(out)
        if self.hf_token:
            enc_hf = urllib.parse.quote(self.hf_token, safe="")
            out = out.replace(self.hf_token, "<REDACTED_HF_TOKEN>").replace(enc_hf, "<REDACTED_HF_TOKEN>")
        sl_key = os.environ.get("SWANLAB_API_KEY", "").strip()
        if sl_key:
            enc_sl = urllib.parse.quote(sl_key, safe="")
            out = out.replace(sl_key, "<REDACTED_SWANLAB_API_KEY>").replace(enc_sl, "<REDACTED_SWANLAB_API_KEY>")
        return out

    def _delivery_target(self) -> Dict[str, Any]:
        return self.sync.target_descriptor()

    def _compute_verified_delivery_status(
        self,
        report_path: Path,
        win_g_ckpt: Optional[Path] = None,
    ) -> str:
        if not self.sync.enabled:
            return "DELIVERY_DISABLED"
        if self.state.get("blocked_missing_uploads"):
            return "DELIVERY_BLOCKED"
        if self.state.get("pending_uploads"):
            return "DELIVERY_PENDING"
        if not self.state.get("stage5", {}).get("done"):
            return "DELIVERY_PENDING"
        if not report_path.is_file():
            return "DELIVERY_PENDING"
        if win_g_ckpt is None:
            win_cfg = self.state.get("stage5", {}).get("winning_config") or {}
            if win_cfg.get("gripper_ckpt"):
                win_g_ckpt = Path(str(win_cfg["gripper_ckpt"]))
        if win_g_ckpt is None or (not win_g_ckpt.is_file()):
            return "DELIVERY_BLOCKED"
        cur_target = self._delivery_target()
        um = self.state.get("uploaded_manifest", {})
        rep_rec = um.get("FINAL_REPORT.json")
        if (
            not isinstance(rep_rec, dict)
            or rep_rec.get("target") != cur_target
            or rep_rec.get("sha256") != sha256_file(report_path)
        ):
            return "DELIVERY_PENDING"
        g_remote = f"checkpoints/stage5_gripper_locked/{win_g_ckpt.name}"
        g_rec = um.get(g_remote)
        if (
            not isinstance(g_rec, dict)
            or g_rec.get("target") != cur_target
            or g_rec.get("sha256") != sha256_file(win_g_ckpt)
        ):
            return "DELIVERY_PENDING"
        return "DELIVERY_UPLOADED"

    def _log_wandb_summary(
        self,
        *,
        run_name: str,
        group: str,
        metrics: Dict[str, Any],
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        try:
            if str(self.repo_dir) not in sys.path:
                sys.path.insert(0, str(self.repo_dir))
            from actionsketch.schema import OptionalWandbLogger

            wb_dir_env = os.environ.get("SWANLAB_LOG_DIR", "").strip()
            save_dir = Path(wb_dir_env) if wb_dir_env else (self.work_dir / "swanlog")
            cfg = {"run_tag": self.state.get("run_tag", "")}
            if isinstance(config, dict):
                cfg.update(config)
            wb = OptionalWandbLogger(
                enabled=True,
                project="ActionSketch",
                run_name=f"{self.state.get('run_tag', 'run')}_{run_name}",
                group=group,
                config=cfg,
                save_dir=save_dir,
            )
            try:
                flat = {}
                for k, v in metrics.items():
                    if isinstance(v, bool):
                        flat[str(k)] = int(v)
                    elif isinstance(v, (int, float)) and math.isfinite(float(v)):
                        flat[str(k)] = float(v)
                if flat:
                    wb.log(flat, step=0)
            finally:
                wb.finish()
        except Exception:
            pass

    def _save_and_report(
        self,
        event_msg: str,
        extra_uploads: Optional[Sequence[Tuple[Path, str]]] = None,
        *,
        heartbeat_only: bool = False,
    ) -> bool:
        self._assert_still_primary()
        self.state["updated_utc"] = _utc_now()
        self.state["repo_git_sha"] = self._get_repo_git_sha()
        self.state.setdefault("events", []).append({"utc": _utc_now(), "msg": self._redact_secrets(event_msg)})

        queued_map: Dict[str, Tuple[Path, Optional[str], Optional[int], Optional[int]]] = {}
        deferred_pending: List[Dict[str, Any]] = []
        blocked_map: Dict[str, Dict[str, Any]] = {}

        def _cached_sha(lp_x: Path, prev_item: Optional[Dict[str, Any]] = None) -> Tuple[str, int, int]:
            st_x = lp_x.stat()
            sz_x, mt_x = int(st_x.st_size), int(st_x.st_mtime_ns)
            if (
                isinstance(prev_item, dict)
                and prev_item.get("sha256")
                and prev_item.get("size") == sz_x
                and prev_item.get("mtime_ns") == mt_x
            ):
                return str(prev_item["sha256"]), sz_x, mt_x
            return sha256_file(lp_x), sz_x, mt_x

        for b in self.state.get("blocked_missing_uploads", []):
            if not (isinstance(b, dict) and b.get("remote") and b.get("local")):
                continue
            rp_b = str(b["remote"])
            lp_b = Path(str(b["local"]))
            if lp_b.is_file():
                f_sha_b, sz_b, mt_b = _cached_sha(lp_b)
                if heartbeat_only and sz_b > (64 << 20):
                    deferred_pending.append({"local": str(lp_b), "remote": rp_b, "sha256": f_sha_b, "size": sz_b, "mtime_ns": mt_b})
                else:
                    queued_map[rp_b] = (lp_b, f_sha_b, sz_b, mt_b)
            else:
                blocked_map[rp_b] = dict(b)
        for item in self.state.get("pending_uploads", []):
            rp = str(item["remote"])
            lp = Path(item["local"])
            exp_sha = item.get("sha256")
            if lp.is_file():
                blocked_map.pop(rp, None)
                st_i = lp.stat()
                if heartbeat_only and int(st_i.st_size) > (64 << 20):
                    deferred_pending.append(dict(item))
                    continue
                live_sha, sz_i, mt_i = _cached_sha(lp, item)
                if exp_sha and live_sha != exp_sha:
                    print(
                        f"[SYNC WARN] Local file SHA changed before retry for {rp} ({str(exp_sha)[:12]} -> {live_sha[:12]}); uploading latest content.",
                        flush=True,
                    )
                queued_map[rp] = (lp, live_sha, sz_i, mt_i)
            else:
                blocked_map[rp] = {"local": str(lp), "remote": rp, "reason": "local_file_missing", "utc": _utc_now()}
        if extra_uploads:
            for lp, rp in extra_uploads:
                rp_s = str(rp)
                lp_p = Path(lp)
                if lp_p.is_file():
                    blocked_map.pop(rp_s, None)
                    f_sha_e, sz_e, mt_e = _cached_sha(lp_p)
                    queued_map[rp_s] = (lp_p, f_sha_e, sz_e, mt_e)
                else:
                    blocked_map[rp_s] = {"local": str(lp_p), "remote": rp_s, "reason": "local_file_missing", "utc": _utc_now()}

        if self.sync.enabled:
            self.state["blocked_missing_uploads"] = [
                v for k, v in blocked_map.items() if k not in ("STATUS.md", "pipeline_state.json")
            ]
            pre_pending = list(deferred_pending) + [
                {"local": str(lp), "remote": rp, "sha256": fsha, "size": fsz, "mtime_ns": fmt}
                for rp, (lp, fsha, fsz, fmt) in queued_map.items()
                if rp not in ("STATUS.md", "pipeline_state.json")
            ]
            self.state["pending_uploads"] = pre_pending
            self.state["status_dirty"] = True
        disk_frozen = bool(getattr(self, "_deferred_state_disk_freeze", False))
        if not disk_frozen:
            atomic_write_json(self.state_path, self.state)
            self._render_status_md()

        upload_items = [(lp, rp) for rp, (lp, _fsha, _fsz, _fmt) in queued_map.items()]
        if not disk_frozen:
            upload_items.append((self.status_md_path, "STATUS.md"))
            upload_items.append((self.state_path, "pipeline_state.json"))
        file_shas_map = {rp: str(fsha) for rp, (_lp, fsha, _fsz, _fmt) in queued_map.items() if fsha}

        ubt = self.state.setdefault("uploaded_manifest_by_target", {})
        res = self.sync.upload_files_detailed(
            upload_items,
            commit_message=f"[{self.state['run_tag']}] {self._redact_secrets(event_msg)[:120]}",
            retries=(1 if heartbeat_only else 3),
            uploaded_by_target=ubt,
            file_shas=file_shas_map,
        )
        if self.sync.enabled:
            cur_target = self._delivery_target()
            um = self.state.setdefault("uploaded_manifest", {})
            for lp_s, rp in res["uploaded"]:
                lp_p = Path(lp_s)
                fsha = queued_map[rp][1] if rp in queued_map else (sha256_file(lp_p) if lp_p.is_file() else None)
                sz = int(lp_p.stat().st_size) if lp_p.is_file() else None
                um[str(rp)] = {"local": str(lp_s), "sha256": fsha, "size": sz, "utc": _utc_now(), "target": cur_target}
            active_t_map = dict(self.sync._active_targets())
            for t_name, t_res in (res.get("by_target") or {}).items():
                t_obj = active_t_map.get(t_name)
                if t_obj is None:
                    continue
                t_desc = {"repo_id": str(t_obj.repo_id), "remote_prefix": str(t_obj.remote_prefix)}
                t_hist = ubt.setdefault(t_name, {})
                for lp_s, rp in t_res.get("uploaded", []):
                    lp_p = Path(lp_s)
                    fsha = queued_map[rp][1] if rp in queued_map else (sha256_file(lp_p) if lp_p.is_file() else None)
                    t_hist[str(rp)] = {"local": str(lp_s), "sha256": fsha, "utc": _utc_now(), "target": t_desc}
            for lp_s, rp in res["missing"]:
                if rp not in ("STATUS.md", "pipeline_state.json"):
                    blocked_map[str(rp)] = {"local": str(lp_s), "remote": str(rp), "reason": "local_file_missing", "utc": _utc_now()}
            rem: Dict[str, Tuple[str, Optional[str], Optional[int], Optional[int]]] = {}
            for lp_s, rp in res["failed"]:
                if rp not in ("STATUS.md", "pipeline_state.json"):
                    q_ent = queued_map.get(rp)
                    rem[str(rp)] = (str(lp_s), q_ent[1] if q_ent else None, q_ent[2] if q_ent else None, q_ent[3] if q_ent else None)
            self.state["blocked_missing_uploads"] = [
                v for k, v in blocked_map.items() if k not in ("STATUS.md", "pipeline_state.json")
            ]
            self.state["pending_uploads"] = list(deferred_pending) + [
                {"local": lp_s, "remote": rp, "sha256": fsha, "size": fsz, "mtime_ns": fmt}
                for rp, (lp_s, fsha, fsz, fmt) in rem.items()
            ]
            self.state["status_dirty"] = (not bool(res["ok"])) or bool(deferred_pending)
            self._assert_still_primary()
            if not disk_frozen:
                atomic_write_json(self.state_path, self.state)
                self._render_status_md()
        return bool(res["ok"] and not self.state.get("blocked_missing_uploads"))

    def _flush_pending_uploads(self, label: str = "flush_pending_uploads") -> bool:
        if not self.sync.enabled:
            return True
        blocked = self.state.get("blocked_missing_uploads", [])
        recovered_any = any(
            isinstance(b, dict) and b.get("local") and Path(str(b["local"])).is_file()
            for b in blocked
        )
        if (not self.state.get("pending_uploads")) and (not self.state.get("status_dirty")) and (not recovered_any):
            return len(blocked) == 0
        print(
            f"[SYNC] Flushing {len(self.state.get('pending_uploads', []))} pending upload(s) "
            f"(status_dirty={self.state.get('status_dirty')}, blocked_missing={len(blocked)}, recovered_blocked={recovered_any})...",
            flush=True,
        )
        return self._save_and_report(label)

    def _render_status_md(self) -> None:
        s = self.state
        lines: List[str] = [
            f"# ActionSketch Adaptive 8/16xH100 Live Status ({s['run_tag']})",
            "",
            f"- Updated UTC: `{s['updated_utc']}`",
            f"- Repo Git SHA: `{s.get('repo_git_sha')}`",
            f"- Compute Topology: `local_gpus={len(self.allowed_all_gpus)} ({len(self.gpu_slots)}x{self.slot_size} slots), active_helper_slots={self._active_helper_slot_count()}`",
            f"- Current Stage: `{s.get('current_stage')}`",
            f"- Delivery Status: `{s.get('delivery_status', 'IN_PROGRESS')}`",
            f"- Pending Remote Uploads: `{len(s.get('pending_uploads', []))}`",
            f"- Blocked Missing Uploads: `{len(s.get('blocked_missing_uploads', []))}`",
            f"- Stage 0 (Data, EGL Smoke & Cache): `{'DONE' if s['stage0'].get('done') else 'PENDING'}`",
            f"- Stage 1 (Planner FT + Gate): `{'TRAIN_ONLY_DEFERRED_EVAL' if s['stage1'].get('deferred_eval') else ('DONE' if s['stage1'].get('done') else s['stage1'].get('status', 'PENDING'))}`",
            f"- Stage 2 (Full FP64 Stats + Fixed K=4 T_tok + u_D): `{'DONE' if s['stage2'].get('done') else 'PENDING'}`",
            f"- Stage 3 (Multi-Candidate AF Portfolio): `{'TRAIN_ONLY_DEFERRED_EVAL' if s['stage3'].get('deferred_eval') else ('DONE' if s['stage3'].get('done') else s['stage3'].get('status', 'PENDING'))}`",
            f"- Stage 4 (p5 -> p0+p5 nsA in {{1.0,0.75}} + 9 Seeds): `{'TRAIN_ONLY_DEFERRED_EVAL' if s['stage4'].get('deferred_eval') else ('DONE' if s['stage4'].get('done') else 'PENDING')}`",
            f"- Stage 5 (Gripper v2 + Final 9 Seeds): `{'TRAIN_ONLY_DEFERRED_EVAL' if s['stage5'].get('deferred_eval') else ('DONE' if s['stage5'].get('done') else 'PENDING')}`",
            "",
        ]

        if s["stage1"].get("attempts"):
            lines += ["## Stage 1: Planner FT + 1step_direct Argmax", "", "| Attempt | LR | MinLR | Seed | TotalComp | AvgLen | In Gate |", "|---|---|---|---|---|---|---|"]
            for a in s["stage1"]["attempts"]:
                lines.append(
                    f"| `{a['name']}` | `{a.get('lr')}` | `{a.get('min_lr')}` | `{a.get('train_seed')}` | `{a.get('total_completed')}` | **{a.get('avg_len')}** | `{a.get('in_gate')}` |"
                )
            if s["stage1"].get("locked_planner_ckpt"):
                lines.append(
                    f"\nLocked Planner: `{s['stage1']['locked_planner_ckpt']}` (avg_len=`{s['stage1'].get('locked_avg_len')}`, sha=`{str(s['stage1'].get('locked_planner_weights_sha256', ''))[:12]}`)\n"
                )

        if s["stage2"].get("done"):
            lines += [
                "## Stage 2: 100%-FULL Calibrated Assets",
                "",
                f"- Fixed T_tok K: `{s['stage2'].get('selected_k')}` | dyn20 R2: `{s['stage2'].get('selected_r2')}` | mean R2: `{s['stage2'].get('selected_all_r2')}`",
                f"- Full sigma_F (100% all {s['stage0'].get('n_total_windows', 893016)} windows): `{s['stage2'].get('sigma_f_full')}`",
                f"- Full unclipped snr_ref: `{s['stage2'].get('snr_ref_unclipped_full')}`",
                "",
            ]

        if s["stage3"].get("candidates"):
            s3_def = bool(s["stage3"].get("deferred_eval"))
            s3_hdr = (
                "## Stage 3: AF v2 Candidates (Train-Only, CALVIN Eval Deferred)"
                if s3_def
                else f"## Stage 3: AF v2 Candidates (Full 3-Seed Eval, Catastrophic Floor >= {STAGE3_CATASTROPHIC_FLOOR_MEAN3:g})"
            )
            lines += [
                s3_hdr,
                "",
                "| Candidate | Design | Steps/Ep | HP/Reg | Seeds | TotalComp | Mean3 | Status |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for c in s["stage3"]["candidates"]:
                sc_str = ", ".join(f"{k}:{v:.4f}" for k, v in c.get("seed_scores", {}).items())
                m3 = f"{c['mean3']:.4f}" if c.get("mean3") is not None else "-"
                st_c = "DEFERRED" if c.get("deferred_eval") else ("PASS" if c.get("passed_gate") else "FAIL")
                lines.append(
                    f"| `{c['name']}` | `{c.get('design_label', '-')}` | `{c.get('schedule_desc')}` | `{c.get('hp_desc')}` | `{sc_str}` | `{c.get('total_completed_3seeds')}` | **{m3}** | `{st_c}` |"
                )
            if s["stage3"].get("locked_af_ckpt") and (not s3_def):
                sel_det = s["stage3"].get("stage3_selection_detail") or {}
                sel_note = ""
                if sel_det:
                    sel_note = (
                        f" | rule=`{sel_det.get('rule')}` | max_seed=`{sel_det.get('winner_max_seed_completed')}`"
                    )
                lines.append(
                    f"\nLocked AF Ckpt: `{s['stage3']['locked_af_ckpt']}` (mean3=`{s['stage3'].get('locked_mean3')}`, status=`{s['stage3'].get('stage3_selection_status')}`{sel_note})\n"
                )

        if s["stage4"].get("step4a") or s["stage4"].get("step4b"):
            lines += ["## Stage 4: Hierarchical Inference Ablation (p5 -> p0+p5, nsA in {1.0, 0.75})", ""]
            if s["stage4"].get("step4a"):
                lines += ["### Step 4a (p5-only diagnosis)", "| Tag | alpha_p5 | nsA_p5 | Seeds | TotalComp | Mean |", "|---|---|---|---|---|---|"]
                for r in s["stage4"]["step4a"]:
                    sc = ", ".join(f"{k}:{v:.4f}" for k, v in r.get("seed_scores", {}).items())
                    m = f"{r['mean']:.4f}" if r.get("mean") is not None else "-"
                    lines.append(
                        f"| `{r['tag']}` | `{r['res_alpha_p5']}` | `{r['noise_scale_a_p5']}` | `{sc}` | `{r.get('total_completed_3seeds')}` | **{m}** |"
                    )
                lines.append("")
            if s["stage4"].get("step4b"):
                lines += ["### Step 4b (p0 + p5 Joint)", "| Tag | alpha_p0 | nsA_p0 | alpha_p5 | nsA_p5 | Seeds | TotalComp | Mean |", "|---|---|---|---|---|---|---|---|"]
                for r in s["stage4"]["step4b"]:
                    sc = ", ".join(f"{k}:{v:.4f}" for k, v in r.get("seed_scores", {}).items())
                    m = f"{r['mean']:.4f}" if r.get("mean") is not None else "-"
                    lines.append(
                        f"| `{r['tag']}` | `{r['res_alpha_p0']}` | `{r['noise_scale_a_p0']}` | `{r['res_alpha_p5']}` | `{r['noise_scale_a_p5']}` | `{sc}` | `{r.get('total_completed_3seeds')}` | **{m}** |"
                    )
                lines.append("")
            if s["stage4"].get("step4c_seeds"):
                vals = list(s["stage4"]["step4c_seeds"].values())
                mean9 = sum(vals) / max(1, len(vals))
                lines += [
                    f"### Step 4c (9-Seed Expansion): mean={mean9:.4f} (n={len(vals)}), top3_seeds=`{s['stage4'].get('top3_seeds')}`",
                    f"- Per-seed: `{s['stage4']['step4c_seeds']}`",
                    "",
                ]

        if s["stage5"].get("dp_only_baseline") or s["stage5"].get("ckpts_eval") or s["stage5"].get("final_9seed"):
            lines += ["## Stage 5: Dual-Phase Gripper v2 + Final 9-Seed Sprint", ""]
            if s["stage5"].get("dp_only_baseline"):
                dpb = s["stage5"]["dp_only_baseline"]
                lines.append(
                    f"- Control Baseline (`dp_only_m0p5_t4`, excluded from v2 selection): top3_mean=`{dpb.get('mean')}` scores=`{dpb.get('seed_scores')}`\n"
                )
            if s["stage5"].get("ckpts_eval"):
                lines += ["| Tag | Margin | TauG | Seeds | TotalComp | Mean |", "|---|---|---|---|---|---|"]
                for r in s["stage5"]["ckpts_eval"] + s["stage5"].get("decode_sweep", []):
                    sc = ", ".join(f"{k}:{v:.4f}" for k, v in r.get("seed_scores", {}).items())
                    m = f"{r['mean']:.4f}" if r.get("mean") is not None else "-"
                    lines.append(
                        f"| `{r['tag']}` | `{r['dp_margin']}` | `{r['tau_g']}` | `{sc}` | `{r.get('total_completed_top3')}` | **{m}** |"
                    )
                lines.append("")
            if s["stage5"].get("final_9seed"):
                vals = list(s["stage5"]["final_9seed"].values())
                mean9 = sum(vals) / max(1, len(vals))
                rem6 = s["stage5"].get("remaining6_inference_seed_mean", s["stage5"].get("remaining6_mean"))
                lines += [
                    f"### Final Gripper v2 9-Seed Result: **post_selection_mean9={mean9:.4f}** (n={len(vals)}), **remaining6_mean={rem6}**",
                    f"- Per-seed: `{s['stage5']['final_9seed']}`",
                    "",
                ]

        lines += ["## Recent Events", ""]
        for ev in s.get("events", [])[-30:]:
            lines.append(f"- `{ev['utc']}` {ev['msg']}")
        atomic_write_text(self.status_md_path, "\n".join(lines) + "\n")

    def _torchrun_cmd(
        self,
        module_or_script: Sequence[str],
        master_port: int,
        *,
        nproc: Optional[int] = None,
    ) -> List[str]:
        n_eff = int(nproc) if nproc is not None else int(self.slot_size)
        eff_port = _pick_free_local_port(int(master_port))
        return [
            self.python_exe,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc_per_node={n_eff}",
            f"--master_port={eff_port}",
            *module_or_script,
        ]

    def _base_env(
        self,
        *,
        gpu_slot: Optional[Sequence[str]] = None,
        slot_idx: Optional[int] = None,
        cache_tag_extra: str = "",
    ) -> Dict[str, str]:
        env = {
            "ACTIONSKETCH_NCCL_COMPAT": os.environ.get("ACTIONSKETCH_NCCL_COMPAT", "0"),
            "ACTIONSKETCH_STAGE3_DIR": str(self.repo_dir / "data" / "calvin" / "stage3"),
            "ACTIONSKETCH_PARENTS_ARROW": str(self.repo_dir / "data" / "calvin" / "stage3" / "parents-0000.arrow"),
            "ACTIONSKETCH_VQ_CACHE_DIR": str(self.repo_dir / "data" / "calvin" / "vq_cache"),
            "ACTIONSKETCH_CALVIN_STATS": str(self.repo_dir / "data" / "calvin" / "CALVIN_ABC.json"),
            "ACTIONSKETCH_CALVIN_MANIFEST": str(self.repo_dir / "data" / "calvin" / "manifest.json"),
            "ACTIONSKETCH_HOLDOUT_JSON": "",
            "ACTIONSKETCH_MAGVIT_DIR": str(self.repo_dir / "checkpoints" / "magvitv2"),
            "ACTIONSKETCH_TOKENIZER_DIR": str(self.repo_dir / "checkpoints" / "MMaDA-8B-Base"),
            "ACTIONSKETCH_PROMPT_TOKENIZER_DIR": str(self.repo_dir / "checkpoints" / "MMaDA-8B-Base"),
            "ACTIONSKETCH_PLANNER_CKPT": str(self.repo_dir / "checkpoints" / "planner_calvin"),
            "ACTIONSKETCH_DINOV3_DIR": str(self.repo_dir / "models" / "dinov3"),
            "ACTIONSKETCH_SEQUENCES_JSON": str(self.repo_dir / "data" / "calvin" / "sequences_original1000.json"),
            "CALVIN_ENV_DIR": str(self.repo_dir / "third_party" / "calvin" / "calvin_env"),
            "CALVIN_MODELS_DIR": str(self.repo_dir / "third_party" / "calvin" / "calvin_models"),
            "CALVIN_VAL_DIR": str(self.repo_dir / "data" / "calvin" / "validation"),
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "PYTHONHASHSEED": "0",
            "NVIDIA_TF32_OVERRIDE": "0",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "SWANLAB_MODE": os.environ.get(
                "SWANLAB_MODE",
                "online" if os.environ.get("SWANLAB_API_KEY", "").strip() else "offline",
            ),
            "SWANLAB_ON_ONLINE_ERROR": os.environ.get("SWANLAB_ON_ONLINE_ERROR", "offline"),
            "SWANLAB_LOG_DIR": os.environ.get("SWANLAB_LOG_DIR", str(self.work_dir / "swanlog")),
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if not self._is_train_only_no_egl():
            _egl_vendor, _egl_backend = _resolve_egl_vendor_info()
            if _egl_vendor:
                env["__EGL_VENDOR_LIBRARY_FILENAMES"] = _egl_vendor
            if _egl_backend == "mesa":
                env["EGL_PLATFORM"] = "surfaceless"
                env["LIBGL_ALWAYS_SOFTWARE"] = "1"
                env["LP_NUM_THREADS"] = os.environ.get("LP_NUM_THREADS", "4")
                env.pop("EGL_VISIBLE_DEVICE", None)
                env.pop("EGL_VISIBLE_DEVICES", None)
        for _passthru in (
            "ACTIONSKETCH_LOCAL_CKPT_DIR",
            "ACTIONSKETCH_NAS_PREFIXES",
            "ACTIONSKETCH_STAGE_CKPT",
            "ACTIONSKETCH_STAGE_RESUME",
            "SWANLAB_ASYNC",
            "ACTIONSKETCH_FAST_VERIFY",
            "ACTIONSKETCH_REQUIRE_NASTK",
            "ACTIONSKETCH_LOCAL_CKPT_MAX_GB",
            "NASTK_BIN",
        ):
            _pv = os.environ.get(_passthru)
            if _pv is not None and str(_pv).strip() != "":
                env[_passthru] = str(_pv)
        if gpu_slot is not None:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_slot)
        if slot_idx is not None or cache_tag_extra:
            s_i = 0 if slot_idx is None else int(slot_idx)
            safe_extra = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(cache_tag_extra))[:40] or "job"
            tag = f"v8_s{s_i}_p{os.getpid()}_{safe_extra}"
            env["AF_CACHE_TAG"] = tag
            env["TRITON_CACHE_DIR"] = f"/tmp/triton_{tag}"
            env["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/inductor_{tag}"
        return env

    def _encode_job_tokens(self, items: Sequence[str]) -> List[str]:
        py_s = str(self.python_exe)
        repo_s = str(self.repo_dir)
        work_s = str(self.work_dir)
        out: List[str] = []
        for raw in items:
            s = str(raw)
            if s == py_s:
                out.append("__PYTHON_EXE__")
            elif s == repo_s:
                out.append("__REPO_DIR__")
            elif s == work_s:
                out.append("__WORK_DIR__")
            else:
                out.append(s)
        return out

    def _decode_job_token(self, s: str) -> str:
        if s == "__PYTHON_EXE__":
            return str(self.python_exe)
        if s == "__REPO_DIR__":
            return str(self.repo_dir)
        if s == "__WORK_DIR__":
            return str(self.work_dir)
        return str(s)

    def _execute_slot_job(
        self,
        job: Dict[str, Any],
        slot_idx: int,
        *,
        hb_path: Optional[Path] = None,
        claimed_path: Optional[Path] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        t0 = time.monotonic()
        job_id = str(job["job_id"])
        attempt_id = int(job.get("attempt_id", 1))
        reclaims = int(job.get("reclaims", 0))
        kind = str(job.get("kind", "cmd"))
        resolved_cmd = [self._decode_job_token(x) for x in job.get("cmd", [])]
        cwd_p = Path(self._decode_job_token(str(job.get("cwd", "__REPO_DIR__"))))
        log_rel = str(job.get("log_rel", f"logs/{job_id}.log"))
        log_p = Path(log_rel) if Path(log_rel).is_absolute() else (self.work_dir / log_rel)
        job_sid = str(job.get("session_id", "") or self.session_id)
        sid_short = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_sid)[-12:] or "s0"
        if attempt_id > 1 or reclaims > 0:
            log_p = log_p.with_name(f"{log_p.stem}_{sid_short}_a{attempt_id}{log_p.suffix}")
        stage_label = str(job.get("stage_label", job_id))
        stall_timeout_s = float(job.get("stall_timeout_s", 5400.0))
        retries = max(1, int(job.get("retries", 1)))
        cleanup_eval_dir = str(job.get("cleanup_eval_dir", "") or "")
        reclaim_stage1_dir = str(job.get("reclaim_stage1_dir", "") or "")
        reclaim_af_dir = str(job.get("reclaim_af_dir", "") or "")
        reclaim_af_step = int(job.get("reclaim_af_step", 0) or 0)
        reclaim_af_spec = job.get("reclaim_af_spec")
        env_extra = dict(job.get("env_extra") or {})

        slot_gpus = self.gpu_slots[slot_idx]
        slot_env = self._base_env(gpu_slot=slot_gpus, slot_idx=slot_idx, cache_tag_extra=f"{job_id}_a{attempt_id}")
        for ek, ev in env_extra.items():
            slot_env[str(ek)] = str(ev)

        if reclaims > 0 and reclaim_stage1_dir:
            r1_dir = Path(reclaim_stage1_dir)
            r1_preset = self.repo_dir / "configs" / "planner_calvin_ft_v1_ep2.json"
            r1_contract_ok = True
            if r1_preset.is_file() or (r1_dir / "RUN-CONTRACT.json").is_file():
                _r1_lr = 5e-5
                _r1_min_lr = 1e-6
                _r1_seed = PLANNER_TRAIN_SEEDS[0]
                for _ci, _ct in enumerate(resolved_cmd):
                    if _ct == "--lr" and _ci + 1 < len(resolved_cmd):
                        _r1_lr = float(resolved_cmd[_ci + 1])
                    elif _ct == "--min-lr" and _ci + 1 < len(resolved_cmd):
                        _r1_min_lr = float(resolved_cmd[_ci + 1])
                    elif _ct == "--train-seed" and _ci + 1 < len(resolved_cmd):
                        _r1_seed = int(resolved_cmd[_ci + 1])
                r1_contract_ok = _planner_run_matches_normative_contract(
                    r1_dir, preset_path=r1_preset, lr=_r1_lr, min_lr=_r1_min_lr, tseed=_r1_seed
                )
            if (r1_dir / "TRAINING-COMPLETE.json").is_file() and r1_contract_ok:
                return {
                    "job_id": job_id,
                    "session_id": str(job.get("session_id", "")),
                    "attempt_id": attempt_id,
                    "ok": True,
                    "error": "",
                    "exc": None,
                    "worker_node_id": self.worker_node_id,
                    "host": self.host_tag,
                    "slot_idx": slot_idx,
                    "log_path": str(log_p),
                    "finished_utc": _utc_now(),
                    "wall_s": round(time.monotonic() - t0, 2),
                }
            has_dcp = r1_contract_ok and _has_valid_completed_planner_dcp(r1_dir, int(job.get("nproc", len(slot_gpus))), archive_root=self.archive_dir)
            if has_dcp:
                if "--resume-latest" not in resolved_cmd:
                    resolved_cmd.append("--resume-latest")
            else:
                if r1_dir.exists():
                    _archive_path_safe(r1_dir, self.archive_dir, f"reclaimed_s1_{job_id}_r{reclaims}")
                resolved_cmd = [tok for tok in resolved_cmd if tok != "--resume-latest"]

        if reclaims > 0 and reclaim_af_dir and reclaim_af_step > 0:
            raf_dir = Path(reclaim_af_dir)
            cleaned_cmd: List[str] = []
            skip_next = False
            for tok in resolved_cmd:
                if skip_next:
                    skip_next = False
                    continue
                if tok == "--resume":
                    skip_next = True
                    continue
                cleaned_cmd.append(tok)
            resolved_cmd = cleaned_cmd
            latest_re = _find_latest_valid_af_ckpt(
                raf_dir,
                max_step=reclaim_af_step,
                archive_root=self.archive_dir,
                expected_spec=(reclaim_af_spec if isinstance(reclaim_af_spec, dict) else None),
                expected_world_size=int(job.get("nproc", len(slot_gpus))),
                repo_dir=self.repo_dir,
                expected_det=bool(getattr(self.args, "af_deterministic_train", 1)),
            )
            if latest_re is not None:
                resolved_cmd += ["--resume", str(latest_re[1])]
                print(
                    f"[CLUSTER RECLAIM RESUME] {job_id} attempt={attempt_id} resuming from verified step {latest_re[0]} -> {reclaim_af_step}",
                    flush=True,
                )
            elif raf_dir.exists():
                _archive_path_safe(raf_dir, self.archive_dir, f"reclaimed_af_{job_id}_r{reclaims}")

        job_cancel_ev = threading.Event()
        hb_stop = threading.Event()
        hb_thread: Optional[threading.Thread] = None
        if hb_path is not None or claimed_path is not None or cancel_event is not None:
            hb_interval = max(0.1, float(self._cluster_hb_interval_s))
            fence_poll = min(0.25, hb_interval)

            def _watch_and_touch_hb() -> None:
                last_w = time.monotonic()
                claim_missing_streak = 0
                claim_missing_since: Optional[float] = None
                claim_io_streak = 0
                claim_io_since: Optional[float] = None
                missing_grace_s = 3.0 if hb_interval >= 1.0 else 0.0
                io_grace_s = (
                    min(45.0, max(1.0, 0.45 * float(self._stale_claim_timeout_s)))
                    if hb_interval >= 1.0
                    else min(0.25, max(0.05, 0.5 * hb_interval))
                )
                while not hb_stop.wait(timeout=fence_poll):
                    if (cancel_event is not None and cancel_event.is_set()) or self._primary_lease_lost.is_set():
                        job_cancel_ev.set()
                    if claimed_path is not None:
                        try:
                            os.lstat(claimed_path)
                            claim_missing_streak = 0
                            claim_missing_since = None
                            claim_io_streak = 0
                            claim_io_since = None
                        except FileNotFoundError:
                            now_m = time.monotonic()
                            if claim_missing_since is None:
                                claim_missing_since = now_m
                            claim_missing_streak += 1
                            claim_io_streak = 0
                            claim_io_since = None
                            if claim_missing_streak >= 3 and (now_m - claim_missing_since) >= missing_grace_s:
                                print(
                                    f"[CLUSTER ZOMBIE FENCE] Claim {claimed_path.name} missing {claim_missing_streak} consecutive checks for {job_id} (attempt={attempt_id}); disabling retries and publication.",
                                    flush=True,
                                )
                                job_cancel_ev.set()
                                break
                        except OSError as c_exc:
                            now_io = time.monotonic()
                            if claim_io_since is None:
                                claim_io_since = now_io
                            claim_io_streak += 1
                            io_elapsed = now_io - claim_io_since
                            if claim_io_streak in (1, 10, 40) or io_elapsed >= io_grace_s:
                                print(
                                    f"[CLUSTER WARN] Transient NAS error checking claim {claimed_path.name} "
                                    f"(streak={claim_io_streak}, elapsed={io_elapsed:.1f}s/{io_grace_s:.1f}s): {c_exc}",
                                    flush=True,
                                )
                            if io_elapsed >= io_grace_s:
                                job_cancel_ev.set()
                                break
                    now_w = time.monotonic()
                    if hb_path is not None and (now_w - last_w) >= hb_interval:
                        last_w = now_w
                        try:
                            atomic_write_json(
                                hb_path,
                                {
                                    "job_id": job_id,
                                    "attempt_id": attempt_id,
                                    "worker_node_id": self.worker_node_id,
                                    "slot_idx": slot_idx,
                                    "ts": time.time(),
                                    "utc": _utc_now(),
                                },
                            )
                        except Exception:
                            pass

            if hb_path is not None:
                try:
                    atomic_write_json(
                        hb_path,
                        {
                            "job_id": job_id,
                            "attempt_id": attempt_id,
                            "worker_node_id": self.worker_node_id,
                            "slot_idx": slot_idx,
                            "ts": time.time(),
                            "utc": _utc_now(),
                        },
                    )
                except Exception:
                    pass
            hb_thread = threading.Thread(target=_watch_and_touch_hb, daemon=True)
            hb_thread.start()

        def _cancelled() -> bool:
            return (
                job_cancel_ev.is_set()
                or self._primary_lease_lost.is_set()
                or (cancel_event is not None and cancel_event.is_set())
            )

        def _can_continue() -> bool:
            if _cancelled():
                return False
            if claimed_path is not None and not self._job_claim_matches(claimed_path, job_id, attempt_id, job_sid):
                return False
            return not _cancelled()

        last_exc: Optional[BaseException] = None
        try:
            for attempt in range(1, retries + 1):
                if not _can_continue():
                    last_exc = JobCancelledError(f"[{stage_label}] Cancelled before attempt {attempt}.")
                    break
                staged_eval_dir: Optional[Path] = None
                exec_cmd = list(resolved_cmd)
                if cleanup_eval_dir:
                    ev_p = Path(cleanup_eval_dir)
                    ev_str = str(ev_p)
                    if ev_str in exec_cmd:
                        staged_eval_dir = ev_p.parent / f".{ev_p.name}.{sid_short}_a{attempt_id}_t{attempt}"
                        if staged_eval_dir.exists():
                            shutil.rmtree(staged_eval_dir, ignore_errors=True)
                        staged_eval_dir.mkdir(parents=True, exist_ok=True)
                        exec_cmd = [str(staged_eval_dir) if tok == ev_str else tok for tok in exec_cmd]
                    elif reclaims > 0 and attempt == 1 and ev_p.exists():
                        if not _can_continue():
                            last_exc = JobCancelledError(f"[{stage_label}] Lost claim before archiving eval dir.")
                            break
                        _archive_path_safe(ev_p, self.archive_dir, f"reclaimed_eval_{job_id}_r{reclaims}")
                    elif ev_p.is_dir():
                        for pat in ("run_*_worker_*", "SIM_SUMMARY.json", "failed_chains_trajectories.json", "fail_keyframes.tar.gz"):
                            for stale in ev_p.glob(pat):
                                if stale.is_file():
                                    stale.unlink(missing_ok=True)
                        for kf_sub in ev_p.glob("fail_keyframes_*"):
                            if kf_sub.is_dir():
                                shutil.rmtree(kf_sub, ignore_errors=True)
                if kind == "torchrun":
                    nproc = int(job.get("nproc", len(slot_gpus)))
                    base_port = int(job.get("base_port", 29600)) + slot_idx * 100
                    run_cmd = self._torchrun_cmd(exec_cmd, master_port=base_port, nproc=nproc)
                else:
                    run_cmd = exec_cmd
                lbl_eff = f"{stage_label}_try{attempt}" if retries > 1 else stage_label
                try:
                    run_streaming(
                        run_cmd,
                        cwd=cwd_p,
                        log_path=log_p,
                        env=slot_env,
                        stage_label=lbl_eff,
                        stall_timeout_s=stall_timeout_s,
                        cancel_event=cancel_event if cancel_event is not None else job_cancel_ev,
                        proc_registry=(self._active_child_procs_lock, self._active_child_procs),
                    )
                    if staged_eval_dir is not None:
                        with self._primary_takeover_guard(exclusive=False), self._job_commit_guard(job_id):
                            if not _can_continue():
                                raise JobCancelledError(f"[{stage_label}] Claim revoked before committing staged eval output.")
                            ev_p = Path(cleanup_eval_dir)
                            if ev_p.exists():
                                _archive_path_safe(ev_p, self.archive_dir, f"reclaimed_eval_{job_id}_a{attempt_id}")
                            os.replace(str(staged_eval_dir), str(ev_p))
                            staged_eval_dir = None
                    last_exc = None
                    break
                except BaseException as exc:
                    last_exc = exc
                    if staged_eval_dir is not None and staged_eval_dir.exists():
                        shutil.rmtree(staged_eval_dir, ignore_errors=True)
                    if isinstance(exc, OSError) and staged_eval_dir is not None and _cancelled():
                        last_exc = JobCancelledError(f"[{stage_label}] Cancelled after attempt {attempt}: {exc}")
                    if isinstance(last_exc, JobCancelledError) or _cancelled():
                        break
                    if attempt < retries:
                        if cleanup_eval_dir and staged_eval_dir is None:
                            ev_p = Path(cleanup_eval_dir)
                            if ev_p.exists() and _can_continue():
                                _archive_path_safe(ev_p, self.archive_dir, f"failed_{job_id}_try{attempt}")
                    else:
                        break
        finally:
            hb_stop.set()
            if hb_thread is not None:
                hb_thread.join(timeout=2.0)
            _af_tag = str(slot_env.get("AF_CACHE_TAG", "") or "")
            if _af_tag.startswith("v8_s"):
                for _pref in ("triton", "inductor"):
                    _base_tmp = Path("/tmp") / f"{_pref}_{_af_tag}"
                    if _base_tmp.is_dir():
                        shutil.rmtree(_base_tmp, ignore_errors=True)
                    if Path("/tmp").is_dir():
                        for _rk_d in Path("/tmp").glob(f"{_pref}_{_af_tag}_r*"):
                            if _rk_d.is_dir():
                                shutil.rmtree(_rk_d, ignore_errors=True)
                if Path("/tmp").is_dir():
                    _safe_ft_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", _af_tag)[:48]
                    for _ft_d in Path("/tmp").glob(f"actionsketch_calvin_ft_{_safe_ft_tag}_r*"):
                        if _ft_d.is_dir():
                            shutil.rmtree(_ft_d, ignore_errors=True)

        wall_s = round(time.monotonic() - t0, 2)
        if last_exc is not None:
            return {
                "job_id": job_id,
                "session_id": str(job.get("session_id", "")),
                "attempt_id": attempt_id,
                "ok": False,
                "error": self._redact_secrets(f"{type(last_exc).__name__}: {last_exc}"),
                "exc": last_exc,
                "worker_node_id": self.worker_node_id,
                "host": self.host_tag,
                "slot_idx": slot_idx,
                "log_path": str(log_p),
                "finished_utc": _utc_now(),
                "wall_s": wall_s,
            }
        return {
            "job_id": job_id,
            "session_id": str(job.get("session_id", "")),
            "attempt_id": attempt_id,
            "ok": True,
            "error": "",
            "exc": None,
            "worker_node_id": self.worker_node_id,
            "host": self.host_tag,
            "slot_idx": slot_idx,
            "log_path": str(log_p),
            "finished_utc": _utc_now(),
            "wall_s": wall_s,
        }

    def _claim_next_pending_job(
        self,
        slot_idx: int,
        expected_session_id: Optional[str] = None,
    ) -> Optional[Tuple[Dict[str, Any], Path, Path, bool]]:
        if not expected_session_id:
            return None
        for pend_p in sorted(self.q_pending.glob("*.json")):
            if pend_p.name.startswith("."):
                continue
            if "_s1_train_" in pend_p.name:
                with self._local_s1_lock:
                    if self._local_s1_active >= self._max_local_stage1_slots():
                        continue
            claimed_name = f"{pend_p.stem}.{self.worker_node_id}.s{slot_idx}.json"
            claimed_p = self.q_claimed / claimed_name
            try:
                with _PENDING_RENAME_GUARD:
                    os.rename(str(pend_p), str(claimed_p))
            except OSError:
                continue
            try:
                job = json.loads(_retry_cluster_io(lambda: claimed_p.read_text(encoding="utf-8")))
                self._corrupt_pending_tries.pop(pend_p.name, None)
            except FileNotFoundError:
                continue
            except OSError as exc:
                print(
                    f"[CLUSTER WARN] Cannot read {claimed_p.name} (errno={exc.errno}), preserving claim for recovery",
                    flush=True,
                )
                continue
            except (UnicodeError, json.JSONDecodeError):
                n_bad = self._corrupt_pending_tries.get(pend_p.name, 0) + 1
                self._corrupt_pending_tries[pend_p.name] = n_bad
                if n_bad >= 3:
                    bad_dst = self.q_pending / f".corrupt_{pend_p.name}.bad"
                    try:
                        os.replace(str(claimed_p), str(bad_dst))
                    except OSError:
                        claimed_p.unlink(missing_ok=True)
                    self._corrupt_pending_tries.pop(pend_p.name, None)
                else:
                    try:
                        if not pend_p.exists():
                            os.rename(str(claimed_p), str(pend_p))
                    except OSError:
                        pass
                continue
            if job.get("session_id") != expected_session_id:
                try:
                    if not pend_p.exists():
                        os.rename(str(claimed_p), str(pend_p))
                    else:
                        claimed_p.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            if getattr(self, "_helper_no_egl", False) and bool(job.get("cleanup_eval_dir")):
                try:
                    if not pend_p.exists():
                        os.rename(str(claimed_p), str(pend_p))
                    else:
                        claimed_p.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            reserved_s1 = False
            if str(job.get("job_id", "")).startswith("s1_train_"):
                with self._local_s1_lock:
                    if self._local_s1_active >= self._max_local_stage1_slots():
                        try:
                            if not pend_p.exists():
                                os.rename(str(claimed_p), str(pend_p))
                        except OSError:
                            pass
                        continue
                    self._local_s1_active += 1
                    reserved_s1 = True
            hb_p = self.q_claimed / f"{pend_p.stem}.{self.worker_node_id}.s{slot_idx}.hb"
            try:
                atomic_write_json(
                    hb_p,
                    {
                        "job_id": str(job.get("job_id", "")),
                        "attempt_id": int(job.get("attempt_id", 1)),
                        "worker_node_id": self.worker_node_id,
                        "slot_idx": slot_idx,
                        "ts": time.time(),
                        "utc": _utc_now(),
                    },
                )
            except Exception:
                pass
            try:
                os.utime(str(claimed_p), None)
            except OSError:
                pass
            return job, claimed_p, hb_p, reserved_s1
        return None

    def _publish_done_and_release_claim(
        self,
        job_id: str,
        claimed_p: Path,
        hb_p: Path,
        done_payload: Dict[str, Any],
    ) -> bool:
        attempt_id = int(done_payload.get("attempt_id", 1))
        exp_sid = str(done_payload.get("session_id", "") or "")

        def _still_owns_claim() -> Optional[bool]:
            try:
                return self._job_claim_matches(claimed_p, job_id, attempt_id, exp_sid)
            except OSError as exc:
                print(f"[CLUSTER WARN] Cannot verify claim {claimed_p.name} to publish or release done: {exc}", flush=True)
                return None

        owned = _still_owns_claim()
        if owned is None:
            return False
        if not owned:
            try:
                hb_p.unlink(missing_ok=True)
            except OSError:
                pass
            return False
        orig_ino = None
        try:
            orig_ino = _retry_cluster_io(claimed_p.stat).st_ino
        except OSError:
            return False
        sid_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", exp_sid or self.session_id)
        done_p = self.q_done / f"{sid_tag}.{job_id}.a{attempt_id}.json"
        published = False
        for pub_try in range(3):
            with self._job_commit_guard(job_id):
                if not _still_owns_claim():
                    break
                try:
                    if orig_ino is not None and claimed_p.stat().st_ino != orig_ino:
                        break
                    atomic_write_json(done_p, done_payload)
                    published = True
                    break
                except Exception:
                    pass
            if pub_try < 2:
                time.sleep(0.5)
        with self._job_commit_guard(job_id):
            owned = _still_owns_claim()
            if published and owned:
                try:
                    if orig_ino is None or _retry_cluster_io(claimed_p.stat).st_ino == orig_ino:
                        _retry_cluster_io(lambda: claimed_p.unlink(missing_ok=True))
                        _retry_cluster_io(lambda: hb_p.unlink(missing_ok=True))
                except OSError as exc:
                    print(f"[CLUSTER WARN] Published done but could not release claim {claimed_p.name}: {exc}", flush=True)
            elif owned is False:
                try:
                    hb_p.unlink(missing_ok=True)
                except OSError:
                    pass
        return published

    def _run_helper_worker_loop(self) -> None:
        worker_file = self.q_workers / f"{self.worker_node_id}.json"
        stop_ev = threading.Event()
        active_session: List[str] = [self._bound_primary_session_id]

        def _write_worker_hb(status: str = "idle") -> None:
            try:
                atomic_write_json(
                    worker_file,
                    {
                        "worker_node_id": self.worker_node_id,
                        "host": self.host_tag,
                        "pid": os.getpid(),
                        "session_id": active_session[0],
                        "num_slots": len(self.gpu_slots),
                        "slot_size": self.slot_size,
                        "status": status,
                        "ts": time.time(),
                        "utc": _utc_now(),
                    },
                )
            except OSError as exc:
                print(f"[CLUSTER HELPER WARN] Transient NAS error writing worker heartbeat: {exc}", flush=True)

        helper_launch_wall = time.time()
        bind_timeout_s = float(getattr(self, "_helper_bind_timeout_s", 600.0))
        my_alloc_job = str(getattr(self, "_alloc_job_id", "") or "")
        claim_p = self.cluster_dir / "primary.claim"
        requested_tag = str(getattr(self.args, "run_tag", "") or "").strip()
        attempt = getattr(self, "_attempt_uuid", "")
        floor_text = os.environ.get("_AS_PRE_BASELINE_EPOCH", "")
        floor = int(floor_text) if not attempt and re.fullmatch(r"[0-9]{1,18}", floor_text) else None
        guarded = bool(attempt or floor_text)
        bound_epoch = getattr(self, "_bound_primary_epoch", None)
        bound_job = my_alloc_job
        bound_tag = requested_tag
        if guarded:
            active_session[0] = ""
        launch_terminal_claims: set[str] = set()

        def _matches(doc, sid, epoch, expected_job):
            return (
                isinstance(doc, dict) and doc.get("session_id") == sid
                and type(doc.get("epoch")) is int and doc["epoch"] == epoch
                and doc.get("job_id", "") == expected_job
                and doc.get("attempt_uuid", "") == attempt
            )

        def _current_epoch(sid, epoch, expected_job):
            if type(epoch) is not int or epoch <= 0 or (floor is not None and epoch <= floor):
                return False
            epoch_p = self.cluster_dir / f"primary.epoch.{epoch}.claim"
            durable = json.loads(epoch_p.read_text(encoding="utf-8"))
            return _matches(durable, sid, epoch, expected_job) and epoch == self._max_primary_epoch(raise_on_io=True)

        def _can_bind(sid, claim, heartbeat):
            with self._primary_takeover_guard(exclusive=False):
                holder = json.loads(claim_p.read_text(encoding="utf-8"))
                epoch = claim.get("epoch")
                job = my_alloc_job or claim.get("job_id", "")
                if not (
                    sid not in launch_terminal_claims
                    and isinstance(job, str)
                    and _matches(holder, sid, epoch, job)
                    and _current_epoch(sid, epoch, job)
                ):
                    return False
                return not (guarded or requested_tag) or (
                    heartbeat.get("session_id") == sid
                    and heartbeat.get("worker_node_id") == holder.get("worker_node_id")
                    and type(heartbeat.get("epoch")) is int and heartbeat["epoch"] == epoch
                    and (not bound_tag or heartbeat.get("run_tag") == bound_tag)
                )

        def _check_terminal_sig(*, at_launch: bool = False, bind_expired: bool = False, bound: bool = False) -> bool:
            for sig_name, is_done in (("PIPELINE_DONE.json", True), ("PIPELINE_FAILED.json", False)):
                sig_p = self.cluster_dir / sig_name
                try:
                    if not sig_p.is_file():
                        continue
                    with self._primary_takeover_guard(exclusive=False):
                        with sig_p.open(encoding="utf-8") as stream:
                            s_doc = json.load(stream)
                            sig_stat = os.fstat(stream.fileno())
                        s_sid = s_doc.get("session_id")
                        s_epoch = s_doc.get("epoch")
                        job = bound_job if bound else my_alloc_job
                        if (
                            not isinstance(s_sid, str) or not s_sid
                            or type(s_epoch) is not int or s_epoch <= 0
                            or not isinstance(job, str) or not _matches(s_doc, s_sid, s_epoch, job)
                            or s_doc.get("ok") is not is_done
                            or (bound_tag and s_doc.get("run_tag") != bound_tag)
                            or (active_session[0] and s_sid != active_session[0])
                            or (floor is not None and s_epoch <= floor)
                        ):
                            continue
                        if bound and s_epoch != bound_epoch:
                            continue
                        if not bound and not _current_epoch(s_sid, s_epoch, job):
                            continue
                        if guarded and not bound_tag:
                            saved_tag = json.loads(self.state_path.read_text(encoding="utf-8")).get("run_tag")
                            if not saved_tag or s_doc.get("run_tag") != saved_tag:
                                continue
                        if not bound:
                            try:
                                raw_claim = claim_p.read_text(encoding="utf-8")
                            except FileNotFoundError:
                                pass
                            else:
                                if not _matches(json.loads(raw_claim), s_sid, s_epoch, job):
                                    continue
                        if not bound and not attempt and floor is None and (at_launch or s_sid in launch_terminal_claims or sig_stat.st_mtime <= helper_launch_wall):
                            launch_terminal_claims.add(s_sid)
                            if floor_text or not bind_expired or sig_stat.st_mtime < helper_launch_wall - 60.0:
                                continue
                except (OSError, ValueError, AttributeError):
                    continue
                if is_done:
                    print(f"[CLUSTER HELPER] Primary already completed ({sig_p}); exiting cleanly.", flush=True)
                    return True
                reason = "Primary failed" if bound else "Primary failed before bind"
                raise RuntimeError(f"CLUSTER_HELPER_ABORTED: {reason}: {s_doc.get('error', '')}")
            return False

        if _check_terminal_sig(at_launch=True):
            return
        if active_session[0] in launch_terminal_claims:
            active_session[0] = ""

        self._helper_no_egl = bool(getattr(self.args, "train_only_no_egl", False))
        if (not bool(self.args.skip_egl_smoke)) and (not self._helper_no_egl):
            try:
                self._run_parallel_egl_smoke("plugin")
                val_lnk_h = self.repo_dir / "data" / "calvin" / "validation"
                if (
                    val_lnk_h.is_dir()
                    and (self.repo_dir / "data" / "calvin" / "sequences_original1000.json").is_file()
                    and (self.repo_dir / "third_party" / "calvin" / "calvin_env").is_dir()
                    and (self.repo_dir / "third_party" / "calvin" / "calvin_models").is_dir()
                ):
                    self._run_parallel_egl_smoke("calvin_env", val_dir=val_lnk_h)
            except Exception as _h_egl_exc:
                if bool(getattr(self.args, "auto_train_only_on_egl_fail", 0)) and (not bool(getattr(self.args, "eval_deferred", False))):
                    self._helper_no_egl = True
                    print(
                        f"[CLUSTER HELPER EGL FALLBACK] EGL smoke failed on helper node ({self._redact_secrets(str(_h_egl_exc))}); "
                        "continuing for pure-GPU training jobs.",
                        flush=True,
                    )
                else:
                    raise

        bind_deadline = time.monotonic() + bind_timeout_s
        while not active_session[0]:
            bind_expired = time.monotonic() >= bind_deadline
            if _check_terminal_sig(bind_expired=bind_expired):
                return
            phb_p = self.cluster_dir / "primary_heartbeat.json"
            if claim_p.is_file():
                try:
                    c_doc = json.loads(claim_p.read_text(encoding="utf-8"))
                    c_sid = str(c_doc.get("session_id", "")).strip()
                    c_wid = str(c_doc.get("worker_node_id", "")).strip()
                    c_job = str(c_doc.get("job_id", "") or "")
                    if floor is not None and (type(c_doc.get("epoch")) is not int or c_doc["epoch"] <= floor):
                        c_sid = ""
                    if c_doc.get("attempt_uuid", "") != attempt:
                        c_sid = ""
                    if c_sid in launch_terminal_claims or (my_alloc_job and c_job != my_alloc_job):
                        c_sid = ""
                    last_ts = max(float(c_doc.get("ts", 0.0) or 0.0), float(claim_p.stat().st_mtime))
                    h_doc = {}
                    if phb_p.is_file():
                        try:
                            h_doc = json.loads(phb_p.read_text(encoding="utf-8"))
                            if h_doc.get("session_id") == c_sid and h_doc.get("worker_node_id") == c_wid:
                                last_ts = max(last_ts, float(h_doc.get("ts", 0.0) or 0.0), float(phb_p.stat().st_mtime))
                        except Exception:
                            pass
                    if c_sid and (time.time() - last_ts) < float(self._primary_stale_timeout_s) and _can_bind(c_sid, c_doc, h_doc):
                        bound_epoch, bound_job = c_doc["epoch"], c_job
                        if guarded and not bound_tag:
                            bound_tag = str(h_doc.get("run_tag") or "")
                        active_session[0] = c_sid
                        break
                except Exception:
                    pass
            if bind_expired:
                raise RuntimeError(f"CLUSTER_HELPER_ABORTED: Timed out waiting {bind_timeout_s:.0f}s for active fresh Primary session_id.")
            now_mono = time.monotonic()
            bind_remaining = max(0.0, bind_deadline - now_mono)
            time.sleep(min(bind_remaining, 0.2, max(0.02, float(self._cluster_poll_s))))

        active_jobs_lock = threading.Lock()
        active_local_jobs = [0]

        def _slot_loop(slot_idx: int) -> None:
            while not stop_ev.is_set():
                with active_jobs_lock:
                    cur_sid = active_session[0]
                    claimed = self._claim_next_pending_job(slot_idx, expected_session_id=cur_sid)
                    if claimed is not None:
                        active_local_jobs[0] += 1
                if claimed is None:
                    stop_ev.wait(timeout=max(0.02, float(self._cluster_poll_s)))
                    continue
                job, claimed_p, hb_p, reserved_s1 = claimed
                job_id = str(job["job_id"])
                attempt_id = int(job.get("attempt_id", 1))
                try:
                    try:
                        res = self._execute_slot_job(
                            job,
                            slot_idx,
                            hb_path=hb_p,
                            claimed_path=claimed_p,
                            cancel_event=stop_ev,
                        )
                        done_payload = {k: v for k, v in res.items() if k != "exc"}
                    except BaseException as exc:
                        done_payload = {
                            "job_id": job_id,
                            "session_id": str(job.get("session_id", "")),
                            "attempt_id": attempt_id,
                            "ok": False,
                            "error": self._redact_secrets(f"{type(exc).__name__}: {exc}"),
                            "worker_node_id": self.worker_node_id,
                            "host": self.host_tag,
                            "slot_idx": slot_idx,
                            "log_path": "",
                            "finished_utc": _utc_now(),
                            "wall_s": 0.0,
                        }
                    finally:
                        if reserved_s1:
                            with self._local_s1_lock:
                                self._local_s1_active = max(0, self._local_s1_active - 1)
                    self._publish_done_and_release_claim(job_id, claimed_p, hb_p, done_payload)
                finally:
                    with active_jobs_lock:
                        active_local_jobs[0] = max(0, active_local_jobs[0] - 1)

        _write_worker_hb("running")
        threads = [
            threading.Thread(target=_slot_loop, args=(si,), daemon=True)
            for si in range(len(self.gpu_slots))
        ]
        last_seen_hb_mono = time.monotonic()
        last_hb_write = 0.0
        primary_err: Optional[str] = None
        try:
            for t in threads:
                t.start()
            while not stop_ev.is_set():
                now_m = time.monotonic()
                if (now_m - last_hb_write) >= max(0.2, float(self._cluster_hb_interval_s)):
                    _write_worker_hb("running")
                    last_hb_write = now_m

                if _check_terminal_sig(bound=True):
                    break

                phb_p = self.cluster_dir / "primary_heartbeat.json"
                hb_ok = False
                try:
                    if phb_p.is_file():
                        phb = json.loads(phb_p.read_text(encoding="utf-8"))
                        if isinstance(phb, dict) and phb:
                            if phb.get("session_id") and str(phb["session_id"]) != active_session[0]:
                                new_sid = str(phb["session_id"]).strip()
                                claim_chk_p = self.cluster_dir / "primary.claim"
                                claim_still_same = None
                                rebound_old_sid: Optional[str] = None
                                if claim_chk_p.is_file():
                                    try:
                                        c_chk = json.loads(claim_chk_p.read_text(encoding="utf-8"))
                                        c_chk_sid = str(c_chk.get("session_id", "")).strip()
                                        c_chk_job = str(c_chk.get("job_id", "") or "")
                                        can_rebind = _can_bind(new_sid, c_chk, phb)
                                        with active_jobs_lock:
                                            claim_still_same = (c_chk_sid == active_session[0])
                                            if can_rebind and new_sid and c_chk_sid == new_sid and c_chk_job == bound_job and active_local_jobs[0] == 0:
                                                rebound_old_sid = active_session[0]
                                                bound_epoch, bound_job = c_chk["epoch"], c_chk_job
                                                active_session[0] = new_sid
                                    except Exception:
                                        pass
                                if rebound_old_sid is not None:
                                    _write_worker_hb("running")
                                    last_hb_write = now_m
                                    hb_ok = True
                                    print(
                                        f"[CLUSTER HELPER] Re-bound to new Primary session_id={new_sid} (was {rebound_old_sid}, 0 active local jobs).",
                                        flush=True,
                                    )
                                elif claim_still_same is False:
                                    primary_err = f"Primary session changed ({active_session[0]} -> {phb['session_id']})"
                                    break
                            elif phb.get("ts") is not None:
                                p_ts = max(float(phb.get("ts", 0.0) or 0.0), float(phb_p.stat().st_mtime))
                                if (time.time() - p_ts) > max(float(self._stale_claim_timeout_s), float(self._primary_stale_timeout_s)):
                                    primary_err = f"Primary heartbeat stale for > {time.time() - p_ts:.0f}s"
                                    break
                                hb_ok = True
                except Exception:
                    hb_ok = False
                if hb_ok:
                    last_seen_hb_mono = now_m
                elif (now_m - last_seen_hb_mono) > 600.0:
                    primary_err = "Primary heartbeat unreadable or disappeared for > 600s"
                    break

                time.sleep(max(0.02, float(self._cluster_poll_s)))
        except (PipelineStop, KeyboardInterrupt):
            stop_ev.set()
            self._stop_active_commands()
            raise
        finally:
            stop_ev.set()
            self._join_slot_threads(threads)
            worker_file.unlink(missing_ok=True)

        if primary_err is not None:
            raise RuntimeError(f"CLUSTER_HELPER_ABORTED: {primary_err}")

    def _dispatch_parallel_jobs(
        self,
        initial_jobs: Sequence[Dict[str, Any]],
        *,
        on_job_done: Optional[Any] = None,
        allow_job_failure: bool = False,
        batch_label: str = "parallel_batch",
    ) -> Dict[str, Dict[str, Any]]:
        if not initial_jobs:
            return {}
        self._assert_still_primary()
        if self._primary_lease_lost.is_set():
            raise RuntimeError("Primary heartbeat thread lost lease")
        active_jobs: Dict[str, Dict[str, Any]] = {}
        active_attempts: Dict[str, int] = {}
        results: Dict[str, Dict[str, Any]] = {}
        local_excs: Dict[Tuple[str, int], BaseException] = {}
        local_excs_lock = threading.Lock()
        active_logs: Dict[int, Path] = {}
        active_logs_lock = threading.Lock()
        stop_ev = threading.Event()
        wake_ev = threading.Event()
        consumed_evs: Dict[str, threading.Event] = {}
        consumed_lock = threading.Lock()
        claim_tracker: Dict[str, Tuple[Tuple[float, float, float], float]] = {}
        missing_since: Dict[str, float] = {}
        session_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.session_id)

        def _done_paths(job_id: str, attempt_id: int) -> Tuple[Path, Path, Path]:
            return (
                self.q_done / f"{session_tag}.{job_id}.a{attempt_id}.json",
                self.q_done / f"{job_id}.a{attempt_id}.json",
                self.q_done / f"{job_id}.json",
            )

        def _find_done(paths: Sequence[Path]) -> Optional[Path]:
            for path in paths:
                try:
                    if stat.S_ISREG(path.stat().st_mode):
                        return path
                except FileNotFoundError:
                    continue
            return None

        def _has_current_done(job_id: str) -> bool:
            return _find_done(_done_paths(job_id, active_attempts.get(job_id, 1))) is not None

        def _enqueue(job: Dict[str, Any], *, priority: int = 50) -> None:
            self._job_seq += 1
            j_copy = dict(job)
            jid = str(j_copy["job_id"])
            att = active_attempts.get(jid, 0) + 1
            active_attempts[jid] = att
            j_copy["session_id"] = self.session_id
            j_copy["attempt_id"] = att
            j_copy["cmd"] = self._encode_job_tokens(j_copy.get("cmd", []))
            j_copy["cwd"] = self._encode_job_tokens([str(j_copy.get("cwd", self.repo_dir))])[0]
            j_copy.setdefault("reclaims", 0)
            active_jobs[jid] = j_copy
            missing_since.pop(jid, None)
            with consumed_lock:
                consumed_evs[jid] = threading.Event()
            for old_d in self.q_done.glob(f"{jid}.a*.json"):
                old_d.unlink(missing_ok=True)
            (self.q_done / f"{jid}.json").unlink(missing_ok=True)
            fname = f"{int(priority):02d}_{self._job_seq:06d}_{jid}.json"
            atomic_write_json(self.q_pending / fname, j_copy)

        for j in initial_jobs:
            _enqueue(j, priority=int(j.get("priority", 50)))

        def _primary_slot_loop(slot_idx: int) -> None:
            while not stop_ev.is_set():
                claimed = self._claim_next_pending_job(slot_idx, expected_session_id=self.session_id)
                if claimed is None:
                    stop_ev.wait(timeout=max(0.02, float(self._cluster_poll_s)))
                    continue
                job, claimed_p, hb_p, reserved_s1 = claimed
                jid = str(job["job_id"])
                att = int(job.get("attempt_id", 1))
                log_rel = str(job.get("log_rel", f"logs/{jid}.log"))
                log_p = Path(log_rel) if Path(log_rel).is_absolute() else (self.work_dir / log_rel)
                with active_logs_lock:
                    active_logs[slot_idx] = log_p
                try:
                    res = self._execute_slot_job(
                        job,
                        slot_idx,
                        hb_path=hb_p,
                        claimed_path=claimed_p,
                        cancel_event=stop_ev,
                    )
                    if res.get("exc") is not None:
                        with local_excs_lock:
                            local_excs[(jid, att)] = res["exc"]
                    done_payload = {k: v for k, v in res.items() if k != "exc"}
                except BaseException as exc:
                    with local_excs_lock:
                        local_excs[(jid, att)] = exc
                    done_payload = {
                        "job_id": jid,
                        "session_id": self.session_id,
                        "attempt_id": att,
                        "ok": False,
                        "error": self._redact_secrets(f"{type(exc).__name__}: {exc}"),
                        "worker_node_id": self.worker_node_id,
                        "host": self.host_tag,
                        "slot_idx": slot_idx,
                        "log_path": str(log_p),
                        "finished_utc": _utc_now(),
                        "wall_s": 0.0,
                    }
                finally:
                    with active_logs_lock:
                        active_logs.pop(slot_idx, None)
                    if reserved_s1:
                        with self._local_s1_lock:
                            self._local_s1_active = max(0, self._local_s1_active - 1)
                published = self._publish_done_and_release_claim(jid, claimed_p, hb_p, done_payload)
                if published and (not bool(done_payload.get("ok"))) and (not allow_job_failure):
                    stop_ev.set()
                wake_ev.set()
                if published and len(self.gpu_slots) == 1 and (not stop_ev.is_set()):
                    with consumed_lock:
                        cev = consumed_evs.get(jid)
                    if cev is not None:
                        while (not cev.wait(timeout=0.05)) and (not stop_ev.is_set()):
                            pass

        threads = [
            threading.Thread(target=_primary_slot_loop, args=(si,), daemon=True)
            for si in range(len(self.gpu_slots))
        ]
        last_remote_hb = time.monotonic()
        last_lease_chk = time.monotonic()
        done_io_errs: Dict[str, int] = {}
        glob_io_errs = 0
        fatal_exc: Optional[BaseException] = None
        try:
            for t in threads:
                t.start()
            while active_jobs:
                now_mono = time.monotonic()
                if self._primary_lease_lost.is_set() or (now_mono - last_lease_chk) >= max(2.0, float(self._cluster_hb_interval_s)):
                    last_lease_chk = now_mono
                    if self._primary_lease_lost.is_set():
                        self._assert_still_primary()
                        raise RuntimeError("Primary heartbeat thread lost lease")
                    try:
                        self._assert_still_primary()
                    except OSError as l_exc:
                        with contextlib.suppress(OSError, ValueError):
                            print(f"[CLUSTER WARN] Primary claim read failed: {l_exc}", flush=True)
                        last_lease_chk = 0.0
                        time.sleep(0.5)
                        continue

                progressed = False
                for jid in list(active_jobs.keys()):
                    exp_att = int(active_attempts.get(jid, 1))
                    done_paths = _done_paths(jid, exp_att)
                    done_p = done_paths[0]
                    try:
                        candidate = _find_done(done_paths)
                        if candidate is None:
                            done_io_errs.pop(done_p.name, None)
                            continue
                        done_p = candidate
                        raw_done_txt = done_p.read_text(encoding="utf-8")
                    except FileNotFoundError:
                        done_io_errs.pop(done_p.name, None)
                        continue
                    except UnicodeDecodeError:
                        n_bd = self._corrupt_done_tries.get(done_p.name, 0) + 1
                        self._corrupt_done_tries[done_p.name] = n_bd
                        if n_bd >= 20:
                            bad_dst = self.q_done / f".corrupt_{done_p.name}.{int(time.time())}.bad"
                            try:
                                os.replace(str(done_p), str(bad_dst))
                            except OSError:
                                done_p.unlink(missing_ok=True)
                            self._corrupt_done_tries.pop(done_p.name, None)
                        continue
                    except OSError as d_io_exc:
                        d_err_n = done_io_errs.get(done_p.name, 0) + 1
                        done_io_errs[done_p.name] = d_err_n
                        if d_err_n in (1, 5, 10, 20):
                            print(
                                f"[CLUSTER WARN] Transient NAS error reading {done_p.name} ({d_err_n}/20): {d_io_exc}",
                                flush=True,
                            )
                        if d_err_n >= 20:
                            raise
                        continue
                    try:
                        res = json.loads(raw_done_txt)
                        if not isinstance(res, dict):
                            raise ValueError("done payload must be a JSON object")
                        if not isinstance(res.get("ok"), bool):
                            raise ValueError(f"done payload ok must be bool, got {res.get('ok')!r}")
                        res_jid = str(res.get("job_id", ""))
                        if res_jid != jid:
                            raise ValueError(f"done payload job_id mismatch ({res_jid!r} != {jid!r})")
                        raw_att = res.get("attempt_id", exp_att if done_p.name == f"{jid}.json" else -1)
                        if isinstance(raw_att, bool) or not isinstance(raw_att, int):
                            raise ValueError(f"done payload attempt_id must be int, got {raw_att!r}")
                        res_att = int(raw_att)
                        self._corrupt_done_tries.pop(done_p.name, None)
                        done_io_errs.pop(done_p.name, None)
                    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as parse_exc:
                        n_bd = self._corrupt_done_tries.get(done_p.name, 0) + 1
                        self._corrupt_done_tries[done_p.name] = n_bd
                        if n_bd in (1, 3, 10, 20):
                            print(
                                f"[CLUSTER WARN] Unreadable/invalid done file {done_p.name} (attempt {n_bd}/20): {parse_exc}",
                                flush=True,
                            )
                        if n_bd >= 20:
                            bad_dst = self.q_done / f".corrupt_{done_p.name}.{int(time.time())}.bad"
                            quarantined_ok = False
                            try:
                                os.replace(str(done_p), str(bad_dst))
                                quarantined_ok = True
                            except OSError:
                                try:
                                    done_p.unlink(missing_ok=True)
                                    quarantined_ok = not done_p.exists()
                                except OSError:
                                    quarantined_ok = False
                            if quarantined_ok:
                                self._corrupt_done_tries.pop(done_p.name, None)
                                with consumed_lock:
                                    cev_q = consumed_evs.get(jid)
                                if cev_q is not None:
                                    cev_q.set()
                            else:
                                d_err_q = done_io_errs.get(done_p.name, 0) + 1
                                done_io_errs[done_p.name] = d_err_q
                                if d_err_q >= 20:
                                    raise RuntimeError(
                                        f"[{batch_label}] Failed to quarantine corrupt done file {done_p.name} after {d_err_q} attempts!"
                                    )
                        continue
                    res_sid = str(res.get("session_id", ""))
                    if res_sid != self.session_id or res_att != exp_att:
                        try:
                            done_p.unlink(missing_ok=True)
                        except OSError:
                            pass
                        continue
                    try:
                        done_p.unlink(missing_ok=True)
                    except OSError:
                        pass
                    active_jobs.pop(jid, None)
                    missing_since.pop(jid, None)
                    results[jid] = res
                    progressed = True
                    if (not res["ok"]) and (not allow_job_failure):
                        with local_excs_lock:
                            orig_exc = local_excs.get((jid, exp_att))
                        log_f = res.get("log_path")
                        if log_f and Path(str(log_f)).is_file():
                            self._active_child_log = Path(str(log_f))
                            self._active_stage_label = jid
                        fatal_exc = orig_exc if orig_exc is not None else RuntimeError(
                            f"[{batch_label}] Job {jid} failed on {res.get('worker_node_id')}: {res.get('error')}"
                        )
                        with consumed_lock:
                            cev_f = consumed_evs.pop(jid, None)
                        if cev_f is not None:
                            cev_f.set()
                        break
                    if on_job_done is not None:
                        on_job_done(jid, res, _enqueue)
                    with consumed_lock:
                        cev_d = consumed_evs.pop(jid, None)
                    if cev_d is not None:
                        cev_d.set()
                if fatal_exc is not None:
                    break

                now_mono = time.monotonic()
                seen_claim_names: set[str] = set()
                claimed_jids: set[str] = set()
                try:
                    claimed_list = list(self.q_claimed.glob("*.json"))
                except OSError as g_exc:
                    glob_io_errs += 1
                    print(
                        f"[CLUSTER WARN] Transient NAS error listing q_claimed ({glob_io_errs}/20): {g_exc}",
                        flush=True,
                    )
                    if glob_io_errs >= 20:
                        raise
                    wake_ev.wait(timeout=min(0.5, max(0.05, float(self._cluster_poll_s))))
                    wake_ev.clear()
                    continue
                for cl_p in claimed_list:
                    c_job: Optional[Dict[str, Any]] = None
                    cl_mtime = -1.0
                    unreadable_claim = False
                    try:
                        c_job = json.loads(cl_p.read_text(encoding="utf-8"))
                        cl_mtime = float(cl_p.stat().st_mtime)
                        if not isinstance(c_job, dict):
                            unreadable_claim = True
                    except FileNotFoundError:
                        try:
                            unreadable_claim = cl_p.exists()
                        except OSError:
                            unreadable_claim = True
                        if not unreadable_claim:
                            continue
                    except (UnicodeDecodeError, OSError, json.JSONDecodeError, ValueError):
                        unreadable_claim = True
                    if unreadable_claim:
                        matched_aids = [
                            aid
                            for aid in active_jobs
                            if re.match(r"^\d+_\d+_" + re.escape(aid) + r"\.", cl_p.name)
                        ]
                        if matched_aids:
                            seen_claim_names.add(cl_p.name)
                            for m_aid in matched_aids:
                                claimed_jids.add(m_aid)
                            try:
                                cl_mtime = float(cl_p.stat().st_mtime)
                            except OSError:
                                cl_mtime = -1.0
                            hb_p_u = cl_p.with_suffix(".hb")
                            hb_mt_u = -1.0
                            hb_ts_u = -1.0
                            try:
                                if hb_p_u.is_file():
                                    hb_mt_u = float(hb_p_u.stat().st_mtime)
                                    hb_d_u = json.loads(hb_p_u.read_text(encoding="utf-8"))
                                    if isinstance(hb_d_u, dict):
                                        hb_ts_u = float(hb_d_u.get("ts", -1.0) or -1.0)
                            except (OSError, json.JSONDecodeError, ValueError):
                                pass
                            sig_u = (cl_mtime, hb_mt_u, hb_ts_u)
                            prev_u = claim_tracker.get(cl_p.name)
                            if prev_u is None or prev_u[0] != sig_u:
                                claim_tracker[cl_p.name] = (sig_u, now_mono)
                                idle_u = 0.0
                            else:
                                idle_u = now_mono - prev_u[1]
                            if idle_u > float(self._stale_claim_timeout_s):
                                try:
                                    with contextlib.ExitStack() as _ulk_st:
                                        for _m_id in sorted(set(matched_aids)):
                                            _ulk_st.enter_context(self._job_commit_guard(_m_id))
                                        if any(_has_current_done(m_aid) for m_aid in matched_aids):
                                            continue
                                        if any(self._is_shared_train_job(active_jobs[m_aid]) for m_aid in matched_aids):
                                            old_wid_u = None
                                            try:
                                                if hb_p_u.is_file():
                                                    old_wid_u = str(json.loads(hb_p_u.read_text(encoding="utf-8")).get("worker_node_id", "") or "")
                                            except Exception:
                                                pass
                                            if not self._shared_train_worker_proven_dead(old_wid_u):
                                                fatal_exc = RuntimeError(
                                                    f"[{batch_label}] Shared-dir training job(s) {matched_aids} unreadable stale claim without idle confirmation from worker {old_wid_u!r}; refusing concurrent write."
                                                )
                                                break
                                        cl_p.unlink(missing_ok=True)
                                        hb_p_u.unlink(missing_ok=True)
                                        still_u = cl_p.exists()
                                except OSError:
                                    still_u = True
                                if not still_u:
                                    claim_tracker.pop(cl_p.name, None)
                                    reclaim_grace = 55.0 if float(self._cluster_hb_interval_s) >= 1.0 else min(0.5, max(0.05, float(self._cluster_hb_interval_s)))
                                    time.sleep(reclaim_grace)
                                    for m_aid in matched_aids:
                                        reclaims_u = int(active_jobs[m_aid].get("reclaims", 0))
                                        if reclaims_u >= 2:
                                            fatal_exc = RuntimeError(
                                                f"[{batch_label}] Job {m_aid} stalled/abandoned {reclaims_u + 1} times (unreadable stale claim > {self._stale_claim_timeout_s:.0f}s)!"
                                            )
                                            break
                                        new_att_u = active_attempts.get(m_aid, 1) + 1
                                        active_attempts[m_aid] = new_att_u
                                        re_job_u = dict(active_jobs[m_aid])
                                        re_job_u["reclaims"] = reclaims_u + 1
                                        re_job_u["attempt_id"] = new_att_u
                                        active_jobs[m_aid] = re_job_u
                                        with consumed_lock:
                                            old_cev_u = consumed_evs.get(m_aid)
                                            if old_cev_u is not None:
                                                old_cev_u.set()
                                            consumed_evs[m_aid] = threading.Event()
                                        self._job_seq += 1
                                        re_fname_u = f"05_{self._job_seq:06d}_{m_aid}.json"
                                        try:
                                            atomic_write_json(self.q_pending / re_fname_u, re_job_u)
                                        except OSError as rqu_exc:
                                            glob_io_errs += 1
                                            if glob_io_errs >= 20:
                                                raise rqu_exc
                                    if fatal_exc is not None:
                                        break
                        continue
                    cid = str(c_job.get("job_id", ""))
                    if cid not in active_jobs or str(c_job.get("session_id", "")) != self.session_id:
                        continue
                    if int(c_job.get("attempt_id", 1)) != int(active_attempts.get(cid, 1)):
                        try:
                            cl_p.unlink(missing_ok=True)
                            cl_p.with_suffix(".hb").unlink(missing_ok=True)
                        except OSError:
                            pass
                        continue
                    seen_claim_names.add(cl_p.name)
                    claimed_jids.add(cid)
                    hb_p = cl_p.with_suffix(".hb")
                    hb_mtime = -1.0
                    hb_ts = -1.0
                    try:
                        if hb_p.is_file():
                            hb_mtime = float(hb_p.stat().st_mtime)
                            hb_doc = json.loads(hb_p.read_text(encoding="utf-8"))
                            hb_ts = float(hb_doc.get("ts", -1.0) or -1.0)
                    except (OSError, json.JSONDecodeError, ValueError):
                        pass
                    sig = (cl_mtime, hb_mtime, hb_ts)
                    prev_tr = claim_tracker.get(cl_p.name)
                    if prev_tr is None or prev_tr[0] != sig:
                        claim_tracker[cl_p.name] = (sig, now_mono)
                        idle_s = 0.0
                    else:
                        idle_s = now_mono - prev_tr[1]
                    if idle_s > float(self._stale_claim_timeout_s):
                        reclaims = int(active_jobs[cid].get("reclaims", 0))
                        try:
                            with self._job_commit_guard(cid):
                                if _has_current_done(cid):
                                    continue
                                if self._is_shared_train_job(active_jobs[cid]):
                                    old_wid = None
                                    try:
                                        if hb_p.is_file():
                                            old_wid = str(json.loads(hb_p.read_text(encoding="utf-8")).get("worker_node_id", "") or "")
                                    except Exception:
                                        pass
                                    if not self._shared_train_worker_proven_dead(old_wid):
                                        fatal_exc = RuntimeError(
                                            f"[{batch_label}] Shared-dir training job {cid} claim stale without idle confirmation from worker {old_wid!r}; refusing concurrent write."
                                        )
                                        break
                                if reclaims >= 2:
                                    fatal_exc = RuntimeError(
                                        f"[{batch_label}] Job {cid} stalled/abandoned {reclaims + 1} times (stale claim > {self._stale_claim_timeout_s:.0f}s)!"
                                    )
                                cl_p.unlink(missing_ok=True)
                                hb_p.unlink(missing_ok=True)
                                still_there = cl_p.exists()
                        except OSError:
                            still_there = True
                        if fatal_exc is not None:
                            break
                        if still_there:
                            continue
                        new_att = active_attempts.get(cid, 1) + 1
                        active_attempts[cid] = new_att
                        re_job = dict(active_jobs[cid])
                        re_job["reclaims"] = reclaims + 1
                        re_job["attempt_id"] = new_att
                        active_jobs[cid] = re_job
                        with consumed_lock:
                            old_cev_r = consumed_evs.get(cid)
                            if old_cev_r is not None:
                                old_cev_r.set()
                            consumed_evs[cid] = threading.Event()
                        self._job_seq += 1
                        re_fname = f"05_{self._job_seq:06d}_{cid}.json"
                        print(
                            f"[CLUSTER RECLAIM] Stale claim {cl_p.name} (idle {idle_s:.1f}s) -> re-queueing {cid} (attempt {new_att}, reclaims={re_job['reclaims']})",
                            flush=True,
                        )
                        claim_tracker.pop(cl_p.name, None)
                        reclaim_grace = 55.0 if float(self._cluster_hb_interval_s) >= 1.0 else min(0.5, max(0.05, float(self._cluster_hb_interval_s)))
                        time.sleep(reclaim_grace)
                        try:
                            atomic_write_json(self.q_pending / re_fname, re_job)
                        except OSError as rq_exc:
                            glob_io_errs += 1
                            print(f"[CLUSTER WARN] Transient NAS error writing reclaim {re_fname} ({glob_io_errs}/20): {rq_exc}", flush=True)
                            if glob_io_errs >= 20:
                                raise
                for stale_k in [k for k in claim_tracker.keys() if k not in seen_claim_names]:
                    claim_tracker.pop(stale_k, None)
                if fatal_exc is not None:
                    break

                try:
                    pending_names = [p.name for p in self.q_pending.glob("*.json") if not p.name.startswith(".")]
                    glob_io_errs = 0
                except OSError as p_exc:
                    glob_io_errs += 1
                    print(
                        f"[CLUSTER WARN] Transient NAS error listing q_pending ({glob_io_errs}/20): {p_exc}",
                        flush=True,
                    )
                    if glob_io_errs >= 20:
                        raise
                    wake_ev.wait(timeout=min(0.5, max(0.05, float(self._cluster_poll_s))))
                    wake_ev.clear()
                    continue
                missing_grace_s = max(5.0, 5.0 * float(self._cluster_poll_s))
                for jid in list(active_jobs.keys()):
                    try:
                        in_done = _has_current_done(jid)
                    except OSError:
                        in_done = True
                    in_pend = any(n.endswith(f"_{jid}.json") for n in pending_names)
                    in_claim = jid in claimed_jids
                    if in_done or in_pend or in_claim:
                        missing_since.pop(jid, None)
                        continue
                    t_miss = missing_since.setdefault(jid, now_mono)
                    if (now_mono - t_miss) > missing_grace_s:
                        if self._is_shared_train_job(active_jobs[jid]):
                            fatal_exc = RuntimeError(
                                f"[{batch_label}] Shared-dir training job {jid} disappeared from queue directories without idle confirmation; refusing concurrent write."
                            )
                            break
                        reclaims = int(active_jobs[jid].get("reclaims", 0))
                        if reclaims >= 2:
                            fatal_exc = RuntimeError(
                                f"[{batch_label}] Job {jid} disappeared from queue directories {reclaims + 1} times!"
                            )
                            break
                        new_att = active_attempts.get(jid, 1) + 1
                        active_attempts[jid] = new_att
                        re_job = dict(active_jobs[jid])
                        re_job["reclaims"] = reclaims + 1
                        re_job["attempt_id"] = new_att
                        active_jobs[jid] = re_job
                        missing_since.pop(jid, None)
                        with consumed_lock:
                            old_cev_m = consumed_evs.get(jid)
                            if old_cev_m is not None:
                                old_cev_m.set()
                            consumed_evs[jid] = threading.Event()
                        self._job_seq += 1
                        re_fname = f"05_{self._job_seq:06d}_{jid}.json"
                        print(
                            f"[CLUSTER RECOVERY] Missing job {jid} absent from pending/claimed/done -> re-queueing (attempt {new_att})",
                            flush=True,
                        )
                        try:
                            atomic_write_json(self.q_pending / re_fname, re_job)
                        except OSError as mr_exc:
                            glob_io_errs += 1
                            print(f"[CLUSTER WARN] Transient NAS error writing recovery {re_fname} ({glob_io_errs}/20): {mr_exc}", flush=True)
                            if glob_io_errs >= 20:
                                raise
                if fatal_exc is not None:
                    break

                if self.sync.enabled and self._heartbeat_interval_s > 0.0:
                    now_m = time.monotonic()
                    if (now_m - last_remote_hb) >= float(self._heartbeat_interval_s):
                        last_remote_hb = now_m
                        hb_ups: List[Tuple[Path, str]] = []
                        with active_logs_lock:
                            snap_logs = list(active_logs.items())
                        for si, lp in snap_logs:
                            tp = _write_log_tail_snapshot(lp)
                            if tp is not None:
                                hb_ups.append((tp, f"logs/live_slot{si}_{tp.name}"))
                        self._save_and_report(
                            f"Heartbeat {batch_label} (active={len(active_jobs)}, done={len(results)})",
                            extra_uploads=hb_ups,
                            heartbeat_only=True,
                        )

                if not progressed:
                    wake_ev.wait(timeout=min(0.25, max(0.02, float(self._cluster_poll_s))))
                    wake_ev.clear()
        except (PipelineStop, KeyboardInterrupt):
            stop_ev.set()
            self._stop_active_commands()
            raise
        finally:
            stop_ev.set()
            with consumed_lock:
                for cev_x in consumed_evs.values():
                    cev_x.set()
                consumed_evs.clear()
            try:
                if fatal_exc is not None or active_jobs:
                    still_mine = not self._primary_lease_lost.is_set()
                    if still_mine:
                        try:
                            self._assert_still_primary()
                        except Exception:
                            still_mine = False
                    if still_mine:
                        for rem_p in self.q_pending.glob("*.json"):
                            try:
                                rdoc = json.loads(rem_p.read_text(encoding="utf-8"))
                                if str(rdoc.get("session_id", "")) == self.session_id:
                                    rem_p.unlink(missing_ok=True)
                            except Exception:
                                pass
            finally:
                self._join_slot_threads(threads)

        if fatal_exc is not None:
            raise fatal_exc
        return results

    def _hf_snapshot(self, local_dir: Path, allow_patterns: Sequence[str]) -> None:
        from huggingface_hub import snapshot_download

        local_dir.mkdir(parents=True, exist_ok=True)
        base_workers = max(1, int(self.args.hf_max_workers))
        worker_schedule = [base_workers, max(4, base_workers // 2), 4, 2, 2]
        for attempt in range(1, 6):
            mw = worker_schedule[min(attempt - 1, len(worker_schedule) - 1)]
            try:
                print(
                    f"[HF-DL] snapshot_download {self.args.hf_repo_id}@{self.args.hf_revision} "
                    f"patterns={list(allow_patterns)} max_workers={mw} -> {local_dir} (attempt {attempt}/5)",
                    flush=True,
                )
                snapshot_download(
                    repo_id=str(self.args.hf_repo_id),
                    repo_type="dataset",
                    revision=str(self.args.hf_revision),
                    local_dir=str(local_dir),
                    allow_patterns=list(allow_patterns),
                    token=self.hf_token,
                    max_workers=mw,
                )
                return
            except Exception as exc:
                err_s = self._redact_secrets(str(exc))
                print(f"[HF-DL WARN] attempt {attempt}/5 (workers={mw}) failed: {err_s[:400]}", flush=True)
                if attempt == 5:
                    raise
                is_429 = ("429" in err_s) or ("Too Many Requests" in err_s)
                sleep_s = (30 * attempt if is_429 else 10 * attempt) + random.uniform(1.0, 5.0)
                time.sleep(min(180.0, sleep_s))

    def _hf_redownload_single_file(self, filename: str, local_dir: Path) -> None:
        from huggingface_hub import hf_hub_download

        print(f"[HF-DL REPAIR] Re-downloading corrupted/missing file {filename}...", flush=True)
        hf_hub_download(
            repo_id=str(self.args.hf_repo_id),
            repo_type="dataset",
            revision=str(self.args.hf_revision),
            filename=filename,
            local_dir=str(local_dir),
            token=self.hf_token,
            force_download=True,
        )

    def _verify_calvin_imports(self, env_dir: Path, models_dir: Path) -> Tuple[bool, str]:
        chk = subprocess.run(
            [
                self.python_exe,
                "-c",
                f"import sys; sys.path[:0]=[{str(env_dir)!r},{str(models_dir)!r}]; import calvin_env.envs.play_table_env, calvin_agent.evaluation.utils",
            ],
            capture_output=True,
            text=True,
        )
        return chk.returncode == 0, (chk.stderr or chk.stdout or "").strip()

    def _unpack_calvin_code(self, tarball: Path) -> Tuple[Path, Path]:
        third_party_calvin = self.repo_dir / "third_party" / "calvin"
        env_dir = third_party_calvin / "calvin_env"
        models_dir = third_party_calvin / "calvin_models"
        marker = third_party_calvin / ".CALVIN-PKGS-INSTALLED.json"
        cur_tar_sha = sha256_file(tarball)
        if marker.is_file() and env_dir.is_dir() and models_dir.is_dir():
            try:
                mk = json.loads(marker.read_text(encoding="utf-8"))
                if mk.get("tarball_sha256") == cur_tar_sha:
                    ok_imp, _ = self._verify_calvin_imports(env_dir, models_dir)
                    if ok_imp:
                        return env_dir, models_dir
            except Exception:
                pass

        extract_tmp = self.work_dir / "_calvin_code_extract"
        if extract_tmp.exists():
            shutil.rmtree(extract_tmp)
        extract_tmp.mkdir(parents=True, exist_ok=True)
        run_streaming(
            ["tar", "-xzf", str(tarball), "-C", str(extract_tmp)],
            cwd=self.work_dir,
            log_path=self.logs_dir / "stage0_unpack_calvin_code.log",
            stage_label="stage0_unpack_calvin_code",
            stall_timeout_s=600.0,
        )
        found_env = next((p for p in extract_tmp.rglob("calvin_env") if p.is_dir() and (p / "calvin_env").is_dir()), None)
        found_models = next((p for p in extract_tmp.rglob("calvin_models") if p.is_dir() and (p / "calvin_agent").is_dir()), None)
        if found_env is None or found_models is None:
            raise FileNotFoundError(f"Could not locate calvin_env/calvin_models inside {tarball}")
        third_party_calvin.mkdir(parents=True, exist_ok=True)
        if env_dir.exists():
            _archive_path_safe(env_dir, self.archive_dir, "old_calvin_env")
        if models_dir.exists():
            _archive_path_safe(models_dir, self.archive_dir, "old_calvin_models")
        shutil.move(str(found_env), str(env_dir))
        shutil.move(str(found_models), str(models_dir))
        shutil.rmtree(extract_tmp, ignore_errors=True)

        self._install_calvin_editables(env_dir, models_dir)
        ok_imp, err_txt = self._verify_calvin_imports(env_dir, models_dir)
        if not ok_imp:
            raise RuntimeError(f"CALVIN package import check failed after editable install!\n{err_txt}")
        atomic_write_json(marker, {"installed_utc": _utc_now(), "tarball_sha256": cur_tar_sha})
        return env_dir, models_dir

    def _is_train_only_no_egl(self) -> bool:
        if bool(getattr(self.args, "eval_deferred", False)):
            return False
        if bool(getattr(self.args, "train_only_no_egl", False)):
            return True
        if isinstance(getattr(self, "state", None), dict) and bool(self.state.get("train_only_no_egl", False)):
            return True
        return False

    def _activate_train_only_no_egl(self, reason: str) -> None:
        clean_reason = self._redact_secrets(str(reason))
        self.state["train_only_no_egl"] = True
        self.state["egl_fallback_reason"] = clean_reason
        self._write_state_if_unfrozen()
        print(
            f"[EGL AUTO-FALLBACK] Switching pipeline to zero-EGL train-only mode ({clean_reason}). "
            "Will train 1 Planner -> full Stage 2 -> 3 core AF models -> 3 U3-Online Gripper models and defer CALVIN eval.",
            flush=True,
        )

    def _run_parallel_egl_smoke_or_fallback(self, mode: str, val_dir: Optional[Path] = None) -> None:
        if self._is_train_only_no_egl():
            print(f"[Stage 0 EGL SMOKE:{mode}] Skipped in train-only-no-egl mode.", flush=True)
            return
        try:
            self._run_parallel_egl_smoke(mode, val_dir=val_dir)
        except Exception as exc:
            if bool(getattr(self.args, "auto_train_only_on_egl_fail", 0)) and (not bool(getattr(self.args, "eval_deferred", False))):
                self._activate_train_only_no_egl(f"stage0_egl_{mode}: {exc}")
                return
            raise

    def _run_parallel_egl_smoke(self, mode: str, val_dir: Optional[Path] = None) -> None:
        if bool(self.args.skip_egl_smoke):
            print(f"[Stage 0 EGL SMOKE:{mode}] Skipped via --skip-egl-smoke.", flush=True)
            return
        gpu_ids = _resolve_allowed_gpu_ids(int(self.args.num_gpus))
        egl_json, egl_backend = _resolve_egl_vendor_info()
        print(
            f"[Stage 0 EGL SMOKE:{mode}] Verifying headless PyBullet+EGL across {len(gpu_ids)} GPU workers "
            f"(backend={egl_backend}, vendor_json={egl_json or '<auto>'})...",
            flush=True,
        )
        if mode == "plugin":
            code = (
                "import os, pkgutil, numpy as np, torch, pybullet as p\n"
                "assert torch.cuda.is_available(), 'CUDA unavailable in worker'\n"
                "x = torch.ones((4, 4), device='cuda').sum().item()\n"
                "assert x == 16.0\n"
                "cid = p.connect(p.DIRECT)\n"
                "assert cid >= 0\n"
                "egl = pkgutil.get_loader('eglRenderer')\n"
                "assert egl is not None, 'eglRenderer plugin missing in pybullet'\n"
                "pid = p.loadPlugin(egl.get_filename(), '_eglRendererPlugin', physicsClientId=cid)\n"
                "assert pid >= 0, f'loadPlugin(eglRenderer) failed: {pid}'\n"
                "vm = p.computeViewMatrix([1,1,1], [0,0,0], [0,0,1])\n"
                "pm = p.computeProjectionMatrixFOV(60, 1.0, 0.1, 10.0)\n"
                "w, h, rgba, _, _ = p.getCameraImage(64, 64, vm, pm, renderer=p.ER_BULLET_HARDWARE_OPENGL, physicsClientId=cid)\n"
                "arr = np.asarray(rgba, dtype=np.uint8).reshape(h, w, 4)[..., :3]\n"
                "assert arr.shape == (64, 64, 3) and np.isfinite(arr).all()\n"
                "p.disconnect(cid)\n"
                "print('EGL_PLUGIN_SMOKE_OK', os.environ.get('CUDA_VISIBLE_DEVICES'), flush=True)\n"
            )
        else:
            assert val_dir is not None
            seq_p = self.repo_dir / "data" / "calvin" / "sequences_original1000.json"
            env_dir = self.repo_dir / "third_party" / "calvin" / "calvin_env"
            models_dir = self.repo_dir / "third_party" / "calvin" / "calvin_models"
            code = (
                "import os, sys, numpy as np, torch\n"
                f"sys.path.insert(0, {str(self.repo_dir)!r})\n"
                "from actionsketch import eval_utils as eu\n"
                "if not torch.cuda.is_available():\n"
                "    raise RuntimeError('CUDA unavailable in CALVIN EGL smoke worker')\n"
                f"seqs = eu.load_calvin_sequences_json({str(seq_p)!r})\n"
                f"helpers = eu.load_base_calvin_helpers({str(env_dir)!r}, {str(models_dir)!r}, {str(val_dir)!r})\n"
                "env, oracle, _ = helpers.make_environment()\n"
                "try:\n"
                "    r_obs, st_obs = helpers.initial_observation(seqs[0]['initial_state'])\n"
                "    env.reset(robot_obs=r_obs, scene_obs=st_obs)\n"
                "    obs2, _, _, _ = env.step(np.array([0.0,0.0,0.0,0.0,0.0,0.0,1.0], dtype=np.float64))\n"
                "    rs = np.asarray(obs2['rgb_obs']['rgb_static'], dtype=np.uint8)\n"
                "    rw = np.asarray(obs2['rgb_obs']['rgb_gripper'], dtype=np.uint8)\n"
                "    if rs.shape != (200, 200, 3) or rw.shape != (84, 84, 3):\n"
                "        raise RuntimeError(f'bad RGB shapes static={rs.shape} wrist={rw.shape}')\n"
                "    if float(rs.std()) <= 1.0 or float(rw.std()) <= 1.0:\n"
                "        raise RuntimeError(f'constant/blank EGL render std=({rs.std()},{rw.std()})')\n"
                "finally:\n"
                "    eu.disconnect_fresh_env(env)\n"
                "print('CALVIN_EGL_SMOKE_OK', os.environ.get('CUDA_VISIBLE_DEVICES'), rs.shape, rw.shape, flush=True)\n"
            )

        expected_sentinel = "EGL_PLUGIN_SMOKE_OK" if mode == "plugin" else "CALVIN_EGL_SMOKE_OK"
        procs: List[Tuple[str, subprocess.Popen[str]]] = []
        try:
            for g_idx, gid in enumerate(gpu_ids):
                egl_id = _resolve_egl_device_id(str(gid), g_idx)
                env = os.environ.copy()
                env.update(self._base_env())
                env.pop("DISPLAY", None)
                env.pop("WAYLAND_DISPLAY", None)
                env.update(
                    CUDA_VISIBLE_DEVICES=str(gid),
                    CUDA_DEVICE_ORDER="PCI_BUS_ID",
                )
                _apply_egl_worker_env(env, str(egl_id))
                p = subprocess.Popen(
                    [self.python_exe, "-Bu", "-c", code],
                    cwd=str(self.repo_dir),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    start_new_session=(os.name != "nt"),
                )
                procs.append((gid, p))
            failures: List[str] = []
            for gid, p in procs:
                try:
                    out, _ = p.communicate(timeout=180)
                except subprocess.TimeoutExpired:
                    _terminate_proc_group(p)
                    failures.append(f"gpu={gid}: timed out after 180s")
                    continue
                if p.returncode != 0 or (expected_sentinel not in (out or "")):
                    failures.append(f"gpu={gid} rc={p.returncode}: {(out or '')[-600:]}")
            if failures:
                raise RuntimeError(f"Stage 0 EGL smoke ({mode}) FAILED:\n" + "\n".join(failures))
        finally:
            for _gid, p in procs:
                _terminate_proc_group(p)
        print(f"[Stage 0 EGL SMOKE:{mode}] PASSED on all {len(gpu_ids)} GPUs!", flush=True)

    def _find_raw_calvin_dirs(self, root: Optional[Path] = None) -> Tuple[Optional[Path], Optional[Path]]:
        search_root = root if root is not None else self.raw_calvin_dir
        if not search_root.is_dir():
            return None, None
        tr_dir = None
        va_dir = None
        for ep_file in sorted(search_root.rglob("ep_start_end_ids.npy")):
            parent = ep_file.parent
            if parent.name == "training" and (parent / "lang_annotations" / "auto_lang_ann.npy").is_file():
                tr_dir = parent
            elif parent.name == "validation":
                va_dir = parent
        return tr_dir, va_dir

    def _verify_and_extract_calvin_dataset(self, parts_dir: Path) -> Tuple[Path, Path]:
        sha_file = parts_dir / "CALVIN_task_ABC_D.tar.zst.sha256"
        if (not sha_file.is_file()) and (not bool(self.args.skip_hf_download)):
            self._hf_redownload_single_file("data/CALVIN_task_ABC_D/CALVIN_task_ABC_D.tar.zst.sha256", self.downloads_dir)
        if not sha_file.is_file():
            raise FileNotFoundError(f"Missing {sha_file}")

        def _parse_calvin_sha_manifest(sf: Path) -> List[Tuple[str, str]]:
            out_p: List[Tuple[str, str]] = []
            seen_n: set[str] = set()
            for raw_line in sf.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 2:
                    raise ValueError(f"Malformed sha256 line: {line}")
                fname = parts[1].lstrip("*")
                exp_sha = parts[0].lower()
                if not _is_valid_sha256(exp_sha):
                    raise ValueError(f"Invalid SHA-256 in manifest line: {line}")
                if fname in seen_n:
                    raise ValueError(f"Duplicate CALVIN part name in sha256 manifest: {fname}")
                seen_n.add(fname)
                out_p.append((fname, exp_sha))
            if len(out_p) != 260:
                raise ValueError(f"Expected 260 unique CALVIN parts in sha256 manifest, got {len(out_p)}")
            for idx_p, (fname, _) in enumerate(out_p):
                exp_name = f"CALVIN_task_ABC_D.tar.zst.part-{idx_p:04d}"
                if fname != exp_name:
                    raise ValueError(
                        f"CALVIN part order/contiguity mismatch at index {idx_p}: got {fname!r}, expected {exp_name!r}"
                    )
            return out_p

        try:
            expected_parts = _parse_calvin_sha_manifest(sha_file)
        except Exception as man_exc:
            if bool(self.args.skip_hf_download):
                raise
            print(f"[Stage 0 REPAIR] Corrupted CALVIN sha256 manifest ({man_exc}); re-downloading...", flush=True)
            sha_file.unlink(missing_ok=True)
            self._hf_redownload_single_file("data/CALVIN_task_ABC_D/CALVIN_task_ABC_D.tar.zst.sha256", self.downloads_dir)
            expected_parts = _parse_calvin_sha_manifest(sha_file)

        manifest_sha = sha256_file(sha_file)
        tr_dir, va_dir = self._find_raw_calvin_dirs()
        extract_marker = self.raw_calvin_dir / ".EXTRACT-COMPLETE.json"
        if extract_marker.is_file() and tr_dir is not None and va_dir is not None:
            em = json.loads(extract_marker.read_text(encoding="utf-8"))
            if em.get("sha256_manifest_sha") == manifest_sha:
                print(f"[Stage 0] Reusing verified extracted CALVIN dataset: tr={tr_dir} va={va_dir}", flush=True)
                return tr_dir, va_dir

        fuse_offline_sha = bool(self.args.skip_hf_download)
        if not fuse_offline_sha:
            print(f"[Stage 0] Verifying SHA-256 of all {len(expected_parts)} CALVIN dataset parts in parallel (12 workers)...", flush=True)
            from concurrent.futures import ThreadPoolExecutor

            def _check_part(item: Tuple[str, str]) -> Tuple[str, str, bool]:
                fn_p, exp_s = item
                pp = parts_dir / fn_p
                ok_p = pp.is_file() and (sha256_file(pp) == exp_s)
                return fn_p, exp_s, ok_p

            verified_cnt = 0
            _sha_ex = ThreadPoolExecutor(max_workers=12)
            try:
                for fname, exp_sha, ok_first in _sha_ex.map(_check_part, expected_parts):
                    p = parts_dir / fname
                    if not ok_first:
                        if not bool(self.args.skip_hf_download):
                            p.unlink(missing_ok=True)
                            self._hf_redownload_single_file(f"data/CALVIN_task_ABC_D/{fname}", self.downloads_dir)
                        if not p.is_file():
                            raise FileNotFoundError(f"Missing CALVIN part {p} (is HF upload finished?)")
                        got = sha256_file(p)
                        if got != exp_sha:
                            raise ValueError(f"SHA-256 mismatch on {p} even after repair: got {got} != expected {exp_sha}")
                    verified_cnt += 1
                    if verified_cnt % 25 == 0 or verified_cnt == len(expected_parts):
                        print(f"  [SHA256] Verified {verified_cnt}/{len(expected_parts)} parts", flush=True)
            finally:
                _sha_ex.shutdown(wait=True, cancel_futures=True)

            atomic_write_json(
                parts_dir / ".PARTS-SHA256-OK.json",
                {"verified_utc": _utc_now(), "parts": len(expected_parts), "sha256_manifest_sha": manifest_sha},
            )
        else:
            missing_offline = [fn_p for fn_p, _ in expected_parts if not (parts_dir / fn_p).is_file()]
            if missing_offline:
                raise FileNotFoundError(f"Missing {len(missing_offline)} CALVIN part(s) offline (first: {parts_dir / missing_offline[0]})")
            print(
                f"[Stage 0] Offline single-pass extract: computing SHA-256 inline while streaming {len(expected_parts)} parts (avoids 518 GiB double NAS read).",
                flush=True,
            )

        extract_tmp = self.work_dir / f"_raw_calvin_extract_{os.getpid()}"
        if extract_tmp.exists():
            shutil.rmtree(extract_tmp)
        extract_tmp.mkdir(parents=True, exist_ok=True)
        zstd_bin = shutil.which("zstd")
        if zstd_bin:
            zstd_cmd = [zstd_bin, "-d", "-T0", "--stdout"]
            zstd_desc = "zstd -d -T0"
        else:
            zstd_cmd = [
                self.python_exe, "-c",
                "import sys, zstandard; zstandard.ZstdDecompressor().copy_stream(sys.stdin.buffer, sys.stdout.buffer)",
            ]
            zstd_desc = "python -c zstandard"
        print(f"[Stage 0] Streaming {len(expected_parts)} parts -> {zstd_desc} -> tar -xf into {extract_tmp}...", flush=True)
        zstd_err_log = self.logs_dir / "stage0_zstd_stderr.log"
        tar_err_log = self.logs_dir / "stage0_tar_stderr.log"
        inline_sha_err: Optional[str] = None
        with zstd_err_log.open("wb") as zf_err, tar_err_log.open("wb") as tf_err:
            zstd_p = subprocess.Popen(
                zstd_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=zf_err,
                start_new_session=(os.name != "nt"),
            )
            tar_p = subprocess.Popen(
                ["tar", "-xf", "-", "-C", str(extract_tmp)],
                stdin=zstd_p.stdout,
                stdout=subprocess.DEVNULL,
                stderr=tf_err,
                start_new_session=(os.name != "nt"),
            )
            assert zstd_p.stdin is not None
            assert zstd_p.stdout is not None
            zstd_p.stdout.close()
            broken_pipe = False
            extract_timed_out = False
            tar_rc = -1
            zstd_rc = -1
            try:
                for idx, (fname, exp_sha) in enumerate(expected_parts):
                    part_h = hashlib.sha256() if fuse_offline_sha else None
                    with (parts_dir / fname).open("rb") as pf:
                        while True:
                            buf = pf.read(8 << 20)
                            if not buf:
                                break
                            if part_h is not None:
                                part_h.update(buf)
                            try:
                                zstd_p.stdin.write(buf)
                            except BrokenPipeError:
                                broken_pipe = True
                                break
                    if broken_pipe:
                        break
                    if part_h is not None:
                        got_sha = part_h.hexdigest()
                        if got_sha != exp_sha:
                            inline_sha_err = f"SHA-256 mismatch on {parts_dir / fname}: got {got_sha} != expected {exp_sha}"
                            break
                    if (idx + 1) % 25 == 0 or (idx + 1) == len(expected_parts):
                        print(f"  [StreamExtract] Fed {idx + 1}/{len(expected_parts)} parts", flush=True)
            finally:
                try:
                    zstd_p.stdin.close()
                except Exception:
                    pass
                if inline_sha_err is not None:
                    _terminate_proc_group(tar_p, grace_s=2.0)
                    _terminate_proc_group(zstd_p, grace_s=2.0)
                else:
                    try:
                        tar_rc = int(tar_p.wait(timeout=1800))
                    except subprocess.TimeoutExpired:
                        extract_timed_out = True
                        _terminate_proc_group(tar_p, grace_s=5.0)
                    try:
                        zstd_rc = int(zstd_p.wait(timeout=600))
                    except subprocess.TimeoutExpired:
                        extract_timed_out = True
                        _terminate_proc_group(zstd_p, grace_s=5.0)
                _terminate_proc_group(tar_p, grace_s=2.0)
                _terminate_proc_group(zstd_p, grace_s=2.0)

        if inline_sha_err is not None:
            shutil.rmtree(extract_tmp, ignore_errors=True)
            raise ValueError(inline_sha_err)

        if extract_timed_out or broken_pipe or zstd_rc != 0 or tar_rc != 0:
            z_msg = zstd_err_log.read_text(encoding="utf-8", errors="replace")[-1000:] if zstd_err_log.is_file() else ""
            t_msg = tar_err_log.read_text(encoding="utf-8", errors="replace")[-1000:] if tar_err_log.is_file() else ""
            shutil.rmtree(extract_tmp, ignore_errors=True)
            raise RuntimeError(
                f"Streaming extract failed (timed_out={extract_timed_out}, broken_pipe={broken_pipe}, zstd_rc={zstd_rc}, tar_rc={tar_rc}).\n"
                f"zstd stderr: {z_msg}\ntar stderr: {t_msg}"
            )

        if fuse_offline_sha:
            atomic_write_json(
                parts_dir / ".PARTS-SHA256-OK.json",
                {"verified_utc": _utc_now(), "parts": len(expected_parts), "sha256_manifest_sha": manifest_sha},
            )

        tr_tmp, va_tmp = self._find_raw_calvin_dirs(extract_tmp)
        if tr_tmp is None or va_tmp is None:
            shutil.rmtree(extract_tmp, ignore_errors=True)
            raise FileNotFoundError(f"Could not locate training/ and validation/ under {extract_tmp}")

        tr_dir = self.raw_calvin_dir / tr_tmp.relative_to(extract_tmp)
        va_dir = self.raw_calvin_dir / va_tmp.relative_to(extract_tmp)
        atomic_write_json(
            extract_tmp / extract_marker.name,
            {
                "extracted_utc": _utc_now(),
                "sha256_manifest_sha": manifest_sha,
                "training_dir": str(tr_dir),
                "validation_dir": str(va_dir),
            },
        )
        if self.raw_calvin_dir.exists():
            _archive_path_safe(self.raw_calvin_dir, self.archive_dir, "stale_raw_calvin")
        os.replace(str(extract_tmp), str(self.raw_calvin_dir))
        return tr_dir, va_dir

    def _verify_stage0_contracts(self) -> Dict[str, Any]:
        s3_dir = self.repo_dir / "data" / "calvin" / "stage3"
        s3_man_p = s3_dir / "stage3_manifest.json"
        stats_p = self.repo_dir / "data" / "calvin" / "CALVIN_ABC.json"
        man_p = self.repo_dir / "data" / "calvin" / "manifest.json"
        cache_ok_p = self.repo_dir / "data" / "calvin" / "vq_cache" / "CACHE-COMPLETED.json"
        seq_p = self.repo_dir / "data" / "calvin" / "sequences_original1000.json"
        for req_p in (s3_man_p, stats_p, man_p, cache_ok_p, seq_p):
            if not req_p.is_file():
                raise FileNotFoundError(f"Stage 0 contract missing required file: {req_p}")

        s3_man = json.loads(s3_man_p.read_text(encoding="utf-8"))
        man_doc = json.loads(man_p.read_text(encoding="utf-8"))
        c_chk = json.loads(cache_ok_p.read_text(encoding="utf-8"))
        if s3_man.get("status") != "complete":
            raise ValueError(f"stage3_manifest status != complete: {s3_man.get('status')!r}")
        s3_man_sha = s3_man.get("manifest_sha256")
        s3_st_sha = s3_man.get("calvin_stats_sha256")
        if (not _is_valid_sha256(s3_man_sha)) or (not _is_valid_sha256(s3_st_sha)):
            raise ValueError("Invalid manifest/stats SHA in stage3_manifest.json")
        if sha256_file(man_p) != s3_man_sha:
            raise ValueError("manifest.json SHA disagrees with stage3_manifest.json!")
        if sha256_file(stats_p) != s3_st_sha:
            raise ValueError("CALVIN_ABC.json SHA disagrees with stage3_manifest.json!")
        if c_chk.get("manifest_sha256") != s3_man_sha or c_chk.get("normalization_stats_sha256") != s3_st_sha:
            raise ValueError("vq_cache/CACHE-COMPLETED.json SHA disagrees with stage3_manifest.json!")

        n_uf = int(s3_man["n_unique_frames"])
        n_rows = int(s3_man["n_orig_cache_rows"])
        n_fp = int(s3_man["n_fine_parents"])
        n_win = int(s3_man["n_total_windows"])
        n_shards = len(man_doc.get("shards", []))
        if int(c_chk.get("rows", -1)) != n_rows:
            raise ValueError(f"vq_cache rows ({c_chk.get('rows')}) != stage3 n_orig_cache_rows ({n_rows})!")

        bin_p = s3_dir / "calvin_abc_lossless_u8.bin"
        if not bin_p.is_file() or bin_p.stat().st_size != n_uf * EXPECTED_FRAME_BYTES:
            raise ValueError(
                f"Stage 3 frame bin missing or wrong size: {bin_p.stat().st_size if bin_p.is_file() else -1} != {n_uf * EXPECTED_FRAME_BYTES}"
            )
        if not bool(self.args.allow_non_8gpu):
            if n_uf != EXPECTED_UNIQUE_FRAMES:
                raise ValueError(f"Expected exactly {EXPECTED_UNIQUE_FRAMES} unique frames, got {n_uf}")
            if n_rows != EXPECTED_ORIG_CACHE_ROWS:
                raise ValueError(f"Expected exactly {EXPECTED_ORIG_CACHE_ROWS} planner cache rows, got {n_rows}")
            if n_fp != EXPECTED_FINE_PARENTS:
                raise ValueError(f"Expected exactly {EXPECTED_FINE_PARENTS} fine parents, got {n_fp}")
            if n_win != EXPECTED_TOTAL_WINDOWS:
                raise ValueError(f"Expected exactly {EXPECTED_TOTAL_WINDOWS} stage3 windows, got {n_win}")
            if n_shards != EXPECTED_PARQUET_SHARDS:
                raise ValueError(f"Expected exactly {EXPECTED_PARQUET_SHARDS} parquet shards, got {n_shards}")

        seq_sha = self._canonical_sequences_sha() or sha256_file(seq_p)
        fp_payload: Dict[str, Any] = {
            "hf_repo_id": str(self.args.hf_repo_id),
            "hf_revision": str(self.args.hf_revision),
            "calvin_stats_sha256": s3_st_sha,
            "manifest_sha256": s3_man_sha,
            "sequences_sha256": seq_sha,
            "n_unique_frames": n_uf,
            "n_orig_cache_rows": n_rows,
            "n_fine_parents": n_fp,
            "n_total_windows": n_win,
            "n_shards": n_shards,
        }
        for sha_key, fname in (
            ("parents_arrow_sha256", "parents-0000.arrow"),
            ("windows_parquet_sha256", "calvin_stage3_windows.parquet"),
            ("frame_slots_sha256", "calvin_abc_frame_slots.npy"),
        ):
            exp_fsha = s3_man.get(sha_key)
            if not _is_valid_sha256(exp_fsha):
                raise ValueError(f"Stage 3 manifest missing valid {sha_key}!")
            f_path = s3_dir / fname
            if not f_path.is_file() or f_path.stat().st_size <= 0 or (
                os.environ.get("ACTIONSKETCH_FAST_VERIFY", "1") != "1" and sha256_file(f_path) != str(exp_fsha)
            ):
                raise ValueError(f"Stage 3 {fname} missing or SHA disagrees with stage3_manifest.json!")
            fp_payload[sha_key] = str(exp_fsha)
        fp = _canon_hash(fp_payload)
        return {
            "n_unique_frames": n_uf,
            "n_orig_cache_rows": n_rows,
            "n_fine_parents": n_fp,
            "n_total_windows": n_win,
            "n_shards": n_shards,
            "calvin_stats_sha256": s3_st_sha,
            "manifest_sha256": s3_man_sha,
            "sequences_sha256": seq_sha,
            "stage0_fingerprint": fp,
        }

    def _install_calvin_editables(self, env_dir: Path, models_dir: Path) -> None:
        uv_bin = shutil.which("uv")
        for pkg_dir in (env_dir / "tacto", env_dir, models_dir):
            if (pkg_dir / "setup.py").is_file() or (pkg_dir / "pyproject.toml").is_file():
                if uv_bin:
                    inst_cmd = [
                        uv_bin,
                        "pip",
                        "install",
                        "--python",
                        self.python_exe,
                        "--no-deps",
                        "--no-build-isolation",
                        "-e",
                        str(pkg_dir),
                    ]
                else:
                    inst_cmd = [
                        self.python_exe,
                        "-m",
                        "pip",
                        "install",
                        "--no-input",
                        "--no-deps",
                        "--no-build-isolation",
                        "-e",
                        str(pkg_dir),
                    ]
                run_streaming(
                    inst_cmd,
                    cwd=self.repo_dir,
                    log_path=self.logs_dir / "stage0_install_calvin_pkgs.log",
                    stage_label=f"stage0_install_{pkg_dir.name}",
                    stall_timeout_s=600.0,
                )

    def _stage_predownloaded_hf_assets(self) -> None:
        def _link_children(src_dir: Path, dst_dir: Path, *, overwrite_symlinks: bool = False) -> int:
            if not src_dir.is_dir():
                return 0
            if dst_dir.is_symlink():
                dst_dir.unlink(missing_ok=True)
            dst_dir.mkdir(parents=True, exist_ok=True)
            linked = 0
            for child in sorted(src_dir.iterdir()):
                if child.name.startswith("."):
                    continue
                if not child.exists():
                    continue
                target = dst_dir / child.name
                if target.is_symlink() and (not target.exists()):
                    target.unlink(missing_ok=True)
                if child.is_dir():
                    if target.is_symlink():
                        target.unlink(missing_ok=True)
                    linked += _link_children(child, target, overwrite_symlinks=overwrite_symlinks)
                    continue
                resolved_child = child.resolve()
                if target.is_symlink():
                    try:
                        if target.resolve() == resolved_child:
                            continue
                    except OSError:
                        pass
                    if not overwrite_symlinks:
                        continue
                    target.unlink(missing_ok=True)
                elif target.exists():
                    continue
                try:
                    os.symlink(str(resolved_child), str(target), target_is_directory=False)
                    linked += 1
                except OSError:
                    try:
                        os.link(str(resolved_child), str(target))
                        linked += 1
                    except OSError:
                        try:
                            shutil.copy2(str(resolved_child), str(target))
                            linked += 1
                        except OSError:
                            pass
            return linked

        def _link_predl_tree(src_root: Path, label: str, *, overwrite_symlinks: bool = False) -> int:
            if not src_root.is_dir():
                return 0
            n_links = 0
            for rel_src, dst_root in (
                ("eval", self.downloads_dir / "eval"),
                ("env", self.downloads_dir / "env"),
                ("data/CALVIN_task_ABC_D", self.downloads_dir / "data" / "CALVIN_task_ABC_D"),
                ("checkpoints", self.repo_dir / "checkpoints"),
                ("models", self.repo_dir / "models"),
            ):
                n_links += _link_children(src_root / rel_src, dst_root, overwrite_symlinks=overwrite_symlinks)
            if (src_root / "checkpoints" / "dinov3").is_dir() and not (src_root / "models" / "dinov3").is_dir():
                n_links += _link_children(src_root / "checkpoints" / "dinov3", self.repo_dir / "models" / "dinov3", overwrite_symlinks=overwrite_symlinks)
            if n_links > 0:
                print(
                    f"[Stage 0 REUSE] Linked {n_links} pre-downloaded asset file(s) from {label}={src_root} (zero duplicate download).",
                    flush=True,
                )
            return n_links

        predl_env = os.environ.get("HF_PREDOWNLOAD_DIR", "").strip()
        if predl_env:
            _link_predl_tree(Path(predl_env).expanduser().resolve(), "HF_PREDOWNLOAD_DIR", overwrite_symlinks=True)

        seen_data_roots: set[Path] = set()
        for data_cand_name, data_cand in (
            ("DATA/ActionSketch", self.repo_dir / "DATA" / "ActionSketch"),
            ("DATA", self.repo_dir / "DATA"),
        ):
            if data_cand.is_symlink() and not data_cand.exists():
                try:
                    raw_tgt = os.readlink(str(data_cand))
                except OSError:
                    raw_tgt = "<unknown>"
                raise FileNotFoundError(
                    f"Pre-downloaded dataset symlink {data_cand} -> {raw_tgt} is broken; verify target NAS volume mount in this pod."
                )
            if data_cand.exists():
                try:
                    resolved_cand = data_cand.resolve()
                except OSError:
                    continue
                if resolved_cand in seen_data_roots or not resolved_cand.is_dir():
                    continue
                seen_data_roots.add(resolved_cand)
                _link_predl_tree(resolved_cand, data_cand_name, overwrite_symlinks=(not bool(predl_env)))

        n_dl_links = 0
        for sub in ("checkpoints", "models"):
            n_dl_links += _link_children(self.downloads_dir / sub, self.repo_dir / sub)
        if n_dl_links > 0:
            print(f"[Stage 0 REUSE] Linked {n_dl_links} pre-downloaded model/checkpoint file(s) from {self.downloads_dir} -> {self.repo_dir}", flush=True)

        if os.environ.get("ACTIONSKETCH_SKIP_HF_CACHE_LOOKUP", "0") != "1":
            try:
                from huggingface_hub import snapshot_download

                cached_snap_str = snapshot_download(
                    repo_id=str(self.args.hf_repo_id),
                    repo_type="dataset",
                    revision=str(self.args.hf_revision),
                    local_files_only=True,
                    token=self.hf_token,
                )
                cached_snap = Path(cached_snap_str)
            except Exception:
                cached_snap = None
            if cached_snap is not None and cached_snap.is_dir():
                _link_predl_tree(cached_snap, "HF_CACHE")

    @staticmethod
    def _is_valid_safetensors_file(path: Path, *, exact_size: Optional[int] = None) -> bool:
        if not path.is_file():
            return False
        try:
            import struct

            sz = int(path.stat().st_size)
            if exact_size is not None and sz != int(exact_size):
                return False
            if sz <= 16:
                return False
            with path.open("rb") as fh:
                hdr_len = int(struct.unpack("<Q", fh.read(8))[0])
                if hdr_len <= 2 or hdr_len > (64 << 20) or (8 + hdr_len) >= sz:
                    return False
                hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
            if not isinstance(hdr, dict):
                return False
            data_sz = sz - (8 + hdr_len)
            max_end = 0
            n_tensors = 0
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                if not isinstance(v, dict) or "data_offsets" not in v:
                    return False
                offs = v["data_offsets"]
                if (not isinstance(offs, list)) or len(offs) != 2:
                    return False
                a, b = int(offs[0]), int(offs[1])
                if a < 0 or b < a or b > data_sz:
                    return False
                if b > max_end:
                    max_end = b
                n_tensors += 1
            return n_tensors > 0 and max_end <= data_sz
        except Exception:
            return False

    def _has_complete_local_models(self) -> bool:
        magvit_w = self.repo_dir / "checkpoints" / "magvitv2" / "pytorch_model.safetensors"
        tok_dir = self.repo_dir / "checkpoints" / "MMaDA-8B-Base"
        init_dir = self.repo_dir / "checkpoints" / "planner_init"
        dino_dir = self.repo_dir / "models" / "dinov3"
        if not self._is_valid_safetensors_file(magvit_w):
            return False
        for tfn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            if not (tok_dir / tfn).is_file():
                return False
        for pfn in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
            "model.safetensors",
        ):
            fp = init_dir / pfn
            if not fp.is_file():
                return False
            if pfn == "model.safetensors":
                exp_sz = None if bool(self.args.allow_non_8gpu) else 16165415072
                if not self._is_valid_safetensors_file(fp, exact_size=exp_sz):
                    return False
        if not (dino_dir / "config.json").is_file():
            return False
        dino_st = sorted(p for p in dino_dir.glob("*.safetensors") if p.is_file())
        if (not dino_st) or (not all(self._is_valid_safetensors_file(p) for p in dino_st)):
            return False
        return True

    def _has_extracted_calvin_ready(self) -> bool:
        parts_dir = self.downloads_dir / "data" / "CALVIN_task_ABC_D"
        sha_file = parts_dir / "CALVIN_task_ABC_D.tar.zst.sha256"
        extract_marker = self.raw_calvin_dir / ".EXTRACT-COMPLETE.json"
        if not (sha_file.is_file() and extract_marker.is_file()):
            return False
        tr_dir, va_dir = self._find_raw_calvin_dirs()
        if tr_dir is None or va_dir is None:
            return False
        try:
            em = json.loads(extract_marker.read_text(encoding="utf-8"))
            return em.get("sha256_manifest_sha") == sha256_file(sha_file)
        except Exception:
            return False

    def _has_all_calvin_parts_present(self) -> bool:
        pdir = self.downloads_dir / "data" / "CALVIN_task_ABC_D"
        if not (pdir / "CALVIN_task_ABC_D.tar.zst.sha256").is_file():
            return False
        return all((pdir / f"CALVIN_task_ABC_D.tar.zst.part-{i:04d}").is_file() for i in range(260))

    def run_stage0(self) -> None:
        self.state["current_stage"] = "stage0"
        if self.state["stage0"].get("done"):
            try:
                if (not self._has_complete_local_models()) or (not (self.repo_dir / "data" / "calvin" / "sequences_original1000.json").is_file()):
                    self._stage_predownloaded_hf_assets()
                seq_src_res = self.downloads_dir / "eval" / "sequences_original1000.json"
                seq_dst_res = self.repo_dir / "data" / "calvin" / "sequences_original1000.json"
                if (not seq_dst_res.is_file()) and seq_src_res.is_file():
                    if seq_dst_res.is_symlink():
                        seq_dst_res.unlink(missing_ok=True)
                    seq_dst_res.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(seq_src_res), str(seq_dst_res))
                cur_c = self._verify_stage0_contracts()
                val_lnk = self.repo_dir / "data" / "calvin" / "validation"
                perm_val_chk = self.work_dir / "calvin_validation"
                if (not val_lnk.is_dir()) and (perm_val_chk / "ep_start_end_ids.npy").is_file():
                    ensure_symlink_or_replace(perm_val_chk.resolve(), val_lnk, allow_replace=True, archive_root=self.archive_dir)
                if (
                    cur_c["stage0_fingerprint"] == self.state["stage0"].get("stage0_fingerprint")
                    and self._has_complete_local_models()
                    and (val_lnk.is_dir() or self._is_train_only_no_egl())
                ):
                    if not self._is_train_only_no_egl():
                        c_env = self.repo_dir / "third_party" / "calvin" / "calvin_env"
                        c_mod = self.repo_dir / "third_party" / "calvin" / "calvin_models"
                        if not (c_env.is_dir() and c_mod.is_dir()):
                            self._stage_predownloaded_hf_assets()
                            c_tar = self.downloads_dir / "env" / "calvin-yliu-cs.tar.gz"
                            if c_tar.is_file():
                                c_env, c_mod = self._unpack_calvin_code(c_tar)
                            else:
                                raise FileNotFoundError(f"Missing unpacked CALVIN directories under {self.repo_dir / 'third_party' / 'calvin'}")
                        ok_imp, _ = self._verify_calvin_imports(c_env, c_mod)
                        if not ok_imp:
                            print("[Stage 0] Current Python env lacks editable CALVIN imports; reinstalling editables...", flush=True)
                            self._install_calvin_editables(c_env, c_mod)
                            ok_imp2, err_imp2 = self._verify_calvin_imports(c_env, c_mod)
                            if not ok_imp2:
                                raise RuntimeError(f"CALVIN editable reinstall failed on resume:\n{err_imp2}")
                        self._run_parallel_egl_smoke_or_fallback("plugin")
                        if not self._is_train_only_no_egl():
                            self._run_parallel_egl_smoke_or_fallback("calvin_env", val_dir=val_lnk)
                    print("[Stage 0] Already complete and fully contract-verified, skipping.", flush=True)
                    return
            except Exception as exc:
                if getattr(self.args, "eval_deferred", False):
                    raise RuntimeError("Deferred evaluation: Stage 0 verification failed") from exc
                print(f"[Stage 0] Existing Stage 0 verification failed ({exc}); re-running Stage 0.", flush=True)
        if getattr(self.args, "eval_deferred", False):
            raise RuntimeError("Deferred evaluation requires intact Stage 0 assets, frontends and validation")

        input_kind = os.environ.get("ACTIONSKETCH_INPUT_KIND", "") if (
            self._is_train_only_no_egl() and self.args.skip_hf_download
        ) else ""
        if not input_kind:
            self._stage_predownloaded_hf_assets()

        if not bool(self.args.skip_hf_download):
            has_eval_env = (
                (self.downloads_dir / "eval" / "sequences_original1000.json").is_file()
                and (self.downloads_dir / "env" / "calvin-yliu-cs.tar.gz").is_file()
            )
            if not has_eval_env:
                self._hf_snapshot(self.downloads_dir, ["eval/**", "env/**"])

        seq_src = self.downloads_dir / "eval" / "sequences_original1000.json"
        seq_dst = self.repo_dir / "data" / "calvin" / "sequences_original1000.json"
        seq_dst.parent.mkdir(parents=True, exist_ok=True)
        if seq_src.is_file():
            if (not seq_dst.is_file()) or (sha256_file(seq_src) != sha256_file(seq_dst)):
                shutil.copy2(str(seq_src), str(seq_dst))
        if not seq_dst.is_file():
            raise FileNotFoundError(f"Missing official sequences json at {seq_dst}")

        calvin_env_dir = self.repo_dir / "third_party" / "calvin" / "calvin_env"
        calvin_models_dir = self.repo_dir / "third_party" / "calvin" / "calvin_models"
        if not self._is_train_only_no_egl():
            calvin_tar = self.downloads_dir / "env" / "calvin-yliu-cs.tar.gz"
            if not calvin_tar.is_file() and not calvin_env_dir.is_dir():
                raise FileNotFoundError(f"Missing {calvin_tar}")
            if calvin_tar.is_file():
                calvin_env_dir, calvin_models_dir = self._unpack_calvin_code(calvin_tar)
            else:
                ok_imp, err_txt = self._verify_calvin_imports(calvin_env_dir, calvin_models_dir)
                if not ok_imp:
                    raise RuntimeError(f"Existing CALVIN imports failed!\n{err_txt}")

            self._run_parallel_egl_smoke_or_fallback("plugin")
        else:
            print("[Stage 0] Zero-EGL train-only mode: deferring CALVIN PyBullet/EGL package imports to evaluation node.", flush=True)

        if not bool(self.args.skip_hf_download):
            if not self._has_complete_local_models():
                self._hf_snapshot(self.repo_dir, ["checkpoints/**", "models/**"])

        val_link = self.repo_dir / "data" / "calvin" / "validation"
        perm_val_dir = self.work_dir / "calvin_validation"
        recovered_stage0_cache = False
        if self._has_complete_local_models():
            try:
                _pre_ver = self._verify_stage0_contracts()
                _va_cand: Optional[Path] = None
                if (val_link / "ep_start_end_ids.npy").is_file():
                    _va_cand = val_link.resolve()
                elif (perm_val_dir / "ep_start_end_ids.npy").is_file():
                    _va_cand = perm_val_dir.resolve()
                    ensure_symlink_or_replace(_va_cand, val_link, allow_replace=True, archive_root=self.archive_dir)
                if _va_cand is not None or input_kind:
                    if not self._is_train_only_no_egl():
                        self._run_parallel_egl_smoke_or_fallback("calvin_env", val_dir=val_link)
                    self.state["stage0"] = {
                        "done": True,
                        "raw_training_dir": "pruned_after_stage0_verify",
                        "raw_validation_dir": str(_va_cand or ""),
                        "calvin_env_dir": str(calvin_env_dir),
                        "calvin_models_dir": str(calvin_models_dir),
                        **_pre_ver,
                    }
                    self._save_and_report(
                        f"Stage 0 recovered from verified caches: stage3_windows={_pre_ver['n_total_windows']}, "
                        f"planner_rows={_pre_ver['n_orig_cache_rows']}, fp={_pre_ver['stage0_fingerprint'][:12]}"
                    )
                    recovered_stage0_cache = True
            except Exception:
                recovered_stage0_cache = False
        if recovered_stage0_cache:
            return
        if input_kind == "cache":
            raise RuntimeError("Prepared Stage 0 cache unavailable. Run download and data.prepare on the shared mount.")

        if not bool(self.args.skip_hf_download):
            if (not self._has_extracted_calvin_ready()) and (not self._has_all_calvin_parts_present()):
                self._hf_snapshot(self.downloads_dir, ["data/CALVIN_task_ABC_D/**"])

        parts_dir = self.downloads_dir / "data" / "CALVIN_task_ABC_D"
        if input_kind == "pack":
            tr_dir = self.repo_dir / "data" / "calvin" / "cpu-pack"
            va_dir = val_link.resolve() if val_link.is_dir() else None
        else:
            tr_dir, va_dir = self._verify_and_extract_calvin_dataset(parts_dir)
            ensure_symlink_or_replace(va_dir, val_link, allow_replace=True, archive_root=self.archive_dir)
            self._run_parallel_egl_smoke_or_fallback("calvin_env", val_dir=val_link)

        _prep_nproc = len(self.allowed_all_gpus)
        _prep_io_workers = min(12, max(4, 96 // max(1, _prep_nproc)))
        self._run_monitored(
            self._torchrun_cmd(
                [
                    "scripts/prepare_calvin_data.py",
                    "--raw-training-dir", str(tr_dir),
                    "--magvit-dir", str(self.repo_dir / "checkpoints" / "magvitv2"),
                    "--out-dir", str(self.repo_dir / "data" / "calvin"),
                    "--batch-size", "96",
                    "--io-workers", str(_prep_io_workers),
                    "--skip-if-complete", "1",
                ],
                master_port=29601,
                nproc=_prep_nproc,
            ),
            cwd=self.repo_dir,
            log_path=self.logs_dir / "stage0_prepare_calvin_data.log",
            env=self._base_env(gpu_slot=self.allowed_all_gpus, slot_idx=0, cache_tag_extra="s0_prep"),
            stage_label="stage0_prepare_calvin_data",
            stall_timeout_s=5400.0,
        )

        self._run_monitored(
            [
                self.python_exe, "-m", "planner.build_calvin_cache",
                "--preset", "configs/planner_calvin_ft_v1_ep2.json",
                "--workers", "32",
            ],
            cwd=self.repo_dir,
            log_path=self.logs_dir / "stage0_build_calvin_cache.log",
            env=self._base_env(),
            stage_label="stage0_build_calvin_cache",
            stall_timeout_s=3600.0,
        )

        verified = self._verify_stage0_contracts()

        should_prune_raw = False
        if bool(self.args.cleanup_raw_parts) and not input_kind:
            try:
                va_resolved = va_dir.resolve()
                raw_root_resolved = self.raw_calvin_dir.resolve()
                va_inside_raw = (va_resolved == raw_root_resolved) or (raw_root_resolved in va_resolved.parents)
            except OSError:
                va_inside_raw = False
            if va_inside_raw and self.raw_calvin_dir.is_dir():
                if perm_val_dir.is_symlink():
                    perm_val_dir.unlink(missing_ok=True)
                elif perm_val_dir.exists() and perm_val_dir.resolve() != va_resolved:
                    _archive_path_safe(perm_val_dir, self.archive_dir, "stale_calvin_validation")
                if not perm_val_dir.exists():
                    os.replace(str(va_resolved), str(perm_val_dir))
                va_dir = perm_val_dir
                ensure_symlink_or_replace(va_dir, val_link, allow_replace=True, archive_root=self.archive_dir)
                should_prune_raw = True

        self.state["stage0"] = {
            "done": True,
            "raw_training_dir": ("pruned_after_stage0_verify" if should_prune_raw else str(tr_dir)),
            "raw_validation_dir": str(va_dir or ""),
            "calvin_env_dir": str(calvin_env_dir),
            "calvin_models_dir": str(calvin_models_dir),
            **verified,
        }
        s3_man_p = self.repo_dir / "data" / "calvin" / "stage3" / "stage3_manifest.json"
        stats_p = self.repo_dir / "data" / "calvin" / "CALVIN_ABC.json"
        s0_uploads: List[Tuple[Path, str]] = [
            (s3_man_p, "stage0/stage3_manifest.json"),
            (stats_p, "stage0/CALVIN_ABC.json"),
        ]
        for ln in ("stage0_prepare_calvin_data.log", "stage0_build_calvin_cache.log"):
            tp = _write_log_tail_snapshot(self.logs_dir / ln)
            if tp is not None:
                s0_uploads.append((tp, f"logs/{tp.name}"))
        self._save_and_report(
            f"Stage 0 complete: stage3_windows={verified['n_total_windows']}, planner_rows={verified['n_orig_cache_rows']}, "
            f"fp={verified['stage0_fingerprint'][:12]}",
            extra_uploads=s0_uploads,
        )
        if bool(self.args.cleanup_raw_parts) and not input_kind:
            if parts_dir.is_dir():
                removed = 0
                for pf in parts_dir.glob("CALVIN_task_ABC_D.tar.zst.part-*"):
                    pf.unlink(missing_ok=True)
                    removed += 1
                if removed > 0:
                    print(f"[Stage 0] Cleaned up {removed} raw CALVIN part files after persisting stage0.done.", flush=True)
            if should_prune_raw and self.raw_calvin_dir.is_dir():
                shutil.rmtree(self.raw_calvin_dir, ignore_errors=True)
                print(
                    f"[Stage 0 DISK] Preserved validation at {va_dir} and pruned unpacked raw_calvin/training (~560 GiB freed).",
                    flush=True,
                )

    def _planner_eval_identity(self, ckpt_dir: Path) -> Dict[str, Any]:
        return {
            "kind": "planner",
            "decode_mode": "1step_direct",
            "checkpoint": str(ckpt_dir.resolve()),
            "model_safetensors_sha256": _read_planner_export_weights_sha(ckpt_dir),
        }

    def _build_planner_eval_job(self, ckpt_dir: Path, eval_dir: Path, tag: str) -> Dict[str, Any]:
        cmd = [
            self.python_exe, "-m", "planner.eval_calvin_planner",
            "--checkpoint", str(ckpt_dir),
            "--decode-mode", "1step_direct",
            "--output", str(eval_dir),
            "--num-chains", "1000",
            "--num-workers", str(int(self.slot_size)),
            "--sequences-json", str(self.repo_dir / "data" / "calvin" / "sequences_original1000.json"),
            "--action-stats", str(self.repo_dir / "data" / "calvin" / "CALVIN_ABC.json"),
            "--magvit-dir", str(self.repo_dir / "checkpoints" / "magvitv2"),
            "--tokenizer-dir", str(self.repo_dir / "checkpoints" / "MMaDA-8B-Base"),
            "--calvin-env-dir", str(self.repo_dir / "third_party" / "calvin" / "calvin_env"),
            "--calvin-models-dir", str(self.repo_dir / "third_party" / "calvin" / "calvin_models"),
            "--calvin-data-dir", str(self.repo_dir / "data" / "calvin" / "validation"),
            "--record-physics",
            "--save-fail-keyframes",
        ]
        return {
            "job_id": f"s1_eval_{tag}",
            "kind": "cmd",
            "cmd": cmd,
            "cwd": str(self.repo_dir),
            "log_rel": f"logs/stage1_eval_{tag}.log",
            "stage_label": f"stage1_eval_{tag}",
            "stall_timeout_s": 2400.0,
            "retries": 2,
            "cleanup_eval_dir": str(eval_dir),
        }

    def _finalize_planner_eval(
        self,
        ckpt_dir: Path,
        eval_dir: Path,
        tag: str,
        *,
        report: bool = True,
    ) -> Tuple[float, int, Dict[str, Any]]:
        exp_seq_sha = self._canonical_sequences_sha()
        exp_id = self._planner_eval_identity(ckpt_dir)
        sum_p = eval_dir / "SIM_SUMMARY.json"
        summary = json.loads(sum_p.read_text(encoding="utf-8"))
        avg_len, tot_c = _validate_eval_summary_1000(
            summary,
            f"stage1_{tag}",
            eval_dir=eval_dir,
            expected_sequences_sha=exp_seq_sha,
            expected_identity=exp_id,
        )
        fail_json, kf_tar, _ = extract_failure_artifacts(eval_dir)
        uploads: List[Tuple[Path, str]] = [(sum_p, f"stage1/{tag}/SIM_SUMMARY.json")]
        if fail_json is not None:
            uploads.append((fail_json, f"stage1/{tag}/failed_chains_trajectories.json"))
        if kf_tar is not None:
            uploads.append((kf_tar, f"stage1/{tag}/fail_keyframes.tar.gz"))
        if report:
            self._save_and_report(
                f"Stage 1 eval {tag}: 1step_direct total={tot_c}/5000 avg_len={avg_len:.4f}",
                extra_uploads=uploads,
            )
        return avg_len, tot_c, summary

    def _eval_planner_1step(self, ckpt_dir: Path, eval_dir: Path, tag: str) -> Tuple[float, int, Dict[str, Any]]:
        exp_seq_sha = self._canonical_sequences_sha()
        exp_id = self._planner_eval_identity(ckpt_dir)
        sum_p = eval_dir / "SIM_SUMMARY.json"
        reused = False
        if sum_p.is_file():
            try:
                summary = json.loads(sum_p.read_text(encoding="utf-8"))
                avg_len, tot_c = _validate_eval_summary_1000(
                    summary,
                    f"stage1_{tag}",
                    eval_dir=eval_dir,
                    expected_sequences_sha=exp_seq_sha,
                    expected_identity=exp_id,
                )
                reused = True
                print(f"[Stage 1 REUSE] Verified existing planner eval {eval_dir} (avg_len={avg_len:.4f})", flush=True)
            except Exception as exc:
                print(f"[Stage 1 STALE] Existing {eval_dir} failed identity/integrity check ({exc}); archiving.", flush=True)
                _archive_path_safe(eval_dir, self.archive_dir, f"stale_s1_{tag}")

        if not reused:
            job = self._build_planner_eval_job(ckpt_dir, eval_dir, tag)
            self._dispatch_parallel_jobs([job], batch_label=f"stage1_eval_{tag}")
        return self._finalize_planner_eval(ckpt_dir, eval_dir, tag, report=True)

    def _download_fallback_planner(self) -> Path:
        dst_dir = self.runs_dir / "stage1_planner" / "fallback_v1_ep2"
        dst_dir.mkdir(parents=True, exist_ok=True)
        fb_hf_repo = str(getattr(self.args, "fallback_hf_repo", "") or "").strip()
        fb_hf_path = str(getattr(self.args, "fallback_hf_path", "") or "").strip().strip("/")
        fb_ms_path = str(getattr(self.args, "fallback_ms_path", FALLBACK_PLANNER_MS_ROOT) or "").strip().strip("/")

        def _fetch_fb(fn: str, expected_sha256: Optional[str] = None, validate_json: bool = False) -> Path:
            hf_err: Optional[Exception] = None
            if fb_hf_repo and fb_hf_path and self.hf_token:
                try:
                    from huggingface_hub import hf_hub_download

                    rel_f = f"{fb_hf_path}/{fn}"
                    dl_p = Path(
                        hf_hub_download(
                            repo_id=fb_hf_repo,
                            repo_type="dataset",
                            revision="main",
                            filename=rel_f,
                            local_dir=str(self.downloads_dir / "_fb_hf"),
                            token=self.hf_token,
                        )
                    )
                    if expected_sha256 and sha256_file(dl_p) != expected_sha256:
                        raise ValueError(f"HF fallback SHA mismatch for {fn}")
                    if validate_json:
                        json.loads(dl_p.read_text(encoding="utf-8"))
                    dst_p = dst_dir / fn
                    shutil.copy2(str(dl_p), str(dst_p))
                    return dst_p
                except Exception as exc:
                    hf_err = exc
                    print(
                        f"[Stage 1 FALLBACK WARN] HF fallback download failed for {fn} ({self._redact_secrets(str(exc))}); trying ModelScope if configured.",
                        flush=True,
                    )
            if fb_ms_path and self.ms.token and self.ms.repo_id:
                return self.ms.download_file(
                    f"{fb_ms_path}/{fn}",
                    dst_dir / fn,
                    expected_sha256=expected_sha256,
                    validate_json=validate_json,
                )
            if hf_err is not None:
                raise hf_err
            raise RuntimeError(
                "No fallback checkpoint source configured (set --fallback-hf-repo + --fallback-hf-path with HF_TOKEN, "
                "or --ms-repo-id + --fallback-ms-path with MS_TOKEN)."
            )

        comp_p = _fetch_fb("COMPLETED.json", validate_json=True)
        comp_doc = json.loads(comp_p.read_text(encoding="utf-8"))
        meta = comp_doc.get("meta", {})
        if int(meta.get("epoch", -1)) != 2:
            raise ValueError(f"Fallback checkpoint COMPLETED.json is not epoch 2: meta={meta}")
        if int(meta.get("step", -1)) != 5692 or int(meta.get("successful_updates", -1)) != 5692:
            raise ValueError(f"Fallback checkpoint step/successful_updates != 5692: meta={meta}")
        if int(comp_doc.get("tensor_count", -1)) != 291:
            raise ValueError(f"Fallback checkpoint tensor_count != 291: {comp_doc.get('tensor_count')}")
        if (
            meta.get("export_status") != "formal_verified"
            or int(meta.get("cumulative_skipped_steps", -1)) != 0
        ):
            raise ValueError(f"Fallback checkpoint failed formal_verified metadata check: {meta}")
        for bk in ("radial_beta_a", "radial_beta_b"):
            if bk in meta and abs(float(meta[bk]) - 1.0) > 1e-9:
                raise ValueError(f"Fallback checkpoint {bk}={meta[bk]} != 1.0 (not v1 preset!)")
        files_meta = comp_doc.get("files", {})
        for fn in FALLBACK_PLANNER_FILES:
            if fn == "COMPLETED.json":
                continue
            exp_sha = files_meta.get(fn, {}).get("sha256")
            if not _is_valid_sha256(exp_sha):
                raise ValueError(f"Fallback COMPLETED.json missing valid SHA-256 for required file {fn}!")
            _fetch_fb(fn, expected_sha256=str(exp_sha))
        cfg_doc = json.loads((dst_dir / "config.json").read_text(encoding="utf-8"))
        tr_sum = cfg_doc.get("d_ft_calvin_namespace", {}).get("training_summary", {})
        if isinstance(tr_sum, dict) and ("radial_beta_a" in tr_sum or "radial_beta_b" in tr_sum):
            if abs(float(tr_sum.get("radial_beta_a", -1.0)) - 1.0) > 1e-9 or abs(float(tr_sum.get("radial_beta_b", -1.0)) - 1.0) > 1e-9:
                raise ValueError(f"Fallback config.json radial_beta != (1.0, 1.0): {tr_sum}")
        return dst_dir

    def _prune_planner_dcp(self, run_dir: Path, *, prune_exports: bool = False) -> None:
        ckpt_dir = run_dir / "checkpoints"
        if ckpt_dir.is_dir():
            try:
                shutil.rmtree(ckpt_dir)
                print(f"[Stage 1 DISK] Pruned DCP optimizer checkpoints in {ckpt_dir}", flush=True)
            except Exception as exc:
                print(f"[Stage 1 DISK WARN] Failed to prune DCP {ckpt_dir}: {exc}", flush=True)
        if prune_exports:
            exp_dir = run_dir / "exports"
            if exp_dir.is_dir():
                try:
                    shutil.rmtree(exp_dir)
                    print(f"[Stage 1 DISK] Pruned superseded candidate exports in {exp_dir}", flush=True)
                except Exception as exc:
                    print(f"[Stage 1 DISK WARN] Failed to prune exports {exp_dir}: {exc}", flush=True)

    def run_stage1(self) -> None:
        self.state["current_stage"] = "stage1"
        cur_s0_fp = str(self.state["stage0"].get("stage0_fingerprint", ""))
        if self.state["stage1"].get("upstream_stage0_fp") and self.state["stage1"].get("upstream_stage0_fp") != cur_s0_fp:
            if getattr(self.args, "eval_deferred", False):
                raise RuntimeError("Deferred evaluation refuses to archive Planner after Stage 0 drift")
            print("[Stage 1] Upstream Stage 0 data fingerprint changed -> archiving stale Stage 1 dir.", flush=True)
            _archive_path_safe(self.runs_dir / "stage1_planner", self.archive_dir, "upstream_s0_changed")
            self.state["stage1"] = {"done": False, "attempts": [], "upstream_stage0_fp": cur_s0_fp}
        if getattr(self.args, "eval_deferred", False):
            source = self.state["stage1"]
            planner_file = Path(str(source.get("locked_planner_ckpt") or "")) / "model.safetensors"
            if (not source.get("locked_planner_ckpt") or not source.get("done")
                    or not planner_file.is_file()
                    or not _is_valid_sha256(source.get("locked_planner_weights_sha256"))
                    or sha256_file(planner_file) != source["locked_planner_weights_sha256"]):
                raise RuntimeError("Deferred evaluation requires verified locked Planner weights at the recorded path")
        self.state["stage1"]["upstream_stage0_fp"] = cur_s0_fp

        min_ok = float(self.args.planner_min_avg_len)
        max_ok = float(self.args.planner_max_avg_len)
        min_comp = max(4550, int(round(min_ok * 1000.0)))
        max_comp = int(round(max_ok * 1000.0))

        if self._is_train_only_no_egl():
            if (
                self.state["stage1"].get("done")
                and Path(self.state["stage1"].get("locked_planner_ckpt", "")).is_dir()
                and _is_valid_sha256(self.state["stage1"].get("locked_planner_weights_sha256"))
            ):
                print(
                    f"[Stage 1 TRAIN-ONLY] Already trained planner: {self.state['stage1']['locked_planner_ckpt']}",
                    flush=True,
                )
                return
            name, lr, min_lr, tseed = ("tier1_lr5e5_s509", 5e-5, 1e-6, PLANNER_TRAIN_SEEDS[0])
            run_dir = self.runs_dir / "stage1_planner" / name
            ep2_dir = run_dir / "exports" / "epoch-2"
            preset_p = self.repo_dir / "configs" / "planner_calvin_ft_v1_ep2.json"
            s1_st_ok, s1_st_reason = _planner_contract_status(
                run_dir, preset_path=preset_p, lr=lr, min_lr=min_lr, tseed=tseed
            )
            s1_contract_ok = (
                (run_dir / "TRAINING-COMPLETE.json").is_file()
                and ep2_dir.is_dir()
                and (
                    (s1_st_reason == "missing_contract" and (not preset_p.is_file()))
                    or s1_st_ok
                )
            )
            if not s1_contract_ok:
                if (run_dir / "TRAINING-COMPLETE.json").is_file():
                    print(
                        f"[Stage 1 CONTRACT STATUS={s1_st_reason}] Archiving stale planner run {run_dir} (preserving DCP in archive).",
                        flush=True,
                    )
                    _archive_path_safe(run_dir, self.archive_dir, f"contract_{s1_st_reason}_s1_{name}")
                has_valid_dcp = _has_valid_completed_planner_dcp(run_dir, int(self.slot_size), archive_root=self.archive_dir)
                if has_valid_dcp and preset_p.is_file():
                    dcp_ok, dcp_reason = _planner_contract_status(
                        run_dir, preset_path=preset_p, lr=lr, min_lr=min_lr, tseed=tseed
                    )
                    if not dcp_ok:
                        print(f"[Stage 1 DCP CONTRACT STATUS={dcp_reason}] Refusing incompatible DCP resume at {run_dir}.", flush=True)
                        has_valid_dcp = False
                if run_dir.exists() and (not has_valid_dcp or (run_dir / "TRAINING-DEGRADED-COMPLETE.json").is_file()):
                    _archive_path_safe(run_dir, self.archive_dir, f"aborted_s1_{name}")
                    has_valid_dcp = False
                cmd_tail = [
                    "-m", "planner.train_calvin_ft",
                    "--preset", "configs/planner_calvin_ft_v1_ep2.json",
                    "--output", str(run_dir),
                    "--train-seed", str(tseed),
                    "--lr", f"{lr:g}",
                    "--min-lr", f"{min_lr:g}",
                ]
                if has_valid_dcp:
                    cmd_tail.append("--resume-latest")
                self._dispatch_parallel_jobs(
                    [
                        {
                            "job_id": f"s1_train_{name}",
                            "kind": "torchrun",
                            "nproc": int(self.slot_size),
                            "base_port": 29610,
                            "cmd": cmd_tail,
                            "cwd": str(self.repo_dir),
                            "log_rel": f"logs/stage1_train_{name}.log",
                            "stage_label": f"stage1_train_{name}",
                            "stall_timeout_s": 5400.0,
                            "retries": 1,
                            "reclaim_stage1_dir": str(run_dir),
                        }
                    ],
                    batch_label="stage1_train_only_no_egl",
                )
            if not ep2_dir.is_dir():
                raise FileNotFoundError(f"Expected epoch-2 export at {ep2_dir}")
            for _req_ep2 in ("COMPLETED.json", "config.json", "model.safetensors"):
                if not (ep2_dir / _req_ep2).is_file():
                    raise FileNotFoundError(f"Verified Planner export missing {_req_ep2} under {ep2_dir}; preserving DCP.")
            planner_weights_sha = _read_planner_export_weights_sha(ep2_dir)
            if not _export_weights_match(ep2_dir, planner_weights_sha):
                raise RuntimeError("Planner export size or SHA mismatch; preserving DCP.")
            self._prune_planner_dcp(run_dir, prune_exports=False)
            ensure_symlink_or_replace(
                ep2_dir,
                self.repo_dir / "checkpoints" / "planner_calvin",
                allow_replace=True,
                archive_root=self.archive_dir,
            )
            self.state["stage1"].update(
                {
                    "done": True,
                    "status": "TRAIN_ONLY_DEFERRED_EVAL",
                    "deferred_eval": True,
                    "locked_name": name,
                    "locked_planner_ckpt": str(ep2_dir),
                    "locked_planner_weights_sha256": planner_weights_sha,
                    "locked_eval_dir": "",
                    "locked_avg_len": None,
                    "locked_total_completed": None,
                }
            )
            s1_to_uploads: List[Tuple[Path, str]] = [
                (ep2_dir / "COMPLETED.json", "checkpoints/planner_locked/COMPLETED.json"),
                (ep2_dir / "config.json", "checkpoints/planner_locked/config.json"),
            ]
            if bool(self.args.upload_planner_weights):
                for fn in FALLBACK_PLANNER_FILES:
                    fp = ep2_dir / fn
                    if fp.is_file() and fn not in ("COMPLETED.json", "config.json"):
                        s1_to_uploads.append((fp, f"checkpoints/planner_locked/{fn}"))
            self._save_and_report(
                f"Stage 1 TRAIN-ONLY LOCKED {name} (sha={planner_weights_sha[:12]}; CALVIN eval deferred)",
                extra_uploads=s1_to_uploads,
            )
            self._log_wandb_summary(
                run_name="stage1_train_only",
                group="pipeline_summary",
                metrics={"stage1/train_only_complete": 1},
                config={"locked_name": name, "planner_weights_sha256": planner_weights_sha},
            )
            return

        if (
            bool(self.state["stage1"].get("deferred_eval"))
            and Path(self.state["stage1"].get("locked_planner_ckpt", "")).is_dir()
            and _is_valid_sha256(self.state["stage1"].get("locked_planner_weights_sha256"))
        ):
            ep2_dir = Path(self.state["stage1"]["locked_planner_ckpt"])
            name = str(self.state["stage1"].get("locked_name", "tier1_lr5e5_s509"))
            eval_dir = ep2_dir.parents[1] / "eval_1step_direct_ep2"
            avg_len, tot_c, _ = self._eval_planner_1step(ep2_dir, eval_dir, tag=name)
            if tot_c < min_comp:
                raise RuntimeError(
                    f"Deferred eval of pre-trained planner {name} scored {avg_len:.4f} (< {min_comp / 1000.0:.3f} floor)."
                )
            in_gate = (min_comp <= tot_c <= max_comp)
            self.state["stage1"].setdefault("attempts", []).append(
                {
                    "name": name,
                    "lr": 5e-5,
                    "min_lr": 1e-6,
                    "train_seed": PLANNER_TRAIN_SEEDS[0],
                    "ckpt_dir": str(ep2_dir),
                    "eval_dir": str(eval_dir),
                    "avg_len": avg_len,
                    "total_completed": tot_c,
                    "in_gate": in_gate,
                }
            )
            self.state["stage1"].update(
                {
                    "done": True,
                    "deferred_eval": False,
                    "status": "PASSED" if in_gate else "DEFERRED_EVAL_LOCKED",
                    "locked_eval_dir": str(eval_dir),
                    "locked_avg_len": avg_len,
                    "locked_total_completed": tot_c,
                }
            )
            self._save_and_report(
                f"Stage 1 DEFERRED EVAL LOCKED {name}: total={tot_c}/5000 avg_len={avg_len:.4f} in_gate={in_gate}"
            )
            self._log_wandb_summary(
                run_name="stage1_deferred_locked",
                group="pipeline_summary",
                metrics={
                    "stage1/locked_avg_len": float(avg_len),
                    "stage1/locked_total_completed": int(tot_c),
                },
                config={"locked_name": name, "in_gate": bool(in_gate)},
            )
            return

        if self.state["stage1"].get("done") and Path(self.state["stage1"].get("locked_planner_ckpt", "")).is_dir():
            l_tot = self.state["stage1"].get("locked_total_completed")
            _raw_l_avg = self.state["stage1"].get("locked_avg_len")
            l_avg = float(_raw_l_avg) if _raw_l_avg is not None else float("nan")
            l_tot_i = int(l_tot) if l_tot is not None else (int(round(l_avg * 1000.0)) if math.isfinite(l_avg) else -1)
            l_name = str(self.state["stage1"].get("locked_name", ""))
            l_status = str(self.state["stage1"].get("status", ""))
            if (
                (min_comp <= l_tot_i <= max_comp)
                or (l_status == "DEFERRED_EVAL_LOCKED" and l_tot_i >= 4550)
                or (
                    (l_name == "fallback_v1_ep2" or l_name.startswith("local_override_"))
                    and bool(self.args.allow_fallback_outside_gate)
                    and l_tot_i >= 4550
                )
            ):
                l_ep2 = Path(self.state["stage1"]["locked_planner_ckpt"])
                l_ev_dir_str = str(self.state["stage1"].get("locked_eval_dir", "") or "")
                l_ev_dir = Path(l_ev_dir_str) if l_ev_dir_str else None
                eval_verified_ok = False
                if l_ev_dir is not None and (l_ev_dir / "SIM_SUMMARY.json").is_file():
                    try:
                        v_avg, v_tot = _validate_eval_summary_1000(
                            json.loads((l_ev_dir / "SIM_SUMMARY.json").read_text(encoding="utf-8")),
                            f"stage1_resume_{l_name}",
                            eval_dir=l_ev_dir,
                            expected_sequences_sha=self._canonical_sequences_sha(),
                            expected_identity=self._planner_eval_identity(l_ep2),
                        )
                        if v_tot == l_tot_i:
                            eval_verified_ok = True
                    except Exception as ev_exc:
                        print(f"[Stage 1 RESUME] Locked eval summary invalid/corrupt ({ev_exc}); re-evaluating Planner only.", flush=True)
                if eval_verified_ok:
                    print(
                        f"[Stage 1] Already locked planner: {self.state['stage1']['locked_planner_ckpt']} (avg_len={l_avg:.4f})",
                        flush=True,
                    )
                    return
                re_eval_dir = l_ev_dir if l_ev_dir is not None else (l_ep2.parents[1] / "eval_1step_direct_ep2")
                if re_eval_dir.exists():
                    _archive_path_safe(re_eval_dir, self.archive_dir, f"corrupt_s1_eval_{l_name}")
                re_avg, re_tot, _ = self._eval_planner_1step(l_ep2, re_eval_dir, tag=l_name)
                if re_tot < min_comp:
                    raise RuntimeError(f"Re-eval of locked planner {l_name} scored {re_avg:.4f} (< {min_comp / 1000.0:.3f} floor).")
                self.state["stage1"].update(
                    {
                        "locked_eval_dir": str(re_eval_dir),
                        "locked_avg_len": re_avg,
                        "locked_total_completed": re_tot,
                    }
                )
                self._save_and_report(f"Stage 1 re-evaluated locked planner {l_name}: total={re_tot}/5000 avg_len={re_avg:.4f}")
                return
            if getattr(self.args, "eval_deferred", False):
                raise RuntimeError("Deferred evaluation cannot retrain an unlocked Planner")
            self.state["stage1"]["done"] = False

        if getattr(self.args, "eval_deferred", False):
            raise RuntimeError("Deferred evaluation cannot start Planner training")
        schedule = [
            ("tier1_lr5e5_s509", 5e-5, 1e-6, PLANNER_TRAIN_SEEDS[0]),
        ]
        prev_attempts = {a["name"]: a for a in self.state["stage1"].get("attempts", [])}

        locked_ckpt: Optional[Path] = None
        locked_eval_dir: Optional[Path] = None
        locked_avg_len: Optional[float] = None
        locked_tot_c: Optional[int] = None
        locked_name: Optional[str] = None
        best_retained_failed: Optional[Tuple[int, float, int, Path, Path, str, Path]] = None

        pending_schedule: List[Tuple[int, str, float, float, int]] = []
        for idx, (name, lr, min_lr, tseed) in enumerate(schedule):
            run_dir = self.runs_dir / "stage1_planner" / name
            if name in prev_attempts:
                rec = prev_attempts[name]
                if rec.get("status") in ("degraded_skipped", "degraded_export_or_skipped"):
                    continue
                live_avg = float(rec.get("avg_len", float("nan")))
                live_tot = int(rec.get("total_completed", int(round(live_avg * 1000.0)) if math.isfinite(live_avg) else -1))
                live_in_gate = (min_comp <= live_tot <= max_comp)
                rec["in_gate"] = live_in_gate
                if live_in_gate and Path(rec["ckpt_dir"]).is_dir():
                    locked_ckpt = Path(rec["ckpt_dir"])
                    locked_eval_dir = Path(rec["eval_dir"])
                    locked_avg_len = live_avg
                    locked_tot_c = live_tot
                    locked_name = name
                    break
                if Path(rec.get("ckpt_dir", "")).is_dir() and math.isfinite(live_avg):
                    if best_retained_failed is None or live_tot > best_retained_failed[0]:
                        best_retained_failed = (live_tot, live_avg, live_tot, Path(rec["ckpt_dir"]), Path(rec["eval_dir"]), name, run_dir)
                continue
            pending_schedule.append((idx, name, lr, min_lr, tseed))

        if locked_ckpt is None and pending_schedule:
            expected_nodes = 1
            for _wn_env in (
                "ARNOLD_WORKER_NUM",
                "MLP_WORKER_NUM",
                "BYTED_NUM_NODES",
                "PET_NNODES",
                "NNODES",
                "WORLD_SIZE",
                "GROUP_WORLD_SIZE",
                "SLURM_NNODES",
            ):
                _wn_v = os.environ.get(_wn_env, "").strip()
                if _wn_v.isdigit() and int(_wn_v) > 1:
                    expected_nodes = int(_wn_v)
                    break
            if expected_nodes > 1 and (self._max_local_stage1_slots() + (expected_nodes - 1)) >= 2 and self._active_helper_slot_count() < (expected_nodes - 1):
                t_hw = time.monotonic() + 60.0
                while time.monotonic() < t_hw and self._active_helper_slot_count() < (expected_nodes - 1):
                    time.sleep(min(0.5, max(0.05, float(self._cluster_poll_s))))
            ch_off = 0
            while ch_off < len(pending_schedule):
                s1_chunk = min(self._max_local_stage1_slots() + self._active_helper_slot_count(), 2) if self._can_parallel_stage1() else 1
                s1_chunk = max(1, int(s1_chunk))
                chunk = pending_schedule[ch_off : ch_off + s1_chunk]
                train_jobs: List[Dict[str, Any]] = []
                for idx, name, lr, min_lr, tseed in chunk:
                    run_dir = self.runs_dir / "stage1_planner" / name
                    preset_p = self.repo_dir / "configs" / "planner_calvin_ft_v1_ep2.json"
                    if (run_dir / "TRAINING-COMPLETE.json").is_file():
                        s1n_ok, s1n_reason = _planner_contract_status(
                            run_dir, preset_path=preset_p, lr=lr, min_lr=min_lr, tseed=tseed
                        )
                        if (s1n_reason == "missing_contract" and (not preset_p.is_file())) or s1n_ok:
                            continue
                        print(
                            f"[Stage 1 CONTRACT STATUS={s1n_reason}] Archiving stale planner run {run_dir} (preserving DCP in archive).",
                            flush=True,
                        )
                        _archive_path_safe(run_dir, self.archive_dir, f"contract_{s1n_reason}_s1_{name}")
                    has_valid_dcp = _has_valid_completed_planner_dcp(run_dir, int(self.slot_size), archive_root=self.archive_dir)
                    if has_valid_dcp and preset_p.is_file():
                        dcpn_ok, dcpn_reason = _planner_contract_status(
                            run_dir, preset_path=preset_p, lr=lr, min_lr=min_lr, tseed=tseed
                        )
                        if not dcpn_ok:
                            print(f"[Stage 1 DCP CONTRACT STATUS={dcpn_reason}] Refusing incompatible DCP resume at {run_dir}.", flush=True)
                            has_valid_dcp = False
                    if run_dir.exists() and (not has_valid_dcp or (run_dir / "TRAINING-DEGRADED-COMPLETE.json").is_file()):
                        _archive_path_safe(run_dir, self.archive_dir, f"aborted_s1_{name}")
                        has_valid_dcp = False
                    cmd_tail = [
                        "-m", "planner.train_calvin_ft",
                        "--preset", "configs/planner_calvin_ft_v1_ep2.json",
                        "--output", str(run_dir),
                        "--train-seed", str(tseed),
                        "--lr", f"{lr:g}",
                        "--min-lr", f"{min_lr:g}",
                    ]
                    if has_valid_dcp:
                        cmd_tail.append("--resume-latest")
                    train_jobs.append(
                        {
                            "job_id": f"s1_train_{name}",
                            "kind": "torchrun",
                            "nproc": int(self.slot_size),
                            "base_port": 29610 + idx,
                            "cmd": cmd_tail,
                            "cwd": str(self.repo_dir),
                            "log_rel": f"logs/stage1_train_{name}.log",
                            "stage_label": f"stage1_train_{name}",
                            "stall_timeout_s": 5400.0,
                            "retries": 1,
                            "reclaim_stage1_dir": str(run_dir),
                        }
                    )

                train_res: Dict[str, Dict[str, Any]] = {}
                if train_jobs:
                    train_res = self._dispatch_parallel_jobs(
                        train_jobs,
                        allow_job_failure=True,
                        batch_label=f"stage1_train_chunk{ch_off}",
                    )

                ready_for_eval: List[Tuple[int, str, float, float, int, Path, Path, Path]] = []
                eval_jobs: List[Dict[str, Any]] = []
                exp_seq_sha = self._canonical_sequences_sha()
                for idx, name, lr, min_lr, tseed in chunk:
                    run_dir = self.runs_dir / "stage1_planner" / name
                    ep2_dir = run_dir / "exports" / "epoch-2"
                    eval_dir = run_dir / "eval_1step_direct_ep2"
                    jid = f"s1_train_{name}"
                    if jid in train_res and (not bool(train_res[jid].get("ok"))):
                        if (run_dir / "TRAINING-DEGRADED-COMPLETE.json").is_file() and (not (run_dir / "TRAINING-COMPLETE.json").is_file()):
                            print(
                                f"[Stage 1 DEGRADED] {name} ended degraded ({train_res[jid].get('error')}); advancing to next seed.",
                                flush=True,
                            )
                            self._prune_planner_dcp(run_dir, prune_exports=True)
                            rec_deg = {
                                "name": name,
                                "lr": lr,
                                "min_lr": min_lr,
                                "train_seed": tseed,
                                "status": "degraded_export_or_skipped",
                                "avg_len": None,
                                "total_completed": None,
                                "in_gate": False,
                            }
                            self.state["stage1"].setdefault("attempts", []).append(rec_deg)
                            self._save_and_report(f"Stage 1 {name} degraded -> advancing to next seed")
                            continue
                        raise RuntimeError(f"Stage 1 training failed for {name}: {train_res[jid].get('error')}")
                    if not ep2_dir.is_dir():
                        raise FileNotFoundError(f"Expected epoch-2 export at {ep2_dir}")
                    for _req_ep2_n in ("COMPLETED.json", "config.json", "model.safetensors"):
                        if not (ep2_dir / _req_ep2_n).is_file():
                            raise FileNotFoundError(f"Verified Planner export missing {_req_ep2_n} under {ep2_dir}; preserving DCP.")
                    _exp_ep2_n_sha = _read_planner_export_weights_sha(ep2_dir)
                    if not _export_weights_match(ep2_dir, _exp_ep2_n_sha):
                        raise RuntimeError("Planner export size or SHA mismatch; preserving DCP.")
                    self._prune_planner_dcp(run_dir, prune_exports=False)
                    ready_for_eval.append((idx, name, lr, min_lr, tseed, run_dir, ep2_dir, eval_dir))
                    sum_p = eval_dir / "SIM_SUMMARY.json"
                    reusable = False
                    if sum_p.is_file():
                        try:
                            _validate_eval_summary_1000(
                                json.loads(sum_p.read_text(encoding="utf-8")),
                                f"stage1_{name}",
                                eval_dir=eval_dir,
                                expected_sequences_sha=exp_seq_sha,
                                expected_identity=self._planner_eval_identity(ep2_dir),
                            )
                            reusable = True
                        except Exception:
                            _archive_path_safe(eval_dir, self.archive_dir, f"stale_s1_{name}")
                    if not reusable:
                        eval_jobs.append(self._build_planner_eval_job(ep2_dir, eval_dir, name))

                if eval_jobs:
                    self._dispatch_parallel_jobs(eval_jobs, batch_label=f"stage1_eval_chunk{ch_off}")

                for _idx, name, lr, min_lr, tseed, run_dir, ep2_dir, eval_dir in ready_for_eval:
                    avg_len, tot_c, _ = self._finalize_planner_eval(ep2_dir, eval_dir, name, report=True)
                    in_gate = (min_comp <= tot_c <= max_comp)
                    rec = {
                        "name": name,
                        "lr": lr,
                        "min_lr": min_lr,
                        "train_seed": tseed,
                        "ckpt_dir": str(ep2_dir),
                        "eval_dir": str(eval_dir),
                        "avg_len": avg_len,
                        "total_completed": tot_c,
                        "in_gate": in_gate,
                    }
                    self.state["stage1"].setdefault("attempts", []).append(rec)
                    self._save_and_report(f"Stage 1 normative planner {name}: total={tot_c}/5000 avg_len={avg_len:.4f}")
                    self._prune_planner_dcp(run_dir, prune_exports=False)
                    if not in_gate:
                        if best_retained_failed is None or tot_c > best_retained_failed[0]:
                            best_retained_failed = (tot_c, avg_len, tot_c, ep2_dir, eval_dir, name, run_dir)
                        has_fb_src_now = bool(
                            (str(getattr(self.args, "fallback_hf_repo", "") or "").strip() and str(getattr(self.args, "fallback_hf_path", "") or "").strip() and self.hf_token)
                            or (str(getattr(self.args, "fallback_ms_path", FALLBACK_PLANNER_MS_ROOT) or "").strip() and self.ms.token and self.ms.repo_id)
                        )
                        if (not has_fb_src_now) and (not bool(getattr(self.args, "allow_fallback_outside_gate", False))):
                            raise RuntimeError(
                                f"Stage 1 normative planner {name} scored {avg_len:.4f} (outside [{min_comp / 1000.0:.3f}, {max_comp / 1000.0:.3f}])."
                            )
                        print(
                            f"[Stage 1 WARN] Normative planner {name} scored {avg_len:.4f} outside [{min_comp / 1000.0:.3f}, {max_comp / 1000.0:.3f}]; deferring to Stage 1 fallback policy.",
                            flush=True,
                        )
                        continue
                    locked_ckpt = ep2_dir
                    locked_eval_dir = eval_dir
                    locked_avg_len = avg_len
                    locked_tot_c = tot_c
                    locked_name = name
                if locked_ckpt is not None:
                    break
                ch_off += len(chunk)

        if locked_ckpt is None:
            fb_ok = False
            has_fb_src = bool(
                (str(getattr(self.args, "fallback_hf_repo", "") or "").strip() and str(getattr(self.args, "fallback_hf_path", "") or "").strip() and self.hf_token)
                or (str(getattr(self.args, "fallback_ms_path", FALLBACK_PLANNER_MS_ROOT) or "").strip() and self.ms.token and self.ms.repo_id)
            )
            if has_fb_src:
                try:
                    print(
                        f"[Stage 1 FALLBACK] Normative Planner FT missed [{min_ok}, {max_ok}]; downloading fallback v1_epoch2...",
                        flush=True,
                    )
                    fb_dir = self._download_fallback_planner()
                    fb_eval = self.runs_dir / "stage1_planner" / "fallback_v1_ep2_eval_1step_direct"
                    fb_avg_len, fb_tot_c, _ = self._eval_planner_1step(fb_dir, fb_eval, tag="fallback_v1_ep2")
                    fb_in_gate = (min_comp <= fb_tot_c <= max_comp)
                    self.state["stage1"].setdefault("attempts", []).append(
                        {
                            "name": "fallback_v1_ep2",
                            "lr": "fallback",
                            "min_lr": "fallback",
                            "train_seed": "fallback",
                            "ckpt_dir": str(fb_dir),
                            "eval_dir": str(fb_eval),
                            "avg_len": fb_avg_len,
                            "total_completed": fb_tot_c,
                            "in_gate": fb_in_gate,
                        }
                    )
                    if fb_in_gate or (bool(self.args.allow_fallback_outside_gate) and fb_tot_c >= 4550):
                        if best_retained_failed is not None and bool(self.args.prune_failed_planner_exports):
                            self._prune_planner_dcp(best_retained_failed[6], prune_exports=True)
                        locked_ckpt = fb_dir
                        locked_eval_dir = fb_eval
                        locked_avg_len = fb_avg_len
                        locked_tot_c = fb_tot_c
                        locked_name = "fallback_v1_ep2"
                        fb_ok = True
                    else:
                        self.state["stage1"]["status"] = "GATE_FAILED"
                        self._save_and_report(
                            f"STAGE1_GATE_FAILED: fallback_v1_ep2 avg_len={fb_avg_len:.4f} outside [{min_ok}, {max_ok}]"
                        )
                        raise RuntimeError(
                            f"STAGE1_GATE_FAILED: normative Planner FT AND fallback_v1_ep2 ({fb_avg_len:.4f}) "
                            f"fell outside [{min_ok}, {max_ok}]. Pass --allow-fallback-outside-gate to override."
                        )
                except Exception as fb_exc:
                    if best_retained_failed is not None and bool(self.args.allow_fallback_outside_gate) and best_retained_failed[2] >= 4550:
                        print(
                            f"[Stage 1 LOCAL OVERRIDE] Remote fallback unavailable ({self._redact_secrets(str(fb_exc))}); using best retained local export {best_retained_failed[5]} ({best_retained_failed[1]:.4f}).",
                            flush=True,
                        )
                    else:
                        raise
            if (not fb_ok) and locked_ckpt is None:
                if best_retained_failed is not None and bool(self.args.allow_fallback_outside_gate) and best_retained_failed[2] >= 4550:
                    _, b_avg, b_tot, b_ckpt, b_eval, b_name, _ = best_retained_failed
                    locked_ckpt = b_ckpt
                    locked_eval_dir = b_eval
                    locked_avg_len = b_avg
                    locked_tot_c = b_tot
                    locked_name = f"local_override_{b_name}"
                else:
                    raise RuntimeError(
                        "STAGE1_GATE_FAILED: normative Planner FT missed gate and no remote fallback source is configured "
                        "(pass --fallback-hf-repo/--fallback-hf-path with HF_TOKEN, or --ms-repo-id/--fallback-ms-path with MS_TOKEN, "
                        "or --allow-fallback-outside-gate to override with best local export)."
                    )

        assert locked_ckpt is not None and locked_eval_dir is not None and locked_avg_len is not None and locked_tot_c is not None
        planner_weights_sha = _read_planner_export_weights_sha(locked_ckpt)
        ensure_symlink_or_replace(
            locked_ckpt,
            self.repo_dir / "checkpoints" / "planner_calvin",
            allow_replace=True,
            archive_root=self.archive_dir,
        )
        self.state["stage1"].update(
            {
                "done": True,
                "status": "PASSED" if (min_comp <= locked_tot_c <= max_comp) else "FALLBACK_OVERRIDE",
                "locked_name": locked_name,
                "locked_planner_ckpt": str(locked_ckpt),
                "locked_planner_weights_sha256": planner_weights_sha,
                "locked_eval_dir": str(locked_eval_dir),
                "locked_avg_len": locked_avg_len,
                "locked_total_completed": locked_tot_c,
            }
        )
        uploads: List[Tuple[Path, str]] = [
            (locked_ckpt / "COMPLETED.json", "checkpoints/planner_locked/COMPLETED.json"),
            (locked_ckpt / "config.json", "checkpoints/planner_locked/config.json"),
        ]
        if bool(self.args.upload_planner_weights) and locked_name != "fallback_v1_ep2":
            for fn in FALLBACK_PLANNER_FILES:
                fp = locked_ckpt / fn
                if fp.is_file() and fn not in ("COMPLETED.json", "config.json"):
                    uploads.append((fp, f"checkpoints/planner_locked/{fn}"))
        s1_tail = _write_log_tail_snapshot(self.logs_dir / f"stage1_train_{locked_name}.log")
        if s1_tail is not None:
            uploads.append((s1_tail, f"logs/{s1_tail.name}"))
        self._save_and_report(
            f"Stage 1 LOCKED {locked_name}: total={locked_tot_c}/5000 avg_len={locked_avg_len:.4f}",
            extra_uploads=uploads,
        )
        self._log_wandb_summary(
            run_name="stage1_locked",
            group="pipeline_summary",
            metrics={
                "stage1/locked_avg_len": float(locked_avg_len),
                "stage1/locked_total_completed": int(locked_tot_c),
            },
            config={"locked_name": locked_name, "planner_weights_sha256": planner_weights_sha},
        )

    def _validate_stage2_artifacts_strict(
        self,
        exp_win: int,
        cur_s0_fp: str,
        locked_planner_sha: str,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], str]:
        planner_cache_dir = self.data_cache_dir / "planner_cache"
        stage2_dir = self.runs_dir / "stage2_ttok"
        tt_rep_p = stage2_dir / "ttok_eval_report.json"
        ttok_p = stage2_dir / "ttok_frozen.pt"
        pc_man_p = planner_cache_dir / "cache_manifest.json"
        ud_dir = stage2_dir / "uD_cache_calvin"
        ud_man_p = ud_dir / "uD_cache_manifest.json"
        ud_npy_p = ud_dir / "u_D.npy"
        for req_p in (pc_man_p, tt_rep_p, ud_man_p, ttok_p, ud_npy_p):
            if not req_p.is_file():
                raise FileNotFoundError(f"Expected Stage 2 asset missing: {req_p}")
        pc_doc = json.loads(pc_man_p.read_text(encoding="utf-8"))
        tr_doc = json.loads(tt_rep_p.read_text(encoding="utf-8"))
        ud_doc = json.loads(ud_man_p.read_text(encoding="utf-8"))
        _check_stage2_decode_contract(pc_doc, ud_doc, exp_win)
        pc_files_raw = pc_doc.get("file_sha256")
        req_pc_files = ("filled_mask.npy", "row_sig_u64.npy", "arg_bins6.npy", "g_D_hard.npy", "p_open.npy", "wte_weight.pt")
        if not isinstance(pc_files_raw, dict):
            raise ValueError(f"planner_cache manifest missing file_sha256 map: {pc_man_p}")
        pc_verified_shas: Dict[str, str] = {}
        fast_cache = os.environ.get("ACTIONSKETCH_FAST_VERIFY", "1") == "1"
        for req_fn in req_pc_files:
            exp_fsha = pc_files_raw.get(req_fn)
            fp_pc = planner_cache_dir / req_fn
            if (not _is_valid_sha256(exp_fsha)) or (not fp_pc.is_file()):
                raise ValueError(f"planner_cache missing/invalid file or SHA entry for {req_fn}: {fp_pc}")
            size = fp_pc.stat().st_size
            recorded_size = pc_doc.get("file_sizes", {}).get(req_fn)
            if size <= 0 or (recorded_size is not None and recorded_size != size):
                raise ValueError(f"Invalid planner cache size for {req_fn}")
            actual_fsha = str(exp_fsha) if fast_cache and (recorded_size == size or size >= 64 << 20) else sha256_file(fp_pc)
            if actual_fsha != str(exp_fsha):
                raise ValueError(f"planner_cache payload SHA mismatch for {req_fn}: {actual_fsha} != {exp_fsha}")
            pc_verified_shas[req_fn] = actual_fsha
        for extra_fn, extra_sha in sorted(pc_files_raw.items()):
            if extra_fn in pc_verified_shas:
                continue
            fp_ex = planner_cache_dir / str(extra_fn)
            if (not _is_valid_sha256(extra_sha)) or (not fp_ex.is_file()) or sha256_file(fp_ex) != str(extra_sha):
                raise ValueError(f"planner_cache extra payload SHA mismatch for {extra_fn}: {fp_ex}")
            pc_verified_shas[str(extra_fn)] = str(extra_sha)
        if pc_verified_shas["row_sig_u64.npy"] != str(pc_doc["row_sig_sha256"]):
            raise ValueError("planner_cache row_sig_u64.npy actual SHA disagrees with manifest row_sig_sha256!")
        pc_fm = pc_doc.get("frontend_manifest")
        ud_fm = ud_doc.get("frontend_manifest")
        if (not isinstance(pc_fm, dict)) or (not isinstance(ud_fm, dict)) or pc_fm != ud_fm:
            raise ValueError("frontend_manifest missing or mismatch between planner_cache and uD_cache!")
        p_ck_m = pc_fm.get("planner_ckpt")
        p_weights_list = p_ck_m.get("weights") if isinstance(p_ck_m, dict) else None
        pc_planner_w_sha = ""
        if isinstance(p_weights_list, list):
            for wf_item in p_weights_list:
                if isinstance(wf_item, dict) and wf_item.get("name") == "model.safetensors":
                    pc_planner_w_sha = str(wf_item.get("sha256", ""))
                    break
        if (not _is_valid_sha256(pc_planner_w_sha)) or (locked_planner_sha and pc_planner_w_sha != str(locked_planner_sha)):
            raise ValueError(
                f"planner_cache frontend_manifest planner model.safetensors SHA ({pc_planner_w_sha!r}) disagrees with locked Stage 1 Planner ({locked_planner_sha!r})!"
            )
        ud_etok_sha = ud_doc.get("e_tok_sha256")
        ud_ttok_w_sha = ud_doc.get("ttok_weights_sha256")
        if (not _is_valid_sha256(ud_etok_sha)) or (not _is_valid_sha256(ud_ttok_w_sha)):
            raise ValueError("uD_cache_manifest missing valid e_tok_sha256 or ttok_weights_sha256!")
        tr_etok_sha = tr_doc.get("e_tok_sha256")
        tr_ttok_w_sha = tr_doc.get("weights_sha256")
        if _is_valid_sha256(tr_etok_sha) and _is_valid_sha256(tr_ttok_w_sha):
            if str(tr_etok_sha) != str(ud_etok_sha):
                raise ValueError("e_tok_sha256 mismatch between ttok_eval_report and uD_cache!")
            if str(tr_ttok_w_sha) != str(ud_ttok_w_sha):
                raise ValueError("ttok_weights_sha256 mismatch between ttok_eval_report and uD_cache!")
        else:
            import torch

            ttok_hdr = torch.load(str(ttok_p), map_location="cpu", weights_only=False)
            if (not isinstance(ttok_hdr, dict)) or str(ttok_hdr.get("e_tok_sha256", "")) != str(ud_etok_sha):
                raise ValueError("e_tok_sha256 mismatch between ttok_frozen.pt and uD_cache!")
            if str(ttok_hdr.get("weights_sha256", "")) != str(ud_ttok_w_sha):
                raise ValueError("ttok_weights_sha256 mismatch between ttok_frozen.pt and uD_cache!")
        exp_ttok_sha = tr_doc.get("ttok_file_sha256")
        if (not _is_valid_sha256(exp_ttok_sha)) or sha256_file(ttok_p) != exp_ttok_sha:
            raise ValueError("ttok_frozen.pt SHA-256 missing or disagrees with ttok_eval_report.json!")
        if list(tr_doc.get("kernels") or []) != [4]:
            raise ValueError(f"ttok_eval_report kernels={tr_doc.get('kernels')!r} != [4]")
        if int(tr_doc.get("eval_windows", -1)) != exp_win or tr_doc.get("eval_is_full_population") is not True:
            raise ValueError(f"ttok_eval_report non-full eval_windows={tr_doc.get('eval_windows')!r} != {exp_win}")
        if tr_doc.get("eval_scope") != "full_100pct_all_windows":
            raise ValueError(f"ttok_eval_report eval_scope={tr_doc.get('eval_scope')!r} != 'full_100pct_all_windows'")
        t_con = tr_doc.get("ttok_train_contract") or {}
        if (
            int(t_con.get("force_ttok_k", -1)) != 4
            or list(t_con.get("kernels") or []) != [4]
            or int(t_con.get("eval_windows", -1)) != exp_win
            or t_con.get("eval_scope") != "full_100pct_all_windows"
            or t_con.get("train_scope") != "full_100pct_unique_frames_t0_union_t10"
            or int(t_con.get("epochs", -1)) != 3
            or t_con.get("compile_dino") is not False
            or t_con.get("deterministic") is not True
            or abs(float(t_con.get("lr", -1.0)) - 3e-3) > 1e-9
            or int(t_con.get("seed", -1)) != 2026
        ):
            raise ValueError(f"ttok_train_contract full-evaluation/training mismatch: {t_con!r}")
        bpg_c = int(t_con.get("batch_per_gpu", -1))
        ws_c = int(t_con.get("world_size", -1))
        if (not bool(self.args.allow_non_8gpu)) and (ws_c not in (8, 16) or bpg_c <= 0 or (bpg_c * ws_c) != 512):
            raise ValueError(f"ttok_train_contract official world_size/batch mismatch: {bpg_c}*{ws_c} (expected 8x64 or 16x32)")
        sel_k = int(tr_doc.get("winner_num_kernels", -1))
        if sel_k != 4:
            raise ValueError(f"Unexpected winner_num_kernels={sel_k} != 4 in {tt_rep_p}")
        for k_c in (4,):
            if (f"k{k_c}_dyn20_mean_r2_exact" not in tr_doc) or (f"k{k_c}_dyn20_mean_r2" not in tr_doc):
                raise ValueError(f"ttok_eval_report missing R2 field(s) for K={k_c}!")
            kr2 = float(tr_doc[f"k{k_c}_dyn20_mean_r2_exact"])
            kr2_r = float(tr_doc[f"k{k_c}_dyn20_mean_r2"])
            kar2 = float(tr_doc[f"k{k_c}_mean_r2"])
            if not (math.isfinite(kr2) and math.isfinite(kr2_r) and math.isfinite(kar2)):
                raise ValueError(f"Non-finite T_tok R2 for K={k_c} in {tt_rep_p}")
        fas_d = pc_doc.get("full_action_stats") or {}
        if fas_d.get("scope") != "full_100pct" or int(fas_d.get("n_windows", -1)) != exp_win:
            raise ValueError(f"full_action_stats contract mismatch: scope={fas_d.get('scope')} n={fas_d.get('n_windows')} != {exp_win}")
        s_a_unc_d = [float(x) for x in fas_d.get("s_a_unclipped_full", [])]
        sig_a_unc_d = [float(x) for x in fas_d.get("sigma_a_unclipped_full", [])]
        if (
            len(s_a_unc_d) != 6
            or len(sig_a_unc_d) != 6
            or any((not math.isfinite(x)) or x <= 0.0 for x in (*s_a_unc_d, *sig_a_unc_d))
        ):
            raise ValueError(f"full_action_stats missing valid unclipped fields: s_a={s_a_unc_d}, sigma_a_unc={sig_a_unc_d}")
        snr_unc_d = float(sum(s / sig for s, sig in zip(s_a_unc_d, sig_a_unc_d)) / 6.0)
        if (not math.isfinite(snr_unc_d)) or snr_unc_d <= 0.0:
            raise ValueError(f"Non-finite/non-positive unclipped snr_ref in Stage 2: {snr_unc_d}")
        emp_d = ud_doc.get("empirical_full") or {}
        if emp_d.get("scope") != "full_100pct" or emp_d.get("is_full_population") is not True:
            raise ValueError(f"empirical_full scope/population mismatch: {emp_d!r}")
        if int(emp_d.get("n_windows", -1)) != exp_win:
            raise ValueError(f"empirical_full n_windows={emp_d.get('n_windows')} != expected 100%-FULL {exp_win}")
        exp_ud_sha = ud_doc.get("u_D_sha256")
        fast_ud = fast_cache and ud_npy_p.stat().st_size >= 64 << 20
        if fast_ud:
            import numpy as np

            array = np.load(ud_npy_p, mmap_mode="r")
            if (array.dtype != np.float32 or array.shape != (exp_win, 256, 32)
                    or ud_npy_p.stat().st_size != array.offset + array.nbytes):
                raise ValueError("Invalid u_D cache shape, dtype or size")
        if (
            ud_doc.get("uD_parity_verified") is not True
            or (not _is_valid_sha256(exp_ud_sha))
            or ud_npy_p.stat().st_size <= 0
            or (not fast_ud and sha256_file(ud_npy_p) != str(exp_ud_sha))
            or ("uD_parity_b1_max_abs_diff" not in ud_doc)
            or (not math.isfinite(float(ud_doc["uD_parity_b1_max_abs_diff"])))
            or float(ud_doc["uD_parity_b1_max_abs_diff"]) > 5e-2
        ):
            raise ValueError(f"uD_cache_manifest parity/SHA verification failed: {ud_man_p}")
        fp_val = _canon_hash(
            {
                "stage0_fingerprint": cur_s0_fp,
                "planner_weights_sha256": locked_planner_sha,
                "planner_cache_manifest_sha256": sha256_file(pc_man_p),
                "planner_cache_files_sha256": pc_verified_shas,
                "ttok_eval_report_sha256": sha256_file(tt_rep_p),
                "ttok_file_sha256": str(exp_ttok_sha),
                "uD_manifest_sha256": sha256_file(ud_man_p),
                "u_D_sha256": str(exp_ud_sha),
            }
        )
        return pc_doc, tr_doc, ud_doc, fp_val

    def run_stage2(self) -> None:
        self.state["current_stage"] = "stage2"
        planner_cache_dir = self.data_cache_dir / "planner_cache"
        stage2_dir = self.runs_dir / "stage2_ttok"
        tt_rep_p = stage2_dir / "ttok_eval_report.json"
        ttok_p = stage2_dir / "ttok_frozen.pt"
        pc_man_p = planner_cache_dir / "cache_manifest.json"
        ud_dir = stage2_dir / "uD_cache_calvin"
        ud_man_p = ud_dir / "uD_cache_manifest.json"

        cur_s0_fp = str(self.state["stage0"].get("stage0_fingerprint", ""))
        locked_planner_str = str(self.state["stage1"].get("locked_planner_ckpt", ""))
        locked_planner_sha = str(self.state["stage1"].get("locked_planner_weights_sha256", ""))
        if not locked_planner_sha and Path(locked_planner_str).is_dir():
            locked_planner_sha = _read_planner_export_weights_sha(Path(locked_planner_str))

        upstream_changed = (
            (self.state["stage2"].get("upstream_planner_weights_sha256") not in (None, "", locked_planner_sha))
            or (self.state["stage2"].get("upstream_stage0_fp") not in (None, "", cur_s0_fp))
        )
        if upstream_changed:
            if getattr(self.args, "eval_deferred", False):
                raise RuntimeError("Deferred evaluation refuses to archive Stage 2 after upstream drift")
            print("[Stage 2] Upstream Planner/Stage0 changed -> archiving stale Stage 2 caches.", flush=True)
            _archive_path_safe(planner_cache_dir, self.archive_dir, "stale_planner_cache")
            _archive_path_safe(stage2_dir, self.archive_dir, "stale_stage2_ttok")
            self.state["stage2"] = {"done": False}

        exp_win = int(self.state["stage0"]["n_total_windows"])
        if (
            self.state["stage2"].get("done")
            and self.state["stage2"].get("upstream_planner_weights_sha256") == locked_planner_sha
            and self.state["stage2"].get("upstream_stage0_fp") == cur_s0_fp
        ):
            try:
                pc_doc_c, _, _, live_fp_c = self._validate_stage2_artifacts_strict(exp_win, cur_s0_fp, locked_planner_sha)
                if live_fp_c == self.state["stage2"].get("stage2_fingerprint"):
                    if not (
                        isinstance(self.state["stage2"].get("snr_ref_unclipped_full"), (int, float))
                        and math.isfinite(float(self.state["stage2"]["snr_ref_unclipped_full"]))
                        and float(self.state["stage2"]["snr_ref_unclipped_full"]) > 0.0
                    ):
                        fas_c = pc_doc_c["full_action_stats"]
                        self.state["stage2"]["snr_ref_unclipped_full"] = float(fas_c["snr_ref_unclipped_full"])
                        self._write_state_if_unfrozen()
                    print("[Stage 2] Cache contracts matched, skipping.", flush=True)
                    return
            except Exception as exc:
                print(
                    f"[Stage 2 WARN] Cached Stage 2 validation failed ({type(exc).__name__}: {exc}).",
                    flush=True,
                )
                if bool(getattr(self.args, "eval_deferred", False)):
                    raise RuntimeError(
                        "Deferred eval cannot rebuild Stage 2 caches; copy complete planner_cache and runs/stage2_ttok/uD_cache_calvin (including u_D.npy) from the training run."
                    ) from exc

        if bool(getattr(self.args, "eval_deferred", False)):
            raise RuntimeError(
                "Deferred eval requires verified Stage 2 caches from training (planner_cache and runs/stage2_ttok/uD_cache_calvin)."
            )

        locked_planner = Path(locked_planner_str).resolve(strict=True)
        n_loc = len(self.allowed_all_gpus)
        if 512 % n_loc == 0:
            s2_nproc = n_loc
            ttok_bpg = 512 // n_loc
            s2_gpus = self.allowed_all_gpus
        else:
            s2_nproc = int(self.slot_size)
            ttok_bpg = max(1, 512 // s2_nproc)
            s2_gpus = self.gpu_slots[0]
        self._run_monitored(
            self._torchrun_cmd(
                [
                    "scripts/build_planner_cache.py",
                    "--out-dir", str(planner_cache_dir),
                    "--planner-checkpoint", str(locked_planner),
                    "--dino-dir", str(self.repo_dir / "models" / "dinov3"),
                    "--calvin-stats-path", str(self.repo_dir / "data" / "calvin" / "CALVIN_ABC.json"),
                    "--holdout-json-path", "",
                    "--batch-size", "64",
                    "--deterministic",
                ],
                master_port=29621,
                nproc=s2_nproc,
            ),
            cwd=self.repo_dir,
            log_path=self.logs_dir / "stage2_build_planner_cache.log",
            env=self._base_env(gpu_slot=s2_gpus, slot_idx=0, cache_tag_extra="s2_pc"),
            stage_label="stage2_build_planner_cache",
            stall_timeout_s=5400.0,
        )

        self._run_monitored(
            self._torchrun_cmd(
                [
                    "scripts/prepare_ttok_cache.py",
                    "--out-dir", str(stage2_dir),
                    "--ref-cache-dir", str(planner_cache_dir),
                    "--planner-checkpoint", str(locked_planner),
                    "--dino-dir", str(self.repo_dir / "models" / "dinov3"),
                    "--calvin-stats-path", str(self.repo_dir / "data" / "calvin" / "CALVIN_ABC.json"),
                    "--holdout-json-path", "",
                    "--ttok-kernels", "4",
                    "--force-ttok-k", "4",
                    "--eval-windows", "0",
                    "--ttok-epochs", "3",
                    "--ttok-batch", str(ttok_bpg),
                    "--uD-batch", "64",
                    "--no-compile",
                ],
                master_port=29622,
                nproc=s2_nproc,
            ),
            cwd=self.repo_dir,
            log_path=self.logs_dir / "stage2_prepare_ttok_cache.log",
            env=self._base_env(gpu_slot=s2_gpus, slot_idx=0, cache_tag_extra="s2_ttok"),
            stage_label="stage2_prepare_ttok_cache",
            stall_timeout_s=5400.0,
        )

        pc_man, tt_rep, ud_man, stage2_fp = self._validate_stage2_artifacts_strict(exp_win, cur_s0_fp, locked_planner_sha)
        selected_k = int(tt_rep["winner_num_kernels"])
        selected_r2 = float(tt_rep[f"k{selected_k}_dyn20_mean_r2"])
        selected_all_r2 = float(tt_rep[f"k{selected_k}_mean_r2"])
        exp_ttok_sha = str(tt_rep["ttok_file_sha256"])

        fas = pc_man["full_action_stats"]
        emp = ud_man["empirical_full"]
        sigma_f_full = float(emp["recommended_sigma_F_half_rms"])
        snr_ref_full = float(fas["snr_ref_unclipped_full"])
        sigma_a_full = [float(x) for x in fas["sigma_a_unclipped_full"]]
        if (not math.isfinite(sigma_f_full)) or sigma_f_full <= 0.0 or (not math.isfinite(snr_ref_full)) or snr_ref_full <= 0.0:
            raise ValueError(f"Non-finite/non-positive Stage 2 calibration: sigma_F={sigma_f_full}, snr_ref={snr_ref_full}")
        if len(sigma_a_full) != 6 or any((not math.isfinite(x)) or x <= 0.0 for x in sigma_a_full):
            raise ValueError(f"Invalid Stage 2 sigma_a_unclipped_full: {sigma_a_full}")

        self.state["stage2"] = {
            "done": True,
            "upstream_stage0_fp": cur_s0_fp,
            "upstream_planner_ckpt": str(locked_planner),
            "upstream_planner_weights_sha256": locked_planner_sha,
            "stage2_fingerprint": stage2_fp,
            "planner_cache_dir": str(planner_cache_dir),
            "stage1_assets_dir": str(stage2_dir),
            "ttok_path": str(ttok_p),
            "ttok_file_sha256": str(exp_ttok_sha),
            "selected_k": selected_k,
            "selected_r2": round(selected_r2, 6),
            "selected_all_r2": round(selected_all_r2, 6),
            "sigma_f_full": sigma_f_full,
            "snr_ref_unclipped_full": snr_ref_full,
            "sigma_a_unclipped_full": sigma_a_full,
        }
        s2_uploads: List[Tuple[Path, str]] = [
            (pc_man_p, "stage2/planner_cache_manifest.json"),
            (tt_rep_p, "stage2/ttok_eval_report.json"),
            (ud_man_p, "stage2/uD_cache_manifest.json"),
            (ttok_p, "checkpoints/stage2_ttok/ttok_frozen.pt"),
        ]
        for ln in ("stage2_build_planner_cache.log", "stage2_prepare_ttok_cache.log"):
            tp = _write_log_tail_snapshot(self.logs_dir / ln)
            if tp is not None:
                s2_uploads.append((tp, f"logs/{tp.name}"))
        self._save_and_report(
            f"Stage 2 complete: K={selected_k} dyn20_R2={selected_r2:.4f} "
            f"sigma_F={sigma_f_full:.6f} snr_ref={snr_ref_full:.6f} fp={stage2_fp[:12]}",
            extra_uploads=s2_uploads,
        )
        self._log_wandb_summary(
            run_name="stage2_complete",
            group="pipeline_summary",
            metrics={
                "stage2/selected_k": int(selected_k),
                "stage2/dyn20_r2": float(selected_r2),
                "stage2/all_r2": float(selected_all_r2),
                "stage2/sigma_f_full": float(sigma_f_full),
                "stage2/snr_ref_unclipped_full": float(snr_ref_full),
            },
            config={"stage2_fingerprint": stage2_fp, "ttok_file_sha256": str(exp_ttok_sha)},
        )

    def _af_eval_expected_identity(
        self,
        *,
        af_ckpt: Path,
        seed: int,
        refine_p0: int,
        refine_p5: int,
        res_alpha_p0: float,
        res_alpha_p5: float,
        noise_scale_f: float,
        noise_scale_a_p0: float,
        noise_scale_a_p5: float,
        gripper_ckpt: Optional[Path] = None,
        gripper_dp_only: bool = False,
        gripper_dp_margin: float = 0.5,
        gripper_tau_g: float = 4.0,
        expected_af_file_sha: Optional[str] = None,
    ) -> Dict[str, Any]:
        af_file_sha = (
            str(expected_af_file_sha)
            if expected_af_file_sha
            else (sha256_file(af_ckpt) if af_ckpt.is_file() else "")
        )
        grip_file_sha = sha256_file(gripper_ckpt) if (gripper_ckpt is not None and gripper_ckpt.is_file()) else ""
        eval_src_sha = ""
        if (self.repo_dir / "scripts" / "eval_calvin.py").is_file() and (self.repo_dir / "actionsketch" / "schema.py").is_file():
            if str(self.repo_dir) not in sys.path:
                sys.path.insert(0, str(self.repo_dir))
            from actionsketch.schema import compute_eval_source_files_sha256_v8

            eval_src_sha = compute_eval_source_files_sha256_v8(self.repo_dir / "scripts")
        return {
            "kind": "af",
            "seed": int(seed),
            "seed_derivation_version": "bijective63_v2",
            "af_ckpt": str(af_ckpt.resolve()),
            "checkpoint_file_sha256": af_file_sha,
            "eval_source_files_sha256": eval_src_sha,
            "ode_grid": "k4_front",
            "ode_solver": "euler",
            "antithetic_samples": 1,
            "antithetic_weight": 0.5,
            "action_lambda_override": None,
            "sdpa_backend_eval": "math",
            "compile_ode": False,
            "compile_dino": False,
            "compile_planner": False,
            "stale_vision": False,
            "freeze_future_ode": False,
            "disable_action_live_kv": False,
            "disable_action_future_read": False,
            "soft_gate_mode": "off",
            "refine_p0": bool(refine_p0),
            "refine_p5": bool(refine_p5),
            "res_alpha_p0": float(res_alpha_p0),
            "res_alpha_p5": float(res_alpha_p5),
            "noise_scale_f": float(noise_scale_f),
            "noise_scale_a_p0": float(noise_scale_a_p0),
            "noise_scale_a_p5": float(noise_scale_a_p5),
            "gripper_dp_only": bool(gripper_dp_only),
            "gripper_phase_mode": ("p0_p5" if (gripper_ckpt is not None or bool(gripper_dp_only)) else "p5_only"),
            "gripper_ckpt": (str(gripper_ckpt.resolve()) if gripper_ckpt is not None else ""),
            "gripper_file_sha256": grip_file_sha,
            "gripper_dp_margin": float(gripper_dp_margin),
            "gripper_tau_g": float(gripper_tau_g),
        }

    def _build_af_eval_job(
        self,
        *,
        job_id: str,
        af_ckpt: Path,
        eval_dir: Path,
        seed: int,
        stage_subdir: str,
        tag: str,
        refine_p0: int,
        refine_p5: int,
        res_alpha_p0: float,
        res_alpha_p5: float,
        noise_scale_f: float,
        noise_scale_a_p0: float,
        noise_scale_a_p5: float,
        gripper_ckpt: Optional[Path] = None,
        gripper_dp_only: bool = False,
        gripper_dp_margin: float = 0.5,
        gripper_tau_g: float = 4.0,
        compare_to: Optional[Sequence[Optional[Path]]] = None,
        priority: int = 50,
    ) -> Dict[str, Any]:
        locked_planner = Path(self.state["stage1"]["locked_planner_ckpt"]).resolve(strict=True)
        ttok_path = Path(self.state["stage2"]["ttok_path"]).resolve(strict=True)
        cmd = [
            self.python_exe, "scripts/eval_calvin.py",
            "--checkpoint", str(af_ckpt),
            "--ttok-path", str(ttok_path),
            "--ode-grid", "k4_front",
            "--ode-solver", "euler",
            "--refine-p0", str(int(refine_p0)),
            "--refine-p5", str(int(refine_p5)),
            "--res-alpha", "1.0",
            "--res-alpha-p0", f"{float(res_alpha_p0):g}",
            "--res-alpha-p5", f"{float(res_alpha_p5):g}",
            "--noise-scale-f", f"{float(noise_scale_f):g}",
            "--noise-scale-a", "1.0",
            "--noise-scale-a-p0", f"{float(noise_scale_a_p0):g}",
            "--noise-scale-a-p5", f"{float(noise_scale_a_p5):g}",
            "--action-step-fp64",
            "--record-physics",
            "--save-fail-keyframes",
            "--num-chains", "1000",
            "--num-workers", str(int(self.slot_size)),
            "--seed", str(int(seed)),
            "--sequences-json", str(self.repo_dir / "data" / "calvin" / "sequences_original1000.json"),
            "--planner-checkpoint", str(locked_planner),
            "--dino-dir", str(self.repo_dir / "models" / "dinov3"),
            "--magvit-dir", str(self.repo_dir / "checkpoints" / "magvitv2"),
            "--tokenizer-dir", str(self.repo_dir / "checkpoints" / "MMaDA-8B-Base"),
            "--calvin-stats-path", str(self.repo_dir / "data" / "calvin" / "CALVIN_ABC.json"),
            "--holdout-json-path", "",
            "--calvin-env-dir", str(self.repo_dir / "third_party" / "calvin" / "calvin_env"),
            "--calvin-models-dir", str(self.repo_dir / "third_party" / "calvin" / "calvin_models"),
            "--calvin-data-dir", str(self.repo_dir / "data" / "calvin" / "validation"),
            "--output", str(eval_dir),
        ]
        if gripper_ckpt is not None:
            cmd += [
                "--gripper-checkpoint", str(gripper_ckpt),
                "--gripper-decode-mode", "dp",
                "--gripper-dp-margin", f"{float(gripper_dp_margin):g}",
                "--gripper-tau-g", f"{float(gripper_tau_g):g}",
            ]
        elif gripper_dp_only:
            cmd += [
                "--gripper-dp-only",
                "--gripper-decode-mode", "dp",
                "--gripper-dp-margin", f"{float(gripper_dp_margin):g}",
                "--gripper-tau-g", f"{float(gripper_tau_g):g}",
            ]
        if compare_to:
            valid_refs = [str(p) for p in compare_to if p is not None and (p / "SIM_SUMMARY.json").is_file()]
            if valid_refs:
                cmd += ["--compare-to", *valid_refs]
        return {
            "job_id": job_id,
            "priority": int(priority),
            "kind": "cmd",
            "cmd": cmd,
            "cwd": str(self.repo_dir),
            "log_rel": f"logs/{stage_subdir.replace('/', '_')}_eval_{tag}_s{seed}.log",
            "stage_label": f"{stage_subdir}_eval_{tag}_s{seed}",
            "stall_timeout_s": 2400.0,
            "retries": 2,
            "cleanup_eval_dir": str(eval_dir),
        }

    def _finalize_af_eval(
        self,
        *,
        eval_dir: Path,
        seed: int,
        stage_subdir: str,
        tag: str,
        exp_id: Dict[str, Any],
        reused: bool,
    ) -> Tuple[float, int, Dict[str, Any], List[Tuple[Path, str]], Dict[str, Any]]:
        exp_seq_sha = self._canonical_sequences_sha()
        sum_p = eval_dir / "SIM_SUMMARY.json"
        summary = json.loads(sum_p.read_text(encoding="utf-8"))
        avg_len, tot_c = _validate_eval_summary_1000(
            summary,
            f"{stage_subdir}_{tag}_s{seed}",
            eval_dir=eval_dir,
            expected_sequences_sha=exp_seq_sha,
            expected_identity=exp_id,
        )
        fail_json, kf_tar, fail_meta = extract_failure_artifacts(eval_dir)
        uploads: List[Tuple[Path, str]] = [(sum_p, f"{stage_subdir}/{tag}/s{seed}/SIM_SUMMARY.json")]
        if fail_json is not None:
            uploads.append((fail_json, f"{stage_subdir}/{tag}/s{seed}/failed_chains_trajectories.json"))
        if kf_tar is not None:
            uploads.append((kf_tar, f"{stage_subdir}/{tag}/s{seed}/fail_keyframes.tar.gz"))
        if reused and self.sync.enabled:
            cur_target = self._delivery_target()
            um = self.state.get("uploaded_manifest", {})
            if all(
                isinstance(um.get(rp_u), dict)
                and um[rp_u].get("target") == cur_target
                and lp_u.is_file()
                and um[rp_u].get("sha256") == sha256_file(lp_u)
                for lp_u, rp_u in uploads
            ):
                uploads = []
        return avg_len, tot_c, summary, uploads, fail_meta

    def _eval_af_batch_parallel(
        self,
        reqs: Sequence[Dict[str, Any]],
        *,
        batch_label: str,
        on_req_done: Optional[Any] = None,
    ) -> Dict[str, Tuple[float, int, Dict[str, Any], List[Tuple[Path, str]], Dict[str, Any]]]:
        if not reqs:
            return {}
        exp_seq_sha = self._canonical_sequences_sha()
        out: Dict[str, Tuple[float, int, Dict[str, Any], List[Tuple[Path, str]], Dict[str, Any]]] = {}
        req_by_jid: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        jobs_to_run: List[Dict[str, Any]] = []

        for r in reqs:
            rk = str(r["key"])
            ev_d = Path(r["eval_dir"])
            exp_id = self._af_eval_expected_identity(
                af_ckpt=Path(r["af_ckpt"]),
                seed=int(r["seed"]),
                refine_p0=int(r["refine_p0"]),
                refine_p5=int(r["refine_p5"]),
                res_alpha_p0=float(r["res_alpha_p0"]),
                res_alpha_p5=float(r["res_alpha_p5"]),
                noise_scale_f=float(r["noise_scale_f"]),
                noise_scale_a_p0=float(r["noise_scale_a_p0"]),
                noise_scale_a_p5=float(r["noise_scale_a_p5"]),
                gripper_ckpt=r.get("gripper_ckpt"),
                gripper_dp_only=bool(r.get("gripper_dp_only", False)),
                gripper_dp_margin=float(r.get("gripper_dp_margin", 0.5)),
                gripper_tau_g=float(r.get("gripper_tau_g", 4.0)),
            )
            sum_p = ev_d / "SIM_SUMMARY.json"
            reused = False
            if sum_p.is_file():
                try:
                    _validate_eval_summary_1000(
                        json.loads(sum_p.read_text(encoding="utf-8")),
                        f"{r['stage_subdir']}_{r['tag']}_s{r['seed']}",
                        eval_dir=ev_d,
                        expected_sequences_sha=exp_seq_sha,
                        expected_identity=exp_id,
                    )
                    reused = True
                    print(f"[EVAL REUSE] Verified {ev_d} ({r['stage_subdir']}/{r['tag']} s={r['seed']})", flush=True)
                except Exception as exc:
                    print(f"[EVAL STALE] Existing {ev_d} failed identity/integrity check ({exc}); archiving.", flush=True)
                    _archive_path_safe(ev_d, self.archive_dir, f"stale_{r['tag']}_s{r['seed']}")
            if reused:
                fin = self._finalize_af_eval(
                    eval_dir=ev_d,
                    seed=int(r["seed"]),
                    stage_subdir=str(r["stage_subdir"]),
                    tag=str(r["tag"]),
                    exp_id=exp_id,
                    reused=True,
                )
                out[rk] = fin
                if on_req_done is not None:
                    on_req_done(rk, r, fin)
            else:
                raw_jid = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{batch_label}_{rk}")
                if len(raw_jid) > 84:
                    jid = f"{raw_jid[:75]}_{hashlib.sha256(raw_jid.encode('utf-8')).hexdigest()[:8]}"
                else:
                    jid = raw_jid
                if jid in req_by_jid:
                    raise ValueError(f"Duplicate batch eval job_id collision: {jid}")
                job = self._build_af_eval_job(
                    job_id=jid,
                    af_ckpt=Path(r["af_ckpt"]),
                    eval_dir=ev_d,
                    seed=int(r["seed"]),
                    stage_subdir=str(r["stage_subdir"]),
                    tag=str(r["tag"]),
                    refine_p0=int(r["refine_p0"]),
                    refine_p5=int(r["refine_p5"]),
                    res_alpha_p0=float(r["res_alpha_p0"]),
                    res_alpha_p5=float(r["res_alpha_p5"]),
                    noise_scale_f=float(r["noise_scale_f"]),
                    noise_scale_a_p0=float(r["noise_scale_a_p0"]),
                    noise_scale_a_p5=float(r["noise_scale_a_p5"]),
                    gripper_ckpt=r.get("gripper_ckpt"),
                    gripper_dp_only=bool(r.get("gripper_dp_only", False)),
                    gripper_dp_margin=float(r.get("gripper_dp_margin", 0.5)),
                    gripper_tau_g=float(r.get("gripper_tau_g", 4.0)),
                    compare_to=r.get("compare_to"),
                    priority=int(r.get("priority", 50)),
                )
                req_by_jid[jid] = (r, exp_id)
                jobs_to_run.append(job)

        def _on_done(jid: str, _res: Dict[str, Any], _enq: Any) -> None:
            r, exp_id = req_by_jid[jid]
            rk = str(r["key"])
            fin = self._finalize_af_eval(
                eval_dir=Path(r["eval_dir"]),
                seed=int(r["seed"]),
                stage_subdir=str(r["stage_subdir"]),
                tag=str(r["tag"]),
                exp_id=exp_id,
                reused=False,
            )
            out[rk] = fin
            if on_req_done is not None:
                on_req_done(rk, r, fin)

        if jobs_to_run:
            self._dispatch_parallel_jobs(jobs_to_run, on_job_done=_on_done, batch_label=batch_label)
        return out

    def _eval_af_single_seed(
        self,
        *,
        af_ckpt: Path,
        eval_dir: Path,
        seed: int,
        stage_subdir: str,
        tag: str,
        refine_p0: int,
        refine_p5: int,
        res_alpha_p0: float,
        res_alpha_p5: float,
        noise_scale_f: float,
        noise_scale_a_p0: float,
        noise_scale_a_p5: float,
        gripper_ckpt: Optional[Path] = None,
        gripper_dp_only: bool = False,
        gripper_dp_margin: float = 0.5,
        gripper_tau_g: float = 4.0,
        compare_to: Optional[Sequence[Optional[Path]]] = None,
        report: bool = True,
    ) -> Tuple[float, int, Dict[str, Any]]:
        res_map = self._eval_af_batch_parallel(
            [
                {
                    "key": f"{tag}_s{seed}",
                    "af_ckpt": af_ckpt,
                    "eval_dir": eval_dir,
                    "seed": seed,
                    "stage_subdir": stage_subdir,
                    "tag": tag,
                    "refine_p0": refine_p0,
                    "refine_p5": refine_p5,
                    "res_alpha_p0": res_alpha_p0,
                    "res_alpha_p5": res_alpha_p5,
                    "noise_scale_f": noise_scale_f,
                    "noise_scale_a_p0": noise_scale_a_p0,
                    "noise_scale_a_p5": noise_scale_a_p5,
                    "gripper_ckpt": gripper_ckpt,
                    "gripper_dp_only": gripper_dp_only,
                    "gripper_dp_margin": gripper_dp_margin,
                    "gripper_tau_g": gripper_tau_g,
                    "compare_to": compare_to,
                }
            ],
            batch_label=f"{stage_subdir.replace('/', '_')}_{tag}",
        )
        avg_len, tot_c, summary, uploads, fail_meta = res_map[f"{tag}_s{seed}"]
        if not report:
            if self.sync.enabled:
                pend = self.state.setdefault("pending_uploads", [])
                for lp_u, rp_u in uploads:
                    if lp_u.is_file():
                        pend.append({"local": str(lp_u), "remote": str(rp_u), "sha256": sha256_file(lp_u)})
            return avg_len, tot_c, summary
        if uploads:
            self._save_and_report(
                f"{stage_subdir} {tag} s={seed}: total={tot_c}/5000 avg_len={avg_len:.4f} fails={fail_meta.get('num_failed_chains')}",
                extra_uploads=uploads,
            )
        return avg_len, tot_c, summary

    def _build_af_train_job(
        self,
        spec: Dict[str, Any],
        *,
        run_dir: Path,
        expected_final_step: int,
        master_port: int,
        priority: int,
    ) -> Dict[str, Any]:
        name = str(spec["name"])
        epochs = int(spec["epochs"])
        total_steps = int(spec["total_steps"])
        locked_planner = Path(self.state["stage1"]["locked_planner_ckpt"]).resolve(strict=True)
        stage2_dir = Path(self.state["stage2"]["stage1_assets_dir"]).resolve(strict=True)
        planner_cache_dir = Path(self.state["stage2"]["planner_cache_dir"]).resolve(strict=True)
        cmd_tail = [
            "scripts/train_af.py",
            "--stage1-dir", str(stage2_dir),
            "--ref-cache-dir", str(planner_cache_dir),
            "--planner-checkpoint", str(locked_planner),
            "--dino-dir", str(self.repo_dir / "models" / "dinov3"),
            "--calvin-stats-path", str(self.repo_dir / "data" / "calvin" / "CALVIN_ABC.json"),
            "--holdout-json-path", "",
            "--out-dir", str(run_dir),
            "--split", "full",
            "--route-mode", "route1_ttok",
            "--num-layers", "5",
            "--d-action", "512",
            "--ffn-future", "1280",
            "--ffn-action", "1536",
            "--action-target-mode", "aff6_unclipped",
            "--sigma-a-mode", str(spec.get("sigma_a_mode", "unclipped_full")),
            "--action-lambda-mode", "wide_u_pos_v87",
            "--action-lambda-min", f"{float(spec.get('action_lambda_min', 0.5)):g}",
            "--action-lambda-max", f"{float(spec.get('action_lambda_max', 1.0)):g}",
            "--action-lambda-full-prob", f"{float(spec.get('action_lambda_full_prob', 0.4)):g}",
            "--action-lambda-emb-mode", str(spec["action_lambda_emb_mode"]),
            "--future-lambda-cond", "1",
            "--single-tau-cond", "1",
            "--dual-horizon-10-5", "1",
            "--use-grip-uncertainty-2d", "1",
            "--use-future-intent-kv", "1",
            "--snr-diag-prob", f"{float(spec['snr_diag_prob']):g}",
            "--uniform-diag-prob", f"{float(spec['uniform_diag_prob']):g}",
            "--causal-offdiag-st", str(int(spec.get("causal_offdiag_st", 0))),
            "--snr-ref", "-1.0",
            "--sigma-f", "-1.0",
            "--action-loss-scale-mode", "two_sa_lambda_ref",
            "--p-pair0", "0.5",
            "--p-diag", f"{float(spec['p_diag']):g}",
            "--pad-static", str(int(spec.get("pad_static", 10))),
            "--pad-wrist", str(int(spec.get("pad_wrist", 4))),
            "--eef-cur-drop-prob", f"{float(spec['eef_cur_drop_prob']):g}",
            "--hist-drop-prob", f"{float(spec.get('hist_drop_prob', 0.15)):g}",
            "--m-d-drop-prob", f"{float(spec.get('m_d_drop_prob', 0.10)):g}",
            "--photometric-prob", f"{float(spec['photometric_prob']):g}",
            "--epochs", str(epochs),
            "--total-steps", str(total_steps),
            "--save-every", "3488",
            "--keep-last-ckpts", ("2" if bool(self.args.prune_af_intermediate) else "0"),
            "--batch-size", "16",
            "--lr", f"{float(spec['lr']):g}",
            "--min-lr", f"{float(spec['min_lr']):g}",
            "--warmup-steps", "1000",
            "--beta2", f"{float(spec['beta2']):g}",
            "--weight-decay", "0.01",
            "--grad-clip", f"{float(spec['grad_clip']):g}",
            "--ema-decay", "0.999",
            "--shared-continuous-tau", "0",
            "--dino-train-precision", "fp32",
            "--af-train-tf32", "0",
            "--deterministic-train", ("1" if bool(getattr(self.args, "af_deterministic_train", 1)) else "0"),
            "--sdpa-backend", ("math" if bool(getattr(self.args, "af_deterministic_train", 1)) else "default"),
            "--dino-compile-train", ("0" if bool(getattr(self.args, "af_deterministic_train", 1)) else "1"),
            "--fused-adamw", ("0" if bool(getattr(self.args, "af_deterministic_train", 1)) else "1"),
        ]
        latest = _find_latest_valid_af_ckpt(
            run_dir,
            max_step=expected_final_step,
            archive_root=self.archive_dir,
            expected_spec=spec,
            expected_world_size=int(self.slot_size),
            repo_dir=self.repo_dir,
            expected_det=bool(getattr(self.args, "af_deterministic_train", 1)),
        )
        if latest is not None:
            cmd_tail += ["--resume", str(latest[1])]
            print(f"[Stage 3 RESUME] Resuming {name} from verified step {latest[0]} -> {expected_final_step}", flush=True)
        return {
            "job_id": f"s3_train_{name}",
            "priority": int(priority),
            "kind": "torchrun",
            "nproc": int(self.slot_size),
            "base_port": int(master_port),
            "cmd": cmd_tail,
            "cwd": str(self.repo_dir),
            "log_rel": f"logs/stage3_train_{name}.log",
            "stage_label": f"stage3_train_{name}",
            "stall_timeout_s": 5400.0,
            "retries": 1,
            "reclaim_af_dir": str(run_dir),
            "reclaim_af_step": int(expected_final_step),
            "reclaim_af_spec": dict(spec),
        }

    def _run_stage3_candidates_batch(
        self,
        specs: Sequence[Dict[str, Any]],
        *,
        by_name: Dict[str, Dict[str, Any]],
        seen_spec_fps: set[str],
        port_base: int,
        batch_label: str,
    ) -> Dict[str, Dict[str, Any]]:
        n_total_win = int(self.state["stage0"]["n_total_windows"])
        steps_per_epoch = n_total_win // (16 * int(self.slot_size))
        catastrophic_subtasks = int(round(STAGE3_CATASTROPHIC_FLOOR_MEAN3 * 3000.0))
        planner_eval_dir = Path(self.state["stage1"]["locked_eval_dir"])
        exp_seq_sha = self._canonical_sequences_sha()
        is_eval_deferred = bool(getattr(self.args, "eval_deferred", False))

        pending_specs: List[Dict[str, Any]] = []
        deferred_meta_by_name: Dict[str, Tuple[int, int, Path, str]] = {}
        results_out: Dict[str, Dict[str, Any]] = {}
        det_flag = bool(getattr(self.args, "af_deterministic_train", 1))
        for sp in specs:
            cname = str(sp["name"])
            want_fp = _af_spec_fingerprint(sp, deterministic_train=det_flag)
            if is_eval_deferred and cname not in by_name:
                raise RuntimeError(f"Missing trained AF handoff for {cname}, cannot infer training topology")
            if cname in by_name:
                rec_c = by_name[cname]
                rec_ok = False
                live_ckpt_ok = False
                cand_ws = int(rec_c.get("train_world_size") or self.slot_size)
                exp_st_c = int(
                    rec_c.get("expected_final_step")
                    or (int(sp["total_steps"]) if int(sp["total_steps"]) > 0 else int(sp["epochs"]) * (n_total_win // (16 * cand_ws)))
                )
                if rec_c.get("spec_fp") == want_fp:
                    ck_p = Path(str(rec_c.get("ckpt_path", "")))
                    ck_sha = str(rec_c.get("ckpt_sha256", ""))
                    pruned_ok = bool(rec_c.get("ckpt_pruned_after_lock")) and (not ck_p.is_file()) and _is_valid_sha256(ck_sha)
                    live_ckpt_ok = (
                        ck_p.is_file()
                        and _is_valid_sha256(ck_sha)
                        and sha256_file(ck_p) == ck_sha
                        and _verify_af_ckpt_integrity(
                            ck_p,
                            expected_step=exp_st_c,
                            expected_spec=sp,
                            expected_world_size=cand_ws,
                            expected_total_steps=exp_st_c,
                            repo_dir=self.repo_dir,
                            expected_det=det_flag,
                            allow_source_migration=True,
                        )
                    )
                    if live_ckpt_ok or pruned_ok:
                        ed_map = rec_c.get("eval_dirs") or {}
                        all_ev_ok = True
                        live_scores_c: Dict[str, float] = {}
                        live_comps_c: Dict[str, int] = {}
                        for s_ev in SEEDS_3:
                            ev_dir_s = Path(str(ed_map.get(str(s_ev), "")))
                            sum_s = ev_dir_s / "SIM_SUMMARY.json"
                            if not sum_s.is_file():
                                all_ev_ok = False
                                break
                            try:
                                v_s, tc_s = _validate_eval_summary_1000(
                                    json.loads(sum_s.read_text(encoding="utf-8")),
                                    f"stage3/{cname}_reuse_s{s_ev}",
                                    eval_dir=ev_dir_s,
                                    expected_sequences_sha=exp_seq_sha,
                                    expected_identity=self._af_eval_expected_identity(
                                        af_ckpt=ck_p,
                                        seed=s_ev,
                                        refine_p0=1,
                                        refine_p5=1,
                                        res_alpha_p0=0.35,
                                        res_alpha_p5=1.0,
                                        noise_scale_f=1.0,
                                        noise_scale_a_p0=1.0,
                                        noise_scale_a_p5=1.0,
                                        expected_af_file_sha=ck_sha,
                                    ),
                                )
                                live_scores_c[str(s_ev)] = v_s
                                live_comps_c[str(s_ev)] = tc_s
                            except Exception:
                                all_ev_ok = False
                                break
                        if all_ev_ok:
                            live_tot_c = int(sum(live_comps_c.values()))
                            rec_c["seed_scores"] = live_scores_c
                            rec_c["seed_completed"] = live_comps_c
                            rec_c["total_completed_3seeds"] = live_tot_c
                            rec_c["mean3"] = round(live_tot_c / 3000.0, 4)
                            rec_c["passed_gate"] = live_tot_c >= catastrophic_subtasks
                            rec_c["train_world_size"] = cand_ws
                            rec_ok = True
                if rec_ok:
                    results_out[cname] = rec_c
                    continue
                if rec_c.get("ckpt_pruned_after_lock") and not Path(str(rec_c.get("ckpt_path", ""))).is_file():
                    raise RuntimeError(f"Restore the pruned checkpoint for {cname} before dual rescoring")
                if rec_c.get("spec_fp") == want_fp and live_ckpt_ok:
                    deferred_meta_by_name[cname] = (exp_st_c, cand_ws, ck_p, ck_sha)
                    pending_specs.append(sp)
                    continue
                if is_eval_deferred:
                    raise RuntimeError(
                        f"Stage 3 --eval-deferred refuses to archive/retrain candidate {cname}: "
                        f"pre-trained checkpoint failed spec/SHA/integrity verification (expected_step={exp_st_c}, train_world_size={cand_ws})."
                    )
                print(f"[Stage 3 SPEC/SHA DRIFT] Candidate {cname} spec, checkpoint SHA, or eval dirs failed verification; archiving and re-running.", flush=True)
                _archive_path_safe(self.runs_dir / "stage3_af" / cname, self.archive_dir, f"spec_drift_{cname}")
                self.state["stage3"]["candidates"] = [
                    c for c in self.state["stage3"].get("candidates", []) if c.get("name") != cname
                ]
                by_name.pop(cname, None)
            pending_specs.append(sp)

        if not pending_specs:
            return results_out

        if self._total_cluster_slots() >= 2 and len(pending_specs) > 1:
            ordered_specs = sorted(
                pending_specs,
                key=lambda s: -(int(s["total_steps"]) if int(s["total_steps"]) > 0 else int(s["epochs"]) * steps_per_epoch),
            )
        else:
            ordered_specs = list(pending_specs)

        cand_ctx: Dict[str, Dict[str, Any]] = {}
        eval_jid_map: Dict[str, Tuple[str, int, Path, Dict[str, Any]]] = {}
        train_jid_map: Dict[str, str] = {}
        initial_jobs: List[Dict[str, Any]] = []

        def _finalize_candidate_if_ready(cname: str) -> None:
            ctx = cand_ctx[cname]
            if len(ctx["seed_completed"]) < len(SEEDS_3):
                return
            sp = ctx["spec"]
            tot_3 = int(sum(int(v) for v in ctx["seed_completed"].values()))
            mean3 = round(tot_3 / 3000.0, 4)
            passed = tot_3 >= catastrophic_subtasks
            rec = {
                "name": cname,
                "design_label": str(sp["design_label"]),
                "spec": dict(sp),
                "spec_fp": _af_spec_fingerprint(sp, deterministic_train=bool(getattr(self.args, "af_deterministic_train", 1))),
                "epochs": int(sp["epochs"]),
                "total_steps": int(sp["total_steps"]),
                "expected_final_step": int(ctx["expected_final_step"]),
                "train_world_size": int(ctx.get("train_world_size", self.slot_size)),
                "schedule_desc": f"{int(sp['total_steps'])}st" if int(sp["total_steps"]) > 0 else f"{int(sp['epochs'])}ep({int(ctx['expected_final_step'])}st)",
                "hp_desc": (
                    f"lr={sp['lr']:g},min={sp['min_lr']:g},b2={sp['beta2']:g},gc={sp['grad_clip']:g},"
                    f"eef={sp['eef_cur_drop_prob']:g},ph={sp['photometric_prob']:g}"
                ),
                "ckpt_path": str(ctx["final_ckpt"]),
                "ckpt_sha256": str(ctx["final_ckpt_sha"]),
                "seed_scores": dict(ctx["seed_scores"]),
                "seed_completed": dict(ctx["seed_completed"]),
                "total_completed_3seeds": tot_3,
                "eval_dirs": dict(ctx["eval_dirs"]),
                "mean3": mean3,
                "passed_gate": passed,
            }
            by_name[cname] = rec
            seen_spec_fps.add(rec["spec_fp"])
            results_out[cname] = rec
            self.state["stage3"]["candidates"] = [
                c for c in self.state["stage3"].get("candidates", []) if c.get("name") != cname
            ] + [rec]
            self._save_and_report(
                f"Stage 3 finished {cname} ({sp['design_label']}): "
                f"tot3={tot_3}/15000 mean3={mean3:.4f} floor_ok={passed}",
                extra_uploads=ctx["pending_eval_uploads"],
            )
            ctx["pending_eval_uploads"] = []

        def _prepare_evals_for_candidate(cname: str, enqueue_fn: Optional[Any]) -> List[Dict[str, Any]]:
            ctx = cand_ctx[cname]
            final_ckpt = Path(ctx["final_ckpt"])
            run_dir = Path(ctx["run_dir"])
            new_jobs: List[Dict[str, Any]] = []
            for seed in SEEDS_3:
                ev_dir = run_dir / f"eval_dual_a035_a100_ns1_s{seed}"
                exp_id = self._af_eval_expected_identity(
                    af_ckpt=final_ckpt,
                    seed=seed,
                    refine_p0=1,
                    refine_p5=1,
                    res_alpha_p0=0.35,
                    res_alpha_p5=1.0,
                    noise_scale_f=1.0,
                    noise_scale_a_p0=1.0,
                    noise_scale_a_p5=1.0,
                )
                sum_p = ev_dir / "SIM_SUMMARY.json"
                reused = False
                if sum_p.is_file():
                    try:
                        _validate_eval_summary_1000(
                            json.loads(sum_p.read_text(encoding="utf-8")),
                            f"stage3/{cname}_dual_a035_a100_ns1_s{seed}",
                            eval_dir=ev_dir,
                            expected_sequences_sha=exp_seq_sha,
                            expected_identity=exp_id,
                        )
                        reused = True
                    except Exception:
                        _archive_path_safe(ev_dir, self.archive_dir, f"stale_{cname}_s{seed}")
                if reused:
                    val, tot_c, _, ups, _ = self._finalize_af_eval(
                        eval_dir=ev_dir,
                        seed=seed,
                        stage_subdir=f"stage3/{cname}",
                        tag="dual_a035_a100_ns1",
                        exp_id=exp_id,
                        reused=True,
                    )
                    ctx["seed_scores"][str(seed)] = val
                    ctx["seed_completed"][str(seed)] = tot_c
                    ctx["eval_dirs"][str(seed)] = str(ev_dir)
                    ctx["pending_eval_uploads"].extend(ups)
                else:
                    ejid = f"s3_eval_{cname}_s{seed}"
                    ejob = self._build_af_eval_job(
                        job_id=ejid,
                        af_ckpt=final_ckpt,
                        eval_dir=ev_dir,
                        seed=seed,
                        stage_subdir=f"stage3/{cname}",
                        tag="dual_a035_a100_ns1",
                        refine_p0=1,
                        refine_p5=1,
                        res_alpha_p0=0.35,
                        res_alpha_p5=1.0,
                        noise_scale_f=1.0,
                        noise_scale_a_p0=1.0,
                        noise_scale_a_p5=1.0,
                        compare_to=[planner_eval_dir],
                        priority=10,
                    )
                    eval_jid_map[ejid] = (cname, seed, ev_dir, exp_id)
                    if enqueue_fn is not None:
                        enqueue_fn(ejob, priority=10)
                    else:
                        new_jobs.append(ejob)
            _finalize_candidate_if_ready(cname)
            return new_jobs

        def _after_train_verified(cname: str, enqueue_fn: Optional[Any]) -> List[Dict[str, Any]]:
            ctx = cand_ctx[cname]
            sp = ctx["spec"]
            run_dir = Path(ctx["run_dir"])
            final_ckpt = Path(ctx["final_ckpt"])
            diag_p = run_dir / "full_diag_ema.json"
            exp_step = int(ctx["expected_final_step"])
            if (not final_ckpt.is_file()) or (not diag_p.is_file()):
                raise FileNotFoundError(f"Expected final AF checkpoint or diag missing for {cname}: {final_ckpt}")
            ctx["final_ckpt_sha"] = sha256_file(final_ckpt)
            s3_uploads: List[Tuple[Path, str]] = [(diag_p, f"stage3/{cname}/full_diag_ema.json")]
            s3_tail = _write_log_tail_snapshot(self.logs_dir / f"stage3_train_{cname}.log")
            if s3_tail is not None:
                s3_uploads.append((s3_tail, f"logs/stage3_train_{cname}.tail.log"))
            self._save_and_report(
                f"Stage 3 trained {cname} ({exp_step} steps, sha={ctx['final_ckpt_sha'][:12]})",
                extra_uploads=s3_uploads,
            )
            if bool(self.args.prune_af_intermediate) and _verify_af_ckpt_integrity(
                final_ckpt,
                expected_step=exp_step,
                expected_spec=sp,
                expected_world_size=int(self.slot_size),
                expected_total_steps=exp_step,
                repo_dir=self.repo_dir,
                expected_det=bool(getattr(self.args, "af_deterministic_train", 1)),
            ):
                self._flush_pending_uploads(f"pre_prune_stage3_{cname}")
                cdir = run_dir / "checkpoints"
                pruned_n = 0
                for cp in cdir.glob("ckpt_step_*.pt"):
                    if cp.resolve() != final_ckpt.resolve():
                        cp.unlink(missing_ok=True)
                        pruned_n += 1
                if pruned_n > 0:
                    print(f"[Stage 3 DISK] Pruned {pruned_n} intermediate AF checkpoints for {cname} (kept {final_ckpt.name}).", flush=True)
            return _prepare_evals_for_candidate(cname, enqueue_fn)

        for idx, sp in enumerate(ordered_specs):
            cname = str(sp["name"])
            run_dir = self.runs_dir / "stage3_af" / cname
            epochs = int(sp["epochs"])
            total_steps = int(sp["total_steps"])
            expected_ck_sha = ""
            if cname in deferred_meta_by_name:
                expected_final_step, cand_ws, final_ckpt, expected_ck_sha = deferred_meta_by_name[cname]
                run_dir = final_ckpt.parent.parent
            else:
                cand_ws = int(self.slot_size)
                expected_final_step = total_steps if total_steps > 0 else epochs * steps_per_epoch
                final_ckpt = run_dir / "checkpoints" / f"ckpt_step_{expected_final_step:06d}.pt"
            diag_p = run_dir / "full_diag_ema.json"

            final_valid = final_ckpt.is_file() and diag_p.is_file() and (
                (not expected_ck_sha) or sha256_file(final_ckpt) == expected_ck_sha
            )
            if final_valid:
                from actionsketch.ckpt_io import CkptStageError

                try:
                    d_doc = json.loads(diag_p.read_text(encoding="utf-8"))
                    d_cfg = d_doc.get("config", {})
                    d_args = d_cfg.get("args", {})
                    if (
                        int(d_cfg.get("step", -1)) != expected_final_step
                        or (not _af_args_match_spec(d_args, sp, expected_det=bool(getattr(self.args, "af_deterministic_train", 1))))
                        or (
                            not _verify_af_ckpt_integrity(
                                final_ckpt,
                                expected_step=expected_final_step,
                                expected_spec=sp,
                                expected_world_size=cand_ws,
                                expected_total_steps=expected_final_step,
                                repo_dir=self.repo_dir,
                                expected_det=bool(getattr(self.args, "af_deterministic_train", 1)),
                                allow_source_migration=True,
                            )
                        )
                    ):
                        if is_eval_deferred:
                            raise RuntimeError(
                                f"Stage 3 --eval-deferred refuses to archive/retrain {cname}: checkpoint/diag verification failed "
                                f"(step={expected_final_step}, train_world_size={cand_ws})."
                            )
                        print(f"[Stage 3 STALE] Candidate {cname} artifacts mismatched/corrupt; archiving for clean train.", flush=True)
                        _archive_path_safe(run_dir, self.archive_dir, f"stale_s3_{cname}")
                        final_valid = False
                except CkptStageError:
                    raise
                except Exception as exc:
                    if is_eval_deferred:
                        raise RuntimeError(
                            f"Stage 3 --eval-deferred failed validating {cname} diag/checkpoint ({exc}); refusing to archive/retrain."
                        ) from exc
                    print(f"[Stage 3 STALE] Failed validating {cname} diag ({exc}); archiving.", flush=True)
                    _archive_path_safe(run_dir, self.archive_dir, f"corrupt_s3_{cname}")
                    final_valid = False

            if (not final_valid) and is_eval_deferred:
                raise FileNotFoundError(
                    f"Stage 3 --eval-deferred requires pre-trained checkpoint and diag for {cname}: {final_ckpt}"
                )

            cand_ctx[cname] = {
                "spec": sp,
                "run_dir": run_dir,
                "expected_final_step": expected_final_step,
                "train_world_size": cand_ws,
                "final_ckpt": final_ckpt,
                "final_ckpt_sha": "",
                "seed_scores": {},
                "seed_completed": {},
                "eval_dirs": {},
                "pending_eval_uploads": [],
            }
            if final_valid:
                cand_ctx[cname]["final_ckpt_sha"] = sha256_file(final_ckpt)
                initial_jobs.extend(_prepare_evals_for_candidate(cname, enqueue_fn=None))
            else:
                tjob = self._build_af_train_job(
                    sp,
                    run_dir=run_dir,
                    expected_final_step=expected_final_step,
                    master_port=port_base + idx,
                    priority=20 + idx,
                )
                train_jid_map[str(tjob["job_id"])] = cname
                initial_jobs.append(tjob)

        def _on_stage3_job_done(jid: str, _res: Dict[str, Any], enqueue_fn: Any) -> None:
            if jid in train_jid_map:
                cname = train_jid_map[jid]
                _after_train_verified(cname, enqueue_fn=enqueue_fn)
                return
            if jid in eval_jid_map:
                cname, seed, ev_dir, exp_id = eval_jid_map[jid]
                val, tot_c, _, ups, _ = self._finalize_af_eval(
                    eval_dir=ev_dir,
                    seed=seed,
                    stage_subdir=f"stage3/{cname}",
                    tag="dual_a035_a100_ns1",
                    exp_id=exp_id,
                    reused=False,
                )
                ctx = cand_ctx[cname]
                ctx["seed_scores"][str(seed)] = val
                ctx["seed_completed"][str(seed)] = tot_c
                ctx["eval_dirs"][str(seed)] = str(ev_dir)
                ctx["pending_eval_uploads"].extend(ups)
                _finalize_candidate_if_ready(cname)

        if initial_jobs:
            self._dispatch_parallel_jobs(
                initial_jobs,
                on_job_done=_on_stage3_job_done,
                batch_label=batch_label,
            )
        return results_out

    def run_stage3(self) -> None:
        self.state["current_stage"] = "stage3"
        target_subtasks = int(round(float(self.args.af_target_mean3) * 3000.0))
        catastrophic_subtasks = int(round(STAGE3_CATASTROPHIC_FLOOR_MEAN3 * 3000.0))
        allow_miss = bool(self.args.allow_stage3_best_on_miss) or bool(
            self.state.get("policy", {}).get("allow_stage3_best_on_miss", False)
        )
        self.state.setdefault("policy", {})["allow_stage3_best_on_miss"] = allow_miss

        cur_s2_fp = str(self.state["stage2"].get("stage2_fingerprint", ""))
        cur_ttok_sha = str(self.state["stage2"].get("ttok_file_sha256", ""))
        stale_s3 = (
            (self.state["stage3"].get("upstream_stage2_fp") not in (None, "", cur_s2_fp))
            or (self.state["stage3"].get("upstream_ttok_sha") not in (None, "", cur_ttok_sha))
        )
        if stale_s3:
            if bool(getattr(self.args, "eval_deferred", False)):
                raise RuntimeError(
                    "Stage 3 --eval-deferred refuses to archive pre-trained AF checkpoints on Stage 2 fingerprint mismatch!"
                )
            print("[Stage 3] Upstream Stage 2 fingerprint changed -> archiving stale Stage 3 directory.", flush=True)
            _archive_path_safe(self.runs_dir / "stage3_af", self.archive_dir, "upstream_s2_changed")
            self.state["stage3"] = {
                "done": False,
                "candidates": [],
                "upstream_stage2_fp": cur_s2_fp,
                "upstream_ttok_sha": cur_ttok_sha,
            }
        self.state["stage3"]["upstream_stage2_fp"] = cur_s2_fp
        self.state["stage3"]["upstream_ttok_sha"] = cur_ttok_sha

        if self._is_train_only_no_egl():
            n_total_win = int(self.state["stage0"]["n_total_windows"])
            steps_per_epoch = n_total_win // (16 * int(self.slot_size))
            det_flag = bool(getattr(self.args, "af_deterministic_train", 1))
            train_only_specs = [sp for sp in build_stage3_core_portfolio() if sp["name"] in TRAIN_ONLY_STAGE3_NAMES]
            train_jobs: List[Dict[str, Any]] = []
            spec_meta: List[Tuple[Dict[str, Any], Path, int, Path, Path]] = []
            for idx, sp in enumerate(train_only_specs):
                cname = str(sp["name"])
                run_dir = self.runs_dir / "stage3_af" / cname
                epochs = int(sp["epochs"])
                total_steps = int(sp["total_steps"])
                exp_step = total_steps if total_steps > 0 else epochs * steps_per_epoch
                final_ckpt = run_dir / "checkpoints" / f"ckpt_step_{exp_step:06d}.pt"
                diag_p = run_dir / "full_diag_ema.json"
                spec_meta.append((sp, run_dir, exp_step, final_ckpt, diag_p))
                final_ok = False
                if final_ckpt.is_file() and diag_p.is_file():
                    try:
                        d_doc = json.loads(diag_p.read_text(encoding="utf-8"))
                        d_cfg = d_doc.get("config", {})
                        d_args = d_cfg.get("args", {})
                        final_ok = (
                            int(d_cfg.get("step", -1)) == exp_step
                            and _af_args_match_spec(d_args, sp, expected_det=det_flag)
                            and _verify_af_ckpt_integrity(
                                final_ckpt,
                                expected_step=exp_step,
                                expected_spec=sp,
                                expected_world_size=int(self.slot_size),
                                expected_total_steps=exp_step,
                                repo_dir=self.repo_dir,
                                expected_det=det_flag,
                                allow_source_migration=True,
                            )
                        )
                    except Exception:
                        final_ok = False
                spec_meta[-1] = (sp, run_dir, exp_step, final_ckpt, diag_p, final_ok)
                if not final_ok:
                    train_jobs.append(
                        self._build_af_train_job(
                            sp,
                            run_dir=run_dir,
                            expected_final_step=exp_step,
                            master_port=29631 + idx,
                            priority=20 + idx,
                        )
                    )
            if train_jobs:
                self._dispatch_parallel_jobs(train_jobs, batch_label="stage3_train_only_no_egl")
            trained_recs: List[Dict[str, Any]] = []
            for sp, run_dir, exp_step, final_ckpt, diag_p, was_reused in spec_meta:
                cname = str(sp["name"])
                if (not final_ckpt.is_file()) or (not diag_p.is_file()):
                    raise FileNotFoundError(f"Expected Stage 3 train-only AF checkpoint or diag missing for {cname}: {final_ckpt}")
                if not _verify_af_ckpt_integrity(
                    final_ckpt,
                    expected_step=exp_step,
                    expected_spec=sp,
                    expected_world_size=int(self.slot_size),
                    expected_total_steps=exp_step,
                    repo_dir=self.repo_dir,
                    expected_det=det_flag,
                    allow_source_migration=bool(was_reused),
                ):
                    raise RuntimeError(f"Stage 3 train-only AF checkpoint failed integrity check: {final_ckpt}")
                ck_sha = sha256_file(final_ckpt)
                trained_recs.append(
                    {
                        "name": cname,
                        "design_label": str(sp["design_label"]),
                        "spec": dict(sp),
                        "spec_fp": _af_spec_fingerprint(sp, deterministic_train=det_flag),
                        "epochs": int(sp["epochs"]),
                        "total_steps": int(sp["total_steps"]),
                        "expected_final_step": int(exp_step),
                        "train_world_size": int(self.slot_size),
                        "schedule_desc": f"{int(sp['total_steps'])}st" if int(sp["total_steps"]) > 0 else f"{int(sp['epochs'])}ep({int(exp_step)}st)",
                        "hp_desc": (
                            f"lr={sp['lr']:g},min={sp['min_lr']:g},b2={sp['beta2']:g},gc={sp['grad_clip']:g},"
                            f"eef={sp['eef_cur_drop_prob']:g},ph={sp['photometric_prob']:g}"
                        ),
                        "ckpt_path": str(final_ckpt),
                        "ckpt_sha256": ck_sha,
                        "seed_scores": {},
                        "seed_completed": {},
                        "total_completed_3seeds": None,
                        "eval_dirs": {},
                        "mean3": None,
                        "passed_gate": None,
                        "deferred_eval": True,
                    }
                )
            self.state["stage3"].update(
                {
                    "done": True,
                    "status": "TRAIN_ONLY_DEFERRED_EVAL",
                    "deferred_eval": True,
                    "trained_candidate_names": [r["name"] for r in trained_recs],
                    "candidates": trained_recs,
                    "locked_name": trained_recs[0]["name"],
                    "locked_af_ckpt": trained_recs[0]["ckpt_path"],
                    "locked_af_ckpt_sha256": trained_recs[0]["ckpt_sha256"],
                    "stage3_selection_rule_version": STAGE3_SELECTION_RULE_VERSION,
                    "stage3_target_mean3_locked": float(self.args.af_target_mean3),
                    "stage3_rescue_gain_margin_locked": float(getattr(self.args, "af_rescue_gain_margin", 0.011)),
                }
            )
            s3_to_uploads: List[Tuple[Path, str]] = [
                (Path(r["ckpt_path"]), f"checkpoints/stage3_train_only/{r['name']}/{Path(r['ckpt_path']).name}")
                for r in trained_recs
                if Path(r["ckpt_path"]).is_file()
            ]
            self._save_and_report(
                f"Stage 3 TRAIN-ONLY complete: trained {len(trained_recs)} AF models ({', '.join(r['name'] for r in trained_recs)}; CALVIN eval deferred)",
                extra_uploads=s3_to_uploads,
            )
            self._log_wandb_summary(
                run_name="stage3_train_only",
                group="pipeline_summary",
                metrics={"stage3/train_only_complete": 1, "stage3/n_trained_candidates": len(trained_recs)},
                config={"candidates": [r["name"] for r in trained_recs]},
            )
            return

        if bool(getattr(self.args, "eval_deferred", False)) and (
            self.state["stage3"].get("deferred_eval") or self.state["stage3"].get("deferred_eval_completed")
        ):
            by_name_def: Dict[str, Dict[str, Any]] = {c["name"]: c for c in self.state["stage3"].get("candidates", [])}
            seen_fps_def = {c.get("spec_fp") for c in by_name_def.values() if c.get("spec_fp")}
            trained_names_def = list(self.state["stage3"].get("trained_candidate_names") or TRAIN_ONLY_STAGE3_NAMES)
            eval_specs_def = [sp for sp in build_stage3_core_portfolio() if sp["name"] in set(trained_names_def)]
            if (len(eval_specs_def) != len(set(trained_names_def))
                    or len(trained_names_def) != len(set(trained_names_def))):
                raise RuntimeError("AF_STAGE3_CANDIDATES must cover the original trained candidate names exactly once")
            self._run_stage3_candidates_batch(
                eval_specs_def,
                by_name=by_name_def,
                seen_spec_fps=seen_fps_def,
                port_base=29631,
                batch_label="stage3_eval_deferred",
            )
            all_def_cands = [by_name_def[sp["name"]] for sp in eval_specs_def if sp["name"] in by_name_def]
            self.state["stage3"]["candidates"] = all_def_cands
            if not all_def_cands:
                raise RuntimeError("STAGE3_GATE_FAILED: no deferred AF candidates evaluated.")
            non_cat_def = [c for c in all_def_cands if int(c["total_completed_3seeds"]) >= catastrophic_subtasks]
            winner, sel_detail = _select_stage3_winner(non_cat_def if non_cat_def else all_def_cands)
            win_tot = int(winner["total_completed_3seeds"])
            gate_passed = win_tot >= catastrophic_subtasks
            if win_tot < catastrophic_subtasks:
                self.state["stage3"]["status"] = "CATASTROPHIC_STAGE3_FAIL"
                self.state["stage3"]["best_failed_candidate"] = winner["name"]
                self.state["stage3"]["best_failed_mean3"] = winner["mean3"]
                self._save_and_report(
                    f"CATASTROPHIC_STAGE3_FAIL: best deferred {winner['name']} mean3={winner['mean3']:.4f} < floor {STAGE3_CATASTROPHIC_FLOOR_MEAN3}"
                )
                raise RuntimeError(
                    f"CATASTROPHIC_STAGE3_FAIL: best deferred AF candidate {winner['name']} scored {winner['mean3']:.4f} (< floor {STAGE3_CATASTROPHIC_FLOOR_MEAN3})."
                )
            sel_status = "PASSED"
            ckpt_sha = winner.get("ckpt_sha256") or sha256_file(Path(winner["ckpt_path"]))
            self.state["stage3"].update(
                {
                    "done": True,
                    "deferred_eval": False,
                    "deferred_eval_completed": True,
                    "trained_candidate_names": list(trained_names_def),
                    "status": sel_status,
                    "stage3_selection_rule_version": STAGE3_SELECTION_RULE_VERSION,
                    "stage3_target_mean3_locked": float(self.args.af_target_mean3),
                    "stage3_rescue_gain_margin_locked": float(getattr(self.args, "af_rescue_gain_margin", 0.011)),
                    "stage3_gate_passed": gate_passed,
                    "stage3_selection_status": sel_status,
                    "stage3_selection_detail": sel_detail,
                    "stage3_rescue_ran": False,
                    "locked_name": winner["name"],
                    "locked_af_ckpt": winner["ckpt_path"],
                    "locked_af_ckpt_sha256": ckpt_sha,
                    "locked_mean3": winner["mean3"],
                    "locked_total_completed_3seeds": win_tot,
                    "locked_eval_dirs": winner["eval_dirs"],
                    "locked_seed_scores": winner["seed_scores"],
                    "locked_seed_completed": winner["seed_completed"],
                }
            )
            self._save_and_report(
                f"Stage 3 DEFERRED EVAL LOCKED {winner['name']}: tot3={win_tot}/15000 mean3={winner['mean3']:.4f} status={sel_status}",
                extra_uploads=[(Path(winner["ckpt_path"]), f"checkpoints/stage3_af_locked/{Path(winner['ckpt_path']).name}")],
            )
            s3_def_wb = {
                "stage3/locked_mean3": float(winner["mean3"]),
                "stage3/locked_total_completed_3seeds": int(win_tot),
                "stage3/n_candidates": len(all_def_cands),
            }
            for c_wb in all_def_cands:
                if isinstance(c_wb.get("mean3"), (int, float)):
                    s3_def_wb[f"stage3_cand/{c_wb['name']}_mean3"] = float(c_wb["mean3"])
            self._log_wandb_summary(
                run_name="stage3_deferred_locked",
                group="pipeline_summary",
                metrics=s3_def_wb,
                config={"locked_name": winner["name"], "locked_af_ckpt_sha256": ckpt_sha},
            )
            return

        locked_af_p = Path(str(self.state["stage3"].get("locked_af_ckpt", "")))
        if self.state["stage3"].get("done") and locked_af_p.is_file():
            l_name = str(self.state["stage3"].get("locked_name", ""))
            l_rec = next((c for c in self.state["stage3"].get("candidates", []) if c.get("name") == l_name), None)
            l_tot = l_rec.get("total_completed_3seeds") if isinstance(l_rec, dict) else None
            l_sha = str(self.state["stage3"].get("locked_af_ckpt_sha256", ""))
            rule_v_ok = int(self.state["stage3"].get("stage3_selection_rule_version", -1)) == STAGE3_SELECTION_RULE_VERSION
            _s3_port = build_stage3_core_portfolio()
            if bool(self.state["stage3"].get("deferred_eval_completed")):
                _def_names = set(self.state["stage3"].get("trained_candidate_names") or TRAIN_ONLY_STAGE3_NAMES)
                _s3_port = [sp for sp in _s3_port if sp["name"] in _def_names]
            core_fps = {
                sp["name"]: _af_spec_fingerprint(sp, deterministic_train=bool(getattr(self.args, "af_deterministic_train", 1)))
                for sp in _s3_port
            }
            cands_by_n = {c.get("name"): c for c in self.state["stage3"].get("candidates", [])}
            core_present_ok = all(
                (cn in cands_by_n and cands_by_n[cn].get("spec_fp") == cfp)
                for cn, cfp in core_fps.items()
            )
            locked_evals_ok = False
            if isinstance(l_rec, dict) and _is_valid_sha256(l_sha) and sha256_file(locked_af_p) == l_sha:
                exp_seq_sha_s3 = self._canonical_sequences_sha()
                l_edirs = l_rec.get("eval_dirs") or {}
                l_comps = l_rec.get("seed_completed") or {}
                locked_evals_ok = True
                for s_chk in SEEDS_3:
                    ev_s = Path(str(l_edirs.get(str(s_chk), "")))
                    sp_s = ev_s / "SIM_SUMMARY.json"
                    if not sp_s.is_file():
                        locked_evals_ok = False
                        break
                    try:
                        _, tc_chk = _validate_eval_summary_1000(
                            json.loads(sp_s.read_text(encoding="utf-8")),
                            f"stage3_fast_{l_name}_s{s_chk}",
                            eval_dir=ev_s,
                            expected_sequences_sha=exp_seq_sha_s3,
                            expected_identity=self._af_eval_expected_identity(
                                af_ckpt=locked_af_p,
                                seed=s_chk,
                                refine_p0=1,
                                refine_p5=1,
                                res_alpha_p0=0.35,
                                res_alpha_p5=1.0,
                                noise_scale_f=1.0,
                                noise_scale_a_p0=1.0,
                                noise_scale_a_p5=1.0,
                            ),
                        )
                        if int(l_comps.get(str(s_chk), -1)) != int(tc_chk):
                            locked_evals_ok = False
                            break
                    except Exception:
                        locked_evals_ok = False
                        break
            if (
                rule_v_ok
                and core_present_ok
                and locked_evals_ok
                and _verify_af_ckpt_integrity(
                    locked_af_p,
                    expected_step=int(l_rec.get("expected_final_step", -1)) if isinstance(l_rec, dict) else None,
                    expected_spec=(l_rec.get("spec") if isinstance(l_rec, dict) else None),
                    expected_world_size=int((l_rec.get("train_world_size") if isinstance(l_rec, dict) else None) or self.slot_size),
                    expected_total_steps=int(l_rec.get("expected_final_step", -1)) if isinstance(l_rec, dict) else None,
                    repo_dir=self.repo_dir,
                    expected_det=bool(getattr(self.args, "af_deterministic_train", 1)),
                    allow_source_migration=True,
                )
                and (l_tot is not None and int(l_tot) >= catastrophic_subtasks)
            ):
                print(
                    f"[Stage 3] Already locked and verified AF checkpoint: {locked_af_p} "
                    f"(mean3={self.state['stage3'].get('locked_mean3')})",
                    flush=True,
                )
                return
            self.state["stage3"]["done"] = False
            if (not (_is_valid_sha256(l_sha) and sha256_file(locked_af_p) == l_sha)) and l_name:
                raise RuntimeError(
                    f"Stage 3 locked checkpoint SHA mismatch for {l_name} ({locked_af_p}); refusing to silently drop candidates."
                )

        by_name: Dict[str, Dict[str, Any]] = {c["name"]: c for c in self.state["stage3"].get("candidates", [])}
        seen_spec_fps = {c.get("spec_fp") for c in by_name.values() if c.get("spec_fp")}
        for c in by_name.values():
            t3 = c.get("total_completed_3seeds")
            c["passed_gate"] = (t3 is not None) and (int(t3) >= catastrophic_subtasks)

        core_specs = build_stage3_core_portfolio()
        self._run_stage3_candidates_batch(
            core_specs,
            by_name=by_name,
            seen_spec_fps=seen_spec_fps,
            port_base=29631,
            batch_label="stage3_af_v31_portfolio",
        )
        rescue_ran = False
        active_all_names = {sp["name"] for sp in core_specs}
        all_cands = [c for c in self.state["stage3"].get("candidates", []) if c.get("name") in active_all_names]
        self.state["stage3"]["candidates"] = all_cands
        if not all_cands:
            raise RuntimeError("STAGE3_GATE_FAILED: no AF candidates evaluated.")
        non_cat_cands = [c for c in all_cands if int(c["total_completed_3seeds"]) >= catastrophic_subtasks]
        winner, sel_detail = _select_stage3_winner(non_cat_cands if non_cat_cands else all_cands)
        for _restore_iter in range(len(all_cands)):
            w_tot_cur = int(winner["total_completed_3seeds"])
            if w_tot_cur < catastrophic_subtasks:
                break
            if Path(str(winner.get("ckpt_path", ""))).is_file():
                break
            w_name = str(winner["name"])
            w_spec = winner.get("spec")
            if not isinstance(w_spec, dict):
                raise FileNotFoundError(f"Selected Stage 3 winner {w_name} checkpoint was pruned and spec is missing!")
            print(f"[Stage 3] Newly selected winner {w_name} had its checkpoint pruned earlier; restoring solely {w_name}.", flush=True)
            self.state["stage3"]["candidates"] = [
                c for c in self.state["stage3"].get("candidates", []) if c.get("name") != w_name
            ]
            by_name.pop(w_name, None)
            self._run_stage3_candidates_batch(
                [w_spec],
                by_name=by_name,
                seen_spec_fps=seen_spec_fps,
                port_base=29649 + _restore_iter,
                batch_label=f"stage3_restore_{w_name}",
            )
            all_cands = [c for c in self.state["stage3"].get("candidates", []) if c.get("name") in active_all_names]
            self.state["stage3"]["candidates"] = all_cands
            non_cat_cands = [c for c in all_cands if int(c["total_completed_3seeds"]) >= catastrophic_subtasks]
            winner, sel_detail = _select_stage3_winner(non_cat_cands if non_cat_cands else all_cands)
        win_tot = int(winner["total_completed_3seeds"])
        gate_passed = win_tot >= catastrophic_subtasks

        if win_tot < catastrophic_subtasks:
            self.state["stage3"]["status"] = "CATASTROPHIC_STAGE3_FAIL"
            self._save_and_report(
                f"CATASTROPHIC_STAGE3_FAIL: best {winner['name']} mean3={winner['mean3']:.4f} < floor {STAGE3_CATASTROPHIC_FLOOR_MEAN3}"
            )
            raise RuntimeError(
                f"CATASTROPHIC_STAGE3_FAIL: best AF candidate {winner['name']} scored {winner['mean3']:.4f} "
                f"(< floor {STAGE3_CATASTROPHIC_FLOOR_MEAN3}); aborting to prevent wasting Stage 4/5."
            )

        sel_status = "PASSED"
        ckpt_sha = winner.get("ckpt_sha256") or sha256_file(Path(winner["ckpt_path"]))
        self.state["stage3"].update(
            {
                "done": True,
                "status": sel_status,
                "stage3_selection_rule_version": STAGE3_SELECTION_RULE_VERSION,
                "stage3_target_mean3_locked": float(self.args.af_target_mean3),
                "stage3_rescue_gain_margin_locked": float(getattr(self.args, "af_rescue_gain_margin", 0.011)),
                "stage3_gate_passed": gate_passed,
                "stage3_selection_status": sel_status,
                "stage3_selection_detail": sel_detail,
                "stage3_rescue_ran": rescue_ran,
                "locked_name": winner["name"],
                "locked_af_ckpt": winner["ckpt_path"],
                "locked_af_ckpt_sha256": ckpt_sha,
                "locked_mean3": winner["mean3"],
                "locked_total_completed_3seeds": win_tot,
                "locked_eval_dirs": winner["eval_dirs"],
                "locked_seed_scores": winner["seed_scores"],
                "locked_seed_completed": winner["seed_completed"],
            }
        )
        self._save_and_report(
            f"Stage 3 LOCKED {winner['name']} (clean={sel_detail['winner_is_clean']}, max_seed={sel_detail['winner_max_seed_completed']}): "
            f"tot3={win_tot}/15000 mean3={winner['mean3']:.4f} status={sel_status} (candidates_run={len(all_cands)})",
            extra_uploads=[(Path(winner["ckpt_path"]), f"checkpoints/stage3_af_locked/{Path(winner['ckpt_path']).name}")],
        )
        s3_wb = {
            "stage3/locked_mean3": float(winner["mean3"]),
            "stage3/locked_total_completed_3seeds": int(win_tot),
            "stage3/n_candidates": len(all_cands),
        }
        for c_wb in all_cands:
            if isinstance(c_wb.get("mean3"), (int, float)):
                s3_wb[f"stage3_cand/{c_wb['name']}_mean3"] = float(c_wb["mean3"])
        self._log_wandb_summary(
            run_name="stage3_locked",
            group="pipeline_summary",
            metrics=s3_wb,
            config={"locked_name": winner["name"], "locked_af_ckpt_sha256": ckpt_sha},
        )
        if not getattr(self.args, "eval_deferred", False) and bool(self.args.prune_af_intermediate):
            win_ckpt_res = Path(winner["ckpt_path"]).resolve()
            pruned_losers = 0
            for c_item in all_cands:
                c_p = Path(str(c_item.get("ckpt_path", "")))
                if c_p.is_file() and c_p.resolve() != win_ckpt_res:
                    c_p.unlink(missing_ok=True)
                    c_item["ckpt_pruned_after_lock"] = True
                    pruned_losers += 1
            if pruned_losers > 0:
                self._write_state_if_unfrozen()
                print(
                    f"[Stage 3 DISK] Pruned {pruned_losers} non-winning AF candidate checkpoint(s) after locking {winner['name']} (kept all eval JSONs & logs).",
                    flush=True,
                )

    def run_stage4(self) -> None:
        self.state["current_stage"] = "stage4"
        cur_af = str(self.state["stage3"].get("locked_af_ckpt", ""))
        cur_af_sha = str(self.state["stage3"].get("locked_af_ckpt_sha256", ""))
        cur_s2_fp = str(self.state["stage2"].get("stage2_fingerprint", ""))
        if not cur_af_sha and Path(cur_af).is_file():
            cur_af_sha = sha256_file(Path(cur_af))

        if self._is_train_only_no_egl():
            self.state["stage4"] = {
                "done": True,
                "status": "TRAIN_ONLY_DEFERRED_EVAL",
                "deferred_eval": True,
                "locked_p0p5_tag": TRAIN_ONLY_GRIPPER_P0P5_CFG["tag"],
                "locked_p0p5": dict(TRAIN_ONLY_GRIPPER_P0P5_CFG),
                "step4a": [],
                "step4b": [],
                "step4c_seeds": {},
                "step4c_completed": {},
                "step4c_eval_dirs": {},
                "upstream_af_ckpt": cur_af,
                "upstream_af_ckpt_sha256": cur_af_sha,
                "upstream_stage2_fp": cur_s2_fp,
            }
            self._save_and_report(
                f"Stage 4 TRAIN-ONLY deferred (canonical Gripper ODE contract: {TRAIN_ONLY_GRIPPER_P0P5_CFG['tag']})"
            )
            return

        if bool(self.state["stage4"].get("deferred_eval")):
            self.state["stage4"]["done"] = False
            self.state["stage4"]["deferred_eval"] = False

        s4_root = self.runs_dir / "stage4_infer_ablation"
        stale_s4 = (
            (self.state["stage4"].get("upstream_af_ckpt_sha256") not in (None, "", cur_af_sha))
            or (self.state["stage4"].get("upstream_stage2_fp") not in (None, "", cur_s2_fp))
            or (self.state["stage4"].get("upstream_af_ckpt") not in (None, "", cur_af))
        )
        if not stale_s4 and self.state["stage4"].get("locked_p0p5"):
            try:
                _validate_stage4_p0p5_cfg(
                    self.state["stage4"]["locked_p0p5"],
                    "stage4_resume",
                    allow_p5only=bool(getattr(self.args, "allow_p5only_fallback", False)),
                )
            except ValueError as exc:
                print(f"[Stage 4] Existing Stage 4 config violates nsA/p0 rules ({exc}); archiving and rebuilding.", flush=True)
                stale_s4 = True
        if stale_s4:
            print("[Stage 4] Upstream AF changed or stale Stage 4 detected -> archiving stale Stage 4 directory.", flush=True)
            _archive_path_safe(s4_root, self.archive_dir, "stale_stage4")
            self.state["stage4"] = {
                "done": False,
                "step4a": [],
                "step4b": [],
                "step4c_seeds": {},
                "step4c_completed": {},
                "step4c_eval_dirs": {},
                "upstream_af_ckpt": cur_af,
                "upstream_af_ckpt_sha256": cur_af_sha,
                "upstream_stage2_fp": cur_s2_fp,
            }
        self.state["stage4"]["upstream_af_ckpt"] = cur_af
        self.state["stage4"]["upstream_af_ckpt_sha256"] = cur_af_sha
        self.state["stage4"]["upstream_stage2_fp"] = cur_s2_fp

        af_ckpt = Path(cur_af).resolve(strict=True)
        planner_eval_dir = Path(self.state["stage1"]["locked_eval_dir"])

        s4a_map: Dict[str, Dict[str, Any]] = {}
        self.state["stage4"]["step4a"] = []

        p5_nsa_vals: Tuple[float, ...] = ALLOWED_NSA_VALUES
        p0_nsa_vals: Tuple[float, ...] = ALLOWED_NSA_VALUES
        if bool(getattr(self.args, "eval_deferred", False)):
            g_ref_cfg: Optional[Dict[str, Any]] = None
            pre_g_map_s4 = self.state.get("stage5_train_only_grippers") or {}
            pre_g_s4 = pre_g_map_s4.get(str(self.state["stage3"].get("locked_name", "")))
            if isinstance(pre_g_s4, dict) and pre_g_s4.get("af_ckpt_sha256") == cur_af_sha and isinstance(pre_g_s4.get("p0p5_cfg"), dict):
                g_ref_cfg = pre_g_s4["p0p5_cfg"]
            else:
                s5_sum_p = self.runs_dir / "stage5_gripper_v2" / "gripper_v2_diag_summary.json"
                if s5_sum_p.is_file():
                    try:
                        s5_doc = json.loads(s5_sum_p.read_text(encoding="utf-8"))
                        if isinstance(s5_doc, dict) and isinstance(s5_doc.get("af_ode_contract"), dict) and self.state.get("stage5", {}).get("upstream_af_ckpt_sha256") == cur_af_sha:
                            g_ref_cfg = s5_doc["af_ode_contract"]
                    except Exception:
                        pass
            if g_ref_cfg is not None:
                sup_nsa = g_ref_cfg.get("noise_scale_a_support")
                if isinstance(sup_nsa, list) and len(sup_nsa) > 0:
                    sup_f = [float(x) for x in sup_nsa]
                    p5_nsa_vals = tuple(v for v in ALLOWED_NSA_VALUES if any(abs(float(v) - s) <= 1e-9 for s in sup_f)) or (1.0,)
                    p0_nsa_vals = tuple(v for v in ALLOWED_NSA_VALUES if any(abs(float(v) - s) <= 1e-9 for s in sup_f)) or (1.0,)
                else:
                    g_ns5 = float(g_ref_cfg.get("noise_scale_a_p5", 1.0))
                    g_ns0 = float(g_ref_cfg.get("noise_scale_a_p0", 1.0))
                    p5_nsa_vals = tuple(v for v in ALLOWED_NSA_VALUES if abs(float(v) - g_ns5) <= 1e-9) or (1.0,)
                    p0_nsa_vals = tuple(v for v in ALLOWED_NSA_VALUES if abs(float(v) - g_ns0) <= 1e-9) or (1.0,)
                print(
                    f"[Stage 4] Deferred eval on {self.slot_size} GPU(s): Stage 4a/4b noise_scale_a search "
                    f"aligned to pre-trained Gripper contract (nsA_p5={p5_nsa_vals}, nsA_p0={p0_nsa_vals}).",
                    flush=True,
                )

        p5_grid: List[Tuple[str, float, float]] = []
        for nsp5 in p5_nsa_vals:
            for ap5 in STAGE4_P5_ALPHAS:
                tag = f"p5_a{str(ap5).replace('.', 'p')}_ns{str(nsp5).replace('.', 'p')}"
                p5_grid.append((tag, ap5, nsp5))

        s4a_reqs: List[Dict[str, Any]] = []
        s4a_acc: Dict[str, Dict[str, Any]] = {}
        for tag, ap5, nsp5 in p5_grid:
            assert _is_allowed_nsa(nsp5)
            if tag in s4a_map:
                continue
            s4a_acc[tag] = {
                "res_alpha_p5": ap5,
                "noise_scale_a_p5": nsp5,
                "scores": {},
                "comps": {},
                "edirs": {},
                "uploads": [],
            }
            for seed in SEEDS_3:
                ev_d = s4_root / "step4a" / f"{tag}_s{seed}"
                s4a_reqs.append(
                    {
                        "key": f"{tag}_s{seed}",
                        "group": tag,
                        "af_ckpt": af_ckpt,
                        "eval_dir": ev_d,
                        "seed": seed,
                        "stage_subdir": "stage4a",
                        "tag": tag,
                        "refine_p0": 0,
                        "refine_p5": 1,
                        "res_alpha_p0": 1.0,
                        "res_alpha_p5": ap5,
                        "noise_scale_f": 1.0,
                        "noise_scale_a_p0": 1.0,
                        "noise_scale_a_p5": nsp5,
                        "compare_to": [planner_eval_dir],
                    }
                )

        def _on_s4a_done(_rk: str, r: Dict[str, Any], fin: Any) -> None:
            val, tot_c, _, ups, _ = fin
            tag = str(r["group"])
            sk = str(int(r["seed"]))
            acc = s4a_acc[tag]
            acc["scores"][sk] = val
            acc["comps"][sk] = tot_c
            acc["edirs"][sk] = str(r["eval_dir"])
            acc["uploads"].extend(ups)
            if len(acc["comps"]) == len(SEEDS_3):
                tot_3 = int(sum(acc["comps"].values()))
                cand = {
                    "tag": tag,
                    "res_alpha_p5": acc["res_alpha_p5"],
                    "noise_scale_a_p5": acc["noise_scale_a_p5"],
                    "seed_scores": acc["scores"],
                    "seed_completed": acc["comps"],
                    "total_completed_3seeds": tot_3,
                    "eval_dirs": acc["edirs"],
                    "mean": round(tot_3 / 3000.0, 4),
                }
                s4a_map[tag] = cand
                self.state["stage4"]["step4a"].append(cand)
                self._save_and_report(
                    f"Stage 4a {tag}: tot3={tot_3}/15000 mean={cand['mean']:.4f}",
                    extra_uploads=acc["uploads"],
                )
                acc["uploads"] = []

        if s4a_reqs:
            self._eval_af_batch_parallel(s4a_reqs, batch_label="stage4a", on_req_done=_on_s4a_done)

        best_p5 = max(
            [s4a_map[tag] for tag, _, _ in p5_grid],
            key=lambda r: (
                int(r["total_completed_3seeds"]),
                -abs(float(r["res_alpha_p5"]) - 1.0),
                -abs(float(r["noise_scale_a_p5"]) - 1.0),
            ),
        )
        ap5_lock = float(best_p5["res_alpha_p5"])
        nsp5_lock = float(best_p5["noise_scale_a_p5"])
        self.state["stage4"]["locked_p5"] = {
            "tag": best_p5["tag"],
            "res_alpha_p5": ap5_lock,
            "noise_scale_a_p5": nsp5_lock,
            "total_completed_3seeds": int(best_p5["total_completed_3seeds"]),
            "mean3": best_p5["mean"],
        }

        s4b_map: Dict[str, Dict[str, Any]] = {}
        self.state["stage4"]["step4b"] = []

        p0_grid: List[Tuple[str, float, float]] = []
        for nsp0 in p0_nsa_vals:
            for ap0 in STAGE4_P0_ALPHAS:
                tag = f"p0_a{str(ap0).replace('.', 'p')}_ns{str(nsp0).replace('.', 'p')}"
                p0_grid.append((tag, ap0, nsp0))

        s4b_reqs: List[Dict[str, Any]] = []
        s4b_acc: Dict[str, Dict[str, Any]] = {}
        for tag, ap0, nsp0 in p0_grid:
            assert _is_allowed_nsa(nsp0)
            if tag in s4b_map:
                continue
            s4b_acc[tag] = {
                "res_alpha_p0": ap0,
                "noise_scale_a_p0": nsp0,
                "scores": {},
                "comps": {},
                "edirs": {},
                "uploads": [],
            }
            for seed in SEEDS_3:
                ev_d = s4_root / "step4b" / f"{tag}_s{seed}"
                s4b_reqs.append(
                    {
                        "key": f"{tag}_s{seed}",
                        "group": tag,
                        "af_ckpt": af_ckpt,
                        "eval_dir": ev_d,
                        "seed": seed,
                        "stage_subdir": "stage4b",
                        "tag": tag,
                        "refine_p0": 1,
                        "refine_p5": 1,
                        "res_alpha_p0": ap0,
                        "res_alpha_p5": ap5_lock,
                        "noise_scale_f": 1.0,
                        "noise_scale_a_p0": nsp0,
                        "noise_scale_a_p5": nsp5_lock,
                        "compare_to": [planner_eval_dir],
                    }
                )

        def _on_s4b_done(_rk: str, r: Dict[str, Any], fin: Any) -> None:
            val, tot_c, _, ups, _ = fin
            tag = str(r["group"])
            sk = str(int(r["seed"]))
            acc = s4b_acc[tag]
            acc["scores"][sk] = val
            acc["comps"][sk] = tot_c
            acc["edirs"][sk] = str(r["eval_dir"])
            acc["uploads"].extend(ups)
            if len(acc["comps"]) == len(SEEDS_3):
                tot_3 = int(sum(acc["comps"].values()))
                cand = {
                    "tag": tag,
                    "res_alpha_p0": acc["res_alpha_p0"],
                    "noise_scale_a_p0": acc["noise_scale_a_p0"],
                    "res_alpha_p5": ap5_lock,
                    "noise_scale_a_p5": nsp5_lock,
                    "seed_scores": acc["scores"],
                    "seed_completed": acc["comps"],
                    "total_completed_3seeds": tot_3,
                    "eval_dirs": acc["edirs"],
                    "mean": round(tot_3 / 3000.0, 4),
                }
                s4b_map[tag] = cand
                self.state["stage4"]["step4b"].append(cand)
                self._save_and_report(
                    f"Stage 4b {tag}: tot3={tot_3}/15000 mean={cand['mean']:.4f}",
                    extra_uploads=acc["uploads"],
                )
                acc["uploads"] = []

        if s4b_reqs:
            self._eval_af_batch_parallel(s4b_reqs, batch_label="stage4b", on_req_done=_on_s4b_done)

        best_4b = max(
            [s4b_map[tag] for tag, _, _ in p0_grid],
            key=lambda r: int(r["total_completed_3seeds"]),
        )
        delta_p0_sub = int(best_4b["total_completed_3seeds"]) - int(best_p5["total_completed_3seeds"])
        delta_p0_mean = round(delta_p0_sub / 3000.0, 4)
        self.state["stage4"]["delta_p0p5_vs_p5only_3seed"] = {
            "subtasks": delta_p0_sub,
            "avg_len": delta_p0_mean,
            "best_p5_only_tag": best_p5["tag"],
            "best_p5_only_total_3seeds": int(best_p5["total_completed_3seeds"]),
            "best_p0p5_tag": best_4b["tag"],
            "best_p0p5_total_3seeds": int(best_4b["total_completed_3seeds"]),
        }
        allow_p5_fb = bool(getattr(self.args, "allow_p5only_fallback", False))
        if delta_p0_sub < 0:
            print(
                f"[Stage 4b WARN] Best p0+p5 ({best_4b['tag']}={best_4b['total_completed_3seeds']}) trailed p5-only "
                f"({best_p5['tag']}={best_p5['total_completed_3seeds']}) by {delta_p0_sub} subtasks ({delta_p0_mean:+.4f}); "
                f"allow_p5only_fallback={allow_p5_fb}.",
                flush=True,
            )
        if allow_p5_fb and delta_p0_sub < 0:
            chosen_4b = best_p5
            ap0_lock = 1.0
            nsp0_lock = 1.0
            locked_p0p5 = {
                "refine_p0": 0,
                "refine_p5": 1,
                "res_alpha_p0": ap0_lock,
                "res_alpha_p5": ap5_lock,
                "noise_scale_f": 1.0,
                "noise_scale_a_p0": nsp0_lock,
                "noise_scale_a_p5": nsp5_lock,
            }
        else:
            chosen_4b = best_4b
            ap0_lock = float(best_4b["res_alpha_p0"])
            nsp0_lock = float(best_4b["noise_scale_a_p0"])
            locked_p0p5 = {
                "refine_p0": 1,
                "refine_p5": 1,
                "res_alpha_p0": ap0_lock,
                "res_alpha_p5": ap5_lock,
                "noise_scale_f": 1.0,
                "noise_scale_a_p0": nsp0_lock,
                "noise_scale_a_p5": nsp5_lock,
            }
        _validate_stage4_p0p5_cfg(locked_p0p5, "stage4_lock", allow_p5only=allow_p5_fb)

        seed_scores_9: Dict[str, float] = {}
        seed_comps_9: Dict[str, int] = {}
        seed_edirs_9: Dict[str, str] = {}

        for k, v in chosen_4b["seed_scores"].items():
            seed_scores_9[str(k)] = float(v)
            seed_comps_9[str(k)] = int(chosen_4b["seed_completed"][str(k)])
            seed_edirs_9[str(k)] = str(chosen_4b["eval_dirs"][str(k)])
        self.state["stage4"]["step4c_config"] = locked_p0p5

        s4c_reqs: List[Dict[str, Any]] = []
        for seed in SEEDS_9:
            sk = str(seed)
            if sk in seed_scores_9 and sk in seed_comps_9:
                continue
            ev_d = s4_root / "step4c_9seed" / f"{chosen_4b['tag']}_s{seed}"
            s4c_reqs.append(
                {
                    "key": sk,
                    "af_ckpt": af_ckpt,
                    "eval_dir": ev_d,
                    "seed": seed,
                    "stage_subdir": "stage4c",
                    "tag": f"locked_{chosen_4b['tag']}",
                    "refine_p0": int(locked_p0p5["refine_p0"]),
                    "refine_p5": int(locked_p0p5["refine_p5"]),
                    "res_alpha_p0": ap0_lock,
                    "res_alpha_p5": ap5_lock,
                    "noise_scale_f": 1.0,
                    "noise_scale_a_p0": nsp0_lock,
                    "noise_scale_a_p5": nsp5_lock,
                    "compare_to": [planner_eval_dir],
                }
            )

        def _on_s4c_done(_rk: str, r: Dict[str, Any], fin: Any) -> None:
            val, tot_c, _, ups, _ = fin
            sk = str(int(r["seed"]))
            seed_scores_9[sk] = val
            seed_comps_9[sk] = tot_c
            seed_edirs_9[sk] = str(r["eval_dir"])
            self.state["stage4"]["step4c_seeds"] = seed_scores_9
            self.state["stage4"]["step4c_completed"] = seed_comps_9
            self.state["stage4"]["step4c_eval_dirs"] = seed_edirs_9
            self._save_and_report(
                f"Stage 4c 9-seed progress ({len(seed_scores_9)}/9): s={sk} total={tot_c}/5000 avg_len={val:.4f}",
                extra_uploads=ups,
            )

        if s4c_reqs:
            self._eval_af_batch_parallel(s4c_reqs, batch_label="stage4c", on_req_done=_on_s4c_done)

        ranked = sorted(SEEDS_9, key=lambda s: (int(seed_comps_9[str(s)]), -SEEDS_9.index(s)), reverse=True)
        top3 = [int(x) for x in SEEDS_3]
        rem6 = [int(x) for x in SEEDS_9[3:]]
        post_hoc_top3 = [int(x) for x in ranked[:3]]
        vals9 = [seed_comps_9[str(s)] / 1000.0 for s in SEEDS_9]
        mean9 = sum(vals9) / float(len(vals9))
        std9 = math.sqrt(sum((v - mean9) ** 2 for v in vals9) / float(len(vals9)))

        self.state["stage4"].update(
            {
                "done": True,
                "locked_p0p5_tag": chosen_4b["tag"],
                "locked_p0p5": locked_p0p5,
                "step4c_seeds": seed_scores_9,
                "step4c_completed": seed_comps_9,
                "step4c_eval_dirs": seed_edirs_9,
                "mean9": round(mean9, 4),
                "std9": round(std9, 4),
                "top3_seeds": top3,
                "remaining6_seeds": rem6,
                "post_hoc_top3_seeds": post_hoc_top3,
                "stage5_seed_split_policy": "fixed_SEEDS_3_vs_SEEDS_9_tail6",
            }
        )
        self._save_and_report(
            f"Stage 4 LOCKED {chosen_4b['tag']} (rp0={locked_p0p5['refine_p0']}, a0={ap0_lock}, ns0={nsp0_lock}, a5={ap5_lock}, ns5={nsp5_lock}): "
            f"mean9={mean9:.4f}+/-{std9:.4f} delta_p0_vs_p5={delta_p0_mean:+.4f} s5_sel3={top3}"
        )
        self._log_wandb_summary(
            run_name="stage4_locked",
            group="pipeline_summary",
            metrics={
                "stage4/mean9": float(round(mean9, 4)),
                "stage4/std9": float(round(std9, 4)),
                "stage4/delta_p0_vs_p5_avg_len": float(delta_p0_mean),
                "stage4/refine_p0": int(locked_p0p5["refine_p0"]),
                "stage4/res_alpha_p0": float(ap0_lock),
                "stage4/res_alpha_p5": float(ap5_lock),
            },
            config={"locked_tag": chosen_4b["tag"], "locked_p0p5": locked_p0p5},
        )

    def run_stage5(self) -> None:
        self.state["current_stage"] = "stage5"
        if self._is_train_only_no_egl():
            locked_planner = Path(self.state["stage1"]["locked_planner_ckpt"]).resolve(strict=True)
            stage2_dir = Path(self.state["stage2"]["stage1_assets_dir"]).resolve(strict=True)
            planner_cache_dir = Path(self.state["stage2"]["planner_cache_dir"]).resolve(strict=True)
            p_cfg = dict(TRAIN_ONLY_GRIPPER_P0P5_CFG)
            n_total_win = int(self.state["stage0"]["n_total_windows"])
            steps_per_ep = n_total_win // (16 * int(self.slot_size))
            expected_save_steps = sorted({max(1, int(math.ceil(f * steps_per_ep))) for f in (1.0, 1.5, 2.0)})
            cands = list(self.state["stage3"].get("candidates", []))
            if not cands:
                raise RuntimeError("Stage 5 train-only requires trained Stage 3 AF candidates.")
            grip_jobs: List[Dict[str, Any]] = []
            cand_meta: List[Tuple[Dict[str, Any], Path, Path, List[Path]]] = []
            for idx, cand in enumerate(cands):
                cname = str(cand["name"])
                af_ckpt_c = Path(str(cand["ckpt_path"])).resolve(strict=True)
                g_cand_dir = self.runs_dir / "stage5_gripper_v2_candidates" / cname
                g_sum_c = g_cand_dir / "gripper_v2_diag_summary.json"
                exp_ckpts_c = [g_cand_dir / "checkpoints" / f"gripper_v2_step_{st:06d}.pt" for st in expected_save_steps]
                cand_meta.append((cand, g_cand_dir, g_sum_c, exp_ckpts_c))
                prev_g_c = (self.state.get("stage5_train_only_grippers") or {}).get(cname)
                prev_g_ok = False
                if (
                    isinstance(prev_g_c, dict)
                    and prev_g_c.get("af_ckpt_sha256") == str(cand.get("ckpt_sha256", ""))
                    and _p0p5_cfg_matches_ode(prev_g_c.get("p0p5_cfg"), p_cfg)
                    and g_sum_c.is_file()
                    and all(p.is_file() for p in exp_ckpts_c)
                ):
                    try:
                        _gsum_doc = json.loads(g_sum_c.read_text(encoding="utf-8"))
                        _ck_m_to = _gsum_doc.get("checkpoints") if isinstance(_gsum_doc, dict) else None
                        _schema_ok_to = True
                        if (self.repo_dir / "actionsketch" / "schema.py").is_file():
                            if str(self.repo_dir) not in sys.path:
                                sys.path.insert(0, str(self.repo_dir))
                            from actionsketch.schema import SCHEMA_SHA256_V8

                            _schema_ok_to = (_gsum_doc.get("schema_sha256") == SCHEMA_SHA256_V8)
                        _gsum_ok = (
                            isinstance(_gsum_doc, dict)
                            and isinstance(_ck_m_to, dict)
                            and all(
                                isinstance(_ck_m_to.get(f"step_{int(st):06d}"), dict)
                                and _ck_m_to[f"step_{int(st):06d}"].get("step") == int(st)
                                for st in expected_save_steps
                            )
                            and int(_gsum_doc.get("world_size", -1)) == int(self.slot_size)
                            and _schema_ok_to
                            and _gsum_doc.get("use_proprio_width") is False
                            and _gsum_doc.get("u3_online") is True
                            and str(_gsum_doc.get("alpha_aug_mode", "")) == "online_range"
                            and _p0p5_cfg_matches_ode(_gsum_doc.get("af_ode_contract"), p_cfg)
                        )
                    except Exception:
                        _gsum_ok = False
                    prev_by_name = {str(it.get("name")): str(it.get("sha256", "")) for it in (prev_g_c.get("checkpoints") or []) if isinstance(it, dict)}
                    prev_g_ok = _gsum_ok and all(
                        _is_valid_sha256(prev_by_name.get(cp.name)) and sha256_file(cp) == prev_by_name.get(cp.name)
                        for cp in exp_ckpts_c
                    )
                if prev_g_c is None and _g_writer_record(
                    g_sum_c, str(cand.get("ckpt_sha256", "")), expected_save_steps,
                    int(self.slot_size), p_cfg, exp_ckpts_c
                ):
                    continue
                if prev_g_ok:
                    continue
                if (not g_sum_c.is_file()) and all(p.is_file() for p in exp_ckpts_c):
                    try:
                        self._run_monitored(
                            [
                                self.python_exe,
                                "scripts/train_gripper.py",
                                "--af-checkpoint", str(af_ckpt_c),
                                *_af_input_args(af_ckpt_c, str(cand["ckpt_sha256"])),
                                "--stage1-dir", str(stage2_dir),
                                "--ref-cache-dir", str(planner_cache_dir),
                                "--planner-checkpoint", str(locked_planner),
                                "--dino-dir", str(self.repo_dir / "models" / "dinov3"),
                                "--calvin-stats-path", str(self.repo_dir / "data" / "calvin" / "CALVIN_ABC.json"),
                                "--holdout-json-path", "",
                                "--out-dir", str(g_cand_dir),
                                "--refine-p0", str(int(p_cfg["refine_p0"])),
                                "--refine-p5", str(int(p_cfg["refine_p5"])),
                                "--res-alpha-p0", f"{float(p_cfg['res_alpha_p0']):g}",
                                "--res-alpha-p5", f"{float(p_cfg['res_alpha_p5']):g}",
                                "--noise-scale-f", f"{float(p_cfg['noise_scale_f']):g}",
                                "--noise-scale-a-p0", f"{float(p_cfg['noise_scale_a_p0']):g}",
                                "--noise-scale-a-p5", f"{float(p_cfg['noise_scale_a_p5']):g}",
                                "--ode-grid", "k4_front",
                                "--ode-solver", "euler",
                                "--antithetic-samples", "1",
                                "--split", "full",
                                "--allow-full-split-diag", "1",
                                "--epochs", "2",
                                "--save-fracs", "1.0,1.5,2.0",
                                "--use-proprio-width", "0",
                                "--u3-online", "1",
                                "--alpha-aug-mode", "online_range",
                                "--deterministic-train", "1",
                                "--eval-only-existing-ckpts", "1",
                            ],
                            cwd=self.repo_dir,
                            log_path=self.logs_dir / f"stage5_backfill_diag_{cname}.log",
                            env=self._base_env(gpu_slot=getattr(self, "gpu_slots", [["0"]])[0][:1], slot_idx=0, cache_tag_extra=f"s5_bf_{cname}"),
                            stage_label=f"stage5_backfill_diag_{cname}",
                            stall_timeout_s=1800.0,
                        )
                        if _g_writer_record(
                            g_sum_c, str(cand.get("ckpt_sha256", "")), expected_save_steps,
                            int(self.slot_size), p_cfg, exp_ckpts_c
                        ):
                            print(f"[Stage 5 TRAIN-ONLY] Backfilled missing diag summary for {cname} without retraining.", flush=True)
                            continue
                    except Exception as bf_exc:
                        print(f"[Stage 5 TRAIN-ONLY WARN] Diag backfill failed for {cname} ({bf_exc}); will retrain cleanly.", flush=True)
                if g_cand_dir.is_dir():
                    _archive_path_safe(g_cand_dir, self.archive_dir, f"stale_gripper_{cname}")
                grip_jobs.append(
                    {
                        "job_id": f"s5_train_gripper_{cname}",
                        "priority": 30 + idx,
                        "kind": "torchrun",
                        "nproc": int(self.slot_size),
                        "base_port": 29661 + idx,
                        "cmd": [
                            "scripts/train_gripper.py",
                            "--af-checkpoint", str(af_ckpt_c),
                            *_af_input_args(af_ckpt_c, str(cand["ckpt_sha256"])),
                            "--stage1-dir", str(stage2_dir),
                            "--ref-cache-dir", str(planner_cache_dir),
                            "--planner-checkpoint", str(locked_planner),
                            "--dino-dir", str(self.repo_dir / "models" / "dinov3"),
                            "--calvin-stats-path", str(self.repo_dir / "data" / "calvin" / "CALVIN_ABC.json"),
                            "--holdout-json-path", "",
                            "--out-dir", str(g_cand_dir),
                            "--refine-p0", str(int(p_cfg["refine_p0"])),
                            "--refine-p5", str(int(p_cfg["refine_p5"])),
                            "--res-alpha-p0", f"{float(p_cfg['res_alpha_p0']):g}",
                            "--res-alpha-p5", f"{float(p_cfg['res_alpha_p5']):g}",
                            "--noise-scale-f", f"{float(p_cfg['noise_scale_f']):g}",
                            "--noise-scale-a-p0", f"{float(p_cfg['noise_scale_a_p0']):g}",
                            "--noise-scale-a-p5", f"{float(p_cfg['noise_scale_a_p5']):g}",
                            "--ode-grid", "k4_front",
                            "--ode-solver", "euler",
                            "--antithetic-samples", "1",
                            "--split", "full",
                            "--allow-full-split-diag", "1",
                            "--epochs", "2",
                            "--save-fracs", "1.0,1.5,2.0",
                            "--batch-size", "16",
                            "--cache-batch-size", "64",
                            "--lr", "1e-4",
                            "--beta2", "0.98",
                            "--warmup-steps", "500",
                            "--weight-decay", "0.05",
                            "--grad-clip", "2.0",
                            "--ema-decay", "0.999",
                            "--pad-static", "10",
                            "--pad-wrist", "4",
                            "--photometric-prob", "0.0",
                            "--static-view-drop", "0.30",
                            "--use-proprio-width", "0",
                            "--u3-online", "1",
                            "--alpha-aug-mode", "online_range",
                            "--deterministic-train", "1",
                        ],
                        "cwd": str(self.repo_dir),
                        "log_rel": f"logs/stage5_train_gripper_{cname}.log",
                        "stage_label": f"stage5_train_gripper_{cname}",
                        "stall_timeout_s": 5400.0,
                        "retries": 1,
                    }
                )
            if grip_jobs:
                self._dispatch_parallel_jobs(grip_jobs, batch_label="stage5_train_only_no_egl")
            trained_grippers: Dict[str, Dict[str, Any]] = {}
            for cand, g_cand_dir, g_sum_c, exp_ckpts_c in cand_meta:
                cname = str(cand["name"])
                if not (g_sum_c.is_file() and all(p.is_file() for p in exp_ckpts_c)):
                    raise FileNotFoundError(f"Expected train-only Gripper v2 outputs missing under {g_cand_dir}")
                trained_grippers[cname] = {
                    "af_name": cname,
                    "af_ckpt": str(cand["ckpt_path"]),
                    "af_ckpt_sha256": str(cand["ckpt_sha256"]),
                    "g_run_dir": str(g_cand_dir),
                    "summary_path": str(g_sum_c),
                    "p0p5_cfg": dict(p_cfg),
                    "train_world_size": int(self.slot_size),
                    "expected_save_steps": list(expected_save_steps),
                    "checkpoints": _gripper_delivery_files(
                        exp_ckpts_c, g_sum_c, str(cand["ckpt_sha256"]),
                        just_trained=any(job["job_id"] == f"s5_train_gripper_{cname}" for job in grip_jobs),
                    ),
                }
            self.state["stage5_train_only_grippers"] = trained_grippers
            def _rel_to_work(path_str: str) -> str:
                try:
                    return str(Path(path_str).resolve().relative_to(self.work_dir.resolve())).replace("\\", "/")
                except Exception:
                    return str(path_str)

            pc_man_p_to = planner_cache_dir / "cache_manifest.json"
            pc_files_to = json.loads(pc_man_p_to.read_text(encoding="utf-8")).get("file_sha256", {}) if pc_man_p_to.is_file() else {}
            ud_npy_to = stage2_dir / "uD_cache_calvin" / "u_D.npy"
            ud_man_to = stage2_dir / "uD_cache_calvin" / "uD_cache_manifest.json"
            ud_sha_to = json.loads(ud_man_to.read_text(encoding="utf-8")).get("u_D_sha256", "") if ud_man_to.is_file() else ""
            pyproj_p = self.repo_dir / "pyproject.toml"
            cal_stats_p = self.repo_dir / "data" / "calvin" / "CALVIN_ABC.json"
            s1_ep2_p = Path(str(self.state["stage1"]["locked_planner_ckpt"]))
            s1_extra_shas = {
                fn: sha256_file(s1_ep2_p / fn)
                for fn in ("COMPLETED.json", "config.json")
                if (s1_ep2_p / fn).is_file()
            }
            for cname_g, tg_rec in trained_grippers.items():
                tg_rec["rel_g_run_dir"] = _rel_to_work(tg_rec["g_run_dir"])
                tg_rec["rel_summary_path"] = _rel_to_work(tg_rec["summary_path"])
                for cp_it in tg_rec["checkpoints"]:
                    cp_it["rel_path"] = _rel_to_work(cp_it["path"])
            manifest = {
                "mode": "train_only_no_egl",
                "run_tag": self.state["run_tag"],
                "work_dir": str(self.work_dir),
                "relative_paths_root": str(self.work_dir),
                "repo_git_sha": self._get_repo_git_sha(),
                "completed_utc": _utc_now(),
                "egl_fallback_reason": self.state.get("egl_fallback_reason", "explicit_train_only_no_egl"),
                "env_deps": {
                    "python_version": sys.version.split()[0],
                    "pyproject_sha256": sha256_file(pyproj_p) if pyproj_p.is_file() else "",
                },
                "stage0_assets": {
                    "stage0_fingerprint": self.state["stage0"].get("stage0_fingerprint", ""),
                    "n_total_windows": int(self.state["stage0"].get("n_total_windows", 0)),
                    "sequences_sha256": self._canonical_sequences_sha(),
                    "calvin_stats_sha256": sha256_file(cal_stats_p) if cal_stats_p.is_file() else "",
                },
                "stage1_planner": {
                    "locked_name": self.state["stage1"]["locked_name"],
                    "locked_planner_ckpt": self.state["stage1"]["locked_planner_ckpt"],
                    "rel_locked_planner_ckpt": _rel_to_work(self.state["stage1"]["locked_planner_ckpt"]),
                    "locked_planner_weights_sha256": self.state["stage1"]["locked_planner_weights_sha256"],
                    "aux_file_sha256": s1_extra_shas,
                },
                "stage2_full_assets": {
                    "stage2_fingerprint": self.state["stage2"]["stage2_fingerprint"],
                    "planner_cache_dir": str(planner_cache_dir),
                    "rel_planner_cache_dir": _rel_to_work(str(planner_cache_dir)),
                    "planner_cache_files_sha256": pc_files_to,
                    "ttok_path": self.state["stage2"]["ttok_path"],
                    "rel_ttok_path": _rel_to_work(self.state["stage2"]["ttok_path"]),
                    "ttok_file_sha256": self.state["stage2"]["ttok_file_sha256"],
                    "uD_npy_path": str(ud_npy_to),
                    "rel_uD_npy_path": _rel_to_work(str(ud_npy_to)),
                    "u_D_sha256": ud_sha_to,
                    "selected_k": self.state["stage2"]["selected_k"],
                    "sigma_f_full": self.state["stage2"]["sigma_f_full"],
                    "snr_ref_unclipped_full": self.state["stage2"]["snr_ref_unclipped_full"],
                },
                "stage3_af_candidates": [
                    {
                        "name": c["name"],
                        "design_label": c["design_label"],
                        "ckpt_path": c["ckpt_path"],
                        "rel_ckpt_path": _rel_to_work(c["ckpt_path"]),
                        "ckpt_sha256": c["ckpt_sha256"],
                        "expected_final_step": c["expected_final_step"],
                        "train_world_size": int(c.get("train_world_size") or self.slot_size),
                    }
                    for c in cands
                ],
                "stage5_gripper_v2_candidates": trained_grippers,
                "deferred_eval_command": (
                    f"ACTIONSKETCH_TRAIN_ONLY_NO_EGL=0 ACTIONSKETCH_EVAL_DEFERRED=1 RUN_BASELINES=0 NUM_GPUS=1 WORK_ROOT={self.work_dir} RUN_TAG={self.state['run_tag']} bash scripts/run_pipeline.sh local"
                ),
            }
            manifest_p = self.work_dir / "TRAIN_ONLY_MANIFEST.json"
            atomic_write_json(manifest_p, manifest)
            self.state["stage5"] = {
                "done": True,
                "status": "TRAIN_ONLY_DEFERRED_EVAL",
                "deferred_eval": True,
                "manifest_path": str(manifest_p),
                "gripper_p0p5_cfg": dict(p_cfg),
                "trained_candidates": list(trained_grippers.keys()),
            }
            s5_to_uploads: List[Tuple[Path, str]] = [(manifest_p, "TRAIN_ONLY_MANIFEST.json")]
            for cname_g, tg_rec in trained_grippers.items():
                sp_u = Path(str(tg_rec["summary_path"]))
                if sp_u.is_file():
                    s5_to_uploads.append((sp_u, f"stage5_train_only/{cname_g}/{sp_u.name}"))
                for cp_it in tg_rec["checkpoints"]:
                    cp_u = Path(str(cp_it["path"]))
                    if cp_u.is_file():
                        s5_to_uploads.append((cp_u, f"checkpoints/stage5_train_only/{cname_g}/{cp_u.name}"))
            self._save_and_report(
                f"Stage 5 TRAIN-ONLY complete: trained {len(trained_grippers)} Gripper v2 models -> {manifest_p.name}",
                extra_uploads=s5_to_uploads,
            )
            self._log_wandb_summary(
                run_name="stage5_train_only",
                group="pipeline_summary",
                metrics={
                    "stage5/train_only_complete": 1,
                    "stage5/n_trained_grippers": len(trained_grippers),
                    "stage3/n_trained_af": len(cands),
                },
                config={"trained_candidates": list(trained_grippers.keys())},
            )
            print(f"\n[TRAIN-ONLY COMPLETE] {json.dumps(manifest, indent=2)}\n", flush=True)
            return

        if bool(self.state["stage5"].get("deferred_eval")):
            self.state["stage5"]["done"] = False
            self.state["stage5"]["deferred_eval"] = False
            self.state["stage5"].pop("status", None)

        cur_af = str(self.state["stage3"].get("locked_af_ckpt", ""))
        cur_af_sha = str(self.state["stage3"].get("locked_af_ckpt_sha256", ""))
        if not cur_af_sha and Path(cur_af).is_file():
            cur_af_sha = sha256_file(Path(cur_af))
        cur_p0p5 = self.state["stage4"].get("locked_p0p5")
        allow_p5_fb = bool(getattr(self.args, "allow_p5only_fallback", False))
        _validate_stage4_p0p5_cfg(cur_p0p5, "stage5_input", allow_p5only=allow_p5_fb)
        top3_seeds = [int(x) for x in self.state["stage4"]["top3_seeds"]]
        remaining6_seeds = [int(s) for s in SEEDS_9 if int(s) not in top3_seeds]
        s5_upstream_fp = _canon_hash(
            {
                "af_ckpt_sha256": cur_af_sha,
                "locked_p0p5": cur_p0p5,
                "top3_seeds": top3_seeds,
            }
        )

        g_run_dir = self.runs_dir / "stage5_gripper_v2"
        if self.state["stage5"].get("upstream_s5_fp") not in (None, "", s5_upstream_fp):
            if getattr(self.args, "eval_deferred", False):
                raise RuntimeError("Deferred evaluation: Stage 5 input changed. Preserve G artifacts and verify AF, ODE and seed identities before migration.")
            print("[Stage 5] Upstream AF / p0p5 / top3 changed -> archiving stale Stage 5 directory (including C1 cache).", flush=True)
            _archive_path_safe(g_run_dir, self.archive_dir, "stale_stage5")
            self.state["stage5"] = {
                "done": False,
                "ckpts_eval": [],
                "decode_sweep": [],
                "final_9seed": {},
                "final_9seed_completed": {},
                "final_9seed_eval_dirs": {},
                "upstream_s5_fp": s5_upstream_fp,
            }
        self.state["stage5"]["upstream_s5_fp"] = s5_upstream_fp
        self.state["stage5"]["upstream_af_ckpt"] = cur_af
        self.state["stage5"]["upstream_af_ckpt_sha256"] = cur_af_sha
        self.state["stage5"]["upstream_p0p5"] = cur_p0p5

        expected_seed_keys = {str(s) for s in SEEDS_9}
        report_path = self.work_dir / "FINAL_REPORT.json"
        win_cfg_prev = self.state["stage5"].get("winning_config") or {}
        win_ckpt_prev = Path(str(win_cfg_prev.get("gripper_ckpt", ""))) if win_cfg_prev.get("gripper_ckpt") else None
        cur_deliv_prev = self._compute_verified_delivery_status(report_path, win_ckpt_prev)
        win_sha_matches_rep = False
        if report_path.is_file() and (win_ckpt_prev is not None and win_ckpt_prev.is_file()):
            try:
                rep_prev = json.loads(report_path.read_text(encoding="utf-8"))
                rep_prev_sha = rep_prev.get("stage5_af_plus_gripper_v2", {}).get("gripper_ckpt_sha256")
                rep_s3_tgt = rep_prev.get("stage3_af", {}).get("stage3_target_mean3")
                rep_s3_gate = rep_prev.get("stage3_af", {}).get("stage3_gate_passed")
                win_sha_matches_rep = (
                    rep_prev.get("run_tag") == self.state["run_tag"]
                    and rep_prev.get("stage3_af", {}).get("stage3_selection_detail", {}).get("rule_version") == STAGE3_SELECTION_RULE_VERSION
                    and rep_prev.get("stage3_af", {}).get("dual_a035_a100_ns1_mean3") == self.state["stage3"]["locked_mean3"]
                    and rep_prev.get("stage3_af", {}).get("dual_a035_a100_ns1_total_completed_3seeds") == self.state["stage3"]["locked_total_completed_3seeds"]
                    and rep_prev.get("stage3_af", {}).get("locked_name") == self.state["stage3"]["locked_name"]
                    and _is_valid_sha256(rep_prev_sha)
                    and sha256_file(win_ckpt_prev) == str(rep_prev_sha)
                    and (rep_s3_tgt is not None and abs(float(rep_s3_tgt) - float(self.args.af_target_mean3)) <= 1e-9)
                    and (bool(rep_s3_gate) == bool(self.state["stage3"].get("stage3_gate_passed", True)))
                )
            except Exception:
                win_sha_matches_rep = False
        _dp9_prev = self.state["stage5"].get("dp_only_matched_9seed")
        _dp9_state_ok = (
            isinstance(_dp9_prev, dict)
            and isinstance(win_cfg_prev, dict)
            and ("dp_margin" in win_cfg_prev)
            and ("tau_g" in win_cfg_prev)
            and abs(float(_dp9_prev.get("dp_margin", -999.0)) - float(win_cfg_prev["dp_margin"])) <= 1e-9
            and abs(float(_dp9_prev.get("tau_g", -999.0)) - float(win_cfg_prev["tau_g"])) <= 1e-9
            and set((_dp9_prev.get("seed_scores") or {}).keys()) == expected_seed_keys
            and set((_dp9_prev.get("seed_completed") or {}).keys()) == expected_seed_keys
            and set((_dp9_prev.get("eval_dirs") or {}).keys()) == expected_seed_keys
        )
        already_delivered = (
            self.state["stage5"].get("done")
            and win_sha_matches_rep
            and _dp9_state_ok
            and set(self.state["stage5"].get("final_9seed", {}).keys()) == expected_seed_keys
            and set(self.state["stage5"].get("final_9seed_completed", {}).keys()) == expected_seed_keys
            and cur_deliv_prev in ("DELIVERY_UPLOADED", "DELIVERY_DISABLED")
        )

        af_ckpt = Path(cur_af).resolve(strict=True)
        locked_planner = Path(self.state["stage1"]["locked_planner_ckpt"]).resolve(strict=True)
        planner_eval_dir = Path(self.state["stage1"]["locked_eval_dir"])
        stage2_dir = Path(self.state["stage2"]["stage1_assets_dir"]).resolve(strict=True)
        planner_cache_dir = Path(self.state["stage2"]["planner_cache_dir"]).resolve(strict=True)
        p_cfg = cur_p0p5
        af_9_edirs = self.state["stage4"]["step4c_eval_dirs"]

        delivery_only_resume = False
        if (
            self.state["stage5"].get("done")
            and _dp9_state_ok
            and (win_ckpt_prev is not None and win_ckpt_prev.is_file())
            and isinstance(win_cfg_prev, dict)
            and ("dp_margin" in win_cfg_prev)
            and ("tau_g" in win_cfg_prev)
            and ("tag" in win_cfg_prev)
            and set(self.state["stage5"].get("final_9seed", {}).keys()) == expected_seed_keys
            and set(self.state["stage5"].get("final_9seed_completed", {}).keys()) == expected_seed_keys
            and set(self.state["stage5"].get("final_9seed_eval_dirs", {}).keys()) == expected_seed_keys
        ):
            _s5_edirs_prev = self.state["stage5"].get("final_9seed_eval_dirs") or {}
            _dp9_edirs_prev = (_dp9_prev.get("eval_dirs") or {}) if isinstance(_dp9_prev, dict) else {}
            _exp_seq_s5 = self._canonical_sequences_sha()
            _all9_ok = True
            _v_final9: Dict[str, float] = {}
            _v_final9_comp: Dict[str, int] = {}
            for _s9 in SEEDS_9:
                _ev9 = Path(str(_s5_edirs_prev.get(str(_s9), "")))
                _sum9 = _ev9 / "SIM_SUMMARY.json"
                _dp_ev9 = Path(str(_dp9_edirs_prev.get(str(_s9), "")))
                _dp_sum9 = _dp_ev9 / "SIM_SUMMARY.json"
                if (not _sum9.is_file()) or (not _dp_sum9.is_file()):
                    _all9_ok = False
                    break
                try:
                    _val9, _tc9 = _validate_eval_summary_1000(
                        json.loads(_sum9.read_text(encoding="utf-8")),
                        f"stage5_delivery_resume_s{_s9}",
                        eval_dir=_ev9,
                        expected_sequences_sha=_exp_seq_s5,
                        expected_identity=self._af_eval_expected_identity(
                            af_ckpt=af_ckpt,
                            seed=_s9,
                            refine_p0=int(p_cfg["refine_p0"]),
                            refine_p5=int(p_cfg["refine_p5"]),
                            res_alpha_p0=float(p_cfg["res_alpha_p0"]),
                            res_alpha_p5=float(p_cfg["res_alpha_p5"]),
                            noise_scale_f=float(p_cfg["noise_scale_f"]),
                            noise_scale_a_p0=float(p_cfg["noise_scale_a_p0"]),
                            noise_scale_a_p5=float(p_cfg["noise_scale_a_p5"]),
                            gripper_ckpt=win_ckpt_prev,
                            gripper_dp_only=False,
                            gripper_dp_margin=float(win_cfg_prev["dp_margin"]),
                            gripper_tau_g=float(win_cfg_prev["tau_g"]),
                        ),
                    )
                    _validate_eval_summary_1000(
                        json.loads(_dp_sum9.read_text(encoding="utf-8")),
                        f"stage5_delivery_resume_dp_s{_s9}",
                        eval_dir=_dp_ev9,
                        expected_sequences_sha=_exp_seq_s5,
                        expected_identity=self._af_eval_expected_identity(
                            af_ckpt=af_ckpt,
                            seed=_s9,
                            refine_p0=int(p_cfg["refine_p0"]),
                            refine_p5=int(p_cfg["refine_p5"]),
                            res_alpha_p0=float(p_cfg["res_alpha_p0"]),
                            res_alpha_p5=float(p_cfg["res_alpha_p5"]),
                            noise_scale_f=float(p_cfg["noise_scale_f"]),
                            noise_scale_a_p0=float(p_cfg["noise_scale_a_p0"]),
                            noise_scale_a_p5=float(p_cfg["noise_scale_a_p5"]),
                            gripper_ckpt=None,
                            gripper_dp_only=True,
                            gripper_dp_margin=float(win_cfg_prev["dp_margin"]),
                            gripper_tau_g=float(win_cfg_prev["tau_g"]),
                        ),
                    )
                    _v_final9[str(_s9)] = _val9
                    _v_final9_comp[str(_s9)] = _tc9
                except Exception:
                    _all9_ok = False
                    break
            if _all9_ok:
                if (already_delivered and _v_final9_comp == self.state["stage5"]["final_9seed_completed"]
                        and _v_final9 == self.state["stage5"]["final_9seed"]):
                    print(f"[Stage 5] Verified 9 scores and delivery ({cur_deliv_prev}), skipping.", flush=True)
                    return
                delivery_only_resume = True
                best_g = dict(win_cfg_prev)
                win_g_ckpt = win_ckpt_prev.resolve()
                win_g_sha = sha256_file(win_g_ckpt)
                win_dm = float(best_g["dp_margin"])
                win_tg = float(best_g["tau_g"])
                final_9 = _v_final9
                final_9_comp = _v_final9_comp
                final_9_edirs = dict(_s5_edirs_prev)
                top3_seeds = list(self.state["stage4"]["top3_seeds"])
                remaining6_seeds = [int(s) for s in SEEDS_9 if int(s) not in {int(x) for x in top3_seeds}]
                print(
                    f"[Stage 5] Delivery/report-only resume verified (9/9 evals + {win_g_ckpt.name} intact); skipping Gripper retrain.",
                    flush=True,
                )
                self._finalize_stage5_report_and_delivery(
                    g_run_dir=g_run_dir,
                    planner_eval_dir=planner_eval_dir,
                    af_9_edirs=af_9_edirs,
                    cur_af_sha=cur_af_sha,
                    p_cfg=p_cfg,
                    top3_seeds=top3_seeds,
                    remaining6_seeds=remaining6_seeds,
                    best_g=best_g,
                    win_g_ckpt=win_g_ckpt,
                    win_g_sha=win_g_sha,
                    win_dm=win_dm,
                    win_tg=win_tg,
                    final_9=final_9,
                    final_9_comp=final_9_comp,
                    final_9_edirs=final_9_edirs,
                )
                return

        g_sum_p = g_run_dir / "gripper_v2_diag_summary.json"
        n_total_win = int(self.state["stage0"]["n_total_windows"])
        saved_g_ws = int(self.state["stage5"].get("train_world_size") or self.slot_size)
        saved_g_steps = self.state["stage5"].get("expected_save_steps")
        if isinstance(saved_g_steps, list) and saved_g_steps:
            expected_save_steps = [int(x) for x in saved_g_steps]
        else:
            steps_per_ep = n_total_win // (16 * saved_g_ws)
            expected_save_steps = sorted({max(1, int(math.ceil(f * steps_per_ep))) for f in (1.0, 1.5, 2.0)})
        expected_ckpt_paths = [g_run_dir / "checkpoints" / f"gripper_v2_step_{st:06d}.pt" for st in expected_save_steps]

        def _gripper_diag_summary_valid(sum_path: Path, exp_steps: Sequence[int], exp_ws: int) -> bool:
            if not sum_path.is_file():
                return False
            try:
                doc = json.loads(sum_path.read_text(encoding="utf-8"))
                if not isinstance(doc, dict):
                    return False
                ck_map_s = doc.get("checkpoints")
                if not isinstance(ck_map_s, dict) or not ck_map_s:
                    return False
                if not all(isinstance(ck_map_s.get(f"step_{int(st):06d}"), dict)
                           and ck_map_s[f"step_{int(st):06d}"].get("step") == int(st)
                           for st in exp_steps):
                    return False
                if doc.get("use_proprio_width") is not False:
                    return False
                if doc.get("u3_online") is not True:
                    return False
                if int(doc.get("world_size", -1)) != int(exp_ws):
                    return False
                if (self.repo_dir / "actionsketch" / "schema.py").is_file():
                    if str(self.repo_dir) not in sys.path:
                        sys.path.insert(0, str(self.repo_dir))
                    from actionsketch.schema import SCHEMA_SHA256_V8

                    if doc.get("schema_sha256") != SCHEMA_SHA256_V8:
                        return False
                ode_c = doc.get("af_ode_contract")
                if not isinstance(ode_c, dict) or (not _p0p5_cfg_matches_ode(ode_c, p_cfg)):
                    return False
                return True
            except Exception:
                return False

        def _promoted_g_valid() -> bool:
            return (_gripper_diag_summary_valid(g_sum_p, expected_save_steps, saved_g_ws)
                    and _verified_g_files(expected_ckpt_paths, self.state["stage5"].get("trained_file_sha256")))

        if (not self.state["stage5"].get("trained_file_sha256")
                and _gripper_diag_summary_valid(g_sum_p, expected_save_steps, saved_g_ws)
                and _g_writer_record(g_sum_p, cur_af_sha, expected_save_steps, saved_g_ws,
                                     p_cfg, expected_ckpt_paths)):
            self.state["stage5"]["trained_file_sha256"] = json.loads(
                g_sum_p.read_text(encoding="utf-8")
            )["trained_file_sha256"]
            self.state["stage5"]["train_world_size"] = int(saved_g_ws)
            self.state["stage5"]["expected_save_steps"] = list(expected_save_steps)
            self._write_state_if_unfrozen()
        if not _promoted_g_valid():
            pre_g_map = self.state.get("stage5_train_only_grippers") or {}
            pre_g = pre_g_map.get(str(self.state["stage3"].get("locked_name", "")))
            if (
                isinstance(pre_g, dict)
                and pre_g.get("af_ckpt_sha256") == cur_af_sha
                and _p0p5_cfg_matches_ode(pre_g.get("p0p5_cfg"), p_cfg)
            ):
                src_sum = Path(str(pre_g.get("summary_path", "")))
                src_items = [item for item in (pre_g.get("checkpoints") or []) if isinstance(item, dict)]
                src_ckpts = [Path(str(item.get("path", ""))) for item in src_items]
                pre_ws = int(pre_g.get("train_world_size") or self.slot_size)
                pre_steps_raw = pre_g.get("expected_save_steps")
                if isinstance(pre_steps_raw, list) and pre_steps_raw:
                    pre_save_steps = [int(x) for x in pre_steps_raw]
                else:
                    pre_spe = n_total_win // (16 * pre_ws)
                    pre_save_steps = sorted({max(1, int(math.ceil(f * pre_spe))) for f in (1.0, 1.5, 2.0)})
                pre_exp_names = {f"gripper_v2_step_{st:06d}.pt" for st in pre_save_steps}
                if (
                    _gripper_diag_summary_valid(src_sum, pre_save_steps, pre_ws)
                    and len(src_ckpts) == len(pre_save_steps)
                    and {p.name for p in src_ckpts} == pre_exp_names
                    and all(
                        p.is_file()
                        and _is_valid_sha256(item.get("sha256"))
                        and sha256_file(p) == str(item.get("sha256"))
                        for p, item in zip(src_ckpts, src_items)
                    )
                ):
                    (g_run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
                    for sp_g, item in zip(src_ckpts, src_items):
                        _copy_verified_atomically(sp_g, g_run_dir / "checkpoints" / sp_g.name, item["sha256"])
                    _copy_verified_atomically(src_sum, g_sum_p, sha256_file(src_sum))
                    expected_save_steps = list(pre_save_steps)
                    expected_ckpt_paths = [g_run_dir / "checkpoints" / f"gripper_v2_step_{st:06d}.pt" for st in expected_save_steps]
                    saved_g_ws = pre_ws
                    self.state["stage5"]["trained_file_sha256"] = {
                        p.name: item["sha256"] for p, item in zip(src_ckpts, src_items)
                    }
                    self.state["stage5"]["train_world_size"] = pre_ws
                    self.state["stage5"]["expected_save_steps"] = list(expected_save_steps)
                    self._write_state_if_unfrozen()
                    print(
                        f"[Stage 5] Reused pre-trained Gripper v2 checkpoints for {self.state['stage3'].get('locked_name')} "
                        f"(train_world_size={pre_ws}, exact ODE contract + SHA match -> skipping Gripper retrain).",
                        flush=True,
                    )

        if (not _promoted_g_valid()) and (not g_sum_p.is_file()) and all(cp.is_file() for cp in expected_ckpt_paths):
            try:
                self._run_monitored(
                    [
                        self.python_exe,
                        "scripts/train_gripper.py",
                        "--af-checkpoint", str(af_ckpt),
                        *_af_input_args(af_ckpt, cur_af_sha),
                        "--stage1-dir", str(stage2_dir),
                        "--ref-cache-dir", str(planner_cache_dir),
                        "--planner-checkpoint", str(locked_planner),
                        "--dino-dir", str(self.repo_dir / "models" / "dinov3"),
                        "--calvin-stats-path", str(self.repo_dir / "data" / "calvin" / "CALVIN_ABC.json"),
                        "--holdout-json-path", "",
                        "--out-dir", str(g_run_dir),
                        "--refine-p0", str(int(p_cfg["refine_p0"])),
                        "--refine-p5", str(int(p_cfg["refine_p5"])),
                        "--res-alpha-p0", f"{float(p_cfg['res_alpha_p0']):g}",
                        "--res-alpha-p5", f"{float(p_cfg['res_alpha_p5']):g}",
                        "--noise-scale-f", f"{float(p_cfg['noise_scale_f']):g}",
                        "--noise-scale-a-p0", f"{float(p_cfg['noise_scale_a_p0']):g}",
                        "--noise-scale-a-p5", f"{float(p_cfg['noise_scale_a_p5']):g}",
                        "--ode-grid", "k4_front",
                        "--ode-solver", "euler",
                        "--antithetic-samples", "1",
                        "--split", "full",
                        "--allow-full-split-diag", "1",
                        "--epochs", "2",
                        "--save-fracs", "1.0,1.5,2.0",
                        "--use-proprio-width", "0",
                        "--u3-online", "1",
                        "--alpha-aug-mode", "online_range",
                        "--deterministic-train", "1",
                        "--eval-only-existing-ckpts", "1",
                    ],
                    cwd=self.repo_dir,
                    log_path=self.logs_dir / "stage5_backfill_diag_v2.log",
                    env=self._base_env(gpu_slot=getattr(self, "gpu_slots", [["0"]])[0][:1], slot_idx=0, cache_tag_extra="s5_grip_bf"),
                    stage_label="stage5_backfill_diag_v2",
                    stall_timeout_s=1800.0,
                )
                if _gripper_diag_summary_valid(g_sum_p, expected_save_steps, saved_g_ws) and _g_writer_record(
                    g_sum_p, cur_af_sha, expected_save_steps, saved_g_ws, p_cfg, expected_ckpt_paths
                ):
                    self.state["stage5"]["trained_file_sha256"] = json.loads(
                        g_sum_p.read_text(encoding="utf-8")
                    )["trained_file_sha256"]
                    self.state["stage5"]["train_world_size"] = int(saved_g_ws)
                    self.state["stage5"]["expected_save_steps"] = list(expected_save_steps)
                    self._write_state_if_unfrozen()
                    print("[Stage 5] Backfilled missing Gripper diag summary from verified checkpoints without retraining.", flush=True)
            except Exception as bf_exc:
                if bool(getattr(self.args, "eval_deferred", False)):
                    raise RuntimeError(f"Deferred eval Gripper diag backfill failed: {bf_exc}") from bf_exc
                print(f"[Stage 5 WARN] Gripper diag backfill failed ({bf_exc}); will archive & retrain.", flush=True)

        if not _promoted_g_valid():
            if bool(getattr(self.args, "eval_deferred", False)):
                raise RuntimeError(
                    "Deferred evaluation requires a matching G summary and verified checkpoint files. "
                    "Check training world size, AF digest, ODE support, paths and recorded file hashes."
                )
            if g_sum_p.is_file() and all(cp.is_file() for cp in expected_ckpt_paths):
                raise RuntimeError("Existing G bundle lacks a valid provenance check. Restore its trusted training manifest before retrying.")
            steps_per_ep = n_total_win // (16 * int(self.slot_size))
            expected_save_steps = sorted({max(1, int(math.ceil(f * steps_per_ep))) for f in (1.0, 1.5, 2.0)})
            expected_ckpt_paths = [g_run_dir / "checkpoints" / f"gripper_v2_step_{st:06d}.pt" for st in expected_save_steps]
            self.state["stage5"]["train_world_size"] = int(self.slot_size)
            self.state["stage5"]["expected_save_steps"] = list(expected_save_steps)
            if g_sum_p.is_file():
                _archive_path_safe(g_sum_p, self.archive_dir, "stale_gripper_summary")
            if (g_run_dir / "checkpoints").is_dir():
                _archive_path_safe(g_run_dir / "checkpoints", self.archive_dir, "partial_gripper_ckpts")
            for sub_ev in ("eval_screen", "eval_decode", "eval_final_9seed"):
                if (g_run_dir / sub_ev).is_dir():
                    _archive_path_safe(g_run_dir / sub_ev, self.archive_dir, f"gripper_retrain_{sub_ev}")
            self.state["stage5"].update(
                {
                    "done": False,
                    "ckpts_eval": [],
                    "decode_sweep": [],
                    "final_9seed": {},
                    "final_9seed_completed": {},
                    "final_9seed_eval_dirs": {},
                    "final_9seed_cfg_sig": None,
                    "winning_config": None,
                }
            )
            self.state["stage5"].pop("trained_file_sha256", None)
            self._write_state_if_unfrozen()
            self._run_monitored(
                self._torchrun_cmd(
                    [
                        "scripts/train_gripper.py",
                        "--af-checkpoint", str(af_ckpt),
                    *_af_input_args(af_ckpt, cur_af_sha),
                        "--stage1-dir", str(stage2_dir),
                        "--ref-cache-dir", str(planner_cache_dir),
                        "--planner-checkpoint", str(locked_planner),
                        "--dino-dir", str(self.repo_dir / "models" / "dinov3"),
                        "--calvin-stats-path", str(self.repo_dir / "data" / "calvin" / "CALVIN_ABC.json"),
                        "--holdout-json-path", "",
                        "--out-dir", str(g_run_dir),
                        "--refine-p0", str(int(p_cfg["refine_p0"])),
                        "--refine-p5", str(int(p_cfg["refine_p5"])),
                        "--res-alpha-p0", f"{float(p_cfg['res_alpha_p0']):g}",
                        "--res-alpha-p5", f"{float(p_cfg['res_alpha_p5']):g}",
                        "--noise-scale-f", f"{float(p_cfg['noise_scale_f']):g}",
                        "--noise-scale-a-p0", f"{float(p_cfg['noise_scale_a_p0']):g}",
                        "--noise-scale-a-p5", f"{float(p_cfg['noise_scale_a_p5']):g}",
                        "--ode-grid", "k4_front",
                        "--ode-solver", "euler",
                        "--antithetic-samples", "1",
                        "--split", "full",
                        "--allow-full-split-diag", "1",
                        "--epochs", "2",
                        "--save-fracs", "1.0,1.5,2.0",
                        "--batch-size", "16",
                        "--cache-batch-size", "64",
                        "--lr", "1e-4",
                        "--beta2", "0.98",
                        "--warmup-steps", "500",
                        "--weight-decay", "0.05",
                        "--grad-clip", "2.0",
                        "--ema-decay", "0.999",
                        "--pad-static", "10",
                        "--pad-wrist", "4",
                        "--photometric-prob", "0.0",
                        "--static-view-drop", "0.30",
                        "--use-proprio-width", "0",
                        "--u3-online", "1",
                        "--alpha-aug-mode", "online_range",
                        "--deterministic-train", "1",
                    ],
                    master_port=29661,
                    nproc=int(self.slot_size),
                ),
                cwd=self.repo_dir,
                log_path=self.logs_dir / "stage5_train_gripper_v2.log",
                env=self._base_env(gpu_slot=self.gpu_slots[0], slot_idx=0, cache_tag_extra="s5_grip"),
                stage_label="stage5_train_gripper_v2",
                stall_timeout_s=5400.0,
            )

        eff_g_ws = int(self.state["stage5"].get("train_world_size") or saved_g_ws)
        self.state["stage5"]["train_world_size"] = eff_g_ws
        if not (_gripper_diag_summary_valid(g_sum_p, expected_save_steps, eff_g_ws)
                    and all(p.is_file() for p in expected_ckpt_paths)):
            raise FileNotFoundError(f"Expected Gripper v2 summary or 3 checkpoints missing under {g_run_dir}")
        self.state["stage5"]["trained_file_sha256"] = {
                p.name: sha256_file(p) for p in expected_ckpt_paths
            }
        s5_g_uploads: List[Tuple[Path, str]] = [(g_sum_p, f"stage5/{g_sum_p.name}")]
        s5_tail = _write_log_tail_snapshot(self.logs_dir / "stage5_train_gripper_v2.log")
        if s5_tail is not None:
            s5_g_uploads.append((s5_tail, "logs/stage5_train_gripper_v2.tail.log"))
        self._save_and_report(
            f"Stage 5 trained Gripper v2 (steps={expected_save_steps})",
            extra_uploads=s5_g_uploads,
        )

        ck_map: Dict[str, Dict[str, Any]] = {}
        b51_reqs: List[Dict[str, Any]] = []
        b51_acc: Dict[str, Dict[str, Any]] = {}

        self.state["stage5"].pop("dp_only_baseline", None)
        b51_acc["__dp_only__"] = {
            "kind": "control",
            "tag": "dp_only_m0p5_t4",
            "scores": {},
            "comps": {},
            "edirs": {},
            "uploads": [],
        }
        for seed in top3_seeds:
            ev_d = g_run_dir / "eval_control" / f"dp_only_m0p5_t4_s{seed}"
            ref_af = Path(af_9_edirs[str(seed)]) if str(seed) in af_9_edirs else None
            b51_reqs.append(
                {
                    "key": f"dp_only_s{seed}",
                    "group": "__dp_only__",
                    "af_ckpt": af_ckpt,
                    "eval_dir": ev_d,
                    "seed": seed,
                    "stage_subdir": "stage5_control",
                    "tag": "dp_only_m0p5_t4",
                    "refine_p0": int(p_cfg["refine_p0"]),
                    "refine_p5": int(p_cfg["refine_p5"]),
                    "res_alpha_p0": float(p_cfg["res_alpha_p0"]),
                    "res_alpha_p5": float(p_cfg["res_alpha_p5"]),
                    "noise_scale_f": float(p_cfg["noise_scale_f"]),
                    "noise_scale_a_p0": float(p_cfg["noise_scale_a_p0"]),
                    "noise_scale_a_p5": float(p_cfg["noise_scale_a_p5"]),
                    "gripper_ckpt": None,
                    "gripper_dp_only": True,
                    "gripper_dp_margin": 0.5,
                    "gripper_tau_g": 4.0,
                    "compare_to": [planner_eval_dir, ref_af],
                }
            )

        for cp in expected_ckpt_paths:
            cp_sha = sha256_file(cp)
            tag = f"{cp.stem}_m0p5_t4"
            b51_acc[tag] = {
                "kind": "screen",
                "tag": tag,
                "gripper_ckpt": str(cp),
                "gripper_ckpt_sha256": cp_sha,
                "scores": {},
                "comps": {},
                "edirs": {},
                "uploads": [],
            }
            for seed in top3_seeds:
                ev_d = g_run_dir / "eval_screen" / f"{tag}_s{seed}"
                ref_af = Path(af_9_edirs[str(seed)]) if str(seed) in af_9_edirs else None
                b51_reqs.append(
                    {
                        "key": f"{tag}_s{seed}",
                        "group": tag,
                        "af_ckpt": af_ckpt,
                        "eval_dir": ev_d,
                        "seed": seed,
                        "stage_subdir": "stage5_screen",
                        "tag": tag,
                        "refine_p0": int(p_cfg["refine_p0"]),
                        "refine_p5": int(p_cfg["refine_p5"]),
                        "res_alpha_p0": float(p_cfg["res_alpha_p0"]),
                        "res_alpha_p5": float(p_cfg["res_alpha_p5"]),
                        "noise_scale_f": float(p_cfg["noise_scale_f"]),
                        "noise_scale_a_p0": float(p_cfg["noise_scale_a_p0"]),
                        "noise_scale_a_p5": float(p_cfg["noise_scale_a_p5"]),
                        "gripper_ckpt": cp,
                        "gripper_dp_only": False,
                        "gripper_dp_margin": 0.5,
                        "gripper_tau_g": 4.0,
                        "compare_to": [planner_eval_dir, ref_af],
                    }
                )

        def _on_b51_done(_rk: str, r: Dict[str, Any], fin: Any) -> None:
            val, tot_c, _, ups, _ = fin
            grp = str(r["group"])
            sk = str(int(r["seed"]))
            acc = b51_acc[grp]
            acc["scores"][sk] = val
            acc["comps"][sk] = tot_c
            acc["edirs"][sk] = str(r["eval_dir"])
            acc["uploads"].extend(ups)
            if len(acc["comps"]) == len(top3_seeds):
                tot_top3 = int(sum(acc["comps"].values()))
                if acc["kind"] == "control":
                    self.state["stage5"]["dp_only_baseline"] = {
                        "tag": "dp_only_m0p5_t4",
                        "dp_margin": 0.5,
                        "tau_g": 4.0,
                        "seed_scores": acc["scores"],
                        "seed_completed": acc["comps"],
                        "total_completed_top3": tot_top3,
                        "eval_dirs": acc["edirs"],
                        "mean": round(tot_top3 / 3000.0, 4),
                    }
                    self._save_and_report(
                        f"Stage 5 control dp_only_m0p5_t4: tot3={tot_top3}/15000 top3_mean={self.state['stage5']['dp_only_baseline']['mean']:.4f}",
                        extra_uploads=acc["uploads"],
                    )
                else:
                    rec = {
                        "tag": acc["tag"],
                        "gripper_ckpt": acc["gripper_ckpt"],
                        "gripper_ckpt_sha256": acc["gripper_ckpt_sha256"],
                        "dp_margin": 0.5,
                        "tau_g": 4.0,
                        "seed_scores": acc["scores"],
                        "seed_completed": acc["comps"],
                        "total_completed_top3": tot_top3,
                        "eval_dirs": acc["edirs"],
                        "mean": round(tot_top3 / 3000.0, 4),
                    }
                    ck_map[acc["tag"]] = rec
                    self.state["stage5"]["ckpts_eval"] = list(ck_map.values())
                    self._save_and_report(
                        f"Stage 5 screen {acc['tag']}: tot3={tot_top3}/15000 top3_mean={rec['mean']:.4f}",
                        extra_uploads=acc["uploads"],
                    )
                acc["uploads"] = []

        if b51_reqs:
            self._eval_af_batch_parallel(b51_reqs, batch_label="stage5_ctrl_screen", on_req_done=_on_b51_done)

        active_ck_recs = [ck_map[f"{cp.stem}_m0p5_t4"] for cp in expected_ckpt_paths]
        best_g = max(active_ck_recs, key=lambda r: int(r["total_completed_top3"]))
        best_g_fixed_m0p5_t4 = dict(best_g)
        self.state["stage5"]["best_g_fixed_m0p5_t4"] = best_g_fixed_m0p5_t4
        best_g_ckpt = Path(best_g["gripper_ckpt"]).resolve(strict=True)
        best_g_ckpt_sha = sha256_file(best_g_ckpt)

        dec_map: Dict[str, Dict[str, Any]] = {}
        dec_grid = [
            (0.25, 4.0),
            (1.0, 4.0),
            (0.5, 3.0),
            (0.5, 2.5),
        ]
        b52_reqs: List[Dict[str, Any]] = []
        b52_acc: Dict[str, Dict[str, Any]] = {}
        for dm, tg in dec_grid:
            tag = f"dec_m{str(dm).replace('.', 'p')}_t{str(tg).replace('.', 'p')}"
            b52_acc[tag] = {
                "tag": tag,
                "dp_margin": dm,
                "tau_g": tg,
                "scores": {},
                "comps": {},
                "edirs": {},
                "uploads": [],
            }
            for seed in top3_seeds:
                ev_d = g_run_dir / "eval_decode" / f"{tag}_s{seed}"
                ref_af = Path(af_9_edirs[str(seed)]) if str(seed) in af_9_edirs else None
                b52_reqs.append(
                    {
                        "key": f"{tag}_s{seed}",
                        "group": tag,
                        "af_ckpt": af_ckpt,
                        "eval_dir": ev_d,
                        "seed": seed,
                        "stage_subdir": "stage5_decode",
                        "tag": tag,
                        "refine_p0": int(p_cfg["refine_p0"]),
                        "refine_p5": int(p_cfg["refine_p5"]),
                        "res_alpha_p0": float(p_cfg["res_alpha_p0"]),
                        "res_alpha_p5": float(p_cfg["res_alpha_p5"]),
                        "noise_scale_f": float(p_cfg["noise_scale_f"]),
                        "noise_scale_a_p0": float(p_cfg["noise_scale_a_p0"]),
                        "noise_scale_a_p5": float(p_cfg["noise_scale_a_p5"]),
                        "gripper_ckpt": best_g_ckpt,
                        "gripper_dp_only": False,
                        "gripper_dp_margin": dm,
                        "gripper_tau_g": tg,
                        "compare_to": [planner_eval_dir, ref_af],
                    }
                )

        def _on_b52_done(_rk: str, r: Dict[str, Any], fin: Any) -> None:
            val, tot_c, _, ups, _ = fin
            tag = str(r["group"])
            sk = str(int(r["seed"]))
            acc = b52_acc[tag]
            acc["scores"][sk] = val
            acc["comps"][sk] = tot_c
            acc["edirs"][sk] = str(r["eval_dir"])
            acc["uploads"].extend(ups)
            if len(acc["comps"]) == len(top3_seeds):
                tot_top3 = int(sum(acc["comps"].values()))
                cand = {
                    "tag": tag,
                    "gripper_ckpt": str(best_g_ckpt),
                    "gripper_ckpt_sha256": best_g_ckpt_sha,
                    "dp_margin": acc["dp_margin"],
                    "tau_g": acc["tau_g"],
                    "seed_scores": acc["scores"],
                    "seed_completed": acc["comps"],
                    "total_completed_top3": tot_top3,
                    "eval_dirs": acc["edirs"],
                    "mean": round(tot_top3 / 3000.0, 4),
                }
                dec_map[tag] = cand
                self.state["stage5"]["decode_sweep"] = list(dec_map.values())
                self._save_and_report(
                    f"Stage 5 decode {tag}: tot3={tot_top3}/15000 top3_mean={cand['mean']:.4f}",
                    extra_uploads=acc["uploads"],
                )
                acc["uploads"] = []

        if b52_reqs:
            self._eval_af_batch_parallel(b52_reqs, batch_label="stage5_decode", on_req_done=_on_b52_done)

        for dm, tg in dec_grid:
            tag = f"dec_m{str(dm).replace('.', 'p')}_t{str(tg).replace('.', 'p')}"
            cand = dec_map[tag]
            if int(cand["total_completed_top3"]) > int(best_g["total_completed_top3"]):
                best_g = cand

        win_g_ckpt = Path(best_g["gripper_ckpt"]).resolve(strict=True)
        win_g_sha = sha256_file(win_g_ckpt)
        win_dm = float(best_g["dp_margin"])
        win_tg = float(best_g["tau_g"])
        win_cfg_sig = _canon_hash({"gripper_ckpt_sha256": win_g_sha, "dp_margin": win_dm, "tau_g": win_tg})

        m_tag = f"dp_only_m{str(win_dm).replace('.', 'p')}_t{str(win_tg).replace('.', 'p')}"
        m_acc: Dict[str, Any] = {"scores": {}, "comps": {}, "edirs": {}, "uploads": []}
        if abs(win_dm - 0.5) <= 1e-9 and abs(win_tg - 4.0) <= 1e-9:
            dp_base_prev = self.state["stage5"].get("dp_only_baseline")
            if isinstance(dp_base_prev, dict):
                m_acc["scores"].update({str(k): float(v) for k, v in (dp_base_prev.get("seed_scores") or {}).items()})
                m_acc["comps"].update({str(k): int(v) for k, v in (dp_base_prev.get("seed_completed") or {}).items()})
                m_acc["edirs"].update({str(k): str(v) for k, v in (dp_base_prev.get("eval_dirs") or {}).items()})
        m_reqs: List[Dict[str, Any]] = []
        for seed in SEEDS_9:
            sk = str(int(seed))
            if sk in m_acc["comps"] and sk in m_acc["edirs"]:
                continue
            ev_d = g_run_dir / "eval_control" / f"{m_tag}_s{seed}"
            ref_af = Path(af_9_edirs[sk]) if sk in af_9_edirs else None
            m_reqs.append(
                {
                    "key": f"{m_tag}_s{seed}",
                    "af_ckpt": af_ckpt,
                    "eval_dir": ev_d,
                    "seed": seed,
                    "stage_subdir": "stage5_control_matched",
                    "tag": m_tag,
                    "refine_p0": int(p_cfg["refine_p0"]),
                    "refine_p5": int(p_cfg["refine_p5"]),
                    "res_alpha_p0": float(p_cfg["res_alpha_p0"]),
                    "res_alpha_p5": float(p_cfg["res_alpha_p5"]),
                    "noise_scale_f": float(p_cfg["noise_scale_f"]),
                    "noise_scale_a_p0": float(p_cfg["noise_scale_a_p0"]),
                    "noise_scale_a_p5": float(p_cfg["noise_scale_a_p5"]),
                    "gripper_ckpt": None,
                    "gripper_dp_only": True,
                    "gripper_dp_margin": win_dm,
                    "gripper_tau_g": win_tg,
                    "compare_to": [planner_eval_dir, ref_af],
                }
            )

        def _on_matched_dp_done(_rk: str, r: Dict[str, Any], fin: Any) -> None:
            val, tot_c, _, ups, _ = fin
            sk = str(int(r["seed"]))
            m_acc["scores"][sk] = val
            m_acc["comps"][sk] = tot_c
            m_acc["edirs"][sk] = str(r["eval_dir"])
            m_acc["uploads"].extend(ups)

        if m_reqs:
            self._eval_af_batch_parallel(m_reqs, batch_label="stage5_ctrl_matched", on_req_done=_on_matched_dp_done)

        m_top3_comps = {str(s): int(m_acc["comps"][str(s)]) for s in top3_seeds if str(s) in m_acc["comps"]}
        m_top3_scores = {str(s): float(m_acc["scores"][str(s)]) for s in top3_seeds if str(s) in m_acc["scores"]}
        m_top3_edirs = {str(s): str(m_acc["edirs"][str(s)]) for s in top3_seeds if str(s) in m_acc["edirs"]}
        tot_m3 = int(sum(m_top3_comps.values()))
        self.state["stage5"]["dp_only_matched_top3"] = {
            "tag": m_tag,
            "dp_margin": win_dm,
            "tau_g": win_tg,
            "seed_scores": m_top3_scores,
            "seed_completed": m_top3_comps,
            "total_completed_top3": tot_m3,
            "eval_dirs": m_top3_edirs,
            "mean": round(tot_m3 / 3000.0, 4),
        }
        m9_vals = [int(m_acc["comps"][str(s)]) / 1000.0 for s in SEEDS_9]
        m6_vals = [int(m_acc["comps"][str(s)]) / 1000.0 for s in remaining6_seeds]
        m9_mean = sum(m9_vals) / float(len(m9_vals))
        m6_mean = sum(m6_vals) / float(len(m6_vals))
        self.state["stage5"]["dp_only_matched_9seed"] = {
            "tag": m_tag,
            "dp_margin": win_dm,
            "tau_g": win_tg,
            "seed_scores": dict(m_acc["scores"]),
            "seed_completed": dict(m_acc["comps"]),
            "eval_dirs": dict(m_acc["edirs"]),
            "mean9": round(m9_mean, 4),
            "remaining6_mean": round(m6_mean, 4),
        }
        self._save_and_report(
            f"Stage 5 matched control {m_tag}: top3_mean={self.state['stage5']['dp_only_matched_top3']['mean']:.4f} "
            f"mean9={m9_mean:.4f} rem6={m6_mean:.4f}",
            extra_uploads=m_acc["uploads"],
        )

        valid_s5 = {str(s) for s in SEEDS_9}
        final_9: Dict[str, float] = {}
        final_9_comp: Dict[str, int] = {}
        final_9_edirs: Dict[str, str] = {}

        for k, v in best_g["seed_scores"].items():
            if str(k) not in valid_s5:
                continue
            final_9[str(k)] = float(v)
            final_9_comp[str(k)] = int(best_g["seed_completed"][str(k)])
            final_9_edirs[str(k)] = str(best_g["eval_dirs"][str(k)])
        self.state["stage5"]["final_9seed_cfg_sig"] = win_cfg_sig

        b53_reqs: List[Dict[str, Any]] = []
        for seed in SEEDS_9:
            sk = str(seed)
            if sk in final_9 and sk in final_9_comp:
                continue
            ev_d = g_run_dir / "eval_final_9seed" / f"{best_g['tag']}_s{seed}"
            ref_af = Path(af_9_edirs[sk]) if sk in af_9_edirs else None
            b53_reqs.append(
                {
                    "key": sk,
                    "af_ckpt": af_ckpt,
                    "eval_dir": ev_d,
                    "seed": seed,
                    "stage_subdir": "stage5_final9",
                    "tag": f"winning_{best_g['tag']}",
                    "refine_p0": int(p_cfg["refine_p0"]),
                    "refine_p5": int(p_cfg["refine_p5"]),
                    "res_alpha_p0": float(p_cfg["res_alpha_p0"]),
                    "res_alpha_p5": float(p_cfg["res_alpha_p5"]),
                    "noise_scale_f": float(p_cfg["noise_scale_f"]),
                    "noise_scale_a_p0": float(p_cfg["noise_scale_a_p0"]),
                    "noise_scale_a_p5": float(p_cfg["noise_scale_a_p5"]),
                    "gripper_ckpt": win_g_ckpt,
                    "gripper_dp_only": False,
                    "gripper_dp_margin": win_dm,
                    "gripper_tau_g": win_tg,
                    "compare_to": [planner_eval_dir, ref_af],
                }
            )

        def _on_b53_done(_rk: str, r: Dict[str, Any], fin: Any) -> None:
            val, tot_c, _, ups, _ = fin
            sk = str(int(r["seed"]))
            final_9[sk] = val
            final_9_comp[sk] = tot_c
            final_9_edirs[sk] = str(r["eval_dir"])
            self.state["stage5"]["final_9seed"] = final_9
            self.state["stage5"]["final_9seed_completed"] = final_9_comp
            self.state["stage5"]["final_9seed_eval_dirs"] = final_9_edirs
            self._save_and_report(
                f"Stage 5 final 9-seed progress ({len(final_9)}/9): s={sk} total={tot_c}/5000 avg_len={val:.4f}",
                extra_uploads=ups,
            )

        if b53_reqs:
            self._eval_af_batch_parallel(b53_reqs, batch_label="stage5_final9", on_req_done=_on_b53_done)

        self._finalize_stage5_report_and_delivery(
            g_run_dir=g_run_dir,
            planner_eval_dir=planner_eval_dir,
            af_9_edirs=af_9_edirs,
            cur_af_sha=cur_af_sha,
            p_cfg=p_cfg,
            top3_seeds=top3_seeds,
            remaining6_seeds=remaining6_seeds,
            best_g=best_g,
            win_g_ckpt=win_g_ckpt,
            win_g_sha=win_g_sha,
            win_dm=win_dm,
            win_tg=win_tg,
            final_9=final_9,
            final_9_comp=final_9_comp,
            final_9_edirs=final_9_edirs,
        )

    def _finalize_stage5_report_and_delivery(
        self,
        *,
        g_run_dir: Path,
        planner_eval_dir: Path,
        af_9_edirs: Dict[str, str],
        cur_af_sha: str,
        p_cfg: Dict[str, Any],
        top3_seeds: List[int],
        remaining6_seeds: List[int],
        best_g: Dict[str, Any],
        win_g_ckpt: Path,
        win_g_sha: str,
        win_dm: float,
        win_tg: float,
        final_9: Dict[str, float],
        final_9_comp: Dict[str, int],
        final_9_edirs: Dict[str, str],
    ) -> None:
        vals9 = [final_9_comp[str(s)] / 1000.0 for s in SEEDS_9]
        vals_sel3 = [final_9_comp[str(s)] / 1000.0 for s in top3_seeds]
        vals_rem6 = [final_9_comp[str(s)] / 1000.0 for s in remaining6_seeds]
        mean9 = sum(vals9) / float(len(vals9))
        std9 = math.sqrt(sum((v - mean9) ** 2 for v in vals9) / float(len(vals9)))
        mean_sel3 = sum(vals_sel3) / float(len(vals_sel3))
        mean_rem6 = sum(vals_rem6) / float(len(vals_rem6))
        std_rem6 = math.sqrt(sum((v - mean_rem6) ** 2 for v in vals_rem6) / float(len(vals_rem6)))

        planner_ref_map = {"base": str(planner_eval_dir)}
        paired_ci_vs_planner_9 = compute_paired_bootstrap_across_seeds(final_9_edirs, planner_ref_map, SEEDS_9, shared_single_ref=True)
        paired_ci_vs_planner_rem6 = compute_paired_bootstrap_across_seeds(final_9_edirs, planner_ref_map, remaining6_seeds, shared_single_ref=True)
        paired_ci_vs_af_9 = compute_paired_bootstrap_across_seeds(final_9_edirs, af_9_edirs, SEEDS_9, shared_single_ref=False)
        paired_ci_vs_af_rem6 = compute_paired_bootstrap_across_seeds(final_9_edirs, af_9_edirs, remaining6_seeds, shared_single_ref=False)

        def _try_paired_seeds(cand_ed: Any, ref_ed: Any, seed_list: Sequence[int]) -> Optional[Dict[str, Any]]:
            if not (isinstance(cand_ed, dict) and isinstance(ref_ed, dict)):
                return None
            if not all((str(s) in cand_ed and str(s) in ref_ed) for s in seed_list):
                return None
            try:
                return compute_paired_bootstrap_across_seeds(cand_ed, ref_ed, seed_list, shared_single_ref=False)
            except Exception:
                return None

        def _dp_rec_matches(rec: Any, dm: float, tg: float) -> bool:
            if not isinstance(rec, dict):
                return False
            try:
                return abs(float(rec.get("dp_margin", float("nan"))) - float(dm)) <= 1e-9 and abs(
                    float(rec.get("tau_g", float("nan"))) - float(tg)
                ) <= 1e-9
            except Exception:
                return False

        dp_only_fixed = self.state["stage5"].get("dp_only_baseline")
        best_g_fixed = self.state["stage5"].get("best_g_fixed_m0p5_t4")
        raw_dp_m3 = self.state["stage5"].get("dp_only_matched_top3")
        raw_dp_m9 = self.state["stage5"].get("dp_only_matched_9seed")
        if _dp_rec_matches(raw_dp_m3, win_dm, win_tg):
            dp_only_matched = raw_dp_m3
        elif abs(win_dm - 0.5) <= 1e-9 and abs(win_tg - 4.0) <= 1e-9 and _dp_rec_matches(dp_only_fixed, 0.5, 4.0):
            dp_only_matched = dp_only_fixed
        else:
            dp_only_matched = None
        dp_only_matched_9 = raw_dp_m9 if _dp_rec_matches(raw_dp_m9, win_dm, win_tg) else None
        paired_vs_dp_fixed_top3 = _try_paired_seeds(
            (best_g_fixed or {}).get("eval_dirs"),
            (dp_only_fixed or {}).get("eval_dirs"),
            top3_seeds,
        )
        paired_vs_dp_matched_top3 = _try_paired_seeds(
            final_9_edirs,
            (dp_only_matched or {}).get("eval_dirs"),
            top3_seeds,
        )
        paired_vs_dp_matched_9 = _try_paired_seeds(
            final_9_edirs,
            (dp_only_matched_9 or {}).get("eval_dirs"),
            SEEDS_9,
        )
        paired_vs_dp_matched_rem6 = _try_paired_seeds(
            final_9_edirs,
            (dp_only_matched_9 or {}).get("eval_dirs"),
            remaining6_seeds,
        )

        final_report: Dict[str, Any] = {
            "run_tag": self.state["run_tag"],
            "repo_git_sha": self._get_repo_git_sha(),
            "completed_utc": _utc_now(),
            "compute_status": "COMPUTE_COMPLETE",
            "delivery_status": "DELIVERY_DISABLED" if (not self.sync.enabled) else "SEE_DELIVERY_RECEIPT_JSON",
            "delivery_receipt_file": "DELIVERY_RECEIPT.json",
            "sequences_sha256": self._canonical_sequences_sha(),
            "stage1_planner": {
                "locked_name": self.state["stage1"]["locked_name"],
                "locked_ckpt": self.state["stage1"]["locked_planner_ckpt"],
                "locked_planner_weights_sha256": self.state["stage1"].get("locked_planner_weights_sha256"),
                "avg_len_1step_direct": self.state["stage1"]["locked_avg_len"],
                "total_completed_1step_direct": self.state["stage1"].get("locked_total_completed"),
            },
            "stage2_full_assets": {
                "stage2_fingerprint": self.state["stage2"].get("stage2_fingerprint"),
                "ttok_file_sha256": self.state["stage2"].get("ttok_file_sha256"),
                "selected_k": self.state["stage2"]["selected_k"],
                "selected_r2": self.state["stage2"]["selected_r2"],
                "selected_all_r2": self.state["stage2"]["selected_all_r2"],
                "sigma_f_full": self.state["stage2"]["sigma_f_full"],
                "snr_ref_unclipped_full": self.state["stage2"]["snr_ref_unclipped_full"],
            },
            "stage3_af": {
                "stage3_gate_passed": bool(self.state["stage3"].get("stage3_gate_passed", True)),
                "stage3_target_mean3": float(self.args.af_target_mean3),
                "target_avg_len_4p77": float(self.args.af_target_mean3),
                "hard_gate_4p65": float(STAGE3_CATASTROPHIC_FLOOR_MEAN3),
                "stage3_selection_status": self.state["stage3"].get("stage3_selection_status"),
                "stage3_selection_detail": self.state["stage3"].get("stage3_selection_detail"),
                "stage3_rescue_ran": bool(self.state["stage3"].get("stage3_rescue_ran", False)),
                "locked_name": self.state["stage3"]["locked_name"],
                "locked_ckpt": self.state["stage3"]["locked_af_ckpt"],
                "locked_ckpt_sha256": cur_af_sha,
                "dual_a035_a100_ns1_mean3": self.state["stage3"]["locked_mean3"],
                "dual_a035_a100_ns1_total_completed_3seeds": self.state["stage3"].get("locked_total_completed_3seeds"),
                "all_candidates_summary": [
                    {
                        "name": c["name"],
                        "design_label": c.get("design_label"),
                        "schedule_desc": c.get("schedule_desc"),
                        "total_completed_3seeds": c.get("total_completed_3seeds"),
                        "mean3": c.get("mean3"),
                        "passed_gate": c.get("passed_gate"),
                    }
                    for c in self.state["stage3"].get("candidates", [])
                ],
            },
            "stage4_af_p0p5": {
                "p5_control": self.state["stage4"].get("locked_p5"),
                "delta_p0p5_vs_p5only_3seed": self.state["stage4"].get("delta_p0p5_vs_p5only_3seed"),
                "locked_tag": self.state["stage4"].get("locked_p0p5_tag"),
                "config": p_cfg,
                "mean9": self.state["stage4"]["mean9"],
                "std9": self.state["stage4"]["std9"],
                "selection_top3_seeds": top3_seeds,
                "remaining6_seeds": remaining6_seeds,
                "per_seed": self.state["stage4"]["step4c_seeds"],
                "per_seed_completed": self.state["stage4"].get("step4c_completed"),
            },
            "stage5_af_plus_gripper_v2": {
                "winning_tag": best_g["tag"],
                "gripper_ckpt": str(win_g_ckpt),
                "gripper_ckpt_sha256": win_g_sha,
                "dp_margin": win_dm,
                "tau_g": win_tg,
                "dp_only_control_top3": dp_only_fixed,
                "fixed_dp_m0p5_t4_top3": {
                    "g_plus_dp": best_g_fixed,
                    "dp_only": dp_only_fixed,
                    "paired_bootstrap_g_vs_dp_only": paired_vs_dp_fixed_top3,
                },
                "tuned_dp_matched_top3": {
                    "dp_margin": win_dm,
                    "tau_g": win_tg,
                    "g_plus_dp_top3_mean": round(mean_sel3, 4),
                    "dp_only_matched": dp_only_matched,
                    "paired_bootstrap_g_vs_dp_only": paired_vs_dp_matched_top3,
                },
                "tuned_dp_matched_9seed": {
                    "dp_margin": win_dm,
                    "tau_g": win_tg,
                    "g_plus_dp_9seed_mean": round(mean9, 4),
                    "g_plus_dp_remaining6_mean": round(mean_rem6, 4),
                    "dp_only_matched_9seed": dp_only_matched_9,
                    "paired_bootstrap_g_vs_dp_only_9seed": paired_vs_dp_matched_9,
                    "paired_bootstrap_g_vs_dp_only_remaining6": paired_vs_dp_matched_rem6,
                },
                "seed_protocol_note": (
                    "All 9 seeds reuse the same 1000 CALVIN chains with distinct ODE noise seeds (not 9000 independent chains); "
                    "selection_top3 are in-sample selection seeds and remaining6 are locked-config fresh-noise repeats."
                ),
                "post_selection_9seed_mean": round(mean9, 4),
                "post_selection_9seed_std": round(std9, 4),
                "selection_top3_mean": round(mean_sel3, 4),
                "remaining6_inference_seed_mean": round(mean_rem6, 4),
                "remaining6_inference_seed_std": round(std_rem6, 4),
                "remaining6_mean": round(mean_rem6, 4),
                "remaining6_std": round(std_rem6, 4),
                "max_seed_score": round(max(vals9), 4),
                "per_seed": final_9,
                "per_seed_completed": final_9_comp,
                "paired_bootstrap_vs_planner_9seed": paired_ci_vs_planner_9,
                "paired_bootstrap_vs_planner_remaining6": paired_ci_vs_planner_rem6,
                "paired_bootstrap_vs_af_9seed": paired_ci_vs_af_9,
                "paired_bootstrap_vs_af_remaining6": paired_ci_vs_af_rem6,
            },
        }
        report_path = self.work_dir / "FINAL_REPORT.json"
        atomic_write_json(report_path, final_report)

        self.state["stage5"].update(
            {
                "done": True,
                "winning_config": best_g,
                "final_9seed": final_9,
                "final_9seed_completed": final_9_comp,
                "final_9seed_eval_dirs": final_9_edirs,
                "mean9": round(mean9, 4),
                "std9": round(std9, 4),
                "remaining6_mean": round(mean_rem6, 4),
                "remaining6_std": round(std_rem6, 4),
                "remaining6_inference_seed_mean": round(mean_rem6, 4),
                "remaining6_inference_seed_std": round(std_rem6, 4),
            }
        )
        self.state["current_stage"] = "complete"
        uploads: List[Tuple[Path, str]] = [
            (report_path, "FINAL_REPORT.json"),
            (win_g_ckpt, f"checkpoints/stage5_gripper_locked/{win_g_ckpt.name}"),
        ]
        self._save_and_report(
            f"ALL STAGES COMPLETE! post_sel_mean9={mean9:.4f}+/-{std9:.4f}, remaining6={mean_rem6:.4f}+/-{std_rem6:.4f}",
            extra_uploads=uploads,
        )
        self._log_wandb_summary(
            run_name="final_report",
            group="pipeline_summary",
            metrics={
                "final/stage1_planner_avg_len": float(self.state["stage1"].get("locked_avg_len") or 0.0),
                "final/stage3_af_dual_a035_a100_ns1_mean3": float(self.state["stage3"].get("locked_mean3") or 0.0),
                "final/stage4_af_p0p5_mean9": float(self.state["stage4"].get("mean9") or 0.0),
                "final/stage5_post_selection_9seed_mean": float(round(mean9, 4)),
                "final/stage5_post_selection_9seed_std": float(round(std9, 4)),
                "final/stage5_selection_top3_mean": float(round(mean_sel3, 4)),
                "final/stage5_remaining6_mean": float(round(mean_rem6, 4)),
                "final/stage5_remaining6_std": float(round(std_rem6, 4)),
                "final/stage5_max_seed_score": float(round(max(vals9), 4)),
            },
            config={
                "winning_tag": best_g["tag"],
                "dp_margin": win_dm,
                "tau_g": win_tg,
                "gripper_ckpt_sha256": win_g_sha,
            },
        )
        delivery_status = self._compute_verified_delivery_status(report_path, win_g_ckpt)
        receipt = {
            "run_tag": self.state["run_tag"],
            "utc": _utc_now(),
            "compute_status": "COMPUTE_COMPLETE",
            "delivery_status": delivery_status,
            "delivery_target": self._delivery_target(),
            "final_report_sha256": sha256_file(report_path),
            "winning_gripper_ckpt_sha256": win_g_sha,
            "pending_upload_count": len(self.state.get("pending_uploads", [])),
            "blocked_missing_count": len(self.state.get("blocked_missing_uploads", [])),
        }
        receipt_path = self.work_dir / "DELIVERY_RECEIPT.json"
        atomic_write_json(receipt_path, receipt)
        self.state["delivery_status"] = delivery_status
        self._write_state_if_unfrozen()
        self._render_status_md()
        if self.sync.enabled:
            prev_deliv = delivery_status
            self._save_and_report(
                f"Finalize delivery receipt ({delivery_status})",
                extra_uploads=[(receipt_path, "DELIVERY_RECEIPT.json")],
            )
            delivery_status = self._compute_verified_delivery_status(report_path, win_g_ckpt)
            receipt["delivery_status"] = delivery_status
            receipt["pending_upload_count"] = len(self.state.get("pending_uploads", []))
            receipt["blocked_missing_count"] = len(self.state.get("blocked_missing_uploads", []))
            atomic_write_json(receipt_path, receipt)
            self.state["delivery_status"] = delivery_status
            self._write_state_if_unfrozen()
            self._render_status_md()
            if prev_deliv != "DELIVERY_UPLOADED" and delivery_status == "DELIVERY_UPLOADED":
                self._save_and_report(
                    "Sync finalized DELIVERY_UPLOADED receipt",
                    extra_uploads=[(receipt_path, "DELIVERY_RECEIPT.json")],
                )
                delivery_status = self._compute_verified_delivery_status(report_path, win_g_ckpt)
                receipt["delivery_status"] = delivery_status
                receipt["pending_upload_count"] = len(self.state.get("pending_uploads", []))
                receipt["blocked_missing_count"] = len(self.state.get("blocked_missing_uploads", []))
                atomic_write_json(receipt_path, receipt)
                self.state["delivery_status"] = delivery_status
                self._write_state_if_unfrozen()
                self._render_status_md()
        print(f"\n[PIPELINE COMPLETE] {json.dumps(final_report, indent=2)}\n", flush=True)
        print(f"[DELIVERY RECEIPT] {json.dumps(receipt)}\n", flush=True)
        if (
            not getattr(self.args, "eval_deferred", False)
            and delivery_status in ("DELIVERY_UPLOADED", "DELIVERY_DISABLED")
            and (not self.state.get("pending_uploads"))
            and (not self.state.get("blocked_missing_uploads"))
        ):
            self._prune_stage5_post_delivery(g_run_dir, win_g_ckpt)

    def _prune_stage5_post_delivery(self, g_run_dir: Path, win_g_ckpt: Path) -> None:
        if not bool(self.args.prune_af_intermediate):
            return
        if self.state.get("pending_uploads") or self.state.get("blocked_missing_uploads"):
            return
        with self._primary_takeover_guard(exclusive=False):
            self._assert_still_primary()
            if not win_g_ckpt.is_file():
                return
            c1_dir_p = g_run_dir / "c1_fp64_cache"
            if c1_dir_p.is_dir():
                shutil.rmtree(c1_dir_p, ignore_errors=True)
                print(f"[Stage 5 DISK] Pruned temporary Gripper C1 FP64 cache {c1_dir_p}.", flush=True)
            g_cdir = g_run_dir / "checkpoints"
            if g_cdir.is_dir():
                pruned_g = 0
                for g_cp in g_cdir.glob("gripper_v2_step_*.pt"):
                    if g_cp.resolve() != win_g_ckpt.resolve():
                        g_cp.unlink(missing_ok=True)
                        pruned_g += 1
                if pruned_g > 0:
                    self.state.setdefault("stage5", {})["non_winners_pruned"] = True
                    self._write_state_if_unfrozen()
                    print(f"[Stage 5 DISK] Pruned {pruned_g} non-winning Gripper checkpoint(s) (kept {win_g_ckpt.name}).", flush=True)

    def _validate_stage_preconditions(self, stage_num: int) -> None:
        if stage_num >= 1:
            s0 = self.state.get("stage0", {})
            if (not s0.get("done")) or (not _is_valid_sha256(s0.get("stage0_fingerprint"))):
                raise RuntimeError(f"Cannot run stage {stage_num}: Stage 0 is not complete/verified!")
        if stage_num >= 2:
            s1 = self.state.get("stage1", {})
            if not s1.get("done") or not Path(str(s1.get("locked_planner_ckpt", ""))).is_dir():
                raise RuntimeError(f"Cannot run stage {stage_num}: Stage 1 Planner is not locked!")
            if self._is_train_only_no_egl() and bool(s1.get("deferred_eval")):
                if not _is_valid_sha256(s1.get("locked_planner_weights_sha256")):
                    raise RuntimeError(f"Cannot run stage {stage_num}: Stage 1 train-only planner SHA missing!")
            else:
                _raw_s1_avg = s1.get("locked_avg_len")
                l_avg = float(_raw_s1_avg) if _raw_s1_avg is not None else float("nan")
                _raw_s1_tot = s1.get("locked_total_completed")
                l_tot = int(_raw_s1_tot) if _raw_s1_tot is not None else (int(round(l_avg * 1000.0)) if math.isfinite(l_avg) else -1)
                l_name = str(s1.get("locked_name", ""))
                l_status = str(s1.get("status", ""))
                min_c = max(4550, int(round(float(self.args.planner_min_avg_len) * 1000.0)))
                max_c = int(round(float(self.args.planner_max_avg_len) * 1000.0))
                if not (
                    (min_c <= l_tot <= max_c)
                    or (l_status == "DEFERRED_EVAL_LOCKED" and l_tot >= 4550)
                    or (
                        (l_name == "fallback_v1_ep2" or l_name.startswith("local_override_"))
                        and bool(self.args.allow_fallback_outside_gate)
                        and l_tot >= 4550
                    )
                ):
                    raise RuntimeError(
                        f"Cannot run stage {stage_num}: Stage 1 locked planner total={l_tot} fails live gate [{min_c}, {max_c}]!"
                    )
        if stage_num >= 3:
            s2 = self.state.get("stage2", {})
            s1_sha = self.state.get("stage1", {}).get("locked_planner_weights_sha256")
            s0_fp = str(self.state.get("stage0", {}).get("stage0_fingerprint", ""))
            if (
                (not s2.get("done"))
                or s2.get("upstream_planner_weights_sha256") != s1_sha
                or s2.get("upstream_stage0_fp") != s0_fp
            ):
                raise RuntimeError(f"Cannot run stage {stage_num}: Stage 2 assets are missing or stale vs Stage 0/1!")
            pc_dir_s2 = Path(str(s2.get("planner_cache_dir", "")))
            ttok_p_s2 = Path(str(s2.get("ttok_path", "")))
            ttok_sha_s2 = str(s2.get("ttok_file_sha256", ""))
            if (not pc_dir_s2.is_dir()) or (not ttok_p_s2.is_file()) or not _is_valid_sha256(ttok_sha_s2):
                raise RuntimeError(f"Cannot run stage {stage_num}: Stage 2 planner_cache_dir or ttok_frozen.pt missing/SHA mismatch!")
            exp_win_p = int(self.state.get("stage0", {}).get("n_total_windows", 0) or 0)
            has_any_s2_manifest = (
                (self.data_cache_dir / "planner_cache" / "cache_manifest.json").is_file()
                or (self.runs_dir / "stage2_ttok" / "ttok_eval_report.json").is_file()
                or (self.runs_dir / "stage2_ttok" / "uD_cache_calvin" / "uD_cache_manifest.json").is_file()
            )
            if exp_win_p > 0 and has_any_s2_manifest:
                _, live_ttok, _, live_s2_fp = self._validate_stage2_artifacts_strict(exp_win_p, s0_fp, str(s1_sha or ""))
                if ttok_p_s2.resolve() == (self.runs_dir / "stage2_ttok" / "ttok_frozen.pt").resolve():
                    actual_ttok_sha = live_ttok["ttok_file_sha256"]
                else:
                    actual_ttok_sha = sha256_file(ttok_p_s2)
                if live_s2_fp != s2.get("stage2_fingerprint"):
                    raise RuntimeError(f"Cannot run stage {stage_num}: Stage 2 artifacts on disk disagree with stage2_fingerprint!")
            else:
                actual_ttok_sha = sha256_file(ttok_p_s2)
            if actual_ttok_sha != ttok_sha_s2:
                raise RuntimeError(f"Cannot run stage {stage_num}: Stage 2 ttok_frozen.pt SHA mismatch!")
        if stage_num >= 4:
            s3 = self.state.get("stage3", {})
            if self._is_train_only_no_egl() and bool(s3.get("deferred_eval")):
                if not s3.get("done") or not s3.get("candidates"):
                    raise RuntimeError(f"Cannot run stage {stage_num}: Stage 3 train-only AF candidates missing!")
                if s3.get("upstream_stage2_fp") != self.state.get("stage2", {}).get("stage2_fingerprint"):
                    raise RuntimeError(f"Cannot run stage {stage_num}: Stage 3 train-only AF is stale vs Stage 2 fingerprint!")
            else:
                locked_af_p4 = Path(str(s3.get("locked_af_ckpt", "")))
                if not s3.get("done") or not locked_af_p4.is_file():
                    raise RuntimeError(f"Cannot run stage {stage_num}: Stage 3 AF checkpoint is not locked!")
                s3_sha_exp = str(s3.get("locked_af_ckpt_sha256", ""))
                if (not _is_valid_sha256(s3_sha_exp)) or sha256_file(locked_af_p4) != s3_sha_exp:
                    raise RuntimeError(f"Cannot run stage {stage_num}: Stage 3 locked AF checkpoint SHA mismatch on disk!")
                l_name_4 = str(s3.get("locked_name", ""))
                l_rec_4 = next((c for c in s3.get("candidates", []) if c.get("name") == l_name_4), None)
                if not (isinstance(l_rec_4, dict) and isinstance(l_rec_4.get("spec"), dict)):
                    raise RuntimeError(
                        f"Cannot run stage {stage_num}: Stage 3 locked candidate metadata/spec missing for {l_name_4!r}!"
                    )
                want_det_4 = bool(getattr(self.args, "af_deterministic_train", 1))
                if l_rec_4.get("spec_fp") != _af_spec_fingerprint(l_rec_4["spec"], deterministic_train=want_det_4):
                    raise RuntimeError(
                        f"Cannot run stage {stage_num}: Stage 3 locked candidate spec_fp mismatches current contract!"
                    )
                if not _verify_af_ckpt_integrity(
                    locked_af_p4,
                    expected_step=int(l_rec_4["expected_final_step"]) if l_rec_4.get("expected_final_step") else None,
                    expected_spec=l_rec_4["spec"],
                    expected_world_size=int(l_rec_4.get("train_world_size") or self.slot_size),
                    expected_total_steps=int(l_rec_4["expected_final_step"]) if l_rec_4.get("expected_final_step") else None,
                    repo_dir=self.repo_dir,
                    expected_det=want_det_4,
                    allow_source_migration=True,
                ):
                    raise RuntimeError(
                        f"Cannot run stage {stage_num}: Stage 3 locked AF checkpoint fails integrity or determinism contract!"
                    )
                if s3.get("upstream_stage2_fp") != self.state.get("stage2", {}).get("stage2_fingerprint"):
                    raise RuntimeError(f"Cannot run stage {stage_num}: Stage 3 AF checkpoint is stale vs Stage 2 fingerprint!")
                if int(s3.get("stage3_selection_rule_version", -1)) != STAGE3_SELECTION_RULE_VERSION:
                    raise RuntimeError(
                        f"Cannot run stage {stage_num}: Stage 3 selection rule version mismatch "
                        f"(got {s3.get('stage3_selection_rule_version')!r}, expected {STAGE3_SELECTION_RULE_VERSION}); re-run Stage 3 first!"
                    )
                cat_sub = int(round(STAGE3_CATASTROPHIC_FLOOR_MEAN3 * 3000.0))
                l_tot = s3.get("locked_total_completed_3seeds")
                if l_tot is None or int(l_tot) < cat_sub:
                    raise RuntimeError(
                        f"Cannot run stage {stage_num}: Stage 3 locked AF total_completed={l_tot} fails catastrophic floor >= {cat_sub}!"
                    )
        if stage_num >= 5:
            s4 = self.state.get("stage4", {})
            if self._is_train_only_no_egl() and bool(s4.get("deferred_eval")):
                if not s4.get("done"):
                    raise RuntimeError("Cannot run stage 5: Stage 4 train-only marker missing!")
            else:
                if (not s4.get("done")) or s4.get("upstream_af_ckpt_sha256") != self.state.get("stage3", {}).get("locked_af_ckpt_sha256"):
                    raise RuntimeError("Cannot run stage 5: Stage 4 results are missing or stale vs Stage 3 locked AF checkpoint!")
                _validate_stage4_p0p5_cfg(
                    s4.get("locked_p0p5", {}),
                    "stage5_precondition",
                    allow_p5only=bool(getattr(self.args, "allow_p5only_fallback", False)),
                )

    def _signal_cluster_exit(self, *, ok: bool, error: str = "") -> None:
        if self.is_helper:
            return
        fname = "PIPELINE_DONE.json" if ok else "PIPELINE_FAILED.json"
        with self._primary_takeover_guard(exclusive=False):
            self._assert_still_primary()
            payload = {
                "session_id": self.session_id,
                "epoch": int(getattr(self, "_primary_epoch", 0) or 0),
                "job_id": str(getattr(self, "_alloc_job_id", "") or ""),
                "run_tag": self.state.get("run_tag", ""),
                "ok": bool(ok),
                "error": self._redact_secrets(error),
                "utc": _utc_now(),
            }
            if getattr(self, "_attempt_uuid", ""):
                payload["attempt_uuid"] = self._attempt_uuid
            terminal = self.cluster_dir / fname
            try:
                _retry_cluster_io(lambda: atomic_write_json(terminal, payload))
            except OSError as exc:
                try:
                    stored = json.loads(_retry_cluster_io(lambda: terminal.read_text(encoding="utf-8")))
                except FileNotFoundError:
                    stored = None
                except (OSError, ValueError):
                    raise exc
                if stored != payload:
                    if ok and stored is None:
                        failure = dict(payload, ok=False, error=self._redact_secrets(f"Completion write failed: {exc}"))
                        failed = self.cluster_dir / "PIPELINE_FAILED.json"
                        self._assert_still_primary()
                        with contextlib.suppress(OSError):
                            _retry_cluster_io(lambda: atomic_write_json(failed, failure))
                    raise
        if ok:
            t_wait = time.monotonic() + min(35.0, max(5.0, float(self._cluster_poll_s) * 20.0))
            while time.monotonic() < t_wait:
                if self._active_helper_slot_count() <= 0:
                    break
                time.sleep(min(0.5, max(0.05, float(self._cluster_poll_s))))

    def run(self) -> None:
        if self.is_helper:
            self._run_helper_worker_loop()
            return
        try:
            self._run_primary()
        except BaseException as exc:
            self._signal_cluster_exit(ok=False, error=f"{type(exc).__name__}: {exc}")
            raise
        self._signal_cluster_exit(ok=True)

    def _run_primary(self) -> None:
        want_deferred_transition = bool(getattr(self.args, "eval_deferred", False)) and bool(
            self.state.get("train_only_no_egl", False)
        )
        if want_deferred_transition:
            self._deferred_state_disk_freeze = True
            s0_chk = self.state.get("stage0", {})
            s1_chk = self.state.get("stage1", {})
            s2_chk = self.state.get("stage2", {})
            if (
                (not s0_chk.get("done"))
                or (not _is_valid_sha256(s0_chk.get("stage0_fingerprint")))
                or (not s1_chk.get("done"))
                or (not Path(str(s1_chk.get("locked_planner_ckpt", ""))).is_dir())
                or (not _is_valid_sha256(s1_chk.get("locked_planner_weights_sha256")))
                or (not s2_chk.get("done"))
                or (not _is_valid_sha256(s2_chk.get("stage2_fingerprint")))
            ):
                raise RuntimeError(
                    "Deferred eval preconditions failed before state transition: verified Stage 0/1/2 artifacts are incomplete (pipeline_state.json left unmodified)."
                )
        if bool(getattr(self.args, "train_only_no_egl", False)) and (not bool(getattr(self.args, "eval_deferred", False))):
            if not bool(self.state.get("train_only_no_egl", False)):
                self._activate_train_only_no_egl("explicit_train_only_no_egl")
        self.hf_sync.preflight_verify(self.state["run_tag"])
        self._flush_pending_uploads("resume_flush_pending_uploads")
        deferred_transition_pending = bool(want_deferred_transition)
        stages = [
            (0, self.run_stage0),
            (1, self.run_stage1),
            (2, self.run_stage2),
            (3, self.run_stage3),
            (4, self.run_stage4),
            (5, self.run_stage5),
        ]
        selected: List[Tuple[int, Any]] = []
        for s_num, fn in stages:
            if self.args.only_stage is not None and s_num != int(self.args.only_stage):
                continue
            if self.args.start_stage is not None and s_num < int(self.args.start_stage):
                continue
            if self.args.stop_after_stage is not None and s_num > int(self.args.stop_after_stage):
                continue
            selected.append((s_num, fn))
        if not selected:
            raise ValueError(
                f"Stage filters produced 0 stages to execute "
                f"(only={self.args.only_stage}, start={self.args.start_stage}, stop={self.args.stop_after_stage})!"
            )

        commit_stage = 0 if any(sn == 0 for sn, _ in selected) else selected[0][0]
        for s_num, fn in selected:
            try:
                self._validate_stage_preconditions(s_num)
                fn()
                if deferred_transition_pending and s_num == commit_stage:
                    prev_train_only = self.state.get("train_only_no_egl", True)
                    prev_dirty = self.state.get("status_dirty", False)
                    self.state["train_only_no_egl"] = False
                    self.state["status_dirty"] = True
                    try:
                        atomic_write_json(self.state_path, self.state)
                    except BaseException:
                        self.state["train_only_no_egl"] = prev_train_only
                        self.state["status_dirty"] = prev_dirty
                        raise
                    self._deferred_state_disk_freeze = False
                    deferred_transition_pending = False
            except (Exception, SystemExit) as exc:
                if deferred_transition_pending:
                    self.state["train_only_no_egl"] = True
                    self._deferred_state_disk_freeze = True
                    deferred_transition_pending = False
                tb = self._redact_secrets(traceback.format_exc())
                err_p = self.logs_dir / f"ERROR_stage{s_num}.txt"
                atomic_write_text(err_p, tb)
                err_uploads: List[Tuple[Path, str]] = [(err_p, f"errors/ERROR_stage{s_num}.txt")]
                if self._active_child_log is not None and self._active_child_log.is_file():
                    fail_tail = _write_log_tail_snapshot(self._active_child_log)
                    if fail_tail is not None:
                        safe_lbl = re.sub(r"[^A-Za-z0-9._-]+", "_", self._active_stage_label or self._active_child_log.stem)
                        err_uploads.append((fail_tail, f"errors/FAIL_{safe_lbl}.tail.log"))
                self._active_child_log = None
                self._active_stage_label = ""
                try:
                    self._save_and_report(
                        f"FAILED in stage {s_num}: {type(exc).__name__}: {self._redact_secrets(str(exc))}",
                        extra_uploads=err_uploads,
                    )
                except Exception as rep_exc:
                    print(f"[SYNC WARN] Failed to upload failure report: {self._redact_secrets(str(rep_exc))}", flush=True)
                self._signal_cluster_exit(ok=False, error=f"stage {s_num} {type(exc).__name__}: {exc}")
                raise
            if self.args.stop_after_stage is not None and s_num >= int(self.args.stop_after_stage) and s_num < 5:
                flushed_stop = self._flush_pending_uploads(f"post_stage{s_num}_flush")
                if self.sync.enabled and (
                    (not flushed_stop)
                    or bool(self.state.get("pending_uploads"))
                    or bool(self.state.get("blocked_missing_uploads"))
                ):
                    raise RuntimeError(
                        f"REMOTE_DELIVERY_INCOMPLETE: reached --stop-after-stage {self.args.stop_after_stage} "
                        f"with pending={len(self.state.get('pending_uploads', []))}, blocked={len(self.state.get('blocked_missing_uploads', []))}."
                    )
                print(f"[STOP] Reached --stop-after-stage {self.args.stop_after_stage}; exiting cleanly.", flush=True)
                return
        flushed = self._flush_pending_uploads("final_flush_pending_uploads")
        report_p = self.work_dir / "FINAL_REPORT.json"
        ran_stage5 = any(sn == 5 for sn, _ in selected)
        is_full_run_done = (
            ran_stage5
            and bool(self.state.get("stage5", {}).get("done"))
            and report_p.is_file()
        )
        receipt_synced = True
        final_deliv = "DELIVERY_DISABLED" if (not self.sync.enabled) else "DELIVERY_PENDING"
        if is_full_run_done:
            try:
                rep_doc = json.loads(report_p.read_text(encoding="utf-8"))
                win_cfg = self.state.get("stage5", {}).get("winning_config") or {}
                win_g_p = Path(str(win_cfg.get("gripper_ckpt", ""))) if win_cfg.get("gripper_ckpt") else None
                rep_g_sha = rep_doc.get("stage5_af_plus_gripper_v2", {}).get("gripper_ckpt_sha256")
                matches_cur = (
                    rep_doc.get("run_tag") == self.state["run_tag"]
                    and (win_g_p is not None and win_g_p.is_file())
                    and rep_g_sha == sha256_file(win_g_p)
                )
            except Exception:
                matches_cur = False
                win_g_p = None
            if matches_cur:
                deliv = self._compute_verified_delivery_status(report_p, win_g_p)
                final_deliv = deliv
                receipt = {
                    "run_tag": self.state["run_tag"],
                    "utc": _utc_now(),
                    "compute_status": "COMPUTE_COMPLETE",
                    "delivery_status": deliv,
                    "delivery_target": self._delivery_target(),
                    "final_report_sha256": sha256_file(report_p),
                    "winning_gripper_ckpt_sha256": sha256_file(win_g_p) if (win_g_p and win_g_p.is_file()) else None,
                    "pending_upload_count": len(self.state.get("pending_uploads", [])),
                    "blocked_missing_count": len(self.state.get("blocked_missing_uploads", [])),
                }
                receipt_p = self.work_dir / "DELIVERY_RECEIPT.json"
                receipt_already_synced = False
                if receipt_p.is_file() and deliv in ("DELIVERY_UPLOADED", "DELIVERY_DISABLED"):
                    try:
                        old_rcpt = json.loads(receipt_p.read_text(encoding="utf-8"))
                        if (
                            old_rcpt.get("run_tag") == receipt["run_tag"]
                            and old_rcpt.get("delivery_status") == deliv
                            and old_rcpt.get("final_report_sha256") == receipt["final_report_sha256"]
                            and old_rcpt.get("winning_gripper_ckpt_sha256") == receipt["winning_gripper_ckpt_sha256"]
                            and old_rcpt.get("pending_upload_count") == 0
                            and old_rcpt.get("blocked_missing_count") == 0
                        ):
                            if not self.sync.enabled:
                                receipt_already_synced = True
                            else:
                                rcpt_rec = self.state.get("uploaded_manifest", {}).get("DELIVERY_RECEIPT.json")
                                if (
                                    isinstance(rcpt_rec, dict)
                                    and rcpt_rec.get("target") == self._delivery_target()
                                    and rcpt_rec.get("sha256") == sha256_file(receipt_p)
                                ):
                                    receipt_already_synced = True
                    except Exception:
                        receipt_already_synced = False
                if not receipt_already_synced:
                    atomic_write_json(receipt_p, receipt)
                    self.state["delivery_status"] = deliv
                    self._write_state_if_unfrozen()
                    self._render_status_md()
                    if self.sync.enabled and deliv == "DELIVERY_UPLOADED":
                        receipt_synced = self._save_and_report(
                            "Sync verified DELIVERY_RECEIPT.json",
                            extra_uploads=[(receipt_p, "DELIVERY_RECEIPT.json")],
                        )
                        final_deliv = self._compute_verified_delivery_status(report_p, win_g_p)
                        if (not receipt_synced) or final_deliv != "DELIVERY_UPLOADED":
                            final_deliv = "DELIVERY_PENDING" if (not self.state.get("blocked_missing_uploads")) else "DELIVERY_BLOCKED"
                            receipt["delivery_status"] = final_deliv
                            receipt["pending_upload_count"] = len(self.state.get("pending_uploads", []))
                            receipt["blocked_missing_count"] = len(self.state.get("blocked_missing_uploads", []))
                            atomic_write_json(receipt_p, receipt)
                            self.state["delivery_status"] = final_deliv
                            self._write_state_if_unfrozen()
                            self._render_status_md()
                if (
                    final_deliv in ("DELIVERY_UPLOADED", "DELIVERY_DISABLED")
                    and (not self.state.get("pending_uploads"))
                    and (not self.state.get("blocked_missing_uploads"))
                    and win_g_p is not None
                ):
                    self._prune_stage5_post_delivery(self.runs_dir / "stage5_gripper_v2", win_g_p)
        if self.sync.enabled and (
            (not flushed)
            or (not receipt_synced)
            or (is_full_run_done and final_deliv != "DELIVERY_UPLOADED")
            or bool(self.state.get("pending_uploads"))
            or bool(self.state.get("blocked_missing_uploads"))
        ):
            raise RuntimeError(
                f"REMOTE_DELIVERY_INCOMPLETE: compute finished but remote delivery is not verified "
                f"(delivery_status={final_deliv}, flushed={flushed}, receipt_synced={receipt_synced}, "
                f"pending={len(self.state.get('pending_uploads', []))}, blocked={len(self.state.get('blocked_missing_uploads', []))}). "
                "Re-run the same command to retry remaining uploads."
            )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--hf-repo-id", type=str, default="ZHOURU1/ActionSketch")
    ap.add_argument("--hf-revision", type=str, default="main")
    ap.add_argument("--hf-max-workers", type=int, default=12)
    ap.add_argument("--results-hf-repo", type=str, default="")
    ap.add_argument("--skip-hf-results-upload", action="store_true")
    ap.add_argument("--ms-repo-id", type=str, default="")
    ap.add_argument("--fallback-ms-path", type=str, default=FALLBACK_PLANNER_MS_ROOT)
    ap.add_argument("--fallback-hf-repo", type=str, default="")
    ap.add_argument("--fallback-hf-path", type=str, default="")
    ap.add_argument("--run-tag", type=str, default="")
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--cluster-role", type=str, default="auto", choices=("auto", "primary", "helper"))
    ap.add_argument("--allow-non-8gpu", action="store_true")
    ap.add_argument("--strict-git-sha", type=int, default=0, choices=(0, 1))
    ap.add_argument("--planner-min-avg-len", type=float, default=4.55)
    ap.add_argument("--planner-max-avg-len", type=float, default=5.0)
    ap.add_argument("--allow-fallback-outside-gate", action="store_true")
    ap.add_argument("--prune-failed-planner-exports", type=int, default=1, choices=(0, 1))
    ap.add_argument("--upload-planner-weights", type=int, default=0, choices=(0, 1))
    ap.add_argument("--af-target-mean3", type=float, default=4.77)
    ap.add_argument("--af-rescue-gain-margin", type=float, default=0.011)
    ap.add_argument("--allow-stage3-best-on-miss", action="store_true")
    ap.add_argument("--allow-p5only-fallback", action="store_true")
    ap.add_argument("--prune-af-intermediate", type=int, default=0, choices=(0, 1))
    ap.add_argument("--af-deterministic-train", type=int, default=1, choices=(0, 1))
    ap.add_argument("--cleanup-raw-parts", type=int, default=0, choices=(0, 1))
    ap.add_argument("--skip-hf-download", action="store_true")
    ap.add_argument("--skip-egl-smoke", action="store_true")
    ap.add_argument("--train-only-no-egl", action="store_true")
    ap.add_argument("--auto-train-only-on-egl-fail", type=int, default=0, choices=(0, 1))
    ap.add_argument("--eval-deferred", action="store_true")
    ap.add_argument("--rebase-work-root", type=str, default="")
    ap.add_argument("--skip-ms-upload", action="store_true")
    ap.add_argument("--start-stage", type=int, default=None, choices=(0, 1, 2, 3, 4, 5))
    ap.add_argument("--only-stage", type=int, default=None, choices=(0, 1, 2, 3, 4, 5))
    ap.add_argument("--stop-after-stage", type=int, default=None, choices=(0, 1, 2, 3, 4, 5))
    return ap.parse_args()


def main() -> None:
    def _on_external_stop(signum: int, _frame: Any) -> None:
        raise PipelineStop(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _on_external_stop)
    args = parse_args()
    runner = ActionSketchH100Pipeline(args)
    try:
        runner.run()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
