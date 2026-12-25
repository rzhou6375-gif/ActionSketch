from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

EP_LEN: int = 360
SEQ_LEN: int = 5
INITIAL_KEYS: Tuple[str, ...] = (
    "led",
    "lightbulb",
    "slider",
    "drawer",
    "red_block",
    "blue_block",
    "pink_block",
    "grasped",
)
BLOCK_NAMES: Tuple[str, ...] = ("block_red", "block_blue", "block_pink")
LEFT_FINGER_LINKS = frozenset((9, 10))
RIGHT_FINGER_LINKS = frozenset((11, 12))

DEFAULT_MAGVIT_DIR = Path(os.environ.get("ACTIONSKETCH_MAGVIT_DIR", "checkpoints/magvitv2"))
DEFAULT_TOKENIZER_DIR = Path(os.environ.get("ACTIONSKETCH_TOKENIZER_DIR", "checkpoints/MMaDA-8B-Base"))
DEFAULT_SEQUENCES_JSON = Path(os.environ.get("ACTIONSKETCH_SEQUENCES_JSON", "data/calvin/sequences_original1000.json"))
DEFAULT_CALVIN_ENV_DIR = Path(os.environ.get("CALVIN_ENV_DIR", "third_party/calvin/calvin_env"))
DEFAULT_CALVIN_MODELS_DIR = Path(os.environ.get("CALVIN_MODELS_DIR", "third_party/calvin/calvin_models"))
DEFAULT_CALVIN_DATA_DIR = Path(os.environ.get("CALVIN_VAL_DIR", "data/calvin/validation"))
DEFAULT_EGL_DISPATCH = os.environ.get("ACTIONSKETCH_EGL_DISPATCH", "")


def canonical_chain_key(
    initial_state: Dict[str, Any], tasks_5: Sequence[str]
) -> Tuple[Tuple[Tuple[str, Any], ...], Tuple[str, ...]]:
    if set(initial_state.keys()) != set(INITIAL_KEYS):
        raise ValueError(f"Unexpected CALVIN initial_state keys: {sorted(initial_state.keys())}")
    if len(tasks_5) != SEQ_LEN:
        raise ValueError(f"Expected {SEQ_LEN} tasks per chain, got {len(tasks_5)}")
    canon_st = tuple(
        (k, int(initial_state[k]) if isinstance(initial_state[k], (int, np.integer)) else str(initial_state[k]))
        for k in INITIAL_KEYS
    )
    canon_tasks = tuple(str(t) for t in tasks_5)
    return canon_st, canon_tasks


def canonical_sequences_sha256(sequences: Sequence[Dict[str, Any]]) -> str:
    normalized = [
        {
            "initial_state": {
                k: (
                    int(row["initial_state"][k])
                    if isinstance(row["initial_state"][k], (int, np.integer))
                    else str(row["initial_state"][k])
                )
                for k in INITIAL_KEYS
            },
            "tasks": [str(t) for t in row["tasks"]],
        }
        for row in sequences
    ]
    blob = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def load_calvin_sequences_json(path: Union[str, Path]) -> List[Dict[str, Any]]:
    p = Path(path).resolve(strict=True)
    doc = json.loads(p.read_text(encoding="utf-8"))
    exp_sha = None
    if isinstance(doc, list):
        raw_seqs = doc
    elif isinstance(doc, dict) and isinstance(doc.get("sequences"), list):
        raw_seqs = doc["sequences"]
        exp_sha = doc.get("sequences_sha256") or doc.get("sha256")
    else:
        raise ValueError(f"Unsupported CALVIN sequences JSON format in {p}")

    seqs: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_seqs):
        st = row.get("initial_state", {}) if isinstance(row, dict) else {}
        tasks = row.get("tasks", []) if isinstance(row, dict) else []
        if not isinstance(st, dict) or set(st.keys()) != set(INITIAL_KEYS) or len(tasks) != SEQ_LEN:
            raise ValueError(f"Malformed CALVIN chain at index {idx} in {p}")
        canon_st = {
            k: (int(st[k]) if isinstance(st[k], (int, np.integer)) else str(st[k]))
            for k in INITIAL_KEYS
        }
        seqs.append({"initial_state": canon_st, "tasks": [str(t) for t in tasks]})

    if exp_sha is not None:
        actual_sha = canonical_sequences_sha256(seqs)
        if actual_sha != exp_sha:
            raise ValueError(f"Sequences SHA-256 mismatch in {p}: {actual_sha} != {exp_sha}")
    return seqs


class CalvinEnvHelpers:
    def __init__(
        self,
        calvin_env_dir: Union[str, Path] = DEFAULT_CALVIN_ENV_DIR,
        calvin_models_dir: Union[str, Path] = DEFAULT_CALVIN_MODELS_DIR,
        calvin_data_dir: Union[str, Path] = DEFAULT_CALVIN_DATA_DIR,
    ) -> None:
        self.calvin_env_dir = Path(calvin_env_dir).resolve()
        self.calvin_models_dir = Path(calvin_models_dir).resolve()
        self.calvin_data_dir = Path(calvin_data_dir).resolve()
        for p in (self.calvin_env_dir / "tacto", self.calvin_env_dir, self.calvin_models_dir):
            ps = str(p)
            if p.exists() and ps not in sys.path:
                sys.path.insert(0, ps)

    def make_environment(self):
        import hydra
        from omegaconf import OmegaConf
        from calvin_env.envs.play_table_env import get_env

        env = get_env(self.calvin_data_dir, show_gui=False)
        conf_dir = self.calvin_models_dir / "conf"
        task_cfg = OmegaConf.load(conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml")
        oracle = hydra.utils.instantiate(task_cfg)
        annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")
        return env, oracle, annotations

    def initial_observation(self, initial_state: Dict[str, Any]):
        from calvin_agent.evaluation.utils import get_env_state_for_initial_condition

        return get_env_state_for_initial_condition(initial_state)

    def evaluate_chain(
        self,
        env,
        oracle,
        annotations,
        seq: Dict[str, Any],
        chain_idx: int,
        predict_fn,
        *,
        horizon: int = 10,
        action_step_fp64: bool = True,
        base_seed: int = 509,
    ) -> Dict[str, Any]:
        from actionsketch.schema import derive_chunk_stream_seeds_v8

        robot, scene = self.initial_observation(seq["initial_state"])
        obs = env.reset(robot_obs=robot, scene_obs=scene)
        completed = 0
        inference_calls = 0
        task_results: List[Dict[str, Any]] = []
        for si, task_name in enumerate(seq["tasks"]):
            instr = str(annotations[task_name][0])
            start_info = env.get_info()
            solved = False
            steps = 0
            cur_actions: Optional[np.ndarray] = None
            while steps < EP_LEN:
                p_in_chunk = steps % int(horizon)
                if p_in_chunk == 0:
                    seed_val = int(derive_chunk_stream_seeds_v8(int(base_seed), int(chain_idx), int(si), int(steps))[0])
                    cur_actions = np.asarray(predict_fn(obs, instr, seed_val), dtype=np.float64)
                    if cur_actions.ndim != 2 or cur_actions.shape[0] < int(horizon) or cur_actions.shape[1] != 7:
                        raise ValueError(f"Expected action chunk (>= {horizon}, 7), got {cur_actions.shape}")
                    inference_calls += 1
                assert cur_actions is not None
                act_phys = cur_actions[p_in_chunk]
                step_cmd = act_phys.copy() if action_step_fp64 else act_phys.astype(np.float32)
                obs, _, _, current_info = env.step(step_cmd)
                steps += 1
                solved = bool(oracle.get_task_info_for_set(start_info, current_info, {task_name}))
                if solved:
                    break
            task_results.append({"subtask_idx": si, "task_name": task_name, "success": solved, "steps": steps})
            if solved:
                completed += 1
            else:
                break
        return {
            "chain_index": int(chain_idx),
            "completed": int(completed),
            "inference_calls": int(inference_calls),
            "tasks": list(seq["tasks"]),
            "task_results": task_results,
        }


def load_base_calvin_helpers(
    calvin_env_dir: Union[str, Path] = DEFAULT_CALVIN_ENV_DIR,
    calvin_models_dir: Union[str, Path] = DEFAULT_CALVIN_MODELS_DIR,
    calvin_data_dir: Union[str, Path] = DEFAULT_CALVIN_DATA_DIR,
) -> CalvinEnvHelpers:
    return CalvinEnvHelpers(
        calvin_env_dir=calvin_env_dir,
        calvin_models_dir=calvin_models_dir,
        calvin_data_dir=calvin_data_dir,
    )


def load_local_magvit(device: torch.device, magvit_dir: Union[str, Path] = DEFAULT_MAGVIT_DIR):
    from actionsketch.ckpt_io import stage_ckpt_for_load
    from mmadavla.models.magvitv2 import MagViTv2
    from safetensors.torch import load_file

    mdir = stage_ckpt_for_load(Path(magvit_dir).resolve(strict=True))
    state = load_file(str(mdir / "pytorch_model.safetensors"), device="cpu")
    vq = MagViTv2().float()
    vq.load_state_dict(state, strict=True)
    return vq.requires_grad_(False).eval().to(device)


def build_prompt_tools(
    planner_ckpt: Union[str, Path],
    tokenizer_dir: Union[str, Path] = DEFAULT_TOKENIZER_DIR,
):
    from actionsketch.ckpt_io import stage_ckpt_for_load
    from mmadavla.models.mmadavla import MMaDAVLAConfig
    from mmadavla.utils.prompt import Prompting
    from planner.calvin_common import ACTION_BINS, ACTION_OFFSET, MASK_ID, TEXT_LEN, VISION_BINS
    from planner.prompt_budget import bind_runtime_prompt_tokenizer
    from transformers import AutoTokenizer

    tdir = stage_ckpt_for_load(Path(tokenizer_dir).resolve(strict=True))
    tokenizer = AutoTokenizer.from_pretrained(str(tdir), local_files_only=True, trust_remote_code=False)
    budget_tok = bind_runtime_prompt_tokenizer(tokenizer, frozen_dir=str(tdir))
    cfg_staged = stage_ckpt_for_load(Path(planner_ckpt).resolve(strict=True) / "config.json")
    cfg = MMaDAVLAConfig.from_dict(json.loads(cfg_staged.read_text(encoding="utf-8")))
    prompt = Prompting(
        tokenizer,
        TEXT_LEN,
        MASK_ID,
        VISION_BINS,
        ACTION_BINS,
        attention_policy="full",
        boundary_supervision=False,
        action_offset=ACTION_OFFSET,
        physical_vocab=int(cfg.vocab_size),
    )
    return budget_tok, prompt


def percentile_summary(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
    }


def resolve_allowed_gpu_ids() -> List[str]:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        ids = [x.strip() for x in cvd.split(",") if x.strip()]
        if ids:
            return ids
    n_dev = torch.cuda.device_count() if torch.cuda.is_available() else 1
    return [str(i) for i in range(max(1, n_dev))]


_EGL_UUID_MAP_CACHE: Optional[Dict[str, str]] = None


def resolve_egl_device_id(gpu_token: str, fallback_idx: int) -> str:
    global _EGL_UUID_MAP_CACHE
    tok = str(gpu_token).strip()
    if tok.isdigit():
        return tok
    if _EGL_UUID_MAP_CACHE is None:
        _EGL_UUID_MAP_CACHE = {}
        try:
            import subprocess as _sp

            out = _sp.check_output(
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


def install_sigterm_exit_handler() -> None:
    if hasattr(signal, "SIGTERM"):
        try:
            def _on_sigterm(_signum: int, _frame: Any) -> None:
                raise SystemExit(143)

            signal.signal(signal.SIGTERM, _on_sigterm)
        except Exception:
            pass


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


def resolve_egl_vendor_info() -> Tuple[str, str]:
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


def resolve_nvidia_egl_vendor_json() -> str:
    return resolve_egl_vendor_info()[0]


def apply_egl_worker_env(env: Dict[str, str], egl_device_id: str) -> str:
    vendor_json, backend = resolve_egl_vendor_info()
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
    return backend


def terminate_worker_procs(procs: Sequence[Tuple[int, Any, Any]], grace_s: float = 5.0) -> None:
    my_pgid = os.getpgrp() if os.name != "nt" else -1
    alive = []
    for _w, p, _lf in procs:
        if p.poll() is None:
            alive.append(p)
            try:
                if os.name != "nt":
                    pgid = os.getpgid(p.pid)
                    if pgid != my_pgid:
                        os.killpg(pgid, signal.SIGTERM)
                    else:
                        p.terminate()
                else:
                    p.terminate()
            except Exception:
                pass
    deadline = time.monotonic() + float(grace_s)
    for p in alive:
        rem = max(0.0, deadline - time.monotonic())
        try:
            p.wait(timeout=rem)
        except Exception:
            try:
                if os.name != "nt":
                    pgid = os.getpgid(p.pid)
                    if pgid != my_pgid:
                        os.killpg(pgid, signal.SIGKILL)
                    else:
                        p.kill()
                else:
                    p.kill()
            except Exception:
                pass
            try:
                p.wait(timeout=2.0)
            except Exception:
                pass
    for _w, _p, lf in procs:
        try:
            if lf is not None and (not lf.closed):
                lf.close()
        except Exception:
            pass


def monitor_worker_procs(
    procs: Sequence[Tuple[int, Any, Any]],
    poll_s: float = 1.0,
    heartbeat_s: float = 60.0,
) -> List[Tuple[int, int]]:
    failed: List[Tuple[int, int]] = []
    done_w: set[int] = set()
    prev_sigterm = None
    sigterm_installed = False

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        raise SystemExit(143)

    if hasattr(signal, "SIGTERM"):
        try:
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _on_sigterm)
            sigterm_installed = True
        except Exception:
            sigterm_installed = False

    last_hb = time.monotonic()
    t0 = last_hb
    last_log_bytes = -1
    try:
        while len(done_w) < len(procs):
            for w, p, lf in procs:
                if w in done_w:
                    continue
                rc = p.poll()
                if rc is not None:
                    done_w.add(w)
                    try:
                        if lf is not None and (not lf.closed):
                            lf.close()
                    except Exception:
                        pass
                    if rc != 0:
                        failed.append((w, int(rc)))
            if failed:
                terminate_worker_procs(procs)
                break
            now = time.monotonic()
            if heartbeat_s > 0.0 and (now - last_hb) >= float(heartbeat_s) and len(done_w) < len(procs):
                log_bytes = 0
                for _w, _p, lf in procs:
                    try:
                        if lf is not None and hasattr(lf, "name") and lf.name and Path(lf.name).is_file():
                            log_bytes += Path(lf.name).stat().st_size
                    except Exception:
                        pass
                if log_bytes > last_log_bytes or (now - t0) <= 600.0:
                    print(
                        f"[EVAL HEARTBEAT] elapsed={now - t0:.0f}s done={len(done_w)}/{len(procs)} worker_log_bytes={log_bytes}",
                        flush=True,
                    )
                    last_log_bytes = log_bytes
                last_hb = now
            if len(done_w) < len(procs):
                time.sleep(float(poll_s))
    except BaseException:
        terminate_worker_procs(procs)
        raise
    finally:
        if sigterm_installed and prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass
    return failed


def paired_bootstrap_ci(
    vals_a: Sequence[int], vals_b: Sequence[int], n_boot: int = 10000, seed: int = 20261211
) -> Dict[str, Any]:
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "delta_mean": round(float(diff.mean()), 4),
        "ci95_low": round(float(np.percentile(means, 2.5)), 4),
        "ci95_high": round(float(np.percentile(means, 97.5)), 4),
        "lcb95_onesided": round(float(np.percentile(means, 5.0)), 4),
        "net_subtasks": int(round(float(diff.sum()))),
        "wins_ties_losses": [int((diff > 0).sum()), int((diff == 0).sum()), int((diff < 0).sum())],
    }


def load_strict_ref_records(
    ref_dir: Path, cur_chains: List[Dict[str, Any]], cur_seq_sha: str
) -> Tuple[List[int], str]:
    sum_p = ref_dir / "SIM_SUMMARY.json"
    if not sum_p.exists():
        raise FileNotFoundError(f"Missing SIM_SUMMARY.json at {sum_p}")
    ref_sum = json.loads(sum_p.read_text(encoding="utf-8"))
    ref_run_id = ref_sum.get("run_id")
    if not ref_run_id:
        raise ValueError(f"SIM_SUMMARY.json missing run_id: {sum_p}")
    ref_seq_sha = ref_sum.get("sequences_sha256")
    if (not ref_seq_sha) or (not cur_seq_sha) or (ref_seq_sha != cur_seq_sha):
        raise ValueError(f"Mismatched sequences_sha256: ref={ref_seq_sha!r} vs cur={cur_seq_sha!r}")

    ref_files = sorted(ref_dir.glob(f"run_{ref_run_id}_worker_*.json"))
    if not ref_files:
        raise FileNotFoundError(f"No worker JSONs matching run_{ref_run_id}_worker_*.json in {ref_dir}")

    ref_map: Dict[int, Dict[str, Any]] = {}
    for pf in ref_files:
        doc = json.loads(pf.read_text(encoding="utf-8"))
        if doc.get("run_id") != ref_run_id:
            raise ValueError(f"Reference worker {pf} run_id={doc.get('run_id')!r} != {ref_run_id!r}")
        if doc.get("sequences_sha256") != ref_seq_sha:
            raise ValueError(f"Reference worker {pf} sequences_sha256 mismatch")
        recs = doc.get("chains") if "chains" in doc else doc.get("records", [])
        for c in recs:
            ci = int(c["chain_index"])
            if ci in ref_map:
                raise ValueError(f"Duplicate chain_index={ci} in reference run {ref_run_id}")
            ref_map[ci] = c

    cur_ids = [int(c["chain_index"]) for c in cur_chains]
    if len(set(cur_ids)) != len(cur_ids):
        raise ValueError("Duplicate chain_index in evaluation records")
    if set(cur_ids) != set(ref_map.keys()):
        raise ValueError(f"Chain ID set mismatch: cur={len(cur_ids)} vs ref={len(ref_map)}")

    aligned_ref: List[int] = []
    for c in cur_chains:
        ci = int(c["chain_index"])
        rc = ref_map[ci]
        r_tasks = rc.get("tasks") if rc.get("tasks") is not None else rc.get("task_names")
        c_tasks = c.get("tasks") if c.get("tasks") is not None else c.get("task_names")
        if (
            (not isinstance(r_tasks, list))
            or (not isinstance(c_tasks, list))
            or (len(r_tasks) == 0)
            or (list(r_tasks) != list(c_tasks))
        ):
            raise ValueError(f"Task sequence mismatch on chain_index={ci}")
        aligned_ref.append(int(rc["completed"]))
    return aligned_ref, str(ref_run_id)


def disconnect_fresh_env(env: Any) -> None:
    if env is None:
        return
    import pybullet as pb

    cid = getattr(env, "cid", -1)
    if cid is not None and int(cid) >= 0:
        cid_i = int(cid)
        egl_plug = getattr(env, "egl_plugin", None)
        if egl_plug is not None and int(egl_plug) >= 0:
            try:
                if pb.isConnected(cid_i):
                    pb.unloadPlugin(int(egl_plug), physicsClientId=cid_i)
            except Exception:
                pass
            try:
                env.egl_plugin = None
                env.use_egl = False
            except Exception:
                pass
        if pb.isConnected(cid_i):
            pb.disconnect(physicsClientId=cid_i)
        if pb.isConnected(cid_i):
            raise RuntimeError(f"PyBullet physics client cid={cid_i} remained connected after disconnect")
    try:
        env.cid = -1
    except Exception:
        pass
    p_mod = getattr(env, "p", None)
    if p_mod is not None and hasattr(p_mod, "_client"):
        try:
            p_mod._client = -1
        except Exception:
            pass


def _r3(vals: Sequence[float]) -> List[float]:
    return [round(float(v), 5) for v in vals]


def _dist3(a: Sequence[float], b: Sequence[float]) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


class SubtaskPhysicsTracker:
    def __init__(self, env: Any, start_info: Dict[str, Any]) -> None:
        import pybullet as pb

        self.pb = pb
        self.cid = int(env.cid)
        ri = start_info["robot_info"]
        si = start_info["scene_info"]
        self.robot_uid = int(ri["uid"])
        tbl = si["fixed_objects"]["table"]
        self.table_uid = int(tbl["uid"])
        links = tbl["links"]
        self.drawer_link_idx = int(links["drawer_link"])
        self.slide_link_idx = int(links["slide_link"])
        self.button_link_idx = int(links["button_link"])
        self.switch_link_idx = int(links["switch_link"])
        self.block_uids: Dict[str, int] = {bn: int(si["movable_objects"][bn]["uid"]) for bn in BLOCK_NAMES}
        self.uid_to_block: Dict[int, str] = {u: bn for bn, u in self.block_uids.items()}

        lf_set = set()
        rf_set = set()
        for j in range(int(self.pb.getNumJoints(self.robot_uid, physicsClientId=self.cid))):
            lname = self.pb.getJointInfo(self.robot_uid, j, physicsClientId=self.cid)[12]
            lname_s = lname.decode("utf-8", "ignore").lower() if isinstance(lname, (bytes, bytearray)) else str(lname).lower()
            if "finger" in lname_s:
                if "left" in lname_s:
                    lf_set.add(int(j))
                elif "right" in lname_s:
                    rf_set.add(int(j))
        self.left_finger_links = frozenset(lf_set) if lf_set else LEFT_FINGER_LINKS
        self.right_finger_links = frozenset(rf_set) if rf_set else RIGHT_FINGER_LINKS

        self.tcp_start = tuple(float(x) for x in ri["tcp_pos"])
        self.tcp_prev = self.tcp_start
        self.tcp_last = self.tcp_start
        self.tcp_path_m = 0.0
        self.tcp_z_min = self.tcp_start[2]
        self.tcp_z_max = self.tcp_start[2]
        init_g = ri.get("gripper_action", None)
        self.prev_g_cmd: Optional[float] = (
            float(init_g) if (init_g is not None and abs(float(init_g)) > 0.5) else None
        )

        self.blk_start: Dict[str, Tuple[float, float, float]] = {}
        self.blk_last: Dict[str, Tuple[float, float, float]] = {}
        self.blk_max_disp: Dict[str, float] = {}
        self.blk_z_max: Dict[str, float] = {}
        self.blk_min_tcp_dist: Dict[str, float] = {}
        for bn in BLOCK_NAMES:
            pos = tuple(float(x) for x in si["movable_objects"][bn]["current_pos"])
            self.blk_start[bn] = pos
            self.blk_last[bn] = pos
            self.blk_max_disp[bn] = 0.0
            self.blk_z_max[bn] = pos[2]
            self.blk_min_tcp_dist[bn] = _dist3(self.tcp_start, pos)

        self.drawer_xyz_start = self._read_drawer_link_xyz()
        self.drawer_xyz_last = self.drawer_xyz_start
        self.drawer_q_start = float(si["doors"]["base__drawer"]["current_state"])
        self.drawer_q_last = self.drawer_q_start
        self.drawer_q_max = self.drawer_q_start
        self.drawer_q_min = self.drawer_q_start
        self.slide_q_start = float(si["doors"]["base__slide"]["current_state"])
        self.slide_q_last = self.slide_q_start
        self.lightbulb_end = int(si["lights"]["lightbulb"]["logical_state"])
        self.led_end = int(si["lights"]["led"]["logical_state"])

        self.robot_block_steps: Dict[str, int] = {bn: 0 for bn in BLOCK_NAMES}
        self.robot_block_first_step: Dict[str, Optional[int]] = {bn: None for bn in BLOCK_NAMES}
        self.robot_block_max_force: Dict[str, float] = {bn: 0.0 for bn in BLOCK_NAMES}
        self.finger_block_steps: Dict[str, int] = {bn: 0 for bn in BLOCK_NAMES}
        self.pinch_block_steps: Dict[str, int] = {bn: 0 for bn in BLOCK_NAMES}
        self.robot_drawer_steps = 0
        self.robot_slide_steps = 0
        self.robot_button_steps = 0
        self.robot_switch_steps = 0
        self.robot_table_base_steps = 0
        self.block_block_steps: Dict[str, int] = {"red_blue": 0, "red_pink": 0, "blue_pink": 0}
        self.block_drawer_steps: Dict[str, int] = {bn: 0 for bn in BLOCK_NAMES}
        self.block_slide_steps: Dict[str, int] = {bn: 0 for bn in BLOCK_NAMES}

        self.gripper_flips: List[Dict[str, Any]] = []
        self.p5_delta_sq_sum = 0.0
        self.p5_delta_cnt = 0
        self.trace: List[Dict[str, Any]] = []
        self._append_trace(
            0,
            self.tcp_start,
            float(ri["gripper_opening_width"]),
            None,
            self.blk_start,
            self.drawer_xyz_start,
            self.drawer_q_start,
            self.slide_q_start,
            [],
        )

    def _read_drawer_link_xyz(self) -> Tuple[float, float, float]:
        ls = self.pb.getLinkState(self.table_uid, self.drawer_link_idx, physicsClientId=self.cid)
        return (float(ls[0][0]), float(ls[0][1]), float(ls[0][2]))

    def _append_trace(
        self,
        step_idx: int,
        tcp: Tuple[float, float, float],
        grip_w: float,
        g_cmd: Optional[float],
        blks: Dict[str, Tuple[float, float, float]],
        drawer_xyz: Tuple[float, float, float],
        drawer_q: float,
        slide_q: float,
        contacts_tags: List[str],
    ) -> None:
        self.trace.append(
            {
                "s": int(step_idx),
                "tcp": _r3(tcp),
                "gw": round(float(grip_w), 5),
                "gc": (None if g_cmd is None else int(round(float(g_cmd)))),
                "blk": {bn[6:]: _r3(blks[bn]) for bn in BLOCK_NAMES},
                "drw_xyz": _r3(drawer_xyz),
                "drw_q": round(float(drawer_q), 5),
                "sld_q": round(float(slide_q), 5),
                "ct": contacts_tags,
            }
        )

    def record_p5_action_delta(self, act_exec6: np.ndarray, act_b1_6: np.ndarray) -> None:
        d = np.asarray(act_exec6, dtype=np.float64) - np.asarray(act_b1_6, dtype=np.float64)
        self.p5_delta_sq_sum += float(np.sum(d * d))
        self.p5_delta_cnt += int(d.size)

    def on_step(self, step_idx: int, act_phys: np.ndarray, current_info: Dict[str, Any], force_trace: bool = False) -> None:
        ri = current_info["robot_info"]
        si = current_info["scene_info"]
        tcp = tuple(float(x) for x in ri["tcp_pos"])
        grip_w = float(ri["gripper_opening_width"])
        g_cmd = float(act_phys[6])

        self.tcp_path_m += _dist3(self.tcp_prev, tcp)
        self.tcp_prev = tcp
        self.tcp_last = tcp
        if tcp[2] < self.tcp_z_min:
            self.tcp_z_min = tcp[2]
        if tcp[2] > self.tcp_z_max:
            self.tcp_z_max = tcp[2]

        cur_blks: Dict[str, Tuple[float, float, float]] = {}
        closest_bn = BLOCK_NAMES[0]
        closest_d = 1e9
        for bn in BLOCK_NAMES:
            pos = tuple(float(x) for x in si["movable_objects"][bn]["current_pos"])
            cur_blks[bn] = pos
            self.blk_last[bn] = pos
            disp = _dist3(self.blk_start[bn], pos)
            if disp > self.blk_max_disp[bn]:
                self.blk_max_disp[bn] = disp
            if pos[2] > self.blk_z_max[bn]:
                self.blk_z_max[bn] = pos[2]
            d_tcp = _dist3(tcp, pos)
            if d_tcp < self.blk_min_tcp_dist[bn]:
                self.blk_min_tcp_dist[bn] = d_tcp
            if d_tcp < closest_d:
                closest_d = d_tcp
                closest_bn = bn

        drawer_xyz = self._read_drawer_link_xyz()
        self.drawer_xyz_last = drawer_xyz
        drawer_q = float(si["doors"]["base__drawer"]["current_state"])
        self.drawer_q_last = drawer_q
        if drawer_q > self.drawer_q_max:
            self.drawer_q_max = drawer_q
        if drawer_q < self.drawer_q_min:
            self.drawer_q_min = drawer_q
        slide_q = float(si["doors"]["base__slide"]["current_state"])
        self.slide_q_last = slide_q
        self.lightbulb_end = int(si["lights"]["lightbulb"]["logical_state"])
        self.led_end = int(si["lights"]["led"]["logical_state"])

        cps = self.pb.getContactPoints(physicsClientId=self.cid)
        rb_hit: Dict[str, float] = {}
        rb_lf = set()
        rb_rf = set()
        r_drw = False
        r_sld = False
        r_btn = False
        r_sw = False
        r_tbl_base = False
        bb_hit = set()
        b_drw = set()
        b_sld = set()

        for c in cps:
            bA, bB, lA, lB, nf = int(c[1]), int(c[2]), int(c[3]), int(c[4]), float(c[9])
            if bA == self.robot_uid or bB == self.robot_uid:
                other_b, r_link, o_link = (bB, lA, lB) if bA == self.robot_uid else (bA, lB, lA)
                if other_b in self.uid_to_block:
                    bn = self.uid_to_block[other_b]
                    if nf > rb_hit.get(bn, -1.0):
                        rb_hit[bn] = nf
                    if r_link in self.left_finger_links:
                        rb_lf.add(bn)
                    if r_link in self.right_finger_links:
                        rb_rf.add(bn)
                elif other_b == self.table_uid:
                    if o_link == self.drawer_link_idx:
                        r_drw = True
                    elif o_link == self.slide_link_idx:
                        r_sld = True
                    elif o_link == self.button_link_idx:
                        r_btn = True
                    elif o_link == self.switch_link_idx:
                        r_sw = True
                    elif o_link == -1:
                        r_tbl_base = True
            elif bA in self.uid_to_block and bB in self.uid_to_block and bA != bB:
                n1, n2 = self.uid_to_block[bA][6:], self.uid_to_block[bB][6:]
                pair = tuple(sorted((n1, n2)))
                if pair == ("blue", "red"):
                    bb_hit.add("red_blue")
                elif pair == ("pink", "red"):
                    bb_hit.add("red_pink")
                elif pair == ("blue", "pink"):
                    bb_hit.add("blue_pink")
            elif (bA in self.uid_to_block and bB == self.table_uid) or (bB in self.uid_to_block and bA == self.table_uid):
                bn, t_link = (self.uid_to_block[bA], lB) if bA in self.uid_to_block else (self.uid_to_block[bB], lA)
                if t_link == self.drawer_link_idx:
                    b_drw.add(bn)
                elif t_link == self.slide_link_idx:
                    b_sld.add(bn)

        for bn, nf in rb_hit.items():
            self.robot_block_steps[bn] += 1
            if self.robot_block_first_step[bn] is None:
                self.robot_block_first_step[bn] = int(step_idx)
            if nf > self.robot_block_max_force[bn]:
                self.robot_block_max_force[bn] = nf
        for bn in (rb_lf | rb_rf):
            self.finger_block_steps[bn] += 1
        for bn in (rb_lf & rb_rf):
            self.pinch_block_steps[bn] += 1
        if r_drw:
            self.robot_drawer_steps += 1
        if r_sld:
            self.robot_slide_steps += 1
        if r_btn:
            self.robot_button_steps += 1
        if r_sw:
            self.robot_switch_steps += 1
        if r_tbl_base:
            self.robot_table_base_steps += 1
        for k in bb_hit:
            self.block_block_steps[k] += 1
        for bn in b_drw:
            self.block_drawer_steps[bn] += 1
        for bn in b_sld:
            self.block_slide_steps[bn] += 1

        flipped = (self.prev_g_cmd is not None) and (g_cmd != self.prev_g_cmd)
        if flipped:
            self.gripper_flips.append(
                {
                    "step": int(step_idx),
                    "from_g": int(round(self.prev_g_cmd)),
                    "to_g": int(round(g_cmd)),
                    "tcp": _r3(tcp),
                    "grip_w": round(grip_w, 5),
                    "closest_blk": closest_bn,
                    "closest_dist_m": round(closest_d, 5),
                    "pinch_blks": sorted(rb_lf & rb_rf),
                }
            )
        self.prev_g_cmd = g_cmd

        if force_trace or flipped or (step_idx % 5 == 0):
            ctags: List[str] = []
            for bn in sorted(rb_hit.keys()):
                tag = f"r_{bn[6:]}"
                if bn in (rb_lf & rb_rf):
                    tag += "_pinch"
                ctags.append(tag)
            if r_drw:
                ctags.append("r_drw3")
            if r_sld:
                ctags.append("r_sld2")
            for k in sorted(bb_hit):
                ctags.append(f"bb_{k}")
            for bn in sorted(b_drw):
                ctags.append(f"{bn[6:]}_drw3")
            for bn in sorted(b_sld):
                ctags.append(f"{bn[6:]}_sld2")
            self._append_trace(step_idx, tcp, grip_w, g_cmd, cur_blks, drawer_xyz, drawer_q, slide_q, ctags)

    def summarize(self, solved: bool) -> Dict[str, Any]:
        blocks_out: Dict[str, Any] = {}
        for bn in BLOCK_NAMES:
            s0, s1 = self.blk_start[bn], self.blk_last[bn]
            blocks_out[bn] = {
                "start": _r3(s0),
                "end": _r3(s1),
                "delta_xyz": _r3((s1[0] - s0[0], s1[1] - s0[1], s1[2] - s0[2])),
                "net_disp_m": round(_dist3(s0, s1), 5),
                "max_disp_m": round(self.blk_max_disp[bn], 5),
                "z_max": round(self.blk_z_max[bn], 5),
                "min_tcp_dist_m": round(self.blk_min_tcp_dist[bn], 5),
            }
        out: Dict[str, Any] = {
            "tcp": {
                "start": _r3(self.tcp_start),
                "end": _r3(self.tcp_last),
                "net_disp_m": round(_dist3(self.tcp_start, self.tcp_last), 5),
                "path_m": round(self.tcp_path_m, 5),
                "z_min": round(self.tcp_z_min, 5),
                "z_max": round(self.tcp_z_max, 5),
            },
            "blocks": blocks_out,
            "drawer_link3": {
                "link_idx": self.drawer_link_idx,
                "start_xyz": _r3(self.drawer_xyz_start),
                "end_xyz": _r3(self.drawer_xyz_last),
                "disp_m": round(_dist3(self.drawer_xyz_start, self.drawer_xyz_last), 5),
                "q_start": round(self.drawer_q_start, 5),
                "q_end": round(self.drawer_q_last, 5),
                "q_delta": round(self.drawer_q_last - self.drawer_q_start, 5),
                "q_min": round(self.drawer_q_min, 5),
                "q_max": round(self.drawer_q_max, 5),
            },
            "slider_link2": {
                "link_idx": self.slide_link_idx,
                "q_start": round(self.slide_q_start, 5),
                "q_end": round(self.slide_q_last, 5),
                "q_delta": round(self.slide_q_last - self.slide_q_start, 5),
            },
            "lights_end": {"lightbulb": self.lightbulb_end, "led": self.led_end},
            "contacts": {
                "finger_links_resolved": {
                    "left": sorted(self.left_finger_links),
                    "right": sorted(self.right_finger_links),
                },
                "robot_block_steps": self.robot_block_steps,
                "robot_block_first_step": self.robot_block_first_step,
                "robot_block_max_force_N": {bn: round(v, 3) for bn, v in self.robot_block_max_force.items()},
                "finger_block_steps": self.finger_block_steps,
                "pinch_block_steps": self.pinch_block_steps,
                "robot_drawer_link3_steps": self.robot_drawer_steps,
                "robot_slide_link2_steps": self.robot_slide_steps,
                "robot_button_steps": self.robot_button_steps,
                "robot_switch_steps": self.robot_switch_steps,
                "robot_table_base_steps": self.robot_table_base_steps,
                "block_block_steps": self.block_block_steps,
                "block_drawer_link3_steps": self.block_drawer_steps,
                "block_slide_link2_steps": self.block_slide_steps,
            },
            "gripper_flips": self.gripper_flips,
            "p5_delta_cnt": int(self.p5_delta_cnt),
            "p5_af_delta_rms": round(math.sqrt(self.p5_delta_sq_sum / max(1, self.p5_delta_cnt)), 6)
            if self.p5_delta_cnt > 0
            else 0.0,
        }
        if not solved:
            out["fail_trace"] = self.trace
        return out


def aggregate_physics_summary(all_recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n_sub = 0
    n_fail = 0
    fail_by_task: Dict[str, Dict[str, Any]] = {}
    p5_rms_vals: List[float] = []
    drawer_link_idxs = set()

    for c in all_recs:
        for tr in c["task_results"]:
            ph = tr.get("physics")
            if not ph:
                continue
            n_sub += 1
            drawer_link_idxs.add(int(ph["drawer_link3"]["link_idx"]))
            if int(ph.get("p5_delta_cnt", 0)) > 0 or ph["p5_af_delta_rms"] > 0:
                p5_rms_vals.append(float(ph["p5_af_delta_rms"]))
            if not tr["success"]:
                n_fail += 1
                tn = str(tr["task_name"])
                b = fail_by_task.setdefault(
                    tn,
                    {
                        "fails": 0,
                        "any_robot_block_contact": 0,
                        "any_pinch_contact": 0,
                        "any_robot_drawer3_contact": 0,
                        "any_block_drawer3_contact": 0,
                        "any_block_slide2_contact": 0,
                        "any_block_block_contact": 0,
                        "mean_max_blk_disp_m": [],
                        "mean_drawer_q_delta": [],
                        "mean_gripper_flips": [],
                    },
                )
                b["fails"] += 1
                ct = ph["contacts"]
                if any(v > 0 for v in ct["robot_block_steps"].values()):
                    b["any_robot_block_contact"] += 1
                if any(v > 0 for v in ct["pinch_block_steps"].values()):
                    b["any_pinch_contact"] += 1
                if ct["robot_drawer_link3_steps"] > 0:
                    b["any_robot_drawer3_contact"] += 1
                if any(v > 0 for v in ct["block_drawer_link3_steps"].values()):
                    b["any_block_drawer3_contact"] += 1
                if any(v > 0 for v in ct["block_slide_link2_steps"].values()):
                    b["any_block_slide2_contact"] += 1
                if any(v > 0 for v in ct["block_block_steps"].values()):
                    b["any_block_block_contact"] += 1
                b["mean_max_blk_disp_m"].append(max(ph["blocks"][bn]["max_disp_m"] for bn in BLOCK_NAMES))
                b["mean_drawer_q_delta"].append(abs(float(ph["drawer_link3"]["q_delta"])))
                b["mean_gripper_flips"].append(len(ph["gripper_flips"]))

    for tn, b in fail_by_task.items():
        b["mean_max_blk_disp_m"] = round(float(np.mean(b["mean_max_blk_disp_m"])), 5)
        b["mean_drawer_q_delta"] = round(float(np.mean(b["mean_drawer_q_delta"])), 5)
        b["mean_gripper_flips"] = round(float(np.mean(b["mean_gripper_flips"])), 2)

    return {
        "subtasks_tracked": n_sub,
        "failed_subtasks_tracked": n_fail,
        "drawer_link_indices_observed": sorted(drawer_link_idxs),
        "mean_p5_af_delta_rms": round(float(np.mean(p5_rms_vals)), 6) if p5_rms_vals else 0.0,
        "failed_by_task_physics": dict(sorted(fail_by_task.items(), key=lambda kv: -kv[1]["fails"])),
    }


def extract_start_contacts_s0(start_info: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    malformed = 0
    if not isinstance(start_info, dict):
        return {"_malformed_contacts": 1}
    sc = start_info.get("scene_info")
    mov = sc.get("movable_objects") if isinstance(sc, dict) else None
    if not isinstance(mov, dict):
        return {"_malformed_contacts": 1}
    for obj_name, obj_d in mov.items():
        raw_c = obj_d.get("contacts") if isinstance(obj_d, dict) else None
        pairs = set()
        if isinstance(raw_c, (list, tuple)):
            for c in raw_c:
                try:
                    if (not isinstance(c, (list, tuple))) or len(c) < 5:
                        malformed += 1
                        continue
                    v2, v4 = c[2], c[4]
                    if isinstance(v2, float) and (not math.isfinite(v2)):
                        malformed += 1
                        continue
                    if isinstance(v4, float) and (not math.isfinite(v4)):
                        malformed += 1
                        continue
                    pairs.add((int(v2), int(v4)))
                except (TypeError, ValueError, OverflowError):
                    malformed += 1
        else:
            malformed += 1
        out[str(obj_name)] = [[a, b] for a, b in sorted(pairs)]
    if malformed > 0:
        out["_malformed_contacts"] = malformed
    return out


def save_fail_keyframe_strip(
    out_dir: Path,
    run_id: str,
    ci: int,
    si: int,
    task_name: str,
    frames: List[Tuple[str, np.ndarray, np.ndarray]],
) -> str:
    import re
    from PIL import Image, ImageDraw

    safe_rid = re.sub(r"[^A-Za-z0-9_.-]", "_", str(run_id))[:32] or "run"
    safe_tn = re.sub(r"[^A-Za-z0-9_.-]", "_", str(task_name))[:48] or "task"
    kf_dir = out_dir / f"fail_keyframes_{safe_rid}"
    kf_dir.mkdir(parents=True, exist_ok=True)
    n = len(frames)
    cw, ch = 160, 160
    canvas = Image.new("RGB", (cw * n, ch * 2 + 18), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for idx, (lbl, st_rgb, wr_rgb) in enumerate(frames):
        s_im = Image.fromarray(st_rgb).resize((cw, ch), Image.BILINEAR)
        w_im = Image.fromarray(wr_rgb).resize((cw, ch), Image.BILINEAR)
        canvas.paste(s_im, (idx * cw, 18))
        canvas.paste(w_im, (idx * cw, 18 + ch))
        draw.text((idx * cw + 4, 2), lbl[:24], fill=(255, 255, 255))
    fp = kf_dir / f"c{ci:04d}_s{si}_{safe_tn}.jpg"
    canvas.save(str(fp), format="JPEG", quality=85)
    return f"fail_keyframes_{safe_rid}/{fp.name}"
