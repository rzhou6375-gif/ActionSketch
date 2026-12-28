from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import torch

from actionsketch.ckpt_io import fast_verify_enabled, is_sha256_digest
from actionsketch.schema import compute_planner_row_sig_u64, extract_pure_instruction_ids
from planner.calvin_common import load_calvin_abc_stats

DEFAULT_STAGE3_DATA_DIR = Path(os.environ.get("ACTIONSKETCH_STAGE3_DIR", "data/calvin/stage3"))
DEFAULT_BIN_PATH = DEFAULT_STAGE3_DATA_DIR / "calvin_abc_lossless_u8.bin"
DEFAULT_FRAME_SLOTS_PATH = DEFAULT_STAGE3_DATA_DIR / "calvin_abc_frame_slots.npy"
DEFAULT_WINDOWS_PARQUET_PATH = DEFAULT_STAGE3_DATA_DIR / "calvin_stage3_windows.parquet"
_HOLDOUT_ENV = os.environ.get("ACTIONSKETCH_HOLDOUT_JSON", "").strip()
DEFAULT_HOLDOUT_JSON_PATH: Optional[Path] = Path(_HOLDOUT_ENV) if _HOLDOUT_ENV else None
DEFAULT_PARENTS_ARROW_PATH = Path(
    os.environ.get("ACTIONSKETCH_PARENTS_ARROW", str(DEFAULT_STAGE3_DATA_DIR / "parents-0000.arrow"))
)
DEFAULT_VQ_CACHE_DIR = Path(os.environ.get("ACTIONSKETCH_VQ_CACHE_DIR", "data/calvin/vq_cache"))
DEFAULT_CALVIN_STATS_PATH = Path(os.environ.get("ACTIONSKETCH_CALVIN_STATS", "data/calvin/CALVIN_ABC.json"))

STATIC_SHAPE: Tuple[int, int, int] = (200, 200, 3)
WRIST_SHAPE: Tuple[int, int, int] = (84, 84, 3)
STATIC_BYTES: int = 200 * 200 * 3
WRIST_BYTES: int = 84 * 84 * 3
FRAME_BYTES: int = STATIC_BYTES + WRIST_BYTES

EXPECTED_UNIQUE_FRAMES: int = 674_909
EXPECTED_BIN_BYTES: int = EXPECTED_UNIQUE_FRAMES * FRAME_BYTES
EXPECTED_TOTAL_WINDOWS: int = 893_016
EXPECTED_FINE_PARENTS: int = 17_869
EXPECTED_ORIG_CACHE_ROWS: int = 910_913

WIDTH_PHYS_MIN: float = -0.03
WIDTH_VALID_MIN: float = -0.01
WIDTH_MAX: float = 0.15
FRANKA_MAX_WIDTH: float = 0.08

_DEFAULT_STATS_CACHE: Optional[Dict[str, Any]] = None
_DEFAULT_STATS_LOCK = threading.Lock()


def get_default_calvin_abc_stats(stats_path: Path = DEFAULT_CALVIN_STATS_PATH) -> Dict[str, Any]:
    global _DEFAULT_STATS_CACHE
    resolved = Path(stats_path).resolve(strict=True)
    with _DEFAULT_STATS_LOCK:
        if _DEFAULT_STATS_CACHE is None or Path(_DEFAULT_STATS_CACHE["path"]) != resolved:
            info = load_calvin_abc_stats(resolved)
            if info.get("passthrough_axes") != [6]:
                raise ValueError(f"Expected passthrough_axes=[6], got {info.get('passthrough_axes')}")
            q01 = np.asarray(info["q01_eff"], dtype=np.float64).copy()
            q99 = np.asarray(info["q99_eff"], dtype=np.float64).copy()
            if q01.shape != (7,) or q99.shape != (7,) or q01[6] != -1.0 or q99[6] != 1.0:
                raise ValueError(f"Invalid CALVIN_ABC q01_eff/q99_eff: {q01} / {q99}")
            q01.flags.writeable = False
            q99.flags.writeable = False
            info["q01_eff"] = q01
            info["q99_eff"] = q99
            _DEFAULT_STATS_CACHE = info
        return _DEFAULT_STATS_CACHE


def _encode_metric_grip_width_calvin(width_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    w = np.asarray(width_m, dtype=np.float64)
    if (not np.isfinite(w).all()) or np.any(w < WIDTH_PHYS_MIN) or np.any(w > WIDTH_MAX):
        raise ValueError(
            f"Metric width out of physical bounds [{WIDTH_PHYS_MIN}, {WIDTH_MAX}]: min={np.nanmin(w)}, max={np.nanmax(w)}"
        )
    present_ref = (w >= WIDTH_VALID_MIN) & (w <= WIDTH_MAX)
    open_frac_ref = np.where(
        present_ref,
        np.clip(np.maximum(0.0, w) / FRANKA_MAX_WIDTH, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    return open_frac_ref, present_ref


class CalvinStage3FlatStore:

    def __init__(
        self,
        *,
        bin_path: Path = DEFAULT_BIN_PATH,
        frame_slots_path: Path = DEFAULT_FRAME_SLOTS_PATH,
        windows_parquet_path: Path = DEFAULT_WINDOWS_PARQUET_PATH,
        holdout_json_path: Optional[Union[str, Path]] = DEFAULT_HOLDOUT_JSON_PATH,
        parents_arrow_path: Path = DEFAULT_PARENTS_ARROW_PATH,
        vq_cache_dir: Path = DEFAULT_VQ_CACHE_DIR,
        calvin_stats_path: Path = DEFAULT_CALVIN_STATS_PATH,
    ) -> None:
        t0 = time.perf_counter()
        self.parents_arrow_path = Path(parents_arrow_path).resolve(strict=True)
        self.bin_path = Path(bin_path).resolve(strict=True)
        actual_bin_bytes = int(self.bin_path.stat().st_size)
        if actual_bin_bytes <= 0 or (actual_bin_bytes % FRAME_BYTES) != 0:
            raise ValueError(
                f"calvin_abc_lossless_u8.bin size invalid: got {actual_bin_bytes}, must be positive multiple of {FRAME_BYTES}"
            )
        n_unique_frames = actual_bin_bytes // FRAME_BYTES
        stage3_man_p = self.bin_path.parent / "stage3_manifest.json"
        stage3_man: Optional[Dict[str, Any]] = None
        if stage3_man_p.is_file():
            stage3_man = json.loads(stage3_man_p.read_text(encoding="utf-8"))
            if int(stage3_man.get("n_unique_frames", -1)) != n_unique_frames:
                raise ValueError(
                    f"stage3_manifest n_unique_frames={stage3_man.get('n_unique_frames')} != bin frames {n_unique_frames}"
                )

        stats_info = get_default_calvin_abc_stats(calvin_stats_path)
        self.stats_info = stats_info
        self.q01_eff: np.ndarray = stats_info["q01_eff"]
        self.q99_eff: np.ndarray = stats_info["q99_eff"]

        frame_slots = np.load(str(Path(frame_slots_path).resolve(strict=True)))
        if frame_slots.ndim != 1 or frame_slots.dtype != np.int32:
            raise ValueError(f"Invalid calvin_abc_frame_slots.npy: shape={frame_slots.shape}, dtype={frame_slots.dtype}")
        frame_slots.flags.writeable = False
        self.frame_slots: np.ndarray = frame_slots

        has_holdout = (holdout_json_path is not None) and (str(holdout_json_path).strip() != "")
        if has_holdout:
            holdout_doc = json.loads(Path(holdout_json_path).resolve(strict=True).read_text(encoding="utf-8"))
            holdout_ids = sorted(str(x) for x in holdout_doc["holdout_parent_ids"])
            expected_holdout_sha = hashlib.sha256(
                json.dumps(holdout_ids, separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest()
            if holdout_doc.get("sha256") != expected_holdout_sha:
                raise ValueError(
                    f"Holdout JSON sha256 mismatch: {holdout_doc.get('sha256')} != {expected_holdout_sha}"
                )
            holdout_set = set(holdout_ids)
            self.holdout_parent_ids_set = frozenset(holdout_set)
            self.holdout_sha256: Optional[str] = expected_holdout_sha
        else:
            holdout_set = set()
            self.holdout_parent_ids_set = frozenset()
            self.holdout_sha256 = None

        win_cols = [
            "window_idx",
            "canonical_physical_parent_id",
            "raw_frame_index",
            "cache_row_idx",
            "parent_row",
            "local_anchor",
            "open_frac_t0",
            "open_frac_present_t0",
            "state7_t0_ok",
        ]
        if has_holdout:
            win_cols.append("is_holdout")
        win_tbl = pq.read_table(
            Path(windows_parquet_path).resolve(strict=True),
            columns=win_cols,
        )
        n_total_windows = int(win_tbl.num_rows)
        if n_total_windows <= 0:
            raise ValueError("calvin_stage3_windows.parquet is empty!")
        if stage3_man is not None and int(stage3_man.get("n_total_windows", -1)) != n_total_windows:
            raise ValueError(
                f"stage3_manifest n_total_windows={stage3_man.get('n_total_windows')} != parquet {n_total_windows}"
            )

        win_idx_col = win_tbl["window_idx"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if not np.array_equal(win_idx_col, np.arange(n_total_windows, dtype=np.int64)):
            raise ValueError(f"calvin_stage3_windows.parquet window_idx is not canonical 0..{n_total_windows - 1}!")

        cpids = win_tbl["canonical_physical_parent_id"].to_pylist()
        if has_holdout:
            is_holdout = win_tbl["is_holdout"].to_numpy(zero_copy_only=False).astype(np.bool_, copy=True)
            train_Indices = np.flatnonzero(~is_holdout).astype(np.int32)
            holdout_Indices = np.flatnonzero(is_holdout).astype(np.int32)
            if len(train_Indices) == 0 or len(holdout_Indices) == 0:
                raise AssertionError(
                    f"Invalid non-empty holdout split: len(train)={len(train_Indices)}, len(holdout)={len(holdout_Indices)}"
                )
            train_parents = {cpids[i] for i in train_Indices.tolist()}
            holdout_parents = {cpids[i] for i in holdout_Indices.tolist()}
            overlap_parents = train_parents & holdout_set
            if len(overlap_parents) != 0:
                raise AssertionError(f"Train and holdout parent overlap: {overlap_parents} != empty!")
            if holdout_parents != holdout_set:
                raise AssertionError("Holdout parent set in parquet != holdout JSON!")
        else:
            is_holdout = np.zeros((n_total_windows,), dtype=np.bool_)
            train_Indices = np.arange(n_total_windows, dtype=np.int32)
            holdout_Indices = np.empty((0,), dtype=np.int32)
        if not bool(win_tbl["state7_t0_ok"].to_numpy(zero_copy_only=False).all()):
            raise ValueError("calvin_stage3_windows.parquet contains state7_t0_ok == False!")

        self.win_raw_frame_idx = np.ascontiguousarray(
            win_tbl["raw_frame_index"].to_numpy(zero_copy_only=False), dtype=np.int32
        )
        self.win_cache_row_idx = np.ascontiguousarray(
            win_tbl["cache_row_idx"].to_numpy(zero_copy_only=False), dtype=np.int32
        )
        self.win_parent_row = np.ascontiguousarray(
            win_tbl["parent_row"].to_numpy(zero_copy_only=False), dtype=np.int32
        )
        self.win_local_anchor = np.ascontiguousarray(
            win_tbl["local_anchor"].to_numpy(zero_copy_only=False), dtype=np.int32
        )
        pq_of_t0 = win_tbl["open_frac_t0"].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        pq_ofp_t0 = win_tbl["open_frac_present_t0"].to_numpy(zero_copy_only=False).astype(np.bool_, copy=False)
        del win_tbl

        cdir = Path(vq_cache_dir).resolve(strict=True)
        self.vq_cur_mmap = np.load(str(cdir / "cur_rgb.npy"), mmap_mode="r")
        self.vq_goal_mmap = np.load(str(cdir / "goal_rgb.npy"), mmap_mode="r")
        self.vq_text_mmap = np.load(str(cdir / "text_ids.npy"), mmap_mode="r")
        n_orig_cache_rows = int(self.vq_cur_mmap.shape[0])
        if (
            n_orig_cache_rows <= 0
            or self.vq_cur_mmap.shape != (n_orig_cache_rows, 256)
            or self.vq_goal_mmap.shape != (n_orig_cache_rows, 256)
            or self.vq_text_mmap.shape != (n_orig_cache_rows, 128)
        ):
            raise ValueError(f"Unexpected VQ cache mmap shapes in {cdir}!")
        if stage3_man is not None and int(stage3_man.get("n_orig_cache_rows", -1)) != n_orig_cache_rows:
            raise ValueError(
                f"stage3_manifest n_orig_cache_rows={stage3_man.get('n_orig_cache_rows')} != vq_cache {n_orig_cache_rows}"
            )

        if int(self.win_cache_row_idx.min()) < 0 or int(self.win_cache_row_idx.max()) >= n_orig_cache_rows:
            raise ValueError(f"cache_row_idx out of bounds [0, {n_orig_cache_rows})!")

        full_Indices = np.arange(n_total_windows, dtype=np.int32)
        for arr in (
            full_Indices,
            train_Indices,
            holdout_Indices,
            self.win_raw_frame_idx,
            self.win_cache_row_idx,
            self.win_parent_row,
            self.win_local_anchor,
            is_holdout,
        ):
            arr.flags.writeable = False

        self.n_unique_frames: int = n_unique_frames
        self.n_total_windows: int = n_total_windows
        self.n_orig_cache_rows: int = n_orig_cache_rows
        self.full_window_indices: np.ndarray = full_Indices
        self.train_window_indices: np.ndarray = train_Indices
        self.holdout_window_indices: np.ndarray = holdout_Indices
        self.is_holdout: np.ndarray = is_holdout

        arrow_path = self.parents_arrow_path

        with pa.memory_map(str(arrow_path), "r") as src:
            pt = ipc.open_file(src).read_all()
        n_fine_parents = int(pt.num_rows)
        if n_fine_parents <= 0:
            raise ValueError(f"Empty parents arrow file: {arrow_path}")
        if stage3_man is not None and int(stage3_man.get("n_fine_parents", -1)) != n_fine_parents:
            raise ValueError(
                f"stage3_manifest n_fine_parents={stage3_man.get('n_fine_parents')} != arrow {n_fine_parents}"
            )
        self.n_fine_parents: int = n_fine_parents

        numeric_col = pt["numeric_npz"]
        pose6_chunks: List[np.ndarray] = []
        width_chunks: List[np.ndarray] = []
        pidx_chunks: List[np.ndarray] = []
        rel7_chunks: List[np.ndarray] = []
        frame_offsets = np.empty((n_fine_parents + 1,), dtype=np.int32)
        act_offsets = np.empty((n_fine_parents + 1,), dtype=np.int32)
        f_cur = 0
        a_cur = 0
        for prow in range(n_fine_parents):
            frame_offsets[prow] = f_cur
            act_offsets[prow] = a_cur
            blob = numeric_col[prow].as_py()
            with np.load(io.BytesIO(blob), allow_pickle=False) as z:
                pidx = np.asarray(z["physical_indices"], dtype=np.int32)
                w = np.asarray(z["width_raw_m"], dtype=np.float64)
                sn15 = np.asarray(z["state_native15"], dtype=np.float64)
                sp = np.asarray(z["state_present"], dtype=np.bool_)
                nr7 = np.asarray(z["native_relative7"], dtype=np.float64)
            L = int(pidx.shape[0])
            if L < 11 or nr7.shape != (L - 1, 7) or sn15.shape != (L, 15):
                raise ValueError(f"Malformed trajectory in parent_row={prow}: L={L}, nr7={nr7.shape}")
            if (not np.isfinite(sn15[:, :6]).all()) or (not bool(sp[:, :6].all())):
                raise ValueError(f"Non-finite or missing pose6 in parent_row={prow}")
            if not np.isfinite(w).all():
                raise ValueError(f"Non-finite width_raw_m in parent_row={prow}")
            if not np.isfinite(nr7).all():
                raise ValueError(f"Non-finite native_relative7 in parent_row={prow}")
            if np.any((nr7[:, 6] != -1.0) & (nr7[:, 6] != 1.0)):
                raise ValueError(f"Non-binary dim-6 gripper action in parent_row={prow}")

            pose6_chunks.append(sn15[:, :6].astype(np.float32))
            width_chunks.append(w)
            pidx_chunks.append(pidx)
            rel7_chunks.append(nr7.astype(np.float32))
            f_cur += L
            a_cur += L - 1

        frame_offsets[n_fine_parents] = f_cur
        act_offsets[n_fine_parents] = a_cur
        del numeric_col, pt

        flat_pose6 = np.concatenate(pose6_chunks, axis=0)
        flat_width_f64 = np.concatenate(width_chunks, axis=0)
        flat_open_frac, flat_open_present = _encode_metric_grip_width_calvin(flat_width_f64)
        del pose6_chunks, width_chunks

        flat_state7 = np.empty((f_cur, 7), dtype=np.float32)
        flat_state7[:, :6] = flat_pose6
        flat_state7[:, 6] = flat_width_f64.astype(np.float32)
        del flat_pose6, flat_width_f64

        flat_state7_valid = np.ones((f_cur, 7), dtype=np.bool_)
        flat_state7_valid[:, 6] = flat_open_present
        del flat_open_present

        flat_phys_idx = np.concatenate(pidx_chunks, axis=0)
        flat_native_rel7 = np.concatenate(rel7_chunks, axis=0)
        del pidx_chunks, rel7_chunks

        prow_all = self.win_parent_row
        loc_all = self.win_local_anchor
        if int(prow_all.min()) < 0 or int(prow_all.max()) >= n_fine_parents:
            raise AssertionError(
                f"win_parent_row out of [0, {n_fine_parents}): "
                f"[{int(prow_all.min())}, {int(prow_all.max())}]"
            )
        if int(loc_all.min()) < 0:
            raise AssertionError(f"Negative win_local_anchor found: min={int(loc_all.min())}")
        f_lens = frame_offsets[prow_all + 1] - frame_offsets[prow_all]
        a_lens = act_offsets[prow_all + 1] - act_offsets[prow_all]
        if not bool(np.all((loc_all + 10) < f_lens)):
            raise AssertionError("Window H=10 frame boundary violation: loc + 10 >= f_len!")
        if not bool(np.all((loc_all + 10) <= a_lens)):
            raise AssertionError("Window H=10 action boundary violation: loc + 10 > a_len!")

        t0_flat_pos = frame_offsets[prow_all] + loc_all
        for k_off in range(11):
            if not np.array_equal(flat_phys_idx[t0_flat_pos + k_off], self.win_raw_frame_idx + k_off):
                raise AssertionError(
                    f"Flat physical_indices continuity violation at offset k={k_off}!"
                )

        max_fs_idx = len(self.frame_slots)
        for p_chk in (0, 2, 4, 5, 6, 8, 10):
            ts_p = flat_phys_idx[t0_flat_pos + p_chk]
            if int(ts_p.min()) < 0 or int(ts_p.max()) >= max_fs_idx:
                raise AssertionError(
                    f"Phase p={p_chk} physical index out of frame_slots bounds [0, {max_fs_idx})!"
                )
            slots_p = self.frame_slots[ts_p]
            if int(slots_p.min()) < 0 or int(slots_p.max()) >= n_unique_frames:
                raise AssertionError(
                    f"Phase p={p_chk} frame_slots out of [0, {n_unique_frames}): "
                    f"[{int(slots_p.min())}, {int(slots_p.max())}]"
                )

        if not np.array_equal(flat_state7_valid[t0_flat_pos, 6], pq_ofp_t0):
            raise AssertionError("Flat open_frac_present_t0 mismatch parquet open_frac_present_t0!")
        if float(np.max(np.abs(flat_open_frac[t0_flat_pos] - pq_of_t0))) > 1e-6:
            raise AssertionError("Flat open_frac_t0 mismatch parquet open_frac_t0!")
        del flat_open_frac

        for arr in (frame_offsets, act_offsets, flat_state7, flat_state7_valid, flat_phys_idx, flat_native_rel7):
            arr.flags.writeable = False

        self.parent_frame_offsets: np.ndarray = frame_offsets
        self.parent_act_offsets: np.ndarray = act_offsets
        self.flat_state7: np.ndarray = flat_state7
        self.flat_state7_valid: np.ndarray = flat_state7_valid
        self.flat_phys_idx: np.ndarray = flat_phys_idx
        self.flat_native_rel7: np.ndarray = flat_native_rel7

        self.flat_table_bytes: int = int(
            frame_offsets.nbytes
            + act_offsets.nbytes
            + flat_state7.nbytes
            + flat_state7_valid.nbytes
            + flat_phys_idx.nbytes
            + flat_native_rel7.nbytes
        )

        self.init_elapsed_s: float = time.perf_counter() - t0


class CalvinV8TripleStore:

    def __init__(
        self,
        *,
        uD_cache_dir: Path,
        ref_planner_cache_dir: Path,
        expected_e_tok_sha256: Optional[str] = None,
        expected_ttok_weights_sha256: Optional[str] = None,
        store_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.base = CalvinStage3FlatStore(**(store_kwargs or {}))
        self.uD_cache_dir = Path(uD_cache_dir).resolve(strict=True)
        self.ref_cache_dir = Path(ref_planner_cache_dir).resolve(strict=True)

        uD_man_p = self.uD_cache_dir / "uD_cache_manifest.json"
        if not uD_man_p.is_file():
            raise FileNotFoundError(f"Missing uD_cache_manifest.json in {self.uD_cache_dir}")
        self.uD_manifest: Dict[str, Any] = json.loads(uD_man_p.read_text(encoding="utf-8"))
        if not (
            self.uD_manifest.get("uD_parity_verified") is True
            or self.uD_manifest.get("parity_verified_exact_zero") is True
        ):
            raise ValueError("uD_cache_manifest lacks verified parity flag!")
        if expected_e_tok_sha256 is not None and self.uD_manifest.get("e_tok_sha256") != expected_e_tok_sha256:
            raise ValueError(
                f"u_D e_tok_sha256 mismatch: cache={self.uD_manifest.get('e_tok_sha256')} != expected={expected_e_tok_sha256}"
            )
        if expected_ttok_weights_sha256 is not None and self.uD_manifest.get("ttok_weights_sha256") != expected_ttok_weights_sha256:
            raise ValueError(
                f"u_D ttok_weights_sha256 mismatch: cache={self.uD_manifest.get('ttok_weights_sha256')} != expected={expected_ttok_weights_sha256}"
            )
        uD_path = self.uD_cache_dir / "u_D.npy"
        exp_ud_sha = self.uD_manifest.get("u_D_sha256")
        if not is_sha256_digest(exp_ud_sha):
            raise ValueError("uD_cache_manifest missing required u_D_sha256!")
        if int(os.environ.get("RANK", "0")) == 0 and not fast_verify_enabled():
            h_ud = hashlib.sha256()
            with uD_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(8 << 20), b""):
                    h_ud.update(chunk)
            if h_ud.hexdigest() != exp_ud_sha:
                raise ValueError(f"u_D.npy SHA-256 mismatch: {h_ud.hexdigest()} != {exp_ud_sha}")
        self.uD_mm = np.load(str(uD_path), mmap_mode="r")
        n_rows = int(len(self.base.win_cache_row_idx))
        if (
            self.uD_mm.shape != (n_rows, 256, 32)
            or self.uD_mm.dtype != np.float32
            or uD_path.stat().st_size != self.uD_mm.offset + self.uD_mm.nbytes
        ):
            raise ValueError(f"Unexpected u_D.npy shape/dtype: {self.uD_mm.shape} {self.uD_mm.dtype}")

        ref_man_p = self.ref_cache_dir / "cache_manifest.json"
        if not ref_man_p.is_file():
            raise FileNotFoundError(f"Missing cache_manifest.json in {self.ref_cache_dir}")
        self.ref_manifest: Dict[str, Any] = json.loads(ref_man_p.read_text(encoding="utf-8"))
        if self.ref_manifest.get("parity_verified_exact_zero") is not True:
            raise ValueError("Reference planner cache lacks parity_verified_exact_zero == True!")
        req_ref_files = (
            "filled_mask.npy",
            "row_sig_u64.npy",
            "arg_bins6.npy",
            "g_D_hard.npy",
            "p_open.npy",
            "wte_weight.pt",
        )
        ref_file_shas = self.ref_manifest.get("file_sha256")
        if not isinstance(ref_file_shas, dict) or any(
            not isinstance(ref_file_shas.get(fn), str) or not ref_file_shas[fn] for fn in req_ref_files
        ):
            raise ValueError("Reference planner cache manifest missing complete file_sha256 entries!")
        if int(os.environ.get("RANK", "0")) == 0:
            from actionsketch.ckpt_io import stage_ckpt_for_load

            for fn in req_ref_files:
                exp_sha = ref_file_shas[fn]
                fp = self.ref_cache_dir / fn
                if not fp.is_file():
                    raise FileNotFoundError(f"Missing reference cache file: {fp}")
                read_fp = stage_ckpt_for_load(fp) if fn.endswith(".pt") else fp
                h_f = hashlib.sha256()
                with read_fp.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(8 << 20), b""):
                        h_f.update(chunk)
                if h_f.hexdigest() != exp_sha:
                    raise ValueError(f"Reference cache {fn} SHA-256 mismatch: {h_f.hexdigest()} != {exp_sha}")
        if self.ref_manifest.get("grip_hard_decode") != "p64_ge_0p5":
            raise ValueError(
                f"Reference planner cache grip_hard_decode={self.ref_manifest.get('grip_hard_decode')!r} != 'p64_ge_0p5'"
            )
        if self.uD_manifest.get("frontend_manifest") != self.ref_manifest.get("frontend_manifest"):
            raise ValueError("u_D cache frontend_manifest mismatch vs reference planner cache!")
        ud_contract = self.uD_manifest.get("uD_build_contract")
        if not isinstance(ud_contract, dict):
            raise ValueError("u_D cache manifest missing uD_build_contract!")
        ref_sig = self.ref_manifest.get("row_sig_sha256")
        ref_det = self.ref_manifest.get("deterministic")
        ref_cmp = self.ref_manifest.get("compile_blocks")
        ref_bsz = self.ref_manifest.get("batch_size")
        ref_gdec = self.ref_manifest.get("grip_hard_decode")
        if (
            not isinstance(ref_sig, str)
            or not ref_sig
            or not isinstance(ref_det, bool)
            or not isinstance(ref_cmp, bool)
            or type(ref_bsz) is not int
            or ref_bsz < 1
        ):
            raise ValueError("Reference planner cache manifest missing or invalid required contract fields!")
        expected_ref_fields = (
            ("ref_row_sig_sha256", ref_sig),
            ("ref_deterministic", ref_det),
            ("ref_compile_blocks", ref_cmp),
            ("ref_batch_size", ref_bsz),
            ("ref_grip_hard_decode", ref_gdec),
        )
        for ck, exp_v in expected_ref_fields:
            if ck not in ud_contract or type(ud_contract[ck]) is not type(exp_v) or ud_contract[ck] != exp_v:
                raise ValueError(f"u_D cache uD_build_contract mismatch for {ck}!")
        self.ref_filled_mm = np.load(str(self.ref_cache_dir / "filled_mask.npy"), mmap_mode="r")
        if self.ref_filled_mm.shape != (n_rows,) or (not bool(np.asarray(self.ref_filled_mm).all())):
            raise ValueError("Reference planner cache has unfilled windows!")
        self.ref_sig_mm = np.load(str(self.ref_cache_dir / "row_sig_u64.npy"), mmap_mode="r")
        self.ref_bins6_mm = np.load(str(self.ref_cache_dir / "arg_bins6.npy"), mmap_mode="r")
        self.ref_gh_mm = np.load(str(self.ref_cache_dir / "g_D_hard.npy"), mmap_mode="r")
        p_open_path = self.ref_cache_dir / "p_open.npy"
        if p_open_path.is_file():
            self.ref_p_open_mm: Optional[np.ndarray] = np.load(str(p_open_path), mmap_mode="r")
            if self.ref_p_open_mm.shape != (n_rows, 10) or self.ref_p_open_mm.dtype != np.float32:
                raise ValueError(
                    f"Unexpected p_open.npy shape/dtype: {self.ref_p_open_mm.shape} {self.ref_p_open_mm.dtype}"
                )
        else:
            self.ref_p_open_mm = None
        from actionsketch.ckpt_io import stage_ckpt_for_load

        staged_wte = stage_ckpt_for_load(self.ref_cache_dir / "wte_weight.pt")
        self.wte_weight_cpu = torch.load(str(staged_wte), map_location="cpu", weights_only=True)

        t0_flat = self.base.parent_frame_offsets[self.base.win_parent_row] + self.base.win_local_anchor
        for p_chk in (0, 5, 10):
            ts_p = self.base.flat_phys_idx[t0_flat + p_chk]
            if int(ts_p.min()) < 0 or int(ts_p.max()) >= len(self.base.frame_slots):
                raise AssertionError(f"Phase p={p_chk} physical index out of bounds!")
            slots_p = self.base.frame_slots[ts_p]
            if int(slots_p.min()) < 0 or int(slots_p.max()) >= self.base.n_unique_frames:
                raise AssertionError(f"Phase p={p_chk} invalid frame slot found!")

        arrow_path = self.base.parents_arrow_path
        with pa.memory_map(str(arrow_path), "r") as src:
            pt = ipc.open_file(src).read_all()
        n_fine_parents = int(self.base.n_fine_parents)
        if len(pt) != n_fine_parents:
            raise AssertionError(f"Expected {n_fine_parents} parents in {arrow_path}, got {len(pt)}")
        col = pt["numeric_npz"]
        n_frames = int(self.base.flat_state7.shape[0])
        n_acts = int(self.base.flat_native_rel7.shape[0])
        st7_64 = np.empty((n_frames, 7), dtype=np.float64)
        nr7_64 = np.empty((n_acts, 7), dtype=np.float64)
        f_cur = 0
        a_cur = 0
        raw_sn15_dtype = None
        raw_w_dtype = None
        raw_nr7_dtype = None
        for prow in range(n_fine_parents):
            with np.load(io.BytesIO(col[prow].as_py())) as z:
                for _k in ("state_native15", "width_raw_m", "native_relative7"):
                    if z[_k].dtype != np.float64:
                        raise TypeError(f"parent={prow} field={_k} has dtype={z[_k].dtype} != float64!")
                if raw_sn15_dtype is None:
                    raw_sn15_dtype = str(z["state_native15"].dtype)
                    raw_w_dtype = str(z["width_raw_m"].dtype)
                    raw_nr7_dtype = str(z["native_relative7"].dtype)
                sn15 = np.asarray(z["state_native15"], dtype=np.float64)
                w_raw = np.asarray(z["width_raw_m"], dtype=np.float64)
                nr7 = np.asarray(z["native_relative7"], dtype=np.float64)
            L = int(sn15.shape[0])
            if (
                f_cur != int(self.base.parent_frame_offsets[prow])
                or a_cur != int(self.base.parent_act_offsets[prow])
                or w_raw.shape != (L,)
                or nr7.shape != (L - 1, 7)
            ):
                raise AssertionError(f"Parent offset/shape mismatch at prow={prow}")
            if (not np.isfinite(sn15[:, :6]).all()) or (not np.isfinite(nr7).all()):
                raise FloatingPointError(f"Non-finite pose6/nr7 at prow={prow}")
            st7_64[f_cur : f_cur + L, :6] = sn15[:, :6]
            st7_64[f_cur : f_cur + L, 6] = w_raw
            nr7_64[a_cur : a_cur + L - 1] = nr7
            f_cur += L
            a_cur += L - 1
        if f_cur != n_frames or a_cur != n_acts:
            raise AssertionError(f"Total frame/act count mismatch: ({f_cur},{a_cur}) != ({n_frames},{n_acts})")
        st7_64.flags.writeable = False
        nr7_64.flags.writeable = False
        self.flat_state7_f64 = st7_64
        self.flat_nr7_f64 = nr7_64
        self.source_raw_dtypes = {
            "state_native15": raw_sn15_dtype,
            "width_raw_m": raw_w_dtype,
            "native_relative7": raw_nr7_dtype,
        }

        self.centers_16_f64 = np.array([-0.9375 + 0.125 * k for k in range(16)], dtype=np.float64)
        self.q01_6 = np.asarray(self.base.q01_eff, dtype=np.float64)[:6]
        self.q99_6 = np.asarray(self.base.q99_eff, dtype=np.float64)[:6]
        self.span_6 = self.q99_6 - self.q01_6

    def assemble_batch(
        self,
        fd: int,
        win_idxs: np.ndarray,
        *,
        load_t10: bool = True,
        load_uD: bool = True,
    ) -> Dict[str, torch.Tensor]:
        bsz = int(len(win_idxs))
        t0_st = np.empty((bsz, 200, 200, 3), dtype=np.uint8)
        t0_wr = np.empty((bsz, 84, 84, 3), dtype=np.uint8)
        t5_st = np.empty((bsz, 200, 200, 3), dtype=np.uint8)
        t5_wr = np.empty((bsz, 84, 84, 3), dtype=np.uint8)
        t10_st = np.empty((bsz, 200, 200, 3), dtype=np.uint8) if load_t10 else None
        t10_wr = np.empty((bsz, 84, 84, 3), dtype=np.uint8) if load_t10 else None

        st7_0 = np.empty((bsz, 7), dtype=np.float64)
        st7_0_v = np.empty((bsz, 7), dtype=np.bool_)
        st7_0_p5 = np.zeros((bsz, 7), dtype=np.float64)
        st7_0_p5_v = np.zeros((bsz, 7), dtype=np.bool_)
        has_t0_p5 = np.zeros((bsz,), dtype=np.bool_)
        st7_5 = np.empty((bsz, 7), dtype=np.float64)
        st7_5_v = np.empty((bsz, 7), dtype=np.bool_)
        nr7_b = np.empty((bsz, 10, 7), dtype=np.float64)

        b = self.base
        f_off = b.parent_frame_offsets
        a_off = b.parent_act_offsets
        pidx = b.flat_phys_idx
        fslots = b.frame_slots
        st7_all = self.flat_state7_f64
        st7_v_all = b.flat_state7_valid
        nr7_all = self.flat_nr7_f64

        for j in range(bsz):
            wi = int(win_idxs[j])
            prow = int(b.win_parent_row[wi])
            loc = int(b.win_local_anchor[wi])
            fb = int(f_off[prow]) + loc
            ab = int(a_off[prow]) + loc

            s0 = int(fslots[int(pidx[fb])])
            s5 = int(fslots[int(pidx[fb + 5])])
            phase_reads = [(s0, t0_st, t0_wr), (s5, t5_st, t5_wr)]
            if load_t10 and t10_st is not None and t10_wr is not None:
                s10 = int(fslots[int(pidx[fb + 10])])
                phase_reads.append((s10, t10_st, t10_wr))

            for slot_i, dst_s, dst_w in phase_reads:
                if hasattr(os, "pread"):
                    raw = os.pread(fd, FRAME_BYTES, slot_i * FRAME_BYTES)
                else:
                    os.lseek(fd, slot_i * FRAME_BYTES, os.SEEK_SET)
                    raw = os.read(fd, FRAME_BYTES)
                if len(raw) != FRAME_BYTES:
                    raise IOError(f"Short frame read at slot={slot_i}")
                dst_s[j] = np.frombuffer(raw, dtype=np.uint8, count=STATIC_BYTES, offset=0).reshape(STATIC_SHAPE)
                dst_w[j] = np.frombuffer(raw, dtype=np.uint8, count=WRIST_BYTES, offset=STATIC_BYTES).reshape(WRIST_SHAPE)

            st7_0[j] = st7_all[fb]
            st7_0_v[j] = st7_v_all[fb]
            if loc >= 5 and (int(pidx[fb]) - int(pidx[fb - 5])) == 5:
                st7_0_p5[j] = st7_all[fb - 5]
                st7_0_p5_v[j] = st7_v_all[fb - 5]
                has_t0_p5[j] = True
            st7_5[j] = st7_all[fb + 5]
            st7_5_v[j] = st7_v_all[fb + 5]
            nr7_b[j] = nr7_all[ab : ab + 10]

        c_rows = b.win_cache_row_idx[win_idxs]
        cur_vq = np.array(b.vq_cur_mmap[c_rows], dtype=np.int64, copy=True)
        text_ids = np.array(b.vq_text_mmap[c_rows], dtype=np.int64, copy=True)

        exp_sig = compute_planner_row_sig_u64(win_idxs, cur_vq, text_ids)
        if not np.array_equal(exp_sig, np.asarray(self.ref_sig_mm[win_idxs], dtype=np.uint64)):
            raise ValueError("row_sig_u64 mismatch in CalvinV8TripleStore!")

        aff6_f64 = 2.0 * (nr7_b[:, :, :6] - self.q01_6) / self.span_6 - 1.0
        clip6_f64 = np.clip(aff6_f64, -1.0, 1.0)
        raw_g = nr7_b[:, :, 6]
        if (not np.isfinite(raw_g).all()) or bool(np.any((raw_g != -1.0) & (raw_g != 1.0))):
            raise ValueError("Non-binary or non-finite ground-truth gripper action in CalvinV8TripleStore.assemble_batch!")
        g_star_f64 = raw_g.copy()

        bins6 = np.array(self.ref_bins6_mm[win_idxs], dtype=np.uint8, copy=True)
        A_D_f64 = self.centers_16_f64[bins6]
        g_D_hard = np.array(self.ref_gh_mm[win_idxs], dtype=np.int8, copy=True).astype(np.float32)
        u_D = np.array(self.uD_mm[win_idxs], dtype=np.float32, copy=True) if load_uD else None

        instr_ids, instr_valid = extract_pure_instruction_ids(torch.from_numpy(text_ids), strict=True)

        out: Dict[str, torch.Tensor] = {
            "window_idx": torch.from_numpy(np.array(win_idxs, dtype=np.int64, copy=True)),
            "t0_static_u8": torch.from_numpy(t0_st),
            "t0_wrist_u8": torch.from_numpy(t0_wr),
            "t5_static_u8": torch.from_numpy(t5_st),
            "t5_wrist_u8": torch.from_numpy(t5_wr),
            "state7_t0_f64": torch.from_numpy(st7_0),
            "state7_t0_valid": torch.from_numpy(st7_0_v),
            "state7_t0_prev5_f64": torch.from_numpy(st7_0_p5),
            "state7_t0_prev5_valid": torch.from_numpy(st7_0_p5_v),
            "has_t0_prev5": torch.from_numpy(has_t0_p5),
            "state7_t5_f64": torch.from_numpy(st7_5),
            "state7_t5_valid": torch.from_numpy(st7_5_v),
            "A_star_clip_10": torch.from_numpy(clip6_f64.astype(np.float32)),
            "A_star_clip_0": torch.from_numpy(clip6_f64[:, 0:5, :].astype(np.float32)),
            "A_star_clip_5": torch.from_numpy(clip6_f64[:, 5:10, :].astype(np.float32)),
            "A_exec_phys_10": torch.from_numpy(aff6_f64.astype(np.float32)),
            "A_exec_phys_0": torch.from_numpy(aff6_f64[:, 0:5, :].astype(np.float32)),
            "A_exec_phys_5": torch.from_numpy(aff6_f64[:, 5:10, :].astype(np.float32)),
            "g_star_10": torch.from_numpy(g_star_f64.astype(np.float32)),
            "g_star_0": torch.from_numpy(g_star_f64[:, 0:5].astype(np.float32)),
            "g_star_5": torch.from_numpy(g_star_f64[:, 5:10].astype(np.float32)),
            "A_D_10": torch.from_numpy(A_D_f64.astype(np.float32)),
            "A_D_0": torch.from_numpy(A_D_f64[:, 0:5, :].astype(np.float32)),
            "A_D_5": torch.from_numpy(A_D_f64[:, 5:10, :].astype(np.float32)),
            "g_D_10": torch.from_numpy(g_D_hard.copy()),
            "g_D_0": torch.from_numpy(g_D_hard[:, 0:5].copy()),
            "g_D_5": torch.from_numpy(g_D_hard[:, 5:10].copy()),
            "g_D_4": torch.from_numpy(g_D_hard[:, 4].copy()),
            "cur_vq": torch.from_numpy(cur_vq),
            "instr_ids": instr_ids,
            "instr_valid": instr_valid,
        }
        if load_t10 and t10_st is not None and t10_wr is not None:
            out["t10_static_u8"] = torch.from_numpy(t10_st)
            out["t10_wrist_u8"] = torch.from_numpy(t10_wr)
        if load_uD and u_D is not None:
            out["u_D"] = torch.from_numpy(u_D)
        if self.ref_p_open_mm is not None:
            p10 = np.array(self.ref_p_open_mm[win_idxs, :], dtype=np.float32, copy=True)
            if (not np.isfinite(p10).all()) or float(p10.min()) < 0.0 or float(p10.max()) > 1.0:
                raise ValueError(
                    f"Invalid p_open_10 values: min={float(np.nanmin(p10))}, max={float(np.nanmax(p10))}"
                )
            out["p_open_10"] = torch.from_numpy(p10.copy())
            out["p_open_0"] = torch.from_numpy(p10[:, 0:5].copy())
            out["p_open_5"] = torch.from_numpy(p10[:, 5:10].copy())
        return out


class PrefetchedCalvinV8Loader:

    def __init__(
        self,
        store: CalvinV8TripleStore,
        *,
        split: str = "full",
        batch_size: int = 16,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 2026,
        prefetch: int = 3,
        pin_memory: bool = False,
        cuda_device_idx: Optional[int] = None,
        drop_last: bool = True,
        shuffle: bool = True,
        load_t10: bool = True,
        load_uD: bool = True,
    ) -> None:
        self.store = store
        self.load_t10 = bool(load_t10)
        self.load_uD = bool(load_uD)
        self.split = str(split)
        if self.split == "train":
            self.indices = np.asarray(store.base.train_window_indices, dtype=np.int64)
        elif self.split == "val":
            self.indices = np.asarray(store.base.holdout_window_indices, dtype=np.int64)
            if len(self.indices) == 0:
                raise ValueError("split='val' requires an explicit holdout split; use split='full' in full-dataset mode.")
        elif self.split == "full":
            tr_idx = np.asarray(store.base.train_window_indices, dtype=np.int64)
            ho_idx = np.asarray(store.base.holdout_window_indices, dtype=np.int64)
            if len(np.unique(tr_idx)) != len(tr_idx) or len(np.unique(ho_idx)) != len(ho_idx):
                raise ValueError("Duplicate indices inside train or holdout split!")
            if len(ho_idx) > 0 and len(np.intersect1d(tr_idx, ho_idx)) != 0:
                raise ValueError("Non-empty overlap between train and holdout window indices!")
            full_idx = np.sort(np.concatenate([tr_idx, ho_idx])) if len(ho_idx) > 0 else np.sort(tr_idx)
            n_total = int(len(store.base.win_cache_row_idx))
            if len(full_idx) != n_total or (not np.array_equal(full_idx, np.arange(n_total, dtype=np.int64))):
                raise ValueError(
                    f"full split union len={len(full_idx)} does not equal exact valid window range 0..{n_total - 1}!"
                )
            self.indices = full_idx
        else:
            raise ValueError(f"Unknown split={self.split!r}; expected one of ('train', 'val', 'full')!")
        self.indices_sha256 = hashlib.sha256(np.ascontiguousarray(self.indices, dtype=np.int64).tobytes()).hexdigest()
        self.batch_size = int(batch_size)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.prefetch = int(prefetch)
        self.pin_memory = bool(pin_memory) and torch.cuda.is_available()
        self.cuda_device_idx = cuda_device_idx
        self.drop_last = bool(drop_last)
        self.shuffle = bool(shuffle)
        if (not self.drop_last) and self.world_size != 1:
            raise ValueError("drop_last=False is only supported for single-rank (world_size=1) full evaluation!")
        if self.drop_last:
            self.steps_per_epoch = len(self.indices) // (self.batch_size * self.world_size)
            self.usable_windows_per_epoch = self.steps_per_epoch * self.batch_size * self.world_size
            self.dropped_tail_windows_per_epoch = len(self.indices) - self.usable_windows_per_epoch
        else:
            self.steps_per_epoch = (len(self.indices) + self.batch_size - 1) // self.batch_size
            self.usable_windows_per_epoch = len(self.indices)
            self.dropped_tail_windows_per_epoch = 0

    def iter_epoch(self, epoch: int, start_step: int = 0) -> Iterator[Dict[str, torch.Tensor]]:
        if self.shuffle:
            rng = np.random.default_rng(self.seed + 1000003 * int(epoch))
            ordered = self.indices[rng.permutation(len(self.indices))]
        else:
            ordered = self.indices
        if self.drop_last:
            usable = self.steps_per_epoch * self.batch_size * self.world_size
            plan = ordered[:usable].reshape(self.steps_per_epoch, self.world_size, self.batch_size)
            my_plan = [plan[s, self.rank, :] for s in range(start_step, self.steps_per_epoch)]
        else:
            my_plan = [
                ordered[s * self.batch_size : min(len(ordered), (s + 1) * self.batch_size)]
                for s in range(start_step, self.steps_per_epoch)
            ]

        q: "queue.Queue[Any]" = queue.Queue(maxsize=self.prefetch)
        stop_ev = threading.Event()
        err_box: list[BaseException] = []

        def _worker() -> None:
            fd = -1
            try:
                if self.pin_memory and self.cuda_device_idx is not None:
                    torch.cuda.set_device(int(self.cuda_device_idx))
                fd = os.open(str(self.store.base.bin_path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
                for step_arr in my_plan:
                    if stop_ev.is_set():
                        break
                    batch = self.store.assemble_batch(fd, step_arr, load_t10=self.load_t10, load_uD=self.load_uD)
                    if self.pin_memory:
                        batch = {k: (v.pin_memory() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                    while not stop_ev.is_set():
                        try:
                            q.put(batch, timeout=0.2)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                err_box.append(exc)
            finally:
                try:
                    if fd >= 0:
                        os.close(fd)
                except OSError:
                    pass
                while True:
                    try:
                        q.put(None, timeout=0.2)
                        break
                    except queue.Full:
                        if stop_ev.is_set():
                            break
                        continue

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    if err_box:
                        raise err_box[0]
                    break
                yield item
        finally:
            stop_ev.set()
            th.join(timeout=5.0)
