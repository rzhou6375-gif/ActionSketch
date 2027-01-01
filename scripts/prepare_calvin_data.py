from __future__ import annotations

import os
import shutil
import sys

if os.environ.get("ACTIONSKETCH_NCCL_COMPAT", "0") == "1":
    for _k, _v in {
        "NCCL_SHM_DISABLE": "1",
        "NCCL_P2P_DISABLE": "0",
        "NCCL_IB_DISABLE": "1",
        "NCCL_SOCKET_IFNAME": "lo",
        "NCCL_NVLS_ENABLE": "0",
        "NCCL_ALGO": "Ring",
        "NCCL_PROTO": "Simple",
        "NCCL_P2P_READ_ENABLE": "0",
    }.items():
        os.environ.setdefault(_k, _v)

for _k, _v in {
    "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "PYTHONHASHSEED": "0",
    "NVIDIA_TF32_OVERRIDE": "0",
}.items():
    os.environ.setdefault(_k, _v)

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import io
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from actionsketch.calvin_dataset import (
    FRAME_BYTES,
    STATIC_BYTES,
    STATIC_SHAPE,
    WRIST_BYTES,
    WRIST_SHAPE,
    _encode_metric_grip_width_calvin,
)
from actionsketch.eval_utils import DEFAULT_MAGVIT_DIR, load_local_magvit
from actionsketch.frontends import enforce_no_tf32
from mmadavla.data.utils import image_transform
from mmadavla.image_layout import merge_multiview_rgb
from as_shared_guard import sync_fd
from planner.calvin_common import atomic_write_json, load_calvin_abc_stats, sha256_file


class _DigestWriter(io.RawIOBase):
    def __init__(self, path: Path):
        super().__init__()
        self.output = path.open("wb")
        self.digest = hashlib.sha256()

    def writable(self):
        return True

    def tell(self):
        return self.output.tell()

    def write(self, block):
        size = self.output.write(block)
        if size != len(block):
            raise OSError("Incomplete CALVIN output write")
        self.digest.update(block)
        return size

    def close(self):
        if not self.closed:
            try:
                self.output.close()
            finally:
                super().close()



def _fixed_list_arr(arr: np.ndarray, width: int, pa_type: pa.DataType) -> pa.Array:
    flat = np.ascontiguousarray(arr).reshape(-1)
    return pa.FixedSizeListArray.from_arrays(pa.array(flat, type=pa_type), int(width))


def _quantize_16bin(vals: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    edges = np.linspace(-1.0, 1.0, 17, dtype=np.float64)
    norm = np.clip(2.0 * (vals - q0) / (q1 - q0 + 1e-8) - 1.0, -1.0, 1.0)
    return np.clip(np.searchsorted(edges, norm, side="right") - 1, 0, 15).astype(np.int16)


def _compute_hist5000_stats(
    all_actions_flat: np.ndarray,
    n_windows: int,
) -> Dict[str, Any]:
    if all_actions_flat.ndim != 2 or all_actions_flat.shape[1] != 7:
        raise ValueError(f"Expected (N, 7) action array, got {all_actions_flat.shape}")
    n_vec = int(all_actions_flat.shape[0])
    if n_vec != int(n_windows) * 10:
        raise ValueError(f"Action vector count {n_vec} != 10 * {n_windows}")
    g_min = np.min(all_actions_flat, axis=0).astype(np.float64)
    g_max = np.max(all_actions_flat, axis=0).astype(np.float64)
    g_mean = np.mean(all_actions_flat, axis=0).astype(np.float64)
    g_std = np.std(all_actions_flat, axis=0).astype(np.float64)
    q01 = np.empty((7,), dtype=np.float64)
    q99 = np.empty((7,), dtype=np.float64)
    t01 = 0.01 * float(n_vec)
    t99 = 0.99 * float(n_vec)
    for d in range(7):
        lo = float(g_min[d]) - 1e-10
        hi = float(g_max[d]) + 1e-10
        hist, edges = np.histogram(all_actions_flat[:, d], bins=5000, range=(lo, hi))
        csum = np.cumsum(hist, dtype=np.int64)
        i01 = int(np.searchsorted(csum, t01, side="left"))
        i99 = int(np.searchsorted(csum, t99, side="left"))
        q01[d] = float(edges[min(i01, 4999)])
        q99[d] = float(edges[min(i99, 4999)])
    return {
        "action_vectors": n_vec,
        "clip": [-1, 1],
        "dimensions": "all7_including_gripper",
        "epsilon": 1e-8,
        "histogram_bins": 5000,
        "histogram_edges": "global min-1e-10 to global max+1e-10",
        "max": [float(x) for x in g_max.tolist()],
        "mean": [float(x) for x in g_mean.tolist()],
        "min": [float(x) for x in g_min.tolist()],
        "policy": "source_q01_q99_hist5000_abc_h10_occurrence_all7_v1",
        "q01": [float(x) for x in q01.tolist()],
        "q99": [float(x) for x in q99.tolist()],
        "quantile": "left edge of first histogram bin whose cumulative count reaches q*N",
        "schema_version": 1,
        "split": "ABC_training",
        "status": "complete",
        "std": [float(x) for x in g_std.tolist()],
        "windows": int(n_windows),
    }


def _stats_from_windows(records, frame_slots, act_all):
    total = sum(e - s - 8 for _, _, s, e, _ in records)
    values = np.empty((total * 10, 7), dtype=np.float64)
    offset = 0
    for _, _, s, e, _ in records:
        spans = np.lib.stride_tricks.sliding_window_view(frame_slots[s:e+1], 10)
        end = offset + spans.size
        values[offset:end] = act_all[spans.reshape(-1)]
        offset = end
    if offset != total * 10:
        raise AssertionError("Action vector fill mismatch")
    return _compute_hist5000_stats(values, n_windows=total)


def _collect_valid_annotations(
    raw_dir: Path,
) -> Tuple[List[Tuple[int, int, int, int, str]], np.ndarray, Dict[str, int]]:
    ep_path = raw_dir / "ep_start_end_ids.npy"
    ann_path = raw_dir / "lang_annotations" / "auto_lang_ann.npy"
    if not ep_path.is_file():
        raise FileNotFoundError(f"Missing {ep_path}")
    if not ann_path.is_file():
        raise FileNotFoundError(f"Missing {ann_path}")

    episodes = np.asarray(np.load(str(ep_path), allow_pickle=False), dtype=np.int64)
    if episodes.ndim != 2 or episodes.shape[1] != 2:
        raise ValueError(f"Invalid ep_start_end_ids.npy shape: {episodes.shape}")
    ann_obj = np.load(str(ann_path), allow_pickle=True).item()
    spans = np.asarray(ann_obj["info"]["indx"], dtype=np.int64)
    instructions = ann_obj["language"]["ann"]
    if len(spans) != len(instructions):
        raise ValueError(f"Annotation spans/texts length mismatch: {len(spans)} vs {len(instructions)}")

    ep_starts = episodes[:, 0]
    ep_ends = episodes[:, 1]
    order_ep = np.argsort(ep_starts)
    ep_starts_s = ep_starts[order_ep]
    ep_ends_s = ep_ends[order_ep]

    frame_names = None
    if os.environ.get("ACTIONSKETCH_FAST_VERIFY") == "1":
        with os.scandir(raw_dir) as entries:
            frame_names = {
                name
                for entry in entries
                if (name := os.path.normcase(entry.name)).startswith("episode_")
                and name.endswith(".npz")
                and entry.is_file()
            }
    existing_cache: Dict[int, bool] = {}

    def _frame_exists(fidx: int) -> bool:
        name = f"episode_{fidx:07d}.npz"
        if frame_names is not None:
            return name in frame_names
        v = existing_cache.get(fidx)
        if v is None:
            v = (raw_dir / name).is_file()
            existing_cache[fidx] = v
        return v

    records: List[Tuple[int, int, int, int, str]] = []
    frame_set = set()
    n_short_skipped = 0
    n_out_of_ep_skipped = 0
    for aid in range(len(spans)):
        s = int(spans[aid][0])
        e = int(spans[aid][1])
        if e - s + 1 < 10:
            n_short_skipped += 1
            continue
        pos = int(np.searchsorted(ep_starts_s, s, side="right")) - 1
        if pos < 0 or e > int(ep_ends_s[pos]):
            n_out_of_ep_skipped += 1
            continue
        slot = int(order_ep[pos])
        missing_frames = [fi for fi in range(s, e + 1) if not _frame_exists(fi)]
        if missing_frames:
            raise FileNotFoundError(
                f"Corrupt raw dataset under {raw_dir}: annotation aid={aid} [{s}, {e}] missing {len(missing_frames)} frames (first={missing_frames[0]})"
            )
        records.append((slot, int(aid), s, e, str(instructions[aid])))
        frame_set.update(range(s, e + 1))

    records.sort(key=lambda x: (x[0], x[1]))
    uniq_frames = np.array(sorted(frame_set), dtype=np.int32)
    counts = {
        "n_raw_annotations": int(len(spans)),
        "n_valid_annotations": int(len(records)),
        "n_short_skipped": int(n_short_skipped),
        "n_out_of_ep_skipped": int(n_out_of_ep_skipped),
    }
    return records, uniq_frames, counts


def _read_frame(args_t: Tuple[str, int]):
    raw_dir_s, fidx = args_t
    fp = os.path.join(raw_dir_s, f"episode_{fidx:07d}.npz")
    with np.load(fp, allow_pickle=False) as z:
        rgb_s = np.ascontiguousarray(z["rgb_static"], dtype=np.uint8)
        rgb_w = np.ascontiguousarray(z["rgb_gripper"], dtype=np.uint8)
        obs15 = np.ascontiguousarray(z["robot_obs"], dtype=np.float64).reshape(-1)
        rel7 = np.ascontiguousarray(z["rel_actions"], dtype=np.float64).reshape(-1)
    if rgb_s.shape != STATIC_SHAPE or rgb_w.shape != WRIST_SHAPE:
        raise ValueError(f"Unexpected RGB shapes at episode_{fidx:07d}.npz: {rgb_s.shape}, {rgb_w.shape}")
    if obs15.shape != (15,) or rel7.shape != (7,):
        raise ValueError(f"Unexpected obs/act shapes at episode_{fidx:07d}.npz: {obs15.shape}, {rel7.shape}")
    if (not np.isfinite(obs15).all()) or (not np.isfinite(rel7).all()):
        raise FloatingPointError(f"Non-finite obs/act at episode_{fidx:07d}.npz")
    if rel7[6] not in (-1.0, 1.0):
        raise ValueError(f"Non-binary gripper action {rel7[6]} at episode_{fidx:07d}.npz")
    return rgb_s, rgb_w, obs15, rel7


def _frame_pixels(rgb_s, rgb_w):
    return image_transform(merge_multiview_rgb(third_rgb=rgb_s, gripper_rgb=rgb_w, rgb_size=256))


def _packed_pixels(frame):
    static = np.frombuffer(frame, np.uint8, count=STATIC_BYTES).reshape(STATIC_SHAPE)
    wrist = np.frombuffer(frame, np.uint8, offset=STATIC_BYTES).reshape(WRIST_SHAPE)
    return _frame_pixels(static, wrist)


def _load_single_npz_and_preprocess(
    args_t: Tuple[str, int]
) -> Tuple[int, bytes, np.ndarray, np.ndarray, torch.Tensor]:
    fidx = args_t[1]
    rgb_s, rgb_w, obs15, rel7 = _read_frame(args_t)
    pix = _frame_pixels(rgb_s, rgb_w)
    raw_pair = rgb_s.tobytes() + rgb_w.tobytes()
    return fidx, raw_pair, obs15, rel7, pix


def _is_already_complete(out_dir: Path, validate_strict_stats: bool) -> bool:
    stats_p = out_dir / "CALVIN_ABC.json"
    man_p = out_dir / "manifest.json"
    stage3_dir = out_dir / "stage3"
    s3_man_p = stage3_dir / "stage3_manifest.json"
    if not (stats_p.is_file() and man_p.is_file() and s3_man_p.is_file()):
        return False
    try:
        s3_man = json.loads(s3_man_p.read_text(encoding="utf-8"))
        if s3_man.get("status") != "complete":
            return False
        if validate_strict_stats:
            st_info = load_calvin_abc_stats(stats_p)
            if s3_man.get("calvin_stats_sha256") != st_info["sha256"]:
                return False
        if s3_man.get("manifest_sha256") != sha256_file(man_p):
            return False
        bin_p = stage3_dir / "calvin_abc_lossless_u8.bin"
        slots_p = stage3_dir / "calvin_abc_frame_slots.npy"
        win_p = stage3_dir / "calvin_stage3_windows.parquet"
        par_p = stage3_dir / "parents-0000.arrow"
        if not all(p.is_file() for p in (bin_p, slots_p, win_p, par_p)):
            return False
        if int(bin_p.stat().st_size) != int(s3_man["n_unique_frames"]) * FRAME_BYTES:
            return False
        if os.environ.get("ACTIONSKETCH_TRAIN_ONLY_NO_EGL") == "1" and os.environ.get("ACTIONSKETCH_FAST_VERIFY", "1") == "1":
            slots = np.load(slots_p, mmap_mode="r", allow_pickle=False)
            if slots.ndim != 1 or slots.size < int(s3_man["n_unique_frames"]):
                return False
            if pq.read_metadata(str(win_p)).num_rows != int(s3_man["n_total_windows"]):
                return False
            with pa.memory_map(str(par_p), "r") as source:
                return ipc.open_file(source).num_record_batches > 0
        if s3_man.get("windows_parquet_sha256") != sha256_file(win_p):
            return False
        if s3_man.get("frame_slots_sha256") != sha256_file(slots_p):
            return False
        if s3_man.get("parents_arrow_sha256") != sha256_file(par_p):
            return False
        return True
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-training-dir", type=Path, required=True)
    ap.add_argument("--magvit-dir", type=Path, default=DEFAULT_MAGVIT_DIR)
    ap.add_argument("--out-dir", type=Path, default=Path("data/calvin"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--io-workers", type=int, default=8)
    ap.add_argument("--skip-if-complete", type=int, default=1, choices=(0, 1))
    ap.add_argument("--skip-stats-ref-check", type=int, default=0, choices=(0, 1))
    args = ap.parse_args()

    if int(args.batch_size) < 1 or int(args.io_workers) < 1:
        raise ValueError("--batch-size and --io-workers must be >= 1")

    use_dist = "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1")) if use_dist else 1

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        enforce_no_tf32()
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)
    else:
        device = torch.device("cpu")

    if use_dist:
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=120))

    try:
        t0 = time.perf_counter()
        raw_dir = args.raw_training_dir.resolve(strict=True)
        out_dir = args.out_dir.resolve()
        stage3_dir = out_dir / "stage3"
        shards_dir = out_dir / "shards"
        tmp_dir = out_dir / "_tmp_prepare"

        skip_flag = [False]
        if rank == 0 and bool(args.skip_if_complete):
            if _is_already_complete(out_dir, validate_strict_stats=(not bool(args.skip_stats_ref_check))):
                print(f"[PrepareCALVIN] Verified outputs already exist at {out_dir}, skipping.", flush=True)
                skip_flag[0] = True
        if use_dist:
            dist.broadcast_object_list(skip_flag, src=0)
        if skip_flag[0]:
            if use_dist:
                dist.barrier()
            return

        packed_frames = os.environ.get("ACTIONSKETCH_INPUT_KIND") == "pack"
        if packed_frames:
            from scripts.calvin_pack import metadata, batches, BIN
        meta_box: List[Any] = [None]
        if rank == 0:
            records, uniq_frames, ann_counts = metadata(raw_dir) if packed_frames else _collect_valid_annotations(raw_dir)
            if len(records) == 0 or len(uniq_frames) == 0:
                raise RuntimeError(f"No valid CALVIN annotations found under {raw_dir}")
            out_dir.mkdir(parents=True, exist_ok=True)
            stage3_dir.mkdir(parents=True, exist_ok=True)
            shards_dir.mkdir(parents=True, exist_ok=True)
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)

            bin_tmp_path = stage3_dir / ".calvin_abc_lossless_u8.bin.tmp"
            total_bin_bytes = int(len(uniq_frames)) * FRAME_BYTES
            if packed_frames:
                bin_tmp_path = out_dir / BIN
            else:
                with bin_tmp_path.open("wb") as bf:
                    bf.truncate(total_bin_bytes)
            print(
                f"[PrepareCALVIN] Valid annotations={len(records):,}, unique_frames={len(uniq_frames):,}, "
                f"bin_size={total_bin_bytes / (1024**3):.2f} GiB",
                flush=True,
            )
            meta_box[0] = (uniq_frames, str(bin_tmp_path))
        if use_dist:
            dist.broadcast_object_list(meta_box, src=0)
        uniq_frames, bin_tmp_path_s = meta_box[0]
        n_uniq = int(len(uniq_frames))

        per_rank = (n_uniq + world_size - 1) // world_size
        r_start = rank * per_rank
        r_end = min(n_uniq, (rank + 1) * per_rank)
        r_cnt = max(0, r_end - r_start)
        my_frames = uniq_frames[r_start:r_end]

        vq_model = load_local_magvit(device, magvit_dir=args.magvit_dir)
        vq_local = np.empty((r_cnt, 256), dtype=np.int16)
        obs_local = np.empty((r_cnt, 15), dtype=np.float64)
        act_local = np.empty((r_cnt, 7), dtype=np.float64)

        bsz = int(args.batch_size)
        raw_dir_s = str(raw_dir)
        has_pwrite = hasattr(os, "pwrite")
        bin_fd = os.open(bin_tmp_path_s, os.O_RDWR) if has_pwrite and not packed_frames else -1
        bin_fh = None if has_pwrite or packed_frames else open(bin_tmp_path_s, "r+b")
        if packed_frames:
            state = np.load(raw_dir / "proprio.npy", mmap_mode="r", allow_pickle=False)[r_start:r_end]
            obs_local[:] = state[:, :15]
            act_local[:] = state[:, 15:]
        try:
            t_enc = time.perf_counter()
            with ThreadPoolExecutor(max_workers=int(args.io_workers)) as pool:
                if packed_frames:
                    ready = batches(Path(bin_tmp_path_s), r_start, r_cnt, bsz, _packed_pixels, pool)
                for off in range(0, r_cnt, bsz):
                    if packed_frames:
                        pix_list = next(ready)
                    else:
                        sub_f = my_frames[off : off + bsz]
                        tasks = [(raw_dir_s, int(fi)) for fi in sub_f.tolist()]
                        loaded = list(pool.map(_load_single_npz_and_preprocess, tasks))
                        pix_list = []
                        buf_chunks = []
                        for j, (_, raw_pair, obs15, rel7, pix) in enumerate(loaded):
                            obs_local[off + j] = obs15
                            act_local[off + j] = rel7
                            pix_list.append(pix)
                            buf_chunks.append(raw_pair)
                        byte_off = (r_start + off) * FRAME_BYTES
                        raw_blob = b"".join(buf_chunks)
                        if has_pwrite:
                            written = 0
                            mv = memoryview(raw_blob)
                            while written < len(raw_blob):
                                n_w = os.pwrite(bin_fd, mv[written:], byte_off + written)
                                if n_w <= 0:
                                    raise IOError(f"Short pwrite at offset {byte_off + written}")
                                written += n_w
                        else:
                            assert bin_fh is not None
                            bin_fh.seek(byte_off)
                            bin_fh.write(raw_blob)
                    n_b = len(pix_list)
                    pix_t = torch.stack(pix_list, dim=0).to(device=device, dtype=torch.float32, non_blocking=True)
                    with torch.no_grad(), torch.autocast(device.type, enabled=False):
                        codes = vq_model.get_code(pix_t)
                    codes_np = codes.detach().cpu().numpy().astype(np.int16, copy=False)
                    if codes_np.shape != (n_b, 256) or int(codes_np.min()) < 0 or int(codes_np.max()) >= 8192:
                        raise ValueError(f"Invalid MAGViT codes: shape={codes_np.shape}, range=[{codes_np.min()},{codes_np.max()}]")
                    vq_local[off : off + n_b] = codes_np
                    if rank == 0 and (((off // bsz) % 200 == 0) or (off + n_b == r_cnt)):
                        el = time.perf_counter() - t_enc
                        done_est = min(n_uniq, (off + n_b) * world_size)
                        rate = done_est / max(el, 1e-3)
                        print(
                            f"  [EncodeFrames] {100.0 * done_est / max(1, n_uniq):5.1f}% ({done_est:,}/{n_uniq:,}) "
                            f"rate={rate:.0f} fr/s elapsed={el:.1f}s",
                            flush=True,
                        )
            if packed_frames:
                ready.close()
            elif has_pwrite:
                sync_fd(bin_fd)
            else:
                assert bin_fh is not None
                bin_fh.flush()
                sync_fd(bin_fh.fileno())
        finally:
            if has_pwrite and bin_fd >= 0:
                os.close(bin_fd)
            if bin_fh is not None:
                bin_fh.close()
            del vq_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        np.save(str(tmp_dir / f"vq_r{rank}.npy"), vq_local)
        np.save(str(tmp_dir / f"obs_r{rank}.npy"), obs_local)
        np.save(str(tmp_dir / f"act_r{rank}.npy"), act_local)
        del vq_local, obs_local, act_local

        if use_dist:
            dist.barrier()

        if rank == 0:
            vq_all = np.concatenate([np.load(str(tmp_dir / f"vq_r{r}.npy")) for r in range(world_size)], axis=0)
            obs_all = np.concatenate([np.load(str(tmp_dir / f"obs_r{r}.npy")) for r in range(world_size)], axis=0)
            act_all = np.concatenate([np.load(str(tmp_dir / f"act_r{r}.npy")) for r in range(world_size)], axis=0)
            if vq_all.shape != (n_uniq, 256) or obs_all.shape != (n_uniq, 15) or act_all.shape != (n_uniq, 7):
                raise RuntimeError("Merged per-frame arrays have unexpected shape!")

            max_phys = int(uniq_frames[-1])
            frame_slots = np.full((max_phys + 1,), -1, dtype=np.int32)
            frame_slots[uniq_frames] = np.arange(n_uniq, dtype=np.int32)

            total_planner_rows = sum((e - s - 8) for (_, _, s, e, _) in records)
            if packed_frames:
                stats_doc = json.loads((raw_dir / "stats.json").read_bytes())
            else:
                stats_doc = _stats_from_windows(records, frame_slots, act_all)
            stats_path = out_dir / "CALVIN_ABC.json"
            atomic_write_json(stats_path, stats_doc)
            if not bool(args.skip_stats_ref_check):
                stats_info = load_calvin_abc_stats(stats_path)
                stats_sha = str(stats_info["sha256"])
            else:
                stats_sha = sha256_file(stats_path)
            q0_raw = np.asarray(stats_doc["q01"], dtype=np.float64)
            q1_raw = np.asarray(stats_doc["q99"], dtype=np.float64)

            by_slot: Dict[int, List[Tuple[int, int, int, str]]] = {}
            for slot, aid, s, e, txt in records:
                by_slot.setdefault(slot, []).append((aid, s, e, txt))

            manifest_shards: List[Dict[str, Any]] = []
            cache_row_map: Dict[Tuple[int, int], int] = {}
            global_row = 0
            for slot in sorted(by_slot.keys()):
                anns = by_slot[slot]
                t_insts: List[str] = []
                r_states: List[str] = []
                cur_list: List[np.ndarray] = []
                goal_list: List[np.ndarray] = []
                act_vals_list: List[np.ndarray] = []
                for aid, s, e, txt in anns:
                    for a in range(s, e - 8):
                        g = min(a + 10, e)
                        sa = int(frame_slots[a])
                        sg = int(frame_slots[g])
                        sl10 = frame_slots[a : a + 10]
                        cache_row_map[(aid, a)] = global_row
                        global_row += 1
                        t_insts.append(txt)
                        r_states.append(" ".join(str(float(x)) for x in obs_all[sa]))
                        cur_list.append(vq_all[sa])
                        goal_list.append(vq_all[sg])
                        act_vals_list.append(act_all[sl10])
                n_sh = len(t_insts)
                if n_sh == 0:
                    continue
                cur_arr = np.stack(cur_list, axis=0).astype(np.int16, copy=False)
                goal_arr = np.stack(goal_list, axis=0).astype(np.int16, copy=False)
                act_arr_f64 = np.stack(act_vals_list, axis=0)
                act_codes = _quantize_16bin(act_arr_f64, q0_raw, q1_raw).reshape(n_sh, 70)
                dim6_codes = act_codes.reshape(n_sh, 10, 7)[:, :, 6]
                if not np.isin(dim6_codes, (0, 15)).all():
                    raise ValueError(f"Non-binary quantized dim-6 in shard slot={slot}")
                tbl = pa.table(
                    {
                        "task_inst": pa.array(t_insts, type=pa.string()),
                        "robot_states": pa.array(r_states, type=pa.string()),
                        "cur_rgb": _fixed_list_arr(cur_arr, 256, pa.int16()),
                        "goal_rgb": _fixed_list_arr(goal_arr, 256, pa.int16()),
                        "action": _fixed_list_arr(act_codes, 70, pa.int16()),
                    }
                )
                sh_rel = f"shards/physical-{slot:04d}.parquet"
                sh_p = out_dir / sh_rel
                with _DigestWriter(sh_p) as shard_sink:
                    pq.write_table(tbl, shard_sink, compression="zstd", compression_level=3, row_group_size=25000)
                manifest_shards.append(
                    {"path": sh_rel, "rows": n_sh, "bytes": int(sh_p.stat().st_size), "sha256": shard_sink.digest.hexdigest()}
                )

            if global_row != total_planner_rows:
                raise AssertionError(f"Global planner row count mismatch: {global_row} != {total_planner_rows}")

            manifest_doc = {
                "schema_version": 1,
                "source": "CALVIN_ABC",
                "rows": int(global_row),
                "normalization_stats_sha256": stats_sha,
                "shards": manifest_shards,
            }
            man_path = out_dir / "manifest.json"
            atomic_write_json(man_path, manifest_doc)

            arrow_schema = pa.schema(
                [
                    ("source_id", pa.string()),
                    ("parent_id", pa.string()),
                    ("numeric_npz", pa.large_binary()),
                ]
            )
            arrow_tmp = stage3_dir / ".parents-0000.arrow.tmp"
            arrow_dst = stage3_dir / "parents-0000.arrow"
            win_idx_l: List[int] = []
            cpid_l: List[str] = []
            raw_fi_l: List[int] = []
            c_row_l: List[int] = []
            prow_l: List[int] = []
            lanc_l: List[int] = []
            of_l: List[float] = []
            ofp_l: List[bool] = []
            parent_row = 0
            buf_rows: List[Dict[str, Any]] = []
            with _DigestWriter(arrow_tmp) as arrow_sink, ipc.new_file(arrow_sink, arrow_schema) as writer:
                for slot, aid, s, e, _ in records:
                    L = e - s + 1
                    if L < 11:
                        continue
                    pidx = np.arange(s, e + 1, dtype=np.int32)
                    sl = frame_slots[pidx]
                    sn15 = obs_all[sl]
                    w_raw = sn15[:, 6].copy()
                    nr7 = act_all[sl[:-1]]
                    w_known = np.isfinite(w_raw) & (w_raw >= -0.01) & (w_raw <= 0.15)
                    state_present = np.column_stack(
                        [np.ones((L, 6), dtype=np.bool_), w_known, np.ones((L, 3), dtype=np.bool_)]
                    )
                    bio = io.BytesIO()
                    np.savez(
                        bio,
                        physical_indices=pidx,
                        width_raw_m=w_raw,
                        state_native15=sn15,
                        state_present=state_present,
                        native_relative7=nr7,
                    )
                    buf_rows.append(
                        {
                            "source_id": "CALVIN_ABC",
                            "parent_id": f"ep_{slot:04d}_ann_{aid:06d}",
                            "numeric_npz": bio.getvalue(),
                        }
                    )
                    if len(buf_rows) >= 128:
                        writer.write_batch(pa.RecordBatch.from_pylist(buf_rows, schema=arrow_schema))
                        buf_rows = []
                    of_arr, ofp_arr = _encode_metric_grip_width_calvin(w_raw)
                    cpid = f"ep_{slot:04d}"
                    for a in range(s, e - 9):
                        loc = a - s
                        win_idx_l.append(len(win_idx_l))
                        cpid_l.append(cpid)
                        raw_fi_l.append(int(a))
                        c_row_l.append(int(cache_row_map[(aid, a)]))
                        prow_l.append(int(parent_row))
                        lanc_l.append(int(loc))
                        of_l.append(float(of_arr[loc]))
                        ofp_l.append(bool(ofp_arr[loc]))
                    parent_row += 1
                if buf_rows:
                    writer.write_batch(pa.RecordBatch.from_pylist(buf_rows, schema=arrow_schema))

            n_s3_win = len(win_idx_l)
            win_tbl = pa.table(
                {
                    "window_idx": pa.array(np.asarray(win_idx_l, dtype=np.int64)),
                    "canonical_physical_parent_id": pa.array(cpid_l, type=pa.string()),
                    "raw_frame_index": pa.array(np.asarray(raw_fi_l, dtype=np.int32)),
                    "cache_row_idx": pa.array(np.asarray(c_row_l, dtype=np.int32)),
                    "is_holdout": pa.array(np.zeros((n_s3_win,), dtype=np.bool_)),
                    "parent_row": pa.array(np.asarray(prow_l, dtype=np.int32)),
                    "local_anchor": pa.array(np.asarray(lanc_l, dtype=np.int32)),
                    "open_frac_t0": pa.array(np.asarray(of_l, dtype=np.float32)),
                    "open_frac_present_t0": pa.array(np.asarray(ofp_l, dtype=np.bool_)),
                    "state7_t0_ok": pa.array(np.ones((n_s3_win,), dtype=np.bool_)),
                }
            )
            win_tmp = stage3_dir / ".calvin_stage3_windows.parquet.tmp"
            win_dst = stage3_dir / "calvin_stage3_windows.parquet"
            with _DigestWriter(win_tmp) as win_sink:
                pq.write_table(win_tbl, win_sink, compression="zstd")

            slots_tmp = stage3_dir / ".calvin_abc_frame_slots.npy.tmp"
            slots_dst = stage3_dir / "calvin_abc_frame_slots.npy"
            with _DigestWriter(slots_tmp) as slots_sink:
                np.save(slots_sink, frame_slots)

            bin_dst = stage3_dir / "calvin_abc_lossless_u8.bin"
            if not packed_frames:
                os.replace(bin_tmp_path_s, str(bin_dst))
            os.replace(str(arrow_tmp), str(arrow_dst))
            os.replace(str(win_tmp), str(win_dst))
            os.replace(str(slots_tmp), str(slots_dst))
            shutil.rmtree(tmp_dir, ignore_errors=True)

            s3_manifest = {
                "status": "complete",
                "split_mode": "full_100pct",
                "annotation_counts": ann_counts,
                "n_unique_frames": int(n_uniq),
                "bin_bytes": int(bin_dst.stat().st_size),
                "n_orig_cache_rows": int(global_row),
                "n_shards": int(len(manifest_shards)),
                "n_fine_parents": int(parent_row),
                "n_total_windows": int(n_s3_win),
                "calvin_stats_sha256": stats_sha,
                "manifest_sha256": sha256_file(man_path),
                "frame_slots_sha256": slots_sink.digest.hexdigest(),
                "windows_parquet_sha256": win_sink.digest.hexdigest(),
                "parents_arrow_sha256": arrow_sink.digest.hexdigest(),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            atomic_write_json(stage3_dir / "stage3_manifest.json", s3_manifest)
            print(
                f"[PrepareCALVIN COMPLETE] planner_rows={global_row:,} shards={len(manifest_shards)} "
                f"stage3_windows={n_s3_win:,} parents={parent_row:,} unique_frames={n_uniq:,} "
                f"elapsed={s3_manifest['elapsed_s']}s",
                flush=True,
            )

        if use_dist:
            dist.barrier()
    finally:
        if use_dist and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
