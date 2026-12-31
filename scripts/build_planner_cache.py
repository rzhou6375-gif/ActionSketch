from __future__ import annotations

import os
import shutil
import sys

if os.environ.get("ACTIONSKETCH_NCCL_COMPAT", "1") == "1":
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
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
    "TMPDIR": "/tmp",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "PYTHONHASHSEED": "0",
    "NVIDIA_TF32_OVERRIDE": "0",
}.items():
    os.environ.setdefault(_k, _v)

_RANK_ENV = int(os.environ.get("RANK", "0"))
os.environ["TRITON_CACHE_DIR"] = f"/tmp/triton_planner_cache_r{_RANK_ENV}"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/inductor_planner_cache_r{_RANK_ENV}"
os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)
os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)

import argparse
import datetime
import io
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, Optional

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from actionsketch.calvin_dataset import (
    DEFAULT_CALVIN_STATS_PATH,
    DEFAULT_HOLDOUT_JSON_PATH,
    CalvinStage3FlatStore,
)
from actionsketch.frontends import (
    ACTION_SLICE,
    DEFAULT_DINOV3_DIR,
    DEFAULT_V1_EP2_CKPT,
    FrozenPlannerDV61,
    assemble_717_token_template,
    compute_frozen_frontend_manifest,
    enforce_no_tf32,
)
from actionsketch.schema import (
    BIN_CENTERS_16_FP64,
    MOTION_DIM,
    compute_planner_row_sig_u64,
    compute_sigma_a_from_s_a,
    decode_b1_from_action_logits_fp64,
)
from actionsketch.ckpt_io import fast_verify_enabled
from actionsketch.planner_cache_io import PLANNER_CACHE_FILES, array_write_digest, verify_planner_cache
from planner.calvin_common import load_calvin_abc_stats, sha256_file, verify_ft_export


@torch.no_grad()
def _forward_action_logits_padded(
    planner: FrozenPlannerDV61,
    vq_np: np.ndarray,
    tx_np: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    llada = planner.model.model
    blocks = llada.transformer.blocks
    ids_raw = assemble_717_token_template(torch.from_numpy(vq_np), torch.from_numpy(tx_np), device=device)
    bsz = int(ids_raw.shape[0])
    if bsz < batch_size:
        pad_n = batch_size - bsz
        ids = torch.cat([ids_raw, ids_raw[-1:].expand(pad_n, -1)], dim=0).contiguous()
    else:
        ids = ids_raw
    with torch.autocast("cuda", enabled=False):
        x = llada.transformer.wte(ids)
        if llada.config.input_emb_norm:
            x = x * (llada.config.d_model ** 0.5)
        for bi in range(len(blocks)):
            x, _ = blocks[bi](x, attention_bias=None, layer_past=None, use_cache=False)
        x_ln = llada.transformer.ln_f(x)[:bsz]
        del x
        la = F.linear(x_ln[:, ACTION_SLICE[0] : ACTION_SLICE[1], :], planner.w_a)
        del x_ln
    if not torch.isfinite(la).all():
        raise FloatingPointError("Non-finite action logits in FrozenPlannerDV61")
    return la


def _compute_full_action_stats_fp64(
    store: CalvinStage3FlatStore,
    arg_bins_mm: np.ndarray,
) -> Dict[str, Any]:
    with pa.memory_map(str(store.parents_arrow_path), "r") as src:
        pt = ipc.open_file(src).read_all()
    col = pt["numeric_npz"]
    n_acts = int(store.flat_native_rel7.shape[0])
    nr6_64 = np.empty((n_acts, MOTION_DIM), dtype=np.float64)
    a_cur = 0
    for prow in range(int(store.n_fine_parents)):
        with np.load(io.BytesIO(col[prow].as_py()), allow_pickle=False) as z:
            nr7 = np.asarray(z["native_relative7"], dtype=np.float64)
        na = int(nr7.shape[0])
        nr6_64[a_cur : a_cur + na] = nr7[:, :MOTION_DIM]
        a_cur += na
    if a_cur != n_acts:
        raise AssertionError(f"Full action stats act count mismatch: {a_cur} != {n_acts}")
    del col, pt

    n_rows = int(len(store.win_cache_row_idx))
    centers = np.asarray(BIN_CENTERS_16_FP64, dtype=np.float64)
    q01_6 = np.asarray(store.q01_eff, dtype=np.float64)[:MOTION_DIM]
    span_6 = np.asarray(store.q99_eff, dtype=np.float64)[:MOTION_DIM] - q01_6
    ab_all = store.parent_act_offsets[store.win_parent_row].astype(np.int64) + store.win_local_anchor.astype(np.int64)

    sse_unc_p0 = np.zeros((MOTION_DIM,), dtype=np.float64)
    sse_unc_p5 = np.zeros((MOTION_DIM,), dtype=np.float64)
    sse_clip_p0 = np.zeros((MOTION_DIM,), dtype=np.float64)
    sse_clip_p5 = np.zeros((MOTION_DIM,), dtype=np.float64)
    n_slots_half = 0
    step_offsets = np.arange(10, dtype=np.int64)[None, :]
    for off in range(0, n_rows, 16384):
        end = min(n_rows, off + 16384)
        idx10 = ab_all[off:end, None] + step_offsets
        nr6 = nr6_64[idx10]
        aff6 = 2.0 * (nr6 - q01_6) / span_6 - 1.0
        clip6 = np.clip(aff6, -1.0, 1.0)
        ad6 = centers[np.asarray(arg_bins_mm[off:end], dtype=np.uint8)]
        r_u0 = aff6[:, 0:5, :] - ad6[:, 0:5, :]
        r_u5 = aff6[:, 5:10, :] - ad6[:, 5:10, :]
        r_c0 = clip6[:, 0:5, :] - ad6[:, 0:5, :]
        r_c5 = clip6[:, 5:10, :] - ad6[:, 5:10, :]
        sse_unc_p0 += np.sum(r_u0 * r_u0, axis=(0, 1))
        sse_unc_p5 += np.sum(r_u5 * r_u5, axis=(0, 1))
        sse_clip_p0 += np.sum(r_c0 * r_c0, axis=(0, 1))
        sse_clip_p5 += np.sum(r_c5 * r_c5, axis=(0, 1))
        n_slots_half += int((end - off) * 5)

    m2_unc_p0 = sse_unc_p0 / float(n_slots_half)
    m2_unc_p5 = sse_unc_p5 / float(n_slots_half)
    m2_clip_p0 = sse_clip_p0 / float(n_slots_half)
    m2_clip_p5 = sse_clip_p5 / float(n_slots_half)
    s_a_unc = np.sqrt(0.5 * (m2_unc_p0 + m2_unc_p5))
    s_a_clip = np.sqrt(0.5 * (m2_clip_p0 + m2_clip_p5))
    sig_unc = np.asarray(compute_sigma_a_from_s_a(s_a_unc.tolist()), dtype=np.float64)
    sig_clip = np.asarray(compute_sigma_a_from_s_a(s_a_clip.tolist()), dtype=np.float64)
    snr_unc = float(np.mean(s_a_unc / sig_unc))
    snr_clip = float(np.mean(s_a_clip / sig_clip))
    for arr in (m2_unc_p0, m2_unc_p5, m2_clip_p0, m2_clip_p5, s_a_unc, s_a_clip, sig_unc, sig_clip):
        if (not np.isfinite(arr).all()) or bool((arr <= 0.0).any()):
            raise FloatingPointError("Non-finite or non-positive full_action_stats encountered!")
    if (not math.isfinite(snr_unc)) or snr_unc <= 0.0 or (not math.isfinite(snr_clip)) or snr_clip <= 0.0:
        raise FloatingPointError("Non-finite snr_ref in full_action_stats!")
    return {
        "n_windows": int(n_rows),
        "scope": "full_100pct",
        "s_a_unclipped_full": [float(x) for x in s_a_unc.tolist()],
        "s_a_clipped_full": [float(x) for x in s_a_clip.tolist()],
        "sigma_a_unclipped_full": [float(x) for x in sig_unc.tolist()],
        "sigma_a_clipped_full": [float(x) for x in sig_clip.tolist()],
        "snr_ref_unclipped_full": float(snr_unc),
        "snr_ref_clipped_full": float(snr_clip),
        "action_res_m2_p0_clipped_full": [float(x) for x in m2_clip_p0.tolist()],
        "action_res_m2_p5_clipped_full": [float(x) for x in m2_clip_p5.tolist()],
        "action_res_m2_p0_unclipped_full": [float(x) for x in m2_unc_p0.tolist()],
        "action_res_m2_p5_unclipped_full": [float(x) for x in m2_unc_p5.tolist()],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--planner-checkpoint", type=Path, default=DEFAULT_V1_EP2_CKPT)
    ap.add_argument("--dino-dir", type=Path, default=DEFAULT_DINOV3_DIR)
    ap.add_argument("--calvin-stats-path", type=Path, default=DEFAULT_CALVIN_STATS_PATH)
    ap.add_argument("--holdout-json-path", type=str, default=("" if DEFAULT_HOLDOUT_JSON_PATH is None else str(DEFAULT_HOLDOUT_JSON_PATH)))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--parity-samples", type=int, default=256)
    ap.add_argument("--seed", type=int, default=202606)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--deterministic", dest="deterministic", action="store_true", default=True)
    ap.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    args = ap.parse_args()
    holdout_path: Optional[Path] = Path(args.holdout_json_path) if str(args.holdout_json_path).strip() else None

    if int(args.batch_size) < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if int(args.parity_samples) < int(args.batch_size) or (int(args.parity_samples) % int(args.batch_size) != 0):
        raise ValueError(
            f"--parity-samples ({args.parity_samples}) must be >= --batch-size ({args.batch_size}) and divisible by it"
        )

    if bool(args.deterministic) and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError(
            f"Strict deterministic cache build requires CUBLAS_WORKSPACE_CONFIG in (':4096:8', ':16:8'), got {os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r}"
        )
    enforce_no_tf32()
    if bool(args.deterministic):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=120))

    try:
        t0 = time.perf_counter()
        out_dir = args.out_dir.resolve()
        manifest_p = out_dir / "cache_manifest.json"
        verification = [None]
        if rank == 0:
            try:
                stats_info = load_calvin_abc_stats(args.calvin_stats_path)
                verify_ft_export(
                    args.planner_checkpoint,
                    expected_stats_sha=stats_info["sha256"],
                    expected_q01_eff=stats_info["q01_eff"],
                    expected_q99_eff=stats_info["q99_eff"],
                    expected_include_source_hz=True,
                    allow_diagnostic_ckpt=False,
                    verify_weights_sha=not fast_verify_enabled(),
                )
                verified_manifest = compute_frozen_frontend_manifest(
                    args.planner_checkpoint, args.dino_dir, args.calvin_stats_path, holdout_path,
                )
                verification[0] = (verified_manifest, None)
            except Exception as exc:
                verification[0] = (None, f"{type(exc).__name__}: {exc}")
        dist.broadcast_object_list(verification, src=0)
        frontend_manifest, verification_error = verification[0]
        if verification_error is not None:
            raise RuntimeError(f"Rank-0 frontend verification failed: {verification_error}")
        if rank != 0:
            live_manifest = compute_frozen_frontend_manifest(
                args.planner_checkpoint, args.dino_dir, args.calvin_stats_path, holdout_path,
                expected=frontend_manifest,
            )
            if live_manifest != frontend_manifest:
                raise ValueError("Live frontend artifacts differ from rank-0 verification")
        store = CalvinStage3FlatStore(
            calvin_stats_path=args.calvin_stats_path,
            holdout_json_path=holdout_path,
        )
        n_rows = int(len(store.win_cache_row_idx))

        bsz_cfg = int(args.batch_size)
        use_compile = (not bool(args.no_compile)) and (not bool(args.deterministic))
        calvin_stats_sha = frontend_manifest["stats_file"]["sha256"]
        skip_flag = [False]
        if rank == 0 and manifest_p.is_file():
            try:
                existing = json.loads(manifest_p.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
            if (
                isinstance(existing, dict)
                and existing.get("parity_verified_exact_zero") is True
                and existing.get("n_windows") == n_rows
                and existing.get("frontend_manifest") == frontend_manifest
                and existing.get("calvin_stats_sha256") == calvin_stats_sha
                and existing.get("grip_hard_decode") == "p64_ge_0p5"
                and existing.get("deterministic") == bool(args.deterministic)
                and existing.get("compile_blocks") == use_compile
                and existing.get("batch_size") == bsz_cfg
                and isinstance(existing.get("full_action_stats"), dict)
                and existing["full_action_stats"].get("scope") == "full_100pct"
                and existing["full_action_stats"].get("n_windows") == n_rows
            ):
                try:
                    verify_planner_cache(out_dir, existing, n_rows)
                except (EOFError, FileNotFoundError, ValueError) as exc:
                    print(f"[PlannerCache] Rebuilding invalid cache: {exc}", flush=True)
                else:
                    print(f"[PlannerCache] Found verified cache at {out_dir}, skipping.", flush=True)
                    skip_flag[0] = True
        dist.broadcast_object_list(skip_flag, src=0)
        if skip_flag[0]:
            dist.barrier()
            return

        shard_dir = out_dir / "_shards"
        shard_meta_p = shard_dir / "shard_contract.json"
        shard_contract = {
            "frontend_manifest": frontend_manifest,
            "world_size": int(world_size),
            "batch_size": bsz_cfg,
            "compile_blocks": use_compile,
            "deterministic": bool(args.deterministic),
            "grip_hard_decode": "p64_ge_0p5",
        }
        if rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            manifest_p.unlink(missing_ok=True)
            if shard_dir.is_dir():
                stale = True
                if shard_meta_p.is_file():
                    try:
                        stale = json.loads(shard_meta_p.read_text(encoding="utf-8")) != shard_contract
                    except Exception:
                        stale = True
                if stale:
                    shutil.rmtree(shard_dir, ignore_errors=True)
            shard_dir.mkdir(parents=True, exist_ok=True)
            shard_meta_p.write_text(json.dumps(shard_contract, sort_keys=True) + "\n", encoding="utf-8")
        dist.barrier()

        per_rank = (n_rows + world_size - 1) // world_size
        r_start = rank * per_rank
        r_end = min(n_rows, (rank + 1) * per_rank)
        r_cnt = max(0, r_end - r_start)
        done_flag = shard_dir / f"rank{rank}.done"

        planner = FrozenPlannerDV61(
            ckpt_dir=args.planner_checkpoint,
            device=device,
            compile_blocks=use_compile,
        )
        planner.eval()

        if not done_flag.is_file():
            sig_mm = np.lib.format.open_memmap(str(shard_dir / f"sig_rank{rank}.npy"), mode="w+", dtype=np.uint64, shape=(r_cnt,))
            bins_mm = np.lib.format.open_memmap(str(shard_dir / f"bins_rank{rank}.npy"), mode="w+", dtype=np.uint8, shape=(r_cnt, 10, 6))
            gh_mm = np.lib.format.open_memmap(str(shard_dir / f"gh_rank{rank}.npy"), mode="w+", dtype=np.int8, shape=(r_cnt, 10))
            po_mm = np.lib.format.open_memmap(str(shard_dir / f"po_rank{rank}.npy"), mode="w+", dtype=np.float32, shape=(r_cnt, 10))

            t_r = time.perf_counter()
            for local_off in range(0, r_cnt, bsz_cfg):
                b_start = r_start + local_off
                b_end = min(r_end, b_start + bsz_cfg)
                bsz = b_end - b_start
                w_idx = np.arange(b_start, b_end, dtype=np.int64)
                c_rows = store.win_cache_row_idx[w_idx]
                vq_np = np.array(store.vq_cur_mmap[c_rows], dtype=np.int64, copy=True)
                tx_np = np.array(store.vq_text_mmap[c_rows], dtype=np.int64, copy=True)

                sig_mm[local_off : local_off + bsz] = compute_planner_row_sig_u64(w_idx, vq_np, tx_np)
                la = _forward_action_logits_padded(planner, vq_np, tx_np, batch_size=bsz_cfg, device=device)
                arg_b_t, gh_t, p_open_64 = decode_b1_from_action_logits_fp64(la)
                bins_mm[local_off : local_off + bsz] = arg_b_t.cpu().numpy().astype(np.uint8)
                gh_mm[local_off : local_off + bsz] = gh_t.cpu().numpy().astype(np.int8)
                po_mm[local_off : local_off + bsz] = p_open_64.to(torch.float32).cpu().numpy()

                if rank == 0 and ((local_off // bsz_cfg) % 200 == 0 or (local_off + bsz) == r_cnt):
                    el = time.perf_counter() - t_r
                    done_tot = min(n_rows, (local_off + bsz) * world_size)
                    rate = done_tot / max(el, 1e-3)
                    eta = (n_rows - done_tot) / max(rate, 1e-3)
                    print(
                        f"  [PlannerCache] {100.0 * done_tot / max(1, n_rows):5.1f}% ({done_tot:,}/{n_rows:,}) "
                        f"rate={rate:.0f} win/s elapsed={el:.1f}s eta={max(0.0, eta):.0f}s",
                        flush=True,
                    )

            for mm in (sig_mm, bins_mm, gh_mm, po_mm):
                mm.flush()
            del sig_mm, bins_mm, gh_mm, po_mm
            done_flag.write_text("ok\n", encoding="utf-8")

        dist.barrier()

        if rank == 0:
            filled_mm = np.lib.format.open_memmap(str(out_dir / "filled_mask.npy"), mode="w+", dtype=np.bool_, shape=(n_rows,))
            row_sig_mm = np.lib.format.open_memmap(str(out_dir / "row_sig_u64.npy"), mode="w+", dtype=np.uint64, shape=(n_rows,))
            arg_bins_mm = np.lib.format.open_memmap(str(out_dir / "arg_bins6.npy"), mode="w+", dtype=np.uint8, shape=(n_rows, 10, 6))
            g_hard_mm = np.lib.format.open_memmap(str(out_dir / "g_D_hard.npy"), mode="w+", dtype=np.int8, shape=(n_rows, 10))
            p_open_mm = np.lib.format.open_memmap(str(out_dir / "p_open.npy"), mode="w+", dtype=np.float32, shape=(n_rows, 10))
            filled_mm[:] = False
            outputs = (filled_mm, row_sig_mm, arg_bins_mm, g_hard_mm, p_open_mm)
            digests = {Path(array.filename).name: array_write_digest(array) for array in outputs}

            for r in range(world_size):
                rs = r * per_rank
                re = min(n_rows, (r + 1) * per_rank)
                rc = max(0, re - rs)
                if rc == 0:
                    continue
                s_sig = np.load(str(shard_dir / f"sig_rank{r}.npy"), mmap_mode="r")
                s_bins = np.load(str(shard_dir / f"bins_rank{r}.npy"), mmap_mode="r")
                s_gh = np.load(str(shard_dir / f"gh_rank{r}.npy"), mmap_mode="r")
                s_po = np.load(str(shard_dir / f"po_rank{r}.npy"), mmap_mode="r")
                for off in range(0, rc, 32768):
                    off2 = min(rc, off + 32768)
                    row_sig_mm[rs + off : rs + off2] = s_sig[off:off2]
                    arg_bins_mm[rs + off : rs + off2] = s_bins[off:off2]
                    g_hard_mm[rs + off : rs + off2] = s_gh[off:off2]
                    p_open_mm[rs + off : rs + off2] = s_po[off:off2]
                    filled_mm[rs + off : rs + off2] = True
                    for array in outputs:
                        digests[Path(array.filename).name].update(array[rs + off : rs + off2])
                del s_sig, s_bins, s_gh, s_po

            if int(filled_mm.sum()) != n_rows:
                raise RuntimeError(f"Filled row count {int(filled_mm.sum())} != expected {n_rows}")
            for mm in (filled_mm, row_sig_mm, arg_bins_mm, g_hard_mm, p_open_mm):
                mm.flush()

            wte_dst = out_dir / "wte_weight.pt"
            torch.save(planner.model.model.transformer.wte.weight.detach().cpu().contiguous(), str(wte_dst))

            rng = np.random.default_rng(int(args.seed))
            if len(store.holdout_window_indices) >= (int(args.parity_samples) - int(args.parity_samples) // 2):
                n_half = int(args.parity_samples) // 2
                tr_pick = rng.choice(store.train_window_indices, size=n_half, replace=False)
                ho_pick = rng.choice(store.holdout_window_indices, size=int(args.parity_samples) - n_half, replace=False)
                chk_wins = np.concatenate([tr_pick, ho_pick]).astype(np.int64)
            else:
                chk_wins = rng.choice(store.full_window_indices, size=int(args.parity_samples), replace=False).astype(np.int64)

            max_diffs: Dict[str, float] = {"row_sig_u64": 0.0, "arg_bins6": 0.0, "g_D_hard": 0.0, "p_open": 0.0}
            for off in range(0, chk_wins.size, bsz_cfg):
                wb = chk_wins[off : off + bsz_cfg]
                cb = store.win_cache_row_idx[wb]
                vq_np = np.array(store.vq_cur_mmap[cb], dtype=np.int64, copy=True)
                tx_np = np.array(store.vq_text_mmap[cb], dtype=np.int64, copy=True)
                sig_live = compute_planner_row_sig_u64(wb, vq_np, tx_np)
                if not np.array_equal(sig_live, np.asarray(row_sig_mm[wb], dtype=np.uint64)):
                    max_diffs["row_sig_u64"] = 1.0
                la_live = _forward_action_logits_padded(planner, vq_np, tx_np, batch_size=bsz_cfg, device=device)
                b_live_t, gh_live_t, po_live_64 = decode_b1_from_action_logits_fp64(la_live)
                b_live = b_live_t.cpu().numpy().astype(np.uint8)
                gh_live = gh_live_t.cpu().numpy().astype(np.int8)
                po_live = po_live_64.to(torch.float32).cpu().numpy()

                b_cached = np.asarray(arg_bins_mm[wb], dtype=np.uint8)
                gh_cached = np.asarray(g_hard_mm[wb], dtype=np.int8)
                po_cached = np.asarray(p_open_mm[wb], dtype=np.float32)

                if not np.array_equal(b_live, b_cached):
                    max_diffs["arg_bins6"] = max(max_diffs["arg_bins6"], float(np.abs(b_live.astype(np.int32) - b_cached.astype(np.int32)).max()))
                if not np.array_equal(gh_live, gh_cached):
                    max_diffs["g_D_hard"] = max(max_diffs["g_D_hard"], float(np.abs(gh_live.astype(np.int32) - gh_cached.astype(np.int32)).max()))
                if not np.array_equal(po_live, po_cached):
                    d_po = float(np.abs(po_live.astype(np.float64) - po_cached.astype(np.float64)).max())
                    max_diffs["p_open"] = max(max_diffs["p_open"], max(d_po, 1e-30))

            full_action_stats = _compute_full_action_stats_fp64(store, arg_bins_mm)
            del outputs, array, filled_mm, row_sig_mm, arg_bins_mm, g_hard_mm, p_open_mm
            shutil.rmtree(shard_dir, ignore_errors=True)

            if any(v != 0.0 for v in max_diffs.values()):
                raise RuntimeError(f"Planner cache failed exact 0.0 live parity check: max_diffs={max_diffs}")

            file_shas = {fn: digest.hexdigest() for fn, digest in digests.items()}
            file_shas[wte_dst.name] = sha256_file(wte_dst)
            final_manifest = {
                "n_windows": n_rows,
                "batch_size": bsz_cfg,
                "compile_blocks": use_compile,
                "deterministic": bool(args.deterministic),
                "grip_hard_decode": "p64_ge_0p5",
                "calvin_stats_sha256": calvin_stats_sha,
                "frontend_manifest": frontend_manifest,
                "full_action_stats": full_action_stats,
                "parity_samples": int(args.parity_samples),
                "parity_max_abs_diff": max_diffs,
                "parity_verified_exact_zero": True,
                "row_sig_sha256": file_shas["row_sig_u64.npy"],
                "wte_weight_sha256": file_shas["wte_weight.pt"],
                "file_sha256": file_shas,
                "file_sizes": {fn: (out_dir / fn).stat().st_size for fn in PLANNER_CACHE_FILES},
                "wall_s": round(time.perf_counter() - t0, 2),
            }
            tmp_man = out_dir / ".cache_manifest.json.tmp"
            tmp_man.write_text(json.dumps(final_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp_man, manifest_p)
            print(
                f"[PlannerCache] Verified and sealed at {out_dir} in {final_manifest['wall_s']}s | "
                f"full_action_stats={json.dumps(full_action_stats)}",
                flush=True,
            )

        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
