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
os.environ["TRITON_CACHE_DIR"] = f"/tmp/triton_v8_stage1_r{_RANK_ENV}"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/inductor_v8_stage1_r{_RANK_ENV}"
os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)
os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)

import argparse
import datetime
import gc
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from actionsketch.ttok import (
    DINO_VIEW_TOKENS,
    LFQ_TOTAL_TOKENS,
    PosteriorCommutingLifterV8,
    load_frozen_ttok,
    save_frozen_ttok,
)
from actionsketch.schema import compute_planner_row_sig_u64, decode_b1_from_action_logits_fp64
from actionsketch.frontends import (
    ACTION_BINS,
    ACTION_SLICE,
    DEFAULT_DINOV3_DIR,
    DEFAULT_V1_EP2_CKPT,
    FUTURE_SLICE,
    FrozenDINOv3FrontendV61,
    FrozenPlannerDV61,
    assemble_717_token_template,
    compute_frozen_frontend_manifest,
    enforce_no_tf32,
    resize_224_bilinear_u8_to_f32,
    _frontend_dir_fingerprint,
    _small_file_fingerprint,
)
from actionsketch.ckpt_io import fast_verify_enabled, is_sha256_digest
from actionsketch.calvin_dataset import (
    DEFAULT_CALVIN_STATS_PATH,
    DEFAULT_HOLDOUT_JSON_PATH,
    FRAME_BYTES,
    STATIC_BYTES,
    STATIC_SHAPE,
    WRIST_BYTES,
    WRIST_SHAPE,
    CalvinStage3FlatStore,
)


def _sha256_file_chunked(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _npy_write_digest(path: Path, array: np.memmap):
    digest = hashlib.sha256()
    with path.open("rb") as written:
        header = written.read(array.offset)
    if len(header) != array.offset:
        raise OSError(f"Incomplete NPY header: {path}")
    digest.update(header)
    return digest


def _valid_uD_payload(path: Path, digest: Any, n_rows: int) -> bool:
    if not is_sha256_digest(digest):
        return False
    if not fast_verify_enabled():
        return _sha256_file_chunked(path) == digest
    try:
        array = np.load(str(path), mmap_mode="r")
        return (
            array.shape == (n_rows, LFQ_TOTAL_TOKENS, 32)
            and array.dtype == np.float32
            and path.stat().st_size == array.offset + array.nbytes
        )
    except (EOFError, OSError, ValueError):
        return False


def _read_frames_batch(fd: int, slots: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz = int(len(slots))
    st = np.empty((bsz, 200, 200, 3), dtype=np.uint8)
    wr = np.empty((bsz, 84, 84, 3), dtype=np.uint8)
    for j in range(bsz):
        raw = os.pread(fd, FRAME_BYTES, int(slots[j]) * FRAME_BYTES)
        if len(raw) != FRAME_BYTES:
            raise IOError(f"Short pread slot={int(slots[j])}: {len(raw)} != {FRAME_BYTES}")
        st[j] = np.frombuffer(raw, dtype=np.uint8, count=STATIC_BYTES, offset=0).reshape(STATIC_SHAPE)
        wr[j] = np.frombuffer(raw, dtype=np.uint8, count=WRIST_BYTES, offset=STATIC_BYTES).reshape(WRIST_SHAPE)
    return torch.from_numpy(st), torch.from_numpy(wr)


@torch.no_grad()
def _encode_dual_dino_fp32(
    dino: FrozenDINOv3FrontendV61,
    st_u8: torch.Tensor,
    wr_u8: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    B = int(st_u8.shape[0])
    s_f32 = resize_224_bilinear_u8_to_f32(st_u8.to(device=device, non_blocking=True))
    w_f32 = resize_224_bilinear_u8_to_f32(wr_u8.to(device=device, non_blocking=True))
    both = torch.cat([s_f32, w_f32], dim=0)
    h12 = dino.encode_l12_batch(both)
    return torch.cat([h12[:B], h12[B:]], dim=1).contiguous()


class _MultiKernelLifterTrainWrapper(nn.Module):

    def __init__(self, kernels: Sequence[int], code_dim: int = 32) -> None:
        super().__init__()
        ks = tuple(int(k) for k in kernels)
        if not ks or any(k < 1 for k in ks):
            raise ValueError(f"Invalid ttok kernels={kernels!r}")
        self.kernels = ks
        self.lifters = nn.ModuleDict(
            {f"k{k}": PosteriorCommutingLifterV8(code_dim=code_dim, num_kernels=k, use_patch_bias=True) for k in ks}
        )

    def forward(self, vq_idx: torch.Tensor) -> Dict[int, torch.Tensor]:
        return {k: self.lifters[f"k{k}"].lift_from_hard_vq(vq_idx) for k in self.kernels}


def _parse_ttok_kernels(raw: str) -> Tuple[int, ...]:
    vals = sorted({int(x.strip()) for x in str(raw).split(",") if x.strip()})
    if not vals or any(k < 1 for k in vals):
        raise ValueError(f"Invalid --ttok-kernels={raw!r}")
    return tuple(vals)


def train_and_select_ttok(
    *,
    store: CalvinStage3FlatStore,
    out_dir: Path,
    rank: int,
    world_size: int,
    device: torch.device,
    dino_dir: Path = DEFAULT_DINOV3_DIR,
    holdout_json_path: Optional[Path] = DEFAULT_HOLDOUT_JSON_PATH,
    expected_dino_fingerprint: Optional[Dict[str, Any]] = None,
    kernels: Sequence[int] = (4,),
    force_ttok_k: int = 4,
    eval_windows: int = 0,
    epochs: int = 3,
    batch_per_gpu: int = 64,
    lr: float = 3e-3,
    seed: int = 2026,
    compile_dino: bool = True,
) -> Path:
    kernels_t = tuple(sorted({int(k) for k in kernels}))
    if not kernels_t or any(k < 1 for k in kernels_t):
        raise ValueError(f"Invalid kernels={kernels!r}")
    if int(force_ttok_k) != 0 and int(force_ttok_k) not in kernels_t:
        raise ValueError(f"--force-ttok-k={force_ttok_k} must be 0 or in {kernels_t}")
    n_all_wins = int(len(store.win_cache_row_idx))
    n_eval_target = n_all_wins if (int(eval_windows) <= 0 or int(eval_windows) >= n_all_wins) else int(eval_windows)
    ttok_path = out_dir / "ttok_frozen.pt"
    ttok_report_p = out_dir / "ttok_eval_report.json"
    dino_fingerprint = _frontend_dir_fingerprint(dino_dir, expected_dino_fingerprint)
    if expected_dino_fingerprint is not None and dino_fingerprint != expected_dino_fingerprint:
        raise ValueError("Live DINO files disagree with the reference planner cache")
    ttok_contract = {
        "dino_fingerprint": dino_fingerprint,
        "holdout_fingerprint": _small_file_fingerprint(holdout_json_path),
        "train_scope": "full_100pct_unique_frames_t0_union_t10",
        "eval_scope": "full_100pct_all_windows" if n_eval_target == n_all_wins else "full_100pct_uniform_windows",
        "eval_windows": int(n_eval_target),
        "kernels": list(kernels_t),
        "force_ttok_k": int(force_ttok_k),
        "epochs": int(epochs),
        "batch_per_gpu": int(batch_per_gpu),
        "world_size": int(world_size),
        "lr": float(lr),
        "seed": int(seed),
        "compile_dino": bool(compile_dino),
        "deterministic": (not bool(compile_dino)),
    }
    skip_ttok = [False]
    if rank == 0 and ttok_path.is_file() and ttok_report_p.is_file():
        try:
            rep = json.loads(ttok_report_p.read_text(encoding="utf-8"))
        except Exception:
            rep = {}
        rep_k_ok = (
            list(rep.get("kernels") or []) == list(kernels_t)
            and int(rep.get("eval_windows", -1)) == int(n_eval_target)
            and rep.get("eval_is_full_population") == bool(n_eval_target == n_all_wins)
            and rep.get("eval_scope") == ttok_contract["eval_scope"]
            and int(rep.get("winner_num_kernels", -1)) in kernels_t
            and all(
                (f"k{kv}_dyn20_mean_r2_exact" in rep)
                and math.isfinite(float(rep.get(f"k{kv}_dyn20_mean_r2_exact", float("nan"))))
                and math.isfinite(float(rep.get(f"k{kv}_dyn20_mean_r2", float("nan"))))
                and math.isfinite(float(rep.get(f"k{kv}_mean_r2", float("nan"))))
                for kv in kernels_t
            )
        )
        if (
            rep_k_ok
            and rep.get("ttok_train_contract") == ttok_contract
            and rep.get("ttok_file_sha256") == hashlib.sha256(ttok_path.read_bytes()).hexdigest()
        ):
            print(f"[Stage-1] Found existing verified T_tok at {ttok_path}, skipping training.", flush=True)
            skip_ttok[0] = True
    dist.broadcast_object_list(skip_ttok, src=0)
    if skip_ttok[0]:
        dist.barrier()
        return ttok_path
    if rank == 0:
        ttok_report_p.unlink(missing_ok=True)
    dist.barrier()

    t0_flat_all = store.parent_frame_offsets[store.win_parent_row] + store.win_local_anchor
    s0_all = store.frame_slots[store.flat_phys_idx[t0_flat_all]]
    s10_all = store.frame_slots[store.flat_phys_idx[t0_flat_all + 10]]

    all_wins = np.arange(len(store.win_cache_row_idx), dtype=np.int64)
    u0_slots, u0_pos = np.unique(s0_all, return_index=True)
    u10_slots, u10_pos = np.unique(s10_all, return_index=True)
    in_u0 = np.isin(u10_slots, u0_slots)
    extra_slots = u10_slots[~in_u0]
    extra_pos = u10_pos[~in_u0]

    tr_slots = np.concatenate([u0_slots, extra_slots]).astype(np.int32)
    tr_rep_wins = np.concatenate([all_wins[u0_pos], all_wins[extra_pos]]).astype(np.int64)
    tr_use_goal = np.concatenate(
        [np.zeros(len(u0_slots), dtype=np.bool_), np.ones(len(extra_slots), dtype=np.bool_)]
    )
    order_u = np.argsort(tr_slots, kind="mergesort")
    tr_slots = tr_slots[order_u]
    tr_rep_wins = tr_rep_wins[order_u]
    tr_use_goal = tr_use_goal[order_u]

    if rank == 0:
        print(
            f"[Stage-1 T_tok FULL] Unique frames={len(tr_slots):,} (t0={len(u0_slots):,}, extra_t10={len(extra_slots):,}), "
            f"kernels={list(kernels_t)}, epochs={epochs}, batch_global={batch_per_gpu * world_size}",
            flush=True,
        )

    dino = FrozenDINOv3FrontendV61(
        dino_dir=dino_dir, device=device, compile_static=compile_dino, dino_precision="fp32"
    )
    torch.manual_seed(seed)
    wrapper = _MultiKernelLifterTrainWrapper(kernels=kernels_t, code_dim=32).to(device=device, dtype=torch.float32)
    for p in wrapper.parameters():
        dist.broadcast(p.data, src=0)
    ddp_wrap = DDP(
        wrapper,
        device_ids=[device.index],
        broadcast_buffers=False,
        find_unused_parameters=False,
        bucket_cap_mb=25,
        gradient_as_bucket_view=False,
    )

    opt = torch.optim.AdamW(ddp_wrap.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=1e-4, fused=False, foreach=False)
    n_tr = len(tr_slots)
    global_batch = batch_per_gpu * world_size
    if n_tr < 1 or global_batch < 1:
        raise ValueError(f"Insufficient training frames ({n_tr}) for global batch {global_batch}")
    steps_per_ep = (n_tr + global_batch - 1) // global_batch
    total_steps = steps_per_ep * epochs
    total_slots = steps_per_ep * global_batch
    pad_n = total_slots - n_tr

    fd = os.open(str(store.bin_path), os.O_RDONLY)
    t_start = time.time()
    g_step = 0
    try:
        for ep in range(epochs):
            rng = np.random.default_rng(seed + 10007 * ep)
            perm_raw = rng.permutation(n_tr)
            if pad_n > 0:
                pad_idx = perm_raw[np.arange(pad_n) % n_tr]
                perm_flat = np.concatenate([perm_raw, pad_idx])
                valid_flat = np.concatenate([np.ones(n_tr, dtype=np.float32), np.zeros(pad_n, dtype=np.float32)])
            else:
                perm_flat = perm_raw
                valid_flat = np.ones(n_tr, dtype=np.float32)
            perm = perm_flat.reshape(steps_per_ep, world_size, batch_per_gpu)
            valid_grid = valid_flat.reshape(steps_per_ep, world_size, batch_per_gpu)

            for s_i in range(steps_per_ep):
                g_step += 1
                if g_step <= 200:
                    mult = float(g_step) / 200.0
                else:
                    prog = float(g_step - 200) / max(1.0, float(total_steps - 200))
                    mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for pg in opt.param_groups:
                    pg["lr"] = lr * mult

                pick_i = perm[s_i, rank]
                w_local = torch.from_numpy(valid_grid[s_i, rank]).to(device=device, dtype=torch.float32)
                n_valid_global = w_local.sum().detach().clone()
                if dist.is_available() and dist.is_initialized():
                    dist.all_reduce(n_valid_global, op=dist.ReduceOp.SUM)
                scale_valid = float(world_size) / n_valid_global.clamp_min(1.0)
                slots = tr_slots[pick_i]
                w_idx = tr_rep_wins[pick_i]
                use_g = tr_use_goal[pick_i]
                c_rows = store.win_cache_row_idx[w_idx]
                vq_np = np.empty((len(pick_i), 256), dtype=np.int64)
                m_cur = ~use_g
                if bool(m_cur.any()):
                    vq_np[m_cur] = np.asarray(store.vq_cur_mmap[c_rows[m_cur]], dtype=np.int64)
                if bool(use_g.any()):
                    vq_np[use_g] = np.asarray(store.vq_goal_mmap[c_rows[use_g]], dtype=np.int64)

                st_u8, wr_u8 = _read_frames_batch(fd, slots)
                z_tgt = _encode_dual_dino_fp32(dino, st_u8, wr_u8, device)
                vq_t = torch.from_numpy(vq_np).to(device=device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=False):
                    preds = ddp_wrap(vq_t)
                    losses_k = {
                        k: ((preds[k] - z_tgt).pow(2).mean(dim=(1, 2)) * w_local).sum() * scale_valid
                        for k in kernels_t
                    }
                    loss = sum(losses_k.values())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ddp_wrap.parameters(), 2.0, foreach=False)
                opt.step()

                if rank == 0 and (g_step % 250 == 0 or g_step == total_steps):
                    el = time.time() - t_start
                    mse_str = " ".join(f"mse_k{k}={losses_k[k].item():.5f}" for k in kernels_t)
                    print(
                        f"  [T_tok ep={ep+1}/{epochs} step={g_step}/{total_steps}] "
                        f"{mse_str} lr={lr*mult:.2e} elapsed={el:.1f}s",
                        flush=True,
                    )

        ddp_wrap.eval()
        models_k = {k: wrapper.lifters[f"k{k}"].eval() for k in kernels_t}

        n_eval_eff = int(n_eval_target)
        if n_eval_eff == len(all_wins):
            val_pick = all_wins
        else:
            rng_val = np.random.default_rng(202606)
            val_pick = rng_val.choice(all_wins, size=n_eval_eff, replace=False)
        val_local = val_pick[rank::world_size]
        if rank == 0:
            print(
                f"[Stage-1 T_tok EVAL] Evaluating K={list(kernels_t)} on {n_eval_eff:,}/{len(all_wins):,} windows across {world_size} GPUs...",
                flush=True,
            )

        n_k = len(kernels_t)
        sse_static = torch.zeros(n_k, device=device, dtype=torch.float64)
        sse_wrist = torch.zeros(n_k, device=device, dtype=torch.float64)
        dyn_err_s = torch.zeros(n_k, device=device, dtype=torch.float64)
        dyn_err_w = torch.zeros(n_k, device=device, dtype=torch.float64)
        dyn_tot = torch.zeros(2, device=device, dtype=torch.float64)
        sum_z0_s = torch.zeros(768, device=device, dtype=torch.float64)
        sum_z0_w = torch.zeros(768, device=device, dtype=torch.float64)
        z0_sq_s = 0.0
        z0_sq_w = 0.0
        cnt_tok = 0

        def _dyn20_sse(pred_d: torch.Tensor, true_d: torch.Tensor) -> Tuple[float, float]:
            mag = (true_d * true_d).sum(dim=-1)
            k20 = max(1, int(round(0.20 * 196)))
            top_idx = torch.argsort(mag, dim=-1, descending=True, stable=True)[:, :k20]
            td = torch.gather(true_d, 1, top_idx.unsqueeze(-1).expand(-1, -1, 768))
            pd = torch.gather(pred_d, 1, top_idx.unsqueeze(-1).expand(-1, -1, 768))
            return float((td * td).sum().item()), float(((pd - td) ** 2).sum().item())

        t_eval0 = time.time()
        with torch.no_grad():
            for eval_bi, off in enumerate(range(0, len(val_local), batch_per_gpu)):
                w_sub = val_local[off : off + batch_per_gpu]
                if len(w_sub) == 0:
                    continue
                s0_sub = s0_all[w_sub]
                s10_sub = s10_all[w_sub]
                cr = store.win_cache_row_idx[w_sub]
                vq0 = torch.from_numpy(np.array(store.vq_cur_mmap[cr], dtype=np.int64, copy=True)).to(device)
                vq10 = torch.from_numpy(np.array(store.vq_goal_mmap[cr], dtype=np.int64, copy=True)).to(device)

                st0, wr0 = _read_frames_batch(fd, s0_sub)
                st10, wr10 = _read_frames_batch(fd, s10_sub)
                z0 = _encode_dual_dino_fp32(dino, st0, wr0, device)
                z10 = _encode_dual_dino_fp32(dino, st10, wr10, device)

                z0_s, z0_w = z0[:, :196].double(), z0[:, 196:].double()
                z10_s, z10_w = z10[:, :196].double(), z10[:, 196:].double()
                sum_z0_s += z0_s.sum(dim=(0, 1))
                sum_z0_w += z0_w.sum(dim=(0, 1))
                z0_sq_s += float((z0_s * z0_s).sum().item())
                z0_sq_w += float((z0_w * z0_w).sum().item())
                cnt_tok += int(z0_s.shape[0] * 196)

                dz_s = z10_s - z0_s
                dz_w = z10_w - z0_w

                for ki, k_val in enumerate(kernels_t):
                    mk = models_k[k_val]
                    p_0 = mk.lift_from_hard_vq(vq0)
                    p_10 = mk.lift_from_hard_vq(vq10)
                    p0_s, p0_w = p_0[:, :196].double(), p_0[:, 196:].double()
                    p10_s, p10_w = p_10[:, :196].double(), p_10[:, 196:].double()
                    sse_static[ki] += float(((p0_s - z0_s) ** 2).sum().item())
                    sse_wrist[ki] += float(((p0_w - z0_w) ** 2).sum().item())
                    t_s, e_s = _dyn20_sse(p10_s - p0_s, dz_s)
                    t_w, e_w = _dyn20_sse(p10_w - p0_w, dz_w)
                    if ki == 0:
                        dyn_tot[0] += t_s
                        dyn_tot[1] += t_w
                    dyn_err_s[ki] += e_s
                    dyn_err_w[ki] += e_w

                if rank == 0 and ((eval_bi % 200 == 0) or (off + len(w_sub) >= len(val_local))):
                    el_e = time.time() - t_eval0
                    done_e = min(n_eval_eff, (off + len(w_sub)) * world_size)
                    rate_e = done_e / max(el_e, 1e-3)
                    eta_e = max(0.0, (n_eval_eff - done_e) / max(rate_e, 1e-3))
                    print(
                        f"  [T_tok eval] {100.0 * done_e / max(1, n_eval_eff):5.1f}% ({done_e:,}/{n_eval_eff:,}) "
                        f"rate={rate_e:.0f} win/s elapsed={el_e:.1f}s eta={eta_e:.0f}s",
                        flush=True,
                    )

        dist.all_reduce(sse_static)
        dist.all_reduce(sse_wrist)
        dist.all_reduce(dyn_err_s)
        dist.all_reduce(dyn_err_w)
        dist.all_reduce(dyn_tot)
        dist.all_reduce(sum_z0_s)
        dist.all_reduce(sum_z0_w)
        tot_sq = torch.tensor([z0_sq_s, z0_sq_w, float(cnt_tok)], device=device, dtype=torch.float64)
        dist.all_reduce(tot_sq)

        if rank == 0:
            ntok = float(tot_sq[2].item())
            exp_ntok = float(n_eval_eff * 196)
            if abs(ntok - exp_ntok) > 0.5:
                raise AssertionError(f"T_tok eval DDP token count mismatch: {ntok} != {exp_ntok}")
            mu_s = sum_z0_s / ntok
            mu_w = sum_z0_w / ntok
            var_s = float(tot_sq[0].item()) - ntok * float((mu_s * mu_s).sum().item())
            var_w = float(tot_sq[1].item()) - ntok * float((mu_w * mu_w).sum().item())
            tot_ds = float(dyn_tot[0].item())
            tot_dw = float(dyn_tot[1].item())

            metrics: Dict[str, Any] = {
                "kernels": list(kernels_t),
                "train_unique_frames": int(n_tr),
                "eval_windows": int(n_eval_eff),
                "eval_is_full_population": bool(n_eval_eff == len(all_wins)),
                "eval_scope": "full_100pct_all_windows" if n_eval_eff == len(all_wins) else "full_100pct_uniform_windows",
                "epochs": int(epochs),
                "ttok_train_contract": ttok_contract,
                "elapsed_s": round(time.time() - t_start, 2),
            }
            best_k = kernels_t[0]
            best_dyn = -1e18
            for ki, k_val in enumerate(kernels_t):
                r2_s = 1.0 - float(sse_static[ki].item()) / var_s
                r2_w = 1.0 - float(sse_wrist[ki].item()) / var_w
                r2_m = 0.5 * (r2_s + r2_w)
                dr2_s = 1.0 - float(dyn_err_s[ki].item()) / tot_ds
                dr2_w = 1.0 - float(dyn_err_w[ki].item()) / tot_dw
                dr2_m = 0.5 * (dr2_s + dr2_w)
                metrics[f"k{k_val}_static_r2"] = round(r2_s, 6)
                metrics[f"k{k_val}_wrist_r2"] = round(r2_w, 6)
                metrics[f"k{k_val}_mean_r2"] = round(r2_m, 6)
                metrics[f"k{k_val}_dyn20_static_r2"] = round(dr2_s, 6)
                metrics[f"k{k_val}_dyn20_wrist_r2"] = round(dr2_w, 6)
                metrics[f"k{k_val}_dyn20_mean_r2"] = round(dr2_m, 6)
                metrics[f"k{k_val}_dyn20_mean_r2_exact"] = float(dr2_m)
                if dr2_m >= best_dyn:
                    best_dyn = dr2_m
                    best_k = k_val

            winner_k = int(force_ttok_k) if int(force_ttok_k) > 0 else int(best_k)
            winner = models_k[winner_k]
            with torch.no_grad():
                u_a = torch.randn(2, 256, 32, device=device, dtype=torch.float32)
                u_b = torch.randn(2, 256, 32, device=device, dtype=torch.float32)
                w_mix = 0.37
                aff_lhs = winner.lift_from_u(w_mix * u_a + (1.0 - w_mix) * u_b)
                aff_rhs = w_mix * winner.lift_from_u(u_a) + (1.0 - w_mix) * winner.lift_from_u(u_b)
                aff_diff = float((aff_lhs - aff_rhs).abs().max().item())
                idx_a = torch.randint(0, 8192, (1, 256), device=device)
                idx_b = torch.randint(0, 8192, (1, 256), device=device)
                probs_2 = torch.zeros(1, 256, 8192, device=device, dtype=torch.float32)
                probs_2.scatter_add_(2, idx_a.unsqueeze(-1), torch.full((1, 256, 1), 0.35, device=device))
                probs_2.scatter_add_(2, idx_b.unsqueeze(-1), torch.full((1, 256, 1), 0.65, device=device))
                lhs = winner.lift_from_probs(probs_2)
                rhs = 0.35 * winner.lift_from_hard_vq(idx_a) + 0.65 * winner.lift_from_hard_vq(idx_b)
                comm_diff = max(aff_diff, float((lhs - rhs).abs().max().item()))
                if comm_diff > 1e-4:
                    raise AssertionError(f"Affine commutation test failed: max_diff={comm_diff} (aff={aff_diff})")

            metrics["winner_num_kernels"] = winner_k
            metrics["commutation_max_diff"] = comm_diff
            metrics["e_tok_sha256"] = winner.e_tok_sha256()
            metrics["weights_sha256"] = winner.weights_sha256()
            out_dir.mkdir(parents=True, exist_ok=True)
            ttok_report_p.unlink(missing_ok=True)
            tmp_ttok = out_dir / ".ttok_frozen.pt.tmp"
            save_frozen_ttok(str(tmp_ttok), winner, metrics)
            os.replace(tmp_ttok, ttok_path)
            for k_val in kernels_t:
                save_frozen_ttok(str(out_dir / f"ttok_k{k_val}.pt"), models_k[k_val], metrics)
            metrics["ttok_file_sha256"] = hashlib.sha256(ttok_path.read_bytes()).hexdigest()
            tmp_rep = out_dir / ".ttok_eval_report.json.tmp"
            tmp_rep.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp_rep, ttok_report_p)
            print(f"[Stage-1 T_tok COMPLETE] Winner K={winner_k} | {json.dumps(metrics)}", flush=True)
    finally:
        os.close(fd)
        del dino, ddp_wrap, wrapper, opt
        torch.cuda.empty_cache()

    dist.barrier()
    return ttok_path


@torch.no_grad()
def extract_uD_cache_ddp(
    *,
    store: CalvinStage3FlatStore,
    ttok_path: Path,
    ref_cache_dir: Path,
    out_cache_dir: Path,
    rank: int,
    world_size: int,
    device: torch.device,
    planner_ckpt: Path = DEFAULT_V1_EP2_CKPT,
    dino_dir: Path = DEFAULT_DINOV3_DIR,
    calvin_stats_path: Path = DEFAULT_CALVIN_STATS_PATH,
    holdout_json_path: Optional[Path] = DEFAULT_HOLDOUT_JSON_PATH,
    sigma_f_cal_windows: int = 0,
    batch_per_gpu: int = 32,
    compile_planner: bool = True,
) -> None:
    manifest_p = out_cache_dir / "uD_cache_manifest.json"
    ttok, ttok_doc = load_frozen_ttok(str(ttok_path), device=device)
    ref_manifest = json.loads((ref_cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    actual_frontend_manifest = compute_frozen_frontend_manifest(
        planner_ckpt, dino_dir, calvin_stats_path, holdout_json_path,
        expected=ref_manifest.get("frontend_manifest"),
    )
    if ref_manifest.get("frontend_manifest") != actual_frontend_manifest:
        raise ValueError("Reference planner cache frontend_manifest disagrees with live Planner/DINO/stats!")
    if ref_manifest.get("parity_verified_exact_zero") is not True:
        raise ValueError("Reference planner cache lacks verified exact-zero parity!")
    req_ref_files = (
        "filled_mask.npy",
        "row_sig_u64.npy",
        "arg_bins6.npy",
        "g_D_hard.npy",
        "p_open.npy",
        "wte_weight.pt",
    )
    ref_file_shas = ref_manifest.get("file_sha256")
    if not isinstance(ref_file_shas, dict) or any(
        not isinstance(ref_file_shas.get(fn), str) or not ref_file_shas[fn] for fn in req_ref_files
    ):
        raise ValueError("Reference planner cache manifest missing complete file_sha256 entries!")
    if rank == 0:
        from actionsketch.ckpt_io import stage_ckpt_for_load

        for fn in req_ref_files:
            exp_sha = ref_file_shas[fn]
            fp = ref_cache_dir / fn
            read_fp = stage_ckpt_for_load(fp) if (fp.is_file() and fn.endswith(".pt")) else fp
            if not read_fp.is_file() or _sha256_file_chunked(read_fp) != exp_sha:
                raise ValueError(f"Reference planner cache file {fn} failed SHA-256 verification!")
    dist.barrier()
    if ref_manifest.get("grip_hard_decode") != "p64_ge_0p5":
        raise ValueError(f"Reference planner cache grip_hard_decode={ref_manifest.get('grip_hard_decode')!r} != 'p64_ge_0p5'")
    ref_sig_sha = ref_manifest.get("row_sig_sha256")
    ref_det = ref_manifest.get("deterministic")
    ref_cmp = ref_manifest.get("compile_blocks")
    ref_bsz = ref_manifest.get("batch_size")
    if (
        not isinstance(ref_sig_sha, str)
        or not ref_sig_sha
        or not isinstance(ref_det, bool)
        or not isinstance(ref_cmp, bool)
        or type(ref_bsz) is not int
        or ref_bsz < 1
    ):
        raise ValueError("Reference planner cache manifest missing or invalid contract fields!")
    n_rows = int(len(store.win_cache_row_idx))
    n_cal_eff = n_rows if (int(sigma_f_cal_windows) <= 0 or int(sigma_f_cal_windows) >= n_rows) else int(sigma_f_cal_windows)
    uD_contract = {
        "frontend_manifest": actual_frontend_manifest,
        "e_tok_sha256": str(ttok_doc["e_tok_sha256"]),
        "ttok_weights_sha256": str(ttok_doc["weights_sha256"]),
        "ref_row_sig_sha256": ref_sig_sha,
        "ref_deterministic": ref_det,
        "ref_compile_blocks": ref_cmp,
        "ref_batch_size": ref_bsz,
        "ref_grip_hard_decode": "p64_ge_0p5",
        "world_size": int(world_size),
        "batch_per_gpu": int(batch_per_gpu),
        "compile_planner": bool(compile_planner),
        "deterministic": (not bool(compile_planner)),
        "sigma_f_cal_scope": "full_100pct_all_windows" if n_cal_eff == n_rows else "full_100pct_uniform_windows",
        "sigma_f_cal_windows": int(n_cal_eff),
    }
    skip_ud = [False]
    if rank == 0 and manifest_p.is_file() and (out_cache_dir / "u_D.npy").is_file():
        try:
            existing = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
        uD_sha_ok = _valid_uD_payload(out_cache_dir / "u_D.npy", existing.get("u_D_sha256"), n_rows)
        emp_ex = existing.get("empirical_full")
        if (
            existing.get("uD_parity_verified") is True
            and existing.get("frontend_manifest") == actual_frontend_manifest
            and existing.get("e_tok_sha256") == str(ttok_doc["e_tok_sha256"])
            and existing.get("ttok_weights_sha256") == str(ttok_doc["weights_sha256"])
            and existing.get("uD_build_contract") == uD_contract
            and isinstance(emp_ex, dict)
            and emp_ex.get("is_full_population") == bool(n_cal_eff == n_rows)
            and int(emp_ex.get("n_windows", -1)) == int(n_cal_eff)
            and uD_sha_ok
        ):
            print(f"[Stage-1 u_D] Found existing verified u_D cache at {out_cache_dir}, skipping.", flush=True)
            skip_ud[0] = True
    dist.broadcast_object_list(skip_ud, src=0)
    if skip_ud[0]:
        dist.barrier()
        return

    e_tok = ttok.E_tok.detach().to(device=device, dtype=torch.float32).contiguous()
    e_tok_sha = str(ttok_doc["e_tok_sha256"])

    merged_ckpt_p = out_cache_dir / "uD_merged.done.json"
    uD_contract_no_cal = {
        k: v for k, v in uD_contract.items() if k not in ("sigma_f_cal_scope", "sigma_f_cal_windows")
    }
    reuse_merged: List[Any] = [False, None]
    if rank == 0 and merged_ckpt_p.is_file() and (out_cache_dir / "u_D.npy").is_file():
        try:
            m_doc = json.loads(merged_ckpt_p.read_text(encoding="utf-8"))
            if (
                m_doc.get("uD_extract_contract") == uD_contract_no_cal
                and _valid_uD_payload(out_cache_dir / "u_D.npy", m_doc.get("u_D_sha256"), n_rows)
                and m_doc.get("uD_parity_verified") is True
            ):
                reuse_merged = [True, m_doc]
                print(
                    f"[Stage-1 u_D] Reusing verified merged u_D.npy (skipping Planner forward; resuming sigma_F calibration).",
                    flush=True,
                )
        except Exception:
            reuse_merged = [False, None]
    dist.broadcast_object_list(reuse_merged, src=0)

    if reuse_merged[0]:
        m_doc_r = reuse_merged[1]
        uD_file_sha = str(m_doc_r["u_D_sha256"])
        uD_parity_samples = int(m_doc_r["uD_parity_samples"])
        uD_max_abs_diff = float(m_doc_r["uD_parity_max_abs_diff"])
        uD_b1_max_abs_diff = float(m_doc_r["uD_parity_b1_max_abs_diff"])
    else:
        ref_sig = np.load(str(ref_cache_dir / "row_sig_u64.npy"), mmap_mode="r")
        ref_bins = np.load(str(ref_cache_dir / "arg_bins6.npy"), mmap_mode="r")
        ref_gh = np.load(str(ref_cache_dir / "g_D_hard.npy"), mmap_mode="r")

        shard_dir = out_cache_dir / "_shards"
        shard_meta_p = shard_dir / "shard_contract.json"
        if rank == 0:
            out_cache_dir.mkdir(parents=True, exist_ok=True)
            merged_ckpt_p.unlink(missing_ok=True)
            if shard_dir.is_dir():
                stale = True
                if shard_meta_p.is_file():
                    try:
                        stale = json.loads(shard_meta_p.read_text(encoding="utf-8")) != uD_contract_no_cal
                    except Exception:
                        stale = True
                if stale:
                    shutil.rmtree(shard_dir, ignore_errors=True)
            shard_dir.mkdir(parents=True, exist_ok=True)
            shard_meta_p.write_text(json.dumps(uD_contract_no_cal, sort_keys=True) + "\n", encoding="utf-8")
        dist.barrier()

        per_rank = (n_rows + world_size - 1) // world_size
        r_start = rank * per_rank
        r_end = min(n_rows, (rank + 1) * per_rank)
        r_cnt = max(0, r_end - r_start)
        shard_path = shard_dir / f"uD_rank{rank}.npy"
        done_flag = shard_dir / f"uD_rank{rank}.done"

        need_extract = True
        if done_flag.is_file() and shard_path.is_file():
            try:
                d_meta = json.loads(done_flag.read_text(encoding="utf-8"))
                smm_chk = np.load(str(shard_path), mmap_mode="r")
                ok_sh = (
                    int(d_meta.get("rank", -1)) == int(rank)
                    and int(d_meta.get("r_start", -1)) == int(r_start)
                    and int(d_meta.get("r_end", -1)) == int(r_end)
                    and int(d_meta.get("file_size", -1)) == int(shard_path.stat().st_size)
                    and tuple(smm_chk.shape) == (r_cnt, LFQ_TOTAL_TOKENS, 32)
                    and str(smm_chk.dtype) == "float32"
                    and is_sha256_digest(d_meta.get("sha256"))
                    and shard_path.stat().st_size == smm_chk.offset + smm_chk.nbytes
                    and (fast_verify_enabled() or _sha256_file_chunked(shard_path) == d_meta["sha256"])
                )
                del smm_chk
                if ok_sh:
                    need_extract = False
            except Exception:
                need_extract = True
        if need_extract:
            done_flag.unlink(missing_ok=True)
        need_flags: List[bool] = [False] * world_size
        dist.all_gather_object(need_flags, need_extract)
        progress_rank = next((ri for ri, flg in enumerate(need_flags) if flg), 0)

        if need_extract:
            planner = FrozenPlannerDV61(ckpt_dir=planner_ckpt, device=device, compile_blocks=compile_planner)
            planner.eval()
            llada = planner.model.model
            blocks = llada.transformer.blocks
            w_f = planner.w_f
            w_a = planner.w_a

            shard_mm = np.lib.format.open_memmap(str(shard_path), mode="w+", dtype=np.float32, shape=(r_cnt, LFQ_TOTAL_TOKENS, 32))
            shard_digest = _npy_write_digest(shard_path, shard_mm) if fast_verify_enabled() else None
            t0 = time.time()
            checked = 0
            for local_off in range(0, r_cnt, batch_per_gpu):
                b_start = r_start + local_off
                b_end = min(r_end, b_start + batch_per_gpu)
                w_idx = np.arange(b_start, b_end, dtype=np.int64)
                c_rows = store.win_cache_row_idx[w_idx]
                vq_np = np.array(store.vq_cur_mmap[c_rows], dtype=np.int64, copy=True)
                tx_np = np.array(store.vq_text_mmap[c_rows], dtype=np.int64, copy=True)

                sig_cur = compute_planner_row_sig_u64(w_idx, vq_np, tx_np)
                if not np.array_equal(sig_cur, np.asarray(ref_sig[b_start:b_end], dtype=np.uint64)):
                    raise ValueError(f"row_sig mismatch at [{b_start}, {b_end})!")

                ids_raw = assemble_717_token_template(torch.from_numpy(vq_np), torch.from_numpy(tx_np), device=device)
                bsz = int(ids_raw.shape[0])
                if bsz < batch_per_gpu:
                    pad_n = batch_per_gpu - bsz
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
                    lf = F.linear(x_ln[:, FUTURE_SLICE[0] : FUTURE_SLICE[1], :], w_f)
                    la = F.linear(x_ln[:, ACTION_SLICE[0] : ACTION_SLICE[1], :], w_a)
                    del x_ln

                    if (not torch.isfinite(lf).all()) or (not torch.isfinite(la).all()):
                        raise FloatingPointError(f"Non-finite Planner logits at rank={rank}, b_start={b_start}")

                    probs_lfq = F.softmax(lf.float(), dim=-1)
                    del lf
                    u_D = torch.matmul(probs_lfq, e_tok)
                    del probs_lfq
                    if not torch.isfinite(u_D).all():
                        raise FloatingPointError(f"Non-finite u_D at rank={rank}, b_start={b_start}")

                    if (local_off == 0) or ((local_off // batch_per_gpu) % 10 == 0):
                        arg_b_t, gh_t, _ = decode_b1_from_action_logits_fp64(la)
                        arg_b = arg_b_t.cpu().numpy().astype(np.uint8)
                        gh = gh_t.cpu().numpy().astype(np.int8)
                        if not np.array_equal(arg_b, np.asarray(ref_bins[b_start:b_end], dtype=np.uint8)):
                            raise AssertionError(f"arg_bins6 parity mismatch at [{b_start}, {b_end})!")
                        if not np.array_equal(gh, np.asarray(ref_gh[b_start:b_end], dtype=np.int8)):
                            raise AssertionError(f"g_D_hard parity mismatch at [{b_start}, {b_end})!")
                        checked += bsz
                    del la

                chunk = np.ascontiguousarray(u_D.cpu().numpy(), dtype=shard_mm.dtype)
                shard_mm[local_off : local_off + bsz] = chunk
                if shard_digest is not None:
                    shard_digest.update(memoryview(chunk).cast("B"))

                if rank == progress_rank and ((local_off // batch_per_gpu) % 200 == 0 or (local_off + bsz) == r_cnt):
                    el = time.time() - t0
                    pct = 100.0 * (local_off + bsz) / max(1, r_cnt)
                    rate = (local_off + bsz) * world_size / max(el, 1e-3)
                    eta = (n_rows - (local_off + bsz) * world_size) / max(rate, 1e-3)
                    print(
                        f"  [u_D extract r{rank}] {pct:5.1f}% ({(local_off+bsz)*world_size:,}/{n_rows:,}) "
                        f"rate={rate:.0f} win/s elapsed={el:.1f}s eta={max(0.0, eta):.0f}s parity_checked={checked}",
                        flush=True,
                    )

            shard_mm.flush()
            del shard_mm
            tmp_df = shard_dir / f".uD_rank{rank}.done.tmp"
            shard_sha = shard_digest.hexdigest() if shard_digest is not None else _sha256_file_chunked(shard_path)
            tmp_df.write_text(
                json.dumps(
                    {
                        "rank": int(rank),
                        "r_start": int(r_start),
                        "r_end": int(r_end),
                        "rows": int(r_cnt),
                        "shape": [int(r_cnt), int(LFQ_TOTAL_TOKENS), 32],
                        "dtype": "float32",
                        "file_size": int(shard_path.stat().st_size),
                        "sha256": shard_sha,
                    },
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_df, done_flag)
            del llada, blocks, w_f, w_a, planner
            gc.collect()
            torch.cuda.empty_cache()

        dist.barrier()

        if rank == 0:
            t_m = time.time()
            final_uD_path = out_cache_dir / "u_D.npy"
            tmp_uD_path = out_cache_dir / ".u_D.npy.tmp"
            final_mm = np.lib.format.open_memmap(str(tmp_uD_path), mode="w+", dtype=np.float32, shape=(n_rows, LFQ_TOTAL_TOKENS, 32))
            merged_digest = _npy_write_digest(tmp_uD_path, final_mm) if fast_verify_enabled() else None
            for r in range(world_size):
                rs = r * per_rank
                re = min(n_rows, (r + 1) * per_rank)
                rc = max(0, re - rs)
                smm = np.load(str(shard_dir / f"uD_rank{r}.npy"), mmap_mode="r")
                assert smm.shape == (rc, LFQ_TOTAL_TOKENS, 32)
                for o in range(0, rc, 16384):
                    o2 = min(rc, o + 16384)
                    chunk = smm[o:o2]
                    final_mm[rs + o : rs + o2] = chunk
                    if merged_digest is not None:
                        merged_digest.update(memoryview(chunk).cast("B"))
                    del chunk
                del smm
            final_mm.flush()
            del final_mm
            manifest_p.unlink(missing_ok=True)
            os.replace(tmp_uD_path, final_uD_path)
            print(f"[Stage-1 u_D] Merged {final_uD_path} ({os.path.getsize(final_uD_path)/(1024**3):.2f} GB) in {time.time()-t_m:.1f}s", flush=True)

            uD_mm = np.load(str(final_uD_path), mmap_mode="r")
            rng_p = np.random.default_rng(202606)
            p_idx = np.sort(rng_p.choice(n_rows, size=min(16, n_rows), replace=False))
            p_planner = FrozenPlannerDV61(
                ckpt_dir=planner_ckpt,
                device=device,
                compile_blocks=bool(compile_planner),
            )
            p_planner.eval()
            p_llada = p_planner.model.model
            p_blocks = p_llada.transformer.blocks
            p_w_f = p_planner.w_f
            uD_max_abs_diff = 0.0
            uD_b1_max_abs_diff = 0.0
            for wi in p_idx:
                row_i = int(store.win_cache_row_idx[int(wi)])
                vq_1 = np.array(store.vq_cur_mmap[row_i : row_i + 1], dtype=np.int64, copy=True)
                tx_1 = np.array(store.vq_text_mmap[row_i : row_i + 1], dtype=np.int64, copy=True)
                ids_1 = assemble_717_token_template(torch.from_numpy(vq_1), torch.from_numpy(tx_1), device=device)
                if batch_per_gpu > 1:
                    ids_p = ids_1.expand(batch_per_gpu, -1).contiguous()
                else:
                    ids_p = ids_1
                with torch.autocast("cuda", enabled=False):
                    xp = p_llada.transformer.wte(ids_p)
                    if p_llada.config.input_emb_norm:
                        xp = xp * (p_llada.config.d_model ** 0.5)
                    for bi in range(len(p_blocks)):
                        xp, _ = p_blocks[bi](xp, attention_bias=None, layer_past=None, use_cache=False)
                    xp_ln = p_llada.transformer.ln_f(xp)[:1]
                    lf_1 = F.linear(xp_ln[:, FUTURE_SLICE[0] : FUTURE_SLICE[1], :], p_w_f)
                    u_live = torch.matmul(F.softmax(lf_1.float(), dim=-1), e_tok)[0].cpu().numpy()

                    xb1 = p_llada.transformer.wte(ids_1)
                    if p_llada.config.input_emb_norm:
                        xb1 = xb1 * (p_llada.config.d_model ** 0.5)
                    for bi in range(len(p_blocks)):
                        xb1, _ = p_blocks[bi](xb1, attention_bias=None, layer_past=None, use_cache=False)
                    xb1_ln = p_llada.transformer.ln_f(xb1)
                    lf_b1 = F.linear(xb1_ln[:, FUTURE_SLICE[0] : FUTURE_SLICE[1], :], p_w_f)
                    u_live_b1 = torch.matmul(F.softmax(lf_b1.float(), dim=-1), e_tok)[0].cpu().numpy()
                u_cached = np.array(uD_mm[int(wi)], dtype=np.float32, copy=True)
                if (not np.isfinite(u_live).all()) or (not np.isfinite(u_live_b1).all()) or (not np.isfinite(u_cached).all()):
                    raise FloatingPointError(f"Non-finite u_D parity value at window {int(wi)}")
                diff_i = float(np.abs(u_live.astype(np.float64) - u_cached.astype(np.float64)).max())
                diff_b1_i = float(np.abs(u_live_b1.astype(np.float64) - u_cached.astype(np.float64)).max())
                if (not math.isfinite(diff_i)) or (not math.isfinite(diff_b1_i)):
                    raise FloatingPointError(f"Non-finite u_D parity diff at window {int(wi)}")
                if diff_i > uD_max_abs_diff:
                    uD_max_abs_diff = diff_i
                if diff_b1_i > uD_b1_max_abs_diff:
                    uD_b1_max_abs_diff = diff_b1_i
            del p_llada, p_blocks, p_w_f, p_planner
            gc.collect()
            torch.cuda.empty_cache()
            if uD_max_abs_diff > 1e-5:
                raise AssertionError(f"u_D online parity check failed: max_abs_diff={uD_max_abs_diff}")
            if uD_b1_max_abs_diff > 5e-2:
                raise AssertionError(f"u_D batch=1 online parity check failed: max_abs_diff={uD_b1_max_abs_diff}")
            uD_file_sha = merged_digest.hexdigest() if merged_digest is not None else _sha256_file_chunked(final_uD_path)
            uD_parity_samples = int(len(p_idx))
            del uD_mm
            tmp_mc = out_cache_dir / ".uD_merged.done.json.tmp"
            tmp_mc.write_text(
                json.dumps(
                    {
                        "uD_extract_contract": uD_contract_no_cal,
                        "u_D_sha256": uD_file_sha,
                        "uD_parity_samples": uD_parity_samples,
                        "uD_parity_max_abs_diff": float(uD_max_abs_diff),
                        "uD_parity_b1_max_abs_diff": float(uD_b1_max_abs_diff),
                        "uD_parity_verified": True,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_mc, merged_ckpt_p)
            shutil.rmtree(shard_dir, ignore_errors=True)

        dist.barrier()

    final_uD_path = out_cache_dir / "u_D.npy"
    uD_mm_all = np.load(str(final_uD_path), mmap_mode="r")
    dino = FrozenDINOv3FrontendV61(dino_dir=dino_dir, device=device, compile_static=False, dino_precision="fp32")
    t0_flat_all = store.parent_frame_offsets[store.win_parent_row] + store.win_local_anchor
    s0_all = store.frame_slots[store.flat_phys_idx[t0_flat_all]]
    s5_all = store.frame_slots[store.flat_phys_idx[t0_flat_all + 5]]
    s10_all = store.frame_slots[store.flat_phys_idx[t0_flat_all + 10]]
    if n_cal_eff == n_rows:
        pick = np.arange(n_rows, dtype=np.int64)
    else:
        rng_m = np.random.default_rng(202606)
        pick = rng_m.choice(np.arange(n_rows, dtype=np.int64), size=n_cal_eff, replace=False)
    pick_local = pick[rank::world_size]
    if rank == 0:
        print(
            f"[Stage-1 sigma_F FULL DDP] Calibrating sigma_F across {n_cal_eff:,}/{n_rows:,} windows on {world_size} GPUs...",
            flush=True,
        )

    fd = os.open(str(store.bin_path), os.O_RDONLY)
    sse_f0_s = sse_f0_w = sse_z5_s = sse_z5_w = sse_fd_s = sse_fd_w = 0.0
    n_el = 0
    cal_bsz = 64
    t_cal0 = time.time()
    try:
        for b_idx, o in enumerate(range(0, len(pick_local), cal_bsz)):
            w_sub = pick_local[o : o + cal_bsz]
            st0, wr0 = _read_frames_batch(fd, s0_all[w_sub])
            st5, wr5 = _read_frames_batch(fd, s5_all[w_sub])
            st10, wr10 = _read_frames_batch(fd, s10_all[w_sub])
            z0 = _encode_dual_dino_fp32(dino, st0, wr0, device).double()
            z5 = _encode_dual_dino_fp32(dino, st5, wr5, device).double()
            z10 = _encode_dual_dino_fp32(dino, st10, wr10, device).double()
            u_sub = torch.from_numpy(np.array(uD_mm_all[w_sub], dtype=np.float32, copy=True)).to(device)
            f0 = ttok.lift_from_u(u_sub).double()
            cr_sub = store.win_cache_row_idx[w_sub]
            vq0_sub = torch.from_numpy(np.array(store.vq_cur_mmap[cr_sub], dtype=np.int64, copy=True)).to(device)
            f_delta = z0 + (f0 - ttok.lift_from_hard_vq(vq0_sub).double())
            sse_f0_s += float(((z10[:, :196] - f0[:, :196]) ** 2).sum().item())
            sse_f0_w += float(((z10[:, 196:] - f0[:, 196:]) ** 2).sum().item())
            sse_z5_s += float(((z10[:, :196] - z5[:, :196]) ** 2).sum().item())
            sse_z5_w += float(((z10[:, 196:] - z5[:, 196:]) ** 2).sum().item())
            sse_fd_s += float(((z10[:, :196] - f_delta[:, :196]) ** 2).sum().item())
            sse_fd_w += float(((z10[:, 196:] - f_delta[:, 196:]) ** 2).sum().item())
            n_el += int(z10.shape[0] * 196 * 768)
            if rank == 0 and ((b_idx % 200 == 0) or (o + len(w_sub) >= len(pick_local))):
                el = time.time() - t_cal0
                done_est = min(n_cal_eff, (o + len(w_sub)) * world_size)
                rate = done_est / max(el, 1e-3)
                print(
                    f"  [sigma_F cal] {100.0 * done_est / max(1, n_cal_eff):5.1f}% ({done_est:,}/{n_cal_eff:,}) "
                    f"rate={rate:.0f} win/s elapsed={el:.1f}s",
                    flush=True,
                )
    finally:
        os.close(fd)
        del dino, uD_mm_all
        torch.cuda.empty_cache()

    cal_stats = torch.tensor(
        [sse_f0_s, sse_f0_w, sse_z5_s, sse_z5_w, sse_fd_s, sse_fd_w, float(n_el)],
        device=device,
        dtype=torch.float64,
    )
    dist.all_reduce(cal_stats, op=dist.ReduceOp.SUM)

    if rank == 0:
        g_f0_s, g_f0_w, g_z5_s, g_z5_w, g_fd_s, g_fd_w, g_nel = [float(x) for x in cal_stats.tolist()]
        exp_nel = float(n_cal_eff * 196 * 768)
        if abs(g_nel - exp_nel) > 0.5:
            raise AssertionError(f"sigma_F DDP element count mismatch: {g_nel} != {exp_nel}")
        rms_f0_s = math.sqrt(g_f0_s / g_nel)
        rms_f0_w = math.sqrt(g_f0_w / g_nel)
        rms_f0 = math.sqrt(0.5 * (g_f0_s + g_f0_w) / g_nel)
        rms_z5_s = math.sqrt(g_z5_s / g_nel)
        rms_z5_w = math.sqrt(g_z5_w / g_nel)
        rms_z5 = math.sqrt(0.5 * (g_z5_s + g_z5_w) / g_nel)
        rms_fd_s = math.sqrt(g_fd_s / g_nel)
        rms_fd_w = math.sqrt(g_fd_w / g_nel)
        rms_fd = math.sqrt(0.5 * (g_fd_s + g_fd_w) / g_nel)

        emp_block = {
            "scope": "full_100pct" if (n_cal_eff == n_rows) else "full_uniform_subset",
            "n_windows": int(n_cal_eff),
            "is_full_population": bool(n_cal_eff == n_rows),
            "cal_indices_sha256": hashlib.sha256(np.asarray(pick, dtype=np.int64).tobytes()).hexdigest(),
            "rms_Z10_minus_F0_static": float(rms_f0_s),
            "rms_Z10_minus_F0_wrist": float(rms_f0_w),
            "rms_Z10_minus_F0_all": float(rms_f0),
            "rms_Z10_minus_Z5_static": float(rms_z5_s),
            "rms_Z10_minus_Z5_wrist": float(rms_z5_w),
            "rms_Z10_minus_Z5_all": float(rms_z5),
            "rms_Z10_minus_Fdelta_static": float(rms_fd_s),
            "rms_Z10_minus_Fdelta_wrist": float(rms_fd_w),
            "rms_Z10_minus_Fdelta_all": float(rms_fd),
            "recommended_sigma_F_half_rms": float(0.5 * rms_f0),
            "recommended_sigma_F_delta_half_rms": float(0.5 * rms_fd),
        }
        man = {
            "n_windows": n_rows,
            "code_dim": 32,
            "e_tok_sha256": e_tok_sha,
            "ttok_weights_sha256": str(ttok_doc["weights_sha256"]),
            "ttok_path": str(ttok_path),
            "ref_planner_cache_dir": str(ref_cache_dir),
            "frontend_manifest": ref_manifest.get("frontend_manifest"),
            "empirical_full": emp_block,
            "uD_build_contract": uD_contract,
            "u_D_sha256": uD_file_sha,
            "uD_parity_samples": int(uD_parity_samples),
            "uD_parity_max_abs_diff": float(uD_max_abs_diff),
            "uD_parity_b1_max_abs_diff": float(uD_b1_max_abs_diff),
            "uD_parity_tol": 1e-5,
            "uD_parity_verified": True,
            "parity_verified_exact_zero": bool(uD_max_abs_diff == 0.0),
        }
        tmp_man = out_cache_dir / ".uD_cache_manifest.json.tmp"
        tmp_man.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_man, manifest_p)
        print(f"[Stage-1 u_D COMPLETE] {json.dumps(man['empirical_full'])}", flush=True)

    dist.barrier()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="runs/stage1_assets")
    ap.add_argument("--ref-cache-dir", type=str, default="data/calvin/planner_cache")
    ap.add_argument("--planner-checkpoint", type=str, default=str(DEFAULT_V1_EP2_CKPT))
    ap.add_argument("--dino-dir", type=str, default=str(DEFAULT_DINOV3_DIR))
    ap.add_argument("--calvin-stats-path", type=str, default=str(DEFAULT_CALVIN_STATS_PATH))
    ap.add_argument("--holdout-json-path", type=str, default=("" if DEFAULT_HOLDOUT_JSON_PATH is None else str(DEFAULT_HOLDOUT_JSON_PATH)))
    ap.add_argument("--ttok-kernels", type=str, default="4")
    ap.add_argument("--force-ttok-k", type=int, default=4)
    ap.add_argument("--eval-windows", type=int, default=0)
    ap.add_argument("--ttok-epochs", type=int, default=3)
    ap.add_argument("--ttok-batch", type=int, default=64)
    ap.add_argument("--uD-batch", type=int, default=32)
    ap.add_argument("--no-compile", dest="no_compile", action="store_true", default=True)
    ap.add_argument("--compile", dest="no_compile", action="store_false")
    args = ap.parse_args()
    kernels_t = _parse_ttok_kernels(args.ttok_kernels)
    holdout_path: Optional[Path] = Path(args.holdout_json_path) if str(args.holdout_json_path).strip() else None
    if int(args.ttok_epochs) < 1 or int(args.ttok_batch) < 1 or int(args.uD_batch) < 1 or (int(args.eval_windows) != 0 and int(args.eval_windows) < 256):
        raise ValueError("--ttok-epochs, --ttok-batch, --uD-batch must be >= 1 and --eval-windows must be 0 (full 100%) or >= 256")

    import random
    strict_det = bool(args.no_compile)
    if strict_det and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError(
            f"Strict deterministic Stage 1 requires CUBLAS_WORKSPACE_CONFIG in (':4096:8', ':16:8'), got {os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r}"
        )
    enforce_no_tf32()
    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2026)
    torch.backends.cudnn.deterministic = strict_det
    torch.backends.cudnn.benchmark = not strict_det
    torch.use_deterministic_algorithms(strict_det, warn_only=False)
    if strict_det:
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
        store = CalvinStage3FlatStore(
            calvin_stats_path=Path(args.calvin_stats_path),
            holdout_json_path=holdout_path,
        )
        out_dir = Path(args.out_dir)
        ref_cache_dir = Path(args.ref_cache_dir)
        expected_dino_fingerprint = None
        if fast_verify_enabled():
            ref_manifest = json.loads((ref_cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
            expected_dino_fingerprint = (ref_manifest.get("frontend_manifest") or {}).get("dino_dir")
        ttok_path = train_and_select_ttok(
            store=store,
            out_dir=out_dir,
            rank=rank,
            world_size=world_size,
            device=device,
            dino_dir=Path(args.dino_dir),
            holdout_json_path=holdout_path,
            expected_dino_fingerprint=expected_dino_fingerprint,
            kernels=kernels_t,
            force_ttok_k=int(args.force_ttok_k),
            eval_windows=int(args.eval_windows),
            epochs=args.ttok_epochs,
            batch_per_gpu=args.ttok_batch,
            compile_dino=(not bool(args.no_compile)),
        )
        extract_uD_cache_ddp(
            store=store,
            ttok_path=ttok_path,
            ref_cache_dir=ref_cache_dir,
            out_cache_dir=out_dir / "uD_cache_calvin",
            rank=rank,
            world_size=world_size,
            device=device,
            planner_ckpt=Path(args.planner_checkpoint),
            dino_dir=Path(args.dino_dir),
            calvin_stats_path=Path(args.calvin_stats_path),
            holdout_json_path=holdout_path,
            sigma_f_cal_windows=int(args.eval_windows),
            batch_per_gpu=args.uD_batch,
            compile_planner=(not bool(args.no_compile)),
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
