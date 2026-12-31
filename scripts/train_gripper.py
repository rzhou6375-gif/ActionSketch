from __future__ import annotations

import os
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
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "PYTHONHASHSEED": "0",
    "NVIDIA_TF32_OVERRIDE": "0",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}.items():
    os.environ.setdefault(_k, _v)

import argparse
from dataclasses import asdict
import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from actionsketch.gripper import (
    AFv8GripperConfig,
    AFv8GripperRefiner,
    GRIPPER_SCHEMA_VERSION_V2,
    GRIPPER_SCHEMA_VERSION_V3,
    GripperDualPhaseLossWrapper,
    SEED_ALGO_VERSION_V2,
    SEED_ALGO_VERSION_V3,
    af_ode_contract_v2_matches,
    build_af_ode_contract_v2_for_gripper,
    build_af_ode_contract_v3_online_for_gripper,
    build_gripper_optimizer_param_groups,
    compute_ell_g_prior_from_p_open_fp64,
    decode_grip5_anchored_fp64,
    decode_grip_exec5_unanchored_fp64,
    select_gripper_v2_fixed_dp_gate,
    validate_af_ckpt_for_dual_phase_p0,
    validate_af_ckpt_for_paired_p5,
)
from actionsketch.calvin_dataset import CalvinV8TripleStore, PrefetchedCalvinV8Loader
from actionsketch.model import AFv8Config, AFv8PairedBridgeFlowModel, EMAModelFp32V8
from actionsketch.schema import (
    DINO_TOTAL_TOKENS,
    DINO_VIEW_TOKENS,
    HORIZON,
    MOTION_DIM,
    ODE_GRIDS_V8,
    OptionalWandbLogger,
    SCHEMA_SHA256_V8,
    SUFFIX_LEN,
    build_batched_shifted_2d_pe_fp32,
    encode_state19_fp64_to_fp32,
    enforce_no_tf32_strict,
    extract_open_frac_fp64_to_fp32,
)
from actionsketch.ttok import load_frozen_ttok, warp_dino_grid_subpatch_fp32
from actionsketch.frontends import (
    DEFAULT_CALVIN_STATS_PATH,
    DEFAULT_DINOV3_DIR,
    DEFAULT_HOLDOUT_JSON_PATH,
    DEFAULT_V1_EP2_CKPT,
    FrozenDINOv3FrontendV61,
    compute_frozen_frontend_manifest,
    resize_224_bilinear_u8_to_f32,
)

DEFAULT_FULL_DIAG_WINDOWS = 16_384
SEED_ALGO_VERSION = SEED_ALGO_VERSION_V2
C1_CACHE_SCHEMA_V2 = "af_v9_gripper_c1_fp64_v2"


def _sha256_file_stream(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


class _DigestWriter:
    def __init__(self, output):
        self.output = output
        self.digest = hashlib.sha256()

    def write(self, block):
        size = self.output.write(block)
        if size != len(block):
            raise OSError("Incomplete cache write")
        self.digest.update(block)
        return size


def _atomic_save_npy(path: Path, arr: np.ndarray, *, hash_output: bool = False) -> Optional[str]:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        target = _DigestWriter(f) if hash_output else f
        np.save(target, arr)
    os.replace(str(tmp), str(path))
    return target.digest.hexdigest() if hash_output else None


def _format_dp_decode_key(dp_margin: float, tau_g: float) -> str:
    m = float(dp_margin)
    t = float(tau_g)
    if m == 0.5 and t == 4.0:
        return "dp_m0p5_t4"
    ms = ("0" if m == 0.0 else repr(m)).replace(".", "p").replace("-", "m")
    ts = repr(t).replace(".", "p").replace("-", "m")
    return f"dp_m{ms}_t{ts}"


def _compute_store_inputs_fingerprint(store: CalvinV8TripleStore, *, include_uD_full_sha: bool = True) -> Dict[str, Any]:
    fp: Dict[str, Any] = {}
    if hasattr(store, "uD_manifest"):
        fp["uD_manifest"] = json.loads(json.dumps(store.uD_manifest, sort_keys=True))
    if hasattr(store, "ref_manifest"):
        fp["ref_manifest"] = json.loads(json.dumps(store.ref_manifest, sort_keys=True))
    from actionsketch.ckpt_io import fast_verify_enabled, is_sha256_digest
    from actionsketch.planner_cache_io import verify_planner_cache

    ref_dir = getattr(store, "ref_cache_dir", None)
    if ref_dir is not None:
        fp["ref_files_sha256"] = verify_planner_cache(
            Path(ref_dir), store.ref_manifest, len(store.base.win_cache_row_idx),
            check_files=not fast_verify_enabled(),
        )
    ud_dir = getattr(store, "uD_cache_dir", None)
    if ud_dir is not None:
        ud_p = Path(ud_dir) / "u_D.npy"
        sz = int(ud_p.stat().st_size)
        fp["u_D_size"] = sz
        if include_uD_full_sha:
            digest = fp["uD_manifest"].get("u_D_sha256")
            fp["u_D_full_sha256"] = digest if fast_verify_enabled() and is_sha256_digest(digest) else _sha256_file_stream(ud_p)
    return fp


def _verify_c1_mae_against_store_if_available(
    store: CalvinV8TripleStore,
    indices: np.ndarray,
    arr_mm: np.ndarray,
    per_ep: List[Dict[str, float]],
    n_check_epochs: int,
    role: str,
    action_target_mode: str = "aff6_clipped",
) -> Optional[Tuple[float, float]]:
    if not (hasattr(store, "flat_nr7_f64") and hasattr(store, "q01_6") and hasattr(store, "span_6")):
        return None
    b = store.base
    a_off = b.parent_act_offsets
    p_rows = b.win_parent_row[indices]
    l_anc = b.win_local_anchor[indices]
    ab = a_off[p_rows] + l_anc
    nr7_all = store.flat_nr7_f64
    q01_6 = store.q01_6
    span_6 = store.span_6
    unclipped = (str(action_target_mode) == "aff6_unclipped")
    if unclipped:
        from actionsketch.schema import compute_aff6_phys_bounds_fp64
        aff_lo6, aff_hi6 = compute_aff6_phys_bounds_fp64(q01_6, store.q99_6)
    n_win = int(len(indices))
    tot_s0 = 0.0
    tot_s5 = 0.0
    tot_cnt = 0.0
    for ep_i in range(int(n_check_epochs)):
        s0 = 0.0
        s5 = 0.0
        for off in range(0, n_win, 16384):
            end = min(n_win, off + 16384)
            ab_sub = ab[off:end]
            idx10 = ab_sub[:, None] + np.arange(10, dtype=np.int64)[None, :]
            nr6 = nr7_all[idx10, :6]
            aff6_raw = 2.0 * (nr6 - q01_6) / span_6 - 1.0
            a_ep = np.asarray(arr_mm[ep_i, off:end], dtype=np.float64)
            if unclipped:
                tgt6 = aff6_raw.astype(np.float32).astype(np.float64)
                s0 += float(np.abs(np.clip(a_ep[:, 0], aff_lo6, aff_hi6) - tgt6[:, 0:5, :]).sum())
                s5 += float(np.abs(np.clip(a_ep[:, 1], aff_lo6, aff_hi6) - tgt6[:, 5:10, :]).sum())
            else:
                clip6 = np.clip(aff6_raw, -1.0, 1.0).astype(np.float32).astype(np.float64)
                s0 += float(np.abs(np.clip(a_ep[:, 0], -1.0, 1.0) - clip6[:, 0:5, :]).sum())
                s5 += float(np.abs(np.clip(a_ep[:, 1], -1.0, 1.0) - clip6[:, 5:10, :]).sum())
        cnt = float(n_win * 5 * 6)
        real_p0 = s0 / cnt
        real_p5 = s5 / cnt
        man_p0 = float(per_ep[ep_i]["mae_p0_exact"])
        man_p5 = float(per_ep[ep_i]["mae_p5_exact"])
        if abs(real_p0 - man_p0) > 1e-9 or abs(real_p5 - man_p5) > 1e-9:
            raise ValueError(
                f"C1 {role} ep={ep_i} manifest MAE ({man_p0:.10f}, {man_p5:.10f}) "
                f"!= recomputed array MAE ({real_p0:.10f}, {real_p5:.10f})!"
            )
        tot_s0 += s0
        tot_s5 += s5
        tot_cnt += cnt
    return (tot_s0 / tot_cnt, tot_s5 / tot_cnt)


def _run_rank0_synchronized(rank: int, device: torch.device, fn: Any, label: str) -> Any:
    err_msg: Optional[str] = None
    res = None
    if rank == 0:
        try:
            res = fn()
        except Exception as exc:
            err_msg = f"[rank 0] {label} failed: {type(exc).__name__}: {exc}"
    ok_t = torch.tensor([0 if err_msg is not None else 1], device=device, dtype=torch.int32)
    dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    if int(ok_t.item()) == 0:
        raise RuntimeError(
            err_msg if err_msg is not None else f"[rank {rank}] rank 0 failed during {label}; aborting synchronized DDP cleanly."
        )
    return res


def _canonical_split_indices(store: CalvinV8TripleStore, split: str) -> Tuple[np.ndarray, np.ndarray]:
    n_total = int(len(store.base.win_cache_row_idx))
    tr_base = np.asarray(store.base.train_window_indices, dtype=np.int64)
    ho_base = np.asarray(store.base.holdout_window_indices, dtype=np.int64)
    if len(ho_base) == 0:
        full_idx = np.arange(n_total, dtype=np.int64)
        if not np.array_equal(np.sort(tr_base), full_idx):
            raise ValueError(f"Full-mode train_window_indices does not equal 0..{n_total - 1}")
        diag_n = int(min(DEFAULT_FULL_DIAG_WINDOWS, n_total))
        diag_idx = np.sort(np.random.default_rng(202606).choice(full_idx, size=diag_n, replace=False)).astype(np.int64)
        return full_idx, diag_idx
    if tr_base.ndim != 1 or len(tr_base) == 0 or len(np.unique(tr_base)) != len(tr_base):
        raise ValueError(f"Invalid canonical train_window_indices len={len(tr_base)}")
    if ho_base.ndim != 1 or len(np.unique(ho_base)) != len(ho_base):
        raise ValueError(f"Invalid canonical holdout_window_indices len={len(ho_base)}")
    if int(tr_base.min()) < 0 or int(tr_base.max()) >= n_total or int(ho_base.min()) < 0 or int(ho_base.max()) >= n_total:
        raise ValueError(f"Canonical split window indices out of [0, {n_total})!")
    if len(np.intersect1d(tr_base, ho_base)) != 0:
        raise ValueError("Canonical train and holdout window indices overlap!")
    full_idx = np.sort(np.concatenate([tr_base, ho_base]))
    if not np.array_equal(full_idx, np.arange(n_total, dtype=np.int64)):
        raise ValueError(f"Canonical train U holdout != 0..{n_total - 1}!")
    return (tr_base if split == "train" else full_idx), ho_base


def _lr_mult(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.10) -> float:
    s = max(1, int(step))
    w = max(1, int(warmup_steps))
    t = max(w + 1, int(total_steps))
    if s <= w:
        return float(s) / float(w)
    if s >= t:
        return float(min_ratio)
    prog = float(s - w) / float(t - w)
    return float(min_ratio) + 0.5 * (1.0 - float(min_ratio)) * (1.0 + math.cos(math.pi * prog))


def _vectorized_crop_pad_f32(
    img: torch.Tensor,
    pad: int,
    generator: Optional[torch.Generator],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, C, H, W = img.shape
    dev = img.device
    if pad <= 0:
        z = torch.zeros((B,), device=dev, dtype=torch.float32)
        return img.clone(), z, z
    padded = F.pad(img, (pad, pad, pad, pad), mode="replicate")
    ys = torch.randint(0, 2 * pad + 1, (B,), device=dev, generator=generator)
    xs = torch.randint(0, 2 * pad + 1, (B,), device=dev, generator=generator)
    y_idx = ys[:, None] + torch.arange(H, device=dev)[None, :]
    x_idx = xs[:, None] + torch.arange(W, device=dev)[None, :]
    b_idx = torch.arange(B, device=dev)[:, None, None, None]
    c_idx = torch.arange(C, device=dev)[None, :, None, None]
    out = padded[b_idx, c_idx, y_idx[:, None, :, None], x_idx[:, None, None, :]].contiguous()
    return out, (ys - pad).float(), (xs - pad).float()


def _augment_pair_vectorized(
    st: torch.Tensor,
    wr: torch.Tensor,
    *,
    pad_static: int,
    pad_wrist: int,
    photometric_prob: float,
    generator: Optional[torch.Generator],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = int(st.shape[0])
    dev = st.device
    st_out, dy_s, dx_s = _vectorized_crop_pad_f32(st, pad_static, generator)
    wr_out, dy_w, dx_w = _vectorized_crop_pad_f32(wr, pad_wrist, generator)
    if photometric_prob > 0.0:
        do_p = torch.rand((B,), device=dev, generator=generator) < float(photometric_prob)
        gain = torch.where(do_p, 0.90 + 0.20 * torch.rand((B,), device=dev, generator=generator), torch.ones((B,), device=dev))
        bias = torch.where(do_p, -0.05 + 0.10 * torch.rand((B,), device=dev, generator=generator), torch.zeros((B,), device=dev))
        g4 = gain.view(B, 1, 1, 1)
        b4 = bias.view(B, 1, 1, 1)
        st_out = (st_out * g4 + b4).clamp(0.0, 1.0)
        wr_out = (wr_out * g4 + b4).clamp(0.0, 1.0)
    return st_out, wr_out, dy_s, dx_s, dy_w, dx_w


def compute_v2_ode_seeds(
    window_idx: int,
    *,
    phase: int,
    epoch: int,
    split_role: str,
    base_seed: int,
    n_total_windows: int,
) -> Tuple[int, int]:
    if phase not in (0, 5):
        raise ValueError(f"phase must be 0 or 5, got {phase!r}")
    wi = int(window_idx)
    nt = int(n_total_windows)
    if not (0 <= wi < nt):
        raise ValueError(f"window_idx={wi} out of [0, {nt})!")
    phase_id = 0 if phase == 5 else 1
    if split_role == "holdout":
        group = 4 + phase_id
    elif split_role == "train":
        if epoch < 0 or epoch > 1:
            raise ValueError(f"train epoch must be in {{0, 1}} for 6-group domain (reserve higher groups if >2 ep), got {epoch}")
        group = 2 * int(epoch) + phase_id
    else:
        raise ValueError(f"Unknown split_role={split_role!r}")
    sample_id = group * nt + wi
    if not (0 <= sample_id < (1 << 30)):
        raise ValueError(f"sample_id={sample_id} out of 30-bit Knuth hash domain!")
    h = (sample_id * 2654435761 + int(base_seed) * 1000003) & 0x3FFFFFFF
    seed_f = (h << 1) & 0x7FFFFFFE
    seed_a = ((h << 1) | 1) & 0x7FFFFFFF
    return seed_f, seed_a


def build_v2_af_ode_contract(
    *,
    ode_grid: str,
    ode_solver: str,
    res_alpha_p0: float,
    res_alpha_p5: float,
    noise_scale_f: float,
    noise_scale_a_p0: float,
    noise_scale_a_p5: float,
    p0_zero_noise: bool,
    refine_p0: bool,
    refine_p5: bool,
    antithetic_samples: int,
    grip4_mode: str,
    state_mask_profile: str,
    executed_g4_source: str,
    ttok_weights_sha256: str,
    stale_vision: bool = False,
    freeze_future_ode: bool = False,
    disable_action_live_kv: bool = False,
    disable_action_future_read: bool = False,
    gripper_phase_mode: str = "p0_p5",
    alpha_aug_mode: str = "fixed",
) -> Dict[str, Any]:
    return build_af_ode_contract_v2_for_gripper(
        ode_grid=ode_grid,
        ode_solver=ode_solver,
        res_alpha_p0=res_alpha_p0,
        res_alpha_p5=res_alpha_p5,
        noise_scale_f=noise_scale_f,
        noise_scale_a_p0=noise_scale_a_p0,
        noise_scale_a_p5=noise_scale_a_p5,
        p0_zero_noise=p0_zero_noise,
        refine_p0=refine_p0,
        refine_p5=refine_p5,
        antithetic_samples=antithetic_samples,
        use_ema=True,
        grip4_mode=grip4_mode,
        state_mask_profile=state_mask_profile,
        executed_g4_source=executed_g4_source,
        ttok_weights_sha256=ttok_weights_sha256,
        stale_vision=stale_vision,
        freeze_future_ode=freeze_future_ode,
        disable_action_live_kv=disable_action_live_kv,
        disable_action_future_read=disable_action_future_read,
        gripper_phase_mode=gripper_phase_mode,
        seed_algo_version=SEED_ALGO_VERSION,
        alpha_aug_mode=alpha_aug_mode,
    )


@torch.no_grad()
def sample_frozen_af_phase_endpoints(
    af_model: AFv8PairedBridgeFlowModel,
    ttok: torch.nn.Module,
    *,
    z0_clean: torch.Tensor,
    z5_clean: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    wte_clean: torch.Tensor,
    instr_valid: torch.Tensor,
    phase: int,
    epoch: int,
    split_role: str,
    ode_grid: Tuple[float, ...],
    ode_solver: str,
    res_alpha: float,
    noise_scale_f: float,
    noise_scale_a: float,
    p0_zero_noise: bool,
    refine_this_phase: bool,
    antithetic_samples: int,
    device: torch.device,
    base_seed: int,
    n_total_windows: int,
    precomputed_lang_kv: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
    precomputed_F0_intent: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    B = int(z0_clean.shape[0])
    A_D = batch["A_D_0" if phase == 0 else "A_D_5"].to(device, non_blocking=True)
    if not refine_this_phase:
        return A_D.to(torch.float64).contiguous()

    A_D_10 = batch["A_D_10"].to(device, non_blocking=True)
    p_open_10 = batch["p_open_10"].to(device, non_blocking=True)
    if af_model.cfg.route_mode == "route2_z5":
        F0 = z0_clean if phase == 0 else z5_clean
    elif precomputed_F0_intent is not None:
        F0 = precomputed_F0_intent
    elif af_model.cfg.route_mode == "route1_delta":
        F0 = z0_clean + (ttok.lift_from_u(batch["u_D"].to(device, non_blocking=True)) - ttok.lift_from_hard_vq(batch["cur_vq"].to(device, non_blocking=True)))
    else:
        F0 = ttok.lift_from_u(batch["u_D"].to(device, non_blocking=True))

    if phase == 0:
        Z_cur = z0_clean
        st19 = encode_state19_fp64_to_fp32(
            state7_cur=batch["state7_t0_f64"].to(device, non_blocking=True),
            state7_cur_valid=batch["state7_t0_valid"].to(device, non_blocking=True),
            state7_prev5=batch["state7_t0_prev5_f64"].to(device, non_blocking=True),
            state7_prev5_valid=batch["state7_t0_prev5_valid"].to(device, non_blocking=True),
            has_prev5=batch["has_t0_prev5"].to(device, non_blocking=True),
        )
        ph_val = 0.0
    else:
        Z_cur = z5_clean
        st19 = encode_state19_fp64_to_fp32(
            state7_cur=batch["state7_t5_f64"].to(device, non_blocking=True),
            state7_cur_valid=batch["state7_t5_valid"].to(device, non_blocking=True),
            state7_prev5=batch["state7_t0_f64"].to(device, non_blocking=True),
            state7_prev5_valid=batch["state7_t0_valid"].to(device, non_blocking=True),
            has_prev5=None,
        )
        ph_val = 1.0

    lkv_f, lkv_a = precomputed_lang_kv if precomputed_lang_kv is not None else af_model.encode_lang_kv_pair(wte_clean, instr_valid)

    win_ids = batch["window_idx"].tolist()
    act_len = HORIZON if (phase == 0 and bool(getattr(af_model.cfg, "dual_horizon_10_5", False))) else SUFFIX_LEN
    eps_F = torch.empty((B, DINO_TOTAL_TOKENS, 768), device=device, dtype=torch.float32)
    eps_A = torch.empty((B, act_len, MOTION_DIM), device=device, dtype=torch.float32)
    for i, wi in enumerate(win_ids):
        sf, sa = compute_v2_ode_seeds(
            int(wi), phase=phase, epoch=epoch, split_role=split_role, base_seed=base_seed, n_total_windows=n_total_windows
        )
        gf = torch.Generator(device=device).manual_seed(sf)
        ga = torch.Generator(device=device).manual_seed(sa)
        eps_F[i] = torch.randn((DINO_TOTAL_TOKENS, 768), device=device, dtype=torch.float32, generator=gf)
        eps_A[i] = torch.randn((act_len, MOTION_DIM), device=device, dtype=torch.float32, generator=ga)

    eff_ns_f = 0.0 if (phase == 0 and p0_zero_noise) else float(noise_scale_f)
    eff_ns_a = 0.0 if (phase == 0 and p0_zero_noise) else float(noise_scale_a)
    ns_a_t64 = torch.full((1,), eff_ns_a, device=device, dtype=torch.float64)

    F_end, A_ode64 = af_model.sample_coupled_ode(
        F_0=F0, A_D_10=A_D_10, p_open_10=p_open_10, Z_cur=Z_cur, state_cond=st19, phase_bit=ph_val,
        lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=instr_valid,
        eps_F=eps_F, eps_A=eps_A, ode_grid=ode_grid, ode_solver=ode_solver,
        res_alpha=1.0, noise_scale_F=eff_ns_f, noise_scale_A=1.0, noise_scale_A_tensor=ns_a_t64,
    )
    if not (torch.isfinite(F_end).all() and torch.isfinite(A_ode64).all()):
        raise FloatingPointError(f"Non-finite ODE output on phase={phase}!")
    if int(antithetic_samples) == 2:
        F_m, A_m = af_model.sample_coupled_ode(
            F_0=F0, A_D_10=A_D_10, p_open_10=p_open_10, Z_cur=Z_cur, state_cond=st19, phase_bit=ph_val,
            lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=instr_valid,
            eps_F=-eps_F, eps_A=-eps_A, ode_grid=ode_grid, ode_solver=ode_solver,
            res_alpha=1.0, noise_scale_F=eff_ns_f, noise_scale_A=1.0, noise_scale_A_tensor=ns_a_t64,
        )
        if not (torch.isfinite(F_m).all() and torch.isfinite(A_m).all()):
            raise FloatingPointError(f"Non-finite antithetic (-eps) output on phase={phase}!")
        A_ode64 = 0.5 * (A_ode64 + A_m)
    if phase == 0 and int(A_ode64.shape[1]) == HORIZON:
        A_ode64 = A_ode64[:, :SUFFIX_LEN, :]

    if abs(float(res_alpha) - 1.0) > 1e-12:
        ad64 = A_D.to(torch.float64)
        A_end64 = ad64 + float(res_alpha) * (A_ode64 - ad64)
    else:
        A_end64 = A_ode64
    if not torch.isfinite(A_end64).all():
        raise FloatingPointError(f"Non-finite A_end64 on phase={phase}!")
    return A_end64.detach()


@torch.no_grad()
def build_c1_fp64_cache_ddp(
    *,
    cache_dir: Path,
    af_model: AFv8PairedBridgeFlowModel,
    dino: FrozenDINOv3FrontendV61,
    ttok: torch.nn.Module,
    store: CalvinV8TripleStore,
    wte_gpu: torch.Tensor,
    device: torch.device,
    rank: int,
    world_size: int,
    split: str,
    epochs: int,
    batch_size: int,
    ode_grid: Tuple[float, ...],
    ode_solver: str,
    res_alpha_p0: float,
    res_alpha_p5: float,
    noise_scale_f: float,
    noise_scale_a_p0: float,
    noise_scale_a_p5: float,
    p0_zero_noise: bool,
    refine_p0: bool,
    refine_p5: bool,
    antithetic_samples: int,
    base_seed: int,
    af_weights_sha256: str,
    af_cfg: Dict[str, Any],
    af_ode_contract: Dict[str, Any],
    frontend_manifest: Any,
) -> Path:
    if int(batch_size) < 1:
        raise ValueError(f"cache batch_size must be >= 1, got {batch_size!r}")
    if int(epochs) not in (1, 2):
        raise ValueError(f"C1 cache epochs must be in {{1, 2}}, got {epochs!r}")
    if rank == 0:
        cache_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    tr_indices, ho_indices = _canonical_split_indices(store, split)

    def _run_full_coverage_sharded(indices: np.ndarray, role: str, n_ep: int) -> Tuple[Path, Dict[str, Any]]:
        my_pos = np.arange(rank, len(indices), world_size, dtype=np.int64)
        shard_arr = np.empty((n_ep, len(my_pos), 2, 5, 6), dtype=np.float64)
        ep_stats_local = np.zeros((n_ep, 4), dtype=np.float64)
        fd = os.open(str(store.base.bin_path), os.O_RDONLY)
        try:
            t0 = time.time()
            for off in range(0, len(my_pos), batch_size):
                sub_pos = my_pos[off : off + batch_size]
                wids = indices[sub_pos]
                batch = store.assemble_batch(fd, wids, load_t10=False, load_uD=True)
                B = int(len(wids))
                st0_c = resize_224_bilinear_u8_to_f32(batch["t0_static_u8"].to(device, non_blocking=True))
                wr0_c = resize_224_bilinear_u8_to_f32(batch["t0_wrist_u8"].to(device, non_blocking=True))
                st5_c = resize_224_bilinear_u8_to_f32(batch["t5_static_u8"].to(device, non_blocking=True))
                wr5_c = resize_224_bilinear_u8_to_f32(batch["t5_wrist_u8"].to(device, non_blocking=True))
                h_c = dino.encode_l12_batch(torch.cat([st0_c, wr0_c, st5_c, wr5_c], dim=0))
                z0_c = torch.cat([h_c[0 * B : 1 * B], h_c[1 * B : 2 * B]], dim=1).contiguous()
                z5_c = torch.cat([h_c[2 * B : 3 * B], h_c[3 * B : 4 * B]], dim=1).contiguous()

                instr_ids = batch["instr_ids"].to(device, non_blocking=True)
                instr_valid = batch["instr_valid"].to(device, non_blocking=True)
                ids_safe = torch.where(instr_valid, instr_ids, torch.zeros_like(instr_ids))
                wte = torch.where(instr_valid.unsqueeze(-1), F.embedding(ids_safe, wte_gpu), torch.zeros((B, instr_ids.shape[1], wte_gpu.shape[1]), device=device))
                lkv_pair = af_model.encode_lang_kv_pair(wte, instr_valid)

                F0_intent = None
                if af_model.cfg.route_mode == "route1_delta":
                    F0_intent = z0_c + (ttok.lift_from_u(batch["u_D"].to(device, non_blocking=True)) - ttok.lift_from_hard_vq(batch["cur_vq"].to(device, non_blocking=True)))
                elif af_model.cfg.route_mode == "route1_ttok":
                    F0_intent = ttok.lift_from_u(batch["u_D"].to(device, non_blocking=True))

                _af_unclipped = (str(getattr(af_model.cfg, "action_target_mode", "aff6_clipped")) == "aff6_unclipped")
                if _af_unclipped:
                    from actionsketch.schema import compute_aff6_phys_bounds_fp64
                    _lo6, _hi6 = compute_aff6_phys_bounds_fp64(store.q01_6, store.q99_6)
                    _lo6_t = torch.from_numpy(_lo6).to(device=device, dtype=torch.float64).view(1, 1, 6)
                    _hi6_t = torch.from_numpy(_hi6).to(device=device, dtype=torch.float64).view(1, 1, 6)
                    a_star0 = batch["A_exec_phys_0"].to(device=device, dtype=torch.float64)
                    a_star5 = batch["A_exec_phys_5"].to(device=device, dtype=torch.float64)
                else:
                    a_star0 = batch["A_star_clip_0"].to(device=device, dtype=torch.float64)
                    a_star5 = batch["A_star_clip_5"].to(device=device, dtype=torch.float64)

                n_total_w = int(len(store.base.win_cache_row_idx))
                for ep_i in range(n_ep):
                    a0 = sample_frozen_af_phase_endpoints(
                        af_model, ttok, z0_clean=z0_c, z5_clean=z5_c, batch=batch, wte_clean=wte, instr_valid=instr_valid,
                        phase=0, epoch=ep_i, split_role=role, ode_grid=ode_grid, ode_solver=ode_solver,
                        res_alpha=res_alpha_p0, noise_scale_f=noise_scale_f, noise_scale_a=noise_scale_a_p0,
                        p0_zero_noise=p0_zero_noise, refine_this_phase=refine_p0, antithetic_samples=antithetic_samples,
                        device=device, base_seed=base_seed, n_total_windows=n_total_w, precomputed_lang_kv=lkv_pair, precomputed_F0_intent=F0_intent,
                    )
                    a5 = sample_frozen_af_phase_endpoints(
                        af_model, ttok, z0_clean=z0_c, z5_clean=z5_c, batch=batch, wte_clean=wte, instr_valid=instr_valid,
                        phase=5, epoch=ep_i, split_role=role, ode_grid=ode_grid, ode_solver=ode_solver,
                        res_alpha=res_alpha_p5, noise_scale_f=noise_scale_f, noise_scale_a=noise_scale_a_p5,
                        p0_zero_noise=False, refine_this_phase=refine_p5, antithetic_samples=antithetic_samples,
                        device=device, base_seed=base_seed, n_total_windows=n_total_w, precomputed_lang_kv=lkv_pair, precomputed_F0_intent=F0_intent,
                    )
                    shard_arr[ep_i, off : off + B, 0] = a0.cpu().numpy()
                    shard_arr[ep_i, off : off + B, 1] = a5.cpu().numpy()
                    a0_c = torch.clamp(a0, min=_lo6_t, max=_hi6_t) if _af_unclipped else a0.clamp(-1.0, 1.0)
                    a5_c = torch.clamp(a5, min=_lo6_t, max=_hi6_t) if _af_unclipped else a5.clamp(-1.0, 1.0)
                    ep_stats_local[ep_i, 0] += float((a0_c - a_star0).abs().sum().item())
                    ep_stats_local[ep_i, 1] += float(a0.numel())
                    ep_stats_local[ep_i, 2] += float((a5_c - a_star5).abs().sum().item())
                    ep_stats_local[ep_i, 3] += float(a5.numel())
                if rank == 0 and ((off // batch_size) % 200 == 0):
                    el = time.time() - t0
                    print(f"[C1 BUILD {role}] {min(off+B, len(my_pos))}/{len(my_pos)} rank0 windows ({el/60:.1f}m)", flush=True)
        finally:
            os.close(fd)

        part_p = cache_dir / f".part_{role}_rank{rank}.npy"
        _atomic_save_npy(part_p, shard_arr)
        stats_t = torch.from_numpy(ep_stats_local).to(device=device, dtype=torch.float64)
        dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
        dist.barrier()

        final_p = cache_dir / f"{role}_A_end64.npy"

        def _merge_on_rank0() -> str:
            full_arr = np.empty((n_ep, len(indices), 2, 5, 6), dtype=np.float64)
            filled = np.zeros((len(indices),), dtype=np.bool_)
            for r in range(world_size):
                rp = cache_dir / f".part_{role}_rank{r}.npy"
                r_pos = np.arange(r, len(indices), world_size, dtype=np.int64)
                r_arr = np.load(str(rp))
                if r_arr.shape != (n_ep, len(r_pos), 2, 5, 6) or r_arr.dtype != np.float64:
                    raise RuntimeError(f"Shape/dtype mismatch rank {r}: {r_arr.shape} {r_arr.dtype}")
                if filled[r_pos].any():
                    raise RuntimeError(f"Duplicate window fill on {role} rank {r}!")
                full_arr[:, r_pos] = r_arr
                filled[r_pos] = True
                rp.unlink()
            if not bool(filled.all()):
                raise RuntimeError(f"Missing windows on {role}: {int((~filled).sum())}")
            if not np.isfinite(full_arr).all():
                raise FloatingPointError(f"Non-finite values in {role}_A_end64!")
            digest = _atomic_save_npy(final_p, full_arr, hash_output=True)
            _atomic_save_npy(cache_dir / f"{role}_window_indices.npy", indices)
            return digest

        file_sha = _run_rank0_synchronized(rank, device, _merge_on_rank0, f"c1_merge_{role}") or ""
        dist.barrier()
        ep_cpu = stats_t.cpu().numpy()
        per_epoch: List[Dict[str, float]] = []
        tot_p0_s = 0.0
        tot_p0_c = 0.0
        tot_p5_s = 0.0
        tot_p5_c = 0.0
        expected_cnt = float(len(indices) * 5 * 6)
        for ep_i in range(n_ep):
            s0, c0, s5, c5 = [float(x) for x in ep_cpu[ep_i]]
            if int(round(c0)) != int(expected_cnt) or int(round(c5)) != int(expected_cnt):
                raise RuntimeError(f"C1 {role} ep={ep_i} count mismatch ({c0}, {c5}) != {expected_cnt}!")
            tot_p0_s += s0; tot_p0_c += c0; tot_p5_s += s5; tot_p5_c += c5
            per_epoch.append({
                "mae_p0_sum": s0, "cnt_p0": int(round(c0)), "mae_p0_exact": s0 / c0,
                "mae_p5_sum": s5, "cnt_p5": int(round(c5)), "mae_p5_exact": s5 / c5,
            })
        return final_p, {
            "mae_p0_exact": float(tot_p0_s / tot_p0_c),
            "mae_p5_exact": float(tot_p5_s / tot_p5_c),
            "n_windows": int(len(indices)),
            "n_epochs": int(n_ep),
            "per_epoch": per_epoch,
            "file_sha256": file_sha,
        }

    tr_p, tr_stats = _run_full_coverage_sharded(tr_indices, "train", int(epochs))
    ho_p, ho_stats = _run_full_coverage_sharded(ho_indices, "holdout", 1)

    def _write_manifest_on_rank0() -> None:
        r0 = ho_stats["mae_p0_exact"] / max(1e-12, tr_stats["mae_p0_exact"])
        r5 = ho_stats["mae_p5_exact"] / max(1e-12, tr_stats["mae_p5_exact"])
        manifest = {
            "cache_schema": C1_CACHE_SCHEMA_V2,
            "schema_sha256": SCHEMA_SHA256_V8,
            "af_weights_sha256": af_weights_sha256,
            "af_cfg": af_cfg,
            "af_ode_contract": af_ode_contract,
            "frontend_manifest": frontend_manifest,
            "store_inputs_fingerprint": _compute_store_inputs_fingerprint(store, include_uD_full_sha=True),
            "split": split,
            "epochs": int(epochs),
            "base_seed": int(base_seed),
            "train_stats": tr_stats,
            "holdout_stats": ho_stats,
            "stacking_ratio_p0_exact": float(r0),
            "stacking_ratio_p5_exact": float(r5),
            "train_file": tr_p.name,
            "holdout_file": ho_p.name,
            "train_a_end64_sha256": str(tr_stats["file_sha256"]),
            "holdout_a_end64_sha256": str(ho_stats["file_sha256"]),
            "train_indices_sha256": hashlib.sha256(np.ascontiguousarray(tr_indices, dtype=np.int64).tobytes()).hexdigest(),
            "holdout_indices_sha256": hashlib.sha256(np.ascontiguousarray(ho_indices, dtype=np.int64).tobytes()).hexdigest(),
        }
        tmp_man = cache_dir / "c1_manifest.json.tmp"
        tmp_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(str(tmp_man), str(cache_dir / "c1_manifest.json"))
        print(
            f"[C1 CACHE READY] {cache_dir} | R0={r0:.5f} R5={r5:.5f} "
            f"(tr_mae={tr_stats['mae_p0_exact']:.6f}/{tr_stats['mae_p5_exact']:.6f} "
            f"ho_mae={ho_stats['mae_p0_exact']:.6f}/{ho_stats['mae_p5_exact']:.6f})",
            flush=True,
        )

    _run_rank0_synchronized(rank, device, _write_manifest_on_rank0, "c1_manifest_write")
    dist.barrier()
    return cache_dir


def validate_and_load_c1_cache(
    *,
    cache_dir: Path,
    store: CalvinV8TripleStore,
    split: str,
    requested_epochs: int,
    base_seed: int,
    af_weights_sha256: str,
    af_cfg: Dict[str, Any],
    af_ode_contract: Dict[str, Any],
    frontend_manifest: Any,
    verify_payload_hashes: bool = True,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, float, float]:
    man_p = cache_dir / "c1_manifest.json"
    if not man_p.is_file():
        raise FileNotFoundError(f"Missing C1 manifest at {man_p}!")
    c1_man = json.loads(man_p.read_text(encoding="utf-8"))
    if c1_man.get("cache_schema") != C1_CACHE_SCHEMA_V2:
        raise ValueError(f"cache_schema={c1_man.get('cache_schema')!r} != {C1_CACHE_SCHEMA_V2!r}!")
    if c1_man.get("schema_sha256") != SCHEMA_SHA256_V8:
        raise ValueError("C1 cache schema_sha256 mismatch!")
    if c1_man.get("af_weights_sha256") != af_weights_sha256:
        raise ValueError("C1 cache af_weights_sha256 mismatch!")
    af_cfg_norm = json.loads(json.dumps(af_cfg, sort_keys=True))
    fm_norm = json.loads(json.dumps(frontend_manifest, sort_keys=True))
    if c1_man.get("af_cfg") != af_cfg_norm:
        raise ValueError("C1 cache af_cfg mismatch (e.g. route_mode/sigma_f changed)!")
    if c1_man.get("af_ode_contract") != af_ode_contract:
        raise ValueError("C1 cache af_ode_contract mismatch!")
    if c1_man.get("frontend_manifest") != fm_norm:
        raise ValueError("C1 cache frontend_manifest mismatch!")
    exp_store_fp = _compute_store_inputs_fingerprint(store, include_uD_full_sha=bool(verify_payload_hashes))
    man_store_fp = c1_man.get("store_inputs_fingerprint")
    if not isinstance(man_store_fp, dict):
        raise ValueError("C1 manifest missing store_inputs_fingerprint!")
    if verify_payload_hashes:
        if man_store_fp != exp_store_fp:
            raise ValueError("C1 cache store_inputs_fingerprint mismatch (Planner ref / full u_D changed)!")
    else:
        man_store_fp_light = {k: v for k, v in man_store_fp.items() if k != "u_D_full_sha256"}
        if man_store_fp_light != exp_store_fp:
            raise ValueError("C1 cache store_inputs_fingerprint mismatch (light check)!")
    if c1_man.get("split") != split:
        raise ValueError(f"C1 cache split={c1_man.get('split')!r} != {split!r}!")
    cached_epochs = int(c1_man.get("epochs", 0))
    if cached_epochs < int(requested_epochs) or cached_epochs not in (1, 2):
        raise ValueError(f"C1 cache epochs={cached_epochs} invalid for requested_epochs={requested_epochs}!")
    if int(c1_man.get("base_seed", -1)) != int(base_seed):
        raise ValueError(f"C1 cache base_seed={c1_man.get('base_seed')} != {base_seed}!")

    exp_tr, exp_ho = _canonical_split_indices(store, split)
    exp_tr_sha = hashlib.sha256(np.ascontiguousarray(exp_tr, dtype=np.int64).tobytes()).hexdigest()
    exp_ho_sha = hashlib.sha256(np.ascontiguousarray(exp_ho, dtype=np.int64).tobytes()).hexdigest()
    if c1_man.get("train_indices_sha256") != exp_tr_sha or c1_man.get("holdout_indices_sha256") != exp_ho_sha:
        raise ValueError("C1 manifest indices SHA256 does not match canonical split!")

    tr_fname = c1_man.get("train_file")
    ho_fname = c1_man.get("holdout_file")
    if (not isinstance(tr_fname, str)) or (not tr_fname) or Path(tr_fname).name != tr_fname:
        raise ValueError(f"Missing or invalid manifest train_file={tr_fname!r}!")
    if (not isinstance(ho_fname, str)) or (not ho_fname) or Path(ho_fname).name != ho_fname:
        raise ValueError(f"Missing or invalid manifest holdout_file={ho_fname!r}!")

    cache_dir_res = cache_dir.resolve()
    tr_idx_p = cache_dir / "train_window_indices.npy"
    ho_idx_p = cache_dir / "holdout_window_indices.npy"
    tr_arr_p = cache_dir / tr_fname
    ho_arr_p = cache_dir / ho_fname
    for p_req in (tr_idx_p, ho_idx_p, tr_arr_p, ho_arr_p):
        if p_req.is_symlink():
            raise ValueError(f"Symlink forbidden for C1 cache artifact {p_req}!")
        if not p_req.is_file():
            raise FileNotFoundError(f"Missing C1 cache artifact {p_req}!")
        if p_req.resolve().parent != cache_dir_res:
            raise ValueError(f"C1 cache artifact {p_req} resolves outside {cache_dir_res}!")

    tr_win_idx = np.load(str(tr_idx_p))
    ho_win_idx = np.load(str(ho_idx_p))
    if tr_win_idx.dtype != np.int64 or tr_win_idx.ndim != 1 or (not np.array_equal(tr_win_idx, exp_tr)):
        raise ValueError("train_window_indices.npy does not match canonical split!")
    if ho_win_idx.dtype != np.int64 or ho_win_idx.ndim != 1 or (not np.array_equal(ho_win_idx, exp_ho)):
        raise ValueError("holdout_window_indices.npy does not match canonical holdout!")

    from actionsketch.ckpt_io import is_sha256_digest

    tr_mm = np.load(str(tr_arr_p), mmap_mode="r")
    ho_mm = np.load(str(ho_arr_p), mmap_mode="r")
    if tr_mm.shape != (cached_epochs, len(exp_tr), 2, 5, 6) or tr_mm.dtype != np.float64:
        raise ValueError(f"Invalid train_A_end64 shape/dtype: {tr_mm.shape} {tr_mm.dtype}")
    if ho_mm.shape != (1, len(exp_ho), 2, 5, 6) or ho_mm.dtype != np.float64:
        raise ValueError(f"Invalid holdout_A_end64 shape/dtype: {ho_mm.shape} {ho_mm.dtype}")

    for path, array, key in ((tr_arr_p, tr_mm, "train"), (ho_arr_p, ho_mm, "holdout")):
        if path.stat().st_size != array.offset + array.nbytes:
            raise ValueError(f"C1 payload size mismatch: {path}")
        if not is_sha256_digest(c1_man.get(f"{key}_a_end64_sha256")):
            raise ValueError(f"Invalid C1 digest: {path}")

    tr_st = c1_man.get("train_stats")
    ho_st = c1_man.get("holdout_stats")
    if not isinstance(tr_st, dict) or not isinstance(ho_st, dict):
        raise ValueError("Missing train_stats or holdout_stats in C1 manifest!")
    tr_per_ep = tr_st.get("per_epoch")
    ho_per_ep = ho_st.get("per_epoch")
    if (not isinstance(tr_per_ep, list)) or len(tr_per_ep) != cached_epochs:
        raise ValueError("C1 manifest train_stats.per_epoch length mismatch!")
    if (not isinstance(ho_per_ep, list)) or len(ho_per_ep) != 1:
        raise ValueError("C1 manifest holdout_stats.per_epoch length mismatch!")

    def _req_finite_float(d: Dict[str, Any], k: str, label: str) -> float:
        if k not in d or isinstance(d[k], bool):
            raise ValueError(f"Missing or bool field {label}.{k}!")
        v = float(d[k])
        if not math.isfinite(v):
            raise ValueError(f"Non-finite field {label}.{k}={d[k]!r}!")
        return v

    def _check_per_ep(per_ep_list: List[Dict[str, Any]], n_win: int, label: str) -> Tuple[float, float]:
        exp_ep_cnt_i = int(n_win * 5 * 6)
        tot_s0 = tot_c0 = tot_s5 = tot_c5 = 0.0
        for idx_e, rec in enumerate(per_ep_list):
            if not isinstance(rec, dict):
                raise ValueError(f"Invalid {label} per_epoch[{idx_e}]!")
            s0 = _req_finite_float(rec, "mae_p0_sum", f"{label}[{idx_e}]")
            m0 = _req_finite_float(rec, "mae_p0_exact", f"{label}[{idx_e}]")
            s5 = _req_finite_float(rec, "mae_p5_sum", f"{label}[{idx_e}]")
            m5 = _req_finite_float(rec, "mae_p5_exact", f"{label}[{idx_e}]")
            raw_c0 = rec.get("cnt_p0")
            raw_c5 = rec.get("cnt_p5")
            if type(raw_c0) is not int or type(raw_c5) is not int or raw_c0 != exp_ep_cnt_i or raw_c5 != exp_ep_cnt_i:
                raise ValueError(f"{label} ep={idx_e} exact int count ({raw_c0!r},{raw_c5!r}) != {exp_ep_cnt_i!r}!")
            c0 = float(raw_c0)
            c5 = float(raw_c5)
            if s0 <= 0.0 or s5 <= 0.0 or abs(s0 / c0 - m0) > 1e-12 or abs(s5 / c5 - m5) > 1e-12:
                raise ValueError(f"{label} ep={idx_e} sum/cnt != mae_exact!")
            tot_s0 += s0; tot_c0 += c0; tot_s5 += s5; tot_c5 += c5
        return tot_s0 / tot_c0, tot_s5 / tot_c5

    tr_all_p0, tr_all_p5 = _check_per_ep(tr_per_ep, len(exp_tr), "train")
    ho_mae_p0, ho_mae_p5 = _check_per_ep(ho_per_ep, len(exp_ho), "holdout")
    tr_man_p0 = _req_finite_float(tr_st, "mae_p0_exact", "train_stats")
    tr_man_p5 = _req_finite_float(tr_st, "mae_p5_exact", "train_stats")
    ho_man_p0 = _req_finite_float(ho_st, "mae_p0_exact", "holdout_stats")
    ho_man_p5 = _req_finite_float(ho_st, "mae_p5_exact", "holdout_stats")
    man_r0 = _req_finite_float(c1_man, "stacking_ratio_p0_exact", "c1_manifest")
    man_r5 = _req_finite_float(c1_man, "stacking_ratio_p5_exact", "c1_manifest")
    if abs(tr_all_p0 - tr_man_p0) > 1e-12 or abs(tr_all_p5 - tr_man_p5) > 1e-12:
        raise ValueError("train_stats.mae_*_exact disagrees with per_epoch sums!")
    if abs(ho_mae_p0 - ho_man_p0) > 1e-12 or abs(ho_mae_p5 - ho_man_p5) > 1e-12:
        raise ValueError("holdout_stats.mae_*_exact disagrees with per_epoch sums!")
    if abs(man_r0 - (ho_mae_p0 / tr_all_p0)) > 1e-12 or abs(man_r5 - (ho_mae_p5 / tr_all_p5)) > 1e-12:
        raise ValueError("manifest stacking_ratio_*_exact disagrees with stats!")

    tr_mae_p0, tr_mae_p5 = _check_per_ep(tr_per_ep[: int(requested_epochs)], len(exp_tr), "train_req")
    if verify_payload_hashes:
        exp_tr_fsha = c1_man.get("train_a_end64_sha256")
        exp_ho_fsha = c1_man.get("holdout_a_end64_sha256")
        if (not isinstance(exp_tr_fsha, str)) or (not exp_tr_fsha) or _sha256_file_stream(tr_arr_p) != exp_tr_fsha:
            raise ValueError("train_A_end64.npy SHA256 mismatch!")
        if (not isinstance(exp_ho_fsha, str)) or (not exp_ho_fsha) or _sha256_file_stream(ho_arr_p) != exp_ho_fsha:
            raise ValueError("holdout_A_end64.npy SHA256 mismatch!")
        for ep_i in range(int(requested_epochs)):
            for off in range(0, len(exp_tr), 65536):
                if not np.isfinite(tr_mm[ep_i, off : off + 65536]).all():
                    raise FloatingPointError(f"Non-finite entry in train_A_end64 ep={ep_i}!")
        if not np.isfinite(ho_mm).all():
            raise FloatingPointError("Non-finite entry in holdout_A_end64!")
        _c1_tmode = str(af_cfg_norm.get("action_target_mode", "aff6_clipped"))
        recomp_tr = _verify_c1_mae_against_store_if_available(store, exp_tr, tr_mm, tr_per_ep, int(requested_epochs), "train", action_target_mode=_c1_tmode)
        recomp_ho = _verify_c1_mae_against_store_if_available(store, exp_ho, ho_mm, ho_per_ep, 1, "holdout", action_target_mode=_c1_tmode)
        if recomp_tr is not None:
            tr_mae_p0, tr_mae_p5 = recomp_tr
        if recomp_ho is not None:
            ho_mae_p0, ho_mae_p5 = recomp_ho

    if not all(math.isfinite(x) and x > 0.0 for x in (tr_mae_p0, tr_mae_p5, ho_mae_p0, ho_mae_p5)):
        raise ValueError(f"Invalid C1 MAE stats: tr=({tr_mae_p0},{tr_mae_p5}) ho=({ho_mae_p0},{ho_mae_p5})!")
    ratio_p0 = ho_mae_p0 / tr_mae_p0
    ratio_p5 = ho_mae_p5 / tr_mae_p5

    n_total_w = int(len(store.base.win_cache_row_idx))
    tr_pos_lut = np.full((n_total_w,), -1, dtype=np.int64)
    tr_pos_lut[tr_win_idx] = np.arange(len(tr_win_idx), dtype=np.int64)
    return c1_man, tr_pos_lut, tr_win_idx, ho_win_idx, ratio_p0, ratio_p5


@torch.no_grad()
def evaluate_dual_phase_holdout_v2(
    g_models_by_tag: Dict[str, AFv8GripperRefiner],
    dino: FrozenDINOv3FrontendV61,
    store: CalvinV8TripleStore,
    wte_gpu: torch.Tensor,
    device: torch.device,
    *,
    ho_a_end64: np.ndarray,
    ho_win_indices: np.ndarray,
    batch_size: int = 32,
    dp_margin: float = 0.5,
    tau_g: float = 4.0,
    eval_alpha_p0: Optional[float] = None,
    eval_alpha_p5: Optional[float] = None,
) -> Dict[str, Any]:
    enforce_no_tf32_strict()
    if int(batch_size) < 1:
        raise ValueError(f"holdout batch_size must be >= 1, got {batch_size!r}")
    if (not math.isfinite(float(dp_margin))) or float(dp_margin) < 0.0 or (not math.isfinite(float(tau_g))) or float(tau_g) <= 0.0:
        raise ValueError(f"Invalid holdout DP params dp_margin={dp_margin!r}, tau_g={tau_g!r}!")
    ho_win_arr = np.asarray(ho_win_indices, dtype=np.int64)
    if ho_win_arr.ndim != 1 or len(ho_win_arr) == 0:
        raise ValueError("Empty or non-1D holdout window index array!")
    if len(np.unique(ho_win_arr)) != len(ho_win_arr):
        raise ValueError("Duplicate window indices in holdout array!")
    if ho_a_end64.shape != (1, len(ho_win_arr), 2, 5, 6) or ho_a_end64.dtype != np.float64 or (not np.isfinite(ho_a_end64).all()):
        raise ValueError(f"Invalid ho_a_end64 shape/dtype/finiteness: {ho_a_end64.shape} {ho_a_end64.dtype}")

    for gm in g_models_by_tag.values():
        gm.eval()

    acc: Dict[str, Dict[str, Any]] = {
        tag: {
            "bce_p0_sum": 0.0, "bce_p5_sum": 0.0, "slots_p0": 0, "slots_p5": 0,
            "fixed_p0": 0, "broken_p0": 0, "fixed_p5": 0, "broken_p5": 0,
            "anc_pos_fixed_p0": 0, "anc_pos_broken_p0": 0, "anc_pos_fixed_p5": 0, "anc_pos_broken_p5": 0,
            "anc_neg_fixed_p0": 0, "anc_neg_broken_p0": 0, "anc_neg_fixed_p5": 0, "anc_neg_broken_p5": 0,
            "n_highconf_violations": 0, "dp_infeasible": 0, "n_b1_infeasible": 0, "n_forced_projection": 0,
        }
        for tag in g_models_by_tag
    }
    dp_only_acc = {
        "fixed_p0": 0, "broken_p0": 0, "fixed_p5": 0, "broken_p5": 0,
        "anc_pos_fixed_p0": 0, "anc_pos_broken_p0": 0, "anc_pos_fixed_p5": 0, "anc_pos_broken_p5": 0,
        "anc_neg_fixed_p0": 0, "anc_neg_broken_p0": 0, "anc_neg_fixed_p5": 0, "anc_neg_broken_p5": 0,
        "n_b1_infeasible": 0, "n_forced_projection": 0,
    }
    seen_wids = set()
    fd = os.open(str(store.base.bin_path), os.O_RDONLY)
    try:
        for off in range(0, len(ho_win_arr), batch_size):
            wids = ho_win_arr[off : off + batch_size]
            for wi in wids.tolist():
                wi_i = int(wi)
                if wi_i in seen_wids:
                    raise AssertionError(f"Duplicate evaluated holdout window_idx={wi_i}!")
                seen_wids.add(wi_i)
            batch = store.assemble_batch(fd, wids, load_t10=False, load_uD=False)
            B = int(len(wids))
            st0 = resize_224_bilinear_u8_to_f32(batch["t0_static_u8"].to(device))
            wr0 = resize_224_bilinear_u8_to_f32(batch["t0_wrist_u8"].to(device))
            st5 = resize_224_bilinear_u8_to_f32(batch["t5_static_u8"].to(device))
            wr5 = resize_224_bilinear_u8_to_f32(batch["t5_wrist_u8"].to(device))
            h = dino.encode_l12_batch(torch.cat([st0, wr0, st5, wr5], dim=0))
            z0 = torch.cat([h[0 * B : 1 * B], h[1 * B : 2 * B]], dim=1).contiguous()
            z5 = torch.cat([h[2 * B : 3 * B], h[3 * B : 4 * B]], dim=1).contiguous()

            instr_ids = batch["instr_ids"].to(device)
            instr_valid = batch["instr_valid"].to(device)
            ids_safe = torch.where(instr_valid, instr_ids, torch.zeros_like(instr_ids))
            wte = torch.where(instr_valid.unsqueeze(-1), F.embedding(ids_safe, wte_gpu), torch.zeros((B, instr_ids.shape[1], wte_gpu.shape[1]), device=device))

            ad0_64 = batch["A_D_0"].to(device=device, dtype=torch.float64)
            ad5_64 = batch["A_D_5"].to(device=device, dtype=torch.float64)
            ae0_64 = torch.from_numpy(ho_a_end64[0, off : off + B, 0].copy()).to(device=device, dtype=torch.float64)
            ae5_64 = torch.from_numpy(ho_a_end64[0, off : off + B, 1].copy()).to(device=device, dtype=torch.float64)
            if eval_alpha_p0 is not None:
                ae0_64 = ad0_64 + float(eval_alpha_p0) * (ae0_64 - ad0_64)
            if eval_alpha_p5 is not None:
                ae5_64 = ad5_64 + float(eval_alpha_p5) * (ae5_64 - ad5_64)
            gd0 = batch["g_D_0"].to(device)
            gd5 = batch["g_D_5"].to(device)
            gs0 = batch["g_star_0"].to(device)
            gs5 = batch["g_star_5"].to(device)
            y0 = (gs0 > 0.0).to(torch.float32)
            y5 = (gs5 > 0.0).to(torch.float32)

            pos_anc = torch.ones((B,), device=device, dtype=torch.float32)
            neg_anc = -torch.ones((B,), device=device, dtype=torch.float32)
            ell0_ref = compute_ell_g_prior_from_p_open_fp64(batch["p_open_0"].to(device))
            ell5_ref = compute_ell_g_prior_from_p_open_fp64(batch["p_open_5"].to(device))
            d0_u, dst0 = decode_grip5_anchored_fp64(ell0_ref, ell0_ref, gd0, None, mode="dp", margin_m=dp_margin, tau_g=tau_g, bound_c=4.0)
            d5_u, dst5 = decode_grip5_anchored_fp64(ell5_ref, ell5_ref, gd5, d0_u[:, 4], mode="dp", margin_m=dp_margin, tau_g=tau_g, bound_c=4.0)
            dp_only_acc["fixed_p0"] += int(((gd0 != gs0) & (d0_u == gs0)).sum().item())
            dp_only_acc["broken_p0"] += int(((gd0 == gs0) & (d0_u != gs0)).sum().item())
            dp_only_acc["fixed_p5"] += int(((gd5 != gs5) & (d5_u == gs5)).sum().item())
            dp_only_acc["broken_p5"] += int(((gd5 == gs5) & (d5_u != gs5)).sum().item())
            dp_only_acc["n_b1_infeasible"] += int(dst0["n_b1_infeasible"]) + int(dst5["n_b1_infeasible"])
            dp_only_acc["n_forced_projection"] += int(dst0["n_forced_projection"]) + int(dst5["n_forced_projection"])
            for pfx, h_prev in (("anc_pos", pos_anc), ("anc_neg", neg_anc)):
                d0_a, _ = decode_grip5_anchored_fp64(ell0_ref, ell0_ref, gd0, h_prev, mode="dp", margin_m=dp_margin, tau_g=tau_g, bound_c=4.0)
                d5_a, _ = decode_grip5_anchored_fp64(ell5_ref, ell5_ref, gd5, d0_a[:, 4], mode="dp", margin_m=dp_margin, tau_g=tau_g, bound_c=4.0)
                dp_only_acc[f"{pfx}_fixed_p0"] += int(((gd0 != gs0) & (d0_a == gs0)).sum().item())
                dp_only_acc[f"{pfx}_broken_p0"] += int(((gd0 == gs0) & (d0_a != gs0)).sum().item())
                dp_only_acc[f"{pfx}_fixed_p5"] += int(((gd5 != gs5) & (d5_a == gs5)).sum().item())
                dp_only_acc[f"{pfx}_broken_p5"] += int(((gd5 == gs5) & (d5_a != gs5)).sum().item())

            of0, wv0 = extract_open_frac_fp64_to_fp32(batch["state7_t0_f64"].to(device), batch["state7_t0_valid"].to(device))
            of5, wv5 = extract_open_frac_fp64_to_fp32(batch["state7_t5_f64"].to(device), batch["state7_t5_valid"].to(device))
            for tag, gm in g_models_by_tag.items():
                ell0 = compute_ell_g_prior_from_p_open_fp64(batch["p_open_0"].to(device), prior_eps=gm.cfg.prior_eps, prior_clip=gm.cfg.prior_clip)
                ell5 = compute_ell_g_prior_from_p_open_fp64(batch["p_open_5"].to(device), prior_eps=gm.cfg.prior_eps, prior_clip=gm.cfg.prior_clip)
                lkv = gm.encode_lang_kv(wte, instr_valid)
                zg0, _ = gm(
                    Z_5=z0, instr_wte=None, instr_valid=instr_valid,
                    A_in_f32=ae0_64.float(), A_res_f32=(ae0_64 - ad0_64).float(),
                    ell_D_64=ell0, lang_kv=lkv, phase_bit=0.0,
                    open_frac_cur=of0, width_valid_cur=wv0,
                )
                zg5, _ = gm(
                    Z_5=z5, instr_wte=None, instr_valid=instr_valid,
                    A_in_f32=ae5_64.float(), A_res_f32=(ae5_64 - ad5_64).float(),
                    ell_D_64=ell5, lang_kv=lkv, phase_bit=1.0,
                    open_frac_cur=of5, width_valid_cur=wv5,
                )

                g0_pred, st0_d = decode_grip5_anchored_fp64(zg0, ell0, gd0, None, mode="dp", margin_m=dp_margin, tau_g=tau_g, bound_c=gm.cfg.bound_c)
                g5_pred, st5_d = decode_grip5_anchored_fp64(zg5, ell5, gd5, g0_pred[:, 4], mode="dp", margin_m=dp_margin, tau_g=tau_g, bound_c=gm.cfg.bound_c)

                a = acc[tag]
                a["bce_p0_sum"] += float(F.binary_cross_entropy_with_logits(zg0.float(), y0, reduction="sum").item())
                a["bce_p5_sum"] += float(F.binary_cross_entropy_with_logits(zg5.float(), y5, reduction="sum").item())
                a["slots_p0"] += int(y0.numel())
                a["slots_p5"] += int(y5.numel())
                a["fixed_p0"] += int(((gd0 != gs0) & (g0_pred == gs0)).sum().item())
                a["broken_p0"] += int(((gd0 == gs0) & (g0_pred != gs0)).sum().item())
                a["fixed_p5"] += int(((gd5 != gs5) & (g5_pred == gs5)).sum().item())
                a["broken_p5"] += int(((gd5 == gs5) & (g5_pred != gs5)).sum().item())
                for k in ("n_highconf_violations", "dp_infeasible", "n_b1_infeasible", "n_forced_projection"):
                    a[k] += int(st0_d[k]) + int(st5_d[k])
                for pfx, h_prev in (("anc_pos", pos_anc), ("anc_neg", neg_anc)):
                    g0_a, _ = decode_grip5_anchored_fp64(zg0, ell0, gd0, h_prev, mode="dp", margin_m=dp_margin, tau_g=tau_g, bound_c=gm.cfg.bound_c)
                    g5_a, _ = decode_grip5_anchored_fp64(zg5, ell5, gd5, g0_a[:, 4], mode="dp", margin_m=dp_margin, tau_g=tau_g, bound_c=gm.cfg.bound_c)
                    a[f"{pfx}_fixed_p0"] += int(((gd0 != gs0) & (g0_a == gs0)).sum().item())
                    a[f"{pfx}_broken_p0"] += int(((gd0 == gs0) & (g0_a != gs0)).sum().item())
                    a[f"{pfx}_fixed_p5"] += int(((gd5 != gs5) & (g5_a == gs5)).sum().item())
                    a[f"{pfx}_broken_p5"] += int(((gd5 == gs5) & (g5_a != gs5)).sum().item())
    finally:
        os.close(fd)

    n_seen = len(seen_wids)
    expected_set = {int(x) for x in ho_win_arr.tolist()}
    if n_seen != len(expected_set) or seen_wids != expected_set:
        raise AssertionError(
            f"Evaluated diagnostic set (n={n_seen}) does not match expected {len(expected_set)}-window set!"
        )

    decode_key = _format_dp_decode_key(dp_margin, tau_g)
    out_ckpts: Dict[str, Any] = {}
    for tag, a in acc.items():
        if a["slots_p0"] != 5 * n_seen or a["slots_p5"] != 5 * n_seen:
            raise AssertionError(f"Slot count mismatch for {tag}: ({a['slots_p0']}, {a['slots_p5']}) vs {5 * n_seen}")
        bce0 = a["bce_p0_sum"] / float(a["slots_p0"])
        bce5 = a["bce_p5_sum"] / float(a["slots_p5"])
        out_ckpts[tag] = {
            decode_key: {
                "dp_margin": float(dp_margin),
                "tau_g": float(tau_g),
                "fixed_p0": a["fixed_p0"], "broken_p0": a["broken_p0"], "net_fixes_p0": a["fixed_p0"] - a["broken_p0"],
                "fixed_p5": a["fixed_p5"], "broken_p5": a["broken_p5"], "net_fixes_p5": a["fixed_p5"] - a["broken_p5"],
                "fixed_total": a["fixed_p0"] + a["fixed_p5"],
                "broken_total": a["broken_p0"] + a["broken_p5"],
                "net_fixes_total": (a["fixed_p0"] - a["broken_p0"]) + (a["fixed_p5"] - a["broken_p5"]),
                "bce_p0_exact": bce0,
                "bce_p5_exact": bce5,
                "bce_total_exact": 0.5 * (bce0 + bce5),
                "n_highconf_violations": a["n_highconf_violations"],
                "dp_infeasible": a["dp_infeasible"],
                "n_b1_infeasible": a["n_b1_infeasible"],
                "n_forced_projection": a["n_forced_projection"],
                "anchored_p0_pos1_net_fixes_total": (a["anc_pos_fixed_p0"] - a["anc_pos_broken_p0"]) + (a["anc_pos_fixed_p5"] - a["anc_pos_broken_p5"]),
                "anchored_p0_neg1_net_fixes_total": (a["anc_neg_fixed_p0"] - a["anc_neg_broken_p0"]) + (a["anc_neg_fixed_p5"] - a["anc_neg_broken_p5"]),
            }
        }
    dp_only_summary = {
        "net_fixes_p0": dp_only_acc["fixed_p0"] - dp_only_acc["broken_p0"],
        "net_fixes_p5": dp_only_acc["fixed_p5"] - dp_only_acc["broken_p5"],
        "net_fixes_total": (dp_only_acc["fixed_p0"] - dp_only_acc["broken_p0"]) + (dp_only_acc["fixed_p5"] - dp_only_acc["broken_p5"]),
        "anchored_p0_pos1_net_fixes_total": (dp_only_acc["anc_pos_fixed_p0"] - dp_only_acc["anc_pos_broken_p0"]) + (dp_only_acc["anc_pos_fixed_p5"] - dp_only_acc["anc_pos_broken_p5"]),
        "anchored_p0_neg1_net_fixes_total": (dp_only_acc["anc_neg_fixed_p0"] - dp_only_acc["anc_neg_broken_p0"]) + (dp_only_acc["anc_neg_fixed_p5"] - dp_only_acc["anc_neg_broken_p5"]),
        "n_b1_infeasible": dp_only_acc["n_b1_infeasible"],
        "n_forced_projection": dp_only_acc["n_forced_projection"],
    }
    is_pure_full = len(store.base.holdout_window_indices) == 0
    return {
        "eval_scope": "full_subset_diag" if is_pure_full else "full",
        "in_sample": bool(is_pure_full),
        "diag_seed": 202606 if is_pure_full else None,
        "diag_subset_windows": int(n_seen),
        "total_full_windows": int(store.base.n_total_windows),
        "fixed_decode_key": decode_key,
        "dp_margin": float(dp_margin),
        "tau_g": float(tau_g),
        "n_windows": int(n_seen),
        "expected_full_windows": int(len(expected_set)),
        "dp_only_baseline": dp_only_summary,
        "checkpoints": out_ckpts,
    }


@torch.no_grad()
def online_frozen_af_dual_phase_step(
    af_model: AFv8PairedBridgeFlowModel,
    ttok: torch.nn.Module,
    *,
    z0_a: torch.Tensor,
    z5_a: torch.Tensor,
    dy_s0: torch.Tensor,
    dx_s0: torch.Tensor,
    dy_w0: torch.Tensor,
    dx_w0: torch.Tensor,
    dy_s5: torch.Tensor,
    dx_s5: torch.Tensor,
    dy_w5: torch.Tensor,
    dx_w5: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    wte: torch.Tensor,
    instr_valid: torch.Tensor,
    ode_grid: Tuple[float, ...],
    ode_solver: str,
    noise_scale_f: float,
    ns_a_0_t64: torch.Tensor,
    ns_a_5_t64: torch.Tensor,
    refine_p0: bool,
    refine_p5: bool,
    antithetic_samples: int,
    rng_ode0: torch.Generator,
    rng_ode5: torch.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B = int(z0_a.shape[0])
    A_D_10 = batch["A_D_10"].to(device, non_blocking=True)
    p_open_10 = batch["p_open_10"].to(device, non_blocking=True)
    dual_h = bool(getattr(af_model.cfg, "dual_horizon_10_5", False))
    ad0_full = A_D_10 if dual_h else batch["A_D_0"].to(device, non_blocking=True)
    ad5 = batch["A_D_5"].to(device, non_blocking=True)

    if af_model.cfg.route_mode == "route2_z5":
        F0_p0 = z0_a
        F0_p5 = z5_a
    elif af_model.cfg.route_mode == "route1_ttok":
        F0_raw = ttok.lift_from_u(batch["u_D"].to(device, non_blocking=True))
        F0_p0 = warp_dino_grid_subpatch_fp32(F0_raw, dy_s0, dx_s0, dy_w0, dx_w0)
        F0_p5 = warp_dino_grid_subpatch_fp32(F0_raw, dy_s5, dx_s5, dy_w5, dx_w5)
    elif af_model.cfg.route_mode == "route1_delta":
        has_shift = (
            float(dy_s0.abs().max().item()) > 0.0
            or float(dx_s0.abs().max().item()) > 0.0
            or float(dy_w0.abs().max().item()) > 0.0
            or float(dx_w0.abs().max().item()) > 0.0
            or float(dy_s5.abs().max().item()) > 0.0
            or float(dx_s5.abs().max().item()) > 0.0
            or float(dy_w5.abs().max().item()) > 0.0
            or float(dx_w5.abs().max().item()) > 0.0
        )
        if has_shift:
            raise ValueError("U3-Online with route1_delta requires zero shift or route1_ttok/route2_z5!")
        F0_d = ttok.lift_from_u(batch["u_D"].to(device, non_blocking=True)) - ttok.lift_from_hard_vq(batch["cur_vq"].to(device, non_blocking=True))
        F0_p0 = z0_a + F0_d
        F0_p5 = z0_a + F0_d
    else:
        raise ValueError(f"Unknown route_mode={af_model.cfg.route_mode!r}")

    pe_f0 = build_batched_shifted_2d_pe_fp32(dy_s0, dx_s0, dy_w0, dx_w0, af_model.cfg.d_future, base_pe_zero=af_model.pe_future_zero)
    pe_f5 = build_batched_shifted_2d_pe_fp32(dy_s5, dx_s5, dy_w5, dx_w5, af_model.cfg.d_future, base_pe_zero=af_model.pe_future_zero)
    lkv_f, lkv_a = af_model.encode_lang_kv_pair(wte, instr_valid)

    if refine_p0:
        st19_0 = encode_state19_fp64_to_fp32(
            state7_cur=batch["state7_t0_f64"].to(device, non_blocking=True),
            state7_cur_valid=batch["state7_t0_valid"].to(device, non_blocking=True),
            state7_prev5=batch["state7_t0_prev5_f64"].to(device, non_blocking=True),
            state7_prev5_valid=batch["state7_t0_prev5_valid"].to(device, non_blocking=True),
            has_prev5=batch["has_t0_prev5"].to(device, non_blocking=True),
        )
        eps_F0 = torch.randn((B, DINO_TOTAL_TOKENS, 768), device=device, dtype=torch.float32, generator=rng_ode0)
        eps_A0 = torch.randn((B, int(ad0_full.shape[1]), MOTION_DIM), device=device, dtype=torch.float32, generator=rng_ode0)
        f0_end, ae0_ode64 = af_model.sample_coupled_ode(
            F_0=F0_p0, A_D_10=A_D_10, p_open_10=p_open_10, Z_cur=z0_a, state_cond=st19_0, phase_bit=0.0,
            lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=instr_valid,
            eps_F=eps_F0, eps_A=eps_A0, ode_grid=ode_grid, ode_solver=ode_solver,
            res_alpha=1.0, noise_scale_F=float(noise_scale_f), noise_scale_A=1.0,
            pe_f=pe_f0, noise_scale_A_tensor=ns_a_0_t64,
        )
        if not (torch.isfinite(f0_end).all() and torch.isfinite(ae0_ode64).all()):
            raise FloatingPointError("Non-finite U3-Online ODE output on p=0!")
        if int(antithetic_samples) == 2:
            f0_m, ae0_m = af_model.sample_coupled_ode(
                F_0=F0_p0, A_D_10=A_D_10, p_open_10=p_open_10, Z_cur=z0_a, state_cond=st19_0, phase_bit=0.0,
                lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=instr_valid,
                eps_F=-eps_F0, eps_A=-eps_A0, ode_grid=ode_grid, ode_solver=ode_solver,
                res_alpha=1.0, noise_scale_F=float(noise_scale_f), noise_scale_A=1.0,
                pe_f=pe_f0, noise_scale_A_tensor=ns_a_0_t64,
            )
            if not (torch.isfinite(f0_m).all() and torch.isfinite(ae0_m).all()):
                raise FloatingPointError("Non-finite U3-Online antithetic ODE output on p=0!")
            ae0_ode64 = 0.5 * (ae0_ode64 + ae0_m)
    else:
        ae0_ode64 = ad0_full.to(torch.float64).contiguous()

    if refine_p5:
        st19_5 = encode_state19_fp64_to_fp32(
            state7_cur=batch["state7_t5_f64"].to(device, non_blocking=True),
            state7_cur_valid=batch["state7_t5_valid"].to(device, non_blocking=True),
            state7_prev5=batch["state7_t0_f64"].to(device, non_blocking=True),
            state7_prev5_valid=batch["state7_t0_valid"].to(device, non_blocking=True),
            has_prev5=None,
        )
        eps_F5 = torch.randn((B, DINO_TOTAL_TOKENS, 768), device=device, dtype=torch.float32, generator=rng_ode5)
        eps_A5 = torch.randn((B, SUFFIX_LEN, MOTION_DIM), device=device, dtype=torch.float32, generator=rng_ode5)
        f5_end, ae5_ode64 = af_model.sample_coupled_ode(
            F_0=F0_p5, A_D_10=A_D_10, p_open_10=p_open_10, Z_cur=z5_a, state_cond=st19_5, phase_bit=1.0,
            lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=instr_valid,
            eps_F=eps_F5, eps_A=eps_A5, ode_grid=ode_grid, ode_solver=ode_solver,
            res_alpha=1.0, noise_scale_F=float(noise_scale_f), noise_scale_A=1.0,
            pe_f=pe_f5, noise_scale_A_tensor=ns_a_5_t64,
        )
        if not (torch.isfinite(f5_end).all() and torch.isfinite(ae5_ode64).all()):
            raise FloatingPointError("Non-finite U3-Online ODE output on p=5!")
        if int(antithetic_samples) == 2:
            f5_m, ae5_m = af_model.sample_coupled_ode(
                F_0=F0_p5, A_D_10=A_D_10, p_open_10=p_open_10, Z_cur=z5_a, state_cond=st19_5, phase_bit=1.0,
                lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=instr_valid,
                eps_F=-eps_F5, eps_A=-eps_A5, ode_grid=ode_grid, ode_solver=ode_solver,
                res_alpha=1.0, noise_scale_F=float(noise_scale_f), noise_scale_A=1.0,
                pe_f=pe_f5, noise_scale_A_tensor=ns_a_5_t64,
            )
            if not (torch.isfinite(f5_m).all() and torch.isfinite(ae5_m).all()):
                raise FloatingPointError("Non-finite U3-Online antithetic ODE output on p=5!")
            ae5_ode64 = 0.5 * (ae5_ode64 + ae5_m)
    else:
        ae5_ode64 = ad5.to(torch.float64).contiguous()

    return ae0_ode64.detach(), ae5_ode64.detach()


def validate_u3_online_noise_scale_a(
    noise_scale_a_p0: float,
    noise_scale_a_p5: float,
    *,
    refine_p0: bool,
    refine_p5: bool,
    support: Tuple[float, ...] = (0.75, 1.0),
) -> None:
    if refine_p0 and (not any(abs(float(noise_scale_a_p0) - float(v)) <= 1e-9 for v in support)):
        raise ValueError(f"--u3-online 1 requires --noise-scale-a-p0 in {support}, got {noise_scale_a_p0!r}!")
    if refine_p5 and (not any(abs(float(noise_scale_a_p5) - float(v)) <= 1e-9 for v in support)):
        raise ValueError(f"--u3-online 1 requires --noise-scale-a-p5 in {support}, got {noise_scale_a_p5!r}!")


@torch.no_grad()
def measure_clean_af_mae_u3_online(
    af_model: AFv8PairedBridgeFlowModel,
    dino: FrozenDINOv3FrontendV61,
    ttok: torch.nn.Module,
    store: CalvinV8TripleStore,
    wte_gpu: torch.Tensor,
    device: torch.device,
    *,
    win_indices: np.ndarray,
    ode_grid: Tuple[float, ...],
    ode_solver: str,
    noise_scale_f: float,
    noise_scale_a_p0: float,
    noise_scale_a_p5: float,
    refine_p0: bool,
    refine_p5: bool,
    antithetic_samples: int,
    batch_size: int = 32,
    seed: int = 202606,
) -> Tuple[float, float]:
    enforce_no_tf32_strict()
    win_arr = np.asarray(win_indices, dtype=np.int64)
    if win_arr.ndim != 1 or len(win_arr) == 0:
        raise ValueError("Empty or non-1D window index array for clean AF MAE!")
    af_model.eval()
    dual_h = bool(getattr(af_model.cfg, "dual_horizon_10_5", False))
    is_unc = str(getattr(af_model.cfg, "action_target_mode", "aff6_unclipped")) == "aff6_unclipped"
    if is_unc:
        from actionsketch.schema import compute_aff6_phys_bounds_fp64
        _lo6, _hi6 = compute_aff6_phys_bounds_fp64(store.q01_6, store.q99_6)
        lo6_t = torch.from_numpy(_lo6).to(device=device, dtype=torch.float64).view(1, 1, MOTION_DIM)
        hi6_t = torch.from_numpy(_hi6).to(device=device, dtype=torch.float64).view(1, 1, MOTION_DIM)
    else:
        lo6_t = None
        hi6_t = None
    l1_p0 = 0.0
    cnt_p0 = 0.0
    l1_p5 = 0.0
    cnt_p5 = 0.0
    rng0 = torch.Generator(device=device).manual_seed(int(seed) + 17)
    rng5 = torch.Generator(device=device).manual_seed(int(seed) + 59)
    fd = os.open(str(store.base.bin_path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        for off in range(0, len(win_arr), batch_size):
            wids = win_arr[off : off + batch_size]
            batch = store.assemble_batch(fd, wids, load_t10=False, load_uD=True)
            B = int(len(wids))
            st0 = resize_224_bilinear_u8_to_f32(batch["t0_static_u8"].to(device))
            wr0 = resize_224_bilinear_u8_to_f32(batch["t0_wrist_u8"].to(device))
            st5 = resize_224_bilinear_u8_to_f32(batch["t5_static_u8"].to(device))
            wr5 = resize_224_bilinear_u8_to_f32(batch["t5_wrist_u8"].to(device))
            h = dino.encode_l12_batch(torch.cat([st0, wr0, st5, wr5], dim=0))
            z0 = torch.cat([h[0 * B : 1 * B], h[1 * B : 2 * B]], dim=1).contiguous()
            z5 = torch.cat([h[2 * B : 3 * B], h[3 * B : 4 * B]], dim=1).contiguous()
            z_sh = torch.zeros((B,), device=device, dtype=torch.float32)
            instr_ids = batch["instr_ids"].to(device)
            instr_valid = batch["instr_valid"].to(device)
            ids_safe = torch.where(instr_valid, instr_ids, torch.zeros_like(instr_ids))
            wte = torch.where(instr_valid.unsqueeze(-1), F.embedding(ids_safe, wte_gpu), torch.zeros((B, instr_ids.shape[1], wte_gpu.shape[1]), device=device))
            ns0_t = torch.full((B,), float(noise_scale_a_p0), device=device, dtype=torch.float64)
            ns5_t = torch.full((B,), float(noise_scale_a_p5), device=device, dtype=torch.float64)
            ae0_raw, ae5_raw = online_frozen_af_dual_phase_step(
                af_model, ttok, z0_a=z0, z5_a=z5,
                dy_s0=z_sh, dx_s0=z_sh, dy_w0=z_sh, dx_w0=z_sh,
                dy_s5=z_sh, dx_s5=z_sh, dy_w5=z_sh, dx_w5=z_sh,
                batch=batch, wte=wte, instr_valid=instr_valid,
                ode_grid=ode_grid, ode_solver=ode_solver, noise_scale_f=noise_scale_f,
                ns_a_0_t64=ns0_t, ns_a_5_t64=ns5_t,
                refine_p0=refine_p0, refine_p5=refine_p5,
                antithetic_samples=antithetic_samples,
                rng_ode0=rng0, rng_ode5=rng5, device=device,
            )
            tgt0 = (batch["A_exec_phys_10" if dual_h else "A_exec_phys_0"] if is_unc else batch["A_star_clip_10" if dual_h else "A_star_clip_0"]).to(device=device, dtype=torch.float64)
            tgt5 = (batch["A_exec_phys_5"] if is_unc else batch["A_star_clip_5"]).to(device=device, dtype=torch.float64)
            ae0_c = torch.clamp(ae0_raw, min=lo6_t, max=hi6_t) if is_unc else ae0_raw.clamp(-1.0, 1.0)
            ae5_c = torch.clamp(ae5_raw, min=lo6_t, max=hi6_t) if is_unc else ae5_raw.clamp(-1.0, 1.0)
            l1_p0 += float((ae0_c - tgt0).abs().sum().item())
            cnt_p0 += float(ae0_raw.numel())
            l1_p5 += float((ae5_c - tgt5).abs().sum().item())
            cnt_p5 += float(ae5_raw.numel())
    finally:
        os.close(fd)
    return l1_p0 / max(1.0, cnt_p0), l1_p5 / max(1.0, cnt_p5)


@torch.no_grad()
def evaluate_dual_phase_holdout_u3_online(
    g_models_by_tag: Dict[str, AFv8GripperRefiner],
    af_model: AFv8PairedBridgeFlowModel,
    dino: FrozenDINOv3FrontendV61,
    ttok: torch.nn.Module,
    store: CalvinV8TripleStore,
    wte_gpu: torch.Tensor,
    device: torch.device,
    *,
    ho_win_indices: np.ndarray,
    ode_grid: Tuple[float, ...],
    ode_solver: str,
    noise_scale_f: float,
    noise_scale_a_p0: float,
    noise_scale_a_p5: float,
    refine_p0: bool,
    refine_p5: bool,
    antithetic_samples: int,
    eval_alpha_p0: float,
    eval_alpha_p5: float,
    batch_size: int = 32,
    dp_margin: float = 0.5,
    tau_g: float = 4.0,
    seed: int = 202606,
) -> Tuple[Dict[str, Any], float, float]:
    enforce_no_tf32_strict()
    ho_win_arr = np.asarray(ho_win_indices, dtype=np.int64)
    if ho_win_arr.ndim != 1 or len(ho_win_arr) == 0:
        raise ValueError("Empty or non-1D holdout window index array!")
    if len(np.unique(ho_win_arr)) != len(ho_win_arr):
        raise ValueError("Duplicate window indices in holdout array!")
    af_model.eval()
    for gm in g_models_by_tag.values():
        gm.eval()

    dual_h = bool(getattr(af_model.cfg, "dual_horizon_10_5", False))
    is_unc = str(getattr(af_model.cfg, "action_target_mode", "aff6_unclipped")) == "aff6_unclipped"
    if is_unc:
        from actionsketch.schema import compute_aff6_phys_bounds_fp64
        _lo6, _hi6 = compute_aff6_phys_bounds_fp64(store.q01_6, store.q99_6)
        lo6_t = torch.from_numpy(_lo6).to(device=device, dtype=torch.float64).view(1, 1, MOTION_DIM)
        hi6_t = torch.from_numpy(_hi6).to(device=device, dtype=torch.float64).view(1, 1, MOTION_DIM)
    else:
        lo6_t = None
        hi6_t = None

    acc: Dict[str, Dict[str, Any]] = {
        tag: {
            "bce_p0_sum": 0.0, "bce_p0_head5_sum": 0.0, "bce_p5_sum": 0.0,
            "slots_p0": 0, "slots_p0_head5": 0, "slots_p5": 0,
            "fixed_p0": 0, "broken_p0": 0, "fixed_p5": 0, "broken_p5": 0,
            "n_windows_p0": 0, "n_windows_p5": 0,
            "n_locked_slots_p0": 0, "n_locked_slots_p5": 0,
            "n_locked_wrong_p0": 0, "n_locked_wrong_p5": 0,
            "unlocked_fixed_p0": 0, "unlocked_broken_p0": 0,
            "unlocked_fixed_p5": 0, "unlocked_broken_p5": 0,
            "n_highconf_violations": 0, "dp_infeasible": 0, "n_b1_infeasible": 0, "n_forced_projection": 0,
            "n_multiflip_out": 0,
        }
        for tag in g_models_by_tag
    }
    dp_only_acc = {
        "fixed_p0": 0, "broken_p0": 0, "fixed_p5": 0, "broken_p5": 0,
        "n_windows_p0": 0, "n_windows_p5": 0,
        "n_locked_slots_p0": 0, "n_locked_slots_p5": 0,
        "n_locked_wrong_p0": 0, "n_locked_wrong_p5": 0,
        "unlocked_fixed_p0": 0, "unlocked_broken_p0": 0,
        "unlocked_fixed_p5": 0, "unlocked_broken_p5": 0,
        "dp_infeasible": 0, "n_b1_infeasible": 0, "n_forced_projection": 0, "n_multiflip_out": 0,
    }
    ho_af_l1_p0 = 0.0
    ho_af_cnt_p0 = 0.0
    ho_af_l1_p5 = 0.0
    ho_af_cnt_p5 = 0.0

    rng_ho0 = torch.Generator(device=device).manual_seed(int(seed) + 17)
    rng_ho5 = torch.Generator(device=device).manual_seed(int(seed) + 59)
    seen_wids = set()
    fd = os.open(str(store.base.bin_path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        for off in range(0, len(ho_win_arr), batch_size):
            wids = ho_win_arr[off : off + batch_size]
            for wi in wids.tolist():
                wi_i = int(wi)
                if wi_i in seen_wids:
                    raise AssertionError(f"Duplicate evaluated holdout window_idx={wi_i}!")
                seen_wids.add(wi_i)
            batch = store.assemble_batch(fd, wids, load_t10=False, load_uD=True)
            B = int(len(wids))
            st0 = resize_224_bilinear_u8_to_f32(batch["t0_static_u8"].to(device))
            wr0 = resize_224_bilinear_u8_to_f32(batch["t0_wrist_u8"].to(device))
            st5 = resize_224_bilinear_u8_to_f32(batch["t5_static_u8"].to(device))
            wr5 = resize_224_bilinear_u8_to_f32(batch["t5_wrist_u8"].to(device))
            h = dino.encode_l12_batch(torch.cat([st0, wr0, st5, wr5], dim=0))
            z0 = torch.cat([h[0 * B : 1 * B], h[1 * B : 2 * B]], dim=1).contiguous()
            z5 = torch.cat([h[2 * B : 3 * B], h[3 * B : 4 * B]], dim=1).contiguous()
            z_sh = torch.zeros((B,), device=device, dtype=torch.float32)

            instr_ids = batch["instr_ids"].to(device)
            instr_valid = batch["instr_valid"].to(device)
            ids_safe = torch.where(instr_valid, instr_ids, torch.zeros_like(instr_ids))
            wte = torch.where(instr_valid.unsqueeze(-1), F.embedding(ids_safe, wte_gpu), torch.zeros((B, instr_ids.shape[1], wte_gpu.shape[1]), device=device))

            ns0_t = torch.full((B,), float(noise_scale_a_p0), device=device, dtype=torch.float64)
            ns5_t = torch.full((B,), float(noise_scale_a_p5), device=device, dtype=torch.float64)
            ae0_raw, ae5_raw = online_frozen_af_dual_phase_step(
                af_model, ttok, z0_a=z0, z5_a=z5,
                dy_s0=z_sh, dx_s0=z_sh, dy_w0=z_sh, dx_w0=z_sh,
                dy_s5=z_sh, dx_s5=z_sh, dy_w5=z_sh, dx_w5=z_sh,
                batch=batch, wte=wte, instr_valid=instr_valid,
                ode_grid=ode_grid, ode_solver=ode_solver, noise_scale_f=noise_scale_f,
                ns_a_0_t64=ns0_t, ns_a_5_t64=ns5_t,
                refine_p0=refine_p0, refine_p5=refine_p5,
                antithetic_samples=antithetic_samples,
                rng_ode0=rng_ho0, rng_ode5=rng_ho5, device=device,
            )
            tgt0 = (batch["A_exec_phys_10" if dual_h else "A_exec_phys_0"] if is_unc else batch["A_star_clip_10" if dual_h else "A_star_clip_0"]).to(device=device, dtype=torch.float64)
            tgt5 = (batch["A_exec_phys_5"] if is_unc else batch["A_star_clip_5"]).to(device=device, dtype=torch.float64)
            ae0_c = torch.clamp(ae0_raw, min=lo6_t, max=hi6_t) if is_unc else ae0_raw.clamp(-1.0, 1.0)
            ae5_c = torch.clamp(ae5_raw, min=lo6_t, max=hi6_t) if is_unc else ae5_raw.clamp(-1.0, 1.0)
            ho_af_l1_p0 += float((ae0_c - tgt0).abs().sum().item())
            ho_af_cnt_p0 += float(ae0_raw.numel())
            ho_af_l1_p5 += float((ae5_c - tgt5).abs().sum().item())
            ho_af_cnt_p5 += float(ae5_raw.numel())

            ad0_64 = (batch["A_D_10"] if dual_h else batch["A_D_0"]).to(device=device, dtype=torch.float64)
            ad5_64 = batch["A_D_5"].to(device=device, dtype=torch.float64)
            ae0_64 = ad0_64 + float(eval_alpha_p0) * (ae0_raw - ad0_64)
            ae5_64 = ad5_64 + float(eval_alpha_p5) * (ae5_raw - ad5_64)

            gd0_full = (batch["g_D_10"] if dual_h else batch["g_D_0"]).to(device)
            gd0_exec = batch["g_D_0"].to(device)
            gd5 = batch["g_D_5"].to(device)
            gs0_full = (batch["g_star_10"] if dual_h else batch["g_star_0"]).to(device)
            gs0_exec = batch["g_star_0"].to(device)
            gs5 = batch["g_star_5"].to(device)
            y0_full = (gs0_full > 0.0).to(torch.float32)
            y0_exec = (gs0_exec > 0.0).to(torch.float32)
            y5 = (gs5 > 0.0).to(torch.float32)
            po0_full = (batch["p_open_10"] if dual_h else batch["p_open_0"]).to(device)
            po5 = batch["p_open_5"].to(device)

            ell0_ref = compute_ell_g_prior_from_p_open_fp64(po0_full)
            ell5_ref = compute_ell_g_prior_from_p_open_fp64(po5)
            d0_u, dst0 = decode_grip_exec5_unanchored_fp64(ell0_ref, ell0_ref, gd0_full, mode="dp", margin_m=dp_margin, tau_g=tau_g, bound_c=4.0)
            d5_u, dst5 = decode_grip_exec5_unanchored_fp64(ell5_ref, ell5_ref, gd5, mode="dp", margin_m=dp_margin, tau_g=tau_g, bound_c=4.0)
            dp_lock_thr = min(4.0, float(tau_g))
            dp_l0 = ell0_ref[:, :SUFFIX_LEN].abs() >= dp_lock_thr
            dp_l5 = ell5_ref.abs() >= dp_lock_thr
            dp_only_acc["n_windows_p0"] += int(B)
            dp_only_acc["n_windows_p5"] += int(B)
            dp_only_acc["n_locked_slots_p0"] += int(dp_l0.sum().item())
            dp_only_acc["n_locked_slots_p5"] += int(dp_l5.sum().item())
            dp_only_acc["n_locked_wrong_p0"] += int((dp_l0 & (gd0_exec != gs0_exec)).sum().item())
            dp_only_acc["n_locked_wrong_p5"] += int((dp_l5 & (gd5 != gs5)).sum().item())
            dp_only_acc["unlocked_fixed_p0"] += int(((~dp_l0) & (gd0_exec != gs0_exec) & (d0_u == gs0_exec)).sum().item())
            dp_only_acc["unlocked_broken_p0"] += int(((~dp_l0) & (gd0_exec == gs0_exec) & (d0_u != gs0_exec)).sum().item())
            dp_only_acc["unlocked_fixed_p5"] += int(((~dp_l5) & (gd5 != gs5) & (d5_u == gs5)).sum().item())
            dp_only_acc["unlocked_broken_p5"] += int(((~dp_l5) & (gd5 == gs5) & (d5_u != gs5)).sum().item())
            dp_only_acc["fixed_p0"] += int(((gd0_exec != gs0_exec) & (d0_u == gs0_exec)).sum().item())
            dp_only_acc["broken_p0"] += int(((gd0_exec == gs0_exec) & (d0_u != gs0_exec)).sum().item())
            dp_only_acc["fixed_p5"] += int(((gd5 != gs5) & (d5_u == gs5)).sum().item())
            dp_only_acc["broken_p5"] += int(((gd5 == gs5) & (d5_u != gs5)).sum().item())
            dp_only_acc["dp_infeasible"] += int(dst0["dp_infeasible"]) + int(dst5["dp_infeasible"])
            dp_only_acc["n_b1_infeasible"] += int(dst0["n_b1_infeasible"]) + int(dst5["n_b1_infeasible"])
            dp_only_acc["n_forced_projection"] += int(dst0["n_forced_projection"]) + int(dst5["n_forced_projection"])
            dp_only_acc["n_multiflip_out"] += int(dst0["n_multiflip_out"]) + int(dst5["n_multiflip_out"])

            of0, wv0 = extract_open_frac_fp64_to_fp32(batch["state7_t0_f64"].to(device), batch["state7_t0_valid"].to(device))
            of5, wv5 = extract_open_frac_fp64_to_fp32(batch["state7_t5_f64"].to(device), batch["state7_t5_valid"].to(device))
            for tag, gm in g_models_by_tag.items():
                ell0 = compute_ell_g_prior_from_p_open_fp64(po0_full, prior_eps=gm.cfg.prior_eps, prior_clip=gm.cfg.prior_clip)
                ell5 = compute_ell_g_prior_from_p_open_fp64(po5, prior_eps=gm.cfg.prior_eps, prior_clip=gm.cfg.prior_clip)
                lkv = gm.encode_lang_kv(wte, instr_valid)
                zg0, _ = gm(
                    Z_5=z0, instr_wte=None, instr_valid=instr_valid,
                    A_in_f32=ae0_64.float(), A_res_f32=(ae0_64 - ad0_64).float(),
                    ell_D_64=ell0, lang_kv=lkv, phase_bit=0.0,
                    open_frac_cur=of0, width_valid_cur=wv0,
                )
                zg5, _ = gm(
                    Z_5=z5, instr_wte=None, instr_valid=instr_valid,
                    A_in_f32=ae5_64.float(), A_res_f32=(ae5_64 - ad5_64).float(),
                    ell_D_64=ell5, lang_kv=lkv, phase_bit=1.0,
                    open_frac_cur=of5, width_valid_cur=wv5,
                )
                g0_pred, st0_d = decode_grip_exec5_unanchored_fp64(zg0, ell0, gd0_full, mode="dp", margin_m=dp_margin, tau_g=tau_g, bound_c=gm.cfg.bound_c)
                g5_pred, st5_d = decode_grip_exec5_unanchored_fp64(zg5, ell5, gd5, mode="dp", margin_m=dp_margin, tau_g=tau_g, bound_c=gm.cfg.bound_c)

                a = acc[tag]
                g_lock_thr = min(float(gm.cfg.bound_c), float(tau_g))
                gl0 = ell0[:, :SUFFIX_LEN].abs() >= g_lock_thr
                gl5 = ell5.abs() >= g_lock_thr
                a["n_windows_p0"] += int(B)
                a["n_windows_p5"] += int(B)
                a["n_locked_slots_p0"] += int(gl0.sum().item())
                a["n_locked_slots_p5"] += int(gl5.sum().item())
                a["n_locked_wrong_p0"] += int((gl0 & (gd0_exec != gs0_exec)).sum().item())
                a["n_locked_wrong_p5"] += int((gl5 & (gd5 != gs5)).sum().item())
                a["unlocked_fixed_p0"] += int(((~gl0) & (gd0_exec != gs0_exec) & (g0_pred == gs0_exec)).sum().item())
                a["unlocked_broken_p0"] += int(((~gl0) & (gd0_exec == gs0_exec) & (g0_pred != gs0_exec)).sum().item())
                a["unlocked_fixed_p5"] += int(((~gl5) & (gd5 != gs5) & (g5_pred == gs5)).sum().item())
                a["unlocked_broken_p5"] += int(((~gl5) & (gd5 == gs5) & (g5_pred != gs5)).sum().item())
                a["bce_p0_sum"] += float(F.binary_cross_entropy_with_logits(zg0.float(), y0_full, reduction="sum").item())
                a["bce_p0_head5_sum"] += float(F.binary_cross_entropy_with_logits(zg0[:, :SUFFIX_LEN].float(), y0_exec, reduction="sum").item())
                a["bce_p5_sum"] += float(F.binary_cross_entropy_with_logits(zg5.float(), y5, reduction="sum").item())
                a["slots_p0"] += int(y0_full.numel())
                a["slots_p0_head5"] += int(y0_exec.numel())
                a["slots_p5"] += int(y5.numel())
                a["fixed_p0"] += int(((gd0_exec != gs0_exec) & (g0_pred == gs0_exec)).sum().item())
                a["broken_p0"] += int(((gd0_exec == gs0_exec) & (g0_pred != gs0_exec)).sum().item())
                a["fixed_p5"] += int(((gd5 != gs5) & (g5_pred == gs5)).sum().item())
                a["broken_p5"] += int(((gd5 == gs5) & (g5_pred != gs5)).sum().item())
                for k in ("n_highconf_violations", "dp_infeasible", "n_b1_infeasible", "n_forced_projection", "n_multiflip_out"):
                    a[k] += int(st0_d[k]) + int(st5_d[k])
    finally:
        os.close(fd)

    n_seen = len(seen_wids)
    expected_set = {int(x) for x in ho_win_arr.tolist()}
    if n_seen != len(expected_set) or seen_wids != expected_set:
        raise AssertionError(f"Evaluated U3-Online diagnostic set (n={n_seen}) != expected {len(expected_set)}!")

    decode_key = _format_dp_decode_key(dp_margin, tau_g)
    out_ckpts: Dict[str, Any] = {}
    for tag, a in acc.items():
        bce0 = a["bce_p0_sum"] / max(1.0, float(a["slots_p0"]))
        bce0_h5 = a["bce_p0_head5_sum"] / max(1.0, float(a["slots_p0_head5"]))
        bce5 = a["bce_p5_sum"] / max(1.0, float(a["slots_p5"]))
        out_ckpts[tag] = {
            decode_key: {
                "dp_margin": float(dp_margin),
                "tau_g": float(tau_g),
                "fixed_p0": a["fixed_p0"], "broken_p0": a["broken_p0"], "net_fixes_p0": a["fixed_p0"] - a["broken_p0"],
                "fixed_p5": a["fixed_p5"], "broken_p5": a["broken_p5"], "net_fixes_p5": a["fixed_p5"] - a["broken_p5"],
                "fixed_total": a["fixed_p0"] + a["fixed_p5"],
                "broken_total": a["broken_p0"] + a["broken_p5"],
                "net_fixes_total": (a["fixed_p0"] - a["broken_p0"]) + (a["fixed_p5"] - a["broken_p5"]),
                "bce_p0_exact": bce0,
                "bce_p0_head5_exact": bce0_h5,
                "bce_p5_exact": bce5,
                "bce_total_exact": 0.5 * (bce0 + bce5),
                "n_windows_p0": a["n_windows_p0"],
                "n_windows_p5": a["n_windows_p5"],
                "n_locked_slots_p0": a["n_locked_slots_p0"],
                "n_locked_slots_p5": a["n_locked_slots_p5"],
                "n_locked_wrong_p0": a["n_locked_wrong_p0"],
                "n_locked_wrong_p5": a["n_locked_wrong_p5"],
                "unlocked_fixed_p0": a["unlocked_fixed_p0"],
                "unlocked_broken_p0": a["unlocked_broken_p0"],
                "unlocked_fixed_p5": a["unlocked_fixed_p5"],
                "unlocked_broken_p5": a["unlocked_broken_p5"],
                "n_highconf_violations": a["n_highconf_violations"],
                "dp_infeasible": a["dp_infeasible"],
                "n_b1_infeasible": a["n_b1_infeasible"],
                "n_forced_projection": a["n_forced_projection"],
                "n_multiflip_out": a["n_multiflip_out"],
            }
        }
    dp_only_summary = {
        "fixed_p0": dp_only_acc["fixed_p0"],
        "broken_p0": dp_only_acc["broken_p0"],
        "fixed_p5": dp_only_acc["fixed_p5"],
        "broken_p5": dp_only_acc["broken_p5"],
        "net_fixes_p0": dp_only_acc["fixed_p0"] - dp_only_acc["broken_p0"],
        "net_fixes_p5": dp_only_acc["fixed_p5"] - dp_only_acc["broken_p5"],
        "net_fixes_total": (dp_only_acc["fixed_p0"] - dp_only_acc["broken_p0"]) + (dp_only_acc["fixed_p5"] - dp_only_acc["broken_p5"]),
        "n_windows_p0": dp_only_acc["n_windows_p0"],
        "n_windows_p5": dp_only_acc["n_windows_p5"],
        "n_locked_slots_p0": dp_only_acc["n_locked_slots_p0"],
        "n_locked_slots_p5": dp_only_acc["n_locked_slots_p5"],
        "n_locked_wrong_p0": dp_only_acc["n_locked_wrong_p0"],
        "n_locked_wrong_p5": dp_only_acc["n_locked_wrong_p5"],
        "unlocked_fixed_p0": dp_only_acc["unlocked_fixed_p0"],
        "unlocked_broken_p0": dp_only_acc["unlocked_broken_p0"],
        "unlocked_fixed_p5": dp_only_acc["unlocked_fixed_p5"],
        "unlocked_broken_p5": dp_only_acc["unlocked_broken_p5"],
        "dp_infeasible": dp_only_acc["dp_infeasible"],
        "n_b1_infeasible": dp_only_acc["n_b1_infeasible"],
        "n_forced_projection": dp_only_acc["n_forced_projection"],
        "n_multiflip_out": dp_only_acc["n_multiflip_out"],
    }
    is_pure_full = len(store.base.holdout_window_indices) == 0
    ho_mae_p0 = ho_af_l1_p0 / max(1.0, ho_af_cnt_p0)
    ho_mae_p5 = ho_af_l1_p5 / max(1.0, ho_af_cnt_p5)
    res_doc = {
        "eval_scope": "full_subset_diag" if is_pure_full else "full",
        "in_sample": bool(is_pure_full),
        "u3_online": True,
        "gripper_decode_contract": "exec5_unanchored_dp",
        "diag_seed": int(seed) if is_pure_full else None,
        "diag_subset_windows": int(n_seen),
        "total_full_windows": int(store.base.n_total_windows),
        "fixed_decode_key": decode_key,
        "dp_margin": float(dp_margin),
        "tau_g": float(tau_g),
        "n_windows": int(n_seen),
        "expected_full_windows": int(len(expected_set)),
        "ho_af_mae_p0": float(ho_mae_p0),
        "ho_af_mae_p5": float(ho_mae_p5),
        "dp_only_baseline": dp_only_summary,
        "checkpoints": out_ckpts,
    }
    return res_doc, ho_mae_p0, ho_mae_p5


def _verify_ckpt_buffers(model: torch.nn.Module, ck_model_sd: Any, label: str) -> None:
    if not isinstance(ck_model_sd, dict):
        raise KeyError(f"{label} checkpoint missing model state_dict for persisted buffer check!")
    persisted_bufs = set(model.state_dict().keys()) - {k for k, _ in model.named_parameters()}
    for bname, buf in model.named_buffers():
        if bname not in persisted_bufs:
            continue
        if bname not in ck_model_sd:
            raise KeyError(f"{label} checkpoint missing persisted buffer {bname!r}!")
        bv = ck_model_sd[bname]
        if tuple(bv.shape) != tuple(buf.shape):
            raise ValueError(f"{label} buffer shape mismatch for {bname!r}: {tuple(bv.shape)} != {tuple(buf.shape)}")
        if bv.is_floating_point():
            if not torch.isfinite(bv).all():
                raise ValueError(f"{label} non-finite buffer {bname!r}!")
            if not torch.allclose(bv.to(dtype=buf.dtype, device="cpu"), buf.detach().cpu(), rtol=0.0, atol=1e-6):
                raise ValueError(f"{label} persisted buffer {bname!r} diverged from model config!")
        else:
            if not torch.equal(bv.to(dtype=buf.dtype, device="cpu"), buf.detach().cpu()):
                raise ValueError(f"{label} persisted non-float buffer {bname!r} diverged from model config!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--af-checkpoint", type=str, required=True)
    ap.add_argument("--expected-af-checkpoint-sha256", default="")
    ap.add_argument("--expected-af-stat", type=int, nargs=2, default=None)
    ap.add_argument("--stage1-dir", type=str, default="runs/stage1_assets")
    ap.add_argument("--ref-cache-dir", type=str, default="data/calvin/planner_cache")
    ap.add_argument("--planner-checkpoint", type=str, default=str(DEFAULT_V1_EP2_CKPT))
    ap.add_argument("--dino-dir", type=str, default=str(DEFAULT_DINOV3_DIR))
    ap.add_argument("--calvin-stats-path", type=str, default=str(DEFAULT_CALVIN_STATS_PATH))
    ap.add_argument("--holdout-json-path", type=str, default=("" if DEFAULT_HOLDOUT_JSON_PATH is None else str(DEFAULT_HOLDOUT_JSON_PATH)))
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--c1-cache-dir", type=str, default="")
    ap.add_argument("--build-c1-cache-only", type=int, default=0, choices=(0, 1))
    ap.add_argument("--u3-online", type=int, default=1, choices=(0, 1))
    ap.add_argument("--static-view-drop", type=float, default=0.30)
    ap.add_argument("--refine-p0", type=int, default=1, choices=(0, 1))
    ap.add_argument("--refine-p5", type=int, default=1, choices=(0, 1))
    ap.add_argument("--res-alpha-p0", type=float, default=0.35)
    ap.add_argument("--res-alpha-p5", type=float, default=1.0)
    ap.add_argument("--noise-scale-f", type=float, default=1.0)
    ap.add_argument("--noise-scale-a-p0", type=float, default=1.0)
    ap.add_argument("--noise-scale-a-p5", type=float, default=1.0)
    ap.add_argument("--p0-zero-noise", type=int, default=0, choices=(0, 1))
    ap.add_argument("--ode-grid", type=str, default="k4_front", choices=tuple(ODE_GRIDS_V8.keys()))
    ap.add_argument("--ode-solver", type=str, default="euler", choices=("euler", "mid1_euler"))
    ap.add_argument("--antithetic-samples", type=int, default=1, choices=(1, 2))
    ap.add_argument("--split", type=str, default="full", choices=("train", "full"))
    ap.add_argument("--allow-full-split-diag", type=int, default=1, choices=(0, 1))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--cache-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta2", type=float, default=0.98)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--pad-static", type=int, default=10)
    ap.add_argument("--pad-wrist", type=int, default=4)
    ap.add_argument("--photometric-prob", type=float, default=0.0)
    ap.add_argument("--use-proprio-width", type=int, default=0, choices=(0, 1))
    ap.add_argument("--alpha-aug-mode", type=str, default="online_range", choices=("fixed", "online_range"))
    ap.add_argument("--save-fracs", type=str, default="")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--deterministic-train", type=int, default=1, choices=(0, 1))
    ap.add_argument("--eval-only-existing-ckpts", type=int, default=0, choices=(0, 1))
    ap.add_argument("--log-every", type=int, default=100)
    args = ap.parse_args()

    if int(args.pad_static) < 0 or int(args.pad_wrist) < 0:
        raise ValueError("pad_static / pad_wrist must be >= 0!")
    if (not math.isfinite(float(args.photometric_prob))) or float(args.photometric_prob) < 0.0 or float(args.photometric_prob) > 1.0:
        raise ValueError(f"--photometric-prob must be in [0, 1], got {args.photometric_prob!r}!")
    if (not math.isfinite(float(args.static_view_drop))) or float(args.static_view_drop) < 0.0 or float(args.static_view_drop) > 1.0:
        raise ValueError(f"--static-view-drop must be in [0, 1], got {args.static_view_drop!r}!")
    if bool(args.u3_online) and bool(args.build_c1_cache_only):
        raise ValueError("--u3-online 1 does not use C1 disk cache and cannot combine with --build-c1-cache-only 1!")
    if bool(args.u3_online) and bool(args.use_proprio_width):
        raise ValueError("--u3-online 1 forbids --use-proprio-width 1 (V3.1 G is strictly zero-proprioception)!")
    if bool(args.eval_only_existing_ckpts) and (not bool(args.u3_online)):
        raise ValueError("--eval-only-existing-ckpts 1 requires --u3-online 1!")
    if bool(args.eval_only_existing_ckpts) and bool(args.build_c1_cache_only):
        raise ValueError("--eval-only-existing-ckpts 1 cannot combine with --build-c1-cache-only 1!")

    if int(args.epochs) not in (1, 2):
        raise ValueError(f"--epochs must be in {{1, 2}} (6-group seed domain), got {args.epochs!r}!")
    if args.split == "train" and (not str(args.holdout_json_path).strip()):
        raise ValueError("--split train requires an explicit --holdout-json-path; use --split full in pure-FULL mode!")
    if int(args.batch_size) < 1 or int(args.cache_batch_size) < 1 or int(args.log_every) < 1 or int(args.warmup_steps) < 0:
        raise ValueError("batch_size/cache_batch_size/log_every must be >= 1 and warmup_steps >= 0!")
    if args.ode_solver == "mid1_euler" and args.ode_grid != "k4_front":
        raise ValueError(f"--ode-solver mid1_euler requires canonical --ode-grid k4_front, got {args.ode_grid!r}!")
    if bool(args.p0_zero_noise) and (not bool(args.refine_p0)):
        raise ValueError("--p0-zero-noise 1 requires --refine-p0 1 !")
    for _nm, _v in (("res_alpha_p0", args.res_alpha_p0), ("res_alpha_p5", args.res_alpha_p5)):
        if (not math.isfinite(float(_v))) or float(_v) < 0.0:
            raise ValueError(f"--{_nm} must be finite >= 0.0 (negative means unset in eval!), got {_v!r}!")
    for _nm, _v in (("noise_scale_f", args.noise_scale_f), ("noise_scale_a_p0", args.noise_scale_a_p0), ("noise_scale_a_p5", args.noise_scale_a_p5), ("weight_decay", args.weight_decay)):
        if (not math.isfinite(float(_v))) or float(_v) < 0.0:
            raise ValueError(f"--{_nm} must be finite >= 0, got {_v!r}!")
    for _nm, _v in (("lr", args.lr), ("grad_clip", args.grad_clip)):
        if (not math.isfinite(float(_v))) or float(_v) <= 0.0:
            raise ValueError(f"--{_nm} must be finite > 0, got {_v!r}!")
    for _nm, _v in (("beta2", args.beta2), ("ema_decay", args.ema_decay)):
        if (not math.isfinite(float(_v))) or float(_v) <= 0.0 or float(_v) >= 1.0:
            raise ValueError(f"--{_nm} must be finite in (0, 1), got {_v!r}!")
    save_fracs_parsed: List[float] = []
    if not bool(args.build_c1_cache_only):
        raw_sf = args.save_fracs.strip()
        if not raw_sf:
            raw_sf = "0.5,1.0" if int(args.epochs) == 1 else "1.0,1.5,2.0"
            args.save_fracs = raw_sf
        save_fracs_parsed = sorted({float(x.strip()) for x in raw_sf.split(",") if x.strip()})
        if (not save_fracs_parsed) or any((not math.isfinite(f)) or f <= 0.0 or f > float(args.epochs) for f in save_fracs_parsed):
            raise ValueError(f"--save-fracs={args.save_fracs!r} must be finite in (0, epochs={args.epochs}]!")

    enforce_no_tf32_strict()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if bool(args.deterministic_train):
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            raise RuntimeError(
                f"--deterministic-train 1 requires CUBLAS_WORKSPACE_CONFIG in (':4096:8', ':16:8'), got {os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r}"
            )
        torch.set_num_threads(1)
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False); torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)

    use_dist = (not bool(args.eval_only_existing_ckpts)) or ("RANK" in os.environ and "WORLD_SIZE" in os.environ)
    dist_active = False
    if use_dist:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=120))
        dist_active = True
    try:
        from actionsketch.ckpt_io import checkpoint_mmap_enabled, fast_verify_enabled, is_sha256_digest, stage_ckpt_for_load, stage_shared_for_load

        af_path = Path(args.af_checkpoint).resolve(strict=True)
        staged_af_path = stage_shared_for_load(af_path)
        expected_af_sha = args.expected_af_checkpoint_sha256
        if expected_af_sha and not is_sha256_digest(expected_af_sha):
            raise ValueError("Invalid expected AF checkpoint SHA-256")
        af_checkpoint_file_sha256 = None
        if rank == 0:
            st = af_path.stat()
            unchanged = args.expected_af_stat == [st.st_size, st.st_mtime_ns]
            af_checkpoint_file_sha256 = expected_af_sha if expected_af_sha and fast_verify_enabled() and unchanged else _sha256_file_stream(staged_af_path)
            if expected_af_sha and af_checkpoint_file_sha256 != expected_af_sha:
                raise ValueError(f"AF checkpoint SHA-256 mismatch: {staged_af_path}")
        af_ck = torch.load(str(staged_af_path), map_location="cpu", weights_only=False, mmap=checkpoint_mmap_enabled(staged_af_path))
        if af_ck.get("schema_sha256") != SCHEMA_SHA256_V8:
            raise ValueError("AF schema mismatch!")
        af_args = af_ck.get("args", {}) if isinstance(af_ck.get("args"), dict) else {}
        full_split_diag = bool(
            af_ck.get("holdout_diag_in_sample", False)
            or af_ck.get("train_split") == "full"
            or af_args.get("split", "train") == "full"
            or args.split == "full"
        )
        if full_split_diag and (not bool(args.allow_full_split_diag)):
            raise ValueError("Full-split diagnostic mode requires --allow-full-split-diag 1")

        af_cfg_d = dict(af_ck["cfg"])
        if isinstance(af_cfg_d.get("sigma_a"), list):
            af_cfg_d["sigma_a"] = tuple(float(x) for x in af_cfg_d["sigma_a"])
        af_cfg = AFv8Config(**af_cfg_d)
        online_alpha = str(args.alpha_aug_mode) == "online_range"
        if online_alpha and (not bool(args.refine_p5)):
            raise ValueError("--alpha-aug-mode online_range requires --refine-p5 1!")
        c1_refine_p0 = bool(args.refine_p0)
        c1_refine_p5 = True if online_alpha else bool(args.refine_p5)
        c1_alpha_p0 = (1.0 if c1_refine_p0 else 0.0) if online_alpha else float(args.res_alpha_p0)
        c1_alpha_p5 = 1.0 if online_alpha else float(args.res_alpha_p5)
        if bool(af_cfg.action_lambda_cond):
            if (c1_refine_p0 and (bool(args.p0_zero_noise) or float(args.noise_scale_a_p0) <= 0.0)) or (
                c1_refine_p5 and float(args.noise_scale_a_p5) <= 0.0
            ):
                raise ValueError(
                    "Zero action noise (--p0-zero-noise 1 or --noise-scale-a-p*=0) is forbidden "
                    "for action_lambda_cond checkpoints in train_gripper.py (passes OOD/log(0) lambda=0)!"
                )
        if c1_refine_p0:
            validate_af_ckpt_for_dual_phase_p0(af_ck, af_cfg)
        if c1_refine_p5:
            validate_af_ckpt_for_paired_p5(af_ck, af_cfg)
        af_model = AFv8PairedBridgeFlowModel(af_cfg).to(device=device, dtype=torch.float32)
        _verify_ckpt_buffers(af_model, af_ck.get("model"), "AF")
        if "ema" not in af_ck or not isinstance(af_ck["ema"], dict) or "shadow" not in af_ck["ema"]:
            raise KeyError("AF checkpoint missing ema.shadow!")
        af_sh = af_ck["ema"]["shadow"]
        af_params = dict(af_model.named_parameters())
        if set(af_sh.keys()) != set(af_params.keys()):
            raise KeyError(
                f"AF EMA shadow key mismatch! missing={set(af_params)-set(af_sh)}, extra={set(af_sh)-set(af_params)}"
            )
        with torch.no_grad():
            for nm, p in af_params.items():
                v = af_sh[nm]
                if tuple(v.shape) != tuple(p.shape) or v.dtype != torch.float32 or (not torch.isfinite(v).all()):
                    raise ValueError(f"Invalid AF EMA tensor for {nm}: shape={tuple(v.shape)} dtype={v.dtype}")
                p.copy_(v.to(device=device, dtype=torch.float32))
        af_model.eval().requires_grad_(False)

        af_weights_sha256 = None
        if rank == 0 or not bool(args.u3_online) or not fast_verify_enabled():
            _af_h = hashlib.sha256()
            af_state = af_model.state_dict()
            for name in sorted(af_state):
                _af_h.update(name.encode("utf-8"))
                _af_h.update(af_state[name].detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
            af_weights_sha256 = _af_h.hexdigest()

        use_u3_online = bool(args.u3_online)
        if use_u3_online:
            if not bool(af_cfg.dual_horizon_10_5):
                raise ValueError("--u3-online 1 requires an AF checkpoint with dual_horizon_10_5=True!")
            if not online_alpha:
                raise ValueError("--u3-online 1 requires --alpha-aug-mode online_range!")
            if bool(args.p0_zero_noise):
                raise ValueError("--u3-online 1 forbids --p0-zero-noise 1!")
            validate_u3_online_noise_scale_a(
                args.noise_scale_a_p0,
                args.noise_scale_a_p5,
                refine_p0=c1_refine_p0,
                refine_p5=c1_refine_p5,
                support=(0.75, 1.0),
            )
            af_ode_contract = build_af_ode_contract_v3_online_for_gripper(
                ode_grid=args.ode_grid, ode_solver=args.ode_solver,
                res_alpha_p0=c1_alpha_p0, res_alpha_p5=c1_alpha_p5,
                noise_scale_f=args.noise_scale_f, noise_scale_a_p0=args.noise_scale_a_p0, noise_scale_a_p5=args.noise_scale_a_p5,
                refine_p0=c1_refine_p0, refine_p5=c1_refine_p5,
                antithetic_samples=int(args.antithetic_samples),
                use_ema=True,
                ttok_weights_sha256=str(af_ck["ttok_weights_sha256"]),
                noise_scale_a_support=(0.75, 1.0),
            )
        else:
            af_ode_contract = build_v2_af_ode_contract(
                ode_grid=args.ode_grid, ode_solver=args.ode_solver,
                res_alpha_p0=c1_alpha_p0, res_alpha_p5=c1_alpha_p5,
                noise_scale_f=args.noise_scale_f, noise_scale_a_p0=args.noise_scale_a_p0, noise_scale_a_p5=args.noise_scale_a_p5,
                p0_zero_noise=bool(args.p0_zero_noise), refine_p0=c1_refine_p0, refine_p5=c1_refine_p5,
                antithetic_samples=int(args.antithetic_samples), grip4_mode="state19_v31", state_mask_profile="full",
                executed_g4_source="none", ttok_weights_sha256=str(af_ck["ttok_weights_sha256"]),
                alpha_aug_mode=str(args.alpha_aug_mode),
            )

        stage1_dir = Path(args.stage1_dir).resolve(strict=True)
        ttok, ttok_doc = load_frozen_ttok(str(stage1_dir / "ttok_frozen.pt"), device=device)
        if ttok_doc["weights_sha256"] != af_ck["ttok_weights_sha256"]:
            raise ValueError("T_tok weights_sha256 mismatch vs frozen AF checkpoint!")
        holdout_path: Optional[Path] = Path(args.holdout_json_path) if str(args.holdout_json_path).strip() else None
        store = CalvinV8TripleStore(
            uD_cache_dir=stage1_dir / "uD_cache_calvin",
            ref_planner_cache_dir=Path(args.ref_cache_dir),
            expected_e_tok_sha256=str(ttok_doc["e_tok_sha256"]),
            expected_ttok_weights_sha256=str(ttok_doc["weights_sha256"]),
            store_kwargs={
                "calvin_stats_path": Path(args.calvin_stats_path),
                "holdout_json_path": holdout_path,
            },
        )
        if store.ref_p_open_mm is None:
            raise FileNotFoundError(f"p_open.npy missing from {args.ref_cache_dir}!")
        actual_frontend_manifest = compute_frozen_frontend_manifest(
            Path(args.planner_checkpoint),
            Path(args.dino_dir),
            Path(args.calvin_stats_path),
            holdout_path,
            expected=store.uD_manifest.get("frontend_manifest"),
        )
        if store.uD_manifest.get("frontend_manifest") != actual_frontend_manifest or af_ck.get("frontend_manifest") != actual_frontend_manifest:
            raise ValueError("frontend_manifest mismatch across live assets / u_D / AF checkpoint!")
        dino = FrozenDINOv3FrontendV61(dino_dir=Path(args.dino_dir), device=device, compile_static=False, dino_precision="fp32")
        wte_gpu = store.wte_weight_cpu.to(device=device, dtype=torch.float32)

        out_dir = Path(args.out_dir)
        c1_dir = Path(args.c1_cache_dir) if args.c1_cache_dir else (out_dir / "c1_fp64_cache")
        tr_a_end64_mm = None
        c1_man: Optional[Dict[str, Any]] = None
        tr_pos_lut: Optional[np.ndarray] = None
        stacking_ratio_p0 = 1.0
        stacking_ratio_p5 = 1.0
        if use_u3_online:
            tr_win_idx, ho_win_idx = _canonical_split_indices(store, args.split)
            if bool(args.eval_only_existing_ckpts):
                if dist_active:
                    dist.barrier()
                    dist.destroy_process_group()
                    dist_active = False
                if rank != 0:
                    return
                ckpt_dir = out_dir / "checkpoints"
                if not ckpt_dir.is_dir():
                    raise FileNotFoundError(f"Missing existing gripper checkpoints dir: {ckpt_dir}")
                cand_paths: List[Tuple[int, Path]] = []
                for p in sorted(ckpt_dir.glob("gripper_v2_step_*.pt")):
                    stem_s = p.stem.split("gripper_v2_step_")[-1]
                    if not stem_s.isdigit():
                        raise ValueError(f"Malformed gripper checkpoint filename: {p.name}")
                    cand_paths.append((int(stem_s), p))
                cand_paths.sort(key=lambda x: x[0])
                if len(cand_paths) != len(save_fracs_parsed):
                    raise ValueError(
                        f"--eval-only-existing-ckpts found {len(cand_paths)} checkpoints vs expected {len(save_fracs_parsed)} from save_fracs={save_fracs_parsed}!"
                    )
                g_models: Dict[str, AFv8GripperRefiner] = {}
                steps_map: Dict[str, int] = {}
                recorded_ws_set: set[int] = set()
                observed_bsz: Optional[int] = None
                observed_proprio: Optional[bool] = None
                for st_n, cp in cand_paths:
                    staged_cp = stage_ckpt_for_load(cp)
                    ck_g = torch.load(str(staged_cp), map_location="cpu", weights_only=False, mmap=checkpoint_mmap_enabled(staged_cp))
                    if ck_g.get("schema_sha256") != SCHEMA_SHA256_V8:
                        raise ValueError(f"Existing gripper ckpt {cp.name} schema_sha256 mismatch!")
                    if ck_g.get("gripper_schema_version") != GRIPPER_SCHEMA_VERSION_V3 or (not bool(ck_g.get("u3_online", False))):
                        raise ValueError(f"Existing gripper ckpt {cp.name} is not V3 U3-Online!")
                    if ck_g.get("frontend_manifest") != actual_frontend_manifest:
                        raise ValueError(f"Existing gripper ckpt {cp.name} frontend_manifest mismatch!")
                    if ck_g.get("af_weights_sha256") != af_weights_sha256:
                        raise ValueError(f"Existing gripper ckpt {cp.name} af_weights_sha256 mismatch!")
                    if not af_ode_contract_v2_matches(ck_g.get("af_ode_contract"), af_ode_contract):
                        raise ValueError(f"Existing gripper ckpt {cp.name} af_ode_contract mismatch!")
                    if int(ck_g.get("step", -1)) != int(st_n):
                        raise ValueError(f"Existing gripper ckpt {cp.name} internal step {ck_g.get('step')} != {st_n}!")
                    ck_g_cfg_raw = ck_g.get("cfg") or {}
                    ck_g_args_raw = ck_g.get("args") if isinstance(ck_g.get("args"), dict) else {}
                    ck_proprio = bool(ck_g_cfg_raw.get("use_proprio_width", False))
                    if ck_proprio != bool(args.use_proprio_width):
                        raise ValueError(
                            f"Existing gripper ckpt {cp.name} use_proprio_width={ck_proprio} != requested {bool(args.use_proprio_width)}!"
                        )
                    if observed_proprio is None:
                        observed_proprio = ck_proprio
                    elif observed_proprio != ck_proprio:
                        raise ValueError(f"Existing gripper ckpt {cp.name} inconsistent use_proprio_width across checkpoints!")
                    if str(ck_g_args_raw.get("alpha_aug_mode", "online_range")) != str(args.alpha_aug_mode):
                        raise ValueError(
                            f"Existing gripper ckpt {cp.name} alpha_aug_mode={ck_g_args_raw.get('alpha_aug_mode')!r} != {args.alpha_aug_mode!r}!"
                        )
                    ck_bsz = int(ck_g_args_raw.get("batch_size", args.batch_size))
                    if observed_bsz is None:
                        observed_bsz = ck_bsz
                    elif observed_bsz != ck_bsz:
                        raise ValueError(f"Existing gripper ckpt {cp.name} batch_size={ck_bsz} != {observed_bsz}!")
                    if isinstance(ck_g.get("world_size"), int) and (not isinstance(ck_g.get("world_size"), bool)) and int(ck_g["world_size"]) >= 1:
                        recorded_ws_set.add(int(ck_g["world_size"]))
                    gm = AFv8GripperRefiner(AFv8GripperConfig(**ck_g["cfg"])).to(device=device, dtype=torch.float32)
                    _verify_ckpt_buffers(gm, ck_g.get("model"), f"Existing Gripper step={st_n}")
                    g_sh = ck_g["ema"]["shadow"]
                    g_params = dict(gm.named_parameters())
                    if set(g_sh.keys()) != set(g_params.keys()):
                        raise KeyError(f"Existing gripper EMA key mismatch at step={st_n}!")
                    with torch.no_grad():
                        for k, p in g_params.items():
                            gv = g_sh[k]
                            if tuple(gv.shape) != tuple(p.shape) or gv.dtype != torch.float32 or (not torch.isfinite(gv).all()):
                                raise ValueError(f"Invalid existing gripper EMA tensor {k} at step={st_n}!")
                            p.copy_(gv.to(device=device, dtype=torch.float32))
                    gm.eval().requires_grad_(False)
                    tag = f"step_{st_n:06d}"
                    g_models[tag] = gm
                    steps_map[tag] = st_n
                eff_bsz = int(observed_bsz if observed_bsz is not None else args.batch_size)
                actual_steps = [st_n for st_n, _ in cand_paths]
                if len(recorded_ws_set) > 1:
                    raise ValueError(f"Existing gripper checkpoints disagree on world_size: {sorted(recorded_ws_set)}!")
                if len(recorded_ws_set) == 1:
                    rec_world_size = next(iter(recorded_ws_set))
                else:
                    matched_ws = []
                    for cand_ws in range(1, 257):
                        spe_c = len(tr_win_idx) // (eff_bsz * cand_ws)
                        if spe_c <= 0:
                            break
                        exp_c = sorted({max(1, int(math.ceil(f * spe_c))) for f in save_fracs_parsed})
                        if exp_c == actual_steps:
                            matched_ws.append(cand_ws)
                    if len(matched_ws) != 1:
                        raise ValueError(
                            f"Cannot uniquely infer training world_size from existing save_steps={actual_steps} "
                            f"(n_train={len(tr_win_idx)}, bsz={eff_bsz}, matched={matched_ws})!"
                        )
                    rec_world_size = matched_ws[0]
                spe_verify = len(tr_win_idx) // (eff_bsz * rec_world_size)
                exp_steps_verify = sorted({max(1, int(math.ceil(f * spe_verify))) for f in save_fracs_parsed})
                if actual_steps != exp_steps_verify:
                    raise ValueError(
                        f"Existing gripper save_steps={actual_steps} != expected {exp_steps_verify} "
                        f"for n_train={len(tr_win_idx)}, bsz={eff_bsz}, world_size={rec_world_size}!"
                    )
                ho_res, ho_mae_p0, ho_mae_p5 = evaluate_dual_phase_holdout_u3_online(
                    g_models,
                    af_model,
                    dino,
                    ttok,
                    store,
                    wte_gpu,
                    device,
                    ho_win_indices=ho_win_idx,
                    ode_grid=ODE_GRIDS_V8[args.ode_grid],
                    ode_solver=args.ode_solver,
                    noise_scale_f=args.noise_scale_f,
                    noise_scale_a_p0=args.noise_scale_a_p0,
                    noise_scale_a_p5=args.noise_scale_a_p5,
                    refine_p0=c1_refine_p0,
                    refine_p5=c1_refine_p5,
                    antithetic_samples=int(args.antithetic_samples),
                    eval_alpha_p0=(float(args.res_alpha_p0) if bool(args.refine_p0) else 0.0),
                    eval_alpha_p5=(float(args.res_alpha_p5) if bool(args.refine_p5) else 0.0),
                )
                n_tr_diag = min(len(ho_win_idx), len(tr_win_idx))
                tr_diag_pos = np.unique(np.linspace(0, len(tr_win_idx) - 1, num=n_tr_diag, dtype=np.int64))
                tr_diag_idx = tr_win_idx[tr_diag_pos]
                tr_mae_clean_p0, tr_mae_clean_p5 = measure_clean_af_mae_u3_online(
                    af_model,
                    dino,
                    ttok,
                    store,
                    wte_gpu,
                    device,
                    win_indices=tr_diag_idx,
                    ode_grid=ODE_GRIDS_V8[args.ode_grid],
                    ode_solver=args.ode_solver,
                    noise_scale_f=args.noise_scale_f,
                    noise_scale_a_p0=args.noise_scale_a_p0,
                    noise_scale_a_p5=args.noise_scale_a_p5,
                    refine_p0=c1_refine_p0,
                    refine_p5=c1_refine_p5,
                    antithetic_samples=int(args.antithetic_samples),
                )
                stacking_ratio_p0 = ho_mae_p0 / max(1e-12, tr_mae_clean_p0)
                stacking_ratio_p5 = ho_mae_p5 / max(1e-12, tr_mae_clean_p5)
                ho_res["tr_af_mae_p0_clean"] = float(tr_mae_clean_p0)
                ho_res["tr_af_mae_p5_clean"] = float(tr_mae_clean_p5)
                ho_res["tr_af_mae_p0_online_aug"] = None
                ho_res["tr_af_mae_p5_online_aug"] = None
                ho_res["diag_backfilled_from_existing_ckpts"] = True
                for tag, st_n in steps_map.items():
                    ho_res["checkpoints"][tag]["step"] = st_n
                gate = select_gripper_v2_fixed_dp_gate(
                    eval_scope=ho_res["eval_scope"],
                    checkpoints_res=ho_res["checkpoints"],
                    stacking_ratio_p0=float(stacking_ratio_p0),
                    stacking_ratio_p5=float(stacking_ratio_p5),
                    max_stacking_mae_ratio=1.25,
                    full_split_diag=full_split_diag,
                    fixed_decode_key=str(ho_res["fixed_decode_key"]),
                )
                ho_res["stacking_ratio_p0_requested_epochs"] = float(stacking_ratio_p0)
                ho_res["stacking_ratio_p5_requested_epochs"] = float(stacking_ratio_p5)
                ho_res["schema_sha256"] = SCHEMA_SHA256_V8
                ho_res["af_weights_sha256"] = af_weights_sha256
                ho_res["af_checkpoint_file_sha256"] = af_checkpoint_file_sha256
                ho_res["trained_file_sha256"] = {cp.name: _sha256_file_stream(cp) for _, cp in cand_paths}
                ho_res["af_ode_contract"] = af_ode_contract
                ho_res["use_proprio_width"] = bool(observed_proprio)
                ho_res["alpha_aug_mode"] = str(args.alpha_aug_mode)
                ho_res["u3_online"] = True
                ho_res["world_size"] = int(rec_world_size)
                ho_res["resume_capability"] = "eval_snapshot_only_restart_on_mid_epoch_interrupt"
                ho_res["selection_gate"] = gate
                sum_name = "gripper_v2_diag_summary.json" if full_split_diag else "gripper_v2_holdout_summary.json"
                tmp_sum = out_dir / f".{sum_name}.tmp"
                tmp_sum.write_text(json.dumps(ho_res, indent=2), encoding="utf-8")
                os.replace(str(tmp_sum), str(out_dir / sum_name))
                print(f"[Gripper v2 DIAG BACKFILL -> {sum_name}] {json.dumps(gate)}", flush=True)
                return
            af_is_unc = str(getattr(af_cfg, "action_target_mode", "aff6_unclipped")) == "aff6_unclipped"
            if af_is_unc:
                from actionsketch.schema import compute_aff6_phys_bounds_fp64
                _u_lo6, _u_hi6 = compute_aff6_phys_bounds_fp64(store.q01_6, store.q99_6)
                u_lo6_t = torch.from_numpy(_u_lo6).to(device=device, dtype=torch.float64).view(1, 1, MOTION_DIM)
                u_hi6_t = torch.from_numpy(_u_hi6).to(device=device, dtype=torch.float64).view(1, 1, MOTION_DIM)
            else:
                u_lo6_t = None
                u_hi6_t = None
        else:
            man_p = c1_dir / "c1_manifest.json"
            building_cache = not man_p.is_file()
            if building_cache:
                build_c1_fp64_cache_ddp(
                    cache_dir=c1_dir, af_model=af_model, dino=dino, ttok=ttok, store=store, wte_gpu=wte_gpu,
                    device=device, rank=rank, world_size=world_size, split=args.split, epochs=args.epochs,
                    batch_size=args.cache_batch_size, ode_grid=ODE_GRIDS_V8[args.ode_grid], ode_solver=args.ode_solver,
                    res_alpha_p0=c1_alpha_p0, res_alpha_p5=c1_alpha_p5, noise_scale_f=args.noise_scale_f,
                    noise_scale_a_p0=args.noise_scale_a_p0, noise_scale_a_p5=args.noise_scale_a_p5,
                    p0_zero_noise=bool(args.p0_zero_noise), refine_p0=c1_refine_p0, refine_p5=c1_refine_p5,
                    antithetic_samples=int(args.antithetic_samples), base_seed=args.seed,
                    af_weights_sha256=af_weights_sha256, af_cfg=af_ck.get("cfg"), af_ode_contract=af_ode_contract,
                    frontend_manifest=actual_frontend_manifest,
                )

            c1_err_msg: Optional[str] = None
            c1_loaded = None
            try:
                c1_loaded = validate_and_load_c1_cache(
                    cache_dir=c1_dir, store=store, split=args.split, requested_epochs=int(args.epochs), base_seed=int(args.seed),
                    af_weights_sha256=af_weights_sha256, af_cfg=af_ck.get("cfg"), af_ode_contract=af_ode_contract,
                    frontend_manifest=actual_frontend_manifest, verify_payload_hashes=(rank == 0 and (not building_cache or not fast_verify_enabled())),
                )
            except Exception as exc:
                c1_err_msg = f"[rank {rank}] {type(exc).__name__}: {exc}"
            ok_flag = torch.tensor([0 if c1_err_msg is not None else 1], device=device, dtype=torch.int32)
            dist.all_reduce(ok_flag, op=dist.ReduceOp.MIN)
            if int(ok_flag.item()) == 0:
                raise RuntimeError(
                    c1_err_msg if c1_err_msg is not None else f"[rank {rank}] Peer rank failed C1 cache validation; aborting synchronized DDP cleanly."
                )
            assert c1_loaded is not None
            c1_man, tr_pos_lut, tr_win_idx, ho_win_idx, stacking_ratio_p0, stacking_ratio_p5 = c1_loaded
            dist.barrier()
            if bool(args.build_c1_cache_only):
                return

            del af_model, ttok
            torch.cuda.empty_cache()
            tr_a_end64_mm = np.load(str(c1_dir / str(c1_man["train_file"])), mmap_mode="r")

        g_dual_h = bool(use_u3_online and getattr(af_cfg, "dual_horizon_10_5", False))
        g_cfg = AFv8GripperConfig(
            static_view_drop=float(args.static_view_drop),
            use_phase_bit=True,
            use_proprio_width=bool(args.use_proprio_width),
            dual_horizon_10_5=g_dual_h,
        )
        torch.manual_seed(args.seed + 777); np.random.seed(args.seed + 777)
        g_model = AFv8GripperRefiner(g_cfg).to(device=device, dtype=torch.float32)
        for p in g_model.parameters():
            dist.broadcast(p.data, src=0)
        torch.manual_seed(args.seed + 10007 * rank + 999)
        torch.cuda.manual_seed(args.seed + 10007 * rank + 999)

        ddp_g = DDP(
            GripperDualPhaseLossWrapper(g_model),
            device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False,
            bucket_cap_mb=25, gradient_as_bucket_view=False,
        )
        ema = EMAModelFp32V8(g_model, decay=args.ema_decay) if rank == 0 else None

        loader = PrefetchedCalvinV8Loader(
            store, split=args.split, batch_size=args.batch_size, rank=rank, world_size=world_size,
            seed=args.seed, pin_memory=True, cuda_device_idx=local_rank, load_t10=False, load_uD=use_u3_online,
        )
        total_steps = loader.steps_per_epoch * int(args.epochs)
        if loader.steps_per_epoch <= 0 or total_steps <= 0:
            raise ValueError(
                f"Global batch size ({args.batch_size} x {world_size}) exceeds split windows -> steps_per_epoch={loader.steps_per_epoch}!"
            )
        save_steps = sorted({max(1, int(math.ceil(f * loader.steps_per_epoch))) for f in save_fracs_parsed})
        if (not save_steps) or any(s > total_steps for s in save_steps):
            raise ValueError(f"Invalid save_steps={save_steps} vs total_steps={total_steps}!")
        opt = torch.optim.AdamW(
            build_gripper_optimizer_param_groups(g_model, weight_decay=args.weight_decay),
            lr=args.lr, betas=(0.9, float(args.beta2)), eps=1e-8, foreach=False, fused=False,
        )

        ckpt_dir = out_dir / "checkpoints"
        metrics_f = None
        wb_logger = None
        if rank == 0:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "gripper_v2_diag_summary.json").unlink(missing_ok=True)
            (out_dir / "gripper_v2_holdout_summary.json").unlink(missing_ok=True)
            metrics_f = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")
            wb_dir_env = os.environ.get("SWANLAB_LOG_DIR", "").strip()
            wb_logger = OptionalWandbLogger(
                enabled=True,
                project="ActionSketch",
                run_name=f"gripper_v31_{out_dir.name}",
                group="gripper_v31",
                config={"cfg": asdict(g_cfg), "args": vars(args), "total_steps": int(total_steps), "u3_online": use_u3_online},
                save_dir=Path(wb_dir_env) if wb_dir_env else (out_dir / "swanlog"),
            )
            print(
                f"[Gripper {'U3-Online' if use_u3_online else 'v2 C1'} TRAIN] params={sum(p.numel() for p in g_model.parameters()):,} "
                f"dual10_5={g_cfg.dual_horizon_10_5} proprio_width={g_cfg.use_proprio_width} sdrop={g_cfg.static_view_drop} "
                f"pad=({args.pad_static},{args.pad_wrist}) photo={args.photometric_prob} steps={total_steps} save={save_steps}",
                flush=True,
            )

        rng_aug0 = torch.Generator(device=device).manual_seed(args.seed + 4001 * rank + 19)
        rng_aug5 = torch.Generator(device=device).manual_seed(args.seed + 4001 * rank + 59)
        rng_sd0 = torch.Generator(device=device).manual_seed(args.seed + 5003 * rank + 29)
        rng_sd5 = torch.Generator(device=device).manual_seed(args.seed + 5003 * rank + 69)
        rng_alpha = torch.Generator(device=device).manual_seed(args.seed + 6007 * rank + 37)
        rng_nsa = torch.Generator(device=device).manual_seed(args.seed + 7001 * rank + 41)
        rng_ode0 = torch.Generator(device=device).manual_seed(args.seed + 8009 * rank + 43)
        rng_ode5 = torch.Generator(device=device).manual_seed(args.seed + 9001 * rank + 47)

        tr_af_mae_acc = torch.zeros(4, device=device, dtype=torch.float64)
        saved_ckpts: List[Tuple[int, Path]] = []
        g_step = 0
        t_start = time.time()
        for ep in range(int(args.epochs)):
            ddp_g.train()
            for batch in loader.iter_epoch(epoch=ep):
                g_step += 1
                lr_now = args.lr * _lr_mult(g_step, total_steps, args.warmup_steps)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                B = int(batch["A_D_5"].shape[0])
                st0 = resize_224_bilinear_u8_to_f32(batch["t0_static_u8"].to(device, non_blocking=True))
                wr0 = resize_224_bilinear_u8_to_f32(batch["t0_wrist_u8"].to(device, non_blocking=True))
                st5 = resize_224_bilinear_u8_to_f32(batch["t5_static_u8"].to(device, non_blocking=True))
                wr5 = resize_224_bilinear_u8_to_f32(batch["t5_wrist_u8"].to(device, non_blocking=True))

                st0_a, wr0_a, dy_s0, dx_s0, dy_w0, dx_w0 = _augment_pair_vectorized(
                    st0, wr0, pad_static=int(args.pad_static), pad_wrist=int(args.pad_wrist),
                    photometric_prob=float(args.photometric_prob), generator=rng_aug0,
                )
                st5_a, wr5_a, dy_s5, dx_s5, dy_w5, dx_w5 = _augment_pair_vectorized(
                    st5, wr5, pad_static=int(args.pad_static), pad_wrist=int(args.pad_wrist),
                    photometric_prob=float(args.photometric_prob), generator=rng_aug5,
                )

                with torch.no_grad():
                    h_a = dino.encode_l12_batch(torch.cat([st0_a, wr0_a, st5_a, wr5_a], dim=0))
                    z0_a = torch.cat([h_a[0 * B : 1 * B], h_a[1 * B : 2 * B]], dim=1).contiguous()
                    z5_a = torch.cat([h_a[2 * B : 3 * B], h_a[3 * B : 4 * B]], dim=1).contiguous()

                instr_ids = batch["instr_ids"].to(device, non_blocking=True)
                instr_valid = batch["instr_valid"].to(device, non_blocking=True)
                ids_safe = torch.where(instr_valid, instr_ids, torch.zeros_like(instr_ids))
                wte = torch.where(instr_valid.unsqueeze(-1), F.embedding(ids_safe, wte_gpu), torch.zeros((B, instr_ids.shape[1], wte_gpu.shape[1]), device=device))

                ad0_64 = (batch["A_D_10"] if g_dual_h else batch["A_D_0"]).to(device=device, dtype=torch.float64, non_blocking=True)
                ad5_64 = batch["A_D_5"].to(device=device, dtype=torch.float64, non_blocking=True)
                if use_u3_online:
                    ns_a_0_t64 = torch.where(
                        torch.rand((B,), device=device, generator=rng_nsa) < 0.5,
                        torch.full((B,), 0.75, device=device, dtype=torch.float64),
                        torch.full((B,), 1.0, device=device, dtype=torch.float64),
                    )
                    ns_a_5_t64 = torch.where(
                        torch.rand((B,), device=device, generator=rng_nsa) < 0.5,
                        torch.full((B,), 0.75, device=device, dtype=torch.float64),
                        torch.full((B,), 1.0, device=device, dtype=torch.float64),
                    )
                    ae0_64, ae5_64 = online_frozen_af_dual_phase_step(
                        af_model, ttok, z0_a=z0_a, z5_a=z5_a,
                        dy_s0=dy_s0, dx_s0=dx_s0, dy_w0=dy_w0, dx_w0=dx_w0,
                        dy_s5=dy_s5, dx_s5=dx_s5, dy_w5=dy_w5, dx_w5=dx_w5,
                        batch=batch, wte=wte, instr_valid=instr_valid,
                        ode_grid=ODE_GRIDS_V8[args.ode_grid], ode_solver=args.ode_solver,
                        noise_scale_f=args.noise_scale_f,
                        ns_a_0_t64=ns_a_0_t64, ns_a_5_t64=ns_a_5_t64,
                        refine_p0=c1_refine_p0, refine_p5=c1_refine_p5,
                        antithetic_samples=int(args.antithetic_samples),
                        rng_ode0=rng_ode0, rng_ode5=rng_ode5, device=device,
                    )
                    with torch.no_grad():
                        _t0 = (batch["A_exec_phys_10" if g_dual_h else "A_exec_phys_0"] if af_is_unc else batch["A_star_clip_10" if g_dual_h else "A_star_clip_0"]).to(device=device, dtype=torch.float64)
                        _t5 = (batch["A_exec_phys_5"] if af_is_unc else batch["A_star_clip_5"]).to(device=device, dtype=torch.float64)
                        _c0 = torch.clamp(ae0_64, min=u_lo6_t, max=u_hi6_t) if af_is_unc else ae0_64.clamp(-1.0, 1.0)
                        _c5 = torch.clamp(ae5_64, min=u_lo6_t, max=u_hi6_t) if af_is_unc else ae5_64.clamp(-1.0, 1.0)
                        tr_af_mae_acc[0] += (_c0 - _t0).abs().sum()
                        tr_af_mae_acc[1] += float(ae0_64.numel())
                        tr_af_mae_acc[2] += (_c5 - _t5).abs().sum()
                        tr_af_mae_acc[3] += float(ae5_64.numel())
                else:
                    assert tr_pos_lut is not None and tr_a_end64_mm is not None
                    wids_np = batch["window_idx"].numpy()
                    if (wids_np < 0).any() or (wids_np >= len(tr_pos_lut)).any():
                        raise ValueError(f"Training window_idx out of valid [0, {len(tr_pos_lut)}) range!")
                    pos = tr_pos_lut[wids_np]
                    if (pos < 0).any():
                        raise ValueError("Training window_idx missing from C1 cache!")
                    a_end_pair = torch.from_numpy(np.array(tr_a_end64_mm[ep, pos], dtype=np.float64, copy=True)).to(device, non_blocking=True)
                    ae0_64 = a_end_pair[:, 0]
                    ae5_64 = a_end_pair[:, 1]

                if online_alpha:
                    u_m0 = torch.rand((B,), device=device, generator=rng_alpha)
                    u_v0 = torch.rand((B,), device=device, generator=rng_alpha)
                    a0_w = torch.where(
                        u_m0 < 0.35,
                        torch.zeros((B,), device=device, dtype=torch.float32),
                        torch.where(u_m0 < 0.50, torch.ones((B,), device=device, dtype=torch.float32), u_v0),
                    ).to(torch.float64)
                    u_m5 = torch.rand((B,), device=device, generator=rng_alpha)
                    u_v5 = 0.5 + 0.7 * torch.rand((B,), device=device, generator=rng_alpha)
                    a5_w = torch.where(u_m5 < 0.50, torch.ones((B,), device=device, dtype=torch.float32), u_v5).to(torch.float64)
                    ae0_64 = ad0_64 + a0_w.view(B, 1, 1) * (ae0_64 - ad0_64)
                    ae5_64 = ad5_64 + a5_w.view(B, 1, 1) * (ae5_64 - ad5_64)

                ell0 = compute_ell_g_prior_from_p_open_fp64(
                    batch["p_open_10" if g_dual_h else "p_open_0"].to(device, non_blocking=True),
                    prior_eps=g_cfg.prior_eps, prior_clip=g_cfg.prior_clip,
                )
                ell5 = compute_ell_g_prior_from_p_open_fp64(
                    batch["p_open_5"].to(device, non_blocking=True),
                    prior_eps=g_cfg.prior_eps, prior_clip=g_cfg.prior_clip,
                )

                vv0 = torch.ones((B, DINO_TOTAL_TOKENS), device=device, dtype=torch.bool)
                vv5 = torch.ones((B, DINO_TOTAL_TOKENS), device=device, dtype=torch.bool)
                vv0[:, :DINO_VIEW_TOKENS] = (~(torch.rand((B,), device=device, generator=rng_sd0) < g_cfg.static_view_drop)).unsqueeze(1)
                vv5[:, :DINO_VIEW_TOKENS] = (~(torch.rand((B,), device=device, generator=rng_sd5) < g_cfg.static_view_drop)).unsqueeze(1)

                of0, wv0 = extract_open_frac_fp64_to_fp32(
                    batch["state7_t0_f64"].to(device, non_blocking=True),
                    batch["state7_t0_valid"].to(device, non_blocking=True),
                )
                of5, wv5 = extract_open_frac_fp64_to_fp32(
                    batch["state7_t5_f64"].to(device, non_blocking=True),
                    batch["state7_t5_valid"].to(device, non_blocking=True),
                )
                opt.zero_grad(set_to_none=True)
                out = ddp_g(
                    Z_0_aug=z0_a, vis_valid_0=vv0, dy_s0=dy_s0, dx_s0=dx_s0, dy_w0=dy_w0, dx_w0=dx_w0,
                    Z_5_aug=z5_a, vis_valid_5=vv5, dy_s5=dy_s5, dx_s5=dx_s5, dy_w5=dy_w5, dx_w5=dx_w5,
                    instr_wte=wte, instr_valid=instr_valid,
                    A_D0_64=ad0_64, A_end0_64=ae0_64, ell_D0_64=ell0,
                    g_star_0=batch["g_star_10" if g_dual_h else "g_star_0"].to(device, non_blocking=True),
                    A_D5_64=ad5_64, A_end5_64=ae5_64, ell_D5_64=ell5,
                    g_star_5=batch["g_star_5"].to(device, non_blocking=True),
                    open_frac_0=of0, width_valid_0=wv0, open_frac_5=of5, width_valid_5=wv5,
                )
                loss = out["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(g_model.parameters(), args.grad_clip, foreach=False, error_if_nonfinite=True)
                opt.step()
                if ema is not None:
                    ema.update(g_model)

                if rank == 0 and (g_step % args.log_every == 0 or g_step == total_steps):
                    el = (time.time() - t_start) / 60.0
                    l_v = float(loss.item())
                    b0_v = float(out["bce_p0"].item())
                    b5_v = float(out["bce_p5"].item())
                    d_v = float(out["delta_abs_mean"].item())
                    print(
                        f"[Gripper v2 {g_step:05d}/{total_steps:05d}] loss={l_v:.5f} "
                        f"bce0={b0_v:.5f} bce5={b5_v:.5f} "
                        f"|d|={d_v:.4f} lr={lr_now:.2e} el={el:.1f}m",
                        flush=True,
                    )
                    if metrics_f is not None:
                        metrics_f.write(
                            json.dumps(
                                {
                                    "step": int(g_step),
                                    "loss": round(l_v, 6),
                                    "bce_p0": round(b0_v, 6),
                                    "bce_p5": round(b5_v, 6),
                                    "delta_abs_mean": round(d_v, 5),
                                    "lr": float(lr_now),
                                    "elapsed_min": round(el, 2),
                                }
                            )
                            + "\n"
                        )
                        metrics_f.flush()
                    if wb_logger is not None:
                        wb_logger.log(
                            {
                                "train/loss": l_v,
                                "train/bce_p0": b0_v,
                                "train/bce_p5": b5_v,
                                "train/delta_abs_mean": d_v,
                                "train/lr": lr_now,
                            },
                            step=g_step,
                        )
                if g_step in save_steps:
                    dist.barrier()
                    if rank == 0:
                        assert ema is not None
                        cp = ckpt_dir / f"gripper_v2_step_{g_step:06d}.pt"
                        tmp_cp = cp.with_name(f".{cp.name}.{os.getpid()}.{time.time_ns()}.tmp")
                        torch.save(
                            {
                                "gripper_schema_version": (GRIPPER_SCHEMA_VERSION_V3 if use_u3_online else GRIPPER_SCHEMA_VERSION_V2),
                                "schema_sha256": SCHEMA_SHA256_V8,
                                "frontend_manifest": actual_frontend_manifest,
                                "af_checkpoint": str(af_path),
                                "af_weights_sha256": af_weights_sha256,
                                "af_ode_contract": af_ode_contract,
                                "af_cfg": af_ck.get("cfg"),
                                "u3_online": bool(use_u3_online),
                                "cfg": asdict(g_cfg),
                                "args": vars(args),
                                "step": int(g_step),
                                "world_size": int(world_size),
                                "resume_capability": "eval_snapshot_only_restart_on_mid_epoch_interrupt",
                                "model": {k: v.detach().cpu().to(torch.float32) for k, v in g_model.state_dict().items()},
                                "ema": ema.state_dict(),
                            },
                            str(tmp_cp),
                        )
                        os.replace(str(tmp_cp), str(cp))
                        saved_ckpts.append((g_step, cp))
                    dist.barrier()

        if use_u3_online:
            dist.all_reduce(tr_af_mae_acc, op=dist.ReduceOp.SUM)
        dist.barrier()
        dist.destroy_process_group()
        dist_active = False

        if rank == 0 and saved_ckpts:
            g_models = {}
            steps_map = {}
            for st_n, cp in saved_ckpts:
                staged_cp = stage_ckpt_for_load(cp)
                ck_g = torch.load(str(staged_cp), map_location="cpu", weights_only=False, mmap=checkpoint_mmap_enabled(staged_cp))
                gm = AFv8GripperRefiner(AFv8GripperConfig(**ck_g["cfg"])).to(device=device, dtype=torch.float32)
                _verify_ckpt_buffers(gm, ck_g.get("model"), f"Saved Gripper step={st_n}")
                g_sh = ck_g["ema"]["shadow"]
                g_params = dict(gm.named_parameters())
                if set(g_sh.keys()) != set(g_params.keys()):
                    raise KeyError(f"Saved gripper EMA key mismatch at step={st_n}!")
                with torch.no_grad():
                    for k, p in g_params.items():
                        gv = g_sh[k]
                        if tuple(gv.shape) != tuple(p.shape) or gv.dtype != torch.float32 or (not torch.isfinite(gv).all()):
                            raise ValueError(f"Invalid saved gripper EMA tensor {k} at step={st_n}!")
                        p.copy_(gv.to(device=device, dtype=torch.float32))
                gm.eval().requires_grad_(False)
                tag = f"step_{st_n:06d}"
                g_models[tag] = gm
                steps_map[tag] = st_n
            if use_u3_online:
                ho_res, ho_mae_p0, ho_mae_p5 = evaluate_dual_phase_holdout_u3_online(
                    g_models,
                    af_model,
                    dino,
                    ttok,
                    store,
                    wte_gpu,
                    device,
                    ho_win_indices=ho_win_idx,
                    ode_grid=ODE_GRIDS_V8[args.ode_grid],
                    ode_solver=args.ode_solver,
                    noise_scale_f=args.noise_scale_f,
                    noise_scale_a_p0=args.noise_scale_a_p0,
                    noise_scale_a_p5=args.noise_scale_a_p5,
                    refine_p0=c1_refine_p0,
                    refine_p5=c1_refine_p5,
                    antithetic_samples=int(args.antithetic_samples),
                    eval_alpha_p0=(float(args.res_alpha_p0) if bool(args.refine_p0) else 0.0),
                    eval_alpha_p5=(float(args.res_alpha_p5) if bool(args.refine_p5) else 0.0),
                )
                tr_mae_online_p0 = float(tr_af_mae_acc[0].item()) / max(1.0, float(tr_af_mae_acc[1].item()))
                tr_mae_online_p5 = float(tr_af_mae_acc[2].item()) / max(1.0, float(tr_af_mae_acc[3].item()))
                n_tr_diag = min(len(ho_win_idx), len(tr_win_idx))
                tr_diag_pos = np.unique(np.linspace(0, len(tr_win_idx) - 1, num=n_tr_diag, dtype=np.int64))
                tr_diag_idx = tr_win_idx[tr_diag_pos]
                tr_mae_clean_p0, tr_mae_clean_p5 = measure_clean_af_mae_u3_online(
                    af_model,
                    dino,
                    ttok,
                    store,
                    wte_gpu,
                    device,
                    win_indices=tr_diag_idx,
                    ode_grid=ODE_GRIDS_V8[args.ode_grid],
                    ode_solver=args.ode_solver,
                    noise_scale_f=args.noise_scale_f,
                    noise_scale_a_p0=args.noise_scale_a_p0,
                    noise_scale_a_p5=args.noise_scale_a_p5,
                    refine_p0=c1_refine_p0,
                    refine_p5=c1_refine_p5,
                    antithetic_samples=int(args.antithetic_samples),
                )
                stacking_ratio_p0 = ho_mae_p0 / max(1e-12, tr_mae_clean_p0)
                stacking_ratio_p5 = ho_mae_p5 / max(1e-12, tr_mae_clean_p5)
                ho_res["tr_af_mae_p0_clean"] = float(tr_mae_clean_p0)
                ho_res["tr_af_mae_p5_clean"] = float(tr_mae_clean_p5)
                ho_res["tr_af_mae_p0_online_aug"] = float(tr_mae_online_p0)
                ho_res["tr_af_mae_p5_online_aug"] = float(tr_mae_online_p5)
            else:
                assert c1_man is not None
                ho_a_end64 = np.load(str(c1_dir / str(c1_man["holdout_file"])))
                ho_res = evaluate_dual_phase_holdout_v2(
                    g_models,
                    dino,
                    store,
                    wte_gpu,
                    device,
                    ho_a_end64=ho_a_end64,
                    ho_win_indices=ho_win_idx,
                    eval_alpha_p0=((float(args.res_alpha_p0) if bool(args.refine_p0) else 0.0) if online_alpha else None),
                    eval_alpha_p5=((float(args.res_alpha_p5) if bool(args.refine_p5) else 0.0) if online_alpha else None),
                )
            for tag, st_n in steps_map.items():
                ho_res["checkpoints"][tag]["step"] = st_n
            gate = select_gripper_v2_fixed_dp_gate(
                eval_scope=ho_res["eval_scope"],
                checkpoints_res=ho_res["checkpoints"],
                stacking_ratio_p0=float(stacking_ratio_p0),
                stacking_ratio_p5=float(stacking_ratio_p5),
                max_stacking_mae_ratio=1.25,
                full_split_diag=full_split_diag,
                fixed_decode_key=str(ho_res["fixed_decode_key"]),
            )
            ho_res["stacking_ratio_p0_requested_epochs"] = float(stacking_ratio_p0)
            ho_res["stacking_ratio_p5_requested_epochs"] = float(stacking_ratio_p5)
            ho_res["schema_sha256"] = SCHEMA_SHA256_V8
            ho_res["af_weights_sha256"] = af_weights_sha256
            ho_res["af_checkpoint_file_sha256"] = af_checkpoint_file_sha256
            ho_res["trained_file_sha256"] = {}
            ho_res["trained_file_stat"] = {}
            for _, cp in saved_ckpts:
                info = cp.stat()
                ho_res["trained_file_sha256"][cp.name] = _sha256_file_stream(cp)
                ho_res["trained_file_stat"][cp.name] = [info.st_size, info.st_mtime_ns]
            ho_res["af_ode_contract"] = af_ode_contract
            ho_res["use_proprio_width"] = bool(args.use_proprio_width)
            ho_res["alpha_aug_mode"] = str(args.alpha_aug_mode)
            ho_res["u3_online"] = bool(use_u3_online)
            ho_res["world_size"] = int(world_size)
            ho_res["resume_capability"] = "eval_snapshot_only_restart_on_mid_epoch_interrupt"
            ho_res["selection_gate"] = gate
            sum_name = "gripper_v2_diag_summary.json" if full_split_diag else "gripper_v2_holdout_summary.json"
            tmp_sum = out_dir / f".{sum_name}.tmp"
            tmp_sum.write_text(json.dumps(ho_res, indent=2), encoding="utf-8")
            os.replace(str(tmp_sum), str(out_dir / sum_name))
            print(f"[Gripper v2 DIAG GATE -> {sum_name}] {json.dumps(gate)}", flush=True)
    finally:
        if "wb_logger" in locals() and wb_logger is not None:
            wb_logger.finish()
        if "metrics_f" in locals() and metrics_f is not None:
            metrics_f.close()
        if dist_active and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
