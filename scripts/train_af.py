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
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
    "TMPDIR": "/tmp",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "PYTHONHASHSEED": "0",
    "NVIDIA_TF32_OVERRIDE": "0",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}.items():
    os.environ.setdefault(_k, _v)

_RANK_ENV = int(os.environ.get("RANK", "0"))
_JOB_TAG = os.environ.get("AF_CACHE_TAG", f"v8_p{os.getppid()}")
os.environ["TRITON_CACHE_DIR"] = f"/tmp/triton_{_JOB_TAG}_r{_RANK_ENV}"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/inductor_{_JOB_TAG}_r{_RANK_ENV}"
os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)
os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)

import argparse
from dataclasses import asdict
import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from actionsketch.calvin_dataset import CalvinV8TripleStore, PrefetchedCalvinV8Loader
from actionsketch.losses import (
    augment_pair_synced_images_v8,
    augment_triple_synced_images_v8,
    compute_v8_paired_bridge_loss,
)
from actionsketch.model import (
    AFv8Config,
    AFv8PairedBridgeFlowModel,
    EMAModelFp32V8,
    build_optimizer_param_groups_v8,
    load_parent_w0_matching,
)
from actionsketch.schema import (
    CALVIN_UNCLIPPED_SNR_REF_FULL,
    GLOBAL_S_A,
    GLOBAL_S_A_UNCLIPPED,
    GLOBAL_S_A_UNCLIPPED_FULL,
    HORIZON,
    MOTION_DIM,
    ODE_GRIDS_V8,
    OptionalWandbLogger,
    SCHEMA_SHA256_V8,
    SCHEMA_VERSION,
    SUFFIX_LEN,
    compute_sigma_a_from_s_a,
    compute_soft_grip_from_p_open,
    compute_source_files_sha256_v8,
    encode_state19_fp64_to_fp32,
    enforce_no_tf32_strict,
)
from actionsketch.ttok import load_frozen_ttok
from actionsketch.frontends import (
    DEFAULT_CALVIN_STATS_PATH,
    DEFAULT_DINOV3_DIR,
    DEFAULT_HOLDOUT_JSON_PATH,
    DEFAULT_V1_EP2_CKPT,
    FrozenDINOv3FrontendV61,
    compute_frozen_frontend_manifest,
    resize_224_bilinear_u8_to_f32,
)


class _AFv8LossDDPWrapper(torch.nn.Module):

    def __init__(self, model: AFv8PairedBridgeFlowModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, **kwargs: Any) -> Dict[str, torch.Tensor]:
        return compute_v8_paired_bridge_loss(self.model, **kwargs)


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


from contextlib import contextmanager


def _assert_no_tf32_active(where: str) -> None:
    if (
        torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
        or torch.get_float32_matmul_precision() != "highest"
    ):
        raise RuntimeError(
            f"Unexpected TF32 state at {where}: matmul_tf32={torch.backends.cuda.matmul.allow_tf32}, "
            f"cudnn_tf32={torch.backends.cudnn.allow_tf32}, prec={torch.get_float32_matmul_precision()!r}"
        )


@contextmanager
def _scoped_tf32(enabled: bool):
    if not enabled:
        _assert_no_tf32_active("_scoped_tf32(False) entry")
        try:
            yield
        finally:
            _assert_no_tf32_active("_scoped_tf32(False) exit")
        return
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        yield
    finally:
        enforce_no_tf32_strict()


class _CompiledDinoTrainHelper:

    def __init__(self, dino: FrozenDINOv3FrontendV61, precision: str, device: torch.device, compile_dino: bool = False) -> None:
        self.dino = dino
        self.precision = str(precision)
        self.device = device
        self._compiled_fn = None
        if self.precision not in ("fp32", "tf32", "bf16"):
            raise ValueError(f"Unknown dino_train_precision={self.precision!r}")
        if self.precision in ("tf32", "bf16") and device.type == "cuda":
            self._compiled_fn = torch.compile(dino.eager_l12_extractor, dynamic=False) if compile_dino else dino.eager_l12_extractor

    @torch.no_grad()
    def encode_triple(
        self,
        st0: torch.Tensor,
        wr0: torch.Tensor,
        st5: torch.Tensor,
        wr5: torch.Tensor,
        st10: torch.Tensor,
        wr10: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = int(st0.shape[0])
        all_imgs = torch.cat([st0, wr0, st5, wr5, st10, wr10], dim=0)
        if self.precision == "fp32" or self.device.type != "cuda":
            h = self.dino.encode_l12_batch(all_imgs)
        else:
            with torch.autocast("cuda", enabled=False):
                x_f32 = all_imgs.to(device=self.device, dtype=torch.float32, non_blocking=True).contiguous()
                imgs_norm = ((x_f32 - self.dino.im_mean) / self.dino.im_std).contiguous()
            assert self._compiled_fn is not None
            if self.precision == "tf32":
                with _scoped_tf32(True):
                    with torch.autocast("cuda", enabled=False):
                        h = self._compiled_fn(imgs_norm).detach().to(torch.float32).contiguous()
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = self._compiled_fn(imgs_norm)
                h = h.detach().to(torch.float32).contiguous()
        z0 = torch.cat([h[0 * B : 1 * B], h[1 * B : 2 * B]], dim=1).contiguous()
        z5 = torch.cat([h[2 * B : 3 * B], h[3 * B : 4 * B]], dim=1).contiguous()
        z10 = torch.cat([h[4 * B : 5 * B], h[5 * B : 6 * B]], dim=1).contiguous()
        return z0, z5, z10

    @torch.no_grad()
    def encode_pair(
        self,
        st_cur: torch.Tensor,
        wr_cur: torch.Tensor,
        st10: torch.Tensor,
        wr10: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = int(st_cur.shape[0])
        all_imgs = torch.cat([st_cur, wr_cur, st10, wr10], dim=0)
        if self.precision == "fp32" or self.device.type != "cuda":
            h = self.dino.encode_l12_batch(all_imgs)
        else:
            with torch.autocast("cuda", enabled=False):
                x_f32 = all_imgs.to(device=self.device, dtype=torch.float32, non_blocking=True).contiguous()
                imgs_norm = ((x_f32 - self.dino.im_mean) / self.dino.im_std).contiguous()
            assert self._compiled_fn is not None
            if self.precision == "tf32":
                with _scoped_tf32(True):
                    with torch.autocast("cuda", enabled=False):
                        h = self._compiled_fn(imgs_norm).detach().to(torch.float32).contiguous()
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = self._compiled_fn(imgs_norm)
                h = h.detach().to(torch.float32).contiguous()
        z_cur = torch.cat([h[0 * B : 1 * B], h[1 * B : 2 * B]], dim=1).contiguous()
        z10 = torch.cat([h[2 * B : 3 * B], h[3 * B : 4 * B]], dim=1).contiguous()
        return z_cur, z10


@torch.no_grad()
def _encode_triple_dino_fp32(
    dino: FrozenDINOv3FrontendV61,
    st0: torch.Tensor,
    wr0: torch.Tensor,
    st5: torch.Tensor,
    wr5: torch.Tensor,
    st10: torch.Tensor,
    wr10: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = int(st0.shape[0])
    all_imgs = torch.cat([st0, wr0, st5, wr5, st10, wr10], dim=0)
    h = dino.encode_l12_batch(all_imgs)
    z0 = torch.cat([h[0 * B : 1 * B], h[1 * B : 2 * B]], dim=1).contiguous()
    z5 = torch.cat([h[2 * B : 3 * B], h[3 * B : 4 * B]], dim=1).contiguous()
    z10 = torch.cat([h[4 * B : 5 * B], h[5 * B : 6 * B]], dim=1).contiguous()
    return z0, z5, z10


@torch.no_grad()
def run_offline_holdout_diagnostics_v8(
    model: AFv8PairedBridgeFlowModel,
    dino: FrozenDINOv3FrontendV61,
    ttok: torch.nn.Module,
    store: CalvinV8TripleStore,
    wte_gpu: torch.Tensor,
    device: torch.device,
    *,
    ode_grid_name: str = "k4_front",
    p_pair0: float = 0.5,
    diag_split: str = "full",
    n_batches: int = 32,
    batch_size: int = 16,
) -> Dict[str, Any]:
    enforce_no_tf32_strict()
    model.eval()
    loader = PrefetchedCalvinV8Loader(store, split=diag_split, batch_size=batch_size, rank=0, world_size=1, seed=202606)
    grid = ODE_GRIDS_V8[ode_grid_name]
    rng = torch.Generator(device=device).manual_seed(202606)
    rng_p0 = torch.Generator(device=device).manual_seed(202606 ^ 0x13579BDF)

    pr_mse_true_s = pr_mse_swap_s = pr_mse_true_w = pr_mse_swap_w = 0.0
    copy_z5_s = copy_z5_w = f0_pers_s = f0_pers_w = 0.0
    act_l1_b1 = act_l1_stoch = act_l1_a2 = act_l1_det = act_l1_stale = act_l1_frozF = act_l1_liveOff = act_l1_fReadOff = 0.0
    o_b1 = o_st = o_a2 = n_b1 = n_st = n_a2 = f_b1 = f_st = f_a2 = 0.0
    cnt_o = cnt_n = cnt_f = cnt_tot = cnt_win = 0
    from actionsketch.schema import compute_aff6_phys_bounds_fp64
    aff_lo6_np, aff_hi6_np = compute_aff6_phys_bounds_fp64(store.q01_6, store.q99_6)
    aff_lo6_t = torch.from_numpy(aff_lo6_np).to(device=device, dtype=torch.float64).view(1, 1, 6)
    aff_hi6_t = torch.from_numpy(aff_hi6_np).to(device=device, dtype=torch.float64).view(1, 1, 6)
    q01_6_t = torch.from_numpy(np.array(store.q01_6, dtype=np.float64, copy=True)).to(device=device, dtype=torch.float64).view(1, 1, 6)
    span_6_t = torch.from_numpy(np.array(store.span_6, dtype=np.float64, copy=True)).to(device=device, dtype=torch.float64).view(1, 1, 6)
    unc_l1_b1 = unc_l1_st = unc_l1_dt = unc_l1_a2 = 0.0
    phys_l1_b1 = phys_l1_st = phys_l1_dt = phys_l1_a2 = 0.0
    out_b_gt_u = out_b_st_u = out_b_a2_u = 0.0
    out_b_cnt = 0
    is_unclipped_target = (str(getattr(model.cfg, "action_target_mode", "aff6_unclipped")) == "aff6_unclipped")
    dual_h = bool(getattr(model.cfg, "dual_horizon_10_5", False))
    p0_l1_b1 = p0_l1_stoch = p0_l1_a2 = 0.0
    p0_tail_l1_b1 = p0_tail_l1_stoch = p0_tail_l1_a2 = 0.0
    p0_o_b1 = p0_o_st = p0_o_a2 = p0_n_b1 = p0_n_st = p0_n_a2 = 0.0
    p0_on_b1 = p0_on_st = p0_on_a2 = p0_f_b1 = p0_f_st = p0_f_a2 = 0.0
    p0_cnt_o = p0_cnt_n = p0_cnt_on = p0_cnt_f = p0_cnt_tot = p0_tail_cnt = 0
    t0_lam_inv_va: Optional[float] = None
    t0_lam_inv_vf: Optional[float] = None
    t1_lam_inv_va: Optional[float] = None
    t1_lam_inv_vf: Optional[float] = None

    def _dyn20_mse(pred: torch.Tensor, tgt: torch.Tensor, z5_v: torch.Tensor) -> float:
        diff_true = (tgt - z5_v).double()
        mag = (diff_true * diff_true).sum(dim=-1)
        k20 = max(1, int(round(0.20 * 196)))
        top = torch.argsort(mag, dim=-1, descending=True, stable=True)[:, :k20].unsqueeze(-1).expand(-1, -1, 768)
        p_t = torch.gather(pred.double(), 1, top)
        t_t = torch.gather(tgt.double(), 1, top)
        return float(((p_t - t_t) ** 2).mean().item())

    for b_idx, batch in enumerate(loader.iter_epoch(epoch=0)):
        if b_idx >= n_batches:
            break
        B = int(batch["A_D_5"].shape[0])
        st0 = resize_224_bilinear_u8_to_f32(batch["t0_static_u8"].to(device))
        wr0 = resize_224_bilinear_u8_to_f32(batch["t0_wrist_u8"].to(device))
        st5 = resize_224_bilinear_u8_to_f32(batch["t5_static_u8"].to(device))
        wr5 = resize_224_bilinear_u8_to_f32(batch["t5_wrist_u8"].to(device))
        st10 = resize_224_bilinear_u8_to_f32(batch["t10_static_u8"].to(device))
        wr10 = resize_224_bilinear_u8_to_f32(batch["t10_wrist_u8"].to(device))
        z0, z5, z10 = _encode_triple_dino_fp32(dino, st0, wr0, st5, wr5, st10, wr10)

        u_D = batch["u_D"].to(device)
        if model.cfg.route_mode == "route2_z5":
            F0 = z5
        elif model.cfg.route_mode == "route1_delta":
            F0 = z0 + (ttok.lift_from_u(u_D) - ttok.lift_from_hard_vq(batch["cur_vq"].to(device)))
        else:
            F0 = ttok.lift_from_u(u_D)

        A_D_10 = batch["A_D_10"].to(device)
        p_open_10 = batch["p_open_10"].to(device)
        g_soft_10 = compute_soft_grip_from_p_open(p_open_10)
        A_D = batch["A_D_5"].to(device)
        A_star = batch["A_star_clip_5"].to(device)
        A_phys5 = batch["A_exec_phys_5"].to(device)

        st19_5 = encode_state19_fp64_to_fp32(
            state7_cur=batch["state7_t5_f64"].to(device),
            state7_cur_valid=batch["state7_t5_valid"].to(device),
            state7_prev5=batch["state7_t0_f64"].to(device),
            state7_prev5_valid=batch["state7_t0_valid"].to(device),
            has_prev5=None,
        )
        instr_ids = batch["instr_ids"].to(device)
        instr_valid = batch["instr_valid"].to(device)
        ids_safe = torch.where(instr_valid, instr_ids, torch.zeros_like(instr_ids))
        wte = F.embedding(ids_safe, wte_gpu)
        wte = torch.where(instr_valid.unsqueeze(-1), wte, torch.zeros_like(wte))
        lkv_f, lkv_a = model.encode_lang_kv_pair(wte, instr_valid)

        eps_F = torch.randn(F0.shape, device=device, generator=rng)
        eps_A = torch.randn(A_D.shape, device=device, generator=rng)

        lam_diag = torch.ones((B,), device=device, dtype=torch.float32) if bool(getattr(model.cfg, "action_lambda_cond", False)) else None
        if b_idx == 0 and bool(getattr(model.cfg, "action_lambda_cond", False)):
            _vis_v = torch.ones((B, 392), device=device, dtype=torch.bool)
            _ph5 = torch.ones((B,), device=device, dtype=torch.float32)
            _f_in = F0 + float(model.cfg.sigma_f) * eps_F
            _a_in = A_D + model.sigma_a_vec.to(device=device, dtype=torch.float32).view(1, 1, 6) * eps_A
            for _tau_chk in (0.0, 1.0):
                _tt = torch.full((B,), _tau_chk, device=device, dtype=torch.float32)
                _vf_lo, _va_lo = model.forward_velocity(
                    F_s=_f_in, A_t=_a_in, s_tau=_tt, t_tau=_tt, Z_cur=z5, F_0=F0,
                    A_D_10=A_D_10, g_soft_10=g_soft_10, state_cond=st19_5, phase_bit=_ph5,
                    vis_valid=_vis_v, lang_kv_f=lkv_f, lang_kv_a=lkv_a,
                    lang_valid_f=instr_valid, lang_valid_a=instr_valid,
                    action_lambda=torch.full((B,), 0.5, device=device, dtype=torch.float32),
                )
                _vf_hi, _va_hi = model.forward_velocity(
                    F_s=_f_in, A_t=_a_in, s_tau=_tt, t_tau=_tt, Z_cur=z5, F_0=F0,
                    A_D_10=A_D_10, g_soft_10=g_soft_10, state_cond=st19_5, phase_bit=_ph5,
                    vis_valid=_vis_v, lang_kv_f=lkv_f, lang_kv_a=lkv_a,
                    lang_valid_f=instr_valid, lang_valid_a=instr_valid,
                    action_lambda=torch.full((B,), 1.0, device=device, dtype=torch.float32),
                )
                if _tau_chk == 0.0:
                    t0_lam_inv_vf = float((_vf_lo - _vf_hi).abs().max().item())
                    t0_lam_inv_va = float((_va_lo - _va_hi).abs().max().item())
                else:
                    t1_lam_inv_vf = float((_vf_lo - _vf_hi).abs().max().item())
                    t1_lam_inv_va = float((_va_lo - _va_hi).abs().max().item())

        def _anti2_sample(
            *,
            f0_in: torch.Tensor,
            ad10_in: torch.Tensor,
            po10_in: torch.Tensor,
            zc_in: torch.Tensor,
            st_in: torch.Tensor,
            ph_in: float,
            ef_in: torch.Tensor,
            ea_in: torch.Tensor,
            froz_f: bool = False,
            live_off: bool = False,
            fread_off: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            fp, ap = model.sample_coupled_ode(
                F_0=f0_in, A_D_10=ad10_in, p_open_10=po10_in, Z_cur=zc_in, state_cond=st_in, phase_bit=ph_in,
                lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=instr_valid,
                eps_F=ef_in, eps_A=ea_in, ode_grid=grid, noise_scale_F=1.0, noise_scale_A=1.0,
                freeze_future_ode=froz_f, disable_action_live_kv=live_off, disable_action_future_read=fread_off,
                action_lambda=lam_diag,
            )
            fm, am = model.sample_coupled_ode(
                F_0=f0_in, A_D_10=ad10_in, p_open_10=po10_in, Z_cur=zc_in, state_cond=st_in, phase_bit=ph_in,
                lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=instr_valid,
                eps_F=-ef_in, eps_A=-ea_in, ode_grid=grid, noise_scale_F=1.0, noise_scale_A=1.0,
                freeze_future_ode=froz_f, disable_action_live_kv=live_off, disable_action_future_read=fread_off,
                action_lambda=lam_diag,
            )
            return fp, ap, 0.5 * (fp + fm), 0.5 * (ap + am)

        F_st, A_st, F_a2, A_a2 = _anti2_sample(
            f0_in=F0, ad10_in=A_D_10, po10_in=p_open_10, zc_in=z5, st_in=st19_5, ph_in=1.0, ef_in=eps_F, ea_in=eps_A
        )
        _, A_dt = model.sample_coupled_ode(
            F_0=F0, A_D_10=A_D_10, p_open_10=p_open_10, Z_cur=z5, state_cond=st19_5, phase_bit=1.0,
            lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=instr_valid,
            eps_F=None, eps_A=None, ode_grid=grid, noise_scale_F=0.0, noise_scale_A=0.0,
            action_lambda=lam_diag,
        )
        F0_stale = z0 if model.cfg.route_mode == "route2_z5" else F0
        _, _, _, A_stale = _anti2_sample(
            f0_in=F0_stale, ad10_in=A_D_10, po10_in=p_open_10, zc_in=z0, st_in=st19_5, ph_in=1.0, ef_in=eps_F, ea_in=eps_A
        )
        _, _, _, A_frozF = _anti2_sample(
            f0_in=F0, ad10_in=A_D_10, po10_in=p_open_10, zc_in=z5, st_in=st19_5, ph_in=1.0, ef_in=eps_F, ea_in=eps_A, froz_f=True
        )
        _, _, _, A_liveOff = _anti2_sample(
            f0_in=F0, ad10_in=A_D_10, po10_in=p_open_10, zc_in=z5, st_in=st19_5, ph_in=1.0, ef_in=eps_F, ea_in=eps_A, live_off=True
        )
        _, _, _, A_fReadOff = _anti2_sample(
            f0_in=F0, ad10_in=A_D_10, po10_in=p_open_10, zc_in=z5, st_in=st19_5, ph_in=1.0, ef_in=eps_F, ea_in=eps_A, fread_off=True
        )

        perm_swap = torch.roll(torch.arange(B, device=device), shifts=1)
        _, _, F_pr_swap, _ = _anti2_sample(
            f0_in=F0, ad10_in=A_D_10[perm_swap], po10_in=p_open_10[perm_swap], zc_in=z5, st_in=st19_5, ph_in=1.0, ef_in=eps_F, ea_in=eps_A
        )

        copy_z5_s += _dyn20_mse(z5[:, :196], z10[:, :196], z5[:, :196])
        copy_z5_w += _dyn20_mse(z5[:, 196:], z10[:, 196:], z5[:, 196:])
        f0_pers_s += _dyn20_mse(F0[:, :196], z10[:, :196], z5[:, :196])
        f0_pers_w += _dyn20_mse(F0[:, 196:], z10[:, 196:], z5[:, 196:])
        pr_mse_true_s += _dyn20_mse(F_a2[:, :196], z10[:, :196], z5[:, :196])
        pr_mse_swap_s += _dyn20_mse(F_pr_swap[:, :196], z10[:, :196], z5[:, :196])
        pr_mse_true_w += _dyn20_mse(F_a2[:, 196:], z10[:, 196:], z5[:, 196:])
        pr_mse_swap_w += _dyn20_mse(F_pr_swap[:, 196:], z10[:, 196:], z5[:, 196:])

        a_tgt_eval = A_phys5.double() if is_unclipped_target else A_star.double()
        def _clamp_eval(x: torch.Tensor) -> torch.Tensor:
            return torch.clamp(x, min=aff_lo6_t, max=aff_hi6_t) if is_unclipped_target else x.clamp(-1.0, 1.0)
        e_b1 = (A_D.double() - a_tgt_eval).abs()
        e_st = (_clamp_eval(A_st) - a_tgt_eval).abs()
        e_a2 = (_clamp_eval(A_a2) - a_tgt_eval).abs()
        e_dt = (_clamp_eval(A_dt) - a_tgt_eval).abs()
        e_sl = (_clamp_eval(A_stale) - a_tgt_eval).abs()
        e_ff = (_clamp_eval(A_frozF) - a_tgt_eval).abs()
        e_lo = (_clamp_eval(A_liveOff) - a_tgt_eval).abs()
        e_fo = (_clamp_eval(A_fReadOff) - a_tgt_eval).abs()
        a_phys_gt = (q01_6_t + 0.5 * (A_phys5.double() + 1.0) * span_6_t).clamp(-1.0, 1.0)
        def _to_phys(x: torch.Tensor) -> torch.Tensor:
            xe = x if is_unclipped_target else x.clamp(-1.0, 1.0)
            return (q01_6_t + 0.5 * (xe + 1.0) * span_6_t).clamp(-1.0, 1.0)
        unc_l1_b1 += float((A_D.double() - A_phys5.double()).abs().sum().item())
        unc_l1_st += float((A_st - A_phys5.double()).abs().sum().item())
        unc_l1_dt += float((A_dt - A_phys5.double()).abs().sum().item())
        unc_l1_a2 += float((A_a2 - A_phys5.double()).abs().sum().item())
        phys_l1_b1 += float((_to_phys(A_D.double()) - a_phys_gt).abs().sum().item())
        phys_l1_st += float((_to_phys(A_st) - a_phys_gt).abs().sum().item())
        phys_l1_dt += float((_to_phys(A_dt) - a_phys_gt).abs().sum().item())
        phys_l1_a2 += float((_to_phys(A_a2) - a_phys_gt).abs().sum().item())
        _b_idx = torch.round((A_D.double() + 1.0) * 8.0 - 0.5).long()
        _om = (_b_idx == 0) | (_b_idx == 15)
        if bool(_om.any().item()):
            _sgn = torch.sign(A_D.double()[_om])
            out_b_gt_u += float((_sgn * (A_phys5.double()[_om] - A_D.double()[_om])).sum().item())
            out_b_st_u += float((_sgn * (_clamp_eval(A_st)[_om] - A_D.double()[_om])).sum().item())
            out_b_a2_u += float((_sgn * (_clamp_eval(A_a2)[_om] - A_D.double()[_om])).sum().item())
            out_b_cnt += int(_om.sum().item())
        m_o = e_b1 <= 0.0625
        m_n = (e_b1 > 0.0625) & (e_b1 <= 0.1875)
        m_f = e_b1 > 0.1875

        act_l1_b1 += float(e_b1.sum().item())
        act_l1_stoch += float(e_st.sum().item())
        act_l1_a2 += float(e_a2.sum().item())
        act_l1_det += float(e_dt.sum().item())
        act_l1_stale += float(e_sl.sum().item())
        act_l1_frozF += float(e_ff.sum().item())
        act_l1_liveOff += float(e_lo.sum().item())
        act_l1_fReadOff += float(e_fo.sum().item())
        o_b1 += float(e_b1[m_o].sum().item()); o_st += float(e_st[m_o].sum().item()); o_a2 += float(e_a2[m_o].sum().item())
        n_b1 += float(e_b1[m_n].sum().item()); n_st += float(e_st[m_n].sum().item()); n_a2 += float(e_a2[m_n].sum().item())
        f_b1 += float(e_b1[m_f].sum().item()); f_st += float(e_st[m_f].sum().item()); f_a2 += float(e_a2[m_f].sum().item())
        cnt_o += int(m_o.sum().item()); cnt_n += int(m_n.sum().item()); cnt_f += int(m_f.sum().item())
        cnt_tot += int(e_b1.numel())
        cnt_win += B

        if float(p_pair0) > 0.0:
            A_D_0 = batch["A_D_0"].to(device)
            A_star_0 = batch["A_star_clip_0"].to(device)
            A_phys0 = batch["A_exec_phys_0"].to(device)
            st19_p0 = encode_state19_fp64_to_fp32(
                state7_cur=batch["state7_t0_f64"].to(device),
                state7_cur_valid=batch["state7_t0_valid"].to(device),
                state7_prev5=batch["state7_t0_prev5_f64"].to(device),
                state7_prev5_valid=batch["state7_t0_prev5_valid"].to(device),
                has_prev5=batch["has_t0_prev5"].to(device),
            )
            F0_p0 = z0 if model.cfg.route_mode == "route2_z5" else F0
            eps_F_0 = torch.randn(F0_p0.shape, device=device, generator=rng_p0)
            eps_A_0_shape = (B, HORIZON, MOTION_DIM) if dual_h else A_D_0.shape
            eps_A_0 = torch.randn(eps_A_0_shape, device=device, generator=rng_p0)
            _, A_p0_st_full, _, A_p0_a2_full = _anti2_sample(
                f0_in=F0_p0, ad10_in=A_D_10, po10_in=p_open_10, zc_in=z0, st_in=st19_p0, ph_in=0.0, ef_in=eps_F_0, ea_in=eps_A_0
            )
            A_p0_st = A_p0_st_full[:, :SUFFIX_LEN, :]
            A_p0_a2 = A_p0_a2_full[:, :SUFFIX_LEN, :]
            a0_tgt_eval = A_phys0.double() if is_unclipped_target else A_star_0.double()
            e0_b1 = (A_D_0.double() - a0_tgt_eval).abs()
            e0_st = (_clamp_eval(A_p0_st) - a0_tgt_eval).abs()
            e0_a2 = (_clamp_eval(A_p0_a2) - a0_tgt_eval).abs()
            m0_o = e0_b1 <= 0.0625
            m0_n = (e0_b1 > 0.0625) & (e0_b1 <= 0.1875)
            m0_on = e0_b1 <= 0.1875
            m0_f = e0_b1 > 0.1875
            p0_l1_b1 += float(e0_b1.sum().item())
            p0_l1_stoch += float(e0_st.sum().item())
            p0_l1_a2 += float(e0_a2.sum().item())
            p0_o_b1 += float(e0_b1[m0_o].sum().item()); p0_o_st += float(e0_st[m0_o].sum().item()); p0_o_a2 += float(e0_a2[m0_o].sum().item())
            p0_n_b1 += float(e0_b1[m0_n].sum().item()); p0_n_st += float(e0_st[m0_n].sum().item()); p0_n_a2 += float(e0_a2[m0_n].sum().item())
            p0_on_b1 += float(e0_b1[m0_on].sum().item()); p0_on_st += float(e0_st[m0_on].sum().item()); p0_on_a2 += float(e0_a2[m0_on].sum().item())
            p0_f_b1 += float(e0_b1[m0_f].sum().item()); p0_f_st += float(e0_st[m0_f].sum().item()); p0_f_a2 += float(e0_a2[m0_f].sum().item())
            p0_cnt_o += int(m0_o.sum().item()); p0_cnt_n += int(m0_n.sum().item())
            p0_cnt_on += int(m0_on.sum().item()); p0_cnt_f += int(m0_f.sum().item()); p0_cnt_tot += int(e0_b1.numel())
            if dual_h:
                e0t_b1 = (A_D.double() - a_tgt_eval).abs()
                e0t_st = (_clamp_eval(A_p0_st_full[:, SUFFIX_LEN:, :]) - a_tgt_eval).abs()
                e0t_a2 = (_clamp_eval(A_p0_a2_full[:, SUFFIX_LEN:, :]) - a_tgt_eval).abs()
                p0_tail_l1_b1 += float(e0t_b1.sum().item())
                p0_tail_l1_stoch += float(e0t_st.sum().item())
                p0_tail_l1_a2 += float(e0t_a2.sum().item())
                p0_tail_cnt += int(e0t_b1.numel())

    nb = max(1, min(n_batches, cnt_win // max(1, batch_size)))
    cnt_on = cnt_o + cnt_n
    res_d: Dict[str, Any] = {
        "action_target_mode": str(getattr(model.cfg, "action_target_mode", "aff6_unclipped")),
        "diag_ablation_regime": "in_dist_anti2_ns1p0",
        "unclipped_phys_diag": {
            "mae_unc_b1": round(unc_l1_b1 / max(1, cnt_tot), 6),
            "mae_unc_stoch": round(unc_l1_st / max(1, cnt_tot), 6),
            "mae_unc_det_ood": round(unc_l1_dt / max(1, cnt_tot), 6),
            "mae_unc_anti2": round(unc_l1_a2 / max(1, cnt_tot), 6),
            "mae_phys_b1": round(phys_l1_b1 / max(1, cnt_tot), 6),
            "mae_phys_stoch": round(phys_l1_st / max(1, cnt_tot), 6),
            "mae_phys_det_ood": round(phys_l1_dt / max(1, cnt_tot), 6),
            "mae_phys_anti2": round(phys_l1_a2 / max(1, cnt_tot), 6),
            "outer_B_gt_unclipped": round(out_b_gt_u / max(1, out_b_cnt), 6),
            "outer_B_stoch_eval": round(out_b_st_u / max(1, out_b_cnt), 6),
            "outer_B_anti2_eval": round(out_b_a2_u / max(1, out_b_cnt), 6),
        },
        "n_windows": cnt_win,
        "bucket_counts": {"O": cnt_o, "N": cnt_n, "F": cnt_f, "total": cnt_tot},
        "dyn20_copy_z5_static": round(copy_z5_s / nb, 6),
        "dyn20_copy_z5_wrist": round(copy_z5_w / nb, 6),
        "dyn20_f0_persist_static": round(f0_pers_s / nb, 6),
        "dyn20_f0_persist_wrist": round(f0_pers_w / nb, 6),
        "paired_dyn20_static_true": round(pr_mse_true_s / nb, 6),
        "paired_dyn20_static_perm": round(pr_mse_swap_s / nb, 6),
        "paired_dyn20_static_vs_copy_pct": round(100.0 * (copy_z5_s - pr_mse_true_s) / max(copy_z5_s, 1e-9), 2),
        "paired_dyn20_static_perm_gain_pct": round(100.0 * (pr_mse_swap_s - pr_mse_true_s) / max(pr_mse_swap_s, 1e-9), 2),
        "paired_dyn20_wrist_true": round(pr_mse_true_w / nb, 6),
        "paired_dyn20_wrist_perm": round(pr_mse_swap_w / nb, 6),
        "paired_dyn20_wrist_vs_copy_pct": round(100.0 * (copy_z5_w - pr_mse_true_w) / max(copy_z5_w, 1e-9), 2),
        "paired_dyn20_wrist_perm_gain_pct": round(100.0 * (pr_mse_swap_w - pr_mse_true_w) / max(pr_mse_swap_w, 1e-9), 2),
        "mae_all_b1": round(act_l1_b1 / max(cnt_tot, 1), 6),
        "mae_all_stoch": round(act_l1_stoch / max(cnt_tot, 1), 6),
        "mae_all_anti2": round(act_l1_a2 / max(cnt_tot, 1), 6),
        "mae_all_det_ood": round(act_l1_det / max(cnt_tot, 1), 6),
        "mae_all_stale_anti2": round(act_l1_stale / max(cnt_tot, 1), 6),
        "mae_all_frozenF_anti2": round(act_l1_frozF / max(cnt_tot, 1), 6),
        "mae_all_liveOff_anti2": round(act_l1_liveOff / max(cnt_tot, 1), 6),
        "mae_all_futureReadOff_anti2": round(act_l1_fReadOff / max(cnt_tot, 1), 6),
        "delta_O_stoch_bins": round((o_st - o_b1) / max(cnt_o, 1) / 0.125, 4),
        "delta_O_anti2_bins": round((o_a2 - o_b1) / max(cnt_o, 1) / 0.125, 4),
        "delta_N_stoch_bins": round((n_st - n_b1) / max(cnt_n, 1) / 0.125, 4),
        "delta_N_anti2_bins": round((n_a2 - n_b1) / max(cnt_n, 1) / 0.125, 4),
        "delta_ON_stoch_bins": round(((o_st + n_st) - (o_b1 + n_b1)) / max(cnt_on, 1) / 0.125, 4),
        "delta_ON_anti2_bins": round(((o_a2 + n_a2) - (o_b1 + n_b1)) / max(cnt_on, 1) / 0.125, 4),
        "rescue_F_stoch_bins": round((f_b1 - f_st) / max(cnt_f, 1) / 0.125, 4),
        "rescue_F_anti2_bins": round((f_b1 - f_a2) / max(cnt_f, 1) / 0.125, 4),
    }
    if t0_lam_inv_va is not None and t0_lam_inv_vf is not None:
        res_d["lambda_endpoint_invariance"] = {
            "t0_max_abs_diff_vA_lam0p5_vs_1p0": round(t0_lam_inv_va, 8),
            "t0_max_abs_diff_vF_lam0p5_vs_1p0": round(t0_lam_inv_vf, 8),
            "t1_max_abs_diff_vA_lam0p5_vs_1p0": (round(t1_lam_inv_va, 8) if t1_lam_inv_va is not None else None),
            "t1_max_abs_diff_vF_lam0p5_vs_1p0": (round(t1_lam_inv_vf, 8) if t1_lam_inv_vf is not None else None),
        }
    if float(p_pair0) > 0.0 and p0_cnt_tot > 0:
        p0_d: Dict[str, Any] = {
            "mae_p0_head5_b1": round(p0_l1_b1 / max(p0_cnt_tot, 1), 6),
            "mae_p0_head5_stoch": round(p0_l1_stoch / max(p0_cnt_tot, 1), 6),
            "mae_p0_head5_anti2": round(p0_l1_a2 / max(p0_cnt_tot, 1), 6),
            "delta_O_p0_stoch_bins": round((p0_o_st - p0_o_b1) / max(p0_cnt_o, 1) / 0.125, 4),
            "delta_O_p0_anti2_bins": round((p0_o_a2 - p0_o_b1) / max(p0_cnt_o, 1) / 0.125, 4),
            "delta_N_p0_stoch_bins": round((p0_n_st - p0_n_b1) / max(p0_cnt_n, 1) / 0.125, 4),
            "delta_N_p0_anti2_bins": round((p0_n_a2 - p0_n_b1) / max(p0_cnt_n, 1) / 0.125, 4),
            "delta_ON_p0_stoch_bins": round((p0_on_st - p0_on_b1) / max(p0_cnt_on, 1) / 0.125, 4),
            "delta_ON_p0_anti2_bins": round((p0_on_a2 - p0_on_b1) / max(p0_cnt_on, 1) / 0.125, 4),
            "rescue_F_p0_stoch_bins": round((p0_f_b1 - p0_f_st) / max(p0_cnt_f, 1) / 0.125, 4),
            "rescue_F_p0_anti2_bins": round((p0_f_b1 - p0_f_a2) / max(p0_cnt_f, 1) / 0.125, 4),
        }
        if dual_h and p0_tail_cnt > 0:
            p0_d["mae_p0_tail5_b1"] = round(p0_tail_l1_b1 / max(p0_tail_cnt, 1), 6)
            p0_d["mae_p0_tail5_stoch"] = round(p0_tail_l1_stoch / max(p0_tail_cnt, 1), 6)
            p0_d["mae_p0_tail5_anti2"] = round(p0_tail_l1_a2 / max(p0_tail_cnt, 1), 6)
        res_d["p0_diag"] = p0_d
    return res_d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-dir", type=str, default="runs/stage1_assets")
    ap.add_argument("--ref-cache-dir", type=str, default="data/calvin/planner_cache")
    ap.add_argument("--planner-checkpoint", type=str, default=str(DEFAULT_V1_EP2_CKPT))
    ap.add_argument("--dino-dir", type=str, default=str(DEFAULT_DINOV3_DIR))
    ap.add_argument("--calvin-stats-path", type=str, default=str(DEFAULT_CALVIN_STATS_PATH))
    ap.add_argument("--holdout-json-path", type=str, default=("" if DEFAULT_HOLDOUT_JSON_PATH is None else str(DEFAULT_HOLDOUT_JSON_PATH)))
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--num-layers", type=int, default=5)
    ap.add_argument("--d-action", type=int, default=512)
    ap.add_argument("--ffn-future", type=int, default=1280)
    ap.add_argument("--ffn-action", type=int, default=1536)
    ap.add_argument("--route-mode", type=str, default="route1_ttok", choices=("route1_ttok", "route1_delta", "route2_z5"))
    ap.add_argument("--use-action-live-vis-kv", type=int, default=1)
    ap.add_argument("--use-future-intent-kv", type=int, default=1, choices=(0, 1))
    ap.add_argument("--use-lang-1d-pe", type=int, default=0)
    ap.add_argument("--lang-pe-mode", type=str, default="legacy_prenorm", choices=("legacy_prenorm", "postnorm_perhead"))
    ap.add_argument("--sigma-f", type=float, default=-1.0)
    ap.add_argument("--sigma-f-cal-windows", type=int, default=4096)
    ap.add_argument("--sigma-a-scale", type=float, default=1.0)
    ap.add_argument("--sigma-a-mode", type=str, default="unclipped_full", choices=("clipped_full", "unclipped_full"))
    ap.add_argument("--p-pair0", type=float, default=0.50)
    ap.add_argument("--p-diag", type=float, default=0.30)
    ap.add_argument("--prob-action-corrupt", type=float, default=0.0)
    ap.add_argument("--lambda-a", type=float, default=1.0)
    ap.add_argument("--action-loss-scale-mode", type=str, default="two_sa_lambda_ref", choices=("two_sa", "sigma_a", "two_sa_lambda_ref"))
    ap.add_argument("--action-target-mode", type=str, default="aff6_unclipped", choices=("aff6_clipped", "aff6_unclipped"))
    ap.add_argument("--action-lambda-mode", type=str, default="wide_u_pos_v87", choices=("off", "safe_u_pos", "wide_u_pos_v87"))
    ap.add_argument("--action-lambda-min", type=float, default=0.50)
    ap.add_argument("--action-lambda-max", type=float, default=1.00)
    ap.add_argument("--action-lambda-full-prob", type=float, default=0.40)
    ap.add_argument("--action-lambda-emb-mode", type=str, default="bell_log2", choices=("legacy_linear", "gated_log2", "t_log2", "bell_log2"))
    ap.add_argument("--future-lambda-cond", type=int, default=1, choices=(0, 1))
    ap.add_argument("--single-tau-cond", type=int, default=1, choices=(0, 1))
    ap.add_argument("--dual-horizon-10-5", type=int, default=1, choices=(0, 1))
    ap.add_argument("--use-grip-uncertainty-2d", type=int, default=1, choices=(0, 1))
    ap.add_argument("--hist-drop-prob", type=float, default=0.15)
    ap.add_argument("--m-d-drop-prob", type=float, default=0.10)
    ap.add_argument("--snr-diag-prob", type=float, default=0.0)
    ap.add_argument("--uniform-diag-prob", type=float, default=0.70)
    ap.add_argument("--causal-offdiag-st", type=int, default=0, choices=(0, 1))
    ap.add_argument("--snr-ref", type=float, default=-1.0)
    ap.add_argument("--ode-grid", type=str, default="k4_front", choices=tuple(ODE_GRIDS_V8.keys()))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--total-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=2e-5)
    ap.add_argument("--action-lr-scale", type=float, default=1.0)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--deterministic-train", type=int, default=1)
    ap.add_argument("--dino-compile-train", type=int, default=0)
    ap.add_argument("--sdpa-backend", type=str, default="math", choices=("math", "default"))
    ap.add_argument("--dino-train-precision", type=str, default="fp32", choices=("fp32", "tf32", "bf16"))
    ap.add_argument("--af-train-tf32", type=int, default=0)
    ap.add_argument("--fused-adamw", type=int, default=0)
    ap.add_argument("--pin-memory", type=int, default=1)
    ap.add_argument("--pad-static", type=int, default=10)
    ap.add_argument("--pad-wrist", type=int, default=4)
    ap.add_argument("--photometric-prob", type=float, default=0.0)
    ap.add_argument("--eef-cur-drop-prob", type=float, default=0.0)
    ap.add_argument("--shared-continuous-tau", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--split", type=str, default="full", choices=("train", "full"))
    ap.add_argument("--init-from", type=str, default="")
    ap.add_argument("--init-weights", type=str, default="model", choices=("model", "ema"))
    ap.add_argument("--reset-ema-on-init", type=int, default=1)
    ap.add_argument("--init-parent-w0", type=str, default="")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--overwrite", type=int, default=1, choices=(0, 1))
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--keep-last-ckpts", type=int, default=0)
    ap.add_argument("--allow-ablation-schema", type=int, default=0, choices=(0, 1))
    args = ap.parse_args()
    holdout_path: Optional[Path] = Path(args.holdout_json_path) if str(args.holdout_json_path).strip() else None

    if (not math.isfinite(float(args.snr_ref))) or float(args.snr_ref) == 0.0:
        raise ValueError(f"--snr-ref must be finite and != 0 (<0 auto-selects from full_action_stats), got {args.snr_ref!r}")
    if int(args.total_steps) < 0:
        raise ValueError(f"--total-steps must be >= 0, got {args.total_steps}")
    if int(args.total_steps) > 0 and int(args.warmup_steps) > 0 and int(args.total_steps) <= int(args.warmup_steps):
        raise ValueError(f"--total-steps ({args.total_steps}) must be > --warmup-steps ({args.warmup_steps})")
    if args.split == "train" and holdout_path is None:
        raise ValueError("--split train requires an explicit --holdout-json-path; use --split full in pure-FULL mode!")
    if (not math.isfinite(float(args.lr))) or float(args.lr) <= 0.0:
        raise ValueError(f"--lr must be finite and > 0, got {args.lr}")
    if not math.isfinite(float(args.min_lr)):
        raise ValueError(f"--min-lr must be finite, got {args.min_lr}")
    if float(args.min_lr) < 0.0:
        min_ratio = 0.10
        min_lr_eff = float(args.lr) * min_ratio
    else:
        if float(args.min_lr) > float(args.lr):
            raise ValueError(f"--min-lr ({args.min_lr}) must be <= --lr ({args.lr})")
        min_lr_eff = float(args.min_lr)
        min_ratio = min_lr_eff / float(args.lr)

    if args.num_layers < 1:
        raise ValueError(f"--num-layers must be >= 1, got {args.num_layers}")
    if args.d_action < 64 or (args.d_action % 2 != 0) or args.ffn_future < 64 or args.ffn_action < 64:
        raise ValueError(f"d_action (even>=64)/ffn_future/ffn_action must be valid, got {(args.d_action, args.ffn_future, args.ffn_action)}")
    if args.epochs < 1 or args.batch_size < 1 or args.save_every < 0 or args.log_every < 1 or int(args.keep_last_ckpts) < 0:
        raise ValueError(
            f"epochs/batch_size/log_every must be >= 1 and save_every/keep_last_ckpts >= 0, got {(args.epochs, args.batch_size, args.save_every, args.log_every, args.keep_last_ckpts)}"
        )
    if args.pad_static < 0 or args.pad_wrist < 0 or args.warmup_steps < 0 or args.max_steps < 0:
        raise ValueError("pad_static/pad_wrist/warmup_steps/max_steps must be >= 0")
    if args.sigma_f_cal_windows < 512 or (int(args.sigma_f_cal_windows) % 16 != 0):
        raise ValueError(f"--sigma-f-cal-windows must be a multiple of 16 and >= 512, got {args.sigma_f_cal_windows}")
    if (not math.isfinite(args.lr)) or args.lr <= 0.0:
        raise ValueError(f"--lr must be finite and > 0, got {args.lr}")
    if (not math.isfinite(args.action_lr_scale)) or args.action_lr_scale <= 0.0:
        raise ValueError(f"--action-lr-scale must be finite and > 0, got {args.action_lr_scale}")
    if (not math.isfinite(args.beta2)) or args.beta2 <= 0.0 or args.beta2 >= 1.0:
        raise ValueError(f"--beta2 must be finite in (0, 1), got {args.beta2}")
    if bool(args.deterministic_train):
        if args.dino_train_precision != "fp32" or bool(args.af_train_tf32) or bool(args.fused_adamw):
            raise ValueError(
                "--deterministic-train 1 requires --dino-train-precision fp32, --af-train-tf32 0, --fused-adamw 0!"
            )
        if bool(args.dino_compile_train):
            raise ValueError(
                "--deterministic-train 1 forbids --dino-compile-train 1 (use eager FP32 DINOv3 to prevent cross-process compile drift)!"
            )
        if args.sdpa_backend != "math":
            raise ValueError(
                f"--deterministic-train 1 requires --sdpa-backend math, got {args.sdpa_backend!r}!"
            )
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            raise ValueError(
                f"--deterministic-train 1 requires CUBLAS_WORKSPACE_CONFIG=:4096:8, got {os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r}!"
            )
        if os.environ.get("NVIDIA_TF32_OVERRIDE") == "1" or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
            raise ValueError("TF32 override env var enabled under --deterministic-train 1!")
    if (not math.isfinite(args.weight_decay)) or args.weight_decay < 0.0:
        raise ValueError(f"--weight-decay must be finite and >= 0, got {args.weight_decay}")
    if (not math.isfinite(args.ema_decay)) or args.ema_decay <= 0.0 or args.ema_decay >= 1.0:
        raise ValueError(f"--ema-decay must be finite in (0, 1), got {args.ema_decay}")
    if (not math.isfinite(args.lambda_a)) or args.lambda_a <= 0.0:
        raise ValueError(f"--lambda-a must be finite and > 0, got {args.lambda_a}")
    if sum(bool(x) for x in (args.init_from, args.resume, args.init_parent_w0)) > 1:
        raise ValueError("--init-from, --resume, and --init-parent-w0 are strictly mutually exclusive!")
    if args.init_weights == "ema" and (not args.init_from):
        raise ValueError("--init-weights ema requires --init-from!")
    if args.init_weights == "ema" and (not bool(args.reset_ema_on_init)):
        raise ValueError("--init-weights ema requires --reset-ema-on-init 1")
    _pre_ft_ckpt_dir = Path(args.out_dir) / "checkpoints"
    if (not args.resume) and (not bool(args.overwrite)) and _pre_ft_ckpt_dir.is_dir() and any(_pre_ft_ckpt_dir.glob("ckpt_*.pt")):
        raise FileExistsError(
            f"Refusing to clobber existing checkpoints in {_pre_ft_ckpt_dir}! Pass --resume <ckpt> or --overwrite 1."
        )
    if (not math.isfinite(args.grad_clip)) or args.grad_clip <= 0.0:
        raise ValueError(f"--grad-clip must be finite and > 0, got {args.grad_clip}")
    if (not math.isfinite(args.sigma_f)) or args.sigma_f == 0.0:
        raise ValueError("--sigma-f must be finite and > 0 (or < 0 for empirical auto-calibration)!")
    if (not math.isfinite(args.sigma_a_scale)) or args.sigma_a_scale <= 0.0:
        raise ValueError(f"--sigma-a-scale must be finite and > 0, got {args.sigma_a_scale}")
    for _name, _pv in (
        ("p_pair0", args.p_pair0),
        ("p_diag", args.p_diag),
        ("snr_diag_prob", args.snr_diag_prob),
        ("uniform_diag_prob", args.uniform_diag_prob),
        ("prob_action_corrupt", args.prob_action_corrupt),
        ("photometric_prob", args.photometric_prob),
        ("eef_cur_drop_prob", args.eef_cur_drop_prob),
        ("hist_drop_prob", args.hist_drop_prob),
        ("m_d_drop_prob", args.m_d_drop_prob),
    ):
        if (not math.isfinite(_pv)) or _pv < 0.0 or _pv > 1.0:
            raise ValueError(f"--{_name} must be finite in [0, 1], got {_pv}")
    if float(args.p_pair0) >= 1.0:
        raise ValueError(f"--p-pair0 must be < 1.0, got {args.p_pair0}")
    if float(args.p_diag) + float(args.snr_diag_prob) + float(args.uniform_diag_prob) > 1.0 + 1e-9:
        raise ValueError(
            f"--p-diag ({args.p_diag}) + --snr-diag-prob ({args.snr_diag_prob}) + --uniform-diag-prob ({args.uniform_diag_prob}) must be <= 1.0!"
        )
    if bool(args.single_tau_cond) and (not bool(args.shared_continuous_tau)) and (
        float(args.p_diag) + float(args.snr_diag_prob) + float(args.uniform_diag_prob) < 1.0 - 1e-9
    ):
        raise ValueError("--single-tau-cond 1 requires 100% diagonal tau sampling (p_diag + snr_diag_prob + uniform_diag_prob == 1.0)!")
    if (float(args.snr_diag_prob) > 0.0 or float(args.uniform_diag_prob) > 0.0) and bool(args.shared_continuous_tau):
        raise ValueError("Cannot combine --snr-diag-prob > 0 or --uniform-diag-prob > 0 with --shared-continuous-tau 1!")
    if not bool(args.allow_ablation_schema):
        if (
            (not bool(args.dual_horizon_10_5))
            or (not bool(args.single_tau_cond))
            or (not bool(args.use_grip_uncertainty_2d))
            or (not bool(args.use_future_intent_kv))
            or (not bool(args.use_action_live_vis_kv))
            or str(args.action_lambda_emb_mode) != "bell_log2"
            or abs(float(args.sigma_a_scale) - 1.0) > 1e-9
        ):
            raise ValueError(
                "V3.1 locked schema requires dual_horizon_10_5=1, single_tau_cond=1, use_grip_uncertainty_2d=1, "
                "use_future_intent_kv=1, use_action_live_vis_kv=1, action_lambda_emb_mode='bell_log2', and sigma_a_scale=1.0 "
                "(pass --allow-ablation-schema 1 for non-V3.1 ablations)!"
            )

    enforce_no_tf32_strict()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if bool(args.deterministic_train):
        torch.set_num_threads(1)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)
    if args.sdpa_backend == "math":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=120))

    try:
        stage1_dir = Path(args.stage1_dir).resolve(strict=True)
        ttok_path = stage1_dir / "ttok_frozen.pt"
        uD_dir = stage1_dir / "uD_cache_calvin"
        ttok, ttok_doc = load_frozen_ttok(str(ttok_path), device=device)

        store = CalvinV8TripleStore(
            uD_cache_dir=uD_dir,
            ref_planner_cache_dir=Path(args.ref_cache_dir),
            expected_e_tok_sha256=str(ttok_doc["e_tok_sha256"]),
            expected_ttok_weights_sha256=str(ttok_doc["weights_sha256"]),
            store_kwargs={
                "calvin_stats_path": Path(args.calvin_stats_path),
                "holdout_json_path": holdout_path,
            },
        )
        actual_frontend_manifest = compute_frozen_frontend_manifest(
            Path(args.planner_checkpoint),
            Path(args.dino_dir),
            Path(args.calvin_stats_path),
            holdout_path,
            expected=store.uD_manifest.get("frontend_manifest"),
        )
        if store.ref_p_open_mm is None:
            raise FileNotFoundError(f"p_open.npy missing from {args.ref_cache_dir} (required for soft gripper conditioning)!")
        if store.uD_manifest.get("frontend_manifest") != actual_frontend_manifest:
            raise ValueError("Live Planner/DINO/stats manifest disagrees with u_D cache manifest!")
        dino = FrozenDINOv3FrontendV61(
            dino_dir=Path(args.dino_dir), device=device, compile_static=bool(args.dino_compile_train), dino_precision="fp32"
        )
        dino_train = _CompiledDinoTrainHelper(
            dino, precision=args.dino_train_precision, device=device, compile_dino=bool(args.dino_compile_train)
        )

        fas = store.ref_manifest.get("full_action_stats")
        if args.split == "full":
            if (not isinstance(fas, dict)) or fas.get("scope") != "full_100pct":
                raise KeyError(
                    "Full-split AF training requires full_action_stats (scope='full_100pct') in planner cache_manifest.json! Rebuild Stage 0 cache."
                )
            if int(fas.get("n_windows", -1)) != int(len(store.base.full_window_indices)):
                raise ValueError(
                    f"full_action_stats n_windows ({fas.get('n_windows')}) != full dataset windows ({len(store.base.full_window_indices)})!"
                )
            if args.action_target_mode == "aff6_unclipped":
                action_s_a_eff = tuple(float(x) for x in fas["s_a_unclipped_full"])
                sigma_a_key = "sigma_a_clipped_full" if args.sigma_a_mode == "clipped_full" else "sigma_a_unclipped_full"
                sigma_a_base = tuple(float(x) for x in fas[sigma_a_key])
                action_stats_source = f"manifest_full_100pct_{args.sigma_a_mode}"
            else:
                if args.sigma_a_mode != "clipped_full":
                    raise ValueError(
                        f"Unsupported combination: action_target_mode={args.action_target_mode!r} requires --sigma-a-mode clipped_full (got {args.sigma_a_mode!r})"
                    )
                action_s_a_eff = tuple(float(x) for x in fas["s_a_clipped_full"])
                sigma_a_base = tuple(float(x) for x in fas["sigma_a_clipped_full"])
                action_stats_source = "manifest_full_100pct_clipped_full"
        else:
            if args.action_target_mode == "aff6_unclipped":
                action_s_a_eff = GLOBAL_S_A_UNCLIPPED
                sigma_a_base = compute_sigma_a_from_s_a(
                    GLOBAL_S_A if args.sigma_a_mode == "clipped_full" else GLOBAL_S_A_UNCLIPPED
                )
                action_stats_source = f"schema_train_split_{args.sigma_a_mode}"
            else:
                if args.sigma_a_mode != "clipped_full":
                    raise ValueError(
                        f"Unsupported combination: action_target_mode={args.action_target_mode!r} requires --sigma-a-mode clipped_full (got {args.sigma_a_mode!r})"
                    )
                action_s_a_eff = GLOBAL_S_A
                sigma_a_base = compute_sigma_a_from_s_a(GLOBAL_S_A)
                action_stats_source = "schema_train_split_clipped_full"
        sigma_a_eff = tuple(float(x * args.sigma_a_scale) for x in sigma_a_base)
        if float(args.snr_ref) < 0.0:
            args.snr_ref = float(
                sum(s / sig for s, sig in zip(action_s_a_eff, sigma_a_eff)) / float(MOTION_DIM)
            )

        emp_full = store.uD_manifest.get("empirical_full")
        emp_legacy = store.uD_manifest.get("empirical_full_8192") or store.uD_manifest.get("empirical_holdout_2048")
        if args.split == "full":
            emp = emp_full
            if not isinstance(emp, dict):
                raise KeyError("uD_cache_manifest.json missing 'empirical_full' for 100%-FULL auto sigma_f! Rebuild Stage 1 u_D cache with --eval-windows 0.")
            if emp.get("scope") != "full_100pct" or emp.get("is_full_population") is not True:
                raise ValueError(f"empirical_full scope/population mismatch: {emp!r}")
            exp_full_n = int(len(store.base.full_window_indices))
            if int(emp.get("n_windows", -1)) != exp_full_n:
                raise ValueError(
                    f"Full-split AF requires 100%-FULL sigma_F over all {exp_full_n} windows, got n_windows={emp.get('n_windows')!r}! Rebuild Stage 1 u_D cache with --eval-windows 0."
                )
        else:
            emp = emp_legacy if isinstance(emp_legacy, dict) else emp_full
        sigma_f_source = "cli_fixed"
        if args.sigma_f > 0.0:
            sigma_f_val = float(args.sigma_f)
        elif args.route_mode == "route1_delta":
            if isinstance(emp, dict) and ("recommended_sigma_F_delta_half_rms" in emp):
                sigma_f_val = float(emp["recommended_sigma_F_delta_half_rms"])
                sigma_f_source = "manifest_full_route1_delta"
            elif args.split == "full":
                raise KeyError(
                    "Full-split route1_delta requires 'recommended_sigma_F_delta_half_rms' in 100%-FULL 'empirical_full'! Rebuild Stage 1 u_D cache with --eval-windows 0."
                )
            else:
                cal_split = "full" if args.split == "full" else "train"
                cal_pool_len = len(store.base.full_window_indices) if cal_split == "full" else len(store.base.train_window_indices)
                max_cal_win = (cal_pool_len // 16) * 16
                cal_n_eff = int(args.sigma_f_cal_windows)
                if cal_n_eff > max_cal_win:
                    raise ValueError(
                        f"--sigma-f-cal-windows={cal_n_eff} exceeds max full-batch {cal_split} split windows={max_cal_win}!"
                    )
                cal_n_batches = cal_n_eff // 16
                sigma_f_source = f"{cal_split}{cal_n_eff}_delta_cal"
                sig_buf = torch.zeros(1, device=device, dtype=torch.float64)
                _cal_err = [None]
                if rank == 0:
                    try:
                        cal_l = PrefetchedCalvinV8Loader(store, split=cal_split, batch_size=16, rank=0, world_size=1, seed=202606)
                        sse_d = 0.0; cnt_d = 0; n_win_d = 0
                        with torch.no_grad():
                            for bi, vb in enumerate(cal_l.iter_epoch(epoch=0)):
                                if bi >= cal_n_batches:
                                    break
                                vz0, _, vz10 = _encode_triple_dino_fp32(
                                    dino,
                                    resize_224_bilinear_u8_to_f32(vb["t0_static_u8"].to(device)),
                                    resize_224_bilinear_u8_to_f32(vb["t0_wrist_u8"].to(device)),
                                    resize_224_bilinear_u8_to_f32(vb["t5_static_u8"].to(device)),
                                    resize_224_bilinear_u8_to_f32(vb["t5_wrist_u8"].to(device)),
                                    resize_224_bilinear_u8_to_f32(vb["t10_static_u8"].to(device)),
                                    resize_224_bilinear_u8_to_f32(vb["t10_wrist_u8"].to(device)),
                                )
                                vf_del = vz0 + (ttok.lift_from_u(vb["u_D"].to(device)) - ttok.lift_from_hard_vq(vb["cur_vq"].to(device)))
                                sse_d += float((vz10.double() - vf_del.double()).pow(2).sum().item())
                                cnt_d += int(vz10.numel())
                                n_win_d += int(vz10.shape[0])
                        if n_win_d != cal_n_eff:
                            raise RuntimeError(f"Expected {cal_n_eff} delta calibration windows, got {n_win_d}")
                        sig_buf[0] = 0.5 * math.sqrt(sse_d / max(1, cnt_d))
                    except Exception as exc:
                        _cal_err[0] = f"{type(exc).__name__}: {exc}"
                dist.broadcast_object_list(_cal_err, src=0)
                if _cal_err[0] is not None:
                    raise RuntimeError(f"Rank-0 sigma_F calibration failed: {_cal_err[0]}")
                dist.broadcast(sig_buf, src=0)
                sigma_f_val = float(sig_buf[0].item())
        else:
            if not isinstance(emp, dict):
                raise KeyError("uD_cache_manifest.json missing 'empirical_full' for auto sigma_f! Rebuild Stage 1 u_D cache with --eval-windows 0.")
            if args.route_mode == "route2_z5":
                if "rms_Z10_minus_Z5_all" not in emp:
                    raise KeyError("empirical calibration block missing 'rms_Z10_minus_Z5_all'!")
                sigma_f_val = 0.5 * float(emp["rms_Z10_minus_Z5_all"])
                sigma_f_source = "manifest_full_route2_z5" if emp is emp_full else "manifest_route2_z5"
            else:
                if "recommended_sigma_F_half_rms" not in emp:
                    raise KeyError("empirical calibration block missing 'recommended_sigma_F_half_rms'!")
                sigma_f_val = float(emp["recommended_sigma_F_half_rms"])
                sigma_f_source = "manifest_full_route1_ttok" if emp is emp_full else "manifest_route1_ttok"
        if (not math.isfinite(sigma_f_val)) or sigma_f_val <= 0.0:
            raise ValueError(f"Invalid calibrated sigma_f={sigma_f_val!r}!")

        cfg = AFv8Config(
            d_action=int(args.d_action),
            num_layers=int(args.num_layers),
            ffn_future=int(args.ffn_future),
            ffn_action=int(args.ffn_action),
            sigma_a=sigma_a_eff,
            sigma_f=sigma_f_val,
            route_mode=str(args.route_mode),
            use_action_live_vis_kv=bool(args.use_action_live_vis_kv),
            use_lang_1d_pe=bool(args.use_lang_1d_pe),
            lang_pe_mode=str(args.lang_pe_mode),
            action_lambda_cond=(args.action_lambda_mode != "off"),
            action_target_mode=str(args.action_target_mode),
            action_lambda_emb_mode=str(args.action_lambda_emb_mode),
            future_lambda_cond=bool(args.future_lambda_cond),
            use_future_intent_kv=bool(args.use_future_intent_kv),
            single_tau_cond=bool(args.single_tau_cond),
            dual_horizon_10_5=bool(args.dual_horizon_10_5),
            use_grip_uncertainty_2d=bool(args.use_grip_uncertainty_2d),
        )

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model = AFv8PairedBridgeFlowModel(cfg).to(device=device, dtype=torch.float32)
        if args.init_parent_w0:
            from actionsketch.ckpt_io import checkpoint_mmap_enabled, stage_shared_for_load

            staged_w0 = stage_shared_for_load(Path(args.init_parent_w0).resolve(strict=True))
            p_doc = torch.load(str(staged_w0), map_location="cpu", weights_only=False, mmap=checkpoint_mmap_enabled(staged_w0))
            if isinstance(p_doc, dict) and ("model" in p_doc):
                if int(p_doc.get("step", -1)) != 0:
                    raise ValueError(f"--init-parent-w0 must be step=0 W_0, got step={p_doc.get('step')}!")
                p_sd = p_doc["model"]
            else:
                p_sd = p_doc
            tot_n_el = sum(p.numel() for p in model.parameters())
            matched_el = sum(p.numel() for n, p in model.named_parameters() if n in p_sd and tuple(p_sd[n].shape) == tuple(p.shape))
            if matched_el < int(0.85 * tot_n_el):
                raise ValueError(f"--init-parent-w0 matched only {matched_el}/{tot_n_el} elements (<85%)!")
            w0_stats = load_parent_w0_matching(model, p_sd)
            if rank == 0:
                print(f"[PARENT W0 MATCH] {w0_stats} ({matched_el}/{tot_n_el} elems) from {args.init_parent_w0}", flush=True)
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        p_info = model.count_parameters_breakdown()

        ddp_kw: Dict[str, Any] = {
            "device_ids": [local_rank],
            "broadcast_buffers": False,
            "find_unused_parameters": False,
        }
        if bool(args.deterministic_train):
            ddp_kw["bucket_cap_mb"] = 25
            ddp_kw["gradient_as_bucket_view"] = False
        ddp_runner = DDP(_AFv8LossDDPWrapper(model), **ddp_kw)
        ema = EMAModelFp32V8(model, decay=args.ema_decay) if rank == 0 else None
        ema_update_offset: int = 0
        init_from_meta: Optional[Dict[str, Any]] = None
        prior_full_split: bool = False
        if args.init_from:
            from actionsketch.ckpt_io import checkpoint_mmap_enabled, stage_shared_for_load

            init_path = Path(args.init_from).resolve(strict=True)
            staged_init_path = stage_shared_for_load(init_path)
            ck_init = torch.load(str(staged_init_path), map_location="cpu", weights_only=False, mmap=checkpoint_mmap_enabled(staged_init_path))
            if ck_init.get("schema_sha256") != SCHEMA_SHA256_V8:
                raise ValueError(
                    f"--init-from schema_sha256 mismatch: ckpt={ck_init.get('schema_sha256')} != {SCHEMA_SHA256_V8}"
                )
            src_cfg = ck_init.get("cfg", {})
            if not isinstance(src_cfg, dict):
                raise ValueError("--init-from checkpoint missing valid 'cfg' dict!")
            cur_cfg_d = asdict(cfg)
            for _ck in (
                "d_future", "d_action", "d_attn", "num_heads", "head_dim", "num_layers",
                "ffn_future", "ffn_action", "route_mode", "use_action_live_vis_kv",
                "use_future_intent_kv", "use_lang_1d_pe", "state_cond_dim",
            ):
                if src_cfg.get(_ck) != cur_cfg_d.get(_ck):
                    raise ValueError(
                        f"--init-from semantic cfg mismatch on {_ck}: ckpt={src_cfg.get(_ck)!r} vs target={cur_cfg_d.get(_ck)!r}!"
                    )
            if cur_cfg_d.get("use_lang_1d_pe") and src_cfg.get("lang_pe_mode", "legacy_prenorm") != cur_cfg_d.get("lang_pe_mode"):
                raise ValueError(
                    f"--init-from lang_pe_mode mismatch: ckpt={src_cfg.get('lang_pe_mode', 'legacy_prenorm')!r} vs target={cur_cfg_d.get('lang_pe_mode')!r}!"
                )
            if src_cfg.get("action_target_mode", "aff6_clipped") != cur_cfg_d.get("action_target_mode", "aff6_clipped"):
                raise ValueError(
                    f"--init-from action_target_mode mismatch: ckpt={src_cfg.get('action_target_mode', 'aff6_clipped')!r} vs target={cur_cfg_d.get('action_target_mode')!r}!"
                )
            for _lk, _ld in (
                ("action_lambda_cond", False),
                ("action_lambda_emb_mode", "legacy_linear"),
                ("future_lambda_cond", False),
                ("single_tau_cond", False),
                ("dual_horizon_10_5", False),
                ("use_grip_uncertainty_2d", False),
            ):
                if src_cfg.get(_lk, _ld) != cur_cfg_d.get(_lk, _ld):
                    raise ValueError(
                        f"--init-from {_lk} mismatch: ckpt={src_cfg.get(_lk, _ld)!r} vs target={cur_cfg_d.get(_lk, _ld)!r}!"
                    )
            saved_fixed_buffers = {k: v.detach().clone() for k, v in model.named_buffers()}
            model.load_state_dict(ck_init["model"], strict=True)
            if args.init_weights == "ema":
                if "ema" not in ck_init or "shadow" not in ck_init["ema"]:
                    raise KeyError("--init-weights ema requested but checkpoint lacks ema.shadow!")
                sh = ck_init["ema"]["shadow"]
                req_params = {n: p for n, p in model.named_parameters() if p.requires_grad}
                if set(sh.keys()) != set(req_params.keys()):
                    raise KeyError(
                        f"--init-weights ema shadow key mismatch! missing={set(req_params)-set(sh)}, extra={set(sh)-set(req_params)}"
                    )
                with torch.no_grad():
                    for k, p in req_params.items():
                        v = sh[k]
                        if tuple(v.shape) != tuple(p.shape) or v.dtype != torch.float32 or (not torch.isfinite(v).all()):
                            raise ValueError(f"Invalid init EMA tensor for {k}: shape={tuple(v.shape)} dtype={v.dtype}")
                        p.copy_(v.to(device=p.device, dtype=p.dtype))
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if not torch.isfinite(p).all():
                        raise FloatingPointError(f"Non-finite parameter {n} after --init-from!")
                for k, buf in model.named_buffers():
                    buf.copy_(saved_fixed_buffers[k])
                    assert torch.equal(buf, saved_fixed_buffers[k]), f"Buffer restore failed for {k}"
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
            for b in model.buffers():
                dist.broadcast(b.data, src=0)
            if ema is not None:
                if not bool(args.reset_ema_on_init):
                    if "ema" not in ck_init:
                        raise KeyError("--reset-ema-on-init=0 requested but ckpt has no 'ema' state!")
                    init_em_d = float(ck_init["ema"].get("decay", float("nan")))
                    if (not math.isfinite(init_em_d)) or abs(init_em_d - float(args.ema_decay)) > 1e-9:
                        raise ValueError(
                            f"--reset-ema-on-init=0 EMA decay mismatch: ckpt={init_em_d} vs target={args.ema_decay}!"
                        )
                    ema.load_state_dict(ck_init["ema"], device=device)
                    ema_update_offset = int(ema.num_updates)
                else:
                    ema = EMAModelFp32V8(model, decay=args.ema_decay)
                    ema_update_offset = 0
            src_args = ck_init.get("args", {}) if isinstance(ck_init.get("args"), dict) else {}
            if "action_loss_scale_mode" in src_args and src_args.get("action_loss_scale_mode") != args.action_loss_scale_mode:
                raise ValueError(
                    f"--init-from action_loss_scale_mode mismatch: ckpt={src_args.get('action_loss_scale_mode')!r} vs target={args.action_loss_scale_mode!r}!"
                )
            prior_full_split = bool(
                ck_init.get("holdout_diag_in_sample", False)
                or ck_init.get("train_split") == "full"
                or src_args.get("split") == "full"
            )
            _wte_info: list[Any] = [None, None]
            if rank == 0:
                try:
                    _wte_ft_sha = hashlib.sha256(
                        store.wte_weight_cpu.to(torch.float32).contiguous().numpy().tobytes()
                    ).hexdigest()
                    _wte_info = [_wte_ft_sha, None]
                except Exception as exc:
                    _wte_info = [None, f"{type(exc).__name__}: {exc}"]
            dist.broadcast_object_list(_wte_info, src=0)
            if _wte_info[1] is not None:
                raise RuntimeError(f"Rank-0 WTE SHA check failed: {_wte_info[1]}")
            wte_ft_sha256 = _wte_info[0]
            src_wte_sha = ck_init.get("wte_sha256")
            init_from_meta = {
                "path": str(init_path),
                "init_weights": str(args.init_weights),
                "reset_ema_on_init": bool(args.reset_ema_on_init),
                "src_step": int(ck_init.get("step", -1)),
                "src_stage": str(ck_init.get("stage", "calvin_af_train")),
                "src_train_split": ck_init.get("train_split", src_args.get("split")),
                "src_holdout_diag_in_sample": bool(prior_full_split),
                "src_route_mode": str(src_cfg.get("route_mode")),
                "src_sigma_f": float(src_cfg.get("sigma_f", float("nan"))),
                "src_sigma_a": list(src_cfg.get("sigma_a", [])),
                "src_wte_sha256": src_wte_sha,
                "ft_wte_sha256": wte_ft_sha256,
                "wte_sha_exact_match": bool(src_wte_sha == wte_ft_sha256) if src_wte_sha else None,
                "src_ttok_weights_sha256": ck_init.get("ttok_weights_sha256"),
            }
            if rank == 0:
                print(f"[AF-v8 INIT-FROM] {json.dumps(init_from_meta)}", flush=True)

        f_param_set = set(model.future_parameter_names())
        a_param_set = set(model.action_parameter_names())
        future_params = [p for n, p in model.named_parameters() if n in f_param_set]
        action_params = [p for n, p in model.named_parameters() if n in a_param_set]

        wte_gpu = store.wte_weight_cpu.to(device=device, dtype=torch.float32)

        loader = PrefetchedCalvinV8Loader(
            store, split=args.split, batch_size=args.batch_size, rank=rank, world_size=world_size, seed=args.seed,
            pin_memory=bool(args.pin_memory), cuda_device_idx=local_rank,
        )
        if int(args.total_steps) > 0:
            total_steps = int(args.total_steps)
            num_epochs_loop = max(1, (total_steps + loader.steps_per_epoch - 1) // loader.steps_per_epoch)
        else:
            total_steps = loader.steps_per_epoch * int(args.epochs)
            num_epochs_loop = int(args.epochs)
        if int(args.save_every) == 0:
            args.save_every = max(1, loader.steps_per_epoch // 2)
        if int(args.warmup_steps) > 0 and int(total_steps) <= int(args.warmup_steps):
            raise ValueError(f"Derived total_steps ({total_steps}) must be > --warmup-steps ({args.warmup_steps})")
        stop_at_step = min(total_steps, int(args.max_steps)) if int(args.max_steps) > 0 else total_steps
        holdout_diag_in_sample = (args.split == "full") or prior_full_split
        opt_kw: Dict[str, Any] = {"lr": args.lr, "betas": (0.9, float(args.beta2)), "eps": 1e-8}
        if bool(args.fused_adamw) and (device.type == "cuda"):
            opt_kw["fused"] = True
        elif bool(args.deterministic_train):
            opt_kw["foreach"] = False
            opt_kw["fused"] = False
        if abs(float(args.action_lr_scale) - 1.0) <= 1e-12:
            param_groups = build_optimizer_param_groups_v8(model, weight_decay=args.weight_decay)
        else:
            f_dec, f_nod, a_dec, a_nod = [], [], [], []
            for pname, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                is_dec = (p.ndim >= 2) and pname.endswith(".weight") and ("norm" not in pname.lower()) and ("emb" not in pname.lower())
                if pname in f_param_set:
                    (f_dec if is_dec else f_nod).append(p)
                else:
                    (a_dec if is_dec else a_nod).append(p)
            param_groups = [
                {"params": f_dec, "weight_decay": float(args.weight_decay), "lr_scale": 1.0},
                {"params": f_nod, "weight_decay": 0.0, "lr_scale": 1.0},
                {"params": a_dec, "weight_decay": float(args.weight_decay), "lr_scale": float(args.action_lr_scale)},
                {"params": a_nod, "weight_decay": 0.0, "lr_scale": float(args.action_lr_scale)},
            ]
        opt = torch.optim.AdamW(param_groups, **opt_kw)

        out_dir = Path(args.out_dir)
        ckpt_dir = out_dir / "checkpoints"
        _mk_err: list[Any] = [None]
        if rank == 0:
            try:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                print(
                    f"[AF-v31 START] params={p_info} split={args.split} (N={len(loader.indices)}, usable={loader.usable_windows_per_epoch}, drop_tail={loader.dropped_tail_windows_per_epoch}, in_sample_ho={holdout_diag_in_sample}) "
                    f"sigma_F={sigma_f_val:.5f} ({sigma_f_source}) stats={action_stats_source} L={cfg.num_layers} dA={cfg.d_action} fF={cfg.ffn_future} fA={cfg.ffn_action} "
                    f"route={cfg.route_mode} p_pair0={args.p_pair0} dual10_5={cfg.dual_horizon_10_5} sTau={cfg.single_tau_cond} g2d={cfg.use_grip_uncertainty_2d} intent_kv={cfg.use_future_intent_kv} lang_pe={cfg.use_lang_1d_pe}({cfg.lang_pe_mode}) "
                    f"lam={args.action_lambda_mode}({args.action_lambda_emb_mode},[{args.action_lambda_min},{args.action_lambda_max}],f_lam={args.future_lambda_cond},p_diag={args.p_diag},snr_p={args.snr_diag_prob},u_diag={args.uniform_diag_prob},snr_ref={args.snr_ref:.8f}) "
                    f"s_a={[round(x, 6) for x in action_s_a_eff]} sigma_a={[round(x, 6) for x in sigma_a_eff]} "
                    f"lr={args.lr:.2e} min_lr={min_lr_eff:.2e} beta2={args.beta2} pad=({args.pad_static},{args.pad_wrist}) photo={args.photometric_prob} eef_drop={args.eef_cur_drop_prob} hist_drop={args.hist_drop_prob} md_drop={args.m_d_drop_prob} "
                    f"steps/ep={loader.steps_per_epoch} total_steps={total_steps} stop_at={stop_at_step} raw_dtypes={store.source_raw_dtypes}",
                    flush=True,
                )
            except Exception as exc:
                _mk_err[0] = f"{type(exc).__name__}: {exc}"
        dist.broadcast_object_list(_mk_err, src=0)
        if _mk_err[0] is not None:
            raise RuntimeError(f"Rank-0 FT setup failed: {_mk_err[0]}")

        rng_aug = torch.Generator(device=device).manual_seed(args.seed + 1009 * rank + 17)
        rng_loss = torch.Generator(device=device).manual_seed(args.seed + 2017 * rank + 31)
        rng_eef = torch.Generator(device=device).manual_seed(args.seed + 3037 * rank + 53)
        rng_hist = torch.Generator(device=device).manual_seed(args.seed + 4049 * rank + 71)
        rng_phase = torch.Generator(device=device).manual_seed(args.seed + 5051 * rank + 89)

        g_step = 0
        start_epoch = 0
        start_step_in_epoch = 0
        if args.resume:
            from actionsketch.ckpt_io import checkpoint_mmap_enabled, stage_resume_for_load

            staged_res = stage_resume_for_load(args.resume)
            ck_res = torch.load(str(staged_res), map_location="cpu", weights_only=False, mmap=checkpoint_mmap_enabled(staged_res))
            if ck_res.get("schema_sha256") != SCHEMA_SHA256_V8:
                raise ValueError("--resume schema_sha256 mismatch!")
            if ck_res.get("source_sha256") != compute_source_files_sha256_v8(SCRIPT_DIR):
                raise ValueError("--resume source_sha256 mismatch!")
            if ck_res.get("cfg") != asdict(cfg):
                raise ValueError(f"--resume cfg mismatch! ckpt={ck_res.get('cfg')} vs current={asdict(cfg)}")
            if ck_res.get("ttok_weights_sha256") != str(ttok_doc["weights_sha256"]) or ck_res.get("e_tok_sha256") != str(ttok_doc["e_tok_sha256"]):
                raise ValueError("--resume T_tok SHA mismatch!")
            if ck_res.get("frontend_manifest") != store.uD_manifest.get("frontend_manifest"):
                raise ValueError("--resume frontend_manifest mismatch!")
            if ck_res.get("sigma_f_source") != sigma_f_source:
                raise ValueError(
                    f"--resume sigma_f_source mismatch: ckpt={ck_res.get('sigma_f_source')!r} vs cur={sigma_f_source!r}!"
                )
            res_step = int(ck_res.get("step", -1))
            if res_step < 0 or res_step > int(total_steps):
                raise ValueError(f"--resume step={res_step} out of [0, {total_steps}]!")
            res_meta = ck_res.get("resume_contract", {})
            if (
                int(res_meta.get("world_size", -1)) != int(world_size)
                or int(res_meta.get("steps_per_epoch", -1)) != int(loader.steps_per_epoch)
                or int(res_meta.get("total_steps", -1)) != int(total_steps)
            ):
                raise ValueError(f"--resume schedule/world_size mismatch: ckpt={res_meta} vs cur=({world_size},{loader.steps_per_epoch},{total_steps})")
            if "train_split" in res_meta:
                if (
                    res_meta.get("train_split") != args.split
                    or (type(res_meta.get("train_window_count")) is not int)
                    or res_meta.get("train_window_count") != int(len(loader.indices))
                    or (type(ck_res.get("train_window_count")) is not int)
                    or ck_res.get("train_window_count") != int(len(loader.indices))
                    or res_meta.get("train_indices_sha256") != loader.indices_sha256
                    or (type(res_meta.get("holdout_diag_in_sample")) is not bool)
                    or (type(ck_res.get("holdout_diag_in_sample")) is not bool)
                    or res_meta["holdout_diag_in_sample"] != ck_res["holdout_diag_in_sample"]
                ):
                    raise ValueError(f"--resume split contract mismatch: res_meta={res_meta!r}")
            else:
                if ("train_indices_sha256" in res_meta) and res_meta.get("train_indices_sha256") != loader.indices_sha256:
                    raise ValueError("--resume train_indices_sha256 mismatch!")
                if ("train_window_count" in res_meta) and (
                    (type(res_meta.get("train_window_count")) is not int)
                    or res_meta.get("train_window_count") != int(len(loader.indices))
                ):
                    raise ValueError("--resume train_window_count mismatch!")
            res_args = ck_res.get("args", {})
            if res_args.get("split", "train") != args.split:
                raise ValueError(f"--resume split mismatch: ckpt={res_args.get('split', 'train')!r} vs cur={args.split!r}")
            for _ak in (
                "seed", "batch_size", "epochs", "lr", "action_lr_scale", "beta2", "warmup_steps", "weight_decay", "grad_clip", "ema_decay",
                "p_pair0", "p_diag", "lang_pe_mode", "prob_action_corrupt", "lambda_a", "action_loss_scale_mode",
                "ode_grid", "pad_static", "pad_wrist", "photometric_prob", "eef_cur_drop_prob",
                "shared_continuous_tau", "dino_train_precision", "af_train_tf32", "fused_adamw",
                "pin_memory", "deterministic_train", "dino_compile_train", "sdpa_backend", "sigma_f_cal_windows",
                "d_action", "ffn_future", "ffn_action", "use_future_intent_kv",
                "action_lambda_mode", "action_lambda_min", "action_lambda_full_prob",
            ):
                if res_args.get(_ak) != getattr(args, _ak):
                    raise ValueError(f"--resume arg mismatch on {_ak}: ckpt={res_args.get(_ak)!r} vs cur={getattr(args, _ak)!r}")
            if res_args.get("action_target_mode", "aff6_unclipped") != args.action_target_mode:
                raise ValueError(
                    f"--resume action_target_mode mismatch: ckpt={res_args.get('action_target_mode', 'aff6_unclipped')!r} vs cur={args.action_target_mode!r}"
                )
            for _rk, _rd in (
                ("action_lambda_max", 1.0),
                ("action_lambda_emb_mode", "bell_log2"),
                ("future_lambda_cond", 1),
                ("single_tau_cond", 1),
                ("dual_horizon_10_5", 1),
                ("use_grip_uncertainty_2d", 1),
                ("hist_drop_prob", 0.15),
                ("m_d_drop_prob", 0.10),
                ("snr_diag_prob", 0.0),
                ("causal_offdiag_st", 0),
                ("uniform_diag_prob", 0.70),
                ("total_steps", 0),
                ("sigma_a_mode", "unclipped_full"),
            ):
                if res_args.get(_rk, _rd) != getattr(args, _rk):
                    raise ValueError(f"--resume arg mismatch on {_rk}: ckpt={res_args.get(_rk, _rd)!r} vs cur={getattr(args, _rk)!r}")
            ck_min_lr = float(res_meta.get("min_lr_eff", 0.10 * float(res_args.get("lr", args.lr))))
            if abs(ck_min_lr - float(min_lr_eff)) > 1e-12:
                raise ValueError(f"--resume min_lr_eff mismatch: ckpt={ck_min_lr!r} vs cur={min_lr_eff!r}")
            ck_snr_ref = float(res_meta.get("snr_ref_eff", res_args.get("snr_ref", CALVIN_UNCLIPPED_SNR_REF_FULL)))
            if abs(ck_snr_ref - float(args.snr_ref)) > 1e-9:
                raise ValueError(f"--resume snr_ref mismatch: ckpt={ck_snr_ref!r} vs cur={args.snr_ref!r}")
            if "action_s_a_eff" in res_meta:
                ck_sa = [float(x) for x in res_meta["action_s_a_eff"]]
                if len(ck_sa) != len(action_s_a_eff) or any(abs(a - b) > 1e-12 for a, b in zip(ck_sa, action_s_a_eff)):
                    raise ValueError(f"--resume action_s_a_eff mismatch: ckpt={ck_sa!r} vs cur={list(action_s_a_eff)!r}")
            cur_sd = model.state_dict()
            for bk, bv in model.named_buffers():
                if bk in cur_sd and (not torch.equal(ck_res["model"][bk].cpu(), bv.detach().cpu())):
                    raise ValueError(f"--resume fixed buffer mismatch on {bk}!")
            model.load_state_dict(ck_res["model"], strict=True)
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
            for b in model.buffers():
                dist.broadcast(b.data, src=0)
            if "optimizer" not in ck_res or (res_step > 0 and len(ck_res["optimizer"].get("state", {})) == 0):
                raise KeyError("--resume checkpoint missing valid optimizer state!")
            for _st_v in ck_res["optimizer"].get("state", {}).values():
                for _tk, _tv in _st_v.items():
                    if isinstance(_tv, torch.Tensor) and (not torch.isfinite(_tv).all()):
                        raise FloatingPointError(f"--resume non-finite optimizer tensor {_tk}!")
            opt.load_state_dict(ck_res["optimizer"])
            if res_step > 0:
                for _pg in opt.param_groups:
                    for _p in _pg["params"]:
                        _pst = opt.state.get(_p)
                        if (not isinstance(_pst, dict)) or (not {"step", "exp_avg", "exp_avg_sq"}.issubset(_pst.keys())):
                            raise ValueError("--resume incomplete per-param AdamW state!")
                        _sv = _pst["step"]
                        if isinstance(_sv, torch.Tensor):
                            if _sv.ndim != 0 or (not torch.isfinite(_sv).all()):
                                raise ValueError(f"--resume invalid AdamW step tensor shape={tuple(_sv.shape)}!")
                            _s_val = float(_sv.item())
                        elif isinstance(_sv, (int, float)) and (not isinstance(_sv, bool)):
                            _s_val = float(_sv)
                            if not math.isfinite(_s_val):
                                raise ValueError(f"--resume non-finite AdamW step={_sv!r}!")
                        else:
                            raise ValueError(f"--resume invalid AdamW step type={type(_sv).__name__}!")
                        if _s_val != float(res_step):
                            raise ValueError(f"--resume AdamW step={_s_val} != res_step={res_step}!")
                        for _mk in ("exp_avg", "exp_avg_sq"):
                            if tuple(_pst[_mk].shape) != tuple(_p.shape):
                                raise ValueError(f"--resume AdamW {_mk} shape mismatch!")
            ema_update_offset = int(ck_res.get("ema_update_offset", 0))
            _ema_res_err: list[Any] = [None]
            if ema is not None:
                try:
                    if "ema" not in ck_res:
                        raise KeyError("--resume checkpoint missing EMA state!")
                    em_d = float(ck_res["ema"].get("decay", float("nan")))
                    em_u = int(ck_res["ema"].get("num_updates", -1))
                    exp_em_u = int(ema_update_offset + res_step)
                    legacy_keep_ema = ("ema_update_offset" not in ck_res) and bool(res_args.get("init_from")) and (not bool(res_args.get("reset_ema_on_init", 1)))
                    if (not math.isfinite(em_d)) or abs(em_d - float(args.ema_decay)) > 1e-9 or em_u < 0 or ((not legacy_keep_ema) and em_u != exp_em_u):
                        raise ValueError(
                            f"--resume invalid EMA metadata decay={em_d} (exp {args.ema_decay}), num_updates={em_u} (exp {exp_em_u})!"
                        )
                    if legacy_keep_ema:
                        ema_update_offset = int(em_u - res_step)
                    ema.load_state_dict(ck_res["ema"], device=device)
                except Exception as exc:
                    _ema_res_err[0] = f"{type(exc).__name__}: {exc}"
            dist.broadcast_object_list(_ema_res_err, src=0)
            if _ema_res_err[0] is not None:
                raise RuntimeError(f"Rank-0 FT EMA resume failed: {_ema_res_err[0]}")
            rng_all = ck_res.get("rng_ranks")
            if not isinstance(rng_all, list) or len(rng_all) != int(world_size):
                raise KeyError(f"--resume checkpoint missing full rng_ranks[{world_size}]!")
            my_rng = rng_all[rank]
            if int(my_rng.get("rank", -1)) != int(rank):
                raise ValueError(f"--resume rng_ranks[{rank}] has wrong rank tag {my_rng.get('rank')}!")
            rng_aug.set_state(my_rng["rng_aug"].cpu())
            rng_loss.set_state(my_rng["rng_loss"].cpu())
            rng_eef.set_state(my_rng["rng_eef"].cpu())
            if ("rng_hist" not in my_rng) or (my_rng["rng_hist"] is None) or ("rng_phase" not in my_rng) or (my_rng["rng_phase"] is None):
                raise KeyError(f"--resume V3.1 checkpoint rng_ranks[{rank}] missing required rng_hist/rng_phase state!")
            rng_hist.set_state(my_rng["rng_hist"].cpu())
            rng_phase.set_state(my_rng["rng_phase"].cpu())
            if "torch_cpu" in my_rng:
                torch.set_rng_state(my_rng["torch_cpu"].cpu())
            if "torch_cuda" in my_rng and my_rng["torch_cuda"] is not None and device.type == "cuda":
                torch.cuda.set_rng_state(my_rng["torch_cuda"].cpu(), device=device)
            if "python" in my_rng:
                random.setstate(my_rng["python"])
            if "numpy" in my_rng:
                np.random.set_state(my_rng["numpy"])
            g_step = res_step
            start_epoch = g_step // loader.steps_per_epoch
            start_step_in_epoch = g_step % loader.steps_per_epoch
            init_from_meta = ck_res.get("init_from_meta")
            holdout_diag_in_sample = bool(holdout_diag_in_sample or ck_res.get("holdout_diag_in_sample", False))
            if rank == 0:
                print(f"[AF-v31 RESUME] Exact full-rank restore step={g_step} (ep={start_epoch}, step_in_ep={start_step_in_epoch}, in_sample_ho={holdout_diag_in_sample}) from {args.resume}", flush=True)
        t_start = time.time()
        acc = torch.zeros(20, device=device, dtype=torch.float64)
        dp_cum = torch.zeros(4, device=device, dtype=torch.float64)
        if args.resume:
            _dps = ck_res.get("dual_phase_stats")
            if float(args.p_pair0) > 0.0:
                _req_dp = ("n_pair0_total", "n_act_p0_total", "n_pair5_total", "n_act_p5_total")
                if (not isinstance(_dps, dict)) or any((k not in _dps) or (type(_dps[k]) is not int) or _dps[k] < 0 for k in _req_dp):
                    raise ValueError(f"--resume invalid/missing dual_phase_stats with --p-pair0 > 0: {_dps!r}")
            if isinstance(_dps, dict) and rank == 0:
                dp_cum[0] = float(_dps.get("n_pair0_total", 0.0))
                dp_cum[1] = float(_dps.get("n_act_p0_total", 0.0))
                dp_cum[2] = float(_dps.get("n_pair5_total", 0.0))
                dp_cum[3] = float(_dps.get("n_act_p5_total", 0.0))
        gnorm_f_acc = torch.zeros((), device=device, dtype=torch.float64)
        gnorm_a_acc = torch.zeros((), device=device, dtype=torch.float64)
        gnorm_n = 0
        metrics_f = (out_dir / "metrics.jsonl").open("a", encoding="utf-8") if rank == 0 else None
        wb_dir_env = os.environ.get("SWANLAB_LOG_DIR", "").strip()
        wb_logger = OptionalWandbLogger(
            enabled=(rank == 0),
            project="ActionSketch",
            run_name=f"af_v31_{out_dir.name}",
            group="af_v31",
            config={"cfg": asdict(cfg), "args": vars(args), "total_steps": int(total_steps), "world_size": int(world_size)},
            save_dir=Path(wb_dir_env) if wb_dir_env else (out_dir / "swanlog"),
        )

        def _save_ckpt_collective(step_now: int, tag: str) -> Optional[Path]:
            local_rng = {
                "rank": int(rank),
                "rng_aug": rng_aug.get_state().cpu(),
                "rng_loss": rng_loss.get_state().cpu(),
                "rng_eef": rng_eef.get_state().cpu(),
                "rng_hist": rng_hist.get_state().cpu(),
                "rng_phase": rng_phase.get_state().cpu(),
                "torch_cpu": torch.get_rng_state().cpu(),
                "torch_cuda": (torch.cuda.get_rng_state(device).cpu() if device.type == "cuda" else None),
                "python": random.getstate(),
                "numpy": np.random.get_state(),
            }
            gathered_rng: list[Any] = [None for _ in range(world_size)]
            dist.all_gather_object(gathered_rng, local_rng)
            dp_sync = dp_cum.clone()
            dist.all_reduce(dp_sync, op=dist.ReduceOp.SUM)
            if rank != 0:
                return None
            assert ema is not None
            cpath = ckpt_dir / f"ckpt_{tag}.pt"
            repro_manifest = {
                "python": sys.version.split()[0],
                "torch": str(torch.__version__),
                "cuda": str(torch.version.cuda),
                "cudnn": int(torch.backends.cudnn.version()) if torch.backends.cudnn.version() is not None else None,
                "nccl": list(torch.cuda.nccl.version()) if torch.cuda.is_available() else None,
                "numpy": str(np.__version__),
                "gpu_name": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
                "world_size": int(world_size),
                "deterministic_train": bool(args.deterministic_train),
                "use_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
                "dino_compile_train": bool(args.dino_compile_train),
                "sdpa_backend": str(args.sdpa_backend),
                "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
                "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                "adamw_foreach": (False if bool(args.deterministic_train) else None),
                "adamw_fused": bool(args.fused_adamw),
                "clip_foreach": (False if bool(args.deterministic_train) else None),
                "ddp_bucket_cap_mb": (25 if bool(args.deterministic_train) else None),
                "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
                "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
                "NCCL_ALGO": os.environ.get("NCCL_ALGO"),
                "NCCL_PROTO": os.environ.get("NCCL_PROTO"),
                "NCCL_NVLS_ENABLE": os.environ.get("NCCL_NVLS_ENABLE"),
            }
            payload = {
                "schema_version": SCHEMA_VERSION,
                "schema_sha256": SCHEMA_SHA256_V8,
                "stage": "calvin_af_train",
                "train_split": str(args.split),
                "train_window_count": int(len(loader.indices)),
                "train_indices_sha256": str(loader.indices_sha256),
                "usable_windows_per_epoch": int(loader.usable_windows_per_epoch),
                "dropped_tail_windows_per_epoch": int(loader.dropped_tail_windows_per_epoch),
                "holdout_diag_in_sample": bool(holdout_diag_in_sample),
                "source_sha256": compute_source_files_sha256_v8(SCRIPT_DIR),
                "init_from_meta": init_from_meta,
                "ema_update_offset": int(ema_update_offset),
                "dual_phase_stats": {
                    "n_pair0_total": int(round(float(dp_sync[0].item()))),
                    "n_act_p0_total": int(round(float(dp_sync[1].item()))),
                    "n_pair5_total": int(round(float(dp_sync[2].item()))),
                    "n_act_p5_total": int(round(float(dp_sync[3].item()))),
                },
                "repro_manifest": repro_manifest,
                "cfg": asdict(cfg),
                "sigma_f_source": sigma_f_source,
                "sigma_a_mode": str(args.sigma_a_mode),
                "action_s_a_eff": [float(x) for x in action_s_a_eff],
                "snr_ref_eff": float(args.snr_ref),
                "ttok_path": str(ttok_path),
                "ttok_weights_sha256": str(ttok_doc["weights_sha256"]),
                "e_tok_sha256": str(ttok_doc["e_tok_sha256"]),
                "frontend_manifest": store.uD_manifest.get("frontend_manifest"),
                "step": int(step_now),
                "resume_contract": {
                    "world_size": int(world_size),
                    "steps_per_epoch": int(loader.steps_per_epoch),
                    "total_steps": int(total_steps),
                    "min_lr_eff": float(min_lr_eff),
                    "train_split": str(args.split),
                    "train_window_count": int(len(loader.indices)),
                    "train_indices_sha256": str(loader.indices_sha256),
                    "holdout_diag_in_sample": bool(holdout_diag_in_sample),
                    "sigma_a_mode": str(args.sigma_a_mode),
                    "action_s_a_eff": [float(x) for x in action_s_a_eff],
                    "snr_ref_eff": float(args.snr_ref),
                },
                "args": vars(args),
                "model": {k: v.detach().cpu().to(torch.float32) for k, v in model.state_dict().items()},
                "ema": ema.state_dict(),
                "optimizer": opt.state_dict(),
                "rng_ranks": gathered_rng,
            }
            tmp = cpath.with_name(f".{cpath.name}.tmp.{os.getpid()}")
            torch.save(payload, str(tmp))
            os.replace(str(tmp), str(cpath))
            return cpath

        for ep in range(start_epoch, num_epochs_loop):
            if g_step >= stop_at_step:
                break
            ddp_runner.train()
            ep_start_step = start_step_in_epoch if ep == start_epoch else 0
            for batch in loader.iter_epoch(epoch=ep, start_step=ep_start_step):
                if g_step >= stop_at_step:
                    break
                g_step += 1
                lr_now = args.lr * _lr_mult(g_step, total_steps, args.warmup_steps, min_ratio=min_ratio)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now * float(pg.get("lr_scale", 1.0))

                B = int(batch["A_D_5"].shape[0])
                is_pair0_row = (
                    (torch.rand((B,), device=device, generator=rng_phase) < float(args.p_pair0))
                    if float(args.p_pair0) > 0.0
                    else torch.zeros((B,), device=device, dtype=torch.bool)
                )
                if cfg.route_mode != "route1_delta":
                    m4_p0 = is_pair0_row.view(B, 1, 1, 1)
                    st_cur_u8 = torch.where(
                        m4_p0,
                        batch["t0_static_u8"].to(device, non_blocking=True),
                        batch["t5_static_u8"].to(device, non_blocking=True),
                    )
                    wr_cur_u8 = torch.where(
                        m4_p0,
                        batch["t0_wrist_u8"].to(device, non_blocking=True),
                        batch["t5_wrist_u8"].to(device, non_blocking=True),
                    )
                    st_cur = resize_224_bilinear_u8_to_f32(st_cur_u8)
                    wr_cur = resize_224_bilinear_u8_to_f32(wr_cur_u8)
                    st10 = resize_224_bilinear_u8_to_f32(batch["t10_static_u8"].to(device, non_blocking=True))
                    wr10 = resize_224_bilinear_u8_to_f32(batch["t10_wrist_u8"].to(device, non_blocking=True))
                    st_cur, wr_cur, st10, wr10, dy_s, dx_s, dy_w, dx_w = augment_pair_synced_images_v8(
                        st_cur, wr_cur, st10, wr10,
                        pad_static=args.pad_static, pad_wrist=args.pad_wrist,
                        photometric_prob=args.photometric_prob, generator=rng_aug,
                    )
                    z_cur_arg: Optional[torch.Tensor]
                    z0_arg: Optional[torch.Tensor]
                    z5_arg: Optional[torch.Tensor]
                    z_cur_arg, z10 = dino_train.encode_pair(st_cur, wr_cur, st10, wr10)
                    z0_arg, z5_arg = None, None
                else:
                    st0 = resize_224_bilinear_u8_to_f32(batch["t0_static_u8"].to(device, non_blocking=True))
                    wr0 = resize_224_bilinear_u8_to_f32(batch["t0_wrist_u8"].to(device, non_blocking=True))
                    st5 = resize_224_bilinear_u8_to_f32(batch["t5_static_u8"].to(device, non_blocking=True))
                    wr5 = resize_224_bilinear_u8_to_f32(batch["t5_wrist_u8"].to(device, non_blocking=True))
                    st10 = resize_224_bilinear_u8_to_f32(batch["t10_static_u8"].to(device, non_blocking=True))
                    wr10 = resize_224_bilinear_u8_to_f32(batch["t10_wrist_u8"].to(device, non_blocking=True))
                    st0, wr0, st5, wr5, st10, wr10, dy_s, dx_s, dy_w, dx_w = augment_triple_synced_images_v8(
                        st0, wr0, st5, wr5, st10, wr10,
                        pad_static=args.pad_static, pad_wrist=args.pad_wrist,
                        photometric_prob=args.photometric_prob, generator=rng_aug,
                    )
                    z0_arg, z5_arg, z10 = dino_train.encode_triple(st0, wr0, st5, wr5, st10, wr10)
                    z_cur_arg = None

                with torch.no_grad():
                    F0_u = ttok.lift_from_u(batch["u_D"].to(device, non_blocking=True))
                    if cfg.route_mode == "route1_delta":
                        F0_canon = F0_u - ttok.lift_from_hard_vq(batch["cur_vq"].to(device, non_blocking=True))
                    else:
                        F0_canon = F0_u

                eef_keep = (
                    (torch.rand((B,), device=device, generator=rng_eef) >= float(args.eef_cur_drop_prob))
                    if args.eef_cur_drop_prob > 0.0
                    else None
                )
                hist_keep = (
                    (torch.rand((B,), device=device, generator=rng_hist) >= float(args.hist_drop_prob))
                    if args.hist_drop_prob > 0.0
                    else None
                )

                st19_5 = encode_state19_fp64_to_fp32(
                    state7_cur=batch["state7_t5_f64"].to(device, non_blocking=True),
                    state7_cur_valid=batch["state7_t5_valid"].to(device, non_blocking=True),
                    state7_prev5=batch["state7_t0_f64"].to(device, non_blocking=True),
                    state7_prev5_valid=batch["state7_t0_valid"].to(device, non_blocking=True),
                    has_prev5=None,
                    eef_cur_keep=eef_keep,
                    hist_keep=hist_keep,
                )
                st19_0 = encode_state19_fp64_to_fp32(
                    state7_cur=batch["state7_t0_f64"].to(device, non_blocking=True),
                    state7_cur_valid=batch["state7_t0_valid"].to(device, non_blocking=True),
                    state7_prev5=batch["state7_t0_prev5_f64"].to(device, non_blocking=True),
                    state7_prev5_valid=batch["state7_t0_prev5_valid"].to(device, non_blocking=True),
                    has_prev5=batch["has_t0_prev5"].to(device, non_blocking=True),
                    eef_cur_keep=eef_keep,
                    hist_keep=hist_keep,
                )

                instr_ids = batch["instr_ids"].to(device, non_blocking=True)
                instr_valid = batch["instr_valid"].to(device, non_blocking=True)
                ids_safe = torch.where(instr_valid, instr_ids, torch.zeros_like(instr_ids))
                wte = F.embedding(ids_safe, wte_gpu)
                wte = torch.where(instr_valid.unsqueeze(-1), wte, torch.zeros_like(wte))

                _a_tgt_5 = batch["A_exec_phys_5"] if args.action_target_mode == "aff6_unclipped" else batch["A_star_clip_5"]
                _a_tgt_0 = batch["A_exec_phys_0"] if args.action_target_mode == "aff6_unclipped" else batch["A_star_clip_0"]
                _action_s_a_eff = action_s_a_eff
                opt.zero_grad(set_to_none=True)
                with _scoped_tf32(bool(args.af_train_tf32) and (device.type == "cuda")):
                    out = ddp_runner(
                        Z_cur=z_cur_arg, Z_0=z0_arg, Z_5=z5_arg, Z_10=z10, F_0_canon=F0_canon,
                        is_pair0_override=is_pair0_row,
                        dy_s=dy_s, dx_s=dx_s, dy_w=dy_w, dx_w=dx_w,
                        A_D_10=batch["A_D_10"].to(device, non_blocking=True),
                        p_open_10=batch["p_open_10"].to(device, non_blocking=True),
                        A_target_0=_a_tgt_0.to(device, non_blocking=True),
                        A_target_5=_a_tgt_5.to(device, non_blocking=True),
                        state_p0=st19_0,
                        state_p5=st19_5,
                        instr_wte=wte, instr_valid=instr_valid,
                        action_s_a=_action_s_a_eff,
                        p_pair0=args.p_pair0, p_diag=args.p_diag,
                        shared_continuous_tau=bool(args.shared_continuous_tau),
                        prob_action_corrupt=args.prob_action_corrupt,
                        m_d_drop_prob=args.m_d_drop_prob,
                        lambda_a=args.lambda_a,
                        action_loss_scale_mode=args.action_loss_scale_mode,
                        action_lambda_mode=args.action_lambda_mode,
                        action_lambda_min=args.action_lambda_min,
                        action_lambda_max=args.action_lambda_max,
                        action_lambda_full_prob=args.action_lambda_full_prob,
                        snr_diag_prob=args.snr_diag_prob,
                        uniform_diag_prob=args.uniform_diag_prob,
                        causal_offdiag_st=bool(args.causal_offdiag_st),
                        snr_ref=args.snr_ref,
                        ode_grid_name=args.ode_grid,
                        generator=rng_loss,
                    )
                    loss = out["loss"]
                    finite_flag = torch.isfinite(loss).to(dtype=torch.int32).view(1)
                    dist.all_reduce(finite_flag, op=dist.ReduceOp.MIN)
                    if int(finite_flag.item()) == 0:
                        raise FloatingPointError(f"Non-finite loss across ranks at step={g_step}")
                    has_global_valid = (float(out["n_f_global"].item()) > 0.0) or (float(out["n_paired_global"].item()) > 0.0)
                    if has_global_valid:
                        loss.backward()
                if has_global_valid:
                    _clip_kw = {"error_if_nonfinite": True}
                    if bool(args.deterministic_train):
                        _clip_kw["foreach"] = False
                    gnorm_f = torch.nn.utils.clip_grad_norm_(future_params, args.grad_clip, **_clip_kw)
                    gnorm_a = torch.nn.utils.clip_grad_norm_(action_params, args.grad_clip, **_clip_kw)
                    opt.step()
                    if ema is not None:
                        ema.update(model)
                else:
                    opt.zero_grad(set_to_none=True)
                    gnorm_f = torch.zeros((), device=device, dtype=torch.float32)
                    gnorm_a = torch.zeros((), device=device, dtype=torch.float32)

                acc[0] += out["loss_F"].to(torch.float64)
                acc[1] += out["loss_F_pair_sum"].to(torch.float64)
                acc[2] += out["loss_F_wm_sum"].to(torch.float64)
                acc[3] += out["loss_A_sum"].to(torch.float64)
                acc[4] += out["loss_g_sum"].to(torch.float64)
                acc[5] += out["n_paired"].to(torch.float64)
                acc[6] += out["n_wm"].to(torch.float64)
                acc[7] += 1.0
                acc[8] += out["n_act"].to(torch.float64)
                acc[9] += out["loss_A_p0_scalar_sum"].to(torch.float64)
                acc[10] += out["loss_A_p5_scalar_sum"].to(torch.float64)
                acc[11] += out["n_act_p0"].to(torch.float64)
                acc[12] += out["n_act_p5"].to(torch.float64)
                acc[13] += out["n_pair0"].to(torch.float64)
                acc[14] += out["n_pair5"].to(torch.float64)
                acc[15] += out["loss_A_p0_head5_sum"].to(torch.float64)
                acc[16] += out["loss_A_p0_tail5_sum"].to(torch.float64)
                acc[17] += out["n_act_p0_head5"].to(torch.float64)
                acc[18] += out["n_act_p0_tail5"].to(torch.float64)
                acc[19] += out["n_f_valid"].to(torch.float64)
                dp_cum[0] += out["n_pair0"].to(torch.float64)
                dp_cum[1] += out["n_act_p0"].to(torch.float64)
                dp_cum[2] += out["n_pair5"].to(torch.float64)
                dp_cum[3] += out["n_act_p5"].to(torch.float64)
                gnorm_f_acc += gnorm_f.detach().to(torch.float64)
                gnorm_a_acc += gnorm_a.detach().to(torch.float64)
                gnorm_n += 1

                if g_step % args.log_every == 0 or g_step == stop_at_step:
                    g_acc = acc.clone()
                    dist.all_reduce(g_acc, op=dist.ReduceOp.SUM)
                    if rank == 0:
                        lF_m = float(g_acc[0].item()) / max(1.0, float(g_acc[7].item()))
                        lFp_m = float(g_acc[1].item()) / max(1.0, float(g_acc[19].item()))
                        lA_m = float(g_acc[3].item()) / max(1.0, float(g_acc[5].item()))
                        gf_m = float(gnorm_f_acc.item()) / max(1, gnorm_n)
                        ga_m = float(gnorm_a_acc.item()) / max(1, gnorm_n)
                        el = time.time() - t_start
                        eta = (stop_at_step - g_step) * (el / max(1, g_step - start_epoch * loader.steps_per_epoch - start_step_in_epoch))
                        p0_str = ""
                        lA0_m = 0.0
                        lA0_h5 = 0.0
                        lA0_t5 = 0.0
                        lA5_m = 0.0
                        if float(args.p_pair0) > 0.0:
                            lA0_m = float(g_acc[9].item()) / max(1.0, float(g_acc[11].item()))
                            lA0_h5 = float(g_acc[15].item()) / max(1.0, float(g_acc[17].item()))
                            lA0_t5 = float(g_acc[16].item()) / max(1.0, float(g_acc[18].item()))
                            lA5_m = float(g_acc[10].item()) / max(1.0, float(g_acc[12].item()))
                            p0_str = f" (p0={lA0_m:.4f}[h5={lA0_h5:.4f}/t5={lA0_t5:.4f}]/{int(g_acc[13].item())} p5={lA5_m:.4f}/{int(g_acc[14].item())})"
                        tot_m = lF_m + args.lambda_a * lA_m
                        print(
                            f"[step {g_step:05d}/{total_steps:05d}] loss={tot_m:.4f} "
                            f"lF={lF_m:.4f} (pair={lFp_m:.4f}) lA={lA_m:.4f}{p0_str} "
                            f"gF={gf_m:.2f} gA={ga_m:.2f} "
                            f"lr={lr_now:.2e} el={el/60:.1f}m eta={eta/60:.1f}m",
                            flush=True,
                        )
                        m_rec = {
                            "step": int(g_step),
                            "loss": round(tot_m, 6),
                            "loss_F": round(lF_m, 6),
                            "loss_A": round(lA_m, 6),
                            "loss_A_p0": round(lA0_m, 6),
                            "loss_A_p0_head5": round(lA0_h5, 6),
                            "loss_A_p0_tail5": round(lA0_t5, 6),
                            "loss_A_p5": round(lA5_m, 6),
                            "gnorm_F": round(gf_m, 4),
                            "gnorm_A": round(ga_m, 4),
                            "lr": float(lr_now),
                            "elapsed_s": round(el, 1),
                        }
                        if metrics_f is not None:
                            metrics_f.write(json.dumps(m_rec) + "\n")
                            metrics_f.flush()
                        wb_logger.log(
                            {
                                "train/loss": tot_m,
                                "train/loss_F": lF_m,
                                "train/loss_A": lA_m,
                                "train/loss_A_p0": lA0_m,
                                "train/loss_A_p0_head5": lA0_h5,
                                "train/loss_A_p0_tail5": lA0_t5,
                                "train/loss_A_p5": lA5_m,
                                "train/gnorm_F": gf_m,
                                "train/gnorm_A": ga_m,
                                "train/lr": lr_now,
                            },
                            step=g_step,
                        )
                    acc.zero_()
                    gnorm_f_acc.zero_()
                    gnorm_a_acc.zero_()
                    gnorm_n = 0

                if g_step % args.save_every == 0 or g_step == stop_at_step:
                    cpath = _save_ckpt_collective(g_step, f"step_{g_step:06d}")
                    if rank == 0 and cpath is not None:
                        print(f"[CKPT SAVED] {cpath}", flush=True)
                        keep_k = int(args.keep_last_ckpts)
                        if keep_k > 0:
                            saved_steps: list[tuple[int, Path]] = []
                            for cp_old in ckpt_dir.glob("ckpt_step_*.pt"):
                                suf = cp_old.stem[len("ckpt_step_"):]
                                if suf.isdigit():
                                    saved_steps.append((int(suf), cp_old))
                            saved_steps.sort(key=lambda x: x[0])
                            for _st_old, cp_del in saved_steps[:-keep_k]:
                                if cp_del.resolve() != cpath.resolve():
                                    cp_del.unlink(missing_ok=True)
                                    print(f"[CKPT PRUNED] {cp_del.name} (keep_last={keep_k})", flush=True)
                if g_step >= stop_at_step:
                    break
            if g_step >= stop_at_step:
                break

        dist.barrier()
        if rank == 0:
            assert ema is not None
            enforce_no_tf32_strict()
            ema.copy_to(model)
            diag_split = "val" if (args.split == "train" and len(store.base.holdout_window_indices) > 0) else "full"
            diag = run_offline_holdout_diagnostics_v8(
                model, dino, ttok, store, wte_gpu, device,
                ode_grid_name=args.ode_grid,
                p_pair0=float(args.p_pair0),
                diag_split=diag_split,
            )
            diag["in_sample"] = bool(holdout_diag_in_sample)
            diag["diag_split"] = diag_split
            diag["metric_role"] = "full_split_diagnostic" if holdout_diag_in_sample else "holdout"
            diag["config"] = {
                "schema_sha256": SCHEMA_SHA256_V8,
                "train_split": str(args.split),
                "train_window_count": int(len(loader.indices)),
                "train_indices_sha256": str(loader.indices_sha256),
                "sigma_f_source": sigma_f_source,
                "action_stats_source": action_stats_source,
                "min_lr_eff": float(min_lr_eff),
                "total_steps": int(total_steps),
                "cfg": asdict(cfg),
                "args": vars(args),
                "step": int(g_step),
            }
            diag_name = "full_diag_ema.json" if diag_split == "full" else "holdout_diag_ema.json"
            diag_path = out_dir / diag_name
            diag_tmp = out_dir / f".{diag_name}.tmp.{os.getpid()}"
            diag_tmp.write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
            os.replace(str(diag_tmp), str(diag_path))
            print(f"[OFFLINE DIAG EMA split={diag_split} in_sample={holdout_diag_in_sample}] {json.dumps(diag)}", flush=True)
    finally:
        if "wb_logger" in locals():
            wb_logger.finish()
        if "metrics_f" in locals() and metrics_f is not None:
            metrics_f.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
