from __future__ import annotations

import hashlib
import json
import math
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch


ARCH_NAME: str = "ActionSketch_AF_v31_DualPhase_PBF"
SCHEMA_VERSION: str = "af_v31_dualphase_pbf_20261226"

HORIZON: int = 10
SUFFIX_LEN: int = 5
MOTION_DIM: int = 6
ACTION_DIM: int = 7
ACTION_BINS: int = 16
BIN_WIDTH: float = 2.0 / float(ACTION_BINS)

LFQ_VOCAB: int = 8192
LFQ_TOTAL_TOKENS: int = 256
DINO_VIEW_TOKENS: int = 196
DINO_TOTAL_TOKENS: int = 392
DINO_FEAT_DIM: int = 768

MAX_INSTR_TOKENS: int = 64
LLADA_WTE_DIM: int = 4096

def compute_sigma_a_from_s_a(s_a: Sequence[float]) -> Tuple[float, ...]:
    vals = tuple(float(x) for x in s_a)
    if len(vals) != MOTION_DIM or any((not math.isfinite(x)) or x <= 0.0 for x in vals):
        raise ValueError(f"Invalid s_a={vals!r}: expected {MOTION_DIM} finite positive floats")
    return tuple(float(min(BIN_WIDTH, max(0.5 * BIN_WIDTH, 0.5 * s))) for s in vals)


GLOBAL_S_A: Tuple[float, ...] = (0.13367, 0.12208, 0.16043, 0.30101, 0.25494, 0.15288)
GLOBAL_S_A_UNCLIPPED: Tuple[float, ...] = (0.13165238, 0.12870885, 0.17183224, 0.31186814, 0.26534391, 0.14546874)
CALVIN_UNCLIPPED_SNR_REF: float = 2.11534012
GLOBAL_S_A_UNCLIPPED_FULL: Tuple[float, ...] = (0.13246359, 0.12925882, 0.17271920, 0.31322889, 0.26688061, 0.14597933)
SIGMA_A_CALVIN_UNCLIPPED_FULL: Tuple[float, ...] = compute_sigma_a_from_s_a(GLOBAL_S_A_UNCLIPPED_FULL)
CALVIN_UNCLIPPED_SNR_REF_FULL: float = float(
    sum(s / sig for s, sig in zip(GLOBAL_S_A_UNCLIPPED_FULL, SIGMA_A_CALVIN_UNCLIPPED_FULL)) / float(MOTION_DIM)
)
ACTION_RES_M2_CALVIN_P0: Tuple[float, ...] = (0.01548271, 0.01480578, 0.02627152, 0.08967815, 0.06399872, 0.02114526)
ACTION_RES_M2_CALVIN_P5: Tuple[float, ...] = (0.01591912, 0.01466185, 0.02801051, 0.08580693, 0.06645954, 0.02117308)
SIGMA_A_CALVIN: Tuple[float, ...] = SIGMA_A_CALVIN_UNCLIPPED_FULL
BIN_CENTERS_16_FP64: Tuple[float, ...] = tuple(-0.9375 + 0.125 * k for k in range(ACTION_BINS))

CLIPPED_ACTION_LO_6: Tuple[float, ...] = (-1.0, -1.0, -1.0, -1.0, -1.0, -1.0)
CLIPPED_ACTION_HI_6: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

ODE_GRIDS_V8: Dict[str, Tuple[float, ...]] = {
    "k4_front": (0.0, 0.125, 0.375, 0.75, 1.0),
    "k4_uniform": (0.0, 0.25, 0.50, 0.75, 1.0),
    "k2_uniform": (0.0, 0.50, 1.0),
    "k1_direct": (0.0, 1.0),
    "k8_uniform": tuple(i / 8.0 for i in range(9)),
}

STATE7_DELTA_XYZ_SCALE_M: float = 0.50
STATE_PREV5_XYZ_SCALE_M: float = 0.05
GRIP_WIDTH_VALID_LO_M: float = -0.01
GRIP_WIDTH_VALID_HI_M: float = 0.15
GRIP_WIDTH_MAX_M: float = 0.08
CALVIN_NOMINAL_HZ: float = 30.0

ROT_XY_COND_JUMP_PROBS: Tuple[float, float] = (0.245990, 0.246381)

STATE_COND_DIM: int = 19
STATE_COND_DIM_LEGACY22: int = 22
STATE_COND_DIM_LEGACY35: int = 35
TAU_FOURIER_DIM: int = 64
PE_TARGET_RMS: float = 0.25
TAU_MAX_FP32: float = float(np.nextafter(np.float32(1.0), np.float32(0.0)))
MID1_EULER_CANONICAL_GRID: str = "k4_front"
MID1_EULER_EVAL_TIMES: Tuple[float, ...] = (0.0, 0.125, 0.25, 0.625)

TRAIN_SOURCE_FILES_V8: Tuple[str, ...] = (
    "actionsketch/schema.py",
    "actionsketch/ttok.py",
    "actionsketch/model.py",
    "actionsketch/losses.py",
    "actionsketch/calvin_dataset.py",
    "scripts/train_af.py",
)
EVAL_SOURCE_FILES_V8: Tuple[str, ...] = (
    "actionsketch/schema.py",
    "actionsketch/ttok.py",
    "actionsketch/model.py",
    "actionsketch/gripper.py",
    "actionsketch/frontends.py",
    "actionsketch/eval_utils.py",
    "scripts/eval_calvin.py",
)
CORE_SOURCE_FILES_V8: Tuple[str, ...] = TRAIN_SOURCE_FILES_V8

FROZEN_PREDECESSOR_V31_SOURCE_SHAS_V8: Tuple[Dict[str, str], ...] = (
    {
        "actionsketch/schema.py": "be2b228ba7994d439b64e4a8bfcde074ec8f19f5140f3221705b29f800e23afb",
        "actionsketch/calvin_dataset.py": "0e11af509004c5b4254cc3adf773039404d70ed3811061511c42fe3f556c724b",
        "actionsketch/ttok.py": "3d0524a41ad6a1253290d015bea8a4c4191ffdf0f09eb09ca292eb9a17c0fa94",
        "actionsketch/model.py": "4c4fd803a22130010e4cccb2910ae696748c55d0c13c7d586389a75d1aeab23c",
        "actionsketch/losses.py": "944a9abddb8274135601d9a732c7c5530b800f1c07e0d9e6dba47457e30f95bd",
        "scripts/train_af.py": "e89bd0dcda1e0139e76d05994ca15b260010472342b3b68629538dbfbfa6562f",
        "scripts/eval_calvin.py": "f5a4d6d52e2b0a9b7e9819f934e1bbdda04edb8220b1fbbcbc3ed5946d024123",
    },
    {
        "actionsketch/schema.py": "5f0fa3963a650120b4abd4003c08b617c379dcd52cadf053cb6180503b16b2e4",
        "actionsketch/ttok.py": "3d0524a41ad6a1253290d015bea8a4c4191ffdf0f09eb09ca292eb9a17c0fa94",
        "actionsketch/model.py": "2850dc0f4020b6422f6b5ce63287ae58251a7ab333d6322b57c0a09d0550eb33",
        "actionsketch/losses.py": "d06107bfe8adee9e3ada98db8a0e56c5f5ade861a3d93e9b3176e68a48684f18",
        "actionsketch/calvin_dataset.py": "66cdb56d3da2f5b44681902a1474ffbc246fd7b05c49f661b7b4bf9a3e9439fe",
        "scripts/train_af.py": "247c0e898139ab0ac24466c08e2085af7f7ef28a89ed4606815ebd0d44c9e055",
    },
)

SCHEMA_SPEC_V8: Dict[str, Any] = {
    "arch_name": ARCH_NAME,
    "schema_version": SCHEMA_VERSION,
    "horizon": HORIZON,
    "suffix_len": SUFFIX_LEN,
    "motion_dim": MOTION_DIM,
    "dino_total_tokens": DINO_TOTAL_TOKENS,
    "dino_feat_dim": DINO_FEAT_DIM,
    "sigma_a_calvin": list(SIGMA_A_CALVIN),
    "ode_grids": {k: list(v) for k, v in ODE_GRIDS_V8.items()},
    "state_cond_dim": STATE_COND_DIM,
    "tau_fourier_dim": TAU_FOURIER_DIM,
    "pe_target_rms": PE_TARGET_RMS,
    "grip_hard_decode": "p64_ge_0p5",
    "pe_slot_policy": "fixed_period_2_16_ref5",
    "dual_horizon_10_5": True,
}
SCHEMA_SHA256_V8: str = hashlib.sha256(
    json.dumps(SCHEMA_SPEC_V8, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()


def enforce_no_tf32_strict() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("TF32 remained enabled after enforce_no_tf32_strict()!")
    if torch.get_float32_matmul_precision() != "highest":
        raise RuntimeError(
            f"float32_matmul_precision={torch.get_float32_matmul_precision()!r} != 'highest'!"
        )


def _hash_source_file_list_lf(script_dir: Path, files: Tuple[str, ...]) -> Dict[str, str]:
    root = Path(script_dir).resolve()
    if not (root / "actionsketch").is_dir() and (root.parent / "actionsketch").is_dir():
        root = root.parent
    out: Dict[str, str] = {}
    for fn in files:
        p = root / fn
        if p.is_file():
            raw = p.read_bytes().replace(b"\r\n", b"\n")
            out[fn] = hashlib.sha256(raw).hexdigest()
    return out


def compute_source_files_sha256_v8(script_dir: Path) -> Dict[str, str]:
    return _hash_source_file_list_lf(script_dir, TRAIN_SOURCE_FILES_V8)


def compute_eval_source_files_sha256_v8(script_dir: Path) -> Dict[str, str]:
    return _hash_source_file_list_lf(script_dir, EVAL_SOURCE_FILES_V8)


def is_accepted_completed_af_source_sha256_v8(ck_source_sha: Any, script_dir: Path) -> bool:
    if not isinstance(ck_source_sha, dict) or not ck_source_sha:
        return False
    if ck_source_sha == compute_source_files_sha256_v8(script_dir):
        return True
    return any(ck_source_sha == frozen for frozen in FROZEN_PREDECESSOR_V31_SOURCE_SHAS_V8)


def sinusoidal_1d_fp64(
    pos: torch.Tensor,
    dim: int,
    *,
    min_period: float = 4e-3,
    max_period: float = 4.0,
) -> torch.Tensor:
    if dim % 2 != 0:
        raise ValueError(f"sinusoidal_1d_fp64 requires even dim, got {dim}")
    half = dim // 2
    p64 = pos.to(dtype=torch.float64)
    freq = torch.exp(
        torch.linspace(math.log(2.0 * math.pi / max_period), math.log(2.0 * math.pi / min_period), half, device=pos.device, dtype=torch.float64)
    )
    ang = p64.unsqueeze(-1) * freq
    out = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
    return out.to(dtype=torch.float32)


def build_1d_pe_fp32(length: int, dim: int, target_rms: float = PE_TARGET_RMS) -> torch.Tensor:
    pos = torch.arange(length, dtype=torch.float64)
    pe = sinusoidal_1d_fp64(pos, dim, min_period=2.0, max_period=max(16.0, 2.0 * float(length))).double()
    rms = torch.sqrt(pe.pow(2).mean().clamp_min(1e-12))
    return (pe * (float(target_rms) / rms)).to(torch.float32).contiguous()


def build_1d_pe_fixed_period_fp32(
    length: int,
    dim: int,
    *,
    min_period: float = 2.0,
    max_period: float = 16.0,
    ref_rms_len: int = SUFFIX_LEN,
    target_rms: float = PE_TARGET_RMS,
) -> torch.Tensor:
    if length < 1 or ref_rms_len < 1 or ref_rms_len > length:
        raise ValueError(f"Invalid length={length} / ref_rms_len={ref_rms_len} in build_1d_pe_fixed_period_fp32")
    pos = torch.arange(length, dtype=torch.float64)
    pe = sinusoidal_1d_fp64(pos, dim, min_period=min_period, max_period=max_period).double()
    rms = torch.sqrt(pe[:ref_rms_len].pow(2).mean().clamp_min(1e-12))
    return (pe * (float(target_rms) / rms)).to(torch.float32).contiguous()


def build_2d_dualview_pe_fp32(
    h: int,
    w: int,
    dim: int,
    *,
    dy_s: float = 0.0,
    dx_s: float = 0.0,
    dy_w: float = 0.0,
    dx_w: float = 0.0,
    target_rms: float = PE_TARGET_RMS,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    if dim % 4 != 0:
        raise ValueError(f"2D PE requires dim divisible by 4, got {dim}")
    d_axis = dim // 2
    dev = device or torch.device("cpu")
    ys_base = torch.arange(h, device=dev, dtype=torch.float64)
    xs_base = torch.arange(w, device=dev, dtype=torch.float64)

    def _make_view(dy_px: float, dx_px: float, view_sign: float) -> torch.Tensor:
        ys = ys_base + (float(dy_px) / 16.0)
        xs = xs_base + (float(dx_px) / 16.0)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        ey = sinusoidal_1d_fp64(gy.reshape(-1), d_axis, min_period=2.0, max_period=1000.0).double()
        ex = sinusoidal_1d_fp64(gx.reshape(-1), d_axis, min_period=2.0, max_period=1000.0).double()
        pe_v = torch.cat([ey, ex], dim=-1)
        pe_v = pe_v.clone()
        pe_v[:, 0::4] = pe_v[:, 0::4] * view_sign
        return pe_v

    pe = torch.cat([_make_view(dy_s, dx_s, 1.0), _make_view(dy_w, dx_w, -1.0)], dim=0)
    rms = torch.sqrt(pe.pow(2).mean().clamp_min(1e-12))
    return (pe * (float(target_rms) / rms)).to(torch.float32).contiguous()


def build_batched_shifted_2d_pe_fp32(
    dy_s: torch.Tensor,
    dx_s: torch.Tensor,
    dy_w: torch.Tensor,
    dx_w: torch.Tensor,
    dim: int,
    *,
    base_pe_zero: torch.Tensor,
    target_rms: float = PE_TARGET_RMS,
) -> torch.Tensor:
    B = int(dy_s.shape[0])
    if (
        float(dy_s.abs().max().item()) == 0.0
        and float(dx_s.abs().max().item()) == 0.0
        and float(dy_w.abs().max().item()) == 0.0
        and float(dx_w.abs().max().item()) == 0.0
    ):
        return base_pe_zero.to(device=dy_s.device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)

    dev = dy_s.device
    d_axis = dim // 2
    half = d_axis // 2
    freq = torch.exp(
        torch.linspace(math.log(2.0 * math.pi / 1000.0), math.log(2.0 * math.pi / 2.0), half, device=dev, dtype=torch.float64)
    )
    base = torch.arange(14, device=dev, dtype=torch.float64)
    gy0, gx0 = torch.meshgrid(base, base, indexing="ij")
    gy0 = gy0.reshape(1, 196)
    gx0 = gx0.reshape(1, 196)

    def _view(dy: torch.Tensor, dx: torch.Tensor, view_sign: float) -> torch.Tensor:
        y = gy0 + dy.to(device=dev, dtype=torch.float64).view(B, 1) / 16.0
        x = gx0 + dx.to(device=dev, dtype=torch.float64).view(B, 1) / 16.0
        ay = y.unsqueeze(-1) * freq
        ax = x.unsqueeze(-1) * freq
        pe_v = torch.cat([torch.sin(ay), torch.cos(ay), torch.sin(ax), torch.cos(ax)], dim=-1)
        if view_sign < 0.0:
            pe_v = pe_v.clone()
            pe_v[:, :, 0::4] = -pe_v[:, :, 0::4]
        return pe_v

    pe = torch.cat([_view(dy_s, dx_s, 1.0), _view(dy_w, dx_w, -1.0)], dim=1)
    rms = torch.sqrt(pe.pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(1e-12))
    return (pe * (float(target_rms) / rms)).to(torch.float32).contiguous()


def _euler_xyz_to_rotmat_fp64(rpy: torch.Tensor) -> torch.Tensor:
    r = rpy[:, 0]
    p = rpy[:, 1]
    y = rpy[:, 2]
    cr, sr = torch.cos(r), torch.sin(r)
    cp, sp = torch.cos(p), torch.sin(p)
    cy, sy = torch.cos(y), torch.sin(y)
    r00 = cy * cp
    r10 = sy * cp
    r20 = -sp
    r01 = cy * sp * sr - sy * cr
    r11 = sy * sp * sr + cy * cr
    r21 = cp * sr
    r02 = cy * sp * cr + sy * sr
    r12 = sy * sp * cr - cy * sr
    r22 = cp * cr
    c0 = torch.stack([r00, r10, r20], dim=-1)
    c1 = torch.stack([r01, r11, r21], dim=-1)
    c2 = torch.stack([r02, r12, r22], dim=-1)
    return torch.stack([c0, c1, c2], dim=-1)


def _euler_xyz_to_rot6d_fp64(rpy: torch.Tensor) -> torch.Tensor:
    rm = _euler_xyz_to_rotmat_fp64(rpy)
    return torch.cat([rm[:, :, 0], rm[:, :, 1]], dim=-1)


def extract_open_frac_fp64_to_fp32(
    state7_cur: torch.Tensor,
    state7_cur_valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = state7_cur.device
    dev_type = "cuda" if dev.type == "cuda" else "cpu"
    with torch.autocast(dev_type, enabled=False):
        s_cur = state7_cur.to(device=dev, dtype=torch.float64)
        v_cur = state7_cur_valid.to(device=dev, dtype=torch.bool)
        w_raw = s_cur[:, 6]
        w_ok = v_cur[:, 6] & torch.isfinite(w_raw) & (w_raw >= GRIP_WIDTH_VALID_LO_M) & (w_raw <= GRIP_WIDTH_VALID_HI_M)
        w_clamped = torch.where(w_ok, w_raw.clamp(0.0, GRIP_WIDTH_MAX_M), torch.zeros_like(w_raw))
        w_frac = (w_clamped / GRIP_WIDTH_MAX_M).clamp(0.0, 1.0)
        return w_frac.to(dtype=torch.float32).contiguous(), w_ok.to(dtype=torch.float32).contiguous()


def compute_soft_grip_from_p_open(p_open: torch.Tensor) -> torch.Tensor:
    dev_type = "cuda" if p_open.device.type == "cuda" else "cpu"
    with torch.autocast(dev_type, enabled=False):
        pf = p_open.to(dtype=torch.float32)
        if not torch.compiler.is_compiling():
            if (not torch.isfinite(pf).all()) or bool(((pf < -1e-6) | (pf > 1.0 + 1e-6)).any().item()):
                raise ValueError(f"Invalid p_open in compute_soft_grip_from_p_open: min={float(pf.min())}, max={float(pf.max())}")
        return (2.0 * pf.clamp(0.0, 1.0) - 1.0).clamp(-1.0, 1.0).contiguous()


def encode_state19_fp64_to_fp32(
    *,
    state7_cur: torch.Tensor,
    state7_cur_valid: torch.Tensor,
    state7_prev5: Optional[torch.Tensor],
    state7_prev5_valid: Optional[torch.Tensor],
    has_prev5: Optional[torch.Tensor] = None,
    eef_cur_keep: Optional[torch.Tensor] = None,
    hist_keep: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    dev = state7_cur.device
    dev_type = "cuda" if dev.type == "cuda" else "cpu"
    B = int(state7_cur.shape[0])
    with torch.autocast(dev_type, enabled=False):
        s_cur = state7_cur.to(device=dev, dtype=torch.float64)
        v_cur = state7_cur_valid.to(device=dev, dtype=torch.bool)
        if not torch.isfinite(torch.where(v_cur[:, :6], s_cur[:, :6], torch.zeros_like(s_cur[:, :6]))).all():
            raise FloatingPointError("Non-finite valid state7_cur pose in encode_state19_fp64_to_fp32!")

        xyz_v = v_cur[:, :3].all(dim=-1)
        rot_v = v_cur[:, 3:6].all(dim=-1)
        xyz_cur = torch.where(xyz_v.unsqueeze(-1), s_cur[:, :3], torch.zeros((B, 3), device=dev, dtype=torch.float64))
        rpy_cur = torch.where(rot_v.unsqueeze(-1), s_cur[:, 3:6], torch.zeros((B, 3), device=dev, dtype=torch.float64))
        rm_cur = _euler_xyz_to_rotmat_fp64(rpy_cur)
        rot6_cur = torch.where(
            rot_v.unsqueeze(-1),
            torch.cat([rm_cur[:, :, 0], rm_cur[:, :, 1]], dim=-1),
            torch.zeros((B, 6), device=dev, dtype=torch.float64),
        )

        if state7_prev5 is not None and state7_prev5_valid is not None:
            s_p5 = state7_prev5.to(device=dev, dtype=torch.float64)
            v_p5 = state7_prev5_valid.to(device=dev, dtype=torch.bool)
            hp5 = torch.ones((B,), device=dev, dtype=torch.bool) if has_prev5 is None else has_prev5.to(device=dev, dtype=torch.bool).reshape(B)
            v_p5_eff = v_p5[:, :6] & hp5.unsqueeze(-1)
            if not torch.isfinite(torch.where(v_p5_eff, s_p5[:, :6], torch.zeros_like(s_p5[:, :6]))).all():
                raise FloatingPointError("Non-finite valid state7_prev5 pose in encode_state19_fp64_to_fp32!")
            xyz_p5_v = hp5 & v_p5_eff[:, :3].all(dim=-1) & xyz_v
            rot_p5_v = hp5 & v_p5_eff[:, 3:6].all(dim=-1) & rot_v
            hist_ok = xyz_p5_v & rot_p5_v
            xyz_p5 = torch.where(xyz_p5_v.unsqueeze(-1), s_p5[:, :3], xyz_cur)
            rpy_p5 = torch.where(rot_p5_v.unsqueeze(-1), s_p5[:, 3:6], rpy_cur)
            rm_p5 = _euler_xyz_to_rotmat_fp64(rpy_p5)
            rm_rel = torch.matmul(rm_p5.transpose(1, 2), rm_cur)
            id_rot6 = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=dev, dtype=torch.float64).view(1, 6)
            d_rot6_raw = torch.cat([rm_rel[:, :, 0], rm_rel[:, :, 1]], dim=-1) - id_rot6
            d_xyz = torch.where(hist_ok.unsqueeze(-1), (xyz_cur - xyz_p5) / STATE_PREV5_XYZ_SCALE_M, torch.zeros((B, 3), device=dev, dtype=torch.float64))
            d_rot6 = torch.where(hist_ok.unsqueeze(-1), d_rot6_raw, torch.zeros((B, 6), device=dev, dtype=torch.float64))
        else:
            hist_ok = torch.zeros((B,), device=dev, dtype=torch.bool)
            d_xyz = torch.zeros((B, 3), device=dev, dtype=torch.float64)
            d_rot6 = torch.zeros((B, 6), device=dev, dtype=torch.float64)

        if hist_keep is not None:
            hk_b = hist_keep.to(device=dev, dtype=torch.bool).reshape(B)
            hist_ok = hist_ok & hk_b
            d_xyz = torch.where(hk_b.unsqueeze(-1), d_xyz, torch.zeros_like(d_xyz))
            d_rot6 = torch.where(hk_b.unsqueeze(-1), d_rot6, torch.zeros_like(d_rot6))

        if eef_cur_keep is not None:
            keep_b = eef_cur_keep.to(device=dev, dtype=torch.bool).reshape(B, 1)
            xyz_cur = torch.where(keep_b, xyz_cur, torch.zeros_like(xyz_cur))
            rot6_cur = torch.where(keep_b, rot6_cur, torch.zeros_like(rot6_cur))

        out = torch.cat(
            [
                xyz_cur,
                rot6_cur,
                d_xyz,
                d_rot6,
                hist_ok.double().unsqueeze(-1),
            ],
            dim=-1,
        )
        if out.shape != (B, STATE_COND_DIM) or (not torch.isfinite(out).all()):
            raise FloatingPointError(f"Invalid state19 encoding: shape={tuple(out.shape)}")
        return out.to(dtype=torch.float32).contiguous()


def encode_state22_fp64_to_fp32(
    *,
    state7_cur: torch.Tensor,
    state7_cur_valid: torch.Tensor,
    state7_prev5: Optional[torch.Tensor],
    state7_prev5_valid: Optional[torch.Tensor],
    has_prev5: Optional[torch.Tensor] = None,
    eef_cur_keep: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    dev = state7_cur.device
    dev_type = "cuda" if dev.type == "cuda" else "cpu"
    B = int(state7_cur.shape[0])
    with torch.autocast(dev_type, enabled=False):
        s_cur = state7_cur.to(device=dev, dtype=torch.float64)
        v_cur = state7_cur_valid.to(device=dev, dtype=torch.bool)
        if not torch.isfinite(torch.where(v_cur, s_cur, torch.zeros_like(s_cur))).all():
            raise FloatingPointError("Non-finite valid state7_cur in encode_state22_fp64_to_fp32!")

        xyz_v = v_cur[:, :3].all(dim=-1)
        rot_v = v_cur[:, 3:6].all(dim=-1)
        xyz_cur = torch.where(xyz_v.unsqueeze(-1), s_cur[:, :3], torch.zeros((B, 3), device=dev, dtype=torch.float64))
        rpy_cur = torch.where(rot_v.unsqueeze(-1), s_cur[:, 3:6], torch.zeros((B, 3), device=dev, dtype=torch.float64))
        rm_cur = _euler_xyz_to_rotmat_fp64(rpy_cur)
        rot6_cur = torch.where(rot_v.unsqueeze(-1), torch.cat([rm_cur[:, :, 0], rm_cur[:, :, 1]], dim=-1), torch.zeros((B, 6), device=dev, dtype=torch.float64))

        w_raw = s_cur[:, 6]
        w_ok = v_cur[:, 6] & torch.isfinite(w_raw) & (w_raw >= GRIP_WIDTH_VALID_LO_M) & (w_raw <= GRIP_WIDTH_VALID_HI_M)
        w_frac = (torch.where(w_ok, w_raw.clamp(0.0, GRIP_WIDTH_MAX_M), torch.zeros_like(w_raw)) / GRIP_WIDTH_MAX_M).clamp(0.0, 1.0)

        if state7_prev5 is not None and state7_prev5_valid is not None:
            s_p5 = state7_prev5.to(device=dev, dtype=torch.float64)
            v_p5 = state7_prev5_valid.to(device=dev, dtype=torch.bool)
            hp5 = torch.ones((B,), device=dev, dtype=torch.bool) if has_prev5 is None else has_prev5.to(device=dev, dtype=torch.bool).reshape(B)
            v_p5_eff = v_p5 & hp5.unsqueeze(-1)
            if not torch.isfinite(torch.where(v_p5_eff, s_p5, torch.zeros_like(s_p5))).all():
                raise FloatingPointError("Non-finite valid state7_prev5 in encode_state22_fp64_to_fp32!")
            xyz_p5_v = hp5 & v_p5_eff[:, :3].all(dim=-1) & xyz_v
            rot_p5_v = hp5 & v_p5_eff[:, 3:6].all(dim=-1) & rot_v
            hist_ok = xyz_p5_v & rot_p5_v
            xyz_p5 = torch.where(xyz_p5_v.unsqueeze(-1), s_p5[:, :3], xyz_cur)
            rpy_p5 = torch.where(rot_p5_v.unsqueeze(-1), s_p5[:, 3:6], rpy_cur)
            rm_p5 = _euler_xyz_to_rotmat_fp64(rpy_p5)
            rm_rel = torch.matmul(rm_p5.transpose(1, 2), rm_cur)
            id_rot6 = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=dev, dtype=torch.float64).view(1, 6)
            d_rot6_raw = torch.cat([rm_rel[:, :, 0], rm_rel[:, :, 1]], dim=-1) - id_rot6
            d_xyz = torch.where(hist_ok.unsqueeze(-1), (xyz_cur - xyz_p5) / STATE_PREV5_XYZ_SCALE_M, torch.zeros((B, 3), device=dev, dtype=torch.float64))
            d_rot6 = torch.where(hist_ok.unsqueeze(-1), d_rot6_raw, torch.zeros((B, 6), device=dev, dtype=torch.float64))
            w_p5_raw = s_p5[:, 6]
            w_p5_ok = hp5 & v_p5_eff[:, 6] & torch.isfinite(w_p5_raw) & (w_p5_raw >= GRIP_WIDTH_VALID_LO_M) & (w_p5_raw <= GRIP_WIDTH_VALID_HI_M)
            w_p5_frac = (torch.where(w_p5_ok, w_p5_raw.clamp(0.0, GRIP_WIDTH_MAX_M), torch.zeros_like(w_p5_raw)) / GRIP_WIDTH_MAX_M).clamp(0.0, 1.0)
            d_w = torch.where(hist_ok & w_ok & w_p5_ok, w_frac - w_p5_frac, torch.zeros_like(w_frac))
        else:
            hist_ok = torch.zeros((B,), device=dev, dtype=torch.bool)
            d_xyz = torch.zeros((B, 3), device=dev, dtype=torch.float64)
            d_rot6 = torch.zeros((B, 6), device=dev, dtype=torch.float64)
            d_w = torch.zeros((B,), device=dev, dtype=torch.float64)

        if eef_cur_keep is not None:
            keep_b = eef_cur_keep.to(device=dev, dtype=torch.bool).reshape(B, 1)
            xyz_cur = torch.where(keep_b, xyz_cur, torch.zeros_like(xyz_cur))
            rot6_cur = torch.where(keep_b, rot6_cur, torch.zeros_like(rot6_cur))

        out = torch.cat(
            [
                xyz_cur,
                rot6_cur,
                d_xyz,
                d_rot6,
                w_frac.unsqueeze(-1),
                d_w.unsqueeze(-1),
                w_ok.double().unsqueeze(-1),
                hist_ok.double().unsqueeze(-1),
            ],
            dim=-1,
        )
        if out.shape != (B, STATE_COND_DIM_LEGACY22) or (not torch.isfinite(out).all()):
            raise FloatingPointError(f"Invalid state22 encoding: shape={tuple(out.shape)}")
        return out.to(dtype=torch.float32).contiguous()


_SWANLAB_INIT_LOCK = threading.Lock()


class _DirectTracker:

    def __init__(
        self,
        *,
        enabled: bool = True,
        project: str = "ActionSketch",
        run_name: str = "",
        group: str = "",
        config: Optional[Dict[str, Any]] = None,
        save_dir: Optional[Path] = None,
        retry_online: bool = False,
    ) -> None:
        self._run = None
        self._backend = None
        self._send_failed = False
        if not enabled:
            return
        import os as _os
        import re as _re
        import socket as _socket
        import tempfile as _tempfile
        import threading as _threading
        import time as _time
        import uuid as _uuid

        if (
            str(_os.environ.get("SWANLAB_DISABLED", "")).strip().lower() in ("1", "true", "yes")
            or str(_os.environ.get("WANDB_DISABLED", "")).strip().lower() in ("1", "true", "yes")
        ):
            return
        api_key = str(_os.environ.get("SWANLAB_API_KEY", "")).strip()
        raw_mode = str(
            _os.environ.get("SWANLAB_MODE", "")
            or _os.environ.get("ACTIONSKETCH_SWANLAB_MODE", "")
        ).strip().lower()
        if raw_mode == "disabled":
            return
        if raw_mode in ("cloud", "online"):
            eff_mode = "online"
        elif raw_mode in ("offline", "local"):
            eff_mode = raw_mode
        else:
            eff_mode = "online" if api_key else "offline"
        try:
            import swanlab
        except Exception:
            print("[SWANLAB] state=unavailable reason=sdk_import", flush=True)
            return

        base_sdir_raw = (
            str(_os.environ.get("SWANLAB_LOG_DIR", "")).strip()
            or (str(save_dir) if save_dir is not None else "")
        )
        safe_nm = _re.sub(r"[^A-Za-z0-9._-]+", "_", str(run_name or project)).strip("._")[:64] or "run"
        sdir = ""
        using_local_fallback_dir = False

        def _switch_to_local_sdir() -> bool:
            nonlocal sdir, using_local_fallback_dir
            if using_local_fallback_dir:
                return False
            uid = _os.getuid() if hasattr(_os, "getuid") else 0
            fb_p = Path(_tempfile.gettempdir()) / f"swanlab_fallback_{uid}" / f"{safe_nm}_{_os.getpid()}_{_uuid.uuid4().hex[:6]}"
            fb_p.mkdir(parents=True, exist_ok=True)
            sdir = str(fb_p)
            using_local_fallback_dir = True
            print(f"[SWANLAB] state=log_dir_fallback dir={sdir}", flush=True)
            return True

        if base_sdir_raw:
            sdir_p = Path(base_sdir_raw) / f"{safe_nm}_{_os.getpid()}"
            try:
                sdir_p.mkdir(parents=True, exist_ok=True)
                sdir = str(sdir_p)
            except OSError:
                try:
                    _switch_to_local_sdir()
                except OSError:
                    print("[SWANLAB] state=unavailable reason=log_dir", flush=True)
                    return
        _os.environ.setdefault("SWANLAB_ON_ONLINE_ERROR", "offline")

        if (
            eff_mode == "online"
            and str(_os.environ.get("SWANLAB_SKIP_NET_PROBE", "0")).strip() != "1"
            and getattr(swanlab, "__file__", None)
            and not api_key
            and not (Path.home() / ".swanlab").exists()
        ):
            print("[SWANLAB] state=fallback reason=no_credentials", flush=True)
            eff_mode = "offline"

        tracking_id = _uuid.uuid4().hex[:16] if retry_online and eff_mode == "online" else None

        def _active_run():
            try:
                has_run = getattr(swanlab, "has_run", None)
                if callable(has_run):
                    return bool(has_run())
                return swanlab.get_run() is not None
            except RuntimeError as exc:
                if str(exc).lower().startswith("no active run"):
                    return False
                return None
            except Exception:
                return None

        def _is_transient(exc: Exception) -> bool:
            for error in (exc, exc.__cause__, exc.__context__):
                if error is None:
                    continue
                response = getattr(error, "response", None)
                status = getattr(response, "status_code", None)
                if isinstance(status, int):
                    return status in (408, 429) or 500 <= status <= 599
                if isinstance(error, (TimeoutError, ConnectionError, _socket.gaierror)) or type(error).__name__ in (
                    "ConnectTimeout", "ReadTimeout", "ConnectionError", "ProxyError",
                ):
                    return True
                if type(error) is RuntimeError:
                    msg = str(error)
                    m = _re.search(r"\b(?:http|status|status_code|status code)\s*[:=]?\s*([1-5][0-9]{2})\b", msg, _re.I)
                    if m is not None:
                        code = int(m.group(1))
                        return code in (408, 429) or 500 <= code <= 599
                    if _re.search(r"\b(?:522|timeout|timed out)\b", msg, _re.I):
                        return True
            return False

        def _is_fs_log_dir_error(exc: Exception) -> bool:
            if not isinstance(exc, OSError):
                return False
            if getattr(exc, "errno", None) is None:
                return False
            if getattr(exc, "request", None) is not None or getattr(exc, "response", None) is not None:
                return False
            if isinstance(exc, (ConnectionError, TimeoutError, _socket.gaierror, _socket.herror)):
                return False
            for cls in type(exc).__mro__:
                mod = getattr(cls, "__module__", "") or ""
                if mod.startswith(("requests", "urllib", "httpx", "http", "ssl")):
                    return False
            if _is_transient(exc):
                return False
            return True

        cfg_d = dict(config) if isinstance(config, dict) else {}
        if group:
            cfg_d.setdefault("group", str(group))
        proj_name = str(_os.environ.get("SWANLAB_PROJECT", project) or project)
        legacy = False

        def _try_init(m: str) -> Any:
            nonlocal legacy
            if m == "online" and api_key and hasattr(swanlab, "login"):
                try:
                    swanlab.login(api_key=api_key, save=False)
                except TypeError:
                    swanlab.login(api_key=api_key)
            kw: Dict[str, Any] = {
                "project": proj_name,
                "mode": m,
                "config": cfg_d,
                "reinit": True,
                "on_online_error": "raise" if m == "online" and retry_online else "offline",
            }
            if run_name:
                kw["name"] = str(run_name)
            if group:
                kw["group"] = str(group)
            if sdir:
                kw["log_dir"] = sdir
            if m == "online" and tracking_id:
                kw.update(id=tracking_id, resume="allow")
            try:
                return swanlab.init(**kw)
            except TypeError as exc:
                if "unexpected keyword argument" not in str(exc) or _active_run():
                    raise
                legacy = True
                kw_leg: Dict[str, Any] = {
                    "project": kw["project"],
                    "mode": kw["mode"],
                    "config": kw["config"],
                }
                if run_name:
                    kw_leg["experiment_name"] = str(run_name)
                if sdir:
                    kw_leg["logdir"] = sdir
                try:
                    return swanlab.init(**kw_leg)
                except TypeError as exc:
                    if "unexpected keyword argument 'logdir'" not in str(exc) or _active_run():
                        raise
                    kw_leg.pop("logdir", None)
                    return swanlab.init(**kw_leg)

        if not _SWANLAB_INIT_LOCK.acquire(blocking=False):
            print("[SWANLAB] state=unavailable reason=sdk_initializing", flush=True)
            return
        try:
            if _active_run():
                print("[SWANLAB] state=unavailable reason=sdk_run_active", flush=True)
                return
            modes = (eff_mode, "offline") if eff_mode == "online" else (eff_mode,)
            for attempt_mode in modes:
                delays = (1.0, 3.0) if attempt_mode == "online" and retry_online else ()
                for attempt in range(len(delays) + 1):
                    try:
                        self._run = _try_init(attempt_mode)
                        if self._run is None:
                            raise RuntimeError("SDK init returned no run")
                    except Exception as exc:
                        active = _active_run()
                        if active or (retry_online and attempt_mode == "online" and active is None):
                            print("[SWANLAB] state=unavailable reason=sdk_run_state", flush=True)
                            return
                        if sdir and _is_fs_log_dir_error(exc):
                            try:
                                if _switch_to_local_sdir():
                                    self._run = _try_init(attempt_mode)
                                    if self._run is not None:
                                        self._backend = swanlab
                                        print(f"[SWANLAB] state=initialized requested_mode={attempt_mode}", flush=True)
                                        return
                            except Exception as retry_exc:
                                exc = retry_exc
                                active = _active_run()
                                if active or (retry_online and attempt_mode == "online" and active is None):
                                    print("[SWANLAB] state=unavailable reason=sdk_run_state", flush=True)
                                    return
                        if not legacy and attempt < len(delays) and _is_transient(exc):
                            print(f"[SWANLAB] state=retrying phase=init attempt={attempt + 1}", flush=True)
                            _time.sleep(delays[attempt])
                            continue
                        print(f"[SWANLAB] state=init_failed mode={attempt_mode}", flush=True)
                        break
                    self._backend = swanlab
                    print(f"[SWANLAB] state=initialized requested_mode={attempt_mode}", flush=True)
                    return
        finally:
            _SWANLAB_INIT_LOCK.release()

    def log(self, metrics: Dict[str, Any], *, step: Optional[int] = None) -> None:
        if self._run is None or not isinstance(metrics, dict):
            return
        payload: Dict[str, Any] = {}
        for k, v in metrics.items():
            if isinstance(v, bool):
                payload[str(k)] = int(v)
            elif isinstance(v, (int, float)):
                fv = float(v)
                if math.isfinite(fv):
                    payload[str(k)] = fv
        if not payload:
            return
        try:
            log_fn = getattr(self._run, "log", None) or getattr(self._backend, "log", None)
            if not callable(log_fn):
                raise RuntimeError("SDK log unavailable")
            if step is None:
                log_fn(payload)
            else:
                log_fn(payload, step=int(step))
        except Exception:
            if not self._send_failed:
                print("[SWANLAB] state=send_failed", flush=True)
            self._send_failed = True
        else:
            if self._send_failed:
                print("[SWANLAB] state=send_recovered", flush=True)
            self._send_failed = False

    def finish(self) -> None:
        if self._run is None:
            return
        try:
            fin_fn = getattr(self._run, "finish", None) or getattr(self._backend, "finish", None)
            if callable(fin_fn):
                fin_fn()
        except Exception:
            pass
        self._run = None
        self._backend = None


def _is_swanlab_online_mode() -> bool:
    import os

    if (
        str(os.environ.get("SWANLAB_DISABLED", "")).strip().lower() in ("1", "true", "yes")
        or str(os.environ.get("WANDB_DISABLED", "")).strip().lower() in ("1", "true", "yes")
    ):
        return False
    raw_mode = str(
        os.environ.get("SWANLAB_MODE", "")
        or os.environ.get("ACTIONSKETCH_SWANLAB_MODE", "")
    ).strip().lower()
    if raw_mode == "disabled":
        return False
    if raw_mode in ("online", "cloud"):
        return True
    if raw_mode in ("offline", "local"):
        return False
    return bool(str(os.environ.get("SWANLAB_API_KEY", "")).strip())


def OptionalWandbLogger(**options):
    import os

    if options.get("enabled", True) and os.environ.get("SWANLAB_ASYNC") == "1" and _is_swanlab_online_mode():
        from baselines.scripts.async_tracking import AsyncTracker

        return AsyncTracker(_DirectTracker, dict(options, retry_online=True))
    return _DirectTracker(**options)


OptionalSwanLabLogger = OptionalWandbLogger


def encode_state35_fp64_to_fp32(
    *,
    state7_cur: torch.Tensor,
    state7_cur_valid: torch.Tensor,
    state7_t0: Optional[torch.Tensor],
    state7_t0_valid: Optional[torch.Tensor],
    executed_g4: torch.Tensor,
    executed_g4_valid: torch.Tensor,
    d_cap6: Optional[torch.Tensor] = None,
    nominal_hz: Optional[torch.Tensor] = None,
    grip4_mode: str = "legacy_dup",
    open_frac_cur: Optional[torch.Tensor] = None,
    open_frac_cur_valid: Optional[torch.Tensor] = None,
    eef_cur_keep: Optional[torch.Tensor] = None,
    state_mask_profile: str = "full",
) -> torch.Tensor:
    dev = state7_cur.device
    dev_type = "cuda" if dev.type == "cuda" else "cpu"
    B = int(state7_cur.shape[0])
    with torch.autocast(dev_type, enabled=False):
        s_cur = state7_cur.to(device=dev, dtype=torch.float64)
        v_cur = state7_cur_valid.to(device=dev, dtype=torch.bool)
        if not torch.isfinite(torch.where(v_cur, s_cur, torch.zeros_like(s_cur))).all():
            raise FloatingPointError("Non-finite valid state7_cur in encode_state35_fp64_to_fp32!")

        xyz_v = v_cur[:, :3].all(dim=-1)
        rot_v = v_cur[:, 3:6].all(dim=-1)
        xyz_cur = torch.where(xyz_v.unsqueeze(-1), s_cur[:, :3], torch.zeros((B, 3), device=dev, dtype=torch.float64))
        rpy_cur = torch.where(rot_v.unsqueeze(-1), s_cur[:, 3:6], torch.zeros((B, 3), device=dev, dtype=torch.float64))
        rot6_cur = torch.where(rot_v.unsqueeze(-1), _euler_xyz_to_rot6d_fp64(rpy_cur), torch.zeros((B, 6), device=dev, dtype=torch.float64))
        eef_cur_11 = torch.cat([xyz_cur, rot6_cur, xyz_v.double().unsqueeze(-1), rot_v.double().unsqueeze(-1)], dim=-1)
        if eef_cur_keep is not None:
            eef_cur_11 = torch.where(eef_cur_keep.to(device=dev, dtype=torch.bool).unsqueeze(-1), eef_cur_11, torch.zeros_like(eef_cur_11))

        if state7_t0 is not None and state7_t0_valid is not None:
            s_t0 = state7_t0.to(device=dev, dtype=torch.float64)
            v_t0 = state7_t0_valid.to(device=dev, dtype=torch.bool)
            xyz_t0_v = v_t0[:, :3].all(dim=-1) & xyz_v
            rot_t0_v = v_t0[:, 3:6].all(dim=-1) & rot_v
            xyz_t0 = torch.where(xyz_t0_v.unsqueeze(-1), s_t0[:, :3], xyz_cur)
            rpy_t0 = torch.where(rot_t0_v.unsqueeze(-1), s_t0[:, 3:6], rpy_cur)
            rot6_t0 = torch.where(rot_t0_v.unsqueeze(-1), _euler_xyz_to_rot6d_fp64(rpy_t0), rot6_cur)
            d_xyz = torch.where(xyz_t0_v.unsqueeze(-1), (xyz_cur - xyz_t0) / STATE7_DELTA_XYZ_SCALE_M, torch.zeros_like(xyz_cur))
            d_rot6 = torch.where(rot_t0_v.unsqueeze(-1), rot6_cur - rot6_t0, torch.zeros_like(rot6_cur))
            d_valid = (xyz_t0_v & rot_t0_v).double().unsqueeze(-1)
            has_t0 = torch.ones((B, 1), device=dev, dtype=torch.float64)
        else:
            d_xyz = torch.zeros((B, 3), device=dev, dtype=torch.float64)
            d_rot6 = torch.zeros((B, 6), device=dev, dtype=torch.float64)
            d_valid = torch.zeros((B, 1), device=dev, dtype=torch.float64)
            has_t0 = torch.zeros((B, 1), device=dev, dtype=torch.float64)
        eef_delta_11 = torch.cat([d_xyz, d_rot6, d_valid, has_t0], dim=-1)

        if state_mask_profile == "no_delta" and grip4_mode == "width_delta":
            raise ValueError("Ambiguous state config: state_mask_profile='no_delta' cannot be combined with grip4_mode='width_delta'!")
        w_raw = s_cur[:, 6]
        w_ok = v_cur[:, 6] & torch.isfinite(w_raw) & (w_raw >= GRIP_WIDTH_VALID_LO_M) & (w_raw <= GRIP_WIDTH_VALID_HI_M)
        w_clamped = torch.where(w_ok, w_raw.clamp(0.0, GRIP_WIDTH_MAX_M), torch.zeros_like(w_raw))
        w_frac = (w_clamped / GRIP_WIDTH_MAX_M).clamp(0.0, 1.0)
        if open_frac_cur is not None and open_frac_cur_valid is not None:
            f_raw = open_frac_cur.to(device=dev, dtype=torch.float64)
            f_ok_cur = open_frac_cur_valid.to(device=dev, dtype=torch.bool) & torch.isfinite(f_raw)
            f_val_cur = torch.where(f_ok_cur, f_raw.clamp(0.0, 1.0), torch.zeros_like(f_raw))
        else:
            f_ok_cur = w_ok
            f_val_cur = w_frac
        if grip4_mode == "legacy_dup":
            grip_4 = torch.stack([w_frac, w_frac, w_ok.double(), w_ok.double()], dim=-1)
        elif grip4_mode == "zero_dup":
            grip_4 = torch.stack([w_frac, torch.zeros_like(w_frac), w_ok.double(), w_ok.double()], dim=-1)
        elif grip4_mode == "width_delta":
            if state7_t0 is not None and state7_t0_valid is not None:
                w0_raw = state7_t0.to(device=dev, dtype=torch.float64)[:, 6]
                v0_w = state7_t0_valid.to(device=dev, dtype=torch.bool)[:, 6]
                w0_ok = v0_w & torch.isfinite(w0_raw) & (w0_raw >= GRIP_WIDTH_VALID_LO_M) & (w0_raw <= GRIP_WIDTH_VALID_HI_M)
                w0_frac = (torch.where(w0_ok, w0_raw.clamp(0.0, GRIP_WIDTH_MAX_M), torch.zeros_like(w0_raw)) / GRIP_WIDTH_MAX_M).clamp(0.0, 1.0)
                m05 = w_ok & w0_ok
                dw = torch.where(m05, w_frac - w0_frac, torch.zeros_like(w_frac))
            else:
                m05 = torch.zeros_like(w_ok)
                dw = torch.zeros_like(w_frac)
            grip_4 = torch.stack([w_frac, dw, w_ok.double(), m05.double()], dim=-1)
        elif grip4_mode == "cross_emb":
            grip_4 = torch.stack([w_frac, f_val_cur, w_ok.double(), f_ok_cur.double()], dim=-1)
        else:
            raise ValueError(f"Unknown grip4_mode={grip4_mode!r}")

        g4_v = executed_g4_valid.to(device=dev, dtype=torch.bool)
        g4_f = torch.where(g4_v, executed_g4.to(device=dev, dtype=torch.float64), torch.zeros((B,), device=dev, dtype=torch.float64))
        g4_2 = torch.stack([g4_f, g4_v.double()], dim=-1)

        if nominal_hz is None:
            hz_1 = torch.zeros((B, 1), device=dev, dtype=torch.float64)
        else:
            hz_1 = torch.log2(nominal_hz.to(device=dev, dtype=torch.float64).clamp_min(1.0) / CALVIN_NOMINAL_HZ).unsqueeze(-1)

        if d_cap6 is None:
            cap_6 = torch.ones((B, 6), device=dev, dtype=torch.float64)
        else:
            cap_6 = d_cap6.to(device=dev, dtype=torch.float64)

        if state_mask_profile == "full":
            pass
        elif state_mask_profile == "no_g4":
            g4_2 = torch.zeros_like(g4_2)
        elif state_mask_profile == "no_delta":
            eef_delta_11 = torch.zeros_like(eef_delta_11)
            g4_2 = torch.zeros_like(g4_2)
        elif state_mask_profile == "state13":
            eef_delta_11 = torch.zeros_like(eef_delta_11)
            grip_4 = torch.stack([torch.zeros_like(f_val_cur), f_val_cur, torch.zeros_like(f_val_cur), f_ok_cur.double()], dim=-1)
            g4_2 = torch.zeros_like(g4_2)
            hz_1 = torch.zeros_like(hz_1)
            cap_6 = torch.zeros_like(cap_6)
        else:
            raise ValueError(f"Unknown state_mask_profile={state_mask_profile!r}")

        out = torch.cat([eef_cur_11, eef_delta_11, grip_4, g4_2, hz_1, cap_6], dim=-1)
        if out.shape != (B, STATE_COND_DIM_LEGACY35) or (not torch.isfinite(out).all()):
            raise FloatingPointError(f"Invalid state35 encoding: shape={tuple(out.shape)}")
        return out.to(dtype=torch.float32).contiguous()


GRIP_SEQ_10_TABLE: Tuple[Tuple[float, ...], ...] = (
    (-1.0, -1.0, -1.0, -1.0, -1.0),
    (-1.0,  1.0,  1.0,  1.0,  1.0),
    (-1.0, -1.0,  1.0,  1.0,  1.0),
    (-1.0, -1.0, -1.0,  1.0,  1.0),
    (-1.0, -1.0, -1.0, -1.0,  1.0),
    ( 1.0,  1.0,  1.0,  1.0,  1.0),
    ( 1.0, -1.0, -1.0, -1.0, -1.0),
    ( 1.0,  1.0, -1.0, -1.0, -1.0),
    ( 1.0,  1.0,  1.0, -1.0, -1.0),
    ( 1.0,  1.0,  1.0,  1.0, -1.0),
)
GRIP_SEQ_NUM_CLASSES: int = 11


def encode_grip5_to_class11(g5: torch.Tensor) -> torch.Tensor:
    dev = g5.device
    g_sign = torch.where(g5 >= 0.0, 1.0, -1.0)
    flips = g_sign[:, 1:] != g_sign[:, :-1]
    n_flips = flips.sum(dim=-1)
    base = torch.where(g_sign[:, 0] >= 0.0, 5, 0).long()
    pos_idx = torch.arange(1, 5, device=dev, dtype=torch.long).unsqueeze(0)
    flip_pos = (flips.long() * pos_idx).sum(dim=-1)
    cls_le1 = base + torch.where(n_flips == 1, flip_pos, torch.zeros_like(flip_pos))
    return torch.where(n_flips <= 1, cls_le1, torch.full_like(cls_le1, 10))


def decode_class11_with_margin_fp64(
    grip_logits_11: torch.Tensor,
    g_D_5: torch.Tensor,
    *,
    kappa_g: float = 0.35,
) -> torch.Tensor:
    if kappa_g >= 1.0:
        return g_D_5
    dev = grip_logits_11.device
    B = int(grip_logits_11.shape[0])
    if not torch.isfinite(grip_logits_11).all():
        raise FloatingPointError("Non-finite grip_logits_11!")
    probs = torch.softmax(grip_logits_11.double(), dim=-1)
    c_b1 = encode_grip5_to_class11(g_D_5)
    p_b1 = probs.gather(1, c_b1.unsqueeze(1)).squeeze(1)
    p_best, c_best = probs.max(dim=-1)
    do_edit = (c_best != c_b1) & (c_best < 10) & ((p_best - p_b1) > float(kappa_g))
    table = torch.tensor(GRIP_SEQ_10_TABLE, device=dev, dtype=torch.float32)
    c_safe = c_best.clamp(0, 9)
    cand_seq = table[c_safe]
    return torch.where(do_edit.unsqueeze(-1), cand_seq, g_D_5.to(torch.float32)).contiguous()


def decode_b1_from_action_logits_fp64(
    action_logits: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if action_logits.ndim == 3:
        B = int(action_logits.shape[0])
        la64 = action_logits.double().view(B, HORIZON, ACTION_DIM, ACTION_BINS)
    elif action_logits.ndim == 4:
        if tuple(action_logits.shape[1:]) != (HORIZON, ACTION_DIM, ACTION_BINS):
            raise ValueError(f"Expected 4D action_logits shape (B, {HORIZON}, {ACTION_DIM}, {ACTION_BINS}), got {tuple(action_logits.shape)}")
        la64 = action_logits.double()
    else:
        raise ValueError(f"Expected action_logits 3D or 4D, got {tuple(action_logits.shape)}")
    if not torch.isfinite(la64).all():
        raise FloatingPointError("Non-finite action_logits in decode_b1_from_action_logits_fp64!")
    arg_bins6 = torch.argmax(la64[:, :, :MOTION_DIM, :], dim=-1)
    pa = torch.nn.functional.log_softmax(la64, dim=-1).exp()
    p_open_64 = pa[:, :, MOTION_DIM, 8:16].sum(dim=-1).clamp(0.0, 1.0)
    g_D_10 = torch.where(p_open_64 >= 0.5, 1.0, -1.0).to(torch.float32).contiguous()
    return arg_bins6, g_D_10, p_open_64


def compute_aff6_phys_bounds_fp64(
    q01_eff: Union[np.ndarray, Tuple[float, ...]],
    q99_eff: Union[np.ndarray, Tuple[float, ...]],
) -> Tuple[np.ndarray, np.ndarray]:
    q01_full = np.asarray(q01_eff, dtype=np.float64)
    q99_full = np.asarray(q99_eff, dtype=np.float64)
    if q01_full.ndim != 1 or q99_full.ndim != 1 or q01_full.shape[0] < 6 or q99_full.shape[0] < 6:
        raise ValueError(f"Expected 1D q01_eff/q99_eff with >= 6 elements, got {q01_full.shape}, {q99_full.shape}")
    q01 = q01_full[:6]
    q99 = q99_full[:6]
    span6 = q99 - q01
    if (not np.isfinite(q01).all()) or (not np.isfinite(q99).all()) or (not bool((span6 > 1e-8).all())):
        raise ValueError(f"Invalid q01/q99 in compute_aff6_phys_bounds_fp64: q01={q01}, q99={q99}")
    aff_lo = 2.0 * (-1.0 - q01) / span6 - 1.0
    aff_hi = 2.0 * (1.0 - q01) / span6 - 1.0
    return np.ascontiguousarray(aff_lo, dtype=np.float64), np.ascontiguousarray(aff_hi, dtype=np.float64)


def decode_calvin_action_v8_fp64(
    action_norm6: Union[np.ndarray, torch.Tensor],
    grip_hard: Union[np.ndarray, torch.Tensor],
    q01_eff: Union[np.ndarray, Tuple[float, ...]],
    q99_eff: Union[np.ndarray, Tuple[float, ...]],
    *,
    clip_aff6: bool = True,
) -> np.ndarray:
    a6 = action_norm6.detach().cpu().numpy().astype(np.float64, copy=False) if isinstance(action_norm6, torch.Tensor) else np.asarray(action_norm6, dtype=np.float64)
    gh = grip_hard.detach().cpu().numpy().astype(np.float64, copy=False) if isinstance(grip_hard, torch.Tensor) else np.asarray(grip_hard, dtype=np.float64)
    q01_full = np.asarray(q01_eff, dtype=np.float64)
    q99_full = np.asarray(q99_eff, dtype=np.float64)
    if q01_full.ndim != 1 or q99_full.ndim != 1 or q01_full.shape[0] < 6 or q99_full.shape[0] < 6:
        raise ValueError(f"Expected 1D q01_eff/q99_eff with >= 6 elements, got {q01_full.shape}, {q99_full.shape}")
    q01 = q01_full[:6]
    q99 = q99_full[:6]

    if a6.shape[-1] != 6:
        raise ValueError(f"Expected action_norm6 last dim 6, got {a6.shape}")
    if gh.shape != a6.shape[:-1]:
        raise ValueError(f"grip_hard shape {gh.shape} != action_norm6 prefix {a6.shape[:-1]}")
    if not (np.isfinite(a6).all() and np.isfinite(gh).all() and np.isfinite(q01).all() and np.isfinite(q99).all()):
        raise FloatingPointError("Non-finite value passed to decode_calvin_action_v8_fp64!")
    if np.any((gh != -1.0) & (gh != 1.0)):
        raise ValueError("grip_hard must be strictly in {-1.0, +1.0}!")

    span6 = q99 - q01
    if (not np.isfinite(span6).all()) or (not bool((span6 > 1e-8).all())):
        raise ValueError(f"Invalid q99 - q01 span: {span6}")
    a6_eff = np.clip(a6, -1.0, 1.0) if bool(clip_aff6) else a6
    phys6_raw = q01 + 0.5 * (a6_eff + 1.0) * span6
    if not np.isfinite(phys6_raw).all():
        raise FloatingPointError("Non-finite intermediate phys6 in decode_calvin_action_v8_fp64!")
    phys6 = np.clip(phys6_raw, -1.0, 1.0)
    out = np.concatenate([phys6, gh[..., None]], axis=-1)
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite output in decode_calvin_action_v8_fp64!")
    return np.ascontiguousarray(out, dtype=np.float64)


LFQ_BITS: int = 13
LLADA_BOS_ID: int = 126080
LLADA_EOS_ID: int = 126081
LLADA_IPAD_ID: int = 126093
LLADA_NEWLINE_ID: int = 198
FUT_LOGIT_CLAMP: float = 12.0
GRIP_LOGIT_CLAMP: float = 6.0
GRIP_LOGIT_EPS: float = 1.0e-4


def compute_planner_row_sig_u64(
    window_idx: np.ndarray,
    cur_rgb_vq: np.ndarray,
    text_ids: np.ndarray,
) -> np.ndarray:
    w = np.ascontiguousarray(window_idx, dtype=np.int64).reshape(-1)
    vq = np.ascontiguousarray(cur_rgb_vq, dtype=np.int64)
    tx = np.ascontiguousarray(text_ids, dtype=np.int64)
    n = int(w.shape[0])
    if vq.ndim != 2 or vq.shape != (n, 256):
        raise ValueError(f"Expected cur_rgb_vq ({n}, 256), got {vq.shape}")
    if tx.ndim != 2 or tx.shape != (n, 128):
        raise ValueError(f"Expected text_ids ({n}, 128), got {tx.shape}")
    out = np.empty((n,), dtype=np.uint64)
    for i in range(n):
        h = hashlib.blake2b(digest_size=8)
        h.update(w[i : i + 1].tobytes())
        h.update(vq[i].tobytes())
        h.update(tx[i].tobytes())
        out[i] = np.frombuffer(h.digest(), dtype="<u8")[0]
    return out


def extract_pure_instruction_ids(
    text_ids: torch.Tensor,
    *,
    max_len: int = MAX_INSTR_TOKENS,
    bos_id: int = LLADA_BOS_ID,
    eos_id: int = LLADA_EOS_ID,
    ipad_id: int = LLADA_IPAD_ID,
    newline_id: int = LLADA_NEWLINE_ID,
    strict: bool = True,
    min_newlines_after_bos: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if text_ids.ndim != 2:
        raise ValueError(f"Expected 2D text_ids [B, L], got shape={tuple(text_ids.shape)}")
    B, L = int(text_ids.shape[0]), int(text_ids.shape[1])
    device = text_ids.device
    rows = text_ids.detach().to(device="cpu", dtype=torch.long).tolist()
    out_ids = torch.full((B, max_len), int(ipad_id), dtype=torch.long)
    out_valid = torch.zeros((B, max_len), dtype=torch.bool)
    stop_set = {int(newline_id), int(eos_id), int(ipad_id)}

    for b, row in enumerate(rows):
        i = 0
        while i < L and row[i] == ipad_id:
            i += 1
        while i < L and row[i] == bos_id:
            i += 1
        is_all_pad_or_eos = (i >= L) or (row[i] in (eos_id, ipad_id))
        toks = []
        found_stop = False
        stop_tok = -1
        while i < L:
            tid = row[i]
            if tid in stop_set:
                found_stop = True
                stop_tok = int(tid)
                break
            if tid != bos_id:
                toks.append(tid)
            i += 1
        if strict and len(toks) > 0 and (not found_stop):
            raise ValueError(f"Row {b}: instruction text_ids missing stop token")
        if strict and min_newlines_after_bos > 0 and (not is_all_pad_or_eos):
            if stop_tok != int(newline_id):
                raise ValueError(f"Row {b}: prompt terminated on token {stop_tok} instead of newline {newline_id}")
            nl_count = 0
            j = i
            while j < L and row[j] not in (eos_id, ipad_id):
                if row[j] == int(newline_id):
                    nl_count += 1
                j += 1
            if nl_count < int(min_newlines_after_bos):
                raise ValueError(
                    f"Row {b}: prompt has {nl_count} newline delimiter(s), expected >= {min_newlines_after_bos}"
                )
        if strict and len(toks) > max_len:
            raise ValueError(f"Row {b}: instruction length {len(toks)} exceeds max_len={max_len}")
        k = min(len(toks), max_len)
        if k > 0:
            out_ids[b, :k] = torch.tensor(toks[:k], dtype=torch.long)
            out_valid[b, :k] = True

    return out_ids.to(device=device), out_valid.to(device=device)


def compute_lfq_bit_logits_fp32(
    log_p_lfq: torch.Tensor,
    clamp_val: float = FUT_LOGIT_CLAMP,
) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.amp.autocast(device_type=log_p_lfq.device.type, enabled=False):
        lp = log_p_lfq.to(torch.float32)
        B, N, C = lp.shape
        if C != (1 << LFQ_BITS):
            raise ValueError(f"Expected last dim 8192, got {C}")
        out_logits = torch.empty((B, N, LFQ_BITS), device=lp.device, dtype=torch.float32)
        for r in range(LFQ_BITS):
            v = lp.view(B, N, 1 << r, 2, 1 << (LFQ_BITS - 1 - r))
            lse = torch.logsumexp(v, dim=(2, 4))
            out_logits[:, :, r] = (lse[:, :, 1] - lse[:, :, 0]).clamp(-float(clamp_val), float(clamp_val))
        bar_b_D = torch.tanh(0.5 * out_logits)
        return out_logits, bar_b_D


def coarse_grip_logit_fp64(p_open_64: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast(device_type=p_open_64.device.type, enabled=False):
        if p_open_64.dtype != torch.float64:
            raise TypeError(f"coarse_grip_logit_fp64 requires float64 input, got {p_open_64.dtype}")
        if not bool(torch.isfinite(p_open_64).all().item()):
            raise FloatingPointError("Non-finite p_open_64 passed to coarse_grip_logit_fp64")
        p64 = p_open_64.clamp(0.0, 1.0)
        denom = 0.5 + float(GRIP_LOGIT_EPS)
        arg = (p64 - 0.5) / denom
        ell64 = (2.0 * torch.atanh(arg)).clamp(-float(GRIP_LOGIT_CLAMP), float(GRIP_LOGIT_CLAMP))
        return ell64.to(torch.float32)


_M63 = (1 << 63) - 1


def _biject63(x: int) -> int:
    v = int(x) & _M63
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & _M63
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & _M63
    return (v ^ (v >> 31)) & _M63


def derive_chunk_stream_seeds_v8(base_seed: int, ci: int, si: int, steps: int) -> Tuple[int, int, int, int]:
    bs = int(base_seed)
    c_i = int(ci)
    s_i = int(si)
    st = int(steps)
    if not (0 <= bs < (1 << 39)):
        raise ValueError(f"base_seed={bs} out of [0, 2^39-1]")
    if not (0 <= c_i < (1 << 10)):
        raise ValueError(f"ci={c_i} out of [0, 1023]")
    if not (0 <= s_i < (1 << 3)):
        raise ValueError(f"si={s_i} out of [0, 7]")
    if not (0 <= st < (1 << 9)):
        raise ValueError(f"steps={st} out of [0, 511]")
    prefix = (bs << 24) | (c_i << 14) | (s_i << 11) | (st << 2)
    return (
        _biject63(prefix | 0),
        _biject63(prefix | 1),
        _biject63(prefix | 2),
        _biject63(prefix | 3),
    )
