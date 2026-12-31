from __future__ import annotations

import os
import sys


_W_ID = os.environ.get("AF_EVAL_WORKER_ID", f"v8_{os.getpid()}")
os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton_v8_eval_{_W_ID}")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"/tmp/inductor_v8_eval_{_W_ID}")
os.environ.setdefault("TMPDIR", "/tmp")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)
os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)

import argparse
from collections import deque
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from actionsketch.gripper import (
    AFv8GripperConfig,
    AFv8GripperRefiner,
    GRIPPER_SCHEMA_VERSION,
    GRIPPER_SCHEMA_VERSION_V2,
    GRIPPER_SCHEMA_VERSION_V3,
    SEED_ALGO_VERSION_V2,
    SEED_ALGO_VERSION_V3,
    af_ode_contract_v2_matches,
    build_af_ode_contract_for_gripper,
    build_af_ode_contract_v2_for_gripper,
    build_af_ode_contract_v3_online_for_gripper,
    compute_ell_g_prior_from_p_open_fp64,
    decode_grip5_anchored_fp64,
    decode_grip_exec5_unanchored_fp64,
    validate_af_ckpt_for_dual_phase_p0,
    validate_af_ckpt_for_paired_p5,
)
from actionsketch.model import AFv8Config, AFv8PairedBridgeFlowModel
from actionsketch.schema import (
    ACTION_DIM,
    HORIZON,
    MID1_EULER_EVAL_TIMES,
    MOTION_DIM,
    ODE_GRIDS_V8,
    OptionalWandbLogger,
    SCHEMA_SHA256_V8,
    SCHEMA_VERSION,
    SUFFIX_LEN,
    compute_aff6_phys_bounds_fp64,
    compute_eval_source_files_sha256_v8,
    compute_source_files_sha256_v8,
    decode_b1_from_action_logits_fp64,
    decode_calvin_action_v8_fp64,
    encode_state19_fp64_to_fp32,
    enforce_no_tf32_strict,
    extract_open_frac_fp64_to_fp32,
)
from actionsketch.ttok import PosteriorCommutingLifterV8, load_frozen_ttok
from actionsketch import eval_utils as eu
from actionsketch import frontends as ff
from actionsketch import calvin_dataset as c3
from actionsketch.ckpt_io import fast_verify_enabled
from planner import calvin_common as cfc

DEFAULT_OFF1000_SEQ = eu.DEFAULT_SEQUENCES_JSON


@dataclass(frozen=True)
class PlanBundleV8:
    A_D_10: torch.Tensor
    g_D_10: torch.Tensor
    p_open_64: torch.Tensor
    F_0: torch.Tensor
    Z_0: torch.Tensor
    f_static_f0: torch.Tensor
    state7_0_f64: torch.Tensor
    state7_0_valid: torch.Tensor
    lang_kv_f: Tuple[torch.Tensor, torch.Tensor]
    lang_kv_a: Tuple[torch.Tensor, torch.Tensor]
    lang_valid: torch.Tensor
    eps_F: Optional[torch.Tensor]
    eps_A: Optional[torch.Tensor]
    eps_F_p0: Optional[torch.Tensor]
    eps_A_p0: Optional[torch.Tensor]
    g_lang_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    arg_bins6_10: Optional[torch.Tensor] = None
    h_mot_p0: float = 0.0
    h_mot_p5: float = 0.0


def _derive_chunk_seeds(base_seed: int, ci: int, si: int, steps: int) -> Tuple[int, int, int, int]:
    from actionsketch.schema import derive_chunk_stream_seeds_v8

    return derive_chunk_stream_seeds_v8(base_seed, ci, si, steps)


def _extract_obs_state7_fp64(obs: Dict[str, Any], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    ro = np.asarray(obs["robot_obs"], dtype=np.float64)
    st7 = np.zeros((1, 7), dtype=np.float64)
    st7[0, :6] = ro[:6]
    st7[0, 6] = ro[6]
    valid = np.ones((1, 7), dtype=np.bool_)
    return torch.from_numpy(st7).to(device=device), torch.from_numpy(valid).to(device=device)


def _extract_obs_imgs_f32(obs: Dict[str, Any], device: torch.device) -> torch.Tensor:
    rgb = obs["rgb_obs"]
    st = torch.from_numpy(np.ascontiguousarray(rgb["rgb_static"], dtype=np.uint8)).unsqueeze(0).to(device=device)
    wr = torch.from_numpy(np.ascontiguousarray(rgb["rgb_gripper"], dtype=np.uint8)).unsqueeze(0).to(device=device)
    s224 = ff.resize_224_bilinear_u8_to_f32(st)
    w224 = ff.resize_224_bilinear_u8_to_f32(wr)
    return torch.cat([s224, w224], dim=0).contiguous()


def _init_motion_diag_accum() -> Dict[str, Dict[str, Any]]:
    def _empty_bucket() -> Dict[str, Any]:
        return {
            "n_steps": 0,
            "eef_disp_sum": 0.0,
            "sum_delta_sent_6": [0.0] * MOTION_DIM,
            "sum_delta_ode_6": [0.0] * MOTION_DIM,
            "sum_delta_alpha_6": [0.0] * MOTION_DIM,
            "sum_shrink_sent_6": [0.0] * MOTION_DIM,
            "sum_abs_b1_6": [0.0] * MOTION_DIM,
            "sum_abs_sent_6": [0.0] * MOTION_DIM,
            "n_sign_rev_6": [0] * MOTION_DIM,
            "n_clamp_sat_6": [0] * MOTION_DIM,
        }

    return {
        "p0_exec": _empty_bucket(),
        "p0_unexec_tail": _empty_bucket(),
        "p5_exec": _empty_bucket(),
    }


def _accum_motion_step(
    accum: Dict[str, Dict[str, Any]],
    bucket: str,
    b1_phys6: np.ndarray,
    ode_pre6: np.ndarray,
    alpha_pre6: np.ndarray,
    sent_phys6: np.ndarray,
    eef_disp: float = 0.0,
) -> None:
    b = accum[bucket]
    b["n_steps"] += 1
    b["eef_disp_sum"] += float(eef_disp)
    for d in range(MOTION_DIM):
        b1v = float(b1_phys6[d])
        odev = float(ode_pre6[d])
        alpv = float(alpha_pre6[d])
        sntv = float(sent_phys6[d])
        b["sum_delta_sent_6"][d] += sntv - b1v
        b["sum_delta_ode_6"][d] += odev - b1v
        b["sum_delta_alpha_6"][d] += alpv - b1v
        b["sum_shrink_sent_6"][d] += abs(sntv) - abs(b1v)
        b["sum_abs_b1_6"][d] += abs(b1v)
        b["sum_abs_sent_6"][d] += abs(sntv)
        if b1v * sntv < 0.0:
            b["n_sign_rev_6"][d] += 1
        if abs(alpv) > 1.0:
            b["n_clamp_sat_6"][d] += 1


def _aff6_to_phys_preclamp_fp64(
    a_norm6: torch.Tensor,
    q01_eff: np.ndarray,
    q99_eff: np.ndarray,
    clip_aff6: bool,
) -> np.ndarray:
    a6 = a_norm6.detach().cpu().numpy().astype(np.float64, copy=False)
    a6_eff = np.clip(a6, -1.0, 1.0) if bool(clip_aff6) else a6
    return q01_eff[:6] + 0.5 * (a6_eff + 1.0) * (q99_eff[:6] - q01_eff[:6])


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


def _init_grip_stats_accum() -> Dict[str, int]:
    return {
        "n_windows": 0,
        "n_locked_slots": 0,
        "dp_infeasible": 0,
        "n_b1_infeasible": 0,
        "n_forced_projection": 0,
        "n_highconf_violations": 0,
        "n_boundary_flips": 0,
        "n_multiflip_out": 0,
        "n_b1_slot_overrides": 0,
        "n_b1_seq_overrides": 0,
        "n_executed_slot_overrides": 0,
        "n_executed_boundary_flips": 0,
        "n_g4_plan_exec_mismatch": 0,
        "n_exec_steps": 0,
        "n_exec_open": 0,
        "n_exec_close": 0,
        "n_exec_opp_4to5": 0,
        "n_exec_flips_4to5": 0,
        "n_exec_opp_9to0": 0,
        "n_exec_flips_9to0": 0,
        "n_exec_opp_subtask_switch": 0,
        "n_exec_flips_subtask_switch": 0,
        "n_exec_p0_windows": 0,
        "n_exec_p5_windows": 0,
        "n_exec_p0_multiflip": 0,
        "n_exec_p5_multiflip": 0,
    }


class PlannerOnlyCALVINController:

    def __init__(
        self,
        *,
        planner: ff.FrozenPlannerDV61,
        vision_vq: Any,
        budget_tok: Any,
        prompt_helper: Any,
        q01_eff: np.ndarray,
        q99_eff: np.ndarray,
        device: torch.device,
    ) -> None:
        from mmadavla.data.utils import image_transform
        from mmadavla.image_layout import merge_multiview_rgb

        self._image_transform = image_transform
        self._merge_multiview_rgb = merge_multiview_rgb
        self.planner = planner
        self.vision_vq = vision_vq
        self.budget_tok = budget_tok
        self.prompt_helper = prompt_helper
        self.q01_eff = np.asarray(q01_eff, dtype=np.float64)
        self.q99_eff = np.asarray(q99_eff, dtype=np.float64)
        self.device = device
        self.refine_p0 = False
        self.refine_p5 = False
        self.gripper_model = None
        self.gripper_dp_only = False
        self.gripper_phase_mode = "none"
        self.grip_stats_accum: Dict[str, int] = _init_grip_stats_accum()
        self.soft_gate_accum: Dict[str, float] = {}
        self.motion_diag_accum: Dict[str, Dict[str, Any]] = _init_motion_diag_accum()
        self._last_p0_diag: Optional[Dict[str, np.ndarray]] = None
        self._last_p5_diag: Optional[Dict[str, np.ndarray]] = None

    @torch.no_grad()
    def _encode_cur_vq_and_text(self, obs: Dict[str, Any], instr: str) -> Tuple[torch.Tensor, torch.Tensor]:
        rgb_s = np.asarray(obs["rgb_obs"]["rgb_static"], dtype=np.uint8)
        rgb_w = np.asarray(obs["rgb_obs"]["rgb_gripper"], dtype=np.uint8)
        ro = np.asarray(obs["robot_obs"], dtype=np.float64)
        task_text = cfc.format_calvin_state7_prompt(instr, ro, self.budget_tok, include_source_hz=True).text
        merged = self._merge_multiview_rgb(third_rgb=rgb_s, gripper_rgb=rgb_w)
        pix = self._image_transform(merged).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        with torch.autocast(self.device.type, enabled=False):
            cur_vq = self.vision_vq.get_code(pix).long()
            cur_codes = cur_vq + cfc.VISUAL_OFFSET
        fut = torch.full((1, 256), cfc.MASK_ID, dtype=torch.long, device=self.device)
        act = torch.full((1, 70), cfc.MASK_ID, dtype=torch.long, device=self.device)
        input_ids, _ = self.prompt_helper([task_text], cur_codes, fut, act)
        text_ids = input_ids[:, 259:387].contiguous()
        return cur_vq, text_ids

    @torch.no_grad()
    def create_plan_bundle(
        self,
        obs: Dict[str, Any],
        instr: str,
        *,
        chunk_seed: Any,
        last_executed_grip: Optional[float] = None,
        prev5_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[None, np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        cur_vq, text_ids = self._encode_cur_vq_and_text(obs, instr)
        ids = ff.assemble_717_token_template(cur_vq, text_ids, device=self.device)
        llada = self.planner.model.model
        with torch.autocast(self.device.type, enabled=False):
            x = llada.transformer.wte(ids)
            if llada.config.input_emb_norm:
                x = x * (llada.config.d_model ** 0.5)
            for blk in llada.transformer.blocks:
                x, _ = blk(x, attention_bias=None, layer_past=None, use_cache=False)
            x_ln = llada.transformer.ln_f(x)
            del x
            la = F.linear(x_ln[:, ff.ACTION_SLICE[0] : ff.ACTION_SLICE[1], :], self.planner.w_a)
            del x_ln
            if not torch.isfinite(la).all():
                raise FloatingPointError("Non-finite Planner D action logits!")
            arg_bins6, g_D_10, _ = decode_b1_from_action_logits_fp64(la)
            del la
            A_D_10 = self.planner.centers_16_f64[arg_bins6].to(torch.float32).contiguous()
        b1_actions_10 = decode_calvin_action_v8_fp64(A_D_10[0], g_D_10[0], self.q01_eff, self.q99_eff)
        self._last_p0_diag = {
            "b1_phys": b1_actions_10[:SUFFIX_LEN, :6].copy(),
            "ode_phys_pre": b1_actions_10[:SUFFIX_LEN, :6].copy(),
            "alpha_phys_pre": b1_actions_10[:SUFFIX_LEN, :6].copy(),
        }
        self._last_p5_diag = {
            "b1_phys": b1_actions_10[SUFFIX_LEN:HORIZON, :6].copy(),
            "ode_phys_pre": b1_actions_10[SUFFIX_LEN:HORIZON, :6].copy(),
            "alpha_phys_pre": b1_actions_10[SUFFIX_LEN:HORIZON, :6].copy(),
        }
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return None, b1_actions_10, b1_actions_10[0:SUFFIX_LEN].copy(), dt_ms

    @torch.no_grad()
    def warmup(self, obs: Dict[str, Any], instr: str) -> None:
        saved_g = dict(self.grip_stats_accum)
        saved_m = _init_motion_diag_accum()
        try:
            for i in range(2):
                _, _, _, _ = self.create_plan_bundle(obs, instr, chunk_seed=100 + i)
        finally:
            self.grip_stats_accum = saved_g
            self.motion_diag_accum = saved_m
            if self.device.type == "cuda":
                torch.cuda.synchronize()


class AFv8CALVINController:

    def __init__(
        self,
        *,
        planner: ff.FrozenPlannerDV61,
        dino: ff.FrozenDINOv3FrontendV61,
        ttok: PosteriorCommutingLifterV8,
        model: AFv8PairedBridgeFlowModel,
        vision_vq: Any,
        budget_tok: Any,
        prompt_helper: Any,
        q01_eff: np.ndarray,
        q99_eff: np.ndarray,
        device: torch.device,
        ode_grid: Tuple[float, ...],
        ode_solver: str = "euler",
        res_alpha: float = 1.0,
        res_alpha_p0: float = -1.0,
        res_alpha_p5: float = -1.0,
        noise_scale_f: float = 1.0,
        noise_scale_a: float = 1.0,
        noise_scale_a_p0: float = -1.0,
        noise_scale_a_p5: float = -1.0,
        soft_gate_mode: str = "off",
        soft_gate_lambda: float = 0.15,
        soft_gate_d_lo: float = 0.5,
        soft_gate_d_hi: float = 1.0,
        soft_gate_h_lo: float = 0.52,
        soft_gate_h_hi: float = 0.64,
        stale_vision: bool = False,
        freeze_future_ode: bool = False,
        disable_action_live_kv: bool = False,
        disable_action_future_read: bool = False,
        grip_margin: float = 1.0,
        grip4_mode: str = "legacy_dup",
        state_mask_profile: str = "full",
        executed_g4_zero: bool = False,
        compile_ode: bool = False,
        refine_p0: bool = False,
        refine_p5: bool = True,
        antithetic_samples: int = 1,
        antithetic_weight: float = 0.5,
        action_lambda: float = -1.0,
        p0_zero_noise: bool = False,
        gripper_model: Optional[AFv8GripperRefiner] = None,
        gripper_dp_only: bool = False,
        gripper_decode_mode: str = "dp",
        gripper_dp_margin: float = 0.0,
        gripper_tau_g: float = 4.0,
        gripper_phase_mode: str = "p5_only",
    ) -> None:
        from mmadavla.data.utils import image_transform
        from mmadavla.image_layout import merge_multiview_rgb

        self._image_transform = image_transform
        self._merge_multiview_rgb = merge_multiview_rgb
        self.planner = planner
        self.dino = dino
        self.ttok = ttok
        self.model = model
        self.vision_vq = vision_vq
        self.budget_tok = budget_tok
        self.prompt_helper = prompt_helper
        self.q01_eff = np.asarray(q01_eff, dtype=np.float64)
        self.q99_eff = np.asarray(q99_eff, dtype=np.float64)
        self.action_target_mode = str(getattr(self.model.cfg, "action_target_mode", "aff6_clipped"))
        if self.action_target_mode not in ("aff6_clipped", "aff6_unclipped"):
            raise ValueError(f"Unknown model action_target_mode={self.action_target_mode!r}")
        self.clip_aff6 = (self.action_target_mode != "aff6_unclipped")
        _aff_lo, _aff_hi = compute_aff6_phys_bounds_fp64(self.q01_eff, self.q99_eff)
        self._aff_lo6_t64 = torch.from_numpy(_aff_lo).to(device=device, dtype=torch.float64).view(1, 1, MOTION_DIM)
        self._aff_hi6_t64 = torch.from_numpy(_aff_hi).to(device=device, dtype=torch.float64).view(1, 1, MOTION_DIM)
        self.device = device
        self.ode_grid = ode_grid
        self.ode_solver = str(ode_solver)
        self.res_alpha = float(res_alpha)
        self.res_alpha_p0 = float(self.res_alpha if float(res_alpha_p0) < 0.0 else res_alpha_p0)
        self.res_alpha_p5 = float(self.res_alpha if float(res_alpha_p5) < 0.0 else res_alpha_p5)
        self.noise_scale_f = float(noise_scale_f)
        self.noise_scale_a = float(noise_scale_a)
        self.noise_scale_a_p0 = float(self.noise_scale_a if float(noise_scale_a_p0) < 0.0 else noise_scale_a_p0)
        self.noise_scale_a_p5 = float(self.noise_scale_a if float(noise_scale_a_p5) < 0.0 else noise_scale_a_p5)
        self.soft_gate_mode = str(soft_gate_mode)
        self.soft_gate_lambda = float(soft_gate_lambda)
        self.soft_gate_d_lo = float(soft_gate_d_lo)
        self.soft_gate_d_hi = float(soft_gate_d_hi)
        self.soft_gate_h_lo = float(soft_gate_h_lo)
        self.soft_gate_h_hi = float(soft_gate_h_hi)
        if not (math.isfinite(self.res_alpha) and math.isfinite(self.res_alpha_p0) and math.isfinite(self.res_alpha_p5)):
            raise ValueError(f"Non-finite res_alpha=({res_alpha}, {res_alpha_p0}, {res_alpha_p5})!")
        if (
            (not math.isfinite(self.noise_scale_f)) or self.noise_scale_f < 0.0
            or (not math.isfinite(self.noise_scale_a)) or self.noise_scale_a < 0.0
            or (not math.isfinite(self.noise_scale_a_p0)) or self.noise_scale_a_p0 < 0.0
            or (not math.isfinite(self.noise_scale_a_p5)) or self.noise_scale_a_p5 < 0.0
        ):
            raise ValueError(f"Invalid ODE noise scales: F={noise_scale_f!r}, A=({noise_scale_a!r},{noise_scale_a_p0!r},{noise_scale_a_p5!r})!")
        if self.soft_gate_mode not in ("off", "dual_trigger_outer_prot"):
            raise ValueError(f"Unknown soft_gate_mode={self.soft_gate_mode!r}")
        if (not math.isfinite(self.soft_gate_lambda)) or self.soft_gate_lambda < 0.0 or self.soft_gate_lambda > 0.5:
            raise ValueError(f"soft_gate_lambda must be in [0, 0.5], got {self.soft_gate_lambda!r}")
        if not all(math.isfinite(x) for x in (self.soft_gate_d_lo, self.soft_gate_d_hi, self.soft_gate_h_lo, self.soft_gate_h_hi)):
            raise ValueError("soft_gate thresholds must all be finite!")
        if self.soft_gate_d_hi <= self.soft_gate_d_lo or self.soft_gate_h_hi <= self.soft_gate_h_lo:
            raise ValueError("soft_gate hi thresholds must be strictly > lo thresholds!")
        if (not math.isfinite(float(grip_margin))) or (not math.isfinite(float(gripper_dp_margin))) or (not math.isfinite(float(gripper_tau_g))) or float(gripper_tau_g) <= 0.0:
            raise ValueError(f"Invalid gripper margins/tau_g: ({grip_margin}, {gripper_dp_margin}, {gripper_tau_g})!")
        self.stale_vision = bool(stale_vision)
        self.freeze_future_ode = bool(freeze_future_ode)
        self.disable_action_live_kv = bool(disable_action_live_kv)
        self.disable_action_future_read = bool(disable_action_future_read)
        self.grip_margin = float(grip_margin)
        self.grip4_mode = "state19_v31"
        self.state_mask_profile = "full"
        self.executed_g4_zero = False
        self.use_joint_grip = False
        self.dual_horizon_10_5 = bool(getattr(self.model.cfg, "dual_horizon_10_5", False))
        self.refine_p0 = bool(refine_p0)
        self.refine_p5 = bool(refine_p5)
        self.p0_zero_noise = bool(p0_zero_noise)
        if self.p0_zero_noise and (not self.refine_p0):
            raise ValueError("--p0-zero-noise 1 requires --refine-p0 1!")
        self.antithetic_samples = int(antithetic_samples)
        if self.antithetic_samples not in (1, 2):
            raise ValueError(f"antithetic_samples must be 1 or 2, got {self.antithetic_samples!r}!")
        self.antithetic_weight = float(antithetic_weight)
        if (not math.isfinite(self.antithetic_weight)) or self.antithetic_weight < 0.0 or self.antithetic_weight > 1.0:
            raise ValueError(f"antithetic_weight must be in [0, 1], got {self.antithetic_weight!r}!")
        if self.antithetic_samples == 1 and abs(self.antithetic_weight - 0.5) > 1e-12:
            raise ValueError("Non-default --antithetic-weight requires --antithetic-samples 2!")
        if not math.isfinite(float(action_lambda)):
            raise ValueError(f"Non-finite action_lambda={action_lambda!r}!")
        self.action_lambda: Optional[float] = (float(action_lambda) if float(action_lambda) >= 0.0 else None)
        if self.action_lambda is not None and (not bool(getattr(self.model.cfg, "action_lambda_cond", False))):
            raise ValueError("--action-lambda >= 0 requires a checkpoint trained with action_lambda_cond=True!")
        if self.action_lambda is not None and self.action_lambda <= 0.0:
            raise ValueError(f"--action-lambda must be strictly > 0 on action_lambda_cond models, got {self.action_lambda!r}!")
        if bool(getattr(self.model.cfg, "action_lambda_cond", False)) and self.action_lambda is None:
            if (
                (self.refine_p0 and (self.p0_zero_noise or self.noise_scale_a_p0 <= 0.0))
                or (self.refine_p5 and self.noise_scale_a_p5 <= 0.0)
            ):
                raise ValueError(
                    "Zero action noise (e.g. --p0-zero-noise or --noise-scale-a*=0) on an action_lambda_cond checkpoint "
                    "would pass OOD/log(0) action_lambda=0! Pass an explicit positive --action-lambda (e.g. 1.0) for diagnostic zero-noise probes."
                )
        self._has_zero_noise_phase: bool = bool(
            (self.refine_p0 and (self.p0_zero_noise or self.noise_scale_a_p0 <= 0.0))
            or (self.refine_p5 and self.noise_scale_a_p5 <= 0.0)
        )
        self._action_lam_t32: Optional[torch.Tensor] = (
            torch.full((1,), self.action_lambda, device=device, dtype=torch.float32)
            if self.action_lambda is not None
            else None
        )
        self.gripper_model = gripper_model
        self.gripper_dp_only = bool(gripper_dp_only)
        self.gripper_decode_mode = str(gripper_decode_mode)
        self.gripper_dp_margin = float(gripper_dp_margin)
        self.gripper_tau_g = float(gripper_tau_g)
        self.gripper_phase_mode = str(gripper_phase_mode)
        if self.gripper_dp_only and self.gripper_model is not None:
            raise ValueError("Cannot combine --gripper-dp-only with --gripper-checkpoint!")
        if self.gripper_dp_only and self.use_joint_grip:
            raise ValueError("Cannot combine --gripper-dp-only with legacy joint gripper!")
        if self.gripper_phase_mode not in ("p5_only", "p0_p5"):
            raise ValueError(f"Unknown gripper_phase_mode={self.gripper_phase_mode!r}")
        if self.gripper_model is not None and self.gripper_phase_mode == "p0_p5" and (not self.gripper_model.cfg.use_phase_bit):
            raise ValueError("gripper_phase_mode='p0_p5' requires 14D v2 gripper with cfg.use_phase_bit=True!")
        if (
            self.gripper_model is not None
            and bool(getattr(self.gripper_model.cfg, "dual_horizon_10_5", False))
            and (not self.dual_horizon_10_5)
        ):
            raise ValueError("dual_horizon_10_5=True gripper_model cannot be paired with dual_horizon_10_5=False AF model!")
        if self.gripper_model is not None and self.use_joint_grip:
            raise ValueError("Cannot enable both legacy joint gripper and standalone G-A gripper_model!")
        if self.antithetic_samples == 2 and self.use_joint_grip:
            raise ValueError("--antithetic-samples 2 forbids legacy joint discrete grip head!")
        self.grip_stats_accum: Dict[str, int] = _init_grip_stats_accum()
        self.motion_diag_accum: Dict[str, Dict[str, Any]] = _init_motion_diag_accum()
        self._last_p0_diag: Optional[Dict[str, np.ndarray]] = None
        self._last_p5_diag: Optional[Dict[str, np.ndarray]] = None
        self.soft_gate_accum: Dict[str, float] = {
            "n_p0": 0.0, "n_p0_outer": 0.0, "n_p0_clip": 0.0, "n_p0_aff_tail": 0.0, "n_p0_trig": 0.0, "sum_p0_mult": 0.0,
            "sum_p0_h": 0.0, "n_p0_outer_sc": 0.0, "sum_p0_b_raw": 0.0, "sum_p0_b_clip": 0.0,
            "n_p5": 0.0, "n_p5_outer": 0.0, "n_p5_clip": 0.0, "n_p5_aff_tail": 0.0, "n_p5_trig": 0.0, "sum_p5_mult": 0.0,
            "sum_p5_h": 0.0, "n_p5_outer_sc": 0.0, "sum_p5_b_raw": 0.0, "sum_p5_b_clip": 0.0,
        }
        self.compile_ode = bool(compile_ode)
        self._compiled_ode_p0 = None
        self._compiled_ode_p5 = None
        self._inner_res_alpha: float = 1.0

        if self.compile_ode:
            def _make_compiled_ode(ph_const: float):
                def _ode_step(
                    F_0: torch.Tensor,
                    A_D_10: torch.Tensor,
                    p_open_10: torch.Tensor,
                    Z_cur: torch.Tensor,
                    state_cond: torch.Tensor,
                    kl_f: torch.Tensor,
                    vl_f: torch.Tensor,
                    kl_a: torch.Tensor,
                    vl_a: torch.Tensor,
                    lang_valid: torch.Tensor,
                    eps_F: torch.Tensor,
                    eps_A: torch.Tensor,
                    f_static_f0: torch.Tensor,
                    ns_a_t64: torch.Tensor,
                    lam_override: Optional[torch.Tensor],
                ) -> Tuple[torch.Tensor, torch.Tensor]:
                    f_end, a_end64 = self.model.sample_coupled_ode(
                        F_0=F_0, A_D_10=A_D_10, p_open_10=p_open_10, Z_cur=Z_cur, state_cond=state_cond, phase_bit=ph_const,
                        lang_kv_f=(kl_f, vl_f), lang_kv_a=(kl_a, vl_a), lang_valid=lang_valid,
                        eps_F=eps_F, eps_A=eps_A, ode_grid=self.ode_grid,
                        ode_solver=self.ode_solver, res_alpha=1.0,
                        noise_scale_F=self.noise_scale_f, noise_scale_A=1.0,
                        freeze_future_ode=self.freeze_future_ode,
                        disable_action_live_kv=self.disable_action_live_kv,
                        disable_action_future_read=self.disable_action_future_read,
                        f_static_f0=f_static_f0,
                        action_lambda=lam_override,
                        noise_scale_A_tensor=ns_a_t64,
                    )
                    return a_end64, torch.isfinite(f_end).all() & torch.isfinite(a_end64).all()

                return torch.compile(_ode_step, dynamic=False)

            self._compiled_ode_p0 = _make_compiled_ode(0.0)
            self._compiled_ode_p5 = _make_compiled_ode(1.0)

    @staticmethod
    def _smoothstep(x: float) -> float:
        xc = 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)
        return xc * xc * (3.0 - 2.0 * xc)

    def _apply_post_ode_damping_and_gate(
        self,
        a_ode64: torch.Tensor,
        A_D: torch.Tensor,
        bins6: torch.Tensor,
        h_mot: float,
        *,
        phase_tag: str,
        alpha_phase: float,
    ) -> torch.Tensor:
        a_d64 = A_D.to(torch.float64)
        if abs(float(alpha_phase) - 1.0) > 1e-12:
            a_base64 = a_d64 + float(alpha_phase) * (a_ode64 - a_d64)
        else:
            a_base64 = a_ode64

        outer_mask = (bins6 == 0) | (bins6 == 15)
        has_outer = bool(outer_mask.any().item())
        hits_aff_tail = bool((a_base64.abs() >= 1.0).any().item())
        if self.clip_aff6:
            hits_clip = hits_aff_tail
        else:
            hits_clip = bool(((a_base64 <= self._aff_lo6_t64) | (a_base64 >= self._aff_hi6_t64)).any().item())
        gate_mult = 1.0
        triggered = False
        if self.soft_gate_mode == "dual_trigger_outer_prot" and (not has_outer) and (not hits_clip) and self.soft_gate_lambda > 0.0:
            d_max = float(((a_base64 - a_d64).abs().max() / 0.125).item())
            p_d = 1.0 - self._smoothstep((d_max - self.soft_gate_d_lo) / (self.soft_gate_d_hi - self.soft_gate_d_lo))
            p_u = 1.0 - self._smoothstep((h_mot - self.soft_gate_h_lo) / (self.soft_gate_h_hi - self.soft_gate_h_lo))
            damp = self.soft_gate_lambda * p_d * p_u
            if damp > 1e-12:
                gate_mult = 1.0 - damp
                triggered = True
                a_final64 = a_d64 + gate_mult * (a_base64 - a_d64)
            else:
                a_final64 = a_base64
        else:
            a_final64 = a_base64

        acc = self.soft_gate_accum
        acc[f"n_{phase_tag}"] += 1.0
        acc[f"sum_{phase_tag}_h"] += float(h_mot)
        acc[f"sum_{phase_tag}_mult"] += float(gate_mult)
        if has_outer:
            acc[f"n_{phase_tag}_outer"] += 1.0
            s_out = torch.sign(a_d64[outer_mask])
            r_out = a_final64[outer_mask]
            if self.clip_aff6:
                c_out = r_out.clamp(-1.0, 1.0)
            else:
                lo_exp = self._aff_lo6_t64.expand_as(a_final64)[outer_mask]
                hi_exp = self._aff_hi6_t64.expand_as(a_final64)[outer_mask]
                c_out = torch.clamp(r_out, min=lo_exp, max=hi_exp)
            acc[f"n_{phase_tag}_outer_sc"] += float(s_out.numel())
            acc[f"sum_{phase_tag}_b_raw"] += float((s_out * (r_out - a_d64[outer_mask])).sum().item())
            acc[f"sum_{phase_tag}_b_clip"] += float((s_out * (c_out - r_out)).sum().item())
        if hits_clip:
            acc[f"n_{phase_tag}_clip"] += 1.0
        if hits_aff_tail:
            acc[f"n_{phase_tag}_aff_tail"] += 1.0
        if triggered:
            acc[f"n_{phase_tag}_trig"] += 1.0
        return a_final64

    @torch.no_grad()
    def _run_ode_once(
        self,
        *,
        F_0: torch.Tensor,
        A_D_10: torch.Tensor,
        p_open_10: torch.Tensor,
        Z_cur: torch.Tensor,
        state_cond: torch.Tensor,
        phase_bit: float,
        lang_kv_f: Tuple[torch.Tensor, torch.Tensor],
        lang_kv_a: Tuple[torch.Tensor, torch.Tensor],
        lang_valid: torch.Tensor,
        eps_F: torch.Tensor,
        eps_A: torch.Tensor,
        f_static_f0: torch.Tensor,
        ns_a_eff: float,
        tag: str,
    ) -> torch.Tensor:
        ns_a_t64 = torch.full((1,), float(ns_a_eff), device=A_D_10.device, dtype=torch.float64)
        eff_lam_t32 = (
            self._action_lam_t32
            if (
                self._action_lam_t32 is not None
                and (
                    float(ns_a_eff) <= 0.0
                    or ((not self.p0_zero_noise) and (not self._has_zero_noise_phase))
                )
            )
            else None
        )
        compiled_fn = self._compiled_ode_p5 if float(phase_bit) > 0.5 else self._compiled_ode_p0
        if compiled_fn is not None:
            a_end64, raw_fin = compiled_fn(
                F_0, A_D_10, p_open_10, Z_cur, state_cond,
                lang_kv_f[0], lang_kv_f[1], lang_kv_a[0], lang_kv_a[1],
                lang_valid, eps_F, eps_A, f_static_f0, ns_a_t64, eff_lam_t32,
            )
            if not bool(raw_fin.item()):
                raise FloatingPointError(f"Non-finite ODE output in compiled {tag}!")
            return a_end64
        f_end, a_end64 = self.model.sample_coupled_ode(
            F_0=F_0, A_D_10=A_D_10, p_open_10=p_open_10, Z_cur=Z_cur, state_cond=state_cond, phase_bit=float(phase_bit),
            lang_kv_f=lang_kv_f, lang_kv_a=lang_kv_a, lang_valid=lang_valid,
            eps_F=eps_F, eps_A=eps_A, ode_grid=self.ode_grid,
            ode_solver=self.ode_solver, res_alpha=1.0,
            noise_scale_F=self.noise_scale_f, noise_scale_A=1.0,
            freeze_future_ode=self.freeze_future_ode,
            disable_action_live_kv=self.disable_action_live_kv,
            disable_action_future_read=self.disable_action_future_read,
            f_static_f0=f_static_f0,
            action_lambda=eff_lam_t32,
            noise_scale_A_tensor=ns_a_t64,
        )
        if not (torch.isfinite(f_end).all() and torch.isfinite(a_end64).all()):
            raise FloatingPointError(f"Non-finite ODE output in eager {tag}!")
        return a_end64

    @torch.no_grad()
    def _run_ode(
        self,
        *,
        F_0: torch.Tensor,
        A_D_10: torch.Tensor,
        p_open_10: torch.Tensor,
        Z_cur: torch.Tensor,
        state_cond: torch.Tensor,
        phase_bit: float,
        lang_kv_f: Tuple[torch.Tensor, torch.Tensor],
        lang_kv_a: Tuple[torch.Tensor, torch.Tensor],
        lang_valid: torch.Tensor,
        eps_F: torch.Tensor,
        eps_A: torch.Tensor,
        f_static_f0: torch.Tensor,
        ns_a_eff: float,
        tag: str,
    ) -> torch.Tensor:
        a_plus = self._run_ode_once(
            F_0=F_0, A_D_10=A_D_10, p_open_10=p_open_10, Z_cur=Z_cur, state_cond=state_cond, phase_bit=phase_bit,
            lang_kv_f=lang_kv_f, lang_kv_a=lang_kv_a, lang_valid=lang_valid,
            eps_F=eps_F, eps_A=eps_A, f_static_f0=f_static_f0, ns_a_eff=ns_a_eff, tag=tag,
        )
        if self.antithetic_samples == 1:
            return a_plus
        a_plus_c = a_plus.clone()
        a_minus = self._run_ode_once(
            F_0=F_0, A_D_10=A_D_10, p_open_10=p_open_10, Z_cur=Z_cur, state_cond=state_cond, phase_bit=phase_bit,
            lang_kv_f=lang_kv_f, lang_kv_a=lang_kv_a, lang_valid=lang_valid,
            eps_F=-eps_F, eps_A=-eps_A, f_static_f0=f_static_f0, ns_a_eff=ns_a_eff, tag=f"{tag}_anti_neg",
        )
        a_end64 = (
            0.5 * (a_plus_c + a_minus)
            if abs(self.antithetic_weight - 0.5) <= 1e-12
            else (self.antithetic_weight * a_plus_c + (1.0 - self.antithetic_weight) * a_minus)
        )
        if not torch.isfinite(a_end64).all():
            raise FloatingPointError(f"Non-finite antithetic average in {tag}!")
        return a_end64

    @torch.no_grad()
    def _encode_cur_vq_and_text(self, obs: Dict[str, Any], instr: str) -> Tuple[torch.Tensor, torch.Tensor]:
        rgb_s = np.asarray(obs["rgb_obs"]["rgb_static"], dtype=np.uint8)
        rgb_w = np.asarray(obs["rgb_obs"]["rgb_gripper"], dtype=np.uint8)
        ro = np.asarray(obs["robot_obs"], dtype=np.float64)
        task_text = cfc.format_calvin_state7_prompt(instr, ro, self.budget_tok, include_source_hz=True).text
        merged = self._merge_multiview_rgb(third_rgb=rgb_s, gripper_rgb=rgb_w)
        pix = self._image_transform(merged).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        with torch.autocast(self.device.type, enabled=False):
            cur_vq = self.vision_vq.get_code(pix).long()
            cur_codes = cur_vq + cfc.VISUAL_OFFSET
        fut = torch.full((1, 256), cfc.MASK_ID, dtype=torch.long, device=self.device)
        act = torch.full((1, 70), cfc.MASK_ID, dtype=torch.long, device=self.device)
        input_ids, _ = self.prompt_helper([task_text], cur_codes, fut, act)
        text_ids = input_ids[:, 259:387].contiguous()
        return cur_vq, text_ids

    @torch.no_grad()
    def create_plan_bundle(
        self,
        obs: Dict[str, Any],
        instr: str,
        *,
        chunk_seed: int,
        last_executed_grip: Optional[float] = None,
        prev5_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[PlanBundleV8, np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        cur_vq, text_ids = self._encode_cur_vq_and_text(obs, instr)

        instr_wte, instr_valid = self.planner.embed_pure_instruction_wte(text_ids)

        ids = ff.assemble_717_token_template(cur_vq, text_ids, device=self.device)
        llada = self.planner.model.model
        with torch.autocast(self.device.type, enabled=False):
            x = llada.transformer.wte(ids)
            if llada.config.input_emb_norm:
                x = x * (llada.config.d_model ** 0.5)
            for blk in llada.transformer.blocks:
                x, _ = blk(x, attention_bias=None, layer_past=None, use_cache=False)
            x_ln = llada.transformer.ln_f(x)
            del x
            lf = F.linear(x_ln[:, ff.FUTURE_SLICE[0] : ff.FUTURE_SLICE[1], :], self.planner.w_f)
            la = F.linear(x_ln[:, ff.ACTION_SLICE[0] : ff.ACTION_SLICE[1], :], self.planner.w_a)
            del x_ln

            if (not torch.isfinite(lf).all()) or (not torch.isfinite(la).all()):
                raise FloatingPointError("Non-finite Planner D logits!")
            probs_lfq = F.softmax(lf.float(), dim=-1)
            del lf
            u_D = torch.matmul(probs_lfq, self.ttok.E_tok.float())
            del probs_lfq
            F_0_raw = self.ttok.lift_from_u(u_D)
            if not (torch.isfinite(u_D).all() and torch.isfinite(F_0_raw).all()):
                raise FloatingPointError("Non-finite u_D or F_0_raw!")

            arg_bins6, g_D_10, p_open_64 = decode_b1_from_action_logits_fp64(la)
            _la_mot64 = la.to(torch.float64).reshape(1, HORIZON, ACTION_DIM, -1)[:, :, :MOTION_DIM, :]
            _log_pm = F.log_softmax(_la_mot64, dim=-1)
            _h_mot_10_6 = -(_log_pm.exp() * _log_pm).sum(dim=-1) / math.log(float(_la_mot64.shape[-1]))
            h_mot_p0 = float((_h_mot_10_6 if self.dual_horizon_10_5 else _h_mot_10_6[0, 0:5, :]).mean().item())
            h_mot_p5 = float(_h_mot_10_6[0, 5:10, :].mean().item())
            del la, _la_mot64, _log_pm, _h_mot_10_6
            A_D_10 = self.planner.centers_16_f64[arg_bins6].to(torch.float32).contiguous()
            p_open_10_f32 = p_open_64.to(torch.float32).contiguous()

            imgs0 = _extract_obs_imgs_f32(obs, self.device)
            h0 = self.dino.encode_l12_batch(imgs0)
            Z_0 = torch.cat([h0[:1], h0[1:]], dim=1).contiguous()
            if self.model.cfg.route_mode == "route2_z5":
                F_0 = Z_0.clone()
            elif self.model.cfg.route_mode == "route1_delta":
                F_0_q0 = self.ttok.lift_from_hard_vq(cur_vq)
                F_0 = (Z_0 + (F_0_raw - F_0_q0)).contiguous()
            else:
                F_0 = F_0_raw
            f_static_f0 = self.model.f_proj_f0(F_0).contiguous()
            lang_kv_f, lang_kv_a = self.model.encode_lang_kv_pair(instr_wte, instr_valid)
            g_lang_kv = self.gripper_model.encode_lang_kv(instr_wte, instr_valid) if self.gripper_model is not None else None

        st7_0, st7_0_v = _extract_obs_state7_fp64(obs, self.device)
        if isinstance(chunk_seed, tuple):
            s_f, s_a, s_f0, s_a0 = (int(chunk_seed[0]), int(chunk_seed[1]), int(chunk_seed[2]), int(chunk_seed[3]))
        else:
            cs_i = int(chunk_seed)
            s_f = cs_i & 0x7FFFFFFF
            s_a = (cs_i ^ 0x5A5A5A5A) & 0x7FFFFFFF
            s_f0 = (cs_i ^ 0x13579BDF) & 0x7FFFFFFF
            s_a0 = (cs_i ^ 0x2468ACE0) & 0x7FFFFFFF
        gen_f = torch.Generator(device=self.device).manual_seed(s_f)
        gen_a = torch.Generator(device=self.device).manual_seed(s_a)
        eps_F = torch.randn((1, 392, 768), device=self.device, dtype=torch.float32, generator=gen_f)
        eps_A = torch.randn((1, SUFFIX_LEN, MOTION_DIM), device=self.device, dtype=torch.float32, generator=gen_a)
        p0_len = HORIZON if self.dual_horizon_10_5 else SUFFIX_LEN
        if self.refine_p0:
            gen_f0 = torch.Generator(device=self.device).manual_seed(s_f0)
            gen_a0 = torch.Generator(device=self.device).manual_seed(s_a0)
            eps_F_p0: Optional[torch.Tensor] = torch.randn((1, 392, 768), device=self.device, dtype=torch.float32, generator=gen_f0)
            eps_A_p0: Optional[torch.Tensor] = torch.randn((1, p0_len, MOTION_DIM), device=self.device, dtype=torch.float32, generator=gen_a0)
            if self.p0_zero_noise:
                eps_F_p0 = torch.zeros_like(eps_F_p0)
                eps_A_p0 = torch.zeros_like(eps_A_p0)
        else:
            eps_F_p0 = None
            eps_A_p0 = None

        b1_actions_10 = decode_calvin_action_v8_fp64(A_D_10[0], g_D_10[0], self.q01_eff, self.q99_eff)
        exec_actions_5 = b1_actions_10[0:SUFFIX_LEN].copy()
        ad0_full = A_D_10 if self.dual_horizon_10_5 else A_D_10[:, 0:SUFFIX_LEN, :].contiguous()
        bins0_full = arg_bins6 if self.dual_horizon_10_5 else arg_bins6[:, 0:SUFFIX_LEN, :]
        gd0 = g_D_10[:, 0:SUFFIX_LEN].contiguous()
        if self.refine_p0:
            assert eps_F_p0 is not None and eps_A_p0 is not None
            st19_p0 = encode_state19_fp64_to_fp32(
                state7_cur=st7_0, state7_cur_valid=st7_0_v,
                state7_prev5=(prev5_state[0] if prev5_state is not None else None),
                state7_prev5_valid=(prev5_state[1] if prev5_state is not None else None),
                has_prev5=(torch.ones((1,), device=self.device, dtype=torch.bool) if prev5_state is not None else None),
            )
            a0_ode64 = self._run_ode(
                F_0=F_0, A_D_10=A_D_10, p_open_10=p_open_10_f32, Z_cur=Z_0, state_cond=st19_p0, phase_bit=0.0,
                lang_kv_f=lang_kv_f, lang_kv_a=lang_kv_a, lang_valid=instr_valid,
                eps_F=eps_F_p0, eps_A=eps_A_p0, f_static_f0=f_static_f0,
                ns_a_eff=(0.0 if self.p0_zero_noise else self.noise_scale_a_p0),
                tag="p=0 refine",
            )
            a0_end64_full = self._apply_post_ode_damping_and_gate(
                a0_ode64, ad0_full, bins0_full, h_mot_p0, phase_tag="p0", alpha_phase=self.res_alpha_p0
            )
            a0_res64_full = a0_end64_full - ad0_full.to(torch.float64)
            _p0_ode_pre = _aff6_to_phys_preclamp_fp64(a0_ode64[0], self.q01_eff, self.q99_eff, self.clip_aff6)
            _p0_alp_pre = _aff6_to_phys_preclamp_fp64(a0_end64_full[0], self.q01_eff, self.q99_eff, self.clip_aff6)
        else:
            a0_end64_full = ad0_full.to(torch.float64)
            a0_res64_full = torch.zeros_like(a0_end64_full)
            _p0_ode_pre = b1_actions_10[:a0_end64_full.shape[1], :6].copy()
            _p0_alp_pre = b1_actions_10[:a0_end64_full.shape[1], :6].copy()
        self._last_p0_diag = {
            "b1_phys": b1_actions_10[:SUFFIX_LEN, :6].copy(),
            "ode_phys_pre": _p0_ode_pre[:SUFFIX_LEN].copy(),
            "alpha_phys_pre": _p0_alp_pre[:SUFFIX_LEN].copy(),
        }
        self._last_p5_diag = {
            "b1_phys": b1_actions_10[SUFFIX_LEN:HORIZON, :6].copy(),
            "ode_phys_pre": b1_actions_10[SUFFIX_LEN:HORIZON, :6].copy(),
            "alpha_phys_pre": b1_actions_10[SUFFIX_LEN:HORIZON, :6].copy(),
        }
        if self.dual_horizon_10_5 and _p0_alp_pre.shape[0] >= HORIZON:
            _tail_sent = np.clip(_p0_alp_pre[SUFFIX_LEN:HORIZON], -1.0, 1.0)
            for _ti in range(SUFFIX_LEN):
                _accum_motion_step(
                    self.motion_diag_accum,
                    "p0_unexec_tail",
                    b1_actions_10[SUFFIX_LEN + _ti, :6],
                    _p0_ode_pre[SUFFIX_LEN + _ti],
                    _p0_alp_pre[SUFFIX_LEN + _ti],
                    _tail_sent[_ti],
                    0.0,
                )

        a0_exec64 = a0_end64_full[:, :SUFFIX_LEN, :]
        g_exec_0 = gd0
        if (self.gripper_model is not None or self.gripper_dp_only) and self.gripper_phase_mode == "p0_p5":
            g_dual_h = bool(self.gripper_model is not None and self.gripper_model.cfg.dual_horizon_10_5)
            p_open_p0_g = p_open_64 if g_dual_h else p_open_64[:, 0:SUFFIX_LEN]
            g_d_p0_g = g_D_10 if g_dual_h else gd0
            a_in_p0_g = a0_end64_full if g_dual_h else a0_exec64
            a_res_p0_g = a0_res64_full if g_dual_h else a0_res64_full[:, :SUFFIX_LEN, :]
            ell0_64 = compute_ell_g_prior_from_p_open_fp64(
                p_open_p0_g,
                prior_eps=(self.gripper_model.cfg.prior_eps if self.gripper_model is not None else 1e-6),
                prior_clip=(self.gripper_model.cfg.prior_clip if self.gripper_model is not None else 12.0),
            )
            if self.gripper_model is not None:
                assert g_lang_kv is not None
                of0, wv0 = extract_open_frac_fp64_to_fp32(st7_0, st7_0_v)
                zg0, _ = self.gripper_model(
                    Z_5=Z_0, instr_wte=None, instr_valid=instr_valid,
                    A_in_f32=a_in_p0_g.to(torch.float32), A_res_f32=a_res_p0_g.to(torch.float32),
                    ell_D_64=ell0_64, lang_kv=g_lang_kv, phase_bit=0.0,
                    open_frac_cur=of0, width_valid_cur=wv0,
                )
                bc0 = self.gripper_model.cfg.bound_c
            else:
                zg0 = ell0_64
                bc0 = 4.0
            if g_dual_h or self.gripper_dp_only:
                g_exec_0, g_st0 = decode_grip_exec5_unanchored_fp64(
                    zg0, ell0_64, g_d_p0_g,
                    mode=self.gripper_decode_mode, margin_m=self.gripper_dp_margin,
                    tau_g=self.gripper_tau_g, bound_c=bc0,
                )
            else:
                h_anc = None if last_executed_grip is None else torch.tensor([float(last_executed_grip)], device=self.device, dtype=torch.float32)
                g_exec_0, g_st0 = decode_grip5_anchored_fp64(
                    zg0, ell0_64, gd0, h_anc,
                    mode=self.gripper_decode_mode, margin_m=self.gripper_dp_margin,
                    tau_g=self.gripper_tau_g, bound_c=bc0,
                )
            for _gk, _gv in g_st0.items():
                self.grip_stats_accum[_gk] = self.grip_stats_accum.get(_gk, 0) + int(_gv)

        if self.refine_p0 or ((self.gripper_model is not None or self.gripper_dp_only) and self.gripper_phase_mode == "p0_p5"):
            exec_actions_5 = decode_calvin_action_v8_fp64(a0_exec64[0], g_exec_0[0], self.q01_eff, self.q99_eff, clip_aff6=self.clip_aff6)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        bundle = PlanBundleV8(
            A_D_10=A_D_10, g_D_10=g_D_10, p_open_64=p_open_64, F_0=F_0, Z_0=Z_0, f_static_f0=f_static_f0,
            state7_0_f64=st7_0, state7_0_valid=st7_0_v,
            lang_kv_f=lang_kv_f, lang_kv_a=lang_kv_a, lang_valid=instr_valid,
            eps_F=eps_F, eps_A=eps_A, eps_F_p0=eps_F_p0, eps_A_p0=eps_A_p0, g_lang_kv=g_lang_kv,
            arg_bins6_10=arg_bins6, h_mot_p0=h_mot_p0, h_mot_p5=h_mot_p5,
        )
        return bundle, b1_actions_10, exec_actions_5, dt_ms

    @torch.no_grad()
    def refine_at_p5(self, bundle: PlanBundleV8, obs5: Dict[str, Any], executed_g4: Optional[float] = None) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        need_live_dino = (not self.stale_vision) or (self.gripper_model is not None)
        if need_live_dino:
            imgs5 = _extract_obs_imgs_f32(obs5, self.device)
            h5 = self.dino.encode_l12_batch(imgs5)
            Z_5_live = torch.cat([h5[:1], h5[1:]], dim=1).contiguous()
        else:
            Z_5_live = bundle.Z_0
        Z_5 = bundle.Z_0.clone() if self.stale_vision else Z_5_live

        st7_5, st7_5_v = _extract_obs_state7_fp64(obs5, self.device)
        ad5 = bundle.A_D_10[:, 5:10, :].contiguous()
        gd5 = bundle.g_D_10[:, 5:10].contiguous()
        if self.refine_p5:
            st19 = encode_state19_fp64_to_fp32(
                state7_cur=st7_5, state7_cur_valid=st7_5_v,
                state7_prev5=bundle.state7_0_f64, state7_prev5_valid=bundle.state7_0_valid,
                has_prev5=None,
            )
            F_0_eff = Z_5.clone() if self.model.cfg.route_mode == "route2_z5" else bundle.F_0
            f_static_f0_eff = (
                self.model.f_proj_f0(F_0_eff)
                if self.model.cfg.route_mode == "route2_z5"
                else bundle.f_static_f0
            )
            p_open_10_f32 = bundle.p_open_64.to(torch.float32).contiguous()

            a_ode64 = self._run_ode(
                F_0=F_0_eff, A_D_10=bundle.A_D_10, p_open_10=p_open_10_f32, Z_cur=Z_5, state_cond=st19, phase_bit=1.0,
                lang_kv_f=bundle.lang_kv_f, lang_kv_a=bundle.lang_kv_a, lang_valid=bundle.lang_valid,
                eps_F=bundle.eps_F, eps_A=bundle.eps_A, f_static_f0=f_static_f0_eff,
                ns_a_eff=self.noise_scale_a_p5, tag="refine_at_p5",
            )
            assert bundle.arg_bins6_10 is not None
            a_end64 = self._apply_post_ode_damping_and_gate(
                a_ode64, ad5, bundle.arg_bins6_10[:, 5:10, :], bundle.h_mot_p5, phase_tag="p5", alpha_phase=self.res_alpha_p5
            )
            a_in64 = a_end64
            a_res64 = a_end64 - ad5.to(torch.float64)
            _p5_b1_phys = decode_calvin_action_v8_fp64(ad5[0], gd5[0], self.q01_eff, self.q99_eff)[:, :6]
            _p5_ode_pre = _aff6_to_phys_preclamp_fp64(a_ode64[0], self.q01_eff, self.q99_eff, self.clip_aff6)
            _p5_alp_pre = _aff6_to_phys_preclamp_fp64(a_end64[0], self.q01_eff, self.q99_eff, self.clip_aff6)
        else:
            a_end64 = ad5.to(torch.float64)
            a_in64 = a_end64
            a_res64 = torch.zeros_like(a_end64)
            _p5_b1_phys = decode_calvin_action_v8_fp64(ad5[0], gd5[0], self.q01_eff, self.q99_eff)[:, :6]
            _p5_ode_pre = _p5_b1_phys.copy()
            _p5_alp_pre = _p5_b1_phys.copy()
        self._last_p5_diag = {
            "b1_phys": _p5_b1_phys,
            "ode_phys_pre": _p5_ode_pre,
            "alpha_phys_pre": _p5_alp_pre,
        }

        if self.gripper_model is not None or self.gripper_dp_only:
            g_dual_h = bool(self.gripper_model is not None and self.gripper_model.cfg.dual_horizon_10_5)
            ell_d64 = compute_ell_g_prior_from_p_open_fp64(
                bundle.p_open_64[:, 5:10],
                prior_eps=(self.gripper_model.cfg.prior_eps if self.gripper_model is not None else 1e-6),
                prior_clip=(self.gripper_model.cfg.prior_clip if self.gripper_model is not None else 12.0),
            )
            if self.gripper_model is not None:
                assert bundle.g_lang_kv is not None
                of5, wv5 = extract_open_frac_fp64_to_fp32(st7_5, st7_5_v)
                z_g, _ = self.gripper_model(
                    Z_5=Z_5_live,
                    instr_wte=None,
                    instr_valid=bundle.lang_valid,
                    A_in_f32=a_in64.to(torch.float32),
                    A_res_f32=a_res64.to(torch.float32),
                    ell_D_64=ell_d64,
                    lang_kv=bundle.g_lang_kv,
                    phase_bit=(1.0 if self.gripper_model.cfg.use_phase_bit else None),
                    open_frac_cur=of5,
                    width_valid_cur=wv5,
                )
                bc5 = self.gripper_model.cfg.bound_c
            else:
                z_g = ell_d64
                bc5 = 4.0
            if g_dual_h or self.gripper_dp_only:
                g_exec_5, g_st = decode_grip_exec5_unanchored_fp64(
                    z_g,
                    ell_d64,
                    gd5,
                    mode=self.gripper_decode_mode,
                    margin_m=self.gripper_dp_margin,
                    tau_g=self.gripper_tau_g,
                    bound_c=bc5,
                )
            else:
                if executed_g4 is None:
                    raise ValueError("Legacy v1/v2 anchored gripper requires executed_g4!")
                g_exec_5, g_st = decode_grip5_anchored_fp64(
                    z_g,
                    ell_d64,
                    gd5,
                    torch.tensor([float(executed_g4)], device=self.device, dtype=torch.float32),
                    mode=self.gripper_decode_mode,
                    margin_m=self.gripper_dp_margin,
                    tau_g=self.gripper_tau_g,
                    bound_c=bc5,
                )
            for _gk, _gv in g_st.items():
                self.grip_stats_accum[_gk] = self.grip_stats_accum.get(_gk, 0) + int(_gv)
        else:
            g_exec_5 = gd5
        refined_5 = decode_calvin_action_v8_fp64(a_end64[0], g_exec_5[0], self.q01_eff, self.q99_eff, clip_aff6=self.clip_aff6)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return refined_5, dt_ms

    @torch.no_grad()
    def warmup(self, obs: Dict[str, Any], instr: str) -> None:
        saved_stats = dict(self.grip_stats_accum)
        saved_gate = dict(self.soft_gate_accum)
        saved_motion = {
            bk: {k: (list(v) if isinstance(v, list) else v) for k, v in bv.items()}
            for bk, bv in self.motion_diag_accum.items()
        }
        try:
            for i in range(4):
                b, _, exec_a5, _ = self.create_plan_bundle(obs, instr, chunk_seed=100 + i)
                if self.refine_p5 or self.gripper_model is not None or self.gripper_dp_only:
                    _, _ = self.refine_at_p5(b, obs, float(exec_a5[4, 6]))
        finally:
            self.grip_stats_accum = saved_stats
            self.soft_gate_accum = saved_gate
            self.motion_diag_accum = saved_motion
            if self.device.type == "cuda":
                torch.cuda.synchronize()


def _extract_start_contacts_s0(start_info: Dict[str, Any]) -> Dict[str, Any]:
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


def _save_fail_keyframe_strip(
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


def _enable_determinism(seed: int, strict: bool = True) -> None:
    enforce_no_tf32_strict()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if strict and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError(
            f"Strict deterministic eval requires CUBLAS_WORKSPACE_CONFIG in (':4096:8', ':16:8'), got {os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r}"
        )
    if strict:
        torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = strict
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(strict, warn_only=False)


def _checkpoint_identity(path: Path) -> str:
    stat = path.stat()
    return json.dumps([str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns])


def _worker_checkpoint_sha(path: Path) -> str:
    from actionsketch.ckpt_io import is_sha256_digest

    if fast_verify_enabled():
        shared = json.loads(os.environ.get("AF_EVAL_FILE_DIGESTS", "{}"))
        digest = shared.get(_checkpoint_identity(path))
        if is_sha256_digest(digest):
            return digest
    return cfc.sha256_file(path)


def _run_worker(args: argparse.Namespace) -> None:
    if args.ode_solver == "mid1_euler" and args.ode_grid != "k4_front":
        raise ValueError(
            f"--ode-solver mid1_euler uses fixed eval times (0.0, 0.125, 0.25, 0.625) "
            f"and requires canonical --ode-grid k4_front, got {args.ode_grid!r}!"
        )
    strict_det = (
        bool(args.math_sdpa_eval)
        and bool(args.no_compile_ode)
        and bool(args.no_compile_dino)
        and bool(args.no_compile_planner)
    )
    _enable_determinism(int(args.seed), strict=strict_det)
    if bool(args.math_sdpa_eval):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    base = eu.load_base_calvin_helpers(args.calvin_env_dir, args.calvin_models_dir, args.calvin_data_dir)
    sequences = eu.load_calvin_sequences_json(args.sequences_json)
    if args.num_chains < 0 or args.num_chains > len(sequences):
        raise ValueError(f"Invalid --num-chains={args.num_chains} vs len={len(sequences)}")
    num_chains = len(sequences) if args.num_chains == 0 else int(args.num_chains)
    seq_sha = eu.canonical_sequences_sha256(sequences[:num_chains])

    stats_info = c3.get_default_calvin_abc_stats(args.calvin_stats_path)
    q01_eff, q99_eff = stats_info["q01_eff"], stats_info["q99_eff"]
    holdout_path: Optional[Path] = Path(args.holdout_json_path) if str(args.holdout_json_path).strip() else None
    from actionsketch.ckpt_io import checkpoint_mmap_enabled, stage_ckpt_for_load

    if bool(args.planner_only):
        if args.gripper_checkpoint or bool(args.gripper_dp_only):
            raise ValueError("--planner-only forbids --gripper-checkpoint and --gripper-dp-only!")
        vision_vq = eu.load_local_magvit(device, magvit_dir=args.magvit_dir)
        budget_tok, prompt_helper = eu.build_prompt_tools(args.planner_checkpoint, tokenizer_dir=args.tokenizer_dir)
        planner = ff.FrozenPlannerDV61(
            ckpt_dir=args.planner_checkpoint, device=device, compile_blocks=(not bool(args.no_compile_planner))
        )
        if bool(args.math_sdpa_eval):
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(False)
        controller = PlannerOnlyCALVINController(
            planner=planner,
            vision_vq=vision_vq,
            budget_tok=budget_tok,
            prompt_helper=prompt_helper,
            q01_eff=q01_eff,
            q99_eff=q99_eff,
            device=device,
        )
        planner_files = ff._frontend_dir_fingerprint(args.planner_checkpoint)
        _p_w_sha = next(
            (item["sha256"] for item in planner_files["weights"] if item["name"] == "model.safetensors"), ""
        )
        worker_model_meta: Dict[str, Any] = {
            "eval_mode": "planner_only_p64_ge_0p5",
            "planner_checkpoint": str(args.planner_checkpoint.resolve()),
            "planner_weights_sha256": _p_w_sha,
            "checkpoint": None,
            "gripper": None,
        }
        worker_config_doc: Dict[str, Any] = {
            "eval_mode": "planner_only_p64_ge_0p5",
            "grip_hard_decode": "p64_ge_0p5",
            "refine_p0": False,
            "refine_p5": False,
            "gripper_checkpoint": "",
            "gripper_dp_only": False,
            "gripper_phase_mode": "none",
            "sdpa_backend_eval": ("math" if bool(args.math_sdpa_eval) else "default"),
            "compile_planner": (not bool(args.no_compile_planner)),
            "action_step_fp64": bool(args.action_step_fp64),
            "record_physics": bool(args.record_physics),
            "save_fail_keyframes": bool(args.save_fail_keyframes),
            "env_reset_mode": "official_reuse_per_worker",
            "num_chains": num_chains,
            "num_workers": int(args.num_workers),
        }
    else:
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required unless --planner-only is passed!")
        staged_af_ckpt = stage_ckpt_for_load(args.checkpoint.resolve(strict=True))
        ck = torch.load(str(staged_af_ckpt), mmap=checkpoint_mmap_enabled(staged_af_ckpt), map_location="cpu", weights_only=False)
        if ck.get("schema_sha256") != SCHEMA_SHA256_V8:
            raise ValueError(f"schema_sha256 mismatch: {ck.get('schema_sha256')} != {SCHEMA_SHA256_V8}")
        actual_frontend_manifest = ff.compute_frozen_frontend_manifest(
            args.planner_checkpoint, args.dino_dir, args.calvin_stats_path, holdout_path,
            expected=ck.get("frontend_manifest"),
        )
        if ck.get("frontend_manifest") != actual_frontend_manifest:
            raise ValueError("Checkpoint frontend_manifest mismatch vs live Planner/DINO/stats!")
        cfg_dict = dict(ck["cfg"])
        if isinstance(cfg_dict.get("sigma_a"), list):
            cfg_dict["sigma_a"] = tuple(float(x) for x in cfg_dict["sigma_a"])
        cfg = AFv8Config(**cfg_dict)
        model = AFv8PairedBridgeFlowModel(cfg).to(device=device, dtype=torch.float32)
        _verify_ckpt_buffers(model, ck.get("model"), "AF")
        if args.no_use_ema:
            model.load_state_dict(ck["model"], strict=True)
        else:
            sh = ck["ema"]["shadow"]
            params = dict(model.named_parameters())
            if set(sh.keys()) != set(params.keys()):
                raise KeyError(f"EMA key mismatch! missing={set(params)-set(sh)}, extra={set(sh)-set(params)}")
            with torch.no_grad():
                for k, p in params.items():
                    v = sh[k]
                    if tuple(v.shape) != tuple(p.shape) or v.dtype != torch.float32 or (not torch.isfinite(v).all()):
                        raise ValueError(f"Invalid EMA tensor for {k}: shape={tuple(v.shape)} dtype={v.dtype}")
                    p.copy_(v.to(device=device, dtype=torch.float32))
        model.eval().requires_grad_(False)

        ttok_path = Path(args.ttok_path) if args.ttok_path else Path(ck["ttok_path"])
        ttok, ttok_doc = load_frozen_ttok(str(ttok_path), device=device)
        if ttok_doc["weights_sha256"] != ck["ttok_weights_sha256"]:
            raise ValueError("T_tok weights_sha256 mismatch vs AF-v8 checkpoint!")

        vision_vq = eu.load_local_magvit(device, magvit_dir=args.magvit_dir)
        budget_tok, prompt_helper = eu.build_prompt_tools(args.planner_checkpoint, tokenizer_dir=args.tokenizer_dir)
        planner = ff.FrozenPlannerDV61(
            ckpt_dir=args.planner_checkpoint, device=device, compile_blocks=(not bool(args.no_compile_planner))
        )
        if bool(args.math_sdpa_eval):
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(False)
        dino = ff.FrozenDINOv3FrontendV61(
            dino_dir=args.dino_dir, device=device, compile_static=(not args.no_compile_dino), dino_precision="fp32"
        )

        ck_args = ck.get("args", {}) if isinstance(ck.get("args"), dict) else {}
        if bool(args.refine_p0):
            validate_af_ckpt_for_dual_phase_p0(ck, cfg)
        if bool(args.refine_p5):
            validate_af_ckpt_for_paired_p5(ck, cfg)

        _af_hasher = hashlib.sha256()
        for _kn in sorted(model.state_dict().keys()):
            _af_hasher.update(_kn.encode("utf-8"))
            _af_hasher.update(model.state_dict()[_kn].detach().cpu().to(torch.float32).contiguous().numpy().tobytes())
        loaded_af_weights_sha256 = _af_hasher.hexdigest()

        gripper_model: Optional[AFv8GripperRefiner] = None
        gripper_meta: Optional[Dict[str, Any]] = None
        effective_gripper_phase_mode = "p0_p5" if bool(args.gripper_dp_only) else "p5_only"
        effective_gripper_schema = "dp_only_dual_phase" if bool(args.gripper_dp_only) else ""
        effective_gripper_dp_margin = float(args.gripper_dp_margin) if args.gripper_dp_margin is not None else (0.5 if bool(args.gripper_dp_only) else 0.0)
        if bool(args.gripper_dp_only) and args.gripper_checkpoint:
            raise ValueError("Cannot pass both --gripper-dp-only and --gripper-checkpoint!")
        if bool(args.gripper_dp_only) and str(args.gripper_decode_mode) == "shift_late":
            raise ValueError("--gripper-dp-only with p0_p5 does not support shift_late!")
        if args.gripper_checkpoint:
            staged_g_ckpt = stage_ckpt_for_load(Path(args.gripper_checkpoint).resolve(strict=True))
            g_ck = torch.load(str(staged_g_ckpt), mmap=checkpoint_mmap_enabled(staged_g_ckpt), map_location="cpu", weights_only=False)
            g_schema = g_ck.get("gripper_schema_version")
            if g_schema not in (GRIPPER_SCHEMA_VERSION, GRIPPER_SCHEMA_VERSION_V2, GRIPPER_SCHEMA_VERSION_V3):
                raise ValueError(f"unsupported gripper_schema_version={g_schema!r}")
            is_v3_gripper = (g_schema == GRIPPER_SCHEMA_VERSION_V3)
            is_v2_gripper = (g_schema == GRIPPER_SCHEMA_VERSION_V2)
            is_dual_phase_g = is_v2_gripper or is_v3_gripper
            effective_gripper_schema = str(g_schema)
            effective_gripper_phase_mode = "p0_p5" if is_dual_phase_g else "p5_only"
            effective_gripper_dp_margin = float(args.gripper_dp_margin) if args.gripper_dp_margin is not None else (0.5 if is_dual_phase_g else 0.0)
            if (not math.isfinite(effective_gripper_dp_margin)) or effective_gripper_dp_margin < 0.0:
                raise ValueError(f"Invalid effective gripper_dp_margin={effective_gripper_dp_margin!r}")
            if is_dual_phase_g and str(args.gripper_decode_mode) == "shift_late":
                raise ValueError("--gripper-decode-mode shift_late is unsupported for unanchored dual-phase gripper!")
            if g_ck.get("schema_sha256") != SCHEMA_SHA256_V8:
                raise ValueError(f"gripper AF schema_sha256 mismatch: {g_ck.get('schema_sha256')} != {SCHEMA_SHA256_V8}")
            if g_ck.get("frontend_manifest") != actual_frontend_manifest:
                raise ValueError("gripper checkpoint frontend_manifest mismatch vs live Planner/DINO/stats!")
            if (is_dual_phase_g or bool(args.refine_p0) or bool(args.refine_p5)) and (not bool(args.allow_cross_af_gripper)):
                exp_af_sha = g_ck.get("af_weights_sha256")
                if (not isinstance(exp_af_sha, str)) or (not exp_af_sha) or exp_af_sha != loaded_af_weights_sha256:
                    raise ValueError(
                        f"G-A checkpoint af_weights_sha256={exp_af_sha!r} != loaded AF={loaded_af_weights_sha256!r}! "
                        "Pass --allow-cross-af-gripper for explicit cross-AF ablation."
                    )
                if g_ck.get("af_cfg") != ck.get("cfg"):
                    raise ValueError("G-A checkpoint af_cfg mismatch vs loaded AF checkpoint!")
                ode_c = g_ck.get("af_ode_contract")
                _eff_a_p0 = float(args.res_alpha if float(args.res_alpha_p0) < 0.0 else args.res_alpha_p0)
                _eff_a_p5 = float(args.res_alpha if float(args.res_alpha_p5) < 0.0 else args.res_alpha_p5)
                _eff_nsa_p0 = float(args.noise_scale_a if float(args.noise_scale_a_p0) < 0.0 else args.noise_scale_a_p0)
                _eff_nsa_p5 = float(args.noise_scale_a if float(args.noise_scale_a_p5) < 0.0 else args.noise_scale_a_p5)
                if str(args.soft_gate_mode) != "off":
                    raise ValueError("--soft-gate-mode alters G-A inputs! Pass --allow-cross-af-gripper explicitly.")
                if float(args.action_lambda) >= 0.0 or abs(float(args.antithetic_weight) - 0.5) > 1e-12:
                    raise ValueError("--action-lambda / --antithetic-weight alters G-A inputs! Pass --allow-cross-af-gripper explicitly.")
                if is_v3_gripper:
                    expected_v3 = build_af_ode_contract_v3_online_for_gripper(
                        ode_grid=str(args.ode_grid),
                        ode_solver=str(args.ode_solver),
                        res_alpha_p0=_eff_a_p0,
                        res_alpha_p5=_eff_a_p5,
                        noise_scale_f=float(args.noise_scale_f),
                        noise_scale_a_p0=_eff_nsa_p0,
                        noise_scale_a_p5=_eff_nsa_p5,
                        refine_p0=bool(args.refine_p0),
                        refine_p5=bool(args.refine_p5),
                        antithetic_samples=int(args.antithetic_samples),
                        use_ema=(not bool(args.no_use_ema)),
                        ttok_weights_sha256=str(ck["ttok_weights_sha256"]),
                        stale_vision=bool(args.stale_vision),
                        freeze_future_ode=bool(args.freeze_future_ode),
                        disable_action_live_kv=bool(args.disable_action_live_kv),
                        disable_action_future_read=bool(args.disable_action_future_read),
                        gripper_phase_mode="p0_p5",
                        seed_algo_version=SEED_ALGO_VERSION_V3,
                    )
                    if bool(args.p0_zero_noise) or (not isinstance(ode_c, dict)) or (not af_ode_contract_v2_matches(ode_c, expected_v3)):
                        raise ValueError(f"v3 af_ode_contract mismatch! ckpt={ode_c!r} vs eval={expected_v3!r}")
                elif is_v2_gripper:
                    expected_v2 = build_af_ode_contract_v2_for_gripper(
                        ode_grid=str(args.ode_grid),
                        ode_solver=str(args.ode_solver),
                        res_alpha_p0=_eff_a_p0,
                        res_alpha_p5=_eff_a_p5,
                        noise_scale_f=float(args.noise_scale_f),
                        noise_scale_a_p0=_eff_nsa_p0,
                        noise_scale_a_p5=_eff_nsa_p5,
                        p0_zero_noise=bool(args.p0_zero_noise),
                        refine_p0=bool(args.refine_p0),
                        refine_p5=bool(args.refine_p5),
                        antithetic_samples=int(args.antithetic_samples),
                        use_ema=(not bool(args.no_use_ema)),
                        grip4_mode="state19_v31",
                        state_mask_profile="full",
                        executed_g4_source="none",
                        ttok_weights_sha256=str(ck["ttok_weights_sha256"]),
                        stale_vision=bool(args.stale_vision),
                        freeze_future_ode=bool(args.freeze_future_ode),
                        disable_action_live_kv=bool(args.disable_action_live_kv),
                        disable_action_future_read=bool(args.disable_action_future_read),
                        gripper_phase_mode="p0_p5",
                        seed_algo_version=SEED_ALGO_VERSION_V2,
                    )
                    if (not isinstance(ode_c, dict)) or (not af_ode_contract_v2_matches(ode_c, expected_v2)):
                        raise ValueError(f"af_ode_contract mismatch! ckpt={ode_c!r} vs eval={expected_v2!r}")
                else:
                    cur_ode = build_af_ode_contract_for_gripper(
                        ode_grid=str(args.ode_grid),
                        ode_solver=str(args.ode_solver),
                        res_alpha=float(args.res_alpha),
                        noise_scale_f=float(args.noise_scale_f),
                        noise_scale_a=float(args.noise_scale_a),
                        use_ema=(not bool(args.no_use_ema)),
                        grip4_mode=str(ck_args.get("grip4_mode", "legacy_dup")),
                        state_mask_profile=str(ck_args.get("state_mask_profile", "full")),
                        executed_g4_source=str(ck_args.get("executed_g4_source", "planner")),
                        ttok_weights_sha256=str(ck["ttok_weights_sha256"]),
                        stale_vision=bool(args.stale_vision),
                        freeze_future_ode=bool(args.freeze_future_ode),
                        disable_action_live_kv=bool(args.disable_action_live_kv),
                        disable_action_future_read=bool(args.disable_action_future_read),
                        antithetic_samples=int(args.antithetic_samples),
                        refine_p0=bool(args.refine_p0),
                    )
                    ode_c_norm = dict(ode_c) if isinstance(ode_c, dict) else None
                    if isinstance(ode_c_norm, dict) and ("antithetic_samples" not in ode_c_norm) and ("refine_p0" not in ode_c_norm):
                        ode_c_norm["antithetic_samples"] = 1
                        ode_c_norm["refine_p0"] = False
                    if (not isinstance(ode_c_norm, dict)) or ode_c_norm != cur_ode:
                        raise ValueError(
                            f"G-A af_ode_contract={ode_c!r} != eval ODE={cur_ode!r}! "
                            "Pass --allow-cross-af-gripper to override explicitly."
                        )
                    if (
                        abs(_eff_a_p0 - float(args.res_alpha)) > 1e-12
                        or abs(_eff_a_p5 - float(args.res_alpha)) > 1e-12
                        or abs(_eff_nsa_p0 - float(args.noise_scale_a)) > 1e-12
                        or abs(_eff_nsa_p5 - float(args.noise_scale_a)) > 1e-12
                        or bool(args.p0_zero_noise)
                    ):
                        raise ValueError("Phase-split alpha/noise or --p0-zero-noise alters legacy G-A inputs!")
            g_cfg = AFv8GripperConfig(**dict(g_ck["cfg"]))
            gripper_model = AFv8GripperRefiner(g_cfg).to(device=device, dtype=torch.float32)
            _verify_ckpt_buffers(gripper_model, g_ck.get("model"), "Gripper")
            if args.gripper_no_ema:
                gripper_model.load_state_dict(g_ck["model"], strict=True)
            else:
                g_sh = g_ck["ema"]["shadow"]
                g_params = dict(gripper_model.named_parameters())
                if set(g_sh.keys()) != set(g_params.keys()):
                    raise KeyError("gripper EMA shadow key mismatch!")
                with torch.no_grad():
                    for gk, gp in g_params.items():
                        gv = g_sh[gk]
                        if tuple(gv.shape) != tuple(gp.shape) or gv.dtype != torch.float32 or (not torch.isfinite(gv).all()):
                            raise ValueError(f"Invalid gripper EMA tensor for {gk}!")
                        gp.copy_(gv.to(device=device, dtype=torch.float32))
            gripper_model.eval().requires_grad_(False)
            gripper_meta = {
                "checkpoint": str(Path(args.gripper_checkpoint).resolve()),
                "gripper_file_sha256": _worker_checkpoint_sha(staged_g_ckpt),
                "gripper_schema_version": effective_gripper_schema,
                "gripper_phase_mode": effective_gripper_phase_mode,
                "step": g_ck.get("step"),
                "cfg": g_ck.get("cfg"),
                "af_weights_sha256": g_ck.get("af_weights_sha256"),
                "loaded_af_weights_sha256": loaded_af_weights_sha256,
                "allow_cross_af_gripper": bool(args.allow_cross_af_gripper),
                "use_ema": (not bool(args.gripper_no_ema)),
                "decode_mode": str(args.gripper_decode_mode),
                "dp_margin": float(effective_gripper_dp_margin),
                "tau_g": float(args.gripper_tau_g),
            }

        controller = AFv8CALVINController(
            planner=planner, dino=dino, ttok=ttok, model=model,
            vision_vq=vision_vq, budget_tok=budget_tok, prompt_helper=prompt_helper,
            q01_eff=q01_eff, q99_eff=q99_eff, device=device,
            ode_grid=ODE_GRIDS_V8[args.ode_grid],
            ode_solver=args.ode_solver, res_alpha=args.res_alpha,
            res_alpha_p0=args.res_alpha_p0, res_alpha_p5=args.res_alpha_p5,
            noise_scale_f=args.noise_scale_f, noise_scale_a=args.noise_scale_a,
            noise_scale_a_p0=args.noise_scale_a_p0, noise_scale_a_p5=args.noise_scale_a_p5,
            soft_gate_mode=args.soft_gate_mode, soft_gate_lambda=args.soft_gate_lambda,
            soft_gate_d_lo=args.soft_gate_d_lo, soft_gate_d_hi=args.soft_gate_d_hi,
            soft_gate_h_lo=args.soft_gate_h_lo, soft_gate_h_hi=args.soft_gate_h_hi,
            stale_vision=args.stale_vision, freeze_future_ode=args.freeze_future_ode,
            disable_action_live_kv=args.disable_action_live_kv,
            disable_action_future_read=args.disable_action_future_read,
            grip_margin=args.grip_margin,
            compile_ode=(not args.no_compile_ode),
            refine_p0=bool(args.refine_p0),
            refine_p5=bool(args.refine_p5),
            antithetic_samples=int(args.antithetic_samples),
            antithetic_weight=float(args.antithetic_weight),
            action_lambda=float(args.action_lambda),
            p0_zero_noise=bool(args.p0_zero_noise),
            gripper_model=gripper_model,
            gripper_dp_only=bool(args.gripper_dp_only),
            gripper_decode_mode=str(args.gripper_decode_mode),
            gripper_dp_margin=float(effective_gripper_dp_margin),
            gripper_tau_g=float(args.gripper_tau_g),
            gripper_phase_mode=effective_gripper_phase_mode,
        )
        worker_model_meta = {
            "eval_mode": "af_eval",
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_file_sha256": _worker_checkpoint_sha(staged_af_ckpt),
            "af_weights_sha256": loaded_af_weights_sha256,
            "step": ck.get("step"),
            "cfg": ck.get("cfg"),
            "gripper": gripper_meta,
        }
        worker_config_doc = {
            "eval_mode": "af_eval",
            "grip_hard_decode": "p64_ge_0p5",
            "ode_grid": args.ode_grid,
            "ode_solver": str(args.ode_solver),
            "ode_eval_times": (list(MID1_EULER_EVAL_TIMES) if args.ode_solver == "mid1_euler" else [float(x) for x in ODE_GRIDS_V8[args.ode_grid][:-1]]),
            "antithetic_samples": int(args.antithetic_samples),
            "antithetic_weight": float(controller.antithetic_weight),
            "action_lambda_override": controller.action_lambda,
            "res_alpha": float(args.res_alpha),
            "res_alpha_p0": float(controller.res_alpha_p0),
            "res_alpha_p5": float(controller.res_alpha_p5),
            "noise_scale_f": args.noise_scale_f,
            "noise_scale_a": args.noise_scale_a,
            "noise_scale_a_p0": float(controller.noise_scale_a_p0),
            "noise_scale_a_p5": float(controller.noise_scale_a_p5),
            "effective_noise_scale_a_p0": (0.0 if controller.p0_zero_noise else float(controller.noise_scale_a_p0)),
            "effective_noise_scale_f_p0": (0.0 if controller.p0_zero_noise else float(controller.noise_scale_f)),
            "soft_gate_mode": str(controller.soft_gate_mode),
            "soft_gate_lambda": float(controller.soft_gate_lambda),
            "soft_gate_d_lo": float(controller.soft_gate_d_lo),
            "soft_gate_d_hi": float(controller.soft_gate_d_hi),
            "soft_gate_h_lo": float(controller.soft_gate_h_lo),
            "soft_gate_h_hi": float(controller.soft_gate_h_hi),
            "refine_p0": bool(args.refine_p0),
            "p0_zero_noise": bool(args.p0_zero_noise),
            "refine_p5": bool(args.refine_p5),
            "stale_vision": bool(args.stale_vision),
            "freeze_future_ode": bool(args.freeze_future_ode),
            "disable_action_live_kv": bool(args.disable_action_live_kv),
            "disable_action_future_read": bool(args.disable_action_future_read),
            "grip_margin": float(args.grip_margin),
            "state_cond_dim": int(cfg.state_cond_dim),
            "use_future_intent_kv": bool(cfg.use_future_intent_kv),
            "p_pair0_train": float(ck_args.get("p_pair0", 0.0)),
            "route_mode": str(cfg.route_mode),
            "action_target_mode": str(controller.action_target_mode),
            "action_lambda_emb_mode": str(getattr(cfg, "action_lambda_emb_mode", "bell_log2")),
            "future_lambda_cond": bool(getattr(cfg, "future_lambda_cond", True)),
            "clip_aff6": bool(controller.clip_aff6),
            "use_lang_1d_pe": bool(cfg.use_lang_1d_pe),
            "lang_pe_mode": str(cfg.lang_pe_mode),
            "gripper_checkpoint": (str(Path(args.gripper_checkpoint).resolve()) if args.gripper_checkpoint else ""),
            "gripper_dp_only": bool(args.gripper_dp_only),
            "gripper_schema_version": effective_gripper_schema,
            "gripper_phase_mode": effective_gripper_phase_mode,
            "gripper_decode_mode": str(args.gripper_decode_mode),
            "gripper_dp_margin": float(effective_gripper_dp_margin),
            "gripper_tau_g": float(args.gripper_tau_g),
            "gripper_use_ema": (not bool(args.gripper_no_ema)),
            "allow_cross_af_gripper": bool(args.allow_cross_af_gripper),
            "sdpa_backend_eval": ("math" if bool(args.math_sdpa_eval) else "default"),
            "sigma_f_source": str(ck.get("sigma_f_source", "legacy_or_manifest")),
            "dino_train_precision": str(ck_args.get("dino_train_precision", "fp32")),
            "af_train_tf32": bool(ck_args.get("af_train_tf32", 0)),
            "fused_adamw": bool(ck_args.get("fused_adamw", 0)),
            "sigma_f": float(cfg.sigma_f),
            "sigma_a": [float(x) for x in cfg.sigma_a],
            "use_ema": (not bool(args.no_use_ema)),
            "compile_ode": (not bool(args.no_compile_ode)),
            "compile_dino": (not bool(args.no_compile_dino)),
            "compile_planner": (not bool(args.no_compile_planner)),
            "action_step_fp64": bool(args.action_step_fp64),
            "record_physics": bool(args.record_physics),
            "save_fail_keyframes": bool(args.save_fail_keyframes),
            "env_reset_mode": "official_reuse_per_worker",
            "num_chains": num_chains,
            "num_workers": int(args.num_workers),
        }

    my_indices = list(range(args.worker_id, num_chains, args.num_workers))
    lat_p0_ms: List[float] = []
    lat_p5_ms: List[float] = []
    chain_records: List[Dict[str, Any]] = []
    per_task_attempts: Dict[str, int] = {}
    per_task_successes: Dict[str, int] = {}
    base_seed = int(args.seed)

    env, oracle, annotations = base.make_environment()
    warmed_up = False
    try:
        for ci in my_indices:
            seq = sequences[ci]
            robot, scene = base.initial_observation(seq["initial_state"])
            obs = env.reset(robot_obs=robot, scene_obs=scene)
            last_executed_grip: Optional[float] = None
            pose_ring: deque[Tuple[torch.Tensor, torch.Tensor]] = deque(maxlen=6)
            pose_ring.append(_extract_obs_state7_fp64(obs, device))
            if not warmed_up:
                controller.warmup(obs, str(annotations[seq["tasks"][0]][0]))
                warmed_up = True
            completed = 0
            task_results: List[Dict[str, Any]] = []

            for si, task_name in enumerate(seq["tasks"]):
                per_task_attempts[task_name] = per_task_attempts.get(task_name, 0) + 1
                instr = str(annotations[task_name][0])
                start_info = env.get_info()
                start_contacts_s0 = _extract_start_contacts_s0(start_info) if args.record_physics else None
                tracker = eu.SubtaskPhysicsTracker(env, start_info) if args.record_physics else None
                kf_s0 = (
                    (np.asarray(obs["rgb_obs"]["rgb_static"], dtype=np.uint8).copy(),
                     np.asarray(obs["rgb_obs"]["rgb_gripper"], dtype=np.uint8).copy())
                    if args.save_fail_keyframes else None
                )
                kf_mid = None
                kf_mid_step = -1
                solved = False
                steps = 0
                bundle: Optional[PlanBundleV8] = None
                cur_actions_5: Optional[np.ndarray] = None
                b1_actions_chunk: Optional[np.ndarray] = None
                cur_win_phase: Optional[str] = None
                cur_win_g: List[float] = []

                def _flush_exec_grip_win() -> None:
                    nonlocal cur_win_phase, cur_win_g
                    if cur_win_g and cur_win_phase in ("p0", "p5"):
                        controller.grip_stats_accum[f"n_exec_{cur_win_phase}_windows"] = (
                            controller.grip_stats_accum.get(f"n_exec_{cur_win_phase}_windows", 0) + 1
                        )
                        fl_cnt = sum(
                            1 for _j in range(len(cur_win_g) - 1) if abs(cur_win_g[_j + 1] - cur_win_g[_j]) > 1e-6
                        )
                        if fl_cnt > 1:
                            controller.grip_stats_accum[f"n_exec_{cur_win_phase}_multiflip"] = (
                                controller.grip_stats_accum.get(f"n_exec_{cur_win_phase}_multiflip", 0) + 1
                            )
                    cur_win_g = []

                while steps < eu.EP_LEN:
                    p_in_chunk = steps % HORIZON
                    if p_in_chunk == 0:
                        _flush_exec_grip_win()
                        cur_win_phase = "p0"
                        chunk_seed = _derive_chunk_seeds(base_seed, ci, si, steps)
                        prev5_state = pose_ring[0] if len(pose_ring) == 6 else None
                        bundle, b1_actions_chunk, cur_actions_5, dt_p0 = controller.create_plan_bundle(
                            obs, instr, chunk_seed=chunk_seed, last_executed_grip=last_executed_grip, prev5_state=prev5_state
                        )
                        if cur_actions_5.shape != (SUFFIX_LEN, ACTION_DIM):
                            raise AssertionError(f"p=0 queue must be exact 5 steps, got {cur_actions_5.shape}")
                        if controller.gripper_phase_mode == "p5_only" and float(cur_actions_5[4, 6]) != float(b1_actions_chunk[4, 6]):
                            raise AssertionError(f"p=0 modified slot-4 gripper in p5_only mode ({cur_actions_5[4,6]} != {b1_actions_chunk[4,6]})!")
                        lat_p0_ms.append(dt_p0)
                    elif p_in_chunk == 5:
                        _flush_exec_grip_win()
                        cur_win_phase = "p5"
                        assert cur_actions_5 is not None and b1_actions_chunk is not None and last_executed_grip is not None
                        if abs(float(last_executed_grip) - float(cur_actions_5[4, 6])) > 1e-6:
                            raise AssertionError(f"last_executed_grip ({last_executed_grip}) != cur_actions_5[4,6] ({cur_actions_5[4,6]})!")
                        if controller.refine_p5 or (controller.gripper_model is not None) or controller.gripper_dp_only:
                            assert bundle is not None
                            cur_actions_5, dt_p5 = controller.refine_at_p5(bundle, obs, executed_g4=float(last_executed_grip))
                            lat_p5_ms.append(dt_p5)
                        else:
                            cur_actions_5 = b1_actions_chunk[SUFFIX_LEN:HORIZON].copy()

                    assert cur_actions_5 is not None
                    slot_in_5 = p_in_chunk % SUFFIX_LEN
                    act_phys = cur_actions_5[slot_in_5]
                    if (not np.isfinite(act_phys).all()) or float(np.abs(act_phys[:6]).max()) > 1.0001 or (abs(float(act_phys[6])) != 1.0):
                        raise FloatingPointError(f"Invalid physical action at chain={ci}, subtask={si}, step={steps}: {act_phys}")
                    if tracker is not None and p_in_chunk >= 5 and b1_actions_chunk is not None:
                        tracker.record_p5_action_delta(act_phys[:6], b1_actions_chunk[p_in_chunk, :6])

                    prev_g_before_step = last_executed_grip
                    eef_before = np.asarray(obs["robot_obs"][:3], dtype=np.float64).copy()
                    step_cmd = act_phys.copy() if args.action_step_fp64 else act_phys.astype(np.float32)
                    obs, _, _, current_info = env.step(step_cmd)
                    eef_after = np.asarray(obs["robot_obs"][:3], dtype=np.float64)
                    eef_step_disp = float(np.linalg.norm(eef_after - eef_before))
                    _diag_src = controller._last_p0_diag if p_in_chunk < SUFFIX_LEN else controller._last_p5_diag
                    if _diag_src is not None:
                        _accum_motion_step(
                            controller.motion_diag_accum,
                            ("p0_exec" if p_in_chunk < SUFFIX_LEN else "p5_exec"),
                            _diag_src["b1_phys"][slot_in_5],
                            _diag_src["ode_phys_pre"][slot_in_5],
                            _diag_src["alpha_phys_pre"][slot_in_5],
                            act_phys[:6],
                            eef_step_disp,
                        )
                    pose_ring.append(_extract_obs_state7_fp64(obs, device))
                    sent_g = float(act_phys[6])
                    last_executed_grip = sent_g
                    controller.grip_stats_accum["n_exec_steps"] = controller.grip_stats_accum.get("n_exec_steps", 0) + 1
                    if sent_g > 0.0:
                        controller.grip_stats_accum["n_exec_open"] = controller.grip_stats_accum.get("n_exec_open", 0) + 1
                    else:
                        controller.grip_stats_accum["n_exec_close"] = controller.grip_stats_accum.get("n_exec_close", 0) + 1
                    cur_win_g.append(sent_g)
                    if steps == 0 and si > 0 and prev_g_before_step is not None:
                        controller.grip_stats_accum["n_exec_opp_subtask_switch"] = controller.grip_stats_accum.get("n_exec_opp_subtask_switch", 0) + 1
                        if abs(sent_g - prev_g_before_step) > 1e-6:
                            controller.grip_stats_accum["n_exec_flips_subtask_switch"] = controller.grip_stats_accum.get("n_exec_flips_subtask_switch", 0) + 1
                    elif p_in_chunk == 5 and prev_g_before_step is not None:
                        controller.grip_stats_accum["n_exec_opp_4to5"] = controller.grip_stats_accum.get("n_exec_opp_4to5", 0) + 1
                        if abs(sent_g - prev_g_before_step) > 1e-6:
                            controller.grip_stats_accum["n_exec_flips_4to5"] = controller.grip_stats_accum.get("n_exec_flips_4to5", 0) + 1
                    elif p_in_chunk == 0 and steps > 0 and prev_g_before_step is not None:
                        controller.grip_stats_accum["n_exec_opp_9to0"] = controller.grip_stats_accum.get("n_exec_opp_9to0", 0) + 1
                        if abs(sent_g - prev_g_before_step) > 1e-6:
                            controller.grip_stats_accum["n_exec_flips_9to0"] = controller.grip_stats_accum.get("n_exec_flips_9to0", 0) + 1
                    if b1_actions_chunk is not None and abs(sent_g - float(b1_actions_chunk[p_in_chunk, 6])) > 1e-6:
                        controller.grip_stats_accum["n_executed_slot_overrides"] = controller.grip_stats_accum.get("n_executed_slot_overrides", 0) + 1
                    if p_in_chunk == 4 and b1_actions_chunk is not None and abs(sent_g - float(b1_actions_chunk[4, 6])) > 1e-6:
                        controller.grip_stats_accum["n_g4_plan_exec_mismatch"] = controller.grip_stats_accum.get("n_g4_plan_exec_mismatch", 0) + 1
                    if p_in_chunk in (0, 5) and prev_g_before_step is not None and abs(sent_g - prev_g_before_step) > 1e-6:
                        controller.grip_stats_accum["n_executed_boundary_flips"] = controller.grip_stats_accum.get("n_executed_boundary_flips", 0) + 1
                    steps += 1
                    if args.save_fail_keyframes and steps == (eu.EP_LEN // 2):
                        kf_mid = (
                            np.asarray(obs["rgb_obs"]["rgb_static"], dtype=np.uint8).copy(),
                            np.asarray(obs["rgb_obs"]["rgb_gripper"], dtype=np.uint8).copy(),
                        )
                        kf_mid_step = steps
                    solved = bool(oracle.get_task_info_for_set(start_info, current_info, {task_name}))
                    if tracker is not None:
                        tracker.on_step(steps, act_phys, current_info, force_trace=(solved or steps == eu.EP_LEN))
                    if solved:
                        bundle = None
                        cur_actions_5 = None
                        break
                _flush_exec_grip_win()
                cur_win_phase = None

                tr_rec: Dict[str, Any] = {"subtask_idx": si, "task_name": task_name, "success": solved, "steps": steps}
                if start_contacts_s0 is not None:
                    tr_rec["start_contacts_s0"] = start_contacts_s0
                if tracker is not None:
                    tr_rec["physics"] = tracker.summarize(solved=solved)
                if (not solved) and args.save_fail_keyframes and kf_s0 is not None:
                    kf_end = (
                        np.asarray(obs["rgb_obs"]["rgb_static"], dtype=np.uint8).copy(),
                        np.asarray(obs["rgb_obs"]["rgb_gripper"], dtype=np.uint8).copy(),
                    )
                    strip_frames = [(f"c{ci} s=0", kf_s0[0], kf_s0[1])]
                    if kf_mid is not None:
                        strip_frames.append((f"s={kf_mid_step}", kf_mid[0], kf_mid[1]))
                    strip_frames.append((f"END s={steps}", kf_end[0], kf_end[1]))
                    tr_rec["fail_keyframe_jpg"] = _save_fail_keyframe_strip(args.output, args.run_id, ci, si, task_name, strip_frames)
                task_results.append(tr_rec)
                if solved:
                    completed += 1
                    per_task_successes[task_name] = per_task_successes.get(task_name, 0) + 1
                else:
                    break

            chain_records.append(
                {"chain_index": ci, "completed": completed, "tasks": list(seq["tasks"]), "task_results": task_results}
            )
            print(f"  [AF-v8 DET w{args.worker_id} {args.ode_grid} nsA={args.noise_scale_a:g}] chain {ci:4d}: {completed}/5", flush=True)
    finally:
        eu.disconnect_fresh_env(env)
        del env, oracle
        gc.collect()

    out_file = args.output / f"run_{args.run_id}_worker_{args.worker_id}.json"
    cfc.atomic_write_json(
        out_file,
        {
            "run_id": args.run_id,
            "worker_id": args.worker_id,
            "schema_version": SCHEMA_VERSION,
            "schema_sha256": SCHEMA_SHA256_V8,
            "sequences_sha256": seq_sha,
            "seed": base_seed,
            "model_meta": worker_model_meta,
            "config": worker_config_doc,
            "chains": chain_records,
            "per_task_attempts": per_task_attempts,
            "per_task_successes": per_task_successes,
            "lat_p0_ms": lat_p0_ms,
            "lat_plate_ms": lat_p5_ms,
            "gripper_stats": controller.grip_stats_accum,
            "soft_gate_stats": controller.soft_gate_accum,
            "motion_diag_raw": controller.motion_diag_accum,
        },
    )


def _run_coordinator(args: argparse.Namespace) -> None:
    if args.ode_solver == "mid1_euler" and args.ode_grid != "k4_front":
        raise ValueError(
            f"--ode-solver mid1_euler uses fixed eval times {list(MID1_EULER_EVAL_TIMES)} "
            f"and requires canonical --ode-grid k4_front, got {args.ode_grid!r}!"
        )
    if (not math.isfinite(float(args.res_alpha))) or (not math.isfinite(float(args.noise_scale_f))) or float(args.noise_scale_f) < 0.0 or (not math.isfinite(float(args.noise_scale_a))) or float(args.noise_scale_a) < 0.0:
        raise ValueError(
            f"Invalid res_alpha/noise_scale: res_alpha={args.res_alpha!r}, nsF={args.noise_scale_f!r}, nsA={args.noise_scale_a!r}!"
        )
    if (not math.isfinite(float(args.action_lambda))) or (not math.isfinite(float(args.antithetic_weight))) or float(args.antithetic_weight) < 0.0 or float(args.antithetic_weight) > 1.0:
        raise ValueError(f"Invalid action_lambda={args.action_lambda!r} / antithetic_weight={args.antithetic_weight!r}!")
    if int(args.antithetic_samples) == 1 and abs(float(args.antithetic_weight) - 0.5) > 1e-12:
        raise ValueError("Non-default --antithetic-weight requires --antithetic-samples 2!")
    if (not math.isfinite(float(args.grip_margin))) or (args.gripper_dp_margin is not None and ((not math.isfinite(float(args.gripper_dp_margin))) or float(args.gripper_dp_margin) < 0.0)) or (not math.isfinite(float(args.gripper_tau_g))) or float(args.gripper_tau_g) <= 0.0:
        raise ValueError("Invalid grip_margin / gripper_dp_margin / gripper_tau_g!")
    if args.output.exists() and (args.output / "SIM_SUMMARY.json").exists() and (not args.overwrite):
        raise FileExistsError(f"Output exists at {args.output / 'SIM_SUMMARY.json'} -- pass --overwrite")
    sequences = eu.load_calvin_sequences_json(args.sequences_json)
    if args.num_chains < 0 or args.num_chains > len(sequences):
        raise ValueError(f"Invalid --num-chains={args.num_chains} vs len={len(sequences)}")
    num_chains = len(sequences) if args.num_chains == 0 else int(args.num_chains)
    expected_seq_sha = eu.canonical_sequences_sha256(sequences[:num_chains])

    stats_info = c3.get_default_calvin_abc_stats(args.calvin_stats_path)
    ft_meta = cfc.verify_ft_export(
        args.planner_checkpoint,
        expected_stats_sha=stats_info["sha256"],
        expected_q01_eff=stats_info["q01_eff"],
        expected_q99_eff=stats_info["q99_eff"],
        expected_include_source_hz=True,
        allow_diagnostic_ckpt=False,
        verify_weights_sha=not fast_verify_enabled(),
    )

    args.output.mkdir(parents=True, exist_ok=True)
    allowed_gpus = eu.resolve_allowed_gpu_ids()
    num_workers = max(1, min(int(args.num_workers), num_chains, len(allowed_gpus)))
    run_id = uuid.uuid4().hex[:12]

    src_sha = compute_source_files_sha256_v8(SCRIPT_DIR)
    eval_src_sha = compute_eval_source_files_sha256_v8(SCRIPT_DIR)
    _g_src_p = REPO_ROOT / "actionsketch" / "gripper.py"
    gripper_src_sha = hashlib.sha256(_g_src_p.read_bytes()).hexdigest() if _g_src_p.is_file() else ""
    from actionsketch.ckpt_io import checkpoint_mmap_enabled, stage_ckpt_for_load

    checkpoint_paths = []
    if bool(args.planner_only):
        if args.gripper_checkpoint or bool(args.gripper_dp_only):
            raise ValueError("--planner-only forbids --gripper-checkpoint and --gripper-dp-only!")
        ck_hdr = {}
        g_schema_hdr = ""
        g_phase_hdr = "none"
        g_cfg_hdr = {}
        eff_dp_margin_hdr = 0.0
    else:
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required unless --planner-only is passed!")
        staged_af_hdr = stage_ckpt_for_load(args.checkpoint.resolve(strict=True))
        checkpoint_paths.append(staged_af_hdr)
        ck_hdr = torch.load(str(staged_af_hdr), mmap=checkpoint_mmap_enabled(staged_af_hdr), map_location="meta", weights_only=False)
        g_schema_hdr = "dp_only_dual_phase" if bool(args.gripper_dp_only) else ""
        g_phase_hdr = "p0_p5" if bool(args.gripper_dp_only) else "p5_only"
        g_cfg_hdr = {}
        eff_dp_margin_hdr = float(args.gripper_dp_margin) if args.gripper_dp_margin is not None else (0.5 if bool(args.gripper_dp_only) else 0.0)
        if bool(args.gripper_dp_only) and args.gripper_checkpoint:
            raise ValueError("Cannot pass both --gripper-dp-only and --gripper-checkpoint!")
        if bool(args.gripper_dp_only) and str(args.gripper_decode_mode) == "shift_late":
            raise ValueError("--gripper-dp-only with p0_p5 does not support shift_late!")
        if args.gripper_checkpoint:
            staged_g_hdr = stage_ckpt_for_load(Path(args.gripper_checkpoint).resolve(strict=True))
            checkpoint_paths.append(staged_g_hdr)
            g_hdr = torch.load(str(staged_g_hdr), mmap=checkpoint_mmap_enabled(staged_g_hdr), map_location="meta", weights_only=False)
            g_schema_hdr = str(g_hdr.get("gripper_schema_version", ""))
            if g_schema_hdr not in (GRIPPER_SCHEMA_VERSION, GRIPPER_SCHEMA_VERSION_V2, GRIPPER_SCHEMA_VERSION_V3):
                raise ValueError(f"unsupported gripper_schema_version={g_schema_hdr!r}")
            g_phase_hdr = "p0_p5" if g_schema_hdr in (GRIPPER_SCHEMA_VERSION_V2, GRIPPER_SCHEMA_VERSION_V3) else "p5_only"
            g_cfg_hdr = dict(g_hdr.get("cfg", {})) if isinstance(g_hdr.get("cfg"), dict) else {}
            eff_dp_margin_hdr = float(args.gripper_dp_margin) if args.gripper_dp_margin is not None else (0.5 if g_phase_hdr == "p0_p5" else 0.0)
            if g_phase_hdr == "p0_p5" and str(args.gripper_decode_mode) == "shift_late":
                raise ValueError("--gripper-decode-mode shift_late is unsupported for unanchored v2 dual-phase p=0!")
    cache_tag = hashlib.sha256(
        json.dumps(
            {
                "schema": SCHEMA_SHA256_V8,
                "src": src_sha,
                "eval_src": eval_src_sha,
                "planner_only": bool(args.planner_only),
                "planner_sha": str(ft_meta.get("model_safetensors_sha256", "")),
                "gripper_src": gripper_src_sha,
                "cfg": ck_hdr.get("cfg", {}),
                "grid": args.ode_grid,
                "solver": str(args.ode_solver),
                "noise_scale_f": float(args.noise_scale_f),
                "has_action_lambda_override": bool(float(args.action_lambda) >= 0.0),
                "antithetic_samples": int(args.antithetic_samples),
                "compile": (not bool(args.no_compile_ode)),
                "compile_dino": (not bool(args.no_compile_dino)),
                "compile_planner": (not bool(args.no_compile_planner)),
                "action_step_fp64": bool(args.action_step_fp64),
                "stale_vision": bool(args.stale_vision),
                "freeze_future_ode": bool(args.freeze_future_ode),
                "disable_action_live_kv": bool(args.disable_action_live_kv),
                "disable_action_future_read": bool(args.disable_action_future_read),
                "refine_p0": bool(args.refine_p0),
                "refine_p5": bool(args.refine_p5),
                "gripper_dp_only": bool(args.gripper_dp_only),
                "gripper_schema_version": g_schema_hdr,
                "gripper_phase_mode": g_phase_hdr,
                "gripper_cfg": g_cfg_hdr,
                "math_sdpa_eval": bool(args.math_sdpa_eval),
                "torch": str(torch.__version__),
                "cuda": str(torch.version.cuda),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]

    digests = {}
    if num_workers > 1 and fast_verify_enabled():
        for path in checkpoint_paths:
            identity = _checkpoint_identity(path)
            digests[identity] = cfc.sha256_file(path)
            if _checkpoint_identity(path) != identity:
                raise RuntimeError(f"Checkpoint changed during evaluation setup: {path}")
    eu.install_sigterm_exit_handler()
    procs = []
    try:
        for wid in range(num_workers):
            gpu = allowed_gpus[wid]
            egl_gpu = eu.resolve_egl_device_id(str(gpu), wid)
            safe_gpu = "".join(ch if (ch.isalnum() or ch in "_.-") else "_" for ch in str(gpu))
            env = os.environ.copy()
            env.pop("DISPLAY", None)
            env.pop("WAYLAND_DISPLAY", None)
            env.update(
                AF_EVAL_FILE_DIGESTS=json.dumps(digests),
                AF_EVAL_WORKER_ID=f"{cache_tag}_g{safe_gpu}_w{wid}",
                TRITON_CACHE_DIR=f"/tmp/triton_v8_eval_{cache_tag}_g{safe_gpu}_w{wid}",
                TORCHINDUCTOR_CACHE_DIR=f"/tmp/inductor_v8_eval_{cache_tag}_g{safe_gpu}_w{wid}",
                TMPDIR="/tmp",
                CUDA_VISIBLE_DEVICES=str(gpu),
                CUDA_DEVICE_ORDER="PCI_BUS_ID",
                CUBLAS_WORKSPACE_CONFIG=":4096:8",
                NVIDIA_TF32_OVERRIDE="0",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                PYTHONHASHSEED="0",
                LD_LIBRARY_PATH=(str(args.egl_dispatch_dir) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")) if args.egl_dispatch_dir else env.get("LD_LIBRARY_PATH", ""),
                TORCHINDUCTOR_COMPILE_THREADS="1",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
            )
            eu.apply_egl_worker_env(env, str(egl_gpu))
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--worker", "--worker-id", str(wid), "--run-id", run_id, "--num-workers", str(num_workers),
                "--ode-grid", args.ode_grid,
                "--ode-solver", str(args.ode_solver),
                "--antithetic-samples", str(int(args.antithetic_samples)),
                "--antithetic-weight", str(float(args.antithetic_weight)),
                "--action-lambda", str(float(args.action_lambda)),
                "--res-alpha", str(args.res_alpha),
                "--res-alpha-p0", str(args.res_alpha_p0),
                "--res-alpha-p5", str(args.res_alpha_p5),
                "--noise-scale-f", str(args.noise_scale_f),
                "--noise-scale-a", str(args.noise_scale_a),
                "--noise-scale-a-p0", str(args.noise_scale_a_p0),
                "--noise-scale-a-p5", str(args.noise_scale_a_p5),
                "--soft-gate-mode", str(args.soft_gate_mode),
                "--soft-gate-lambda", str(args.soft_gate_lambda),
                "--soft-gate-d-lo", str(args.soft_gate_d_lo),
                "--soft-gate-d-hi", str(args.soft_gate_d_hi),
                "--soft-gate-h-lo", str(args.soft_gate_h_lo),
                "--soft-gate-h-hi", str(args.soft_gate_h_hi),
                "--refine-p0", str(int(args.refine_p0)),
                "--refine-p5", str(int(args.refine_p5)),
                "--grip-margin", str(args.grip_margin),
                "--gripper-decode-mode", str(args.gripper_decode_mode),
                "--gripper-dp-margin", str(eff_dp_margin_hdr),
                "--gripper-tau-g", str(args.gripper_tau_g),
                "--num-chains", str(num_chains),
                "--seed", str(args.seed),
                "--sequences-json", str(args.sequences_json),
                "--planner-checkpoint", str(args.planner_checkpoint),
                "--dino-dir", str(args.dino_dir),
                "--magvit-dir", str(args.magvit_dir),
                "--tokenizer-dir", str(args.tokenizer_dir),
                "--calvin-stats-path", str(args.calvin_stats_path),
                "--holdout-json-path", str(args.holdout_json_path),
                "--calvin-env-dir", str(args.calvin_env_dir),
                "--calvin-models-dir", str(args.calvin_models_dir),
                "--calvin-data-dir", str(args.calvin_data_dir),
                "--output", str(args.output),
            ]
            if bool(args.planner_only):
                cmd.append("--planner-only")
            else:
                cmd += ["--checkpoint", str(args.checkpoint.resolve())]
            if args.ttok_path:
                cmd += ["--ttok-path", str(args.ttok_path)]
            if args.gripper_checkpoint:
                cmd += ["--gripper-checkpoint", str(Path(args.gripper_checkpoint).resolve())]
            if args.gripper_dp_only:
                cmd.append("--gripper-dp-only")
            if args.gripper_no_ema:
                cmd.append("--gripper-no-ema")
            if args.allow_cross_af_gripper:
                cmd.append("--allow-cross-af-gripper")
            if not args.math_sdpa_eval:
                cmd.append("--allow-fast-sdpa")
            if args.stale_vision:
                cmd.append("--stale-vision")
            if args.freeze_future_ode:
                cmd.append("--freeze-future-ode")
            if args.disable_action_live_kv:
                cmd.append("--disable-action-live-kv")
            if args.disable_action_future_read:
                cmd.append("--disable-action-future-read")
            if args.no_use_ema:
                cmd.append("--no-use-ema")
            if not args.no_compile_ode:
                cmd.append("--compile-ode")
            if not args.no_compile_dino:
                cmd.append("--compile-dino")
            if not args.no_compile_planner:
                cmd.append("--compile-planner")
            if not args.action_step_fp64:
                cmd.append("--action-step-fp32")
            if args.p0_zero_noise:
                cmd.append("--p0-zero-noise")
            if not args.record_physics:
                cmd.append("--no-record-physics")
            if not args.save_fail_keyframes:
                cmd.append("--no-save-fail-keyframes")
            log_f = (args.output / f"run_{run_id}_worker_{wid}.log").open("w", encoding="utf-8")
            procs.append(
                (
                    wid,
                    subprocess.Popen(
                        cmd,
                        env=env,
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                    ),
                    log_f,
                )
            )

        failed = eu.monitor_worker_procs(procs)
    finally:
        eu.terminate_worker_procs(procs)
    if failed:
        raise RuntimeError(f"AF-v8 eval workers failed: {failed}")

    all_recs: List[Dict[str, Any]] = []
    seen_ids = set()
    p0_ms, pl_ms = [], []
    t_att: Dict[str, int] = {}
    t_suc: Dict[str, int] = {}
    g_stats_tot: Dict[str, int] = {}
    sg_tot: Dict[str, float] = {}
    md_tot: Dict[str, Dict[str, Any]] = _init_motion_diag_accum()
    model_meta = None
    worker_cfg = None
    for wid in range(num_workers):
        doc = json.loads((args.output / f"run_{run_id}_worker_{wid}.json").read_text(encoding="utf-8"))
        if doc.get("run_id") != run_id or doc.get("sequences_sha256") != expected_seq_sha:
            raise ValueError(f"Worker {wid} run_id/seq_sha mismatch!")
        if model_meta is None:
            model_meta = doc["model_meta"]
            worker_cfg = doc["config"]
        elif doc["model_meta"] != model_meta or doc["config"] != worker_cfg:
            raise ValueError(f"Worker {wid} model_meta/config mismatch vs worker 0!")
        for c in doc["chains"]:
            ci = int(c["chain_index"])
            if ci in seen_ids:
                raise ValueError(f"Duplicate chain_index={ci}!")
            seen_ids.add(ci)
            all_recs.append(c)
        p0_ms.extend(doc["lat_p0_ms"])
        pl_ms.extend(doc["lat_plate_ms"])
        for gk, gv in doc.get("gripper_stats", {}).items():
            g_stats_tot[gk] = g_stats_tot.get(gk, 0) + int(gv)
        for sk, sv in doc.get("soft_gate_stats", {}).items():
            sg_tot[sk] = sg_tot.get(sk, 0.0) + float(sv)
        w_md = doc.get("motion_diag_raw")
        if isinstance(w_md, dict):
            for bk in ("p0_exec", "p0_unexec_tail", "p5_exec"):
                wb = w_md.get(bk)
                if not isinstance(wb, dict):
                    continue
                tb = md_tot[bk]
                tb["n_steps"] += int(wb.get("n_steps", 0))
                tb["eef_disp_sum"] += float(wb.get("eef_disp_sum", 0.0))
                for fk in ("sum_delta_sent_6", "sum_delta_ode_6", "sum_delta_alpha_6", "sum_shrink_sent_6", "sum_abs_b1_6", "sum_abs_sent_6"):
                    arr = wb.get(fk)
                    if isinstance(arr, list) and len(arr) == MOTION_DIM:
                        for d in range(MOTION_DIM):
                            tb[fk][d] += float(arr[d])
                for ik in ("n_sign_rev_6", "n_clamp_sat_6"):
                    arr = wb.get(ik)
                    if isinstance(arr, list) and len(arr) == MOTION_DIM:
                        for d in range(MOTION_DIM):
                            tb[ik][d] += int(arr[d])
        for k, v in doc["per_task_attempts"].items():
            t_att[k] = t_att.get(k, 0) + int(v)
        for k, v in doc["per_task_successes"].items():
            t_suc[k] = t_suc.get(k, 0) + int(v)
    assert len(all_recs) == num_chains and seen_ids == set(range(num_chains))
    all_recs.sort(key=lambda r: int(r["chain_index"]))
    comp = [int(r["completed"]) for r in all_recs]
    avg_len = float(np.mean(comp))
    sr = {f"SR{k}": round(float(np.mean([c >= k for c in comp])) * 100.0, 2) for k in range(1, 6)}

    paired: Dict[str, Any] = {}
    for ref_p in args.compare_to:
        ref_resolved = Path(ref_p).resolve(strict=True)
        aligned_ref, ref_run_id = eu.load_strict_ref_records(ref_resolved, all_recs, expected_seq_sha)
        boot = eu.paired_bootstrap_ci(comp, aligned_ref, n_boot=10_000, seed=20261211)
        boot["ref_dir"] = str(ref_resolved)
        boot["ref_avg_len"] = round(float(np.mean(aligned_ref)), 4)
        paired[f"{ref_resolved.name}__{ref_run_id[:8]}"] = boot

    sg_summary: Optional[Dict[str, Any]] = None
    if sg_tot:
        sg_summary = {}
        for ph in ("p0", "p5"):
            n_ph = sg_tot.get(f"n_{ph}", 0.0)
            if n_ph > 0.0:
                n_sc = max(1.0, sg_tot.get(f"n_{ph}_outer_sc", 0.0))
                b_raw = sg_tot.get(f"sum_{ph}_b_raw", 0.0) / n_sc
                b_clip = sg_tot.get(f"sum_{ph}_b_clip", 0.0) / n_sc
                sg_summary[ph] = {
                    "n_windows": int(round(n_ph)),
                    "outer_chunk_rate": round(sg_tot.get(f"n_{ph}_outer", 0.0) / n_ph, 4),
                    "clip_chunk_rate": round(sg_tot.get(f"n_{ph}_clip", 0.0) / n_ph, 4),
                    "affine_tail_rate": round(sg_tot.get(f"n_{ph}_aff_tail", 0.0) / n_ph, 4),
                    "trigger_rate": round(sg_tot.get(f"n_{ph}_trig", 0.0) / n_ph, 4),
                    "mean_gate_mult": round(sg_tot.get(f"sum_{ph}_mult", n_ph) / n_ph, 6),
                    "mean_h_mot": round(sg_tot.get(f"sum_{ph}_h", 0.0) / n_ph, 5),
                    "outer_B_raw": round(b_raw, 6),
                    "outer_B_clip": round(b_clip, 6),
                    "outer_B_total": round(b_raw + b_clip, 6),
                }

    motion_diag_summary: Dict[str, Any] = {}
    for bk in ("p0_exec", "p0_unexec_tail", "p5_exec"):
        tb = md_tot[bk]
        ns = int(tb["n_steps"])
        den = float(max(1, ns))
        motion_diag_summary[bk] = {
            "n_steps": ns,
            "total_eef_disp_m": round(float(tb["eef_disp_sum"]), 6),
            "mean_eef_disp_m": round(float(tb["eef_disp_sum"]) / den, 6) if ns > 0 else 0.0,
            "mean_signed_delta_sent_6": [round(float(x) / den, 6) for x in tb["sum_delta_sent_6"]] if ns > 0 else [0.0] * MOTION_DIM,
            "mean_signed_delta_ode_6": [round(float(x) / den, 6) for x in tb["sum_delta_ode_6"]] if ns > 0 else [0.0] * MOTION_DIM,
            "mean_signed_delta_alpha_6": [round(float(x) / den, 6) for x in tb["sum_delta_alpha_6"]] if ns > 0 else [0.0] * MOTION_DIM,
            "mean_shrinkage_sent_6": [round(float(x) / den, 6) for x in tb["sum_shrink_sent_6"]] if ns > 0 else [0.0] * MOTION_DIM,
            "mean_abs_b1_6": [round(float(x) / den, 6) for x in tb["sum_abs_b1_6"]] if ns > 0 else [0.0] * MOTION_DIM,
            "mean_abs_sent_6": [round(float(x) / den, 6) for x in tb["sum_abs_sent_6"]] if ns > 0 else [0.0] * MOTION_DIM,
            "sign_reversal_count_6": [int(x) for x in tb["n_sign_rev_6"]],
            "clamp_saturation_count_6": [int(x) for x in tb["n_clamp_sat_6"]],
        }

    phys_summary = eu.aggregate_physics_summary(all_recs) if args.record_physics else None
    summary = {
        "run_id": run_id,
        "schema_version": SCHEMA_VERSION,
        "schema_sha256": SCHEMA_SHA256_V8,
        "source_files_sha256": src_sha,
        "eval_source_files_sha256": eval_src_sha,
        "gripper_source_sha256": gripper_src_sha,
        "sequences_sha256": expected_seq_sha,
        "seed": int(args.seed),
        "seed_derivation_version": "bijective63_v2",
        "model_meta": model_meta,
        "eval_config": dict(worker_cfg) if isinstance(worker_cfg, dict) else {
            "ode_grid": args.ode_grid,
            "ode_solver": str(args.ode_solver),
            "res_alpha": float(args.res_alpha),
            "noise_scale_f": args.noise_scale_f,
            "noise_scale_a": args.noise_scale_a,
            "stale_vision": bool(args.stale_vision),
            "freeze_future_ode": bool(args.freeze_future_ode),
            "disable_action_live_kv": bool(args.disable_action_live_kv),
            "disable_action_future_read": bool(args.disable_action_future_read),
            "grip_margin": float(args.grip_margin),
            "use_ema": (not bool(args.no_use_ema)),
            "compile_ode": (not bool(args.no_compile_ode)),
            "num_chains": num_chains,
            "num_workers": num_workers,
        },
        "avg_len": round(avg_len, 4),
        "total_completed": sum(comp),
        "sr": sr,
        "per_task_attempts": dict(sorted(t_att.items())),
        "per_task_successes": dict(sorted(t_suc.items())),
        "per_task_sr": {k: round(float(t_suc.get(k, 0)) / float(max(1, v)), 4) for k, v in sorted(t_att.items())},
        "latency_p0_ms": (eu.percentile_summary(p0_ms) if p0_ms else {"count": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}),
        "latency_plate_ms": (eu.percentile_summary(pl_ms) if pl_ms else {"count": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}),
        "gripper_stats": {
            **g_stats_tot,
            "decoder_active": bool(g_stats_tot.get("n_windows", 0) > 0),
        },
        "soft_gate_stats": sg_summary,
        "motion_diagnostics": motion_diag_summary,
        "physics_summary": phys_summary,
        "paired_bootstrap_vs_refs": paired,
    }
    cfc.atomic_write_json(args.output / "SIM_SUMMARY.json", summary)
    wb_dir_env = os.environ.get("SWANLAB_LOG_DIR", "").strip()
    wb_eval = OptionalWandbLogger(
        enabled=True,
        project="ActionSketch",
        run_name=f"eval_{args.output.name}",
        group="eval_calvin",
        config=summary.get("eval_config") if isinstance(summary.get("eval_config"), dict) else {},
        save_dir=Path(wb_dir_env) if wb_dir_env else (args.output / "swanlog"),
    )
    try:
        wb_metrics: Dict[str, Any] = {
            "eval/avg_len": float(summary["avg_len"]),
            "eval/total_completed": int(summary["total_completed"]),
            "eval/num_chains": int(num_chains),
            "eval/seed": int(args.seed),
            "eval/latency_p0_p50_ms": float(summary["latency_p0_ms"]["p50"]),
            "eval/latency_plate_p50_ms": float(summary["latency_plate_ms"]["p50"]),
            "eval/latency_plate_p95_ms": float(summary["latency_plate_ms"]["p95"]),
        }
        for sr_k, sr_v in (summary.get("sr") or {}).items():
            if isinstance(sr_v, (int, float)):
                wb_metrics[f"eval/sr_{sr_k}"] = float(sr_v)
        for tk, tv in (summary.get("per_task_sr") or {}).items():
            if isinstance(tv, (int, float)):
                wb_metrics[f"eval_task/{tk}"] = float(tv)
        if isinstance(summary.get("gripper_stats"), dict):
            for gk, gv in summary["gripper_stats"].items():
                if isinstance(gv, (int, float)):
                    wb_metrics[f"eval_gripper/{gk}"] = float(gv)
        wb_eval.log(wb_metrics, step=0)
    finally:
        wb_eval.finish()
    print(
        f"[AF-v8 DET Eval DONE] grid={args.ode_grid} nsA={args.noise_scale_a:g} nsF={args.noise_scale_f:g} "
        f"| AvgLen={avg_len:.4f} ({sum(comp)}/{5*num_chains}) | {sr} "
        f"| p5_p50={summary['latency_plate_ms']['p50']:.2f}ms p5_p95={summary['latency_plate_ms']['p95']:.2f}ms",
        flush=True,
    )
    if paired:
        print(f"  Paired Bootstrap: {json.dumps(paired)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--planner-only", action="store_true")
    ap.add_argument("--ttok-path", type=str, default="")
    ap.add_argument("--ode-grid", type=str, default="k4_front", choices=tuple(ODE_GRIDS_V8.keys()))
    ap.add_argument("--ode-solver", type=str, default="euler", choices=("euler", "mid1_euler"))
    ap.add_argument("--antithetic-samples", type=int, default=1, choices=(1, 2))
    ap.add_argument("--antithetic-weight", type=float, default=0.5)
    ap.add_argument("--action-lambda", type=float, default=-1.0)
    ap.add_argument("--res-alpha", type=float, default=1.0)
    ap.add_argument("--res-alpha-p0", type=float, default=0.35)
    ap.add_argument("--res-alpha-p5", type=float, default=-1.0)
    ap.add_argument("--noise-scale-f", type=float, default=1.0)
    ap.add_argument("--noise-scale-a", type=float, default=1.0)
    ap.add_argument("--noise-scale-a-p0", type=float, default=-1.0)
    ap.add_argument("--noise-scale-a-p5", type=float, default=-1.0)
    ap.add_argument("--soft-gate-mode", type=str, default="off", choices=("off", "dual_trigger_outer_prot"))
    ap.add_argument("--soft-gate-lambda", type=float, default=0.15)
    ap.add_argument("--soft-gate-d-lo", type=float, default=0.5)
    ap.add_argument("--soft-gate-d-hi", type=float, default=1.0)
    ap.add_argument("--soft-gate-h-lo", type=float, default=0.52)
    ap.add_argument("--soft-gate-h-hi", type=float, default=0.64)
    ap.add_argument("--p0-zero-noise", action="store_true")
    ap.add_argument("--refine-p0", type=int, default=1, choices=(0, 1))
    ap.add_argument("--refine-p5", type=int, default=1, choices=(0, 1))
    ap.add_argument("--stale-vision", action="store_true")
    ap.add_argument("--freeze-future-ode", action="store_true")
    ap.add_argument("--disable-action-live-kv", action="store_true")
    ap.add_argument("--disable-action-future-read", action="store_true")
    ap.add_argument("--grip-margin", type=float, default=1.0)
    ap.add_argument("--gripper-checkpoint", type=str, default="")
    ap.add_argument("--gripper-dp-only", action="store_true")
    ap.add_argument("--gripper-decode-mode", type=str, default="dp", choices=("dp", "raw", "shift_early", "shift_late"))
    ap.add_argument("--gripper-dp-margin", type=float, default=None)
    ap.add_argument("--gripper-tau-g", type=float, default=4.0)
    ap.add_argument("--gripper-no-ema", action="store_true")
    ap.add_argument("--allow-cross-af-gripper", action="store_true")
    ap.add_argument("--math-sdpa-eval", dest="math_sdpa_eval", action="store_true", default=True)
    ap.add_argument("--allow-fast-sdpa", dest="math_sdpa_eval", action="store_false")
    ap.add_argument("--no-use-ema", action="store_true")
    ap.add_argument("--no-compile-ode", dest="no_compile_ode", action="store_true", default=True)
    ap.add_argument("--compile-ode", dest="no_compile_ode", action="store_false")
    ap.add_argument("--no-compile-dino", dest="no_compile_dino", action="store_true", default=True)
    ap.add_argument("--compile-dino", dest="no_compile_dino", action="store_false")
    ap.add_argument("--no-compile-planner", dest="no_compile_planner", action="store_true", default=True)
    ap.add_argument("--compile-planner", dest="no_compile_planner", action="store_false")
    ap.add_argument("--action-step-fp64", dest="action_step_fp64", action="store_true", default=True)
    ap.add_argument("--action-step-fp32", dest="action_step_fp64", action="store_false")
    ap.add_argument("--record-physics", dest="record_physics", action="store_true", default=True)
    ap.add_argument("--no-record-physics", dest="record_physics", action="store_false")
    ap.add_argument("--save-fail-keyframes", dest="save_fail_keyframes", action="store_true", default=True)
    ap.add_argument("--no-save-fail-keyframes", dest="save_fail_keyframes", action="store_false")
    ap.add_argument("--num-chains", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=202606)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--sequences-json", type=Path, default=DEFAULT_OFF1000_SEQ)
    ap.add_argument("--planner-checkpoint", type=Path, default=ff.DEFAULT_V1_EP2_CKPT)
    ap.add_argument("--dino-dir", type=Path, default=ff.DEFAULT_DINOV3_DIR)
    ap.add_argument("--magvit-dir", type=Path, default=eu.DEFAULT_MAGVIT_DIR)
    ap.add_argument("--tokenizer-dir", type=Path, default=eu.DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--calvin-stats-path", type=Path, default=c3.DEFAULT_CALVIN_STATS_PATH)
    ap.add_argument("--holdout-json-path", type=str, default=("" if c3.DEFAULT_HOLDOUT_JSON_PATH is None else str(c3.DEFAULT_HOLDOUT_JSON_PATH)))
    ap.add_argument("--calvin-env-dir", type=Path, default=eu.DEFAULT_CALVIN_ENV_DIR)
    ap.add_argument("--calvin-models-dir", type=Path, default=eu.DEFAULT_CALVIN_MODELS_DIR)
    ap.add_argument("--calvin-data-dir", type=Path, default=eu.DEFAULT_CALVIN_DATA_DIR)
    ap.add_argument("--egl-dispatch-dir", type=str, default=eu.DEFAULT_EGL_DISPATCH)
    ap.add_argument("--compare-to", type=str, nargs="*", default=[])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--run-id", type=str, default="local")
    args = ap.parse_args()
    if args.worker:
        _run_worker(args)
    else:
        _run_coordinator(args)


if __name__ == "__main__":
    main()
