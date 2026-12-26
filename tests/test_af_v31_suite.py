from __future__ import annotations

from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from actionsketch.frontends import ACTION_SLICE
from actionsketch.gripper import (
    AFv8GripperConfig,
    AFv8GripperRefiner,
    GripperDualPhaseLossWrapper,
    af_ode_contract_v2_matches,
    build_af_ode_contract_v3_online_for_gripper,
    compute_ell_g_prior_from_p_open_fp64,
    decode_grip_exec5_unanchored_fp64,
    validate_af_ckpt_for_dual_phase_p0,
    validate_af_ckpt_for_paired_p5,
)
from actionsketch.losses import (
    augment_pair_synced_images_v8,
    augment_triple_synced_images_v8,
    compute_v8_paired_bridge_loss,
)
from actionsketch.model import AFv8Config, AFv8PairedBridgeFlowModel
from actionsketch.schema import (
    ACTION_BINS,
    ACTION_DIM,
    DINO_FEAT_DIM,
    DINO_TOTAL_TOKENS,
    GLOBAL_S_A_UNCLIPPED_FULL,
    HORIZON,
    LLADA_WTE_DIM,
    MOTION_DIM,
    ODE_GRIDS_V8,
    SIGMA_A_CALVIN,
    STATE_COND_DIM,
    SUFFIX_LEN,
    build_1d_pe_fixed_period_fp32,
    build_1d_pe_fp32,
    build_batched_shifted_2d_pe_fp32,
    compute_soft_grip_from_p_open,
    decode_b1_from_action_logits_fp64,
    decode_calvin_action_v8_fp64,
    encode_state19_fp64_to_fp32,
)
from actionsketch.ttok import warp_dino_grid_subpatch_fp32
from scripts.eval_calvin import AFv8CALVINController, _extract_obs_state7_fp64
from scripts.train_gripper import (
    _vectorized_crop_pad_f32,
    evaluate_dual_phase_holdout_u3_online,
    measure_clean_af_mae_u3_online,
    online_frozen_af_dual_phase_step,
    validate_u3_online_noise_scale_a,
)
from scripts.run_pipeline import (
    _p0p5_cfg_matches_ode,
    _planner_run_matches_normative_contract,
    build_stage3_core_portfolio,
)


def _make_small_af(seed: int = 123, **overrides: Any) -> AFv8PairedBridgeFlowModel:
    torch.manual_seed(seed)
    kw: Dict[str, Any] = dict(
        d_future=DINO_FEAT_DIM,
        d_action=64,
        d_attn=64,
        num_heads=4,
        head_dim=16,
        num_layers=2,
        ffn_future=128,
        ffn_action=128,
        sigma_a=SIGMA_A_CALVIN,
        sigma_f=0.25,
        route_mode="route1_ttok",
        action_lambda_cond=True,
        action_lambda_emb_mode="bell_log2",
        future_lambda_cond=True,
        state_cond_dim=STATE_COND_DIM,
        use_future_intent_kv=True,
        single_tau_cond=True,
        dual_horizon_10_5=True,
        use_grip_uncertainty_2d=True,
    )
    kw.update(overrides)
    return AFv8PairedBridgeFlowModel(AFv8Config(**kw)).eval()


def _make_small_g(seed: int = 456, **overrides: Any) -> AFv8GripperRefiner:
    torch.manual_seed(seed)
    kw: Dict[str, Any] = dict(
        d_model=64,
        num_heads=4,
        head_dim=16,
        num_layers=1,
        ffn_dim=128,
        dropout=0.0,
        vis_drop=0.0,
        lang_drop=0.0,
        static_view_drop=0.30,
        use_phase_bit=True,
        use_proprio_width=False,
        dual_horizon_10_5=True,
    )
    kw.update(overrides)
    return AFv8GripperRefiner(AFv8GripperConfig(**kw)).eval()


def _activate_heads(af: AFv8PairedBridgeFlowModel, g: Optional[AFv8GripperRefiner] = None, seed: int = 789) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        af.future_head.weight.copy_(0.05 * torch.randn(af.future_head.weight.shape, generator=gen))
        af.action_head.weight.copy_(0.05 * torch.randn(af.action_head.weight.shape, generator=gen))
        if af.a_grip_plan_proj is not None:
            af.a_grip_plan_proj.weight.copy_(0.05 * torch.randn(af.a_grip_plan_proj.weight.shape, generator=gen))
        if af.f_lambda_gain is not None:
            af.f_lambda_gain.copy_(0.05 * torch.randn(af.f_lambda_gain.shape, generator=gen))
        for p in (af.f_adaln_proj.weight, af.a_adaln_proj.weight):
            p.copy_(0.05 * torch.randn(p.shape, generator=gen))
        if g is not None:
            g.head.weight.copy_(0.05 * torch.randn(g.head.weight.shape, generator=gen))


def _make_synth_inputs(B: int = 2, S_lang: int = 8, seed: int = 11) -> Dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    st7_0 = torch.randn((B, 7), dtype=torch.float64, generator=gen) * 0.2
    st7_0[:, 6] = 0.04
    st7_p5 = st7_0 + torch.randn((B, 7), dtype=torch.float64, generator=gen) * 0.01
    st7_p5[:, 6] = 0.05
    st7_5 = st7_0 + torch.randn((B, 7), dtype=torch.float64, generator=gen) * 0.01
    st7_5[:, 6] = 0.03
    v7 = torch.ones((B, 7), dtype=torch.bool)
    has_p5 = torch.ones((B,), dtype=torch.bool)
    st19_0 = encode_state19_fp64_to_fp32(
        state7_cur=st7_0, state7_cur_valid=v7, state7_prev5=st7_p5, state7_prev5_valid=v7, has_prev5=has_p5
    )
    st19_5 = encode_state19_fp64_to_fp32(
        state7_cur=st7_5, state7_cur_valid=v7, state7_prev5=st7_0, state7_prev5_valid=v7, has_prev5=None
    )
    p_open_10 = torch.rand((B, HORIZON), dtype=torch.float32, generator=gen).clamp(0.05, 0.95)
    g_d_10 = torch.where(p_open_10 >= 0.5, torch.ones_like(p_open_10), -torch.ones_like(p_open_10))
    g_star_10 = torch.where(torch.rand((B, HORIZON), generator=gen) >= 0.5, torch.ones((B, HORIZON)), -torch.ones((B, HORIZON)))
    return {
        "Z_0": torch.randn((B, DINO_TOTAL_TOKENS, DINO_FEAT_DIM), generator=gen),
        "Z_5": torch.randn((B, DINO_TOTAL_TOKENS, DINO_FEAT_DIM), generator=gen),
        "Z_10": torch.randn((B, DINO_TOTAL_TOKENS, DINO_FEAT_DIM), generator=gen),
        "F_0": torch.randn((B, DINO_TOTAL_TOKENS, DINO_FEAT_DIM), generator=gen),
        "A_D_10": torch.randn((B, HORIZON, MOTION_DIM), generator=gen) * 0.5,
        "A_tgt_0": torch.randn((B, SUFFIX_LEN, MOTION_DIM), generator=gen) * 0.5,
        "A_tgt_5": torch.randn((B, SUFFIX_LEN, MOTION_DIM), generator=gen) * 0.5,
        "p_open_10": p_open_10,
        "g_D_10": g_d_10,
        "g_star_10": g_star_10,
        "state7_t0_f64": st7_0,
        "state7_t0_valid": v7,
        "state7_t0_prev5_f64": st7_p5,
        "state7_t0_prev5_valid": v7,
        "has_t0_prev5": has_p5,
        "state7_t5_f64": st7_5,
        "state7_t5_valid": v7,
        "state_p0": st19_0,
        "state_p5": st19_5,
        "wte": torch.randn((B, S_lang, LLADA_WTE_DIM), generator=gen) * 0.1,
        "instr_valid": torch.ones((B, S_lang), dtype=torch.bool),
        "zeros_b": torch.zeros((B,), dtype=torch.float32),
    }


def _make_mock_obs(seed: int = 1, pose7: Optional[np.ndarray] = None) -> Dict[str, Any]:
    rng = np.random.RandomState(seed)
    ro = np.zeros((15,), dtype=np.float64)
    if pose7 is not None:
        ro[:7] = pose7
    else:
        ro[:6] = rng.randn(6) * 0.15
        ro[6] = 0.04
    return {
        "rgb_obs": {
            "rgb_static": rng.randint(0, 255, size=(64, 64, 3), dtype=np.uint8),
            "rgb_gripper": rng.randint(0, 255, size=(64, 64, 3), dtype=np.uint8),
        },
        "robot_obs": ro,
    }


class _MockPlanner(nn.Module):
    def __init__(self, wte: torch.Tensor, instr_valid: torch.Tensor, la_logits: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self._wte = wte
        self._iv = instr_valid
        d_m = 16
        self.centers_16_f64 = torch.linspace(-1.0 + 1.0 / 16.0, 1.0 - 1.0 / 16.0, 16, dtype=torch.float64)
        self.w_f = torch.zeros((8, d_m), dtype=torch.float32)
        self.w_a = torch.zeros((ACTION_BINS, d_m), dtype=torch.float32)
        self._la_override = la_logits
        inner_cfg = type("_C", (), {"input_emb_norm": False, "d_model": d_m})()
        tr = type(
            "_T",
            (),
            {
                "wte": lambda _s, ids: torch.zeros((ids.shape[0], ids.shape[1], d_m), dtype=torch.float32),
                "blocks": [],
                "ln_f": lambda _s, x: x,
            },
        )()
        inner = type("_Inner", (), {"config": inner_cfg, "transformer": tr})()
        self.model = type("_Outer", (), {"model": inner})()

    def embed_pure_instruction_wte(self, _text_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._wte, self._iv


class _MockDino:
    def __init__(self, feat_scale: float = 0.1) -> None:
        self.feat_scale = feat_scale

    def encode_l12_batch(self, imgs: torch.Tensor) -> torch.Tensor:
        means = imgs.mean(dim=(1, 2, 3), keepdim=False)
        out = torch.zeros((imgs.shape[0], 196, DINO_FEAT_DIM), device=imgs.device, dtype=torch.float32)
        for i in range(imgs.shape[0]):
            g = torch.Generator(device="cpu").manual_seed(int(round(float(means[i].item()) * 100000.0)) + 17 * i + 1)
            out[i] = torch.randn((196, DINO_FEAT_DIM), generator=g).to(imgs.device) * self.feat_scale
        return out


class _MockTtok(nn.Module):
    def __init__(self, f0: torch.Tensor) -> None:
        super().__init__()
        self.E_tok = torch.randn((8, 32), dtype=torch.float32)
        self._f0 = f0

    def lift_from_u(self, u: torch.Tensor) -> torch.Tensor:
        return self._f0[: u.shape[0]].to(u.device)


def _ensure_mock_mmadavla_imports() -> None:
    try:
        from mmadavla.data.utils import image_transform
        from mmadavla.image_layout import merge_multiview_rgb
        _ = (image_transform, merge_multiview_rgb)
    except ImportError:
        for mod_name in ("mmadavla", "mmadavla.data", "mmadavla.data.utils", "mmadavla.image_layout"):
            if mod_name not in sys.modules:
                sys.modules[mod_name] = types.ModuleType(mod_name)
        setattr(sys.modules["mmadavla.data.utils"], "image_transform", lambda x: x)
        setattr(sys.modules["mmadavla.image_layout"], "merge_multiview_rgb", lambda **_kw: None)


def _make_mock_controller(
    af: AFv8PairedBridgeFlowModel,
    g: Optional[AFv8GripperRefiner],
    d: Dict[str, torch.Tensor],
    *,
    refine_p0: bool = True,
    refine_p5: bool = True,
    res_alpha_p0: float = 0.35,
    res_alpha_p5: float = 1.0,
    noise_scale_a_p0: float = 1.0,
    noise_scale_a_p5: float = 1.0,
    gripper_phase_mode: str = "p0_p5",
    tail_bin_shift: int = 0,
) -> AFv8CALVINController:
    _ensure_mock_mmadavla_imports()
    q01 = np.array([-0.7032, -0.5636, -0.4392, -0.4292, -0.4568, -1.0, -1.0], dtype=np.float64)
    q99 = np.array([0.6784, 0.5532, 0.5648, 0.4224, 0.4244, 0.9996, 1.0], dtype=np.float64)
    planner = _MockPlanner(d["wte"][:1], d["instr_valid"][:1])
    if tail_bin_shift != 0:
        w_a = torch.zeros((ACTION_BINS, 16), dtype=torch.float32)
        w_a[(8 + tail_bin_shift) % ACTION_BINS, 0] = 5.0
        planner.w_a = w_a
        planner.model.model.transformer.ln_f = lambda x: torch.cat(
            [
                torch.zeros((x.shape[0], ACTION_SLICE[0] + 35, 16), dtype=torch.float32),
                torch.ones((x.shape[0], x.shape[1] - (ACTION_SLICE[0] + 35), 16), dtype=torch.float32),
            ],
            dim=1,
        )
    ctrl = AFv8CALVINController(
        model=af,
        planner=planner,
        dino=_MockDino(),
        ttok=_MockTtok(d["F_0"][:1]),
        vision_vq=None,
        budget_tok="<b5>",
        prompt_helper=None,
        q01_eff=q01,
        q99_eff=q99,
        device=torch.device("cpu"),
        ode_grid=ODE_GRIDS_V8["k4_front"],
        ode_solver="euler",
        res_alpha=1.0,
        res_alpha_p0=res_alpha_p0,
        res_alpha_p5=res_alpha_p5,
        noise_scale_f=1.0,
        noise_scale_a=1.0,
        noise_scale_a_p0=noise_scale_a_p0,
        noise_scale_a_p5=noise_scale_a_p5,
        compile_ode=False,
        refine_p0=refine_p0,
        refine_p5=refine_p5,
        gripper_model=g,
        gripper_phase_mode=gripper_phase_mode,
    )
    ctrl._encode_cur_vq_and_text = lambda _obs, _instr: (
        torch.zeros((1, 256), dtype=torch.long),
        torch.zeros((1, 128), dtype=torch.long),
    )
    return ctrl


def test_01_true_10_5_slots_and_queue_isolation() -> None:
    af = _make_small_af()
    g = _make_small_g()
    _activate_heads(af, g)
    d = _make_synth_inputs(B=2)
    lkv_f, lkv_a = af.encode_lang_kv_pair(d["wte"], d["instr_valid"])
    f0_p0, a0_p0 = af.sample_coupled_ode(
        F_0=d["F_0"], A_D_10=d["A_D_10"], p_open_10=d["p_open_10"], Z_cur=d["Z_0"],
        state_cond=d["state_p0"], phase_bit=0.0, lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=d["instr_valid"],
        eps_F=torch.randn_like(d["F_0"]), eps_A=torch.randn((2, HORIZON, MOTION_DIM)),
    )
    f5_p5, a5_p5 = af.sample_coupled_ode(
        F_0=d["F_0"], A_D_10=d["A_D_10"], p_open_10=d["p_open_10"], Z_cur=d["Z_5"],
        state_cond=d["state_p5"], phase_bit=1.0, lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=d["instr_valid"],
        eps_F=torch.randn_like(d["F_0"]), eps_A=torch.randn((2, SUFFIX_LEN, MOTION_DIM)),
    )
    assert f0_p0.shape == (2, DINO_TOTAL_TOKENS, DINO_FEAT_DIM)
    assert a0_p0.shape == (2, HORIZON, MOTION_DIM)
    assert f5_p5.shape == (2, DINO_TOTAL_TOKENS, DINO_FEAT_DIM)
    assert a5_p5.shape == (2, SUFFIX_LEN, MOTION_DIM)

    ell0 = compute_ell_g_prior_from_p_open_fp64(d["p_open_10"])
    ell5 = compute_ell_g_prior_from_p_open_fp64(d["p_open_10"][:, SUFFIX_LEN:])
    z0, _ = g(
        Z_5=d["Z_0"], instr_wte=d["wte"], instr_valid=d["instr_valid"],
        A_in_f32=a0_p0.float(), A_res_f32=(a0_p0.float() - d["A_D_10"]),
        ell_D_64=ell0, phase_bit=0.0,
    )
    z5, _ = g(
        Z_5=d["Z_5"], instr_wte=d["wte"], instr_valid=d["instr_valid"],
        A_in_f32=a5_p5.float(), A_res_f32=(a5_p5.float() - d["A_D_10"][:, SUFFIX_LEN:]),
        ell_D_64=ell5, phase_bit=1.0,
    )
    assert z0.shape == (2, HORIZON) and z5.shape == (2, SUFFIX_LEN)
    g0_exec, _ = decode_grip_exec5_unanchored_fp64(z0, ell0, d["g_D_10"])
    g5_exec, _ = decode_grip_exec5_unanchored_fp64(z5, ell5, d["g_D_10"][:, SUFFIX_LEN:])
    assert g0_exec.shape == (2, SUFFIX_LEN) and g5_exec.shape == (2, SUFFIX_LEN)

    af.train()
    a_t5_req = d["A_tgt_5"].clone().requires_grad_(True)
    out = compute_v8_paired_bridge_loss(
        af, Z_cur=d["Z_0"], Z_10=d["Z_10"], F_0_canon=d["F_0"],
        dy_s=d["zeros_b"], dx_s=d["zeros_b"], dy_w=d["zeros_b"], dx_w=d["zeros_b"],
        A_D_10=d["A_D_10"], p_open_10=d["p_open_10"],
        A_target_0=d["A_tgt_0"], A_target_5=a_t5_req,
        state_p0=d["state_p0"], state_p5=d["state_p5"],
        instr_wte=d["wte"], instr_valid=d["instr_valid"],
        is_pair0_override=torch.tensor([True, True]),
        action_s_a=GLOBAL_S_A_UNCLIPPED_FULL,
        generator=torch.Generator().manual_seed(99),
    )
    assert float(out["n_act_p0_head5"].item()) == 60.0
    assert float(out["n_act_p0_tail5"].item()) == 60.0
    out["loss"].backward()
    assert a_t5_req.grad is not None and float(a_t5_req.grad.abs().sum().item()) > 0.0


def test_02_pre_vs_post_solve_tail_causality() -> None:
    af = _make_small_af()
    g = _make_small_g()
    _activate_heads(af, g)
    d = _make_synth_inputs(B=1)
    obs0 = _make_mock_obs(seed=10)
    obs5 = _make_mock_obs(seed=20)

    c_base = _make_mock_controller(af, g, d, res_alpha_p0=1.0, res_alpha_p5=1.0, tail_bin_shift=0)
    c_pert = _make_mock_controller(af, g, d, res_alpha_p0=1.0, res_alpha_p5=1.0, tail_bin_shift=6)
    b_base, _, exec5_base, _ = c_base.create_plan_bundle(obs0, "pick block", chunk_seed=101)
    _, _, exec5_pert, _ = c_pert.create_plan_bundle(obs0, "pick block", chunk_seed=101)
    assert exec5_base.shape == (SUFFIX_LEN, ACTION_DIM)
    assert float(np.max(np.abs(exec5_base[:, :6] - exec5_pert[:, :6]))) > 1e-6

    c_no_p0 = _make_mock_controller(af, g, d, refine_p0=False, refine_p5=True, res_alpha_p0=0.0, res_alpha_p5=1.0)
    b_no_p0, _, _, _ = c_no_p0.create_plan_bundle(obs0, "pick block", chunk_seed=101)
    p5_from_p0_refined, _ = c_base.refine_at_p5(b_base, obs5)
    p5_from_p0_bypassed, _ = c_no_p0.refine_at_p5(b_no_p0, obs5)
    assert np.array_equal(p5_from_p0_refined, p5_from_p0_bypassed)


def test_03_zero_command_and_history_bypass() -> None:
    d = _make_synth_inputs(B=2)
    s0_a = d["state7_t0_f64"].clone()
    s0_b = d["state7_t0_f64"].clone()
    sp5_a = d["state7_t0_prev5_f64"].clone()
    sp5_b = d["state7_t0_prev5_f64"].clone()
    s0_a[:, 6] = 0.0
    s0_b[:, 6] = float("nan")
    sp5_a[:, 6] = 0.08
    sp5_b[:, 6] = float("nan")
    enc_a = encode_state19_fp64_to_fp32(
        state7_cur=s0_a, state7_cur_valid=d["state7_t0_valid"],
        state7_prev5=sp5_a, state7_prev5_valid=d["state7_t0_prev5_valid"], has_prev5=d["has_t0_prev5"],
    )
    enc_b = encode_state19_fp64_to_fp32(
        state7_cur=s0_b, state7_cur_valid=d["state7_t0_valid"],
        state7_prev5=sp5_b, state7_prev5_valid=d["state7_t0_prev5_valid"], has_prev5=d["has_t0_prev5"],
    )
    assert enc_a.shape == (2, 19) and torch.isfinite(enc_b).all()
    assert torch.equal(enc_a, enc_b)

    af = _make_small_af()
    _activate_heads(af)
    lkv_f, lkv_a = af.encode_lang_kv_pair(d["wte"], d["instr_valid"])
    ef = torch.randn_like(d["F_0"])
    ea5 = torch.randn((2, SUFFIX_LEN, MOTION_DIM))
    ad_mod = d["A_D_10"].clone()
    po_mod = d["p_open_10"].clone()
    ad_mod[:, :SUFFIX_LEN, :] = 123.0
    po_mod[:, :SUFFIX_LEN] = 0.01
    f1, a1 = af.sample_coupled_ode(
        F_0=d["F_0"], A_D_10=d["A_D_10"], p_open_10=d["p_open_10"], Z_cur=d["Z_5"],
        state_cond=d["state_p5"], phase_bit=1.0, lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=d["instr_valid"],
        eps_F=ef, eps_A=ea5,
    )
    f2, a2 = af.sample_coupled_ode(
        F_0=d["F_0"], A_D_10=ad_mod, p_open_10=po_mod, Z_cur=d["Z_5"],
        state_cond=d["state_p5"], phase_bit=1.0, lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=d["instr_valid"],
        eps_F=ef, eps_A=ea5,
    )
    assert torch.equal(f1, f2) and torch.equal(a1, a2)


def test_04_state19_continuous_ring_and_hist_drop() -> None:
    cur = torch.tensor([[0.15, -0.20, 0.35, 0.0, 0.0, math.pi / 2.0, 0.08]], dtype=torch.float64)
    prev = torch.tensor([[0.10, -0.20, 0.30, 0.0, 0.0, 0.0, 0.01]], dtype=torch.float64)
    v = torch.ones((1, 7), dtype=torch.bool)
    s19 = encode_state19_fp64_to_fp32(
        state7_cur=cur, state7_cur_valid=v, state7_prev5=prev, state7_prev5_valid=v, has_prev5=torch.tensor([True])
    )
    assert torch.allclose(s19[0, 9:12], torch.tensor([1.0, 0.0, 1.0]), atol=1e-6)
    expected_drot = torch.tensor([-1.0, 1.0, 0.0, -1.0, -1.0, 0.0], dtype=torch.float32)
    assert torch.allclose(s19[0, 12:18], expected_drot, atol=1e-6)
    assert float(s19[0, 18].item()) == 1.0

    s19_drop = encode_state19_fp64_to_fp32(
        state7_cur=cur, state7_cur_valid=v, state7_prev5=prev, state7_prev5_valid=v,
        has_prev5=torch.tensor([True]), hist_keep=torch.tensor([False]),
    )
    assert torch.equal(s19_drop[0, 0:9], s19[0, 0:9])
    assert torch.equal(s19_drop[0, 9:19], torch.zeros(10))

    s19_eef = encode_state19_fp64_to_fp32(
        state7_cur=cur, state7_cur_valid=v, state7_prev5=prev, state7_prev5_valid=v,
        has_prev5=torch.tensor([True]), eef_cur_keep=torch.tensor([False]),
    )
    assert torch.equal(s19_eef[0, 0:9], torch.zeros(9))
    assert torch.equal(s19_eef[0, 9:19], s19[0, 9:19])

    af = _make_small_af()
    g = _make_small_g()
    _activate_heads(af, g)
    d = _make_synth_inputs(B=1)
    ctrl = _make_mock_controller(af, g, d, res_alpha_p0=1.0)
    seen_hist_ok: List[float] = []
    orig_run_ode = ctrl._run_ode

    def _spy_ode(*args: Any, **kwargs: Any) -> torch.Tensor:
        seen_hist_ok.append(float(kwargs["state_cond"][0, 18].item()))
        return orig_run_ode(*args, **kwargs)

    ctrl._run_ode = _spy_ode
    pose_ring: deque[Tuple[torch.Tensor, torch.Tensor]] = deque(maxlen=6)
    obs = _make_mock_obs(seed=5, pose7=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04], dtype=np.float64))
    pose_ring.append(_extract_obs_state7_fp64(obs, torch.device("cpu")))
    for sub_len in (7, 2):
        for s in range(sub_len):
            if s % HORIZON == 0:
                prev5 = pose_ring[0] if len(pose_ring) == 6 else None
                ctrl.create_plan_bundle(obs, "task", chunk_seed=50 + s, prev5_state=prev5)
            p_next = obs["robot_obs"][:7].copy()
            p_next[0] += 0.01
            obs = _make_mock_obs(seed=6 + len(pose_ring) + s, pose7=p_next)
            pose_ring.append(_extract_obs_state7_fp64(obs, torch.device("cpu")))
    assert seen_hist_ok == [0.0, 1.0]


def test_05_early_stop_and_p5_skip() -> None:
    af = _make_small_af()
    g = _make_small_g()
    _activate_heads(af, g)
    d = _make_synth_inputs(B=1)
    ctrl = _make_mock_controller(af, g, d)
    obs = _make_mock_obs(seed=33)
    for solve_at in (1, 4, 5, 6, 10, 11):
        p0_calls = 0
        p5_calls = 0
        steps = 0
        bundle = None
        cur_actions_5: Optional[np.ndarray] = None
        while steps < 20:
            p_in_chunk = steps % HORIZON
            if p_in_chunk == 0:
                p0_calls += 1
                bundle, _, cur_actions_5, _ = ctrl.create_plan_bundle(obs, "task", chunk_seed=200 + steps)
                assert cur_actions_5.shape == (SUFFIX_LEN, ACTION_DIM)
            elif p_in_chunk == 5:
                assert bundle is not None
                p5_calls += 1
                cur_actions_5, _ = ctrl.refine_at_p5(bundle, obs)
                assert cur_actions_5.shape == (SUFFIX_LEN, ACTION_DIM)
            assert cur_actions_5 is not None
            _ = cur_actions_5[p_in_chunk % SUFFIX_LEN]
            steps += 1
            if steps == solve_at:
                bundle = None
                cur_actions_5 = None
                break
        exp_p0 = (solve_at - 1) // 10 + 1
        exp_p5 = sum(1 for s in range(solve_at) if (s % 10) == 5)
        assert p0_calls == exp_p0 and p5_calls == exp_p5


def test_06_label_isolation_and_u3_online_synced_crops() -> None:
    af = _make_small_af()
    g = _make_small_g()
    _activate_heads(af, g)
    af.eval().requires_grad_(False)
    g.train()
    d = _make_synth_inputs(B=2)

    img_g = torch.arange(224 * 224, dtype=torch.float32).view(1, 1, 224, 224)
    cropped, dy_c, dx_c = _vectorized_crop_pad_f32(img_g, pad=16, generator=torch.Generator().manual_seed(9))
    assert float(cropped[0, 0, 80, 80].item()) == float(img_g[0, 0, 80 + int(dy_c.item()), 80 + int(dx_c.item())].item())
    dy_s = torch.tensor([16.0], dtype=torch.float32)
    dx_s = torch.tensor([-16.0], dtype=torch.float32)
    grid = torch.zeros((1, DINO_TOTAL_TOKENS, 1), dtype=torch.float32)
    grid[0, 6 * 14 + 4, 0] = 1.0
    warped = warp_dino_grid_subpatch_fp32(grid, dy_s, dx_s, torch.zeros((1,)), torch.zeros((1,)))
    assert float(warped[0, 5 * 14 + 5, 0].item()) > 0.99
    pe_sh = build_batched_shifted_2d_pe_fp32(dy_s, dx_s, torch.zeros((1,)), torch.zeros((1,)), DINO_FEAT_DIM, base_pe_zero=af.pe_future_zero)
    assert pe_sh.shape == (1, DINO_TOTAL_TOKENS, DINO_FEAT_DIM) and torch.isfinite(pe_sh).all()

    validate_u3_online_noise_scale_a(0.75, 1.0, refine_p0=True, refine_p5=True)
    validate_u3_online_noise_scale_a(0.5, 1.0, refine_p0=False, refine_p5=True)
    bad_nsa_raised = False
    try:
        validate_u3_online_noise_scale_a(1.0, 0.5, refine_p0=True, refine_p5=True)
    except ValueError:
        bad_nsa_raised = True
    assert bad_nsa_raised

    class _MockTtokU3(nn.Module):
        def lift_from_u(self, u: torch.Tensor) -> torch.Tensor:
            return d["F_0"][: u.shape[0]]

    batch_u3 = {
        "A_D_10": d["A_D_10"],
        "A_D_0": d["A_D_10"][:, :SUFFIX_LEN],
        "A_D_5": d["A_D_10"][:, SUFFIX_LEN:],
        "p_open_10": d["p_open_10"],
        "u_D": torch.zeros((2, 256, 32)),
        "state7_t0_f64": d["state7_t0_f64"],
        "state7_t0_valid": d["state7_t0_valid"],
        "state7_t0_prev5_f64": d["state7_t0_prev5_f64"],
        "state7_t0_prev5_valid": d["state7_t0_prev5_valid"],
        "has_t0_prev5": d["has_t0_prev5"],
        "state7_t5_f64": d["state7_t5_f64"],
        "state7_t5_valid": d["state7_t5_valid"],
    }
    dy0 = torch.tensor([3.0, -4.0])
    dx0 = torch.tensor([-2.0, 5.0])
    dy5 = torch.tensor([-1.0, 2.0])
    dx5 = torch.tensor([4.0, -3.0])
    ns0 = torch.tensor([0.75, 1.0], dtype=torch.float64)
    ns5 = torch.tensor([1.0, 0.75], dtype=torch.float64)
    ae0, ae5 = online_frozen_af_dual_phase_step(
        af, _MockTtokU3(),
        z0_a=d["Z_0"], z5_a=d["Z_5"],
        dy_s0=dy0, dx_s0=dx0, dy_w0=dy0 * 0.5, dx_w0=dx0 * 0.5,
        dy_s5=dy5, dx_s5=dx5, dy_w5=dy5 * 0.5, dx_w5=dx5 * 0.5,
        batch=batch_u3, wte=d["wte"], instr_valid=d["instr_valid"],
        ode_grid=ODE_GRIDS_V8["k4_front"], ode_solver="euler", noise_scale_f=1.0,
        ns_a_0_t64=ns0, ns_a_5_t64=ns5, refine_p0=True, refine_p5=True, antithetic_samples=1,
        rng_ode0=torch.Generator().manual_seed(10), rng_ode5=torch.Generator().manual_seed(20),
        device=torch.device("cpu"),
    )
    assert ae0.shape == (2, HORIZON, MOTION_DIM) and torch.isfinite(ae0).all()
    assert ae5.shape == (2, SUFFIX_LEN, MOTION_DIM) and torch.isfinite(ae5).all()

    wrap = GripperDualPhaseLossWrapper(g)
    vv0 = torch.ones((2, DINO_TOTAL_TOKENS), dtype=torch.bool)
    vv0[0, :196] = False
    vv5 = torch.ones((2, DINO_TOTAL_TOKENS), dtype=torch.bool)
    vv5[1, :196] = False
    ell0 = compute_ell_g_prior_from_p_open_fp64(d["p_open_10"])
    ell5 = compute_ell_g_prior_from_p_open_fp64(d["p_open_10"][:, SUFFIX_LEN:])
    out_g = wrap(
        Z_0_aug=d["Z_0"], vis_valid_0=vv0, dy_s0=dy0, dx_s0=dx0, dy_w0=dy0 * 0.5, dx_w0=dx0 * 0.5,
        Z_5_aug=d["Z_5"], vis_valid_5=vv5, dy_s5=dy5, dx_s5=dx5, dy_w5=dy5 * 0.5, dx_w5=dx5 * 0.5,
        instr_wte=d["wte"], instr_valid=d["instr_valid"],
        A_D0_64=d["A_D_10"].double(), A_end0_64=ae0, ell_D0_64=ell0, g_star_0=d["g_star_10"],
        A_D5_64=d["A_D_10"][:, SUFFIX_LEN:].double(), A_end5_64=ae5, ell_D5_64=ell5, g_star_5=d["g_star_10"][:, SUFFIX_LEN:],
    )
    assert "bce_p0_head5" in out_g and "bce_p0_tail5" in out_g
    out_g["loss"].backward()
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in g.parameters())
    assert all(p.grad is None for p in af.parameters())

    with tempfile.TemporaryDirectory() as td:
        bin_p = Path(td) / "dummy.bin"
        bin_p.write_bytes(b"0")
        q01_6 = np.array([-0.7, -0.5, -0.4, -0.4, -0.4, -1.0], dtype=np.float64)
        q99_6 = np.array([0.7, 0.5, 0.5, 0.4, 0.4, 1.0], dtype=np.float64)

        class _MockStore:
            def __init__(self) -> None:
                self.base = type(
                    "_B",
                    (),
                    {
                        "bin_path": bin_p,
                        "holdout_window_indices": np.array([0, 1], dtype=np.int64),
                        "n_total_windows": 2,
                    },
                )()
                self.q01_6 = q01_6
                self.q99_6 = q99_6

            def assemble_batch(self, _fd: int, wids: np.ndarray, load_t10: bool = False, load_uD: bool = True) -> Dict[str, torch.Tensor]:
                nb = int(len(wids))
                return {
                    "t0_static_u8": torch.randint(0, 255, (nb, 64, 64, 3), dtype=torch.uint8),
                    "t0_wrist_u8": torch.randint(0, 255, (nb, 64, 64, 3), dtype=torch.uint8),
                    "t5_static_u8": torch.randint(0, 255, (nb, 64, 64, 3), dtype=torch.uint8),
                    "t5_wrist_u8": torch.randint(0, 255, (nb, 64, 64, 3), dtype=torch.uint8),
                    "instr_ids": torch.zeros((nb, 8), dtype=torch.long),
                    "instr_valid": d["instr_valid"][:nb],
                    "A_D_10": d["A_D_10"][:nb],
                    "A_D_0": d["A_D_10"][:nb, :SUFFIX_LEN],
                    "A_D_5": d["A_D_10"][:nb, SUFFIX_LEN:],
                    "A_exec_phys_10": torch.cat([d["A_tgt_0"][:nb], d["A_tgt_5"][:nb]], dim=1),
                    "A_exec_phys_0": d["A_tgt_0"][:nb],
                    "A_exec_phys_5": d["A_tgt_5"][:nb],
                    "p_open_10": d["p_open_10"][:nb],
                    "p_open_0": d["p_open_10"][:nb, :SUFFIX_LEN],
                    "p_open_5": d["p_open_10"][:nb, SUFFIX_LEN:],
                    "g_D_10": d["g_D_10"][:nb],
                    "g_D_0": d["g_D_10"][:nb, :SUFFIX_LEN],
                    "g_D_5": d["g_D_10"][:nb, SUFFIX_LEN:],
                    "g_star_10": d["g_star_10"][:nb],
                    "g_star_0": d["g_star_10"][:nb, :SUFFIX_LEN],
                    "g_star_5": d["g_star_10"][:nb, SUFFIX_LEN:],
                    "u_D": torch.zeros((nb, 256, 32), dtype=torch.float32),
                    "state7_t0_f64": d["state7_t0_f64"][:nb],
                    "state7_t0_valid": d["state7_t0_valid"][:nb],
                    "state7_t0_prev5_f64": d["state7_t0_prev5_f64"][:nb],
                    "state7_t0_prev5_valid": d["state7_t0_prev5_valid"][:nb],
                    "has_t0_prev5": d["has_t0_prev5"][:nb],
                    "state7_t5_f64": d["state7_t5_f64"][:nb],
                    "state7_t5_valid": d["state7_t5_valid"][:nb],
                }

        wte_tbl = torch.randn((4, LLADA_WTE_DIM), dtype=torch.float32) * 0.1
        g.eval()
        ho_res, ho_mae0, ho_mae5 = evaluate_dual_phase_holdout_u3_online(
            {"step_000001": g}, af, _MockDino(), _MockTtokU3(), _MockStore(), wte_tbl, torch.device("cpu"),
            ho_win_indices=np.array([0, 1], dtype=np.int64),
            ode_grid=ODE_GRIDS_V8["k4_front"], ode_solver="euler",
            noise_scale_f=1.0, noise_scale_a_p0=1.0, noise_scale_a_p5=1.0,
            refine_p0=True, refine_p5=True, antithetic_samples=1,
            eval_alpha_p0=0.35, eval_alpha_p5=1.0, batch_size=2,
        )
        tr_mae0, tr_mae5 = measure_clean_af_mae_u3_online(
            af, _MockDino(), _MockTtokU3(), _MockStore(), wte_tbl, torch.device("cpu"),
            win_indices=np.array([0, 1], dtype=np.int64),
            ode_grid=ODE_GRIDS_V8["k4_front"], ode_solver="euler",
            noise_scale_f=1.0, noise_scale_a_p0=1.0, noise_scale_a_p5=1.0,
            refine_p0=True, refine_p5=True, antithetic_samples=1, batch_size=2,
        )
        assert "step_000001" in ho_res["checkpoints"]
        assert math.isfinite(ho_mae0) and math.isfinite(ho_mae5)
        assert math.isfinite(tr_mae0) and math.isfinite(tr_mae5)


def test_07_invalid_p5_prefix_nan_isolation_and_native_parity() -> None:
    af = _make_small_af()
    _activate_heads(af)
    d = _make_synth_inputs(B=4)
    lkv_f, lkv_a = af.encode_lang_kv_pair(d["wte"], d["instr_valid"])
    vv = torch.ones((4, DINO_TOTAL_TOKENS), dtype=torch.bool)
    tau = torch.tensor([0.125, 0.375, 0.625, 0.75], dtype=torch.float32)
    lam = torch.tensor([1.0, 0.75, 0.5, 1.0], dtype=torch.float32)
    ph = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float32)
    g_soft = compute_soft_grip_from_p_open(d["p_open_10"])

    a_t_poison = d["A_D_10"].clone()
    ad10_poison = d["A_D_10"].clone()
    gs_poison = g_soft.clone()
    a_t_poison[1, :SUFFIX_LEN, :] = float("nan")
    a_t_poison[3, :SUFFIX_LEN, :] = 1e9
    ad10_poison[1, :SUFFIX_LEN, :] = float("nan")
    ad10_poison[3, :SUFFIX_LEN, :] = -1e9
    gs_poison[1, :SUFFIX_LEN] = float("nan")
    gs_poison[3, :SUFFIX_LEN] = 1e9
    a_t_poison.requires_grad_(True)

    af.zero_grad(set_to_none=True)
    vf_mix, va_mix = af.forward_velocity(
        F_s=d["F_0"], A_t=a_t_poison, s_tau=tau, t_tau=tau, Z_cur=d["Z_5"], F_0=d["F_0"],
        A_D_10=ad10_poison, g_soft_10=gs_poison, state_cond=d["state_p5"], phase_bit=ph,
        vis_valid=vv, lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid_f=d["instr_valid"], lang_valid_a=d["instr_valid"],
        action_lambda=lam,
    )
    assert torch.isfinite(vf_mix).all() and torch.isfinite(va_mix).all()
    assert float(va_mix[1, :SUFFIX_LEN].abs().max().item()) == 0.0
    assert float(va_mix[3, :SUFFIX_LEN].abs().max().item()) == 0.0
    (vf_mix.pow(2).sum() + va_mix.pow(2).sum()).backward()
    assert a_t_poison.grad is not None and torch.isfinite(a_t_poison.grad).all()
    assert float(a_t_poison.grad[1, :SUFFIX_LEN].abs().max().item()) == 0.0
    assert float(a_t_poison.grad[3, :SUFFIX_LEN].abs().max().item()) == 0.0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in af.parameters())

    p5_idx = torch.tensor([1, 3])
    lkv_f_5 = (lkv_f[0][p5_idx], lkv_f[1][p5_idx])
    lkv_a_5 = (lkv_a[0][p5_idx], lkv_a[1][p5_idx])
    vf_nat, va_nat = af.forward_velocity(
        F_s=d["F_0"][p5_idx], A_t=d["A_D_10"][p5_idx, SUFFIX_LEN:], s_tau=tau[p5_idx], t_tau=tau[p5_idx],
        Z_cur=d["Z_5"][p5_idx], F_0=d["F_0"][p5_idx],
        A_D_10=d["A_D_10"][p5_idx], g_soft_10=g_soft[p5_idx],
        state_cond=d["state_p5"][p5_idx], phase_bit=torch.ones((2,)),
        vis_valid=vv[p5_idx], lang_kv_f=lkv_f_5, lang_kv_a=lkv_a_5,
        lang_valid_f=d["instr_valid"][p5_idx], lang_valid_a=d["instr_valid"][p5_idx],
        action_lambda=lam[p5_idx],
    )
    assert float((vf_mix[p5_idx] - vf_nat).abs().max().item()) < 1e-5
    assert float((va_mix[p5_idx, SUFFIX_LEN:] - va_nat).abs().max().item()) < 1e-5

    _, a_mix_ode = af.sample_coupled_ode(
        F_0=d["F_0"][:2], A_D_10=d["A_D_10"][:2], p_open_10=d["p_open_10"][:2], Z_cur=d["Z_5"][:2],
        state_cond=d["state_p5"][:2], phase_bit=torch.tensor([0.0, 1.0]),
        lang_kv_f=(lkv_f[0][:2], lkv_f[1][:2]), lang_kv_a=(lkv_a[0][:2], lkv_a[1][:2]), lang_valid=d["instr_valid"][:2],
        eps_F=torch.zeros_like(d["F_0"][:2]), eps_A=torch.ones((2, HORIZON, MOTION_DIM)),
    )
    assert float(a_mix_ode[1, :SUFFIX_LEN].abs().max().item()) == 0.0


def test_08_exact_25_25_50_weighting_and_gripper_50_50() -> None:
    af = _make_small_af()
    af.train()
    d = _make_synth_inputs(B=2)
    a_t0 = torch.full((2, SUFFIX_LEN, MOTION_DIM), 1.0, dtype=torch.float32, requires_grad=True)
    a_t5 = torch.full((2, SUFFIX_LEN, MOTION_DIM), 1.0, dtype=torch.float32, requires_grad=True)
    ad10_z = torch.zeros_like(d["A_D_10"])
    out = compute_v8_paired_bridge_loss(
        af, Z_cur=d["Z_0"], Z_10=d["Z_10"], F_0_canon=d["F_0"],
        dy_s=d["zeros_b"], dx_s=d["zeros_b"], dy_w=d["zeros_b"], dx_w=d["zeros_b"],
        A_D_10=ad10_z, p_open_10=d["p_open_10"],
        A_target_0=a_t0, A_target_5=a_t5,
        state_p0=d["state_p0"], state_p5=d["state_p5"],
        instr_wte=d["wte"], instr_valid=d["instr_valid"],
        is_pair0_override=torch.tensor([True, False]),
        action_lambda_mode="safe_u_pos",
        action_lambda_full_prob=1.0,
        action_loss_scale_mode="two_sa",
        action_s_a=GLOBAL_S_A_UNCLIPPED_FULL,
        lambda_a=1.0,
        generator=torch.Generator().manual_seed(7),
    )
    out["loss"].backward()
    assert a_t0.grad is not None and a_t5.grad is not None
    assert float(a_t0.grad[1].abs().max().item()) == 0.0
    g_p0_h5 = float(a_t0.grad[0].abs().mean().item())
    g_p0_t5 = float(a_t5.grad[0].abs().mean().item())
    g_p5_t5 = float(a_t5.grad[1].abs().mean().item())
    assert abs(g_p0_h5 - g_p0_t5) / max(1e-8, g_p0_h5) < 0.05
    assert abs(g_p5_t5 / max(1e-8, g_p0_h5) - 2.0) < 0.10

    g = _make_small_g()
    g.train()
    wrap = GripperDualPhaseLossWrapper(g)
    vv = torch.ones((2, DINO_TOTAL_TOKENS), dtype=torch.bool)
    ell0 = torch.zeros((2, HORIZON), dtype=torch.float64, requires_grad=True)
    ell5 = torch.zeros((2, SUFFIX_LEN), dtype=torch.float64, requires_grad=True)
    out_g = wrap(
        Z_0_aug=d["Z_0"], vis_valid_0=vv, dy_s0=d["zeros_b"], dx_s0=d["zeros_b"], dy_w0=d["zeros_b"], dx_w0=d["zeros_b"],
        Z_5_aug=d["Z_5"], vis_valid_5=vv, dy_s5=d["zeros_b"], dx_s5=d["zeros_b"], dy_w5=d["zeros_b"], dx_w5=d["zeros_b"],
        instr_wte=d["wte"], instr_valid=d["instr_valid"],
        A_D0_64=d["A_D_10"].double(), A_end0_64=d["A_D_10"].double(), ell_D0_64=ell0, g_star_0=torch.ones((2, HORIZON)),
        A_D5_64=d["A_D_10"][:, SUFFIX_LEN:].double(), A_end5_64=d["A_D_10"][:, SUFFIX_LEN:].double(), ell_D5_64=ell5, g_star_5=torch.ones((2, SUFFIX_LEN)),
    )
    out_g["loss"].backward()
    assert ell0.grad is not None and ell5.grad is not None
    assert abs(float(ell0.grad.abs().sum().item()) - float(ell5.grad.abs().sum().item())) < 1e-6

    af_leg = _make_small_af(dual_horizon_10_5=False)
    af_leg.train()
    out_leg = compute_v8_paired_bridge_loss(
        af_leg, Z_cur=d["Z_0"], Z_10=d["Z_10"], F_0_canon=d["F_0"],
        dy_s=d["zeros_b"], dx_s=d["zeros_b"], dy_w=d["zeros_b"], dx_w=d["zeros_b"],
        A_D_10=ad10_z, p_open_10=d["p_open_10"],
        A_target_0=torch.full((2, SUFFIX_LEN, MOTION_DIM), 10.0),
        A_target_5=torch.zeros((2, SUFFIX_LEN, MOTION_DIM)),
        state_p0=d["state_p0"], state_p5=d["state_p5"],
        instr_wte=d["wte"], instr_valid=d["instr_valid"],
        p_pair0=0.0,
        is_pair0_override=torch.tensor([True, False]),
        action_lambda_mode="safe_u_pos",
        action_lambda_full_prob=1.0,
        action_loss_scale_mode="two_sa",
        action_s_a=GLOBAL_S_A_UNCLIPPED_FULL,
        generator=torch.Generator().manual_seed(13),
    )
    assert float((out_leg["loss_A_p0_scalar_sum"] / out_leg["n_act_p0"].clamp_min(1.0)).item()) > 10.0


def test_09_global_pe_fixed_period_and_k4_front_timing() -> None:
    for dim in (64, 256, 512):
        pe5 = build_1d_pe_fp32(SUFFIX_LEN, dim)
        pe10 = build_1d_pe_fixed_period_fp32(HORIZON, dim)
        assert pe10.shape == (HORIZON, dim)
        assert torch.equal(pe10[:SUFFIX_LEN], pe5)

    af = _make_small_af()
    _activate_heads(af)
    d = _make_synth_inputs(B=1)
    lkv_f, lkv_a = af.encode_lang_kv_pair(d["wte"], d["instr_valid"])
    seen_times: List[float] = []
    orig_fwd = af.forward_velocity

    def _wrapped_fwd(*args: Any, **kwargs: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        seen_times.append(float(kwargs["t_tau"][0].item()))
        return orig_fwd(*args, **kwargs)

    af.forward_velocity = _wrapped_fwd
    af.sample_coupled_ode(
        F_0=d["F_0"], A_D_10=d["A_D_10"], p_open_10=d["p_open_10"], Z_cur=d["Z_0"],
        state_cond=d["state_p0"], phase_bit=0.0, lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=d["instr_valid"],
        eps_F=torch.randn_like(d["F_0"]), eps_A=torch.randn((1, HORIZON, MOTION_DIM)),
        ode_grid=ODE_GRIDS_V8["k4_front"],
    )
    assert seen_times == [0.0, 0.125, 0.375, 0.75]


def test_10_fp64_p64_ge_0p5_dz_zero_and_alpha_anti_double_scaling() -> None:
    la = torch.full((1, 70, ACTION_BINS), -20.0, dtype=torch.float64)
    p_lo = 0.49999999
    p_hi = 0.50000001
    assert float(np.float32(p_lo)) == 0.5
    for k in range(HORIZON):
        g_pos = k * ACTION_DIM + 6
        p_t = p_lo if (k % 2 == 0) else p_hi
        la[0, g_pos, 0:8] = math.log((1.0 - p_t) / 8.0)
        la[0, g_pos, 8:16] = math.log(p_t / 8.0)
    la[0, 6, 0:8] = math.log(0.49999999 / 8.0)
    la[0, 6, 8:16] = math.log(0.50000001 / 8.0)
    la[0, 6, 7] = math.log(0.45)
    la[0, 6, 0:7] = math.log(0.04999999 / 7.0)
    _, g_d, p64 = decode_b1_from_action_logits_fp64(la)
    assert float(p64[0, 0].item()) > 0.5 and float(g_d[0, 0].item()) == 1.0
    assert float(p64[0, 2].item()) < 0.5 and float(g_d[0, 2].item()) == -1.0
    assert float(p64[0, 1].item()) > 0.5 and float(g_d[0, 1].item()) == 1.0

    q01 = np.array([-0.7032, -0.5636, -0.4392, -0.4292, -0.4568, -1.0, -1.0], dtype=np.float64)
    q99 = np.array([0.6784, 0.5532, 0.5648, 0.4224, 0.4244, 0.9996, 1.0], dtype=np.float64)
    z_dz0 = 2.0 * (0.0 - q01[2]) / (q99[2] - q01[2]) - 1.0
    aff = torch.zeros((1, 6), dtype=torch.float64)
    aff[0, 2] = z_dz0
    phys = decode_calvin_action_v8_fp64(aff, torch.tensor([1.0]), q01, q99, clip_aff6=False)
    assert abs(float(phys[0, 2])) < 1e-12

    af = _make_small_af()
    _activate_heads(af)
    d = _make_synth_inputs(B=1)
    obs0 = _make_mock_obs(seed=41)
    obs5 = _make_mock_obs(seed=42)
    c0 = _make_mock_controller(af, None, d, res_alpha_p0=0.0, res_alpha_p5=0.0)
    c05 = _make_mock_controller(af, None, d, res_alpha_p0=0.5, res_alpha_p5=0.5)
    c1 = _make_mock_controller(af, None, d, res_alpha_p0=1.0, res_alpha_p5=1.0)
    b0, _, e0_a0, _ = c0.create_plan_bundle(obs0, "pick", chunk_seed=777)
    b05, _, e0_a05, _ = c05.create_plan_bundle(obs0, "pick", chunk_seed=777)
    b1, _, e0_a1, _ = c1.create_plan_bundle(obs0, "pick", chunk_seed=777)
    assert float(np.max(np.abs(e0_a05[:, :6] - 0.5 * (e0_a0[:, :6] + e0_a1[:, :6])))) < 1e-12
    p5_a0, _ = c0.refine_at_p5(b0, obs5)
    p5_a05, _ = c05.refine_at_p5(b05, obs5)
    p5_a1, _ = c1.refine_at_p5(b1, obs5)
    assert float(np.max(np.abs(p5_a05[:, :6] - 0.5 * (p5_a0[:, :6] + p5_a1[:, :6])))) < 1e-12


def test_11_bell_log2_endpoints_and_v3_contracts() -> None:
    af = _make_small_af()
    _activate_heads(af)
    d = _make_synth_inputs(B=2)
    lkv_f, lkv_a = af.encode_lang_kv_pair(d["wte"], d["instr_valid"])
    vv = torch.ones((2, DINO_TOTAL_TOKENS), dtype=torch.bool)
    gs = compute_soft_grip_from_p_open(d["p_open_10"])
    for tau_end in (0.0, 1.0):
        tt = torch.full((2,), tau_end, dtype=torch.float32)
        vf_a, va_a = af.forward_velocity(
            F_s=d["F_0"], A_t=d["A_D_10"], s_tau=tt, t_tau=tt, Z_cur=d["Z_0"], F_0=d["F_0"],
            A_D_10=d["A_D_10"], g_soft_10=gs, state_cond=d["state_p0"], phase_bit=torch.zeros((2,)),
            vis_valid=vv, lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid_f=d["instr_valid"], lang_valid_a=d["instr_valid"],
            action_lambda=torch.full((2,), 0.5),
        )
        vf_b, va_b = af.forward_velocity(
            F_s=d["F_0"], A_t=d["A_D_10"], s_tau=tt, t_tau=tt, Z_cur=d["Z_0"], F_0=d["F_0"],
            A_D_10=d["A_D_10"], g_soft_10=gs, state_cond=d["state_p0"], phase_bit=torch.zeros((2,)),
            vis_valid=vv, lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid_f=d["instr_valid"], lang_valid_a=d["instr_valid"],
            action_lambda=torch.full((2,), 1.0),
        )
        assert torch.equal(vf_a, vf_b) and torch.equal(va_a, va_b)
    tt_mid = torch.full((2,), 0.375, dtype=torch.float32)
    _, va_m1 = af.forward_velocity(
        F_s=d["F_0"], A_t=d["A_D_10"], s_tau=tt_mid, t_tau=tt_mid, Z_cur=d["Z_0"], F_0=d["F_0"],
        A_D_10=d["A_D_10"], g_soft_10=gs, state_cond=d["state_p0"], phase_bit=torch.zeros((2,)),
        vis_valid=vv, lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid_f=d["instr_valid"], lang_valid_a=d["instr_valid"],
        action_lambda=torch.full((2,), 0.5),
    )
    _, va_m2 = af.forward_velocity(
        F_s=d["F_0"], A_t=d["A_D_10"], s_tau=tt_mid, t_tau=tt_mid, Z_cur=d["Z_0"], F_0=d["F_0"],
        A_D_10=d["A_D_10"], g_soft_10=gs, state_cond=d["state_p0"], phase_bit=torch.zeros((2,)),
        vis_valid=vv, lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid_f=d["instr_valid"], lang_valid_a=d["instr_valid"],
        action_lambda=torch.full((2,), 1.0),
    )
    assert float((va_m1 - va_m2).abs().max().item()) > 1e-6

    c_ck = build_af_ode_contract_v3_online_for_gripper(
        ode_grid="k4_front", ode_solver="euler", res_alpha_p0=0.35, res_alpha_p5=1.0,
        noise_scale_f=1.0, noise_scale_a_p0=1.0, noise_scale_a_p5=1.0,
        refine_p0=True, refine_p5=True, antithetic_samples=1, use_ema=True, ttok_weights_sha256="abc",
    )
    for ns0, ns5, a0, a5, rp0, want in (
        (0.75, 0.75, 0.35, 0.85, True, True),
        (1.0, 0.75, 0.0, 1.15, True, True),
        (1.0, 1.0, 0.35, 1.0, False, True),
        (0.5, 1.0, 0.35, 1.0, True, False),
        (1.0, 1.0, 0.35, 1.5, True, False),
    ):
        ev = build_af_ode_contract_v3_online_for_gripper(
            ode_grid="k4_front", ode_solver="euler", res_alpha_p0=a0, res_alpha_p5=a5,
            noise_scale_f=1.0, noise_scale_a_p0=ns0, noise_scale_a_p5=ns5,
            refine_p0=rp0, refine_p5=True, antithetic_samples=1, use_ema=True, ttok_weights_sha256="abc",
        )
        assert af_ode_contract_v2_matches(c_ck, ev) is want
        assert _p0p5_cfg_matches_ode(c_ck, ev) is want

    good_ck = {
        "schema_version": "af_v31_dualphase_pbf_20261226",
        "args": {"p_pair0": 0.5, "lambda_a": 1.0},
        "dual_phase_stats": {"n_pair0_total": 100, "n_act_p0_total": 6000, "n_pair5_total": 100, "n_act_p5_total": 3000},
    }
    validate_af_ckpt_for_dual_phase_p0(good_ck, None)
    validate_af_ckpt_for_paired_p5(good_ck, None)
    bad_p5_ck = {
        "schema_version": "af_v31_dualphase_pbf_20261226",
        "args": {"p_pair0": 0.5, "lambda_a": 1.0},
        "dual_phase_stats": {"n_pair0_total": 100, "n_act_p0_total": 6000, "n_pair5_total": 0, "n_act_p5_total": 0},
    }
    raised_p5 = False
    try:
        validate_af_ckpt_for_paired_p5(bad_p5_ck, None)
    except ValueError:
        raised_p5 = True
    assert raised_p5

    af_v2 = _make_small_af(dual_horizon_10_5=False)
    g_v3 = _make_small_g(dual_horizon_10_5=True)
    mismatch_raised = False
    try:
        _make_mock_controller(af_v2, g_v3, d)
    except ValueError:
        mismatch_raised = True
    assert mismatch_raised

    port = build_stage3_core_portfolio()
    assert [p["name"] for p in port] == ["af_v3_17000", "af_v3_ep3", "af_v3_eef015"]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        preset_p = REPO_ROOT / "configs" / "planner_calvin_ft_v1_ep2.json"
        pr = json.loads(preset_p.read_text(encoding="utf-8"))
        pr_sha = hashlib.sha256(preset_p.read_bytes()).hexdigest()
        good_rc = {
            "preset_sha256": pr_sha,
            "warmup_steps": int(pr["training"]["warmup_steps"]),
            "epochs": int(pr["training"]["epochs"]),
            "world_size": int(pr["training"]["world_size"]),
            "micro_batch": int(pr["training"]["micro_batch"]),
            "gas": int(pr["training"]["gradient_accumulation"]),
            "global_batch": int(pr["training"]["global_batch"]),
            "allow_tf32": bool(pr["runtime"]["allow_tf32"]),
            "deterministic": bool(pr["runtime"]["deterministic"]),
            "compile_blocks_effective": bool(pr["runtime"]["compile_blocks"]),
            "reduce_dtype": str(pr["runtime"]["reduce_dtype"]),
            "state_dropout": float(pr["prompt"]["state_dropout"]),
            "dccm": {k: v for k, v in pr["dccm"].items() if k not in ("radial_beta_a", "radial_beta_b")},
            "radial_beta_a": float(pr["dccm"]["radial_beta_a"]),
            "radial_beta_b": float(pr["dccm"]["radial_beta_b"]),
            "peak_lr": 5e-5,
            "min_lr": 1e-6,
            "train_seed": 509,
        }
        (td_p / "RUN-CONTRACT.json").write_text(json.dumps({"contract": good_rc}), encoding="utf-8")
        assert _planner_run_matches_normative_contract(td_p, preset_path=preset_p, lr=5e-5, min_lr=1e-6, tseed=509)
        bad_bool_rc = dict(good_rc, epochs=True)
        (td_p / "RUN-CONTRACT.json").write_text(json.dumps({"contract": bad_bool_rc}), encoding="utf-8")
        assert not _planner_run_matches_normative_contract(td_p, preset_path=preset_p, lr=5e-5, min_lr=1e-6, tseed=509)
        bad_cmp_rc = dict(good_rc, compile_blocks_effective=True)
        (td_p / "RUN-CONTRACT.json").write_text(json.dumps({"contract": bad_cmp_rc}), encoding="utf-8")
        assert not _planner_run_matches_normative_contract(td_p, preset_path=preset_p, lr=5e-5, min_lr=1e-6, tseed=509)


def test_12_post_step1_gradient_isolation_and_4img_parity() -> None:
    af = _make_small_af()
    _activate_heads(af)
    af.train()
    d = _make_synth_inputs(B=2)
    lkv_f, lkv_a = af.encode_lang_kv_pair(d["wte"], d["instr_valid"])
    vv = torch.ones((2, DINO_TOTAL_TOKENS), dtype=torch.bool)
    tau = torch.tensor([0.25, 0.50], dtype=torch.float32)
    ph = torch.tensor([0.0, 1.0], dtype=torch.float32)
    gs = compute_soft_grip_from_p_open(d["p_open_10"])
    f_names = set(af.future_parameter_names())
    a_names = set(af.action_parameter_names())
    all_names = {n for n, _ in af.named_parameters()}
    assert f_names.isdisjoint(a_names) and (f_names | a_names) == all_names

    af.zero_grad(set_to_none=True)
    v_f, v_a = af.forward_velocity(
        F_s=d["F_0"], A_t=d["A_D_10"], s_tau=tau, t_tau=tau, Z_cur=d["Z_0"], F_0=d["F_0"],
        A_D_10=d["A_D_10"], g_soft_10=gs, state_cond=d["state_p0"], phase_bit=ph,
        vis_valid=vv, lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid_f=d["instr_valid"], lang_valid_a=d["instr_valid"],
        action_lambda=torch.ones((2,)),
    )
    v_a.pow(2).mean().backward()
    f_grad_from_a = sum(float(p.grad.abs().sum().item()) for n, p in af.named_parameters() if n in f_names and p.grad is not None)
    a_grad_from_a = sum(float(p.grad.abs().sum().item()) for n, p in af.named_parameters() if n in a_names and p.grad is not None)
    assert f_grad_from_a == 0.0 and a_grad_from_a > 0.0

    af.zero_grad(set_to_none=True)
    lkv_f2, lkv_a2 = af.encode_lang_kv_pair(d["wte"], d["instr_valid"])
    v_f2, _ = af.forward_velocity(
        F_s=d["F_0"], A_t=d["A_D_10"], s_tau=tau, t_tau=tau, Z_cur=d["Z_0"], F_0=d["F_0"],
        A_D_10=d["A_D_10"], g_soft_10=gs, state_cond=d["state_p0"], phase_bit=ph,
        vis_valid=vv, lang_kv_f=lkv_f2, lang_kv_a=lkv_a2, lang_valid_f=d["instr_valid"], lang_valid_a=d["instr_valid"],
        action_lambda=torch.ones((2,)),
    )
    v_f2.pow(2).mean().backward()
    a_grad_from_f = sum(float(p.grad.abs().sum().item()) for n, p in af.named_parameters() if n in a_names and p.grad is not None)
    f_grad_from_f = sum(float(p.grad.abs().sum().item()) for n, p in af.named_parameters() if n in f_names and p.grad is not None)
    assert a_grad_from_f == 0.0 and f_grad_from_f > 0.0
    assert af.f_intent_proj is not None and af.f_intent_proj.weight.grad is not None
    assert float(af.f_intent_proj.weight.grad.abs().sum().item()) > 0.0

    st0 = torch.rand((2, 3, 224, 224), generator=torch.Generator().manual_seed(3))
    wr0 = torch.rand((2, 3, 224, 224), generator=torch.Generator().manual_seed(4))
    st5 = torch.rand((2, 3, 224, 224), generator=torch.Generator().manual_seed(5))
    wr5 = torch.rand((2, 3, 224, 224), generator=torch.Generator().manual_seed(6))
    st10 = torch.rand((2, 3, 224, 224), generator=torch.Generator().manual_seed(7))
    wr10 = torch.rand((2, 3, 224, 224), generator=torch.Generator().manual_seed(8))
    is_p0 = torch.tensor([True, False])
    st_cur_in = torch.where(is_p0.view(2, 1, 1, 1), st0, st5)
    wr_cur_in = torch.where(is_p0.view(2, 1, 1, 1), wr0, wr5)
    a_sc, a_wc, a_s10, a_w10, dy_s1, dx_s1, dy_w1, dx_w1 = augment_pair_synced_images_v8(
        st_cur_in, wr_cur_in, st10, wr10, pad_static=10, pad_wrist=4, photometric_prob=0.0,
        generator=torch.Generator().manual_seed(77),
    )
    b_s0, b_w0, b_s5, b_w5, b_s10, b_w10, dy_s2, dx_s2, dy_w2, dx_w2 = augment_triple_synced_images_v8(
        st0, wr0, st5, wr5, st10, wr10, pad_static=10, pad_wrist=4, photometric_prob=0.0,
        generator=torch.Generator().manual_seed(77),
    )
    assert torch.equal(dy_s1, dy_s2) and torch.equal(dx_s1, dx_s2)
    assert torch.equal(dy_w1, dy_w2) and torch.equal(dx_w1, dx_w2)
    assert torch.equal(a_sc, torch.where(is_p0.view(2, 1, 1, 1), b_s0, b_s5))
    assert torch.equal(a_wc, torch.where(is_p0.view(2, 1, 1, 1), b_w0, b_w5))
    assert torch.equal(a_s10, b_s10) and torch.equal(a_w10, b_w10)


def test_13_unanchored_dp_and_deterministic_controller_rollout() -> None:
    ell = torch.tensor([[4.5, 0.2, -0.3, 0.4, -4.5, 0.1, 0.2, -0.1, 0.3, 0.4]], dtype=torch.float64)
    z = torch.tensor([[4.5, -1.2, 1.4, -1.5, -4.5, 2.0, -2.0, 2.0, -2.0, 2.0]], dtype=torch.float64)
    gd = torch.where(ell >= 0.0, torch.ones_like(ell), -torch.ones_like(ell))
    y_exec, st = decode_grip_exec5_unanchored_fp64(z, ell, gd, mode="dp", margin_m=0.5, tau_g=4.0, bound_c=4.0)
    assert y_exec.shape == (1, SUFFIX_LEN)
    assert st["n_highconf_violations"] == 0 and st["n_multiflip_out"] == 0
    assert float(y_exec[0, 0].item()) == 1.0 and float(y_exec[0, 4].item()) == -1.0

    z_tail_mod = z.clone()
    z_tail_mod[:, SUFFIX_LEN:] = -99.0
    y_exec2, _ = decode_grip_exec5_unanchored_fp64(z_tail_mod, ell, gd, mode="dp", margin_m=0.5, tau_g=4.0, bound_c=4.0)
    assert torch.equal(y_exec, y_exec2)

    af = _make_small_af()
    g = _make_small_g()
    _activate_heads(af, g)
    d = _make_synth_inputs(B=1, seed=2026)
    lkv_f, lkv_a = af.encode_lang_kv_pair(d["wte"], d["instr_valid"])
    ef = torch.randn_like(d["F_0"])
    for ph_const, ea_len in ((0.0, HORIZON), (1.0, SUFFIX_LEN)):
        ea = torch.randn((1, ea_len, MOTION_DIM))
        st_c = d["state_p0"] if ph_const == 0.0 else d["state_p5"]
        zc = d["Z_0"] if ph_const == 0.0 else d["Z_5"]

        def _ode_fn(f0: torch.Tensor, ad10: torch.Tensor, po10: torch.Tensor, z_in: torch.Tensor, s_in: torch.Tensor, ef_in: torch.Tensor, ea_in: torch.Tensor) -> torch.Tensor:
            _, a_out = af.sample_coupled_ode(
                F_0=f0, A_D_10=ad10, p_open_10=po10, Z_cur=z_in, state_cond=s_in,
                phase_bit=ph_const, lang_kv_f=lkv_f, lang_kv_a=lkv_a, lang_valid=d["instr_valid"],
                eps_F=ef_in, eps_A=ea_in, ode_grid=ODE_GRIDS_V8["k4_front"],
            )
            return a_out

        exp = torch._dynamo.explain(_ode_fn)(d["F_0"], d["A_D_10"], d["p_open_10"], zc, st_c, ef, ea)
        assert exp.graph_break_count == 0, f"Unexpected graph breaks for phase_bit={ph_const}: {exp.break_reasons}"

    def _run_controller_rollout(seed_base: int) -> List[np.ndarray]:
        ctrl = _make_mock_controller(af, g, d)
        ring: deque[Tuple[torch.Tensor, torch.Tensor]] = deque(maxlen=6)
        obs = _make_mock_obs(seed=seed_base, pose7=np.array([0.05, -0.05, 0.1, 0.0, 0.0, 0.0, 0.04], dtype=np.float64))
        ring.append(_extract_obs_state7_fp64(obs, torch.device("cpu")))
        executed: List[np.ndarray] = []
        for si, sub_steps in enumerate((7, 6)):
            bundle = None
            q5: Optional[np.ndarray] = None
            for s in range(sub_steps):
                p = s % HORIZON
                if p == 0:
                    prev5 = ring[0] if len(ring) == 6 else None
                    bundle, _, q5, _ = ctrl.create_plan_bundle(
                        obs, f"subtask_{si}", chunk_seed=seed_base + si * 1000 + s * 31, prev5_state=prev5
                    )
                elif p == 5:
                    assert bundle is not None
                    q5, _ = ctrl.refine_at_p5(bundle, obs)
                assert q5 is not None
                act = q5[p % SUFFIX_LEN].copy()
                executed.append(act)
                next_pose = obs["robot_obs"][:7].copy()
                next_pose[:6] += act[:6] * 0.01
                obs = _make_mock_obs(seed=seed_base + si * 100 + s + 1, pose7=next_pose)
                ring.append(_extract_obs_state7_fp64(obs, torch.device("cpu")))
        return executed

    r1 = _run_controller_rollout(2026)
    r2 = _run_controller_rollout(2026)
    assert len(r1) == 13 and len(r2) == 13
    for a1, a2 in zip(r1, r2):
        assert np.array_equal(a1, a2)


def main() -> None:
    tests = [
        test_01_true_10_5_slots_and_queue_isolation,
        test_02_pre_vs_post_solve_tail_causality,
        test_03_zero_command_and_history_bypass,
        test_04_state19_continuous_ring_and_hist_drop,
        test_05_early_stop_and_p5_skip,
        test_06_label_isolation_and_u3_online_synced_crops,
        test_07_invalid_p5_prefix_nan_isolation_and_native_parity,
        test_08_exact_25_25_50_weighting_and_gripper_50_50,
        test_09_global_pe_fixed_period_and_k4_front_timing,
        test_10_fp64_p64_ge_0p5_dz_zero_and_alpha_anti_double_scaling,
        test_11_bell_log2_endpoints_and_v3_contracts,
        test_12_post_step1_gradient_isolation_and_4img_parity,
        test_13_unanchored_dp_and_deterministic_controller_rollout,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} AF-V3.1 MANDATORY TESTS PASSED.", flush=True)


if __name__ == "__main__":
    main()
