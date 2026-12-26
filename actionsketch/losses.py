from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from actionsketch.model import AFv8PairedBridgeFlowModel
from actionsketch.schema import (
    ACTION_BINS,
    CALVIN_UNCLIPPED_SNR_REF_FULL,
    DINO_VIEW_TOKENS,
    GLOBAL_S_A_UNCLIPPED_FULL,
    HORIZON,
    MOTION_DIM,
    ODE_GRIDS_V8,
    ROT_XY_COND_JUMP_PROBS,
    SUFFIX_LEN,
    TAU_MAX_FP32,
    build_batched_shifted_2d_pe_fp32,
    compute_soft_grip_from_p_open,
)
from actionsketch.ttok import warp_dino_grid_subpatch_fp32


@torch.no_grad()
def augment_pair_synced_images_v8(
    st_cur: torch.Tensor,
    wr_cur: torch.Tensor,
    st10: torch.Tensor,
    wr10: torch.Tensor,
    *,
    pad_static: int = 10,
    pad_wrist: int = 4,
    photometric_prob: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    B = int(st_cur.shape[0])
    dev = st_cur.device

    def _apply_photometric(x0: torch.Tensor, x10: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if photometric_prob <= 0.0:
            return x0, x10
        u = torch.rand((B,), device=dev, generator=generator) < float(photometric_prob)
        if not bool(u.any().item()):
            return x0, x10
        gain = 1.0 + (torch.rand((B,), device=dev, generator=generator) * 0.20 - 0.10)
        bias = torch.rand((B,), device=dev, generator=generator) * 0.10 - 0.05
        gain = torch.where(u, gain, torch.ones_like(gain)).view(B, 1, 1, 1)
        bias = torch.where(u, bias, torch.zeros_like(bias)).view(B, 1, 1, 1)
        return (x0 * gain + bias).clamp(0.0, 1.0), (x10 * gain + bias).clamp(0.0, 1.0)

    st_cur, st10 = _apply_photometric(st_cur, st10)
    wr_cur, wr10 = _apply_photometric(wr_cur, wr10)

    def _shift_pair(
        x0: torch.Tensor, x10: torch.Tensor, pad: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if pad <= 0:
            z = torch.zeros((B,), device=dev, dtype=torch.float32)
            return x0, x10, z, z
        if x0.shape != x10.shape:
            raise ValueError(f"_shift_pair shape mismatch: {x0.shape}, {x10.shape}")
        H, W = int(x0.shape[2]), int(x0.shape[3])
        if H != 224 or W != 224:
            raise ValueError(f"_shift_pair expects 224x224 inputs, got {H}x{W}")
        oy = torch.randint(0, 2 * pad + 1, (B,), device=dev, generator=generator)
        ox = torch.randint(0, 2 * pad + 1, (B,), device=dev, generator=generator)
        dy_i = oy - pad
        dx_i = ox - pad
        ys = (torch.arange(H, device=dev, dtype=torch.long).view(1, H) + dy_i.view(B, 1)).clamp(0, H - 1)
        xs = (torch.arange(W, device=dev, dtype=torch.long).view(1, W) + dx_i.view(B, 1)).clamp(0, W - 1)
        b_idx = torch.arange(B, device=dev, dtype=torch.long).view(B, 1, 1)
        y_idx = ys.view(B, H, 1)
        x_idx = xs.view(B, 1, W)

        def _gather_hw(x: torch.Tensor) -> torch.Tensor:
            return x.permute(0, 2, 3, 1)[b_idx, y_idx, x_idx].permute(0, 3, 1, 2).contiguous()

        return _gather_hw(x0), _gather_hw(x10), dy_i.to(torch.float32), dx_i.to(torch.float32)

    st_cur, st10, dy_s, dx_s = _shift_pair(st_cur, st10, int(pad_static))
    wr_cur, wr10, dy_w, dx_w = _shift_pair(wr_cur, wr10, int(pad_wrist))
    return st_cur, wr_cur, st10, wr10, dy_s, dx_s, dy_w, dx_w


@torch.no_grad()
def augment_triple_synced_images_v8(
    st0: torch.Tensor,
    wr0: torch.Tensor,
    st5: torch.Tensor,
    wr5: torch.Tensor,
    st10: torch.Tensor,
    wr10: torch.Tensor,
    *,
    pad_static: int = 10,
    pad_wrist: int = 4,
    photometric_prob: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    B = int(st0.shape[0])
    dev = st0.device

    def _apply_photometric(x0: torch.Tensor, x5: torch.Tensor, x10: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if photometric_prob <= 0.0:
            return x0, x5, x10
        u = torch.rand((B,), device=dev, generator=generator) < float(photometric_prob)
        if not bool(u.any().item()):
            return x0, x5, x10
        gain = 1.0 + (torch.rand((B,), device=dev, generator=generator) * 0.20 - 0.10)
        bias = torch.rand((B,), device=dev, generator=generator) * 0.10 - 0.05
        gain = torch.where(u, gain, torch.ones_like(gain)).view(B, 1, 1, 1)
        bias = torch.where(u, bias, torch.zeros_like(bias)).view(B, 1, 1, 1)
        return (
            (x0 * gain + bias).clamp(0.0, 1.0),
            (x5 * gain + bias).clamp(0.0, 1.0),
            (x10 * gain + bias).clamp(0.0, 1.0),
        )

    st0, st5, st10 = _apply_photometric(st0, st5, st10)
    wr0, wr5, wr10 = _apply_photometric(wr0, wr5, wr10)

    def _shift_triple(
        x0: torch.Tensor, x5: torch.Tensor, x10: torch.Tensor, pad: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if pad <= 0:
            z = torch.zeros((B,), device=dev, dtype=torch.float32)
            return x0, x5, x10, z, z
        if not (x0.shape == x5.shape == x10.shape):
            raise ValueError(f"_shift_triple shape mismatch: {x0.shape}, {x5.shape}, {x10.shape}")
        H, W = int(x0.shape[2]), int(x0.shape[3])
        if H != 224 or W != 224:
            raise ValueError(f"_shift_triple expects 224x224 inputs, got {H}x{W}")
        oy = torch.randint(0, 2 * pad + 1, (B,), device=dev, generator=generator)
        ox = torch.randint(0, 2 * pad + 1, (B,), device=dev, generator=generator)
        dy_i = oy - pad
        dx_i = ox - pad
        ys = (torch.arange(H, device=dev, dtype=torch.long).view(1, H) + dy_i.view(B, 1)).clamp(0, H - 1)
        xs = (torch.arange(W, device=dev, dtype=torch.long).view(1, W) + dx_i.view(B, 1)).clamp(0, W - 1)
        b_idx = torch.arange(B, device=dev, dtype=torch.long).view(B, 1, 1)
        y_idx = ys.view(B, H, 1)
        x_idx = xs.view(B, 1, W)

        def _gather_hw(x: torch.Tensor) -> torch.Tensor:
            return x.permute(0, 2, 3, 1)[b_idx, y_idx, x_idx].permute(0, 3, 1, 2).contiguous()

        return _gather_hw(x0), _gather_hw(x5), _gather_hw(x10), dy_i.to(torch.float32), dx_i.to(torch.float32)

    st0, st5, st10, dy_s, dx_s = _shift_triple(st0, st5, st10, int(pad_static))
    wr0, wr5, wr10, dy_w, dx_w = _shift_triple(wr0, wr5, wr10, int(pad_wrist))
    return st0, wr0, st5, wr5, st10, wr10, dy_s, dx_s, dy_w, dx_w


@torch.no_grad()
def optional_rot12_anchor_corrupt_v8(
    A_D: torch.Tensor,
    *,
    prob_corrupt: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    if prob_corrupt <= 0.0:
        return A_D
    B, T, _ = A_D.shape
    dev = A_D.device
    active = torch.rand((B,), device=dev, generator=generator) < float(prob_corrupt)
    if not bool(active.any().item()):
        return A_D

    bins = torch.round((A_D.double() + 1.0) * 8.0 - 0.5).clamp(0, ACTION_BINS - 1).long()
    cond_probs = torch.tensor(
        [0.35, 0.35, 0.35, ROT_XY_COND_JUMP_PROBS[0], ROT_XY_COND_JUMP_PROBS[1], 0.35],
        device=dev,
        dtype=torch.float32,
    ).view(1, 1, 6)
    u_hit = torch.rand((B, T, MOTION_DIM), device=dev, generator=generator) < cond_probs
    u_hit = u_hit & active.view(B, 1, 1)
    sgn = torch.where(torch.rand((B, T, MOTION_DIM), device=dev, generator=generator) < 0.5, -1, 1)
    mag2 = torch.where(torch.rand((B, T, MOTION_DIM), device=dev, generator=generator) < 0.20, 2, 1)
    is_rot_xy = torch.tensor([0, 0, 0, 1, 1, 0], device=dev, dtype=torch.bool).view(1, 1, 6)
    mag = torch.where(is_rot_xy, torch.ones_like(mag2), mag2)
    delta = torch.where(u_hit, sgn * mag, torch.zeros_like(sgn))
    new_bins = (bins + delta).clamp(0, ACTION_BINS - 1)
    centers = (-0.9375 + 0.125 * new_bins.double()).to(torch.float32)
    return centers.contiguous()


def compute_v8_paired_bridge_loss(
    model: AFv8PairedBridgeFlowModel,
    *,
    Z_10: torch.Tensor,
    F_0_canon: torch.Tensor,
    dy_s: torch.Tensor,
    dx_s: torch.Tensor,
    dy_w: torch.Tensor,
    dx_w: torch.Tensor,
    A_D_10: torch.Tensor,
    p_open_10: torch.Tensor,
    A_target_0: torch.Tensor,
    A_target_5: torch.Tensor,
    state_p0: torch.Tensor,
    state_p5: torch.Tensor,
    instr_wte: torch.Tensor,
    instr_valid: torch.Tensor,
    Z_cur: Optional[torch.Tensor] = None,
    Z_0: Optional[torch.Tensor] = None,
    Z_5: Optional[torch.Tensor] = None,
    is_pair0_override: Optional[torch.Tensor] = None,
    vis_valid: Optional[torch.Tensor] = None,
    action_dim_valid: Optional[torch.Tensor] = None,
    action_dim_valid_0: Optional[torch.Tensor] = None,
    action_s_a: Optional[Sequence[float]] = None,
    p_pair0: float = 0.5,
    p_diag: float = 0.30,
    shared_continuous_tau: bool = False,
    prob_action_corrupt: float = 0.0,
    m_d_drop_prob: float = 0.10,
    lambda_a: float = 1.0,
    action_loss_scale_mode: str = "two_sa_lambda_ref",
    action_lambda_mode: str = "wide_u_pos_v87",
    action_lambda_min: float = 0.50,
    action_lambda_max: float = 1.00,
    action_lambda_full_prob: float = 0.40,
    snr_diag_prob: float = 0.0,
    uniform_diag_prob: float = 0.70,
    causal_offdiag_st: bool = False,
    snr_ref: float = CALVIN_UNCLIPPED_SNR_REF_FULL,
    ode_grid_name: str = "k4_front",
    generator: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    B = int(Z_10.shape[0])
    dev = Z_10.device
    dev_type = "cuda" if dev.type == "cuda" else "cpu"

    with torch.autocast(dev_type, enabled=False):
        if (not math.isfinite(float(p_pair0))) or float(p_pair0) < 0.0 or float(p_pair0) >= 1.0:
            raise ValueError(f"p_pair0 must be finite in [0, 1), got {p_pair0!r}")
        if (not math.isfinite(float(lambda_a))) or float(lambda_a) <= 0.0:
            raise ValueError(f"lambda_a must be finite > 0, got {lambda_a!r}")
        if (not math.isfinite(float(m_d_drop_prob))) or float(m_d_drop_prob) < 0.0 or float(m_d_drop_prob) > 1.0:
            raise ValueError(f"m_d_drop_prob must be finite in [0, 1], got {m_d_drop_prob!r}")
        if action_lambda_mode not in ("off", "safe_u_pos", "wide_u_pos_v87"):
            raise ValueError(f"Unknown action_lambda_mode={action_lambda_mode!r}")
        if (action_lambda_mode != "off") != bool(model.cfg.action_lambda_cond):
            raise ValueError(
                f"action_lambda_mode={action_lambda_mode!r} disagrees with model.cfg.action_lambda_cond={model.cfg.action_lambda_cond!r}!"
            )
        if action_lambda_mode == "safe_u_pos":
            if (not math.isfinite(float(action_lambda_min))) or float(action_lambda_min) <= 0.0 or float(action_lambda_min) >= 1.0:
                raise ValueError(f"action_lambda_min must be in (0, 1), got {action_lambda_min!r}")
            if (not math.isfinite(float(action_lambda_full_prob))) or float(action_lambda_full_prob) < 0.0 or float(action_lambda_full_prob) > 1.0:
                raise ValueError(f"action_lambda_full_prob must be in [0, 1], got {action_lambda_full_prob!r}")
        elif action_lambda_mode == "wide_u_pos_v87":
            if (not math.isfinite(float(action_lambda_min))) or (not math.isfinite(float(action_lambda_max))) or float(action_lambda_min) <= 0.0 or float(action_lambda_min) >= float(action_lambda_max):
                raise ValueError(f"wide_u_pos_v87 requires 0 < lam_min < lam_max, got [{action_lambda_min!r}, {action_lambda_max!r}]")
            if float(action_lambda_min) > 1.0 or float(action_lambda_max) < 1.0:
                raise ValueError(f"wide_u_pos_v87 expects [lam_min, lam_max] to cover 1.0, got [{action_lambda_min!r}, {action_lambda_max!r}]")
            if (not math.isfinite(float(action_lambda_full_prob))) or float(action_lambda_full_prob) < 0.0 or float(action_lambda_full_prob) > 1.0:
                raise ValueError(f"action_lambda_full_prob must be in [0, 1], got {action_lambda_full_prob!r}")
            if action_s_a is None:
                raise ValueError("wide_u_pos_v87 requires explicit action_s_a calibration!")
        if (not math.isfinite(float(p_diag))) or float(p_diag) < 0.0 or float(p_diag) > 1.0:
            raise ValueError(f"p_diag={p_diag!r} must be finite in [0, 1]")
        if (not math.isfinite(float(snr_diag_prob))) or float(snr_diag_prob) < 0.0:
            raise ValueError(f"snr_diag_prob={snr_diag_prob!r} must be finite and >= 0")
        if (not math.isfinite(float(uniform_diag_prob))) or float(uniform_diag_prob) < 0.0:
            raise ValueError(f"uniform_diag_prob={uniform_diag_prob!r} must be finite and >= 0")
        if float(p_diag) + float(snr_diag_prob) + float(uniform_diag_prob) > 1.0 + 1e-9:
            raise ValueError(
                f"p_diag={p_diag!r} + snr_diag_prob={snr_diag_prob!r} + uniform_diag_prob={uniform_diag_prob!r} exceeds 1.0!"
            )
        if float(snr_diag_prob) > 0.0:
            if shared_continuous_tau:
                raise ValueError("Cannot combine snr_diag_prob > 0 with shared_continuous_tau=True!")
            if (not math.isfinite(float(snr_ref))) or float(snr_ref) <= 0.0:
                raise ValueError(f"snr_ref must be finite and > 0, got {snr_ref!r}")
        if float(uniform_diag_prob) > 0.0 and shared_continuous_tau:
            raise ValueError("Cannot combine uniform_diag_prob > 0 with shared_continuous_tau=True!")
        if bool(model.cfg.single_tau_cond):
            if float(p_diag) + float(snr_diag_prob) + float(uniform_diag_prob) < 1.0 - 1e-9 and (not shared_continuous_tau):
                raise ValueError("single_tau_cond=True requires 100% diagonal tau sampling (p_diag + snr_diag_prob + uniform_diag_prob == 1.0 or shared_continuous_tau=True)!")
        if action_loss_scale_mode == "two_sa_lambda_ref" and action_s_a is None:
            raise ValueError("action_loss_scale_mode='two_sa_lambda_ref' requires explicit action_s_a!")
        if (action_dim_valid is None) != (action_dim_valid_0 is None):
            raise ValueError("action_dim_valid and action_dim_valid_0 must be passed together!")

        use_pair0 = float(p_pair0) > 0.0
        if is_pair0_override is not None:
            is_pair0 = is_pair0_override.to(device=dev, dtype=torch.bool).reshape(B)
        elif use_pair0:
            is_pair0 = torch.rand((B,), device=dev, generator=generator) < float(p_pair0)
        else:
            is_pair0 = torch.zeros((B,), device=dev, dtype=torch.bool)
        is_pair5 = ~is_pair0
        phase_bit = is_pair5.to(torch.float32)

        if vis_valid is None:
            vis_valid_eff = torch.ones((B, 2 * DINO_VIEW_TOKENS), device=dev, dtype=torch.bool)
        else:
            vis_valid_eff = vis_valid.to(device=dev, dtype=torch.bool)
        vv3 = vis_valid_eff.unsqueeze(-1)
        Z_10_s = torch.where(vv3, Z_10, torch.zeros_like(Z_10))
        F_0_canon_s = torch.where(vv3, F_0_canon, torch.zeros_like(F_0_canon))
        F_0_warped = warp_dino_grid_subpatch_fp32(F_0_canon_s, dy_s, dx_s, dy_w, dx_w)

        if Z_cur is not None:
            Z_cur_s = torch.where(vv3, Z_cur, torch.zeros_like(Z_cur))
            Z_0_s = torch.where(vv3, Z_0, torch.zeros_like(Z_0)) if Z_0 is not None else None
        else:
            if Z_0 is None or Z_5 is None:
                raise ValueError("Must pass either Z_cur or both Z_0 and Z_5 to compute_v8_paired_bridge_loss!")
            Z_0_s = torch.where(vv3, Z_0, torch.zeros_like(Z_0))
            Z_5_s = torch.where(vv3, Z_5, torch.zeros_like(Z_5))
            Z_cur_s = torch.where(is_pair0[:, None, None], Z_0_s, Z_5_s) if (use_pair0 or is_pair0_override is not None) else Z_5_s

        if model.cfg.route_mode == "route2_z5":
            F_0_base = Z_cur_s
        elif model.cfg.route_mode == "route1_delta":
            if Z_0_s is None:
                raise ValueError("route1_delta requires Z_0!")
            F_0_base = torch.where(vv3, Z_0_s + F_0_warped, torch.zeros_like(Z_0_s))
        else:
            F_0_base = F_0_warped
        pe_f = build_batched_shifted_2d_pe_fp32(
            dy_s, dx_s, dy_w, dx_w, model.cfg.d_future, base_pe_zero=model.pe_future_zero
        )

        F_1 = Z_10_s

        s_raw = torch.rand((B,), device=dev, generator=generator).clamp_max(TAU_MAX_FP32)
        t_tau_indep = torch.rand((B,), device=dev, generator=generator).clamp_max(TAU_MAX_FP32)
        if shared_continuous_tau or bool(model.cfg.single_tau_cond):
            s_tau, t_tau = s_raw, s_raw
        elif bool(causal_offdiag_st):
            s_tau = torch.minimum(s_raw, t_tau_indep)
            t_tau = torch.maximum(s_raw, t_tau_indep)
        else:
            s_tau, t_tau = s_raw, t_tau_indep
        nodes = torch.tensor(ODE_GRIDS_V8[ode_grid_name][:-1], device=dev, dtype=torch.float32)
        u_diag = torch.rand((B,), device=dev, generator=generator)
        use_diag = u_diag < float(p_diag)
        node_idx = torch.randint(0, len(nodes), (B,), device=dev, generator=generator)
        diag_val = nodes[node_idx]
        s_tau = torch.where(use_diag, diag_val, s_tau)
        t_tau = torch.where(use_diag, diag_val, t_tau)

        dual_h = bool(getattr(model.cfg, "dual_horizon_10_5", False))
        p_open_eff = p_open_10
        if dual_h:
            slot_idx_p = torch.arange(HORIZON, device=dev).unsqueeze(0)
            slot_valid_p = (~is_pair5[:, None]) | (slot_idx_p >= SUFFIX_LEN)
            p_open_eff = torch.where(slot_valid_p, p_open_10, torch.full_like(p_open_10, 0.5))
        g_soft_10 = compute_soft_grip_from_p_open(p_open_eff)
        g_cond_keep: Optional[torch.Tensor] = None
        if float(m_d_drop_prob) > 0.0:
            g_cond_keep = torch.rand((B,), device=dev, generator=generator) >= float(m_d_drop_prob)

        eps_F = torch.randn(F_0_base.shape, device=dev, dtype=torch.float32, generator=generator)
        sig_F = float(model.cfg.sigma_f)
        sig_A = model.sigma_a_vec.to(device=dev, dtype=torch.float32).view(1, 1, MOTION_DIM)

        F_tilde_0 = F_0_base + sig_F * eps_F
        U_F = F_1 - F_tilde_0

        if dual_h:
            slot_idx = torch.arange(HORIZON, device=dev).unsqueeze(0)
            slot_valid = (~is_pair5[:, None]) | (slot_idx >= SUFFIX_LEN)
            A_D_10_eff = optional_rot12_anchor_corrupt_v8(A_D_10, prob_corrupt=prob_action_corrupt, generator=generator)
            A_D_active = torch.where(slot_valid.unsqueeze(-1), A_D_10_eff, torch.zeros_like(A_D_10_eff))
            A_star_10 = torch.cat([A_target_0, A_target_5], dim=1)
            if action_dim_valid is not None:
                assert action_dim_valid_0 is not None
                adv_10 = torch.cat([action_dim_valid_0.to(device=dev, dtype=torch.bool), action_dim_valid.to(device=dev, dtype=torch.bool)], dim=1)
                eff_act_mask = slot_valid.unsqueeze(-1) & adv_10
            else:
                eff_act_mask = slot_valid.unsqueeze(-1).expand(B, HORIZON, MOTION_DIM)
            A_star_safe = torch.where(eff_act_mask, A_star_10, A_D_active)
            eps_A = torch.randn((B, HORIZON, MOTION_DIM), device=dev, dtype=torch.float32, generator=generator)
        else:
            has_p0_branch = bool(use_pair0 or (is_pair0_override is not None))
            A_D_0 = A_D_10[:, :SUFFIX_LEN, :]
            A_D_5 = A_D_10[:, SUFFIX_LEN:, :]
            A_D_sel = torch.where(is_pair0[:, None, None], A_D_0, A_D_5) if has_p0_branch else A_D_5
            A_D_active = optional_rot12_anchor_corrupt_v8(A_D_sel, prob_corrupt=prob_action_corrupt, generator=generator)
            if prob_action_corrupt > 0.0:
                A_D_10_eff = torch.cat(
                    [
                        torch.where(is_pair0[:, None, None], A_D_active, A_D_0),
                        torch.where(is_pair5[:, None, None], A_D_active, A_D_5),
                    ],
                    dim=1,
                )
            else:
                A_D_10_eff = A_D_10
            A_star_sel = torch.where(is_pair0[:, None, None], A_target_0, A_target_5) if has_p0_branch else A_target_5
            if action_dim_valid is not None:
                adv5_b = action_dim_valid.to(device=dev, dtype=torch.bool)
                assert action_dim_valid_0 is not None
                adv0_b = action_dim_valid_0.to(device=dev, dtype=torch.bool)
                eff_act_mask = torch.where(is_pair0[:, None, None], adv0_b, adv5_b) if has_p0_branch else adv5_b
            else:
                eff_act_mask = torch.ones((B, SUFFIX_LEN, MOTION_DIM), device=dev, dtype=torch.bool)
            A_star_safe = torch.where(eff_act_mask, A_star_sel, A_D_active)
            eps_A = torch.randn((B, SUFFIX_LEN, MOTION_DIM), device=dev, dtype=torch.float32, generator=generator)

        if action_lambda_mode in ("safe_u_pos", "wide_u_pos_v87"):
            u_lam_full = torch.rand((B,), device=dev, generator=generator)
            u_lam_cont = torch.rand((B,), device=dev, generator=generator)
            lam_hi = 1.0 if action_lambda_mode == "safe_u_pos" else float(action_lambda_max)
            lam_cont = float(action_lambda_min) + (lam_hi - float(action_lambda_min)) * u_lam_cont
            action_lambda_row: Optional[torch.Tensor] = torch.where(
                u_lam_full < float(action_lambda_full_prob),
                torch.ones((B,), device=dev, dtype=torch.float32),
                lam_cont,
            )
            A_tilde_0 = A_D_active + (action_lambda_row.view(B, 1, 1) * sig_A) * eps_A
        else:
            action_lambda_row = None
            A_tilde_0 = A_D_active + sig_A * eps_A
        if dual_h:
            A_tilde_0 = torch.where(eff_act_mask, A_tilde_0, torch.zeros_like(A_tilde_0))

        if float(snr_diag_prob) > 0.0:
            use_snr_diag = (u_diag >= float(p_diag)) & (u_diag < float(p_diag + snr_diag_prob))
            lam_for_t = action_lambda_row if action_lambda_row is not None else torch.ones((B,), device=dev, dtype=torch.float32)
            u_snr = t_tau_indep
            t_shift = (
                lam_for_t * u_snr / (float(snr_ref) * (1.0 - u_snr) + lam_for_t * u_snr).clamp_min(1e-12)
            ).clamp(0.0, TAU_MAX_FP32)
            s_tau = torch.where(use_snr_diag, t_shift, s_tau)
            t_tau = torch.where(use_snr_diag, t_shift, t_tau)
        if float(uniform_diag_prob) > 0.0:
            lo_u = float(p_diag) + float(snr_diag_prob)
            hi_u = lo_u + float(uniform_diag_prob)
            use_uniform_diag = (u_diag >= lo_u) & (u_diag < hi_u)
            s_tau = torch.where(use_uniform_diag, s_raw, s_tau)
            t_tau = torch.where(use_uniform_diag, s_raw, t_tau)

        s3 = s_tau.view(B, 1, 1)
        F_s = (1.0 - s3) * F_tilde_0 + s3 * F_1
        t3 = t_tau.view(B, 1, 1)
        A_t = (1.0 - t3) * A_tilde_0 + t3 * A_star_safe
        U_A = A_star_safe - A_tilde_0
        if dual_h:
            A_t = torch.where(eff_act_mask, A_t, torch.zeros_like(A_t))
            U_A = torch.where(eff_act_mask, U_A, torch.zeros_like(U_A))

        state_cond = torch.where(is_pair0[:, None], state_p0, state_p5) if (use_pair0 or is_pair0_override is not None) else state_p5

        lang_kv_f, lang_kv_a = model.encode_lang_kv_pair(instr_wte, instr_valid)
        v_F, v_A = model.forward_velocity(
            F_s=F_s,
            A_t=A_t,
            s_tau=s_tau,
            t_tau=t_tau,
            Z_cur=Z_cur_s,
            F_0=F_0_base,
            A_D_10=A_D_10_eff,
            g_soft_10=g_soft_10,
            state_cond=state_cond,
            phase_bit=phase_bit,
            vis_valid=vis_valid_eff,
            lang_kv_f=lang_kv_f,
            lang_kv_a=lang_kv_a,
            lang_valid_f=instr_valid,
            lang_valid_a=instr_valid,
            pe_f=pe_f,
            action_lambda=action_lambda_row,
            g_cond_keep=g_cond_keep,
        )

        f_scale_sq = max(1e-6, (2.0 * sig_F) ** 2)
        r_f = torch.where(vv3, v_F - U_F, torch.zeros_like(v_F))
        err_F_sq = r_f.pow(2) / f_scale_sq
        d_feat = float(v_F.shape[-1])
        m_s = vis_valid_eff[:, :DINO_VIEW_TOKENS]
        m_w = vis_valid_eff[:, DINO_VIEW_TOKENS:]
        loss_F_s = err_F_sq[:, :DINO_VIEW_TOKENS].sum(dim=(1, 2)) / (m_s.sum(dim=1).clamp_min(1).float() * d_feat)
        loss_F_w = err_F_sq[:, DINO_VIEW_TOKENS:].sum(dim=(1, 2)) / (m_w.sum(dim=1).clamp_min(1).float() * d_feat)
        has_s = (m_s.sum(dim=1) > 0).float()
        has_w = (m_w.sum(dim=1) > 0).float()
        has_any_v = ((has_s + has_w) > 0.0).float()
        loss_F_row = (loss_F_s * has_s + loss_F_w * has_w) / (has_s + has_w).clamp_min(1.0)

        world = 1
        n_f_local = has_any_v.sum().detach()
        n_f_global = n_f_local.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(n_f_global, op=dist.ReduceOp.SUM)
            world = dist.get_world_size()
        scale_f = torch.where(
            n_f_global > 0.0,
            float(world) / n_f_global.clamp_min(1.0),
            torch.zeros_like(n_f_global),
        )
        loss_F = (loss_F_row * has_any_v).sum() * scale_f

        r_a = torch.where(eff_act_mask, v_A - U_A, torch.zeros_like(v_A))
        s_a_ref = tuple(float(x) for x in (action_s_a if action_s_a is not None else GLOBAL_S_A_UNCLIPPED_FULL))
        if len(s_a_ref) != MOTION_DIM or any((not (x > 0.0 and x < float("inf"))) for x in s_a_ref):
            raise ValueError(f"Invalid action_s_a={s_a_ref!r}: must have {MOTION_DIM} finite positive elements!")
        if action_loss_scale_mode == "two_sa":
            a_denom = (2.0 * torch.tensor(s_a_ref, device=dev, dtype=torch.float32)).view(1, 1, MOTION_DIM)
        elif action_loss_scale_mode == "sigma_a":
            a_denom = sig_A
        elif action_loss_scale_mode == "two_sa_lambda_ref":
            sa_t = torch.tensor(s_a_ref, device=dev, dtype=torch.float32).view(1, 1, MOTION_DIM)
            lm_3 = action_lambda_row.view(B, 1, 1) if action_lambda_row is not None else torch.ones((B, 1, 1), device=dev, dtype=torch.float32)
            a_denom = 2.0 * sa_t * torch.sqrt((sa_t.square() + (lm_3 * sig_A).square()) / (sa_t.square() + sig_A.square()))
        else:
            raise ValueError(f"Unknown action_loss_scale_mode={action_loss_scale_mode!r}")

        sq_a = torch.where(eff_act_mask, (r_a / a_denom).pow(2), torch.zeros_like(r_a))
        row_valid_cnt = eff_act_mask.float().sum(dim=(1, 2))
        row_has_valid = (row_valid_cnt > 0.0).float()
        row_loss_A = sq_a.sum(dim=(1, 2)) / row_valid_cnt.clamp_min(1.0)
        n_act_rows_local = row_has_valid.sum().detach()
        n_act_rows_global = n_act_rows_local.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(n_act_rows_global, op=dist.ReduceOp.SUM)
        scale_act_rows = torch.where(
            n_act_rows_global > 0.0,
            float(world) / n_act_rows_global.clamp_min(1.0),
            torch.zeros_like(n_act_rows_global),
        )
        loss_A = (row_loss_A * row_has_valid).sum() * scale_act_rows
        err_A_sum_local = (row_loss_A * row_has_valid).sum().detach()
        loss_A_scalar_sum = sq_a.sum().detach()
        n_act_local = row_valid_cnt.sum().detach()

        total_loss = loss_F + float(lambda_a) * loss_A

        pair0_mask = is_pair0[:, None, None] & eff_act_mask
        pair5_mask = is_pair5[:, None, None] & eff_act_mask
        sq_a_det = sq_a.detach()
        loss_A_p0_scalar_sum = torch.where(pair0_mask, sq_a_det, torch.zeros_like(sq_a_det)).sum()
        loss_A_p5_scalar_sum = torch.where(pair5_mask, sq_a_det, torch.zeros_like(sq_a_det)).sum()
        n_act_p0 = pair0_mask.float().sum().detach()
        n_act_p5 = pair5_mask.float().sum().detach()
        if dual_h:
            p0_head_mask = pair0_mask[:, :SUFFIX_LEN, :]
            p0_tail_mask = pair0_mask[:, SUFFIX_LEN:, :]
            loss_A_p0_head5_sum = torch.where(p0_head_mask, sq_a_det[:, :SUFFIX_LEN, :], torch.zeros_like(sq_a_det[:, :SUFFIX_LEN, :])).sum()
            loss_A_p0_tail5_sum = torch.where(p0_tail_mask, sq_a_det[:, SUFFIX_LEN:, :], torch.zeros_like(sq_a_det[:, SUFFIX_LEN:, :])).sum()
            n_act_p0_head5 = p0_head_mask.float().sum().detach()
            n_act_p0_tail5 = p0_tail_mask.float().sum().detach()
        else:
            loss_A_p0_head5_sum = loss_A_p0_scalar_sum
            loss_A_p0_tail5_sum = torch.zeros((), device=dev, dtype=torch.float32)
            n_act_p0_head5 = n_act_p0
            n_act_p0_tail5 = torch.zeros((), device=dev, dtype=torch.float32)
        zero_s = torch.zeros((), device=dev, dtype=torch.float32)
        return {
            "loss": total_loss,
            "loss_F": loss_F.detach(),
            "loss_F_pair_sum": (loss_F_row * has_any_v).detach().sum(),
            "loss_F_wm_sum": zero_s,
            "loss_A_sum": err_A_sum_local,
            "loss_A_scalar_sum": loss_A_scalar_sum,
            "loss_A_p0_scalar_sum": loss_A_p0_scalar_sum,
            "loss_A_p5_scalar_sum": loss_A_p5_scalar_sum,
            "loss_A_p0_head5_sum": loss_A_p0_head5_sum,
            "loss_A_p0_tail5_sum": loss_A_p0_tail5_sum,
            "n_act": n_act_local,
            "n_act_p0": n_act_p0,
            "n_act_p5": n_act_p5,
            "n_act_p0_head5": n_act_p0_head5,
            "n_act_p0_tail5": n_act_p0_tail5,
            "loss_g_sum": zero_s,
            "n_f_valid": n_f_local,
            "n_f_global": n_f_global.detach(),
            "n_paired": n_act_rows_local,
            "n_pair0": is_pair0.float().sum().detach(),
            "n_pair5": is_pair5.float().sum().detach(),
            "n_paired_global": n_act_rows_global.detach(),
            "n_wm": zero_s,
            "n_wm_05": zero_s,
            "n_wm_510": zero_s,
            "n_wm_reassigned": zero_s,
        }
