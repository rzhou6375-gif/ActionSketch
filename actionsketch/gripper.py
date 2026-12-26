from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from actionsketch.model import AffineFreeFP32RMSNorm, _safe_sdpa_group
from actionsketch.schema import (
    DINO_FEAT_DIM,
    DINO_TOTAL_TOKENS,
    DINO_VIEW_TOKENS,
    HORIZON,
    LLADA_WTE_DIM,
    MOTION_DIM,
    PE_TARGET_RMS,
    SUFFIX_LEN,
    build_1d_pe_fixed_period_fp32,
    build_1d_pe_fp32,
    build_2d_dualview_pe_fp32,
    build_batched_shifted_2d_pe_fp32,
)


GRIPPER_SCHEMA_VERSION = "af_v8_gripper_ga_v1"
GRIPPER_SCHEMA_VERSION_V2 = "af_v9_gripper_ga_v2_dual_width"
GRIPPER_SCHEMA_VERSION_V3 = "af_v31_gripper_u3_online_10_5"
SEED_ALGO_VERSION_V2 = "v2_6group_knuth30_even_odd_v1"
SEED_ALGO_VERSION_V3 = "v3_u3_online_dual_phase_v1"


@dataclass(frozen=True)
class AFv8GripperConfig:
    d_model: int = 256
    num_heads: int = 4
    head_dim: int = 64
    num_layers: int = 2
    ffn_dim: int = 1024
    dropout: float = 0.10
    vis_drop: float = 0.10
    lang_drop: float = 0.10
    static_view_drop: float = 0.30
    bound_c: float = 4.0
    prior_clip: float = 12.0
    prior_eps: float = 1e-6
    reg_delta_l2: float = 1e-3
    use_lang_1d_pe: bool = False
    lang_pe_mode: str = "postnorm_perhead"
    use_phase_bit: bool = False
    use_proprio_width: bool = False
    dual_horizon_10_5: bool = False


def compute_ell_g_prior_from_p_open_fp64(
    p_open: torch.Tensor,
    *,
    prior_eps: float = 1e-6,
    prior_clip: float = 12.0,
) -> torch.Tensor:
    dev_type = "cuda" if p_open.device.type == "cuda" else "cpu"
    with torch.autocast(dev_type, enabled=False):
        if not torch.isfinite(p_open).all():
            raise FloatingPointError("Non-finite p_open in compute_ell_g_prior_from_p_open_fp64!")
        if bool(((p_open < 0.0) | (p_open > 1.0)).any().item()):
            raise ValueError(f"p_open out of [0, 1]: min={float(p_open.min())}, max={float(p_open.max())}")
        p64 = p_open.to(torch.float32).to(torch.float64)
        pc = p64.clamp(float(prior_eps), 1.0 - float(prior_eps))
        ell64 = torch.log(pc / (1.0 - pc)).clamp(-float(prior_clip), float(prior_clip))
        return ell64


class _GripperCrossAttnBlock(nn.Module):

    def __init__(self, d_model: int, num_heads: int, head_dim: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        assert num_heads * head_dim == d_model
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)

        self.norm1 = AffineFreeFP32RMSNorm()
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = AffineFreeFP32RMSNorm()
        self.k_norm = AffineFreeFP32RMSNorm()
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop_attn = nn.Dropout(float(dropout))

        self.norm2 = AffineFreeFP32RMSNorm()
        self.ffn_fc1 = nn.Linear(d_model, ffn_dim, bias=False)
        self.drop_ffn_mid = nn.Dropout(float(dropout))
        self.ffn_fc2 = nn.Linear(ffn_dim, d_model, bias=False)
        self.drop_ffn_out = nn.Dropout(float(dropout))

    def forward(
        self,
        x: torch.Tensor,
        *,
        vis_kv: Tuple[torch.Tensor, torch.Tensor],
        vis_valid: torch.Tensor,
        lang_kv: Tuple[torch.Tensor, torch.Tensor],
        lang_valid: torch.Tensor,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        nh, hd = self.num_heads, self.head_dim
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, T, nh, hd)).transpose(1, 2)
        k = self.k_norm(k.view(B, T, nh, hd)).transpose(1, 2)
        v = v.view(B, T, nh, hd).transpose(1, 2)

        kv_k, kv_v = vis_kv
        kl_k, kl_v = lang_kv
        attn_self = _safe_sdpa_group(q, k, v, None)
        attn_vis = _safe_sdpa_group(q, kv_k, kv_v, vis_valid)
        attn_lang = _safe_sdpa_group(q, kl_k, kl_v, lang_valid)
        attn = (attn_self + attn_vis + attn_lang).transpose(1, 2).reshape(B, T, self.d_model)
        x = x + self.drop_attn(self.o_proj(attn))

        f = self.ffn_fc2(self.drop_ffn_mid(F.gelu(self.ffn_fc1(self.norm2(x)))))
        x = x + self.drop_ffn_out(f)
        return x


class AFv8GripperRefiner(nn.Module):

    def __init__(self, cfg: AFv8GripperConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d, nh, hd, nl = cfg.d_model, cfg.num_heads, cfg.head_dim, cfg.num_layers
        if nh * hd != d or nl < 1:
            raise ValueError(f"Invalid gripper config dimensions: d={d}, nh={nh}, hd={hd}, nl={nl}")
        if (not math.isfinite(cfg.bound_c)) or cfg.bound_c <= 0.0:
            raise ValueError(f"bound_c must be finite > 0, got {cfg.bound_c}")
        if (not math.isfinite(cfg.prior_clip)) or cfg.prior_clip <= 0.0:
            raise ValueError(f"prior_clip must be finite > 0, got {cfg.prior_clip}")
        if cfg.lang_pe_mode not in ("postnorm_perhead",):
            raise ValueError(f"Unsupported gripper lang_pe_mode={cfg.lang_pe_mode!r}")
        if cfg.use_lang_1d_pe and (hd % 2 != 0):
            raise ValueError(f"use_lang_1d_pe requires even head_dim, got {hd}")
        if cfg.dual_horizon_10_5 and (not cfg.use_phase_bit):
            raise ValueError("dual_horizon_10_5=True requires use_phase_bit=True!")

        slot_in_dim = 2 * MOTION_DIM + (2 if cfg.use_phase_bit else 1) + (2 if cfg.use_proprio_width else 0)
        self.slot_in_proj = nn.Linear(slot_in_dim, d, bias=False)

        self.vis_in_norm = AffineFreeFP32RMSNorm()
        self.vis_in_proj = nn.Linear(DINO_FEAT_DIM, d, bias=False)
        self.vis_post_norm = AffineFreeFP32RMSNorm()
        self.vis_drop = nn.Dropout(float(cfg.vis_drop))
        self.vis_kv = nn.Linear(d, 2 * d, bias=False)
        self.vis_k_norm = AffineFreeFP32RMSNorm()

        self.lang_in_proj = nn.Linear(LLADA_WTE_DIM, d, bias=False)
        self.lang_post_norm = AffineFreeFP32RMSNorm()
        self.lang_drop = nn.Dropout(float(cfg.lang_drop))
        self.lang_kv = nn.Linear(d, 2 * d, bias=False)
        self.lang_k_norm = AffineFreeFP32RMSNorm()

        self.blocks = nn.ModuleList(
            [_GripperCrossAttnBlock(d, nh, hd, cfg.ffn_dim, cfg.dropout) for _ in range(nl)]
        )
        self.out_norm = AffineFreeFP32RMSNorm()
        self.head = nn.Linear(d, 1, bias=False)

        pe_slot_init = (
            build_1d_pe_fixed_period_fp32(HORIZON, d, target_rms=PE_TARGET_RMS)
            if cfg.dual_horizon_10_5
            else build_1d_pe_fp32(SUFFIX_LEN, d, target_rms=PE_TARGET_RMS)
        )
        self.register_buffer("pe_slot", pe_slot_init)
        self.register_buffer("pe_vis_zero", build_2d_dualview_pe_fp32(14, 14, d, target_rms=PE_TARGET_RMS))
        self.register_buffer("pe_lang_128", build_1d_pe_fp32(128, d, target_rms=PE_TARGET_RMS), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(self.head.weight)

    def encode_lang_kv(
        self, instr_wte: torch.Tensor, instr_valid: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dev_type = "cuda" if instr_wte.device.type == "cuda" else "cpu"
        with torch.autocast(dev_type, enabled=False):
            B, S, _ = instr_wte.shape
            nh, hd = self.cfg.num_heads, self.cfg.head_dim
            iv = instr_valid.to(dtype=torch.bool)
            wte = torch.where(iv.unsqueeze(-1), instr_wte.to(torch.float32), torch.zeros_like(instr_wte, dtype=torch.float32))
            h_l = self.lang_drop(self.lang_post_norm(self.lang_in_proj(wte)))
            h_l = torch.where(iv.unsqueeze(-1), h_l, torch.zeros_like(h_l))
            k, v = self.lang_kv(h_l).chunk(2, dim=-1)
            if self.cfg.use_lang_1d_pe:
                if S > int(self.pe_lang_128.shape[0]):
                    raise ValueError(f"gripper instr length S={S} > 128!")
                pe_l = self.pe_lang_128[:S].to(device=wte.device, dtype=torch.float32)
                ph = pe_l.reshape(S, 2, hd // 2, nh).permute(0, 3, 2, 1).reshape(S, nh, hd)
                k = self.lang_k_norm(self.lang_k_norm(k.view(B, S, nh, hd)) + ph.unsqueeze(0)).transpose(1, 2)
            else:
                k = self.lang_k_norm(k.view(B, S, nh, hd)).transpose(1, 2)
            v = v.view(B, S, nh, hd).transpose(1, 2)
            m4 = iv[:, None, :, None]
            return torch.where(m4, k, torch.zeros_like(k)), torch.where(m4, v, torch.zeros_like(v))

    def encode_vis_kv(
        self,
        Z_5: torch.Tensor,
        *,
        vis_valid: Optional[torch.Tensor] = None,
        dy_s: Optional[torch.Tensor] = None,
        dx_s: Optional[torch.Tensor] = None,
        dy_w: Optional[torch.Tensor] = None,
        dx_w: Optional[torch.Tensor] = None,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        dev_type = "cuda" if Z_5.device.type == "cuda" else "cpu"
        with torch.autocast(dev_type, enabled=False):
            B, S, _ = Z_5.shape
            if S != DINO_TOTAL_TOKENS:
                raise ValueError(f"Expected {DINO_TOTAL_TOKENS} visual tokens, got {S}")
            dev = Z_5.device
            nh, hd = self.cfg.num_heads, self.cfg.head_dim
            vv = torch.ones((B, S), device=dev, dtype=torch.bool) if vis_valid is None else vis_valid.to(device=dev, dtype=torch.bool)
            if dy_s is not None and dx_s is not None and dy_w is not None and dx_w is not None:
                pe_v = build_batched_shifted_2d_pe_fp32(
                    dy_s, dx_s, dy_w, dx_w, self.cfg.d_model, base_pe_zero=self.pe_vis_zero
                )
            else:
                pe_v = self.pe_vis_zero.to(device=dev, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)
            z_safe = torch.where(vv.unsqueeze(-1), Z_5.to(torch.float32), torch.zeros_like(Z_5, dtype=torch.float32))
            hv = self.vis_post_norm(self.vis_in_proj(self.vis_in_norm(z_safe))) + pe_v
            hv = self.vis_drop(hv)
            hv = torch.where(vv.unsqueeze(-1), hv, torch.zeros_like(hv))
            k, v = self.vis_kv(hv).chunk(2, dim=-1)
            k = self.vis_k_norm(k.view(B, S, nh, hd)).transpose(1, 2)
            v = v.view(B, S, nh, hd).transpose(1, 2)
            m4 = vv[:, None, :, None]
            return (torch.where(m4, k, torch.zeros_like(k)), torch.where(m4, v, torch.zeros_like(v))), vv

    def forward_from_cached_kv(
        self,
        *,
        A_in_f32: torch.Tensor,
        A_res_f32: torch.Tensor,
        ell_D_64: torch.Tensor,
        vis_kv: Tuple[torch.Tensor, torch.Tensor],
        vis_valid: torch.Tensor,
        lang_kv: Tuple[torch.Tensor, torch.Tensor],
        lang_valid: torch.Tensor,
        phase_bit: Optional[float] = None,
        open_frac_cur: Optional[torch.Tensor] = None,
        width_valid_cur: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dev_type = "cuda" if A_in_f32.device.type == "cuda" else "cpu"
        with torch.autocast(dev_type, enabled=False):
            B = int(A_in_f32.shape[0])
            T = int(A_in_f32.shape[1])
            ell_f32 = ell_D_64.to(dtype=torch.float32)
            ell_scaled = (ell_f32 / float(self.cfg.prior_clip)).unsqueeze(-1)
            parts = [A_in_f32.to(torch.float32), A_res_f32.to(torch.float32), ell_scaled]
            if self.cfg.use_phase_bit:
                if phase_bit not in (0, 1, 0.0, 1.0):
                    raise ValueError(f"cfg.use_phase_bit=True requires phase_bit in {{0, 1}}, got {phase_bit!r}")
                parts.append(torch.full_like(ell_scaled, float(phase_bit)))
            if self.cfg.use_proprio_width:
                if open_frac_cur is None or width_valid_cur is None:
                    raise ValueError("cfg.use_proprio_width=True requires open_frac_cur and width_valid_cur!")
                of_t = open_frac_cur.to(device=A_in_f32.device, dtype=torch.float32).reshape(B, 1, 1).expand(B, T, 1)
                wv_t = width_valid_cur.to(device=A_in_f32.device, dtype=torch.float32).reshape(B, 1, 1).expand(B, T, 1)
                parts.extend([of_t, wv_t])
            slot_in = torch.cat(parts, dim=-1)
            if self.cfg.dual_horizon_10_5:
                if phase_bit in (0, 0.0):
                    if T != HORIZON:
                        raise ValueError(f"dual_horizon_10_5 p=0 requires T={HORIZON}, got {T}")
                    pe_s = self.pe_slot[0:HORIZON]
                elif phase_bit in (1, 1.0):
                    if T != SUFFIX_LEN:
                        raise ValueError(f"dual_horizon_10_5 p=5 requires T={SUFFIX_LEN}, got {T}")
                    pe_s = self.pe_slot[SUFFIX_LEN:HORIZON]
                else:
                    raise ValueError(f"dual_horizon_10_5 requires phase_bit in {{0, 1}}, got {phase_bit!r}")
            else:
                if T != SUFFIX_LEN:
                    raise ValueError(f"legacy 5-slot gripper requires T={SUFFIX_LEN}, got {T}")
                pe_s = self.pe_slot
            x = self.slot_in_proj(slot_in) + pe_s.to(device=A_in_f32.device, dtype=torch.float32).unsqueeze(0)
            for blk in self.blocks:
                x = blk(x, vis_kv=vis_kv, vis_valid=vis_valid, lang_kv=lang_kv, lang_valid=lang_valid)
            delta = self.head(self.out_norm(x)).squeeze(-1)
            c = float(self.cfg.bound_c)
            z = ell_f32 + c * torch.tanh(delta / c)
            return z, delta

    def forward(
        self,
        *,
        Z_5: torch.Tensor,
        instr_wte: Optional[torch.Tensor],
        instr_valid: torch.Tensor,
        A_in_f32: torch.Tensor,
        A_res_f32: torch.Tensor,
        ell_D_64: torch.Tensor,
        vis_valid: Optional[torch.Tensor] = None,
        dy_s: Optional[torch.Tensor] = None,
        dx_s: Optional[torch.Tensor] = None,
        dy_w: Optional[torch.Tensor] = None,
        dx_w: Optional[torch.Tensor] = None,
        lang_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        phase_bit: Optional[float] = None,
        open_frac_cur: Optional[torch.Tensor] = None,
        width_valid_cur: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        vis_kv, vv = self.encode_vis_kv(Z_5, vis_valid=vis_valid, dy_s=dy_s, dx_s=dx_s, dy_w=dy_w, dx_w=dx_w)
        if lang_kv is None:
            if instr_wte is None:
                raise ValueError("Either instr_wte or precomputed lang_kv must be provided!")
            lang_kv = self.encode_lang_kv(instr_wte, instr_valid)
        return self.forward_from_cached_kv(
            A_in_f32=A_in_f32,
            A_res_f32=A_res_f32,
            ell_D_64=ell_D_64,
            vis_kv=vis_kv,
            vis_valid=vv,
            lang_kv=lang_kv,
            lang_valid=instr_valid.to(dtype=torch.bool),
            phase_bit=phase_bit,
            open_frac_cur=open_frac_cur,
            width_valid_cur=width_valid_cur,
        )


class GripperDualPhaseLossWrapper(nn.Module):

    def __init__(self, g_model: AFv8GripperRefiner) -> None:
        super().__init__()
        if not g_model.cfg.use_phase_bit:
            raise ValueError("GripperDualPhaseLossWrapper requires cfg.use_phase_bit=True!")
        self.g_model = g_model

    def forward(
        self,
        *,
        Z_0_aug: torch.Tensor,
        vis_valid_0: torch.Tensor,
        dy_s0: torch.Tensor, dx_s0: torch.Tensor, dy_w0: torch.Tensor, dx_w0: torch.Tensor,
        Z_5_aug: torch.Tensor,
        vis_valid_5: torch.Tensor,
        dy_s5: torch.Tensor, dx_s5: torch.Tensor, dy_w5: torch.Tensor, dx_w5: torch.Tensor,
        instr_wte: torch.Tensor,
        instr_valid: torch.Tensor,
        A_D0_64: torch.Tensor, A_end0_64: torch.Tensor, ell_D0_64: torch.Tensor, g_star_0: torch.Tensor,
        A_D5_64: torch.Tensor, A_end5_64: torch.Tensor, ell_D5_64: torch.Tensor, g_star_5: torch.Tensor,
        open_frac_0: Optional[torch.Tensor] = None, width_valid_0: Optional[torch.Tensor] = None,
        open_frac_5: Optional[torch.Tensor] = None, width_valid_5: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        lang_kv = self.g_model.encode_lang_kv(instr_wte, instr_valid)
        lv = instr_valid.to(dtype=torch.bool)

        vis_kv_0, vv0 = self.g_model.encode_vis_kv(Z_0_aug, vis_valid=vis_valid_0, dy_s=dy_s0, dx_s=dx_s0, dy_w=dy_w0, dx_w=dx_w0)
        z0, d0 = self.g_model.forward_from_cached_kv(
            A_in_f32=A_end0_64.to(torch.float32), A_res_f32=(A_end0_64 - A_D0_64).to(torch.float32),
            ell_D_64=ell_D0_64, vis_kv=vis_kv_0, vis_valid=vv0, lang_kv=lang_kv, lang_valid=lv, phase_bit=0.0,
            open_frac_cur=open_frac_0, width_valid_cur=width_valid_0,
        )

        vis_kv_5, vv5 = self.g_model.encode_vis_kv(Z_5_aug, vis_valid=vis_valid_5, dy_s=dy_s5, dx_s=dx_s5, dy_w=dy_w5, dx_w=dx_w5)
        z5, d5 = self.g_model.forward_from_cached_kv(
            A_in_f32=A_end5_64.to(torch.float32), A_res_f32=(A_end5_64 - A_D5_64).to(torch.float32),
            ell_D_64=ell_D5_64, vis_kv=vis_kv_5, vis_valid=vv5, lang_kv=lang_kv, lang_valid=lv, phase_bit=1.0,
            open_frac_cur=open_frac_5, width_valid_cur=width_valid_5,
        )

        y0 = (g_star_0.to(torch.float32) > 0.0).to(torch.float32)
        y5 = (g_star_5.to(torch.float32) > 0.0).to(torch.float32)
        bce_p0 = F.binary_cross_entropy_with_logits(z0.float(), y0, reduction="mean")
        bce_p5 = F.binary_cross_entropy_with_logits(z5.float(), y5, reduction="mean")
        reg = 0.5 * (d0.float().pow(2).mean() + d5.float().pow(2).mean())
        loss = 0.5 * (bce_p0 + bce_p5) + float(self.g_model.cfg.reg_delta_l2) * reg
        out: Dict[str, torch.Tensor] = {
            "loss": loss,
            "bce_p0": bce_p0.detach(),
            "bce_p5": bce_p5.detach(),
            "reg": reg.detach(),
            "delta_abs_mean": (0.5 * (d0.detach().abs().mean() + d5.detach().abs().mean())),
        }
        if int(z0.shape[1]) == HORIZON:
            out["bce_p0_head5"] = F.binary_cross_entropy_with_logits(z0[:, :SUFFIX_LEN].detach().float(), y0[:, :SUFFIX_LEN], reduction="mean")
            out["bce_p0_tail5"] = F.binary_cross_entropy_with_logits(z0[:, SUFFIX_LEN:].detach().float(), y0[:, SUFFIX_LEN:], reduction="mean")
        return out


class GripperDualInputLossWrapper(nn.Module):

    def __init__(self, g_model: AFv8GripperRefiner) -> None:
        super().__init__()
        self.g_model = g_model

    def forward(
        self,
        *,
        Z_5_aug: torch.Tensor,
        vis_valid: torch.Tensor,
        dy_s: torch.Tensor,
        dx_s: torch.Tensor,
        dy_w: torch.Tensor,
        dx_w: torch.Tensor,
        instr_wte: torch.Tensor,
        instr_valid: torch.Tensor,
        A_D64: torch.Tensor,
        A_end64: torch.Tensor,
        ell_D_64: torch.Tensor,
        g_star_5: torch.Tensor,
        open_frac_cur: Optional[torch.Tensor] = None,
        width_valid_cur: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        vis_kv, vv = self.g_model.encode_vis_kv(
            Z_5_aug, vis_valid=vis_valid, dy_s=dy_s, dx_s=dx_s, dy_w=dy_w, dx_w=dx_w
        )
        lang_kv = self.g_model.encode_lang_kv(instr_wte, instr_valid)
        lv = instr_valid.to(dtype=torch.bool)

        a_d_f32 = A_D64.to(torch.float32)
        a_zeros = torch.zeros_like(a_d_f32)
        a_end_f32 = A_end64.to(torch.float32)
        a_res_f32 = (A_end64 - A_D64).to(torch.float32)
        B = a_d_f32.shape[0]
        dev = a_d_f32.device
        ph_b1: Optional[float] = 1.0 if self.g_model.cfg.use_phase_bit else None
        of_cur = open_frac_cur
        wv_cur = width_valid_cur
        if self.g_model.cfg.use_proprio_width:
            if of_cur is None:
                of_cur = torch.zeros((B,), device=dev, dtype=torch.float32)
            if wv_cur is None:
                wv_cur = torch.zeros((B,), device=dev, dtype=torch.bool)

        z_b1, d_b1 = self.g_model.forward_from_cached_kv(
            A_in_f32=a_d_f32, A_res_f32=a_zeros, ell_D_64=ell_D_64,
            vis_kv=vis_kv, vis_valid=vv, lang_kv=lang_kv, lang_valid=lv,
            phase_bit=ph_b1, open_frac_cur=of_cur, width_valid_cur=wv_cur,
        )
        z_af, d_af = self.g_model.forward_from_cached_kv(
            A_in_f32=a_end_f32, A_res_f32=a_res_f32, ell_D_64=ell_D_64,
            vis_kv=vis_kv, vis_valid=vv, lang_kv=lang_kv, lang_valid=lv,
            phase_bit=ph_b1, open_frac_cur=of_cur, width_valid_cur=wv_cur,
        )

        y_tgt = (g_star_5.to(torch.float32) > 0.0).to(torch.float32)
        bce_b1 = F.binary_cross_entropy_with_logits(z_b1.float(), y_tgt, reduction="mean")
        bce_af = F.binary_cross_entropy_with_logits(z_af.float(), y_tgt, reduction="mean")
        reg = 0.5 * (d_b1.float().pow(2).mean() + d_af.float().pow(2).mean())
        loss = 0.5 * (bce_b1 + bce_af) + float(self.g_model.cfg.reg_delta_l2) * reg
        return {
            "loss": loss,
            "bce_b1": bce_b1.detach(),
            "bce_af": bce_af.detach(),
            "reg": reg.detach(),
            "delta_abs_mean": (0.5 * (d_b1.detach().abs().mean() + d_af.detach().abs().mean())),
        }


def build_af_ode_contract_for_gripper(
    *,
    ode_grid: str,
    ode_solver: str,
    res_alpha: float,
    noise_scale_f: float,
    noise_scale_a: float,
    use_ema: bool,
    grip4_mode: str,
    state_mask_profile: str,
    executed_g4_source: str,
    ttok_weights_sha256: str,
    stale_vision: bool = False,
    freeze_future_ode: bool = False,
    disable_action_live_kv: bool = False,
    disable_action_future_read: bool = False,
    antithetic_samples: int = 1,
    refine_p0: bool = False,
) -> Dict[str, Any]:
    if int(antithetic_samples) not in (1, 2):
        raise ValueError(f"antithetic_samples must be 1 or 2, got {antithetic_samples!r}")
    return {
        "ode_grid": str(ode_grid),
        "ode_solver": str(ode_solver),
        "res_alpha": float(res_alpha),
        "noise_scale_f": float(noise_scale_f),
        "noise_scale_a": float(noise_scale_a),
        "use_ema": bool(use_ema),
        "grip4_mode": str(grip4_mode),
        "state_mask_profile": str(state_mask_profile),
        "executed_g4_source": str(executed_g4_source),
        "ttok_weights_sha256": str(ttok_weights_sha256),
        "stale_vision": bool(stale_vision),
        "freeze_future_ode": bool(freeze_future_ode),
        "disable_action_live_kv": bool(disable_action_live_kv),
        "disable_action_future_read": bool(disable_action_future_read),
        "antithetic_samples": int(antithetic_samples),
        "refine_p0": bool(refine_p0),
    }


def build_af_ode_contract_v2_for_gripper(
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
    use_ema: bool,
    grip4_mode: str,
    state_mask_profile: str,
    executed_g4_source: str,
    ttok_weights_sha256: str,
    stale_vision: bool = False,
    freeze_future_ode: bool = False,
    disable_action_live_kv: bool = False,
    disable_action_future_read: bool = False,
    gripper_phase_mode: str = "p0_p5",
    seed_algo_version: str = SEED_ALGO_VERSION_V2,
    alpha_aug_mode: str = "fixed",
) -> Dict[str, Any]:
    if int(antithetic_samples) not in (1, 2):
        raise ValueError(f"antithetic_samples must be 1 or 2, got {antithetic_samples!r}")
    if alpha_aug_mode not in ("fixed", "online_range"):
        raise ValueError(f"alpha_aug_mode must be 'fixed' or 'online_range', got {alpha_aug_mode!r}")
    for _nm, _v in (
        ("res_alpha_p0", res_alpha_p0),
        ("res_alpha_p5", res_alpha_p5),
        ("noise_scale_f", noise_scale_f),
        ("noise_scale_a_p0", noise_scale_a_p0),
        ("noise_scale_a_p5", noise_scale_a_p5),
    ):
        if not math.isfinite(float(_v)):
            raise ValueError(f"Non-finite {_nm}={_v!r} in v2 ODE contract!")
    if float(noise_scale_f) < 0.0 or float(noise_scale_a_p0) < 0.0 or float(noise_scale_a_p5) < 0.0:
        raise ValueError("Negative noise scale in v2 ODE contract!")
    out: Dict[str, Any] = {
        "contract_version": "v2_dual_phase_ode",
        "ode_grid": str(ode_grid),
        "ode_solver": str(ode_solver),
        "res_alpha_p0": float(res_alpha_p0),
        "res_alpha_p5": float(res_alpha_p5),
        "noise_scale_f": float(noise_scale_f),
        "noise_scale_a_p0": float(noise_scale_a_p0),
        "noise_scale_a_p5": float(noise_scale_a_p5),
        "p0_zero_noise": bool(p0_zero_noise),
        "refine_p0": bool(refine_p0),
        "refine_p5": bool(refine_p5),
        "antithetic_samples": int(antithetic_samples),
        "use_ema": bool(use_ema),
        "grip4_mode": str(grip4_mode),
        "state_mask_profile": str(state_mask_profile),
        "executed_g4_source": str(executed_g4_source),
        "ttok_weights_sha256": str(ttok_weights_sha256),
        "stale_vision": bool(stale_vision),
        "freeze_future_ode": bool(freeze_future_ode),
        "disable_action_live_kv": bool(disable_action_live_kv),
        "disable_action_future_read": bool(disable_action_future_read),
        "gripper_phase_mode": str(gripper_phase_mode),
        "seed_algo_version": str(seed_algo_version),
    }
    if alpha_aug_mode == "online_range":
        out["alpha_aug_mode"] = "online_range"
        out["res_alpha_p0_range"] = [0.0, 1.0] if bool(refine_p0) else [0.0, 0.0]
        out["res_alpha_p5_range"] = [0.5, 1.2]
        out["supports_p0_off"] = True
    return out


def build_af_ode_contract_v3_online_for_gripper(
    *,
    ode_grid: str,
    ode_solver: str,
    res_alpha_p0: float,
    res_alpha_p5: float,
    noise_scale_f: float,
    noise_scale_a_p0: float,
    noise_scale_a_p5: float,
    refine_p0: bool,
    refine_p5: bool,
    antithetic_samples: int,
    use_ema: bool,
    ttok_weights_sha256: str,
    noise_scale_a_support: Tuple[float, ...] = (0.75, 1.0),
    stale_vision: bool = False,
    freeze_future_ode: bool = False,
    disable_action_live_kv: bool = False,
    disable_action_future_read: bool = False,
    gripper_phase_mode: str = "p0_p5",
    seed_algo_version: str = SEED_ALGO_VERSION_V3,
) -> Dict[str, Any]:
    if int(antithetic_samples) not in (1, 2):
        raise ValueError(f"antithetic_samples must be 1 or 2, got {antithetic_samples!r}")
    sup = sorted(float(x) for x in noise_scale_a_support)
    if (not sup) or any((not math.isfinite(x)) or x <= 0.0 for x in sup):
        raise ValueError(f"Invalid noise_scale_a_support={noise_scale_a_support!r}")
    for _nm, _v in (
        ("res_alpha_p0", res_alpha_p0),
        ("res_alpha_p5", res_alpha_p5),
        ("noise_scale_f", noise_scale_f),
        ("noise_scale_a_p0", noise_scale_a_p0),
        ("noise_scale_a_p5", noise_scale_a_p5),
    ):
        if not math.isfinite(float(_v)):
            raise ValueError(f"Non-finite {_nm}={_v!r} in v3 online ODE contract!")
    if float(noise_scale_f) < 0.0 or float(noise_scale_a_p0) < 0.0 or float(noise_scale_a_p5) < 0.0:
        raise ValueError("Negative noise scale in v3 online ODE contract!")
    return {
        "contract_version": "v3_u3_online_dual_phase",
        "ode_grid": str(ode_grid),
        "ode_solver": str(ode_solver),
        "res_alpha_p0": float(res_alpha_p0),
        "res_alpha_p5": float(res_alpha_p5),
        "res_alpha_p0_range": [0.0, 1.0] if bool(refine_p0) else [0.0, 0.0],
        "res_alpha_p5_range": [0.5, 1.2],
        "supports_p0_off": True,
        "noise_scale_f": float(noise_scale_f),
        "noise_scale_a_p0": float(noise_scale_a_p0),
        "noise_scale_a_p5": float(noise_scale_a_p5),
        "noise_scale_a_p0_range": [sup[0], sup[-1]],
        "noise_scale_a_p5_range": [sup[0], sup[-1]],
        "noise_scale_a_support": sup,
        "p0_zero_noise": False,
        "refine_p0": bool(refine_p0),
        "refine_p5": bool(refine_p5),
        "antithetic_samples": int(antithetic_samples),
        "use_ema": bool(use_ema),
        "grip4_mode": "state19_v31",
        "state_mask_profile": "full",
        "executed_g4_source": "none",
        "ttok_weights_sha256": str(ttok_weights_sha256),
        "stale_vision": bool(stale_vision),
        "freeze_future_ode": bool(freeze_future_ode),
        "disable_action_live_kv": bool(disable_action_live_kv),
        "disable_action_future_read": bool(disable_action_future_read),
        "gripper_phase_mode": str(gripper_phase_mode),
        "seed_algo_version": str(seed_algo_version),
        "alpha_aug_mode": "online_range",
        "u3_online": True,
        "dual_horizon_10_5": True,
        "gripper_decode_contract": "exec5_unanchored_dp",
    }


def af_ode_contract_v2_matches(ckpt_contract: Any, eval_contract: Any) -> bool:
    if not isinstance(ckpt_contract, dict) or not isinstance(eval_contract, dict):
        return False
    if ckpt_contract.get("contract_version") == "v3_u3_online_dual_phase":
        exact_v3 = (
            "contract_version",
            "ode_grid",
            "ode_solver",
            "noise_scale_f",
            "refine_p5",
            "antithetic_samples",
            "use_ema",
            "grip4_mode",
            "state_mask_profile",
            "executed_g4_source",
            "ttok_weights_sha256",
            "stale_vision",
            "freeze_future_ode",
            "disable_action_live_kv",
            "disable_action_future_read",
            "gripper_phase_mode",
            "dual_horizon_10_5",
            "gripper_decode_contract",
        )
        for k in exact_v3:
            if ckpt_contract.get(k) != eval_contract.get(k):
                return False
        if ckpt_contract.get("refine_p5") is not True or ckpt_contract.get("u3_online") is not True:
            return False
        if (
            "res_alpha_p0_range" not in ckpt_contract
            or "res_alpha_p5_range" not in ckpt_contract
            or "noise_scale_a_support" not in ckpt_contract
        ):
            return False
        p0_rng = ckpt_contract["res_alpha_p0_range"]
        p5_rng = ckpt_contract["res_alpha_p5_range"]
        nsa_sup = ckpt_contract["noise_scale_a_support"]
        if (
            (not isinstance(p0_rng, list))
            or len(p0_rng) != 2
            or (not isinstance(p5_rng, list))
            or len(p5_rng) != 2
            or (not isinstance(nsa_sup, list))
            or len(nsa_sup) == 0
        ):
            return False
        try:
            sup_f = [float(x) for x in nsa_sup]
            ev_a5 = float(eval_contract["res_alpha_p5"])
            ev_ns5 = float(eval_contract["noise_scale_a_p5"])
            if (not math.isfinite(ev_a5)) or ev_a5 < float(p5_rng[0]) - 1e-9 or ev_a5 > float(p5_rng[1]) + 1e-9:
                return False
            if (not math.isfinite(ev_ns5)) or (not any(abs(ev_ns5 - s) <= 1e-9 for s in sup_f)):
                return False
            ev_rp0 = bool(eval_contract["refine_p0"])
            if ev_rp0:
                if ckpt_contract.get("refine_p0") is not True:
                    return False
                if eval_contract.get("p0_zero_noise") is not False:
                    return False
                ev_a0 = float(eval_contract["res_alpha_p0"])
                ev_ns0 = float(eval_contract["noise_scale_a_p0"])
                if (not math.isfinite(ev_a0)) or ev_a0 < float(p0_rng[0]) - 1e-9 or ev_a0 > float(p0_rng[1]) + 1e-9:
                    return False
                if (not math.isfinite(ev_ns0)) or (not any(abs(ev_ns0 - s) <= 1e-9 for s in sup_f)):
                    return False
            elif ckpt_contract.get("supports_p0_off") is not True:
                return False
        except (KeyError, TypeError, ValueError):
            return False
        return True
    if ckpt_contract.get("alpha_aug_mode") != "online_range":
        return ckpt_contract == eval_contract
    exact_keys = (
        "contract_version",
        "ode_grid",
        "ode_solver",
        "noise_scale_f",
        "noise_scale_a_p5",
        "refine_p5",
        "antithetic_samples",
        "use_ema",
        "grip4_mode",
        "state_mask_profile",
        "executed_g4_source",
        "ttok_weights_sha256",
        "stale_vision",
        "freeze_future_ode",
        "disable_action_live_kv",
        "disable_action_future_read",
        "gripper_phase_mode",
        "seed_algo_version",
    )
    for k in exact_keys:
        if ckpt_contract.get(k) != eval_contract.get(k):
            return False
    if ckpt_contract.get("refine_p5") is not True:
        return False
    p0_rng = ckpt_contract.get("res_alpha_p0_range", [0.0, 1.0])
    p5_rng = ckpt_contract.get("res_alpha_p5_range", [0.5, 1.2])
    if (not isinstance(p0_rng, list)) or len(p0_rng) != 2 or (not isinstance(p5_rng, list)) or len(p5_rng) != 2:
        return False
    try:
        ev_a5 = float(eval_contract["res_alpha_p5"])
        if (not math.isfinite(ev_a5)) or ev_a5 < float(p5_rng[0]) - 1e-9 or ev_a5 > float(p5_rng[1]) + 1e-9:
            return False
        ev_rp0 = bool(eval_contract["refine_p0"])
        if ev_rp0:
            if ckpt_contract.get("refine_p0") is not True:
                return False
            if ckpt_contract.get("p0_zero_noise") != eval_contract.get("p0_zero_noise"):
                return False
            if abs(float(ckpt_contract["noise_scale_a_p0"]) - float(eval_contract["noise_scale_a_p0"])) > 1e-9:
                return False
            ev_a0 = float(eval_contract["res_alpha_p0"])
            if (not math.isfinite(ev_a0)) or ev_a0 < float(p0_rng[0]) - 1e-9 or ev_a0 > float(p0_rng[1]) + 1e-9:
                return False
        elif ckpt_contract.get("supports_p0_off") is not True:
            return False
    except (KeyError, TypeError, ValueError):
        return False
    return True


def validate_af_ckpt_for_dual_phase_p0(af_ck: Dict[str, Any], af_cfg: Any) -> None:
    ck_args = af_ck.get("args", {}) if isinstance(af_ck.get("args"), dict) else {}
    if ("p_pair0" not in ck_args) or ("lambda_a" not in ck_args):
        raise ValueError("--refine-p0 1 requires checkpoint args with explicit p_pair0 and lambda_a!")
    p0_tr = float(ck_args["p_pair0"])
    la_tr = float(ck_args["lambda_a"])
    if (not math.isfinite(p0_tr)) or p0_tr <= 0.0 or p0_tr >= 1.0:
        raise ValueError(
            f"--refine-p0 1 invalid dual-phase prob in ckpt: p_pair0={p0_tr!r}!"
        )
    if (not math.isfinite(la_tr)) or la_tr <= 0.0:
        raise ValueError(f"--refine-p0 1 requires checkpoint trained with lambda_a > 0, got {la_tr!r}!")
    dp_stats = af_ck.get("dual_phase_stats")
    if (
        (not isinstance(dp_stats, dict))
        or int(dp_stats.get("n_pair0_total", 0)) <= 0
        or int(dp_stats.get("n_act_p0_total", 0)) <= 0
    ):
        raise ValueError(
            f"--refine-p0 1 requires dual_phase_stats with positive n_pair0_total & n_act_p0_total, got {dp_stats!r}!"
        )


def validate_af_ckpt_for_paired_p5(af_ck: Dict[str, Any], af_cfg: Any) -> None:
    ck_args = af_ck.get("args", {}) if isinstance(af_ck.get("args"), dict) else {}
    if "lambda_a" not in ck_args:
        raise ValueError("--refine-p5 1 requires checkpoint args with explicit lambda_a!")
    p0_tr = float(ck_args.get("p_pair0", 0.0))
    la_tr = float(ck_args["lambda_a"])
    if (not math.isfinite(p0_tr)) or p0_tr < 0.0 or p0_tr >= 1.0:
        raise ValueError(f"Invalid paired p=5 prob in AF ckpt: p_pair0={p0_tr!r}!")
    if (not math.isfinite(la_tr)) or la_tr <= 0.0:
        raise ValueError(f"--refine-p5 1 requires lambda_a > 0, got {la_tr!r}!")
    dp_stats = af_ck.get("dual_phase_stats")
    is_v31 = str(af_ck.get("schema_version", "")).startswith("af_v31")
    has_p5_keys = isinstance(dp_stats, dict) and (("n_pair5_total" in dp_stats) or ("n_act_p5_total" in dp_stats))
    if is_v31 or has_p5_keys:
        if (
            (not isinstance(dp_stats, dict))
            or int(dp_stats.get("n_pair5_total", 0)) <= 0
            or int(dp_stats.get("n_act_p5_total", 0)) <= 0
        ):
            raise ValueError(
                f"--refine-p5 1 requires dual_phase_stats with positive n_pair5_total & n_act_p5_total, got {dp_stats!r}!"
            )


def select_gripper_checkpoint_gate(
    *,
    eval_scope: str,
    checkpoints_res: Dict[str, Any],
    stacking_ratio: float,
    max_stacking_mae_ratio: float,
    full_split_diag: bool = False,
) -> Dict[str, Any]:
    stacking_gate_passed = bool(math.isfinite(float(stacking_ratio)) and float(stacking_ratio) <= float(max_stacking_mae_ratio))
    if bool(full_split_diag):
        return {
            "selection_allowed": False,
            "reason": "selection_blocked_full_split_diag",
            "stacking_gate_passed": stacking_gate_passed,
            "max_stacking_mae_ratio": float(max_stacking_mae_ratio),
            "best_6d_plus_g_ckpt": None,
            "best_6d_plus_g_decode": None,
            "best_6d_plus_g_net_fixes": None,
        }
    if eval_scope != "full":
        return {
            "selection_allowed": False,
            "reason": "selection_disabled_partial_holdout",
            "stacking_gate_passed": stacking_gate_passed,
            "max_stacking_mae_ratio": float(max_stacking_mae_ratio),
            "best_6d_plus_g_ckpt": None,
            "best_6d_plus_g_decode": None,
            "best_6d_plus_g_net_fixes": None,
        }
    if not stacking_gate_passed:
        return {
            "selection_allowed": False,
            "reason": "selection_blocked_stacking_gate_failed",
            "stacking_gate_passed": False,
            "max_stacking_mae_ratio": float(max_stacking_mae_ratio),
            "best_6d_plus_g_ckpt": None,
            "best_6d_plus_g_decode": None,
            "best_6d_plus_g_net_fixes": None,
        }
    best_sel: Optional[Tuple[int, float, str, str]] = None
    for ck_tag, ck_res in checkpoints_res.items():
        for m_name, m_stats in ck_res["6D_plus_G"]["modes"].items():
            cand_k = (int(m_stats["net_fixes"]), -float(ck_res["6D_plus_G"]["bce"]), ck_tag, m_name)
            if best_sel is None or cand_k > best_sel:
                best_sel = cand_k
    if best_sel is None:
        return {
            "selection_allowed": False,
            "reason": "selection_blocked_empty_candidates",
            "stacking_gate_passed": True,
            "max_stacking_mae_ratio": float(max_stacking_mae_ratio),
            "best_6d_plus_g_ckpt": None,
            "best_6d_plus_g_decode": None,
            "best_6d_plus_g_net_fixes": None,
        }
    return {
        "selection_allowed": True,
        "reason": "passed_full_holdout_and_stacking_gate",
        "stacking_gate_passed": True,
        "max_stacking_mae_ratio": float(max_stacking_mae_ratio),
        "best_6d_plus_g_ckpt": best_sel[2],
        "best_6d_plus_g_decode": best_sel[3],
        "best_6d_plus_g_net_fixes": best_sel[0],
    }


def select_gripper_v2_fixed_dp_gate(
    *,
    eval_scope: str,
    checkpoints_res: Dict[str, Any],
    stacking_ratio_p0: float,
    stacking_ratio_p5: float,
    max_stacking_mae_ratio: float = 1.25,
    full_split_diag: bool = False,
    fixed_decode_key: str = "dp_m0p5_t4",
) -> Dict[str, Any]:
    r0_ok = bool(math.isfinite(float(stacking_ratio_p0)) and float(stacking_ratio_p0) <= float(max_stacking_mae_ratio))
    r5_ok = bool(math.isfinite(float(stacking_ratio_p5)) and float(stacking_ratio_p5) <= float(max_stacking_mae_ratio))
    stacking_ok = r0_ok and r5_ok
    if bool(full_split_diag):
        return {"selection_allowed": False, "reason": "selection_blocked_full_split_diag", "stacking_gate_passed": stacking_ok, "best_ckpt": None}
    if eval_scope != "full":
        return {"selection_allowed": False, "reason": "selection_disabled_partial_holdout", "stacking_gate_passed": stacking_ok, "best_ckpt": None}
    if not stacking_ok:
        return {"selection_allowed": False, "reason": "selection_blocked_stacking_gate_failed", "stacking_gate_passed": False, "best_ckpt": None}
    best_k: Optional[Tuple[int, int, float, int, str]] = None
    for ck_tag, ck_res in checkpoints_res.items():
        if fixed_decode_key not in ck_res:
            continue
        st = ck_res[fixed_decode_key]
        if int(st.get("n_highconf_violations", 0)) > 0:
            return {"selection_allowed": False, "reason": f"selection_blocked_highconf_violation_{ck_tag}", "stacking_gate_passed": True, "best_ckpt": None}
        net = int(st["net_fixes_total"])
        broken = int(st["broken_total"])
        bce = float(st["bce_total_exact"])
        step = int(ck_res.get("step", 0))
        if not math.isfinite(bce):
            return {"selection_allowed": False, "reason": f"selection_blocked_nonfinite_bce_{ck_tag}", "stacking_gate_passed": True, "best_ckpt": None}
        cand = (net, -broken, -bce, -step, ck_tag)
        if best_k is None or cand > best_k:
            best_k = cand
    if best_k is None:
        return {"selection_allowed": False, "reason": "selection_blocked_empty_candidates", "stacking_gate_passed": True, "best_ckpt": None}
    return {
        "selection_allowed": True,
        "reason": "passed_v2_fixed_dp_gate",
        "stacking_gate_passed": True,
        "fixed_decode_key": fixed_decode_key,
        "best_ckpt": best_k[4],
        "best_net_fixes_total": best_k[0],
        "best_broken_total": -best_k[1],
    }


def build_gripper_optimizer_param_groups(model: AFv8GripperRefiner, weight_decay: float = 0.05) -> List[Dict[str, Any]]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and name.endswith(".weight") and ("norm" not in name.lower()) and ("emb" not in name.lower()):
            decay.append(p)
        else:
            no_decay.append(p)
    return [
        {"params": decay, "weight_decay": float(weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    ]


_REL_CAND6_SIGNS = (
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (-1.0, -1.0, -1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0, -1.0, -1.0),
    (1.0, 1.0, 1.0, -1.0, -1.0),
    (1.0, 1.0, 1.0, 1.0, -1.0),
)
_CAND6_TIE_PREF = (6, 1, 2, 3, 4, 5)

_UNANCHORED_CAND10_SIGNS = (
    (1.0, 1.0, 1.0, 1.0, 1.0),
    (-1.0, -1.0, -1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0, -1.0, -1.0),
    (-1.0, 1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, -1.0, -1.0, -1.0),
    (-1.0, -1.0, 1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, -1.0, -1.0),
    (-1.0, -1.0, -1.0, 1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, -1.0),
    (-1.0, -1.0, -1.0, -1.0, 1.0),
)
_CAND10_TIE_PREF = (10, 9, 2, 1, 4, 3, 6, 5, 8, 7)


@torch.no_grad()
def decode_grip5_anchored_fp64(
    z_logits: torch.Tensor,
    ell_D_64: torch.Tensor,
    g_D_5: torch.Tensor,
    executed_g4: Optional[torch.Tensor],
    *,
    mode: str = "dp",
    margin_m: float = 0.0,
    tau_g: float = 4.0,
    bound_c: float = 4.0,
) -> Tuple[torch.Tensor, Dict[str, int]]:
    if mode not in ("raw", "dp", "shift_early", "shift_late"):
        raise ValueError(f"Unknown gripper decode mode={mode!r}")
    if (not math.isfinite(float(margin_m))) or float(margin_m) < 0.0:
        raise ValueError(f"Invalid margin_m={margin_m!r}")
    if (not math.isfinite(float(tau_g))) or float(tau_g) < 0.0:
        raise ValueError(f"Invalid tau_g={tau_g!r}")
    if (not math.isfinite(float(bound_c))) or float(bound_c) <= 0.0:
        raise ValueError(f"Invalid bound_c={bound_c!r}")

    dev = z_logits.device
    z64 = z_logits.detach().to(dtype=torch.float64, device="cpu")
    e64 = ell_D_64.detach().to(dtype=torch.float64, device="cpu")
    b64 = g_D_5.detach().to(dtype=torch.float64, device="cpu")
    anchored = executed_g4 is not None
    h64 = executed_g4.detach().to(dtype=torch.float64, device="cpu").view(-1) if anchored else None
    if z64.ndim != 2 or z64.shape[1] != SUFFIX_LEN or e64.shape != z64.shape or b64.shape != z64.shape or (anchored and h64.shape[0] != z64.shape[0]):
        raise ValueError(f"Shape mismatch in decode_grip5_anchored_fp64: z={tuple(z64.shape)}, e={tuple(e64.shape)}, b={tuple(b64.shape)}")
    if not (torch.isfinite(z64).all() and torch.isfinite(e64).all() and torch.isfinite(b64).all() and ((not anchored) or torch.isfinite(h64).all())):
        raise FloatingPointError("Non-finite tensor in decode_grip5_anchored_fp64!")
    if bool(((b64 != -1.0) & (b64 != 1.0)).any().item()) or (anchored and bool(((h64 != -1.0) & (h64 != 1.0)).any().item())):
        raise ValueError("g_D_5 and executed_g4 must be strictly in {-1.0, +1.0}!")
    if (not anchored) and mode == "shift_late":
        raise ValueError("mode='shift_late' requires anchored executed_g4!")

    B = int(z64.shape[0])
    lock_thr = min(float(bound_c), float(tau_g))
    locked = e64.abs() >= lock_thr

    raw_sign = torch.where(z64 > 0.0, torch.ones_like(z64), torch.where(z64 < 0.0, -torch.ones_like(z64), b64))
    raw_prot = torch.where(locked, b64, raw_sign)

    out = torch.empty_like(b64)
    dp_infeasible = 0
    n_b1_infeasible = 0
    n_forced_projection = 0
    n_locked_slots = int(locked.sum().item())
    n_highconf_violations = 0
    n_boundary_flips = 0
    n_multiflip_out = 0
    n_b1_slot_overrides = 0
    n_b1_seq_overrides = 0

    for i in range(B):
        hi = float(h64[i].item()) if anchored else None
        bi = b64[i]
        li = locked[i]
        zi = z64[i]
        ri = raw_prot[i]

        if mode == "raw":
            yi = ri
        elif mode == "shift_early":
            cand = torch.tensor([ri[1].item(), ri[2].item(), ri[3].item(), ri[4].item(), ri[4].item()], dtype=torch.float64)
            yi = torch.where(li, bi, cand)
        elif mode == "shift_late":
            assert hi is not None
            cand = torch.tensor([hi, ri[0].item(), ri[1].item(), ri[2].item(), ri[3].item()], dtype=torch.float64)
            yi = torch.where(li, bi, cand)
        else:
            cands = (
                [(torch.tensor([hi * s for s in rel], dtype=torch.float64), _CAND6_TIE_PREF[c_idx]) for c_idx, rel in enumerate(_REL_CAND6_SIGNS)]
                if anchored and hi is not None
                else [(torch.tensor(list(seq), dtype=torch.float64), _CAND10_TIE_PREF[c_idx]) for c_idx, seq in enumerate(_UNANCHORED_CAND10_SIGNS)]
            )
            b1_feasible = False
            best_y: Optional[torch.Tensor] = None
            best_key: Optional[Tuple[float, int, int]] = None
            for cand, tie_p in cands:
                if bool((li & (cand != bi)).any().item()):
                    continue
                is_b1 = bool(torch.equal(cand, bi))
                if is_b1:
                    b1_feasible = True
                score = 0.5 * float((cand * zi).sum().item()) - (0.0 if is_b1 else float(margin_m))
                key = (score, 1 if is_b1 else 0, tie_p)
                if best_key is None or key > best_key:
                    best_key = key
                    best_y = cand
            if not b1_feasible:
                n_b1_infeasible += 1
            if best_y is None:
                dp_infeasible += 1
                yi = bi
            else:
                if not b1_feasible:
                    n_forced_projection += 1
                yi = best_y

        out[i] = yi
        if bool((li & (yi != bi)).any().item()):
            n_highconf_violations += 1
        seq_chk = ([hi] if hi is not None else []) + [float(v) for v in yi.tolist()]
        flips = sum(1 for j in range(len(seq_chk) - 1) if seq_chk[j + 1] != seq_chk[j])
        if hi is not None and seq_chk[1] != seq_chk[0]:
            n_boundary_flips += 1
        if flips > 1:
            n_multiflip_out += 1
        diff_slots = int((yi != bi).sum().item())
        if diff_slots > 0:
            n_b1_slot_overrides += diff_slots
            n_b1_seq_overrides += 1

    stats = {
        "n_windows": B,
        "n_locked_slots": n_locked_slots,
        "dp_infeasible": dp_infeasible,
        "n_b1_infeasible": n_b1_infeasible,
        "n_forced_projection": n_forced_projection,
        "n_highconf_violations": n_highconf_violations,
        "n_boundary_flips": n_boundary_flips,
        "n_multiflip_out": n_multiflip_out,
        "n_b1_slot_overrides": n_b1_slot_overrides,
        "n_b1_seq_overrides": n_b1_seq_overrides,
    }
    return out.to(device=dev, dtype=torch.float32).contiguous(), stats


@torch.no_grad()
def decode_grip_exec5_unanchored_fp64(
    z_logits: torch.Tensor,
    ell_D_64: torch.Tensor,
    g_D: torch.Tensor,
    *,
    mode: str = "dp",
    margin_m: float = 0.5,
    tau_g: float = 4.0,
    bound_c: float = 4.0,
) -> Tuple[torch.Tensor, Dict[str, int]]:
    if z_logits.ndim != 2 or int(z_logits.shape[1]) not in (SUFFIX_LEN, HORIZON):
        raise ValueError(
            f"decode_grip_exec5_unanchored_fp64 expects z_logits [B, {SUFFIX_LEN}|{HORIZON}], got {tuple(z_logits.shape)}"
        )
    if ell_D_64.shape != z_logits.shape or g_D.shape != z_logits.shape:
        raise ValueError(
            f"Shape mismatch in decode_grip_exec5_unanchored_fp64: z={tuple(z_logits.shape)}, e={tuple(ell_D_64.shape)}, g={tuple(g_D.shape)}"
        )
    if not (torch.isfinite(z_logits).all() and torch.isfinite(ell_D_64).all() and torch.isfinite(g_D).all()):
        raise FloatingPointError("Non-finite tensor in decode_grip_exec5_unanchored_fp64!")
    return decode_grip5_anchored_fp64(
        z_logits[:, :SUFFIX_LEN],
        ell_D_64[:, :SUFFIX_LEN],
        g_D[:, :SUFFIX_LEN],
        None,
        mode=mode,
        margin_m=margin_m,
        tau_g=tau_g,
        bound_c=bound_c,
    )
