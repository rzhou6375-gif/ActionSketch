from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from actionsketch.schema import (
    DINO_FEAT_DIM,
    DINO_TOTAL_TOKENS,
    HORIZON,
    LLADA_WTE_DIM,
    MOTION_DIM,
    ODE_GRIDS_V8,
    PE_TARGET_RMS,
    SIGMA_A_CALVIN,
    STATE_COND_DIM,
    SUFFIX_LEN,
    TAU_FOURIER_DIM,
    build_1d_pe_fp32,
    build_2d_dualview_pe_fp32,
    compute_soft_grip_from_p_open,
    sinusoidal_1d_fp64,
)


@dataclass(frozen=True)
class AFv8Config:
    d_future: int = DINO_FEAT_DIM
    d_action: int = 512
    d_attn: int = 256
    num_heads: int = 4
    head_dim: int = 64
    num_layers: int = 5
    ffn_future: int = 1280
    ffn_action: int = 1536
    sigma_a: Tuple[float, ...] = SIGMA_A_CALVIN
    sigma_f: float = 0.25
    route_mode: str = "route1_ttok"
    use_action_live_vis_kv: bool = True
    use_lang_1d_pe: bool = False
    lang_pe_mode: str = "legacy_prenorm"
    action_lambda_cond: bool = True
    action_target_mode: str = "aff6_unclipped"
    action_lambda_emb_mode: str = "t_log2"
    future_lambda_cond: bool = True
    state_cond_dim: int = STATE_COND_DIM
    use_future_intent_kv: bool = True


class AffineFreeFP32RMSNorm(nn.Module):

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev_type = "cuda" if x.device.type == "cuda" else "cpu"
        with torch.autocast(dev_type, enabled=False):
            xf = x.to(torch.float32)
            return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class BiasFreeSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1, h2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(h1) * h2)


def _safe_sdpa_group(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_valid: Optional[torch.Tensor],
) -> torch.Tensor:
    if key_valid is None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
    has_any = key_valid.any(dim=-1)
    first = torch.arange(key_valid.shape[1], device=key_valid.device) == 0
    safe_kv = key_valid | ((~has_any)[:, None] & first[None, :])
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_kv[:, None, None, :], dropout_p=0.0, is_causal=False)
    return torch.where(has_any[:, None, None, None], out, torch.zeros_like(out))


class AsymmetricExpertLayerV8(nn.Module):

    def __init__(self, d_model: int, d_attn: int, num_heads: int, head_dim: int, ffn_dim: int) -> None:
        super().__init__()
        assert num_heads * head_dim == d_attn
        self.d_model = int(d_model)
        self.d_attn = int(d_attn)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)

        self.norm1 = AffineFreeFP32RMSNorm()
        self.norm2 = AffineFreeFP32RMSNorm()
        self.qkv = nn.Linear(d_model, 3 * d_attn, bias=False)
        self.q_norm = AffineFreeFP32RMSNorm()
        self.k_norm = AffineFreeFP32RMSNorm()
        self.o_proj = nn.Linear(d_attn, d_model, bias=False)
        self.ffn = BiasFreeSwiGLU(d_model, ffn_dim)

    def project_qkv(
        self, x: torch.Tensor, mod6: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod6.chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale_a.unsqueeze(1)) + shift_a.unsqueeze(1)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        B, S, _ = q.shape
        q = self.q_norm(q.view(B, S, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(B, S, self.num_heads, self.head_dim)).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        return q, k, v, (gate_a, shift_f, scale_f, gate_f)

    def finish_layer(
        self,
        x: torch.Tensor,
        attn_out_bh: torch.Tensor,
        post_ctx: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        gate_a, shift_f, scale_f, gate_f = post_ctx
        B, _, S, _ = attn_out_bh.shape
        attn_flat = attn_out_bh.transpose(1, 2).reshape(B, S, self.d_attn)
        x = x + gate_a.unsqueeze(1) * self.o_proj(attn_flat)
        h = self.norm2(x) * (1.0 + scale_f.unsqueeze(1)) + shift_f.unsqueeze(1)
        x = x + gate_f.unsqueeze(1) * self.ffn(h)
        return x


class AFv8PairedBridgeFlowModel(nn.Module):

    def __init__(self, cfg: AFv8Config) -> None:
        super().__init__()
        self.cfg = cfg
        df, da, dk = cfg.d_future, cfg.d_action, cfg.d_attn
        nh, hd, nl = cfg.num_heads, cfg.head_dim, cfg.num_layers
        if nl < 1:
            raise ValueError(f"AFv8Config.num_layers must be >= 1, got {nl}")
        if (not math.isfinite(cfg.sigma_f)) or cfg.sigma_f <= 0.0:
            raise ValueError(f"AFv8Config.sigma_f must be finite and > 0, got {cfg.sigma_f}")
        if cfg.route_mode not in ("route1_ttok", "route1_delta", "route2_z5"):
            raise ValueError(f"Unknown AFv8Config.route_mode={cfg.route_mode!r}")
        if cfg.lang_pe_mode not in ("legacy_prenorm", "postnorm_perhead"):
            raise ValueError(f"Unknown AFv8Config.lang_pe_mode={cfg.lang_pe_mode!r}")
        if cfg.use_lang_1d_pe and cfg.lang_pe_mode == "postnorm_perhead" and (hd % 2 != 0):
            raise ValueError(f"postnorm_perhead requires even head_dim, got {hd}")
        if cfg.action_target_mode not in ("aff6_clipped", "aff6_unclipped"):
            raise ValueError(f"Unknown AFv8Config.action_target_mode={cfg.action_target_mode!r}")
        if cfg.action_lambda_emb_mode not in ("legacy_linear", "gated_log2", "t_log2"):
            raise ValueError(f"Unknown AFv8Config.action_lambda_emb_mode={cfg.action_lambda_emb_mode!r}")
        if (cfg.action_lambda_emb_mode != "legacy_linear" or cfg.future_lambda_cond) and (not cfg.action_lambda_cond):
            raise ValueError("gated_log2 / t_log2 / future_lambda_cond require action_lambda_cond=True!")
        if int(cfg.state_cond_dim) != STATE_COND_DIM:
            raise ValueError(f"AFv8Config.state_cond_dim must be {STATE_COND_DIM}, got {cfg.state_cond_dim}")
        assert nh * hd == dk

        self.f_proj_zcur = nn.Linear(df, df, bias=False)
        self.f_proj_f0 = nn.Linear(df, df, bias=False)
        self.f_state_norm = nn.Identity()
        cond_dim = 2 * TAU_FOURIER_DIM + STATE_COND_DIM + 1
        self.f_cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, df, bias=True),
            nn.SiLU(),
            nn.Linear(df, df, bias=True),
        )
        self.f_adaln_proj = nn.Linear(df, 6 * df, bias=False)
        self.f_adaln_layer_scale = nn.Parameter(torch.ones(nl, 6 * df, dtype=torch.float32))
        self.f_adaln_bias = nn.Parameter(torch.zeros(nl, 6 * df, dtype=torch.float32))
        self.f_lang_in_norm = AffineFreeFP32RMSNorm()
        self.f_lang_kv = nn.Linear(LLADA_WTE_DIM, 2 * dk, bias=False)
        self.f_lang_k_norm = AffineFreeFP32RMSNorm()
        if cfg.use_future_intent_kv:
            self.f_intent_proj = nn.Linear(MOTION_DIM + 1, dk, bias=True)
            self.f_intent_in_norm = AffineFreeFP32RMSNorm()
            self.f_intent_kv = nn.Linear(dk, 2 * dk, bias=False)
            self.f_intent_k_norm = AffineFreeFP32RMSNorm()
        else:
            self.f_intent_proj = None
            self.f_intent_in_norm = None
            self.f_intent_kv = None
            self.f_intent_k_norm = None
        self.future_blocks = nn.ModuleList(
            [AsymmetricExpertLayerV8(df, dk, nh, hd, cfg.ffn_future) for _ in range(nl)]
        )
        self.future_out_norm = AffineFreeFP32RMSNorm()
        self.future_head = nn.Linear(df, df, bias=False)

        self.a_in_proj = nn.Linear(2 * MOTION_DIM, da, bias=True)
        self.grip_plan_emb_A = nn.Parameter(torch.zeros(da, dtype=torch.float32))
        self.a_state_norm = nn.Identity()
        cond_dim_a = cond_dim + (1 if cfg.action_lambda_cond else 0)
        self.a_cond_mlp = nn.Sequential(
            nn.Linear(cond_dim_a, da, bias=True),
            nn.SiLU(),
            nn.Linear(da, da, bias=True),
        )
        self.a_adaln_proj = nn.Linear(da, 6 * da, bias=False)
        self.a_adaln_layer_scale = nn.Parameter(torch.ones(nl, 6 * da, dtype=torch.float32))
        self.a_adaln_bias = nn.Parameter(torch.zeros(nl, 6 * da, dtype=torch.float32))
        self.a_lang_in_norm = AffineFreeFP32RMSNorm()
        self.a_lang_kv = nn.Linear(LLADA_WTE_DIM, 2 * dk, bias=False)
        self.a_lang_k_norm = AffineFreeFP32RMSNorm()
        if cfg.use_action_live_vis_kv:
            self.a_live_vis_in_norm = AffineFreeFP32RMSNorm()
            self.a_live_vis_kv = nn.Linear(df, 2 * dk, bias=False)
            self.a_live_vis_k_norm = AffineFreeFP32RMSNorm()
        else:
            self.a_live_vis_in_norm = None
            self.a_live_vis_kv = None
            self.a_live_vis_k_norm = None
        self.action_blocks = nn.ModuleList(
            [AsymmetricExpertLayerV8(da, dk, nh, hd, cfg.ffn_action) for _ in range(nl)]
        )
        self.action_out_norm = AffineFreeFP32RMSNorm()
        self.action_head = nn.Linear(da, MOTION_DIM, bias=False)

        self.register_buffer("pe_future_zero", build_2d_dualview_pe_fp32(14, 14, df, target_rms=PE_TARGET_RMS))
        self.register_buffer("pe_action_10", build_1d_pe_fp32(HORIZON, da, target_rms=PE_TARGET_RMS))
        self.register_buffer("pe_intent_10", build_1d_pe_fp32(HORIZON, dk, target_rms=PE_TARGET_RMS))
        self.register_buffer("pe_lang_128", build_1d_pe_fp32(128, dk, target_rms=PE_TARGET_RMS), persistent=False)
        self.register_buffer("sigma_a_vec", torch.tensor(cfg.sigma_a, dtype=torch.float32))
        if (not torch.isfinite(self.sigma_a_vec).all()) or bool((self.sigma_a_vec <= 0.0).any().item()):
            raise ValueError(f"FP32 sigma_a_vec must be finite and strictly > 0, got {self.sigma_a_vec.tolist()!r}!")
        if cfg.future_lambda_cond:
            self.f_lambda_gain: Optional[nn.Parameter] = nn.Parameter(torch.zeros(df, dtype=torch.float32))
        else:
            self.f_lambda_gain = None

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.f_adaln_proj.weight)
        nn.init.zeros_(self.a_adaln_proj.weight)
        with torch.no_grad():
            if self.cfg.action_lambda_cond:
                self.a_cond_mlp[0].weight[:, -1].zero_()
            if self.f_lambda_gain is not None:
                self.f_lambda_gain.zero_()
            df, da = self.cfg.d_future, self.cfg.d_action
            self.f_adaln_layer_scale.fill_(1.0)
            self.a_adaln_layer_scale.fill_(1.0)
            self.f_adaln_bias.zero_()
            self.f_adaln_bias[:, 2 * df : 3 * df] = 1.0
            self.f_adaln_bias[:, 5 * df : 6 * df] = 1.0
            self.a_adaln_bias.zero_()
            self.a_adaln_bias[:, 2 * da : 3 * da] = 1.0
            self.a_adaln_bias[:, 5 * da : 6 * da] = 1.0
            self.grip_plan_emb_A.zero_()
        nn.init.zeros_(self.future_head.weight)
        nn.init.zeros_(self.action_head.weight)

    def future_parameter_names(self) -> List[str]:
        return [
            n
            for n, p in self.named_parameters()
            if p.requires_grad and (n.startswith("f_") or n.startswith("future_"))
        ]

    def action_parameter_names(self) -> List[str]:
        return [
            n
            for n, p in self.named_parameters()
            if p.requires_grad and (n.startswith("a_") or n.startswith("action_") or n == "grip_plan_emb_A")
        ]

    def count_parameters_breakdown(self) -> Dict[str, int]:
        f_names = set(self.future_parameter_names())
        a_names = set(self.action_parameter_names())
        all_names = {n for n, p in self.named_parameters() if p.requires_grad}
        if (f_names & a_names) or ((f_names | a_names) != all_names):
            raise AssertionError(
                f"Expert parameter partition invalid! overlap={f_names & a_names}, unassigned={all_names - (f_names | a_names)}"
            )
        n_f = sum(p.numel() for n, p in self.named_parameters() if n in f_names)
        n_a = sum(p.numel() for n, p in self.named_parameters() if n in a_names)
        return {"future_params": n_f, "action_params": n_a, "total_trainable": n_f + n_a}

    def encode_lang_kv_pair(
        self, instr_wte: torch.Tensor, instr_valid: torch.Tensor
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        B, S, _ = instr_wte.shape
        nh, hd = self.cfg.num_heads, self.cfg.head_dim
        wte = torch.where(instr_valid.unsqueeze(-1), instr_wte.to(torch.float32), torch.zeros_like(instr_wte, dtype=torch.float32))

        def _proj(in_norm: AffineFreeFP32RMSNorm, lin: nn.Linear, knorm: AffineFreeFP32RMSNorm) -> Tuple[torch.Tensor, torch.Tensor]:
            w_n = torch.where(instr_valid.unsqueeze(-1), in_norm(wte), torch.zeros_like(wte))
            k, v = lin(w_n).chunk(2, dim=-1)
            if self.cfg.use_lang_1d_pe:
                if self.cfg.lang_pe_mode == "postnorm_perhead":
                    if S > int(self.pe_lang_128.shape[0]):
                        raise ValueError(f"instr length S={S} exceeds fixed 128-token language PE table!")
                    pe_l = self.pe_lang_128[:S].to(device=wte.device, dtype=torch.float32)
                    ph = pe_l.reshape(S, 2, hd // 2, nh).permute(0, 3, 2, 1).reshape(S, nh, hd)
                    kh = knorm(k.view(B, S, nh, hd)) + ph.unsqueeze(0)
                    k = knorm(kh).transpose(1, 2)
                else:
                    if S <= int(self.pe_lang_128.shape[0]):
                        pe_l = self.pe_lang_128[:S].to(device=wte.device, dtype=torch.float32)
                    else:
                        pe_l = build_1d_pe_fp32(S, nh * hd, target_rms=PE_TARGET_RMS).to(device=wte.device, dtype=torch.float32)
                    k = knorm((k + pe_l.unsqueeze(0)).view(B, S, nh, hd)).transpose(1, 2)
            else:
                k = knorm(k.view(B, S, nh, hd)).transpose(1, 2)
            v = v.view(B, S, nh, hd).transpose(1, 2)
            m4 = instr_valid[:, None, :, None]
            return torch.where(m4, k, torch.zeros_like(k)), torch.where(m4, v, torch.zeros_like(v))

        return (
            _proj(self.f_lang_in_norm, self.f_lang_kv, self.f_lang_k_norm),
            _proj(self.a_lang_in_norm, self.a_lang_kv, self.a_lang_k_norm),
        )

    def precompute_action_live_vis_kv(
        self,
        z_cur: torch.Tensor,
        vis_valid: torch.Tensor,
        pe_f: torch.Tensor,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if self.a_live_vis_kv is None or self.a_live_vis_k_norm is None or self.a_live_vis_in_norm is None:
            return None
        B, S, _ = z_cur.shape
        nh, hd = self.cfg.num_heads, self.cfg.head_dim
        vv = vis_valid.unsqueeze(-1)
        zc_s = torch.where(vv, z_cur.to(torch.float32), torch.zeros_like(z_cur, dtype=torch.float32))
        inp = torch.where(vv, self.a_live_vis_in_norm(zc_s) + pe_f, torch.zeros_like(zc_s))
        k, v = self.a_live_vis_kv(inp).chunk(2, dim=-1)
        k = self.a_live_vis_k_norm(k.view(B, S, nh, hd)).transpose(1, 2)
        v = v.view(B, S, nh, hd).transpose(1, 2)
        m4 = vis_valid[:, None, :, None]
        return torch.where(m4, k, torch.zeros_like(k)), torch.where(m4, v, torch.zeros_like(v))

    def precompute_future_intent_kv(
        self,
        A_D_10: torch.Tensor,
        g_soft_10: torch.Tensor,
        phase_bit: torch.Tensor,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self.f_intent_proj is None or self.f_intent_in_norm is None or self.f_intent_kv is None or self.f_intent_k_norm is None:
            return None
        B = int(A_D_10.shape[0])
        dev = A_D_10.device
        nh, hd = self.cfg.num_heads, self.cfg.head_dim
        is_p5 = phase_bit.reshape(B) > 0.5
        slot_idx = torch.arange(HORIZON, device=dev).unsqueeze(0)
        intent_valid = (~is_p5[:, None]) | (slot_idx >= SUFFIX_LEN)
        raw_in = torch.cat([A_D_10.to(torch.float32), g_soft_10.to(torch.float32).unsqueeze(-1)], dim=-1)
        raw_in = torch.where(intent_valid.unsqueeze(-1), raw_in, torch.zeros_like(raw_in))
        h_act = F.silu(self.f_intent_proj(raw_in))
        h_act_safe = torch.where(intent_valid.unsqueeze(-1), h_act, torch.ones_like(h_act))
        pe_int = self.pe_intent_10.to(device=dev, dtype=torch.float32).unsqueeze(0)
        h_int = torch.where(intent_valid.unsqueeze(-1), self.f_intent_in_norm(h_act_safe) + pe_int, torch.zeros_like(h_act))
        ki, vi = self.f_intent_kv(h_int).chunk(2, dim=-1)
        ki = self.f_intent_k_norm(ki.view(B, HORIZON, nh, hd)).transpose(1, 2)
        vi = vi.view(B, HORIZON, nh, hd).transpose(1, 2)
        m4 = intent_valid[:, None, :, None]
        return torch.where(m4, ki, torch.zeros_like(ki)), torch.where(m4, vi, torch.zeros_like(vi)), intent_valid

    def forward_velocity(
        self,
        *,
        F_s: torch.Tensor,
        A_t: torch.Tensor,
        s_tau: torch.Tensor,
        t_tau: torch.Tensor,
        Z_cur: torch.Tensor,
        F_0: torch.Tensor,
        A_D_10: torch.Tensor,
        g_soft_10: torch.Tensor,
        state_22: torch.Tensor,
        phase_bit: torch.Tensor,
        vis_valid: torch.Tensor,
        lang_kv_f: Tuple[torch.Tensor, torch.Tensor],
        lang_kv_a: Tuple[torch.Tensor, torch.Tensor],
        lang_valid_f: torch.Tensor,
        lang_valid_a: torch.Tensor,
        pe_f: Optional[torch.Tensor] = None,
        a_live_vis_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        f_intent_kv: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        f_static_ctx: Optional[torch.Tensor] = None,
        disable_action_live_kv: bool = False,
        disable_action_future_read: bool = False,
        action_lambda: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = int(F_s.shape[0])
        dev = F_s.device
        dev_type = "cuda" if dev.type == "cuda" else "cpu"

        with torch.autocast(dev_type, enabled=False):
            F_s = F_s.to(torch.float32)
            A_t = A_t.to(torch.float32)
            ph_f = phase_bit.to(device=dev, dtype=torch.float32).reshape(B, 1)
            is_p5 = ph_f.squeeze(-1) > 0.5
            if pe_f is None:
                pe_f = self.pe_future_zero.to(device=dev, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)

            emb_s = sinusoidal_1d_fp64(s_tau.view(B), TAU_FOURIER_DIM)
            emb_t = sinusoidal_1d_fp64(t_tau.view(B), TAU_FOURIER_DIM)
            st_f = self.f_state_norm(state_22.to(torch.float32))
            st_a = self.a_state_norm(state_22.to(torch.float32))
            cond_raw_f = torch.cat([emb_s, emb_t, st_f, ph_f], dim=-1)
            cond_raw_a = torch.cat([emb_s, emb_t, st_a, ph_f], dim=-1)

            lam_feat: Optional[torch.Tensor] = None
            if self.cfg.action_lambda_cond:
                if self.cfg.action_lambda_emb_mode in ("gated_log2", "t_log2"):
                    if action_lambda is None:
                        lam_safe = torch.ones((B,), device=dev, dtype=torch.float32)
                    else:
                        lam_safe = action_lambda.to(device=dev, dtype=torch.float32).reshape(B)
                    if not torch.compiler.is_compiling():
                        if (not torch.isfinite(lam_safe).all()) or bool((lam_safe <= 0.0).any().item()):
                            raise ValueError(f"{self.cfg.action_lambda_emb_mode} requires finite action_lambda > 0!")
                    t_f = t_tau.to(device=dev, dtype=torch.float32).reshape(B)
                    t_gate = (
                        t_f.clamp(0.0, 1.0)
                        if self.cfg.action_lambda_emb_mode == "t_log2"
                        else (8.0 * t_f).clamp(0.0, 1.0)
                    )
                    lam_feat = (t_gate * torch.log2(lam_safe)).view(B, 1)
                else:
                    if action_lambda is None:
                        lam_feat = torch.zeros((B, 1), device=dev, dtype=torch.float32)
                    else:
                        lam_feat = (action_lambda.to(device=dev, dtype=torch.float32).reshape(B) - 1.0).view(B, 1)
                cond_raw_a = torch.cat([cond_raw_a, lam_feat], dim=-1)

            vv3 = vis_valid.unsqueeze(-1)
            F_s_safe = torch.where(vv3, F_s, torch.zeros_like(F_s))
            if f_static_ctx is None:
                zcur_s = torch.where(vv3, Z_cur.to(torch.float32), torch.zeros_like(F_s_safe))
                f0_s = torch.where(vv3, F_0.to(torch.float32), torch.zeros_like(F_s_safe))
                f_ctx = self.f_proj_zcur(zcur_s) + self.f_proj_f0(f0_s)
            else:
                f_ctx = torch.where(vv3, f_static_ctx, torch.zeros_like(F_s_safe))
            h_f = torch.where(vv3, F_s_safe + f_ctx + pe_f, torch.zeros_like(F_s_safe))

            if self.f_lambda_gain is not None:
                assert lam_feat is not None
                f_pre = self.f_cond_mlp[0](cond_raw_f) + lam_feat * self.f_lambda_gain.view(1, -1)
                f_c = self.f_cond_mlp[2](self.f_cond_mlp[1](f_pre))
            else:
                f_c = self.f_cond_mlp(cond_raw_f)
            mod_f = (
                self.f_adaln_proj(F.silu(f_c)).unsqueeze(1) * self.f_adaln_layer_scale.unsqueeze(0)
                + self.f_adaln_bias.unsqueeze(0)
            )

            if f_intent_kv is None and self.f_intent_kv is not None:
                f_intent_kv = self.precompute_future_intent_kv(A_D_10, g_soft_10, ph_f)

            ad_active = torch.where(is_p5[:, None, None], A_D_10[:, SUFFIX_LEN:, :], A_D_10[:, :SUFFIX_LEN, :]).to(torch.float32)
            gs_active = torch.where(is_p5[:, None], g_soft_10[:, SUFFIX_LEN:], g_soft_10[:, :SUFFIX_LEN]).to(torch.float32)
            pe_a10 = self.pe_action_10.to(device=dev, dtype=torch.float32)
            pe_a_active = torch.where(
                is_p5[:, None, None],
                pe_a10[SUFFIX_LEN:, :].unsqueeze(0),
                pe_a10[:SUFFIX_LEN, :].unsqueeze(0),
            )
            a_in = torch.cat([A_t, ad_active], dim=-1)
            h_a = self.a_in_proj(a_in) + gs_active.unsqueeze(-1) * self.grip_plan_emb_A.view(1, 1, -1) + pe_a_active

            a_c = self.a_cond_mlp(cond_raw_a)
            mod_a = (
                self.a_adaln_proj(F.silu(a_c)).unsqueeze(1) * self.a_adaln_layer_scale.unsqueeze(0)
                + self.a_adaln_bias.unsqueeze(0)
            )
            if a_live_vis_kv is None and self.a_live_vis_kv is not None:
                a_live_vis_kv = self.precompute_action_live_vis_kv(Z_cur, vis_valid, pe_f)

            kl_f, vl_f = lang_kv_f
            kl_a, vl_a = lang_kv_a

            for l_idx in range(self.cfg.num_layers):
                q_f, k_f, v_f, post_f = self.future_blocks[l_idx].project_qkv(h_f, mod_f[:, l_idx, :])
                q_a, k_a, v_a, post_a = self.action_blocks[l_idx].project_qkv(h_a, mod_a[:, l_idx, :])

                attn_f = (
                    _safe_sdpa_group(q_f, k_f, v_f, vis_valid)
                    + _safe_sdpa_group(q_f, k_a.detach(), v_a.detach(), None)
                    + _safe_sdpa_group(q_f, kl_f, vl_f, lang_valid_f)
                )
                if f_intent_kv is not None:
                    attn_f = attn_f + _safe_sdpa_group(q_f, f_intent_kv[0], f_intent_kv[1], f_intent_kv[2])
                h_f = self.future_blocks[l_idx].finish_layer(h_f, attn_f, post_f)
                h_f = torch.where(vv3, h_f, torch.zeros_like(h_f))

                attn_a = _safe_sdpa_group(q_a, k_a, v_a, None) + _safe_sdpa_group(q_a, kl_a, vl_a, lang_valid_a)
                if not disable_action_future_read:
                    attn_a = attn_a + _safe_sdpa_group(q_a, k_f.detach(), v_f.detach(), vis_valid)
                if (a_live_vis_kv is not None) and (not disable_action_live_kv):
                    attn_a = attn_a + _safe_sdpa_group(q_a, a_live_vis_kv[0], a_live_vis_kv[1], vis_valid)
                h_a = self.action_blocks[l_idx].finish_layer(h_a, attn_a, post_a)

            v_F = self.future_head(self.future_out_norm(h_f))
            v_F = torch.where(vv3, v_F, torch.zeros_like(v_F))
            v_A = self.action_head(self.action_out_norm(h_a))
            return v_F, v_A

    @torch.no_grad()
    def sample_coupled_ode(
        self,
        *,
        F_0: torch.Tensor,
        A_D_10: torch.Tensor,
        p_open_10: torch.Tensor,
        Z_cur: torch.Tensor,
        state_22: torch.Tensor,
        phase_bit: Union[float, int, torch.Tensor],
        lang_kv_f: Tuple[torch.Tensor, torch.Tensor],
        lang_kv_a: Tuple[torch.Tensor, torch.Tensor],
        lang_valid: torch.Tensor,
        eps_F: Optional[torch.Tensor] = None,
        eps_A: Optional[torch.Tensor] = None,
        ode_grid: Sequence[float] = ODE_GRIDS_V8["k4_front"],
        ode_solver: str = "euler",
        res_alpha: float = 1.0,
        noise_scale_F: float = 1.0,
        noise_scale_A: float = 1.0,
        freeze_future_ode: bool = False,
        disable_action_live_kv: bool = False,
        disable_action_future_read: bool = False,
        vis_valid: Optional[torch.Tensor] = None,
        f_static_f0: Optional[torch.Tensor] = None,
        action_lambda: Optional[torch.Tensor] = None,
        noise_scale_A_tensor: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = int(A_D_10.shape[0])
        dev = A_D_10.device
        dev_type = "cuda" if dev.type == "cuda" else "cpu"
        grid = tuple(float(x) for x in ode_grid)
        if (
            len(grid) < 2
            or any(not math.isfinite(x) for x in grid)
            or abs(grid[0]) > 1e-9
            or abs(grid[-1] - 1.0) > 1e-9
            or any(grid[i] >= grid[i + 1] for i in range(len(grid) - 1))
        ):
            raise ValueError(f"Invalid ODE grid (must be finite, strictly increasing, 0.0 -> 1.0): {grid}")
        for _nm, _val in (("noise_scale_F", noise_scale_F), ("noise_scale_A", noise_scale_A), ("res_alpha", res_alpha)):
            if not math.isfinite(float(_val)):
                raise ValueError(f"Non-finite {_nm}={_val!r} in sample_coupled_ode!")
        if float(noise_scale_F) < 0.0 or float(noise_scale_A) < 0.0:
            raise ValueError(f"Negative noise scale not allowed: F={noise_scale_F}, A={noise_scale_A}")
        if ode_solver not in ("euler", "mid1_euler"):
            raise ValueError(f"Unknown ode_solver={ode_solver!r}")
        if ode_solver == "mid1_euler":
            canon_mid = tuple(float(x) for x in ODE_GRIDS_V8["k4_front"])
            if len(grid) != len(canon_mid) or any(abs(a - b) > 1e-12 for a, b in zip(grid, canon_mid)):
                raise ValueError(f"ode_solver='mid1_euler' requires canonical ode_grid='k4_front' {canon_mid}, got {grid}!")

        with torch.autocast(dev_type, enabled=False):
            if vis_valid is None:
                vis_valid = torch.ones((B, DINO_TOTAL_TOKENS), device=dev, dtype=torch.bool)
            if isinstance(phase_bit, torch.Tensor):
                ph_t = phase_bit.to(device=dev, dtype=torch.float32).reshape(B)
            else:
                ph_t = torch.full((B,), float(phase_bit), device=dev, dtype=torch.float32)
            is_p5 = ph_t > 0.5
            g_soft_10 = compute_soft_grip_from_p_open(p_open_10.to(device=dev))
            A_D_active = torch.where(is_p5[:, None, None], A_D_10[:, SUFFIX_LEN:, :], A_D_10[:, :SUFFIX_LEN, :])
            pe_f = self.pe_future_zero.to(device=dev, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)

            vv3 = vis_valid.unsqueeze(-1)
            Z_cur_s = torch.where(vv3, Z_cur.to(torch.float32), torch.zeros_like(Z_cur, dtype=torch.float32))
            F_0_s = torch.where(vv3, F_0.to(torch.float32), torch.zeros_like(F_0, dtype=torch.float32))
            if f_static_f0 is None:
                f_static_ctx = self.f_proj_zcur(Z_cur_s) + self.f_proj_f0(F_0_s)
            else:
                f_static_ctx = self.f_proj_zcur(Z_cur_s) + torch.where(vv3, f_static_f0.to(torch.float32), torch.zeros_like(Z_cur_s))
            a_live_vis_kv = self.precompute_action_live_vis_kv(Z_cur_s, vis_valid, pe_f)
            f_intent_kv = self.precompute_future_intent_kv(A_D_10, g_soft_10, ph_t)

            F_cur = F_0_s
            if eps_F is not None and noise_scale_F > 0.0:
                F_cur = F_cur + (float(self.cfg.sigma_f) * float(noise_scale_F)) * eps_F.to(device=dev, dtype=torch.float32)
            F_cur = torch.where(vv3, F_cur, torch.zeros_like(F_cur))

            A_cur_64 = A_D_active.to(torch.float64)
            if eps_A is not None:
                if noise_scale_A_tensor is not None:
                    sig_a64 = self.sigma_a_vec.to(device=dev, dtype=torch.float64).view(1, 1, MOTION_DIM) * noise_scale_A_tensor.to(device=dev, dtype=torch.float64).view(1, 1, 1)
                    A_cur_64 = A_cur_64 + sig_a64 * eps_A.to(device=dev, dtype=torch.float64)
                elif noise_scale_A > 0.0:
                    sig_a64 = self.sigma_a_vec.to(device=dev, dtype=torch.float64).view(1, 1, MOTION_DIM) * float(noise_scale_A)
                    A_cur_64 = A_cur_64 + sig_a64 * eps_A.to(device=dev, dtype=torch.float64)

            lam_t_eff: Optional[torch.Tensor] = None
            if self.cfg.action_lambda_cond:
                if action_lambda is not None:
                    lam_t_eff = action_lambda.to(device=dev, dtype=torch.float32).reshape(B)
                elif noise_scale_A_tensor is not None:
                    lam_t_eff = noise_scale_A_tensor.to(device=dev, dtype=torch.float32).reshape(1).expand(B)
                else:
                    lam_t_eff = torch.full((B,), float(noise_scale_A), device=dev, dtype=torch.float32)
                if (not torch.compiler.is_compiling()) and self.cfg.action_lambda_emb_mode in ("gated_log2", "t_log2"):
                    if (not torch.isfinite(lam_t_eff).all()) or bool((lam_t_eff <= 0.0).any().item()):
                        raise ValueError(f"{self.cfg.action_lambda_emb_mode} sample_coupled_ode requires strictly positive action_lambda > 0!")

            def _eval_vel(fc: torch.Tensor, ac64: torch.Tensor, tau_val: float) -> Tuple[torch.Tensor, torch.Tensor]:
                tt = torch.full((B,), float(tau_val), device=dev, dtype=torch.float32)
                return self.forward_velocity(
                    F_s=fc,
                    A_t=ac64.to(torch.float32),
                    s_tau=tt,
                    t_tau=tt,
                    Z_cur=Z_cur_s,
                    F_0=F_0_s,
                    A_D_10=A_D_10,
                    g_soft_10=g_soft_10,
                    state_22=state_22,
                    phase_bit=ph_t,
                    vis_valid=vis_valid,
                    lang_kv_f=lang_kv_f,
                    lang_kv_a=lang_kv_a,
                    lang_valid_f=lang_valid,
                    lang_valid_a=lang_valid,
                    pe_f=pe_f,
                    a_live_vis_kv=a_live_vis_kv,
                    f_intent_kv=f_intent_kv,
                    f_static_ctx=f_static_ctx,
                    disable_action_live_kv=disable_action_live_kv,
                    disable_action_future_read=disable_action_future_read,
                    action_lambda=lam_t_eff,
                )

            if ode_solver == "mid1_euler":
                vf0, va0 = _eval_vel(F_cur, A_cur_64, 0.0)
                F_mid = F_cur if freeze_future_ode else (F_cur + 0.125 * vf0)
                A_mid_64 = A_cur_64 + 0.125 * va0.to(torch.float64)
                vf_m, va_m = _eval_vel(F_mid, A_mid_64, 0.125)
                if not freeze_future_ode:
                    F_cur = F_cur + 0.25 * vf_m
                A_cur_64 = A_cur_64 + 0.25 * va_m.to(torch.float64)
                for tk, dt_s in ((0.25, 0.375), (0.625, 0.375)):
                    vf_s, va_s = _eval_vel(F_cur, A_cur_64, tk)
                    if not freeze_future_ode:
                        F_cur = F_cur + float(dt_s) * vf_s
                    A_cur_64 = A_cur_64 + float(dt_s) * va_s.to(torch.float64)
            else:
                for k in range(len(grid) - 1):
                    tau_k = grid[k]
                    dt = grid[k + 1] - grid[k]
                    v_F, v_A = _eval_vel(F_cur, A_cur_64, tau_k)
                    if not freeze_future_ode:
                        F_cur = F_cur + float(dt) * v_F
                    A_cur_64 = A_cur_64 + float(dt) * v_A.to(torch.float64)

            if abs(float(res_alpha) - 1.0) > 1e-12:
                A_d64 = A_D_active.to(torch.float64)
                A_cur_64 = A_d64 + float(res_alpha) * (A_cur_64 - A_d64)

            return F_cur, A_cur_64


class EMAModelFp32V8:

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.num_updates: int = 0
        self.shadow: Dict[str, torch.Tensor] = {
            k: p.detach().clone().to(dtype=torch.float32)
            for k, p in model.named_parameters()
            if p.requires_grad
        }

    def current_decay(self) -> float:
        s = float(self.num_updates)
        return min(self.decay, (1.0 + s) / (10.0 + s))

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        d = self.current_decay()
        one_m_d = 1.0 - d
        for k, p in model.named_parameters():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(p.detach().to(device=self.shadow[k].device, dtype=torch.float32), alpha=one_m_d)
        self.num_updates += 1
        return d

    def copy_to(self, model: nn.Module) -> None:
        with torch.no_grad():
            params = dict(model.named_parameters())
            for k, v in self.shadow.items():
                params[k].copy_(v.to(device=params[k].device, dtype=params[k].dtype))

    def state_dict(self) -> Dict[str, object]:
        return {
            "decay": self.decay,
            "num_updates": int(self.num_updates),
            "shadow": {k: v.detach().cpu().to(torch.float32) for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: Dict[str, object], device: torch.device) -> None:
        self.decay = float(state["decay"])
        self.num_updates = int(state["num_updates"])
        sh = state["shadow"]
        assert isinstance(sh, dict)
        if set(sh.keys()) != set(self.shadow.keys()):
            raise KeyError("EMA shadow key mismatch!")
        for k in self.shadow.keys():
            v = sh[k]
            if tuple(v.shape) != tuple(self.shadow[k].shape) or v.dtype != torch.float32 or (not torch.isfinite(v).all()):
                raise ValueError(f"Invalid EMA tensor for {k}: shape={tuple(v.shape)} dtype={v.dtype}")
            self.shadow[k] = v.to(device=device, dtype=torch.float32).clone()


def load_parent_w0_matching(model: nn.Module, parent_state_dict: Dict[str, torch.Tensor]) -> Dict[str, int]:
    if not isinstance(parent_state_dict, dict) or len(parent_state_dict) == 0:
        raise ValueError("Empty parent_state_dict in load_parent_w0_matching!")
    copied = 0
    skipped = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in parent_state_dict and tuple(parent_state_dict[name].shape) == tuple(p.shape):
                src_t = parent_state_dict[name]
                if not torch.isfinite(src_t).all():
                    raise FloatingPointError(f"Non-finite parent W_0 tensor for {name}!")
                p.copy_(src_t.to(device=p.device, dtype=p.dtype))
                copied += 1
            else:
                skipped += 1
    if copied == 0:
        raise ValueError("load_parent_w0_matching copied 0 parameters!")
    return {"copied_params": copied, "fresh_params": skipped}


def build_optimizer_param_groups_v8(model: AFv8PairedBridgeFlowModel, weight_decay: float = 0.01) -> List[Dict[str, object]]:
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
