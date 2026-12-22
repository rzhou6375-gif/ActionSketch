from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


VISUAL_OFFSET = 126349
VISION_BINS = 8192
ACTION_OFFSET = 134541
ACTION_BINS = 16
MASK_ID = 126336
FUTURE_SLICE = (388, 644)
ACTION_SLICE = (646, 716)


@dataclass(frozen=True)
class DCCMConfig:
    coupling_budget: float = 0.30
    interior_share: float = 2.0 / 3.0
    alpha_interior: float = 1.0
    alpha_boundary: float = 0.02
    min_noise_scale: float = 0.05
    min_simplex_weight: float = 1e-6
    loss_mode: str = "simplex_weighted_subspace"

    def validate(self) -> None:
        if not (0.0 <= self.coupling_budget <= 1.0):
            raise ValueError(f"coupling_budget must be in [0, 1], got {self.coupling_budget}")
        if not (0.0 <= self.interior_share <= 1.0):
            raise ValueError(f"interior_share must be in [0, 1], got {self.interior_share}")
        if self.alpha_interior <= 0.0 or self.alpha_boundary <= 0.0:
            raise ValueError("Dirichlet concentration parameters must be strictly positive")
        if not (0.0 < self.min_noise_scale < 1.0):
            raise ValueError(f"min_noise_scale must be in (0, 1), got {self.min_noise_scale}")
        if not (0.0 < self.min_simplex_weight < 0.01):
            raise ValueError(f"min_simplex_weight must be in (0, 0.01), got {self.min_simplex_weight}")
        if self.loss_mode not in ("simplex_weighted_subspace", "token_mean_subspace"):
            raise ValueError(f"Unknown DCCM loss_mode: {self.loss_mode}")

    def to_contract(self) -> Dict[str, object]:
        self.validate()
        p_diag = round(1.0 - self.coupling_budget, 6)
        p_int = round(self.coupling_budget * self.interior_share, 6)
        p_edge = round(self.coupling_budget * (1.0 - self.interior_share), 6)
        return {
            "policy": "dirichlet_coupled_causal_masking_v1",
            "coupling_budget_lambda": self.coupling_budget,
            "interior_share": self.interior_share,
            "regime_probabilities": {
                "diagonal_anchor_dir_inf": p_diag,
                "simplex_interior_dir_alpha_int": p_int,
                "causal_boundary_dir_alpha_edge": p_edge,
            },
            "alpha_interior": self.alpha_interior,
            "alpha_boundary": self.alpha_boundary,
            "min_noise_scale": self.min_noise_scale,
            "min_simplex_weight": self.min_simplex_weight,
            "loss_mode": self.loss_mode,
            "visual_subspace": [VISUAL_OFFSET, VISUAL_OFFSET + VISION_BINS],
            "action_subspace": [ACTION_OFFSET, ACTION_OFFSET + ACTION_BINS],
        }


def _sample_symmetric_beta(
    batch_size: int,
    alpha: float,
    device: torch.device,
    eps: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    gen_dev = generator.device if generator is not None else device

    if alpha == 1.0:
        w_f = torch.empty(batch_size, dtype=torch.float64, device=gen_dev).uniform_(0.0, 1.0, generator=generator)
    elif alpha < 1.0:
        inv_a = 1.0 / float(alpha)
        k_prop = 16
        u1 = torch.empty((batch_size, k_prop), dtype=torch.float64, device=gen_dev).uniform_(1e-15, 1.0, generator=generator)
        u2 = torch.empty((batch_size, k_prop), dtype=torch.float64, device=gen_dev).uniform_(1e-15, 1.0, generator=generator)
        lx = torch.log(u1) * inv_a
        ly = torch.log(u2) * inv_a
        ok = torch.logaddexp(lx, ly) <= 0.0
        cand = torch.sigmoid(lx - ly)
        first_idx = ok.to(torch.int64).argmax(dim=-1, keepdim=True)
        any_ok = ok.any(dim=-1)
        picked = cand.gather(1, first_idx).squeeze(1)
        coin = torch.empty(batch_size, dtype=torch.float64, device=gen_dev).uniform_(0.0, 1.0, generator=generator)
        fallback = torch.where(coin < 0.5, eps, 1.0 - eps)
        w_f = torch.where(any_ok, picked, fallback)
    else:
        import numpy as np

        seed_u64 = int(torch.randint(0, 2**63 - 1, (1,), device=gen_dev, generator=generator).item())
        g_np = np.random.default_rng(seed_u64).gamma(float(alpha), 1.0, size=(batch_size, 2))
        g = torch.from_numpy(g_np).to(device=gen_dev, dtype=torch.float64)
        w_f = g[:, 0] / (g[:, 0] + g[:, 1]).clamp(min=1e-30)

    return w_f.clamp(min=eps, max=1.0 - eps).to(device=device, dtype=torch.float32)


def compute_dccm_subspace_loss(
    hidden: torch.Tensor,
    w_out: torch.Tensor,
    labels: torch.Tensor,
    w_f: torch.Tensor,
    w_a: torch.Tensor,
    cfg: DCCMConfig = DCCMConfig(),
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    h_f = hidden[:, FUTURE_SLICE[0]:FUTURE_SLICE[1], :]
    h_a = hidden[:, ACTION_SLICE[0]:ACTION_SLICE[1], :]

    logits_f = F.linear(h_f, w_out.narrow(0, VISUAL_OFFSET, VISION_BINS))
    logits_a = F.linear(h_a, w_out.narrow(0, ACTION_OFFSET, ACTION_BINS))

    lbl_f = labels[:, FUTURE_SLICE[0]:FUTURE_SLICE[1]]
    lbl_a = labels[:, ACTION_SLICE[0]:ACTION_SLICE[1]]

    vf = lbl_f.ne(-100)
    va = lbl_a.ne(-100)
    tf = torch.where(vf, lbl_f - VISUAL_OFFSET, -100)
    ta = torch.where(va, lbl_a - ACTION_OFFSET, -100)

    bsz = hidden.shape[0]
    ce_f = F.cross_entropy(
        logits_f.float().reshape(-1, VISION_BINS), tf.reshape(-1), ignore_index=-100, reduction="none"
    ).reshape(bsz, -1)
    ce_a = F.cross_entropy(
        logits_a.float().reshape(-1, ACTION_BINS), ta.reshape(-1), ignore_index=-100, reduction="none"
    ).reshape(bsz, -1)

    sum_f = ce_f.sum(dim=-1)
    sum_a = ce_a.sum(dim=-1)
    cnt_f = vf.sum(dim=-1).to(torch.float32)
    cnt_a = va.sum(dim=-1).to(torch.float32)

    if cfg.loss_mode == "token_mean_subspace":
        loss = (sum_f.sum() + sum_a.sum()) / (cnt_f.sum() + cnt_a.sum()).clamp(min=1.0)
    else:
        mean_f = sum_f / cnt_f.clamp(min=1.0)
        mean_a = sum_a / cnt_a.clamp(min=1.0)
        act_f = cnt_f > 0
        act_a = cnt_a > 0
        ef = torch.where(act_f, w_f.clamp(min=cfg.min_simplex_weight), torch.zeros_like(w_f))
        ea = torch.where(act_a, w_a.clamp(min=cfg.min_simplex_weight), torch.zeros_like(w_a))
        denom = ef + ea
        active_sample = denom > 0
        tw_f = ef / denom.clamp(min=1e-12)
        tw_a = ea / denom.clamp(min=1e-12)
        loss_per_sample = tw_f * mean_f + tw_a * mean_a
        loss = (loss_per_sample * active_sample.to(torch.float32)).sum() / active_sample.sum().to(torch.float32).clamp(min=1.0)

    stats = {
        "sum_f": sum_f.sum().detach(),
        "sum_a": sum_a.sum().detach(),
        "cnt_f": cnt_f.sum().detach(),
        "cnt_a": cnt_a.sum().detach(),
    }
    return loss, stats
