from __future__ import annotations

import hashlib
import json
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LFQ_VOCAB: int = 8192
LFQ_VIEW_TOKENS: int = 128
LFQ_TOTAL_TOKENS: int = 256
DINO_VIEW_TOKENS: int = 196
DINO_TOTAL_TOKENS: int = 392
DINO_DIM: int = 768


class PosteriorCommutingLifterV8(nn.Module):

    def __init__(
        self,
        *,
        code_dim: int = 32,
        num_kernels: int = 4,
        dino_dim: int = DINO_DIM,
        use_patch_bias: bool = True,
    ) -> None:
        super().__init__()
        self.code_dim = int(code_dim)
        self.num_kernels = int(num_kernels)
        self.dino_dim = int(dino_dim)
        self.use_patch_bias = bool(use_patch_bias)

        self.E_tok = nn.Parameter(torch.empty(LFQ_VOCAB, self.code_dim, dtype=torch.float32))
        self.S_static = nn.Parameter(torch.empty(self.num_kernels, DINO_VIEW_TOKENS, LFQ_VIEW_TOKENS, dtype=torch.float32))
        self.S_wrist = nn.Parameter(torch.empty(self.num_kernels, DINO_VIEW_TOKENS, LFQ_VIEW_TOKENS, dtype=torch.float32))
        self.W_static = nn.Parameter(torch.empty(self.num_kernels * self.code_dim, self.dino_dim, dtype=torch.float32))
        self.W_wrist = nn.Parameter(torch.empty(self.num_kernels * self.code_dim, self.dino_dim, dtype=torch.float32))
        if self.use_patch_bias:
            self.b_static = nn.Parameter(torch.zeros(DINO_VIEW_TOKENS, self.dino_dim, dtype=torch.float32))
            self.b_wrist = nn.Parameter(torch.zeros(DINO_VIEW_TOKENS, self.dino_dim, dtype=torch.float32))
        else:
            self.register_parameter("b_static", None)
            self.register_parameter("b_wrist", None)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.E_tok, mean=0.0, std=1.0 / (self.code_dim ** 0.5))
        with torch.no_grad():
            eye_128 = torch.eye(LFQ_VIEW_TOKENS, dtype=torch.float32).view(LFQ_VIEW_TOKENS, 1, 8, 16)
            up = F.interpolate(eye_128, size=(14, 14), mode="bilinear", align_corners=False)
            base_s = up.view(LFQ_VIEW_TOKENS, DINO_VIEW_TOKENS).t().contiguous()
            for s_param in (self.S_static, self.S_wrist):
                s_param.copy_(base_s.unsqueeze(0).expand(self.num_kernels, -1, -1))
                if self.num_kernels > 1:
                    s_param.add_(torch.randn_like(s_param) * 0.02)
        nn.init.xavier_uniform_(self.W_static)
        nn.init.xavier_uniform_(self.W_wrist)
        if self.b_static is not None:
            nn.init.zeros_(self.b_static)
        if self.b_wrist is not None:
            nn.init.zeros_(self.b_wrist)

    def config_dict(self) -> Dict[str, object]:
        return {
            "arch": "PosteriorCommutingLifterV8",
            "lfq_vocab": LFQ_VOCAB,
            "code_dim": self.code_dim,
            "num_kernels": self.num_kernels,
            "dino_dim": self.dino_dim,
            "use_patch_bias": self.use_patch_bias,
        }

    def e_tok_sha256(self) -> str:
        arr = self.E_tok.detach().cpu().to(torch.float32).contiguous().numpy()
        return hashlib.sha256(arr.tobytes()).hexdigest()

    def weights_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(json.dumps(self.config_dict(), sort_keys=True).encode("utf-8"))
        for k in sorted(self.state_dict().keys()):
            t = self.state_dict()[k].detach().cpu().to(torch.float32).contiguous().numpy()
            h.update(k.encode("utf-8"))
            h.update(t.tobytes())
        return h.hexdigest()

    def lift_from_u(self, u: torch.Tensor) -> torch.Tensor:
        if u.ndim != 3 or tuple(u.shape[1:]) != (LFQ_TOTAL_TOKENS, self.code_dim):
            raise ValueError(f"Expected u shape (B, 256, {self.code_dim}), got {tuple(u.shape)}")
        dev_type = "cuda" if u.device.type == "cuda" else "cpu"
        with torch.autocast(dev_type, enabled=False):
            uf = u.to(torch.float32)
            u_s = uf[:, :LFQ_VIEW_TOKENS, :]
            u_w = uf[:, LFQ_VIEW_TOKENS:, :]

            B = int(uf.shape[0])
            z_s = torch.einsum("khn,bnc->bhkc", self.S_static.float(), u_s).reshape(B, DINO_VIEW_TOKENS, self.num_kernels * self.code_dim)
            z_w = torch.einsum("khn,bnc->bhkc", self.S_wrist.float(), u_w).reshape(B, DINO_VIEW_TOKENS, self.num_kernels * self.code_dim)

            out_s = torch.matmul(z_s, self.W_static.float())
            out_w = torch.matmul(z_w, self.W_wrist.float())
            if self.b_static is not None and self.b_wrist is not None:
                out_s = out_s + self.b_static.float().unsqueeze(0)
                out_w = out_w + self.b_wrist.float().unsqueeze(0)
            return torch.cat([out_s, out_w], dim=1).contiguous()

    def lift_from_hard_vq(self, vq_idx: torch.Tensor) -> torch.Tensor:
        if vq_idx.ndim != 2 or int(vq_idx.shape[1]) != LFQ_TOTAL_TOKENS:
            raise ValueError(f"Expected vq_idx shape (B, 256), got {tuple(vq_idx.shape)}")
        idx = vq_idx.to(device=self.E_tok.device, dtype=torch.long)
        if int(idx.min().item()) < 0 or int(idx.max().item()) >= LFQ_VOCAB:
            raise ValueError(f"vq_idx out of [0, {LFQ_VOCAB}): min={int(idx.min().item())}, max={int(idx.max().item())}")
        u = F.embedding(idx, self.E_tok.float())
        return self.lift_from_u(u)

    def lift_from_probs(self, probs_8192: torch.Tensor) -> torch.Tensor:
        dev_type = "cuda" if probs_8192.device.type == "cuda" else "cpu"
        with torch.autocast(dev_type, enabled=False):
            u = torch.matmul(probs_8192.to(torch.float32), self.E_tok.float())
            return self.lift_from_u(u)

    def forward(self, vq_or_u: torch.Tensor) -> torch.Tensor:
        if vq_or_u.ndim == 2:
            return self.lift_from_hard_vq(vq_or_u)
        if vq_or_u.ndim == 3 and int(vq_or_u.shape[-1]) == self.code_dim:
            return self.lift_from_u(vq_or_u)
        if vq_or_u.ndim == 3 and int(vq_or_u.shape[-1]) == LFQ_VOCAB:
            return self.lift_from_probs(vq_or_u)
        raise ValueError(f"Unsupported input shape for PosteriorCommutingLifterV8: {tuple(vq_or_u.shape)}")


def warp_dino_grid_subpatch_fp32(
    feat_392: torch.Tensor,
    dy_s: torch.Tensor,
    dx_s: torch.Tensor,
    dy_w: torch.Tensor,
    dx_w: torch.Tensor,
) -> torch.Tensor:
    B, N, D = feat_392.shape
    if N != DINO_TOTAL_TOKENS:
        raise ValueError(f"Expected 392 tokens, got {N}")
    if (
        float(dy_s.abs().max().item()) == 0.0
        and float(dx_s.abs().max().item()) == 0.0
        and float(dy_w.abs().max().item()) == 0.0
        and float(dx_w.abs().max().item()) == 0.0
    ):
        return feat_392

    dev = feat_392.device
    dev_type = "cuda" if dev.type == "cuda" else "cpu"
    with torch.autocast(dev_type, enabled=False):
        xf = feat_392.to(torch.float32)
        base = torch.arange(14, device=dev, dtype=torch.float32)
        gy, gx = torch.meshgrid(base, base, indexing="ij")

        def _warp_view(v_tok: torch.Tensor, dy: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
            img = v_tok.view(B, 14, 14, D).permute(0, 3, 1, 2).contiguous()
            sy = (gy.unsqueeze(0) + dy.to(device=dev, dtype=torch.float32).view(B, 1, 1) / 16.0) * (2.0 / 13.0) - 1.0
            sx = (gx.unsqueeze(0) + dx.to(device=dev, dtype=torch.float32).view(B, 1, 1) / 16.0) * (2.0 / 13.0) - 1.0
            grid = torch.stack([sx, sy], dim=-1)
            warped = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)
            return warped.permute(0, 2, 3, 1).reshape(B, DINO_VIEW_TOKENS, D)

        out_s = _warp_view(xf[:, :DINO_VIEW_TOKENS, :], dy_s, dx_s)
        out_w = _warp_view(xf[:, DINO_VIEW_TOKENS:, :], dy_w, dx_w)
        return torch.cat([out_s, out_w], dim=1).contiguous()


def save_frozen_ttok(path: str, model: PosteriorCommutingLifterV8, metrics: Dict[str, object]) -> str:
    payload = {
        "config": model.config_dict(),
        "state_dict": {k: v.detach().cpu().to(torch.float32) for k, v in model.state_dict().items()},
        "e_tok_sha256": model.e_tok_sha256(),
        "weights_sha256": model.weights_sha256(),
        "metrics": metrics,
    }
    torch.save(payload, path)
    return str(payload["weights_sha256"])


def load_frozen_ttok(path: str, device: torch.device = torch.device("cpu")) -> Tuple[PosteriorCommutingLifterV8, Dict[str, object]]:
    from actionsketch.ckpt_io import stage_ckpt_for_load

    staged_p = stage_ckpt_for_load(path)
    doc = torch.load(str(staged_p), map_location="cpu", weights_only=False)
    cfg = doc["config"]
    model = PosteriorCommutingLifterV8(
        code_dim=int(cfg["code_dim"]),
        num_kernels=int(cfg["num_kernels"]),
        dino_dim=int(cfg["dino_dim"]),
        use_patch_bias=bool(cfg["use_patch_bias"]),
    )
    model.load_state_dict(doc["state_dict"], strict=True)
    if model.weights_sha256() != doc["weights_sha256"]:
        raise ValueError("T_tok weights_sha256 mismatch on load!")
    if model.e_tok_sha256() != doc["e_tok_sha256"]:
        raise ValueError("T_tok e_tok_sha256 mismatch on load!")
    model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    return model, doc
