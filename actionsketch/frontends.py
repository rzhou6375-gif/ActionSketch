from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import struct
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from actionsketch.ckpt_io import fast_verify_enabled, is_sha256_digest, published_file_sha256
from actionsketch.schema import (
    coarse_grip_logit_fp64,
    compute_lfq_bit_logits_fp32,
    extract_pure_instruction_ids,
)

DEFAULT_V1_EP2_CKPT = Path(os.environ.get("ACTIONSKETCH_PLANNER_CKPT", "checkpoints/planner_calvin"))
DEFAULT_DINOV3_DIR = Path(os.environ.get("ACTIONSKETCH_DINOV3_DIR", "models/dinov3"))
DEFAULT_CALVIN_STATS_PATH = Path(os.environ.get("ACTIONSKETCH_CALVIN_STATS", "data/calvin/CALVIN_ABC.json"))
_HOLDOUT_ENV = os.environ.get("ACTIONSKETCH_HOLDOUT_JSON", "").strip()
DEFAULT_HOLDOUT_JSON_PATH: Optional[Path] = Path(_HOLDOUT_ENV) if _HOLDOUT_ENV else None

TOK_TI2IA: int = 126097
TOK_SOI: int = 126084
TOK_EOI: int = 126085
TOK_SOA: int = 126095
TOK_EOA: int = 126096
IPAD_ID: int = 126093
MASK_ID: int = 126336
VISUAL_OFFSET: int = 126349
VISION_BINS: int = 8192
ACTION_OFFSET: int = 134541
ACTION_BINS: int = 16
PHYSICAL_VOCAB: int = 134656

SEQ_LEN_717: int = 717
TEXT_SLICE: Tuple[int, int] = (259, 387)
D_PREFIX_LEN: int = 387
FUTURE_SLICE: Tuple[int, int] = (388, 644)
ACTION_SLICE: Tuple[int, int] = (646, 716)

_LN_16: float = math.log(16.0)
_IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def enforce_no_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def _sha256_file_full(path: Path) -> str:
    p = path.resolve(strict=True)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safetensors_header_entry(path: Path, expected: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    st = path.stat()
    size_bytes = int(st.st_size)
    with path.open("rb") as f:
        len_raw = f.read(8)
        if len(len_raw) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        hdr_len = int(struct.unpack("<Q", len_raw)[0])
        if hdr_len <= 0 or hdr_len > (64 << 20) or (8 + hdr_len) > size_bytes:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {path} (size={size_bytes})")
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors header bytes in {path}")
    h = hashlib.sha256()
    h.update(len_raw)
    h.update(hdr_bytes)
    entry = {
        "name": path.name,
        "size_bytes": size_bytes,
        "header_bytes": hdr_len,
        "header_sha256": h.hexdigest(),
    }
    digest = None
    if fast_verify_enabled():
        if expected is not None:
            if not is_sha256_digest(expected.get("sha256")) or any(expected.get(key) != value for key, value in entry.items()):
                raise ValueError(f"Safetensors file header does not match its frontend manifest: {path}")
            digest = expected["sha256"]
        else:
            digest = published_file_sha256(path)
    return {**entry, "sha256": digest if digest is not None else _sha256_file_full(path)}


def _frontend_dir_fingerprint(dir_path: Union[str, Path], expected: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    d = Path(dir_path).resolve(strict=True)
    if not d.is_dir():
        raise NotADirectoryError(f"Expected frontend directory, got {d}")
    st_files = sorted(p for p in d.iterdir() if p.is_file() and p.suffix == ".safetensors")
    if not st_files:
        raise FileNotFoundError(f"No .safetensors weight files found in frontend directory {d}")
    expected_weights = {}
    if fast_verify_enabled() and expected is not None:
        expected_weights = {entry["name"]: entry for entry in expected["weights"]}
        if set(expected_weights) != {p.name for p in st_files}:
            raise ValueError(f"Safetensors file inventory does not match its frontend manifest: {d}")
    weights = [_safetensors_header_entry(p, expected_weights.get(p.name)) for p in st_files]
    meta_json: Dict[str, Dict[str, Any]] = {}
    for p in sorted(d.iterdir()):
        if p.is_file() and p.suffix == ".json" and (not p.name.startswith(".")):
            st = p.stat()
            entry: Dict[str, Any] = {
                "size_bytes": int(st.st_size),
            }
            if int(st.st_size) <= (16 << 20):
                entry["sha256"] = _sha256_file_full(p)
            meta_json[p.name] = entry
    return {
        "weights": weights,
        "metadata_json": meta_json,
    }


def _small_file_fingerprint(path: Optional[Union[str, Path]]) -> Optional[Dict[str, Any]]:
    if path is None or str(path).strip() == "":
        return None
    p = Path(path).resolve(strict=True)
    st = p.stat()
    return {
        "name": p.name,
        "size_bytes": int(st.st_size),
        "sha256": _sha256_file_full(p),
    }


def compute_frozen_frontend_manifest(
    planner_ckpt: Union[str, Path] = DEFAULT_V1_EP2_CKPT,
    dino_dir: Union[str, Path] = DEFAULT_DINOV3_DIR,
    stats_path: Optional[Union[str, Path]] = DEFAULT_CALVIN_STATS_PATH,
    holdout_path: Optional[Union[str, Path]] = DEFAULT_HOLDOUT_JSON_PATH,
    *,
    expected: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    expected_dirs = expected if isinstance(expected, dict) else {}
    body: Dict[str, Any] = {
        "manifest_version": 1,
        "planner_ckpt": _frontend_dir_fingerprint(planner_ckpt, expected_dirs.get("planner_ckpt")),
        "dino_dir": _frontend_dir_fingerprint(dino_dir, expected_dirs.get("dino_dir")),
        "stats_file": _small_file_fingerprint(stats_path),
        "holdout_file": _small_file_fingerprint(holdout_path),
    }
    manifest_sha = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    return {**body, "manifest_sha256": manifest_sha}


_LFQ_CODEBOOK_CACHE: Dict[torch.device, torch.Tensor] = {}


def get_lfq_codebook_13bit(device: Union[str, torch.device]) -> torch.Tensor:
    dev = torch.device(device)
    cb = _LFQ_CODEBOOK_CACHE.get(dev)
    if cb is None:
        idx_8192 = torch.arange(VISION_BINS, device=dev, dtype=torch.long)
        shifts_13 = torch.arange(12, -1, -1, device=dev, dtype=torch.long)
        cb = (((idx_8192.unsqueeze(1) >> shifts_13.unsqueeze(0)) & 1).to(torch.float32) * 2.0 - 1.0).contiguous()
        cb.requires_grad_(False)
        _LFQ_CODEBOOK_CACHE[dev] = cb
    return cb


def vq_indices_to_lfq_bits(vq_ids: torch.Tensor) -> torch.Tensor:
    vq_ids = vq_ids.long()
    if int(vq_ids.min().item()) < 0 or int(vq_ids.max().item()) >= VISION_BINS:
        raise ValueError(f"VQ code indices out of range [0, 8191]: [{vq_ids.min().item()}, {vq_ids.max().item()}]")
    cb = get_lfq_codebook_13bit(vq_ids.device)
    return cb[vq_ids]


def assert_717_token_template(
    input_ids: torch.Tensor,
    cur_rgb_vq: Optional[torch.Tensor] = None,
    text_ids: Optional[torch.Tensor] = None,
) -> None:
    if input_ids.ndim != 2 or input_ids.shape[1] != SEQ_LEN_717 or input_ids.dtype != torch.long:
        raise AssertionError(
            f"Expected input_ids shape (B, 717) torch.long, got {tuple(input_ids.shape)} {input_ids.dtype}"
        )
    if not bool((input_ids[:, 0] == TOK_TI2IA).all()):
        raise AssertionError("717-token template violation at [0]")
    if not bool((input_ids[:, 1] == TOK_SOI).all()):
        raise AssertionError("717-token template violation at [1]")
    vis_toks = input_ids[:, 2:258]
    if not bool(((vis_toks >= VISUAL_OFFSET) & (vis_toks < VISUAL_OFFSET + VISION_BINS)).all()):
        raise AssertionError("717-token template violation at [2:258]")
    if cur_rgb_vq is not None:
        exp_vis = cur_rgb_vq.to(device=input_ids.device, dtype=torch.long) + VISUAL_OFFSET
        if not torch.equal(vis_toks, exp_vis):
            raise AssertionError("717-token template mismatch on visual tokens")
    if not bool((input_ids[:, 258] == TOK_EOI).all()):
        raise AssertionError("717-token template violation at [258]")
    if text_ids is not None:
        exp_txt = text_ids.to(device=input_ids.device, dtype=torch.long)
        if not torch.equal(input_ids[:, 259:387], exp_txt):
            raise AssertionError("717-token template mismatch on text tokens")
    if not bool((input_ids[:, 387] == TOK_SOI).all()):
        raise AssertionError("717-token template violation at [387]")
    if not bool((input_ids[:, 388:644] == MASK_ID).all()):
        raise AssertionError("717-token template violation at [388:644]")
    if not bool((input_ids[:, 644] == TOK_EOI).all()):
        raise AssertionError("717-token template violation at [644]")
    if not bool((input_ids[:, 645] == TOK_SOA).all()):
        raise AssertionError("717-token template violation at [645]")
    if not bool((input_ids[:, 646:716] == MASK_ID).all()):
        raise AssertionError("717-token template violation at [646:716]")
    if not bool((input_ids[:, 716] == TOK_EOA).all()):
        raise AssertionError("717-token template violation at [716]")


def assemble_717_token_template(
    cur_rgb_vq: torch.Tensor,
    text_ids: torch.Tensor,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.LongTensor:
    if cur_rgb_vq.ndim != 2 or cur_rgb_vq.shape[1] != 256:
        raise ValueError(f"Expected cur_rgb_vq shape (B, 256), got {tuple(cur_rgb_vq.shape)}")
    if text_ids.ndim != 2 or text_ids.shape[1] != 128 or text_ids.shape[0] != cur_rgb_vq.shape[0]:
        raise ValueError(
            f"Expected text_ids shape ({cur_rgb_vq.shape[0]}, 128), got {tuple(text_ids.shape)}"
        )
    dev = torch.device(device) if device is not None else cur_rgb_vq.device
    cur_l = cur_rgb_vq.to(device=dev, dtype=torch.long)
    txt_l = text_ids.to(device=dev, dtype=torch.long)
    if int(cur_l.min().item()) < 0 or int(cur_l.max().item()) >= VISION_BINS:
        raise ValueError(f"cur_rgb_vq out of [0, 8191]: [{cur_l.min().item()}, {cur_l.max().item()}]")
    if int(txt_l.min().item()) < 0 or int(txt_l.max().item()) >= PHYSICAL_VOCAB:
        raise ValueError(f"text_ids out of [0, {PHYSICAL_VOCAB - 1}]: [{txt_l.min().item()}, {txt_l.max().item()}]")

    bsz = cur_l.shape[0]
    ids = torch.empty((bsz, SEQ_LEN_717), dtype=torch.long, device=dev)
    ids[:, 0] = TOK_TI2IA
    ids[:, 1] = TOK_SOI
    ids[:, 2:258] = cur_l + VISUAL_OFFSET
    ids[:, 258] = TOK_EOI
    ids[:, 259:387] = txt_l
    ids[:, 387] = TOK_SOI
    ids[:, 388:644] = MASK_ID
    ids[:, 644] = TOK_EOI
    ids[:, 645] = TOK_SOA
    ids[:, 646:716] = MASK_ID
    ids[:, 716] = TOK_EOA
    assert_717_token_template(ids, cur_l, txt_l)
    return ids


class PlannerDForward0V61Output(NamedTuple):
    instr_wte: torch.Tensor
    instr_valid: torch.Tensor
    ell_F_D: torch.Tensor
    bar_b_D: torch.Tensor
    A_argmax: torch.Tensor
    H_A_grip: torch.Tensor
    p_open: torch.Tensor
    ell_g_D: torch.Tensor
    g_D_hard: torch.Tensor

    def as_dict(self) -> Dict[str, torch.Tensor]:
        return self._asdict()


class FrozenPlannerD(nn.Module):
    def __init__(
        self,
        ckpt_dir: Union[str, Path] = DEFAULT_V1_EP2_CKPT,
        device: Union[str, torch.device] = "cuda:0",
        compile_blocks: bool = True,
    ) -> None:
        super().__init__()
        enforce_no_tf32()
        from actionsketch.ckpt_io import stage_ckpt_for_load
        from mmadavla.models.llada import RotaryEmbedding
        from mmadavla.models.mmadavla import MMaDAVLAConfig, MMaDAVLAModelLM
        from safetensors.torch import load_file as safetensors_load_file

        self.ckpt_dir = Path(ckpt_dir).resolve(strict=True)
        staged_ckpt_dir = stage_ckpt_for_load(self.ckpt_dir)
        self.device = torch.device(device)
        self.compile_blocks = bool(compile_blocks)

        cfg = MMaDAVLAConfig.from_pretrained(str(staged_ckpt_dir), local_files_only=True)
        if hasattr(cfg, "init_device"):
            cfg.init_device = "meta"
        with torch.device("meta"):
            model = MMaDAVLAModelLM(cfg)

        sd = safetensors_load_file(str(staged_ckpt_dir / "model.safetensors"), device=str(self.device))
        sd_bf16 = {k: v.to(device=self.device, dtype=torch.bfloat16) for k, v in sd.items()}
        del sd
        missing, unexpected = model.load_state_dict(sd_bf16, strict=True, assign=True)
        if missing or unexpected:
            raise ValueError(f"FrozenPlannerD load mismatch: missing={missing}, unexpected={unexpected}")
        del sd_bf16
        model = model.to(self.device).eval().requires_grad_(False)

        rope_patched = 0
        for m in model.modules():
            if isinstance(m, RotaryEmbedding):
                sin, cos = m.get_rotary_embedding(m.config.max_sequence_length, self.device)
                m.register_buffer("_fsin", sin.contiguous(), persistent=False)
                m.register_buffer("_fcos", cos.contiguous(), persistent=False)

                def _fast_rope(self_r, q, k, q_index=None):
                    if q_index is not None or q.shape[-2] != k.shape[-2]:
                        raise RuntimeError("_fast_rope requires full-sequence q_index=None and q_len==k_len")
                    sl = k.shape[-2]
                    ps, pc = self_r._fsin[:, :, :sl, :], self_r._fcos[:, :, :sl, :]
                    qf, kf = (q.float(), k.float()) if self_r.config.rope_full_precision else (q, k)
                    if not self_r.config.rope_full_precision:
                        ps, pc = ps.to(q.dtype), pc.to(q.dtype)
                    h = qf.shape[-1] // 2
                    qr = torch.cat((-qf[..., h:], qf[..., :h]), dim=-1)
                    kr = torch.cat((-kf[..., h:], kf[..., :h]), dim=-1)
                    return (qf * pc + qr * ps).to(q.dtype), (kf * pc + kr * ps).to(k.dtype)

                m.forward = _fast_rope.__get__(m, RotaryEmbedding)
                rope_patched += 1
        if rope_patched < 1:
            raise RuntimeError("Failed to initialize rotary buffers on FrozenPlannerD")

        blocks = model.model.transformer.blocks
        if len(blocks) != 32:
            raise ValueError(f"Expected 32 transformer blocks in Planner D, got {len(blocks)}")
        if self.compile_blocks:
            for bi in range(len(blocks)):
                blocks[bi] = torch.compile(blocks[bi], dynamic=False)

        self.model = model
        w_out = model.model.transformer.ff_out.weight
        self.register_buffer("w_f", w_out.narrow(0, VISUAL_OFFSET, VISION_BINS).detach().contiguous(), persistent=False)
        self.register_buffer("w_a", w_out.narrow(0, ACTION_OFFSET, ACTION_BINS).detach().contiguous(), persistent=False)
        self.register_buffer("e_lfq", get_lfq_codebook_13bit(self.device), persistent=False)
        centers_16 = -1.0 + (2.0 * torch.arange(ACTION_BINS, dtype=torch.float64, device=self.device) + 1.0) / float(
            ACTION_BINS
        )
        self.register_buffer("centers_16_f64", centers_16.contiguous(), persistent=False)

        super().train(False)
        self.requires_grad_(False)

    def train(self, mode: bool = False) -> "FrozenPlannerD":
        super().train(False)
        self.model.eval()
        return self


class FrozenPlannerDV61(FrozenPlannerD):
    def __init__(
        self,
        ckpt_dir: Union[str, Path] = DEFAULT_V1_EP2_CKPT,
        device: Union[str, torch.device] = "cuda:0",
        compile_blocks: bool = True,
        min_prompt_newlines: int = 2,
    ) -> None:
        super().__init__(ckpt_dir=ckpt_dir, device=device, compile_blocks=compile_blocks)
        self.min_prompt_newlines = int(min_prompt_newlines)

    @torch.no_grad()
    def embed_pure_instruction_wte(self, text_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        instr_ids, instr_valid = extract_pure_instruction_ids(
            text_ids, strict=True, min_newlines_after_bos=self.min_prompt_newlines
        )
        instr_ids = instr_ids.to(device=self.device, dtype=torch.long)
        instr_valid = instr_valid.to(device=self.device, dtype=torch.bool)
        llada = self.model.model
        wte_emb = llada.transformer.wte(instr_ids).detach()
        wte_emb = torch.where(instr_valid.unsqueeze(-1), wte_emb, torch.zeros_like(wte_emb)).contiguous()
        return wte_emb, instr_valid.contiguous()

    @torch.no_grad()
    def forward_0_v61(self, cur_rgb_vq: torch.Tensor, text_ids: torch.Tensor) -> PlannerDForward0V61Output:
        if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
            enforce_no_tf32()
        if self.training or self.model.training:
            self.eval()

        instr_wte, instr_valid = self.embed_pure_instruction_wte(text_ids)
        ids = assemble_717_token_template(cur_rgb_vq, text_ids, device=self.device)
        bsz = int(ids.shape[0])

        device_type = "cuda" if self.device.type == "cuda" else "cpu"
        with torch.autocast(device_type, enabled=False):
            llada = self.model.model
            x = llada.transformer.wte(ids)
            if llada.config.input_emb_norm:
                x = x * (llada.config.d_model ** 0.5)

            blocks = llada.transformer.blocks
            for bi in range(len(blocks)):
                x, _ = blocks[bi](x, attention_bias=None, layer_past=None, use_cache=False)

            x_ln = llada.transformer.ln_f(x)
            del x
            lf = F.linear(x_ln[:, FUTURE_SLICE[0] : FUTURE_SLICE[1], :], self.w_f)
            la = F.linear(x_ln[:, ACTION_SLICE[0] : ACTION_SLICE[1], :], self.w_a)
            del x_ln

            if (not torch.isfinite(lf).all()) or (not torch.isfinite(la).all()):
                raise FloatingPointError("Non-finite logits in FrozenPlannerDV61")

            lf_f32 = lf.float()
            del lf
            log_p_lfq = F.log_softmax(lf_f32, dim=-1)
            del lf_f32
            ell_F_D, bar_b_D = compute_lfq_bit_logits_fp32(log_p_lfq)
            del log_p_lfq

            la_f64 = la.double().view(bsz, 10, 7, ACTION_BINS)
            del la
            arg_bins6 = torch.argmax(la_f64[:, :, :6, :], dim=-1)
            log_pa = F.log_softmax(la_f64, dim=-1)
            del la_f64
            pa = log_pa.exp()

            A_argmax = self.centers_16_f64[arg_bins6].to(torch.float32).contiguous()

            pa_g = pa[:, :, 6, :]
            log_pa_g = log_pa[:, :, 6, :]
            ent_g = -torch.where(pa_g > 0.0, pa_g * log_pa_g, torch.zeros_like(pa_g)).sum(dim=-1)
            H_A_grip = (ent_g / _LN_16).clamp(0.0, 1.0).to(torch.float32).contiguous()

            p_open_64 = pa_g[:, :, 8:16].sum(dim=-1).clamp(0.0, 1.0)
            ell_g_D = coarse_grip_logit_fp64(p_open_64).contiguous()
            p_open = p_open_64.to(torch.float32).contiguous()
            g_D_hard = torch.where(p_open_64 >= 0.5, 1.0, -1.0).to(torch.float32).contiguous()
            del log_pa, pa, pa_g, log_pa_g, ent_g, p_open_64

        return PlannerDForward0V61Output(
            instr_wte=instr_wte,
            instr_valid=instr_valid,
            ell_F_D=ell_F_D.contiguous(),
            bar_b_D=bar_b_D.contiguous(),
            A_argmax=A_argmax,
            H_A_grip=H_A_grip,
            p_open=p_open,
            ell_g_D=ell_g_D,
            g_D_hard=g_D_hard,
        )

    @torch.no_grad()
    def forward(self, cur_rgb_vq: torch.Tensor, text_ids: torch.Tensor) -> PlannerDForward0V61Output:
        return self.forward_0_v61(cur_rgb_vq, text_ids)


def resize_224_bilinear_u8_to_f32(
    img_u8: Union[torch.Tensor, np.ndarray],
    *,
    size: Tuple[int, int] = (224, 224),
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    if isinstance(img_u8, np.ndarray):
        if img_u8.dtype != np.uint8:
            raise ValueError(f"resize_224_bilinear_u8_to_f32 expects uint8 ndarray, got {img_u8.dtype}")
        t = torch.from_numpy(np.ascontiguousarray(img_u8))
    elif isinstance(img_u8, torch.Tensor):
        if img_u8.dtype != torch.uint8:
            raise ValueError(f"resize_224_bilinear_u8_to_f32 expects uint8 Tensor, got {img_u8.dtype}")
        t = img_u8
    else:
        raise TypeError(f"Unsupported img_u8 type: {type(img_u8)}")

    if device is not None:
        t = t.to(device=device, non_blocking=True)

    squeeze_batch = False
    if t.ndim == 3:
        squeeze_batch = True
        if t.shape[-1] == 3 and t.shape[0] != 3:
            t = t.permute(2, 0, 1).unsqueeze(0)
        elif t.shape[0] == 3 and t.shape[-1] != 3:
            t = t.unsqueeze(0)
        else:
            raise ValueError(f"Invalid 3D image shape: {tuple(t.shape)}")
    elif t.ndim == 4:
        if t.shape[-1] == 3 and t.shape[1] != 3:
            t = t.permute(0, 3, 1, 2)
        elif t.shape[1] == 3 and t.shape[-1] != 3:
            pass
        else:
            raise ValueError(f"Invalid 4D image shape: {tuple(t.shape)}")
    else:
        raise ValueError(f"Expected 3D or 4D uint8 RGB tensor, got shape {tuple(t.shape)}")

    dev_type = "cuda" if t.device.type == "cuda" else "cpu"
    with torch.no_grad(), torch.autocast(dev_type, enabled=False):
        x = t.contiguous().to(dtype=torch.float32) / 255.0
        out = F.interpolate(
            x, size=size, mode="bilinear", align_corners=False, antialias=True
        ).clamp(0.0, 1.0).contiguous()
    return out.squeeze(0) if squeeze_batch else out


class _DinoL12PureForward(nn.Module):
    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.embeddings = backbone.embeddings
        rope_mod = getattr(backbone, "rope_embeddings", None)
        if rope_mod is None:
            rope_mod = getattr(backbone, "rotary_emb", None)
        if rope_mod is None:
            raise AttributeError("DINOv3 backbone missing rotary embedding module")
        self.rope_embeddings = rope_mod
        self.layers = getattr(backbone, "model", backbone).layer
        self.final_norm = getattr(backbone, "norm", None)
        if self.final_norm is None:
            raise AttributeError("DINOv3 backbone missing final .norm layer")
        if len(self.layers) != 12:
            raise ValueError(f"Expected 12 DINOv3 layers, got {len(self.layers)}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.embeddings.patch_embeddings.weight.dtype)
        h = self.embeddings(x)
        pos = self.rope_embeddings(x)
        for layer_module in self.layers:
            h = layer_module(h, position_embeddings=pos)
        h = self.final_norm(h)
        return h[:, 5:, :]


class FrozenDINOv3FrontendV61(nn.Module):
    def __init__(
        self,
        dino_dir: Union[str, Path] = DEFAULT_DINOV3_DIR,
        device: Union[str, torch.device] = "cuda:0",
        compile_static: bool = True,
        dino_precision: str = "fp32",
    ) -> None:
        super().__init__()
        enforce_no_tf32()
        from actionsketch.ckpt_io import stage_ckpt_for_load
        from transformers import AutoModel

        self.dino_dir = Path(dino_dir).resolve(strict=True)
        staged_dino_dir = stage_ckpt_for_load(self.dino_dir)
        self.device = torch.device(device)
        self._compile_l12 = bool(compile_static)
        if dino_precision not in ("fp32", "bf16"):
            raise ValueError(f"Unsupported dino_precision={dino_precision!r}")
        self.dino_precision = str(dino_precision)

        backbone = AutoModel.from_pretrained(
            str(staged_dino_dir),
            torch_dtype=torch.float32,
            local_files_only=True,
        ).eval().requires_grad_(False).to(self.device)

        cfg = backbone.config
        if getattr(cfg, "num_register_tokens", None) != 4:
            raise AssertionError(f"DINOv3 num_register_tokens={getattr(cfg, 'num_register_tokens', None)} != 4")
        if getattr(cfg, "hidden_size", None) != 768:
            raise AssertionError(f"DINOv3 hidden_size={getattr(cfg, 'hidden_size', None)} != 768")
        if getattr(cfg, "patch_size", None) != 16:
            raise AssertionError(f"DINOv3 patch_size={getattr(cfg, 'patch_size', None)} != 16")

        for name, p in backbone.named_parameters():
            if p.dtype != torch.float32:
                raise AssertionError(f"DINOv3 parameter {name} dtype {p.dtype} != torch.float32")

        self.backbone = backbone
        self.eager_l12_extractor = _DinoL12PureForward(self.backbone).eval().requires_grad_(False).to(self.device)
        self._compiled_l12_by_bs: Dict[int, Callable[[torch.Tensor], torch.Tensor]] = {}

        im_mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        im_std = torch.tensor(_IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.register_buffer("im_mean", im_mean, persistent=False)
        self.register_buffer("im_std", im_std, persistent=False)

        super().train(False)
        self.requires_grad_(False)

    def train(self, mode: bool = False) -> "FrozenDINOv3FrontendV61":
        super().train(False)
        self.backbone.eval()
        self.eager_l12_extractor.eval()
        return self

    def _get_l12_callable_for_batch(
        self, batch_size: int, *, force_eager: bool = False
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        if force_eager or (not self._compile_l12):
            return self.eager_l12_extractor
        fn = self._compiled_l12_by_bs.get(batch_size)
        if fn is None:
            wrapper = _DinoL12PureForward(self.backbone).eval().requires_grad_(False).to(self.device)
            fn = torch.compile(wrapper, dynamic=False)
            self._compiled_l12_by_bs[batch_size] = fn
        return fn

    @torch.no_grad()
    def encode_l12_batch(
        self,
        imgs_f32_01: torch.Tensor,
        *,
        force_eager: bool = False,
        precision: Optional[str] = None,
    ) -> torch.Tensor:
        if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
            enforce_no_tf32()
        if self.training or self.backbone.training:
            self.eval()

        if imgs_f32_01.ndim != 4 or tuple(imgs_f32_01.shape[1:]) != (3, 224, 224):
            raise ValueError(f"encode_l12_batch expects shape (N, 3, 224, 224), got {tuple(imgs_f32_01.shape)}")
        if not imgs_f32_01.is_floating_point():
            raise ValueError(f"encode_l12_batch expects float32 [0,1] tensor, got {imgs_f32_01.dtype}")

        bsz = int(imgs_f32_01.shape[0])
        dev_type = "cuda" if self.device.type == "cuda" else "cpu"
        eff_prec = self.dino_precision if precision is None else str(precision)

        with torch.autocast(dev_type, enabled=False):
            x_f32 = imgs_f32_01.to(device=self.device, dtype=torch.float32, non_blocking=True).contiguous()
            imgs_norm = ((x_f32 - self.im_mean) / self.im_std).contiguous()

        fn = self._get_l12_callable_for_batch(bsz, force_eager=force_eager)
        if self.device.type == "cuda" and eff_prec == "bf16":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h12 = fn(imgs_norm)
            h12 = h12.detach().to(torch.bfloat16).contiguous()
        else:
            with torch.autocast(dev_type, enabled=False):
                h12 = fn(imgs_norm).detach().to(torch.float32).contiguous()

        if tuple(h12.shape) != (bsz, 196, 768):
            raise AssertionError(f"Unexpected DINOv3 L12 shape: {tuple(h12.shape)}")
        if not torch.isfinite(h12).all():
            raise FloatingPointError("Non-finite DINOv3 L12 features")
        return h12

    def forward(self, imgs_f32_01: torch.Tensor) -> torch.Tensor:
        return self.encode_l12_batch(imgs_f32_01)
