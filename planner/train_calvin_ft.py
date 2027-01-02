from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

if os.environ.get("ACTIONSKETCH_NCCL_COMPAT", "0") == "1":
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
    "TOKENIZERS_PARALLELISM": "false",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "PYTHONHASHSEED": "0",
    "NVIDIA_TF32_OVERRIDE": "0",
}.items():
    os.environ.setdefault(_k, _v)

import argparse
from contextlib import ExitStack
from copy import deepcopy
import datetime
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import signal
import sys
import time
from typing import Dict
import uuid

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from as_shared_guard import shared_guard, sync_fd
from planner.calvin_common import (
    ACTION_BINS,
    ACTION_OFFSET,
    ACTION_SLICE,
    BOS_ID,
    D_FT_CALVIN_NAMESPACE,
    EOS_ID,
    FUTURE_SLICE,
    IPAD_ID,
    MASK_ID,
    PHYSICAL_VOCAB,
    TEXT_LEN,
    VISION_BINS,
    VISUAL_OFFSET,
    atomic_dir_publish,
    atomic_write_json,
    build_d_ft_calvin_namespace_contract,
    format_calvin_state7_prompt,
    format_calvin_state_free_prompt,
    fsync_dir,
    load_calvin_abc_stats,
    pack_prompt_ids,
    sha256_file,
    validate_calvin_cache,
    verify_ft_export,
    verify_init_checkpoint,
)


def _contract_digest(contract):
    payload = {k: v for k, v in contract.items() if k != "contract_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _resume_contract(contract, marker, meta, latest):
    saved = marker.get("contract_sha256")
    if not saved or saved != meta.get("contract_sha256") or int(marker["step"]) != int(meta["step"]):
        raise ValueError("Planner DCP marker and metadata disagree")
    if latest and int(latest.get("step", -1)) == int(marker["step"]) and latest.get("contract_sha256") != saved:
        raise ValueError("LATEST.json contract_sha256 mismatch")
    if saved == contract["contract_sha256"]:
        return contract
    allowed = json.loads((REPO_ROOT / "configs/planner_dcp_compat.json").read_text(encoding="utf-8"))
    code = contract["code_sha256"]
    if (contract["preset_sha256"] != allowed["preset_sha256"]
            or code["train_calvin_ft.py"] != allowed["target_trainer_sha256"]):
        raise ValueError("Incompatible Planner DCP preset or trainer; no files modified")
    for trainer in allowed["source_trainer_sha256"]:
        previous = dict(contract, code_sha256={**code, "train_calvin_ft.py": trainer}, contract_sha256=saved)
        if _contract_digest(previous) == saved:
            return previous
    raise ValueError("Incompatible Planner DCP contract; no files modified")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", type=Path, default=REPO_ROOT / "configs" / "planner_calvin_ft_v1_ep2.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume-latest", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--log-every-steps", type=int, default=10)
    p.add_argument("--save-every-steps", type=int, default=None)
    p.add_argument("--export-hf-at-end", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--train-seed", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--deterministic", type=int, default=None, choices=(0, 1))
    return p.parse_args()


def _lr_for_step(step_idx: int, *, total_steps: int, warmup_steps: int, peak_lr: float, min_lr: float) -> float:
    if step_idx < warmup_steps:
        return peak_lr * float(step_idx + 1) / float(max(1, warmup_steps))
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step_idx - warmup_steps) / float(denom)))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _patch_fast_rope(model, device, torch) -> None:
    from mmadavla.models.llada import RotaryEmbedding

    rope_count = 0
    for m in model.modules():
        if isinstance(m, RotaryEmbedding):
            sin, cos = m.get_rotary_embedding(m.config.max_sequence_length, device)
            m.register_buffer("_fast_sin", sin.contiguous(), persistent=False)
            m.register_buffer("_fast_cos", cos.contiguous(), persistent=False)

            def _fast_rope_forward(self_r, q, k, q_index=None):
                if q_index is not None or q.shape[-2] != k.shape[-2]:
                    raise RuntimeError(
                        f"_fast_rope requires full-sequence q_index=None & q_len==k_len; got q_index={q_index}, q={q.shape}, k={k.shape}"
                    )
                seq_len = k.shape[-2]
                pos_sin = self_r._fast_sin[:, :, :seq_len, :]
                pos_cos = self_r._fast_cos[:, :, :seq_len, :]
                if self_r.config.rope_full_precision:
                    q_f, k_f = q.float(), k.float()
                else:
                    q_f, k_f = q, k
                    pos_sin = pos_sin.to(q.dtype)
                    pos_cos = pos_cos.to(q.dtype)
                half = q_f.shape[-1] // 2
                q_rot = torch.cat((-q_f[..., half:], q_f[..., :half]), dim=-1)
                k_rot = torch.cat((-k_f[..., half:], k_f[..., :half]), dim=-1)
                return (q_f * pos_cos + q_rot * pos_sin).to(q.dtype), (k_f * pos_cos + k_rot * pos_sin).to(k.dtype)

            m.forward = _fast_rope_forward.__get__(m, RotaryEmbedding)
            rope_count += 1
    if rope_count < 1:
        raise RuntimeError(f"Unexpected RoPE patch count: {rope_count}")


def _install_dccm_forward(model, dccm_cfg, compute_dccm_subspace_loss) -> None:
    def _forward_dccm(self_lm, input_ids, labels, w_f, w_a):
        llada = self_lm.model
        x = llada.transformer.wte(input_ids)
        if llada.config.input_emb_norm:
            x = x * (llada.config.d_model ** 0.5)
        x = llada.transformer.emb_drop(x)
        for block in llada.transformer.blocks:
            x, _ = block(x, attention_bias=None, layer_past=None, use_cache=False)
        x = llada.transformer.ln_f(x)
        w_out = llada.transformer.ff_out.weight
        return compute_dccm_subspace_loss(x, w_out, labels, w_f, w_a, cfg=dccm_cfg)

    model.forward = _forward_dccm.__get__(model, type(model))


def _sample_beta_exact_half_int(bsz: int, a: float, b: float, device, generator, torch):
    m_f, n_f = 2.0 * float(a), 2.0 * float(b)
    m, n = int(round(m_f)), int(round(n_f))
    if m < 1 or n < 1 or abs(m_f - m) > 1e-9 or abs(n_f - n) > 1e-9:
        raise ValueError(f"Exact closed-form Beta requires positive half-integers (a, b); got ({a}, {b})")
    gen_dev = generator.device if generator is not None else device
    if m == 2 and n == 2:
        return torch.empty(bsz, device=gen_dev).uniform_(0.0, 1.0, generator=generator).to(device=device, dtype=torch.float32)
    z = torch.empty((bsz, m + n), dtype=torch.float64, device=gen_dev).normal_(0.0, 1.0, generator=generator)
    z2 = z * z
    x = z2[:, :m].sum(dim=-1)
    y = z2[:, m:].sum(dim=-1)
    u = (x / (x + y).clamp(min=1e-30)).clamp(0.0, 1.0)
    return u.to(device=device, dtype=torch.float32)


def sample_dccm_masks_beta_radial(
    future_tokens,
    action_tokens,
    *,
    dccm_cfg,
    radial_beta_a: float,
    radial_beta_b: float,
    mask_id: int,
    generator,
    sample_symmetric_beta_fn,
    torch,
):
    bsz, nf = future_tokens.shape
    na = action_tokens.shape[1]
    dev = future_tokens.device
    gen_dev = generator.device if generator is not None else dev

    u_scale = _sample_beta_exact_half_int(bsz, radial_beta_a, radial_beta_b, dev, generator, torch)
    u_reg = torch.empty(bsz, device=gen_dev).uniform_(0.0, 1.0, generator=generator).to(dev)
    s = torch.cos(u_scale * (math.pi * 0.5)).clamp(min=dccm_cfg.min_noise_scale)

    p_diag = 1.0 - dccm_cfg.coupling_budget
    p_int_end = p_diag + dccm_cfg.coupling_budget * dccm_cfg.interior_share
    is_diag = u_reg < p_diag
    is_int = (u_reg >= p_diag) & (u_reg < p_int_end)
    is_edge = u_reg >= p_int_end

    w_diag = torch.full((bsz,), 0.5, dtype=torch.float32, device=dev)
    w_int = sample_symmetric_beta_fn(bsz, dccm_cfg.alpha_interior, dev, dccm_cfg.min_simplex_weight, generator=generator)
    w_edge = sample_symmetric_beta_fn(bsz, dccm_cfg.alpha_boundary, dev, dccm_cfg.min_simplex_weight, generator=generator)

    w_f = torch.where(is_diag, w_diag, torch.where(is_int, w_int, w_edge))
    w_a = (1.0 - w_f).clamp(min=dccm_cfg.min_simplex_weight, max=1.0 - dccm_cfg.min_simplex_weight)

    rho_f = (2.0 * w_f * s).clamp(0.0, 1.0)
    rho_a = (2.0 * w_a * s).clamp(0.0, 1.0)

    kf = torch.round(rho_f * float(nf)).long().clamp(0, nf)
    ka = torch.round(rho_a * float(na)).long().clamp(0, na)

    both_zero = (kf == 0) & (ka == 0)
    prefer_f = w_f >= w_a
    kf = torch.where(both_zero & prefer_f, torch.ones_like(kf), kf)
    ka = torch.where(both_zero & (~prefer_f), torch.ones_like(ka), ka)

    rf = torch.empty((bsz, nf), device=gen_dev).uniform_(0.0, 1.0, generator=generator).to(dev)
    ra = torch.empty((bsz, na), device=gen_dev).uniform_(0.0, 1.0, generator=generator).to(dev)
    mf = rf.argsort(dim=-1, stable=True).argsort(dim=-1, stable=True) < kf.unsqueeze(-1)
    ma = ra.argsort(dim=-1, stable=True).argsort(dim=-1, stable=True) < ka.unsqueeze(-1)

    f_in = torch.where(mf, mask_id, future_tokens)
    f_lb = torch.where(mf, future_tokens, -100)
    a_in = torch.where(ma, mask_id, action_tokens)
    a_lb = torch.where(ma, action_tokens, -100)

    flags = {
        "is_diag": is_diag,
        "is_int": is_int,
        "is_edge": is_edge,
        "is_clean_a_fwd_wm": (ka == 0) & (kf > 0),
        "is_clean_f_inv_v2a": (kf == 0) & (ka > 0),
        "is_exact_full": (kf == nf) & (ka == na),
        "is_ka_full": (ka == na),
        "rho_f": rho_f,
        "rho_a": rho_a,
    }
    return (f_in, f_lb), (a_in, a_lb), w_f, w_a, flags


def _assemble_gpu(text_ids, cur_img, fut_img, act, fut_lbl, act_lbl, torch):
    bsz = cur_img.shape[0]
    dev = cur_img.device
    ids = torch.empty((bsz, 717), dtype=torch.long, device=dev)
    ids[:, 0] = 126097
    ids[:, 1] = 126084
    ids[:, 2:258] = cur_img
    ids[:, 258] = 126085
    ids[:, 259:387] = text_ids
    ids[:, 387] = 126084
    ids[:, 388:644] = fut_img
    ids[:, 644] = 126085
    ids[:, 645] = 126095
    ids[:, 646:716] = act
    ids[:, 716] = 126096

    labels = torch.full((bsz, 717), -100, dtype=torch.long, device=dev)
    labels[:, 388:644] = fut_lbl
    labels[:, 646:716] = act_lbl
    return ids, labels


def _build_optimizer_groups(model, weight_decay: float):
    decay_params, no_decay_params, no_decay_names = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (
            p.ndim < 2
            or "bias" in name
            or name.endswith("wte.weight")
            or name.endswith("transformer.ff_out.weight")
            or name.endswith("attn_norm.weight")
            or name.endswith("ff_norm.weight")
            or name.endswith("ln_f.weight")
        )
        if is_no_decay:
            no_decay_params.append(p)
            no_decay_names.append(name)
        else:
            decay_params.append(p)
    if len(no_decay_params) != 67 or len(decay_params) != 224:
        raise RuntimeError(
            f"Unexpected MMaDA-8B parameter split: no_decay={len(no_decay_params)} (expected 67), "
            f"decay={len(decay_params)} (expected 224). Sample={no_decay_names[:6]}"
        )
    return [
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def _verify_inherited_action_rows(model, init_safetensors_path: Path, torch) -> Dict[str, str]:
    from safetensors import safe_open

    wte_rows = model.model.transformer.wte.weight[ACTION_OFFSET : ACTION_OFFSET + ACTION_BINS].detach().cpu().to(torch.bfloat16).contiguous()
    ff_rows = model.model.transformer.ff_out.weight[ACTION_OFFSET : ACTION_OFFSET + ACTION_BINS].detach().cpu().to(torch.bfloat16).contiguous()

    with safe_open(str(init_safetensors_path), framework="pt", device="cpu") as sf:
        ref_wte = sf.get_slice("model.transformer.wte.weight")[ACTION_OFFSET : ACTION_OFFSET + ACTION_BINS].to(torch.bfloat16).contiguous()
        ref_ff = sf.get_slice("model.transformer.ff_out.weight")[ACTION_OFFSET : ACTION_OFFSET + ACTION_BINS].to(torch.bfloat16).contiguous()
    if not torch.equal(wte_rows, ref_wte) or not torch.equal(ff_rows, ref_ff):
        raise RuntimeError("Loaded action16 rows do not match init model.safetensors bitwise")

    return {
        "wte_action16_bf16_sha256": hashlib.sha256(wte_rows.view(torch.uint8).numpy().tobytes()).hexdigest(),
        "ff_out_action16_bf16_sha256": hashlib.sha256(ff_rows.view(torch.uint8).numpy().tobytes()).hexdigest(),
        "init_safetensors_action16_bitwise_verified": True,
    }


def _clean_and_bind_calvin_config(model, namespace_contract: dict, inherited_action_hashes: dict) -> str:
    model.config.action_operator = "calvin_native_rel_actions_v1"
    model.config.euler_chart_policy = "calvin_native_euler"
    model.config.action_value_policy = namespace_contract["action_domain"]["scope"]
    model.config.normalization_range_policy = "CALVIN_ABC_hist5000_q01_q99_dims0_5_dim6_binary_passthrough_v1"
    model.config.controller_backend = "CALVIN_native_relative"
    model.config.d_ft_calvin_namespace = deepcopy(namespace_contract)
    ns_sha = hashlib.sha256(
        json.dumps(namespace_contract, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    model.config.d_ft_calvin_namespace_sha256 = ns_sha
    model.config.calvin_ft_inherited_action16_hashes = inherited_action_hashes
    return ns_sha


def _prune_rolling_checkpoints(ckpt_root: Path, retention: int, keep_step: int | None = None) -> None:
    rolling = []
    for d in sorted(ckpt_root.iterdir()):
        if d.is_dir() and d.name.startswith("step-") and (d / "COMPLETED.json").is_file():
            try:
                s_num = int(d.name.split("-")[1])
            except (IndexError, ValueError):
                continue
            rolling.append((s_num, d))
    while len(rolling) > retention:
        old_s, old_d = rolling.pop(0)
        if keep_step is not None and old_s == keep_step:
            continue
        shutil.rmtree(old_d)
        print(f"[CALVIN-FT-CKPT] Pruned old rolling DCP {old_d.name}", flush=True)


def _export_hf_291(model, config, tokenizer, export_dir: Path, meta: dict, namespace_contract: dict, rank: int, torch, dist, init_dir: Path | None = None, tok_dir: Path | None = None) -> None:
    from safetensors.torch import save_file
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    t0 = time.perf_counter()
    torch.cuda.empty_cache()
    if rank == 0:
        print(f"[EXPORT-291] Gathering full FSDP2 state_dict -> {export_dir}...", flush=True)
    full_sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        clean_sd = {}
        for raw_k, v in full_sd.items():
            k = raw_k.replace("._orig_mod.", ".")
            if k.endswith("._fast_sin") or k.endswith("._fast_cos"):
                continue
            clean_sd[k] = v.to(dtype=torch.bfloat16).contiguous()
        if len(clean_sd) != 291:
            raise RuntimeError(f"Expected exactly 291 native HF tensors, got {len(clean_sd)}")

        export_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = export_dir.parent / f".tmp-{export_dir.name}-{uuid.uuid4().hex}"
        tmp_dir.mkdir(parents=True, exist_ok=False)
        try:
            exp_cfg = deepcopy(config)
            exp_cfg.d_ft_calvin_namespace = deepcopy(namespace_contract)
            exp_cfg.d_ft_calvin_export_meta = deepcopy(meta)
            exp_cfg.save_pretrained(str(tmp_dir))
            tokenizer.save_pretrained(str(tmp_dir))
            stm_p = tmp_dir / "special_tokens_map.json"
            if not stm_p.is_file():
                stm_p.write_text(json.dumps(tokenizer.special_tokens_map, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            ct_p = tmp_dir / "chat_template.jinja"
            if not ct_p.is_file():
                ct_str = getattr(tokenizer, "chat_template", None)
                if isinstance(ct_str, str) and ct_str.strip():
                    ct_p.write_text(ct_str, encoding="utf-8")
                elif tok_dir is not None and (Path(tok_dir) / "chat_template.jinja").is_file():
                    shutil.copy2(Path(tok_dir) / "chat_template.jinja", ct_p)
                elif init_dir is not None and (Path(init_dir) / "chat_template.jinja").is_file():
                    shutil.copy2(Path(init_dir) / "chat_template.jinja", ct_p)
            save_file(clean_sd, str(tmp_dir / "model.safetensors"), metadata={"format": "pt"})
            files_manifest = {}
            for fp in sorted(tmp_dir.rglob("*")):
                if fp.is_file():
                    with fp.open("rb") as fh:
                        sync_fd(fh.fileno(), readonly=True)
                    files_manifest[str(fp.relative_to(tmp_dir))] = {
                        "bytes": fp.stat().st_size,
                        "sha256": sha256_file(fp),
                    }
            atomic_write_json(
                tmp_dir / "COMPLETED.json",
                {
                    "kind": "planner_calvin_ft_hf_export_291",
                    "namespace": D_FT_CALVIN_NAMESPACE,
                    "export_status": meta.get("export_status"),
                    "tensor_count": len(clean_sd),
                    "meta": meta,
                    "d_ft_calvin_namespace": namespace_contract,
                    "files": files_manifest,
                },
            )
            fsync_dir(tmp_dir)
            atomic_dir_publish(tmp_dir, export_dir)
        except BaseException:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        print(
            f"[EXPORT-291] Published {meta.get('export_status')} 291-tensor export -> {export_dir} "
            f"in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    del full_sd
    dist.barrier()


def build_epoch_draw_order(num_rows: int, *, epochs: int, global_batch: int, seed: int) -> np.ndarray:
    per_epoch_rows = (num_rows // global_batch) * global_batch
    chunks = []
    for ep in range(epochs):
        rng = np.random.Generator(np.random.PCG64(seed + ep))
        perm = rng.permutation(num_rows)[:per_epoch_rows].astype(np.int32)
        chunks.append(perm)
    return np.concatenate(chunks, axis=0)


class CalvinMmapMicrobatchDataset:
    def __init__(
        self,
        cdir: str,
        order_path: str,
        start_lb: int,
        end_lb: int,
        rank: int,
        world: int,
        micro_batch: int,
    ):
        self.cdir = str(cdir)
        self.order_path = str(order_path)
        self.start_lb = int(start_lb)
        self.end_lb = int(end_lb)
        self.rank = int(rank)
        self.world = int(world)
        self.micro_batch = int(micro_batch)
        self._cur = None
        self._goal = None
        self._act = None
        self._txt = None
        self._txt_ns = None
        self._order = None

    def _ensure_open(self):
        if self._cur is None:
            self._cur = np.load(os.path.join(self.cdir, "cur_rgb.npy"), mmap_mode="r")
            self._goal = np.load(os.path.join(self.cdir, "goal_rgb.npy"), mmap_mode="r")
            self._act = np.load(os.path.join(self.cdir, "action.npy"), mmap_mode="r")
            self._txt = np.load(os.path.join(self.cdir, "text_ids.npy"), mmap_mode="r")
            self._txt_ns = np.load(os.path.join(self.cdir, "text_ids_nostate.npy"), mmap_mode="r")
            self._order = np.load(self.order_path, mmap_mode="r")

    def __len__(self) -> int:
        return self.end_lb - self.start_lb

    def __getitem__(self, idx: int):
        import torch

        self._ensure_open()
        lb = self.start_lb + int(idx)
        off = (lb * self.world + self.rank) * self.micro_batch
        rids = np.asarray(self._order[off : off + self.micro_batch], dtype=np.int64)
        cur_c = np.asarray(self._cur[rids], dtype=np.int64)
        fut_c = np.asarray(self._goal[rids], dtype=np.int64)
        act_c = np.asarray(self._act[rids], dtype=np.int64)
        txt_c = np.asarray(self._txt[rids], dtype=np.int64)
        txt_ns_c = np.asarray(self._txt_ns[rids], dtype=np.int64)
        return (
            torch.from_numpy(cur_c),
            torch.from_numpy(fut_c),
            torch.from_numpy(act_c),
            torch.from_numpy(txt_c),
            torch.from_numpy(txt_ns_c),
            torch.from_numpy(rids),
        )


def _capture_rank_rng(device, mask_gen, torch) -> dict:
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device),
        "mask_gen": mask_gen.get_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def _restore_rank_rng(state: dict, device, mask_gen, torch) -> None:
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state(state["torch_cuda"], device=device)
    mask_gen.set_state(state["mask_gen"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def _validate_rank_rng_state(candidate: dict, device, mask_gen, torch) -> None:
    required_keys = ("torch_cpu", "torch_cuda", "mask_gen", "numpy", "python")
    if not isinstance(candidate, dict) or any(k not in candidate for k in required_keys):
        raise ValueError(
            f"Malformed RNG checkpoint dict: keys={list(candidate.keys()) if isinstance(candidate, dict) else type(candidate)}"
        )
    saved_live = _capture_rank_rng(device, mask_gen, torch)
    try:
        _restore_rank_rng(candidate, device, mask_gen, torch)
    finally:
        _restore_rank_rng(saved_live, device, mask_gen, torch)


def _paths_overlap(a: Path, b: Path) -> bool:
    ra, rb = a.resolve(), b.resolve()
    return ra == rb or ra.is_relative_to(rb) or rb.is_relative_to(ra)


def main() -> None:
    with ExitStack() as locks:
        _train(locks)


def _train(locks: ExitStack) -> None:
    args = parse_args()

    local_rank_env = os.environ.get("LOCAL_RANK", "0")
    raw_cache_tag = os.environ.get("AF_CACHE_TAG", "").strip() or f"p{os.getppid()}"
    safe_cache_tag = "".join(ch if (ch.isalnum() or ch in "_.-") else "_" for ch in raw_cache_tag)[:48] or "ft"
    cache_base = Path(f"/tmp/actionsketch_calvin_ft_{safe_cache_tag}_r{local_rank_env}")
    for sub in ("inductor", "triton", "tmp"):
        (cache_base / sub).mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache_base / "inductor")
    os.environ["TRITON_CACHE_DIR"] = str(cache_base / "triton")
    os.environ["TMPDIR"] = str(cache_base / "tmp")

    preset_path = args.preset.resolve(strict=True)
    cfg = json.loads(preset_path.read_text(encoding="utf-8"))
    if args.train_seed is not None:
        cfg["training"]["train_seed"] = int(args.train_seed)
    if args.lr is not None:
        if (not math.isfinite(float(args.lr))) or float(args.lr) <= 0.0:
            raise ValueError(f"--lr must be finite and > 0, got {args.lr}")
        cfg["training"]["learning_rate"] = float(args.lr)
    if args.min_lr is not None:
        if (not math.isfinite(float(args.min_lr))) or float(args.min_lr) < 0.0:
            raise ValueError(f"--min-lr must be finite and >= 0, got {args.min_lr}")
        cfg["training"]["min_lr"] = float(args.min_lr)
    if float(cfg["training"]["min_lr"]) > float(cfg["training"]["learning_rate"]):
        raise ValueError(f"min_lr ({cfg['training']['min_lr']}) must be <= learning_rate ({cfg['training']['learning_rate']})")
    if args.deterministic is not None:
        cfg["runtime"]["deterministic"] = bool(args.deterministic)
    preset_sha = sha256_file(preset_path)

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
    from torch.distributed.checkpoint.stateful import Stateful
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.utils.data import DataLoader
    import transformers
    from transformers import AutoTokenizer

    from planner.dccm_objective import DCCMConfig, _sample_symmetric_beta, compute_dccm_subspace_loss
    from planner.prompt_budget import bind_runtime_prompt_tokenizer
    from mmadavla.models.mmadavla import MMaDAVLAConfig, MMaDAVLAModelLM
    from mmadavla.utils.prompt import Prompting

    rt = cfg["runtime"]
    allow_tf32 = bool(rt.get("allow_tf32", False))
    deterministic = bool(rt.get("deterministic", True))
    if deterministic and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError(
            f"Strict deterministic training requires CUBLAS_WORKSPACE_CONFIG in (':4096:8', ':16:8'), got {os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r}"
        )
    effective_compile = bool(rt.get("compile_blocks", False)) and (not args.no_compile) and (not deterministic)
    reduce_dtype_str = str(rt.get("reduce_dtype", "fp32")).lower()
    if reduce_dtype_str not in ("bf16", "fp32"):
        raise ValueError(f"Unsupported runtime.reduce_dtype: {reduce_dtype_str}")
    reduce_dtype = torch.float32 if reduce_dtype_str == "fp32" else torch.bfloat16

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(deterministic, warn_only=False)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    if not allow_tf32:
        torch.set_float32_matmul_precision("highest")
    if deterministic:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
    else:
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(True)

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world < 1:
        raise ValueError(f"Expected WORLD_SIZE >= 1, got {world}")

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if os.environ.get("LOCAL_WORLD_SIZE") == str(world):
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        backend="cpu:gloo,cuda:nccl",
        timeout=datetime.timedelta(minutes=120),
        device_id=device,
    )

    if int(args.log_every_steps) < 1:
        raise ValueError(f"--log-every-steps must be >= 1, got {args.log_every_steps}")
    init_ckpt_raw = cfg["paths"].get("init_checkpoint")
    if not init_ckpt_raw:
        raise KeyError("Preset paths missing 'init_checkpoint'")
    init_dir = Path(init_ckpt_raw).resolve(strict=True)
    out_resolved = args.output.resolve()
    if _paths_overlap(out_resolved, init_dir):
        raise ValueError(f"Refusing --output {out_resolved}: overlaps init checkpoint directory")

    calvin_manifest = Path(cfg["paths"]["calvin_manifest"]).resolve(strict=True)
    cache_dir = Path(cfg["paths"]["calvin_mmap_cache"]).resolve(strict=True)
    include_source_hz = bool(cfg["prompt"]["include_source_hz"])
    state_dropout = float(cfg["prompt"]["state_dropout"])
    if isinstance(cfg["prompt"]["state_dropout"], bool) or not (0.0 <= state_dropout <= 1.0):
        raise ValueError(f"prompt.state_dropout must be in [0.0, 1.0], got {cfg['prompt']['state_dropout']!r}")
    if float(cfg["prompt"]["wrist_dropout"]) != 0.0 or float(cfg["prompt"]["rgb_bcs_aug"]) != 0.0:
        raise ValueError("CALVIN fine-tuning requires wrist_dropout=0.0 and rgb_bcs_aug=0.0")

    verified_bundle = [None]
    if rank == 0:
        from actionsketch.ckpt_io import fast_verify_enabled

        t_v0 = time.perf_counter()
        verified_init_files = verify_init_checkpoint(init_dir)
        stats_info = load_calvin_abc_stats(Path(cfg["paths"]["calvin_action_stats"]))
        calvin_manifest_sha = sha256_file(calvin_manifest)
        common_sha = sha256_file(SCRIPT_DIR / "calvin_common.py")
        prompt_budget_sha = sha256_file(SCRIPT_DIR / "prompt_budget.py")
        cache_receipt, cache_sha = validate_calvin_cache(
            cache_dir,
            expected_manifest_sha=calvin_manifest_sha,
            expected_stats_sha=stats_info["sha256"],
            expected_include_source_hz=include_source_hz,
            expected_common_sha=common_sha,
            expected_prompt_budget_sha=prompt_budget_sha,
            require_shard_sha_verified=True,
            verify_npy_sha=not fast_verify_enabled(),
        )
        verified_bundle[0] = {
            "verified_init_files": verified_init_files,
            "stats_info": {
                "path": stats_info["path"],
                "sha256": stats_info["sha256"],
                "q01_eff": stats_info["q01_eff"].tolist(),
                "q99_eff": stats_info["q99_eff"].tolist(),
            },
            "calvin_manifest_sha": calvin_manifest_sha,
            "cache_receipt": cache_receipt,
            "cache_sha": cache_sha,
        }
        print(
            f"[CALVIN-FT-AUTH] Init checkpoint, CALVIN_ABC.json and cache receipts checked in {time.perf_counter() - t_v0:.1f}s",
            flush=True,
        )
    dist.broadcast_object_list(verified_bundle, src=0)
    vb = verified_bundle[0]
    verified_init_files = vb["verified_init_files"]
    stats_info = vb["stats_info"]
    calvin_manifest_sha = vb["calvin_manifest_sha"]
    cache_receipt = vb["cache_receipt"]
    cache_sha = vb["cache_sha"]

    tr = cfg["training"]
    if bool(tr.get("drop_last_per_epoch", True)) is not True:
        raise ValueError("CALVIN fine-tuning requires drop_last_per_epoch=True")
    micro_batch = int(tr["micro_batch"])
    gas = int(tr["gradient_accumulation"])
    global_batch = micro_batch * gas * world
    epochs = int(tr["epochs"])
    if micro_batch < 1 or gas < 1 or global_batch < 1 or epochs < 1:
        raise ValueError(f"Unexpected batch/epoch contract: micro={micro_batch}, gas={gas}, gbs={global_batch}, epochs={epochs}")
    if "global_batch" in tr and int(tr["global_batch"]) != global_batch:
        raise ValueError(f"Preset training.global_batch ({tr['global_batch']}) != micro*gas*world ({global_batch})")
    num_rows = int(cache_receipt["rows"])
    steps_per_epoch = num_rows // global_batch
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(tr["warmup_steps"])
    peak_lr = float(tr["learning_rate"])
    min_lr = float(tr["min_lr"])
    weight_decay = float(tr["weight_decay"])
    max_grad_norm = float(tr["max_grad_norm"])
    train_seed = int(tr["train_seed"])

    dccm_raw = dict(cfg["dccm"])
    if "radial_beta_a" not in dccm_raw or "radial_beta_b" not in dccm_raw:
        raise ValueError("CALVIN fine-tuning requires explicit dccm.radial_beta_a and dccm.radial_beta_b!")
    if isinstance(dccm_raw["radial_beta_a"], bool) or isinstance(dccm_raw["radial_beta_b"], bool):
        raise ValueError("dccm.radial_beta_a/b must be non-bool floats!")
    radial_beta_a = float(dccm_raw.pop("radial_beta_a"))
    radial_beta_b = float(dccm_raw.pop("radial_beta_b"))
    if radial_beta_a <= 0.0 or radial_beta_b <= 0.0:
        raise ValueError(f"Invalid radial Beta params: ({radial_beta_a}, {radial_beta_b})")
    if abs(2.0 * radial_beta_a - round(2.0 * radial_beta_a)) > 1e-9 or abs(2.0 * radial_beta_b - round(2.0 * radial_beta_b)) > 1e-9:
        raise ValueError(f"Exact closed-form radial Beta requires positive half-integers; got ({radial_beta_a}, {radial_beta_b})")
    dccm_cfg = DCCMConfig(**dccm_raw)
    dccm_cfg.validate()

    ckpt_cfg = cfg["checkpointing"]
    save_every = int(args.save_every_steps if args.save_every_steps is not None else ckpt_cfg["save_every_steps"])
    retention = int(ckpt_cfg["checkpoint_retention"])
    primary_export_epoch = int(ckpt_cfg["primary_export_epoch"])
    export_step_to_name = {int(ep) * steps_per_epoch: f"epoch-{int(ep)}" for ep in ckpt_cfg["export_epochs"]}
    num_workers = int(rt["num_workers"])
    prefetch_factor = int(rt["prefetch_factor"])
    gc_every = int(rt["gc_every_steps"])

    args.output.mkdir(parents=True, exist_ok=True)
    ckpt_root = args.output / "checkpoints"
    export_root = args.output / "exports"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    managed_root = os.environ.get("WORK_ROOT")
    managed = (os.environ.get("_ACTIONSKETCH_TRAIN_ALL") == "1" and managed_root
               and args.output.resolve().is_relative_to(Path(managed_root).resolve()))
    if rank == 0 and not managed:
        try:
            locks.enter_context(shared_guard(args.output / ".calvin_ft_writer.lock", blocking=False))
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process already holds writer lock on {args.output}") from exc

    from actionsketch.ckpt_io import stage_shared_for_load

    tok_dir = Path(cfg["paths"]["frozen_tokenizer_dir"]).resolve(strict=True)
    staged_tok_dir = stage_shared_for_load(tok_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(staged_tok_dir), local_files_only=True, trust_remote_code=False)
    if (
        len(tokenizer) != 126349
        or tokenizer.bos_token_id != BOS_ID
        or tokenizer.eos_token_id != EOS_ID
        or tokenizer.convert_tokens_to_ids("<|mdm_mask|>") != MASK_ID
    ):
        raise ValueError("Frozen Base tokenizer ID mismatch")
    budget_tok = bind_runtime_prompt_tokenizer(tokenizer, frozen_dir=str(staged_tok_dir))

    draw_order = build_epoch_draw_order(num_rows, epochs=epochs, global_batch=global_batch, seed=train_seed)
    draw_order_sha = hashlib.sha256(draw_order.tobytes()).hexdigest()
    assert len(draw_order) == total_steps * global_batch
    order_file = args.output / ".draw_order_v1.npy"

    namespace_contract = build_d_ft_calvin_namespace_contract(
        init_checkpoint_dir=init_dir,
        verified_init_files=verified_init_files,
        stats_info=stats_info,
        calvin_manifest_path=calvin_manifest,
        calvin_manifest_sha256=calvin_manifest_sha,
        cache_sha256=cache_sha,
        include_source_hz=include_source_hz,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        total_steps=total_steps,
        peak_lr=peak_lr,
        min_lr=min_lr,
        warmup_steps=warmup_steps,
        allow_tf32=allow_tf32,
        num_windows=num_rows,
        radial_beta_a=radial_beta_a,
        radial_beta_b=radial_beta_b,
        state_dropout=state_dropout,
    )

    t_m0 = time.perf_counter()
    staged_init_dir = stage_shared_for_load(init_dir)
    model_cfg = MMaDAVLAConfig.from_pretrained(str(staged_init_dir), local_files_only=True)
    model, loading = MMaDAVLAModelLM.from_pretrained(
        str(staged_init_dir),
        config=model_cfg,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        output_loading_info=True,
    )
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Strict init checkpoint load failed: {loading}")
    if len(model.state_dict()) != 291 or tuple(model.get_input_embeddings().weight.shape) != (PHYSICAL_VOCAB, 4096):
        raise ValueError("Unexpected init checkpoint tensor count or vocab shape")
    inherited_action_hashes = _verify_inherited_action_rows(model, staged_init_dir / "model.safetensors", torch)

    namespace_sha = _clean_and_bind_calvin_config(model, namespace_contract, inherited_action_hashes)

    model = model.float()
    _install_dccm_forward(model, dccm_cfg, compute_dccm_subspace_loss)

    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=reduce_dtype, cast_forward_inputs=False
    )
    fsdp_blocks = list(model.model.transformer.blocks)
    for blk in fsdp_blocks:
        fully_shard(blk, mp_policy=mp_policy, reshard_after_forward=False)
    fully_shard(model, mp_policy=mp_policy, reshard_after_forward=False)
    model = model.to(device)
    _patch_fast_rope(model, device, torch)

    if {p.dtype for p in model.parameters()} != {torch.float32}:
        raise RuntimeError("Expected genuine FP32 FSDP2 master weights!")

    random.seed(train_seed + rank)
    np.random.seed(train_seed + rank)
    torch.manual_seed(train_seed + rank)
    torch.cuda.manual_seed(train_seed + rank)
    mask_gen = torch.Generator(device=device).manual_seed(train_seed + 10000 + rank)

    opt_groups = _build_optimizer_groups(model, weight_decay=weight_decay)
    optimizer = torch.optim.AdamW(
        opt_groups,
        lr=peak_lr,
        betas=tuple(tr["betas"]),
        eps=float(tr["epsilon"]),
        fused=(not deterministic),
        foreach=False,
    )

    class AppState(Stateful):
        def __init__(self, mod, opt):
            self.mod = mod
            self.opt = opt

        def state_dict(self):
            msd, osd = get_state_dict(self.mod, self.opt)
            return {"model": msd, "optimizer": osd}

        def load_state_dict(self, state_dict):
            set_state_dict(self.mod, self.opt, model_state_dict=state_dict["model"], optim_state_dict=state_dict["optimizer"])

    contract = {
        "kind": "actionsketch_planner_calvin_ft_dccm_fsdp2",
        "namespace": D_FT_CALVIN_NAMESPACE,
        "namespace_sha256": namespace_sha,
        "preset_sha256": preset_sha,
        "draw_order_sha256": draw_order_sha,
        "inherited_action16_hashes": inherited_action_hashes,
        "d_ft_calvin_namespace": namespace_contract,
        "dccm": dccm_cfg.to_contract(),
        "radial_beta_a": radial_beta_a,
        "radial_beta_b": radial_beta_b,
        "state_dropout": state_dropout,
        "world_size": world,
        "micro_batch": micro_batch,
        "gas": gas,
        "global_batch": global_batch,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "peak_lr": peak_lr,
        "min_lr": min_lr,
        "weight_decay": weight_decay,
        "decay_param_count": 224,
        "no_decay_param_count": 67,
        "param_master_dtype": "float32",
        "reduce_dtype": reduce_dtype_str,
        "cast_forward_inputs": False,
        "compile_blocks_effective": effective_compile,
        "allow_tf32": allow_tf32,
        "deterministic": deterministic,
        "native_rmsnorm_parity": True,
        "dataloader_context": "spawn",
        "train_seed": train_seed,
        "runtime_versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "code_sha256": {
            "calvin_common.py": sha256_file(SCRIPT_DIR / "calvin_common.py"),
            Path(__file__).name: sha256_file(Path(__file__).resolve()),
            "dccm_objective.py": sha256_file(SCRIPT_DIR / "dccm_objective.py"),
            "prompt_budget.py": sha256_file(SCRIPT_DIR / "prompt_budget.py"),
            "llada.py": sha256_file(REPO_ROOT / "mmadavla/models/llada.py"),
            "prompt.py": sha256_file(REPO_ROOT / "mmadavla/utils/prompt.py"),
        },
    }
    contract_sha = _contract_digest(contract)
    contract["contract_sha256"] = contract_sha

    if rank == 0:
        _txt_check = np.load(str(cache_dir / "text_ids.npy"), mmap_mode="r")
        _txt_ns_check = np.load(str(cache_dir / "text_ids_nostate.npy"), mmap_mode="r")
        for g in cache_receipt["golden_rows"]:
            res_str = format_calvin_state7_prompt(g["task_inst"], g["robot_states"], budget_tok, include_source_hz=include_source_hz)
            obs7_arr = np.asarray(g["robot_obs7_float64"], dtype=np.float64)
            res_f64 = format_calvin_state7_prompt(g["task_inst"], obs7_arr, budget_tok, include_source_hz=include_source_hz)
            re_ids = pack_prompt_ids(tokenizer(res_f64.text).input_ids, text_len=TEXT_LEN)
            cached_ids = np.asarray(_txt_check[int(g["global_row"])], dtype=np.int32)
            ns_text = format_calvin_state_free_prompt(g["task_inst"], budget_tok, include_source_hz=include_source_hz)
            re_ns_ids = pack_prompt_ids(tokenizer(ns_text).input_ids, text_len=TEXT_LEN)
            cached_ns_ids = np.asarray(_txt_ns_check[int(g["global_row"])], dtype=np.int32)
            if (
                res_str.text != g["rendered_text"]
                or res_f64.text != g["rendered_text"]
                or not np.array_equal(re_ids, cached_ids)
                or ns_text != g["rendered_text_nostate"]
                or not np.array_equal(re_ns_ids, cached_ns_ids)
            ):
                raise AssertionError(f"Dual-prompt golden parity failed at global_row={g['global_row']}")
        del _txt_check, _txt_ns_check
        print(
            f"[CALVIN-FT-VERIFY] 3-way golden prompt parity PASSED ({len(cache_receipt['golden_rows'])} rows) | "
            f"action16 verified vs init checkpoint (wte_sha={inherited_action_hashes['wte_action16_bf16_sha256'][:12]}) | "
            f"allow_tf32={allow_tf32} | spawn-workers={num_workers} | total_steps={total_steps} ({epochs} ep x {steps_per_epoch}) | "
            f"model ready in {time.perf_counter() - t_m0:.1f}s",
            flush=True,
        )

    def _make_export_meta(step_num: int, succ_updates: int, cum_skipped: int, *, source_sha=contract_sha) -> dict:
        ep_num = step_num // steps_per_epoch if step_num % steps_per_epoch == 0 else None
        is_exact_clean = (cum_skipped == 0 and succ_updates == step_num)
        is_primary = bool(ep_num == primary_export_epoch and is_exact_clean)
        status = "formal_verified" if (ep_num is not None and is_exact_clean) else (
            "diagnostic_degraded_skipped_steps" if not is_exact_clean else "diagnostic_smoke_step"
        )
        return {
            "step": step_num,
            "epoch": ep_num,
            "export_status": status,
            "is_primary_export": is_primary,
            "attempted_steps": step_num,
            "successful_updates": succ_updates,
            "cumulative_skipped_steps": cum_skipped,
            "exact_zero_skip": is_exact_clean,
            "total_steps": total_steps,
            "contract_sha256": source_sha,
        }

    resume_info = [None]
    post_resume_reconcile = [None]
    if rank == 0:
        completed_steps = []
        for d in sorted(ckpt_root.iterdir()):
            if d.is_dir() and d.name.startswith("step-") and (d / "COMPLETED.json").is_file() and (d / "meta.json").is_file():
                try:
                    c_doc = json.loads((d / "COMPLETED.json").read_text(encoding="utf-8"))
                    completed_steps.append((int(c_doc["step"]), d, c_doc))
                except Exception:
                    continue
        completed_steps.sort(key=lambda x: x[0])
        latest_json = ckpt_root / "LATEST.json"

        if args.resume_latest:
            if completed_steps:
                top_step, resume_dir, cdoc = completed_steps[-1]
            elif latest_json.is_file():
                lat = json.loads(latest_json.read_text(encoding="utf-8"))
                resume_dir = ckpt_root / lat["step_dir"]
                if not (resume_dir / "COMPLETED.json").is_file() or not (resume_dir / "meta.json").is_file():
                    raise RuntimeError(f"Latest checkpoint is incomplete: {resume_dir}")
                cdoc = json.loads((resume_dir / "COMPLETED.json").read_text(encoding="utf-8"))
                top_step = int(cdoc["step"])
            else:
                raise FileNotFoundError(f"--resume-latest requested but no completed checkpoint found under {ckpt_root}")

            meta = json.loads((resume_dir / "meta.json").read_text(encoding="utf-8"))
            latest = json.loads(latest_json.read_text(encoding="utf-8")) if latest_json.is_file() else None
            saved_contract = _resume_contract(contract, cdoc, meta, latest)
            dcp_dir = resume_dir / "dcp"
            missing_rngs = [r for r in range(world) if not (resume_dir / f"rng_rank{r}.pt").is_file()]
            if (
                int(meta["step"]) <= 0
                or int(meta["step"]) > total_steps
                or int(meta["successful_updates"]) + int(meta["cumulative_skipped_steps"]) != int(meta["step"])
                or not dcp_dir.is_dir()
                or not (dcp_dir / ".metadata").is_file()
                or missing_rngs
            ):
                raise ValueError(
                    f"Resume candidate {resume_dir} failed read-only validation (no files modified!): "
                    f"missing_rngs={missing_rngs}"
                )
            if saved_contract != contract:
                recorded = json.loads((args.output / "RUN-CONTRACT.json").read_text(encoding="utf-8"))
                if recorded not in (saved_contract, contract):
                    raise ValueError("Planner RUN-CONTRACT.json disagrees with DCP migration")
            resume_info[0] = {"dir": str(resume_dir), "meta": meta}
            post_resume_reconcile[0] = {"step": top_step, "step_dir": resume_dir.name, "contract_sha256": meta["contract_sha256"]}
        else:
            existing_artifacts = [
                p for p in (
                    latest_json,
                    args.output / "RUN-CONTRACT.json",
                    args.output / "metrics.jsonl",
                    args.output / "RUN-SUMMARY.json",
                    args.output / "TRAINING-COMPLETE.json",
                    args.output / "TRAINING-DEGRADED-COMPLETE.json",
                    export_root,
                )
                if p.exists()
            ]
            if existing_artifacts or completed_steps:
                raise FileExistsError(
                    f"Refusing fresh start in non-empty output {args.output} (found {[p.name for p in existing_artifacts]}); "
                    "pass --resume-latest or use a fresh directory!"
                )
            atomic_write_json(args.output / "RUN-CONTRACT.json", contract)
    dist.broadcast_object_list(resume_info, src=0)

    start_step = 0
    prior_successful_updates = 0
    prior_skipped_steps = 0
    pending_rng_state = None
    last_loss_val = last_lf_val = last_la_val = 0.0
    if resume_info[0] is not None:
        from actionsketch.ckpt_io import stage_resume_for_load

        resume_dir = Path(resume_info[0]["dir"])
        meta = resume_info[0]["meta"]
        resume_sha = meta["contract_sha256"]
        staged_dcp_dir = stage_resume_for_load(resume_dir / "dcp")
        dcp.load({"app": AppState(model, optimizer)}, checkpoint_id=str(staged_dcp_dir))
        rng_file = resume_dir / f"rng_rank{rank}.pt"
        if not rng_file.is_file():
            raise FileNotFoundError(f"Missing rank RNG state on resume: {rng_file}")
        staged_rng_file = rng_file
        pending_rng_state = torch.load(staged_rng_file, map_location="cpu", weights_only=False)
        _validate_rank_rng_state(pending_rng_state, device, mask_gen, torch)
        start_step = int(meta["step"])
        prior_successful_updates = int(meta["successful_updates"])
        prior_skipped_steps = int(meta["cumulative_skipped_steps"])
        last_loss_val = float(meta.get("loss", 0.0))
        last_lf_val = float(meta.get("loss_f", 0.0))
        last_la_val = float(meta.get("loss_a", 0.0))
        dist.barrier()

        if rank == 0 and post_resume_reconcile[0] is not None:
            rec_info = post_resume_reconcile[0]
            if resume_sha != contract_sha:
                print(f"[CALVIN-FT-RESUME] Compatible DCP trainer update: {resume_sha} -> {contract_sha}", flush=True)
                if start_step < total_steps and (args.max_steps is None or start_step < args.max_steps):
                    atomic_write_json(args.output / f"RUN-CONTRACT.{resume_sha}.json", saved_contract)
                    atomic_write_json(args.output / "RUN-CONTRACT.json", contract)
            for item in sorted(ckpt_root.iterdir()):
                if item.name.startswith(".tmp-step-"):
                    item.rename(ckpt_root / f"quarantine-{item.name.lstrip('.')}")
                elif item.name.startswith(".old-step-"):
                    parts = item.name.split("-")
                    canon_name = f"step-{parts[2]}" if len(parts) >= 3 else ""
                    if canon_name and (ckpt_root / canon_name / "COMPLETED.json").is_file():
                        shutil.rmtree(item, ignore_errors=True)
            atomic_write_json(ckpt_root / "LATEST.json", rec_info)
            fsync_dir(ckpt_root)
            _prune_rolling_checkpoints(ckpt_root, retention, keep_step=int(rec_info["step"]))
            print(f"[CALVIN-FT-RESUME] Resumed cleanly from {resume_dir.name} (step={start_step}, skipped={prior_skipped_steps})", flush=True)
        dist.barrier()

        if start_step in export_step_to_name:
            exp_name = export_step_to_name[start_step]
            exp_target_dir = export_root / exp_name
            exp_valid = [0]
            if rank == 0 and exp_target_dir.is_dir():
                try:
                    verify_ft_export(
                        exp_target_dir,
                        expected_stats_sha=stats_info["sha256"],
                        expected_q01_eff=stats_info["q01_eff"],
                        expected_q99_eff=stats_info["q99_eff"],
                        expected_include_source_hz=include_source_hz,
                        expected_step=start_step,
                        expected_contract_sha=resume_sha,
                        allow_diagnostic_ckpt=(prior_skipped_steps > 0),
                        verify_weights_sha=not fast_verify_enabled(),
                    )
                    exp_valid[0] = 1
                except Exception as exc:
                    print(f"[CALVIN-FT-BACKFILL] Existing {exp_name} failed export verification ({exc}) -> re-exporting!", flush=True)
            dist.broadcast_object_list(exp_valid, src=0)
            if not exp_valid[0]:
                _export_hf_291(
                    model, model.config, tokenizer, exp_target_dir,
                    meta=_make_export_meta(start_step, prior_successful_updates, prior_skipped_steps, source_sha=resume_sha),
                    namespace_contract=namespace_contract,
                    rank=rank, torch=torch, dist=dist, init_dir=init_dir, tok_dir=staged_tok_dir,
                )
        primary_exp_dir = export_root / f"epoch-{primary_export_epoch}"
        if start_step == total_steps and prior_skipped_steps == 0 and prior_successful_updates == total_steps and rank == 0:
            verify_ft_export(
                primary_exp_dir,
                expected_stats_sha=stats_info["sha256"],
                expected_q01_eff=stats_info["q01_eff"],
                expected_q99_eff=stats_info["q99_eff"],
                expected_include_source_hz=include_source_hz,
                expected_step=primary_export_epoch * steps_per_epoch,
                expected_contract_sha=resume_sha,
                allow_diagnostic_ckpt=False,
                verify_weights_sha=not fast_verify_enabled(),
            )
            if not (args.output / "TRAINING-COMPLETE.json").is_file():
                atomic_write_json(
                    args.output / "TRAINING-COMPLETE.json",
                    {
                        "kind": "planner_calvin_ft_run_summary",
                        "namespace": D_FT_CALVIN_NAMESPACE,
                        "start_step": start_step,
                        "stop_step": start_step,
                        "successful_updates": prior_successful_updates,
                        "total_steps": total_steps,
                        "completed_all_epochs": True,
                        "exact_all_updates_succeeded": True,
                        "primary_export_verified": True,
                        "cumulative_skipped_steps": 0,
                        "last_loss": round(last_loss_val, 5),
                        "last_loss_f": round(last_lf_val, 5),
                        "last_loss_a": round(last_la_val, 5),
                        "primary_export": str(primary_exp_dir),
                        "contract_sha256": resume_sha,
                        "backfilled_on_resume": True,
                    },
                )
        dist.barrier()

    stop_step = total_steps if args.max_steps is None else min(total_steps, int(args.max_steps))
    if start_step >= stop_step:
        degraded_resume = (start_step == total_steps) and (
            prior_skipped_steps != 0 or prior_successful_updates != total_steps
        )
        if rank == 0:
            print(f"[CALVIN-FT-DONE] Already at step {start_step} >= stop_step {stop_step}.", flush=True)
        dist.destroy_process_group()
        if degraded_resume:
            raise RuntimeError("Resumed run already reached total_steps in a degraded state")
        return

    if rank == 0:
        tmp_ord = args.output / f".draw_order_tmp_{uuid.uuid4().hex}.npy"
        np.save(str(tmp_ord), draw_order)
        os.replace(tmp_ord, order_file)
        fsync_dir(args.output)
    dist.barrier()

    start_local_batch = start_step * gas
    end_local_batch = stop_step * gas

    ds = CalvinMmapMicrobatchDataset(str(cache_dir), str(order_file), start_local_batch, end_local_batch, rank, world, micro_batch)
    dl_kwargs = dict(batch_size=None, shuffle=False, num_workers=num_workers, pin_memory=True)
    if num_workers > 0:
        dl_kwargs.update(prefetch_factor=prefetch_factor, persistent_workers=True, multiprocessing_context="spawn")
    loader = DataLoader(ds, **dl_kwargs)

    def save_dcp_checkpoint(step_num: int, succ_updates: int, cum_skipped: int, last_loss: float, last_lf: float, last_la: float, elapsed_s: float) -> None:
        t_sv0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        step_name = f"step-{step_num:08d}"
        final_dir = ckpt_root / step_name
        tmp_name = [f".tmp-{step_name}-{uuid.uuid4().hex}"] if rank == 0 else [None]
        dist.broadcast_object_list(tmp_name, src=0)
        tmp_dir = ckpt_root / tmp_name[0]
        if rank == 0:
            tmp_dir.mkdir(parents=True, exist_ok=False)
            (tmp_dir / "dcp").mkdir(parents=True, exist_ok=False)
        dist.barrier()

        dcp.save({"app": AppState(model, optimizer)}, checkpoint_id=str(tmp_dir / "dcp"))
        rng_path = tmp_dir / f"rng_rank{rank}.pt"
        torch.save(_capture_rank_rng(device, mask_gen, torch), rng_path)
        with rng_path.open("rb") as rfh:
            sync_fd(rfh.fileno(), readonly=True)
        dist.barrier()

        if rank == 0:
            for dcp_f in sorted((tmp_dir / "dcp").rglob("*")):
                if dcp_f.is_file():
                    with dcp_f.open("rb") as dfh:
                        sync_fd(dfh.fileno(), readonly=True)
            fsync_dir(tmp_dir / "dcp")
            meta = {
                "step": step_num,
                "attempted_steps": step_num,
                "successful_updates": succ_updates,
                "cumulative_skipped_steps": cum_skipped,
                "total_steps": total_steps,
                "lr": _lr_for_step(max(0, step_num - 1), total_steps=total_steps, warmup_steps=warmup_steps, peak_lr=peak_lr, min_lr=min_lr),
                "loss": round(last_loss, 5),
                "loss_f": round(last_lf, 5),
                "loss_a": round(last_la, 5),
                "elapsed_s": round(elapsed_s, 1),
                "contract_sha256": contract_sha,
            }
            atomic_write_json(tmp_dir / "meta.json", meta)
            atomic_write_json(tmp_dir / "COMPLETED.json", {"step": step_num, "contract_sha256": contract_sha})
            fsync_dir(tmp_dir)
            atomic_dir_publish(tmp_dir, final_dir)
            atomic_write_json(ckpt_root / "LATEST.json", {"step": step_num, "step_dir": step_name, "contract_sha256": contract_sha})
            fsync_dir(ckpt_root)
            _prune_rolling_checkpoints(ckpt_root, retention, keep_step=step_num)
            print(f"[CALVIN-FT-CKPT] Saved atomic DCP {step_name} in {time.perf_counter() - t_sv0:.1f}s", flush=True)
        dist.barrier()

    model.train()
    data_iter = iter(loader)
    if pending_rng_state is not None:
        _restore_rank_rng(pending_rng_state, device, mask_gen, torch)
        pending_rng_state = None
    if effective_compile:
        for blk in fsdp_blocks:
            blk.compile(fullgraph=False)
        if rank == 0:
            print("[CALVIN-FT-COMPILE] Enabled per-block torch.compile(fullgraph=False) post-spawn", flush=True)

    stop_signal_flag = [False]

    def _handle_sigterm(signum, frame):
        stop_signal_flag[0] = True
        if rank == 0:
            print(f"[CALVIN-FT-SIGNAL] Received signal {signum} -> will save emergency DCP after current step!", flush=True)

    signal.signal(signal.SIGTERM, _handle_sigterm)
    metrics_path = args.output / "metrics.jsonl"
    log_f = metrics_path.open("a", encoding="utf-8") if rank == 0 else None
    from actionsketch.schema import OptionalWandbLogger

    wb_dir_env = os.environ.get("SWANLAB_LOG_DIR", "").strip()
    wb_logger = OptionalWandbLogger(
        enabled=(rank == 0),
        project="ActionSketch",
        run_name=f"planner_ft_{args.output.name}",
        group="planner_ft",
        config={
            "train_seed": train_seed,
            "epochs": epochs,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "peak_lr": peak_lr,
            "min_lr": min_lr,
            "global_batch": global_batch,
            "world_size": world,
            "reduce_dtype": reduce_dtype_str,
            "deterministic": deterministic,
        },
        save_dir=Path(wb_dir_env) if wb_dir_env else (args.output / "swanlog"),
    )

    prompt_ref = (
        Prompting(
            tokenizer, TEXT_LEN, MASK_ID, VISION_BINS, ACTION_BINS,
            attention_policy="full", boundary_supervision=False,
            action_offset=ACTION_OFFSET, physical_vocab=PHYSICAL_VOCAB,
        )
        if rank == 0
        else None
    )

    gc.collect()
    gc.disable()
    fp32_update_checked = False
    assembly_parity_checked = False
    t_loop0 = time.perf_counter()
    all_step_times, steady_step_times = [], []
    consecutive_nonfinite = 0
    skipped_steps = 0
    successful_updates = prior_successful_updates
    cumulative_skipped_steps = prior_skipped_steps
    final_committed = start_step
    last_saved_step = start_step

    try:
        for step_idx in range(start_step, stop_step):
            cur_lr = _lr_for_step(step_idx, total_steps=total_steps, warmup_steps=warmup_steps, peak_lr=peak_lr, min_lr=min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            ln_f_before = (
                model.model.transformer.ln_f.weight.to_local().detach().clone()
                if not fp32_update_checked
                else None
            )

            t_s0 = time.perf_counter()
            io_wait_s = 0.0
            optimizer.zero_grad(set_to_none=True)

            acc_loss = torch.zeros((), dtype=torch.float32, device=device)
            acc_sum_f = torch.zeros((), dtype=torch.float32, device=device)
            acc_sum_a = torch.zeros((), dtype=torch.float32, device=device)
            acc_cnt_f = torch.zeros((), dtype=torch.float32, device=device)
            acc_cnt_a = torch.zeros((), dtype=torch.float32, device=device)
            acc_full = torch.zeros((), dtype=torch.float32, device=device)
            acc_ka_full = torch.zeros((), dtype=torch.float32, device=device)
            acc_sdrop = torch.zeros((), dtype=torch.float32, device=device)

            for m_idx in range(gas):
                t_io0 = time.perf_counter()
                cur_c, fut_c, act_c, txt_c, txt_ns_c, _rids_c = next(data_iter)
                io_wait_s += time.perf_counter() - t_io0

                cur_t = cur_c.to(device, non_blocking=True) + VISUAL_OFFSET
                fut_t = fut_c.to(device, non_blocking=True) + VISUAL_OFFSET
                act_t = act_c.to(device, non_blocking=True) + ACTION_OFFSET
                txt_t = txt_c.to(device, non_blocking=True)
                if state_dropout > 0.0:
                    txt_ns_t = txt_ns_c.to(device, non_blocking=True)
                    u_sd = torch.empty(txt_t.shape[0], device=mask_gen.device).uniform_(0.0, 1.0, generator=mask_gen).to(device)
                    drop_m = u_sd < state_dropout
                    txt_t = torch.where(drop_m.unsqueeze(-1), txt_ns_t, txt_t)
                    acc_sdrop.add_(drop_m.to(torch.float32).sum())

                (f_in, f_lb), (a_in, a_lb), w_f, w_a, m_flags = sample_dccm_masks_beta_radial(
                    fut_t, act_t, dccm_cfg=dccm_cfg, radial_beta_a=radial_beta_a, radial_beta_b=radial_beta_b,
                    mask_id=MASK_ID, generator=mask_gen, sample_symmetric_beta_fn=_sample_symmetric_beta, torch=torch,
                )
                acc_full.add_(m_flags["is_exact_full"].to(torch.float32).sum())
                acc_ka_full.add_(m_flags["is_ka_full"].to(torch.float32).sum())
                ids, labels = _assemble_gpu(txt_t, cur_t, f_in, a_in, f_lb, a_lb, torch)

                if not assembly_parity_checked and rank == 0 and prompt_ref is not None:
                    g_rows = cache_receipt["golden_rows"][:micro_batch]
                    g_texts = [g["rendered_text"] for g in g_rows]
                    g_txt_t = torch.tensor([g["text_ids"] for g in g_rows], dtype=torch.long, device=device)
                    nb = len(g_rows)
                    g_ids, g_lbl = _assemble_gpu(g_txt_t, cur_t[:nb], f_in[:nb], a_in[:nb], f_lb[:nb], a_lb[:nb], torch)
                    ref_ids, ref_bias, ref_lbl = prompt_ref(g_texts, cur_t[:nb], f_in[:nb], a_in[:nb], f_lb[:nb], a_lb[:nb])
                    if ref_bias is not None or not torch.equal(ref_ids, g_ids) or not torch.equal(ref_lbl, g_lbl):
                        raise AssertionError("Vectorized GPU assembly diverged from frozen Prompting on golden raw texts!")
                    assembly_parity_checked = True
                    print("[CALVIN-FT-VERIFY] Direct raw-text GPU assembly parity vs frozen Prompting PASSED!", flush=True)

                reshard_now = (m_idx == gas - 1)
                model.set_reshard_after_backward(reshard_now)
                for blk in fsdp_blocks:
                    blk.set_reshard_after_backward(reshard_now)

                loss, stats = model(ids, labels, w_f, w_a)
                (loss / float(gas)).backward()

                acc_loss.add_(loss.detach())
                acc_sum_f.add_(stats["sum_f"])
                acc_sum_a.add_(stats["sum_a"])
                acc_cnt_f.add_(stats["cnt_f"])
                acc_cnt_a.add_(stats["cnt_a"])

            gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, foreach=(not deterministic))
            gn_full = gn_t.full_tensor() if hasattr(gn_t, "full_tensor") else gn_t
            is_bad = ((~torch.isfinite(acc_loss)) | (~torch.isfinite(gn_full))).to(torch.int32)
            dist.all_reduce(is_bad, op=dist.ReduceOp.MAX)

            committed = step_idx + 1
            final_committed = committed
            step_skipped = int(is_bad.item()) != 0
            if step_skipped:
                consecutive_nonfinite += 1
                skipped_steps += 1
                cumulative_skipped_steps += 1
                optimizer.zero_grad(set_to_none=True)
                if rank == 0:
                    print(f"[CALVIN-FT-WARN] Non-finite step {committed} (consecutive={consecutive_nonfinite}/3) - skipped!", flush=True)
                if consecutive_nonfinite >= 3:
                    if rank == 0:
                        abort_summary = {
                            "kind": "planner_calvin_ft_run_summary",
                            "namespace": D_FT_CALVIN_NAMESPACE,
                            "start_step": start_step,
                            "stop_step": committed,
                            "last_saved_step": last_saved_step,
                            "successful_updates": successful_updates,
                            "total_steps": total_steps,
                            "completed_all_epochs": False,
                            "exact_all_updates_succeeded": False,
                            "primary_export_verified": False,
                            "cumulative_skipped_steps": cumulative_skipped_steps,
                            "abort_reason": "3_consecutive_nonfinite_steps",
                            "contract_sha256": contract_sha,
                        }
                        atomic_write_json(args.output / "TRAINING-DEGRADED-COMPLETE.json", abort_summary)
                    dist.barrier()
                    raise FloatingPointError(f"Aborted after 3 consecutive non-finite steps at step {committed}")
            else:
                consecutive_nonfinite = 0
                optimizer.step()
                successful_updates += 1
                if ln_f_before is not None:
                    grad_dtypes = {p.grad.dtype for p in model.parameters() if p.grad is not None}
                    opt_dtypes = {v["exp_avg"].dtype for v in optimizer.state.values()}
                    ln_delta = (model.model.transformer.ln_f.weight.to_local() - ln_f_before).abs().max().item()
                    if mp_policy.reduce_dtype != reduce_dtype or grad_dtypes != {torch.float32} or opt_dtypes != {torch.float32} or ln_delta <= 0.0:
                        raise AssertionError(
                            f"Precision check failed: mp_reduce={mp_policy.reduce_dtype} (expected {reduce_dtype}), "
                            f"grad={grad_dtypes}, opt={opt_dtypes}, delta={ln_delta}"
                        )
                    fp32_update_checked = True
                    if rank == 0:
                        print(f"[CALVIN-FT-VERIFY] FP32 master/grad/AdamW + {reduce_dtype_str} reduce precision PASSED (ln_f_delta={ln_delta:.3e})", flush=True)
                optimizer.zero_grad(set_to_none=True)

            dt_s = time.perf_counter() - t_s0
            all_step_times.append(dt_s)
            steps_this_run = committed - start_step
            if steps_this_run > 3:
                steady_step_times.append(dt_s)

            sig_t = torch.tensor([1 if stop_signal_flag[0] else 0], dtype=torch.int32, device=device)
            dist.all_reduce(sig_t, op=dist.ReduceOp.MAX)
            emergency_stop = int(sig_t.item()) != 0

            is_export_step = committed in export_step_to_name
            should_log = (
                steps_this_run <= 5
                or (committed % args.log_every_steps == 0)
                or (committed == stop_step)
                or is_export_step
                or (save_every > 0 and committed % save_every == 0)
                or emergency_stop
            )
            if should_log:
                log_vec = torch.stack([acc_loss / float(gas), acc_sum_f, acc_sum_a, acc_cnt_f, acc_cnt_a, acc_full, acc_ka_full, acc_sdrop])
                dist.all_reduce(log_vec, op=dist.ReduceOp.SUM)
                loss_mean = float(log_vec[0].item() / float(world))
                cf_v, ca_v = float(log_vec[3].item()), float(log_vec[4].item())
                lf_mean = float(log_vec[1].item() / max(cf_v, 1.0)) if cf_v > 0 else 0.0
                la_mean = float(log_vec[2].item() / max(ca_v, 1.0)) if ca_v > 0 else 0.0
                full_frac = float(log_vec[5].item() / float(global_batch))
                ka_full_frac = float(log_vec[6].item() / float(global_batch))
                sdrop_frac = float(log_vec[7].item() / float(global_batch))
                gn_val = float(gn_full.item())
                if (not step_skipped) and math.isfinite(loss_mean) and math.isfinite(lf_mean) and math.isfinite(la_mean):
                    last_loss_val, last_lf_val, last_la_val = loss_mean, lf_mean, la_mean

                if rank == 0:
                    def _fin(v: float, nd: int):
                        return round(v, nd) if math.isfinite(v) else None

                    elapsed_s = time.perf_counter() - t_loop0
                    sps_inst = global_batch / max(dt_s, 1e-6)
                    sps_avg = global_batch / float(np.mean(steady_step_times[-50:])) if steady_step_times else sps_inst
                    eta_h = ((total_steps - committed) * (global_batch / max(sps_avg, 1e-6))) / 3600.0
                    peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    rec = {
                        "step": committed,
                        "epoch": round(committed / float(steps_per_epoch), 4),
                        "step_skipped": step_skipped,
                        "successful_updates": successful_updates,
                        "total_steps": total_steps,
                        "loss": _fin(loss_mean, 5),
                        "loss_f": _fin(lf_mean, 5),
                        "loss_a": _fin(la_mean, 5),
                        "exact_full_frac": _fin(full_frac, 4),
                        "ka_full_frac": _fin(ka_full_frac, 4),
                        "state_drop_frac": _fin(sdrop_frac, 4),
                        "grad_norm": _fin(gn_val, 4),
                        "lr": cur_lr,
                        "step_s": round(dt_s, 3),
                        "io_wait_s": round(io_wait_s, 4),
                        "sps": round(sps_inst, 2),
                        "sps_rolling50": round(sps_avg, 2),
                        "eta_hours": round(eta_h, 2),
                        "peak_alloc_gb": round(peak_alloc_gb, 2),
                        "skipped_steps": skipped_steps,
                        "cumulative_skipped_steps": cumulative_skipped_steps,
                        "elapsed_s": round(elapsed_s, 1),
                    }
                    log_f.write(json.dumps(rec, allow_nan=False) + "\n")
                    log_f.flush()
                    wb_logger.log(
                        {
                            "train/loss": loss_mean,
                            "train/loss_f": lf_mean,
                            "train/loss_a": la_mean,
                            "train/grad_norm": gn_val,
                            "train/lr": cur_lr,
                            "train/step_s": dt_s,
                            "train/sps": sps_avg,
                            "train/peak_alloc_gb": peak_alloc_gb,
                            "train/epoch": rec["epoch"],
                        },
                        step=committed,
                    )
                    print(
                        f"  [FT STEP {committed:5d}/{total_steps} | ep={rec['epoch']:.3f}] "
                        f"loss={loss_mean:.4f} (F={lf_mean:.4f} A={la_mean:.4f} full={full_frac:.2f} kA70={ka_full_frac:.2f} sd={sdrop_frac:.2f}) | gn={gn_val:.3f} "
                        f"| lr={cur_lr:.2e} | {dt_s:.2f}s (io={io_wait_s:.4f}s) | {sps_avg:.2f} sps | ETA={eta_h:.2f}h | alloc={peak_alloc_gb:.1f}G",
                        flush=True,
                    )

            if gc_every > 0 and committed % gc_every == 0:
                gc.collect()

            need_save = (
                emergency_stop
                or is_export_step
                or (committed == stop_step)
                or (save_every > 0 and committed % save_every == 0)
            )
            if need_save:
                save_dcp_checkpoint(
                    committed, successful_updates, cumulative_skipped_steps,
                    last_loss_val, last_lf_val, last_la_val, time.perf_counter() - t_loop0,
                )
                last_saved_step = committed
                if is_export_step:
                    exp_name = export_step_to_name[committed]
                    _export_hf_291(
                        model, model.config, tokenizer, export_root / exp_name,
                        meta=_make_export_meta(committed, successful_updates, cumulative_skipped_steps),
                        namespace_contract=namespace_contract,
                        rank=rank, torch=torch, dist=dist, init_dir=init_dir, tok_dir=staged_tok_dir,
                    )
            if emergency_stop:
                if rank == 0:
                    print(f"[CALVIN-FT-SIGNAL] Saved emergency DCP at step {committed}; exiting.", flush=True)
                break
    finally:
        gc.enable()
        wb_logger.finish()
        if log_f is not None:
            log_f.close()

    if args.export_hf_at_end and final_committed not in export_step_to_name:
        _export_hf_291(
            model, model.config, tokenizer, export_root / f"step-{final_committed:08d}",
            meta=_make_export_meta(final_committed, successful_updates, cumulative_skipped_steps),
            namespace_contract=namespace_contract,
            rank=rank, torch=torch, dist=dist, init_dir=init_dir, tok_dir=staged_tok_dir,
        )

    dist.barrier()
    if rank == 0:
        mean_s = (
            float(np.mean(steady_step_times))
            if steady_step_times
            else (float(np.mean(all_step_times)) if all_step_times else 0.0)
        )
        sps = (global_batch / mean_s) if mean_s > 0.0 else 0.0
        primary_exp_dir = export_root / f"epoch-{primary_export_epoch}"
        primary_exp_ok = False
        if final_committed == total_steps and primary_exp_dir.is_dir():
            try:
                verify_ft_export(
                    primary_exp_dir,
                    expected_stats_sha=stats_info["sha256"],
                    expected_q01_eff=stats_info["q01_eff"],
                    expected_q99_eff=stats_info["q99_eff"],
                    expected_include_source_hz=include_source_hz,
                    expected_step=primary_export_epoch * steps_per_epoch,
                    expected_contract_sha=contract_sha,
                    allow_diagnostic_ckpt=False,
                    verify_weights_sha=not fast_verify_enabled(),
                )
                primary_exp_ok = True
            except Exception as exc:
                print(f"[CALVIN-FT-WARN] Primary export failed verification: {exc}", flush=True)
        exact_clean_complete = (
            final_committed == total_steps
            and successful_updates == total_steps
            and cumulative_skipped_steps == 0
            and primary_exp_ok
        )
        summary = {
            "kind": "planner_calvin_ft_run_summary",
            "namespace": D_FT_CALVIN_NAMESPACE,
            "start_step": start_step,
            "stop_step": final_committed,
            "last_saved_step": last_saved_step,
            "successful_updates": successful_updates,
            "total_steps": total_steps,
            "completed_all_epochs": final_committed == total_steps,
            "exact_all_updates_succeeded": exact_clean_complete,
            "primary_export_verified": primary_exp_ok,
            "cumulative_skipped_steps": cumulative_skipped_steps,
            "mean_step_s": round(mean_s, 4),
            "samples_per_sec": round(sps, 2),
            "peak_alloc_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 2),
            "last_loss": round(last_loss_val, 5),
            "last_loss_f": round(last_lf_val, 5),
            "last_loss_a": round(last_la_val, 5),
            "primary_export": str(primary_exp_dir),
            "contract_sha256": contract_sha,
        }
        atomic_write_json(args.output / "RUN-SUMMARY.json", summary)
        if exact_clean_complete:
            atomic_write_json(args.output / "TRAINING-COMPLETE.json", summary)
        elif final_committed == total_steps:
            atomic_write_json(args.output / "TRAINING-DEGRADED-COMPLETE.json", summary)
        print(f"[CALVIN-FT-SUMMARY] {json.dumps(summary, indent=2)}", flush=True)
        degraded_fail = (final_committed == total_steps) and (not exact_clean_complete)
    else:
        degraded_fail = False

    fail_flag = [bool(degraded_fail)]
    dist.broadcast_object_list(fail_flag, src=0)
    dist.destroy_process_group()
    if fail_flag[0]:
        raise RuntimeError("CALVIN fine-tuning finished in degraded state or failed final export verification")


if __name__ == "__main__":
    main()
