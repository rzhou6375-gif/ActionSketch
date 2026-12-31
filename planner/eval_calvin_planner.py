from __future__ import annotations

import os

for _k, _v in {
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "PYTHONHASHSEED": "0",
    "NVIDIA_TF32_OVERRIDE": "0",
    "TOKENIZERS_PARALLELISM": "false",
}.items():
    os.environ.setdefault(_k, _v)

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
import uuid

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from actionsketch.eval_utils import (
    DEFAULT_CALVIN_DATA_DIR,
    DEFAULT_CALVIN_ENV_DIR,
    DEFAULT_CALVIN_MODELS_DIR,
    DEFAULT_EGL_DISPATCH,
    DEFAULT_MAGVIT_DIR,
    DEFAULT_SEQUENCES_JSON,
    DEFAULT_TOKENIZER_DIR,
    EP_LEN,
    SubtaskPhysicsTracker,
    aggregate_physics_summary,
    canonical_sequences_sha256,
    disconnect_fresh_env,
    extract_start_contacts_s0,
    install_sigterm_exit_handler,
    load_base_calvin_helpers,
    load_calvin_sequences_json,
    load_local_magvit,
    monitor_worker_procs,
    resolve_allowed_gpu_ids,
    resolve_egl_device_id,
    apply_egl_worker_env,
    resolve_nvidia_egl_vendor_json,
    save_fail_keyframe_strip,
    terminate_worker_procs,
)
from actionsketch.calvin_dataset import DEFAULT_CALVIN_STATS_PATH

from actionsketch.ckpt_io import fast_verify_enabled
from planner.calvin_common import (
    ACTION_BINS,
    ACTION_OFFSET,
    ACTION_SLICE,
    D_FT_CALVIN_NAMESPACE,
    FUTURE_SLICE,
    MASK_ID,
    TEXT_LEN,
    VISION_BINS,
    VISUAL_OFFSET,
    atomic_write_json,
    bins_to_native_calvin16,
    format_calvin_state7_prompt,
    load_calvin_abc_stats,
    sha256_file,
    verify_ft_export,
)


MODE_SPECS = {
    "1step_direct": {"sampling_rounds": 1, "c24_mode": False, "refresh_interval": 1, "actual_forward_count": 1, "init_temp": 0.0},
    "2step_direct": {"sampling_rounds": 2, "c24_mode": False, "refresh_interval": 1, "actual_forward_count": 2, "init_temp": 0.0},
    "2step_F50_then_A": {"sampling_rounds": 2, "c24_mode": False, "refresh_interval": 1, "actual_forward_count": 2, "init_temp": 0.0, "f50_then_a": True},
    "4step_direct": {"sampling_rounds": 4, "c24_mode": False, "refresh_interval": 1, "actual_forward_count": 4, "init_temp": 0.0},
    "4step_gumbel_T1": {"sampling_rounds": 4, "c24_mode": False, "refresh_interval": 1, "actual_forward_count": 4, "init_temp": 1.0},
    "c24_4fwd24round": {"sampling_rounds": 24, "c24_mode": True, "refresh_interval": 6, "actual_forward_count": 4, "init_temp": 0.0},
    "c24_argmax_gumbel_T1": {"sampling_rounds": 24, "c24_mode": True, "refresh_interval": 6, "actual_forward_count": 4, "init_temp": 1.0},
}


def exact_k_remask_unknowns(unk_mask, probs, mask_len: int, temp: float, gen, torch):
    bsz, seq_len = probs.shape
    out = torch.zeros((bsz, seq_len), dtype=torch.bool, device=probs.device)
    if mask_len <= 0:
        return out
    for b in range(bsz):
        unk_idx = torch.nonzero(unk_mask[b], as_tuple=False).squeeze(-1)
        unk_n = int(unk_idx.numel())
        k = min(int(mask_len), unk_n)
        if k <= 0:
            continue
        p_unk = probs[b, unk_idx]
        if temp <= 0.0:
            scores = p_unk
        else:
            log_p = torch.log(p_unk.clamp(min=1e-20))
            u = torch.zeros_like(p_unk).uniform_(0.0, 1.0, generator=gen)
            gumbel = -torch.log((-torch.log(u.clamp(min=1e-20))).clamp(min=1e-20))
            scores = log_p + temp * gumbel
        order = torch.argsort(scores, dim=-1, descending=False, stable=True)
        chosen = unk_idx[order[:k]]
        out[b, chosen] = True
    return out & unk_mask


def verify_eval_checkpoint(
    ckpt_dir: Path,
    *,
    stats_info: dict,
    include_source_hz: bool,
    allow_diagnostic_ckpt: bool,
    verify_weights_sha: bool,
    expected_weights_sha: str | None = None,
) -> dict:
    return verify_ft_export(
        ckpt_dir,
        expected_stats_sha=stats_info["sha256"],
        expected_q01_eff=stats_info["q01_eff"],
        expected_q99_eff=stats_info["q99_eff"],
        expected_include_source_hz=include_source_hz,
        allow_diagnostic_ckpt=allow_diagnostic_ckpt,
        verify_weights_sha=verify_weights_sha,
        expected_weights_sha=expected_weights_sha,
    )


def _run_worker_clean(args):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    from planner.prompt_budget import bind_runtime_prompt_tokenizer
    from mmadavla.models.mmadavla import MMaDAVLAConfig, MMaDAVLAModelLM
    from mmadavla.models.llada import RotaryEmbedding
    from mmadavla.utils.prompt import Prompting
    from mmadavla.data.utils import image_transform
    from mmadavla.image_layout import merge_multiview_rgb

    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError(
            f"Strict deterministic eval requires CUBLAS_WORKSPACE_CONFIG in (':4096:8', ':16:8'), got {os.environ.get('CUBLAS_WORKSPACE_CONFIG')!r}"
        )
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    device = torch.device("cuda:0")
    base_seed = int(args.seed)
    random.seed(base_seed)
    np.random.seed(base_seed % (2**32))
    torch.manual_seed(base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base_seed)

    base = load_base_calvin_helpers(
        calvin_env_dir=args.calvin_env_dir,
        calvin_models_dir=args.calvin_models_dir,
        calvin_data_dir=args.calvin_data_dir,
    )
    sequences = load_calvin_sequences_json(args.sequences_json)
    stats_info = load_calvin_abc_stats(args.action_stats)
    q01_eff, q99_eff = stats_info["q01_eff"], stats_info["q99_eff"]
    include_source_hz = not args.no_source_hz

    ckpt_info = verify_eval_checkpoint(
        args.checkpoint,
        stats_info=stats_info,
        include_source_hz=include_source_hz,
        allow_diagnostic_ckpt=args.allow_diagnostic_ckpt,
        verify_weights_sha=False,
        expected_weights_sha=args.expected_weights_sha,
    )

    vision_vq = load_local_magvit(device, magvit_dir=args.magvit_dir)

    from actionsketch.ckpt_io import stage_ckpt_for_load

    ckpt_path = stage_ckpt_for_load(Path(args.checkpoint).resolve(strict=True))
    tok_path = stage_ckpt_for_load(Path(args.tokenizer_dir).resolve(strict=True))
    tokenizer = AutoTokenizer.from_pretrained(str(tok_path), local_files_only=True, trust_remote_code=False)
    budget_tok = bind_runtime_prompt_tokenizer(tokenizer, frozen_dir=str(tok_path))

    cfg = MMaDAVLAConfig.from_pretrained(str(ckpt_path), local_files_only=True)
    model, loading = MMaDAVLAModelLM.from_pretrained(
        str(ckpt_path), config=cfg, torch_dtype=torch.bfloat16, local_files_only=True, output_loading_info=True
    )
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Checkpoint load mismatch: {loading}")
    model = model.to(device).eval().requires_grad_(False)

    for m in model.modules():
        if isinstance(m, RotaryEmbedding):
            sin, cos = m.get_rotary_embedding(m.config.max_sequence_length, device)
            m.register_buffer("_fsin", sin.contiguous(), persistent=False)
            m.register_buffer("_fcos", cos.contiguous(), persistent=False)

            def _fast_rope(self_r, q, k, q_index=None):
                if q_index is not None or q.shape[-2] != k.shape[-2]:
                    raise RuntimeError(f"_fast_rope requires full-sequence q_index=None & q_len==k_len; got q={q.shape}, k={k.shape}")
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

    prompt = Prompting(
        tokenizer, TEXT_LEN, MASK_ID, VISION_BINS, ACTION_BINS,
        attention_policy="full", boundary_supervision=False,
        action_offset=ACTION_OFFSET, physical_vocab=int(cfg.vocab_size),
    )

    w_out = model.model.transformer.ff_out.weight
    w_f = w_out.narrow(0, VISUAL_OFFSET, VISION_BINS).contiguous()
    w_a = w_out.narrow(0, ACTION_OFFSET, ACTION_BINS).contiguous()

    spec = MODE_SPECS[args.decode_mode]
    total_rounds = int(spec["sampling_rounds"])
    c24_mode = bool(spec["c24_mode"])
    refresh_interval = int(spec["refresh_interval"])
    init_temp = float(spec["init_temp"])

    if args.gripper_decode_rule == "p64_ge_0p5" and args.decode_mode != "1step_direct":
        raise ValueError("--gripper-decode-rule p64_ge_0p5 is only valid with --decode-mode 1step_direct")

    from actionsketch.schema import decode_b1_from_action_logits_fp64

    active_chain_ref = [-1]

    @torch.inference_mode()
    def predict(obs, instruction, seed_val):
        rgb_static = np.asarray(obs["rgb_obs"]["rgb_static"])
        rgb_gripper = np.asarray(obs["rgb_obs"]["rgb_gripper"])
        robot_obs = np.asarray(obs["robot_obs"], dtype=np.float64)
        task_text = format_calvin_state7_prompt(
            instruction, robot_obs, budget_tok, include_source_hz=include_source_hz
        ).text
        merged = merge_multiview_rgb(third_rgb=rgb_static, gripper_rgb=rgb_gripper)
        pix = image_transform(merged).unsqueeze(0).to(device=device, dtype=torch.float32)
        with torch.autocast("cuda", enabled=False):
            cur_codes = vision_vq.get_code(pix) + VISUAL_OFFSET

        fut = torch.full((1, 256), MASK_ID, dtype=torch.long, device=device)
        act = torch.full((1, 70), MASK_ID, dtype=torch.long, device=device)
        input_ids, _ = prompt([task_text], cur_codes, fut, act)

        act_local = torch.full((1, 70), MASK_ID, dtype=torch.long, device=device)
        fut_local = torch.full((1, 256), MASK_ID, dtype=torch.long, device=device)
        last_lf, last_la = None, None
        gen = None
        if init_temp > 0.0:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed_val))

        for step in range(total_rounds):
            if (not c24_mode) or (step % refresh_interval == 0):
                llada = model.model
                x = llada.transformer.wte(input_ids)
                if llada.config.input_emb_norm:
                    x = x * (llada.config.d_model ** 0.5)
                for blk in llada.transformer.blocks:
                    x, _ = blk(x, attention_bias=None, layer_past=None, use_cache=False)
                x = llada.transformer.ln_f(x)
                last_lf = F.linear(x[:, FUTURE_SLICE[0] : FUTURE_SLICE[1], :], w_f)
                last_la = F.linear(x[:, ACTION_SLICE[0] : ACTION_SLICE[1], :], w_a)
                if (not torch.isfinite(last_la).all()) or (not torch.isfinite(last_lf).all()):
                    raise FloatingPointError(
                        f"NUMERICAL_FAILURE: non-finite logits at chain={active_chain_ref[0]}, round={step}, "
                        f"ckpt={ckpt_info['model_safetensors_sha256']}"
                    )

            la_f32 = last_la.float()
            lf_f32 = last_lf.float()
            a_probs = la_f32.softmax(dim=-1)
            f_probs = lf_f32.softmax(dim=-1)
            a_unk = act_local == MASK_ID
            f_unk = fut_local == MASK_ID
            a_pred = torch.where(a_unk, la_f32.argmax(dim=-1), act_local)
            f_pred = torch.where(f_unk, lf_f32.argmax(dim=-1), fut_local)

            if step == total_rounds - 1:
                act_local = a_pred
                fut_local = f_pred
                break

            if bool(spec.get("f50_then_a", False)):
                f_conf_only = f_probs.gather(-1, f_pred.unsqueeze(-1)).squeeze(-1)
                f_remask = exact_k_remask_unknowns(f_unk, f_conf_only, 128, 0.0, None, torch)
                fut_local = torch.where(f_remask, MASK_ID, f_pred)
                input_ids[:, FUTURE_SLICE[0] : FUTURE_SLICE[1]] = torch.where(f_remask, MASK_ID, f_pred + VISUAL_OFFSET)
                continue

            ratio = float(step + 1) / float(total_rounds)
            mask_ratio = math.cos(ratio * math.pi * 0.5)
            a_conf = a_probs.gather(-1, a_pred.unsqueeze(-1)).squeeze(-1)
            f_conf = f_probs.gather(-1, f_pred.unsqueeze(-1)).squeeze(-1)

            a_unk_n = int(a_unk.sum().item())
            f_unk_n = int(f_unk.sum().item())
            a_k = max(1, min(int(math.floor(70 * mask_ratio)), a_unk_n - 1)) if a_unk_n > 1 else 0
            f_k = max(1, min(int(math.floor(256 * mask_ratio)), f_unk_n - 1)) if f_unk_n > 1 else 0
            temp = float(init_temp) * (1.0 - ratio)
            a_remask = exact_k_remask_unknowns(a_unk, a_conf, a_k, temp, gen, torch)
            f_remask = exact_k_remask_unknowns(f_unk, f_conf, f_k, temp, gen, torch)

            act_local = torch.where(a_remask, MASK_ID, a_pred)
            fut_local = torch.where(f_remask, MASK_ID, f_pred)
            input_ids[:, ACTION_SLICE[0] : ACTION_SLICE[1]] = torch.where(a_remask, MASK_ID, a_pred + ACTION_OFFSET)
            input_ids[:, FUTURE_SLICE[0] : FUTURE_SLICE[1]] = torch.where(f_remask, MASK_ID, f_pred + VISUAL_OFFSET)

        bins_np = act_local[0].cpu().numpy().reshape(10, 7)
        actions_out = bins_to_native_calvin16(bins_np, q01_eff, q99_eff)
        if args.gripper_decode_rule == "p64_ge_0p5":
            _, g_hard_10, _ = decode_b1_from_action_logits_fp64(last_la)
            actions_out[:, 6] = g_hard_10[0].detach().cpu().numpy().astype(np.float64)
        return actions_out

    from actionsketch.schema import derive_chunk_stream_seeds_v8

    env, oracle, annotations = base.make_environment()
    seq_sha = canonical_sequences_sha256(sequences[: args.num_chains])
    chain_ids = list(range(args.worker_id, args.num_chains, args.num_workers))
    records = []
    call_lat_ms = []
    base_seed = int(getattr(args, "seed", 509))
    t0 = time.perf_counter()
    rec_phys = bool(args.record_physics)
    save_kfs = bool(args.save_fail_keyframes)
    try:
        for idx in chain_ids:
            active_chain_ref[0] = idx
            if not (rec_phys or save_kfs):
                def _timed_predict(o, ins, sv):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    tc0 = time.perf_counter()
                    out_a = predict(o, ins, sv)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    call_lat_ms.append((time.perf_counter() - tc0) * 1000.0)
                    return out_a
                rec = base.evaluate_chain(env, oracle, annotations, sequences[idx], idx, _timed_predict, base_seed=base_seed)
            else:
                seq = sequences[idx]
                robot, scene = base.initial_observation(seq["initial_state"])
                obs = env.reset(robot_obs=robot, scene_obs=scene)
                completed = 0
                inference_calls = 0
                task_results = []
                for si, task_name in enumerate(seq["tasks"]):
                    instr = str(annotations[task_name][0])
                    start_info = env.get_info()
                    start_contacts_s0 = extract_start_contacts_s0(start_info) if rec_phys else None
                    tracker = SubtaskPhysicsTracker(env, start_info) if rec_phys else None
                    kf_s0 = (
                        (
                            np.asarray(obs["rgb_obs"]["rgb_static"], dtype=np.uint8).copy(),
                            np.asarray(obs["rgb_obs"]["rgb_gripper"], dtype=np.uint8).copy(),
                        )
                        if save_kfs
                        else None
                    )
                    kf_mid = None
                    kf_mid_step = -1
                    solved = False
                    steps = 0
                    cur_actions = None
                    while steps < EP_LEN:
                        p_in_chunk = steps % 10
                        if p_in_chunk == 0:
                            seed_val = int(derive_chunk_stream_seeds_v8(base_seed, int(idx), int(si), int(steps))[0])
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            tc0 = time.perf_counter()
                            cur_actions = np.asarray(predict(obs, instr, seed_val), dtype=np.float64)
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            call_lat_ms.append((time.perf_counter() - tc0) * 1000.0)
                            if cur_actions.ndim != 2 or cur_actions.shape[0] < 10 or cur_actions.shape[1] != 7:
                                raise ValueError(f"Expected action chunk (>= 10, 7), got {cur_actions.shape}")
                            inference_calls += 1
                        assert cur_actions is not None
                        act_phys = cur_actions[p_in_chunk]
                        obs, _, _, current_info = env.step(act_phys.copy())
                        steps += 1
                        if save_kfs and steps == (EP_LEN // 2):
                            kf_mid = (
                                np.asarray(obs["rgb_obs"]["rgb_static"], dtype=np.uint8).copy(),
                                np.asarray(obs["rgb_obs"]["rgb_gripper"], dtype=np.uint8).copy(),
                            )
                            kf_mid_step = steps
                        solved = bool(oracle.get_task_info_for_set(start_info, current_info, {task_name}))
                        if tracker is not None:
                            tracker.on_step(steps, act_phys, current_info, force_trace=(solved or steps == EP_LEN))
                        if solved:
                            break
                    tr_rec = {"subtask_idx": si, "task_name": task_name, "success": solved, "steps": steps}
                    if start_contacts_s0 is not None:
                        tr_rec["start_contacts_s0"] = start_contacts_s0
                    if tracker is not None:
                        tr_rec["physics"] = tracker.summarize(solved=solved)
                    if (not solved) and save_kfs and kf_s0 is not None:
                        kf_end = (
                            np.asarray(obs["rgb_obs"]["rgb_static"], dtype=np.uint8).copy(),
                            np.asarray(obs["rgb_obs"]["rgb_gripper"], dtype=np.uint8).copy(),
                        )
                        strip_frames = [(f"c{idx} s=0", kf_s0[0], kf_s0[1])]
                        if kf_mid is not None:
                            strip_frames.append((f"s={kf_mid_step}", kf_mid[0], kf_mid[1]))
                        strip_frames.append((f"END s={steps}", kf_end[0], kf_end[1]))
                        tr_rec["fail_keyframe_jpg"] = save_fail_keyframe_strip(
                            Path(args.output), args.run_id, idx, si, task_name, strip_frames
                        )
                    task_results.append(tr_rec)
                    if solved:
                        completed += 1
                    else:
                        break
                rec = {
                    "chain_index": int(idx),
                    "completed": int(completed),
                    "inference_calls": int(inference_calls),
                    "tasks": list(seq["tasks"]),
                    "task_results": task_results,
                }
            records.append(rec)
            print(
                f"  [PLANNER-EVAL w{args.worker_id} {args.decode_mode}] chain {idx:4d}: completed={rec['completed']}/5 calls={rec['inference_calls']}",
                flush=True,
            )
        out_path = Path(args.output) / f"run_{args.run_id}_worker_{args.worker_id}.json"
        atomic_write_json(
            out_path,
            {
                "run_id": args.run_id,
                "worker": args.worker_id,
                "sequences_sha256": seq_sha,
                "checkpoint": ckpt_info["checkpoint"],
                "config_sha256": ckpt_info["config_sha256"],
                "model_safetensors_sha256": ckpt_info["model_safetensors_sha256"],
                "decode_mode": args.decode_mode,
                "grip_hard_decode": str(args.gripper_decode_rule),
                "assigned_chain_ids": chain_ids,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "call_lat_ms": call_lat_ms,
                "chains": records,
                "records": records,
            },
        )
    finally:
        disconnect_fresh_env(env)
        del env


def run_coordinator(args):
    sequences_path = Path(args.sequences_json).resolve(strict=True)
    sequences = load_calvin_sequences_json(sequences_path)
    if not (1 <= int(args.num_chains) <= len(sequences)):
        raise ValueError(f"num_chains must be in [1, {len(sequences)}], got {args.num_chains}")
    if int(args.num_workers) < 1:
        raise ValueError(f"num_workers must be >= 1, got {args.num_workers}")
    expected_seq_sha = canonical_sequences_sha256(sequences[: int(args.num_chains)])

    stats_info = load_calvin_abc_stats(args.action_stats)
    include_source_hz = not args.no_source_hz
    ckpt_info = verify_eval_checkpoint(
        args.checkpoint,
        stats_info=stats_info,
        include_source_hz=include_source_hz,
        allow_diagnostic_ckpt=args.allow_diagnostic_ckpt,
        verify_weights_sha=args.allow_diagnostic_ckpt or not fast_verify_enabled(),
    )

    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "SIM_SUMMARY.json"
    if summary_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing eval summary {summary_path}; use a fresh --output dir!")

    allowed_gpus = resolve_allowed_gpu_ids()
    num_workers = max(1, min(int(args.num_workers), int(args.num_chains), len(allowed_gpus)))
    install_sigterm_exit_handler()
    run_id = uuid.uuid4().hex[:12]
    procs = []
    t0 = time.perf_counter()
    try:
        for w in range(num_workers):
            gpu_id = str(allowed_gpus[w])
            egl_id = resolve_egl_device_id(gpu_id, w)
            env = os.environ.copy()
            env.pop("DISPLAY", None)
            env.pop("WAYLAND_DISPLAY", None)
            env.update(
                CUDA_VISIBLE_DEVICES=gpu_id,
                CUDA_DEVICE_ORDER="PCI_BUS_ID",
                LD_LIBRARY_PATH=(str(args.egl_dispatch_dir) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")) if args.egl_dispatch_dir else env.get("LD_LIBRARY_PATH", ""),
                PYTHONDONTWRITEBYTECODE="1",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
                CUBLAS_WORKSPACE_CONFIG=":4096:8",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                PYTHONHASHSEED="0",
                NVIDIA_TF32_OVERRIDE="0",
            )
            apply_egl_worker_env(env, str(egl_id))
            cmd = [
                sys.executable, "-Bu", str(Path(__file__).resolve()),
                "--worker", "--worker-id", str(w), "--num-workers", str(num_workers),
                "--num-chains", str(args.num_chains),
                "--seed", str(int(args.seed)),
                "--run-id", run_id,
                "--checkpoint", ckpt_info["checkpoint"],
                "--decode-mode", args.decode_mode,
                "--gripper-decode-rule", str(args.gripper_decode_rule),
                "--output", str(args.output),
                "--sequences-json", str(args.sequences_json),
                "--action-stats", str(args.action_stats),
                "--magvit-dir", str(args.magvit_dir),
                "--tokenizer-dir", str(args.tokenizer_dir),
                "--calvin-env-dir", str(args.calvin_env_dir),
                "--calvin-models-dir", str(args.calvin_models_dir),
                "--calvin-data-dir", str(args.calvin_data_dir),
            ]
            if args.no_source_hz:
                cmd.append("--no-source-hz")
            if args.allow_diagnostic_ckpt:
                cmd.append("--allow-diagnostic-ckpt")
            if not args.record_physics:
                cmd.append("--no-record-physics")
            if not args.save_fail_keyframes:
                cmd.append("--no-save-fail-keyframes")
            if ckpt_info["model_safetensors_sha256"] is not None:
                cmd.extend(["--expected-weights-sha", ckpt_info["model_safetensors_sha256"]])
            log_f = (args.output / f"run_{run_id}_worker_{w}.log").open("w")
            procs.append(
                (
                    w,
                    subprocess.Popen(
                        cmd,
                        env=env,
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                    ),
                    log_f,
                )
            )

        failed = monitor_worker_procs(procs)
    finally:
        terminate_worker_procs(procs)
    if failed:
        raise RuntimeError(f"CALVIN sim eval workers failed: {failed}")

    all_recs = []
    seen_chains = []
    all_lat_ms = []
    for w in range(num_workers):
        doc = json.loads((args.output / f"run_{run_id}_worker_{w}.json").read_text(encoding="utf-8"))
        if (
            doc.get("run_id") != run_id
            or doc.get("sequences_sha256") != expected_seq_sha
            or doc.get("decode_mode") != args.decode_mode
            or doc.get("grip_hard_decode") != str(args.gripper_decode_rule)
            or doc.get("config_sha256") != ckpt_info["config_sha256"]
            or doc.get("model_safetensors_sha256") != ckpt_info["model_safetensors_sha256"]
        ):
            raise ValueError(f"Worker {w} identity mismatch against coordinator run_id={run_id}!")
        expected_w_chains = list(range(w, args.num_chains, num_workers))
        actual_w_chains = [int(r["chain_index"]) for r in doc["records"]]
        if actual_w_chains != expected_w_chains:
            raise ValueError(f"Worker {w} chain IDs {actual_w_chains[:5]} != expected {expected_w_chains[:5]}")
        all_lat_ms.extend(float(x) for x in (doc.get("call_lat_ms") or []))
        for r in doc["records"]:
            c_val = int(r["completed"])
            if not (0 <= c_val <= 5):
                raise ValueError(f"Invalid completed count {c_val} for chain {r['chain_index']}")
            seen_chains.append(int(r["chain_index"]))
            all_recs.append(r)

    if sorted(seen_chains) != list(range(args.num_chains)):
        raise ValueError("Aggregated chain IDs failed exact [0..N-1] bijection check!")
    all_recs.sort(key=lambda r: int(r["chain_index"]))

    completed = [int(r["completed"]) for r in all_recs]
    calls = [int(r["inference_calls"]) for r in all_recs]
    sr = {f"task_{k}": round(sum(c >= k for c in completed) / len(completed), 4) for k in range(1, 6)}
    spec = MODE_SPECS[args.decode_mode]
    summary = {
        "run_id": run_id,
        "checkpoint": ckpt_info["checkpoint"],
        "config_sha256": ckpt_info["config_sha256"],
        "model_safetensors_sha256": ckpt_info["model_safetensors_sha256"],
        "namespace": ckpt_info["namespace"],
        "export_meta": ckpt_info["export_meta"],
        "sequences_sha256": expected_seq_sha,
        "decode_mode": args.decode_mode,
        "grip_hard_decode": str(args.gripper_decode_rule),
        "sampler_protocol": {
            "sampling_rounds": spec["sampling_rounds"],
            "actual_forward_count": spec["actual_forward_count"],
            "refresh_interval": spec["refresh_interval"],
            "c24_mode": bool(spec["c24_mode"]),
            "f50_then_a": bool(spec.get("f50_then_a", False)),
            "init_temp": spec["init_temp"],
            "linear_temp_decay": bool(spec["init_temp"] > 0.0),
            "exact_k_remask": True,
        },
        "include_source_hz": include_source_hz,
        "native_rmsnorm_parity": True,
        "allow_tf32": False,
        "seed": int(args.seed),
        "seed_derivation_version": "bijective63_v2",
        "num_chains": int(args.num_chains),
        "avg_len": round(float(np.mean(completed)), 4),
        "total_completed": int(sum(completed)),
        "success_rates": sr,
        "total_calls": int(sum(calls)),
        "latency_ms": (
            {
                "count": int(len(all_lat_ms)),
                "p50": round(float(np.percentile(all_lat_ms, 50)), 2),
                "p95": round(float(np.percentile(all_lat_ms, 95)), 2),
                "mean": round(float(np.mean(all_lat_ms)), 2),
            }
            if all_lat_ms
            else {"count": 0, "p50": 0.0, "p95": 0.0, "mean": 0.0}
        ),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    if args.record_physics:
        summary["physics_summary"] = aggregate_physics_summary(all_recs)
    atomic_write_json(summary_path, summary)
    print(
        f"[PLANNER-EVAL DONE] {args.decode_mode} (fwd={spec['actual_forward_count']}, rounds={spec['sampling_rounds']}) "
        f"avg_len={summary['avg_len']:.4f} | SR={sr} | wall={summary['wall_s']}s",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--decode-mode", choices=tuple(MODE_SPECS.keys()), default="1step_direct")
    p.add_argument("--gripper-decode-rule", choices=("argmax_ge8", "p64_ge_0p5"), default="argmax_ge8")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-chains", type=int, default=1000)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=509)
    p.add_argument("--no-source-hz", action="store_true", default=False)
    p.add_argument("--allow-diagnostic-ckpt", action="store_true", default=False)
    p.add_argument("--record-physics", action="store_true", default=True)
    p.add_argument("--no-record-physics", dest="record_physics", action="store_false")
    p.add_argument("--save-fail-keyframes", action="store_true", default=True)
    p.add_argument("--no-save-fail-keyframes", dest="save_fail_keyframes", action="store_false")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--run-id", type=str, default="local")
    p.add_argument("--expected-weights-sha", type=str, default=None)
    p.add_argument("--sequences-json", type=Path, default=DEFAULT_SEQUENCES_JSON)
    p.add_argument("--action-stats", type=Path, default=DEFAULT_CALVIN_STATS_PATH)
    p.add_argument("--magvit-dir", type=Path, default=DEFAULT_MAGVIT_DIR)
    p.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    p.add_argument("--calvin-env-dir", type=Path, default=DEFAULT_CALVIN_ENV_DIR)
    p.add_argument("--calvin-models-dir", type=Path, default=DEFAULT_CALVIN_MODELS_DIR)
    p.add_argument("--calvin-data-dir", type=Path, default=DEFAULT_CALVIN_DATA_DIR)
    p.add_argument("--egl-dispatch-dir", type=str, default=DEFAULT_EGL_DISPATCH)
    args = p.parse_args()
    if args.worker:
        _run_worker_clean(args)
    else:
        run_coordinator(args)


if __name__ == "__main__":
    main()
