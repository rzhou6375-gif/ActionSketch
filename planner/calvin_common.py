from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
from typing import Any, Dict, Sequence, Tuple, Union
import uuid

import numpy as np

from as_shared_guard import sync_fd

VISUAL_OFFSET = 126349
VISION_BINS = 8192
ACTION_OFFSET = 134541
ACTION_BINS = 16
PHYSICAL_VOCAB = 134656
MASK_ID = 126336
BOS_ID = 126080
EOS_ID = 126081
IPAD_ID = 126093
TEXT_LEN = 128
BODY_TOKENS = 126
FUTURE_SLICE = (388, 644)
ACTION_SLICE = (646, 716)

CALVIN_ABC_STATS_SHA256 = "0b26e68f2f521a4e237301531b0a76df4944515a568e85314a1bb84ba0f894a2"
CALVIN_ABC_Q01_EFF_REF = (
    -0.70320000007032,
    -0.56360000005636,
    -0.43920000004392,
    -0.42920000004292,
    -0.45680000004568,
    -1.0000000001,
    -1.0,
)
CALVIN_ABC_Q99_EFF_REF = (
    0.6784000000678398,
    0.5532000000553199,
    0.5648000000564799,
    0.4224000000422399,
    0.42440000004243994,
    0.9996000000999599,
    1.0,
)
CALVIN_SOURCE_NAME = "CALVIN_ABC"
CALVIN_CONTEXT_TEXT = "CALVIN 30Hz"
D_FT_CALVIN_NAMESPACE = "D_ft_calvin_v1"
ACCEPTED_FT_NAMESPACE_SHAS = (
    hashlib.sha256(D_FT_CALVIN_NAMESPACE.encode("utf-8")).hexdigest(),
    "85920de76795d2063feaccc0442ac4946fc66d3c2c1943d2d89dfa4b6c01ba1b",
)
PROMPT_POLICY = "state7_str_float64_prompt_budget_CALVIN_30Hz_v1"
ACTION_NORM_SCOPE = "CALVIN_ABC_native_q01_q99_dims0_5_dim6_binary_passthrough_v1"
CACHE_KIND = "calvin_abc_16bin_state7_budgeted_mmap_cache_v5_dual_prompt"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fsync_dir(path: Path) -> None:
    if os.name == "nt":
        return
    fd = os.open(str(path), os.O_RDONLY)
    try:
        sync_fd(fd, readonly=True)
    finally:
        os.close(fd)


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tmp.open("w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        sync_fd(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def atomic_dir_publish(tmp_dir: Path, final_dir: Path) -> None:
    old_dir = None
    if final_dir.exists():
        old_dir = final_dir.parent / f".old-{final_dir.name}-{uuid.uuid4().hex}"
        os.replace(final_dir, old_dir)
    try:
        os.replace(tmp_dir, final_dir)
        fsync_dir(final_dir.parent)
    except BaseException:
        if old_dir is not None and old_dir.exists() and not final_dir.exists():
            os.replace(old_dir, final_dir)
        raise
    if old_dir is not None and old_dir.exists():
        shutil.rmtree(old_dir, ignore_errors=True)


def load_calvin_abc_stats(stats_path: Path) -> Dict[str, Any]:
    p = Path(stats_path).resolve(strict=True)
    actual_sha = sha256_file(p)
    doc = json.loads(p.read_text(encoding="utf-8"))
    n_win = int(doc.get("windows", -1))
    if n_win < 900000:
        raise ValueError(
            f"Unexpected CALVIN_ABC.json header: windows={doc.get('windows')}"
        )

    q01_raw = np.asarray(doc["q01"], dtype=np.float64)
    q99_raw = np.asarray(doc["q99"], dtype=np.float64)
    if q01_raw.shape != (7,) or q99_raw.shape != (7,):
        raise ValueError(f"Expected 7-dim q01/q99, got {q01_raw.shape} / {q99_raw.shape}")
    if (not np.isfinite(q01_raw).all()) or (not np.isfinite(q99_raw).all()) or bool(((q99_raw - q01_raw) <= 1e-8).any()):
        raise ValueError("Invalid non-finite or non-increasing q01/q99 in CALVIN_ABC.json")

    q01_eff = q01_raw.copy()
    q99_eff = q99_raw.copy()
    q01_eff[6] = -1.0
    q99_eff[6] = +1.0
    ref_q01 = np.asarray(CALVIN_ABC_Q01_EFF_REF, dtype=np.float64)
    ref_q99 = np.asarray(CALVIN_ABC_Q99_EFF_REF, dtype=np.float64)
    if float(np.max(np.abs(q01_eff[:6] - ref_q01[:6]))) > 1e-6 or float(np.max(np.abs(q99_eff[:6] - ref_q99[:6]))) > 1e-6:
        raise ValueError(
            f"CALVIN_ABC.json q01/q99 diverged from expected CALVIN ABC quantiles: {q01_eff[:6]} / {q99_eff[:6]}"
        )
    return {
        "path": str(p),
        "sha256": actual_sha,
        "windows": n_win,
        "q01_raw": q01_raw,
        "q99_raw": q99_raw,
        "q01_eff": q01_eff,
        "q99_eff": q99_eff,
        "passthrough_axes": [6],
    }


def bins_to_native_calvin16(bin_ids: np.ndarray, q01_eff: np.ndarray, q99_eff: np.ndarray) -> np.ndarray:
    b = np.asarray(bin_ids, dtype=np.int64)
    if b.shape[-1] != 7 or int(b.min()) < 0 or int(b.max()) > 15:
        raise ValueError(f"Invalid CALVIN 16-bin array: shape={b.shape}, range=[{b.min()}, {b.max()}]")
    q01 = np.asarray(q01_eff, dtype=np.float64)
    q99 = np.asarray(q99_eff, dtype=np.float64)
    if not (q01[6] == -1.0 and q99[6] == 1.0):
        raise ValueError(f"Expected dim-6 passthrough bounds [-1.0, +1.0], got [{q01[6]}, {q99[6]}]")

    centers = -1.0 + (2.0 * b.astype(np.float64) + 1.0) / 16.0
    span = np.where((q99 - q01) > 1e-8, q99 - q01, 1.0)
    vals = 0.5 * (centers + 1.0) * span + q01
    vals[..., :6] = np.clip(vals[..., :6], -1.0, 1.0)
    vals[..., 6] = np.where(vals[..., 6] >= 0.0, 1.0, -1.0)
    if not np.isfinite(vals).all():
        raise FloatingPointError("Non-finite value produced during CALVIN 16-bin action decoding!")
    return np.ascontiguousarray(vals, dtype=np.float64)


def extract_state7_str(
    robot_obs_or_str: Union[str, Sequence[float], np.ndarray],
    *,
    require_canonical_str: bool = True,
) -> str:
    if isinstance(robot_obs_or_str, str):
        parts = robot_obs_or_str.strip().split()
        if len(parts) < 7:
            raise ValueError(f"Expected >= 7 state tokens, got {len(parts)}")
        vals7 = parts[:7]
        canonical = []
        for w in vals7:
            v = float(w)
            if not math.isfinite(v):
                raise ValueError(f"Non-finite CALVIN state token: {w!r}")
            cw = str(v)
            if require_canonical_str and w != cw:
                raise ValueError(
                    f"Non-canonical float string in CALVIN state7 ({w!r} != {cw!r}); "
                    "string and float64 eval paths would diverge!"
                )
            canonical.append(cw)
        return " ".join(canonical)
    arr = np.asarray(robot_obs_or_str, dtype=np.float64).reshape(-1)
    if arr.shape[0] < 7 or not np.isfinite(arr[:7]).all():
        raise ValueError(f"Expected >= 7 finite float64 CALVIN state values, got shape={arr.shape}")
    return " ".join(str(float(x)) for x in arr[:7])


def format_calvin_state7_prompt(
    task_inst: str,
    robot_obs_or_str: Union[str, Sequence[float], np.ndarray],
    budget_tok,
    *,
    include_source_hz: bool = True,
):
    from planner.prompt_budget import render_budgeted_prompt

    if not isinstance(task_inst, str) or not task_inst.strip() or "\x00" in task_inst:
        raise ValueError(f"Invalid CALVIN task instruction: {task_inst!r}")
    state7_text = extract_state7_str(robot_obs_or_str, require_canonical_str=True)
    ctx = CALVIN_CONTEXT_TEXT if include_source_hz else ""
    res = render_budgeted_prompt(
        task_inst,
        state7_text,
        source=CALVIN_SOURCE_NAME,
        context_text=ctx,
        tokenizer=budget_tok,
    )
    if res.body_tokens > BODY_TOKENS:
        raise ValueError(f"Budgeted CALVIN prompt exceeded {BODY_TOKENS} body tokens: {res.body_tokens}")
    return res


def format_calvin_state_free_prompt(
    task_inst: str,
    budget_tok,
    *,
    include_source_hz: bool = True,
) -> str:
    from planner.prompt_budget import render_state_free_prompt

    if not isinstance(task_inst, str) or not task_inst.strip() or "\x00" in task_inst:
        raise ValueError(f"Invalid CALVIN task instruction: {task_inst!r}")
    ctx = CALVIN_CONTEXT_TEXT if include_source_hz else ""
    return render_state_free_prompt(
        task_inst,
        source=CALVIN_SOURCE_NAME,
        context_text=ctx,
        tokenizer=budget_tok,
    )


def pack_prompt_ids(raw_body_ids: Sequence[int], text_len: int = TEXT_LEN) -> np.ndarray:
    if len(raw_body_ids) > text_len - 2:
        raise ValueError(
            f"Silent truncation forbidden: got {len(raw_body_ids)} body tokens > {text_len - 2}"
        )
    seq = [BOS_ID] + list(raw_body_ids) + [EOS_ID]
    arr = np.full((text_len,), IPAD_ID, dtype=np.int32)
    arr[text_len - len(seq) :] = np.asarray(seq, dtype=np.int32)
    return arr


def validate_calvin_cache(
    cache_dir: Path,
    *,
    expected_manifest_sha: str,
    expected_stats_sha: str,
    expected_include_source_hz: bool,
    expected_common_sha: str | None = None,
    expected_prompt_budget_sha: str | None = None,
    require_shard_sha_verified: bool = True,
    verify_npy_sha: bool = True,
) -> Tuple[Dict[str, Any], str]:
    from actionsketch.ckpt_io import is_sha256_digest

    cdir = Path(cache_dir).resolve(strict=True)
    receipt_path = cdir / "CACHE-COMPLETED.json"
    if not receipt_path.is_file():
        raise FileNotFoundError(f"Missing cache receipt: {receipt_path}")
    receipt_sha = sha256_file(receipt_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

    if receipt.get("kind") != CACHE_KIND:
        raise ValueError(f"Unexpected cache kind: {receipt.get('kind')} != {CACHE_KIND}")
    n_rows = int(receipt.get("rows", -1))
    n_shards = int(receipt.get("shards", -1))
    if n_rows < 900000 or n_shards < 1:
        raise ValueError(f"Unexpected cache row/shard counts: {receipt.get('rows')} / {receipt.get('shards')}")
    if receipt.get("manifest_sha256") != expected_manifest_sha:
        raise ValueError(f"Cache manifest_sha256 mismatch: {receipt.get('manifest_sha256')} != {expected_manifest_sha}")
    if receipt.get("normalization_stats_sha256") != expected_stats_sha:
        raise ValueError(f"Cache stats SHA mismatch: {receipt.get('normalization_stats_sha256')} != {expected_stats_sha}")
    if bool(receipt.get("include_source_hz")) != bool(expected_include_source_hz):
        raise ValueError(
            f"Cache include_source_hz ({receipt.get('include_source_hz')}) != expected ({expected_include_source_hz})"
        )
    if require_shard_sha_verified and not bool(receipt.get("all_shard_sha256_verified", False)):
        raise ValueError("Refusing CALVIN cache built with --skip-shard-sha for formal training!")
    if expected_common_sha is not None and receipt.get("calvin_ft_common_sha256") != expected_common_sha:
        from actionsketch.planner_cache_io import compatible_calvin_cache_source

        if not compatible_calvin_cache_source(receipt.get("calvin_ft_common_sha256"), expected_common_sha):
            raise ValueError("Cache was built with a different calvin_common.py version; rebuild cache!")
        print("[CACHE] Reusing CALVIN cache from the preceding I/O-only source version", flush=True)
    if expected_prompt_budget_sha is not None and receipt.get("prompt_budget_sha256") != expected_prompt_budget_sha:
        raise ValueError("Cache was built with a different or missing prompt_budget.py version; rebuild cache!")

    expected_specs = {
        "cur_rgb.npy": ((n_rows, 256), np.dtype(np.int16)),
        "goal_rgb.npy": ((n_rows, 256), np.dtype(np.int16)),
        "action.npy": ((n_rows, 70), np.dtype(np.uint8)),
        "text_ids.npy": ((n_rows, TEXT_LEN), np.dtype(np.int32)),
        "text_ids_nostate.npy": ((n_rows, TEXT_LEN), np.dtype(np.int32)),
    }
    files_meta = receipt.get("files", {})
    for fn, (exp_shape, exp_dtype) in expected_specs.items():
        fp = cdir / fn
        if not fp.is_file():
            raise FileNotFoundError(f"Missing cache array: {fp}")
        meta = files_meta.get(fn)
        if not isinstance(meta, dict) or not is_sha256_digest(meta.get("sha256")):
            raise ValueError(f"Missing valid receipt entry for {fn}")
        if fp.stat().st_size != int(meta["bytes"]):
            raise ValueError(f"Cache array {fn} byte size mismatch: {fp.stat().st_size} != {meta['bytes']}")
        arr = np.load(str(fp), mmap_mode="r")
        if arr.shape != exp_shape or arr.dtype != exp_dtype:
            raise ValueError(f"Cache array {fn} shape/dtype mismatch: {arr.shape}/{arr.dtype} != {exp_shape}/{exp_dtype}")
        del arr
        if verify_npy_sha:
            actual_sha = sha256_file(fp)
            if actual_sha != meta["sha256"]:
                raise ValueError(f"Cache array {fn} SHA-256 corrupted: {actual_sha} != {meta['sha256']}")

    if not receipt.get("golden_rows"):
        raise ValueError("Cache receipt missing golden_rows!")
    return receipt, receipt_sha


def verify_init_checkpoint(init_dir: Path) -> Dict[str, Any]:
    from actionsketch.ckpt_io import fast_verify_enabled, published_file_sha256, stage_ckpt_for_load

    pdir = stage_ckpt_for_load(Path(init_dir).resolve(strict=True))
    required_files = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "model.safetensors",
    )
    verified_files: Dict[str, Any] = {}
    for fn in required_files:
        fp = pdir / fn
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required checkpoint file: {fn}")
        actual_bytes = fp.stat().st_size
        if fn == "model.safetensors":
            if actual_bytes != 16165415072:
                raise ValueError(f"Unexpected model.safetensors size: {actual_bytes}")
            with fp.open("rb") as fh:
                hdr_len = int(struct.unpack("<Q", fh.read(8))[0])
                if not 0 < hdr_len <= min(64 << 20, actual_bytes - 8):
                    raise ValueError("Invalid planner safetensors header length")
                hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
            tensor_keys = [k for k in hdr.keys() if k != "__metadata__"]
            if len(tensor_keys) != 291:
                raise ValueError(f"Expected 291 tensors in model.safetensors, got {len(tensor_keys)}")
        if fn == "model.safetensors" and fast_verify_enabled():
            verified_files[fn] = {"bytes": actual_bytes, "sha256": published_file_sha256(fp)}
        else:
            verified_files[fn] = {"bytes": actual_bytes, "sha256": sha256_file(fp)}

    cfg_doc = json.loads((pdir / "config.json").read_text(encoding="utf-8"))
    if "d_ft_calvin_namespace" in cfg_doc:
        raise ValueError("Refusing fine-tuned checkpoint as init_checkpoint")
    if (
        cfg_doc.get("architectures") != ["MMaDAVLAModelLM"]
        or int(cfg_doc.get("vocab_size", -1)) != PHYSICAL_VOCAB
        or int(cfg_doc.get("action_bins", -1)) != ACTION_BINS
        or int(cfg_doc.get("action_offset", -1)) != ACTION_OFFSET
        or int(cfg_doc.get("visual_offset", -1)) != VISUAL_OFFSET
        or cfg_doc.get("flash_attention", False) is not False
    ):
        raise ValueError("Unexpected init checkpoint config.json architecture fields")
    return verified_files


def verify_ft_export(
    export_dir: Path,
    *,
    expected_stats_sha: str | None = None,
    expected_q01_eff: Sequence[float] | None = None,
    expected_q99_eff: Sequence[float] | None = None,
    expected_include_source_hz: bool | None = None,
    expected_step: int | None = None,
    expected_contract_sha: str | None = None,
    allow_diagnostic_ckpt: bool = False,
    verify_weights_sha: bool = True,
    expected_weights_sha: str | None = None,
) -> Dict[str, Any]:
    from actionsketch.ckpt_io import is_sha256_digest, stage_ckpt_for_load

    logical_cdir = Path(export_dir).resolve(strict=True)
    cdir = stage_ckpt_for_load(logical_cdir)
    cfg_path = cdir / "config.json"
    sf_path = cdir / "model.safetensors"
    comp_path = cdir / "COMPLETED.json"
    if not cfg_path.is_file() or not sf_path.is_file():
        raise FileNotFoundError(f"Incomplete export directory (missing config.json or model.safetensors): {cdir}")

    cfg_sha = sha256_file(cfg_path)
    cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))

    comp_doc = json.loads(comp_path.read_text(encoding="utf-8")) if comp_path.is_file() else None
    if comp_doc is None and not allow_diagnostic_ckpt:
        raise FileNotFoundError(f"Missing COMPLETED.json in {cdir}")

    required_files = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "model.safetensors",
    )
    sf_sha = None
    if comp_doc is not None:
        if int(comp_doc.get("tensor_count", -1)) != 291:
            raise ValueError(f"Expected 291 tensors in COMPLETED.json, got {comp_doc.get('tensor_count')}")
        ns_val = str(comp_doc.get("namespace", ""))
        if hashlib.sha256(ns_val.encode("utf-8")).hexdigest() not in ACCEPTED_FT_NAMESPACE_SHAS:
            raise ValueError(f"Unexpected COMPLETED.json namespace: {ns_val!r}")
        meta = comp_doc.get("meta")
        if not isinstance(meta, dict):
            raise ValueError(f"COMPLETED.json missing meta dict in {cdir}")
        if cfg_doc.get("d_ft_calvin_namespace") != comp_doc.get("d_ft_calvin_namespace"):
            raise ValueError(f"config.json d_ft_calvin_namespace disagrees with COMPLETED.json in {cdir}")
        cfg_meta = cfg_doc.get("d_ft_calvin_export_meta")
        if not isinstance(cfg_meta, dict) or cfg_meta != meta:
            raise ValueError(f"config.json d_ft_calvin_export_meta disagrees with COMPLETED.json meta in {cdir}")
        top_status = comp_doc.get("export_status")
        meta_status = meta.get("export_status")
        cfg_status = cfg_meta.get("export_status")
        if not isinstance(meta_status, str) or not (top_status == meta_status == cfg_status):
            raise ValueError(
                f"Conflicting export_status in {cdir}: top={top_status!r}, meta={meta_status!r}, cfg={cfg_status!r}"
            )
        exp_status = meta_status
        if expected_step is not None and int(meta.get("step", -1)) != int(expected_step):
            raise ValueError(f"Export step {meta.get('step')} != expected {expected_step}")
        if expected_contract_sha is not None and meta.get("contract_sha256") != expected_contract_sha:
            raise ValueError(f"Export contract_sha256 {meta.get('contract_sha256')} != expected {expected_contract_sha}")
        if not allow_diagnostic_ckpt:
            if (
                exp_status != "formal_verified"
                or int(meta.get("cumulative_skipped_steps", -1)) != 0
                or int(meta.get("successful_updates", -1)) != int(meta.get("step", -2))
            ):
                raise ValueError(
                    f"Refusing non-formal or skipped-step export in {cdir}: status={exp_status!r}, meta={meta}"
                )
        files_meta = comp_doc.get("files")
        if not isinstance(files_meta, dict):
            raise ValueError(f"COMPLETED.json missing files manifest in {cdir}")
        for fn in required_files:
            fp = cdir / fn
            entry = files_meta.get(fn)
            if not fp.is_file() or not isinstance(entry, dict):
                raise FileNotFoundError(f"Export missing required file or receipt entry {fn} in {cdir}")
            actual_bytes = fp.stat().st_size
            if actual_bytes != int(entry.get("bytes", -1)):
                raise ValueError(f"Export {fn} byte size mismatch in {cdir}: {actual_bytes} != {entry.get('bytes')}")
            if fn == "model.safetensors":
                if actual_bytes != 16165415072:
                    raise ValueError(f"Unexpected model.safetensors size in {cdir}: {actual_bytes}")
                if not is_sha256_digest(entry.get("sha256")):
                    raise ValueError(f"Missing valid model.safetensors SHA-256 receipt in {cdir}")
                if verify_weights_sha:
                    sf_sha = sha256_file(fp)
                    if sf_sha != entry.get("sha256"):
                        raise ValueError(f"Export model.safetensors SHA-256 mismatch in {cdir}: {sf_sha} != {entry.get('sha256')}")
                else:
                    sf_sha = entry.get("sha256")
                if expected_weights_sha is not None and sf_sha != expected_weights_sha:
                    raise ValueError(f"Export model.safetensors SHA mismatch vs coordinator: {sf_sha} != {expected_weights_sha}")
            else:
                f_sha = cfg_sha if fn == "config.json" else sha256_file(fp)
                if f_sha != entry.get("sha256"):
                    raise ValueError(f"Export {fn} SHA-256 mismatch vs COMPLETED.json in {cdir}: {f_sha} != {entry.get('sha256')}")
    else:
        if verify_weights_sha or expected_weights_sha is not None:
            sf_sha = sha256_file(sf_path)
            if expected_weights_sha is not None and sf_sha != expected_weights_sha:
                raise ValueError(f"Export model.safetensors SHA mismatch vs coordinator: {sf_sha} != {expected_weights_sha}")
        else:
            sf_sha = None

    ns_meta = cfg_doc.get("d_ft_calvin_namespace")
    if isinstance(ns_meta, dict):
        ns_meta_val = str(ns_meta.get("namespace", ""))
        if hashlib.sha256(ns_meta_val.encode("utf-8")).hexdigest() not in ACCEPTED_FT_NAMESPACE_SHAS:
            raise ValueError(f"Unexpected checkpoint namespace: {ns_meta_val!r}")
        if comp_doc is not None and str(comp_doc.get("namespace", "")) != ns_meta_val:
            raise ValueError(f"Top-level namespace {comp_doc.get('namespace')!r} != nested {ns_meta_val!r}")
        declared_ns_sha = cfg_doc.get("d_ft_calvin_namespace_sha256")
        if declared_ns_sha is None:
            if not allow_diagnostic_ckpt:
                raise ValueError(f"Checkpoint {cdir} missing d_ft_calvin_namespace_sha256")
        else:
            recomputed_ns_sha = hashlib.sha256(
                json.dumps(ns_meta, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest()
            if declared_ns_sha != recomputed_ns_sha:
                raise ValueError(f"d_ft_calvin_namespace_sha256 mismatch in {cdir}: {declared_ns_sha} != {recomputed_ns_sha}")
        act_dom = ns_meta.get("action_domain")
        if not isinstance(act_dom, dict) or (
            act_dom.get("scope") != ACTION_NORM_SCOPE
            or type(act_dom.get("action_bins")) is not int
            or act_dom["action_bins"] != ACTION_BINS
            or type(act_dom.get("action_offset")) is not int
            or act_dom["action_offset"] != ACTION_OFFSET
            or type(act_dom.get("visual_offset")) is not int
            or act_dom["visual_offset"] != VISUAL_OFFSET
            or type(act_dom.get("physical_vocab")) is not int
            or act_dom["physical_vocab"] != PHYSICAL_VOCAB
        ):
            raise ValueError(f"Checkpoint {cdir} has invalid action_domain contract: {act_dom!r}")
        p_contract = ns_meta.get("prompt_contract")
        if not isinstance(p_contract, dict) or type(p_contract.get("include_source_hz")) is not bool:
            raise ValueError(f"Checkpoint {cdir} missing boolean prompt_contract.include_source_hz")
        if expected_include_source_hz is not None:
            actual_hz = p_contract["include_source_hz"]
            if actual_hz != bool(expected_include_source_hz):
                raise ValueError(f"Checkpoint include_source_hz={actual_hz} != expected {expected_include_source_hz}")
        if expected_stats_sha is not None or expected_q01_eff is not None or expected_q99_eff is not None:
            ns_stats_sha = act_dom.get("stats_sha256")
            q01_c = np.asarray(act_dom.get("q01_effective", []), dtype=np.float64)
            q99_c = np.asarray(act_dom.get("q99_effective", []), dtype=np.float64)
            q01_r = np.asarray(CALVIN_ABC_Q01_EFF_REF if expected_q01_eff is None else expected_q01_eff, dtype=np.float64)
            q99_r = np.asarray(CALVIN_ABC_Q99_EFF_REF if expected_q99_eff is None else expected_q99_eff, dtype=np.float64)
            quantiles_match = (
                q01_c.shape == (7,)
                and q99_c.shape == (7,)
                and q01_r.shape == (7,)
                and q99_r.shape == (7,)
                and float(np.max(np.abs(q01_c - q01_r))) <= 1e-9
                and float(np.max(np.abs(q99_c - q99_r))) <= 1e-9
            )
            if expected_stats_sha is not None and str(ns_stats_sha or "") != str(expected_stats_sha):
                raise ValueError(f"Checkpoint action stats_sha256 mismatch ({ns_stats_sha} != {expected_stats_sha})")
            if not quantiles_match:
                raise ValueError(f"Checkpoint effective quantiles disagree with expected stats ({ns_stats_sha} vs {expected_stats_sha})")
    elif not allow_diagnostic_ckpt:
        raise ValueError(f"Checkpoint {cdir} lacks d_ft_calvin_namespace metadata.")

    return {
        "checkpoint": str(logical_cdir),
        "config_sha256": cfg_sha,
        "model_safetensors_sha256": sf_sha,
        "namespace": ns_meta.get("namespace") if isinstance(ns_meta, dict) else None,
        "export_meta": cfg_doc.get("d_ft_calvin_export_meta"),
    }


def build_d_ft_calvin_namespace_contract(
    *,
    init_checkpoint_dir: Path,
    verified_init_files: Dict[str, Any],
    stats_info: Dict[str, Any],
    calvin_manifest_path: Path,
    calvin_manifest_sha256: str,
    cache_sha256: str,
    include_source_hz: bool,
    epochs: int,
    steps_per_epoch: int,
    total_steps: int,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
    allow_tf32: bool,
    num_windows: int = 910913,
    radial_beta_a: float = 0.5,
    radial_beta_b: float = 1.0,
    state_dropout: float = 0.0,
) -> Dict[str, Any]:
    return {
        "schema_version": 5,
        "namespace": D_FT_CALVIN_NAMESPACE,
        "stage": "planner_calvin_ft",
        "init_checkpoint": {
            "name": Path(init_checkpoint_dir).name,
            "model_safetensors_sha256": verified_init_files["model.safetensors"]["sha256"],
            "model_safetensors_bytes": verified_init_files["model.safetensors"]["bytes"],
            "config_sha256": verified_init_files["config.json"]["sha256"],
        },
        "action_domain": {
            "scope": ACTION_NORM_SCOPE,
            "benchmark": "CALVIN",
            "source_id": CALVIN_SOURCE_NAME,
            "action_bins": ACTION_BINS,
            "action_offset": ACTION_OFFSET,
            "visual_offset": VISUAL_OFFSET,
            "physical_vocab": PHYSICAL_VOCAB,
            "stats_name": Path(stats_info["path"]).name,
            "stats_sha256": stats_info["sha256"],
            "q01_effective": [float(x) for x in stats_info["q01_eff"]],
            "q99_effective": [float(x) for x in stats_info["q99_eff"]],
            "passthrough_axes": [6],
            "gripper_decode": "override_q01_q99_to_minus1_plus1_then_ge_zero_binary",
        },
        "prompt_contract": {
            "policy": PROMPT_POLICY if include_source_hz else "state7_str_float64_prompt_budget_no_hz_v1",
            "state_slots": 7,
            "state_source": "robot_obs[:7] (xyz3 + euler3 + gripper_width_m1)",
            "state_format": "canonical_str_float64_plus_prompt_budget_126_body_tokens",
            "context_footer": CALVIN_CONTEXT_TEXT if include_source_hz else "",
            "include_source_hz": bool(include_source_hz),
            "state_dropout": float(state_dropout),
            "wrist_dropout": 0.0,
            "rgb_bcs_aug": 0.0,
        },
        "data_provenance": {
            "manifest_name": Path(calvin_manifest_path).name,
            "manifest_sha256": calvin_manifest_sha256,
            "cache_sha256": cache_sha256,
            "windows": int(num_windows),
        },
        "training_summary": {
            "epochs": int(epochs),
            "steps_per_epoch": int(steps_per_epoch),
            "total_steps": int(total_steps),
            "peak_lr": float(peak_lr),
            "min_lr": float(min_lr),
            "warmup_steps": int(warmup_steps),
            "allow_tf32": bool(allow_tf32),
            "radial_beta_a": float(radial_beta_a),
            "radial_beta_b": float(radial_beta_b),
            "native_rmsnorm_parity": True,
            "qkv_mlp_fused": False,
        },
    }
