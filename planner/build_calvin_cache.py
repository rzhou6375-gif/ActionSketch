from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
try:
    import fcntl
except ImportError:
    fcntl = None
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from planner.calvin_common import (
    BODY_TOKENS,
    CACHE_KIND,
    TEXT_LEN,
    atomic_dir_publish,
    atomic_write_json,
    format_calvin_state7_prompt,
    format_calvin_state_free_prompt,
    fsync_dir,
    pack_prompt_ids,
    sha256_file,
    validate_calvin_cache,
)

_WORKER_TOK = None
_WORKER_BTOK = None
_WORKER_INCLUDE_HZ = True


def _init_worker(tok_dir: str, include_source_hz: bool) -> None:
    global _WORKER_TOK, _WORKER_BTOK, _WORKER_INCLUDE_HZ
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from actionsketch.ckpt_io import stage_ckpt_for_load
    from transformers import AutoTokenizer
    from planner.prompt_budget import bind_runtime_prompt_tokenizer

    staged_tok = str(stage_ckpt_for_load(tok_dir))
    tok = AutoTokenizer.from_pretrained(staged_tok, local_files_only=True, trust_remote_code=False)
    _WORKER_TOK = tok
    _WORKER_BTOK = bind_runtime_prompt_tokenizer(tok, frozen_dir=staged_tok)
    _WORKER_INCLUDE_HZ = bool(include_source_hz)


def _process_one_shard(args: tuple) -> dict:
    shard_idx, shard_path_str, expected_rows, expected_sha, verify_sha = args
    p = Path(shard_path_str)
    if verify_sha:
        actual_sha = sha256_file(p)
        if actual_sha != expected_sha:
            raise ValueError(f"Shard {p.name} SHA-256 mismatch: {actual_sha} != {expected_sha}")

    tbl = pq.read_table(p, columns=["task_inst", "robot_states", "cur_rgb", "goal_rgb", "action"])
    n = tbl.num_rows
    if n != expected_rows:
        raise ValueError(f"Shard {p.name} row count {n} != expected {expected_rows}")

    cur = np.asarray(tbl["cur_rgb"].to_pylist(), dtype=np.int64)
    goal = np.asarray(tbl["goal_rgb"].to_pylist(), dtype=np.int64)
    act = np.asarray(tbl["action"].to_pylist(), dtype=np.int64)

    if cur.shape != (n, 256) or goal.shape != (n, 256) or act.shape != (n, 70):
        raise ValueError(f"Shard {p.name} bad shapes: {cur.shape}, {goal.shape}, {act.shape}")
    if int(cur.min()) < 0 or int(cur.max()) > 8191 or int(goal.min()) < 0 or int(goal.max()) > 8191:
        raise ValueError(f"Shard {p.name} visual code out of [0, 8191]")
    if int(act.min()) < 0 or int(act.max()) > 15:
        raise ValueError(f"Shard {p.name} action bin out of [0, 15]")
    dim6 = act.reshape(n, 10, 7)[:, :, 6]
    if not np.isin(dim6, (0, 15)).all():
        bad_vals = np.unique(dim6[~np.isin(dim6, (0, 15))]).tolist()
        raise ValueError(f"Shard {p.name} non-binary dim-6 values: {bad_vals}")

    tasks = tbl["task_inst"].to_pylist()
    states = tbl["robot_states"].to_pylist()

    rendered_texts = []
    rendered_nostate = []
    max_body = 0
    for t_str, s_str in zip(tasks, states):
        res = format_calvin_state7_prompt(t_str, s_str, _WORKER_BTOK, include_source_hz=_WORKER_INCLUDE_HZ)
        rendered_texts.append(res.text)
        rendered_nostate.append(format_calvin_state_free_prompt(t_str, _WORKER_BTOK, include_source_hz=_WORKER_INCLUDE_HZ))
        if res.body_tokens > max_body:
            max_body = res.body_tokens

    encoded = _WORKER_TOK(rendered_texts).input_ids
    encoded_ns = _WORKER_TOK(rendered_nostate).input_ids
    txt_arr = np.empty((n, TEXT_LEN), dtype=np.int32)
    txt_ns_arr = np.empty((n, TEXT_LEN), dtype=np.int32)
    for i, (tids, tids_ns) in enumerate(zip(encoded, encoded_ns)):
        txt_arr[i] = pack_prompt_ids(tids, text_len=TEXT_LEN)
        txt_ns_arr[i] = pack_prompt_ids(tids_ns, text_len=TEXT_LEN)

    golden = None
    if shard_idx < 16:
        s_parts = str(states[0]).strip().split()[:7]
        golden = {
            "shard_idx": shard_idx,
            "local_row": 0,
            "task_inst": tasks[0],
            "robot_states": str(states[0]),
            "robot_obs7_float64": [float(x) for x in s_parts],
            "rendered_text": rendered_texts[0],
            "text_ids": txt_arr[0].tolist(),
            "rendered_text_nostate": rendered_nostate[0],
            "text_ids_nostate": txt_ns_arr[0].tolist(),
        }

    return {
        "shard_idx": shard_idx,
        "rows": n,
        "max_body": max_body,
        "cur": cur.astype(np.int16),
        "goal": goal.astype(np.int16),
        "act": act.astype(np.uint8),
        "txt": txt_arr,
        "txt_ns": txt_ns_arr,
        "golden": golden,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", type=Path, default=None)
    p.add_argument(
        "--manifest",
        type=Path,
        default=Path(os.environ.get("ACTIONSKETCH_CALVIN_MANIFEST", "data/calvin/manifest.json")),
    )
    p.add_argument(
        "--stats",
        type=Path,
        default=Path(os.environ.get("ACTIONSKETCH_CALVIN_STATS", "data/calvin/CALVIN_ABC.json")),
    )
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(os.environ.get("ACTIONSKETCH_TOKENIZER_DIR", "checkpoints/MMaDA-8B-Base")),
    )
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--include-source-hz", action="store_true", default=None)
    p.add_argument("--no-source-hz", dest="include_source_hz", action="store_false")
    p.add_argument("--skip-shard-sha", action="store_true", default=False)
    args = p.parse_args()

    if args.preset is not None:
        pcfg = json.loads(args.preset.resolve(strict=True).read_text(encoding="utf-8"))
        manifest_path = Path(pcfg["paths"]["calvin_manifest"])
        stats_path = Path(pcfg["paths"]["calvin_action_stats"])
        tok_path = Path(pcfg["paths"]["frozen_tokenizer_dir"])
        output_dir = Path(pcfg["paths"]["calvin_mmap_cache"]) if args.output is None else args.output
        include_source_hz = bool(pcfg["prompt"]["include_source_hz"]) if args.include_source_hz is None else bool(args.include_source_hz)
    else:
        manifest_path = args.manifest
        stats_path = args.stats
        tok_path = args.tokenizer
        if args.output is None:
            raise ValueError("Provide --output or --preset")
        output_dir = args.output
        include_source_hz = True if args.include_source_hz is None else bool(args.include_source_hz)

    from planner.calvin_common import load_calvin_abc_stats
    stats_info = load_calvin_abc_stats(stats_path)
    stats_sha = str(stats_info["sha256"])
    man_path = manifest_path.resolve(strict=True)
    man_sha = sha256_file(man_path)
    common_sha = sha256_file(Path(__file__).resolve().parent / "calvin_common.py")
    prompt_budget_sha = sha256_file(Path(__file__).resolve().parent / "prompt_budget.py")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir.parent / f".{output_dir.name}.build.lock"
    with lock_path.open("w", encoding="utf-8") as lock_fh:
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)

        if (output_dir / "CACHE-COMPLETED.json").is_file():
            try:
                validate_calvin_cache(
                    output_dir,
                    expected_manifest_sha=man_sha,
                    expected_stats_sha=stats_sha,
                    expected_include_source_hz=include_source_hz,
                    expected_common_sha=common_sha,
                    expected_prompt_budget_sha=prompt_budget_sha,
                    require_shard_sha_verified=not args.skip_shard_sha,
                    verify_npy_sha=True,
                )
                print(f"[CACHE] Existing cache passed full cryptographic validation: {output_dir}", flush=True)
                return
            except Exception as exc:
                print(f"[CACHE] Existing cache failed validation ({exc}) -> rebuilding cleanly!", flush=True)

        t0 = time.perf_counter()
        man = json.loads(man_path.read_text(encoding="utf-8"))
        if man.get("normalization_stats_sha256") != stats_sha:
            raise ValueError(f"Unexpected manifest stats SHA: {man.get('normalization_stats_sha256')} != {stats_sha}")
        total_rows = int(man["rows"])
        shards = man["shards"]
        if total_rows < 900000 or len(shards) < 1:
            raise ValueError(f"Unexpected manifest rows/shards: {total_rows} / {len(shards)}")

        tmp_dir = output_dir.parent / f".tmp-{output_dir.name}-{uuid.uuid4().hex}"
        tmp_dir.mkdir(parents=True, exist_ok=False)

        try:
            cur_mm = np.lib.format.open_memmap(str(tmp_dir / "cur_rgb.npy"), mode="w+", dtype=np.int16, shape=(total_rows, 256))
            goal_mm = np.lib.format.open_memmap(str(tmp_dir / "goal_rgb.npy"), mode="w+", dtype=np.int16, shape=(total_rows, 256))
            act_mm = np.lib.format.open_memmap(str(tmp_dir / "action.npy"), mode="w+", dtype=np.uint8, shape=(total_rows, 70))
            txt_mm = np.lib.format.open_memmap(str(tmp_dir / "text_ids.npy"), mode="w+", dtype=np.int32, shape=(total_rows, TEXT_LEN))
            txt_ns_mm = np.lib.format.open_memmap(str(tmp_dir / "text_ids_nostate.npy"), mode="w+", dtype=np.int32, shape=(total_rows, TEXT_LEN))

            offsets = []
            cursor = 0
            for ref in shards:
                offsets.append(cursor)
                cursor += int(ref["rows"])
            if cursor != total_rows:
                raise ValueError(f"Shard row sum {cursor} != manifest rows {total_rows}")

            tasks = []
            for idx, ref in enumerate(shards):
                raw_sp = Path(ref["path"])
                if not raw_sp.is_absolute() and not raw_sp.is_file():
                    cand = man_path.parent / raw_sp
                    if cand.is_file():
                        raw_sp = cand
                tasks.append((idx, str(raw_sp), int(ref["rows"]), ref["sha256"], not args.skip_shard_sha))

            golden_rows = []
            max_body_global = 0
            done = 0
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(str(tok_path.resolve(strict=True)), include_source_hz),
            ) as ex:
                for res in ex.map(_process_one_shard, tasks):
                    s_idx = res["shard_idx"]
                    off = offsets[s_idx]
                    n = res["rows"]
                    cur_mm[off : off + n] = res["cur"]
                    goal_mm[off : off + n] = res["goal"]
                    act_mm[off : off + n] = res["act"]
                    txt_mm[off : off + n] = res["txt"]
                    txt_ns_mm[off : off + n] = res["txt_ns"]
                    if res["max_body"] > max_body_global:
                        max_body_global = res["max_body"]
                    if res["golden"] is not None:
                        g = dict(res["golden"], global_row=off)
                        golden_rows.append(g)
                    done += 1
                    if done % 25 == 0 or done == len(shards):
                        print(
                            f"[CACHE] {done:3d}/{len(shards)} shards done ({time.perf_counter() - t0:.1f}s, max_body={max_body_global})",
                            flush=True,
                        )

            cur_mm.flush()
            goal_mm.flush()
            act_mm.flush()
            txt_mm.flush()
            txt_ns_mm.flush()
            del cur_mm, goal_mm, act_mm, txt_mm, txt_ns_mm

            files_meta = {}
            for fn in ("cur_rgb.npy", "goal_rgb.npy", "action.npy", "text_ids.npy", "text_ids_nostate.npy"):
                fp = tmp_dir / fn
                with fp.open("rb") as fh:
                    os.fsync(fh.fileno())
                files_meta[fn] = {"bytes": fp.stat().st_size, "sha256": sha256_file(fp)}

            receipt = {
                "kind": CACHE_KIND,
                "rows": total_rows,
                "shards": len(shards),
                "manifest_name": man_path.name,
                "manifest_sha256": man_sha,
                "normalization_stats_sha256": stats_sha,
                "calvin_ft_common_sha256": common_sha,
                "prompt_budget_sha256": sha256_file(Path(__file__).resolve().parent / "prompt_budget.py"),
                "all_shard_sha256_verified": not args.skip_shard_sha,
                "all_rows_canonical_str_float64_verified": True,
                "include_source_hz": bool(include_source_hz),
                "max_body_tokens": int(max_body_global),
                "body_token_cap": BODY_TOKENS,
                "text_len": TEXT_LEN,
                "files": files_meta,
                "golden_rows": golden_rows,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            atomic_write_json(tmp_dir / "CACHE-COMPLETED.json", receipt)
            fsync_dir(tmp_dir)
            atomic_dir_publish(tmp_dir, output_dir)
            print(
                f"[CACHE] Atomically published {output_dir} ({total_rows:,} rows, max_body={max_body_global}, canonical_str64=True) "
                f"in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        except BaseException:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise


if __name__ == "__main__":
    main()
