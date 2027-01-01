from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace


CODE = Path(__file__).resolve().parents[1]
SPEC = json.loads((CODE / "configs/as_hf_inputs.json").read_text())
PARTS = "data/CALVIN_task_ABC_D"
BASE = PARTS + "/CALVIN_task_ABC_D.tar.zst"
SHA = BASE + ".sha256"
TAG = "h100_actionsketch"


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, sort_keys=True) + "\n")
    os.replace(tmp, path)


def link(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() and dest.resolve() == src.resolve():
        return
    if dest.exists() and not dest.is_symlink():
        if dest.samefile(src):
            return
        raise FileExistsError(dest)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    tmp.symlink_to(src.resolve(), target_is_directory=src.is_dir())
    os.replace(tmp, dest)


def plan_files(include_parts):
    files = {name: info["bytes"] for name, info in SPEC["files"].items() if name != SHA or include_parts}
    if include_parts:
        files.update({f"{BASE}.part-{i:04d}": 2147483648 if i < 259 else 765691432 for i in range(260)})
    return files


def has_size(path, size):
    try:
        return path.stat().st_size == size and path.is_file()
    except FileNotFoundError:
        return False


def usable(path, name, size):
    if not has_size(path, size):
        return False
    if name == SHA:
        return hashlib.sha256(path.read_bytes()).hexdigest() == SPEC["files"][name]["sha256"]
    if name.endswith(".safetensors"):
        from scripts.run_pipeline import ActionSketchH100Pipeline as Pipeline
        return Pipeline._is_valid_safetensors_file(path)
    return True


def fetch(name, dest, size):
    from huggingface_hub import hf_hub_download
    for attempt in range(3):
        try:
            out = Path(hf_hub_download(repo_id=SPEC["dataset"], revision=SPEC["revision"],
                                      repo_type="dataset", filename=name, local_dir=str(dest),
                                      token=False, force_download=attempt > 0 or (dest / name).is_file()))
            if not usable(out, name, size):
                raise OSError("Unexpected downloaded file length")
            print("[download] received", name, flush=True)
            return
        except Exception as exc:
            if attempt == 2:
                raise RuntimeError(f"Failed to download {name}: {type(exc).__name__}") from None
            time.sleep(2 ** attempt)


def populate(dest, sources, files, get=fetch):
    missing = []
    reused = 0
    for name, size in files.items():
        path = dest / name
        if usable(path, name, size):
            continue
        candidates = [base / name for base in sources]
        if name.startswith("models/dinov3/"):
            candidates += [base / name.replace("models/", "checkpoints/") for base in sources]
        if name.startswith("eval/"):
            candidates += [base / "data/calvin" / path.name for base in sources]
        src = next((p for p in candidates if usable(p, name, size)), None)
        if src is None:
            missing.append((name, dest, size))
            continue
        if name.startswith(PARTS + "/") and name != SHA:
            if path.exists() and not path.is_symlink():
                path.rename(path.with_name(path.name + ".partial-" + str(time.time_ns())))
            link(src, path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            shutil.copyfile(src, tmp)
            if not has_size(tmp, size):
                raise IOError(f"Incomplete local copy of {name}")
            os.replace(tmp, path)
        reused += 1
    print(f"[download] present={len(files)-reused-len(missing)} local={reused} missing={len(missing)} "
          f"network_GiB={sum(item[2] for item in missing)/2**30:.3f}", flush=True)
    if missing:
        for name, _, _ in missing:
            if (dest / name).is_symlink():
                (dest / name).unlink()
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = [pool.submit(get, *params) for params in missing]
            for job in jobs:
                job.result()


def old_raw(root):
    marker = read(root / ".EXTRACT-COMPLETE.json")
    if marker.get("sha256_manifest_sha") != SPEC["files"][SHA]["sha256"]:
        return None
    train = Path(marker.get("training_dir") or "/")
    val = Path(marker.get("validation_dir") or "/")
    if not (train / "ep_start_end_ids.npy").is_file():
        for sub in (root, root / "task_ABC_D", root / "CALVIN_task_ABC_D"):
            if (sub / "training/ep_start_end_ids.npy").is_file():
                train, val = sub / "training", sub / "validation"
                break
    if (train / "ep_start_end_ids.npy").is_file() and (train / "lang_annotations/auto_lang_ann.npy").is_file():
        return train, val
    return None


def cache_ready(cal):
    from scripts.run_pipeline import ActionSketchH100Pipeline as Pipeline
    stage = read(cal / "stage3/stage3_manifest.json")
    vq = read(cal / "vq_cache/CACHE-COMPLETED.json")
    if stage.get("status") != "complete" or not vq.get("all_shard_sha256_verified"):
        return False
    if not (cal / "sequences_original1000.json").is_file():
        return False
    obj = SimpleNamespace(repo_dir=cal.parent.parent, state={}, args=SimpleNamespace(
        allow_non_8gpu=False, hf_repo_id=SPEC["dataset"], hf_revision=SPEC["revision"]))
    obj._canonical_sequences_sha = lambda: Pipeline._canonical_sequences_sha(obj)
    try:
        from planner.calvin_common import sha256_file, validate_calvin_cache
        info = Pipeline._verify_stage0_contracts(obj)
        validate_calvin_cache(
            cal / "vq_cache", expected_manifest_sha=info["manifest_sha256"],
            expected_stats_sha=info["calvin_stats_sha256"], expected_include_source_hz=True,
            expected_common_sha=sha256_file(CODE / "planner/calvin_common.py"),
            expected_prompt_budget_sha=sha256_file(CODE / "planner/prompt_budget.py"),
            verify_npy_sha=False)
        return True
    except (ValueError, FileNotFoundError):
        return False


def layout(work):
    cal = work / "calvin_data"
    for folder in (cal, work / "downloads", work / "raw_calvin", cal / "cpu-pack",
                   *(work / "downloads" / Path(k).parent for k in SPEC["files"])):
        if folder.is_symlink() or not folder.resolve().is_relative_to(work.resolve()):
            raise RuntimeError(f"Use a private destination: {folder}")
    cal.mkdir(parents=True, exist_ok=True)
    link(cal, CODE / "data/calvin")
    return cal


def link_models(inputs):
    for name in SPEC["files"]:
        if name.startswith(("checkpoints/", "models/")):
            link(inputs / name, CODE / name)


def download(work, repo):
    from scripts.run_pipeline import ActionSketchH100Pipeline as Pipeline
    cal = layout(work)
    inputs = work / "downloads"
    roots = [repo / "DATA/ActionSketch", repo / "DATA", repo, work.parent / "ActionSketch"]
    if os.environ.get("HF_PREDOWNLOAD_DIR"):
        roots.insert(0, Path(os.environ["HF_PREDOWNLOAD_DIR"]).expanduser().resolve())
    previous = [work, work.parent / "work_h100", repo / "work_h100",
                (repo / "DATA/ActionSketch").resolve().parent / "work_h100"]
    roots += [p / "downloads" for p in previous if p != work]
    roots = list(dict.fromkeys(p.resolve() for p in roots if p.is_dir()))
    from scripts.calvin_pack import packed
    prepacked = packed(cal, full_abc=True)
    cached = cache_ready(CODE / "data/calvin")
    old = repo / "data/calvin"
    members = ("CALVIN_ABC.json", "manifest.json", "shards", "stage3", "vq_cache", "validation")
    if not cached and not prepacked and not any((cal / k).exists() for k in members) and cache_ready(old):
        for item in members:
            if (old / item).exists():
                link(old / item, cal / item)
        cached = True
        print("[download] reusing existing processed ABC data", old.resolve())
    raw = None
    if not cached and not prepacked:
        raw = next((pair for p in previous if (pair := old_raw(p / "raw_calvin"))), None)
    need_parts = not (cached or prepacked or raw)
    repair = work / ".as-bad-part.json"
    bad = read(repair).get("name")
    if need_parts and bad in plan_files(True) and bad.startswith(BASE + ".part-"):
        suspect = inputs / bad
        if suspect.exists() or suspect.is_symlink():
            suspect.rename(suspect.with_name(suspect.name + ".bad-" + str(time.time_ns())))
        fetch(bad, inputs, plan_files(True)[bad])
        repair.unlink()
    populate(inputs, roots, plan_files(need_parts))
    link_models(inputs)
    seq = cal / "sequences_original1000.json"
    if not seq.is_file():
        shutil.copyfile(inputs / "eval" / seq.name, seq)
    obj = Pipeline.__new__(Pipeline)
    obj.repo_dir = CODE
    obj.args = SimpleNamespace(allow_non_8gpu=False)
    if not obj._has_complete_local_models():
        raise RuntimeError("Check the local planner, MAGVIT and DINOv3 headers")
    if cached and not cache_ready(CODE / "data/calvin"):
        raise RuntimeError("The previous cache is incomplete")
    publish(work / "as-inputs.json", dict(revision=SPEC["revision"], raw=list(map(str, raw or ())),
                                          prebuilt=cached, parts=need_parts))
    print("[download] READY", work, "prebuilt", cached, "packed", prepacked, "raw", raw, flush=True)


def extract(work):
    from scripts.run_pipeline import ActionSketchH100Pipeline as Pipeline
    job = Pipeline.__new__(Pipeline)
    job.args = SimpleNamespace(skip_hf_download=True)
    job.python_exe = sys.executable
    job.work_dir = work
    job.raw_calvin_dir = work / "raw_calvin"
    job.archive_dir = work / "archive"
    job.logs_dir = work / "logs"
    job.logs_dir.mkdir(exist_ok=True)
    if job.raw_calvin_dir.exists():
        raise RuntimeError("Unrecognized raw_calvin directory. Existing data left intact.")
    try:
        return job._verify_and_extract_calvin_dataset(work / "downloads" / PARTS)
    except ValueError as exc:
        if str(exc).startswith("SHA-256 mismatch on "):
            name = PARTS + "/" + Path(str(exc)).name
            if name in plan_files(True):
                publish(work / ".as-bad-part.json", {"name": name})
        raise


def prepare(work):
    from scripts.calvin_pack import packed, pack
    cal = layout(work)
    doc = read(work / "as-inputs.json")
    if doc.get("revision") != SPEC["revision"]:
        raise RuntimeError("Run download first")
    if cache_ready(CODE / "data/calvin"):
        kind = "cache"
    elif doc["prebuilt"]:
        raise RuntimeError("Previously selected cache no longer accessible")
    else:
        if not packed(cal, full_abc=True):
            raw = old_raw(work / "raw_calvin") or tuple(map(Path, doc["raw"])) or extract(work)
            train, val = raw
            if (val / "ep_start_end_ids.npy").is_file():
                link(val, cal / "validation")
            pack(train, cal, full_abc=True)
        kind = "pack"
    publish(work / "as-prepared.json", dict(revision=SPEC["revision"], kind=kind))
    print("[data.prepare] READY", kind, work, flush=True)


def check_local_inputs():
    for name, size in plan_files(False).items():
        path = CODE / name if not name.startswith("eval/") else CODE / "data/calvin" / Path(name).name
        if not has_size(path, size):
            raise RuntimeError(f"Missing prepared input {path}. Run download on the login host.")


def refresh(work):
    if read(work / "as-inputs.json").get("revision") != SPEC["revision"]:
        raise RuntimeError("Missing or different input revision. Run env.config and download.")
    layout(work)
    link_models(work / "downloads")
    check_local_inputs()


def train(work):
    from scripts.calvin_pack import packed
    doc = read(work / "as-prepared.json")
    if doc.get("revision") != SPEC["revision"] or doc.get("kind") not in ("pack", "cache"):
        raise RuntimeError("Run data.prepare before allocating GPUs")
    if doc["kind"] == "pack" and not packed(work / "calvin_data", full_abc=True):
        raise RuntimeError("Prepared frames missing on this node. Check the shared work mount.")
    check_local_inputs()
    os.environ.update(HF_REPO_ID=SPEC["dataset"], HF_REVISION=SPEC["revision"],
                      ACTIONSKETCH_INPUT_KIND=doc["kind"])
    os.environ.pop("HF_PREDOWNLOAD_DIR", None)
    os.execvp("bash", ["bash", "scripts/train_all.sh", "local", "--train-only-no-egl",
                       "--work-dir", str(work), "--run-tag", TAG])


if __name__ == "__main__":
    root = Path(os.environ["WORK_ROOT"])
    mode = sys.argv[1]
    if mode == "download":
        download(root, Path(os.environ["AS_SOURCE_REPO"]))
    elif mode == "refresh":
        refresh(root)
    elif mode == "data.prepare":
        prepare(root)
    elif mode == "train":
        train(root)
    else:
        raise SystemExit("Use bash as.sh {env.config|download|data.prepare|train}")
