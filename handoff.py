import argparse
import json
import logging
import os
from pathlib import Path
import sys

import fast
import slow

TAG = fast.TAG
STAGE2 = "STAGE2_INDEX.json"
PACKS = "PACKS_INDEX.json"
REPLAY = "REPLAY_INDEX.json"
SAWYER = "SPINDLE_SAWYER_INDEX.json"
SAWYER_WEIGHT = "spindle/mg/offline/Sawyer.pt"
SAWYER_FILES = {"spindle_sawyer": [SAWYER_WEIGHT]}
REPLAY_FILES = {"replay": ["base_replay.json"]}
PACK_FILES = {"packs": [f"packs/{task}/{name}" for task in fast.TASKS
                         for name in ("manifest.json", "fit_stats_singletask.json")]}
require = fast.require


def direct():
    for key in tuple(os.environ):
        if key.lower() in ("http_proxy", "https_proxy", "all_proxy"):
            del os.environ[key]
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = "*"


def source_dir():
    if os.environ.get("WORK_ROOT"):
        return fast.source_root()
    cwd = Path(os.environ.get("PWD") or os.getcwd())
    if not cwd.samefile(Path.cwd()):
        cwd = Path.cwd()
    require(cwd.parts[-4:] == ("Code", "Research", "ModelArch", "ActionSketch"),
            "Use the original checkout or pass --run-dir")
    base = Path("/mnt/bn/bi-nas") / cwd.parents[3].name / "Data/Research/ZHOURU1"
    return base / ("work_h100_" + TAG) / "baselines_work" / TAG


def batch_groups(offline):
    groups = fast.layout(offline)
    groups["run"].remove("train_only_manifest.json")
    return groups


def fast_plan(root):
    if (root / "train_only_manifest.json").is_file():
        groups, files = fast.local_plan(root)
        return fast.INDEX, groups, files
    present = [(root / n).is_file() for n in fast.SPINDLE]
    require(all(present) or not any(present), "Only one offline SPINDLE weight exists")
    groups, files = fast.local_plan(root, batch_groups(all(present)))
    return STAGE2, groups, files


def pack_plan(root):
    files = {}
    for task in fast.TASKS:
        docs = []
        for filename in ("manifest.json", "fit_stats_singletask.json"):
            rel = f"packs/{task}/{filename}"
            path = root / rel
            require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= fast.MAX_JSON,
                    f"Missing or invalid pack file: {rel}")
            state = fast.sig(path.stat())
            raw = path.read_bytes()
            docs.append(fast.document(raw, rel))
            files[rel] = state, raw
        manifest, stats = docs
        digest = manifest.get("manifest_sha256")
        norm = stats.get("normalizer_sha256")
        unsigned = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        require(digest == fast.sha(json.dumps(unsigned, sort_keys=True, ensure_ascii=False).encode())
                and stats.get("manifest_sha256") == digest and isinstance(norm, str) and len(norm) == 64,
                f"Invalid manifest or stats identity: {task}")
        require((len(manifest.get("tasks", [])) == 24 if task == "rc24" else manifest.get("tasks") == [task])
                and manifest.get("action_dim") == (12 if task == "rc24" else 7), f"Wrong task: {task}")
        for kind in slow.KINDS:
            marker = root / slow.key(task, kind) / slow.RECEIPT
            if marker.is_file():
                r = json.loads(marker.read_bytes())
                require((r["manifest_sha256"], r["normalizer_sha256"]) == (digest, norm),
                        f"Pack conflicts with {task}/{kind} receipt")
    return files


def export(root, api, mode, workers):
    require((root / "slow").is_dir() and (root / "contract.json").is_file(), f"Wrong run: {root}")
    fast.document((root / "contract.json").read_bytes(), "contract.json")
    errors = []
    def attempt(label, fn):
        try:
            fn()
        except Exception as ex:
            print(f"FAILED {label}: {describe(ex)}", flush=True)
            errors.append(label)

    def packs():
        files = pack_plan(root)
        print(f"PACKS {len(files)} JSON files", flush=True)
        if api is not None:
            fast.upload(api, root, PACK_FILES, files, workers, index_name=PACKS)

    def replay():
        if (root / "base_replay.json").is_file():
            groups, files = fast.local_plan(root, REPLAY_FILES)
            require(json.loads(files["base_replay.json"][1])["total"]["episodes"] == 1200,
                    "Incomplete paired replay audit")
            if api is not None:
                fast.upload(api, root, groups, files, workers, index_name=REPLAY)

    def send_slow():
        jobs = slow.expected_jobs(root, None)
        pairs, invalid = slow.inventory(root, jobs)
        for rel, raw, *_ in pairs:
            fast.document(raw, rel)
        if api is not None and pairs:
            count = slow.upload(api, root, pairs, workers=workers)
            require(count == len(pairs), f"Only {count}/{len(pairs)} Slow files verified")
        core = sum("/csdw_42/" not in pair[0] for pair in pairs)
        print(f"SLOW core={core}/26 csdw={len(pairs)-core}/{len(jobs)-26}", flush=True)
        require(not invalid and core == 26, "Missing or invalid Slow outputs. See PENDING and INVALID above.")
        if (root / "train_only_manifest.json").is_file():
            require(len(jobs) == len(pairs), "Final run missing CSDW weights")

    def sawyer():
        weight = root / SAWYER_WEIGHT
        if weight.is_file():
            groups, files = fast.local_plan(root, SAWYER_FILES)
            if api is not None:
                fast.upload(api, root, groups, files, workers, index_name=SAWYER)
        elif (root / "train_only_manifest.json").is_file() and json.loads(
                (root / "train_only_manifest.json").read_bytes()).get("spindle_offline_trained") is True:
            raise fast.TransferError("Missing offline SPINDLE for Sawyer: " + SAWYER_WEIGHT)
        else:
            print("PENDING optional", SAWYER_WEIGHT, flush=True)

    def send_fast():
        index, groups, files = fast_plan(root)
        if api is not None:
            fast.upload(api, root, groups, files, workers, index_name=index)
        if index == STAGE2:
            print("STAGE2 ONLY: rerun after CSDW and train_only_manifest.json", flush=True)

    if mode in ("all", "packs"):
        attempt("packs", packs)
        attempt("replay", replay)
    if mode in ("all", "slow"):
        attempt("slow", send_slow)
    if mode in ("all", "fast"):
        attempt("spindle_sawyer", sawyer)
        attempt("fast", send_fast)
    require(not errors, "Incomplete groups: " + ", ".join(errors))
    print(("HANDOFF OK " if api is not None else "LOCAL PLAN OK ") + mode, flush=True)


def restore(api, root, mode, workers, active_watcher=False):
    remote = fast.metadata(api)
    pending = []
    if mode in ("all", "packs"):
        fast.download(api, root, workers, index_name=PACKS, requested_groups=PACK_FILES)
        if REPLAY in remote:
            fast.download(api, root, workers, index_name=REPLAY, requested_groups=REPLAY_FILES)
    if mode in ("all", "slow"):
        expected = slow.expected_jobs(None, None)
        jobs = expected
        if active_watcher:
            print("Existing follow26 handles CMD and Motion. Restoring CSDW only.")
            jobs = [(t, k) for t, k in jobs if k == "csdw"]
        total = slow.download(api, root, jobs)
        print("SLOW downloaded or reused", total)
        current = slow.metadata(api)
        for task, kind in expected:
            rel = slow.key(task, kind) + "/" + slow.RECEIPT
            marker = root / rel
            if marker.is_file():
                raw = marker.read_bytes()
                name, size, digest = slow.parse(raw, task, kind)
                path = root / name
                if (current.get(rel) == (len(raw), fast.sha(raw)) and current.get(name) == (size, digest)
                        and path.is_file() and path.stat().st_size == size):
                    continue
            pending.append((task, kind))
    if mode in ("all", "fast"):
        if SAWYER in remote:
            fast.download(api, root, workers, index_name=SAWYER, requested_groups=SAWYER_FILES)
        if fast.INDEX in remote:
            fast.download(api, root, workers)
        else:
            require(STAGE2 in remote, "Wait for STAGE2_INDEX.json or FAST_INDEX.json")
            fast.download(api, root, workers, index_name=STAGE2, requested_groups=batch_groups)
            print("STAGE2 restored. Final training manifest not published yet.")
    if pending:
        contract = root / "contract.json"
        final = fast.INDEX in remote
        if contract.is_file() and str(json.loads(contract.read_bytes()).get("rc_include_csdw")).lower() == "false":
            pending = [j for j in pending if j != ("rc24", "csdw")]
        if pending:
            print("Not restored:", ", ".join(slow.key(t, k) for t, k in pending))
        require(not any(k != "csdw" or final for _, k in pending),
                "Slow restore incomplete. Rerun after the uploader and follow26 finish.")


def watcher(root):
    pidfile = root.parent / ".slow-transfer/follow26.pid"
    if not pidfile.is_file():
        return False
    try:
        pid = int(pidfile.read_text().strip())
        return b'follow26.py' in Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, ValueError):
        return False


def describe(ex):
    if isinstance(ex, (fast.TransferError, slow.TransferError, FileNotFoundError, PermissionError)):
        return str(ex)
    code = getattr(getattr(ex, "response", None), "status_code", None)
    return type(ex).__name__ + (f" HTTP {code}" if code else "")


def main():
    direct()
    logging.disable(logging.CRITICAL)
    p = argparse.ArgumentParser(description="ModelScope handoff for the fixed H100 run")
    p.add_argument("action", choices=("upload", "list", "download", "status"))
    p.add_argument("--only", choices=("all", "slow", "packs", "fast"), default="all")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    p.add_argument("--run-dir", type=Path)
    a = p.parse_args()
    try:
        print("PUBLIC MODEL", fast.REPO, "run", TAG, "direct", flush=True)
        if a.action in ("list", "upload"):
            root = (a.run_dir or source_dir()).expanduser().resolve()
            print("SOURCE", root, flush=True)
            require((root / "contract.json").is_file(), f"Missing contract in {root}")
            api = fast.connect(True) if a.action == "upload" else None
            export(root, api, a.only, a.workers)
        else:
            api = fast.connect(False)
            if a.action == "status":
                remote = fast.metadata(api)
                md = slow.metadata(api)
                for kind in slow.KINDS:
                    pending = [t for t in slow.TASKS if slow.key(t, kind) + "/" + slow.RECEIPT not in md]
                    print(kind, "without receipt", pending)
                print("indices", [name for name in (PACKS, REPLAY, SAWYER, STAGE2, fast.INDEX) if name in remote])
            else:
                root = (a.run_dir or Path.cwd() / "baselines_work" / TAG).expanduser().resolve()
                restore(api, root, a.only, a.workers, watcher(root))
        return 0
    except Exception as ex:
        print("ERROR", describe(ex), file=sys.stderr)
        return 1
