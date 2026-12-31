#!/usr/bin/env python3
import argparse
import getpass
import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = "zhourun/Actionsketch"
TAG = "h100_f8d9769377a6404e8dabfe747e2d59c5_w8p8_retry1"
PREFIX = f"fast/{TAG}/"
TASKS = (
    "rc24", "CoffeePreparation_D1", "PickPlace_D0", "Kitchen_D1",
    "NutAssembly_D0", "ThreePieceAssembly_D2", "MugCleanup_D1",
    "HammerCleanup_D1", "StackThree_D1", "Threading_D2", "Coffee_D2",
    "Square_D2", "Stack_D1",
)
CANDIDATES = ("Dynamic", "DynamicV5", "Base", "V5")
COMMON = ("contract.json", "assets_provenance.json", "train_only_manifest.json")
SPINDLE = ("spindle/mg/offline/Panda.pt", "spindle/rc/offline/PandaOmron.pt")
INDEX = "FAST_INDEX.json"
GIB = 1 << 30
MAX_JSON = 4 << 20


class TransferError(Exception):
    pass


def require(ok, message):
    if not ok:
        raise TransferError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def task_files(task):
    folder = f"results/{task}/"
    variants = [
        "cmd_fresh", "cmd_stale_trained", *("cand/" + name for name in CANDIDATES),
        "cand/Dynamic_s43", "cand/Dynamic_s44", "no_wrist", "ungated", "grip_head",
        "ref_stale_trained", "tr16", "single_qr1", "live_kv", "motion_rpred",
    ]
    if task == "rc24":
        variants.append("zero_ctx")
    for variant in variants:
        path = folder + variant + "/"
        yield path + "fast_final.pt"
        if variant == "cand/Dynamic":
            for i in range(9):
                yield path + f"fast_peak_{i}.pt"
            yield path + "fast_soup.pt"
        yield path + "STAGE2_COMPLETE.json"
    for i in range(9):
        yield folder + f"a2c2/peak_{i}.pt"
    yield folder + "a2c2/final.pt"
    yield folder + "qfixed.json"
    yield folder + "diag_parity.json"


def layout(offline):
    groups = {task: list(task_files(task)) for task in TASKS}
    groups["run"] = [*(SPINDLE if offline else ()), *COMMON]
    return groups


def source_root():
    value = os.environ.get("WORK_ROOT")
    require(value, "Set WORK_ROOT to the original base path before the tag, or pass --run-dir")
    base = Path(value).expanduser()
    require(base.is_absolute(), "WORK_ROOT must be absolute")
    return base.with_name(base.name + "_" + TAG) / "baselines_work" / TAG


def checked_path(root, name):
    path = root / name
    require(path.resolve() == path, f"Unexpected link in {name}")
    return path


def document(raw, name):
    require(len(raw) <= MAX_JSON, f"Oversized JSON: {name}")
    require(not re.search(rb"(?:hf_|ghp_|ms-|github_pat_)[a-zA-Z0-9_-]{25,}", raw), f"Unexpected secret in {name}")
    obj = json.loads(raw)
    require(isinstance(obj, dict), f"Invalid JSON object: {name}")
    require(not re.search(rb'(?i)"(?:[a-z0-9_]*_)?(?:password|api_key|secret_key|authorization|token|credential|api_token)"\s*:', raw),
            f"Possible credential field in {name}")
    if name == "contract.json":
        require(obj.get("rc_mode") == "rc24" and obj.get("rc_action_mode") == "12d"
                and str(obj.get("smoke")) == "False", "Wrong run contract")
    elif name == "train_only_manifest.json":
        require(obj.get("phase") == "full_portfolio_train" and obj.get("primary_candidate") == "Dynamic"
                and set(obj.get("candidates", ())) == set(CANDIDATES)
                and set(obj.get("mg_tasks", ())) == set(TASKS[1:]) and obj.get("rc_mode") == "rc24"
                and type(obj.get("spindle_offline_trained")) is bool, "Expected this run's completed full portfolio")
    elif name.endswith("/STAGE2_COMPLETE.json"):
        require(obj.get("smoke_run") is False and obj.get("final_ckpt") == "fast_final.pt"
                and obj.get("global_step", 0) > 0, f"Unfinished Fast output: {name}")
    return obj


def sig(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def local_plan(root, groups=None):
    require(root.is_dir(), "Run directory not found")
    if groups is None:
        manifest = checked_path(root, COMMON[-1])
        require(manifest.is_file(), "Wait for the train-only run to finish: train_only_manifest.json is missing")
        offline = document(manifest.read_bytes(), COMMON[-1])["spindle_offline_trained"]
        groups = layout(offline)
    files, missing = {}, []
    for task, names in groups.items():
        total = 0
        for name in names:
            p = checked_path(root, name)
            if not p.is_file() or not (size := p.stat().st_size):
                missing.append(name)
                continue
            require(size <= (512 << 20 if name.endswith(".pt") else MAX_JSON), f"Unexpected size: {name}")
            state = sig(p.stat())
            raw = None
            if name.endswith(".json"):
                raw = p.read_bytes()
                document(raw, name)
            files[name] = state, raw
            total += size
        print(f"PLAN {task} {total/GIB:.3f} GiB", flush=True)
    require(not missing, f"Missing {len(missing)} required outputs: {', '.join(missing[:6])}")
    print(f"PLAN {sum(n.endswith('.pt') for n in files)} weights {len(files)} files "
          f"{sum(s[2] for s, _ in files.values())/GIB:.3f} GiB", flush=True)
    return groups, files


def known_digests(root, files):
    out = {}
    for stage in ("benchmark_train", "kitchen_train", "kitchen_cmd_train", "kitchen_motion_42_train",
                  "kitchen_post_train", "spindle_offline"):
        for marker in (root / "cluster_queue" / stage).glob("*.done"):
            stamp = marker.stat()
            if marker.is_symlink() or stamp.st_size > MAX_JSON:
                continue
            try:
                record = json.loads(marker.read_bytes())
                for name, digest in record.get("output_sha256", {}).items():
                    if (name in files and name.endswith(".pt") and re.fullmatch("[a-f0-9]{64}", digest)
                            and record["outputs"].get(name) == files[name][0][2]
                            and max(files[name][0][3:]) <= stamp.st_mtime_ns):
                        out[name] = digest
            except (ValueError, AttributeError, KeyError, TypeError):
                continue
    return out


def connect(write):
    from modelscope_hub import HubApi
    token = ""
    if write:
        token = os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
        if not token and sys.stdin.isatty():
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                token = getpass.getpass("ModelScope write token (hidden): ").strip()
        require(token, "Enter the write token interactively or set MODELSCOPE_API_TOKEN")
    api = HubApi(endpoint="https://www.modelscope.cn", token=token)
    info = api.get_model(REPO)
    require(info.get("id") == REPO and info.get("private") is False and info.get("visibility") == "public",
            "Expected public model repository")
    return api


def client_pool(api):
    from modelscope_hub import HubApi
    local = threading.local()

    def get():
        if not hasattr(local, "api"):
            local.api = HubApi(endpoint=api._config.endpoint, token=api._config.token)
        return local.api

    return get


def metadata(api):
    entries = api.legacy.list_repo_files(REPO, "model", revision="master", recursive=True, root=PREFIX.rstrip("/"))
    table = {}
    for item in entries:
        if (item.get("Type") or item.get("type")) == "tree":
            continue
        path = (item.get("Path") or item.get("path") or "").lstrip("/")
        if path.startswith(PREFIX):
            table[path[len(PREFIX):]] = (int(item.get("Size") or item.get("size") or 0),
                                         item.get("Sha256") or item.get("sha256") or item.get("BlobId"))
    return table


def manager(api):
    from modelscope_hub._upload import UploadManager
    return UploadManager(api.legacy, api._config, api.openapi, create_repo_fn=None)


def operation(api, name, data, digest, size):
    from modelscope_hub._upload import _upload_mode
    mode = _upload_mode(name, size, "model")
    m = manager(api)
    if mode == "lfs":
        dest = api.legacy.validate_blobs(repo_id=REPO, repo_type="model", objects=[{"oid": digest, "size": size}])
        require(digest in dest, "No LFS response")
        if dest[digest] is not None:
            m._upload_blob(repo_id=REPO, repo_type="model", sha256=digest, size=size,
                           data=data, pre_validated=dest[digest], disable_tqdm=True)
    return m._build_operation(path_in_repo=PREFIX + name, path_or_fileobj=data,
                              hash_info={"file_size": size, "file_hash": digest}, upload_mode=mode, is_uploaded=True)


def retry(fn):
    for delay in (0, 2, 6):
        if delay:
            time.sleep(delay)
        try:
            return fn()
        except TransferError:
            raise
        except Exception:
            if delay == 6:
                raise


def commit(api, changes, label):
    if changes:
        manager(api)._commit_with_retry(repo_id=REPO, repo_type="model", operations=changes,
                                        commit_message="Fast export " + label, revision="master")


def index_bytes(inventory):
    return (json.dumps({"tag": TAG, "files": inventory}, sort_keys=True, separators=(",", ":")) + "\n").encode()


def verify_remote(api, expected):
    for delay in (0, 2, 5, 10):
        if delay:
            time.sleep(delay)
        remote = metadata(api)
        missing = [k for k, v in expected.items() if remote.get(k) != v]
        if not missing:
            return
    raise TransferError(f"Remote listing does not match {len(missing)} files including {missing[0]}. Rerun upload.")


def upload(api, root, groups, files, workers, *, index_name=INDEX):
    remote = metadata(api)
    get = client_pool(api)
    digests = known_digests(root, files)
    uploaded = {}
    start = time.monotonic()
    print(f"UPLOAD workers={workers} existing={len(remote)} no local staging", flush=True)

    def one(name):
        path = root / name
        state, data = files[name]
        require(sig(path.stat()) == state, f"Source changed: {name}")
        size = state[2]
        digest = digests.get(name)
        if digest and remote.get(name) == (size, digest):
            return name, (size, digest), None
        if data is None and not digest:
            data = path.read_bytes()
        if data is not None:
            digest = sha(data)
        identity = size, digest
        require(name not in remote or remote[name] == identity, f"Remote conflict: {name}")
        if name in remote:
            return name, identity, None
        require(index_name not in remote, "Remote export already sealed with a different inventory")
        op = retry(lambda: operation(get(), name, data if data is not None else path, digest, size))
        require(sig(path.stat()) == state, f"Source changed: {name}")
        return name, identity, op

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for task, names in groups.items():
            pending = {pool.submit(one, n): n for n in names}
            ops = []
            for f in as_completed(pending):
                try:
                    name, identity, op = f.result()
                except BaseException:
                    for item in pending:
                        item.cancel()
                    print("FAILED", pending[f], file=sys.stderr)
                    raise
                uploaded[name] = identity
                if op:
                    ops.append(op)
            commit(api, ops, task)
            print(f"COMMITTED {task} new={len(ops)} skip={len(names)-len(ops)} "
                  f"total={len(uploaded)}/{len(files)} elapsed_s={time.monotonic()-start:.0f}", flush=True)
    verify_remote(api, uploaded)
    raw = index_bytes(uploaded)
    identity = len(raw), sha(raw)
    if index_name not in remote:
        commit(api, [operation(api, index_name, raw, identity[1], identity[0])], "complete")
    else:
        require(remote[index_name] == identity, "Different completion index")
    verify_remote(api, {index_name: identity})
    print(f"UPLOAD COMPLETE {len(uploaded)} files + {index_name}", flush=True)


def download(api, root, workers, task=None, *, index_name=INDEX, requested_groups=None):
    remote = metadata(api)
    require(index_name in remote, f"Export not ready: {index_name}")
    require(0 < remote[index_name][0] <= MAX_JSON, "Invalid remote index length")
    get = client_pool(api)
    root.mkdir(parents=True, exist_ok=True)
    tmp = checked_path(root, ".fast_ms_partial")
    tmp.mkdir(mode=0o700, exist_ok=True)
    if os.name == "posix":
        require(tmp.stat().st_uid == os.getuid() and not tmp.stat().st_mode & 0o077, "Use private staging")
    require(not any(p.is_symlink() for p in tmp.rglob("*")), "Unexpected link in local download staging")

    def fetch(name):
        size, digest = remote[name]
        require(0 < size <= (512 << 20 if name.endswith(".pt") else MAX_JSON)
                and re.fullmatch("[0-9a-f]{64}", digest or ""), f"Bad remote metadata: {name}")
        path = Path(retry(lambda: get().download_file(
            REPO, "model", PREFIX + name, revision="master", local_dir=tmp,
            file_size=size, expected_sha256=digest)))
        require(path.resolve() == tmp / PREFIX / name and path.stat().st_size == size,
                f"Wrong download result: {name}")
        return path

    raw = fetch(index_name).read_bytes()
    require(sha(raw) == remote[index_name][1], "Invalid completion index")
    index = json.loads(raw)
    require(index.get("tag") == TAG, "Wrong run")
    records = index["files"]
    groups = requested_groups if requested_groups is not None else layout(SPINDLE[0] in records)
    if callable(groups):
        groups = groups(SPINDLE[0] in records)
    expected = {n for names in groups.values() for n in names}
    require(set(records) == expected, "Index does not match the full training recipe")
    for n in expected:
        require(remote.get(n) == tuple(records[n]), f"Export incomplete or changed: {n}")

    def one(name):
        path = checked_path(root, name)
        length, digest = remote[name]
        stamp = path.with_name(f".{path.name}.sha256")
        require(not stamp.is_symlink(), f"Unexpected local receipt link: {name}")
        existed = path.exists()
        if existed:
            st = sig(path.stat())
            require(st[2] == length, f"Local file differs, will not overwrite: {name}")
            saved = None
            if name.endswith(".pt") and stamp.is_file():
                try:
                    saved = json.loads(stamp.read_bytes())
                except ValueError:
                    pass
            if saved == [list(st), digest]:
                return 0
            require(sha(path.read_bytes()) == digest and sig(path.stat()) == st,
                    f"Local conflict, will not overwrite: {name}")
        else:
            part = fetch(name)
            if os.name == "nt":
                os.rename(part, path)
            else:
                os.link(part, path)
                part.unlink()
        if name.endswith(".pt"):
            temp = stamp.with_name(stamp.name + "." + uuid.uuid4().hex)
            temp.write_text(json.dumps([sig(path.stat()), digest]), encoding="ascii")
            os.replace(temp, stamp)
        return 0 if existed else length

    total = count = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for label, names in groups.items():
            if task and label not in (task, "run"):
                continue
            if task and label == "run":
                names = [n for n in names if n != COMMON[-1]]
            for parent in {Path(n).parent for n in names}:
                checked_path(root, parent).mkdir(parents=True, exist_ok=True)
            for ext in (".pt", ".json"):
                batch = [n for n in names if n.endswith(ext)]
                futures = {pool.submit(one, n): n for n in batch}
                for f in as_completed(futures):
                    try:
                        total += f.result()
                    except BaseException:
                        for future in futures:
                            future.cancel()
                        print("FAILED", futures[f], file=sys.stderr)
                        raise
                    count += 1
            print(f"READY {label} files={count} new={total/GIB:.3f} GiB", flush=True)
    print(f"DOWNLOAD COMPLETE {task or 'all'} {count} files in {root}", flush=True)


def main():
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description="Transfer the completed Stage 2 portfolio only")
    parser.add_argument("action", choices=("list", "upload", "download", "status"))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--task", choices=TASKS, help="Download one task only")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    args = parser.parse_args()
    if args.task and args.action != "download":
        parser.error("--task is download-only")
    print(f"PUBLIC ModelScope model {REPO} master {PREFIX}", flush=True)
    if args.action == "status":
        entries = metadata(connect(False))
        print(f"files={len(entries)} complete_index={int(INDEX in entries)}")
        return
    if args.action == "download":
        root = args.run_dir or Path.cwd() / "baselines_work" / TAG
        print(f"DOWNLOAD workers={args.workers} root={root}", flush=True)
        download(connect(False), root.expanduser().resolve(), args.workers, args.task)
        return
    root = (args.run_dir or source_root()).expanduser().resolve()
    print(f"SOURCE {root}", flush=True)
    groups, files = local_plan(root)
    if args.action == "upload":
        upload(connect(True), root, groups, files, args.workers)


if __name__ == "__main__":
    try:
        main()
    except TransferError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        sys.exit(2)
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        print(f"ERROR {type(exc).__name__} HTTP {status} (check paths, network and model access)", file=sys.stderr)
        sys.exit(1)
