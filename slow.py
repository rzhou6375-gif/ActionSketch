#!/usr/bin/env python3
"""Transfer all completed Slow finals for a single run. No training imports."""
import argparse
import getpass
import hashlib
import json
import os
import re
import sys
import threading
import time
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

UPLOAD_WORKERS = 6
TAG = "h100_f8d9769377a6404e8dabfe747e2d59c5_w8p8_retry1"
REPO = "zhourun/Actionsketch"
KINDS = ("cmd", "motion", "csdw")
TASKS = (
    "HammerCleanup_D1", "ThreePieceAssembly_D2", "NutAssembly_D0", "StackThree_D1",
    "Threading_D2", "Coffee_D2", "Square_D2", "Stack_D1", "MugCleanup_D1",
    "CoffeePreparation_D1", "PickPlace_D0", "Kitchen_D1", "rc24",
)
RECEIPT = "TRAINING_COMPLETE.json"


class TransferError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise TransferError(message)


def key(task, kind):
    return f"slow/{task}/{kind}_42"


def parse(raw, task, kind):
    require(len(raw) <= 4 << 20, "Oversized receipt")
    r = json.loads(raw)
    n = r["max_steps"]
    require(type(n) is int and n == r["successful_steps"] and
            (n == 75000 if task == "rc24" else 6000 <= n <= 16000),
            "Wrong schedule or unfinished Slow")
    require(r["seed"] == 42 and r["target_type"] == ("cmd" if kind == "csdw" else kind) and r["smoke_run"] is False
            and r["use_csdw_weights"] is (kind == "csdw") and r["allow_tf32"] is False,
            "Wrong type, seed or training protocol")
    require(r.get("fold_tag", "full") == "full", "Wrong training split")
    name = f"steps_{n}_pytorch_model.pt"
    size = r["final_ckpt_size"]
    digest = r["final_ckpt_sha256"]
    require(r["final_ckpt_name"] == name and type(size) is int and size > 0 and
            re.fullmatch("[a-f0-9]{64}", digest), "Invalid final checkpoint identity")
    return f"{key(task, kind)}/checkpoints/{name}", size, digest


def source_pair(root, task, kind):
    rel = f"{key(task, kind)}/{RECEIPT}"
    marker = root / rel
    try:
        stat = marker.stat()
    except FileNotFoundError:
        return None
    require(marker.is_file() and not marker.is_symlink() and stat.st_size <= 4 << 20,
            "Missing or invalid completion receipt")
    raw = marker.read_bytes()
    name, size, digest = parse(raw, task, kind)
    path = root / name
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == size,
            "Missing or incomplete final weight")
    for p in (marker, path):
        require(p.resolve() == root.resolve() / p.relative_to(root), "Unexpected source symlink")
    return rel, raw, name, size, digest


def source_root():
    checkout = Path(os.environ.get("PWD") or os.getcwd())
    if not checkout.samefile(Path.cwd()):
        checkout = Path.cwd()
    require(checkout.parts[-4:] == ("Code", "Research", "ModelArch", "ActionSketch"),
            "Run from the ActionSketch project root or specify --run-dir")
    account = checkout.parents[3].name
    work = Path("/mnt/bn/pistis") / account / "DATASET" / "ZHOURU1"
    return work / f"work_h100_{TAG}" / "baselines_work" / TAG


def expected_jobs(root, task):
    rc_csdw = True
    if root is not None:
        require((root / "slow").is_dir(), f"Missing slow/ in {root}")
        contract = root / "contract.json"
        if contract.is_file():
            record = json.loads(contract.read_text(encoding="utf-8"))
            require(str(record.get("smoke", "False")).lower() != "true", "Smoke run is not eligible")
            rc_csdw = str(record.get("rc_include_csdw", "True")).strip().lower() not in ("false", "0")
            if not rc_csdw and (root / key("rc24", "csdw") / RECEIPT).is_file():
                rc_csdw = True
    return [(t, k) for k in KINDS for t in TASKS if (not task or task == t)
            and (t != "rc24" or k != "csdw" or rc_csdw)]


def inventory(root, jobs):
    found, invalid = [], []
    counts = {k: 0 for k in KINDS}
    print(f"SOURCE {root}")
    for t, k in jobs:
        try:
            pair = source_pair(root, t, k)
            if pair is None:
                print("PENDING", key(t, k))
                continue
            found.append(pair)
            counts[k] += 1
            print(f"READY {pair[2]}  {pair[3] / 2**30:.3f} GiB")
        except (OSError, ValueError, KeyError, TypeError) as e:
            invalid.append(key(t, k))
            print(f"INVALID {key(t, k)} {type(e).__name__}")
    detail = " ".join(f"{k}={counts[k]}/{sum(kind == k for _, kind in jobs)}" for k in KINDS)
    print(f"READY {len(found)}/{len(jobs)} {detail} invalid={len(invalid)} "
          f"size={sum(p[3] for p in found) / 2**30:.2f} GiB", flush=True)
    return found, invalid


def connect(write):
    logging.disable(logging.CRITICAL)
    from modelscope_hub import HubApi
    token = ""
    if write:
        token = os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
        if not token and sys.stdin.isatty():
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                token = getpass.getpass("ModelScope write token (hidden, not saved): ").strip()
        require(token, "Run interactively or inject MODELSCOPE_API_TOKEN as a secret")
    api = HubApi(endpoint="https://www.modelscope.cn", token=token)
    md = api.get_model(REPO)
    require(md.get("id") == REPO and md.get("private") is False and md.get("visibility") == "public",
            "Expected the specified public model repository")
    print(f"PUBLIC MODEL {REPO} master slow/", flush=True)
    return api


def metadata(api):
    items = api.legacy.list_repo_files(REPO, "model", revision="master", recursive=True, root="slow")
    table = {}
    for item in items:
        if (item.get("Type") or item.get("type")) == "tree":
            continue
        path = (item.get("Path") or item.get("path") or "").lstrip("/")
        require(path.startswith("slow/"), "Unexpected remote file path")
        size = int(item.get("Size") or item.get("size") or 0)
        sha = item.get("Sha256") or item.get("sha256") or item.get("BlobId")
        table[path] = (size, sha)
    return table


def upload_client(api):
    from modelscope_hub import HubApi
    return HubApi(endpoint=api._config.endpoint, token=api._config.token)


class RelocatedStream:
    def __init__(self, weight, size, expected):
        self.weight = weight
        self.digest = hashlib.sha256()
        self.size = size
        self.expected = expected

    def read(self, size):
        chunk = self.weight.read(size)
        self.digest.update(chunk)
        if self.weight.tell() == self.size:
            require(self.digest.hexdigest() == self.expected, "Source differs from completion record")
        return chunk


def send_one(api, source, path, length, digest, commit_lock, recorded_mtime=None):
    from modelscope_hub._upload import UploadManager, _upload_mode

    class Upload(UploadManager):
        def _commit_with_retry(self, **kw):
            with commit_lock:
                return super()._commit_with_retry(**kw)

    manager = Upload(api.legacy, api._config, api.openapi, create_repo_fn=None)
    message = f"Slow final {path}"
    if not path.endswith(".pt"):
        return manager.upload_file(REPO, "model", source, path, revision="master", commit_message=message,
                                   disable_tqdm=not sys.stderr.isatty())

    require(_upload_mode(path, length, "model") == "lfs", "Expected LFS weight")
    start = time.monotonic()
    print(f"START {path} size={length} prehash=off", flush=True)
    locations = api.legacy.validate_blobs(repo_id=REPO, repo_type="model",
                                          objects=[{"oid": digest, "size": length}])
    require(digest in locations, "Missing LFS upload response")
    url = locations[digest]
    if url is None:
        print(f"REUSE LFS {path}", flush=True)
    else:
        require(isinstance(url, str) and url, "Invalid LFS upload response")
        with open(source, "rb", buffering=8 << 20) as weight:
            before = os.fstat(weight.fileno())
            require(before.st_size == length, "Source size differs from completion record")
            stream = weight if recorded_mtime in (None, before.st_mtime_ns) else RelocatedStream(weight, length, digest)
            print(f"TRANSFER {path}", flush=True)
            manager._upload_blob(repo_id=REPO, repo_type="model", sha256=digest, size=length,
                                 data=stream, pre_validated=url, disable_tqdm=not sys.stderr.isatty(),
                                 tqdm_desc=path)
            if stream is not weight:
                require(stream.digest.hexdigest() == digest, "Relocated weight differs from completion record")
            after = os.fstat(weight.fileno())
            require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                    "Source changed during transfer")
        print(f"SENT {path} elapsed_s={time.monotonic()-start:.1f}", flush=True)
    operation = manager._build_operation(path_in_repo=path, path_or_fileobj=source,
                                         hash_info={"file_size": length, "file_hash": digest},
                                         upload_mode="lfs", is_uploaded=True)
    return manager._commit_with_retry(repo_id=REPO, repo_type="model", operations=[operation],
                                      commit_message=message, revision="master")


def upload(api, root, pairs, workers=UPLOAD_WORKERS):
    require(1 <= workers <= UPLOAD_WORKERS, "Invalid number of upload workers")
    paths = [path for pair in pairs for path in (pair[0], pair[2])]
    require(len(set(paths)) == len(paths), "Duplicate upload target")
    initial = metadata(api)
    clients = threading.local()
    commit_lock = threading.Lock()
    print(f"UPLOAD workers={workers} ready={len(pairs)} prehash=off", flush=True)

    def transfer(pair):
        rel, raw, name, size, digest = pair
        remote = initial
        files = ((name, size, digest, str(root / name)), (rel, len(raw), hashlib.sha256(raw).hexdigest(), raw))
        if any(path in remote and remote[path] != (length, sha) for path, length, sha, _ in files):
            print("CONFLICT refusing overwrite", rel, flush=True)
            return False
        for path, length, sha, source in files:
            if remote.get(path) == (length, sha):
                if path == name:
                    print(f"SKIP {name}", flush=True)
                continue
            if path in remote:
                print("CONFLICT refusing overwrite", path, flush=True)
                return False
            require((root / rel).read_bytes() == raw, f"Changed receipt: {rel}")
            if not hasattr(clients, "api"):
                clients.api = upload_client(api)
            send_one(clients.api, source, path, length, sha, commit_lock,
                     json.loads(raw).get("final_ckpt_mtime_ns") if path == name else None)
            for delay in (0, 1, 3, 6):
                if delay:
                    time.sleep(delay)
                remote = metadata(clients.api)
                if remote.get(path) == (length, sha):
                    break
            require(remote.get(path) == (length, sha), f"Remote verification failed: {path}")
        return True

    verified = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(transfer, pair): pair[2] for pair in pairs}
        for future in as_completed(pending):
            name = pending[future]
            try:
                ok = future.result()
            except TransferError as exc:
                print(f"FAILED {name} {exc}", file=sys.stderr, flush=True)
                continue
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                detail = f" HTTP {status}" if status is not None else ""
                print(f"FAILED {name} {type(exc).__name__}{detail}", file=sys.stderr, flush=True)
                continue
            if ok:
                verified += 1
                print(f"[{verified}/{len(pairs)}] VERIFIED {name}", flush=True)
    return verified


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_id(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def remember_download(path, identity, digest):
    stamp = path.with_name(f".{path.name}.sha256")
    temp = stamp.with_name(f"{stamp.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("x", encoding="ascii") as stream:
            json.dump([identity, digest], stream)
        os.replace(temp, stamp)
    except OSError:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def download(api, root, jobs):
    require(not root.is_symlink(), "Unexpected run directory link")
    root = root.resolve()
    incoming = root / ".slow_ms_partial"
    incoming.mkdir(parents=True, exist_ok=True, mode=0o700)
    require(not incoming.is_symlink(), "Unexpected staging link")
    if os.name == "posix":
        require(incoming.stat().st_uid == os.getuid() and not incoming.stat().st_mode & 0o077,
                "Use a private staging directory")
    require(not any(p.is_symlink() for p in incoming.rglob("*")), "Unexpected staging link")
    def get(rel):
        item = available[rel]
        require(re.fullmatch("[a-f0-9]{64}", item[1] or ""), "Missing SHA-256 on ModelScope")
        p = api.download_file(REPO, "model", rel, revision="master", local_dir=incoming,
                              expected_sha256=item[1], file_size=item[0])
        p = Path(p)
        require(p.resolve() == incoming / rel and p.is_file(), "Unexpected download location")
        return p
    receipts = [f"{key(t,k)}/{RECEIPT}" for t,k in jobs]
    available = metadata(api)
    finished = 0
    for (task, kind), rel in zip(jobs, receipts):
        entry = available.get(rel)
        if entry is None:
            print(f"PENDING {key(task,kind)}")
            continue
        require(entry[0] <= 4 << 20, "Oversized receipt")
        marker = root / rel
        tmp = marker if marker.is_file() else get(rel)
        require(tmp.resolve() == tmp, "Unexpected destination symlink")
        raw = tmp.read_bytes()
        require(entry == (len(raw), hashlib.sha256(raw).hexdigest()), f"Receipt mismatch: {rel}")
        name, size, digest = parse(raw, task, kind)
        require(available.get(name) == (size, digest), f"Remote weight mismatch: {name}")
        print(f"GET {name}", flush=True)
        path = root / name
        for p in (marker, path):
            require(p.resolve() == p, "Unexpected destination symlink")
        recorded = json.loads(raw).get("final_ckpt_mtime_ns")
        if path.exists():
            st = path.stat()
            require(st.st_size == size, f"Local size conflict: {path}")
            try:
                saved = json.loads(path.with_name(f".{path.name}.sha256").read_text(encoding="ascii"))
            except (OSError, ValueError):
                saved = None
            if saved != [file_id(st), digest]:
                require(sha_file(path) == digest and file_id(path.stat()) == file_id(st),
                        f"Local file does not match receipt: {path}")
                remember_download(path, file_id(st), digest)
        else:
            candidate = get(name)
            require(candidate.stat().st_size == size, f"Download size mismatch: {candidate}")
            if type(recorded) is int and recorded > 0:
                os.utime(candidate, ns=(candidate.stat().st_atime_ns, recorded))
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(candidate, path)
            candidate.unlink()
            remember_download(path, file_id(path.stat()), digest)
        if tmp != marker:
            os.link(tmp, marker)
            tmp.unlink()
        finished += 1
        print(f"  verified {finished}/{len(jobs)}", flush=True)
    return finished


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("list", "upload", "download"))
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, UPLOAD_WORKERS + 1), default=UPLOAD_WORKERS,
                   help="Concurrent weight uploads (default: %(default)s)")
    args = p.parse_args()
    if args.action == "download":
        jobs = expected_jobs(None, args.task)
        dest = args.run_dir or Path.cwd() / "baselines_work" / TAG
        count = download(connect(False), dest, jobs)
        print(f"DOWNLOADED {count}/{len(jobs)} planned from {REPO}/slow/")
        return 0 if count else 2
    root = args.run_dir or source_root()
    jobs = expected_jobs(root, args.task)
    pairs, invalid = inventory(root, jobs)
    if not pairs:
        return 2
    if args.action == "list":
        return 2 if invalid else 0
    print(f"Publishing the ready finals to PUBLIC ModelScope model {REPO}/slow/ only.", flush=True)
    count = upload(connect(True), root, pairs, workers=args.workers)
    print(f"UPLOADED_OR_VERIFIED {count}/{len(pairs)} ready, {count}/{len(jobs)} planned, invalid={len(invalid)}")
    return 0 if not invalid and count == len(pairs) else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if type(exc) in (TransferError, ValueError, FileNotFoundError, PermissionError, ModuleNotFoundError):
            print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        else:
            print(f"ERROR {type(exc).__name__} HTTP {status}. Check network, repository access and quota.", file=sys.stderr)
        sys.exit(1)
