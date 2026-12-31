import base64
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
from unittest.mock import patch
import zipfile

tool = Path(__file__).resolve().with_name("fast.pyz")
sys.path.insert(0, str(tool))
from modelscope_hub import HubApi, _upload
from modelscope_hub._legacy_api import LegacyClient

m = types.ModuleType("fast")
exec(compile(zipfile.ZipFile(tool).read("__main__.py"), "fast.py", "exec"), vars(m))
api = HubApi(endpoint="https://www.modelscope.cn", token="")
blobs, data, counts = {}, {}, {}
lock = threading.Lock()
active = peak = 0
fail = False


def validate(client, repo_id, repo_type, objects):
    assert repo_type == "model" and repo_id == m.REPO
    return {o["oid"]: None if o["oid"] in blobs else o["oid"] for o in objects}


def put(client, upload_url, data, size):
    global active, peak
    with lock:
        active += 1
        peak = max(active, peak)
    try:
        if fail:
            raise m.TransferError("injected disconnect")
        time.sleep(0.009)
        raw = b"".join(iter(lambda: data.read(65536), b""))
        assert len(raw) == size and hashlib.sha256(raw).hexdigest() == upload_url
        with lock:
            blobs[upload_url] = raw
    finally:
        with lock:
            active -= 1
    return {}


def commit(client, **kwargs):
    assert kwargs["repo_id"] == m.REPO and kwargs["repo_type"] == "model" and kwargs["revision"] == "master"
    for op in kwargs["operations"]:
        name = op["path"]
        assert name.startswith(m.PREFIX) and name not in data
        if op["type"] == "lfs":
            data[name] = blobs[op["sha256"]]
        else:
            data[name] = base64.b64decode(op["content"])
    return {}


def listing(client, repo, repo_type, revision, recursive, root):
    assert (repo, repo_type, revision, recursive, root) == (m.REPO, "model", "master", True, m.PREFIX[:-1])
    return [{"Path": k, "Type": "blob", "Size": len(v), "Sha256": m.sha(v)} for k, v in data.items()]


def fetch(client, repo, repo_type, name, revision, local_dir, expected_sha256, file_size):
    assert repo == m.REPO and repo_type == "model" and file_size == len(data[name])
    assert expected_sha256 == m.sha(data[name])
    path = local_dir / name
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(data[name])
    return path


def fixture(root):
    for task, names in m.layout(True).items():
        marker = dict(outputs={}, output_sha256={})
        for name in names:
            p = root / name
            p.parent.mkdir(exist_ok=True, parents=True)
            doc = {}
            if name.endswith("STAGE2_COMPLETE.json"):
                doc = dict(smoke_run=False, global_step=15000, final_ckpt="fast_final.pt")
            if name == "train_only_manifest.json":
                doc = dict(phase="full_portfolio_train", primary_candidate="Dynamic", candidates=list(m.CANDIDATES),
                           rc_mode="rc24", mg_tasks=list(m.TASKS[1:]), spindle_offline_trained=True)
            if name == "contract.json":
                doc = dict(smoke="False", rc_action_mode="12d", rc_mode="rc24")
            raw = name.encode() * 30 if name.endswith(".pt") else json.dumps(doc).encode()
            p.write_bytes(raw)
            if task != "rc24":
                marker["outputs"][name] = len(raw)
                marker["output_sha256"][name] = m.sha(raw)
        dest = root / "cluster_queue/benchmark_train" / (task + ".done")
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_text(json.dumps(marker))
    (root / "results/rc24/wrist.npy").write_bytes(b"not a checkpoint")
    (root / "results/rc24/cmd_fresh/.scratch.tmp").write_bytes(b"not a checkpoint")
    (root / "slow").mkdir()
    (root / "slow/model.pt").write_bytes(b"not fast")


@contextlib.contextmanager
def rejected():
    try:
        yield
    except m.TransferError:
        return
    raise AssertionError("Expected a refusal")


def test():
    global fail
    with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
        root = Path(directory).resolve() / "src"
        dst = root.parent / "dst"
        fixture(root)
        for cls, name, fn in ((LegacyClient, "validate_blobs", validate), (LegacyClient, "upload_blob", put),
                              (LegacyClient, "list_repo_files", listing), (LegacyClient, "create_commit", commit),
                              (HubApi, "download_file", fetch)):
            stack.enter_context(patch.object(cls, name, fn))
        net = stack.enter_context(patch("requests.sessions.Session.request", side_effect=AssertionError("network")))
        stack.enter_context(patch.object(_upload, "_compute_file_hash", side_effect=AssertionError("pre-hash")))
        actual = io.open
        def count_open(file, *args, **kwargs):
            if isinstance(file, (str, Path)) and str(file).endswith(".pt") and Path(file).is_relative_to(root):
                with lock:
                    counts[str(file)] = counts.get(str(file), 0) + 1
            return actual(file, *args, **kwargs)
        old_read = Path.read_bytes
        def count_read(path):
            if path.suffix == ".pt" and path.is_relative_to(root):
                with lock:
                    counts[str(path)] = counts.get(str(path), 0) + 1
            return old_read(path)
        with patch("builtins.open", count_open), patch.object(Path, "read_bytes", count_read):
            groups, rows = m.local_plan(root)
            assert not counts and len(rows) == 709
            assert sum(n.endswith(".pt") for n in rows) == 471
            fail = True
            with rejected():
                m.upload(api, root, groups, rows, 6)
            assert not data
            with rejected():
                m.download(api, dst, 6)
            fail = False
            counts.clear()
            m.upload(api, root, groups, rows, 6)
            assert max(counts.values()) == 1 and len(counts) == 471 and peak == 6, (max(counts.values()),len(counts),peak)
            assert len(data) == 710 and m.PREFIX + m.INDEX in data
            assert set(data) == {m.PREFIX + n for n in (*rows, m.INDEX)}
            counts.clear()
            m.upload(api, root, groups, rows, 6)
            assert all("rc24" in name for name in counts)
        m.download(api, dst, 6, "rc24")
        assert (dst / "results/rc24/cmd_fresh/fast_final.pt").is_file()
        assert not (dst / "train_only_manifest.json").exists()
        m.download(api, dst, 6)
        m.download(api, dst, 6)
        assert all((dst / n).read_bytes() == (root / n).read_bytes() for n in rows)
        p = "results/rc24/cmd_fresh/fast_final.pt"
        (dst / p).write_bytes(b"x" * (dst / p).stat().st_size)
        with rejected():
            m.download(api, dst, 6)
        data[m.PREFIX + p] = b"y" * len(data[m.PREFIX + p])
        with rejected():
            m.upload(api, root, groups, rows, 6)
        x = root / "results/Kitchen_D1/cmd_fresh/fast_final.pt"
        x.write_bytes(b"w" * x.stat().st_size)
        os.utime(x, ns=(x.stat().st_atime_ns, x.stat().st_mtime_ns + 2000000000))
        _, changed = m.local_plan(root)
        assert x.relative_to(root).as_posix() not in m.known_digests(root, changed)
        (root / p).unlink()
        with rejected():
            m.local_plan(root)
        assert not net.called
    print("PASS 709 files plus index; single-pass, 6 workers, interrupted upload, rerun, full and partial restore, conflicts")


if __name__ == "__main__":
    test()
