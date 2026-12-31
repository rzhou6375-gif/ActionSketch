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
import zipfile
from unittest.mock import patch

tool = Path(__file__).resolve().with_name("eval.pyz")
sys.path.insert(0, str(tool))
from modelscope_hub import HubApi
from modelscope_hub import _upload
from modelscope_hub._legacy_api import LegacyClient

m = types.ModuleType("slow")
with zipfile.ZipFile(tool) as bundle:
    exec(compile(bundle.read("slow.py"), "slow.py", "exec"), vars(m))
data, blobs, observed = {}, {}, set()
state = threading.Lock()


def validate(client, repo_id, repo_type, objects):
    assert repo_type == "model" and repo_id == m.REPO
    return {obj["oid"]: obj["oid"] for obj in objects}


def put(client, upload_url, data, size):
    blob = b"".join(iter(lambda: data.read(65536), b""))
    assert len(blob) == size and hashlib.sha256(blob).hexdigest() == upload_url
    with state:
        blobs[upload_url] = blob
    return {}


def commit(client, **kw):
    assert kw["repo_type"] == "model" and kw["repo_id"] == m.REPO and kw["revision"] == "master"
    for op in kw["operations"]:
        path = op["path"]
        assert path.startswith("slow/")
        assert len(path.split("/")) in (4, 5)
        with state:
            assert path not in data
            if op["type"] == "lfs":
                data[path] = blobs[op["sha256"]]
            else:
                raw = base64.b64decode(op["content"])
                info = json.loads(raw)
                weight = path.rsplit("/", 1)[0] + "/checkpoints/" + info["final_ckpt_name"]
                assert weight in observed
                assert hashlib.sha256(data[weight]).hexdigest() == info["final_ckpt_sha256"]
                data[path] = raw
    return {}


def files(client, repo, repo_type, revision, recursive, root):
    assert repo == m.REPO and repo_type == "model" and root == "slow" and revision == "master"
    with state:
        snapshot = data.copy()
        observed.update(snapshot)
    return [{"Path": n, "Size": len(b), "Type": "blob", "Sha256": hashlib.sha256(b).hexdigest()}
            for n, b in snapshot.items()]


def download(repo, repo_type, rel, revision, local_dir, expected_sha256, file_size):
    assert repo == m.REPO and repo_type == "model"
    assert expected_sha256 == hashlib.sha256(data[rel]).hexdigest() and file_size == len(data[rel])
    p = local_dir / rel
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_bytes(data[rel])
    return p


def receipt(root, task, kind):
    folder = root / m.key(task, kind)
    steps = 75000 if task == "rc24" else 10357
    name = f"steps_{steps}_pytorch_model.pt"
    weight = folder / "checkpoints" / name
    weight.parent.mkdir(parents=True, exist_ok=True)
    b = (str(weight).encode() * 2100)
    weight.write_bytes(b)
    (weight.parent / ".tmp").write_bytes(b"ignore")
    (weight.parent / "steps_50_pytorch_model.pt").write_bytes(b"ignore")
    (folder / m.RECEIPT).write_text(json.dumps(dict(
        final_ckpt_name=name, final_ckpt_size=len(b), final_ckpt_sha256=hashlib.sha256(b).hexdigest(),
        final_ckpt_mtime_ns=weight.stat().st_mtime_ns,
        max_steps=steps, successful_steps=steps, seed=42, smoke_run=False, allow_tf32=False,
        target_type="motion" if kind == "motion" else "cmd", use_csdw_weights=kind == "csdw", fold_tag="full",
    )))
    return weight


def single_pass_test(api, root, pairs):
    original_hash = _upload._compute_file_hash
    original_open = open
    reads, starts = {}, []

    def forbid_prehash(obj, *args, **kw):
        assert isinstance(obj, bytes) and len(obj) < 4096
        return original_hash(obj, *args, **kw)

    def observe_open(path, *args, **kw):
        if str(path).endswith(".pt"):
            assert str(path) not in starts
            starts.append(str(path))
        return original_open(path, *args, **kw)

    def observe_put(client, upload_url, data, size):
        assert starts[-1] == data._file.name
        assert data._file.tell() == 0
        assert not reads.get(upload_url)
        result = put(client, upload_url, data, size)
        reads[upload_url] = data.bytes_read
        return result

    def reuse(client, repo_id, repo_type, objects):
        return {obj["oid"]: None for obj in objects}

    p, q, r = pairs
    remote_copy = (root / q[2]).read_bytes()
    with patch.object(_upload, "_compute_file_hash", forbid_prehash), patch("builtins.open", observe_open), patch(
            "io.open", observe_open), patch.object(LegacyClient, "upload_blob", observe_put):
        assert m.upload(api, root, [p]) == 1
        assert reads == {p[4]: p[3]} and starts == [str(root / p[2])]
        assert m.upload(api, root, [p]) == 1
        del data[p[0]]
        assert m.upload(api, root, [p]) == 1
        with patch.object(LegacyClient, "validate_blobs", return_value={}):
            with contextlib.redirect_stderr(io.StringIO()):
                assert m.upload(api, root, [q]) == 0
            assert q[2] not in data and q[0] not in data
        with patch.object(LegacyClient, "validate_blobs", reuse):
            blobs[q[4]] = remote_copy
            assert m.upload(api, root, [q]) == 1
        assert reads == {p[4]: p[3]} and len(starts) == 1
        def short_put(client, upload_url, data, size):
            data.read(32)
            return {}
        with patch.object(LegacyClient, "upload_blob", short_put), contextlib.redirect_stderr(io.StringIO()):
            assert m.upload(api, root, [r]) == 0
            assert r[2] not in data and r[0] not in data
    return sum(reads.values())


def parallel_test(api, root, pairs):
    barrier = threading.Barrier(6, timeout=10)
    live = {"put": 0, "commit": 0}
    peak = live.copy()
    owners, attempts = {}, []

    @contextlib.contextmanager
    def track(stage, client):
        with state:
            assert owners.setdefault(client, threading.get_ident()) == threading.get_ident()
            live[stage] += 1
            peak[stage] = max(peak[stage], live[stage])
        try:
            yield
        finally:
            with state:
                live[stage] -= 1

    def concurrent_put(client, **kw):
        with track("put", client):
            with state:
                attempts.append(kw["upload_url"])
                first_wave = len(attempts) <= 6
            if first_wave:
                barrier.wait()
            if kw["upload_url"] == pairs[0][4]:
                raise OSError("mock transport failure")
            return put(client, **kw)

    def concurrent_commit(client, **kw):
        with track("commit", client):
            time.sleep(0.005)
            return commit(client, **kw)

    errors, progress = io.StringIO(), io.StringIO()
    with patch.object(LegacyClient, "upload_blob", concurrent_put), patch.object(
            LegacyClient, "create_commit", concurrent_commit), contextlib.redirect_stderr(errors), patch.object(
            m, "connect", return_value=api), patch.object(m, "inventory", return_value=(pairs, [])), patch.object(
            sys, "argv", ["slow.py", "upload", "--run-dir", str(root)]), contextlib.redirect_stdout(progress):
        assert m.main() == 2
    assert "UPLOAD workers=6 ready=9" in progress.getvalue()
    assert "[8/9] VERIFIED" in progress.getvalue() and "[9/9] VERIFIED" not in progress.getvalue()
    assert "UPLOADED_OR_VERIFIED 8/9 ready" in progress.getvalue()
    assert "FAILED" in errors.getvalue() and "mock transport failure" not in errors.getvalue()
    assert peak == {"put": 6, "commit": 1} and len(owners) == 6
    assert pairs[0][0] not in data and pairs[0][2] not in data
    assert len(data) == 2 * (len(pairs) - 1)
    del data[pairs[1][0]]
    retried = []

    def retry_put(client, **kw):
        retried.append(kw["upload_url"])
        return put(client, **kw)

    with patch.object(LegacyClient, "upload_blob", retry_put):
        assert m.upload(api, root, pairs) == len(pairs)
        assert retried == [pairs[0][4]]
        assert m.upload(api, root, pairs) == len(pairs)
        assert retried == [pairs[0][4]]


@patch("socket.socket.connect", side_effect=AssertionError("network disabled"))
def test(no_network):
    api = HubApi(endpoint="https://www.modelscope.cn", token="")
    api.download_file = download
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "run"
        dst = Path(tmp) / "dest"
        (root / "slow").mkdir(parents=True)
        (root / "contract.json").write_text('{"rc_include_csdw":"True"}')
        jobs = m.expected_jobs(root, None)
        assert len(jobs) == 39
        for task, kind in jobs[:26]:
            receipt(root, task, kind)
        with patch.object(LegacyClient, "validate_blobs", validate), patch.object(
                LegacyClient, "upload_blob", put), patch.object(LegacyClient, "create_commit", commit), patch.object(
                LegacyClient, "list_repo_files", files):
            with contextlib.redirect_stdout(io.StringIO()):
                first, bad = m.inventory(root, jobs)
                assert len(first) == 26 and not bad
                parallel_test(api, root, first[:9])
                single_pass_bytes = single_pass_test(api, root, first[9:12])
                assert m.upload(api, root, first) == 26 and len(data) == 52
                with patch.object(m, "sha_file", side_effect=AssertionError("download readback")):
                    assert m.download(api, dst, jobs) == 26
                    with patch.object(api, "download_file", side_effect=AssertionError("download cache miss")):
                        assert m.download(api, dst, jobs) == 26
                first_weight = dst / first[0][2]
                info = json.loads(first[0][1])
                assert first_weight.stat().st_mtime_ns == info["final_ckpt_mtime_ns"]
                signed = json.loads(first_weight.with_name(f".{first_weight.name}.sha256").read_text())
                assert signed == [m.file_id(first_weight.stat()), info["final_ckpt_sha256"]]
                for task, kind in jobs[26:]:
                    w = receipt(root, task, kind)
                full, bad = m.inventory(root, jobs)
                assert len(full) == 39 and not bad
                original = w.read_bytes()
                prior = w.stat()
                w.write_bytes(b"X" * len(original))
                os.utime(w, ns=(prior.st_atime_ns, prior.st_mtime_ns + 2000000000))
                with contextlib.redirect_stderr(io.StringIO()) as errors:
                    assert m.upload(api, root, [full[-1]]) == 0
                assert "Source differs" in errors.getvalue()
                assert len(data) == 52
                w.write_bytes(original)
                os.utime(w, ns=(prior.st_atime_ns, prior.st_mtime_ns))
                assert m.upload(api, root, full) == 39 and len(data) == 78
                assert m.upload(api, root, full) == 39 and len(data) == 78
                assert m.download(api, dst, jobs) == 39
                assert m.download(api, dst, jobs) == 39
                for path, content in data.items():
                    assert content == (dst / path).read_bytes() == (root / path).read_bytes()
                r = root / full[-1][0]
                wrong = json.loads(r.read_text())
                wrong["use_csdw_weights"] = False
                r.write_text(json.dumps(wrong))
                valid, errors = m.inventory(root, jobs)
                assert len(valid) == 38 and len(errors) == 1
                data[full[0][2]] = b"conflict"
                assert m.upload(api, root, full) == 38
                assert data[full[0][2]] == b"conflict"
        assert not no_network.called
        print("PASS no weight prehash, single stream bytes", single_pass_bytes,
              "zero opens on reuse, missing response and truncated stream rejected")
        print("PASS download no readback, original checkpoint timestamps, zero GET on complete pairs")
        print("PASS 6 simultaneous LFS streams, 6 clients, 1 commit at a time, failure isolation, retry, receipt recovery")
        print("PASS 26 to 39, 78 exact objects, repeat, partial, wrong CSDW, same-size corruption, remote conflict")


if __name__ == "__main__":
    test()
