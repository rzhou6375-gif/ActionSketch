import base64
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import zipfile
from unittest.mock import patch

tool = Path(__file__).resolve().with_name("slow.pyz")
sys.path.insert(0, str(tool))
from modelscope_hub import HubApi
from modelscope_hub._upload import UploadManager

m = types.ModuleType("slow")
exec(compile(zipfile.ZipFile(tool).read("__main__.py"), "slow.py", "exec"), vars(m))
data, blobs = {}, {}


def put(manager, **kw):
    assert kw["repo_type"] == "model" and kw["repo_id"] == m.REPO
    blobs[kw["sha256"]] = Path(kw["data"]).read_bytes()
    return {"is_uploaded": True}


def commit(manager, **kw):
    assert kw["repo_type"] == "model" and kw["repo_id"] == m.REPO and kw["revision"] == "master"
    for op in kw["operations"]:
        path = op["path"]
        assert path.startswith("slow/") and path not in data
        assert len(path.split("/")) in (4, 5)
        data[path] = blobs[op["sha256"]] if op["type"] == "lfs" else base64.b64decode(op["content"])
    return {}


def files(repo, repo_type, revision, recursive, root):
    assert repo == m.REPO and repo_type == "model" and root == "slow" and revision == "master"
    return [{"Path": n, "Size": len(b), "Type": "blob", "Sha256": hashlib.sha256(b).hexdigest()}
            for n, b in data.items()]


def download(repo, repo_type, rel, revision, local_dir, expected_sha256, file_size):
    assert repo == m.REPO and repo_type == "model"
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
        max_steps=steps, successful_steps=steps, seed=42, smoke_run=False, allow_tf32=False,
        target_type="motion" if kind == "motion" else "cmd", use_csdw_weights=kind == "csdw", fold_tag="full",
    )))
    return weight


def test():
    api = HubApi(endpoint="https://www.modelscope.cn")
    api.legacy.list_repo_files = files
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
        with patch.object(UploadManager, "_upload_blob", put), patch.object(UploadManager, "_commit_with_retry", commit):
            with contextlib.redirect_stdout(io.StringIO()):
                first, bad = m.inventory(root, jobs)
                assert len(first) == 26 and not bad
                assert m.upload(api, root, first) == 26 and len(data) == 52
                assert m.download(api, dst, jobs) == 26
                for task, kind in jobs[26:]:
                    w = receipt(root, task, kind)
                full, bad = m.inventory(root, jobs)
                assert len(full) == 39 and not bad
                original = w.read_bytes()
                w.write_bytes(b"X" * len(original))
                try:
                    m.upload(api, root, [full[-1]])
                except ValueError as e:
                    assert "Source differs" in str(e)
                else:
                    raise AssertionError("Same-size corruption was uploaded")
                assert len(data) == 52
                w.write_bytes(original)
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
        print("PASS 26 to 39, 78 exact objects, repeat, partial, wrong CSDW, same-size corruption, remote conflict")


if __name__ == "__main__":
    test()
