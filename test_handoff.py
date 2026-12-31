import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).with_name("eval.pyz")))
import handoff as h
import fast
import slow
import test_transfer as f
import test_slow as s


def listing(client, repo, repo_type, revision, recursive, root):
    if root == "slow":
        rows = s.files(client, repo, repo_type, revision, recursive, root)
    else:
        rows = f.listing(client, repo, repo_type, revision, recursive, root)
    return [item for item in rows if item["Path"].startswith(root + "/")]


def commit(client, **kw):
    if kw["operations"][0]["path"].startswith("slow/"):
        return s.commit(client, **kw)
    return f.commit(client, **kw)


def fixture(root):
    f.fixture(root)
    manifest = root / "train_only_manifest.json"
    manifest.rename(root / "still-training")
    for task in fast.TASKS:
        pack = root / "packs" / task
        pack.mkdir(parents=True)
        m = dict(tasks=[task] if task != "rc24" else list(range(24)), action_dim=12 if task == "rc24" else 7)
        m["manifest_sha256"] = fast.sha(json.dumps(m, sort_keys=True).encode())
        stats = dict(manifest_sha256=m["manifest_sha256"], normalizer_sha256=fast.sha(task.encode()))
        (pack / "manifest.json").write_text(json.dumps(m))
        (pack / "fit_stats_singletask.json").write_text(json.dumps(stats))
        (pack / "rgb.npy").write_bytes(b"excluded")
        for kind in slow.KINDS:
            weight = s.receipt(root, task, kind)
            marker = weight.parent.parent / slow.RECEIPT
            marker.write_text(json.dumps({**json.loads(marker.read_bytes()), **stats}))
            if kind == "csdw":
                marker.rename(marker.with_suffix(".pending"))


def test():
    assert h.__file__.endswith("handoff.py") and "eval.pyz" in h.__file__
    assert slow.TAG == fast.TAG and slow.REPO == fast.REPO and set(slow.TASKS) == set(fast.TASKS)
    with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
        root = Path(directory).resolve() / "src"
        dst = root.parent / "dst"
        fixture(root)
        f.blobs = s.blobs
        f.data = s.data
        for cls, name, fn in ((f.LegacyClient, "validate_blobs", f.validate),
                              (f.LegacyClient, "upload_blob", f.put),
                              (f.LegacyClient, "list_repo_files", listing),
                              (f.LegacyClient, "create_commit", commit),
                              (f.HubApi, "download_file", f.fetch)):
            stack.enter_context(patch.object(cls, name, fn))
        network = stack.enter_context(patch("requests.sessions.Session.request", side_effect=AssertionError))
        with patch.dict(os.environ, {"WORK_ROOT": str(root.parent / "work_h100"), "HTTPS_PROXY": "unused"}):
            assert h.source_dir() == root.parent / ("work_h100_" + h.TAG) / "baselines_work" / h.TAG
            h.direct()
            assert "HTTPS_PROXY" not in os.environ and os.environ["NO_PROXY"] == "*"
        missing = {("Stack_D1", "motion"), ("CoffeePreparation_D1", "cmd")}
        moved = next((root / "slow/Stack_D1/motion_42/checkpoints").glob("steps_10357_*.pt"))
        os.utime(moved, ns=(moved.stat().st_atime_ns, moved.stat().st_mtime_ns + 2000000000))
        for task, kind in slow.expected_jobs(root, None):
            if kind == "csdw" or (task, kind) in missing:
                continue
            rel, raw, name, size, digest = slow.source_pair(root, task, kind)
            s.data[rel] = raw
            s.data[name] = (root / name).read_bytes()
        old = set(s.data)
        assert len(old) == 48
        original_open = open
        def guard(path, *args, **kwargs):
            if isinstance(path, (str, Path)) and str(path).endswith(".pt") and Path(path).is_relative_to(root):
                assert Path(path).relative_to(root).as_posix() not in old
            return original_open(path, *args, **kwargs)
        with patch("builtins.open", guard):
            h.export(root, f.api, "all", 6)
        assert fast.PREFIX + fast.INDEX not in f.data
        assert fast.PREFIX + h.STAGE2 in f.data and fast.PREFIX + h.PACKS in f.data
        assert not any(n.endswith((".npy", ".hdf5", ".tmp")) for n in s.data)
        assert len([n for n in f.data if n.startswith("slow/")]) == 52
        assert len([n for n in f.data if n.endswith("fast_final.pt")]) == 209
        h.restore(f.api, dst, "all", 6)
        assert not (dst / "train_only_manifest.json").exists()
        assert len(list((dst / "packs").glob("*/*.json"))) == 26
        assert len(list((dst / "slow").glob("*/*/checkpoints/*.pt"))) == 26
        h.export(root, f.api, "all", 6)
        sealed_stage2 = f.data[fast.PREFIX + h.STAGE2]
        assert fast.PREFIX + h.SAWYER not in f.data
        (root / h.SAWYER_WEIGHT).write_bytes(b"Sawyer independently calibrated")
        h.export(root, f.api, "fast", 6)
        assert f.data[fast.PREFIX + h.STAGE2] == sealed_stage2
        assert fast.PREFIX + h.SAWYER in f.data
        for marker in root.glob("slow/*/csdw_42/*.pending"):
            marker.rename(marker.with_suffix(".json"))
        (root / "still-training").rename(root / "train_only_manifest.json")
        (root / "base_replay.json").write_text(json.dumps({"total": {"episodes": 1200}}))
        h.export(root, f.api, "all", 6)
        h.restore(f.api, dst, "all", 6)
        assert len(list((dst / "slow").glob("*/*/checkpoints/*.pt"))) == 39
        assert len(list((dst / "results").rglob("*.pt"))) == 469
        assert (dst / h.SAWYER_WEIGHT).read_bytes() == (root / h.SAWYER_WEIGHT).read_bytes()
        assert (dst / "train_only_manifest.json").is_file() and (dst / "base_replay.json").is_file()
        for name, raw in f.data.items():
            rel = name.removeprefix(fast.PREFIX)
            if rel not in (fast.INDEX, h.STAGE2, h.PACKS, h.REPLAY, h.SAWYER):
                assert (dst / rel).read_bytes() == raw
        bad = root / "packs/rc24/manifest.json"
        bad.write_text("{}")
        try:
            h.pack_plan(root)
        except fast.TransferError:
            pass
        else:
            raise AssertionError("wrong pack accepted")
        assert not network.called
    print("PASS staged transfer 24->26->39, MG12+RC24, 469 Fast/A2C2 + 3 SPINDLE, repeat and restore")


if __name__ == "__main__":
    test()
