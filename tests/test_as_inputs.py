import importlib
import os
import runpy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import as_inputs as entry, calvin_pack as cpu


def test_offline_file_plan():
    cold, hot = entry.plan_files(True), entry.plan_files(False)
    assert len(cold) == 278 and len(hot) == 17
    assert sum(cold.values()) == 556963983044 + 16567032953 + 342663521 + 395692
    assert "models/dinov3/model.safetensors" in hot
    assert not any(k.startswith(("benchmarks", "env/")) for k in cold)


def test_download_only_missing_and_no_part_copy(tmp_path, monkeypatch):
    if os.name == "nt":
        monkeypatch.setattr(Path, "symlink_to", lambda dst, src, **kw: os.link(src, dst))
    old = tmp_path / "old"
    local = tmp_path / "local"
    part = entry.BASE + ".part-0000"
    (old / part).parent.mkdir(parents=True)
    (old / part).write_bytes(b"abc")
    (old / "model").write_bytes(b"xyz")
    seen = []
    def fake(name, dest, size):
        seen.append(name)
        (dest / name).write_bytes(b"y" * size)
    files = {part: 3, "model": 3, "new": 5}
    entry.populate(local, [old], files, fake)
    entry.populate(local, [old], files, fake)
    assert seen == ["new"]
    assert (local / part).samefile(old / part)
    if os.name != "nt":
        assert (local / part).is_symlink()
    assert not (local / "model").samefile(old / "model")
    assert (local / "model").read_bytes() == b"xyz"


def test_cached_launch_has_no_cold_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(entry, "CODE", tmp_path)
    with pytest.raises(RuntimeError, match="data.prepare"):
        entry.train(tmp_path)
    entry.publish(tmp_path / "as-prepared.json", {"revision":entry.SPEC["revision"], "kind":"cache"})
    monkeypatch.setattr(entry, "plan_files", lambda _: {})
    monkeypatch.setattr(os, "execvp", lambda exe, args: calls.append((exe, args)))
    monkeypatch.setenv("ACTIONSKETCH_INPUT_KIND", "pack")
    monkeypatch.setenv("HF_REPO_ID", "")
    monkeypatch.setenv("HF_REVISION", "")
    calls = []
    entry.train(tmp_path)
    assert len(calls) == 1
    assert calls[0][1][1:4] == ["scripts/train_all.sh", "local", "--train-only-no-egl"]
    assert os.environ["ACTIONSKETCH_INPUT_KIND"] == "cache"


def test_packed_frames_same_order_and_values(tmp_path, monkeypatch):
    import torch
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Features=dict))
    monkeypatch.setitem(sys.modules, "jsonlines", SimpleNamespace())
    prep = importlib.import_module("scripts.prepare_calvin_data")
    src = Path(__file__).resolve().parents[1] / "mmadavla"
    monkeypatch.setattr(prep, "image_transform", runpy.run_path(str(src / "data/utils.py"))["image_transform"])
    monkeypatch.setattr(prep, "merge_multiview_rgb", runpy.run_path(str(src / "image_layout.py"))["merge_multiview_rgb"])
    monkeypatch.setattr(cpu, "N_FRAMES", 15)
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "1")
    raw, cal = tmp_path / "training", tmp_path / "cal"
    (raw / "lang_annotations").mkdir(parents=True)
    np.save(raw / "ep_start_end_ids.npy", [[1, 20]])
    np.save(raw / "lang_annotations/auto_lang_ann.npy", {
        "info":{"indx":[[6,15],[1,12]]},"language":{"ann":["pick","place"]}})
    rng = np.random.default_rng(4)
    for n in range(1, 16):
        np.savez(raw / f"episode_{n:07d}.npz",
                 rgb_static=rng.integers(0, 256, prep.STATIC_SHAPE, dtype=np.uint8),
                 rgb_gripper=rng.integers(0, 256, prep.WRIST_SHAPE, dtype=np.uint8),
                 robot_obs=rng.normal(size=15), rel_actions=np.r_[rng.normal(size=6), (-1)**n])
    cpu.pack(raw, cal)
    assert cpu.packed(cal)
    cpu.pack(tmp_path / "no_source_needed", cal)
    records, ids, counts = cpu.metadata(cal / "cpu-pack")
    assert records[0][-1] == "pick" and counts["n_valid_annotations"] == 2
    assert ids.tolist() == list(range(1, 16))
    state = np.load(cal / "cpu-pack/proprio.npy")
    original = np.concatenate([state[a-1:a+9, 15:] for _, _, s, e, _ in records for a in range(s, e-8)])
    assert entry.read(cal / "cpu-pack/stats.json") == prep._compute_hist5000_stats(original, len(original)//10)
    previous = [prep._load_single_npz_and_preprocess((str(raw), int(i))) for i in ids]
    assert b"".join(it[1] for it in previous) == (cal / cpu.BIN).read_bytes()
    assert np.stack([np.r_[it[2], it[3]] for it in previous]).tobytes() == state.tobytes()
    with ThreadPoolExecutor(max_workers=2) as pool:
        batches = [batch for start, count in [(0,8), (8,7)] for batch in
                   cpu.batches(cal / cpu.BIN, start, count, 3, prep._packed_pixels, pool)]
    assert [len(b) for b in batches] == [3,3,2,3,3,1]
    for ref, pix in zip(previous, [p for b in batches for p in b]):
        assert torch.equal(ref[4], pix)


@pytest.mark.parametrize("kind", ["pack", "cache"])
def test_stage0_never_downloads_or_uses_egl(kind, tmp_path, monkeypatch):
    from scripts.run_pipeline import ActionSketchH100Pipeline
    monkeypatch.setenv("ACTIONSKETCH_INPUT_KIND", kind)
    p = ActionSketchH100Pipeline.__new__(ActionSketchH100Pipeline)
    p.repo_dir = p.work_dir = p.downloads_dir = p.logs_dir = tmp_path
    p.args = SimpleNamespace(eval_deferred=False, skip_hf_download=True, cleanup_raw_parts=False)
    p.state = {"stage0":{}}
    p.allowed_all_gpus = list(range(8))
    p.python_exe = "python"
    p._has_complete_local_models = lambda: True
    p._is_train_only_no_egl = lambda: True
    p._run_parallel_egl_smoke_or_fallback = lambda *a, **kw: pytest.fail("No EGL")
    p._stage_predownloaded_hf_assets = lambda: pytest.fail("No download")
    p._verify_and_extract_calvin_dataset = lambda *a: pytest.fail("No raw extraction")
    p._base_env = lambda **kw: {}
    p._torchrun_cmd = lambda cmd, **kw: cmd
    p._save_and_report = lambda *a, **kw: None
    calls = []
    p._run_monitored = lambda cmd, **kw: calls.append(cmd)
    def verify():
        if kind == "pack" and not calls:
            raise FileNotFoundError
        return dict(n_total_windows=893016, n_orig_cache_rows=910913, stage0_fingerprint="a"*64)
    p._verify_stage0_contracts = verify
    cal = tmp_path / "data/calvin"
    cal.mkdir(parents=True)
    (cal / "sequences_original1000.json").write_text("[]")
    p.run_stage0()
    assert p.state["stage0"]["done"]
    assert len(calls) == (0 if kind == "cache" else 2)
    if calls:
        assert str(cal / "cpu-pack") in calls[0]
        assert "planner.build_calvin_cache" in calls[1]
