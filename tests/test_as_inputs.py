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
from scripts.calvin_layout import ABCLayout, FULL_ABC, LEGACY_CACHE, annotation_layout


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
    with pytest.raises(ValueError, match="layout"):
        cpu.pack(raw, cal)
    assert not (cal / cpu.BIN).with_suffix(".bin.partial").exists()
    cpu.pack(raw, cal, full_abc=False)
    assert cpu.packed(cal, full_abc=False)
    assert not cpu.packed(cal)
    assert entry.read(cal / "cpu-pack/ready.json")["layout"] == ABCLayout(15, 4, 1, 2, 1)._asdict()
    cpu.pack(tmp_path / "no_source_needed", cal, full_abc=False)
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
    with (cal / cpu.BIN).open("ab") as f:
        f.write(b"x")
    assert not cpu.packed(cal, full_abc=False)


@pytest.mark.skipif(os.name == "nt", reason="Linux cluster symlinks")
def test_refresh_reuses_extracted_input_on_new_snapshot(tmp_path, monkeypatch):
    code = tmp_path / "new"
    work = tmp_path / "work"
    raw = work / "raw_calvin"
    train = raw / "task_ABC_D/training"
    model = "models/dinov3/model.safetensors"
    monkeypatch.setattr(entry, "CODE", code)
    monkeypatch.setattr(entry, "plan_files", lambda _: {model: 3})
    entry.publish(work / "as-inputs.json", dict(revision=entry.SPEC["revision"], raw=[], prebuilt=False, parts=True))
    entry.publish(raw / ".EXTRACT-COMPLETE.json", dict(
        training_dir=str(train), sha256_manifest_sha=entry.SPEC["files"][entry.SHA]["sha256"]))
    (train / "lang_annotations").mkdir(parents=True)
    (train / "ep_start_end_ids.npy").touch()
    (train / "lang_annotations/auto_lang_ann.npy").touch()
    with pytest.raises(RuntimeError, match="Missing prepared input"):
        entry.refresh(work)
    src = work / "downloads" / model
    src.parent.mkdir(parents=True)
    src.write_bytes(b"abc")
    entry.refresh(work)
    entry.refresh(work)
    assert (code / model).samefile(src)
    assert (code / "data/calvin").samefile(work / "calvin_data")
    calls = []
    monkeypatch.setattr(entry, "extract", lambda *_: pytest.fail("no re-extraction"))
    monkeypatch.setattr(cpu, "pack", lambda path, cal, **kw: calls.append((path, cal, kw)))
    entry.prepare(work)
    assert calls == [(train, work / "calvin_data", {"full_abc": True})]


def test_full_abc_index_without_mocking_production_counts():
    lengths = [59] * 457 + [60] * (17870 - 457)
    starts = np.linspace(0, 674946 - 60, len(lengths), dtype=int)
    records = [(i % 147, i, int(s), int(s) + n - 1, "move")
               for i, (s, n) in enumerate(zip(starts, lengths))]
    frames = sorted({f for _, _, s, e, _ in records for f in range(s, e + 1)})
    actual = annotation_layout(records, frames)
    assert actual == (674946, 910913, 17870, 893043, 147)
    actual.require_full()
    with pytest.raises(ValueError):
        LEGACY_CACHE.require_full()
    for key in FULL_ABC._fields:
        with pytest.raises(ValueError):
            FULL_ABC._replace(**{key: getattr(FULL_ABC, key) - 1}).require_full(existing=True)


def test_full_pack_receipt_and_eight_gpu_gate(tmp_path, monkeypatch):
    from scripts import run_pipeline as rp
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "1")
    cal = tmp_path / "data/calvin"
    stage, pack = cal / "stage3", cal / "cpu-pack"
    stage.mkdir(parents=True)
    pack.mkdir()
    rgb = cal / cpu.BIN
    real_stat = Path.stat
    sizes = {rgb: 674946 * cpu.FRAME_BYTES}
    rgb.touch()
    def stat(path, *args, **kwargs):
        value = real_stat(path, *args, **kwargs)
        if path not in sizes:
            return value
        return SimpleNamespace(st_size=sizes[path], st_mode=value.st_mode)
    monkeypatch.setattr(Path, "stat", stat)
    for file in ("proprio.npy", "frame_ids.npy", "stats.json", "annotations.json"):
        (pack / file).write_bytes(b"01")
    entry.publish(pack / "ready.json", dict(revision=entry.SPEC["revision"], frames=674946,
                  layout=FULL_ABC._asdict(), ids_bytes=2, proprio_bytes=2))
    assert cpu.packed(cal, full_abc=True)
    p = SimpleNamespace(repo_dir=tmp_path, _canonical_sequences_sha=lambda: "a"*64,
                        args=SimpleNamespace(allow_non_8gpu=False, hf_repo_id="abc", hf_revision="r"))
    entry.publish(cal / "manifest.json", dict(shards=[{}]*147, rows=910913))
    entry.publish(cal / "CALVIN_ABC.json", dict(windows=910913))
    entry.publish(cal / "sequences_original1000.json", [])
    for file in ("parents-0000.arrow", "calvin_stage3_windows.parquet", "calvin_abc_frame_slots.npy"):
        (stage / file).write_bytes(b"x")
    man_sha = rp.sha256_file(cal / "manifest.json")
    stats_sha = rp.sha256_file(cal / "CALVIN_ABC.json")
    entry.publish(cal / "vq_cache/CACHE-COMPLETED.json",
                  dict(manifest_sha256=man_sha, normalization_stats_sha256=stats_sha, rows=910913))
    def check(frames, parents, windows):
        entry.publish(stage / "stage3_manifest.json",
                      dict(status="complete", manifest_sha256=man_sha, calvin_stats_sha256=stats_sha,
                           n_unique_frames=frames, n_orig_cache_rows=910913, n_fine_parents=parents,
                           n_total_windows=windows, frame_slots_sha256="b"*64,
                           windows_parquet_sha256="c"*64, parents_arrow_sha256="d"*64))
        return rp.ActionSketchH100Pipeline._verify_stage0_contracts(p)["stage0_fingerprint"]
    current = check(674946, 17870, 893043)
    with pytest.raises(ValueError, match="layout"):
        check(674946, 17869, 893016)
    sizes[rgb] -= 1
    assert not cpu.packed(cal, full_abc=True)
    with pytest.raises(ValueError, match="wrong size"):
        check(674946, 17870, 893043)
    sizes[rgb] = 674909 * cpu.FRAME_BYTES
    assert check(674909, 17869, 893016) != current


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
