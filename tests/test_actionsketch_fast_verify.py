import hashlib
import json
import struct

import numpy as np
import pytest
import torch

from actionsketch import ckpt_io, frontends
from scripts import prepare_ttok_cache


def _safetensors_file(path, data):
    header = json.dumps({"weight": {"dtype": "U8", "shape": [len(data)], "data_offsets": [0, len(data)]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + data)


def test_frontend_reuses_produced_digest_and_checks_live_header(tmp_path, monkeypatch):
    planner, dino = tmp_path / "planner", tmp_path / "dino"
    planner.mkdir()
    dino.mkdir()
    model = planner / "model.safetensors"
    _safetensors_file(model, b"planner")
    _safetensors_file(dino / "model.safetensors", b"dino")
    stats = tmp_path / "stats.json"
    stats.write_text("{}", encoding="utf-8")
    verified = frontends.compute_frozen_frontend_manifest(planner, dino, stats, None)

    paths = []
    original_hash = frontends._sha256_file_full

    def count_hash(path):
        paths.append(path)
        return original_hash(path)

    monkeypatch.setattr(frontends, "_sha256_file_full", count_hash)
    monkeypatch.delenv("ACTIONSKETCH_FAST_VERIFY", raising=False)
    assert frontends.compute_frozen_frontend_manifest(planner, dino, stats, None, expected=verified) == verified
    assert paths == [stats]

    _safetensors_file(model, b"changed")
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "0")
    assert frontends.compute_frozen_frontend_manifest(planner, dino, stats, None, expected=verified) != verified
    assert model in paths

    _safetensors_file(model, b"size changed")
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "1")
    with pytest.raises(ValueError, match="header does not match"):
        frontends.compute_frozen_frontend_manifest(planner, dino, stats, None, expected=verified)


def test_published_weight_digest_avoids_scan_and_rejects_mismatched_size(tmp_path, monkeypatch):
    model = tmp_path / "model.safetensors"
    _safetensors_file(model, b"weights")
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    receipt = tmp_path / "COMPLETED.json"
    receipt.write_text(json.dumps({"files": {model.name: {"bytes": model.stat().st_size, "sha256": sha}}}), encoding="utf-8")
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "1")

    def unexpected_hash(path):
        pytest.fail(f"Unexpected full hash of {path}")

    monkeypatch.setattr(frontends, "_sha256_file_full", unexpected_hash)
    assert frontends._safetensors_header_entry(model)["sha256"] == sha
    _safetensors_file(model, b"weights with changed size")
    with pytest.raises(ValueError, match="mismatched file receipt"):
        frontends._safetensors_header_entry(model)


def test_npy_digest_is_of_written_bytes_and_strict_detects_mutation(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "1")
    path = tmp_path / "u_D.npy"
    shape = (2, prepare_ttok_cache.LFQ_TOTAL_TOKENS, 32)
    array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
    hasher = prepare_ttok_cache._npy_write_digest(path, array)
    for index in range(len(array)):
        chunk = np.full(shape[1:], index + 0.5, dtype=array.dtype)
        array[index] = chunk
        hasher.update(memoryview(chunk).cast("B"))
    array.flush()
    digest = hasher.hexdigest()
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert prepare_ttok_cache._valid_uD_payload(path, digest, len(array))
    assert not prepare_ttok_cache._valid_uD_payload(path, digest, len(array) + 1)

    array[0, 0, 0] = np.float32(5)
    array.flush()
    del array
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "0")
    assert not prepare_ttok_cache._valid_uD_payload(path, digest, shape[0])


def test_checkpoint_staging_is_opt_in_and_mmap_preserves_old_format(tmp_path, monkeypatch):
    data = {"tensor": torch.arange(4)}
    checkpoint = tmp_path / "current.pt"
    legacy = tmp_path / "legacy.pt"
    torch.save(data, checkpoint)
    torch.save(data, legacy, _use_new_zipfile_serialization=False)
    for key in ("ACTIONSKETCH_STAGE_CKPT", "ACTIONSKETCH_STAGE_RESUME", "ACTIONSKETCH_REQUIRE_NASTK", "ACTIONSKETCH_FAST_VERIFY"):
        monkeypatch.delenv(key, raising=False)

    def unexpected_collection(path):
        pytest.fail(f"Unexpected NAS staging scan of {path}")

    monkeypatch.setattr(ckpt_io, "_collect_files", unexpected_collection)
    assert ckpt_io.stage_ckpt_for_load(checkpoint) == checkpoint.resolve()
    assert ckpt_io.stage_resume_for_load(checkpoint) == checkpoint.resolve()
    assert ckpt_io.checkpoint_mmap_enabled(checkpoint)
    assert not ckpt_io.checkpoint_mmap_enabled(legacy)
    loaded = torch.load(checkpoint, mmap=True, weights_only=True)
    assert torch.equal(loaded["tensor"], data["tensor"])

    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "0")
    assert not ckpt_io.checkpoint_mmap_enabled(checkpoint)

    def staged(path, *, force=False):
        assert path == checkpoint and force
        return checkpoint.with_name("staged.pt")

    monkeypatch.setenv("ACTIONSKETCH_STAGE_RESUME", "1")
    monkeypatch.setattr(ckpt_io, "stage_ckpt_for_load", staged)
    assert ckpt_io.stage_resume_for_load(checkpoint).name == "staged.pt"


def test_empty_ud_rebuild_and_shared_staging(tmp_path, monkeypatch):
    import torch.distributed as dist

    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "1")
    empty = tmp_path / "empty.npy"
    empty.touch()
    assert not prepare_ttok_cache._valid_uD_payload(empty, "a" * 64, 8)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("ACTIONSKETCH_STAGE_RESUME", "1")
    calls = []
    def stage(path, force=False):
        calls.append((path, force))
        return tmp_path / "local"
    monkeypatch.setattr(ckpt_io, "stage_ckpt_for_load", stage)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    message = []
    for rank in range(8):
        monkeypatch.setattr(dist, "get_rank", lambda: rank)
        def broadcast(value, src):
            if rank == src:
                message[:] = value
            else:
                value[:] = message
        monkeypatch.setattr(dist, "broadcast_object_list", broadcast)
        assert ckpt_io.stage_resume_for_load(empty) == tmp_path / "local"
    assert calls == [(empty, True)]

    # The same global job may span nodes with separate /tmp mounts.
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("ACTIONSKETCH_STAGE_CKPT", "auto")
    monkeypatch.setattr(dist, "broadcast_object_list", lambda *a, **kw: pytest.fail("cross-node local path"))
    assert ckpt_io.stage_shared_for_load(empty) == tmp_path / "local"
    assert calls[-1] == (empty, False)


def test_shared_direct_respects_explicit_transport_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTIONSKETCH_NAS_PREFIXES", str(tmp_path))
    monkeypatch.setenv("ACTIONSKETCH_REQUIRE_NASTK", "1")
    monkeypatch.setenv("ACTIONSKETCH_STAGE_RESUME", "0")
    with pytest.raises(ckpt_io.CkptStageError, match="REQUIRE_NASTK"):
        ckpt_io.stage_resume_for_load(tmp_path)


def test_eval_workers_reuse_digest_only_for_the_same_file(tmp_path, monkeypatch):
    from scripts import eval_calvin as evaluation

    path = tmp_path / "af.pt"
    path.write_bytes(b"first")
    digest = hashlib.sha256(b"first").hexdigest()
    shared = {evaluation._checkpoint_identity(path): digest}
    monkeypatch.setenv("AF_EVAL_FILE_DIGESTS", json.dumps(shared))
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "1")
    with monkeypatch.context() as local:
        local.setattr(evaluation.cfc, "sha256_file", lambda path: pytest.fail("duplicate read"))
        assert evaluation._worker_checkpoint_sha(path) == digest
    replacement = tmp_path / "new.pt"
    replacement.write_bytes(b"other")
    replacement.replace(path)
    assert evaluation._worker_checkpoint_sha(path) == hashlib.sha256(b"other").hexdigest()
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "0")
    monkeypatch.setattr(evaluation.cfc, "sha256_file", lambda path: "strict")
    assert evaluation._worker_checkpoint_sha(path) == "strict"


def test_written_cache_digests_match_npy_bytes(tmp_path):
    from actionsketch.planner_cache_io import array_write_digest
    from scripts import train_gripper

    path = tmp_path / "merged.npy"
    data = np.arange(60, dtype=np.float64).reshape(10, 6)
    digest = train_gripper._atomic_save_npy(path, data, hash_output=True)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    np.testing.assert_array_equal(np.load(path), data)
    for dtype in (np.int16, np.uint8, np.bool_, np.float32):
        target = tmp_path / f"{dtype.__name__}.npy"
        array = np.lib.format.open_memmap(target, mode="w+", dtype=dtype, shape=data.shape)
        digest = array_write_digest(array)
        for start in range(0, len(data), 3):
            array[start:start + 3] = data[start:start + 3]
            digest.update(array[start:start + 3])
        array.flush()
        assert digest.hexdigest() == hashlib.sha256(target.read_bytes()).hexdigest()
