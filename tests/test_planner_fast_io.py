import hashlib

import numpy as np
import pytest

from actionsketch import planner_cache_io as cache


@pytest.fixture
def manifest(tmp_path):
    for name, dtype, tail in (
        ("filled_mask.npy", np.bool_, ()),
        ("row_sig_u64.npy", np.uint64, ()),
        ("arg_bins6.npy", np.uint8, (10, 6)),
        ("g_D_hard.npy", np.int8, (10,)),
        ("p_open.npy", np.float32, (10,)),
    ):
        np.save(tmp_path / name, np.ones((2, *tail), dtype=dtype))
    (tmp_path / "wte_weight.pt").write_bytes(b"weights")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    return {
        "n_windows": 2,
        "file_sha256": hashes,
        "file_sizes": {p.name: p.stat().st_size for p in tmp_path.iterdir()},
        "row_sig_sha256": hashes["row_sig_u64.npy"],
        "wte_weight_sha256": hashes["wte_weight.pt"],
    }


def test_fast_planner_reuse_without_hash_or_staging(tmp_path, monkeypatch, manifest):
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "1")

    def unexpected_read(path):
        pytest.fail(f"Redundant planner payload read: {path}")

    monkeypatch.setattr(cache, "sha256_file", unexpected_read)
    monkeypatch.setattr(cache, "stage_ckpt_for_load", unexpected_read)
    assert cache.verify_planner_cache(tmp_path, manifest, 2) == manifest["file_sha256"]
    (tmp_path / "wte_weight.pt").write_bytes(b"short")
    with pytest.raises(ValueError, match="size mismatch"):
        cache.verify_planner_cache(tmp_path, manifest, 2)
    (tmp_path / "wte_weight.pt").write_bytes(b"weights")
    del manifest["file_sizes"]
    assert cache.verify_planner_cache(tmp_path, manifest, 2) == manifest["file_sha256"]
    np.save(tmp_path / "arg_bins6.npy", np.ones((2, 6, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="shape"):
        cache.verify_planner_cache(tmp_path, manifest, 2)


def test_planner_manifest_and_strict_digest(tmp_path, monkeypatch, manifest):
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "1")
    with pytest.raises(ValueError, match="row signature"):
        cache.verify_planner_cache(tmp_path, dict(manifest, row_sig_sha256="b" * 64), 2)
    missing = dict(manifest, file_sizes={"arg_bins6.npy": 128})
    with pytest.raises(ValueError, match="file_sizes"):
        cache.verify_planner_cache(tmp_path, missing, 2)
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "0")
    monkeypatch.setattr(cache, "stage_ckpt_for_load", lambda path: path)
    assert cache.verify_planner_cache(tmp_path, manifest, 2) == manifest["file_sha256"]
    (tmp_path / "wte_weight.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        cache.verify_planner_cache(tmp_path, manifest, 2)
