import hashlib
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import pytest

from planner import build_calvin_cache


@pytest.fixture
def prepare(monkeypatch):
    monkeypatch.setitem(sys.modules, "mmadavla.data.utils", SimpleNamespace(image_transform=None))
    script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_calvin_data.py"
    return runpy.run_path(str(script))


@pytest.mark.parametrize("suffix", ["parquet", "arrow", "npy"])
def test_stage0_output_digest_matches_original_bytes(tmp_path, prepare, suffix):
    array = np.arange(1 << 18, dtype=np.int32)
    table = pa.table({"values": array})
    original = tmp_path / f"original.{suffix}"
    generated = tmp_path / f"generated.{suffix}"

    def write(target):
        if suffix == "parquet":
            pq.write_table(table, target, compression="zstd", compression_level=3, row_group_size=25000)
        elif suffix == "arrow":
            with ipc.new_file(target, table.schema) as writer:
                writer.write_table(table)
        else:
            np.save(target, array)

    if suffix == "parquet":
        write(str(original))
    elif suffix == "arrow":
        with pa.OSFile(str(original), "wb") as target:
            write(target)
    else:
        with original.open("wb") as target:
            write(target)
    with prepare["_DigestWriter"](generated) as target:
        write(target)

    assert generated.read_bytes() == original.read_bytes()
    assert target.digest.hexdigest() == hashlib.sha256(original.read_bytes()).hexdigest()


def test_stage0_frame_directory_scan_preserves_missing_checks(tmp_path, monkeypatch, prepare):
    ann_dir = tmp_path / "lang_annotations"
    ann_dir.mkdir()
    np.save(tmp_path / "ep_start_end_ids.npy", [[1, 13]])
    np.save(ann_dir / "auto_lang_ann.npy", {
        "info": {"indx": [[3, 12], [1, 11], [1, 4], [4, 14]]},
        "language": {"ann": ["first", "second", "short", "outside"]},
    })
    for idx in range(1, 13):
        (tmp_path / f"episode_{idx:07d}.npz").touch()

    collect = prepare["_collect_valid_annotations"]
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "0")
    strict_records, strict_frames, strict_counts = collect(tmp_path)
    is_file = Path.is_file

    def reject_frame_stat(path, *args, **kwargs):
        assert not path.name.startswith("episode_")
        return is_file(path, *args, **kwargs)

    monkeypatch.setattr(Path, "is_file", reject_frame_stat)
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "1")
    fast_records, fast_frames, fast_counts = collect(tmp_path)
    assert fast_records == strict_records
    np.testing.assert_array_equal(fast_frames, strict_frames)
    assert fast_counts == strict_counts

    frame = tmp_path / "episode_0000008.npz"
    frame.unlink()
    frame.mkdir()
    with pytest.raises(FileNotFoundError, match=r"aid=0 .*missing 1 frames \(first=8\)"):
        collect(tmp_path)


def test_stage0_shard_fast_reader_still_checks_sha(tmp_path, monkeypatch):
    path = tmp_path / "physical-0000.parquet"
    table = pa.table({name: [1, 2, 3] for name in build_calvin_cache._SHARD_COLUMNS})
    pq.write_table(table, path)
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    read = build_calvin_cache._read_shard_table
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "0")
    assert read(path, expected, True).equals(table)

    def reject_second_read(*args, **kwargs):
        pytest.fail("Redundant shard payload read")

    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "1")
    monkeypatch.setattr(build_calvin_cache, "sha256_file", reject_second_read)
    assert read(path, expected, True).equals(table)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        read(path, "0" * 64, True)
    assert read(path, "0" * 64, False).equals(table)
