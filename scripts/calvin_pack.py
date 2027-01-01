from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.as_inputs import SPEC, publish, read
from scripts.calvin_layout import FULL_ABC, annotation_layout

BIN = "stage3/calvin_abc_lossless_u8.bin"
FRAME_BYTES = (200 * 200 + 84 * 84) * 3


def packed(cal, *, full_abc=True):
    index = read(cal / "cpu-pack/ready.json")
    frames = index.get("frames")
    if index.get("revision") != SPEC["revision"] or type(frames) is not int or frames <= 0:
        return False
    if full_abc and (index.get("layout") != FULL_ABC._asdict() or frames != FULL_ABC.frames):
        return False
    try:
        return ((cal / BIN).stat().st_size == frames * FRAME_BYTES
                and (cal / "cpu-pack/proprio.npy").stat().st_size == index["proprio_bytes"]
                and (cal / "cpu-pack/frame_ids.npy").stat().st_size == index["ids_bytes"]
                and (cal / "cpu-pack/stats.json").is_file()
                and (cal / "cpu-pack/annotations.json").is_file())
    except (FileNotFoundError, KeyError):
        return False


def pack(training: Path, cal: Path, *, full_abc=True):
    import numpy as np
    from scripts.prepare_calvin_data import _collect_valid_annotations, _read_frame, _stats_from_windows
    if packed(cal, full_abc=full_abc):
        return
    out = cal / "cpu-pack"
    binary = cal / BIN
    if binary.exists() or (cal / "stage3").is_symlink():
        raise RuntimeError(f"Existing Stage 3 data has no compatible pack receipt: {binary}")
    out.mkdir(parents=True, exist_ok=True)
    binary.parent.mkdir(parents=True, exist_ok=True)
    print("[data.prepare] indexing ABC", training, flush=True)
    records, frames, counts = _collect_valid_annotations(training)
    layout = annotation_layout(records, frames)
    print("[data.prepare]", layout, counts, flush=True)
    if full_abc:
        layout.require_full()
    if not records or not len(frames):
        raise ValueError("No usable ABC annotations")
    proprio = np.empty((len(frames), 22), dtype=np.float64)
    scratch = binary.with_suffix(".bin.partial")
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=16) as pool, scratch.open("wb", buffering=8 << 20) as dest:
        for offset in range(0, len(frames), 256):
            jobs = ((str(training), int(fid)) for fid in frames[offset:offset+256])
            for i, (s, w, obs, act) in enumerate(pool.map(_read_frame, jobs), offset):
                dest.write(memoryview(s).cast("B"))
                dest.write(memoryview(w).cast("B"))
                proprio[i, :15] = obs
                proprio[i, 15:] = act
            if offset % 16384 == 0 or offset + 256 >= len(frames):
                print("[data.prepare] frames", min(offset+256, len(frames)), "/", len(frames),
                      "elapsed_s", round(time.monotonic()-start), flush=True)
    np.save(out / "frame_ids.npy", frames, allow_pickle=False)
    np.save(out / "proprio.npy", proprio, allow_pickle=False)
    slots = np.full(int(frames[-1])+1, -1, dtype=np.int32)
    slots[frames] = np.arange(len(frames), dtype=np.int32)
    publish(out / "stats.json", _stats_from_windows(records, slots, proprio[:, 15:]))
    if full_abc:
        from planner.calvin_common import load_calvin_abc_stats
        stats = load_calvin_abc_stats(out / "stats.json")
        if stats["windows"] != layout.planner_rows:
            raise ValueError("Planner statistics disagree with ABC annotation windows")
    publish(out / "annotations.json", dict(records=records, counts=counts))
    if scratch.stat().st_size != len(frames) * FRAME_BYTES:
        raise IOError("Short RGB frame pack")
    publish(out / "ready.json", dict(revision=SPEC["revision"], frames=len(frames),
                                     layout=layout._asdict(),
                                     ids_bytes=(out / "frame_ids.npy").stat().st_size,
                                     proprio_bytes=(out / "proprio.npy").stat().st_size))
    os.replace(scratch, binary)


def metadata(folder):
    import numpy as np
    meta = json.loads((folder / "annotations.json").read_bytes())
    ids = np.load(folder / "frame_ids.npy", allow_pickle=False)
    return meta["records"], ids, meta["counts"]


def batches(path, start, count, bsz, convert, pool):
    def transform(block):
        if len(block) % FRAME_BYTES:
            raise IOError("Partial frame")
        view = memoryview(block)
        return list(pool.map(convert, (view[j:j+FRAME_BYTES] for j in range(0, len(view), FRAME_BYTES))))
    with path.open("rb") as f, ThreadPoolExecutor(max_workers=1) as reader:
        f.seek(start * FRAME_BYTES)
        def load(offset):
            n = min(bsz, count - offset) * FRAME_BYTES
            block = f.read(n)
            if len(block) != n:
                raise IOError("Truncated frame pack")
            return transform(block)
        future = reader.submit(load, 0) if count else None
        for offset in range(0, count, bsz):
            pixels = future.result()
            if offset + bsz < count:
                future = reader.submit(load, offset + bsz)
            yield pixels
