from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from actionsketch.ckpt_io import fast_verify_enabled, is_sha256_digest, stage_ckpt_for_load
from planner.calvin_common import sha256_file


_PLANNER_ARRAYS = {
    "filled_mask.npy": (np.bool_, ()),
    "row_sig_u64.npy": (np.uint64, ()),
    "arg_bins6.npy": (np.uint8, (10, 6)),
    "g_D_hard.npy": (np.int8, (10,)),
    "p_open.npy": (np.float32, (10,)),
}
PLANNER_CACHE_FILES = (*_PLANNER_ARRAYS, "wte_weight.pt")


def array_write_digest(array: np.memmap):
    digest = hashlib.sha256()
    path = Path(array.filename)
    with path.open("rb") as written:
        header = written.read(array.offset)
    if len(header) != array.offset:
        raise OSError(f"Incomplete NPY header: {path}")
    digest.update(header)
    return digest


def verify_planner_cache(
    cache_dir: Path, manifest: dict[str, Any], n_rows: int, *, check_files: bool = True,
) -> dict[str, str]:
    hashes = manifest.get("file_sha256")
    if not isinstance(hashes, dict) or not all(is_sha256_digest(hashes.get(name)) for name in PLANNER_CACHE_FILES):
        raise ValueError("Invalid planner cache file_sha256 entries")
    if manifest.get("n_windows") != n_rows or manifest.get("row_sig_sha256") != hashes["row_sig_u64.npy"]:
        raise ValueError("Planner cache window count or row signature mismatch")
    if "wte_weight_sha256" in manifest and manifest["wte_weight_sha256"] != hashes["wte_weight.pt"]:
        raise ValueError("Planner cache WTE digest mismatch")
    sizes = manifest.get("file_sizes", {})
    if not isinstance(sizes, dict) or ("file_sizes" in manifest and not all(
        type(sizes.get(name)) is int and sizes[name] > 0 for name in PLANNER_CACHE_FILES
    )):
        raise ValueError("Invalid planner cache file_sizes entries")

    fast = fast_verify_enabled()
    if check_files:
        for name in PLANNER_CACHE_FILES:
            path = cache_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing planner cache file: {path}")
            size = path.stat().st_size
            if not size or (sizes and sizes[name] != size):
                raise ValueError(f"Planner cache size mismatch: {path}")
            if not fast:
                read_path = stage_ckpt_for_load(path) if name.endswith(".pt") else path
                if sha256_file(read_path) != hashes[name]:
                    raise ValueError(f"Planner cache SHA-256 mismatch: {path}")
            elif name in _PLANNER_ARRAYS:
                dtype, tail = _PLANNER_ARRAYS[name]
                array = np.lib.format.open_memmap(path, mode="r")
                if array.dtype != dtype or array.shape != (n_rows, *tail) or size != array.offset + array.nbytes:
                    raise ValueError(f"Planner cache shape, dtype or size mismatch: {path}")
    return {name: hashes[name] for name in PLANNER_CACHE_FILES}


def compatible_calvin_cache_source(recorded: str, current: str) -> bool:
    return (
        recorded == "3a20432c225f276799422f10501ff293536e109ed1d095965ce407fa2911e71e"
        and current == "988ab765c6143d931316ebcc947147a9407e8c979faa526b18bc543dc8b6177e"
    )
