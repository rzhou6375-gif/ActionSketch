import json
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import prepare_ttok_cache as cache


class MergeInterrupted(Exception):
    pass


class CalibrationStarted(Exception):
    pass


@pytest.mark.parametrize("resume_from_shard", [False, True])
def test_uD_parity_loads_planner_once(tmp_path, monkeypatch, resume_from_shard):
    ref_dir = tmp_path / "reference"
    ref_dir.mkdir()
    out_dir = tmp_path / "output"
    rows = np.arange(2, dtype=np.int64)
    store = SimpleNamespace(
        win_cache_row_idx=rows,
        vq_cur_mmap=np.zeros((2, 256), dtype=np.uint16),
        vq_text_mmap=np.zeros((2, 128), dtype=np.int32),
    )
    manifest = {
        "frontend_manifest": {},
        "parity_verified_exact_zero": True,
        "grip_hard_decode": "p64_ge_0p5",
        "deterministic": True,
        "compile_blocks": False,
        "batch_size": 2,
        "row_sig_sha256": "signature",
    }
    (ref_dir / "cache_manifest.json").write_text(json.dumps(manifest), encoding="ascii")
    row_signatures = cache.compute_planner_row_sig_u64(rows, store.vq_cur_mmap, store.vq_text_mmap)
    np.save(ref_dir / "row_sig_u64.npy", row_signatures)
    np.save(ref_dir / "arg_bins6.npy", np.zeros((2, 10, 6), dtype=np.uint8))
    np.save(ref_dir / "g_D_hard.npy", np.zeros((2, 10), dtype=np.int8))

    planner_refs = []
    batch_sizes = []

    class Planner:
        def __init__(self, *, ckpt_dir, device, compile_blocks):
            planner_refs.append(weakref.ref(self))
            self.training = True
            self.w_f = self.w_a = torch.ones((1, 1), device=device)
            transformer = SimpleNamespace(wte=self.embed, ln_f=torch.nn.Identity(), blocks=())
            config = SimpleNamespace(input_emb_norm=False)
            self.model = SimpleNamespace(model=SimpleNamespace(transformer=transformer, config=config))

        def eval(self):
            self.training = False

        def embed(self, ids):
            assert not self.training
            batch_sizes.append(len(ids))
            return torch.zeros((*ids.shape, 1), device=ids.device)

    def start_calibration(**kwargs):
        assert all(ref() is None for ref in planner_refs)
        raise CalibrationStarted

    monkeypatch.setattr(cache, "FrozenPlannerDV61", Planner)
    monkeypatch.setattr(cache, "FrozenDINOv3FrontendV61", start_calibration)
    monkeypatch.setattr(cache, "compute_frozen_frontend_manifest", lambda *args, **kwargs: {})
    monkeypatch.setattr(cache, "verify_planner_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(cache, "fast_verify_enabled", lambda: True)
    ttok = SimpleNamespace(E_tok=torch.ones((1, 32), dtype=torch.float32))
    ttok_doc = {"e_tok_sha256": "tokens", "weights_sha256": "weights"}
    monkeypatch.setattr(cache, "load_frozen_ttok", lambda *args, **kwargs: (ttok, ttok_doc))
    monkeypatch.setattr(
        cache,
        "decode_b1_from_action_logits_fp64",
        lambda logits: (torch.zeros((len(logits), 10, 6)), torch.zeros((len(logits), 10)), None),
    )
    monkeypatch.setattr(cache.dist, "barrier", lambda: None)
    monkeypatch.setattr(cache.dist, "broadcast_object_list", lambda *args, **kwargs: None)
    monkeypatch.setattr(cache.dist, "all_gather_object", lambda gathered, value: gathered.__setitem__(0, value))

    def extract():
        cache.extract_uD_cache_ddp(
            store=store,
            ttok_path=tmp_path / "ttok.pt",
            ref_cache_dir=ref_dir,
            out_cache_dir=out_dir,
            rank=0,
            world_size=1,
            device=torch.device("cpu"),
            batch_per_gpu=2,
            compile_planner=False,
        )

    if resume_from_shard:
        open_memmap = np.lib.format.open_memmap

        def interrupt_merge(filename, *args, **kwargs):
            if Path(filename).name == ".u_D.npy.tmp":
                raise MergeInterrupted
            return open_memmap(filename, *args, **kwargs)

        with monkeypatch.context() as attempt:
            attempt.setattr(np.lib.format, "open_memmap", interrupt_merge)
            with pytest.raises(MergeInterrupted):
                extract()
        assert len(planner_refs) == 1
        assert batch_sizes == [2]
        assert (out_dir / "_shards/uD_rank0.done").is_file()
        planner_refs.clear()
        batch_sizes.clear()

    with pytest.raises(CalibrationStarted):
        extract()

    assert len(planner_refs) == 1
    assert batch_sizes == ([2, 1, 2, 1] if resume_from_shard else [2, 2, 1, 2, 1])
    assert np.all(np.load(out_dir / "u_D.npy") == 1.0)
    merged = json.loads((out_dir / "uD_merged.done.json").read_text(encoding="ascii"))
    assert merged["uD_parity_verified"] is True
    assert merged["uD_parity_max_abs_diff"] == 0.0
