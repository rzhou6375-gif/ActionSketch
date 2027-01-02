import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_pipeline as pipeline


ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "configs/planner_calvin_ft_v1_ep2.json"


def test_planner_h100_batch_and_resumed_sample_order(tmp_path):
    from planner.train_calvin_ft import CalvinMmapMicrobatchDataset, build_epoch_draw_order

    cfg = json.loads(PRESET.read_text())
    tr = cfg["training"]
    world, micro, gas = tr["world_size"], tr["micro_batch"], tr["gradient_accumulation"]
    assert (world, micro, gas) == (8, 8, 5)
    assert micro * gas * world == tr["global_batch"] == 320
    assert tr["drop_last_per_epoch"] and tr["epochs"] == 2 and tr["train_seed"] == 509
    assert tr["warmup_steps"] == 114 and tr["learning_rate"] == 5e-5 and tr["min_lr"] == 1e-6
    assert cfg["runtime"]["reduce_dtype"] == "fp32" and not cfg["runtime"]["allow_tf32"]
    rows = 910913
    order = build_epoch_draw_order(rows, epochs=tr["epochs"], global_batch=tr["global_batch"], seed=tr["train_seed"])
    assert order.size == 5692 * 320
    np.save(tmp_path / "order.npy", order)
    for name in ("cur_rgb", "goal_rgb", "action", "text_ids", "text_ids_nostate"):
        np.save(tmp_path / name, np.zeros(rows, dtype=np.uint8))
    for step in (0, 1, 1000, 2845, 2846, 5691):
        shards = [CalvinMmapMicrobatchDataset(tmp_path, tmp_path / "order.npy", step * gas,
                                             (step + 1) * gas, rank, world, micro) for rank in range(world)]
        ids = np.concatenate([ds[i][-1].numpy() for i in range(gas) for ds in shards])
        np.testing.assert_array_equal(ids, order.reshape(-1, 4, 8, 10)[step].ravel())


def test_train_only_after_first_update_oom_archives_unfinished_run(tmp_path):
    runner = object.__new__(pipeline.ActionSketchH100Pipeline)
    runner.args = SimpleNamespace(train_only_no_egl=True, planner_min_avg_len=4.55, planner_max_avg_len=5)
    runner.repo_dir, runner.runs_dir, runner.archive_dir = ROOT, tmp_path / "runs", tmp_path / "archive"
    runner.state = {"stage0": {"done": True, "stage0_fingerprint": "a" * 64}, "stage1": {"done": False}}
    runner.slot_size = 8
    run = runner.runs_dir / "stage1_planner/tier1_lr5e5_s509"
    run.mkdir(parents=True)
    old = json.dumps({"contract": {"micro_batch": 10, "gas": 4, "global_batch": 320}})
    (run / "RUN-CONTRACT.json").write_text(old)

    class Dispatched(Exception):
        pass

    def dispatch(jobs, *, batch_label):
        job, = jobs
        cmd = job["cmd"]
        assert job["nproc"] == 8 and job["kind"] == "torchrun"
        assert cmd[:2] == ["-m", "planner.train_calvin_ft"] and "--resume-latest" not in cmd
        assert Path(job["cwd"]) / cmd[cmd.index("--preset") + 1] == PRESET
        assert Path(cmd[cmd.index("--output") + 1]) == run
        raise Dispatched

    runner._dispatch_parallel_jobs = dispatch
    with pytest.raises(Dispatched):
        runner.run_stage1()
    archived, = runner.archive_dir.glob("*/RUN-CONTRACT.json")
    assert archived.read_text() == old and not run.exists()
    assert runner.state["stage0"]["done"]
