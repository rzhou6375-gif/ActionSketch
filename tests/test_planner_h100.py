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


def test_pipeline_base_env_sets_expandable_segments_by_default(tmp_path, monkeypatch):
    runner = object.__new__(pipeline.ActionSketchH100Pipeline)
    runner.repo_dir = ROOT
    runner.work_dir = tmp_path
    runner._is_train_only_no_egl = lambda: True

    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("GLOO_SOCKET_IFNAME", raising=False)
    assert "PYTORCH_CUDA_ALLOC_CONF" not in runner._base_env()
    assert "GLOO_SOCKET_IFNAME" not in runner._base_env()
    env_default = runner._base_env(planner_train=True)
    assert env_default["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert env_default["GLOO_SOCKET_IFNAME"] == "lo"

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "eth0")
    env_override = runner._base_env(planner_train=True)
    assert env_override["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:128"
    assert env_override["GLOO_SOCKET_IFNAME"] == "eth0"

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "")
    env_empty = runner._base_env(planner_train=True)
    assert env_empty["PYTORCH_CUDA_ALLOC_CONF"] == ""


def test_planner_train_uses_cpu_gloo_for_object_collectives_and_frees_cuda_cache_before_dcp(tmp_path):
    import ast
    import os
    import subprocess
    import sys

    src_path = ROOT / "planner/train_calvin_ft.py"
    src = src_path.read_text(encoding="utf-8")
    assert 'backend="cpu:gloo,cuda:nccl"' in src
    assert "device_id=device" in src
    assert 'os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")' in src
    assert 'os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")' in src

    tree = ast.parse(src, filename=str(src_path))
    save_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "save_dcp_checkpoint":
            save_fn = node
            break
    assert save_fn is not None

    call_order = []
    for node in ast.walk(save_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("zero_grad", "empty_cache", "save"):
                call_order.append((node.lineno, node.func.attr))
    call_order.sort()
    names = [name for _, name in call_order]
    assert "zero_grad" in names and "empty_cache" in names and "save" in names
    assert names.index("zero_grad") < names.index("empty_cache") < names.index("save")

    ckpt_dir = tmp_path / "dcp_roundtrip"
    probe = tmp_path / "dcp_gloo_probe.py"
    probe.write_text(
        "import datetime, os, sys, torch, torch.distributed as dist, torch.distributed.checkpoint as dcp\n"
        "from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict\n"
        "from torch.distributed.checkpoint.stateful import Stateful\n"
        "class AppState(Stateful):\n"
        "    def __init__(self, m, o):\n"
        "        self.m, self.o = m, o\n"
        "    def state_dict(self):\n"
        "        msd, osd = get_state_dict(self.m, self.o)\n"
        "        return {'model': msd, 'optimizer': osd}\n"
        "    def load_state_dict(self, sd):\n"
        "        set_state_dict(self.m, self.o, model_state_dict=sd['model'], optim_state_dict=sd['optimizer'])\n"
        "os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo')\n"
        "dist.init_process_group(backend='gloo', timeout=datetime.timedelta(seconds=30))\n"
        "seen = [None, None]\n"
        "dist.all_gather_object(seen, dist.get_rank())\n"
        "assert seen == [0, 1]\n"
        "torch.manual_seed(7)\n"
        "m = torch.nn.Linear(4, 2)\n"
        "o = torch.optim.AdamW(m.parameters(), lr=1e-2)\n"
        "x1 = torch.arange(8, dtype=torch.float32).reshape(2, 4)\n"
        "x2 = x1 * 0.5 + 1.0\n"
        "(m(x1).pow(2).sum()).backward()\n"
        "o.step()\n"
        "o.zero_grad(set_to_none=True)\n"
        "dcp.save({'app': AppState(m, o)}, checkpoint_id=sys.argv[1])\n"
        "(m(x2).pow(2).sum()).backward()\n"
        "o.step()\n"
        "expected = m.state_dict()\n"
        "m2 = torch.nn.Linear(4, 2)\n"
        "with torch.no_grad():\n"
        "    m2.weight.zero_()\n"
        "    m2.bias.zero_()\n"
        "o2 = torch.optim.AdamW(m2.parameters(), lr=1e-2)\n"
        "dcp.load({'app': AppState(m2, o2)}, checkpoint_id=sys.argv[1])\n"
        "(m2(x2).pow(2).sum()).backward()\n"
        "o2.step()\n"
        "assert all(torch.equal(v, expected[k]) for k, v in m2.state_dict().items())\n"
        "for p1, p2 in zip(m.parameters(), m2.parameters()):\n"
        "    assert all(torch.equal(v, o2.state[p2][k]) for k, v in o.state[p1].items())\n"
        "dist.destroy_process_group()\n",
        encoding="utf-8",
    )
    probe_env = dict(os.environ, GLOO_SOCKET_IFNAME="lo")
    res = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc_per_node=2", str(probe), str(ckpt_dir)],
        env=probe_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.parametrize("trainer", [
    "789672eda8efdbf843c181a3c78bb468494da518cc7a832f228c2f241e7f0a1d",
    "3021189aad8302b0d8bc6ca41f1b97c80daded3fc73e63d083ab911c66e8d0bf",
])
def test_planner_resume_only_accepts_reviewed_trainer_change(trainer):
    import hashlib
    from planner.train_calvin_ft import _resume_contract

    def make_contract(source, **updates):
        doc = {"code_sha256": {"train_calvin_ft.py": source, "llada.py": "b" * 64},
               "preset_sha256": pipeline.sha256_file(PRESET), "train_seed": 509,
               "micro_batch": 8, "gas": 5, "global_batch": 320, **updates}
        payload = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        doc["contract_sha256"] = hashlib.sha256(payload).hexdigest()
        return doc

    active = pipeline.sha256_file(ROOT / "planner/train_calvin_ft.py")
    current = make_contract(active)
    old = make_contract(trainer)
    marker = {"step": 1000, "contract_sha256": old["contract_sha256"]}
    new = {"step": 2000, "contract_sha256": current["contract_sha256"]}
    for latest in (None, marker, dict(new, step=900)):
        assert _resume_contract(current, marker, marker, latest) == old
    assert _resume_contract(current, new, new, new) == current
    for bad in (make_contract(active, train_seed=508), make_contract(active, micro_batch=10, gas=4),
                make_contract(active, preset_sha256="d" * 64), make_contract("c" * 64)):
        with pytest.raises(ValueError, match="Incompatible"):
            _resume_contract(bad, marker, marker, marker)
    with pytest.raises(ValueError, match="LATEST"):
        _resume_contract(current, marker, marker, dict(new, step=1000))
    with pytest.raises(ValueError, match="disagree"):
        _resume_contract(current, marker, dict(new, step=1000), None)
    with pytest.raises(ValueError, match="disagree"):
        _resume_contract(current, marker, dict(marker, step=999), None)
    custom_old = make_contract(trainer, preset_sha256="a" * 64)
    custom_new = make_contract(active, preset_sha256="a" * 64)
    custom_marker = dict(marker, contract_sha256=custom_old["contract_sha256"])
    with pytest.raises(ValueError, match="Incompatible"):
        _resume_contract(custom_new, custom_marker, custom_marker, None)
    assert _resume_contract(custom_old, custom_marker, custom_marker, None) == custom_old
