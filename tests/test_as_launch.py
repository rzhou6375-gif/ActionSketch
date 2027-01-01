import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

from scripts import as_launch, run_pipeline


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("env,expected", [
    ({}, (1, 0)),
    ({"WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8"}, (1, 0)),
    ({"ARNOLD_WORKER_NUM": "1"}, (1, 0)),
    ({"ARNOLD_ID": "0"}, (1, 0)),
    ({"NODE_RANK": "0", "WORLD_SIZE": "8"}, (1, 0)),
    ({"ARNOLD_WORKER_NUM": "2", "ARNOLD_ID": "0"}, (2, 0)),
    ({"ARNOLD_WORKER_NUM": "2", "ARNOLD_ID": "1", "NNODES": "1", "NODE_RANK": "0"}, (2, 1)),
    ({"NNODES": "2", "NODE_RANK": "1"}, (2, 1)),
    ({"GROUP_WORLD_SIZE": "2", "GROUP_RANK": "1"}, (2, 1)),
])
def test_node_topology(env, expected):
    assert as_launch.topology(env) == expected


@pytest.mark.parametrize("env", [
    {"ARNOLD_WORKER_NUM": "2"},
    {"ARNOLD_WORKER_NUM": "2", "NODE_RANK": "0", "NNODES": "1"},
    {"ARNOLD_ID": "0", "NNODES": "2"},
    {"ARNOLD_WORKER_1_HOST": "worker-1"},
    {"ARNOLD_WORKER_1_HOST": "worker-1", "ARNOLD_ID": "0"},
    {"ARNOLD_WORKER_1_HOST": "worker-1", "NNODES": "1", "NODE_RANK": "0"},
    {"ARNOLD_WORKER_NUM": "2", "ARNOLD_ID": "2"},
    {"ARNOLD_WORKER_NUM": "0"},
    {"ARNOLD_ID": "worker-1"},
    {"NNODES": "1", "NODE_RANK": "1"},
])
def test_ambiguous_rank_never_defaults_to_primary(env):
    with pytest.raises(ValueError):
        as_launch.topology(env)


@pytest.mark.skipif(os.name == "nt", reason="Linux launcher")
def test_launcher_reuses_pinned_snapshot_and_separates_arnold_workers(tmp_path, monkeypatch):
    outer = tmp_path / "repo"
    snap = outer / "build/as-code-pinned"
    work = tmp_path / "work"
    for folder in (outer / "scripts", snap / "scripts", snap / "configs", work):
        folder.mkdir(parents=True)
    for f in ("as.sh", "scripts/as_launch.py"):
        shutil.copyfile(ROOT / f, outer / f)
    for f in ("as_inputs.py", "calvin_pack.py", "calvin_layout.py", "run_pipeline.sh", "run_pipeline.py"):
        shutil.copyfile(ROOT / "scripts" / f, snap / "scripts" / f)
    (snap / "configs/as_hf_inputs.json").write_text(json.dumps(dict(files={}, revision="v1", dataset="abc")))
    (work / "as-prepared.json").write_text(json.dumps(dict(kind="cache", revision="v1")))
    (snap / ".as-source-revision").write_text("a"*40)
    settings = outer / "build/as-train-root"
    settings.write_text(f"{work}\n{snap}\n{Path(sys.executable).parent.parent}\ntest\n")
    train_all = (ROOT / "scripts/train_all.sh").read_text()
    (snap / "scripts/train_all.sh").write_text('set -- "$@" --plan\n' + train_all)
    (outer / "build/setup_env.sh").write_text(
        'if [[ "$1" == local ]]; then export NODE_RANK=0 NNODES=1; fi\n'
        'export NPROC_PER_NODE=8 NUM_PROCESS=$((8 * NNODES))\n'
    )
    env = dict(PATH=os.environ["PATH"], HOME=str(tmp_path), ARNOLD_TRIAL_ID="example",
               CLUSTER_ROLE="primary", CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7")

    def plan(rank, size):
        result = subprocess.run(["bash", "as.sh", "train"], cwd=outer, timeout=30,
                                env=dict(env, ARNOLD_ID=str(rank), ARNOLD_WORKER_NUM=str(size)),
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"rank={rank}/{size}" in result.stdout
        receipt, = (work / "logs").glob(f"launch_receipt_*_r{rank}.json")
        doc = json.loads(receipt.read_text())
        assert doc["run_mode"] == ("local" if size == 1 else "global")
        assert doc["cluster_role"] == ("primary" if rank == 0 else "helper")
        assert doc["num_gpus"] == "8" and doc["plan_only"]
        assert doc["offline_cluster"] and not doc["run_baselines"]
        assert doc["repo_dir"] == str(snap) and doc["swanlab_mode"] == "online"
        cmd = doc["actionsketch_argv"]
        monkeypatch.setattr(sys, "argv", cmd[2:])
        args = run_pipeline.parse_args()
        args.host_tag_override = f"node-{rank}"
        assert args.repo_dir == snap and args.work_dir == work
        assert args.strict_git_sha == 1 and args.train_only_no_egl
        assert args.cluster_role == doc["cluster_role"]
        return args

    plan(0, 1)
    role1 = plan(1, 2)
    role0 = plan(0, 2)
    monkeypatch.setenv("ARNOLD_TRIAL_ID", "example")
    monkeypatch.setenv("ARNOLD_ID", "1")
    helper = run_pipeline.ActionSketchH100Pipeline(role1)
    try:
        claim = work / "cluster_queue/primary.claim"
        assert helper.is_helper and not claim.exists()
        monkeypatch.setenv("ARNOLD_ID", "0")
        primary = run_pipeline.ActionSketchH100Pipeline(role0)
        try:
            assert not primary.is_helper
            assert primary.state["locked_repo_git_sha"] == "a"*40
            assert json.loads(claim.read_text())["host"] == "node-0"
            primary._write_primary_heartbeat()
            monkeypatch.setenv("ARNOLD_ID", "1")
            late = run_pipeline.ActionSketchH100Pipeline(role1)
            try:
                assert late.is_helper
            finally:
                late.close()
            assert json.loads(claim.read_text())["session_id"] == primary.session_id
            helper._cluster_poll_s = 0.03
            helper._helper_bind_timeout_s = 5
            helper._primary_stale_timeout_s = 5
            primary._cluster_poll_s = 0.03
            with ThreadPoolExecutor(1) as pool:
                running = pool.submit(helper.run)
                try:
                    until = time.monotonic() + 5
                    while not primary._active_helper_slot_count() and time.monotonic() < until:
                        if running.done():
                            running.result()
                            pytest.fail("helper exited before the primary")
                        time.sleep(0.03)
                    assert primary._active_helper_slot_count() == 1
                finally:
                    primary._signal_cluster_exit(ok=True)
                running.result(timeout=10)
            assert not (work / "cluster_queue/PIPELINE_FAILED.json").exists()
        finally:
            primary.close()
    finally:
        helper.close()
