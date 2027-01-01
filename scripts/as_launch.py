import os
from pathlib import Path

from scripts import as_inputs as inputs
from scripts.calvin_pack import packed


def topology(env):
    pairs = (
        ("ARNOLD_WORKER_NUM", "ARNOLD_ID"),
        ("MLP_WORKER_NUM", "MLP_ROLE_INDEX"),
        ("BYTED_NUM_NODES", "BYTED_NODE_RANK"),
        ("PET_NNODES", "PET_NODE_RANK"),
        ("SLURM_NNODES", "SLURM_NODEID"),
        ("NNODES", "NODE_RANK"),
        ("GROUP_WORLD_SIZE", "GROUP_RANK"),
    )

    multiple_hosts = env.get("ARNOLD_WORKER_1_HOST") or env.get("ARNOLD_EXECUTOR_1_HOST")
    for size, index in pairs:
        count = env.get(size, "").strip()
        rank = env.get(index, "").strip()
        if not count and not rank:
            continue
        if not count and rank == "0" and all(
            env.get(n, "").strip() in ("", "1") and env.get(r, "").strip() in ("", "0")
            for n, r in pairs
        ):
            count = "1"
        if multiple_hosts and (not count.isdecimal() or int(count) < 2):
            raise ValueError("Multiple Arnold hosts but no matching worker count.")
        if count == "1" and not rank:
            rank = "0"
        if count.isdecimal() and rank.isdecimal() and int(rank) < int(count):
            return int(count), int(rank)
        raise ValueError(f"Missing or inconsistent node identity: {size}={count!r} {index}={rank!r}. "
                         "Use one 8-GPU worker or supply distinct scheduler node ranks.")
    if multiple_hosts:
        raise ValueError("Multiple Arnold workers but no node identity. Set ARNOLD_WORKER_NUM and ARNOLD_ID.")
    return 1, 0


def launch(work):
    nodes, rank = topology(os.environ)
    mode = "global" if nodes > 1 else "local"
    role = "primary" if rank == 0 else "helper"
    os.environ.update(CLUSTER_ROLE=role, NODE_RANK=str(rank), NNODES=str(nodes))
    print(f"[AS launch] trial={os.environ.get('ARNOLD_TRIAL_ID', '-')} rank={rank}/{nodes} "
          f"role={role} mode={mode} launcher={__file__} snapshot={inputs.CODE} work={work}", flush=True)
    doc = inputs.read(work / "as-prepared.json")
    if doc.get("revision") != inputs.SPEC["revision"] or doc.get("kind") not in ("pack", "cache"):
        raise RuntimeError("Run data.prepare before allocating GPUs")
    if doc["kind"] == "pack" and not packed(work / "calvin_data", full_abc=True):
        raise RuntimeError("Prepared frames missing on this node. Check the shared work mount.")
    inputs.check_local_inputs()
    os.environ.update(HF_REPO_ID=inputs.SPEC["dataset"], HF_REVISION=inputs.SPEC["revision"],
                      ACTIONSKETCH_INPUT_KIND=doc["kind"])
    os.environ.pop("HF_PREDOWNLOAD_DIR", None)
    os.execvp("bash", ["bash", "scripts/train_all.sh", mode, "--train-only-no-egl",
                       "--work-dir", str(work), "--run-tag", inputs.TAG])


if __name__ == "__main__":
    launch(Path(os.environ["WORK_ROOT"]))
