import errno
import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_fresh_counts_visible_devices_without_smi():
    script = (ROOT / "scripts/run_pipeline.sh").read_text()
    probe = script[script.index('DETECTED_GPUS="0"'):script.index('RESOLVED_NASTK=""')]
    bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe") if os.name == "nt" else "bash"
    env = {k:v for k,v in os.environ.items() if k.upper() in ("PATH","PATHEXT","SYSTEMROOT","WINDIR","COMSPEC","TEMP","TMP")}
    source = r'''
set -euo pipefail
_FRESH_TAG=clean
PYTHON_BIN=mock_torch
mock_torch() { [[ "$2" == *"torch.cuda.device_count()"* ]] && echo 8; }
nvidia-smi() { echo unexpected >&2; exit 1; }
''' + probe + '\necho "$NUM_GPUS"'
    for flags, expected in [({}, "8"), ({"CUDA_VISIBLE_DEVICES": "GPU-abcd,GPU-abce"}, "2"),
                            ({"NPROC_PER_NODE": "4"}, "4"), ({"NUM_GPUS": "16"}, "16")]:
        result = subprocess.run([bash, "--noprofile", "--norc", "-c", source], env=dict(env, **flags),
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0 and result.stdout.strip() == expected and "unexpected" not in result.stderr


def test_fresh_starts_both_nodes_on_distinct_outputs_without_touching_history(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copyfile(ROOT / "scripts/train_all.sh", scripts / "train_all.sh")
    real = (ROOT / "scripts/run_pipeline.sh").read_text()
    short = real[:real.index('mkdir -p "${WORK_ROOT}/logs"')]
    short = r'''
_tenths=0
sleep() {
    case "$1" in
        1) _tenths=$((_tenths + 10)) ;;
        0.1) _tenths=$((_tenths + 1)) ;;
        *) command sleep "$1" ;;
    esac
    if [ "$_tenths" = 50 ] && [ "${RUN_TAG:-}" = "delayed" ]; then
        mkdir "${WORK_ROOT}/.fresh-layout"
    fi
}
''' + short
    short += r'''
printf 'CHOSEN=%s|%s|%s|%s|%s|%s|%s|%s\n' "$WORK_ROOT" "$RUN_TAG" "$_BASE_DATA_DIR" "$BASELINE_PACKS_DIR" "$SWANLAB_MODE" "$AS_BASELINE_STAGE_CKPT" "$ACTIONSKETCH_STAGE_CKPT" "$STRICT_GIT_SHA"
'''
    (scripts / "run_pipeline.sh").write_bytes(short.encode("utf8"))
    old = tmp_path / "work_h100"
    packs = old / "baselines_work/h100_v31_main/packs"
    packs.mkdir(parents=True)
    data = old / "baselines_data"
    data.mkdir()
    state = old / "pipeline_state.json"
    state.write_text('{"locked_repo_git_sha":"old"}')
    slot = packs.parent / "slow/rc24/cmd_42/resume_state/resume_meta.json"
    slot.parent.mkdir(parents=True)
    slot.write_text('{"successful_steps":2000}')
    new = tmp_path / "work_h100_clean01"
    env = {k:v for k,v in os.environ.items() if k.upper() in ("PATH","PATHEXT","SYSTEMROOT","WINDIR","COMSPEC","TEMP","TMP")}
    env.update(WORK_ROOT=old.as_posix(), SWANLAB_MODE="online", STRICT_GIT_SHA="0", ARNOLD_WORKER_NUM="2")
    bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe") if os.name == "nt" else "bash"

    def launch(rank, *options):
        return subprocess.run([bash, "scripts/train_all.sh", "global", "--fresh", *options], cwd=tmp_path,
                              env=dict(env, ARNOLD_ID=str(rank)), capture_output=True, text=True, timeout=60)

    for rank in (1, 0):
        result = launch(rank, "clean01")
        assert result.returncode == 0, result.stderr
        fields = result.stdout.split("CHOSEN=")[-1].strip().split("|")
        assert fields == [new.as_posix(), "clean01", data.as_posix(), packs.as_posix(), "online", "auto", "auto", "0"]
    assert launch(0, "clean01").returncode != 0
    assert launch(0, "../bad").returncode != 0
    assert launch(0, "other", "--work-dir", old.as_posix()).returncode != 0
    assert not (new / "pipeline_state.json").exists() and not (new / "baselines_work").exists()
    assert state.read_text() == '{"locked_repo_git_sha":"old"}'
    assert slot.read_text() == '{"successful_steps":2000}'
    assert launch(0, "preview", "--plan").returncode == 0
    assert not (tmp_path / "work_h100_preview/.fresh-rank-0").exists()
    (tmp_path / "work_h100_delayed").mkdir()
    assert launch(1, "delayed").returncode == 0
    assert (tmp_path / "work_h100_delayed/.fresh-rank-1").is_dir()
    assert launch(1, "delayed").returncode != 0
    unrelated = tmp_path / "work_h100_used/baselines_work/used/results"
    unrelated.mkdir(parents=True)
    assert launch(0, "used").returncode != 0
    assert not (tmp_path / "work_h100_used/.fresh-rank-0").exists()


def test_fresh_actionsketch_mount_retries_and_preserves_source(tmp_path, monkeypatch):
    from actionsketch import ckpt_io as io

    source = tmp_path / "nas/model.pt"
    source.parent.mkdir()
    source.write_bytes(b"original")
    monkeypatch.setenv("ACTIONSKETCH_NAS_PREFIXES", str(source.parent))
    monkeypatch.setenv("ACTIONSKETCH_LOCAL_CKPT_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("ACTIONSKETCH_REQUIRE_NASTK", "0")
    monkeypatch.setenv("ACTIONSKETCH_PREFER_MOUNT", "1")
    monkeypatch.setattr(io, "resolve_nastk_bin", lambda: pytest.fail("unnecessary nastk startup"))
    copy = shutil.copy2
    attempts = []

    def transient(src, dst):
        attempts.append(src)
        if len(attempts) == 1:
            Path(dst).write_bytes(b"partial")
            raise OSError(errno.ESTALE, "stale mount")
        return copy(src, dst)

    monkeypatch.setattr(io.shutil, "copy2", transient)
    local = io.stage_ckpt_for_load(source, force=True)
    assert local != source and len(attempts) == 2
    assert local.read_bytes() == source.read_bytes() == b"original"
