import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "entry, mode_env, mode_file, expected",
    [
        ("train_all.sh", {}, None, "disabled"),
        ("train_all.sh", {"SWANLAB_MODE": " Disabled "}, None, "Disabled"),
        ("train_all.sh", {"ACTIONSKETCH_SWANLAB_MODE": "offline"}, None, "offline"),
        ("train_all.sh", {}, "local", "local"),
        ("train_all.sh", {"SWANLAB_MODE": "offline"}, "local", "offline"),
        ("run_pipeline.sh", {}, None, "offline"),
    ],
)
def test_tracking_mode_and_sdk_probe(tmp_path, entry, mode_env, mode_file, expected):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copyfile(ROOT / "scripts" / "train_all.sh", scripts / "train_all.sh")
    launcher = (ROOT / "scripts" / "run_pipeline.sh").read_text(encoding="utf-8")
    config_end = launcher.index('\nVENV_DIR="')
    probe_start = launcher.index('\nif [ -n "${EGL_VENDOR_JSON}" ]; then\n    export __EGL_VENDOR_LIBRARY_FILENAMES=')
    probe_end = launcher.index('\nif [ "${CLI_PLAN_ONLY}" != "1" ]; then\n    if [ "${SHOULD_CHAIN_BASELINES}"', probe_start)
    (scripts / "run_pipeline.sh").write_bytes((launcher[:config_end] + r'''
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
RUN_ACTIONSKETCH=1
SHOULD_CHAIN_BASELINES=1
EGL_VENDOR_JSON=""
log_msg() { printf '%s\n' "$*"; }
''' + launcher[probe_start:probe_end] + '\nprintf "MODE=%s\\n" "$SWANLAB_MODE"\n').encode())
    work = tmp_path / "work"
    work.mkdir()
    if mode_file is not None:
        (work / ".env").write_text(f"SWANLAB_MODE={mode_file}\n", encoding="utf-8")

    for venv, branch in ((".venv", "actionsketch"), ("baselines/.venv_train", "baseline")):
        interpreter = tmp_path / venv / "bin" / "python"
        interpreter.parent.mkdir(parents=True)
        interpreter.write_bytes(f'''#!/usr/bin/env bash
case "$*" in
    *"import swanlab"*) printf '%s\\n' {branch} >> "$SDK_PROBE_LOG"; echo synthetic-version ;;
    *) exit 25 ;;
esac
'''.encode())
        interpreter.chmod(0o755)

    probes = tmp_path / "probes.log"
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in ("PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP")
    }
    env.update(
        SDK_PROBE_LOG=probes.as_posix(),
        WORK_ROOT=work.as_posix(),
    )
    env.update(mode_env)
    bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe") if os.name == "nt" else "bash"
    result = subprocess.run(
        [bash, (scripts / entry).as_posix(), "global"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1].removeprefix("MODE=").strip() == expected
    assert (probes.read_text().splitlines() if probes.exists() else []) == (
        [] if expected.lower() == "disabled" else ["actionsketch", "baseline"]
    )


@pytest.mark.parametrize(
    "cwd, tracker_import, tracker_args",
    [
        (ROOT, "from actionsketch.schema import OptionalWandbLogger as Tracker", "save_dir=target"),
        (ROOT / "baselines", "from scripts.cluster import OptionalWandbRun as Tracker", "name='test', log_dir=target"),
    ],
)
def test_disabled_tracker_never_loads_sdk_or_starts_io(tmp_path, cwd, tracker_import, tracker_args):
    target = tmp_path / "swanlog"
    script = f"""
import builtins
import os
import socket
import threading
from pathlib import Path
{tracker_import}

target = Path({str(target)!r})
os.environ['SWANLAB_MODE'] = 'disabled'
os.environ['SWANLAB_LOG_DIR'] = str(target)
attempts = []
original_import = builtins.__import__

def track_import(name, *args, **kwargs):
    if name.partition('.')[0] == 'swanlab':
        attempts.append('import')
        raise RuntimeError('SwanLab SDK loaded while disabled')
    return original_import(name, *args, **kwargs)

def track_io(*args, **kwargs):
    attempts.append('call')
    raise RuntimeError('SwanLab I/O attempted while disabled')

builtins.__import__ = track_import
socket.create_connection = track_io
threading.Thread = track_io
tracker = Tracker(project='test', {tracker_args})
tracker.log({{'loss': 1.0}}, step=1)
tracker.finish()
assert not attempts and not target.exists(), attempts
"""
    subprocess.run([sys.executable, "-B", "-c", script], cwd=cwd, check=True, timeout=60)
