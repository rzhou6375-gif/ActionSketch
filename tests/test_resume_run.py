import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_resume_run_requires_original_contract_and_preserves_paths(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copyfile(ROOT / "scripts/train_all.sh", scripts / "train_all.sh")
    script = (ROOT / "scripts/run_pipeline.sh").read_text()
    prefix = script[:script.index('mkdir -p "${WORK_ROOT}/logs"')]
    (scripts / "run_pipeline.sh").write_text(
        prefix + '\nprintf "%s|%s|%s|%s|%s|%s|%s\\n" "$WORK_ROOT" "$RUN_TAG" "$_BASE_DATA_DIR" "$_FRESH_TAG" "$RUN_BASELINES" "$RUN_ACTIONSKETCH" "$PIPELINE_ORDER"\n',
        encoding="utf-8",
    )
    bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe") if os.name == "nt" else "bash"
    env = {key: value for key, value in os.environ.items() if key.upper() in (
        "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP",
    )}
    source = tmp_path / "work_h100"
    data = source / "baselines_data"
    data.mkdir(parents=True)
    tag = "existing_run"
    output = tmp_path / f"work_h100_{tag}"
    baseline = output / "baselines_work" / tag
    (baseline / "packs").mkdir(parents=True)
    contract = baseline / "contract.json"
    settings = {
        "data_dir": str(data.resolve()),
        "local_only": "True",
        "smoke": "False",
        "rc_mode": "rc24",
        "rc_action_mode": "12d",
    }
    original = json.dumps(settings)
    contract.write_text(original)
    marker = output / ".fresh-rank-0"
    marker.mkdir()
    env.update(WORK_ROOT=source.as_posix(), PYTHON_BIN=Path(sys.executable).as_posix(), RUN_TAG="wrong_default")

    def launch(*options, mode="global", rank="0"):
        return subprocess.run(
            [bash, "scripts/train_all.sh", mode, "--resume-run", *options],
            cwd=tmp_path, env=dict(env, ARNOLD_ID=rank), capture_output=True, text=True, timeout=30,
        )

    env.update(RUN_ACTIONSKETCH="0")
    for rank in ("0", "1"):
        result = launch(tag, rank=rank)
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines()[-1].split("|") == [output.as_posix(), tag, data.as_posix(), "", "1", "0", "baselines_first"]
    env.update(RUN_BASELINES="0", RUN_ACTIONSKETCH="1", PIPELINE_ORDER="actionsketch_first")
    assert launch(tag).stdout.splitlines()[-1].endswith("|0|1|actionsketch_first")
    assert not (output / ".fresh-rank-1").exists()
    assert marker.is_dir() and contract.read_text() == original
    assert not (output / "baselines_data").exists()
    assert launch("missing").returncode != 0
    assert not (tmp_path / "work_h100_missing").exists()
    assert launch("../unsafe").returncode != 0
    assert launch(tag, "--fresh").returncode != 0
    assert launch(tag, mode="local").returncode != 0

    contract.write_text(json.dumps(dict(settings, data_dir=str(tmp_path))))
    mismatch = launch(tag)
    assert mismatch.returncode != 0 and "original offline RC24 training contract" in mismatch.stderr
    env["AS_BASELINE_ALLOW_RELOCATED_DATA"] = "1"
    original = contract.read_bytes()
    for rank in ("0", "1"):
        result = launch(tag, rank=rank)
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines()[-1].split("|")[2] == data.as_posix()
        assert contract.read_bytes() == original
    contract.write_text(json.dumps(dict(settings, data_dir=str(tmp_path), rc_action_mode="7d")))
    assert launch(tag).returncode != 0


def test_h100_train_honors_overrides_without_modifying_script(tmp_path):
    shutil.copyfile(ROOT / "h100.sh", tmp_path / "h100.sh")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/train_all.sh").write_text(
        'echo "$WORK_ROOT|$AS_BASELINE_COSCHEDULE_CSDW|$AS_BASELINE_FAST_PER_GPU|$RUN_ACTIONSKETCH|$*"\n'
    )
    bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe") if os.name == "nt" else "bash"
    env = {k: v for k, v in os.environ.items() if k.upper() in ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC")}
    env["WORK_ROOT"] = "/data2/new volume/saved"

    def run():
        return subprocess.check_output([bash, "h100.sh", "train"], cwd=tmp_path, env=env, text=True, timeout=15)

    assert run().startswith(env["WORK_ROOT"] + "|0|2|0|global --resume-run ")
    env["AS_BASELINE_COSCHEDULE_CSDW"] = "1"
    assert run().startswith(env["WORK_ROOT"] + "|1|2|0|global --resume-run ")
