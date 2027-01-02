#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
base="$(pwd -P)"
settings="$base/build/as-train-root"
mode="${1:-}"
case "$mode" in
    env.config|refresh|download|data.prepare|train) ;;
    *) echo 'usage: bash as.sh env.config /absolute/work_dir | refresh | download | data.prepare | train' >&2; exit 2 ;;
esac
if [[ "$mode" == env.config || "$mode" == refresh ]]; then
    work="${2:-${AS_WORK_ROOT:-}}"
    if [[ "$mode" == refresh ]]; then
        mapfile -t prev < "$settings"
        work="${prev[0]}"
        [[ -d "$work" && -d "${prev[1]}" && -x "${prev[2]}/bin/python" ]] || exit 2
    fi
    [[ "$work" == /* && "$work" != / ]] || { echo 'Pass an absolute ActionSketch-only work directory.' >&2; exit 2; }
    mkdir -p "$base/build" "$work"
    work="$(cd "$work" && pwd -P)"
    [[ "$work" != / && "$work" != "$base" && ! -d "$work/baselines_work" && ! -d "$work/baselines_data" ]] || { echo 'Use a separate ActionSketch work directory.' >&2; exit 2; }
    rev="$(git rev-parse --verify HEAD)"
    work_id="$(printf '%s' "$work" | git hash-object --stdin)"
    code="$base/build/as-code-$rev-$work_id"
    if [[ ! -e "$code" ]]; then
        tmp="$(mktemp -d "$base/build/as-src.XXXXXXXX")"
        git archive "$rev" | tar -xf - -C "$tmp"
        printf '%s\n' "$rev" > "$tmp/.as-source-revision"
        mv -T "$tmp" "$code"
    fi
    [[ -f "$code/scripts/as_inputs.py" && -f "$code/scripts/calvin_pack.py" && -f "$code/configs/as_hf_inputs.json" ]] || exit 2
    lock="$base/uv.lock"
    if [[ "$mode" == refresh ]]; then lock="${prev[1]}/uv.lock"; fi
    if [[ -f "$lock" && ! -f "$code/uv.lock" ]]; then cp "$lock" "$code/uv.lock"; fi
    if [[ -f "$base/.env.swanlab" ]]; then ln -sfn "$base/.env.swanlab" "$code/.env.swanlab"; fi
    venv="$base/.venv"
    ready() {
        [[ -x "$1/bin/python" && -f "$1/.actionsketch_uv_ready.json" ]] || return 1
        "$1/bin/python" -B - "$code" "$1" <<'PY'
import hashlib, json, sys
from pathlib import Path
root, env = map(Path, sys.argv[1:])
meta = json.loads((env / ".actionsketch_uv_ready.json").read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ""
sys.exit(0 if sys.version_info[:2] == (3, 10) and meta.get("python") == "3.10"
         and meta.get("pyproject_sha256") == sha(root / "pyproject.toml")
         and meta.get("uv_lock_sha256") == sha(root / "uv.lock") else 1)
PY
    }
    if [[ "$mode" == refresh ]]; then
        venv="${prev[2]}"
        [[ "$work_id" == "${prev[3]}" ]] && ready "$venv" || { echo 'Work directory or environment changed. Run env.config.' >&2; exit 2; }
        (cd "$code" && CUDA_VISIBLE_DEVICES="" WORK_ROOT="$work" PYTHONPATH="$code" "$venv/bin/python" -B -m scripts.as_inputs refresh)
    elif ! ready "$venv"; then
        venv="$code/.venv"
        if ! ready "$venv"; then
            export UV_CACHE_DIR="$base/build/as-uv-cache" UV_PYTHON_INSTALL_DIR="$base/.uv_python"
            CUDA_VISIBLE_DEVICES="" SETUP_ENVS=train SETUP_BASELINES=0 REQUIRE_GPU_PREFLIGHT=0 VENV_DIR="$venv" bash "$code/scripts/setup_uv.sh"
            ready "$venv"
        fi
    fi
    tmp="$(mktemp "$base/build/as-env.XXXXXXXX")"
    printf '%s\n' "$work" "$code" "$venv" "$work_id" > "$tmp"
    mv -T "$tmp" "$settings"
    echo "ActionSketch environment ready. revision=$rev work=$work"
    exit 0
fi
[[ -s "$settings" ]] || { echo 'Run env.config first.' >&2; exit 2; }
mapfile -t cfg < "$settings"
export WORK_ROOT="${cfg[0]}" VENV_DIR="${cfg[2]}" AS_SOURCE_REPO="$base"
export PYTHON_BIN="$VENV_DIR/bin/python" CLUSTER_SETUP_ENV="$base/build/setup_env.sh"
export AUTO_SETUP_UV=0 INSTALL_MODELSCOPE=0 ALLOW_UNVERIFIED_VENV=0
export ACTIONSKETCH_LOCAL_CKPT_DIR="/tmp/as-$(id -u)-${cfg[3]}"
export RUN_BASELINES=0 RUN_ACTIONSKETCH=1 RUN_TAG=h100_actionsketch NUM_GPUS=8
export ACTIONSKETCH_TRAIN_ONLY_NO_EGL=1 ACTIONSKETCH_EVAL_DEFERRED=0 BASELINE_EVAL_DEFERRED=0
export ACTIONSKETCH_FAST_VERIFY=1 ACTIONSKETCH_SKIP_HF_CACHE_LOOKUP=1 CLEANUP_RAW_PARTS=0
export ACTIONSKETCH_STAGE_CKPT=auto ACTIONSKETCH_STAGE_RESUME=0 OFFLINE_CLUSTER=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}"
cd "${cfg[1]}"
export PYTHONPATH="$PWD"
if [[ "$mode" == download ]]; then
    unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
    export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
else
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
if [[ "$mode" == train ]]; then
    export SWANLAB_MODE="${SWANLAB_MODE:-online}" SWANLAB_ON_ONLINE_ERROR=offline
    exec "$PYTHON_BIN" -B -u "$base/scripts/as_launch.py"
else
    export CUDA_VISIBLE_DEVICES=""
fi
exec "$PYTHON_BIN" -B -u -m scripts.as_inputs "$mode"
