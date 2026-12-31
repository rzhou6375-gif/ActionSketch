#!/usr/bin/env bash
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -L)"
account_dir="${repo%/Code/Research/ModelArch/ActionSketch}"
tag=h100_f8d9769377a6404e8dabfe747e2d59c5_w8p8_retry1
export WORK_ROOT="${WORK_ROOT:-/mnt/bn/pistis/${account_dir##*/}/DATASET/ZHOURU1/work_h100}"
export AS_BASELINE_WRIST_LOCAL_GIB=164

case "$*" in
    env.config)
        cd "$repo"
        git switch main
        exec git pull --ff-only origin main
        ;;
    data.prepare)
        cd "$repo/baselines"
        exec .venv_train/bin/python -B -m scripts.prepare_fast_inputs --resume-run "$tag"
        ;;
    train)
        cd "$repo"
        export SWANLAB_MODE=online SWANLAB_ON_ONLINE_ERROR=offline
        export RUN_ACTIONSKETCH=0 AS_BASELINE_COSCHEDULE_CSDW="${AS_BASELINE_COSCHEDULE_CSDW:-0}"
        export AS_BASELINE_FAST_PER_GPU="${AS_BASELINE_FAST_PER_GPU:-2}"
        exec bash scripts/train_all.sh global --resume-run "$tag"
        ;;
    *)
        echo 'Usage: bash h100.sh {env.config|data.prepare|train}' >&2
        exit 2
        ;;
esac
