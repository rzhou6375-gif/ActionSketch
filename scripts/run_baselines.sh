#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RUN_BASELINES="1"
export RUN_ACTIONSKETCH="0"
export PIPELINE_ORDER="baselines_first"
export BASELINE_TRAIN_ONLY="${BASELINE_TRAIN_ONLY:-1}"

if [ "$#" -eq 0 ]; then
    exec bash "${SCRIPT_DIR}/run_pipeline.sh" global
fi
exec bash "${SCRIPT_DIR}/run_pipeline.sh" "$@"
