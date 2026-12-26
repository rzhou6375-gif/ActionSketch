#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

if [ "$#" -ge 1 ] && [ -z "${HF_TOKEN:-}" ]; then
    export HF_TOKEN="$1"
fi
export STORAGE_DIR="${STORAGE_DIR:-/mnt/bn/pistis/moranli/DATASET/ZHOURU1}"
export DATA_DIR="${DATA_DIR:-${REPO_DIR}/DATA}"

git pull --ff-only origin main
bash "${SCRIPT_DIR}/download_data.sh"
bash "${SCRIPT_DIR}/download_packs.sh" "${HF_PACKS_REPO:-ZHOURU1/CAF-VLA-packs}"
