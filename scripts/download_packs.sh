#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${DATA_DIR:-${REPO_DIR}/DATA}"
PACKS_REPO="${1:-${HF_PACKS_REPO:-}}"
PACKS_SUBDIR="${PACKS_SUBDIR:-v63_hw_egl_256}"
HF_MAX_WORKERS="${HF_MAX_WORKERS:-8}"

if [ -z "${PACKS_REPO}" ]; then
    echo "[ERROR] Usage: HF_TOKEN=... bash scripts/download_packs.sh <hf-dataset-repo>" >&2
    exit 2
fi
if [ "$#" -ge 2 ] && [ -z "${HF_TOKEN:-}" ]; then
    export HF_TOKEN="$2"
fi

export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
export HF_HUB_OFFLINE="0"
export TRANSFORMERS_OFFLINE="0"

for _p in "${REPO_DIR}/.venv/bin" "${REPO_DIR}/baselines/.venv_train/bin" "${HOME:-}/.local/bin" "${HOME:-}/.cargo/bin"; do
    if [ -n "${_p}" ] && [ -d "${_p}" ]; then
        case ":${PATH}:" in
            *":${_p}:"*) ;;
            *) export PATH="${_p}:${PATH}" ;;
        esac
    fi
done

mkdir -p "${DATA_DIR}"
AS_DIR="${DATA_DIR}/ActionSketch"
STORAGE_DIR="${STORAGE_DIR:-}"
if [ -z "${STORAGE_DIR}" ]; then
    if [ -L "${AS_DIR}" ] && [ -e "${AS_DIR}" ]; then
        _cand_parent="$(dirname "$(readlink -f "${AS_DIR}")")"
        if [ -d "${_cand_parent}" ] && [ -w "${_cand_parent}" ]; then
            STORAGE_DIR="${_cand_parent}"
        else
            STORAGE_DIR="${DATA_DIR}"
        fi
    else
        STORAGE_DIR="${DATA_DIR}"
    fi
fi
PACKS_DST="${STORAGE_DIR}/packs_v63"
mkdir -p "${PACKS_DST}"

if command -v hf >/dev/null 2>&1; then
    hf download "${PACKS_REPO}" \
        --repo-type dataset \
        --include "${PACKS_SUBDIR}/*" \
        --local-dir "${PACKS_DST}" \
        --max-workers "${HF_MAX_WORKERS}"
elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "${PACKS_REPO}" \
        --repo-type dataset \
        --include "${PACKS_SUBDIR}/*" \
        --local-dir "${PACKS_DST}" \
        --max-workers "${HF_MAX_WORKERS}"
else
    PY_BIN=""
    for _py in "${REPO_DIR}/.venv/bin/python" "${REPO_DIR}/baselines/.venv_train/bin/python" "$(command -v python3 2>/dev/null || true)"; do
        if [ -n "${_py}" ] && [ -x "${_py}" ]; then
            PY_BIN="${_py}"
            break
        fi
    done
    if [ -z "${PY_BIN}" ]; then
        echo "[ERROR] hf, huggingface-cli, or python3 with huggingface_hub is required." >&2
        exit 1
    fi
    "${PY_BIN}" - "${PACKS_REPO}" "${PACKS_SUBDIR}/*" "${PACKS_DST}" "${HF_MAX_WORKERS}" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
repo, inc, dst, workers = sys.argv[1:5]
snapshot_download(
    repo_id=repo,
    repo_type="dataset",
    local_dir=dst,
    allow_patterns=[inc],
    max_workers=int(workers),
    token=os.environ.get("HF_TOKEN") or None,
)
PY
fi

PACKS_REAL="$(readlink -f "${PACKS_DST}" 2>/dev/null || printf '%s' "${PACKS_DST}")"
LINK_DST="${DATA_DIR}/packs_v63"
LINK_REAL="$(readlink -f "${LINK_DST}" 2>/dev/null || printf '')"
if [ "${PACKS_REAL}" != "${LINK_REAL}" ]; then
    ln -sfn "${PACKS_REAL}" "${LINK_DST}"
fi

N_MG="0"
if [ -d "${PACKS_REAL}/${PACKS_SUBDIR}/mg12" ]; then
    N_MG="$({ find "${PACKS_REAL}/${PACKS_SUBDIR}/mg12" -maxdepth 1 -name '*.tar.zst' 2>/dev/null || true; } | wc -l | tr -d ' ')"
fi
N_RC="0"
if [ -d "${PACKS_REAL}/${PACKS_SUBDIR}/rc24_shards" ]; then
    N_RC="$({ find "${PACKS_REAL}/${PACKS_SUBDIR}/rc24_shards" -maxdepth 1 -name '*.tar.zst' 2>/dev/null || true; } | wc -l | tr -d ' ')"
fi
echo "[PACKS] dst=${PACKS_REAL} link=${LINK_DST} mg12=${N_MG}/12 rc24_shards=${N_RC}/24"
if [ "${N_MG}" -lt 12 ] || [ "${N_RC}" -lt 24 ]; then
    if [ "${ALLOW_PARTIAL_PACKS:-0}" = "1" ]; then
        echo "[WARN] Remote packs upload is still in progress (need 12/12 mg12 and 24/24 rc24_shards); re-run once upload finishes before launching training." >&2
    else
        echo "[ERROR] Incomplete packs downloaded (mg12=${N_MG}/12, rc24_shards=${N_RC}/24; need 12/12 and 24/24). Wait for upload to finish and re-run (or set ALLOW_PARTIAL_PACKS=1 to pre-fetch partial shards)." >&2
        exit 1
    fi
fi
