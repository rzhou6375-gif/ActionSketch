#!/usr/bin/env bash
set -euo pipefail
export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"

LAUNCH_PWD="$(pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

CLI_RUN_MODE=""
if [ "$#" -gt 0 ] && { [ "$1" = "global" ] || [ "$1" = "local" ]; }; then
    CLI_RUN_MODE="$1"
    shift
fi
_FRESH_TAG=""
_RESUME_TAG=""
if [ "${_ACTIONSKETCH_TRAIN_ALL:-0}" = "1" ] && [ "${1:-}" = "--fresh" ]; then
    _FRESH_TAG="${2:-}"
    if [[ ! "${_FRESH_TAG}" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]] || { [ "$#" -gt 2 ] && { [ "$#" -ne 3 ] || [ "$3" != "--plan" ]; }; }; then
        echo "[ERROR] Usage: bash scripts/train_all.sh global --fresh NEW_TAG [--plan]" >&2
        exit 2
    fi
    shift 2
elif [ "${_ACTIONSKETCH_TRAIN_ALL:-0}" = "1" ] && [ "${1:-}" = "--resume-run" ]; then
    _RESUME_TAG="${2:-}"
    if [ "${CLI_RUN_MODE}" != "global" ] || [ "$#" -ne 2 ] || [[ ! "${_RESUME_TAG}" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]]; then
        echo "[ERROR] Usage: bash scripts/train_all.sh global --resume-run TAG" >&2
        exit 2
    fi
    shift 2
fi
_EXISTING_INPUTS_TAG="${_FRESH_TAG:-${_RESUME_TAG}}"

abs_path_from_launch() {
    local p="$1"
    if [ -z "${p}" ]; then
        printf ''
        return 0
    fi
    case "${p}" in
        /*|[A-Za-z]:/*) printf '%s' "${p}" ;;
        *) printf '%s/%s' "${LAUNCH_PWD}" "${p}" ;;
    esac
}

CLI_DISABLE_CHAIN_BASELINES="0"
SKIP_HF_DOWNLOAD_CLI="0"
SKIP_HF_RESULTS_CLI="0"
SKIP_MS_UPLOAD_CLI="0"
CLI_EVAL_DEFERRED="0"
CLI_TRAIN_ONLY_NO_EGL="0"
CLI_PLAN_ONLY="0"
CLI_RESULTS_HF_REPO=""
CLI_RUN_TAG=""
CLI_WORK_DIR=""
FORWARD_ARGS=()
_expect_next=""
for _arg in "$@"; do
    if [ -n "${_expect_next}" ]; then
        if [ "${_expect_next}" = "results_hf_repo" ]; then
            CLI_RESULTS_HF_REPO="${_arg}"
        elif [ "${_expect_next}" = "run_tag" ]; then
            CLI_RUN_TAG="${_arg}"
        elif [ "${_expect_next}" = "work_dir" ]; then
            CLI_WORK_DIR="${_arg}"
        fi
        FORWARD_ARGS+=("${_arg}")
        _expect_next=""
        continue
    fi
    case "${_arg}" in
        --plan)
            CLI_PLAN_ONLY="1"
            continue
            ;;
        --fresh|--fresh=*)
            echo "[ERROR] Use scripts/train_all.sh global --fresh NEW_TAG [--plan]" >&2
            exit 2
            ;;
        --resume-run|--resume-run=*)
            echo "[ERROR] Use scripts/train_all.sh global --resume-run TAG" >&2
            exit 2
            ;;
        -h|--help|--start-stage|--start-stage=*|--only-stage|--only-stage=*|--stop-after-stage|--stop-after-stage=*)
            CLI_DISABLE_CHAIN_BASELINES="1"
            ;;
        --eval-deferred)
            CLI_EVAL_DEFERRED="1"
            ;;
        --train-only-no-egl)
            CLI_TRAIN_ONLY_NO_EGL="1"
            ;;
        --skip-hf-download)
            SKIP_HF_DOWNLOAD_CLI="1"
            ;;
        --skip-hf-results-upload)
            SKIP_HF_RESULTS_CLI="1"
            ;;
        --skip-ms-upload)
            SKIP_MS_UPLOAD_CLI="1"
            ;;
        --results-hf-repo)
            _expect_next="results_hf_repo"
            ;;
        --results-hf-repo=*)
            CLI_RESULTS_HF_REPO="${_arg#--results-hf-repo=}"
            ;;
        --run-tag)
            _expect_next="run_tag"
            ;;
        --run-tag=*)
            CLI_RUN_TAG="${_arg#--run-tag=}"
            ;;
        --work-dir)
            _expect_next="work_dir"
            ;;
        --work-dir=*)
            CLI_WORK_DIR="${_arg#--work-dir=}"
            ;;
    esac
    FORWARD_ARGS+=("${_arg}")
done

if [ -n "${HOME:-}" ]; then
    for p in "${HOME}/.local/bin" "${HOME}/.cargo/bin"; do
        if [ -d "${p}" ]; then
            case ":${PATH}:" in
                *":${p}:"*) ;;
                *) export PATH="${p}:${PATH}" ;;
            esac
        fi
    done
fi

parse_env_val() {
    local val="$1"
    val="${val#"${val%%[![:space:]]*}"}"
    if [ ${#val} -ge 2 ] && [ "${val:0:1}" = '"' ]; then
        val="${val#\"}"
        val="${val%%\"*}"
    elif [ ${#val} -ge 2 ] && [ "${val:0:1}" = "'" ]; then
        val="${val#\'}"
        val="${val%%\'*}"
    else
        val="${val%%[[:space:]]#*}"
        val="${val%"${val##*[![:space:]]}"}"
    fi
    printf '%s' "${val}"
}

peek_env_key() {
    local env_path="$1"
    local target_key="$2"
    [ -n "${env_path}" ] && [ -f "${env_path}" ] || return 0
    local found=""
    while IFS= read -r raw_line || [ -n "${raw_line}" ]; do
        local line="${raw_line%$'\r'}"
        line="${line#"${line%%[![:space:]]*}"}"
        case "${line}" in
            ""|\#*) continue ;;
        esac
        if [[ "${line}" == export\ * ]]; then
            line="${line#export }"
            line="${line#"${line%%[![:space:]]*}"}"
        fi
        if [[ "${line}" != *=* ]]; then
            continue
        fi
        local key="${line%%=*}"
        key="${key%"${key##*[![:space:]]}"}"
        if [ "${key}" = "${target_key}" ]; then
            found="$(parse_env_val "${line#*=}")"
        fi
    done < "${env_path}"
    printf '%s' "${found}"
}

load_env_defaults() {
    local env_path="$1"
    [ -n "${env_path}" ] && [ -f "${env_path}" ] || return 0
    while IFS= read -r raw_line || [ -n "${raw_line}" ]; do
        local line="${raw_line%$'\r'}"
        line="${line#"${line%%[![:space:]]*}"}"
        case "${line}" in
            ""|\#*) continue ;;
        esac
        if [[ "${line}" == export\ * ]]; then
            line="${line#export }"
            line="${line#"${line%%[![:space:]]*}"}"
        fi
        if [[ "${line}" != *=* ]]; then
            continue
        fi
        local key="${line%%=*}"
        key="${key%"${key##*[![:space:]]}"}"
        if [[ ! "${key}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
            continue
        fi
        local val
        val="$(parse_env_val "${line#*=}")"
        if [ -z "${!key:-}" ]; then
            export "${key}=${val}"
        fi
    done < "${env_path}"
}

_AS_LINK_PARENT=""
_AS_LINK_GRANDPARENT=""
if [ -L "${REPO_DIR}/DATA/ActionSketch" ] && [ -e "${REPO_DIR}/DATA/ActionSketch" ]; then
    _AS_LINK_PARENT="$(dirname "$(readlink -f "${REPO_DIR}/DATA/ActionSketch")")"
    _AS_LINK_GRANDPARENT="$(dirname "${_AS_LINK_PARENT}")"
fi
EFFECTIVE_WORK_ROOT="${CLI_WORK_DIR:-${WORK_ROOT:-}}"
if [ -z "${EFFECTIVE_WORK_ROOT}" ] && [ -f "${REPO_DIR}/.env" ]; then
    EFFECTIVE_WORK_ROOT="$(peek_env_key "${REPO_DIR}/.env" "WORK_ROOT")"
fi
if [ -z "${EFFECTIVE_WORK_ROOT}" ]; then
    if [ -n "${_AS_LINK_PARENT}" ] && [ -d "${_AS_LINK_PARENT}" ] && [ -w "${_AS_LINK_PARENT}" ]; then
        EFFECTIVE_WORK_ROOT="${_AS_LINK_PARENT}/work_h100"
    else
        EFFECTIVE_WORK_ROOT="${REPO_DIR}/work_h100"
    fi
else
    EFFECTIVE_WORK_ROOT="$(abs_path_from_launch "${EFFECTIVE_WORK_ROOT}")"
fi
if [ -f "${EFFECTIVE_WORK_ROOT}/.env" ] && [ "${EFFECTIVE_WORK_ROOT}/.env" != "${REPO_DIR}/.env" ]; then
    load_env_defaults "${EFFECTIVE_WORK_ROOT}/.env"
fi
if [ -f "${REPO_DIR}/.env.swanlab" ]; then
    load_env_defaults "${REPO_DIR}/.env.swanlab"
fi
if [ -f "${REPO_DIR}/.env.wandb" ]; then
    load_env_defaults "${REPO_DIR}/.env.wandb"
fi
if [ -f "${REPO_DIR}/.env" ]; then
    load_env_defaults "${REPO_DIR}/.env"
fi

WORK_ROOT="$(abs_path_from_launch "${CLI_WORK_DIR:-${WORK_ROOT:-${EFFECTIVE_WORK_ROOT}}}")"
_INPUT_ROOT="${WORK_ROOT%/}"
_INPUT_TAG="${RUN_TAG:-h100_v31_main}"

RUN_MODE="${CLI_RUN_MODE:-${RUN_MODE:-global}}"
case "${RUN_MODE}" in
    global|local) ;;
    *)
        echo "[ERROR] Unsupported RUN_MODE='${RUN_MODE}'; expected global or local." >&2
        exit 2
        ;;
esac

CLUSTER_SETUP_ENV="${CLUSTER_SETUP_ENV:-${REPO_DIR}/build/setup_env.sh}"
CLUSTER_SETUP_SOURCED="no"
_restore_cluster_counts=0
if [ -f "${CLUSTER_SETUP_ENV}" ]; then
    _gpu_allocation="${NPROC_PER_NODE:-}${ARNOLD_WORKER_GPU:-}${ARNOLD_WORKER_GPU_PER_NODE:-}${LOCAL_WORLD_SIZE:-}"
    if [ "${RUN_MODE}" = "global" ] && [ -z "${_gpu_allocation}${CUDA_VISIBLE_DEVICES:-}" ]; then
        if [ -n "${NUM_GPUS:-}" ]; then
            NPROC_PER_NODE="${NUM_GPUS}"
        elif [ "${CLI_PLAN_ONLY}" != "1" ]; then
            _count_python="${PYTHON_BIN:-${VENV_DIR:-${REPO_DIR}/.venv}/bin/python}"
            if [ -x "${REPO_DIR}/baselines/.venv_train/bin/python" ]; then
                _count_python="${REPO_DIR}/baselines/.venv_train/bin/python"
            fi
            if [ -x "${_count_python}" ] && _cuda_count="$("${_count_python}" -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null)" &&
               [[ "${_cuda_count}" =~ ^[1-9][0-9]*$ ]]; then
                NPROC_PER_NODE="${_cuda_count}"
            fi
        fi
    fi
    _setup_env_rc=0
    set +u
    source "${CLUSTER_SETUP_ENV}" "${RUN_MODE}" || _setup_env_rc=$?
    set -u
    if [ "${_setup_env_rc}" -ne 0 ]; then
        echo "[ERROR] Failed sourcing ${CLUSTER_SETUP_ENV} ${RUN_MODE} (rc=${_setup_env_rc})." >&2
        exit "${_setup_env_rc}"
    fi
    CLUSTER_SETUP_SOURCED="${CLUSTER_SETUP_ENV}"
    if [ "${RUN_MODE}" = "global" ] && [ -z "${_gpu_allocation}${CUDA_VISIBLE_DEVICES:-}" ] &&
       [ "${NPROC_PER_NODE:-}" = "1" ] && [ "${VISIBLE_GPU_COUNT-unset}" = "" ]; then
        unset NPROC_PER_NODE NUM_PROCESS
        _restore_cluster_counts=1
    fi
fi

if [ -n "${_EXISTING_INPUTS_TAG}" ]; then
    WORK_ROOT="${_INPUT_ROOT}_${_EXISTING_INPUTS_TAG}"
    RUN_TAG="${_EXISTING_INPUTS_TAG}"
    if [ ! -d "${_INPUT_ROOT}/baselines_data" ]; then
        echo "[ERROR] Missing offline inputs: ${_INPUT_ROOT}/baselines_data" >&2
        exit 2
    fi
    export WORK_ROOT RUN_TAG STRICT_GIT_SHA="${STRICT_GIT_SHA:-0}" OFFLINE_CLUSTER=1
    export ACTIONSKETCH_REQUIRE_NASTK=0 AS_BASELINE_REQUIRE_NASTK=0
    export RUN_BASELINES="${RUN_BASELINES:-1}" RUN_ACTIONSKETCH="${RUN_ACTIONSKETCH:-1}" PIPELINE_ORDER="${PIPELINE_ORDER:-baselines_first}"
    export BASELINE_TRAIN_ONLY=1 ACTIONSKETCH_TRAIN_ONLY_NO_EGL=1 BASELINE_EVAL_DEFERRED=0 ACTIONSKETCH_EVAL_DEFERRED=0
    export BASELINE_RC_MODE=rc24 BASELINE_RC_ACTION_MODE=12d
    if [ -n "${_FRESH_TAG}" ]; then
        BASELINE_PACKS_DIR="${BASELINE_PACKS_DIR:-${_INPUT_ROOT}/baselines_work/${_INPUT_TAG}/packs}"
        echo "[FRESH] inputs=${_INPUT_ROOT} packs=${BASELINE_PACKS_DIR} outputs=${WORK_ROOT} tag=${RUN_TAG}"
    fi
fi

OFFLINE_CLUSTER="${OFFLINE_CLUSTER:-1}"
if [ "${RUN_MODE}" = "local" ]; then
    CLUSTER_ROLE="${CLUSTER_ROLE:-primary}"
    unset ARNOLD_ID ARNOLD_WORKER_NUM MLP_ROLE_INDEX MLP_WORKER_NUM BYTED_NODE_RANK BYTED_NUM_NODES PET_NODE_RANK PET_NNODES SLURM_NODEID SLURM_NNODES GROUP_RANK GROUP_WORLD_SIZE NPROC_PER_NODE NUM_PROCESS
    export NNODES="1"
    export NODE_RANK="0"
fi

_USER_SWANLAB_DIR="${SWANLAB_LOG_DIR:-}"
_DEFAULT_SWANLAB_MODE="offline"
if [ -n "${SWANLAB_API_KEY:-}" ]; then
    export SWANLAB_API_KEY
    _DEFAULT_SWANLAB_MODE="online"
fi
export SWANLAB_MODE="${SWANLAB_MODE:-${ACTIONSKETCH_SWANLAB_MODE:-${_DEFAULT_SWANLAB_MODE}}}"
export SWANLAB_ASYNC="${SWANLAB_ASYNC:-1}"
export SWANLAB_ON_ONLINE_ERROR="${SWANLAB_ON_ONLINE_ERROR:-offline}"
if [ "${OFFLINE_CLUSTER}" = "1" ]; then
    export HF_HUB_OFFLINE="1"
    export TRANSFORMERS_OFFLINE="1"
    export HF_DATASETS_OFFLINE="1"
    export WANDB_MODE="offline"
    export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-${WORK_ROOT}/swanlog}"
fi

VENV_DIR="${VENV_DIR:-${REPO_DIR}/.venv}"
case "${VENV_DIR}" in
    /*) ;;
    *) VENV_DIR="${LAUNCH_PWD}/${VENV_DIR}" ;;
esac
if [ -d "${VENV_DIR}/bin" ]; then
    case ":${PATH}:" in
        *":${VENV_DIR}/bin:"*) ;;
        *) export PATH="${VENV_DIR}/bin:${PATH}" ;;
    esac
fi

export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${REPO_DIR}/.uv_python}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${REPO_DIR}/.uv_cache}"
export ACTIONSKETCH_LOCAL_CKPT_DIR="${ACTIONSKETCH_LOCAL_CKPT_DIR:-/tmp/actionsketch_ckpt_cache_$(id -u)}"
export ACTIONSKETCH_NAS_PREFIXES="${ACTIONSKETCH_NAS_PREFIXES:-/mnt/bn/}"
export ACTIONSKETCH_STAGE_CKPT="${ACTIONSKETCH_STAGE_CKPT:-0}"
export ACTIONSKETCH_REQUIRE_NASTK="${ACTIONSKETCH_REQUIRE_NASTK:-0}"

PYTHON_BIN="${PYTHON_BIN:-${VENV_DIR}/bin/python}"
HF_REPO_ID="${HF_REPO_ID:-ZHOURU1/ActionSketch}"
HF_REVISION="${HF_REVISION:-main}"
HF_MAX_WORKERS="${HF_MAX_WORKERS:-12}"
_OFFLINE_DISABLED_REPOS="0"
if [ "${OFFLINE_CLUSTER}" = "1" ]; then
    if [ -n "${CLI_RESULTS_HF_REPO}" ]; then
        echo "[ERROR] OFFLINE_CLUSTER=1 conflicts with explicit --results-hf-repo=${CLI_RESULTS_HF_REPO}. Set OFFLINE_CLUSTER=0 to upload." >&2
        exit 2
    fi
    if [ -n "${RESULTS_HF_REPO:-}" ] || [ -n "${MS_REPO_ID:-}" ]; then
        _OFFLINE_DISABLED_REPOS="1"
    fi
    RESULTS_HF_REPO=""
    MS_REPO_ID=""
    FALLBACK_MS_PATH=""
    FALLBACK_HF_REPO=""
    FALLBACK_HF_PATH=""
    ALLOW_FALLBACK_OUTSIDE_GATE="${ALLOW_FALLBACK_OUTSIDE_GATE:-1}"
else
    RESULTS_HF_REPO="${RESULTS_HF_REPO:-}"
    MS_REPO_ID="${MS_REPO_ID:-}"
    FALLBACK_MS_PATH="${FALLBACK_MS_PATH:-}"
    FALLBACK_HF_REPO="${FALLBACK_HF_REPO:-}"
    FALLBACK_HF_PATH="${FALLBACK_HF_PATH:-}"
    ALLOW_FALLBACK_OUTSIDE_GATE="${ALLOW_FALLBACK_OUTSIDE_GATE:-0}"
fi
_RUN_TAG_USER_EXPLICIT=0
if [ -n "${CLI_RUN_TAG:-}" ]; then
    _RUN_TAG_USER_EXPLICIT=1
elif [ -n "${RUN_TAG:-}" ] && [ "${_ACTIONSKETCH_DEFAULT_RUN_TAG:-0}" != "1" ]; then
    _RUN_TAG_USER_EXPLICIT=1
fi
RUN_TAG="${RUN_TAG:-h100_main_run}"
CLEANUP_RAW_PARTS="${CLEANUP_RAW_PARTS:-1}"
if [ "${OFFLINE_CLUSTER}" = "1" ]; then
    PRUNE_AF_INTERMEDIATE="${PRUNE_AF_INTERMEDIATE:-0}"
else
    PRUNE_AF_INTERMEDIATE="${PRUNE_AF_INTERMEDIATE:-1}"
fi
ALLOW_STAGE3_BEST_ON_MISS="${ALLOW_STAGE3_BEST_ON_MISS:-1}"
ALLOW_P5ONLY_FALLBACK="${ALLOW_P5ONLY_FALLBACK:-0}"
ALLOW_NON_8GPU="${ALLOW_NON_8GPU:-0}"
CLUSTER_ROLE="${CLUSTER_ROLE:-auto}"
AUTO_SETUP_UV="${AUTO_SETUP_UV:-0}"
ALLOW_UNVERIFIED_VENV="${ALLOW_UNVERIFIED_VENV:-0}"
_STRICT_GIT_SHA_EXPLICIT=0
if [ -n "${STRICT_GIT_SHA+x}" ]; then
    _STRICT_GIT_SHA_EXPLICIT=1
fi
STRICT_GIT_SHA="${STRICT_GIT_SHA:-1}"
UPLOAD_PLANNER_WEIGHTS="${UPLOAD_PLANNER_WEIGHTS:-0}"
_RUN_BASELINES_EXPLICIT=0
if [ -n "${RUN_BASELINES+x}" ]; then
    _RUN_BASELINES_EXPLICIT=1
fi
_RUN_ACTIONSKETCH_EXPLICIT=0
if [ -n "${RUN_ACTIONSKETCH+x}" ]; then
    _RUN_ACTIONSKETCH_EXPLICIT=1
fi
_AS_TRAIN_ONLY_EXPLICIT=0
if [ -n "${ACTIONSKETCH_TRAIN_ONLY_NO_EGL+x}" ]; then
    _AS_TRAIN_ONLY_EXPLICIT=1
fi
RUN_BASELINES="${RUN_BASELINES:-1}"
RUN_ACTIONSKETCH="${RUN_ACTIONSKETCH:-1}"
PIPELINE_ORDER="${PIPELINE_ORDER:-baselines_first}"
case "${PIPELINE_ORDER}" in
    baselines_first|actionsketch_first) ;;
    *) echo "[ERROR] Invalid PIPELINE_ORDER=${PIPELINE_ORDER} (expected baselines_first or actionsketch_first)" >&2; exit 2 ;;
esac
BASELINE_RC_MODE="${BASELINE_RC_MODE:-rc24}"
BASELINE_RC_ACTION_MODE="${BASELINE_RC_ACTION_MODE:-12d}"
case "${BASELINE_RC_ACTION_MODE}" in
    7d|12d) ;;
    *) echo "[ERROR] Invalid BASELINE_RC_ACTION_MODE=${BASELINE_RC_ACTION_MODE} (expected 7d or 12d)" >&2; exit 2 ;;
esac
BASELINE_PRUNE_SLOW="${BASELINE_PRUNE_SLOW:-1}"
BASELINE_TRAIN_ONLY="${BASELINE_TRAIN_ONLY:-auto}"
BASELINE_CANDIDATES="${BASELINE_CANDIDATES:-all}"
BASELINE_CANDIDATE="${BASELINE_CANDIDATE:-}"
BASELINE_OFFLINE_CALIB="${BASELINE_OFFLINE_CALIB:-1}"
BASELINE_EVAL_DEFERRED="${BASELINE_EVAL_DEFERRED:-0}"
BASELINE_EVAL_NON_PRIMARY_POOL="${BASELINE_EVAL_NON_PRIMARY_POOL:-dev50}"
case "${BASELINE_EVAL_NON_PRIMARY_POOL}" in
    dev50|blind50) ;;
    *) echo "[ERROR] Invalid BASELINE_EVAL_NON_PRIMARY_POOL=${BASELINE_EVAL_NON_PRIMARY_POOL} (expected dev50 or blind50)" >&2; exit 2 ;;
esac
BASELINE_PACKS_DIR="${BASELINE_PACKS_DIR:-}"
BASELINE_PACKS_ARCHIVE_DIR="${BASELINE_PACKS_ARCHIVE_DIR:-}"
ACTIONSKETCH_TRAIN_ONLY_NO_EGL="${ACTIONSKETCH_TRAIN_ONLY_NO_EGL:-0}"
ACTIONSKETCH_AUTO_NO_EGL_FALLBACK="${ACTIONSKETCH_AUTO_NO_EGL_FALLBACK:-1}"
ACTIONSKETCH_EVAL_DEFERRED="${ACTIONSKETCH_EVAL_DEFERRED:-0}"
AF_DETERMINISTIC_TRAIN="${AF_DETERMINISTIC_TRAIN:-1}"

HOST_TAG="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo host)"
HOST_TAG="$(printf '%s' "${HOST_TAG}" | tr -c 'A-Za-z0-9._-' '_')"
_NODE_RANK_TAG="${ARNOLD_ID:-${MLP_ROLE_INDEX:-${BYTED_NODE_RANK:-${PET_NODE_RANK:-${NODE_RANK:-${SLURM_NODEID:-${GROUP_RANK:-}}}}}}}"
if [ -n "${_NODE_RANK_TAG}" ]; then
    HOST_TAG="${HOST_TAG}_r${_NODE_RANK_TAG}"
fi
_BASE_DATA_DIR="${BASELINE_DATA_DIR:-${WORK_ROOT}/baselines_data}"
if [ -n "${_EXISTING_INPUTS_TAG}" ]; then
    _BASE_DATA_DIR="${BASELINE_DATA_DIR:-${_INPUT_ROOT}/baselines_data}"
fi
if [ -n "${_RESUME_TAG}" ]; then
    _resume_baselines="${WORK_ROOT}/baselines_work/${RUN_TAG}"
    for _dest in "${WORK_ROOT}" "${WORK_ROOT}/logs" "${WORK_ROOT}/baselines_work" "${_resume_baselines}" "${_resume_baselines}/contract.json"; do
        if [ -L "${_dest}" ]; then
            echo "[ERROR] Unsafe resume output symlink: ${_dest}" >&2
            exit 2
        fi
    done
    if [ ! -f "${_resume_baselines}/contract.json" ] || [ ! -d "${_resume_baselines}/packs" ]; then
        echo "[ERROR] Missing original training contract or packs at ${_resume_baselines}." >&2
        exit 2
    fi
    _resume_python="${REPO_DIR}/baselines/.venv_train/bin/python"
    if [ ! -x "${_resume_python}" ]; then _resume_python="${PYTHON_BIN}"; fi
    "${_resume_python}" -I -B - "${_resume_baselines}/contract.json" "${_BASE_DATA_DIR}" <<'RESUME_CONTRACT_PY'
import json
import os
from pathlib import Path
import sys


def matches_resume_data(contract, data):
    saved = contract.get("data_dir")
    if saved == str(data):
        return True
    return (
        os.environ.get("AS_BASELINE_ALLOW_RELOCATED_DATA") == "1"
        and isinstance(saved, str) and Path(saved).is_absolute()
        and data.is_absolute() and data.is_dir()
        and contract.get("local_only") == "True" and contract.get("smoke") == "False"
        and contract.get("rc_mode") == "rc24" and contract.get("rc_action_mode") == "12d"
    )


contract_path, data_dir = map(Path, sys.argv[1:])
try:
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    data = data_dir.resolve(strict=True)
    if not isinstance(contract, dict) or not matches_resume_data(contract, data) or any(
        contract.get(key) != value
        for key, value in {
            "local_only": "True",
            "smoke": "False",
            "rc_mode": "rc24",
            "rc_action_mode": "12d",
        }.items()
    ):
        raise ValueError("expected the original offline RC24 training contract and input directory")
except (OSError, ValueError) as exc:
    raise SystemExit(f"[ERROR] Cannot resume from {contract_path}: {exc}")
RESUME_CONTRACT_PY
    echo "[RESUME] inputs=${_BASE_DATA_DIR} packs=${_resume_baselines}/packs outputs=${WORK_ROOT} tag=${RUN_TAG}"
elif [ -n "${_FRESH_TAG}" ]; then
    if mkdir "${WORK_ROOT}" 2>/dev/null; then
        mkdir "${WORK_ROOT}/.fresh-layout"
    else
        for _attempt in {1..30}; do
            [ -d "${WORK_ROOT}/.fresh-layout" ] && break
            sleep 1
        done
    fi
    for _dest in "${WORK_ROOT}" "${WORK_ROOT}/.fresh-layout" "${WORK_ROOT}/logs" "${WORK_ROOT}/baselines_work" "${WORK_ROOT}/baselines_work/${RUN_TAG}"; do
        if [ -L "${_dest}" ]; then
            echo "[ERROR] Unsafe fresh output symlink: ${_dest}" >&2
            exit 2
        fi
    done
    if [ ! -d "${WORK_ROOT}/.fresh-layout" ] || [ -e "${WORK_ROOT}/pipeline_state.json" ] || [ -e "${WORK_ROOT}/runs" ] || [ -e "${WORK_ROOT}/baselines_work/${RUN_TAG}/slow" ]; then
        echo "[ERROR] Fresh destination unavailable or used: ${WORK_ROOT}. Choose a new tag." >&2
        exit 2
    fi
    if [ "${CLI_PLAN_ONLY}" != "1" ]; then
        _fresh_rank=""
        for _var in ARNOLD_ID MLP_ROLE_INDEX BYTED_NODE_RANK PET_NODE_RANK NODE_RANK SLURM_NODEID SLURM_PROCID GROUP_RANK OMPI_COMM_WORLD_RANK RANK; do
            if [ -n "${!_var:-}" ]; then _fresh_rank="${!_var}"; break; fi
        done
        if [ "${RUN_MODE}" = "local" ]; then _fresh_rank=0; fi
        if [[ ! "${_fresh_rank}" =~ ^[0-9]+$ ]]; then
            echo "[ERROR] Missing scheduler node rank for fresh global run." >&2
            exit 2
        fi
        mkdir "${WORK_ROOT}/.fresh-rank-${_fresh_rank}" || { echo "[ERROR] Cannot reserve fresh destination for this rank. Use a new tag." >&2; exit 2; }
    fi
else
    if [ "${_STRICT_GIT_SHA_EXPLICIT}" = "0" ] && [ -d "${WORK_ROOT}/.fresh-layout" ]; then
        STRICT_GIT_SHA="0"
    fi
    _RESUME_BASE_TAG="${CLI_RUN_TAG:-${RUN_TAG:-h100_main_run}}"
    _RESUME_CONTRACT_F="${WORK_ROOT}/baselines_work/${_RESUME_BASE_TAG}/contract.json"
    if [ ! -f "${_RESUME_CONTRACT_F}" ] && [ "${_RUN_TAG_USER_EXPLICIT}" = "0" ] && [ -d "${WORK_ROOT}/.fresh-layout" ] && [ -d "${WORK_ROOT}/baselines_work" ]; then
        _FOUND_CONTRACT_TAGS=()
        for _cf in "${WORK_ROOT}/baselines_work"/*/contract.json; do
            [ -f "${_cf}" ] && [ ! -L "${_cf}" ] || continue
            _FOUND_CONTRACT_TAGS+=("$(basename "$(dirname "${_cf}")")")
        done
        if [ "${#_FOUND_CONTRACT_TAGS[@]}" -eq 1 ]; then
            _RESUME_BASE_TAG="${_FOUND_CONTRACT_TAGS[0]}"
            RUN_TAG="${_RESUME_BASE_TAG}"
            export RUN_TAG
            _RESUME_CONTRACT_F="${WORK_ROOT}/baselines_work/${_RESUME_BASE_TAG}/contract.json"
        elif [ "${#_FOUND_CONTRACT_TAGS[@]}" -gt 1 ]; then
            echo "[ERROR] Multiple baseline run tags found under ${WORK_ROOT}/baselines_work (${_FOUND_CONTRACT_TAGS[*]}). Specify RUN_TAG=<tag> to resume." >&2
            exit 2
        fi
    fi
    if [ -z "${BASELINE_DATA_DIR:-}" ] && [ -f "${_RESUME_CONTRACT_F}" ]; then
        _RESUME_PY="${PYTHON_BIN:-}"
        if [ ! -x "${_RESUME_PY}" ] && [ -x "${REPO_DIR}/baselines/.venv_train/bin/python" ]; then
            _RESUME_PY="${REPO_DIR}/baselines/.venv_train/bin/python"
        elif [ ! -x "${_RESUME_PY}" ]; then
            _RESUME_PY="$(command -v python3 2>/dev/null || echo python3)"
        fi
        _SAVED_DATA_DIR="$("${_RESUME_PY}" -c "import json, pathlib, sys; d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')); print(d.get('data_dir', '') if isinstance(d, dict) else '')" "${_RESUME_CONTRACT_F}" 2>/dev/null || true)"
        if [ -n "${_SAVED_DATA_DIR}" ] && [ -d "${_SAVED_DATA_DIR}" ]; then
            _BASE_DATA_DIR="${_SAVED_DATA_DIR}"
        fi
    fi
fi
mkdir -p "${WORK_ROOT}/logs"
MASTER_LOG="${WORK_ROOT}/logs/master_pipeline_${HOST_TAG}.log"

_REPO_REAL="$(readlink -f "${REPO_DIR}" 2>/dev/null || printf '%s' "${REPO_DIR}")"
_WORK_REAL="$(readlink -f "${WORK_ROOT}" 2>/dev/null || printf '%s' "${WORK_ROOT}")"

write_master_log() {
    tee -a "${MASTER_LOG}" || cat >/dev/null
}

log_msg() {
    echo "$*" | write_master_log
}

venv_is_ready() {
    [ -x "${PYTHON_BIN}" ] || return 1
    [ -f "${VENV_DIR}/.actionsketch_uv_ready.json" ] || return 1
    "${PYTHON_BIN}" -c "
import hashlib, json, pathlib, sys
repo, venv, req_ms = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
doc = json.loads((venv / '.actionsketch_uv_ready.json').read_text(encoding='utf-8'))
def _sha(p): return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ''
ok = (
    doc.get('python') == '3.10'
    and doc.get('pyproject_sha256') == _sha(repo / 'pyproject.toml')
    and doc.get('uv_lock_sha256') == _sha(repo / 'uv.lock')
    and (req_ms != '1' or doc.get('install_modelscope') == '1')
)
sys.exit(0 if ok else 1)
" "${REPO_DIR}" "${VENV_DIR}" "${INSTALL_MODELSCOPE:-0}" >/dev/null 2>&1
}

acquire_bootstrap_lock() {
    local lockdir="${VENV_DIR}.bootstrap.lockdir"
    local waited=0
    while ! mkdir "${lockdir}" 2>/dev/null; do
        if [ -d "${lockdir}" ]; then
            local now_s mtime_s
            now_s="$(date +%s 2>/dev/null || echo 0)"
            mtime_s="$(stat -c %Y "${lockdir}" 2>/dev/null || echo 0)"
            if [ "${now_s}" -gt 0 ] && [ "${mtime_s}" -gt 0 ] && [ $((now_s - mtime_s)) -gt 1800 ]; then
                rm -rf "${lockdir}" 2>/dev/null || true
                continue
            fi
        fi
        sleep 2
        waited=$((waited + 2))
        if [ "${waited}" -ge 1800 ]; then
            log_msg "[ERROR] Timed out waiting 1800s for shared bootstrap lock ${lockdir}"
            exit 1
        fi
    done
    printf 'host=%s pid=%s\n' "${HOST_TAG}" "$$" > "${lockdir}/owner.txt" 2>/dev/null || true
}

release_bootstrap_lock() {
    local lockdir="${VENV_DIR}.bootstrap.lockdir"
    if [ -f "${lockdir}/owner.txt" ] && [ "$(cat "${lockdir}/owner.txt" 2>/dev/null || true)" = "host=${HOST_TAG} pid=$$" ]; then
        rm -rf "${lockdir}" 2>/dev/null || true
    fi
}

if [ "${ACTIONSKETCH_EVAL_DEFERRED}" = "1" ]; then
    ALLOW_NON_8GPU="1"
    if [ "${_RUN_BASELINES_EXPLICIT}" = "0" ] && [ "${BASELINE_EVAL_DEFERRED}" != "1" ]; then
        RUN_BASELINES="0"
    fi
fi
if [ "${BASELINE_EVAL_DEFERRED}" = "1" ]; then
    ALLOW_NON_8GPU="1"
    if [ "${_RUN_ACTIONSKETCH_EXPLICIT}" = "0" ] && [ "${ACTIONSKETCH_EVAL_DEFERRED}" != "1" ]; then
        RUN_ACTIONSKETCH="0"
    fi
fi
SHOULD_CHAIN_BASELINES="${RUN_BASELINES}"
if [ "${CLI_DISABLE_CHAIN_BASELINES}" = "1" ]; then
    SHOULD_CHAIN_BASELINES="0"
fi
if [ "${CLI_TRAIN_ONLY_NO_EGL}" = "1" ]; then
    ACTIONSKETCH_TRAIN_ONLY_NO_EGL="1"
    _AS_TRAIN_ONLY_EXPLICIT=1
fi
if [ "${CLI_EVAL_DEFERRED}" = "1" ]; then
    ACTIONSKETCH_EVAL_DEFERRED="1"
    ALLOW_NON_8GPU="1"
    if [ "${_RUN_BASELINES_EXPLICIT}" = "0" ] && [ "${BASELINE_EVAL_DEFERRED}" != "1" ]; then
        RUN_BASELINES="0"
        SHOULD_CHAIN_BASELINES="0"
    elif [ "${_RUN_BASELINES_EXPLICIT}" = "1" ] && [ "${RUN_BASELINES}" = "1" ]; then
        BASELINE_EVAL_DEFERRED="1"
    fi
fi
if [ "${ACTIONSKETCH_EVAL_DEFERRED}" = "1" ]; then
    if [ "${CLI_TRAIN_ONLY_NO_EGL}" = "1" ]; then
        echo "[ERROR] Cannot combine --eval-deferred with --train-only-no-egl." >&2
        exit 2
    fi
    if [ "${ACTIONSKETCH_TRAIN_ONLY_NO_EGL}" = "1" ]; then
        log_msg "[WARN] Clearing env-inherited ACTIONSKETCH_TRAIN_ONLY_NO_EGL=1 because ACTIONSKETCH_EVAL_DEFERRED=1."
        ACTIONSKETCH_TRAIN_ONLY_NO_EGL="0"
    fi
fi
if [ "${OFFLINE_CLUSTER}" = "1" ]; then
    EFF_RESULTS_HF_REPO=""
else
    EFF_RESULTS_HF_REPO="${CLI_RESULTS_HF_REPO:-${RESULTS_HF_REPO}}"
fi
EFF_RUN_TAG="${CLI_RUN_TAG:-${RUN_TAG:-}}"
EFF_CHAIN_WORK_ROOT="${WORK_ROOT}"

ensure_actionsketch_preflight() {
    [ "${RUN_ACTIONSKETCH}" = "1" ] || return 0
    [ "${CLI_PLAN_ONLY}" != "1" ] || return 0
    case "${_WORK_REAL}/" in
        "${_REPO_REAL}/"*) ;;
        *)
            if [ ! -e "${REPO_DIR}/data/calvin" ]; then
                mkdir -p "${REPO_DIR}/data" "${_WORK_REAL}/calvin_data"
                if [ -L "${REPO_DIR}/data/calvin" ]; then
                    rm -f "${REPO_DIR}/data/calvin" 2>/dev/null || true
                fi
                _tmp_calvin_lnk="${REPO_DIR}/data/.calvin.${HOST_TAG}.$$.${RANDOM}.linktmp"
                if ln -s "${_WORK_REAL}/calvin_data" "${_tmp_calvin_lnk}" 2>/dev/null; then
                    if ! mv -Tn "${_tmp_calvin_lnk}" "${REPO_DIR}/data/calvin" 2>/dev/null; then
                        rm -f "${_tmp_calvin_lnk}" 2>/dev/null || true
                        if [ ! -e "${REPO_DIR}/data/calvin" ]; then
                            ln -s "${_WORK_REAL}/calvin_data" "${REPO_DIR}/data/calvin" 2>/dev/null || true
                        fi
                    fi
                fi
            fi
            ;;
    esac
    if [ -n "${_EXISTING_INPUTS_TAG}" ] && [ "${AUTO_SETUP_UV}" != "1" ] && [ -x "${PYTHON_BIN}" ]; then return 0; fi
    if ! venv_is_ready; then
        if [ "${AUTO_SETUP_UV}" = "1" ]; then
            acquire_bootstrap_lock
            trap release_bootstrap_lock EXIT INT TERM
            if ! venv_is_ready; then
                log_msg "[STEP] Virtual environment missing or incomplete at ${VENV_DIR}; running scripts/setup_uv.sh..."
                VENV_DIR="${VENV_DIR}" SETUP_BASELINES="${SHOULD_CHAIN_BASELINES}" bash "${SCRIPT_DIR}/setup_uv.sh" 2>&1 | write_master_log
            fi
            release_bootstrap_lock
            trap - EXIT INT TERM
            if [ -d "${VENV_DIR}/bin" ]; then
                export PATH="${VENV_DIR}/bin:${PATH}"
            fi
        elif [ "${ALLOW_UNVERIFIED_VENV}" = "1" ] && [ -x "${PYTHON_BIN}" ]; then
            log_msg "[WARN] ALLOW_UNVERIFIED_VENV=1: continuing without verified .actionsketch_uv_ready.json stamp at ${VENV_DIR}."
        else
            log_msg "[ERROR] Virtual environment at ${VENV_DIR} is missing, incomplete, or out-of-date vs pyproject.toml. Run: bash scripts/setup_uv.sh (or set AUTO_SETUP_UV=1)."
            exit 1
        fi
    fi
    if ! command -v zstd >/dev/null 2>&1; then
        if "${PYTHON_BIN}" -c "import zstandard" >/dev/null 2>&1; then
            log_msg "[CHECK] zstd CLI not in PATH; using Python zstandard streaming fallback."
        else
            log_msg "[ERROR] Missing required command: zstd (and Python zstandard package is not installed)"
            exit 1
        fi
    fi
    "${PYTHON_BIN}" -c "
import sys, torch, torchvision, pytorch_lightning
t_ver = str(torch.__version__)
tv_ver = str(torchvision.__version__)
if not t_ver.startswith('2.8.0'):
    raise RuntimeError(f'Expected torch==2.8.0 (cu129), found {t_ver}')
if not tv_ver.startswith('0.23.0'):
    raise RuntimeError(f'Expected torchvision==0.23.0 (cu129), found {tv_ver}')
if not torch.cuda.is_available():
    raise RuntimeError('CUDA is not available in virtual environment!')
need = int(sys.argv[1])
found = torch.cuda.device_count()
if found < need:
    raise RuntimeError(f'Need >= {need} CUDA GPUs, found {found}')
print(f'LAUNCH_PREFLIGHT_OK: python={sys.version.split()[0]} torch={t_ver} torchvision={tv_ver} cuda={torch.version.cuda} pl={pytorch_lightning.__version__} gpus={found}')
" "${NUM_GPUS}" 2>&1 | write_master_log
}

BASE_PY_BIN="${REPO_DIR}/baselines/.venv_train/bin/python"
if [ ! -x "${BASE_PY_BIN}" ]; then
    if [ -x "${PYTHON_BIN}" ]; then
        BASE_PY_BIN="${PYTHON_BIN}"
    else
        BASE_PY_BIN="$(command -v python3 2>/dev/null || echo python3)"
    fi
fi

EGL_VENDOR_JSON=""
EGL_BACKEND=""
if [ -n "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" ]; then
    ALL_EGL_OK=1
    EGL_COUNT=0
    IFS=':' read -r -a _egl_parts <<< "${__EGL_VENDOR_LIBRARY_FILENAMES}"
    for _ep in "${_egl_parts[@]}"; do
        if [ -n "${_ep}" ]; then
            EGL_COUNT=$((EGL_COUNT + 1))
            if [ ! -f "${_ep}" ]; then
                ALL_EGL_OK=0
                break
            fi
        fi
    done
    if [ "${ALL_EGL_OK}" = "1" ] && [ "${EGL_COUNT}" -gt 0 ]; then
        EGL_VENDOR_JSON="${__EGL_VENDOR_LIBRARY_FILENAMES}"
    else
        unset __EGL_VENDOR_LIBRARY_FILENAMES
    fi
fi
_SKIP_SHELL_EGL_PROBE="0"
if [ "${ACTIONSKETCH_EVAL_DEFERRED}" != "1" ] && [ "${BASELINE_EVAL_DEFERRED}" != "1" ]; then
    if { [ "${RUN_ACTIONSKETCH}" != "1" ] || [ "${ACTIONSKETCH_TRAIN_ONLY_NO_EGL}" = "1" ]; } && { [ "${SHOULD_CHAIN_BASELINES}" != "1" ] || [ "${BASELINE_TRAIN_ONLY}" = "1" ]; }; then
        _SKIP_SHELL_EGL_PROBE="1"
    fi
fi
if [ "${_SKIP_SHELL_EGL_PROBE}" = "1" ]; then
    _egl_probe=""
    EGL_BACKEND="none"
    EGL_VENDOR_JSON=""
elif [ "${RUN_ACTIONSKETCH}" = "1" ] && [ -x "${PYTHON_BIN}" ]; then
    _egl_probe="$("${PYTHON_BIN}" -c "import os, pathlib, sys; sys.path.insert(0, sys.argv[1]); from actionsketch.eval_utils import resolve_egl_vendor_info; p, b = resolve_egl_vendor_info(); ok = bool(p) and all(pathlib.Path(x).is_file() for x in p.split(os.pathsep) if x); print(b + '|' + (p if ok else ''))" "${REPO_DIR}" 2>/dev/null || true)"
elif [ -x "${BASE_PY_BIN}" ] && [ -f "${REPO_DIR}/baselines/scripts/cluster.py" ]; then
    _egl_probe="$("${BASE_PY_BIN}" -c "import os, pathlib, sys; sys.path.insert(0, sys.argv[1]); from scripts.cluster import resolve_egl_vendor_info; p, b = resolve_egl_vendor_info(); ok = bool(p) and all(pathlib.Path(x).is_file() for x in p.split(os.pathsep) if x); print(b + '|' + (p if ok else ''))" "${REPO_DIR}/baselines" 2>/dev/null || true)"
else
    _egl_probe=""
fi
if [ -n "${_egl_probe}" ]; then
    EGL_BACKEND="${_egl_probe%%|*}"
    EGL_VENDOR_JSON="${_egl_probe#*|}"
fi
_nv_caps_clean="$(printf '%s' "${NVIDIA_DRIVER_CAPABILITIES:-}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
if [ -n "${_nv_caps_clean}" ]; then
    _nv_caps_low=",${_nv_caps_clean},"
    case "${_nv_caps_low}" in
        *,all,*|*,graphics,*) ;;
        *)
            if [ "${EGL_BACKEND}" = "nvidia" ]; then
                EGL_BACKEND="none"
                EGL_VENDOR_JSON=""
            fi
            ;;
    esac
fi

EFF_BASELINE_TRAIN_ONLY="0"
if [ "${BASELINE_EVAL_DEFERRED}" = "1" ]; then
    EFF_BASELINE_TRAIN_ONLY="0"
elif [ "${BASELINE_TRAIN_ONLY}" = "1" ]; then
    EFF_BASELINE_TRAIN_ONLY="1"
elif [ "${BASELINE_TRAIN_ONLY}" = "auto" ] && [ "${ACTIONSKETCH_EVAL_DEFERRED}" != "1" ]; then
    if [ "${ACTIONSKETCH_TRAIN_ONLY_NO_EGL}" = "1" ] || [ "${EGL_BACKEND}" != "nvidia" ]; then
        EFF_BASELINE_TRAIN_ONLY="1"
    fi
fi
if [ "${_AS_TRAIN_ONLY_EXPLICIT}" = "0" ] && [ "${ACTIONSKETCH_EVAL_DEFERRED}" != "1" ] && [ "${ACTIONSKETCH_AUTO_NO_EGL_FALLBACK}" = "1" ] && [ "${EGL_BACKEND}" != "nvidia" ]; then
    ACTIONSKETCH_TRAIN_ONLY_NO_EGL="1"
fi

baselines_venvs_ready() {
    local args=(--check-env --data-dir "${_BASE_DATA_DIR}")
    if [ "${EFF_BASELINE_TRAIN_ONLY}" = "1" ]; then
        args+=(--train-only)
    fi
    bash "${REPO_DIR}/baselines/scripts/run_pipeline.sh" "${args[@]}" >/dev/null 2>&1
}

if [ "${CLI_PLAN_ONLY}" != "1" ] && [ "${SHOULD_CHAIN_BASELINES}" = "1" ] && [ -f "${REPO_DIR}/baselines/scripts/run_pipeline.sh" ] &&
   { [ -z "${_EXISTING_INPUTS_TAG}" ] || [ "${AUTO_SETUP_UV}" = "1" ]; }; then
    if ! baselines_venvs_ready; then
        if [ "${AUTO_SETUP_UV}" = "1" ]; then
            acquire_bootstrap_lock
            trap release_bootstrap_lock EXIT INT TERM
            if ! baselines_venvs_ready; then
                if [ "${EFF_BASELINE_TRAIN_ONLY}" = "1" ]; then
                    log_msg "[STEP] Baseline train environment missing or stale under ${REPO_DIR}/baselines; running SETUP_ENVS=train baselines/scripts/setup_uv.sh..."
                    SETUP_ENVS=train UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" bash "${REPO_DIR}/baselines/scripts/setup_uv.sh" 2>&1 | write_master_log
                else
                    log_msg "[STEP] Baseline environments missing or stale under ${REPO_DIR}/baselines; running baselines/scripts/setup_uv.sh..."
                    UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" bash "${REPO_DIR}/baselines/scripts/setup_uv.sh" 2>&1 | write_master_log
                fi
            fi
            release_bootstrap_lock
            trap - EXIT INT TERM
        else
            log_msg "[ERROR] Comparison baseline environments missing or outdated under ${REPO_DIR}/baselines/.venv_{train,mg,rc}. Run: bash scripts/setup_uv.sh (or set RUN_BASELINES=0)."
            exit 1
        fi
    fi
fi

export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"

DETECTED_GPUS="0"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    DETECTED_GPUS="$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | sed '/^[[:space:]]*$/d' | wc -l | tr -d '[:space:]')"
elif [ -n "${_FRESH_TAG}${_RESUME_TAG:-}" ]; then
    DETECTED_GPUS="${NUM_GPUS:-${NPROC_PER_NODE:-}}"
    if [ -z "${DETECTED_GPUS}" ]; then
        _count_python="${PYTHON_BIN}"
        if [ -x "${REPO_DIR:-.}/baselines/.venv_train/bin/python" ]; then
            _count_python="${REPO_DIR:-.}/baselines/.venv_train/bin/python"
        fi
        if [ "${CLI_PLAN_ONLY:-0}" = "1" ]; then
            DETECTED_GPUS="0"
        else
            DETECTED_GPUS="$("${_count_python}" -c 'import torch; print(torch.cuda.device_count())')"
        fi
    fi
elif command -v nvidia-smi >/dev/null 2>&1; then
    DETECTED_GPUS="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d '[:space:]' || echo 0)"
fi
if [ "${DETECTED_GPUS:-0}" = "0" ] && [ "${_restore_cluster_counts:-0}" = "1" ] && [ "${CLI_PLAN_ONLY:-0}" != "1" ]; then
    _count_python="${PYTHON_BIN}"
    if [ -x "${REPO_DIR:-.}/baselines/.venv_train/bin/python" ]; then
        _count_python="${REPO_DIR:-.}/baselines/.venv_train/bin/python"
    fi
    if [ -x "${_count_python}" ] && _cuda_count="$("${_count_python}" -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null)" &&
       [[ "${_cuda_count}" =~ ^[1-9][0-9]*$ ]]; then
        DETECTED_GPUS="${_cuda_count}"
    fi
fi
NUM_GPUS="${NUM_GPUS:-${NPROC_PER_NODE:-${DETECTED_GPUS}}}"
if [ "${_restore_cluster_counts:-0}" = "1" ] && [ "${NUM_GPUS}" -gt 0 ]; then
    _detected_nodes="${NNODES:-${ARNOLD_WORKER_NUM:-${MLP_WORKER_NUM:-${BYTED_NUM_NODES:-1}}}}"
    export NPROC_PER_NODE="${NUM_GPUS}" NUM_PROCESS="$((NUM_GPUS * _detected_nodes))"
fi

RESOLVED_NASTK=""
if [ -n "${NASTK_BIN:-}" ] && [ -x "${NASTK_BIN}" ]; then
    RESOLVED_NASTK="${NASTK_BIN}"
elif command -v nastk >/dev/null 2>&1; then
    RESOLVED_NASTK="$(command -v nastk)"
else
    for _nc in /usr/local/bin/nastk /usr/bin/nastk; do
        if [ -x "${_nc}" ]; then
            RESOLVED_NASTK="${_nc}"
            break
        fi
    done
fi

DATA_LINK_DESC="<none>"
if [ -L "${REPO_DIR}/DATA/ActionSketch" ] && [ ! -e "${REPO_DIR}/DATA/ActionSketch" ]; then
    DATA_LINK_DESC="<BROKEN -> $(readlink "${REPO_DIR}/DATA/ActionSketch" 2>/dev/null || echo unknown)>"
elif [ -e "${REPO_DIR}/DATA/ActionSketch" ]; then
    DATA_LINK_DESC="$(readlink -f "${REPO_DIR}/DATA/ActionSketch" 2>/dev/null || echo "${REPO_DIR}/DATA/ActionSketch")"
fi

log_msg "================================================================"
log_msg "[ActionSketch Unattended Adaptive 8/16xH100 Pipeline]"
log_msg "  REPO_DIR                  = ${REPO_DIR}"
log_msg "  WORK_ROOT                 = ${WORK_ROOT}"
log_msg "  PYTHON_BIN                = ${PYTHON_BIN}"
log_msg "  HF_REPO_ID                = ${HF_REPO_ID} (rev=${HF_REVISION}, workers=${HF_MAX_WORKERS})"
log_msg "  RESULTS_HF_REPO           = ${RESULTS_HF_REPO:-<disabled>}"
log_msg "  MS_REPO_ID                = ${MS_REPO_ID:-<disabled>}"
log_msg "  NUM_GPUS                  = ${NUM_GPUS} (detected=${DETECTED_GPUS}, host=${HOST_TAG}, role=${CLUSTER_ROLE})"
log_msg "  RUN_MODE / OFFLINE        = mode=${RUN_MODE} offline=${OFFLINE_CLUSTER} setup_env=${CLUSTER_SETUP_SOURCED}"
log_msg "  CLUSTER_ENV               = addr=${MASTER_ADDR:-<none>}:${MASTER_PORT:-<none>} rank=${ARNOLD_ID:-${MLP_ROLE_INDEX:-${BYTED_NODE_RANK:-${NODE_RANK:-${SLURM_NODEID:-${RANK:-<none>}}}}}}/${ARNOLD_WORKER_NUM:-${MLP_WORKER_NUM:-${BYTED_NUM_NODES:-${NNODES:-${SLURM_NNODES:-${WORLD_SIZE:-<none>}}}}}} nproc=${NPROC_PER_NODE:-<none>} total=${NUM_PROCESS:-<none>}"
log_msg "  DATA_SYMLINK              = ${DATA_LINK_DESC}"
log_msg "  NASTK_STAGING             = mode=${ACTIONSKETCH_STAGE_CKPT} nas=${ACTIONSKETCH_NAS_PREFIXES} local=${ACTIONSKETCH_LOCAL_CKPT_DIR} bin=${RESOLVED_NASTK:-<missing>} require_nastk=${ACTIONSKETCH_REQUIRE_NASTK}"
log_msg "  RUN_TAG                   = ${RUN_TAG:-<auto>}"
log_msg "  PIPELINE_ORDER            = ${PIPELINE_ORDER} (run_baselines=${SHOULD_CHAIN_BASELINES}, run_actionsketch=${RUN_ACTIONSKETCH})"
log_msg "  BASELINES_MODE            = train_only=${EFF_BASELINE_TRAIN_ONLY} (req=${BASELINE_TRAIN_ONLY}), eval_deferred=${BASELINE_EVAL_DEFERRED}, cands=${BASELINE_CANDIDATES}${BASELINE_CANDIDATE:+ (single=${BASELINE_CANDIDATE})}, offline_calib=${BASELINE_OFFLINE_CALIB}"
log_msg "  SWANLAB                   = mode=${SWANLAB_MODE:-offline} dir=${SWANLAB_LOG_DIR:-${WORK_ROOT}/swanlog}"
log_msg "  STRICT_GIT_SHA            = ${STRICT_GIT_SHA}"
log_msg "  UPLOAD_PLANNER_WEIGHTS    = ${UPLOAD_PLANNER_WEIGHTS}"
log_msg "  HF_TOKEN set              = $([ -n "${HF_TOKEN:-}" ] && echo yes || echo no)"
log_msg "  MS_TOKEN set              = $([ -n "${MS_TOKEN:-}" ] && echo yes || echo no)"
log_msg "================================================================"

if [ -n "${PYTHONPATH:-}" ]; then
    log_msg "[WARN] PYTHONPATH is non-empty (${PYTHONPATH}); ensure host paths do not shadow .venv packages."
fi
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    log_msg "[WARN] LD_LIBRARY_PATH is non-empty (${LD_LIBRARY_PATH}); ensure no CUDA/cuDNN version conflict with torch cu129."
fi
if ! command -v g++ >/dev/null 2>&1 && ! command -v c++ >/dev/null 2>&1; then
    log_msg "[INFO] Neither g++ nor c++ found in PATH (not required for default compile_blocks=false / AF deterministic=1)."
fi
if [ "${CLI_PLAN_ONLY}" != "1" ] && [ "${ACTIONSKETCH_REQUIRE_NASTK}" = "1" ] && [ -z "${RESOLVED_NASTK}" ]; then
    _need_nas_preflight="0"
    IFS=',' read -r -a _nas_pref_arr <<< "${ACTIONSKETCH_NAS_PREFIXES}"
    for _np in "${_nas_pref_arr[@]}"; do
        _np="${_np#"${_np%%[![:space:]]*}"}"
        _np="${_np%"${_np##*[![:space:]]}"}"
        _np_clean="${_np%/}"
        [ -n "${_np_clean}" ] || continue
        for _chk_p in "${_REPO_REAL}" "${_WORK_REAL}" "${DATA_LINK_DESC}"; do
            case "${_chk_p}" in
                "${_np_clean}"|"${_np_clean}"/*) _need_nas_preflight="1" ;;
            esac
        done
    done
    if [ "${_need_nas_preflight}" = "1" ]; then
        log_msg "[ERROR] ACTIONSKETCH_REQUIRE_NASTK=1 on NAS path (${ACTIONSKETCH_NAS_PREFIXES}) but nastk binary was not found. Set NASTK_BIN=/path/to/nastk or ACTIONSKETCH_REQUIRE_NASTK=0."
        exit 1
    fi
fi

if [ "${CLI_PLAN_ONLY}" != "1" ]; then
    if [ "${NUM_GPUS}" -lt 1 ]; then
        log_msg "[ERROR] No GPUs detected (NUM_GPUS=${NUM_GPUS})."
        exit 1
    fi
    if (( NUM_GPUS < 8 || NUM_GPUS % 8 != 0 )) && [ "${ALLOW_NON_8GPU}" != "1" ]; then
        log_msg "[ERROR] Official H100 preset requires a multiple of 8 GPUs (8 or 16); got NUM_GPUS=${NUM_GPUS}."
        exit 1
    fi
    for bin in git tar; do
        if ! command -v "${bin}" >/dev/null 2>&1; then
            log_msg "[ERROR] Missing required command: ${bin}"
            exit 1
        fi
    done
fi

if [ -z "${_FRESH_TAG}" ]; then
    AVAIL_GB="$(df -P -BG "${WORK_ROOT}" 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || true)"
    log_msg "[CHECK] Free disk space on ${WORK_ROOT}: ${AVAIL_GB:-unknown} GiB"
    if [ "${RUN_ACTIONSKETCH}" = "1" ] && [[ "${AVAIL_GB}" =~ ^[0-9]+$ ]] && [ "${AVAIL_GB}" -lt 1800 ] && [ ! -f "${REPO_DIR}/data/calvin/stage3/stage3_manifest.json" ]; then
        log_msg "[WARN] Free disk (${AVAIL_GB} GiB) < 1800 GiB recommended for 518 GiB parts + unpacked CALVIN + caches."
    fi

    if [ -d "/dev/shm" ]; then
        SHM_GB="$(df -P -BG /dev/shm 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$2); print $2}' || true)"
        log_msg "[CHECK] /dev/shm total size: ${SHM_GB:-unknown} GiB"
    fi
fi

if [ -n "${EGL_VENDOR_JSON}" ]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="${EGL_VENDOR_JSON}"
    if [ "${EGL_BACKEND}" = "mesa" ]; then
        export EGL_PLATFORM="surfaceless"
        export LIBGL_ALWAYS_SOFTWARE="1"
        export LP_NUM_THREADS="${LP_NUM_THREADS:-4}"
        log_msg "[CHECK] Mesa software EGL vendor JSON: ${EGL_VENDOR_JSON} (GPU EGL unavailable; set NVIDIA_DRIVER_CAPABILITIES=all for faster hardware EGL)"
    else
        unset EGL_PLATFORM LIBGL_ALWAYS_SOFTWARE
        log_msg "[CHECK] NVIDIA EGL vendor JSON: ${EGL_VENDOR_JSON}"
    fi
else
    unset __EGL_VENDOR_LIBRARY_FILENAMES
    log_msg "[WARN] No explicit EGL vendor JSON found; relying on system libglvnd default discovery."
fi

if [ "${CLI_PLAN_ONLY}" != "1" ] && [ -z "${_EXISTING_INPUTS_TAG}" ]; then
    if [ "${SHOULD_CHAIN_BASELINES}" = "1" ] && [ -x "${BASE_PY_BIN}" ]; then
        "${BASE_PY_BIN}" -c "
import sys, torch, torchvision
if not torch.cuda.is_available():
    raise RuntimeError('CUDA is not available in baselines .venv_train!')
need = int(sys.argv[1])
found = torch.cuda.device_count()
if found < need:
    raise RuntimeError(f'Need >= {need} CUDA GPUs, found {found}')
print(f'BASELINES_PREFLIGHT_OK: python={sys.version.split()[0]} torch={torch.__version__} torchvision={torchvision.__version__} cuda={torch.version.cuda} gpus={found}')
" "${NUM_GPUS}" 2>&1 | write_master_log
    fi
fi

export ACTIONSKETCH_NCCL_COMPAT="${ACTIONSKETCH_NCCL_COMPAT:-0}"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export PYTHONHASHSEED="0"
export NVIDIA_TF32_OVERRIDE="0"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"
export PYTHONDONTWRITEBYTECODE="1"

CMD=(
    "${PYTHON_BIN}" -Bu "${SCRIPT_DIR}/run_pipeline.py"
    --repo-dir "${REPO_DIR}"
    --hf-repo-id "${HF_REPO_ID}"
    --hf-revision "${HF_REVISION}"
    --hf-max-workers "${HF_MAX_WORKERS}"
    --num-gpus "${NUM_GPUS}"
    --cluster-role "${CLUSTER_ROLE}"
    --cleanup-raw-parts "${CLEANUP_RAW_PARTS}"
    --prune-af-intermediate "${PRUNE_AF_INTERMEDIATE}"
    --strict-git-sha "${STRICT_GIT_SHA}"
    --upload-planner-weights "${UPLOAD_PLANNER_WEIGHTS}"
    --af-deterministic-train "${AF_DETERMINISTIC_TRAIN}"
)
if [ -z "${CLI_WORK_DIR}" ]; then
    CMD+=(--work-dir "${WORK_ROOT}")
fi
if [ -n "${RESULTS_HF_REPO}" ] && [ -z "${CLI_RESULTS_HF_REPO}" ]; then
    CMD+=(--results-hf-repo "${RESULTS_HF_REPO}")
fi
if [ -n "${MS_REPO_ID}" ]; then
    CMD+=(--ms-repo-id "${MS_REPO_ID}")
fi
if [ -n "${FALLBACK_MS_PATH}" ]; then
    CMD+=(--fallback-ms-path "${FALLBACK_MS_PATH}")
fi
if [ -n "${FALLBACK_HF_REPO}" ]; then
    CMD+=(--fallback-hf-repo "${FALLBACK_HF_REPO}")
fi
if [ -n "${FALLBACK_HF_PATH}" ]; then
    CMD+=(--fallback-hf-path "${FALLBACK_HF_PATH}")
fi
if [ -n "${RUN_TAG:-}" ] && [ -z "${CLI_RUN_TAG}" ]; then
    CMD+=(--run-tag "${RUN_TAG}")
fi
if [ "${ALLOW_STAGE3_BEST_ON_MISS}" = "1" ]; then
    CMD+=(--allow-stage3-best-on-miss)
fi
if [ "${ALLOW_FALLBACK_OUTSIDE_GATE}" = "1" ]; then
    CMD+=(--allow-fallback-outside-gate)
fi
if [ "${ALLOW_P5ONLY_FALLBACK}" = "1" ]; then
    CMD+=(--allow-p5only-fallback)
fi
if [ "${ALLOW_NON_8GPU}" = "1" ]; then
    CMD+=(--allow-non-8gpu)
fi
CMD+=(--auto-train-only-on-egl-fail "${ACTIONSKETCH_AUTO_NO_EGL_FALLBACK}")
if [ "${ACTIONSKETCH_TRAIN_ONLY_NO_EGL}" = "1" ] && [ "${CLI_TRAIN_ONLY_NO_EGL}" != "1" ]; then
    CMD+=(--train-only-no-egl)
fi
if [ "${ACTIONSKETCH_EVAL_DEFERRED}" = "1" ] && [ "${CLI_EVAL_DEFERRED}" != "1" ]; then
    CMD+=(--eval-deferred)
fi
if [ "${OFFLINE_CLUSTER}" = "1" ]; then
    if [ "${SKIP_HF_DOWNLOAD_CLI}" != "1" ]; then
        CMD+=(--skip-hf-download)
    fi
    if [ "${SKIP_HF_RESULTS_CLI}" != "1" ]; then
        CMD+=(--skip-hf-results-upload)
    fi
    if [ "${SKIP_MS_UPLOAD_CLI}" != "1" ]; then
        CMD+=(--skip-ms-upload)
    fi
fi
if [ "${#FORWARD_ARGS[@]}" -gt 0 ]; then
    CMD+=("${FORWARD_ARGS[@]}")
fi

if [ "${_OFFLINE_DISABLED_REPOS}" = "1" ]; then
    log_msg "[WARN] OFFLINE_CLUSTER=1 cleared RESULTS_HF_REPO/MS_REPO_ID from env (local-only mode; set OFFLINE_CLUSTER=0 to upload)."
fi

RECEIPT_PY="${PYTHON_BIN}"
if [ ! -x "${RECEIPT_PY}" ]; then
    RECEIPT_PY="${BASE_PY_BIN}"
fi
_SAFE_RECEIPT_TAG="$(printf '%s' "${EFF_RUN_TAG:-auto}" | tr -c 'A-Za-z0-9._-' '_')"
LAUNCH_RECEIPT_PATH="${WORK_ROOT}/logs/launch_receipt_${_SAFE_RECEIPT_TAG}_${HOST_TAG}.json"
if [ -n "${_RESUME_TAG}" ]; then
    LAUNCH_RECEIPT_PATH="${LAUNCH_RECEIPT_PATH%.json}_resume_$$_${RANDOM}.json"
fi
_PLAN_BASE_PREVIEW=()
if [ "${SHOULD_CHAIN_BASELINES}" = "1" ]; then
    _PLAN_BASE_PREVIEW=(
        bash "${REPO_DIR}/baselines/scripts/run_pipeline.sh"
        --gpus 0
        --rc-mode "${BASELINE_RC_MODE}"
        --rc-action-mode "${BASELINE_RC_ACTION_MODE}"
        --eval-non-primary-pool "${BASELINE_EVAL_NON_PRIMARY_POOL}"
        --work-dir "${EFF_CHAIN_WORK_ROOT}/baselines_work"
        --data-dir "${_BASE_DATA_DIR}"
        --run-tag "${EFF_RUN_TAG:-h100_main_run}"
    )
    if [ "${BASELINE_EVAL_DEFERRED}" = "1" ]; then
        _PLAN_BASE_PREVIEW+=(--eval-deferred)
    elif [ "${EFF_BASELINE_TRAIN_ONLY}" = "1" ]; then
        _PLAN_BASE_PREVIEW+=(--train-only)
    fi
    if [ -n "${BASELINE_CANDIDATE:-}" ]; then
        _PLAN_BASE_PREVIEW+=(--candidate "${BASELINE_CANDIDATE}")
    else
        _PLAN_BASE_PREVIEW+=(--candidates "${BASELINE_CANDIDATES}")
    fi
    if [ "${BASELINE_OFFLINE_CALIB}" = "1" ]; then
        _PLAN_BASE_PREVIEW+=(--include-offline-calib-ablation)
    elif [ "${BASELINE_OFFLINE_CALIB}" = "0" ]; then
        _PLAN_BASE_PREVIEW+=(--no-include-offline-calib-ablation)
    fi
    if [ "${OFFLINE_CLUSTER}" = "1" ]; then
        _PLAN_BASE_PREVIEW+=(--offline-assets --local-only)
    elif [ -n "${EFF_RESULTS_HF_REPO}" ] && [ "${SKIP_HF_RESULTS_CLI}" != "1" ]; then
        _PLAN_BASE_PREVIEW+=(--results-hf-repo "${EFF_RESULTS_HF_REPO}" --results-prefix "runs/${EFF_RUN_TAG:-h100_main_run}/baselines")
        if [ "${BASELINE_PRUNE_SLOW}" = "1" ]; then
            _PLAN_BASE_PREVIEW+=(--prune-archived-slow)
        fi
    else
        _PLAN_BASE_PREVIEW+=(--local-only)
    fi
fi
if command -v "${RECEIPT_PY}" >/dev/null 2>&1 || [ -x "${RECEIPT_PY}" ]; then
    _RC_CMD_SEP=$'\x1f'
    _RC_CMD_JOINED=""
    if [ "${RUN_ACTIONSKETCH}" = "1" ]; then
        for _tok in "${CMD[@]}"; do
            if [ -z "${_RC_CMD_JOINED}" ]; then
                _RC_CMD_JOINED="${_tok}"
            else
                _RC_CMD_JOINED="${_RC_CMD_JOINED}${_RC_CMD_SEP}${_tok}"
            fi
        done
    fi
    _RC_BASE_JOINED=""
    for _tok in "${_PLAN_BASE_PREVIEW[@]}"; do
        if [ -z "${_RC_BASE_JOINED}" ]; then
            _RC_BASE_JOINED="${_tok}"
        else
            _RC_BASE_JOINED="${_RC_BASE_JOINED}${_RC_CMD_SEP}${_tok}"
        fi
    done
    if "${RECEIPT_PY}" -c "
import datetime, json, os, pathlib, sys
p = pathlib.Path(sys.argv[1])
doc = {
    'utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    'host_tag': sys.argv[2],
    'repo_dir': sys.argv[3],
    'work_root': sys.argv[4],
    'run_mode': sys.argv[5],
    'run_tag': sys.argv[6],
    'offline_cluster': sys.argv[7] == '1',
    'offline_cleared_env_upload_repos': sys.argv[8] == '1',
    'cluster_role': sys.argv[9],
    'pipeline_order': sys.argv[10],
    'run_actionsketch': sys.argv[11] == '1',
    'run_baselines': sys.argv[12] == '1',
    'actionsketch_train_only_no_egl': sys.argv[13] == '1',
    'actionsketch_eval_deferred': sys.argv[14] == '1',
    'baseline_train_only': sys.argv[15] == '1',
    'baseline_eval_deferred': sys.argv[16] == '1',
    'baseline_rc_mode': sys.argv[17],
    'baseline_rc_action_mode': sys.argv[18],
    'baseline_candidates': sys.argv[19],
    'baseline_candidate': sys.argv[20],
    'allow_p5only_fallback': sys.argv[21] == '1',
    'num_gpus': sys.argv[22],
    'detected_gpus': sys.argv[23],
    'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', ''),
    'egl_backend': sys.argv[24],
    'egl_vendor_json': sys.argv[25],
    'free_disk_gb_work': sys.argv[26],
    'shm_gb': sys.argv[27],
    'data_symlink': sys.argv[28],
    'swanlab_mode': os.environ.get('SWANLAB_MODE', ''),
    'hf_token_set': bool(os.environ.get('HF_TOKEN', '')),
    'ms_token_set': bool(os.environ.get('MS_TOKEN', '')),
    'swanlab_key_set': bool(os.environ.get('SWANLAB_API_KEY', '')),
    'plan_only': sys.argv[29] == '1',
    'preflight_skipped_for_plan': sys.argv[29] == '1',
    'actionsketch_argv': sys.argv[30].split('\x1f') if sys.argv[30] else [],
    'baselines_argv': sys.argv[31].split('\x1f') if sys.argv[31] else [],
}
tmp = p.with_name('.' + p.name + '.tmp')
tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n', encoding='utf-8')
os.replace(tmp, p)
" \
        "${LAUNCH_RECEIPT_PATH}" \
        "${HOST_TAG}" \
        "${REPO_DIR}" \
        "${WORK_ROOT}" \
        "${RUN_MODE}" \
        "${EFF_RUN_TAG:-}" \
        "${OFFLINE_CLUSTER}" \
        "${_OFFLINE_DISABLED_REPOS}" \
        "${CLUSTER_ROLE}" \
        "${PIPELINE_ORDER}" \
        "${RUN_ACTIONSKETCH}" \
        "${SHOULD_CHAIN_BASELINES}" \
        "${ACTIONSKETCH_TRAIN_ONLY_NO_EGL}" \
        "${ACTIONSKETCH_EVAL_DEFERRED}" \
        "${EFF_BASELINE_TRAIN_ONLY}" \
        "${BASELINE_EVAL_DEFERRED}" \
        "${BASELINE_RC_MODE}" \
        "${BASELINE_RC_ACTION_MODE}" \
        "${BASELINE_CANDIDATES}" \
        "${BASELINE_CANDIDATE}" \
        "${ALLOW_P5ONLY_FALLBACK}" \
        "${NUM_GPUS}" \
        "${DETECTED_GPUS}" \
        "${EGL_BACKEND}" \
        "${EGL_VENDOR_JSON}" \
        "${AVAIL_GB:-unknown}" \
        "${SHM_GB:-unknown}" \
        "${DATA_LINK_DESC}" \
        "${CLI_PLAN_ONLY}" \
        "${_RC_CMD_JOINED}" \
        "${_RC_BASE_JOINED}"; then
        log_msg "[RECEIPT] Launch receipt written to ${LAUNCH_RECEIPT_PATH}"
    else
        log_msg "[WARN] Failed to write launch receipt to ${LAUNCH_RECEIPT_PATH}"
    fi
fi
if [ "${CLI_PLAN_ONLY}" = "1" ]; then
    log_msg "[PLAN] Dry-run requested (--plan); exiting before launching phases."
    exit 0
fi

_AS_EPOCH_FLOOR=''
check_actionsketch_chain_state() {
    local probe_py="${REPO_DIR}/baselines/.venv_train/bin/python"
    if [ ! -x "$probe_py" ]; then probe_py="${BASE_PY_BIN}"; fi
    "$probe_py" -I -B - "${SCRIPT_DIR}" "${EFF_CHAIN_WORK_ROOT}" "${EFF_RUN_TAG}" "${CMD[@]:3}" <<'AS_CHECK_PY'
import sys
sys.path.insert(0, sys.argv[1])
import run_pipeline
root, tag = sys.argv[2:4]
del sys.argv[1:4]
try:
    run_pipeline.check_chain_state(run_pipeline.parse_args(), root, tag)
except (OSError, RuntimeError, ValueError) as exc:
    raise SystemExit(f"[ERROR] ActionSketch preflight before baselines: {exc}")
AS_CHECK_PY
}

read_actionsketch_epoch_floor() {
    local probe_py="${REPO_DIR}/baselines/.venv_train/bin/python"
    if [ ! -x "$probe_py" ]; then probe_py="${BASE_PY_BIN}"; fi
    "$probe_py" -I -B - "${EFF_CHAIN_WORK_ROOT}" <<'AS_EPOCH_PY'
import os, re, sys
from pathlib import Path
root = Path(sys.argv[1])
with os.scandir(root) as entries:
    names = {e.name for e in entries}
if 'cluster_queue' not in names:
    print('unknown' if 'pipeline_state.json' in names else '0')
else:
    with os.scandir(root / 'cluster_queue') as entries:
        found = [int(m[1]) for e in entries if (m := re.fullmatch(r'primary\.epoch\.([0-9]+)\.claim', e.name))]
    print(max(found, default=0))
AS_EPOCH_PY
}

run_actionsketch_phase() {
    ensure_actionsketch_preflight
    export SWANLAB_MODE="${SWANLAB_MODE:-offline}"
    export SWANLAB_ON_ONLINE_ERROR="${SWANLAB_ON_ONLINE_ERROR:-offline}"
    export SWANLAB_LOG_DIR="${_USER_SWANLAB_DIR:-${EFF_CHAIN_WORK_ROOT}/swanlog}"
    log_msg "[LAUNCH ACTIONSKETCH] ${CMD[*]}"
    _AS_PRE_BASELINE_EPOCH="${_AS_EPOCH_FLOOR}" "${CMD[@]}" 2>&1 | write_master_log
    if [ "${ACTIONSKETCH_STAGE_CKPT:-0}" = "0" ] && [ "${ACTIONSKETCH_STAGE_RESUME:-0}" = "0" ]; then return 0; fi
    "${PYTHON_BIN}" -c "
import sys
sys.path.insert(0, sys.argv[1])
from actionsketch.ckpt_io import prune_unpinned_cache
n, b = prune_unpinned_cache()
print(f'[CLEANUP] Pruned {n} unpinned local ActionSketch staging entries ({b / (1024**3):.2f} GiB)')
" "${REPO_DIR}" 2>&1 | write_master_log || true
}

run_baselines_phase() {
    [ -f "${REPO_DIR}/baselines/scripts/run_pipeline.sh" ] || return 0
    BASE_TAG="${EFF_RUN_TAG}"
    if [ -z "${BASE_TAG}" ] && [ -f "${EFF_CHAIN_WORK_ROOT}/pipeline_state.json" ]; then
        BASE_TAG="$("${BASE_PY_BIN}" -c "import json, pathlib, sys; print(json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')).get('run_tag', ''))" "${EFF_CHAIN_WORK_ROOT}/pipeline_state.json" 2>/dev/null || true)"
    fi
    BASE_TAG="${BASE_TAG:-h100_main_run}"
    _BASE_CUDA_VIS="${CUDA_VISIBLE_DEVICES:-}"
    if [ "${RUN_MODE}" = "local" ] && [[ "${NUM_GPUS:-}" =~ ^[0-9]+$ ]] && [[ "${DETECTED_GPUS:-}" =~ ^[0-9]+$ ]] && [ "${NUM_GPUS}" -ge 1 ] && [ "${DETECTED_GPUS}" -gt "${NUM_GPUS}" ]; then
        if [ -n "${_BASE_CUDA_VIS}" ]; then
            _sliced_cvd=""
            _taken=0
            IFS=',' read -r -a _cvd_parts <<< "${_BASE_CUDA_VIS}"
            for _cid in "${_cvd_parts[@]}"; do
                _cid="${_cid#"${_cid%%[![:space:]]*}"}"
                _cid="${_cid%"${_cid##*[![:space:]]}"}"
                [ -n "${_cid}" ] || continue
                if [ -z "${_sliced_cvd}" ]; then
                    _sliced_cvd="${_cid}"
                else
                    _sliced_cvd="${_sliced_cvd},${_cid}"
                fi
                _taken=$((_taken + 1))
                if [ "${_taken}" -ge "${NUM_GPUS}" ]; then
                    break
                fi
            done
            _BASE_CUDA_VIS="${_sliced_cvd}"
        else
            _BASE_CUDA_VIS="0"
            _gi=1
            while [ "${_gi}" -lt "${NUM_GPUS}" ]; do
                _BASE_CUDA_VIS="${_BASE_CUDA_VIS},${_gi}"
                _gi=$((_gi + 1))
            done
        fi
    fi
    BASE_CMD=(
        bash "${REPO_DIR}/baselines/scripts/run_pipeline.sh"
        --gpus 0
        --rc-mode "${BASELINE_RC_MODE}"
        --rc-action-mode "${BASELINE_RC_ACTION_MODE}"
        --eval-non-primary-pool "${BASELINE_EVAL_NON_PRIMARY_POOL}"
        --work-dir "${EFF_CHAIN_WORK_ROOT}/baselines_work"
        --data-dir "${_BASE_DATA_DIR}"
        --run-tag "${BASE_TAG}"
    )
    _AS_FELL_BACK_NO_EGL="0"
    if [ "${BASELINE_TRAIN_ONLY}" = "auto" ] && [ -f "${EFF_CHAIN_WORK_ROOT}/pipeline_state.json" ]; then
        _AS_FELL_BACK_NO_EGL="$("${BASE_PY_BIN}" -c "import json, pathlib, sys; d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')); print('1' if d.get('train_only_no_egl') else '0')" "${EFF_CHAIN_WORK_ROOT}/pipeline_state.json" 2>/dev/null || echo 0)"
    fi
    _DO_BASE_TRAIN_ONLY="${EFF_BASELINE_TRAIN_ONLY}"
    if [ "${BASELINE_TRAIN_ONLY}" = "auto" ] && [ "${_AS_FELL_BACK_NO_EGL}" = "1" ] && [ "${ACTIONSKETCH_EVAL_DEFERRED}" != "1" ] && [ "${BASELINE_EVAL_DEFERRED}" != "1" ]; then
        _DO_BASE_TRAIN_ONLY="1"
    fi
    if [ "${BASELINE_EVAL_DEFERRED}" = "1" ]; then
        BASE_PACKS_DST="${EFF_CHAIN_WORK_ROOT}/baselines_work/${BASE_TAG}/packs"
        if [ -n "${BASELINE_PACKS_DIR}" ] && [ -d "${BASELINE_PACKS_DIR}" ] && [ ! -e "${BASE_PACKS_DST}" ]; then
            mkdir -p "$(dirname "${BASE_PACKS_DST}")"
            _FOUND_DEFERRED_PK="$(readlink -f "${BASELINE_PACKS_DIR}" 2>/dev/null || printf '%s' "${BASELINE_PACKS_DIR}")"
            ln -s "${_FOUND_DEFERRED_PK}" "${BASE_PACKS_DST}" 2>/dev/null || true
        fi
        BASE_CMD+=(--eval-deferred)
        if [ -n "${BASELINE_CANDIDATE:-}" ]; then
            BASE_CMD+=(--candidate "${BASELINE_CANDIDATE}")
            log_msg "[LAUNCH BASELINES] Deferred eval with --candidate ${BASELINE_CANDIDATE}."
        else
            BASE_CMD+=(--candidates "${BASELINE_CANDIDATES}")
            log_msg "[LAUNCH BASELINES] Deferred eval with --candidates ${BASELINE_CANDIDATES}."
        fi
    elif [ "${_DO_BASE_TRAIN_ONLY}" = "1" ]; then
        BASE_PACKS_DST="${EFF_CHAIN_WORK_ROOT}/baselines_work/${BASE_TAG}/packs"
        _RAW_PACKS_ATTEMPT="${SLURM_JOB_ID:+slurm_${SLURM_JOB_ID}_r${SLURM_RESTART_COUNT:-0}}${ARNOLD_JOB_ID:+_aj_${ARNOLD_JOB_ID}}${ARNOLD_TRIAL_ID:+_at_${ARNOLD_TRIAL_ID}}${MLP_TASK_ID:+_mlp_${MLP_TASK_ID}}${BYTED_JOB_ID:+_bj_${BYTED_JOB_ID}}${PET_JOB_ID:+_pj_${PET_JOB_ID}}${VOLCANO_JOB_NAME:+_vc_${VOLCANO_JOB_NAME}}"
        _PACKS_ATTEMPT_TAG="$(printf '%s' "${_RAW_PACKS_ATTEMPT:-nojob}" | tr -c 'A-Za-z0-9._-' '_')"
        _PACKS_START_MARK="${BASE_PACKS_DST}/.packs_assembled_${BASELINE_RC_MODE}_${BASELINE_RC_ACTION_MODE}_${_PACKS_ATTEMPT_TAG}.started"
        _PACKS_DONE_MARK="${BASE_PACKS_DST}/.packs_assembled_${BASELINE_RC_MODE}_${BASELINE_RC_ACTION_MODE}_${_PACKS_ATTEMPT_TAG}.done"
        _PACKS_FAIL_MARK="${BASE_PACKS_DST}/.packs_assembled_${BASELINE_RC_MODE}_${BASELINE_RC_ACTION_MODE}_${_PACKS_ATTEMPT_TAG}.failed"
        _EXPECTED_RC_DIM="${BASELINE_RC_ACTION_MODE%d}"
        _pack_dir_has_all() {
            local _pd="$1"
            for _rf in manifest.json rgb.npy episode_offsets.npy fit_256.hdf5 holdout_256.hdf5 fit_stats_singletask.json csdw_weights_gamma0p37.npz; do
                [ -f "${_pd}/${_rf}" ] || return 1
            done
            return 0
        }
        _packs_all_ready() {
            local _d="$1"
            [ -d "${_d}" ] || return 1
            _pack_dir_has_all "${_d}/${BASELINE_RC_MODE}" || return 1
            local _rc_dim
            _rc_dim="$("${BASE_PY_BIN}" -c "import json, pathlib, sys; print(json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')).get('action_dim', ''))" "${_d}/${BASELINE_RC_MODE}/manifest.json" 2>/dev/null || true)"
            [ "${_rc_dim}" = "${_EXPECTED_RC_DIM}" ] || return 1
            for _mt in CoffeePreparation_D1 PickPlace_D0 Kitchen_D1 NutAssembly_D0 ThreePieceAssembly_D2 MugCleanup_D1 HammerCleanup_D1 StackThree_D1 Threading_D2 Coffee_D2 Square_D2 Stack_D1; do
                _pack_dir_has_all "${_d}/${_mt}" || return 1
            done
            return 0
        }
        _IS_PRIMARY_NODE="0"
        if [ "${CLUSTER_ROLE}" = "primary" ]; then
            _IS_PRIMARY_NODE="1"
        elif [ "${CLUSTER_ROLE}" = "auto" ]; then
            _det_rank="${ARNOLD_ID:-${MLP_ROLE_INDEX:-${BYTED_NODE_RANK:-${PET_NODE_RANK:-${NODE_RANK:-${SLURM_NODEID:-${SLURM_PROCID:-${GROUP_RANK:-${OMPI_COMM_WORLD_RANK:-${RANK:-}}}}}}}}}}"
            if [ -z "${_det_rank}" ] || [ "${_det_rank}" = "0" ]; then
                _IS_PRIMARY_NODE="1"
            fi
        fi
        if [ -n "${_RESUME_TAG}" ]; then
            if ! _packs_all_ready "${BASE_PACKS_DST}"; then
                log_msg "[ERROR] Original offline packs are incomplete at ${BASE_PACKS_DST}."
                exit 1
            fi
        elif [ -n "${_FRESH_TAG}" ]; then
            _fresh_packs=""
            for _pk in "${BASELINE_PACKS_DIR}" "${_INPUT_ROOT}/baselines_data/packs" "${REPO_DIR}/DATA/ActionSketch/benchmarks/robocasa_mimicgen/packs" "${REPO_DIR}/DATA/ActionSketch/benchmarks/packs" "${REPO_DIR}/DATA/packs" "${REPO_DIR}/DATA/baseline_packs" "${REPO_DIR}/DATA/ActionSketch/packs" "${_INPUT_ROOT}/baselines_work/packs" "${_AS_LINK_PARENT:+${_AS_LINK_PARENT}/packs}"; do
                if [ -n "${_pk}" ] && _packs_all_ready "${_pk}"; then
                    _fresh_packs="$(readlink -f "${_pk}")"
                    break
                fi
            done
            if [ -z "${_fresh_packs}" ]; then
                log_msg "[ERROR] Missing complete RC24 12d and MG12 input packs under original work or DATA."
                exit 1
            fi
            mkdir -p "$(dirname "${BASE_PACKS_DST}")"
            log_msg "[FRESH] Reusing packs from ${_fresh_packs}"
            if ! ln -sT "${_fresh_packs}" "${BASE_PACKS_DST}" 2>/dev/null; then
                for _attempt in {1..30}; do
                    [ -L "${BASE_PACKS_DST}" ] && break
                    [ -e "${BASE_PACKS_DST}" ] && break
                    sleep 1
                done
                if [ ! -L "${BASE_PACKS_DST}" ] || [ "$(readlink -f "${BASE_PACKS_DST}")" != "${_fresh_packs}" ]; then
                    log_msg "[ERROR] Cannot use the requested packs at ${BASE_PACKS_DST}"
                    exit 1
                fi
            fi
        elif ! _packs_all_ready "${BASE_PACKS_DST}"; then
            _FOUND_PACKS=""
            for _cand_pk in \
                "${BASELINE_PACKS_DIR}" \
                "${EFF_CHAIN_WORK_ROOT}/baselines_work/packs" \
                "${REPO_DIR}/DATA/ActionSketch/benchmarks/robocasa_mimicgen/packs" \
                "${REPO_DIR}/DATA/ActionSketch/benchmarks/packs" \
                "${EFF_CHAIN_WORK_ROOT}/baselines_data/packs" \
                "${_AS_LINK_PARENT:+${_AS_LINK_PARENT}/packs}" \
                "${_AS_LINK_GRANDPARENT:+${_AS_LINK_GRANDPARENT}/packs}"; do
                if [ -n "${_cand_pk}" ] && _packs_all_ready "${_cand_pk}"; then
                    _FOUND_PACKS="$(readlink -f "${_cand_pk}" 2>/dev/null || printf '%s' "${_cand_pk}")"
                    break
                fi
            done
            if [ -n "${_FOUND_PACKS}" ]; then
                mkdir -p "$(dirname "${BASE_PACKS_DST}")"
                if [ -L "${BASE_PACKS_DST}" ] && [ ! -e "${BASE_PACKS_DST}" ]; then
                    rm -f "${BASE_PACKS_DST}" 2>/dev/null || true
                elif [ -d "${BASE_PACKS_DST}" ] && [ ! -L "${BASE_PACKS_DST}" ]; then
                    rmdir "${BASE_PACKS_DST}" 2>/dev/null || true
                fi
                if [ ! -e "${BASE_PACKS_DST}" ] && [ ! -L "${BASE_PACKS_DST}" ]; then
                    _tmp_pk_lnk="${BASE_PACKS_DST}.${HOST_TAG}.$$.${RANDOM}.linktmp"
                    if ln -s "${_FOUND_PACKS}" "${_tmp_pk_lnk}" 2>/dev/null; then
                        if ! mv -Tn "${_tmp_pk_lnk}" "${BASE_PACKS_DST}" 2>/dev/null; then
                            rm -f "${_tmp_pk_lnk}" 2>/dev/null || true
                        fi
                    fi
                fi
                if [ -L "${BASE_PACKS_DST}" ] && [ -d "${BASE_PACKS_DST}" ]; then
                    log_msg "[PREFLIGHT] Linked pre-materialized baseline packs: ${BASE_PACKS_DST} -> ${_FOUND_PACKS}"
                fi
            else
                _FOUND_ARCH=""
                for _cand_ar in \
                    "${BASELINE_PACKS_ARCHIVE_DIR}" \
                    "${EFF_CHAIN_WORK_ROOT}/packs_v63" \
                    "${EFF_CHAIN_WORK_ROOT}/baselines_data/packs_v63" \
                    "${REPO_DIR}/DATA/packs_v63" \
                    "${REPO_DIR}/baselines/DATA/packs_v63" \
                    "${REPO_DIR}/DATA/baseline_packs" \
                    "${REPO_DIR}/DATA/ActionSketch/benchmarks/robocasa_mimicgen/packs_v63" \
                    "${REPO_DIR}/DATA/ActionSketch/benchmarks/packs_v63" \
                    "${_AS_LINK_PARENT:+${_AS_LINK_PARENT}/packs_v63}" \
                    "${_AS_LINK_PARENT:+${_AS_LINK_PARENT}/baseline_packs}" \
                    "${_AS_LINK_GRANDPARENT:+${_AS_LINK_GRANDPARENT}/packs_v63}" \
                    "${_AS_LINK_GRANDPARENT:+${_AS_LINK_GRANDPARENT}/baseline_packs}"; do
                    if [ -n "${_cand_ar}" ]; then
                        if [ -d "${_cand_ar}/mg12" ] && [ -d "${_cand_ar}/rc24_shards" ]; then
                            _FOUND_ARCH="$(readlink -f "${_cand_ar}" 2>/dev/null || printf '%s' "${_cand_ar}")"
                            break
                        elif [ -d "${_cand_ar}/v63_hw_egl_256/mg12" ] && [ -d "${_cand_ar}/v63_hw_egl_256/rc24_shards" ]; then
                            _FOUND_ARCH="$(readlink -f "${_cand_ar}/v63_hw_egl_256" 2>/dev/null || printf '%s' "${_cand_ar}/v63_hw_egl_256")"
                            break
                        fi
                    fi
                done
                if [ -n "${_FOUND_ARCH}" ] && [ -f "${REPO_DIR}/baselines/scripts/assemble_packs.py" ]; then
                    if [ "${_IS_PRIMARY_NODE}" = "1" ]; then
                        _BASE_CONTRACT_F="${EFF_CHAIN_WORK_ROOT}/baselines_work/${BASE_TAG}/contract.json"
                        if [ -f "${_BASE_CONTRACT_F}" ]; then
                            _SAVED_RC_ACT="$("${BASE_PY_BIN}" -c "import json, pathlib, sys; print(json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')).get('rc_action_mode', ''))" "${_BASE_CONTRACT_F}" 2>/dev/null || true)"
                            if [ -n "${_SAVED_RC_ACT}" ] && [ "${_SAVED_RC_ACT}" != "${BASELINE_RC_ACTION_MODE}" ]; then
                                log_msg "[ERROR] Existing contract at ${_BASE_CONTRACT_F} uses rc_action_mode=${_SAVED_RC_ACT}, refusing to overwrite packs with ${BASELINE_RC_ACTION_MODE}. Choose a new RUN_TAG."
                                exit 1
                            fi
                        fi
                        if [ -L "${BASE_PACKS_DST}" ]; then
                            log_msg "[ERROR] Refusing to assemble packs through symlink ${BASE_PACKS_DST}; unlink it or choose a new RUN_TAG."
                            exit 1
                        fi
                        mkdir -p "${BASE_PACKS_DST}"
                        rm -f "${_PACKS_FAIL_MARK}" "${_PACKS_DONE_MARK}" "${BASE_PACKS_DST}/.packs_assembled_${BASELINE_RC_MODE}_${BASELINE_RC_ACTION_MODE}.done" 2>/dev/null || true
                        printf '%s %s %s\n' "${BASE_TAG}" "${HOST_TAG}" "$$" > "${_PACKS_START_MARK}.tmp" && mv -f "${_PACKS_START_MARK}.tmp" "${_PACKS_START_MARK}"
                        log_msg "[PREFLIGHT] Primary node assembling zero-EGL pre-rendered baseline packs from ${_FOUND_ARCH} -> ${BASE_PACKS_DST} (rc_action_mode=${BASELINE_RC_ACTION_MODE})..."
                        if ! (cd "${REPO_DIR}/baselines" && env -u PYTHONPATH PYTHONNOUSERSITE=1 "${REPO_DIR}/baselines/.venv_train/bin/python" -Bu -m scripts.assemble_packs \
                            --archive-root "${_FOUND_ARCH}" \
                            --out-root "${BASE_PACKS_DST}" \
                            --rc-mode "${BASELINE_RC_MODE}" \
                            --rc-action-mode "${BASELINE_RC_ACTION_MODE}") 2>&1 | write_master_log; then
                            printf '%s %s %s\n' "${BASE_TAG}" "${HOST_TAG}" "$$" > "${_PACKS_FAIL_MARK}.tmp" && mv -f "${_PACKS_FAIL_MARK}.tmp" "${_PACKS_FAIL_MARK}"
                            log_msg "[ERROR] Primary baseline pack assembly failed."
                            exit 1
                        fi
                        if ! _packs_all_ready "${BASE_PACKS_DST}"; then
                            printf '%s %s %s\n' "${BASE_TAG}" "${HOST_TAG}" "$$" > "${_PACKS_FAIL_MARK}.tmp" && mv -f "${_PACKS_FAIL_MARK}.tmp" "${_PACKS_FAIL_MARK}"
                            log_msg "[ERROR] Assembled packs incomplete under ${BASE_PACKS_DST} (expected all 12 MG12 + ${BASELINE_RC_MODE} action_dim=${_EXPECTED_RC_DIM})."
                            exit 1
                        fi
                        touch "${_PACKS_DONE_MARK}.tmp" && mv -f "${_PACKS_DONE_MARK}.tmp" "${_PACKS_DONE_MARK}"
                    else
                        log_msg "[PREFLIGHT] Helper node waiting for primary node to finish assembling zero-EGL baseline packs into ${BASE_PACKS_DST}..."
                        _WAIT_START_S="$(date +%s 2>/dev/null || echo 0)"
                        _wait_pk=0
                        while ! { { [ -f "${_PACKS_DONE_MARK}" ] || [ -f "${BASE_PACKS_DST}/.packs_assembled_${BASELINE_RC_MODE}_${BASELINE_RC_ACTION_MODE}.done" ]; } && _packs_all_ready "${BASE_PACKS_DST}"; }; do
                            if [ -f "${_PACKS_FAIL_MARK}" ]; then
                                _fail_mt="$(stat -c %Y "${_PACKS_FAIL_MARK}" 2>/dev/null || echo 0)"
                                _start_mt="$(stat -c %Y "${_PACKS_START_MARK}" 2>/dev/null || echo 0)"
                                if [ "${_start_mt}" -gt 0 ] && [ "${_fail_mt}" -ge "${_start_mt}" ]; then
                                    if [ "${_fail_mt}" -ge "${_WAIT_START_S}" ]; then
                                        log_msg "[ERROR] Primary node failed baseline pack assembly for attempt ${_PACKS_ATTEMPT_TAG} (${_PACKS_FAIL_MARK}); aborting helper."
                                        exit 1
                                    elif [ "${_wait_pk}" -ge 15 ]; then
                                        if [ "${_RAW_PACKS_ATTEMPT}" != "" ] || [ $((_WAIT_START_S - _fail_mt)) -le 15 ]; then
                                            log_msg "[ERROR] Primary node failed baseline pack assembly (${_PACKS_FAIL_MARK}); aborting helper."
                                            exit 1
                                        fi
                                    fi
                                fi
                            fi
                            sleep 5
                            _wait_pk=$((_wait_pk + 5))
                            if [ "${_wait_pk}" -ge 7200 ]; then
                                log_msg "[ERROR] Timed out waiting for primary node to assemble baseline packs at ${BASE_PACKS_DST}"
                                exit 1
                            fi
                        done
                    fi
                else
                    log_msg "[ERROR] Zero-EGL baselines --train-only requires pre-materialized packs at ${BASE_PACKS_DST} (or BASELINE_PACKS_DIR / BASELINE_PACKS_ARCHIVE_DIR / DATA/baseline_packs). Render or unpack the 13 packs first."
                    exit 1
                fi
            fi
        fi
        BASE_CMD+=(--train-only)
        if [ -n "${BASELINE_CANDIDATE:-}" ]; then
            BASE_CMD+=(--candidate "${BASELINE_CANDIDATE}")
            log_msg "[LAUNCH BASELINES] Zero-EGL --train-only with --candidate ${BASELINE_CANDIDATE} (1-seed Slow + ALL-12/RC24 Fast & A2C2)."
        else
            BASE_CMD+=(--candidates "${BASELINE_CANDIDATES}")
            log_msg "[LAUNCH BASELINES] Zero-EGL --train-only with --candidates ${BASELINE_CANDIDATES} (1-seed Slow + ALL-12/RC24 full portfolio Fast & A2C2)."
        fi
    else
        if [ -n "${BASELINE_CANDIDATE:-}" ]; then
            BASE_CMD+=(--candidate "${BASELINE_CANDIDATE}")
        else
            BASE_CMD+=(--candidates "${BASELINE_CANDIDATES}")
        fi
    fi
    if [ "${BASELINE_OFFLINE_CALIB}" = "1" ]; then
        BASE_CMD+=(--include-offline-calib-ablation)
    elif [ "${BASELINE_OFFLINE_CALIB}" = "0" ]; then
        BASE_CMD+=(--no-include-offline-calib-ablation)
    fi
    BASE_PRUNE_ENV="0"
    if [ "${OFFLINE_CLUSTER}" = "1" ]; then
        BASE_CMD+=(--offline-assets --local-only)
    elif [ -n "${EFF_RESULTS_HF_REPO}" ] && [ "${SKIP_HF_RESULTS_CLI}" != "1" ]; then
        BASE_CMD+=(--results-hf-repo "${EFF_RESULTS_HF_REPO}" --results-prefix "runs/${BASE_TAG}/baselines")
        if [ "${BASELINE_PRUNE_SLOW}" = "1" ]; then
            BASE_CMD+=(--prune-archived-slow)
            BASE_PRUNE_ENV="1"
        fi
    else
        BASE_CMD+=(--local-only)
    fi
    log_msg "[LAUNCH BASELINES] ${BASE_CMD[*]}"
    _BASE_ENV_ARGS=(
        "AS_BASELINE_FRESH_INPUTS=${_FRESH_TAG:+1}"
        "AS_BASELINE_RESUME_INPUTS=${_RESUME_TAG:+1}"
        "NASTK_BIN=${RESOLVED_NASTK}"
        "SWANLAB_MODE=${SWANLAB_MODE:-offline}"
        "SWANLAB_ON_ONLINE_ERROR=${SWANLAB_ON_ONLINE_ERROR:-offline}"
        "SWANLAB_LOG_DIR=${_USER_SWANLAB_DIR:-${EFF_CHAIN_WORK_ROOT}/baselines_work/swanlog}"
        "AS_BASELINE_REQUIRE_NASTK=${AS_BASELINE_REQUIRE_NASTK:-${ACTIONSKETCH_REQUIRE_NASTK:-0}}"
        "AS_BASELINE_NAS_PREFIXES=${AS_BASELINE_NAS_PREFIXES:-${ACTIONSKETCH_NAS_PREFIXES:-/mnt/bn/}}"
        "AS_BASELINE_STAGE_CKPT=${AS_BASELINE_STAGE_CKPT:-${ACTIONSKETCH_STAGE_CKPT:-auto}}"
        "AS_BASELINE_LOCAL_CKPT_DIR=${AS_BASELINE_LOCAL_CKPT_DIR:-/tmp/as_baseline_ckpt_cache_$(id -u)}"
        "AS_BASELINE_LOCAL_CKPT_MAX_GB=${AS_BASELINE_LOCAL_CKPT_MAX_GB:-${ACTIONSKETCH_LOCAL_CKPT_MAX_GB:-250}}"
        "AS_BASELINE_PRUNE_ARCHIVED_SLOW=${BASE_PRUNE_ENV}"
        "AS_BASELINE_SLOW_LOWDIM_CACHE=${AS_BASELINE_SLOW_LOWDIM_CACHE:-0}"
        "AS_BASELINE_FAST_DIAG_CACHE=${AS_BASELINE_FAST_DIAG_CACHE:-1}"
    )
    if [ -n "${_BASE_CUDA_VIS}" ]; then
        _BASE_ENV_ARGS+=("CUDA_VISIBLE_DEVICES=${_BASE_CUDA_VIS}")
    fi
    env "${_BASE_ENV_ARGS[@]}" "${BASE_CMD[@]}" 2>&1 | write_master_log
    if [ "${AS_BASELINE_STAGE_CKPT:-${ACTIONSKETCH_STAGE_CKPT:-0}}" = "0" ] && [ "${AS_BASELINE_STAGE_RESUME:-0}" = "0" ]; then return 0; fi
    "${REPO_DIR}/baselines/.venv_train/bin/python" -c "
import sys
sys.path.insert(0, sys.argv[1])
from ref_baselines.ckpt_io import prune_unpinned_cache
n, b = prune_unpinned_cache()
print(f'[CLEANUP] Pruned {n} unpinned local baseline staging entries ({b / (1024**3):.2f} GiB)')
" "${REPO_DIR}/baselines" 2>&1 | write_master_log || true
}

if [ "${PIPELINE_ORDER}" = "baselines_first" ]; then
    if [ "${SHOULD_CHAIN_BASELINES}" = "1" ]; then
        if [ "${RUN_ACTIONSKETCH}" = "1" ] && [ -f "${REPO_DIR}/baselines/scripts/run_pipeline.sh" ]; then
            check_actionsketch_chain_state
            _AS_EPOCH_FLOOR="$(read_actionsketch_epoch_floor 2>/dev/null)" || _AS_EPOCH_FLOOR=unknown
            if ! [[ "${_AS_EPOCH_FLOOR}" =~ ^[0-9]+$ ]]; then
                _AS_EPOCH_FLOOR=unknown
                log_msg "[WARN] Could not confirm pre-baseline ActionSketch epoch. Early terminal acceptance disabled."
            fi
        fi
        run_baselines_phase
    fi
    if [ "${RUN_ACTIONSKETCH}" = "1" ]; then
        run_actionsketch_phase
    fi
else
    if [ "${RUN_ACTIONSKETCH}" = "1" ]; then
        run_actionsketch_phase
    fi
    if [ "${SHOULD_CHAIN_BASELINES}" = "1" ]; then
        run_baselines_phase
    fi
fi
