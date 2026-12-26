#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${DATA_DIR:-${REPO_DIR}/DATA}"
STORAGE_DIR="${STORAGE_DIR:-}"
HF_REPO_ID="${HF_REPO_ID:-ZHOURU1/ActionSketch}"
HF_REVISION="${HF_REVISION:-main}"
HF_MAX_WORKERS="${HF_MAX_WORKERS:-8}"
SKIP_CALVIN_SHA256="${SKIP_CALVIN_SHA256:-1}"
SKIP_BENCH_SHA256="${SKIP_BENCH_SHA256:-1}"
BASELINES_ONLY="${BASELINES_ONLY:-0}"
VLACT_SHA256="5da4b96f9c923eabf35b7ac4c8928bef847266a044dbb8a239e3696aa305095d"
RESNET_SHA256="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
RESNET_URL="https://download.pytorch.org/models/resnet18-f37072fd.pth"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --baselines-only)
            BASELINES_ONLY="1"
            shift
            ;;
        *)
            if [ -z "${HF_TOKEN:-}" ]; then
                HF_TOKEN="$1"
            fi
            shift
            ;;
    esac
done
if [ -n "${HF_TOKEN:-}" ]; then
    export HF_TOKEN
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

PY_BIN=""
if [ -x "${REPO_DIR}/.venv/bin/python" ]; then
    PY_BIN="${REPO_DIR}/.venv/bin/python"
elif [ -x "${REPO_DIR}/baselines/.venv_train/bin/python" ]; then
    PY_BIN="${REPO_DIR}/baselines/.venv_train/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PY_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
    PY_BIN="$(command -v python)"
fi
if [ -z "${PY_BIN}" ]; then
    echo "[ERROR] python3 is required to verify offline dataset and checkpoint integrity." >&2
    exit 1
fi

dir_is_writable() {
    local d="$1"
    [ -d "${d}" ] || return 1
    local probe
    probe="$(mktemp "${d}/.write_probe.XXXXXX" 2>/dev/null)" || return 1
    rm -f "${probe}"
    return 0
}

sha256_of() {
    local f="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "${f}" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "${f}" | awk '{print $1}'
    else
        "${PY_BIN}" -c "import hashlib, pathlib, sys
h = hashlib.sha256()
with pathlib.Path(sys.argv[1]).open('rb') as fh:
    for c in iter(lambda: fh.read(8 << 20), b''):
        h.update(c)
print(h.hexdigest())" "${f}"
    fi
}

hf_download_repo() {
    local rtype="$1"
    local rid="$2"
    local dst="$3"
    local inc="${4:-}"
    local rev="${5:-}"
    mkdir -p "${dst}"
    if command -v hf >/dev/null 2>&1; then
        local cmd=(hf download "${rid}" --repo-type "${rtype}" --local-dir "${dst}" --max-workers "${HF_MAX_WORKERS}")
        if [ -n "${rev}" ]; then
            cmd+=(--revision "${rev}")
        fi
        if [ -n "${inc}" ]; then
            cmd+=(--include "${inc}")
        fi
        "${cmd[@]}"
    elif command -v huggingface-cli >/dev/null 2>&1; then
        local cmd=(huggingface-cli download "${rid}" --repo-type "${rtype}" --local-dir "${dst}" --max-workers "${HF_MAX_WORKERS}")
        if [ -n "${rev}" ]; then
            cmd+=(--revision "${rev}")
        fi
        if [ -n "${inc}" ]; then
            cmd+=(--include "${inc}")
        fi
        "${cmd[@]}"
    else
        "${PY_BIN}" - "${rtype}" "${rid}" "${dst}" "${inc}" "${rev}" "${HF_MAX_WORKERS}" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
rtype, rid, dst, inc, rev, workers = sys.argv[1:7]
kw = {
    "repo_id": rid,
    "repo_type": rtype,
    "local_dir": dst,
    "max_workers": int(workers),
    "token": os.environ.get("HF_TOKEN") or None,
}
if rev:
    kw["revision"] = rev
if inc:
    kw["allow_patterns"] = [inc]
snapshot_download(**kw)
PY
    fi
}

hf_download_file() {
    local rtype="$1"
    local rid="$2"
    local fname="$3"
    local dst="$4"
    mkdir -p "${dst}"
    if command -v hf >/dev/null 2>&1; then
        hf download "${rid}" "${fname}" --repo-type "${rtype}" --local-dir "${dst}"
    elif command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "${rid}" "${fname}" --repo-type "${rtype}" --local-dir "${dst}"
    else
        "${PY_BIN}" - "${rtype}" "${rid}" "${fname}" "${dst}" <<'PY'
import os, sys
from huggingface_hub import hf_hub_download
rtype, rid, fname, dst = sys.argv[1:5]
hf_hub_download(
    repo_id=rid,
    repo_type=rtype,
    filename=fname,
    local_dir=dst,
    token=os.environ.get("HF_TOKEN") or None,
)
PY
    fi
}

has_core_actionsketch() {
    local root="$1"
    [ -d "${root}" ] || return 1
    "${PY_BIN}" - "${root}" <<'PY'
import json, os, pathlib, struct, sys

root = pathlib.Path(sys.argv[1])
allow_mock_sz = os.environ.get("ACTIONSKETCH_ALLOW_MOCK_PLANNER_SIZE", "0") == "1"

def is_valid_safetensors(path, exact_size=None):
    if not path.is_file():
        return False
    try:
        sz = int(path.stat().st_size)
        if exact_size is not None and sz != int(exact_size):
            return False
        if sz <= 16:
            return False
        with path.open("rb") as fh:
            hdr_len = int(struct.unpack("<Q", fh.read(8))[0])
            if hdr_len <= 2 or hdr_len > (64 << 20) or (8 + hdr_len) >= sz:
                return False
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        if not isinstance(hdr, dict):
            return False
        data_sz = sz - (8 + hdr_len)
        max_end = 0
        n_tensors = 0
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if not isinstance(v, dict) or "data_offsets" not in v:
                return False
            offs = v["data_offsets"]
            if (not isinstance(offs, list)) or len(offs) != 2:
                return False
            a, b = int(offs[0]), int(offs[1])
            if a < 0 or b < a or b > data_sz:
                return False
            if b > max_end:
                max_end = b
            n_tensors += 1
        return n_tensors > 0 and max_end <= data_sz
    except Exception:
        return False

required = (
    "eval/sequences_original1000.json",
    "env/calvin-yliu-cs.tar.gz",
    "checkpoints/magvitv2/pytorch_model.safetensors",
    "checkpoints/MMaDA-8B-Base/tokenizer.json",
    "checkpoints/MMaDA-8B-Base/tokenizer_config.json",
    "checkpoints/MMaDA-8B-Base/special_tokens_map.json",
    "checkpoints/planner_init/config.json",
    "checkpoints/planner_init/tokenizer.json",
    "checkpoints/planner_init/tokenizer_config.json",
    "checkpoints/planner_init/special_tokens_map.json",
    "checkpoints/planner_init/chat_template.jinja",
    "checkpoints/planner_init/model.safetensors",
    "data/CALVIN_task_ABC_D/CALVIN_task_ABC_D.tar.zst.sha256",
)
for rel in required:
    if not (root / rel).is_file():
        sys.exit(1)
if not is_valid_safetensors(root / "checkpoints/magvitv2/pytorch_model.safetensors"):
    sys.exit(1)
exp_sz = None if allow_mock_sz else 16165415072
if not is_valid_safetensors(root / "checkpoints/planner_init/model.safetensors", exact_size=exp_sz):
    sys.exit(1)
dino_dir = (root / "models/dinov3") if (root / "models/dinov3").is_dir() else (root / "checkpoints/dinov3")
if not (dino_dir / "config.json").is_file():
    sys.exit(1)
dino_st = sorted(p for p in dino_dir.glob("*.safetensors") if p.is_file())
if (not dino_st) or (not all(is_valid_safetensors(p) for p in dino_st)):
    sys.exit(1)
pdir = root / "data/CALVIN_task_ABC_D"
for i in range(260):
    if not (pdir / f"CALVIN_task_ABC_D.tar.zst.part-{i:04d}").is_file():
        sys.exit(1)
sys.exit(0)
PY
}

mkdir -p "${DATA_DIR}"
AS_DIR="${DATA_DIR}/ActionSketch"
if [ -L "${AS_DIR}" ] && [ ! -e "${AS_DIR}" ]; then
    echo "[ERROR] Broken symlink at ${AS_DIR} -> $(readlink "${AS_DIR}" 2>/dev/null || echo unknown)" >&2
    exit 1
fi
STORAGE_EXPLICIT="0"
if [ -n "${STORAGE_DIR}" ]; then
    STORAGE_EXPLICIT="1"
else
    if [ -L "${AS_DIR}" ] && [ -e "${AS_DIR}" ]; then
        STORAGE_DIR="$(dirname "$(readlink -f "${AS_DIR}")")"
    else
        STORAGE_DIR="${DATA_DIR}"
    fi
fi
if [ ! -d "${STORAGE_DIR}" ]; then
    mkdir -p "${STORAGE_DIR}"
fi
DATA_REAL="$(readlink -f "${DATA_DIR}")"
STORAGE_REAL="$(readlink -f "${STORAGE_DIR}")"

path_is_within() {
    "${PY_BIN}" -c "
import pathlib, sys
child = pathlib.Path(sys.argv[1]).resolve()
parent = pathlib.Path(sys.argv[2]).resolve()
sys.exit(0 if child.is_relative_to(parent) else 1)
" "$1" "$2"
}

ensure_target_in_storage() {
    local target="$1"
    local label="$2"
    "${PY_BIN}" - "${target}" "${STORAGE_REAL}" "${label}" <<'PY'
import os, pathlib, sys
target, root_s, label = sys.argv[1:4]
root = pathlib.Path(root_s).resolve()
p = pathlib.Path(target)
if os.path.islink(target):
    if not os.path.exists(target):
        raise SystemExit(f"[ERROR] Broken symlink inside STORAGE_DIR for {label}: {target}")
    resolved = p.resolve()
    if not resolved.is_relative_to(root):
        raise SystemExit(f"[ERROR] Refusing external symlink outside STORAGE_DIR for {label}: {target} -> {resolved}")
else:
    resolved = p.resolve()
    if not resolved.is_relative_to(root):
        raise SystemExit(f"[ERROR] Target path escapes STORAGE_DIR for {label}: {resolved}")
PY
}

check_data_link_conflict() {
    local src="$1"
    local name="$2"
    "${PY_BIN}" - "${src}" "${DATA_REAL}" "${name}" <<'PY'
import os, pathlib, sys
src, data_s, name = sys.argv[1:4]
dst = pathlib.Path(data_s) / name
if os.path.lexists(dst) and not os.path.islink(dst):
    if dst.resolve() != pathlib.Path(src).resolve():
        raise SystemExit(f"[ERROR] {dst} already exists as a non-symlink; move or remove it before linking -> {src}")
PY
}

publish_abs_symlink() {
    local src="$1"
    local name="$2"
    local src_real
    src_real="$(readlink -f "${src}")"
    local dst="${DATA_REAL}/${name}"
    if [ "${src_real}" = "${dst}" ]; then
        return 0
    fi
    if [ -L "${dst}" ]; then
        if [ "$(readlink "${dst}")" = "${src_real}" ]; then
            return 0
        fi
    elif [ -e "${dst}" ]; then
        if [ "$(readlink -f "${dst}")" = "${src_real}" ]; then
            return 0
        fi
        echo "[ERROR] ${dst} already exists as a non-symlink; refusing to overwrite" >&2
        exit 1
    fi
    local tmp_link="${DATA_REAL}/.${name}.$$.${RANDOM}.linktmp"
    rm -rf "${tmp_link}"
    ln -s "${src_real}" "${tmp_link}"
    if ! mv -Tf "${tmp_link}" "${dst}" 2>/dev/null; then
        rm -rf "${dst}"
        mv -f "${tmp_link}" "${dst}"
    fi
}

echo "================================================================"
echo "[ActionSketch Offline Asset Preparation]"
echo "  REPO_DIR       = ${REPO_DIR}"
echo "  STORAGE_DIR    = ${STORAGE_REAL}"
echo "  DATA_DIR       = ${DATA_REAL}"
echo "  HF_REPO_ID     = ${HF_REPO_ID}@${HF_REVISION}"
echo "  HF_MAX_WORKERS = ${HF_MAX_WORKERS}"
echo "  HF_TOKEN set   = $([ -n "${HF_TOKEN:-}" ] && echo yes || echo no)"
echo "================================================================"

BENCH_ROOT=""
USED_DELTA="0"
PRE_MOUNT_MAN_SHA=""
NEED_LINK_AS="0"
AS_REAL=""
if [ "${STORAGE_EXPLICIT}" = "1" ] && [ -d "${STORAGE_REAL}/ActionSketch" ] && has_core_actionsketch "${STORAGE_REAL}/ActionSketch"; then
    ensure_target_in_storage "${STORAGE_REAL}/ActionSketch" "ActionSketch"
    AS_REAL="$(readlink -f "${STORAGE_REAL}/ActionSketch")"
    NEED_LINK_AS="1"
elif has_core_actionsketch "${AS_DIR}"; then
    AS_REAL="$(readlink -f "${AS_DIR}")"
    if [ "${STORAGE_REAL}" != "${DATA_REAL}" ] && [ -L "${AS_DIR}" ] && [ "$(readlink "${AS_DIR}")" != "${AS_REAL}" ]; then
        NEED_LINK_AS="1"
    fi
elif [ -d "${STORAGE_REAL}/ActionSketch" ] && has_core_actionsketch "${STORAGE_REAL}/ActionSketch"; then
    ensure_target_in_storage "${STORAGE_REAL}/ActionSketch" "ActionSketch"
    AS_REAL="$(readlink -f "${STORAGE_REAL}/ActionSketch")"
    NEED_LINK_AS="1"
fi

QWEN_DIR="${STORAGE_REAL}/Qwen3-VL-4B-Instruct"
VLACT_DIR="${STORAGE_REAL}/VLAct_Qwen3_Pretrain"
VLACT_FILE="${VLACT_DIR}/checkpoints/steps_100000_pytorch_model.pt"
RESNET_FILE="${STORAGE_REAL}/resnet18-f37072fd.pth"

ensure_target_in_storage "${QWEN_DIR}" "Qwen3-VL-4B-Instruct"
ensure_target_in_storage "${VLACT_DIR}" "VLAct_Qwen3_Pretrain"
ensure_target_in_storage "${RESNET_FILE}" "resnet18-f37072fd.pth"

if [ "${BASELINES_ONLY}" = "1" ]; then
    echo "[STEP 1/4] BASELINES_ONLY=1: skipping CALVIN/ActionSketch core download (fetching Qwen3-VL + VLAct + ResNet18 only)."
else
    if [ -n "${AS_REAL}" ]; then
        if path_is_within "${AS_REAL}" "${STORAGE_REAL}" && dir_is_writable "${AS_REAL}"; then
            BENCH_ROOT="${AS_REAL}"
        else
            BENCH_ROOT="${STORAGE_REAL}/ActionSketch_delta"
            USED_DELTA="1"
            ensure_target_in_storage "${BENCH_ROOT}" "ActionSketch_delta"
            if ! dir_is_writable "${STORAGE_REAL}"; then
                echo "[ERROR] STORAGE_DIR (${STORAGE_REAL}) is read-only; refusing to fall back into code repo ${DATA_REAL}." >&2
                exit 1
            fi
            if [ -f "${AS_REAL}/benchmarks/robocasa_mimicgen/manifest_sha256.json" ]; then
                PRE_MOUNT_MAN_SHA="$(sha256_of "${AS_REAL}/benchmarks/robocasa_mimicgen/manifest_sha256.json")"
            fi
        fi
    else
        AS_TARGET="${STORAGE_REAL}/ActionSketch"
        ensure_target_in_storage "${AS_TARGET}" "ActionSketch"
        if [ -e "${AS_TARGET}" ] && ! dir_is_writable "${AS_TARGET}"; then
            echo "[ERROR] ${AS_TARGET} is read-only and missing or corrupt required CALVIN/model files." >&2
            exit 1
        fi
        if [ ! -e "${AS_TARGET}" ] && ! dir_is_writable "${STORAGE_REAL}"; then
            echo "[ERROR] STORAGE_DIR (${STORAGE_REAL}) is read-only; cannot download full dataset into ${AS_TARGET}." >&2
            exit 1
        fi
        BENCH_ROOT="${AS_TARGET}"
        NEED_LINK_AS="1"
    fi
fi

if ! [ -d "${QWEN_DIR}" ] || dir_is_writable "${QWEN_DIR}"; then
    if [ ! -d "${QWEN_DIR}" ] && ! dir_is_writable "${STORAGE_REAL}"; then
        echo "[ERROR] STORAGE_DIR (${STORAGE_REAL}) is read-only; cannot create ${QWEN_DIR}." >&2
        exit 1
    fi
fi
if ! { [ -f "${VLACT_FILE}" ] && [ "$(sha256_of "${VLACT_FILE}")" = "${VLACT_SHA256}" ]; }; then
    if ! dir_is_writable "${STORAGE_REAL}"; then
        echo "[ERROR] STORAGE_DIR (${STORAGE_REAL}) is read-only; cannot download ${VLACT_FILE}." >&2
        exit 1
    fi
fi
if ! { [ -f "${RESNET_FILE}" ] && [ "$(sha256_of "${RESNET_FILE}")" = "${RESNET_SHA256}" ]; }; then
    if ! dir_is_writable "${STORAGE_REAL}"; then
        echo "[ERROR] STORAGE_DIR (${STORAGE_REAL}) is read-only; cannot download ${RESNET_FILE}." >&2
        exit 1
    fi
fi

if [ "${NEED_LINK_AS}" = "1" ]; then
    check_data_link_conflict "${AS_REAL:-${BENCH_ROOT}}" "ActionSketch"
fi
if [ "${USED_DELTA}" = "1" ]; then
    check_data_link_conflict "${BENCH_ROOT}" "ActionSketch_delta"
fi
check_data_link_conflict "${QWEN_DIR}" "Qwen3-VL-4B-Instruct"
check_data_link_conflict "${VLACT_DIR}" "VLAct_Qwen3_Pretrain"
check_data_link_conflict "${RESNET_FILE}" "resnet18-f37072fd.pth"

if [ "${BASELINES_ONLY}" != "1" ]; then
    if [ -n "${AS_REAL}" ]; then
        if [ "${USED_DELTA}" = "1" ]; then
            mkdir -p "${BENCH_ROOT}"
            echo "[STEP 1/4] Existing CALVIN mount at ${AS_REAL}; downloading benchmarks/robocasa_mimicgen delta into ${BENCH_ROOT}..."
        else
            echo "[STEP 1/4] Existing CALVIN and core models detected at ${AS_REAL}; downloading benchmarks/robocasa_mimicgen delta only..."
        fi
        hf_download_repo dataset "${HF_REPO_ID}" "${BENCH_ROOT}" "benchmarks/robocasa_mimicgen/**" "${HF_REVISION}"
    else
        mkdir -p "${BENCH_ROOT}"
        AS_REAL="$(readlink -f "${BENCH_ROOT}")"
        echo "[STEP 1/4] Downloading full dataset ${HF_REPO_ID} into ${AS_REAL}..."
        hf_download_repo dataset "${HF_REPO_ID}" "${AS_REAL}" "" "${HF_REVISION}"
    fi
fi

if [ -d "${QWEN_DIR}" ] && ! dir_is_writable "${QWEN_DIR}"; then
    echo "[STEP 2/4] Existing read-only ${QWEN_DIR} detected; skipping download and verifying against remote..."
else
    echo "[STEP 2/4] Downloading Qwen/Qwen3-VL-4B-Instruct into ${QWEN_DIR}..."
    hf_download_repo model "Qwen/Qwen3-VL-4B-Instruct" "${QWEN_DIR}" "" ""
fi

VLACT_VERIFIED="0"
if [ -f "${VLACT_FILE}" ] && [ "$(sha256_of "${VLACT_FILE}")" = "${VLACT_SHA256}" ]; then
    VLACT_VERIFIED="1"
    echo "[STEP 3/4] Verified existing ${VLACT_FILE} (SHA-256 matched; skipping download)."
else
    echo "[STEP 3/4] Downloading StarVLA/VLAct_Qwen3_Pretrain checkpoint into ${VLACT_DIR}..."
    hf_download_file model "StarVLA/VLAct_Qwen3_Pretrain" "checkpoints/steps_100000_pytorch_model.pt" "${VLACT_DIR}"
fi

RESNET_VERIFIED="0"
if [ -f "${RESNET_FILE}" ] && [ "$(sha256_of "${RESNET_FILE}")" = "${RESNET_SHA256}" ]; then
    RESNET_VERIFIED="1"
    echo "[STEP 4/4] Verified existing ${RESNET_FILE} (SHA-256 matched; skipping download)."
else
    echo "[STEP 4/4] Downloading ${RESNET_URL} into ${RESNET_FILE}..."
    RESNET_TMP="${RESNET_FILE}.tmp.$$"
    rm -f "${RESNET_TMP}"
    if command -v curl >/dev/null 2>&1; then
        curl -fSL "${RESNET_URL}" -o "${RESNET_TMP}"
    elif command -v wget >/dev/null 2>&1; then
        wget -O "${RESNET_TMP}" "${RESNET_URL}"
    else
        "${PY_BIN}" -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "${RESNET_URL}" "${RESNET_TMP}"
    fi
    mv -f "${RESNET_TMP}" "${RESNET_FILE}"
fi

echo "[VERIFY] Checking offline assets (BASELINES_ONLY=${BASELINES_ONLY}, SKIP_CALVIN_SHA256=${SKIP_CALVIN_SHA256}, SKIP_BENCH_SHA256=${SKIP_BENCH_SHA256}) and generating Qwen3-VL offline receipt..."
if [ "${BASELINES_ONLY}" != "1" ] && ! has_core_actionsketch "${AS_REAL}"; then
    echo "[ERROR] Incomplete or invalid ActionSketch core dataset/models under ${AS_REAL}" >&2
    exit 1
fi
if [ "${VLACT_VERIFIED}" != "1" ]; then
    ACTUAL_VLACT_SHA="$(sha256_of "${VLACT_FILE}")"
    if [ "${ACTUAL_VLACT_SHA}" != "${VLACT_SHA256}" ]; then
        echo "[ERROR] VLAct SHA-256 mismatch: expected ${VLACT_SHA256}, got ${ACTUAL_VLACT_SHA}" >&2
        exit 1
    fi
fi
if [ "${RESNET_VERIFIED}" != "1" ]; then
    ACTUAL_RESNET_SHA="$(sha256_of "${RESNET_FILE}")"
    if [ "${ACTUAL_RESNET_SHA}" != "${RESNET_SHA256}" ]; then
        echo "[ERROR] ResNet-18 SHA-256 mismatch: expected ${RESNET_SHA256}, got ${ACTUAL_RESNET_SHA}" >&2
        exit 1
    fi
fi

RAW_BENCH_DIR="${BENCH_ROOT}/benchmarks/robocasa_mimicgen"
if [ "${BASELINES_ONLY}" != "1" ] && [ ! -f "${RAW_BENCH_DIR}/manifest_sha256.json" ]; then
    echo "[ERROR] Missing ${RAW_BENCH_DIR}/manifest_sha256.json" >&2
    exit 1
fi

"${PY_BIN}" - "${AS_REAL}" "${RAW_BENCH_DIR}" "${QWEN_DIR}" "${USED_DELTA}" "${PRE_MOUNT_MAN_SHA}" "${SKIP_CALVIN_SHA256}" "${SKIP_BENCH_SHA256}" "${BASELINES_ONLY}" <<'PY'
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import pathlib
import re
import struct
import sys
import urllib.request
import uuid

as_root = pathlib.Path(sys.argv[1]) if sys.argv[1] else pathlib.Path(".")
raw = pathlib.Path(sys.argv[2]) if sys.argv[2] else pathlib.Path(".")
qwen = pathlib.Path(sys.argv[3])
used_delta = sys.argv[4] == "1"
pre_mount_man_sha = sys.argv[5]
skip_calvin_sha = sys.argv[6] == "1"
skip_bench_sha = sys.argv[7] == "1"
baselines_only = sys.argv[8] == "1"

def sha256_file(p):
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def is_valid_safetensors(path):
    if not path.is_file():
        return False
    sz = int(path.stat().st_size)
    if sz <= 16:
        return False
    with path.open("rb") as fh:
        hdr_len = int(struct.unpack("<Q", fh.read(8))[0])
        if hdr_len <= 2 or hdr_len > (64 << 20) or (8 + hdr_len) >= sz:
            return False
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    if not isinstance(hdr, dict):
        return False
    data_sz = sz - (8 + hdr_len)
    max_end = 0
    n_tensors = 0
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        if not isinstance(v, dict) or "data_offsets" not in v:
            return False
        offs = v["data_offsets"]
        if (not isinstance(offs, list)) or len(offs) != 2:
            return False
        a, b = int(offs[0]), int(offs[1])
        if a < 0 or b < a or b > data_sz:
            return False
        if b > max_end:
            max_end = b
        n_tensors += 1
    return n_tensors > 0 and max_end <= data_sz

checked = set()
if not baselines_only:
    parts_dir = as_root / "data/CALVIN_task_ABC_D"
    sha_file = parts_dir / "CALVIN_task_ABC_D.tar.zst.sha256"
    expected_parts = []
    seen_parts = set()
    for line in sha_file.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        toks = s.split()
        if len(toks) < 2:
            raise SystemExit(f"Malformed CALVIN sha256 line: {s!r}")
        exp_s = toks[0].lower()
        fname = toks[1].lstrip("*")
        if not re.fullmatch(r"[0-9a-f]{64}", exp_s) or fname in seen_parts:
            raise SystemExit(f"Invalid CALVIN sha256 manifest entry: {s!r}")
        seen_parts.add(fname)
        expected_parts.append((fname, exp_s))
    if len(expected_parts) != 260:
        raise SystemExit(f"Expected 260 CALVIN entries in sha256 manifest, got {len(expected_parts)}")
    for idx_p, (fname, _) in enumerate(expected_parts):
        exp_name = f"CALVIN_task_ABC_D.tar.zst.part-{idx_p:04d}"
        if fname != exp_name:
            raise SystemExit(f"CALVIN sha256 manifest order mismatch at {idx_p}: {fname!r} != {exp_name!r}")

    def _check_part(item):
        fn_p, exp_s = item
        pp = parts_dir / fn_p
        if not pp.is_file() or pp.stat().st_size <= 0:
            return fn_p, "missing_or_empty"
        if skip_calvin_sha:
            return fn_p, ""
        got_s = sha256_file(pp)
        if got_s != exp_s:
            return fn_p, f"sha mismatch ({got_s} != {exp_s})"
        return fn_p, ""

    bad_parts = []
    if skip_calvin_sha:
        for item in expected_parts:
            fn_p, err = _check_part(item)
            if err:
                bad_parts.append((fn_p, err))
    else:
        with ThreadPoolExecutor(max_workers=12) as ex:
            for fn_p, err in ex.map(_check_part, expected_parts):
                if err:
                    bad_parts.append((fn_p, err))
    if bad_parts:
        sample = ", ".join(f"{n}: {e}" for n, e in bad_parts[:5])
        raise SystemExit(f"CALVIN verification failed on {len(bad_parts)}/260 part(s): {sample}")

    manifest_p = raw / "manifest_sha256.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    files = manifest["files"]
    entries = files.items() if isinstance(files, dict) else ((None, item) for item in files)
    delta_meta = {}
    for key, entry in entries:
        if isinstance(entry, str):
            entry = {"sha256": entry}
        if not isinstance(entry, dict) or "sha256" not in entry or not isinstance(entry["sha256"], str):
            raise SystemExit(f"Invalid manifest entry for {key}")
        name = key or next(entry[k] for k in ("path", "relpath", "relative_path", "file", "path_in_repo") if k in entry)
        rel = pathlib.Path(str(name).removeprefix("benchmarks/robocasa_mimicgen/"))
        if rel.is_absolute() or ".." in rel.parts or rel in checked:
            raise SystemExit(f"Invalid manifest path: {name}")
        target = raw / rel
        if not target.is_file():
            raise SystemExit(f"Missing benchmark file: {target}")
        st = target.stat()
        size = entry.get("size_bytes", entry.get("size"))
        if size is not None:
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise SystemExit(f"Invalid size in manifest for {rel}: {size!r}")
            if st.st_size != size:
                raise SystemExit(f"Size mismatch for {rel}")
        if (not skip_bench_sha) and sha256_file(target) != entry["sha256"]:
            raise SystemExit(f"SHA-256 mismatch for {rel}")
        checked.add(rel)
        delta_meta[rel.as_posix()] = [st.st_size, st.st_mtime_ns]
    mg_cnt = sum(len(p.parts) == 2 and p.parts[0] == "mimicgen_120d" and p.suffix == ".hdf5" for p in checked)
    rc_cnt = sum(len(p.parts) == 3 and p.parts[0] == "robocasa_v02_human_raw" and p.parts[2] == "demo.hdf5" for p in checked)
    sd_cnt = sum(len(p.parts) == 2 and p.parts[0] == "eval_seeds" and p.suffix == ".json" for p in checked)
    zp_names = {p.parts[1] for p in checked if len(p.parts) == 2 and p.parts[0] == "robocasa_v02_kitchen_assets" and p.suffix == ".zip"}
    want_zips = {"textures.zip", "fixtures.zip", "generative_textures.zip", "objaverse.zip", "aigen_objs.zip"}
    if mg_cnt != 12 or rc_cnt != 24 or sd_cnt != 7 or zp_names != want_zips:
        raise SystemExit(f"Incomplete or unexpected benchmark layout: mg={mg_cnt} rc={rc_cnt} seeds={sd_cnt} zips={sorted(zp_names)}")

    if used_delta:
        marker = raw / ".verified_raw.json"
        payload = json.dumps(
            {
                "manifest_sha256": sha256_file(manifest_p),
                "source_mount_manifest_sha256": pre_mount_man_sha,
                "files": delta_meta,
            },
            sort_keys=True,
        ) + "\n"
        tmp_m = marker.with_name(f".{marker.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp_m.write_text(payload, encoding="utf-8", newline="\n")
            os.replace(tmp_m, marker)
        finally:
            tmp_m.unlink(missing_ok=True)

qwen_repo = "Qwen/Qwen3-VL-4B-Instruct"
cfg_p = qwen / "config.json"
if not cfg_p.is_file():
    raise SystemExit(f"Missing {cfg_p}")
try:
    cfg_doc = json.loads(cfg_p.read_text(encoding="utf-8"))
except (OSError, ValueError) as exc:
    raise SystemExit(f"Invalid JSON in {cfg_p}: {exc}") from exc
if not isinstance(cfg_doc, dict):
    raise SystemExit(f"Expected JSON object in {cfg_p}")
idx = qwen / "model.safetensors.index.json"
shards = set(json.loads(idx.read_text(encoding="utf-8"))["weight_map"].values()) if idx.is_file() else {"model.safetensors"}
if not shards or any((not (qwen / s).is_file()) or (qwen / s).stat().st_size == 0 for s in shards):
    raise SystemExit(f"Incomplete model shards under {qwen}")
if shards != {p.name for p in qwen.glob("model*.safetensors")}:
    raise SystemExit(f"Unexpected shard inventory under {qwen}")
for s in sorted(shards):
    if not is_valid_safetensors(qwen / s):
        raise SystemExit(f"Corrupted safetensors header in {qwen / s}")

api_base = (os.environ.get("ACTIONSKETCH_HF_API_BASE") or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
token = os.environ.get("HF_TOKEN", "").strip()
headers = {"User-Agent": "ActionSketch-OfflinePrep/1.0"}
if token:
    headers["Authorization"] = f"Bearer {token}"

def _fetch_json(url):
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))

info = _fetch_json(f"{api_base}/api/models/{qwen_repo}")
qwen_rev = info.get("sha")
if not isinstance(qwen_rev, str) or not qwen_rev.strip() or qwen_rev != qwen_rev.strip():
    raise SystemExit(f"Invalid remote revision for {qwen_repo}: {qwen_rev!r}")
tree = _fetch_json(f"{api_base}/api/models/{qwen_repo}/tree/{qwen_rev}?recursive=true&expand=true")
remote_shards = {}
remote_blobs = {}
remote_nonshard_lfs = {}
remote_nonshards = set()
for item in tree:
    p_name = str(item.get("path") or "")
    if "/" in p_name or not p_name:
        continue
    lfs = item.get("lfs") or {}
    lfs_oid = str(lfs.get("oid") or lfs.get("sha256") or "")
    if p_name.startswith("model") and p_name.endswith(".safetensors"):
        if not re.fullmatch(r"[0-9a-f]{64}", lfs_oid):
            raise SystemExit(f"Missing remote LFS sha256 for {qwen_repo}/{p_name}")
        remote_shards[p_name] = lfs_oid
    else:
        if pathlib.Path(p_name).suffix in {".json", ".txt", ".model", ".jinja"} and p_name != "verified_model_sha256.json":
            remote_nonshards.add(p_name)
        if re.fullmatch(r"[0-9a-f]{64}", lfs_oid):
            remote_nonshard_lfs[p_name] = lfs_oid
        else:
            for _bk in ("oid", "blob_id"):
                _bv = item.get(_bk)
                if isinstance(_bv, str) and re.fullmatch(r"[0-9a-f]{40}", _bv.lower()):
                    remote_blobs[p_name] = _bv.lower()
                    break
if set(remote_shards) != shards:
    raise SystemExit(f"Remote shard inventory mismatch for {qwen_repo}: local={sorted(shards)} remote={sorted(remote_shards)}")

in_dir_receipt = qwen / "verified_model_sha256.json"
sidecar_receipt = qwen.parent / f".verified_model_sha256.{qwen.name}.json"
resolved_sidecar = None
try:
    q_res = qwen.resolve()
    if q_res != qwen:
        rs = q_res.parent / f".verified_model_sha256.{q_res.name}.json"
        if rs != sidecar_receipt:
            resolved_sidecar = rs
except OSError:
    resolved_sidecar = None

def _is_writable(d):
    if not d.is_dir():
        return False
    pr = d / f".write_probe.{uuid.uuid4().hex}.tmp"
    try:
        fd = os.open(pr, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        pr.unlink(missing_ok=True)
        return True
    except OSError:
        return False

qwen_writable = _is_writable(qwen)
sidecars = [p for p in (sidecar_receipt, resolved_sidecar) if p is not None and p.is_file()]
sidecars.sort(key=lambda p: p.stat().st_mtime_ns if p.is_file() else -1, reverse=True)
has_in_r = in_dir_receipt.is_file()
receipt_cands = []
if has_in_r and sidecars:
    if not qwen_writable:
        receipt_cands = sidecars + [in_dir_receipt]
    else:
        try:
            receipt_cands = (sidecars + [in_dir_receipt]) if sidecars[0].stat().st_mtime_ns >= in_dir_receipt.stat().st_mtime_ns else ([in_dir_receipt] + sidecars)
        except OSError:
            receipt_cands = [in_dir_receipt] + sidecars
elif has_in_r:
    receipt_cands = [in_dir_receipt]
elif sidecars:
    receipt_cands = sidecars
prior_files = {}
for cand_r in receipt_cands:
    try:
        prior = json.loads(cand_r.read_text(encoding="utf-8"))
        if isinstance(prior, dict) and prior.get("repo") == qwen_repo and prior.get("revision") == qwen_rev and isinstance(prior.get("files"), dict):
            for k_p, v_p in prior["files"].items():
                if isinstance(k_p, str) and isinstance(v_p, str) and k_p not in prior_files:
                    prior_files[k_p] = v_p
    except (OSError, ValueError):
        continue

names = shards | {
    p.name for p in qwen.iterdir()
    if p.is_file() and p.suffix in {".json", ".txt", ".model", ".jinja"} and p != in_dir_receipt
}
missing_remote = remote_nonshards - names
if missing_remote:
    raise SystemExit(f"Missing required model files for {qwen_repo}: {sorted(missing_remote)}")
if prior_files:
    missing_prior = set(prior_files) - names
    if missing_prior:
        raise SystemExit(f"Missing model files relative to verified receipt for {qwen_repo}: {sorted(missing_prior)}")
qwen_files = {}
sorted_names = sorted(names)
with ThreadPoolExecutor(max_workers=4) as _qex:
    qwen_digests = dict(zip(sorted_names, _qex.map(lambda n: sha256_file(qwen / n), sorted_names)))
for name in sorted_names:
    digest = qwen_digests[name]
    if name in remote_shards:
        if digest != remote_shards[name]:
            raise SystemExit(f"Qwen shard SHA-256 mismatch for {name}: {digest} != {remote_shards[name]}")
    elif name in remote_nonshard_lfs:
        if digest != remote_nonshard_lfs[name]:
            raise SystemExit(f"Qwen LFS SHA-256 mismatch for {name}: {digest} != {remote_nonshard_lfs[name]}")
    elif name in remote_blobs:
        raw_b = (qwen / name).read_bytes()
        git_s1 = hashlib.sha1(f"blob {len(raw_b)}\0".encode("ascii") + raw_b).hexdigest()
        if git_s1 != remote_blobs[name]:
            raise SystemExit(f"Qwen git blob SHA-1 mismatch for {name}: {git_s1} != {remote_blobs[name]}")
    elif name in prior_files and digest != prior_files[name]:
        raise SystemExit(f"Qwen local file modified relative to verified receipt for {name}")
    qwen_files[name] = digest

if qwen_writable:
    target_receipt = in_dir_receipt
elif _is_writable(qwen.parent):
    target_receipt = sidecar_receipt
else:
    raise SystemExit(f"Cannot write verified receipt for {qwen_repo} under {qwen}")

rec_payload = json.dumps({"repo": qwen_repo, "revision": qwen_rev, "files": qwen_files}, sort_keys=True) + "\n"
tmp_r = target_receipt.with_name(f".{target_receipt.name}.{uuid.uuid4().hex}.tmp")
try:
    tmp_r.write_text(rec_payload, encoding="utf-8", newline="\n")
    os.replace(tmp_r, target_receipt)
finally:
    tmp_r.unlink(missing_ok=True)
if qwen_writable:
    try:
        sidecar_receipt.unlink(missing_ok=True)
    except OSError:
        pass

calvin_mode = "skipped (BASELINES_ONLY=1)" if baselines_only else ("260/260 parts present (full SHA-256 skipped)" if skip_calvin_sha else "260/260 parts SHA-256 verified")
bench_mode = "skipped (BASELINES_ONLY=1)" if baselines_only else (f"{len(checked)} files size-verified" if skip_bench_sha else f"{len(checked)} files SHA-256 verified")
print(
    f"[VERIFY OK] CALVIN={calvin_mode}, benchmarks={bench_mode}, "
    f"Qwen3-VL={len(shards)} shards LFS SHA-256 verified (rev={qwen_rev[:12]})."
)
PY

if [ "${NEED_LINK_AS}" = "1" ]; then
    publish_abs_symlink "${AS_REAL}" "ActionSketch"
fi
if [ "${USED_DELTA}" = "1" ]; then
    publish_abs_symlink "${BENCH_ROOT}" "ActionSketch_delta"
else
    if [ -L "${DATA_REAL}/ActionSketch_delta" ]; then
        rm -f "${DATA_REAL}/ActionSketch_delta"
    fi
    if [ -f "${STORAGE_REAL}/ActionSketch_delta/benchmarks/robocasa_mimicgen/.verified_raw.json" ] && dir_is_writable "${STORAGE_REAL}/ActionSketch_delta/benchmarks/robocasa_mimicgen"; then
        rm -f "${STORAGE_REAL}/ActionSketch_delta/benchmarks/robocasa_mimicgen/.verified_raw.json"
    fi
fi
publish_abs_symlink "${QWEN_DIR}" "Qwen3-VL-4B-Instruct"
publish_abs_symlink "${VLACT_DIR}" "VLAct_Qwen3_Pretrain"
publish_abs_symlink "${RESNET_FILE}" "resnet18-f37072fd.pth"

if [ -f "${STORAGE_REAL}/.verified_model_sha256.Qwen3-VL-4B-Instruct.json" ]; then
    publish_abs_symlink "${STORAGE_REAL}/.verified_model_sha256.Qwen3-VL-4B-Instruct.json" ".verified_model_sha256.Qwen3-VL-4B-Instruct.json"
elif [ -L "${DATA_REAL}/.verified_model_sha256.Qwen3-VL-4B-Instruct.json" ]; then
    rm -f "${DATA_REAL}/.verified_model_sha256.Qwen3-VL-4B-Instruct.json"
fi

echo "[LINKS] Verified DATA directory layout (${DATA_REAL}):"
for _item in ActionSketch ActionSketch_delta Qwen3-VL-4B-Instruct VLAct_Qwen3_Pretrain resnet18-f37072fd.pth; do
    if [ -L "${DATA_REAL}/${_item}" ]; then
        echo "  DATA/${_item} -> $(readlink "${DATA_REAL}/${_item}")"
    elif [ -e "${DATA_REAL}/${_item}" ]; then
        echo "  DATA/${_item} (local)"
    fi
done

echo "ALL_OFFLINE_DATA_AND_CKPTS_READY"
