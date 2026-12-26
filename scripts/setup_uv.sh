#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/.venv}"
case "${VENV_DIR}" in
    /*) ;;
    *) VENV_DIR="$(pwd)/${VENV_DIR}" ;;
esac
UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.10}"
INSTALL_MODELSCOPE="${INSTALL_MODELSCOPE:-0}"
ALLOW_NON_8GPU="${ALLOW_NON_8GPU:-0}"
REQUIRE_GPU_PREFLIGHT="${REQUIRE_GPU_PREFLIGHT:-0}"
ALLOW_SYSTEM_PYTHON_FALLBACK="${ALLOW_SYSTEM_PYTHON_FALLBACK:-0}"
ALLOW_NON_CU129="${ALLOW_NON_CU129:-0}"
SETUP_BASELINES="${SETUP_BASELINES:-1}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${REPO_DIR}/.uv_python}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${REPO_DIR}/.uv_cache}"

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

if ! command -v uv >/dev/null 2>&1; then
    echo "[ERROR] uv is not installed or not in PATH. Install via: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi

if [ -n "${PYTHONPATH:-}" ]; then
    echo "[WARN] PYTHONPATH is set (${PYTHONPATH}); isolated .venv imports may be shadowed if host site-packages are listed."
fi
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    echo "[WARN] LD_LIBRARY_PATH is set (${LD_LIBRARY_PATH}); ensure it does not conflict with torch cu129 bundled libraries."
fi
if ! command -v g++ >/dev/null 2>&1 && ! command -v c++ >/dev/null 2>&1; then
    echo "[WARN] Neither g++ nor c++ found in PATH; torch.compile (TorchInductor) requires a C++ compiler."
fi

echo "================================================================"
echo "[ActionSketch uv Environment Setup (Zero Host CUDA Modification)]"
echo "  REPO_DIR           = ${REPO_DIR}"
echo "  VENV_DIR           = ${VENV_DIR}"
echo "  UV_PYTHON_INSTALL  = ${UV_PYTHON_INSTALL_DIR}"
echo "  UV_PYTHON_VERSION  = ${UV_PYTHON_VERSION}"
echo "  INSTALL_MODELSCOPE = ${INSTALL_MODELSCOPE}"
echo "  uv version         = $(uv --version)"
if command -v nvcc >/dev/null 2>&1; then
    echo "  host nvcc          = $(nvcc --version | tail -n 1)"
fi
echo "================================================================"

rm -f "${VENV_DIR}/.actionsketch_uv_ready.json"

NEED_CREATE_VENV=0
if [ ! -x "${VENV_DIR}/bin/python" ]; then
    NEED_CREATE_VENV=1
else
    CUR_PY_MM="$("${VENV_DIR}/bin/python" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null || echo "broken")"
    CUR_PY_REAL="$(readlink -f "${VENV_DIR}/bin/python" 2>/dev/null || echo "")"
    UV_PY_ROOT_REAL="$(readlink -f "${UV_PYTHON_INSTALL_DIR}" 2>/dev/null || echo "${UV_PYTHON_INSTALL_DIR}")"
    if [ "${CUR_PY_MM}" != "3.10" ]; then
        echo "[ERROR] Existing ${VENV_DIR} uses Python ${CUR_PY_MM}, expected 3.10. Remove ${VENV_DIR} or set VENV_DIR." >&2
        exit 1
    fi
    if [ "${ALLOW_SYSTEM_PYTHON_FALLBACK}" != "1" ]; then
        case "${CUR_PY_REAL}" in
            "${UV_PY_ROOT_REAL}"/*)
                echo "[STEP] Reusing portable Python ${CUR_PY_MM} virtual environment at ${VENV_DIR} (base=${CUR_PY_REAL})"
                ;;
            *)
                echo "[WARN] Existing ${VENV_DIR}/bin/python resolves outside shared UV_PYTHON_INSTALL_DIR (${CUR_PY_REAL}); rebuilding portable .venv..."
                rm -rf "${VENV_DIR}"
                NEED_CREATE_VENV=1
                ;;
        esac
    else
        echo "[STEP] Reusing existing Python ${CUR_PY_MM} virtual environment at ${VENV_DIR}"
    fi
fi

if [ "${NEED_CREATE_VENV}" = "1" ]; then
    echo "[STEP] Creating isolated portable uv virtual environment at ${VENV_DIR} (Python ${UV_PYTHON_VERSION})..."
    if ! uv venv --clear --python "${UV_PYTHON_VERSION}" --python-preference only-managed --seed "${VENV_DIR}"; then
        if [ "${ALLOW_SYSTEM_PYTHON_FALLBACK}" = "1" ]; then
            echo "[WARN] Managed standalone Python download failed; ALLOW_SYSTEM_PYTHON_FALLBACK=1 -> falling back to managed/system Python..."
            uv venv --clear --python "${UV_PYTHON_VERSION}" --python-preference managed --seed "${VENV_DIR}"
        else
            echo "[ERROR] Failed to provision portable standalone Python ${UV_PYTHON_VERSION} under ${UV_PYTHON_INSTALL_DIR} (set ALLOW_SYSTEM_PYTHON_FALLBACK=1 only for single-container hosts)." >&2
            exit 1
        fi
    fi
fi

SYNC_ARGS=(--no-install-project --inexact --no-dev --link-mode=copy --python "${VENV_DIR}/bin/python")
if [ "${INSTALL_MODELSCOPE}" = "1" ]; then
    SYNC_ARGS+=(--extra ms)
fi

echo "[STEP] Syncing dependencies into ${VENV_DIR} via uv (host CUDA untouched)..."
(
    cd "${REPO_DIR}"
    UV_PROJECT_ENVIRONMENT="${VENV_DIR}" uv sync "${SYNC_ARGS[@]}"
)
if [ "${UV_CACHE_DIR}" = "${REPO_DIR}/.uv_cache" ] && [ -d "${UV_CACHE_DIR}" ]; then
    echo "[STEP] Cleaning repo-local uv wheel cache ${UV_CACHE_DIR} to save shared storage..."
    rm -rf "${UV_CACHE_DIR}"
fi

echo "[STEP] Running strict preflight verification inside ${VENV_DIR}..."
ACTIONSKETCH_REPO_DIR="${REPO_DIR}" "${VENV_DIR}/bin/python" -c "
import os, pathlib, sys
import torch, torchvision, transformers, diffusers, accelerate, datasets, safetensors
import pytorch_lightning
from pytorch_lightning.utilities import rank_zero_only
import pyarrow, gym, quaternion, hydra, omegaconf, networkx
import einops, jsonlines, PIL, tqdm, psutil, ninja, timm, huggingface_hub
import pandas, rich, git, cloudpickle, setuptools, zstandard
for _gfx_mod in ('pybullet', 'OpenGL', 'cv2'):
    try:
        __import__(_gfx_mod)
    except Exception as _gfx_exc:
        if os.environ.get('SETUP_ENVS', 'train').strip() != 'train':
            raise
        print(f'[WARN] Skipping optional graphics module {_gfx_mod} in train-only setup: {_gfx_exc}', flush=True)

py_mm = (sys.version_info.major, sys.version_info.minor)
if py_mm != (3, 10):
    raise RuntimeError(f'Expected Python 3.10, found {sys.version}')
t_ver = str(torch.__version__)
tv_ver = str(torchvision.__version__)
c_ver = str(torch.version.cuda or '')
if not t_ver.startswith('2.8.0'):
    raise RuntimeError(f'Expected torch==2.8.0 (cu129), found {t_ver}')
if not tv_ver.startswith('0.23.0'):
    raise RuntimeError(f'Expected torchvision==0.23.0 (cu129), found {tv_ver}')
if not c_ver:
    raise RuntimeError(f'CPU-only PyTorch installed ({t_ver}); expected CUDA wheel!')
if c_ver != '12.9' and os.environ.get('ALLOW_NON_CU129', '0') != '1':
    raise RuntimeError(f'Expected torch.version.cuda==12.9 (cu129 wheel), found {c_ver!r} (set ALLOW_NON_CU129=1 to override).')
su_major = int(str(setuptools.__version__).split('.')[0])
if su_major >= 81:
    raise RuntimeError(f'setuptools < 81 required for gym==0.25.2, found {setuptools.__version__}')
req_gpu = os.environ.get('REQUIRE_GPU_PREFLIGHT', '0') == '1'
has_cuda = bool(torch.cuda.is_available())
n_gpus = torch.cuda.device_count() if has_cuda else 0
gpu0_name = torch.cuda.get_device_name(0) if n_gpus > 0 else 'none(cpu-devbox)'
if not has_cuda:
    if req_gpu:
        raise RuntimeError('torch.cuda.is_available() is False (REQUIRE_GPU_PREFLIGHT=1)!')
    print('[WARN] torch.cuda.is_available() is False (CPU login/devbox node detected; cu129 wheel verified, GPU runtime will be checked on launch).', flush=True)
allow_non8 = os.environ.get('ALLOW_NON_8GPU', '0') == '1'
if has_cuda and (n_gpus < 8 or n_gpus % 8 != 0) and not allow_non8:
    print(f'[WARN] Detected {n_gpus} CUDA GPU(s); official H100 preset expects a multiple of 8 GPUs (8 or 16).', flush=True)
egl_found = ''
for cand in (
    os.environ.get('__EGL_VENDOR_LIBRARY_FILENAMES', ''),
    '/usr/share/glvnd/egl_vendor.d/10_nvidia.json',
    '/etc/glvnd/egl_vendor.d/10_nvidia.json',
    '/usr/local/share/glvnd/egl_vendor.d/10_nvidia.json',
    '/usr/share/glvnd/egl_vendor.d/50_mesa.json',
    '/etc/glvnd/egl_vendor.d/50_mesa.json',
    '/usr/local/share/glvnd/egl_vendor.d/50_mesa.json',
):
    if cand:
        parts = [x for x in cand.split(':') if x]
        if parts and all(pathlib.Path(x).is_file() for x in parts):
            egl_found = cand
            break
try:
    import hf_xet
    xet_ver = getattr(hf_xet, '__version__', 'installed')
except Exception:
    xet_ver = 'not-installed'
import dataclasses, tempfile
sys.path.insert(0, os.environ['ACTIONSKETCH_REPO_DIR'])
from mmadavla.models.llada import ModelConfig
from mmadavla.models.mmadavla import MMaDAVLAConfig, MMaDAVLAModelLM
local_tmp = '/tmp' if os.path.isdir('/tmp') else None
with tempfile.TemporaryDirectory(dir=local_tmp) as _td:
    _kw = {k: (v.value if hasattr(v, 'value') else v) for k, v in dataclasses.asdict(ModelConfig()).items()}
    _kw.update(
        d_model=64, n_heads=2, n_kv_heads=2, n_layers=1, mlp_hidden_size=128,
        vocab_size=128, embedding_size=128, max_sequence_length=32, rope=True,
        weight_tying=False, block_type='llama', activation_type='silu', layer_norm_type='rms',
        eos_token_id=1, pad_token_id=0, mask_token_id=2,
    )
    _cfg = MMaDAVLAConfig(**_kw)
    _m = MMaDAVLAModelLM(_cfg, init_params=True)
    _m.save_pretrained(_td)
    _m2 = MMaDAVLAModelLM.from_pretrained(_td, torch_dtype=torch.float32)
    del _m, _m2
print(
    'UV_PREFLIGHT_OK:',
    f'python={sys.version.split()[0]}',
    f'torch={t_ver}',
    f'torchvision={tv_ver}',
    f'cuda={c_ver}',
    f'gpus={n_gpus}',
    f'gpu0={gpu0_name}',
    f'transformers={transformers.__version__}',
    f'pl={pytorch_lightning.__version__}',
    f'hub={huggingface_hub.__version__}',
    f'hf_xet={xet_ver}',
    f'gym={gym.__version__}',
    f'setuptools={setuptools.__version__}',
    f'egl_vendor={egl_found or \"missing\"}',
)
"

"${VENV_DIR}/bin/python" -c "
import hashlib, json, os, pathlib, sys
repo = pathlib.Path(sys.argv[1])
venv = pathlib.Path(sys.argv[2])
ms_flag = sys.argv[3]
def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ''
stamp = {
    'python': f'{sys.version_info.major}.{sys.version_info.minor}',
    'pyproject_sha256': _sha(repo / 'pyproject.toml'),
    'uv_lock_sha256': _sha(repo / 'uv.lock'),
    'install_modelscope': ms_flag,
}
dst = venv / '.actionsketch_uv_ready.json'
tmp = venv / f'.actionsketch_uv_ready.json.tmp.{os.getpid()}'
tmp.write_text(json.dumps(stamp, sort_keys=True) + '\n', encoding='utf-8')
os.replace(tmp, dst)
" "${REPO_DIR}" "${VENV_DIR}" "${INSTALL_MODELSCOPE}"

echo "[OK] uv environment ready at ${VENV_DIR}"

if [ "${SETUP_BASELINES}" = "1" ] && [ -f "${REPO_DIR}/baselines/scripts/setup_uv.sh" ]; then
    echo "[STEP] Provisioning isolated comparison baseline environments (MimicGen-12 + RoboCasa v0.2)..."
    UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR}" REQUIRE_GPU_PREFLIGHT="${REQUIRE_GPU_PREFLIGHT}" \
        bash "${REPO_DIR}/baselines/scripts/setup_uv.sh"
    echo "[OK] Comparison baseline environments ready under ${REPO_DIR}/baselines"
fi
