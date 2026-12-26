#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SETUP_ENVS="${SETUP_ENVS:-train}"
exec bash "${SCRIPT_DIR}/setup_uv.sh" "$@"
