#!/usr/bin/env bash
# Shared preamble sourced by every step script: load config, set threading/MKL
# env, and activate the Python environment if a conda env is configured.
# NOTE: do not use `set -u` here -- conda activation hooks reference unset vars.
set -eo pipefail

_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../config.sh
source "${_HERE}/../config.sh"

export MKL_INTERFACE_LAYER=GNU,LP64
export MKL_THREADING_LAYER=GNU
export MKL_DYNAMIC=TRUE
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

if [ -n "${CONDA_ENV:-}" ] && command -v conda >/dev/null 2>&1; then
    # Portable conda init (no hard-coded install path).
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV}"
fi

mkdir -p "${LOG_DIR}"
