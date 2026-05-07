#!/usr/bin/env bash
set -euo pipefail

TRAIN_PREFIX="${TRAIN_PREFIX:-/path/to/reference_train}"
SYNTHETIC_PREFIX="${SYNTHETIC_PREFIX:-/path/to/helics_synthetic}"
VALIDATION_PREFIX="${VALIDATION_PREFIX:-/path/to/reference_validation}"
OUT_DIR="${OUT_DIR:-/path/to/benchmark_outputs/privacy}"
THREADS="${THREADS:-16}"

python "$(dirname "$0")/benchmark_suite/run_privacy_metrics.py"   --train "${TRAIN_PREFIX}"   --synthetic "${SYNTHETIC_PREFIX}"   --validation "${VALIDATION_PREFIX}"   --out-dir "${OUT_DIR}"   --threads "${THREADS}"   --plink "${PLINK:-plink}"   --plink2 "${PLINK2:-plink2}"
