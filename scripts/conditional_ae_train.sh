#!/usr/bin/env bash
set -euo pipefail
: "${HELICS_DATA_ROOT:=/path/to/HELICS/data}"
CHR="${1:-1}"
python -m helics.condEmbed.train \
  --h5-dir "${HELICS_DATA_ROOT}/h5/train" \
  --val-h5-dir "${HELICS_DATA_ROOT}/h5/val" \
  --cond-path "${HELICS_DATA_ROOT}/conditions/train_conditions.npy" \
  --val-cond-path "${HELICS_DATA_ROOT}/conditions/val_conditions.npy" \
  --chromosome "${CHR}" \
  --latent-length 128 \
  --latent-dim 256 \
  --cond-hidden 256 \
  --align-lambda 0.01 \
  --save-path "${HELICS_DATA_ROOT}/checkpoints/ae/ae_chr${CHR}.pt"
