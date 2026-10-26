#!/usr/bin/env bash
set -euo pipefail
: "${HELICS_DATA_ROOT:=/path/to/HELICS/data}"
: "${NPROC_PER_NODE:=4}"
python -m torch.distributed.run --nproc_per_node "${NPROC_PER_NODE}" -m helics.FM.train \
  --model-output-path "${HELICS_DATA_ROOT}/checkpoints/FM/helics_eur_only_usit.pt" \
  --train-embed-dataset-path "${HELICS_DATA_ROOT}/latents/eur_only" \
  --model-type usit --sit-use-udit --sit-hidden-dim 1152 --sit-num-layers 29 --sit-num-heads 16 \
  --batch-size 8 --lr 1e-5 --weight-decay 1e-5 --ema-decay 0.999 \
  --flow-disable-latent-normalization
