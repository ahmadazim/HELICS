#!/usr/bin/env bash
set -euo pipefail
: "${HELICS_DATA_ROOT:=/path/to/HELICS/data}"
python -m helics.generate.generate \
  --checkpoint-path "${HELICS_DATA_ROOT}/checkpoints/FM/helics_eur_only_usit.pt" \
  --memmap-dir "${HELICS_DATA_ROOT}/latents/eur_only" \
  --output-dir "${HELICS_DATA_ROOT}/generated/eur_only" \
  --steps 25 --num-samples "${NUM_SAMPLES:-1000}"
