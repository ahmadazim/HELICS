#!/usr/bin/env bash
set -euo pipefail
: "${HELICS_DATA_ROOT:=/path/to/HELICS/data}"
python -m helics.generate.generate_cond \
  --main-checkpoint-path "${HELICS_DATA_ROOT}/checkpoints/FM/helics_conditional_usit.pt" \
  --condition-csv "${HELICS_DATA_ROOT}/conditions/generation_conditions.csv" \
  --memmap-dir "${HELICS_DATA_ROOT}/latents/conditional" \
  --ae-models-dir "${HELICS_DATA_ROOT}/checkpoints/ae" \
  --output-dir "${HELICS_DATA_ROOT}/generated/conditional" \
  --main-steps 25 --guidance-scale 1.0
