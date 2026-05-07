#!/usr/bin/env bash
set -euo pipefail

: "${HELICS_DATA_ROOT:=/path/to/HELICS/data}"
: "${HELICS_REFERENCE_BIM:=/path/to/reference.bim}"
: "${HELICS_GENERATED_COVAR:=/path/to/generated_covariates.csv}"

python -m helics.postGen.writePlink \
  --pt-dir "${HELICS_GENERATED_DIR:-${HELICS_DATA_ROOT}/generated/conditional}" \
  --bim "${HELICS_REFERENCE_BIM}" \
  --covar-csv "${HELICS_GENERATED_COVAR}" \
  --out-prefix "${HELICS_DATA_ROOT}/postgen/generated"
