#!/usr/bin/env bash
set -euo pipefail

python "$(dirname "$0")/three_way_harmonize.py"   --prefixes /path/to/helics_synthetic /path/to/reference_a /path/to/reference_b   --names synthetic reference_a reference_b   --builds hg38 hg38 hg38   --target-build hg38   --outdir /path/to/benchmark_outputs/three_way_harmonized   --threads "${THREADS:-16}"   --plink2 "${PLINK2:-plink2}"   --crossmap "${CROSSMAP:-CrossMap}"
