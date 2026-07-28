#!/usr/bin/env bash
# Run the full unconditional chr22 demo end to end on the current machine.
# Steps 1-5 require a GPU. On a cluster, submit each scripts/0N_*.sh via your
# scheduler instead (see README). Edit all run parameters in config.sh.
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

bash "${HERE}/scripts/00_download_prep.sh"   # CPU: download + prep + H5 caches
bash "${HERE}/scripts/01_train_ae.sh"        # GPU: unconditional token AE
bash "${HERE}/scripts/02_encode.sh"          # GPU: genotypes -> latents
bash "${HERE}/scripts/03_train_fm.sh"        # GPU: LARGE USiT flow matching
bash "${HERE}/scripts/04_generate.sh"        # GPU: sample synthetic latents
bash "${HERE}/scripts/05_decode.sh"          # GPU/CPU: latents -> genotype calls
bash "${HERE}/scripts/06_benchmark.sh"       # CPU: LD + MAF fidelity

echo "Demo complete. See data/benchmark/ for fidelity metrics + figure."
