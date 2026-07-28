#!/usr/bin/env bash
# Step 4 (GPU): sample synthetic latents from the trained FM model
# (helics.generate.generate -- latents only, no decoding).
# Output: ${GEN_DIR}/generated_chr${CHR}_chr${CHR}_latents.pt  (N, latent_length, latent_dim)
source "$(dirname "$0")/_common.sh"
mkdir -p "${GEN_DIR}"

python -u -m helics.generate.generate \
    --checkpoint-path "${FM_CKPT}" \
    --memmap-dir "${FM_DIR}" \
    --output-dir "${GEN_DIR}" \
    --output-prefix "generated_chr${CHR}" \
    --num-samples "${GEN_NUM_SAMPLES}" \
    --steps "${GEN_STEPS}" \
    --solver "${GEN_SOLVER}" \
    --seed "${GEN_SEED}"

echo "[04] generated latents in: ${GEN_DIR}"
