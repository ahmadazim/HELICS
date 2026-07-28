#!/usr/bin/env bash
# Step 5 (GPU/CPU): decode synthetic latents back to {0,1,2} genotype calls
# through the unconditional AE (helics.uncondEmbed.decode).
# Output: ${DECODE_DIR}/chr${CHR}_calls.npy  of shape (num_samples, n_variants), int8.
source "$(dirname "$0")/_common.sh"
mkdir -p "${DECODE_DIR}"

python -u -m helics.uncondEmbed.decode \
    --latents "${GEN_DIR}/generated_chr${CHR}_chr${CHR}_latents.pt" \
    --ae-checkpoint "${AE_CKPT}" \
    --chromosome "${CHR}" \
    --output-dir "${DECODE_DIR}" \
    --device cuda

echo "[05] decoded calls: ${DECODE_DIR}/chr${CHR}_calls.npy"
