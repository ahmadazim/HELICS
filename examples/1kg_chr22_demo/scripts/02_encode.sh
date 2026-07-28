#!/usr/bin/env bash
# Step 2 (GPU): encode the 400 training individuals through the trained AE into
# per-chromosome token latents (helics.uncondEmbed.encode_batched_AE).
# Output: ${LATENTS_DIR}/chr${CHR}/batch00001_latents.pt  of shape (N, latent_length, latent_dim)
source "$(dirname "$0")/_common.sh"
export PATH="$(dirname "${PLINK}"):${PATH}"   # encoder builds an H5 cache via `plink --recode A`

python -u -m helics.uncondEmbed.encode_batched_AE \
    --bfile "${TRAIN_BFILE}.bed" \
    --bim   "${TRAIN_BFILE}.bim" \
    --fam   "${TRAIN_BFILE}.fam" \
    --chromosomes "${CHR}" \
    --batch-size 12000 \
    --models-dir "$(dirname "${AE_CKPT}")" \
    --model-pattern "ae_chr{chr}.pt" \
    --latents-out-root "${LATENTS_DIR}" \
    --h5-out-root "${DATA_ROOT}/enc_h5_cache" \
    --encode-batch-size 256

echo "[02] latents: ${LATENTS_DIR}/chr${CHR}/"
