#!/usr/bin/env bash
# Step 1 (GPU): train the single UNCONDITIONAL chr22 token autoencoder
# (helics.uncondEmbed.train) on the 400 EUR training individuals; validate on 100.
source "$(dirname "$0")/_common.sh"
mkdir -p "$(dirname "${AE_CKPT}")"

python -u -m helics.uncondEmbed.train \
    --h5-dir     "${H5_TRAIN}" \
    --val-h5-dir "${H5_VAL}" \
    --chromosome "${CHR}" \
    --latent-length "${AE_LATENT_LENGTH}" \
    --latent-dim    "${AE_LATENT_DIM}" \
    --embed-dim     "${AE_EMBED_DIM}" \
    --max-c         "${AE_MAX_C}" \
    --epochs        "${AE_EPOCHS}" \
    --batch-size    "${AE_BATCH_SIZE}" \
    --lr            "${AE_LR}" \
    --weight-decay 0.0 --grad-clip 1.0 \
    --maf-lambda    "${AE_MAF_LAMBDA}" \
    --ld-lambda     "${AE_LD_LAMBDA}" \
    --ld-window     "${AE_LD_WINDOW}" \
    --tv-lambda     "${AE_TV_LAMBDA}" \
    --robust-lambda "${AE_ROBUST_LAMBDA}" \
    --stable-lambda "${AE_STABLE_LAMBDA}" \
    --stage2-start-frac "${AE_STAGE2_START_FRAC}" \
    --plateau-mse-threshold "${AE_PLATEAU_MSE_THRESHOLD}" \
    --device cuda \
    --save-path "${AE_CKPT}"

echo "[01] AE checkpoint: ${AE_CKPT}"
