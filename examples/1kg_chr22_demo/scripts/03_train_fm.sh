#!/usr/bin/env bash
# Step 3 (GPU): train the LARGE unconditional USiT flow-matching model on the
# chr22 AE latents (helics.FM.train, which omits --conditional -> unconditional).
# Latent normalization is disabled so generated latents stay in raw AE space
# (required for the decode step). Builds ${FM_DIR}/<stem>_chr${CHR}_memmap.npy.
source "$(dirname "$0")/_common.sh"
mkdir -p "${FM_DIR}"

python -u -m torch.distributed.run --nproc_per_node "${NPROC_PER_NODE}" -m helics.FM.train \
    --model-output-path "${FM_CKPT}" \
    --train-embed-dataset-path "${LATENTS_DIR}" \
    --model-type usit \
    --sit-num-layers "${FM_NUM_LAYERS}" \
    --sit-hidden-dim "${FM_HIDDEN_DIM}" \
    --sit-num-heads  "${FM_NUM_HEADS}" \
    --sit-mlp-ratio  "${FM_MLP_RATIO}" \
    --sit-qkv-bias \
    --batch-size "${FM_BATCH_SIZE}" \
    --num-epochs "${FM_NUM_EPOCHS}" \
    --lr "${FM_LR}" \
    --ema-decay "${FM_EMA_DECAY}" \
    --weight-decay 1e-5 \
    --flow-disable-latent-normalization \
    --seed "${FM_SEED}"

echo "[03] FM checkpoint: ${FM_CKPT}"
