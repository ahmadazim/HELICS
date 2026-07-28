#!/usr/bin/env bash
# Step 6 (CPU): LD + MAF fidelity of synthetic vs real (training) genotypes.
# LD is measured over consecutive SNP windows (robust + self-contained); MAF as
# r2/MAE of allele frequency. See benchmark_ld_maf.py.
source "$(dirname "$0")/_common.sh"
mkdir -p "${BENCH_DIR}"

echo "[06] computing LD + MAF fidelity ..."
python "$(dirname "$0")/benchmark_ld_maf.py" \
    --real-h5 "${H5_TRAIN}/chr${CHR}/batch00001.h5" \
    --synth-calls "${DECODE_DIR}/chr${CHR}_calls.npy" \
    --bim "${TRAIN_BFILE}.bim" \
    --window-snps "${BENCH_LD_WINDOW_SNPS}" \
    --min-snps-per-block "${BENCH_LD_MIN_SNPS_PER_BLOCK}" \
    --out-dir "${BENCH_DIR}"

echo "[06] benchmark outputs in: ${BENCH_DIR}"
