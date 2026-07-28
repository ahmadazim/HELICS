#!/usr/bin/env bash
# Step 0 (CPU): download 1000 Genomes chr22, subset to the EUR super-population,
# select ~VAR_TARGET common biallelic SNPs, split into train/val, and build the
# H5 genotype caches the autoencoder trains on. No data is committed to the repo.
source "$(dirname "$0")/_common.sh"

mkdir -p "${RAW_DIR}" "${PLINK_DIR}"
vcf="${RAW_DIR}/$(basename "${KG_VCF_URL}")"
panel="${RAW_DIR}/$(basename "${KG_PANEL_URL}")"

echo "[00] downloading 1000G chr${CHR} genotypes + sample panel ..."
wget -q -c -O "${vcf}"   "${KG_VCF_URL}"
wget -q -c -O "${vcf}.tbi" "${KG_VCF_URL}.tbi" || true
wget -q -c -O "${panel}" "${KG_PANEL_URL}"

echo "[00] EUR keep list (super-population = ${SUPERPOP}) ..."
awk -v sp="${SUPERPOP}" 'NR>1 && $3==sp {print $1, $1}' "${panel}" > "${PLINK_DIR}/${SUPERPOP}.keep"
echo "     EUR samples: $(wc -l < "${PLINK_DIR}/${SUPERPOP}.keep")"

echo "[00] VCF -> PLINK (biallelic SNPs, chr:pos IDs, dedup) ..."
"${PLINK2}" --vcf "${vcf}" --double-id --snps-only just-acgt --max-alleles 2 \
    --rm-dup force-first --set-all-var-ids @:# --new-id-max-allele-len 1000 missing \
    --make-bed --out "${PLINK_DIR}/1kg_chr${CHR}_raw" --threads 8

echo "[00] select EUR common SNPs (MAF>=${VAR_MAF}) then thin to ~${VAR_TARGET} ..."
"${PLINK2}" --bfile "${PLINK_DIR}/1kg_chr${CHR}_raw" --keep "${PLINK_DIR}/${SUPERPOP}.keep" \
    --maf "${VAR_MAF}" --make-bed --out "${PLINK_DIR}/EUR_1kg_chr${CHR}_maf" --threads 8
"${PLINK2}" --bfile "${PLINK_DIR}/EUR_1kg_chr${CHR}_maf" --thin-count "${VAR_TARGET}" --seed "${SPLIT_SEED}" \
    --make-bed --out "${PLINK_DIR}/EUR_1kg_chr${CHR}" --threads 8
echo "     final panel: $(wc -l < "${PLINK_DIR}/EUR_1kg_chr${CHR}.bim") variants x $(wc -l < "${PLINK_DIR}/EUR_1kg_chr${CHR}.fam") samples"

echo "[00] split into ${N_TRAIN} train / ${N_VAL} val (seed=${SPLIT_SEED}) ..."
python - "$PLINK_DIR/EUR_1kg_chr${CHR}.fam" "$N_TRAIN" "$N_VAL" "$SPLIT_SEED" "$PLINK_DIR" <<'PY'
import random, sys
fam, n_train, n_val, seed, pl = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
ids = [ln.split()[:2] for ln in open(fam)]
random.Random(seed).shuffle(ids)
val, train = ids[:n_val], ids[n_val:n_val + n_train]
open(f"{pl}/val.keep",   "w").write("".join(f"{a} {b}\n" for a, b in val))
open(f"{pl}/train.keep", "w").write("".join(f"{a} {b}\n" for a, b in train))
print(f"     train={len(train)} val={len(val)}")
PY
"${PLINK2}" --bfile "${PLINK_DIR}/EUR_1kg_chr${CHR}" --keep "${PLINK_DIR}/train.keep" --make-bed --out "${TRAIN_BFILE}" --threads 8
"${PLINK2}" --bfile "${PLINK_DIR}/EUR_1kg_chr${CHR}" --keep "${PLINK_DIR}/val.keep"   --make-bed --out "${VAL_BFILE}"   --threads 8

echo "[00] build H5 genotype caches for the AE (train + val) ..."
export PATH="$(dirname "${PLINK}"):${PATH}"   # helics.condEmbed.prepare_vae_data calls `plink`
python -m helics.condEmbed.prepare_vae_data --bfile "${TRAIN_BFILE}" --bim "${TRAIN_BFILE}.bim" \
    --fam "${TRAIN_BFILE}.fam" --out-dir "${H5_TRAIN}" --chromosomes "${CHR}" --batch-size 12000
python -m helics.condEmbed.prepare_vae_data --bfile "${VAL_BFILE}" --bim "${VAL_BFILE}.bim" \
    --fam "${VAL_BFILE}.fam" --out-dir "${H5_VAL}" --chromosomes "${CHR}" --batch-size 12000

echo "[00] DONE. train/val PLINK + H5 caches ready under ${DATA_ROOT}"
