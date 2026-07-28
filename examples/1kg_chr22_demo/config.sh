#!/usr/bin/env bash
# =============================================================================
# 1KG chr22 unconditional HELICS demo -- single run-parameter config.
# Every step script sources this file. Edit values here; do not hard-code
# parameters in the step scripts. Override any value from the environment, e.g.
#   FM_NUM_EPOCHS=2000 bash scripts/03_train_fm.sh
# =============================================================================

# ---- Repo / environment -----------------------------------------------------
# Resolve the HELICS repo root from this file's location (examples/1kg_chr22_demo/).
: "${HELICS_REPO:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
: "${DEMO_ROOT:=${HELICS_REPO}/examples/1kg_chr22_demo}"
: "${DATA_ROOT:=${DEMO_ROOT}/data}"          # all generated data/outputs live here (safe to delete)
: "${LOG_DIR:=${DATA_ROOT}/logs}"

# Python environment with: torch, h5py, numpy, pandas, pandas_plink. The `helics`
# package is used from source via PYTHONPATH (no install needed). Set CONDA_ENV to
# a conda env name to auto-activate it, or leave it and activate your own env first
# (scripts/_common.sh only activates when conda is available).
: "${CONDA_ENV:=helics}"
export PYTHONPATH="${HELICS_REPO}/src:${PYTHONPATH:-}"

# External tools (edit to your paths). plink = v1.9 (for --recode A / --blocks),
# plink2 = v2 (for VCF import / --freq).
: "${PLINK:=plink}"
: "${PLINK2:=plink2}"

# ---- Data / cohort ----------------------------------------------------------
: "${CHR:=22}"
: "${N_TRAIN:=400}"                          # EUR train individuals
: "${N_VAL:=100}"                            # EUR validation individuals (400+100=500 of the 503 EUR)
: "${SPLIT_SEED:=42}"

# 1000 Genomes phase3 (GRCh37) chr22 genotypes + the sample panel.
: "${KG_VCF_URL:=https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz}"
: "${KG_PANEL_URL:=https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.panel}"
: "${SUPERPOP:=EUR}"                         # 1KG super-population to keep (503 samples)

# Variant selection (self-contained: derived from 1KG only). Keep biallelic SNPs
# with MAF>=VAR_MAF, then thin evenly to ~VAR_TARGET variants (AE input length).
: "${VAR_MAF:=0.01}"
: "${VAR_TARGET:=10000}"

# ---- Autoencoder (helics.uncondEmbed, UNCONDITIONAL) ------------------------
: "${AE_LATENT_LENGTH:=64}"                  # tokens per sample (power of two)
: "${AE_LATENT_DIM:=256}"                    # channels per token
: "${AE_EMBED_DIM:=16}"
: "${AE_MAX_C:=5}"
: "${AE_EPOCHS:=500}"
: "${AE_BATCH_SIZE:=128}"
: "${AE_LR:=2e-4}"
: "${AE_MAF_LAMBDA:=1e-3}"
: "${AE_LD_LAMBDA:=1e-3}"
: "${AE_LD_WINDOW:=128}"
: "${AE_TV_LAMBDA:=2e-2}"
: "${AE_ROBUST_LAMBDA:=100.0}"
: "${AE_STABLE_LAMBDA:=3e-1}"
: "${AE_STAGE2_START_FRAC:=0.7}"
: "${AE_PLATEAU_MSE_THRESHOLD:=0}"           # 0 => never early-stop (run the full AE_EPOCHS)

# ---- Flow-matching model (helics.FM, USiT, LARGE only) ----------------------
# LARGE backbone (matches the scaling_chr22 "large": 17 layers / hidden 512 / 8 heads).
: "${FM_NUM_LAYERS:=17}"
: "${FM_HIDDEN_DIM:=512}"
: "${FM_NUM_HEADS:=8}"
: "${FM_MLP_RATIO:=4}"
# HELICS FM is EPOCH-based and saves a checkpoint EVERY epoch, so keep the epoch
# count modest with a small batch. total steps = NUM_EPOCHS * (N_TRAIN // (BATCH*NPROC)).
# 400 train @ batch 8, 1 GPU -> 50 steps/epoch; 200 epochs => ~10,000 steps.
: "${FM_BATCH_SIZE:=8}"                       # per-GPU (torch.distributed.run)
: "${FM_NUM_EPOCHS:=200}"
: "${FM_LR:=1e-5}"
: "${FM_EMA_DECAY:=0.999}"
: "${FM_SEED:=314159}"
: "${NPROC_PER_NODE:=1}"                     # GPUs for torch.distributed.run

# ---- Generation -------------------------------------------------------------
: "${GEN_NUM_SAMPLES:=1000}"
: "${GEN_STEPS:=25}"
: "${GEN_SOLVER:=dpm}"
: "${GEN_SEED:=314159}"

# ---- Benchmark (LD + MAF) ---------------------------------------------------
: "${BENCH_LD_WINDOW_SNPS:=50}"              # LD blocks = consecutive windows of this many SNPs
: "${BENCH_LD_MIN_SNPS_PER_BLOCK:=5}"        # need >= this many present to score a block

# ---- Derived paths (do not edit) --------------------------------------------
RAW_DIR="${DATA_ROOT}/raw"
PLINK_DIR="${DATA_ROOT}/plink"
H5_TRAIN="${DATA_ROOT}/h5/train"
H5_VAL="${DATA_ROOT}/h5/val"
LATENTS_DIR="${DATA_ROOT}/latents"           # <>/chr${CHR}/batch*_latents.pt (FM input)
AE_CKPT="${DATA_ROOT}/checkpoints/ae/ae_chr${CHR}.pt"
FM_DIR="${DATA_ROOT}/checkpoints/fm"
FM_CKPT="${FM_DIR}/fm_large_chr${CHR}.pt"
GEN_DIR="${DATA_ROOT}/generated"
DECODE_DIR="${DATA_ROOT}/decoded"
BENCH_DIR="${DATA_ROOT}/benchmark"
TRAIN_BFILE="${PLINK_DIR}/EUR_1kg_chr${CHR}_train"
VAL_BFILE="${PLINK_DIR}/EUR_1kg_chr${CHR}_val"
