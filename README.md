# HELICS

HELICS (**H**igh-fidelity g**E**neration via **L**atent **I**nterpolant **C**onditional **S**ynthesis) is a phasing-free latent flow matching framework for genome-wide SNP-level generation from biobank-scale genotype data. It tokenizes chromosomes with convolutional autoencoders and trains a USiT transformer flow model over the concatenated multi-chromosome latent representation.

Individual-level genotype data are central to genetic discovery, disease-risk modeling, and therapeutic development, but many settings remain data-limited, including underrepresented ancestries, rare or imbalanced disease cohorts, and restricted-access biobanks. HELICS supports conditional synthetic genome generation for privacy-aware benchmarking, simulation, and data augmentation while modeling ultra-high-dimensional, correlated SNP distributions through compact continuous latent tokens.

## Highlights

- Phasing-free genome-wide SNP generation.
- Chromosome token autoencoders compress more than 600K SNPs into 4,096 latent tokens.
- USiT flow matching backbone over concatenated multi-chromosome latents.
- Conditional synthesis through condition tokens and adaLN-Zero modulation.
- Cohort-specific unconditional FM training, including EUR-only workflows.
- Post-generation conversion to PLINK and optional PCA/Procrustes alignment.

## Installation

```bash
cd /path/to/HELICS
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Install the PyTorch build matching your CUDA runtime before installing HELICS on GPU systems.

## Data Layout

HELICS includes no genotype data. Use the ignored `data/` tree or symlinks with this shape:

```text
data/
  h5/{train,val}/chr*/batch*.h5
  conditions/{train_conditions.npy,val_conditions.npy,generation_conditions.csv}
  latents/{conditional,eur_only}/
  checkpoints/{ae,FM}/
  generated/
  postgen/
```

See `docs/data_layout.md` for file-format details.

## Model Configuration

The reference HELICS FM setup uses 4 NVIDIA H200 GPUs, latent shape `(4096, 256)`, USiT hidden width 1152, 29 transformer layers, 16 attention heads, MLP ratio 4, dropout 0.0, AdamW with betas `(0.9, 0.99)`, warmup plus cosine decay, peak learning rate `1e-5`, weight decay `1e-5`, global batch size 32, gradient clipping 1.0, EMA decay 0.999, and DPM-Solver++ sampling with 25 steps. Conditional runs use condition tokens with adaLN-Zero and CFG dropout 0.2.

The reference autoencoder setup uses AdamW with betas `(0.9, 0.99)`, learning rate `2e-4`, batch size 128, 50 epochs, embedding dimension 8, latent token dimension 256, genome-wide token budget 4096, condition MLP hidden dimension 256, LD window 128, final-quarter latent regularization, and the penalties listed in `configs/examples/autoencoder.example.json`.

## Conditional Workflow

```bash
python -m helics.condEmbed.train \
  --h5-dir data/h5/train \
  --val-h5-dir data/h5/val \
  --cond-path data/conditions/train_conditions.npy \
  --val-cond-path data/conditions/val_conditions.npy \
  --chromosome 1 \
  --latent-length 128 \
  --latent-dim 256 \
  --cond-hidden 256 \
  --align-lambda 0.01 \
  --save-path data/checkpoints/ae/ae_chr1.pt

python -m torch.distributed.run --nproc_per_node 4 -m helics.condFM.train \
  --model-output-path data/checkpoints/FM/helics_conditional_usit.pt \
  --train-embed-dataset-path data/latents/conditional \
  --conditional \
  --condition-file data/latents/conditional/conditions.npy \
  --model-type usit \
  --sit-use-udit \
  --sit-hidden-dim 1152 \
  --sit-num-layers 29 \
  --sit-num-heads 16 \
  --batch-size 8 \
  --lr 1e-5 \
  --weight-decay 1e-5 \
  --ema-decay 0.999 \
  --cfg-drop-prob 0.2

python -m helics.generate.generate_cond \
  --main-checkpoint-path data/checkpoints/FM/helics_conditional_usit.pt \
  --condition-csv data/conditions/generation_conditions.csv \
  --memmap-dir data/latents/conditional \
  --ae-models-dir data/checkpoints/ae \
  --output-dir data/generated/conditional \
  --main-steps 25 \
  --guidance-scale 1.0
```

## EUR-Only Workflow

Use the same autoencoder stack on a EUR-only training subset, encode latents to `data/latents/eur_only`, then train the unconditional FM model:

```bash
python -m torch.distributed.run --nproc_per_node 4 -m helics.FM.train \
  --model-output-path data/checkpoints/FM/helics_eur_only_usit.pt \
  --train-embed-dataset-path data/latents/eur_only \
  --model-type usit \
  --sit-use-udit \
  --sit-hidden-dim 1152 \
  --sit-num-layers 29 \
  --sit-num-heads 16 \
  --batch-size 8 \
  --lr 1e-5 \
  --weight-decay 1e-5 \
  --ema-decay 0.999

python -m helics.generate.generate \
  --checkpoint-path data/checkpoints/FM/helics_eur_only_usit.pt \
  --memmap-dir data/latents/eur_only \
  --output-dir data/generated/eur_only \
  --steps 25
```

## Post Generation

```bash
python -m helics.postGen.writePlink \
  --pt-dir data/generated/conditional \
  --bim /path/to/reference.bim \
  --covar-csv /path/to/generated_covariates.csv \
  --out-prefix data/postgen/generated
```

## Repository Scope

This repository keeps the current HELICS autoencoder, USiT FM, generation, and PLINK/PCA post-processing paths while leaving legacy baselines, auxiliary sampling experiments, old notebooks, and deprecated autoencoder folders out of scope.
