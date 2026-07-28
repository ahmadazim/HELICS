# 1000 Genomes chr22 — unconditional HELICS demo

A small, fully self-contained example that trains an **unconditional** HELICS model
on **chromosome 22** of the **1000 Genomes** EUR super-population and evaluates the
synthetic genotypes with **LD** and **MAF** fidelity benchmarks.

Everything runs from public data — the download script fetches it, and no data is
stored in the repo. It is deliberately small (a few hundred individuals, ~10k
variants, one chromosome) so the whole pipeline runs on a single GPU in well under
an hour.

## What it does

```
1000G chr22 VCF (public)
   │  scripts/00_download_prep.sh        [CPU]  download → EUR subset → ~10k common SNPs
   ▼                                             → 400 train / 100 val split → H5 caches
data/plink/EUR_1kg_chr22_{train,val}.*   400 / 100 individuals
data/h5/{train,val}/chr22/*.h5           X = [samples, variants] ∈ {0,1,2}
   │  scripts/01_train_ae.sh             [GPU]  helics.uncondEmbed.train
   ▼                                             (unconditional token autoencoder)
data/checkpoints/ae/ae_chr22.pt          latent (latent_length, latent_dim)
   │  scripts/02_encode.sh               [GPU]  helics.uncondEmbed.encode_batched_AE
   ▼
data/latents/chr22/batch00001_latents.pt (N, latent_length, latent_dim)
   │  scripts/03_train_fm.sh             [GPU]  helics.FM.train  (LARGE USiT, unconditional)
   ▼
data/checkpoints/fm/fm_large_chr22.pt    (+ *_chr22_memmap.npy)
   │  scripts/04_generate.sh             [GPU]  helics.generate.generate  (latents only)
   ▼
data/generated/generated_chr22_chr22_latents.pt
   │  scripts/05_decode.sh               [GPU/CPU]  helics.uncondEmbed.decode
   ▼
data/decoded/chr22_calls.npy             (num_samples, n_variants) ∈ {0,1,2}
   │  scripts/06_benchmark.sh            [CPU]  LD + MAF fidelity
   ▼
data/benchmark/{maf_metrics,ld_block_metrics,fidelity_summary}.tsv + fidelity_figure.png
```

## The unconditional model

HELICS's `condEmbed` autoencoder is condition-aware by construction. This demo uses
the **unconditional** token autoencoder in **`helics.uncondEmbed`** (a condition-free
`TokenAutoencoder1D`: raw genotypes {0,1,2} → token latents → 3-class logits; no LD
blocks, no PCA, no covariates). The flow model is the standard HELICS USiT trained
**without** `--conditional`. Because HELICS's unconditional `generate` emits latents
only, `helics.uncondEmbed.decode` provides the latents → genotype-calls step.

Only the **large** USiT backbone is trained (17 layers / hidden 512 / 8 heads).

## Requirements

- A Python environment with `torch`, `h5py`, `numpy`, `pandas`, `pandas_plink`
  (and `matplotlib` for the benchmark figure). The `helics` package is used from
  source via `PYTHONPATH` (set automatically in `config.sh`) — no install needed.
- `plink` (v1.9, for `--recode A` / `--blocks`) and `plink2` (for VCF import / `--freq`).
- One GPU for steps 1–5.

Set `CONDA_ENV` in `config.sh` to auto-activate a conda env, or activate your own
environment first. Set `PLINK` / `PLINK2` if they are not on your `PATH`.

## Configuration

All run parameters live in **[`config.sh`](config.sh)** — cohort/split sizes, variant
selection, AE hyperparameters, the LARGE FM hyperparameters, generation, and
benchmark settings. Edit that file (or override any variable from the environment).
The step scripts read only from it; nothing is hard-coded.

## Running

```bash
cd examples/1kg_chr22_demo

# whole pipeline on the current machine (steps 1-5 need a GPU):
bash run_all.sh

# or step by step (e.g. submit the GPU steps through your scheduler):
bash scripts/00_download_prep.sh      # CPU
bash scripts/01_train_ae.sh           # GPU
bash scripts/02_encode.sh             # GPU
bash scripts/03_train_fm.sh           # GPU
bash scripts/04_generate.sh           # GPU
bash scripts/05_decode.sh             # GPU/CPU
bash scripts/06_benchmark.sh          # CPU
```

On a SLURM cluster, wrap each GPU step with your site's submission (e.g.
`scripts/slurm_template.sh` at the repo root), or `sbatch` a script that calls the
step. Chain them with `--dependency=afterok:<jobid>`.

## Fidelity benchmarks (LD + MAF)

`scripts/benchmark_ld_maf.py` compares the synthetic calls against the real training
panel (identical variant order, so no harmonization is needed):

- **MAF** — `r² = Pearson(freq_synth, freq_real)²` and `MAE = mean|Δ freq|`, over
  subsets {all, MAF<0.2, MAF<0.05}.
- **LD** — per-block Frobenius of the genotype-dosage correlation-matrix difference,
  normalized by block size, over consecutive SNP windows (`BENCH_LD_WINDOW_SNPS`,
  default 50). A real `plink --blocks` `.blocks.det` can be supplied instead via
  `--blocks-det`.

Outputs: `data/benchmark/maf_metrics.tsv`, `ld_block_metrics.tsv`,
`fidelity_summary.tsv`, and `fidelity_figure.png`.

## Notes / knobs

- **Tiny cohort by design.** With ~400 training individuals, common-variant MAF is
  reproduced well; rare-variant MAF and fine LD are the expected casualties. Scale up
  (`N_TRAIN`, model size, `FM_NUM_EPOCHS`) for higher fidelity.
- **FM is epoch-based** and checkpoints every epoch. Total optimizer steps ≈
  `FM_NUM_EPOCHS × (N_TRAIN // (FM_BATCH_SIZE × NPROC_PER_NODE))`. The defaults
  (batch 8, 200 epochs, 1 GPU) give ~10,000 steps.
- **Latent normalization is disabled** during FM training so generated latents stay
  in raw AE space; the decode step relies on this.
- All downloaded/generated data lives under `data/` and is git-ignored.
