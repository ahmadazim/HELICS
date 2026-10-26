# HELICS

HELICS (**H**igh-fidelity g**E**neration via **L**atent **I**nterpolant **C**onditional **S**ynthesis) generates synthetic genome-wide SNP genotypes. Per-chromosome token autoencoders compress genotypes into latent tokens. A U-shaped SiT (scalable interpolant transformer, "USiT") trained with flow matching then generates new latents, optionally conditioned on covariates. The generated latents are decoded back to {0,1,2} genotype calls and written as PLINK files.

This repository accompanies the NeurIPS 2026 paper *HELICS: Biobank-scale Conditional Synthetic Genome Generation via Latent Flow Matching* (see [Citation](#citation)).

## Installation

```bash
git clone https://github.com/ahmadazim/HELICS.git
cd HELICS
python -m venv .venv
source .venv/bin/activate
pip install -e .                 # core package
pip install -e ".[benchmark]"    # also installs bed-reader and matplotlib for benchmarks and the demo figure
```

`pip install -r requirements.txt` installs the full environment instead. On GPU machines, install the PyTorch build that matches your CUDA version first.

External tools:

- PLINK 1.9, available as `plink` on your `PATH`. Data preparation and encoding call it.
- PLINK 2, used by the demo's data preparation.
- KING, bcftools and CrossMap, needed only for the full benchmark suite.

## Quickstart: 1000 Genomes chr22 demo

[`examples/1kg_chr22_demo`](examples/1kg_chr22_demo/) runs the full unconditional pipeline on public data. It:

1. downloads 1000 Genomes chromosome 22 and keeps the EUR super-population (400 training and 100 validation individuals, about 10k common SNPs);
2. trains the autoencoder and the flow-matching model;
3. generates synthetic genotypes;
4. compares them with the real training data on allele frequency (MAF) and linkage disequilibrium (LD).

It is small enough to run on a single GPU.

```bash
cd examples/1kg_chr22_demo
bash run_all.sh
```

All settings live in [`config.sh`](examples/1kg_chr22_demo/config.sh). The [demo README](examples/1kg_chr22_demo/README.md) covers running each step separately and the outputs.

## UK Biobank data

The models in the paper were trained on UK Biobank genotypes. UK Biobank data are available only to registered researchers with an approved access application, and the access agreement does not allow individual-level data to be redistributed. This repository therefore contains no UK Biobank data.

To reproduce the UK Biobank experiments, apply for access through [UK Biobank](https://www.ukbiobank.ac.uk/) and run the pipelines below on your approved copy. The 1000 Genomes demo uses the same code on public data, so you can run the pipeline end to end without UK Biobank access.

## Pipelines

HELICS has two pipelines. Both use the same data preparation step and the same USiT flow model.

- **Conditional HELICS** generates genotypes for chosen covariate values, which you supply as a CSV at generation time.
- **Unconditional HELICS** learns the genotype distribution of a single cohort without covariates, for example a EUR-only model. This is the pipeline the demo runs.

| Step | Conditional | Unconditional |
|---|---|---|
| Train one autoencoder per chromosome | `helics.condEmbed.train` | `helics.uncondEmbed.train` |
| Encode training genotypes to latents | `helics.condEmbed.encode_batched_AE` | `helics.uncondEmbed.encode_batched_AE` |
| Train the flow-matching model | `helics.condFM.train --conditional` | `helics.FM.train --flow-disable-latent-normalization` |
| Generate | `helics.generate.generate_cond` (outputs genotype calls) | `helics.generate.generate` (outputs latents), then `helics.uncondEmbed.decode` (outputs genotype calls) |
| Write PLINK files | `helics.postGen.writePlink` | `helics.postGen.writePlink` |

Run each step as `python -m <module>`; `--help` lists its options. Train the flow models through `python -m torch.distributed.run`.

Unconditional flow models must be trained with `--flow-disable-latent-normalization`. `helics.generate.generate` returns latents in the space the model was trained in, and `helics.uncondEmbed.decode` expects raw autoencoder latents.

[`docs/workflow.md`](docs/workflow.md) walks through each step. [`scripts/`](scripts/) has shell templates for the main steps.

## Data preparation

HELICS reads genotypes from PLINK 1 binary filesets (`.bed/.bim/.fam`).

**1. Quality control and variant selection.** Do these before running HELICS: filter samples and variants, and split training and validation individuals into separate filesets. Missing genotype calls are stored as 0, so impute or remove them first. Genotypes are counts of the PLINK A1 allele, as produced by `plink --recode A`.

**2. Build the H5 genotype caches.** Both pipelines use this step:

```bash
python -m helics.condEmbed.prepare_vae_data \
  --bfile data/plink/train --bim data/plink/train.bim --fam data/plink/train.fam \
  --out-dir data/h5/train --chromosomes all \
  --cond-csv data/conditions/train_covariates.csv   # conditional pipeline only
```

Run it again for the validation fileset. The output for each chromosome is:

- `<out-dir>/chr{c}/batch{NNNNN}.h5`, containing `X` (samples × variants, int8 in {0,1,2}), `iid`, `bp` and `snp_ids`;
- a `manifest.json`.

Keep the BIM file. `helics.postGen.writePlink` needs it later to label the generated variants.

**3. Conditions (conditional pipeline only).** Provide a CSV with one row per sample, in the same order as the FAM file. Columns named `fid` or `iid` (upper or lower case) are dropped, and all remaining columns must be numeric.

With `--cond-csv`, `prepare_vae_data` also:

- stores the matrix in each H5 file under the `cond` key;
- writes `conditions.npy` and `conditions_meta.json` (the feature names) to `--out-dir`.

Pass the training `conditions.npy` to `helics.condEmbed.train --cond-path` and `helics.condFM.train --condition-file`. `condFM.train` reads the `conditions_meta.json` stored next to it. The CSV you give `helics.generate.generate_cond` at generation time must have the same feature columns.

[`docs/data_layout.md`](docs/data_layout.md) shows the expected directory layout. Keep data, checkpoints, generated outputs and logs under the git-ignored `data/` and `outputs/` directories, or pass absolute paths.

## Benchmarking

[`benchmark/`](benchmark/) compares generated PLINK datasets with reference panels. It covers variant harmonization across genome builds, MAF, LD blocks, LD decay, KING relatedness, PCA, and privacy/diversity metrics. See [`benchmark/README.md`](benchmark/README.md).

## Repository layout

```text
src/helics/          Python package: autoencoders, flow models, generation, post-processing
examples/            Runnable 1000 Genomes chr22 demo
scripts/             Shell templates for the main pipeline steps
configs/examples/    Example arguments and hyperparameters, with placeholder paths
docs/                Workflow walkthrough and data layout
benchmark/           Benchmark and harmonization scripts
data/, outputs/      Git-ignored placeholders for local data, checkpoints and logs
```

The JSON files in `configs/examples/` record example arguments and hyperparameters. The code does not read them; copy their values into your own commands.

## Citation

If you use HELICS, please cite:

```bibtex
@inproceedings{AbdelAzim2026HELICS,
  title     = {HELICS: Biobank-scale Conditional Synthetic Genome Generation via Latent Flow Matching},
  author    = {Ahmad Abdel-Azim and Xihong Lin},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## License

HELICS is released under the MIT License. See [`LICENSE`](LICENSE).
