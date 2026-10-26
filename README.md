# HELICS

**Authors:** Ahmad Abdel-Azim and Xihong Lin

HELICS (**H**igh-fidelity g**E**neration via **L**atent **I**nterpolant **C**onditional **S**ynthesis) is a phasing-free latent flow matching framework for genome-wide SNP-level generation from biobank-scale genotype data. Per-chromosome token autoencoders compress genotypes into latent tokens. A conditional U-shaped scalable interpolant transformer (USiT) trained with flow matching then generates new latents. The generated latents are decoded back to genotype dosages and written as PLINK files.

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

- PLINK, available as `plink` on your `PATH`. Data preparation and encoding call it.
- KING, bcftools, and CrossMap, needed only for the full benchmark suite.

## Quickstart: 1000 Genomes chr22 demo

[`examples/1kg_chr22_demo`](examples/1kg_chr22_demo/) runs HELICS end to end on public data, without covariates. It:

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

The models in the original HELICS paper were trained on UK Biobank genotypes. UK Biobank data are available only to registered researchers with an approved access application, and the access agreement does not allow individual-level data to be redistributed. To reproduce the UK Biobank experiments, apply for access through [UK Biobank](https://www.ukbiobank.ac.uk/) and run the pipeline below on your approved copy. The 1000 Genomes demo uses the same code on public data, so you can run the pipeline end to end without UK Biobank access.

## Pipeline

After [data preparation](#data-preparation), HELICS runs four steps:

1. **Tokenization.** Train one autoencoder per chromosome with `helics.condEmbed.train`. Then encode the training genotypes to latents with `helics.condEmbed.encode_batched_AE`.
2. **Flow matching.** Train the USiT flow matching model on the latents of all chromosomes with `helics.condFM.train --conditional`, launched through `python -m torch.distributed.run`.
3. **Generation.** `helics.generate.generate_cond` samples latents for the covariate values in `--condition-csv` and decodes them to genotype calls.
4. **PLINK output.** `helics.postGen.writePlink` writes the calls as a `.bed/.bim/.fam` fileset.

Run each step as `python -m <module>`; `--help` lists its options.

**Without covariates.** Conditioning is optional. Without covariates, the same architecture learns the genotype distribution of a single cohort, such as the EUR-only cohort in the demo. Swap in the condition-free modules:

- **Tokenization:** `helics.uncondEmbed.train` and `helics.uncondEmbed.encode_batched_AE`.
- **Flow momatchingdel:** `helics.FM.train --flow-disable-latent-normalization`. The flag is required, because `helics.uncondEmbed.decode` expects raw autoencoder latents.
- **Generation:** `helics.generate.generate` samples latents, then `helics.uncondEmbed.decode` turns them into genotype calls.

[`docs/workflow.md`](docs/workflow.md) walks through each step. [`scripts/`](scripts/) has shell templates for the main steps.

## Data preparation

HELICS reads genotypes from PLINK 1 binary filesets (`.bed/.bim/.fam`).

**1. Quality control and variant selection.** Before running HELICS, it is advised to filter samples and variants, and split training and validation individuals into separate filesets. Missing genotype calls are stored as 0, so impute or remove them first. Genotypes are counts of the PLINK A1 allele, as produced by `plink --recode A`.

**2. Build the H5 genotype caches.**

```bash
python -m helics.condEmbed.prepare_vae_data \
  --bfile data/plink/train --bim data/plink/train.bim --fam data/plink/train.fam \
  --out-dir data/h5/train --chromosomes all \
  --cond-csv data/conditions/train_covariates.csv   # only when conditioning on covariates
```

Run it again for the validation fileset. The output for each chromosome is:

- `<out-dir>/chr{c}/batch{NNNNN}.h5`, containing `X` (samples × variants, int8 in {0,1,2}), `iid`, `bp` and `snp_ids`;
- a `manifest.json`.

Keep the BIM file. `helics.postGen.writePlink` needs it later to label the generated variants.

**3. Covariates (optional).** To condition on covariates, provide a CSV with one row per sample, in the same order as the FAM file. Columns named `fid` or `iid` (upper or lower case) are dropped, and all remaining columns must be numeric.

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
@inproceedings{abdelazim2026HELICS,
  title     = {HELICS: Biobank-scale Conditional Synthetic Genome Generation via Latent Flow Matching},
  author    = {Ahmad Abdel-Azim and Xihong Lin},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## License

HELICS is released under the MIT License. See [`LICENSE`](LICENSE).
