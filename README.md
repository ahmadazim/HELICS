# HELICS

HELICS (**H**igh-fidelity g**E**neration via **L**atent **I**nterpolant **C**onditional **S**ynthesis) is a codebase for training, generating, post-processing, and benchmarking synthetic genome-wide SNP datasets. The repository is organized around reproducible command-line workflows and keeps data, checkpoints, and local cluster settings outside version control.

## What Is Included

- Autoencoder training and encoding utilities.
- Conditional and cohort-specific flow-matching training entrypoints.
- Generation scripts for trained HELICS models.
- Post-generation conversion and alignment utilities.
- Benchmark scripts for comparing generated PLINK datasets against reference panels.
- Example configs and shell templates that use placeholder paths only.

## Installation

```bash
cd /path/to/HELICS
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Install the PyTorch build that matches your hardware/runtime before installing HELICS in GPU environments.

## Repository Layout

```text
src/helics/          Python package and training/generation modules
configs/examples/    Runnable-style example configs with placeholder paths
scripts/             Local and scheduler-friendly command templates
docs/                Data layout and workflow notes
benchmark/           Benchmark and harmonization scripts
data/                Ignored placeholder tree for local data/symlinks
outputs/             Ignored placeholder tree for logs and run outputs
```

## Data And Outputs

No genotype data is included. Put private data, symlinks, checkpoints, generated tensors, PLINK files, and logs under ignored local paths such as `data/` and `outputs/`, or pass absolute paths explicitly on the command line. See `docs/data_layout.md` for the expected directory shape.

## Typical Workflows

Use the scripts in `scripts/` or the configs in `configs/examples/` as starting points for:

- training autoencoders;
- encoding latent representations;
- training conditional HELICS flow-matching models;
- training cohort-specific flow-matching models;
- generating synthetic cohorts;
- writing generated calls to PLINK-compatible outputs;
- benchmarking synthetic cohorts against reference panels.

Workflow details live in `docs/workflow.md`. Benchmark usage lives in `benchmark/README.md`.

## Configuration

Example configs are intentionally path-based and editable. They are not bundled with data and should be copied or adapted for a local run:

- `configs/examples/autoencoder.example.json`
- `configs/examples/conditional_usit.example.json`
- `configs/examples/usit_eur_only.example.json`
- `configs/examples/paths.example.env`

## Scope

This repository is for the current HELICS training, generation, post-processing, and benchmarking workflows. Legacy experiments, notebooks, deprecated model variants, private paths, and site-specific scheduler scripts are intentionally excluded.
