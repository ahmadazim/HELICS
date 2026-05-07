# HELICS Benchmark Scripts

This folder contains runnable benchmark scripts for evaluating HELICS-generated PLINK datasets against reference genotype panels. It vendors the Python benchmark suite and a standalone three-way harmonizer from the development benchmark code, with private paths and site-specific launchers removed.

No data is included. Use PLINK prefixes without `.bed/.bim/.fam` extensions and replace all `/path/to/...` placeholders with local paths for CCDG, UKB, 1KG, or other reference panels.

## Contents

- `benchmark.py`: driver with subcommands `harmonize`, `maf`, `ld-blocks`, `ld-decay`, `king`, `pca`, `report`, and `all`.
- `benchmark_suite/`: metric implementations and helper modules used by `benchmark.py`.
- `three_way_harmonize.py`: strict harmonizer for synthetic plus two reference panels.
- `example.config.yaml`: placeholder config for the full benchmark driver.
- `run_all.example.sh`: generic full-suite launcher.
- `run_privacy_metrics.example.sh`: generic privacy/diversity launcher using `benchmark_suite/run_privacy_metrics.py`.
- `harmonize_three_way.example.sh`: generic standalone harmonization launcher.

## Full Benchmark Suite

```bash
cd /path/to/HELICS/benchmark
python benchmark.py all --config example.config.yaml
```

The full suite expects three harmonizable PLINK datasets:

- `synthetic_prefix`: HELICS-generated cohort.
- `ukb_prefix`: reference panel A, for example `/path/to/ukb_or_reference_a`.
- `kg_prefix`: reference panel B, for example `/path/to/onekg_or_reference_b`.

The `ukb_prefix` and `kg_prefix` config names are inherited from the original benchmark suite for compatibility. They can point to any local reference PLINK panels.

## Individual Steps

```bash
python benchmark.py harmonize --config example.config.yaml
python benchmark.py maf --config example.config.yaml
python benchmark.py ld-blocks --config example.config.yaml
python benchmark.py ld-decay --config example.config.yaml
python benchmark.py king --config example.config.yaml
python benchmark.py pca --config example.config.yaml
python benchmark.py report --config example.config.yaml
```

## Privacy / Diversity Metrics

```bash
TRAIN_PREFIX=/path/to/ccdg_or_training_reference SYNTHETIC_PREFIX=/path/to/helics_synthetic VALIDATION_PREFIX=/path/to/ukb_or_validation_reference OUT_DIR=/path/to/benchmark_outputs/privacy ./run_privacy_metrics.example.sh
```

## Three-Way Harmonization

```bash
./harmonize_three_way.example.sh
```

Edit the placeholder prefixes, builds, chain files, and output directory before running. The three-way harmonizer is useful for synthetic, CCDG, UKB, and 1KG style comparisons when all datasets need identical BIM files before downstream metrics.

## Requirements

External tools: `plink`, `plink2`, `king`, `bcftools`, and `CrossMap` for liftover workflows.

Python packages used across the benchmark scripts include `numpy`, `pandas`, `PyYAML`, `scikit-learn`, `bed-reader`, `liftover`, and `CrossMap`.
