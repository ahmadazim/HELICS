# Data Layout

HELICS does not ship genotype data. Place data outside version control and pass paths explicitly. The placeholder directories in `data/` document the expected shape only.

## H5 genotype caches

```text
data/h5/train/chr1/batch0.h5
data/h5/val/chr1/batch0.h5
```

Each H5 file should contain `X` with shape `[samples, variants]`. Conditional autoencoder training can also read aligned condition arrays from an H5 key such as `cond`, `conditions`, or `C`, or from a separate matrix file.

## Condition files

Condition matrices should have one row per sample and numeric features only after ID columns are removed. Recommended examples:

```text
data/conditions/train_conditions.npy
data/conditions/val_conditions.npy
data/conditions/generation_conditions.csv
```

## Latents

Autoencoder encoding writes per-chromosome token latents for conditional or cohort-specific training:

```text
data/latents/conditional/chr1/batch0_latents.pt
data/latents/eur_only/run_chr1_memmap.npy
data/latents/eur_only/run_chr1_memmap_shape.txt
```

## Checkpoints and outputs

Keep model checkpoints, generated tensors, PLINK files, and logs under ignored directories:

```text
data/checkpoints/ae/
data/checkpoints/FM/
data/generated/
data/postgen/
outputs/logs/
```
