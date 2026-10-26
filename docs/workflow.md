# Workflow Walkthrough

## Conditional HELICS

1. Build train/validation H5 genotype caches and the aligned condition matrix with `python -m helics.condEmbed.prepare_vae_data --cond-csv ...` (see "Data preparation" in the README).
2. Train one chromosome token autoencoder per chromosome with `python -m helics.condEmbed.train`.
3. Encode train samples with `python -m helics.condEmbed.encode_batched_AE`.
4. Train the conditional USiT flow with `python -m torch.distributed.run -m helics.condFM.train --conditional`.
5. Generate condition-targeted samples with `python -m helics.generate.generate_cond`.
6. Convert generated calls to PLINK with `helics.postGen.writePlink` and run optional PCA/Procrustes alignment.

## Unconditional / Cohort-Specific HELICS (e.g. EUR-only)

The `examples/1kg_chr22_demo` scripts run this pipeline end to end on public data.

1. Build train/validation H5 caches from the target cohort with `python -m helics.condEmbed.prepare_vae_data` (no `--cond-csv`).
2. Train one unconditional token autoencoder per chromosome with `python -m helics.uncondEmbed.train`.
3. Encode train samples with `python -m helics.uncondEmbed.encode_batched_AE`, which writes `<latents-out-root>/chr{c}/batch*_latents.pt`.
4. Train the unconditional USiT flow with `python -m torch.distributed.run -m helics.FM.train --flow-disable-latent-normalization`. Without this flag the model learns normalized latents, which `helics.generate.generate` does not convert back, so step 6 would decode the wrong values. Training also writes the per-chromosome `<run>_chr{c}_memmap.npy` latent caches; pass their directory to `generate --memmap-dir`.
5. Generate latent samples with `python -m helics.generate.generate`.
6. Decode each chromosome to {0,1,2} calls with `python -m helics.uncondEmbed.decode`, which writes `chr{c}_calls.npy`.
7. Write PLINK outputs with `helics.postGen.writePlink` (all chromosomes) or `helics.postGen.writePlink_oneChr` (one chromosome). Both require `--covar-csv` with at least one row per generated sample; sex is taken from a `SEX_MALE` column if present and is otherwise set to unknown.

## Reproducibility Notes

Record the exact command, config JSON, seed, checkpoint, and data manifest for every run. Keep local scheduler settings and private paths in untracked environment files.
