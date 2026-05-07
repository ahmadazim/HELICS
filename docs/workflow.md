# Workflow Walkthrough

## Conditional HELICS

1. Prepare train/validation H5 genotype caches and aligned condition matrices.
2. Train one chromosome token autoencoder per chromosome with `python -m helics.condEmbed.train`.
3. Encode train samples with `python -m helics.condEmbed.encode_batched_AE`.
4. Train the conditional USiT flow with `python -m torch.distributed.run -m helics.condFM.train --conditional`.
5. Generate condition-targeted samples with `python -m helics.generate.generate_cond`.
6. Convert generated calls to PLINK with `helics.postGen.writePlink` and run optional PCA/Procrustes alignment.

## EUR-Only / Cohort-Specific HELICS

1. Build train/validation H5 caches from the EUR-only or target cohort subset.
2. Train chromosome token autoencoders with the same `helics.condEmbed` autoencoder stack.
3. Encode latents into per-chromosome memmaps under `data/latents/eur_only`.
4. Train the unconditional USiT flow with `python -m torch.distributed.run -m helics.FM.train`.
5. Generate latent samples with `python -m helics.generate.generate`.
6. Decode using the matching chromosome autoencoders when condition inputs are available, then write PLINK outputs with `helics.postGen.writePlink`.

## Reproducibility Notes

Record the exact command, config JSON, seed, checkpoint, and data manifest for every run. Keep local scheduler settings and private paths in untracked environment files.
