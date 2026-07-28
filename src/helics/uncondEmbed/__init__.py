"""Unconditional per-chromosome token autoencoder for HELICS.

This subpackage provides the *unconditional* Token-AE stack used by the
cohort-specific (e.g. EUR-only) HELICS pipeline when no conditioning is desired.
It mirrors the conditional ``helics.condEmbed`` stack but with a condition-free
``TokenAutoencoder1D`` (raw genotypes {0,1,2} -> token latents -> 3-class logits;
no LD blocks, no PCA, no covariate conditioning).

Entry points:
  * ``helics.uncondEmbed.train``              -- train one per-chromosome AE
  * ``helics.uncondEmbed.encode_batched_AE``  -- encode genotypes -> latents
  * ``helics.uncondEmbed.decode``             -- decode generated latents -> {0,1,2} calls
"""
