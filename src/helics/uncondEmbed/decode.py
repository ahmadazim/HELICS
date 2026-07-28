#!/usr/bin/env python
"""Decode generated USiT latents back to {0,1,2} genotype calls via the
unconditional per-chromosome Token-AE.

`helics.generate.generate` (unconditional) produces *latents only*; this is the
missing decode step for the unconditional pipeline (the conditional analogue lives
in `helics.generate.generate_cond`). It loads a `helics.uncondEmbed.train` AE
checkpoint and a generated per-chromosome latent tensor, runs the AE decoder, and
argmax-es the 3-class logits into integer genotype calls.

Input latents: either
  * `<...>_chr{c}_latents.pt`  (a tensor of shape (N, latent_length, latent_dim)), or
  * `<...>_latents.pt`         (a dict with `latents_by_chr[chrom]`), via --chromosome.

NOTE: the AE decodes in *raw* latent space, so the FM model must be trained with
`--flow-disable-latent-normalization` (as in the demo) so that generated latents
are already in AE space.

Output: `<output-dir>/chr{c}_calls.npy` of shape (N, n_variants), dtype int8,
values in {0,1,2} -- the format `helics.postGen.writePlink_oneChr` expects.
"""
from __future__ import annotations

import argparse
import os
from typing import Optional

import numpy as np
import torch

try:
    from ..utils import setup_logging, get_logger
except ImportError:
    import sys
    this_dir = os.path.dirname(__file__)
    src_root = os.path.abspath(os.path.join(this_dir, "..", "..", ".."))
    if src_root not in sys.path:
        sys.path.insert(0, src_root)
    from helics.utils import setup_logging, get_logger

from helics.uncondEmbed.ae import TokenAutoencoder1D, TokenAEConfig

logger = get_logger(__name__)


def load_ae(checkpoint_path: str, device: torch.device) -> TokenAutoencoder1D:
    payload = torch.load(checkpoint_path, map_location="cpu")
    state = payload.get("model_state")
    cfg_dict = payload.get("config") or payload.get("meta", {}).get("config")
    if state is None or cfg_dict is None:
        raise KeyError(f"{checkpoint_path} missing 'model_state'/'config'")
    cfg = TokenAEConfig(**cfg_dict)
    ae = TokenAutoencoder1D(
        input_length=cfg.input_length,
        latent_length=cfg.latent_length,
        latent_dim=cfg.latent_dim,
        embed_dim=cfg.embed_dim,
        max_c=cfg.max_c,
        dropout=cfg.dropout,
    ).to(device)
    ae.load_state_dict(state, strict=True)
    ae.eval()
    for p in ae.parameters():
        p.requires_grad = False
    return ae


def load_latents(latents_path: str, chromosome: Optional[int]) -> torch.Tensor:
    obj = torch.load(latents_path, map_location="cpu")
    if torch.is_tensor(obj):
        z = obj
    elif isinstance(obj, dict):
        by_chr = obj.get("latents_by_chr")
        if by_chr is not None:
            if chromosome is None:
                if len(by_chr) != 1:
                    raise ValueError(
                        f"{latents_path} holds multiple chromosomes {sorted(by_chr)}; pass --chromosome"
                    )
                z = next(iter(by_chr.values()))
            else:
                z = by_chr[int(chromosome)]
        elif "latents" in obj:
            z = obj["latents"]
        else:
            raise ValueError(f"Unsupported latent dict in {latents_path}: keys={list(obj)}")
    else:
        raise ValueError(f"Unsupported latent object type {type(obj)} in {latents_path}")
    z = torch.as_tensor(z).float()
    if z.ndim != 3:
        raise ValueError(f"Expected latents (N, latent_length, latent_dim); got {tuple(z.shape)}")
    return z


@torch.no_grad()
def decode_latents(ae: TokenAutoencoder1D, z: torch.Tensor, device: torch.device,
                   batch_size: int = 128) -> np.ndarray:
    calls = []
    for start in range(0, z.shape[0], batch_size):
        zb = z[start:start + batch_size].to(device)
        logits = ae.decode(zb)              # (B, L, 3)
        cb = logits.argmax(dim=-1)          # (B, L) in {0,1,2}
        calls.append(cb.to("cpu").numpy().astype(np.int8))
    return np.concatenate(calls, axis=0)


def main() -> None:
    p = argparse.ArgumentParser(description="Decode generated latents to {0,1,2} genotype calls via the unconditional Token-AE.")
    p.add_argument("--latents", required=True, help="Generated latents (.pt): <prefix>_chr{c}_latents.pt or <prefix>_latents.pt")
    p.add_argument("--ae-checkpoint", required=True, help="Unconditional AE checkpoint from helics.uncondEmbed.train")
    p.add_argument("--chromosome", type=int, required=True, help="Chromosome (used for output filename and dict indexing)")
    p.add_argument("--output-dir", required=True, help="Directory for chr{c}_calls.npy")
    p.add_argument("--output-prefix", default="", help="Optional filename prefix, e.g. 'generated_decoded_batch1_'")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    setup_logging()
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    ae = load_ae(args.ae_checkpoint, device)
    z = load_latents(args.latents, args.chromosome)
    logger.info("Decoding %d samples, latent %s, input_length=%d", z.shape[0], tuple(z.shape[1:]), ae.input_length)
    calls = decode_latents(ae, z, device, batch_size=args.batch_size)

    os.makedirs(args.output_dir, exist_ok=True)
    out = os.path.join(args.output_dir, f"{args.output_prefix}chr{args.chromosome}_calls.npy")
    np.save(out, calls)
    logger.info("Wrote %s  shape=%s  uniq=%s", out, calls.shape, np.unique(calls)[:5].tolist())


if __name__ == "__main__":
    main()
