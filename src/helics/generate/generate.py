#!/usr/bin/env python
"""Single-stage latent generation for unconditional HELICS USiT FM models."""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

try:
    from ..utils import setup_logging, get_logger
    from ..FM.SiT import SiTFlowModel
except ImportError:
    import sys
    this_dir = os.path.dirname(__file__)
    src_root = os.path.abspath(os.path.join(this_dir, "..", "..", ".."))
    if src_root not in sys.path:
        sys.path.insert(0, src_root)
    from helics.utils import setup_logging, get_logger
    from helics.FM.SiT import SiTFlowModel

logger = get_logger(__name__)

torch.backends.cuda.matmul.allow_tf32 = True
if torch.cuda.is_available():
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)


def resolve_amp_dtype(name: str) -> torch.dtype:
    name = str(name).lower().strip()
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported amp dtype '{name}'. Use one of: bf16, fp16, fp32.")


def autocast_ctx(device: torch.device, enabled: bool, dtype: torch.dtype):
    if device.type != "cuda" or (not enabled) or dtype == torch.float32:
        return nullcontext()
    return torch.autocast(device_type="cuda", enabled=True, dtype=dtype)


def checkpoint_base_stem(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"_epoch\d+$", "", stem)


def extract_chr(path: str) -> int:
    name = os.path.basename(path)
    match = re.search(r"_chr(\d+)_memmap\.npy$", name)
    if match is None:
        raise ValueError(f"Could not parse chromosome from memmap path: {path}")
    return int(match.group(1))


def load_memmap(path: str) -> np.memmap:
    shape_file = path.replace(".npy", "_shape.txt")
    if not os.path.exists(shape_file):
        raise FileNotFoundError(f"Missing shape file for memmap: {shape_file}")
    with open(shape_file, "r", encoding="utf-8") as handle:
        shape = tuple(int(x) for x in handle.read().strip().split(","))
    if len(shape) != 3:
        raise ValueError(f"Expected memmap shape (N,T,D). Got {shape} for {path}")
    return np.memmap(path, dtype="float32", mode="r", shape=shape)


def discover_memmaps(memmap_dir: str, checkpoint_path: str, pattern: Optional[str] = None) -> List[str]:
    if pattern:
        memmap_paths = sorted(glob.glob(pattern), key=extract_chr)
        if memmap_paths:
            return memmap_paths
        raise FileNotFoundError(f"No memmaps matched --memmap-pattern: {pattern}")
    run_stem = checkpoint_base_stem(checkpoint_path)
    for pat in [os.path.join(memmap_dir, f"{run_stem}_chr*_memmap.npy"), os.path.join(memmap_dir, "*_chr*_memmap.npy")]:
        memmap_paths = sorted(glob.glob(pat), key=extract_chr)
        if memmap_paths:
            return memmap_paths
    raise FileNotFoundError(f"No chromosome memmaps found in {memmap_dir}.")


def make_token_offsets(chr_to_tokens: Dict[int, int]) -> Dict[int, Tuple[int, int]]:
    offsets: Dict[int, Tuple[int, int]] = {}
    start = 0
    for chrom in sorted(chr_to_tokens):
        end = start + int(chr_to_tokens[chrom])
        offsets[chrom] = (start, end)
        start = end
    return offsets


def load_flow_model(checkpoint_path: str, device: torch.device, use_ema: bool = True, hidden_dim_override: Optional[int] = None) -> Tuple[SiTFlowModel, Dict]:
    payload = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid checkpoint payload at {checkpoint_path}")
    model_type = str(payload.get("model_type", "")).lower()
    if model_type != "usit":
        raise ValueError(f"HELICS FM generation expects model_type='usit', got '{model_type}'")
    latent_shape = payload.get("latent_shape")
    if latent_shape is None or len(latent_shape) != 2:
        raise ValueError(f"Expected token latent_shape=(L,D) in checkpoint. Got {latent_shape}")
    latent_length = int(latent_shape[0])
    token_dim = int(latent_shape[1])
    cfg = payload.get("sit_config", {}) or {}
    source_token_ids = payload.get("source_token_ids")
    if source_token_ids is not None:
        source_token_ids = source_token_ids.long()
    hidden_dim = int(hidden_dim_override) if hidden_dim_override is not None else int(cfg.get("hidden_dim", token_dim))
    model = SiTFlowModel(
        token_dim=token_dim,
        latent_length=latent_length,
        hidden_dim=hidden_dim,
        cond_dim=None,
        num_layers=int(cfg.get("num_layers", 9)),
        num_heads=int(cfg.get("num_heads", 8)),
        mlp_ratio=int(cfg.get("mlp_ratio", 4)),
        dropout=float(cfg.get("dropout", 0.0)),
        qkv_bias=bool(cfg.get("qkv_bias", False)),
        use_udit=bool(cfg.get("use_udit", True)),
        source_token_ids=source_token_ids,
        num_sources=cfg.get("num_sources", None),
    ).to(device)
    weights = payload.get("ema") if use_ema else payload.get("weights")
    if weights is None:
        raise KeyError("Checkpoint missing requested weights ('ema' or 'weights').")
    if any(key.startswith("module.") for key in weights):
        weights = {key.split("module.", 1)[1]: value for key, value in weights.items()}
    model.load_state_dict(weights, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, payload


@torch.no_grad()
def solve_euler(model: SiTFlowModel, z: torch.Tensor, steps: int) -> torch.Tensor:
    if int(steps) < 1:
        return z
    dt = 1.0 / float(steps)
    for k in range(int(steps)):
        t = torch.full((z.shape[0],), float(k) * dt, device=z.device, dtype=z.dtype)
        z = z + dt * model(z, t)
    return z


@torch.no_grad()
def solve_rk2(model: SiTFlowModel, z: torch.Tensor, steps: int) -> torch.Tensor:
    if int(steps) < 1:
        return z
    dt = 1.0 / float(steps)
    for k in range(int(steps)):
        t0 = torch.full((z.shape[0],), float(k) * dt, device=z.device, dtype=z.dtype)
        t1 = torch.full((z.shape[0],), float(k + 1) * dt, device=z.device, dtype=z.dtype)
        v0 = model(z, t0)
        v1 = model(z + dt * v0, t1)
        z = z + 0.5 * dt * (v0 + v1)
    return z


@torch.no_grad()
def solve_dpm(model: SiTFlowModel, z: torch.Tensor, steps: int) -> torch.Tensor:
    if int(steps) < 1:
        return z
    dt = 1.0 / float(steps)
    v_prev = None
    for k in range(int(steps)):
        t = torch.full((z.shape[0],), float(k) * dt, device=z.device, dtype=z.dtype)
        v = model(z, t)
        z = z + dt * v if v_prev is None else z + dt * (1.5 * v - 0.5 * v_prev)
        v_prev = v
    return z


SOLVER_MAP = {"euler": solve_euler, "rk2": solve_rk2, "dpm": solve_dpm}


def save_outputs(output_dir: str, output_prefix: str, chunks_by_chr: Dict[int, List[torch.Tensor]], metadata: Dict) -> None:
    os.makedirs(output_dir, exist_ok=True)
    final = {chrom: torch.cat(chunks, dim=0) for chrom, chunks in chunks_by_chr.items()}
    merged = torch.cat([final[chrom] for chrom in sorted(final)], dim=1)
    torch.save({"latents": merged, "latents_by_chr": final, "metadata": metadata}, os.path.join(output_dir, f"{output_prefix}_latents.pt"))
    with open(os.path.join(output_dir, f"{output_prefix}_metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    for chrom, tensor in final.items():
        torch.save(tensor, os.path.join(output_dir, f"{output_prefix}_chr{chrom}_latents.pt"))


def generate(args: argparse.Namespace) -> None:
    setup_logging()
    if args.seed is not None:
        random.seed(int(args.seed)); np.random.seed(int(args.seed)); torch.manual_seed(int(args.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args.seed))
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    amp_dtype = resolve_amp_dtype(args.amp_dtype)
    use_amp = (not args.disable_amp) and device.type == "cuda"
    solver = SOLVER_MAP[args.solver]
    memmap_paths = discover_memmaps(args.memmap_dir, args.checkpoint_path, args.memmap_pattern)
    chroms = [extract_chr(path) for path in memmap_paths]
    memmaps = {extract_chr(path): load_memmap(path) for path in memmap_paths}
    tokens_per_chr = {chrom: int(arr.shape[1]) for chrom, arr in memmaps.items()}
    offsets = make_token_offsets(tokens_per_chr)
    total_tokens = sum(tokens_per_chr.values())
    token_dim = int(next(iter(memmaps.values())).shape[2])
    model, payload = load_flow_model(args.checkpoint_path, device, use_ema=(not args.use_model_weights), hidden_dim_override=args.hidden_dim)
    latent_shape = tuple(payload.get("latent_shape"))
    if latent_shape != (total_tokens, token_dim):
        raise ValueError(f"Checkpoint latent_shape={latent_shape} does not match discovered memmaps {(total_tokens, token_dim)}")
    chunks_by_chr: Dict[int, List[torch.Tensor]] = {chrom: [] for chrom in chroms}
    remaining = int(args.num_samples)
    with torch.no_grad():
        while remaining > 0:
            n = min(int(args.batch_size), remaining)
            z = torch.randn(n, total_tokens, token_dim, device=device, dtype=torch.float32)
            with autocast_ctx(device, use_amp, amp_dtype):
                z = solver(model, z, int(args.steps))
            z_cpu = z.detach().cpu().float()
            for chrom in chroms:
                start, end = offsets[chrom]
                chunks_by_chr[chrom].append(z_cpu[:, start:end, :].contiguous())
            remaining -= n
            del z, z_cpu
            if device.type == "cuda":
                torch.cuda.empty_cache()
    save_outputs(args.output_dir, args.output_prefix, chunks_by_chr, {
        "checkpoint_path": args.checkpoint_path,
        "memmap_dir": args.memmap_dir,
        "num_samples": int(args.num_samples),
        "batch_size": int(args.batch_size),
        "steps": int(args.steps),
        "solver": args.solver,
        "sampler": "DPM-Solver++" if args.solver == "dpm" else args.solver,
        "chromosomes": chroms,
        "tokens_per_chr": tokens_per_chr,
        "token_dim": token_dim,
        "seed": args.seed,
    })


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate latents from an unconditional HELICS USiT FM checkpoint.")
    parser.add_argument("--checkpoint-path", type=str, required=True, help="USiT FM checkpoint")
    parser.add_argument("--memmap-dir", type=str, required=True, help="Directory containing chromosome memmaps")
    parser.add_argument("--memmap-pattern", type=str, default=None, help="Optional explicit glob for chromosome memmaps")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for generated outputs")
    parser.add_argument("--output-prefix", type=str, default="generated", help="Prefix for saved files")
    parser.add_argument("--num-samples", type=int, default=1000, help="Number of samples to generate")
    parser.add_argument("--batch-size", type=int, default=128, help="Sampling batch size")
    parser.add_argument("--steps", type=int, default=25, help="Flow integration steps")
    parser.add_argument("--solver", type=str, default="dpm", choices=sorted(SOLVER_MAP), help="Flow solver")
    parser.add_argument("--device", type=str, default="cuda", help="Device, e.g. cuda or cpu")
    parser.add_argument("--amp-dtype", type=str, default="bf16", help="Autocast dtype: bf16, fp16, fp32")
    parser.add_argument("--disable-amp", action="store_true", help="Disable autocast during sampling")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--use-model-weights", action="store_true", help="Use raw model weights instead of EMA weights")
    parser.add_argument("--hidden-dim", type=int, default=None, help="Optional hidden_dim override")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    generate(args)


if __name__ == "__main__":
    main()
