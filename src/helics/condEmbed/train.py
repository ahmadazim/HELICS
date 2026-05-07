#!/usr/bin/env python
from __future__ import annotations

import argparse
import bisect
import glob
import os
from dataclasses import asdict
from typing import Any, Dict, Optional

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from .ae import (
        TokenAEConfig, build_token_ae, train_token_ae,
        eval_latent_penalties_tokenae, unpack_conditional_batch,
    )
    from ..utils import setup_logging, get_logger
except Exception:
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
    from helics.condEmbed.ae import (
        TokenAEConfig, build_token_ae, train_token_ae,
        eval_latent_penalties_tokenae, unpack_conditional_batch,
    )
    from helics.utils import setup_logging, get_logger


logger = get_logger(__name__)


RESUME_ARCH_KEYS = (
    "input_length",
    "cond_dim",
    "latent_length",
    "latent_dim",
    "embed_dim",
    "max_c",
    "dropout",
    "cond_hidden",
    "cond_embed_dim",
    "gate_hidden_dim",
    "use_conditional_decoder",
    "num_gated_encoder_blocks",
    "num_gated_decoder_blocks",
    "max_alignment_pairs",
)


def _load_condition_matrix(cond_path: str, cond_key: Optional[str]) -> np.ndarray:
    if not os.path.exists(cond_path):
        raise FileNotFoundError(f"Condition file not found: {cond_path}")

    _, ext = os.path.splitext(cond_path)
    ext = ext.lower()
    matrix: np.ndarray

    if ext == ".npy":
        matrix = np.asarray(np.load(cond_path), dtype=np.float32)
    elif ext == ".npz":
        archive = np.load(cond_path)
        if cond_key is not None and cond_key in archive:
            matrix = np.asarray(archive[cond_key], dtype=np.float32)
        elif "cond" in archive:
            matrix = np.asarray(archive["cond"], dtype=np.float32)
        else:
            first_key = next(iter(archive.keys()))
            matrix = np.asarray(archive[first_key], dtype=np.float32)
    elif ext in {".pt", ".pth"}:
        payload = torch.load(cond_path, map_location="cpu")
        if isinstance(payload, dict):
            if cond_key is not None and cond_key in payload:
                matrix = np.asarray(payload[cond_key], dtype=np.float32)
            elif "cond" in payload:
                matrix = np.asarray(payload["cond"], dtype=np.float32)
            else:
                first_key = next(iter(payload.keys()))
                matrix = np.asarray(payload[first_key], dtype=np.float32)
        else:
            matrix = np.asarray(payload, dtype=np.float32)
    elif ext in {".csv", ".tsv", ".txt"}:
        sep = "\t" if ext == ".tsv" else ","
        frame = pd.read_csv(cond_path, sep=sep)
        if cond_key is not None and cond_key in frame.columns:
            matrix = frame[[cond_key]].to_numpy(dtype=np.float32)
        else:
            numeric = frame.select_dtypes(include=["number"])
            if numeric.shape[1] == 0:
                raise ValueError(f"No numeric condition columns found in {cond_path}")
            matrix = numeric.to_numpy(dtype=np.float32)
    else:
        raise ValueError(
            f"Unsupported condition file extension `{ext}` for {cond_path}. "
            "Supported: .npy, .npz, .pt, .pth, .csv, .tsv, .txt"
        )

    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2:
        raise ValueError(f"Condition matrix must be 2D, got shape {matrix.shape}")
    return matrix.astype(np.float32, copy=False)


def _validate_resume_config(current_cfg: TokenAEConfig, saved_cfg: Dict[str, Any], save_path: str) -> None:
    current_dict = asdict(current_cfg)
    mismatches = []
    for key in RESUME_ARCH_KEYS:
        cur_val = current_dict.get(key)
        saved_val = saved_cfg.get(key)
        if cur_val != saved_val:
            mismatches.append(f"{key}: current={cur_val} saved={saved_val}")
    if mismatches:
        raise ValueError(
            f"Existing checkpoint at {save_path} is not compatible with the current model configuration. "
            f"Mismatched fields: {'; '.join(mismatches)}"
        )


def _move_optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _load_resume_checkpoint(
    save_path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    cfg: TokenAEConfig,
    device: torch.device,
) -> Dict[str, Any]:
    if not os.path.exists(save_path):
        return {"resumed": False}

    payload = torch.load(save_path, map_location="cpu")
    saved_cfg = payload.get("config")
    if saved_cfg is not None:
        _validate_resume_config(cfg, saved_cfg, save_path)

    resume_state = payload.get("resume_model_state")
    if resume_state is None:
        resume_state = payload.get("last_state_dict")
    if resume_state is None:
        resume_state = payload.get("model_state")
    if resume_state is None:
        raise KeyError(f"Existing checkpoint at {save_path} does not contain any model state to resume from.")

    model.load_state_dict(resume_state, strict=True)

    optimizer_state = payload.get("optimizer_state")
    optimizer_loaded = False
    if optimizer_state is not None:
        try:
            optimizer.load_state_dict(optimizer_state)
            _move_optimizer_state_to_device(optimizer, device)
            optimizer_loaded = True
        except Exception as exc:
            logger.warning("Could not restore optimizer state from %s: %s", save_path, exc)

    scheduler_loaded = False
    scheduler_state = payload.get("scheduler_state")
    if scheduler is not None and scheduler_state is not None:
        try:
            scheduler.load_state_dict(scheduler_state)
            scheduler_loaded = True
        except Exception as exc:
            logger.warning("Could not restore scheduler state from %s: %s", save_path, exc)

    meta = payload.get("meta", {})
    resume_info = {
        "resumed": True,
        "resume_source": save_path,
        "resume_best_epoch": int(meta.get("best_epoch", 0)),
        "resume_best_val_mse": float(meta.get("best_val_mse", float("inf"))),
        "optimizer_restored": optimizer_loaded,
        "scheduler_restored": scheduler_loaded,
    }
    logger.info(
        "Found existing checkpoint at %s; resuming training from saved weights "
        "(best_epoch=%d, best_val_mse=%.6f, optimizer_restored=%s, scheduler_restored=%s)",
        save_path,
        resume_info["resume_best_epoch"],
        resume_info["resume_best_val_mse"],
        resume_info["optimizer_restored"],
        resume_info["scheduler_restored"],
    )
    return resume_info


class H5ChromosomeDataset(Dataset):
    def __init__(
        self,
        h5_dir: str,
        chromosome: int,
        load_num_batches: int | None = None,
        *,
        cond_path: Optional[str] = None,
        cond_key: Optional[str] = "cond",
    ):
        self.chromosome = int(chromosome)
        self.chr_dir = os.path.join(h5_dir, f"chr{self.chromosome}")
        batch_files = sorted(glob.glob(os.path.join(self.chr_dir, "batch*.h5")))
        if not batch_files:
            raise FileNotFoundError(f"No H5 caches found in {self.chr_dir}")
        if load_num_batches is not None:
            batch_files = batch_files[:load_num_batches]
        self.batches = [os.path.splitext(os.path.basename(p))[0] for p in batch_files]
        with h5py.File(batch_files[0], "r") as f:
            self.chrom_length = int(f["X"].shape[1])
            self.h5_cond_key = None
            for candidate in [cond_key, "cond", "conditions", "C"]:
                if candidate is not None and candidate in f:
                    self.h5_cond_key = candidate
                    sample_cond = np.asarray(f[candidate][0], dtype=np.float32)
                    break
            else:
                sample_cond = None
        self.batch_sizes = []
        self.cum_sizes = []
        total = 0
        for b in self.batches:
            with h5py.File(os.path.join(self.chr_dir, f"{b}.h5"), "r") as f:
                rows = int(f["X"].shape[0])
            self.batch_sizes.append(rows)
            total += rows
            self.cum_sizes.append(total)
        self.cond_matrix: Optional[np.ndarray] = None
        if cond_path is not None:
            self.cond_matrix = _load_condition_matrix(cond_path, cond_key)
            if self.cond_matrix.shape[0] != total:
                raise ValueError(
                    f"Condition matrix row count {self.cond_matrix.shape[0]} does not match dataset size {total}"
                )
            self.cond_dim = int(self.cond_matrix.shape[1])
            self.cond_source = cond_path
        elif sample_cond is not None:
            sample_cond = np.asarray(sample_cond, dtype=np.float32).reshape(-1)
            self.cond_dim = int(sample_cond.shape[0])
            self.cond_source = f"{batch_files[0]}:{self.h5_cond_key}"
        else:
            raise ValueError(
                "No condition vectors found. Provide `cond_path` or store conditions in each batch H5 under "
                "`cond`, `conditions`, `C`, or the requested `cond_key`."
            )

    def __len__(self) -> int:
        return self.cum_sizes[-1]

    def _load_sample(self, batch_idx: int, sample_idx: int, global_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        p = os.path.join(self.chr_dir, f"{self.batches[batch_idx]}.h5")
        with h5py.File(p, "r") as f:
            x = f["X"][sample_idx]
            if self.cond_matrix is None:
                if self.h5_cond_key is None:
                    raise RuntimeError("H5 condition key is not set.")
                cond = f[self.h5_cond_key][sample_idx]
            else:
                cond = self.cond_matrix[global_idx]
        return (
            torch.from_numpy(np.asarray(x, dtype=np.int64)),
            torch.from_numpy(np.asarray(cond, dtype=np.float32).reshape(-1)),
        )

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self.cum_sizes[-1]:
            raise IndexError(idx)
        batch_idx = bisect.bisect_right(self.cum_sizes, idx)
        prev = 0 if batch_idx == 0 else self.cum_sizes[batch_idx - 1]
        sample_idx = idx - prev
        return self._load_sample(batch_idx, sample_idx, idx)


@torch.no_grad()
def _eval_val(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    maf_lambda: float = 0.0,
    ld_lambda: float = 0.0,
    ld_window: int = 128,
    beta_kl: float = 0.0,
    cond_lambda: float = 1.0,
    align_lambda: float = 0.0,
) -> Dict[str, float]:
    model.eval()
    total_recon = 0.0
    total_maf = 0.0
    total_ld = 0.0
    total_kl = 0.0
    total_cond = 0.0
    total_align = 0.0
    total_mse = 0.0
    total_n = 0
    for batch in loader:
        xb, condb = unpack_conditional_batch(batch)
        xb = xb.to(device)
        condb = condb.to(device)
        logits, _, aux = model(xb, condb)
        loss, metrics = model.loss_function(
            logits,
            xb,
            None,
            aux=aux,
            cond_target=condb,
            maf_lambda=maf_lambda,
            ld_lambda=ld_lambda,
            ld_window=ld_window,
            beta_kl=beta_kl,
            cond_lambda=cond_lambda,
            align_lambda=align_lambda,
        )
        probs = torch.softmax(logits, dim=-1)
        x_hat = probs[..., 1] + 2.0 * probs[..., 2]
        mse = torch.mean((x_hat - xb.float()) ** 2)
        bsz = xb.size(0)
        total_recon += float(metrics["recon"].item()) * bsz
        total_maf += float(metrics["maf"].item()) * bsz
        total_ld += float(metrics["ld"].item()) * bsz
        total_kl += float(metrics["kl"].item()) * bsz
        total_cond += float(metrics["cond"].item()) * bsz
        total_align += float(metrics["align"].item()) * bsz
        total_mse += float(mse.item()) * bsz
        total_n += bsz
    model.train()
    if total_n == 0:
        return {
            "recon": float("nan"),
            "maf": float("nan"),
            "ld": float("nan"),
            "kl": float("nan"),
            "cond": float("nan"),
            "align": float("nan"),
            "mse": float("nan"),
            "loss": float("nan"),
        }
    return {
        "recon": total_recon / total_n,
        "maf": total_maf / total_n,
        "ld": total_ld / total_n,
        "kl": total_kl / total_n,
        "cond": total_cond / total_n,
        "align": total_align / total_n,
        "mse": total_mse / total_n,
        "loss": (total_recon + total_maf + total_ld + total_cond + total_align) / total_n,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train per-chromosome TokenAutoencoder1D on H5 caches.")
    p.add_argument("--h5-dir", required=True)
    p.add_argument("--val-h5-dir", required=True)
    p.add_argument("--cond-path", default=None, help="Optional aligned condition matrix for training samples.")
    p.add_argument("--val-cond-path", default=None, help="Optional aligned condition matrix for validation samples.")
    p.add_argument("--cond-key", default="cond", help="Condition dataset key for H5/NPZ/PT payloads.")
    p.add_argument("--cond-dim", type=int, default=None, help="Optional validation of inferred condition dimensionality.")
    p.add_argument("--chromosome", type=int, required=True)
    p.add_argument("--latent-length", type=int, required=True)
    p.add_argument("--latent-dim", type=int, default=256)
    p.add_argument("--embed-dim", type=int, default=8)
    p.add_argument("--max-c", type=int, default=5)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--cond-hidden", type=int, default=128)
    p.add_argument("--cond-embed-dim", type=int, default=128)
    p.add_argument("--gate-hidden-dim", type=int, default=64)
    p.add_argument("--cond-lambda", type=float, default=1.0)
    p.add_argument("--align-lambda", type=float, default=0.0)
    p.add_argument("--max-alignment-pairs", type=int, default=256)
    p.add_argument("--num-gated-encoder-blocks", type=int, default=3)
    p.add_argument("--num-gated-decoder-blocks", type=int, default=3)
    p.add_argument("--no-conditional-decoder", action="store_true")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--maf-lambda", type=float, default=1e-3)
    p.add_argument("--ld-lambda", type=float, default=1e-3)
    p.add_argument("--ld-window", type=int, default=128)
    p.add_argument("--beta-kl", type=float, default=0.0, help="Kept for parity; token AE currently deterministic.")
    # Stage-2 latent regularization
    p.add_argument("--tv-lambda", type=float, default=2e-2)
    p.add_argument("--robust-lambda", type=float, default=100.0)
    p.add_argument("--stable-lambda", type=float, default=3e-1)
    p.add_argument("--latent-noise-std", type=float, default=0.05)
    p.add_argument("--embed-noise-std", type=float, default=0.03)
    p.add_argument("--stage2-start-frac", type=float, default=0.7)
    p.add_argument("--latent-eval-max-batches", type=int, default=5)
    # Early stopping / stagnation
    p.add_argument("--plateau-min-rel-improve", type=float, default=0.005)
    p.add_argument("--plateau-patience", type=int, default=10)
    p.add_argument("--plateau-mse-threshold", type=float, default=0.001)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--save-path", required=True)
    args = p.parse_args()

    setup_logging()
    train_ds = H5ChromosomeDataset(
        args.h5_dir,
        args.chromosome,
        cond_path=args.cond_path,
        cond_key=args.cond_key,
    )
    val_ds = H5ChromosomeDataset(
        args.val_h5_dir,
        args.chromosome,
        cond_path=args.val_cond_path,
        cond_key=args.cond_key,
    )
    if args.cond_dim is not None and int(args.cond_dim) != int(train_ds.cond_dim):
        raise ValueError(
            f"Provided cond_dim={args.cond_dim} does not match inferred train cond_dim={train_ds.cond_dim}"
        )
    if int(train_ds.cond_dim) != int(val_ds.cond_dim):
        raise ValueError(
            f"Train/val condition dims differ: {train_ds.cond_dim} vs {val_ds.cond_dim}"
        )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=max(256, args.batch_size), shuffle=False, num_workers=4, pin_memory=True)

    cfg = TokenAEConfig(
        input_length=int(train_ds.chrom_length),
        cond_dim=int(train_ds.cond_dim),
        latent_length=int(args.latent_length),
        latent_dim=int(args.latent_dim),
        embed_dim=int(args.embed_dim),
        max_c=int(args.max_c),
        dropout=float(args.dropout),
        cond_hidden=int(args.cond_hidden),
        cond_embed_dim=int(args.cond_embed_dim),
        gate_hidden_dim=int(args.gate_hidden_dim),
        cond_lambda=float(args.cond_lambda),
        align_lambda=float(args.align_lambda),
        use_conditional_decoder=not bool(args.no_conditional_decoder),
        num_gated_encoder_blocks=int(args.num_gated_encoder_blocks),
        num_gated_decoder_blocks=int(args.num_gated_decoder_blocks),
        max_alignment_pairs=int(args.max_alignment_pairs),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        maf_lambda=float(args.maf_lambda),
        ld_lambda=float(args.ld_lambda),
        ld_window=int(args.ld_window),
        tv_lambda=float(args.tv_lambda),
        robust_lambda=float(args.robust_lambda),
        stable_lambda=float(args.stable_lambda),
        latent_noise_std=float(args.latent_noise_std),
        embed_noise_std=float(args.embed_noise_std),
        stage2_start_frac=float(args.stage2_start_frac),
        latent_eval_max_batches=int(args.latent_eval_max_batches),
    )
    model, optimizer = build_token_ae(cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(args.epochs), eta_min=max(3e-5, float(args.lr) * 1e-2)
    )

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    resume_info = _load_resume_checkpoint(args.save_path, model, optimizer, scheduler, cfg, device)

    result = train_token_ae(
        model,
        train_loader,
        optimizer,
        device=device,
        num_epochs=int(args.epochs),
        grad_clip=float(args.grad_clip),
        scheduler=scheduler,
        val_dataloader=val_loader,
        plateau_min_rel_improve=float(args.plateau_min_rel_improve),
        plateau_patience=int(args.plateau_patience),
        plateau_mse_threshold=float(args.plateau_mse_threshold),
        maf_lambda=float(args.maf_lambda),
        ld_lambda=float(args.ld_lambda),
        ld_window=int(args.ld_window),
        tv_lambda=float(args.tv_lambda),
        robust_lambda=float(args.robust_lambda),
        stable_lambda=float(args.stable_lambda),
        latent_noise_std=float(args.latent_noise_std),
        embed_noise_std=float(args.embed_noise_std),
        stage2_start_frac=float(args.stage2_start_frac),
        latent_eval_max_batches=int(args.latent_eval_max_batches),
        cond_lambda=float(args.cond_lambda),
        align_lambda=float(args.align_lambda),
    )

    best_meta = result["best_meta"]
    best_state = result["best_state_dict"]

    # Final detailed evaluation with the best model
    model.load_state_dict(best_state)
    model.to(device)
    val_detail = _eval_val(
        model, val_loader, device,
        maf_lambda=float(args.maf_lambda),
        ld_lambda=float(args.ld_lambda),
        ld_window=int(args.ld_window),
        beta_kl=float(args.beta_kl),
        cond_lambda=float(args.cond_lambda),
        align_lambda=float(args.align_lambda),
    )
    logger.info(
        "[TOK-AE] best_epoch=%d best_val_mse=%.6f | "
        "val_recon=%.6f val_maf=%.6f val_ld=%.6f val_cond=%.6f val_align=%.6f val_mse=%.6f",
        best_meta.get("epoch", 0), best_meta.get("val_mse", float("inf")),
        val_detail["recon"], val_detail["maf"], val_detail["ld"], val_detail["cond"], val_detail["align"], val_detail["mse"],
    )

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    payload = {
        "model_state": best_state,
        "resume_model_state": result["last_state_dict"],
        "last_state_dict": result["last_state_dict"],
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": (scheduler.state_dict() if scheduler is not None else None),
        "config": asdict(cfg),
        "meta": {
            "chromosome": int(args.chromosome),
            "best_epoch": int(best_meta.get("epoch", 0)),
            "best_val_mse": float(best_meta.get("val_mse", float("inf"))),
            "last_epoch": int(result["last_meta"].get("epoch", 0)),
            "last_val_mse": float(result["last_meta"].get("val_mse", float("inf"))),
            "latent_length": int(args.latent_length),
            "latent_dim": int(args.latent_dim),
            "cond_dim": int(train_ds.cond_dim),
            "train_cond_source": train_ds.cond_source,
            "val_cond_source": val_ds.cond_source,
            "val_detail": val_detail,
            **resume_info,
        },
    }
    torch.save(payload, args.save_path)
    logger.info("Saved token AE checkpoint to %s", args.save_path)


if __name__ == "__main__":
    main()
