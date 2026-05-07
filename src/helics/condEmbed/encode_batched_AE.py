#!/usr/bin/env python
from __future__ import annotations

import argparse
import glob
import os
import sys
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import torch

try:
    from ..utils import ensure_dir_exists, get_logger, setup_logging
    from .ae import TokenAEConfig, build_token_ae
    from .prepare_vae_data import (
        build_snp_info,
        chunk_iids,
        h5_is_complete,
        load_condition_csv,
        run_plink_recode_batch,
        temp_files_exist,
        validate_plink_inputs,
        write_raw_to_h5_fast,
    )
except Exception:
    this_dir = os.path.dirname(__file__)
    src_root = os.path.abspath(os.path.join(this_dir, "..", "..", ".."))
    if src_root not in sys.path:
        sys.path.insert(0, src_root)
    from helics.utils import ensure_dir_exists, get_logger, setup_logging
    from helics.condEmbed.ae import TokenAEConfig, build_token_ae
    from helics.condEmbed.prepare_vae_data import (
        build_snp_info,
        chunk_iids,
        h5_is_complete,
        load_condition_csv,
        run_plink_recode_batch,
        temp_files_exist,
        validate_plink_inputs,
        write_raw_to_h5_fast,
    )

try:
    from torch.cuda.amp import autocast as cuda_autocast
except Exception:
    cuda_autocast = None


logger = get_logger(__name__)


def get_chromosomes(spec: List[str]) -> List[int]:
    if len(spec) == 1 and str(spec[0]).lower() == "all":
        return list(range(1, 23))
    return [int(x) for x in spec]


def _load_condition_matrix(cond_path: str, cond_key: Optional[str]) -> np.ndarray:
    if not os.path.exists(cond_path):
        raise FileNotFoundError(f"Condition file not found: {cond_path}")

    _, ext = os.path.splitext(cond_path)
    ext = ext.lower()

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


def _resolve_h5_condition_key(handle: h5py.File, requested_key: Optional[str]) -> Optional[str]:
    for candidate in [requested_key, "cond", "conditions", "C"]:
        if candidate is not None and candidate in handle:
            return candidate
    return None


def _cleanup_temp_batch_files(out_prefix: str, keep_tsv: Optional[str] = None) -> None:
    try:
        for ext in [".raw", ".log", ".nosex"]:
            temp_path = out_prefix + ext
            if os.path.exists(temp_path):
                os.remove(temp_path)
        if keep_tsv is not None and os.path.exists(keep_tsv):
            os.remove(keep_tsv)
    except Exception:
        pass


def _h5_has_structurally_valid_layout(h5_path: str, expected_cols: int) -> bool:
    try:
        if not os.path.exists(h5_path):
            return False
        with h5py.File(h5_path, "r") as handle:
            if "X" not in handle or "iid" not in handle or "bp" not in handle:
                return False
            x_shape = tuple(handle["X"].shape)
            iid_shape = tuple(handle["iid"].shape)
            bp_shape = tuple(handle["bp"].shape)
            if len(x_shape) != 2:
                return False
            if iid_shape != (x_shape[0],):
                return False
            if bp_shape != (expected_cols,):
                return False
            return int(x_shape[1]) == int(expected_cols)
    except Exception:
        return False


def create_batched_h5(
    bfile: str,
    fam: str,
    bim: str,
    out_dir: str,
    chromosomes: List[int],
    batch_size: int,
    *,
    cond_matrix: Optional[np.ndarray] = None,
    cond_key: str = "cond",
    cond_feature_names: Optional[List[str]] = None,
    overwrite: bool = False,
) -> Dict[int, int]:
    ensure_dir_exists(out_dir)
    iid_chunks = chunk_iids(fam, batch_size)
    bfile_prefix = validate_plink_inputs(bfile, fam, bim)
    prefix_fam = f"{bfile_prefix}.fam"
    explicit_fam_differs = (
        os.path.exists(prefix_fam)
        and os.path.abspath(prefix_fam) != os.path.abspath(fam)
    )

    snp_info: Dict[int, Dict[str, np.ndarray | List[str]]] = {}
    for chr_no in chromosomes:
        ids_chr, bp_chr, _ = build_snp_info(bim, [chr_no])
        snp_info[chr_no] = {"snp_ids": ids_chr, "bp": bp_chr}

    per_chr: Dict[int, int] = {}
    for chr_no in chromosomes:
        per_chr[chr_no] = len(iid_chunks)

    for bi, chunk in enumerate(iid_chunks, start=1):
        row_start = (bi - 1) * int(batch_size)
        row_stop = row_start + len(chunk)
        cond_chunk = None if cond_matrix is None else cond_matrix[row_start:row_stop]
        for chr_no in chromosomes:
            chr_dir = os.path.join(out_dir, f"chr{chr_no}")
            ensure_dir_exists(chr_dir)
            keep_tsv = os.path.join(chr_dir, f"keep_batch{bi:05d}.tsv")
            chunk.to_csv(keep_tsv, sep="\t", header=False, index=False)
            out_prefix = os.path.join(chr_dir, f"tmp_batch{bi:05d}")
            h5_path = os.path.join(chr_dir, f"batch{bi:05d}.h5")

            expected_cols = int(np.asarray(snp_info[chr_no]["bp"]).shape[0])
            expected_cond_dim = None if cond_chunk is None else int(cond_chunk.shape[1])
            is_complete = h5_is_complete(
                h5_path,
                expected_rows=len(chunk),
                expected_cols=expected_cols,
                expected_cond_dim=expected_cond_dim,
                cond_key=cond_key,
            )
            structurally_valid = (
                expected_cond_dim is None
                and explicit_fam_differs
                and _h5_has_structurally_valid_layout(h5_path, expected_cols)
            )

            if overwrite and os.path.exists(h5_path):
                try:
                    os.remove(h5_path)
                except Exception:
                    pass
                is_complete = False
                structurally_valid = False

            if is_complete:
                if temp_files_exist(out_prefix):
                    logger.warning("Found complete cache with stale PLINK temp files; cleaning and skipping: %s", h5_path)
                else:
                    logger.info("Found complete cache, skipping: %s", h5_path)
                _cleanup_temp_batch_files(out_prefix, keep_tsv)
                continue

            if structurally_valid:
                logger.info(
                    "Found structurally valid cache for %s with explicit FAM %s; "
                    "trusting existing batch layout and skipping rebuild.",
                    h5_path,
                    fam,
                )
                _cleanup_temp_batch_files(out_prefix, keep_tsv)
                continue

            if os.path.exists(h5_path) and not is_complete:
                try:
                    os.remove(h5_path)
                    logger.warning("Removed incomplete cache: %s", h5_path)
                except Exception:
                    pass

            raw_path = run_plink_recode_batch(bfile_prefix, [chr_no], keep_tsv, out_prefix)
            try:
                write_raw_to_h5_fast(
                    raw_path=raw_path,
                    h5_path=h5_path,
                    expected_rows=len(chunk),
                    bp=np.asarray(snp_info[chr_no]["bp"], dtype=np.int64),
                    snp_ids=list(snp_info[chr_no]["snp_ids"]),
                    chunk_rows=10000,
                    cond_chunk=cond_chunk,
                    cond_key=cond_key,
                    cond_feature_names=cond_feature_names,
                )
            finally:
                _cleanup_temp_batch_files(out_prefix, keep_tsv)

    return per_chr


class ChromosomeEncoderTok:
    """Load a per-chromosome conditional token-AE checkpoint and encode batches."""

    def __init__(self, chrom_no: int, model_path: str, device: torch.device, use_amp: bool = True) -> None:
        self.chrom_no = int(chrom_no)
        self.device = device

        payload = torch.load(model_path, map_location="cpu")
        state = payload.get("model_state")
        if state is None:
            raise KeyError(f"{model_path} missing model_state")

        cfg_dict = payload.get("config")
        if cfg_dict is None:
            meta = payload.get("meta", {})
            cfg_dict = meta.get("config")
        if cfg_dict is None:
            raise KeyError(f"{model_path} missing config")

        cfg = TokenAEConfig(**cfg_dict)
        model, _ = build_token_ae(cfg)
        model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

        self.ae = model
        self.cfg = cfg
        self.amp_enabled = bool(use_amp and device.type == "cuda" and cuda_autocast is not None)

    @property
    def latent_shape(self) -> Tuple[int, int]:
        return (int(self.ae.latent_length), int(self.ae.latent_dim))

    @property
    def input_length(self) -> int:
        return int(self.ae.input_length)

    @property
    def cond_dim(self) -> int:
        return int(self.ae.cond_dim)

    def encode_batch(self, batch_cpu: torch.Tensor, cond_cpu: torch.Tensor) -> torch.Tensor:
        device_is_cuda = self.device.type == "cuda"
        x_dev = batch_cpu.to(self.device, non_blocking=device_is_cuda).long()
        cond_dev = cond_cpu.to(self.device, non_blocking=device_is_cuda).float()
        amp_ctx = cuda_autocast() if (self.amp_enabled and device_is_cuda) else nullcontext()
        with torch.inference_mode():
            with amp_ctx:
                z = self.ae.encode(x_dev, cond_dev)
        out = z.detach().to("cpu").float()
        del x_dev, cond_dev, z
        return out


def encode_per_chr_batches(
    models_dir: str,
    model_pattern: str,
    h5_root: str,
    out_root: str,
    chromosomes: List[int],
    device: torch.device,
    *,
    cond_key: str = "cond",
    fallback_cond_matrix: Optional[np.ndarray] = None,
    expected_num_batches: Optional[Dict[int, int]] = None,
    encode_batch_size: int = 128,
    amp: bool = True,
    overwrite: bool = False,
) -> Dict[int, int]:
    ensure_dir_exists(out_root)
    per_chr_batches: Dict[int, int] = {}

    if fallback_cond_matrix is not None and fallback_cond_matrix.ndim != 2:
        raise ValueError(f"fallback_cond_matrix must be 2D, got shape {fallback_cond_matrix.shape}")

    for chrom_no in chromosomes:
        model_path = os.path.join(models_dir, model_pattern.format(chr=chrom_no))
        if not os.path.exists(model_path):
            logger.warning("Missing model for chr%d: %s; skipping", chrom_no, model_path)
            continue

        try:
            enc = ChromosomeEncoderTok(chrom_no, model_path, device, use_amp=amp)
        except Exception as exc:
            logger.exception("Failed to initialize encoder for chr%d from %s: %s", chrom_no, model_path, exc)
            continue

        chr_h5_dir = os.path.join(h5_root, f"chr{chrom_no}")
        if not os.path.isdir(chr_h5_dir):
            logger.warning("Missing H5 directory for chr%d: %s", chrom_no, chr_h5_dir)
            continue

        chr_out_dir = os.path.join(out_root, f"chr{chrom_no}")
        ensure_dir_exists(chr_out_dir)

        h5_files = sorted(glob.glob(os.path.join(chr_h5_dir, "batch*.h5")))
        if expected_num_batches is not None and chrom_no in expected_num_batches:
            h5_files = h5_files[: int(expected_num_batches[chrom_no])]
        if not h5_files:
            logger.warning("No H5 batches found for chr%d under %s", chrom_no, chr_h5_dir)
            continue

        per_chr_batches[chrom_no] = len(h5_files)
        row_offset = 0
        for h5_path in h5_files:
            batch_name = os.path.splitext(os.path.basename(h5_path))[0]
            out_pt = os.path.join(chr_out_dir, f"{batch_name}_latents.pt")

            with h5py.File(h5_path, "r") as handle:
                num_rows = int(handle["X"].shape[0])
                num_cols = int(handle["X"].shape[1])
                h5_cond_key = _resolve_h5_condition_key(handle, cond_key)

                if out_pt and os.path.exists(out_pt) and not overwrite:
                    row_offset += num_rows
                    logger.info("Found latent batch, skipping: %s", out_pt)
                    continue

                x = np.asarray(handle["X"][:], dtype=np.int64)
                if h5_cond_key is not None:
                    cond = np.asarray(handle[h5_cond_key][:], dtype=np.float32)
                elif fallback_cond_matrix is not None:
                    cond = np.asarray(fallback_cond_matrix[row_offset:row_offset + num_rows], dtype=np.float32)
                else:
                    raise ValueError(
                        f"{h5_path} does not contain condition vectors under `{cond_key}`/`cond`/`conditions`/`C`, "
                        "and no fallback condition matrix was provided."
                    )

            if x.shape[0] != cond.shape[0]:
                raise ValueError(
                    f"Row mismatch for {h5_path}: X has {x.shape[0]} rows but cond has {cond.shape[0]} rows"
                )
            if cond.ndim == 1:
                cond = cond[:, None]
            if cond.ndim != 2:
                raise ValueError(f"Condition tensor for {h5_path} must be 2D, got shape {cond.shape}")
            if num_cols != enc.input_length:
                raise ValueError(
                    f"Input length mismatch for chr{chrom_no} batch {h5_path}: "
                    f"H5 has {num_cols} variants but checkpoint expects {enc.input_length}"
                )
            if cond.shape[1] != enc.cond_dim:
                raise ValueError(
                    f"Condition dim mismatch for chr{chrom_no} batch {h5_path}: "
                    f"batch has {cond.shape[1]} features but checkpoint expects {enc.cond_dim}"
                )

            batch_cpu = torch.from_numpy(x)
            cond_cpu = torch.from_numpy(cond)
            if device.type == "cuda":
                batch_cpu = batch_cpu.pin_memory()
                cond_cpu = cond_cpu.pin_memory()

            parts: List[torch.Tensor] = []
            bs = int(max(1, encode_batch_size))
            for start in range(0, batch_cpu.size(0), bs):
                stop = min(batch_cpu.size(0), start + bs)
                parts.append(enc.encode_batch(batch_cpu[start:stop], cond_cpu[start:stop]))

            z_all = torch.cat(parts, dim=0)
            torch.save(z_all, out_pt)
            logger.info("Saved latents for chr%d batch %s with shape %s", chrom_no, batch_name, tuple(z_all.shape))

            row_offset += num_rows
            del z_all, parts, batch_cpu, cond_cpu, x, cond
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del enc

    return per_chr_batches


def main() -> None:
    p = argparse.ArgumentParser(
        description="Encode per-chromosome conditional token-AE latents. "
        "Output: <latents-out-root>/chr{c}/batch{XXXXX}_latents.pt  (N, T_chr, D)"
    )
    p.add_argument("--bfile", required=True)
    p.add_argument("--bim", required=True)
    p.add_argument("--fam", required=True)
    p.add_argument("--chromosomes", nargs="+", default=["all"])
    p.add_argument("--batch-size", type=int, default=12000, help="Number of individuals per H5/latent batch file")
    p.add_argument("--h5-out-root", required=True, help="Root dir for intermediate H5 caches (<root>/chr{c}/batch*.h5)")
    p.add_argument("--models-dir", required=True, help="Dir containing per-chromosome AE checkpoints")
    p.add_argument(
        "--model-pattern",
        default="ae_tok_chr{chr}.pt",
        help="Filename pattern with {chr} placeholder (default: ae_tok_chr{chr}.pt)",
    )
    p.add_argument("--latents-out-root", required=True, help="Root dir for encoded latents (<root>/chr{c}/batch*_latents.pt)")
    p.add_argument(
        "--cond-csv",
        default=None,
        help="Optional per-sample condition CSV aligned to FAM order; used for H5 creation and fallback encoding.",
    )
    p.add_argument(
        "--cond-path",
        default=None,
        help="Optional aligned condition matrix (.npy/.npz/.pt/.pth/.csv/.tsv/.txt) used as fallback when H5 batches lack conditions.",
    )
    p.add_argument(
        "--cond-key",
        default="cond",
        help="Condition dataset key to read/write inside H5 caches or archive payloads.",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--encode-batch-size", type=int, default=128, help="Sub-batch size for GPU encoding within each H5 file")
    p.add_argument("--overwrite", action="store_true", help="Rebuild existing H5 caches and latent files instead of skipping them.")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.set_defaults(amp=True)
    args = p.parse_args()

# python ' + os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')) + '/helics/condEmbed/encode_batched_AE.py --bfile ukb_allchr_val --bim ukb_allchr_val.bim --fam ukb_allchr_val.fam --chromosomes 22 --batch-size 10000 --h5-out-root ../val_h5_cache_tmp/ --models-dir ../../models/AE/ --model-pattern ae_tok_chr{chr}.pt --latents-out-root ../AE_embeddings_val/ --cond-path ../val_h5_cache_tmp/conditions.npy --cond-key cond --device cuda --encode-batch-size 128 --no-amp

    setup_logging()
    chromosomes = get_chromosomes(args.chromosomes)
    ensure_dir_exists(args.h5_out_root)
    ensure_dir_exists(args.latents_out_root)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    fam_cols = ["FID", "IID", "PAT", "MAT", "SEX", "PHENOTYPE"]
    fam_df = pd.read_csv(args.fam, sep=r"\s+", header=None, names=fam_cols)

    cond_csv_matrix: Optional[np.ndarray] = None
    cond_feature_names: Optional[List[str]] = None
    if args.cond_csv is not None:
        cond_csv_matrix, cond_feature_names = load_condition_csv(args.cond_csv)
        if cond_csv_matrix.shape[0] != len(fam_df):
            raise ValueError(
                f"Condition CSV row count {cond_csv_matrix.shape[0]} does not match FAM row count {len(fam_df)}"
            )
        logger.info(
            "Loaded condition CSV %s with shape %s",
            args.cond_csv,
            tuple(cond_csv_matrix.shape),
        )

    fallback_cond_matrix = cond_csv_matrix
    if args.cond_path is not None:
        fallback_cond_matrix = _load_condition_matrix(args.cond_path, args.cond_key)
        if fallback_cond_matrix.shape[0] != len(fam_df):
            raise ValueError(
                f"Condition matrix row count {fallback_cond_matrix.shape[0]} does not match FAM row count {len(fam_df)}"
            )
        logger.info(
            "Loaded fallback condition matrix %s with shape %s",
            args.cond_path,
            tuple(fallback_cond_matrix.shape),
        )

    per_chr_batches = create_batched_h5(
        bfile=args.bfile,
        fam=args.fam,
        bim=args.bim,
        out_dir=args.h5_out_root,
        chromosomes=chromosomes,
        batch_size=int(args.batch_size),
        cond_matrix=cond_csv_matrix,
        cond_key=args.cond_key,
        cond_feature_names=cond_feature_names,
        overwrite=bool(args.overwrite),
    )
    logger.info("H5 caches per chromosome: %s", per_chr_batches)

    per_chr_batches = encode_per_chr_batches(
        models_dir=args.models_dir,
        model_pattern=args.model_pattern,
        h5_root=args.h5_out_root,
        out_root=args.latents_out_root,
        chromosomes=chromosomes,
        device=device,
        cond_key=args.cond_key,
        fallback_cond_matrix=fallback_cond_matrix,
        expected_num_batches=per_chr_batches,
        encode_batch_size=int(args.encode_batch_size),
        amp=bool(args.amp),
        overwrite=bool(args.overwrite),
    )
    logger.info("Encoded batches per chromosome: %s", per_chr_batches)

    total_tokens = 0
    for chrom_no in sorted(per_chr_batches.keys()):
        chr_dir = os.path.join(args.latents_out_root, f"chr{chrom_no}")
        sample_files = sorted(glob.glob(os.path.join(chr_dir, "batch*_latents.pt")))
        if not sample_files:
            continue
        z = torch.load(sample_files[0], map_location="cpu")
        t_chr, d = int(z.shape[1]), int(z.shape[2])
        total_tokens += t_chr
        logger.info("chr%d: %d batches, T=%d, D=%d", chrom_no, len(sample_files), t_chr, d)
        del z

    logger.info("Total tokens across all chromosomes: %d", total_tokens)
    logger.info("Encoding complete. Latents ready for FM training.")


if __name__ == "__main__":
    main()
