#!/usr/bin/env python
"""
Conditional latent generation for USiT flow models trained by
`helics.condFM.train`.

Workflow:
1. Load a user-provided condition CSV (same feature schema as training).
2. Sample Gaussian noise at the checkpoint's latent_shape.
3. Integrate the conditional flow with classifier-free guidance, using
   the provided condition rows as sample-wise covariates.
4. De-normalize to the AE latent coordinate system (per-source or
   per-channel, mirroring `condFM/train.py`).
5. Optionally decode per chromosome using trained conditional AEs
   (`condEmbed.ae.TokenAutoencoder1D`), which require the same
   conditions that were used for generation.

This generator integrates the conditional USiT in a single flow-matching stage.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.decomposition import PCA

try:
    from ..utils import setup_logging, get_logger
    from ..condFM.SiT import SiTFlowModel
    from ..condEmbed.ae import TokenAEConfig, build_token_ae
except ImportError:
    this_dir = os.path.dirname(__file__)
    src_root = os.path.abspath(os.path.join(this_dir, "..", "..", ".."))
    if src_root not in sys.path:
        sys.path.insert(0, src_root)
    from helics.utils import setup_logging, get_logger
    from helics.condFM.SiT import SiTFlowModel
    from helics.condEmbed.ae import TokenAEConfig, build_token_ae


logger = get_logger(__name__)

torch.backends.cuda.matmul.allow_tf32 = True
if torch.cuda.is_available():
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)


# ---------------------------------------------------------------------------
# Generic utilities (mirrors `generate.py` where applicable)
# ---------------------------------------------------------------------------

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

def to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def fit_tokenwise_pca_basis(orig_latents, n_components=None, max_fit_samples=20000, seed=0):
    O = to_numpy(orig_latents).astype(np.float64)   # [N, T, D]
    N, T, D = O.shape
    if n_components is None:
        n_components = D

    if max_fit_samples is not None and N > int(max_fit_samples):
        rng = np.random.default_rng(seed)
        idx = rng.choice(N, size=int(max_fit_samples), replace=False)
        O = O[idx]
        N = O.shape[0]

    k = min(int(n_components), N, D)
    fit = []
    for t in range(T):
        pca = PCA(n_components=k, svd_solver="full")
        pca.fit(O[:, t, :])
        fit.append({
            "mean": pca.mean_.copy(),                 # [D]
            "components": pca.components_.copy(),     # [K, D]
            "explained_variance": pca.explained_variance_.copy(),
        })
    return fit


def apply_tokenwise_spectral_threshold(
    gen_latents,
    pca_fit,
    var_explained=0.99,
):
    G = to_numpy(gen_latents).astype(np.float64)     # [N, T, D]
    N, T, D = G.shape
    Gcorr = np.empty_like(G)

    for t in range(T):
        mu = pca_fit[t]["mean"]                      # [D]
        U = pca_fit[t]["components"]                 # [K, D]
        lam = pca_fit[t]["explained_variance"]       # [K]

        X = G[:, t, :] - mu                          # [N, D]
        scores = X @ U.T                             # [N, K]

        frac = np.cumsum(lam) / np.sum(lam)
        kk = int(np.searchsorted(frac, var_explained) + 1)
        kk = min(kk, U.shape[0])

        scores_corr = np.zeros_like(scores)
        scores_corr[:, :kk] = scores[:, :kk]
        Gcorr[:, t, :] = mu + scores_corr @ U

    if torch.is_tensor(gen_latents):
        return torch.from_numpy(Gcorr).to(dtype=gen_latents.dtype)
    return Gcorr.astype(np.float32, copy=False)


def make_token_offsets(chr_to_tokens: Dict[int, int]) -> Dict[int, Tuple[int, int]]:
    offsets: Dict[int, Tuple[int, int]] = {}
    start = 0
    for chrom in sorted(chr_to_tokens.keys()):
        n_tokens = int(chr_to_tokens[chrom])
        offsets[chrom] = (start, start + n_tokens)
        start += n_tokens
    return offsets


def genotype_calls_from_logits(logits: torch.Tensor) -> torch.Tensor:
    if logits.dim() != 3:
        raise ValueError(f"logits must be 3D. Got shape {tuple(logits.shape)}")
    if logits.shape[-1] == 3:
        return logits.argmax(dim=-1)
    if logits.shape[1] == 3:
        return logits.argmax(dim=1)
    raise ValueError(f"Could not infer class dimension for logits shape {tuple(logits.shape)}")


def discover_memmaps(memmap_dir: str, main_checkpoint_path: str, pattern: Optional[str] = None) -> List[str]:
    if pattern:
        memmap_paths = sorted(glob.glob(pattern), key=extract_chr)
        if memmap_paths:
            return memmap_paths
        raise FileNotFoundError(f"No memmaps matched --memmap-pattern: {pattern}")

    run_stem = checkpoint_base_stem(main_checkpoint_path)
    default_pattern = os.path.join(memmap_dir, f"{run_stem}_chr*_memmap.npy")
    memmap_paths = sorted(glob.glob(default_pattern), key=extract_chr)
    if memmap_paths:
        return memmap_paths

    fallback_pattern = os.path.join(memmap_dir, "*_chr*_memmap.npy")
    memmap_paths = sorted(glob.glob(fallback_pattern), key=extract_chr)
    if memmap_paths:
        logger.warning(
            "No memmaps matched checkpoint stem '%s'. Falling back to all chromosome memmaps in %s.",
            run_stem,
            memmap_dir,
        )
        return memmap_paths

    raise FileNotFoundError(
        f"No chromosome memmaps found in {memmap_dir}. Tried {default_pattern} and {fallback_pattern}."
    )


class MemmapLayoutUnavailable(RuntimeError):
    """Raised when discovered memmaps cannot provide the checkpoint latent layout."""


def extract_batch_num(path: str) -> int:
    basename = os.path.basename(path)
    match = re.search(r"batch(\d+)", basename)
    if match:
        return int(match.group(1))
    nums = re.findall(r"(\d+)", basename)
    return int(nums[-1]) if nums else 0


def discover_chr_latent_batches(root_dir: str) -> Dict[int, List[str]]:
    chr_batches: Dict[int, List[str]] = {}
    if not os.path.isdir(root_dir):
        return chr_batches
    for entry in sorted(os.listdir(root_dir)):
        match = re.match(r"^chr(\d+)$", entry)
        if match is None:
            continue
        chrom = int(match.group(1))
        chr_dir = os.path.join(root_dir, entry)
        files = sorted(glob.glob(os.path.join(chr_dir, "batch*_latents.pt")), key=extract_batch_num)
        if not files:
            files = sorted(glob.glob(os.path.join(chr_dir, "batch*.pt")), key=extract_batch_num)
        if files:
            chr_batches[chrom] = files
    return chr_batches


def _load_create_memmap_from_batches():
    try:
        from ..condFM.train import create_memmap_from_batches
    except ImportError:
        this_dir = os.path.dirname(__file__)
        src_root = os.path.abspath(os.path.join(this_dir, "..", "..", ".."))
        if src_root not in sys.path:
            sys.path.insert(0, src_root)
        from helics.condFM.train import create_memmap_from_batches
    return create_memmap_from_batches


def _existing_chr_batch_dir(path: Optional[str]) -> Optional[str]:
    if path is None or not str(path).strip():
        return None
    abs_path = os.path.abspath(path)
    return abs_path if discover_chr_latent_batches(abs_path) else None


def infer_ae_embeddings_dir(args: argparse.Namespace) -> str:
    candidates: List[str] = []

    def add_candidate(path: Optional[str]) -> None:
        if path is None or not str(path).strip():
            return
        abs_path = os.path.abspath(path)
        if abs_path not in candidates:
            candidates.append(abs_path)

    add_candidate(getattr(args, "ae_embeddings_dir", None))

    if args.conditions_meta_path:
        meta_dir = os.path.dirname(os.path.abspath(args.conditions_meta_path))
        add_candidate(os.path.join(os.path.dirname(meta_dir), "AE_embeddings"))

    for root_path in (args.ae_models_dir, args.memmap_dir, os.path.dirname(os.path.abspath(args.main_checkpoint_path))):
        if not root_path:
            continue
        abs_root = os.path.abspath(root_path)
        if os.path.isfile(abs_root):
            abs_root = os.path.dirname(abs_root)
        model_parent = os.path.dirname(abs_root)
        project_root = os.path.dirname(model_parent)
        add_candidate(os.path.join(project_root, "genomic_data", "AE_embeddings"))
        add_candidate(os.path.join(project_root, "AE_embeddings"))
        add_candidate(os.path.join(model_parent, "AE_embeddings"))

    for candidate in candidates:
        resolved = _existing_chr_batch_dir(candidate)
        if resolved is not None:
            return resolved

    raise FileNotFoundError(
        "Could not locate per-chromosome AE embeddings to rebuild memmaps. "
        "Tried: " + ", ".join(candidates)
    )


def rebuild_memmaps_from_ae_embeddings(
    *,
    ae_embeddings_dir: str,
    memmap_dir: str,
    main_checkpoint_path: str,
) -> List[str]:
    chr_batches = discover_chr_latent_batches(ae_embeddings_dir)
    if not chr_batches:
        raise FileNotFoundError(
            f"No chromosome latent batches found under {ae_embeddings_dir} "
            "(expected chr*/batch*_latents.pt or chr*/batch*.pt)."
        )

    os.makedirs(memmap_dir, exist_ok=True)
    create_memmap_from_batches = _load_create_memmap_from_batches()
    run_stem = checkpoint_base_stem(main_checkpoint_path)
    memmap_paths: List[str] = []

    for chrom, batch_files in sorted(chr_batches.items()):
        memmap_path = os.path.join(memmap_dir, f"{run_stem}_chr{chrom}_memmap.npy")
        shape_file = memmap_path.replace(".npy", "_shape.txt")
        if os.path.exists(memmap_path) and os.path.exists(shape_file):
            logger.info("Memmap already available for chr%s: %s", chrom, memmap_path)
        else:
            logger.info(
                "Recreating memmap for chr%s from %d AE embedding batch file(s): %s",
                chrom,
                len(batch_files),
                memmap_path,
            )
            create_memmap_from_batches(batch_files, memmap_path)
        memmap_paths.append(memmap_path)

    return sorted(memmap_paths, key=extract_chr)


def load_chromosome_layout_from_memmaps(
    memmap_paths: List[str],
    *,
    latent_shape: Tuple[int, int],
    allow_rebuild: bool,
) -> Tuple[List[int], Dict[int, np.memmap], Dict[int, int], int, int, Dict[int, Tuple[int, int]]]:
    chroms = [extract_chr(path) for path in memmap_paths]
    memmaps = {extract_chr(path): load_memmap(path) for path in memmap_paths}
    chr_tokens = {chrom: int(memmaps[chrom].shape[1]) for chrom in chroms}
    token_dims = {int(memmaps[chrom].shape[2]) for chrom in chroms}
    if len(token_dims) != 1:
        raise ValueError(f"Expected a single token_dim across chromosomes, got {sorted(token_dims)}")
    token_dim = int(next(iter(token_dims)))
    total_tokens = int(sum(chr_tokens.values()))
    ckpt_latent_length = int(latent_shape[0])
    ckpt_token_dim = int(latent_shape[1])
    if (total_tokens, token_dim) != (ckpt_latent_length, ckpt_token_dim):
        message = (
            f"Memmap-derived token layout {(total_tokens, token_dim)} does not match "
            f"checkpoint latent_shape {latent_shape}."
        )
        if allow_rebuild:
            raise MemmapLayoutUnavailable(message)
        raise ValueError(message)
    offsets = make_token_offsets(chr_tokens)
    return chroms, memmaps, chr_tokens, token_dim, total_tokens, offsets


def resolve_chromosome_layout(
    args: argparse.Namespace,
    *,
    latent_shape: Tuple[int, int],
) -> Tuple[List[int], Dict[int, np.memmap], Dict[int, int], int, int, Dict[int, Tuple[int, int]]]:
    try:
        memmap_paths = discover_memmaps(
            memmap_dir=args.memmap_dir,
            main_checkpoint_path=args.main_checkpoint_path,
            pattern=args.memmap_pattern,
        )
        return load_chromosome_layout_from_memmaps(
            memmap_paths,
            latent_shape=latent_shape,
            allow_rebuild=True,
        )
    except (FileNotFoundError, MemmapLayoutUnavailable) as exc:
        logger.warning(
            "Could not use existing chromosome memmaps (%s). Rebuilding from AE embeddings.",
            exc,
        )

    ae_embeddings_dir = infer_ae_embeddings_dir(args)
    logger.info("Using AE embeddings from %s to rebuild generation memmaps.", ae_embeddings_dir)
    memmap_paths = rebuild_memmaps_from_ae_embeddings(
        ae_embeddings_dir=ae_embeddings_dir,
        memmap_dir=args.memmap_dir,
        main_checkpoint_path=args.main_checkpoint_path,
    )
    return load_chromosome_layout_from_memmaps(
        memmap_paths,
        latent_shape=latent_shape,
        allow_rebuild=False,
    )


# ---------------------------------------------------------------------------
# Conditional I/O: CSV loading and alignment with training schema
# ---------------------------------------------------------------------------

ID_COLUMN_CANDIDATES = ("fid", "iid", "FID", "IID")


def _load_conditions_meta(conditions_meta_path: Optional[str]) -> Optional[Dict]:
    if conditions_meta_path is None:
        return None
    if not os.path.exists(conditions_meta_path):
        raise FileNotFoundError(f"conditions_meta.json not found: {conditions_meta_path}")
    with open(conditions_meta_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"conditions_meta.json at {conditions_meta_path} did not decode to a dict.")
    return payload


def load_user_conditions(
    condition_csv: str,
    *,
    expected_cond_dim: int,
    conditions_meta: Optional[Dict] = None,
    num_samples: Optional[int] = None,
    feature_names_override: Optional[List[str]] = None,
) -> Tuple[torch.Tensor, List[str], Optional[pd.DataFrame]]:
    """
    Load user-provided condition CSV and extract the covariate matrix.

    The CSV is expected to follow the same schema used by the conditional AE
    pipeline (`condEmbed.prepare_vae_data.load_condition_csv`):

      - Optional `fid`/`iid` (case-insensitive) identifier columns are dropped.
      - All remaining columns must be numeric feature columns in the same
        order used during training.
      - If `conditions_meta.json` is available, its `feature_names` is used to
        select + reorder columns so the generation schema matches training.

    Returns:
        cond_tensor:   (N, expected_cond_dim) float32 tensor (may be sliced
                       to `num_samples`).
        feature_names: List of feature column names actually used.
        id_df:         Optional DataFrame with (fid, iid) columns for the rows
                       we kept, for provenance (None if not present).
    """
    if not os.path.exists(condition_csv):
        raise FileNotFoundError(f"Condition CSV not found: {condition_csv}")

    df = pd.read_csv(condition_csv)
    if df.empty:
        raise ValueError(f"Condition CSV is empty: {condition_csv}")

    id_df: Optional[pd.DataFrame] = None
    lowered = {col.lower(): col for col in df.columns}
    if "fid" in lowered and "iid" in lowered:
        id_df = df[[lowered["fid"], lowered["iid"]]].copy()
        id_df.columns = ["fid", "iid"]

    drop_cols = [col for col in df.columns if col in ID_COLUMN_CANDIDATES]
    feat_df = df.drop(columns=drop_cols, errors="ignore")

    # Preferred ordering: explicit override > training meta > CSV order
    preferred_names: Optional[List[str]] = None
    if feature_names_override:
        preferred_names = [str(c) for c in feature_names_override]
    elif conditions_meta is not None and isinstance(conditions_meta.get("feature_names"), list):
        preferred_names = [str(c) for c in conditions_meta["feature_names"]]

    if preferred_names is not None:
        missing = [col for col in preferred_names if col not in feat_df.columns]
        if missing:
            raise ValueError(
                f"Condition CSV {condition_csv} is missing feature columns expected by training: {missing}"
            )
        extra = [col for col in feat_df.columns if col not in preferred_names]
        if extra:
            logger.info(
                "Dropping %d CSV columns not present in training feature list: %s",
                len(extra),
                extra,
            )
        feat_df = feat_df[preferred_names].copy()

    feature_names = feat_df.columns.astype(str).tolist()
    if len(feature_names) == 0:
        raise ValueError(
            f"No feature columns remain in {condition_csv} after dropping ID columns. "
            "The CSV must contain the same numeric feature columns as used during training."
        )
    if len(feature_names) != int(expected_cond_dim):
        raise ValueError(
            f"Condition CSV has {len(feature_names)} feature columns but the checkpoint "
            f"expects cond_dim={expected_cond_dim}. Make sure the CSV matches the training schema."
        )

    non_numeric = [col for col in feature_names if not pd.api.types.is_numeric_dtype(feat_df[col])]
    if non_numeric:
        raise ValueError(
            f"Condition CSV contains non-numeric feature columns: {non_numeric}. "
            "Drop any string/ID columns or convert them to numeric before generation."
        )

    matrix = feat_df.to_numpy(dtype=np.float32, copy=True)
    if np.isnan(matrix).any():
        nan_cols = [feature_names[j] for j in range(matrix.shape[1]) if np.isnan(matrix[:, j]).any()]
        raise ValueError(
            f"Condition CSV contains NaN values in columns: {nan_cols}. "
            "Impute or drop missing values before generation."
        )

    # Optional truncation to the requested number of samples
    if num_samples is not None and int(num_samples) > 0 and int(num_samples) < matrix.shape[0]:
        logger.info(
            "Truncating condition matrix from %d to --num-samples=%d rows.",
            matrix.shape[0],
            int(num_samples),
        )
        matrix = matrix[: int(num_samples)]
        if id_df is not None:
            id_df = id_df.iloc[: int(num_samples)].reset_index(drop=True)

    cond_tensor = torch.from_numpy(matrix).contiguous()
    return cond_tensor, feature_names, id_df


# ---------------------------------------------------------------------------
# AE loading and flow model loading
# ---------------------------------------------------------------------------

def load_ae_for_chr(
    ae_models_dir: str,
    chrom: int,
    device: torch.device,
    *,
    model_pattern: str = "ae_tok_chr{chr}.pt",
) -> torch.nn.Module:
    """
    Load a per-chromosome conditional token AE checkpoint. Mirrors the loader
    used in `condEmbed.encode_batched_AE.ChromosomeEncoderTok`.
    """
    ckpt_name = model_pattern.format(chr=int(chrom))
    ckpt = os.path.join(ae_models_dir, ckpt_name)
    if not os.path.exists(ckpt):
        # Backwards compatibility with the unconditional naming
        legacy_path = os.path.join(ae_models_dir, f"ae_chr{int(chrom)}.pt")
        if os.path.exists(legacy_path):
            ckpt = legacy_path
        else:
            raise FileNotFoundError(
                f"AE checkpoint not found for chr{chrom}: tried {ckpt} and {legacy_path}"
            )

    payload = torch.load(ckpt, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid AE checkpoint payload: {ckpt}")

    cfg_dict = payload.get("config")
    if cfg_dict is None:
        meta = payload.get("meta", {}) or {}
        cfg_dict = meta.get("config")
    if cfg_dict is None:
        raise KeyError(f"AE checkpoint {ckpt} is missing `config`.")

    state = payload.get("model_state") or payload.get("weights")
    if state is None:
        raise KeyError(f"AE checkpoint missing 'model_state'/'weights': {ckpt}")

    cfg = TokenAEConfig(**cfg_dict)
    ae, _ = build_token_ae(cfg)
    ae.load_state_dict(state, strict=True)
    ae.to(device)
    ae.eval()
    for param in ae.parameters():
        param.requires_grad_(False)

    logger.info(
        "Loaded AE for chr%s from %s (input_length=%d latent_length=%d latent_dim=%d cond_dim=%d)",
        chrom,
        ckpt,
        int(cfg.input_length),
        int(cfg.latent_length),
        int(cfg.latent_dim),
        int(cfg.cond_dim),
    )
    return ae


def load_flow_model(
    checkpoint_path: str,
    device: torch.device,
    *,
    use_ema: bool = True,
    hidden_dim_override: Optional[int] = None,
) -> Tuple[SiTFlowModel, Dict]:
    payload = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid checkpoint payload at {checkpoint_path}")

    model_type = str(payload.get("model_type", "")).lower()
    if model_type != "usit":
        raise ValueError(
            f"condFM generation expects model_type='usit', got '{model_type}'."
        )

    if not bool(payload.get("conditional", False)):
        raise ValueError(
            "Checkpoint is not conditional. Use `generate.py` for unconditional generation."
        )

    cond_dim = payload.get("cond_dim", None)
    if cond_dim is None:
        raise KeyError("Conditional checkpoint is missing `cond_dim`.")
    cond_dim = int(cond_dim)

    latent_shape = payload.get("latent_shape")
    if latent_shape is None or len(latent_shape) != 2:
        raise ValueError(f"Expected token latent_shape=(L,D) in checkpoint. Got {latent_shape}")
    latent_length = int(latent_shape[0])
    token_dim = int(latent_shape[1])

    sit_cfg = payload.get("sit_config", {}) or {}
    source_token_ids = payload.get("source_token_ids", None)
    num_sources = sit_cfg.get("num_sources", None)
    if source_token_ids is not None:
        source_token_ids = source_token_ids.long()
    if num_sources is not None:
        num_sources = int(num_sources)

    hidden_dim = (
        int(hidden_dim_override)
        if hidden_dim_override is not None
        else int(sit_cfg.get("hidden_dim", token_dim))
    )

    model = SiTFlowModel(
        token_dim=token_dim,
        latent_length=latent_length,
        hidden_dim=hidden_dim,
        cond_dim=cond_dim,
        num_layers=int(sit_cfg.get("num_layers", 9)),
        num_heads=int(sit_cfg.get("num_heads", 8)),
        mlp_ratio=int(sit_cfg.get("mlp_ratio", 4)),
        dropout=float(sit_cfg.get("dropout", 0.0)),
        qkv_bias=bool(sit_cfg.get("qkv_bias", False)),
        use_udit=bool(sit_cfg.get("use_udit", True)),
        source_token_ids=source_token_ids,
        num_sources=num_sources,
        use_cond_token=bool(sit_cfg.get("use_cond_token", True)),
    ).to(device)

    weights = payload.get("ema") if use_ema else payload.get("weights")
    if weights is None:
        raise KeyError("Checkpoint missing requested weights ('ema' or 'weights').")
    if any(key.startswith("module.") for key in weights.keys()):
        weights = {key.split("module.", 1)[1]: value for key, value in weights.items()}

    model.load_state_dict(weights, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, payload

def load_flow_payload_metadata(checkpoint_path: str) -> Dict:
    payload = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid checkpoint payload at {checkpoint_path}")
    model_type = str(payload.get("model_type", "")).lower()
    if model_type != "usit":
        raise ValueError(
            f"condFM generation expects model_type='usit', got '{model_type}'."
        )
    if not bool(payload.get("conditional", False)):
        raise ValueError(
            "Checkpoint is not conditional. Use `generate.py` for unconditional generation."
        )
    cond_dim = payload.get("cond_dim", None)
    if cond_dim is None:
        raise KeyError("Conditional checkpoint is missing `cond_dim`.")
    latent_shape = payload.get("latent_shape")
    if latent_shape is None or len(latent_shape) != 2:
        raise ValueError(f"Expected token latent_shape=(L,D) in checkpoint. Got {latent_shape}")
    return payload


# ---------------------------------------------------------------------------
# Normalization helpers (identical semantics to generate.py)
# ---------------------------------------------------------------------------

def get_norm_tensors(payload: Dict, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    latent_shape = payload.get("latent_shape")
    if latent_shape is None or len(latent_shape) != 2:
        raise ValueError(f"Checkpoint missing valid latent_shape. Got {latent_shape}")
    latent_length = int(latent_shape[0])
    token_dim = int(latent_shape[1])

    source_token_ids = payload.get("source_token_ids")
    per_source_mean = payload.get("per_source_mean")
    per_source_std = payload.get("per_source_std")
    channel_mean = payload.get("channel_mean")
    channel_std = payload.get("channel_std")

    if source_token_ids is not None and per_source_mean is not None and per_source_std is not None:
        sid = source_token_ids.long().view(-1)
        if sid.numel() != latent_length:
            raise ValueError(f"source_token_ids length {sid.numel()} != latent_length {latent_length}")
        mu = per_source_mean.float()[sid].unsqueeze(0)
        sd = per_source_std.float()[sid].unsqueeze(0)
    elif channel_mean is not None and channel_std is not None:
        mu = channel_mean.float().view(1, 1, token_dim).expand(1, latent_length, token_dim).contiguous()
        sd = channel_std.float().view(1, 1, token_dim).expand(1, latent_length, token_dim).contiguous()
    else:
        mu = torch.zeros(1, latent_length, token_dim, dtype=torch.float32)
        sd = torch.ones(1, latent_length, token_dim, dtype=torch.float32)

    sd = torch.clamp(sd, min=1e-6)
    return mu.to(device=device, dtype=torch.float32), sd.to(device=device, dtype=torch.float32)


def is_identity_norm(mu: torch.Tensor, sd: torch.Tensor, atol: float = 1e-6) -> bool:
    mu_cpu = mu.detach().float().cpu()
    sd_cpu = sd.detach().float().cpu()
    return bool(
        torch.allclose(mu_cpu, torch.zeros_like(mu_cpu), atol=atol, rtol=0.0)
        and torch.allclose(sd_cpu, torch.ones_like(sd_cpu), atol=atol, rtol=0.0)
    )


# ---------------------------------------------------------------------------
# Conditional flow solvers (mirror the unconditional solvers but pass (c, g))
# ---------------------------------------------------------------------------

def _model_velocity(
    model: SiTFlowModel,
    z: torch.Tensor,
    t_batch: torch.Tensor,
    cond: torch.Tensor,
    guidance_scale: float,
) -> torch.Tensor:
    """
    Evaluate the conditional velocity field. When guidance_scale != 1.0 and
    the model is conditional, the SiTFlowModel forward itself performs the
    classifier-free combination. When guidance_scale == 1.0 we just evaluate
    the conditional branch (cheaper; one forward instead of two).
    """
    if abs(float(guidance_scale) - 1.0) < 1e-8:
        return model(z, t_batch, cond)
    return model(z, t_batch, cond, guidance_scale=float(guidance_scale))


@torch.no_grad()
def solve_euler(
    model: SiTFlowModel,
    z: torch.Tensor,
    cond: torch.Tensor,
    steps: int,
    guidance_scale: float,
) -> torch.Tensor:
    if int(steps) < 1:
        return z
    batch = z.shape[0]
    dt = 1.0 / float(steps)
    for k in range(int(steps)):
        t_cur = float(k) * dt
        t_batch = torch.full((batch,), t_cur, device=z.device, dtype=z.dtype)
        v = _model_velocity(model, z, t_batch, cond, guidance_scale)
        z = z + dt * v
    return z


@torch.no_grad()
def solve_rk2(
    model: SiTFlowModel,
    z: torch.Tensor,
    cond: torch.Tensor,
    steps: int,
    guidance_scale: float,
) -> torch.Tensor:
    if int(steps) < 1:
        return z
    batch = z.shape[0]
    dt = 1.0 / float(steps)
    for k in range(int(steps)):
        t0 = float(k) * dt
        t1 = float(k + 1) * dt
        t0_batch = torch.full((batch,), t0, device=z.device, dtype=z.dtype)
        t1_batch = torch.full((batch,), t1, device=z.device, dtype=z.dtype)
        v0 = _model_velocity(model, z, t0_batch, cond, guidance_scale)
        z_euler = z + dt * v0
        v1 = _model_velocity(model, z_euler, t1_batch, cond, guidance_scale)
        z = z + 0.5 * dt * (v0 + v1)
    return z


@torch.no_grad()
def solve_dpm(
    model: SiTFlowModel,
    z: torch.Tensor,
    cond: torch.Tensor,
    steps: int,
    guidance_scale: float,
) -> torch.Tensor:
    if int(steps) < 1:
        return z
    t_steps = torch.linspace(0.0, 1.0, int(steps) + 1, device=z.device, dtype=z.dtype)
    dt = 1.0 / float(steps)
    v_prev = None
    for i in range(int(steps)):
        t_batch = torch.full((z.shape[0],), t_steps[i], device=z.device, dtype=z.dtype)
        v_pred = _model_velocity(model, z, t_batch, cond, guidance_scale)
        if i == 0:
            z = z + dt * v_pred
        else:
            z = z + dt * (1.5 * v_pred - 0.5 * v_prev)
        v_prev = v_pred
    return z


SOLVER_MAP = {
    "euler": solve_euler,
    "rk2": solve_rk2,
    "dpm": solve_dpm,
}


# ---------------------------------------------------------------------------
# Decoding + saving
# ---------------------------------------------------------------------------

def decode_per_chromosome(
    latents_cpu: torch.Tensor,
    cond_cpu: torch.Tensor,
    chroms: List[int],
    offsets: Dict[int, Tuple[int, int]],
    ae_models: Dict[int, torch.nn.Module],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[int, np.ndarray]:
    calls_by_chr: Dict[int, np.ndarray] = {}
    cond_dev = cond_cpu.to(device=device, dtype=torch.float32, non_blocking=(device.type == "cuda"))

    for chrom in chroms:
        start, end = offsets[chrom]
        zc = latents_cpu[:, start:end, :].to(
            device=device,
            dtype=torch.float32,
            non_blocking=(device.type == "cuda"),
        )
        ae = ae_models[chrom]
        with autocast_ctx(device=device, enabled=use_amp, dtype=amp_dtype):
            logits = ae.decode(zc, cond_dev)
        calls = genotype_calls_from_logits(logits).detach().cpu().numpy().astype(np.int64)
        calls_by_chr[chrom] = calls
        del zc, logits
    return calls_by_chr


def save_outputs(
    output_dir: str,
    output_prefix: str,
    latents_by_chr: Dict[int, List[torch.Tensor]],
    calls_by_chr: Optional[Dict[int, List[np.ndarray]]],
    cond_tensor: torch.Tensor,
    feature_names: List[str],
    id_df: Optional[pd.DataFrame],
    metadata: Dict,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    final_latents_by_chr: Dict[int, torch.Tensor] = {
        chrom: torch.cat(chunks, dim=0) for chrom, chunks in latents_by_chr.items()
    }
    merged_latents = torch.cat(
        [final_latents_by_chr[chrom] for chrom in sorted(final_latents_by_chr.keys())],
        dim=1,
    )

    latent_payload = {
        "latents": merged_latents,
        "latents_by_chr": final_latents_by_chr,
        "conditions": cond_tensor.detach().cpu(),
        "feature_names": list(feature_names),
        "metadata": metadata,
    }
    latent_path = os.path.join(output_dir, f"{output_prefix}_latents.pt")
    torch.save(latent_payload, latent_path)
    logger.info("Saved merged latent payload to %s", latent_path)

    for chrom, tensor in final_latents_by_chr.items():
        chr_path = os.path.join(output_dir, f"{output_prefix}_chr{chrom}_latents.pt")
        torch.save(tensor, chr_path)
        logger.info("Saved chr%s latents to %s", chrom, chr_path)

    if calls_by_chr is not None:
        for chrom, chunk_list in calls_by_chr.items():
            calls = np.concatenate(chunk_list, axis=0)
            calls_path = os.path.join(output_dir, f"{output_prefix}_chr{chrom}_calls.npy")
            np.save(calls_path, calls)
            logger.info("Saved chr%s decoded calls to %s", chrom, calls_path)

    # Write the exact conditions used for this generation so downstream
    # analyses can re-align decoded samples with their inputs.
    conditions_df = pd.DataFrame(cond_tensor.detach().cpu().numpy(), columns=list(feature_names))
    if id_df is not None and len(id_df) == len(conditions_df):
        conditions_df = pd.concat([id_df.reset_index(drop=True), conditions_df], axis=1)
    else:
        conditions_df.insert(0, "sample_id", [f"sample_{i:06d}" for i in range(len(conditions_df))])
    cond_out_path = os.path.join(output_dir, f"{output_prefix}_conditions.csv")
    conditions_df.to_csv(cond_out_path, index=False)
    logger.info("Saved generation conditions to %s", cond_out_path)


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------

def generate(args: argparse.Namespace) -> None:
    setup_logging()

    if args.seed is not None:
        random.seed(int(args.seed))
        np.random.seed(int(args.seed))
        torch.manual_seed(int(args.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args.seed))

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    amp_dtype = resolve_amp_dtype(args.amp_dtype)
    use_amp = (not args.disable_amp) and device.type == "cuda"
    solver_main = SOLVER_MAP[args.main_solver]
    guidance_scale = float(args.guidance_scale)

    logger.info(
        "Using device=%s | amp=%s dtype=%s | solver=%s steps=%d guidance=%.3f",
        device,
        use_amp,
        amp_dtype,
        args.main_solver,
        int(args.main_steps),
        guidance_scale,
    )

    # ------------------------------------------------------------------
    # Load checkpoint metadata first; instantiate the flow only if needed
    # ------------------------------------------------------------------
    main_payload = load_flow_payload_metadata(args.main_checkpoint_path)
    main_model = None

    ckpt_cond_dim = int(main_payload["cond_dim"])
    latent_shape = tuple(main_payload.get("latent_shape", ()))
    ckpt_latent_length = int(latent_shape[0])
    ckpt_token_dim = int(latent_shape[1])
    logger.info(
        "Loaded conditional USiT metadata | latent_shape=%s | cond_dim=%d | num_sources=%s",
        latent_shape,
        ckpt_cond_dim,
        str(main_payload.get("sit_config", {}).get("num_sources")),
    )

    # ------------------------------------------------------------------
    # Resolve chromosome layout from memmaps
    # ------------------------------------------------------------------
    chroms, memmaps, chr_tokens, token_dim, total_tokens, offsets = resolve_chromosome_layout(
        args,
        latent_shape=(ckpt_latent_length, ckpt_token_dim),
    )

    logger.info(
        "Chromosome layout: %s",
        ", ".join(f"chr{chrom}:{chr_tokens[chrom]}" for chrom in chroms),
    )

    spectral_fits = {
        chrom: fit_tokenwise_pca_basis(memmaps[chrom])
        for chrom in chroms
    }
    logger.info(
        "Prepared tokenwise PCA bases for spectral thresholding (var_explained=%.3f).",
        float(args.spectral_var_explained),
    )


    # ------------------------------------------------------------------
    # Load user conditions
    # ------------------------------------------------------------------
    conditions_meta = _load_conditions_meta(args.conditions_meta_path)
    if conditions_meta is not None:
        meta_cond_dim = conditions_meta.get("cond_dim", None)
        if meta_cond_dim is not None and int(meta_cond_dim) != ckpt_cond_dim:
            raise ValueError(
                f"conditions_meta.json reports cond_dim={meta_cond_dim}, but the checkpoint has "
                f"cond_dim={ckpt_cond_dim}. They must agree."
            )

    cond_tensor, feature_names, id_df = load_user_conditions(
        condition_csv=args.condition_csv,
        expected_cond_dim=ckpt_cond_dim,
        conditions_meta=conditions_meta,
        num_samples=args.num_samples,
        feature_names_override=args.feature_names,
    )
    total_samples = int(cond_tensor.shape[0])
    if total_samples == 0:
        raise ValueError("No condition rows available after loading the CSV.")
    logger.info(
        "Loaded conditions: %d samples x %d features (%s)",
        total_samples,
        len(feature_names),
        ", ".join(feature_names[:8]) + ("..." if len(feature_names) > 8 else ""),
    )
    
    existing_latent_path = os.path.join(args.output_dir, f"{args.output_prefix}_latents.pt")
    existing_latents_cpu: Optional[torch.Tensor] = None
    if os.path.exists(existing_latent_path):
        payload = torch.load(existing_latent_path, map_location="cpu")
        if not isinstance(payload, dict) or "latents" not in payload:
            raise ValueError(f"Existing latent file is invalid: {existing_latent_path}")
        existing_latents_cpu = payload["latents"].detach().cpu().float()
        if tuple(existing_latents_cpu.shape[1:]) != (total_tokens, token_dim):
            raise ValueError(
                f"Existing latents have shape {tuple(existing_latents_cpu.shape)}, expected "
                f"(N, {total_tokens}, {token_dim})."
            )
        if int(existing_latents_cpu.shape[0]) != total_samples:
            raise ValueError(
                f"Existing latents have N={existing_latents_cpu.shape[0]} but conditions CSV has "
                f"N={total_samples}. They must match."
            )
        logger.info(
            "Found existing latent payload at %s. Skipping flow sampling; will threshold and decode it.",
            existing_latent_path,
        )

    # ------------------------------------------------------------------
    # Only build the flow + norm tensors if we will actually generate
    # ------------------------------------------------------------------
    mu_main = sd_main = None
    main_has_norm = False
    if existing_latents_cpu is None:
        main_model, _ = load_flow_model(
            checkpoint_path=args.main_checkpoint_path,
            device=device,
            use_ema=(not args.use_main_model_weights),
            hidden_dim_override=args.main_hidden_dim,
        )
        mu_main, sd_main = get_norm_tensors(main_payload, device=device)
        main_has_norm = not is_identity_norm(mu_main, sd_main)
        if main_has_norm:
            logger.info("Main checkpoint normalization detected; will de-normalize after flow.")
        else:
            logger.info("No norm detected in main checkpoint; skipping de-normalization.")

    # ------------------------------------------------------------------
    # Optional per-chromosome AE models
    # ------------------------------------------------------------------
    ae_models: Optional[Dict[int, torch.nn.Module]] = None
    if args.ae_models_dir:
        ae_models = {
            chrom: load_ae_for_chr(
                args.ae_models_dir,
                chrom,
                device,
                model_pattern=args.ae_model_pattern,
            )
            for chrom in chroms
        }
        for chrom, ae in ae_models.items():
            ae_cond_dim = int(getattr(ae, "cond_dim", -1))
            if ae_cond_dim != ckpt_cond_dim:
                raise ValueError(
                    f"chr{chrom} AE has cond_dim={ae_cond_dim}, but the flow checkpoint has "
                    f"cond_dim={ckpt_cond_dim}. The AE and flow model must share the same "
                    f"conditioning schema."
                )
        logger.info("Loaded conditional AE models for chromosomes: %s", chroms)

    # ------------------------------------------------------------------
    # Sampling loop
    # ------------------------------------------------------------------
    latents_by_chr: Dict[int, List[torch.Tensor]] = {chrom: [] for chrom in chroms}
    calls_by_chr: Optional[Dict[int, List[np.ndarray]]] = (
        {chrom: [] for chrom in chroms} if ae_models is not None else None
    )

    batch_size = max(1, int(args.batch_size))
    for start in tqdm(range(0, total_samples, batch_size), desc="Generating"):
        end = min(total_samples, start + batch_size)
        batch_n = end - start
        batch_cond_cpu = cond_tensor[start:end]
        batch_cond = batch_cond_cpu.to(device=device, dtype=torch.float32, non_blocking=(device.type == "cuda"))

        if existing_latents_cpu is None:
            assert main_model is not None
            z = torch.randn((batch_n, total_tokens, token_dim), device=device, dtype=torch.float32)
            with autocast_ctx(device=device, enabled=use_amp, dtype=amp_dtype):
                z = solver_main(main_model, z, batch_cond, int(args.main_steps), guidance_scale)
            z = z.float()
            if main_has_norm:
                z = z * sd_main + mu_main
            z_cpu = z.detach().cpu()
        else:
            z_cpu = existing_latents_cpu[start:end].contiguous()
            z = None
        z_cpu_thr = torch.empty_like(z_cpu)
        for chrom in chroms:
            s_idx, e_idx = offsets[chrom]
            zc_thr = apply_tokenwise_spectral_threshold(
                z_cpu[:, s_idx:e_idx, :],
                spectral_fits[chrom],
                var_explained=float(args.spectral_var_explained),
            )
            z_cpu_thr[:, s_idx:e_idx, :] = zc_thr

        for chrom in chroms:
            s_idx, e_idx = offsets[chrom]
            latents_by_chr[chrom].append(z_cpu[:, s_idx:e_idx, :].contiguous())

        if ae_models is not None and calls_by_chr is not None:
            decoded_calls = decode_per_chromosome(
                latents_cpu=z_cpu_thr,
                cond_cpu=batch_cond_cpu,
                chroms=chroms,
                offsets=offsets,
                ae_models=ae_models,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype
            )
            for chrom in chroms:
                calls_by_chr[chrom].append(decoded_calls[chrom])

        del z, z_cpu, z_cpu_thr, batch_cond
        if device.type == "cuda":
            torch.cuda.empty_cache()

    metadata = {
        "main_checkpoint_path": args.main_checkpoint_path,
        "condition_csv": args.condition_csv,
        "conditions_meta_path": args.conditions_meta_path,
        "memmap_dir": args.memmap_dir,
        "memmap_pattern": args.memmap_pattern,
        "ae_embeddings_dir": args.ae_embeddings_dir,
        "ae_models_dir": args.ae_models_dir,
        "ae_model_pattern": args.ae_model_pattern,
        "num_samples": int(total_samples),
        "batch_size": int(batch_size),
        "main_steps": int(args.main_steps),
        "main_solver": args.main_solver,
        "guidance_scale": guidance_scale,
        "spectral_var_explained": float(args.spectral_var_explained),
        "chromosomes": chroms,
        "tokens_per_chr": chr_tokens,
        "token_dim": token_dim,
        "cond_dim": ckpt_cond_dim,
        "feature_names": list(feature_names),
        "device": str(device),
        "amp_enabled": bool(use_amp),
        "amp_dtype": args.amp_dtype,
        "seed": args.seed,
    }

    save_outputs(
        output_dir=args.output_dir,
        output_prefix=args.output_prefix,
        latents_by_chr=latents_by_chr,
        calls_by_chr=calls_by_chr,
        cond_tensor=cond_tensor,
        feature_names=feature_names,
        id_df=id_df,
        metadata=metadata,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Conditional latent generation for USiT flow models trained by condFM."
    )
    parser.add_argument("--main-checkpoint-path", type=str, required=True, help="Conditional USiT flow checkpoint")
    parser.add_argument(
        "--condition-csv",
        type=str,
        required=True,
        help="CSV of conditional covariates. Must contain the same numeric feature columns used during training "
             "(optionally with leading fid/iid ID columns, which are ignored).",
    )
    parser.add_argument(
        "--conditions-meta-path",
        type=str,
        default=None,
        help="Optional path to `conditions_meta.json` produced by the conditional AE pipeline. "
             "When provided, feature names are validated/reordered to match training.",
    )
    parser.add_argument(
        "--feature-names",
        type=str,
        nargs="+",
        default=None,
        help="Optional explicit ordered list of feature column names. Overrides `conditions_meta.json`.",
    )
    parser.add_argument("--memmap-dir", type=str, required=True, help="Directory containing chromosome memmaps")
    parser.add_argument(
        "--memmap-pattern",
        type=str,
        default=None,
        help="Optional explicit glob for chromosome memmaps. Overrides checkpoint-stem discovery.",
    )
    parser.add_argument(
        "--ae-embeddings-dir",
        type=str,
        default=None,
        help="Optional root containing per-chromosome AE latent batches (chr*/batch*_latents.pt). "
             "Used to recreate missing generation memmaps.",
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for generated outputs")
    parser.add_argument("--output-prefix", type=str, default="generated", help="Prefix for saved files")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Optional cap on the number of CSV rows to use. Defaults to all rows.",
    )
    parser.add_argument("--batch-size", type=int, default=128, help="Sampling batch size")
    parser.add_argument(
        "--spectral-var-explained",
        type=float,
        default=0.99,
        help="Tokenwise spectral thresholding level applied only in the decode path.",
    )
    parser.add_argument("--main-steps", type=int, default=25, help="ODE steps for the conditional flow")
    parser.add_argument(
        "--main-solver",
        type=str,
        default="dpm",
        choices=sorted(SOLVER_MAP.keys()),
        help="Solver for the conditional flow",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=1.0,
        help="Classifier-free guidance scale. 1.0 uses only the conditional branch (no CFG).",
    )
    parser.add_argument(
        "--ae-models-dir",
        type=str,
        default=None,
        help="Optional conditional AE directory. If provided, decoded genotype calls are also saved per chromosome.",
    )
    parser.add_argument(
        "--ae-model-pattern",
        type=str,
        default="ae_tok_chr{chr}.pt",
        help="Per-chromosome AE filename pattern with `{chr}` placeholder.",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device, e.g. cuda or cpu")
    parser.add_argument("--amp-dtype", type=str, default="bf16", help="Autocast dtype: bf16, fp16, fp32")
    parser.add_argument("--disable-amp", action="store_true", help="Disable autocast during sampling/decoding")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--use-main-model-weights",
        action="store_true",
        help="Use raw main model weights instead of EMA weights.",
    )
    parser.add_argument(
        "--main-hidden-dim",
        type=int,
        default=None,
        help="Optional hidden_dim override for older main checkpoints that did not save it.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    generate(args)


if __name__ == "__main__":
    main()
