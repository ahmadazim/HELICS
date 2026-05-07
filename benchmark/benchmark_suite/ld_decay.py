from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import BenchmarkConfig
from .manifest import load_manifest, save_manifest
from .plink_io import write_snplist, write_tsv
from .shell_tools import PipelineContext, run_command, validate_required_tools


# -----------------------------
# Configuration helpers
# -----------------------------


def _cfg_value(config: BenchmarkConfig, dotted_name: str, default):
    cur = config
    for part in dotted_name.split("."):
        if hasattr(cur, part):
            cur = getattr(cur, part)
        elif isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def _ld_decay_params(config: BenchmarkConfig) -> dict[str, int | bool]:
    return {
        "n_bins": int(_cfg_value(config, "ld_decay.n_bins", 25)),
        "min_distance_bp": int(_cfg_value(config, "ld_decay.min_distance_bp", 1_000)),
        "max_distance_bp": int(_cfg_value(config, "ld_decay.max_distance_bp", 100_000_000)),
        "target_pairs_per_bin": int(_cfg_value(config, "ld_decay.target_pairs_per_bin", 10_000)),
        "max_sampling_attempts_per_bin": int(_cfg_value(config, "ld_decay.max_sampling_attempts_per_bin", 500_000)),
        "strict_triple": bool(_cfg_value(config, "ld_decay.strict_triple", True)),
        "pairwise_vs_ukb": bool(_cfg_value(config, "ld_decay.pairwise_vs_ukb", True)),
        "pairwise_vs_1kg": bool(_cfg_value(config, "ld_decay.pairwise_vs_1kg", True)),
    }


# -----------------------------
# Manifest / overlap loading
# -----------------------------


def _triple_manifest(config: BenchmarkConfig) -> pd.DataFrame:
    path = config.overlap_sets_dir / "triple_overlap_manifest.tsv"
    if not path.exists():
        raise FileNotFoundError(f"Missing triple overlap manifest: {path}")
    df = pd.read_csv(path, sep="\t")
    required = {"canonical_id", "chr_target", "bp_target"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Triple overlap manifest missing columns: {sorted(missing)}")
    return df


def _available_variants_for_comparison(config: BenchmarkConfig, comparison_set: str) -> pd.DataFrame:
    if comparison_set not in {"triple", "synth_ukb", "synth_1kg"}:
        raise ValueError(f"Unknown comparison_set: {comparison_set}")
    df = _triple_manifest(config)[["canonical_id", "chr_target", "bp_target"]].copy()

    df = df.rename(columns={"canonical_id": "snp", "chr_target": "chr", "bp_target": "bp"})
    df["chr"] = df["chr"].astype(str)
    df["bp"] = df["bp"].astype(int)
    df = df.drop_duplicates(subset=["snp"]).sort_values(["chr", "bp", "snp"]).reset_index(drop=True)
    return df


# -----------------------------
# Distance bins
# -----------------------------


def _build_bins(min_distance_bp: int, max_distance_bp: int, n_bins: int) -> list[tuple[int, int]]:
    if min_distance_bp <= 0:
        raise ValueError("min_distance_bp must be > 0")
    if max_distance_bp <= min_distance_bp:
        raise ValueError("max_distance_bp must be > min_distance_bp")
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    edges = np.unique(np.logspace(np.log10(min_distance_bp), np.log10(max_distance_bp), num=n_bins + 1).astype(int))
    if len(edges) < 2:
        raise ValueError("Distance bin construction failed; edges collapsed.")
    bins = [(int(left), int(right)) for left, right in zip(edges[:-1], edges[1:]) if right > left]
    if not bins:
        raise ValueError("No valid distance bins were created.")
    return bins


# -----------------------------
# Pair sampling
# -----------------------------


@dataclass
class _ChrData:
    chr_name: str
    snps: np.ndarray
    bp: np.ndarray


def _split_by_chromosome(variants: pd.DataFrame) -> list[_ChrData]:
    out: list[_ChrData] = []
    for chr_name, sub in variants.groupby("chr", sort=True):
        sub = sub.sort_values(["bp", "snp"]).reset_index(drop=True)
        out.append(
            _ChrData(
                chr_name=str(chr_name),
                snps=sub["snp"].to_numpy(dtype=object),
                bp=sub["bp"].to_numpy(dtype=np.int64),
            )
        )
    return out


def _chromosome_weights(chr_blocks: list[_ChrData]) -> np.ndarray:
    sizes = np.array([len(block.snps) for block in chr_blocks], dtype=float)
    if sizes.sum() == 0:
        raise ValueError("No variants available for chromosome weighting.")
    return sizes / sizes.sum()


def _sample_pairs_for_bin(
    *,
    rng: np.random.Generator,
    chr_blocks: list[_ChrData],
    chr_weights: np.ndarray,
    bin_id: int,
    bin_left: int,
    bin_right: int,
    target_pairs: int,
    max_attempts: int,
    existing_pairs: set[tuple[str, str]],
) -> tuple[pd.DataFrame, dict[str, int]]:
    pairs: list[dict] = []
    attempts = 0
    n_duplicate = 0
    n_no_partner = 0
    n_self = 0
    n_chr_empty = 0

    while len(pairs) < target_pairs and attempts < max_attempts:
        attempts += 1
        chr_idx = int(rng.choice(len(chr_blocks), p=chr_weights))
        block = chr_blocks[chr_idx]
        n = len(block.snps)
        if n < 2:
            n_chr_empty += 1
            continue

        i = int(rng.integers(0, n))
        pos_i = int(block.bp[i])

        # Sample only to the right to avoid duplicate symmetric pairs.
        left_idx = int(np.searchsorted(block.bp, pos_i + bin_left, side="left"))
        right_idx = int(np.searchsorted(block.bp, pos_i + bin_right, side="left"))

        if right_idx <= left_idx:
            n_no_partner += 1
            continue

        j = int(rng.integers(left_idx, right_idx))
        if j == i:
            n_self += 1
            continue

        snp1 = str(block.snps[i])
        snp2 = str(block.snps[j])
        if snp1 == snp2:
            n_self += 1
            continue

        # Canonicalize
        if snp1 < snp2:
            pair_key = (snp1, snp2)
            bp1, bp2 = int(block.bp[i]), int(block.bp[j])
        else:
            pair_key = (snp2, snp1)
            bp1, bp2 = int(block.bp[j]), int(block.bp[i])

        if pair_key in existing_pairs:
            n_duplicate += 1
            continue

        dist = abs(bp2 - bp1)
        if not (bin_left <= dist < bin_right):
            # Defensive check; should not happen.
            n_no_partner += 1
            continue

        existing_pairs.add(pair_key)
        pairs.append(
            {
                "pair_id": f"{pair_key[0]}__{pair_key[1]}__bin{bin_id}",
                "chr": block.chr_name,
                "snp1": pair_key[0],
                "bp1": bp1,
                "snp2": pair_key[1],
                "bp2": bp2,
                "distance_bp": dist,
                "bin_id": int(bin_id),
                "bin_left_bp": int(bin_left),
                "bin_right_bp": int(bin_right),
            }
        )

    diagnostics = {
        "attempts": attempts,
        "sampled": len(pairs),
        "duplicate_rejections": n_duplicate,
        "no_partner_rejections": n_no_partner,
        "self_rejections": n_self,
        "chr_empty_rejections": n_chr_empty,
    }
    return pd.DataFrame(pairs), diagnostics


def _create_pair_manifest_for_comparison(config: BenchmarkConfig, comparison_set: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    params = _ld_decay_params(config)
    rng = np.random.default_rng(config.random_seed)

    variants = _available_variants_for_comparison(config, comparison_set)
    chr_blocks = _split_by_chromosome(variants)
    if not chr_blocks:
        raise ValueError(f"No variants available for comparison_set={comparison_set}")

    chr_weights = _chromosome_weights(chr_blocks)
    bins = _build_bins(
        min_distance_bp=params["min_distance_bp"],
        max_distance_bp=params["max_distance_bp"],
        n_bins=params["n_bins"],
    )

    manifests: list[pd.DataFrame] = []
    diag_rows: list[dict] = []
    existing_pairs: set[tuple[str, str]] = set()

    for bin_id, (left, right) in enumerate(bins, start=1):
        sampled, diag = _sample_pairs_for_bin(
            rng=rng,
            chr_blocks=chr_blocks,
            chr_weights=chr_weights,
            bin_id=bin_id,
            bin_left=left,
            bin_right=right,
            target_pairs=int(params["target_pairs_per_bin"]),
            max_attempts=int(params["max_sampling_attempts_per_bin"]),
            existing_pairs=existing_pairs,
        )
        if not sampled.empty:
            sampled["comparison_set"] = comparison_set
            manifests.append(sampled)

        diag_rows.append(
            {
                "comparison_set": comparison_set,
                "bin_id": bin_id,
                "bin_left_bp": left,
                "bin_right_bp": right,
                "target_pairs": int(params["target_pairs_per_bin"]),
                "sampled_pairs": int(len(sampled)),
                **diag,
            }
        )

    manifest = pd.concat(manifests, ignore_index=True) if manifests else pd.DataFrame(
        columns=[
            "pair_id",
            "chr",
            "snp1",
            "bp1",
            "snp2",
            "bp2",
            "distance_bp",
            "bin_id",
            "bin_left_bp",
            "bin_right_bp",
            "comparison_set",
        ]
    )
    diagnostics = pd.DataFrame(diag_rows)
    return manifest, diagnostics


def _manifest_path(config: BenchmarkConfig, comparison_set: str) -> Path:
    return config.root_dir / "ld_decay" / f"{comparison_set}_ld_decay_pair_manifest.tsv.gz"


def _diag_manifest_path(config: BenchmarkConfig, comparison_set: str) -> Path:
    return config.root_dir / "ld_decay" / f"{comparison_set}_ld_decay_sampling_diagnostics.tsv"


def _load_or_create_pair_manifest(config: BenchmarkConfig, comparison_set: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = _manifest_path(config, comparison_set)
    diag_path = _diag_manifest_path(config, comparison_set)

    existing = load_manifest(path)
    if existing is not None:
        for col in ("bp1", "bp2", "distance_bp", "bin_id", "bin_left_bp", "bin_right_bp"):
            existing[col] = existing[col].astype(int)
        if "comparison_set" not in existing.columns:
            existing["comparison_set"] = comparison_set
        existing_diag = pd.read_csv(diag_path, sep="\t") if diag_path.exists() else pd.DataFrame()
        return existing, existing_diag

    created, diagnostics = _create_pair_manifest_for_comparison(config, comparison_set)
    save_manifest(path, created)
    write_tsv(diag_path, diagnostics)
    return created, diagnostics


def _top_up_manifest_if_needed(
    config: BenchmarkConfig,
    comparison_set: str,
    manifest: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    params = _ld_decay_params(config)
    target_pairs = int(params["target_pairs_per_bin"])
    max_attempts = int(params["max_sampling_attempts_per_bin"])

    bins = _build_bins(
        min_distance_bp=int(params["min_distance_bp"]),
        max_distance_bp=int(params["max_distance_bp"]),
        n_bins=int(params["n_bins"]),
    )
    variants = _available_variants_for_comparison(config, comparison_set)
    available_snps = set(variants["snp"].tolist())

    # Keep only pairs whose SNPs are still available.
    valid_manifest = manifest[
        manifest["snp1"].isin(available_snps) & manifest["snp2"].isin(available_snps)
    ].copy()

    chr_blocks = _split_by_chromosome(variants)
    chr_weights = _chromosome_weights(chr_blocks)
    rng = np.random.default_rng(config.random_seed)
    existing_pairs = set(zip(valid_manifest["snp1"].astype(str), valid_manifest["snp2"].astype(str)))

    new_rows: list[pd.DataFrame] = []
    diag_rows: list[dict] = []

    for bin_id, (left, right) in enumerate(bins, start=1):
        current_n = int((valid_manifest["bin_id"] == bin_id).sum())
        needed = max(0, target_pairs - current_n)
        if needed == 0:
            diag_rows.append(
                {
                    "comparison_set": comparison_set,
                    "bin_id": bin_id,
                    "bin_left_bp": left,
                    "bin_right_bp": right,
                    "target_pairs": target_pairs,
                    "sampled_pairs": current_n,
                    "attempts": 0,
                    "duplicate_rejections": 0,
                    "no_partner_rejections": 0,
                    "self_rejections": 0,
                    "chr_empty_rejections": 0,
                    "topped_up": 0,
                }
            )
            continue

        sampled, diag = _sample_pairs_for_bin(
            rng=rng,
            chr_blocks=chr_blocks,
            chr_weights=chr_weights,
            bin_id=bin_id,
            bin_left=left,
            bin_right=right,
            target_pairs=needed,
            max_attempts=max_attempts,
            existing_pairs=existing_pairs,
        )
        if not sampled.empty:
            sampled["comparison_set"] = comparison_set
            new_rows.append(sampled)

        diag_rows.append(
            {
                "comparison_set": comparison_set,
                "bin_id": bin_id,
                "bin_left_bp": left,
                "bin_right_bp": right,
                "target_pairs": target_pairs,
                "sampled_pairs": current_n + len(sampled),
                **diag,
                "topped_up": len(sampled),
            }
        )

    if new_rows:
        valid_manifest = pd.concat([valid_manifest] + new_rows, ignore_index=True)
        valid_manifest = valid_manifest.drop_duplicates(subset=["pair_id"]).sort_values(
            ["bin_id", "chr", "bp1", "bp2", "pair_id"]
        ).reset_index(drop=True)

    diagnostics = pd.DataFrame(diag_rows)
    save_manifest(_manifest_path(config, comparison_set), valid_manifest)
    write_tsv(_diag_manifest_path(config, comparison_set), diagnostics)
    return valid_manifest, diagnostics


# -----------------------------
# Genotype export / matrix handling
# -----------------------------


def _cache_prefix(config: BenchmarkConfig, comparison_set: str, dataset_name: str) -> Path:
    cache_dir = config.root_dir / "ld_decay" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{comparison_set}_{dataset_name}_sampled"


def _sampled_snplist_path(config: BenchmarkConfig, comparison_set: str) -> Path:
    return config.root_dir / "ld_decay" / f"{comparison_set}_sampled_snps.txt"


def _export_traw(ctx: PipelineContext, dataset_prefix: Path, snp_list_path: Path, out_prefix: Path) -> Path:
    run_command(
        ctx,
        [
            ctx.config.tool_paths.plink2,
            "--bfile",
            str(dataset_prefix),
            "--extract",
            str(snp_list_path),
            "--export",
            "A-transpose",
            "--out",
            str(out_prefix),
        ],
    )
    return out_prefix.with_suffix(".traw")


def _traw_to_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+")
    sample_cols = [col for col in df.columns if col not in {"CHR", "SNP", "(C)M", "POS", "COUNTED", "ALT"}]
    matrix = df.set_index("SNP")[sample_cols]
    return matrix


def _load_or_export_matrix(
    ctx: PipelineContext,
    comparison_set: str,
    dataset_name: str,
    dataset_prefix: Path,
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    snp_list = sorted(set(manifest["snp1"]).union(set(manifest["snp2"])))
    snp_list_path = _sampled_snplist_path(ctx.config, comparison_set)
    write_snplist(snp_list_path, snp_list)

    out_prefix = _cache_prefix(ctx.config, comparison_set, dataset_name)
    traw_path = out_prefix.with_suffix(".traw")
    if not traw_path.exists():
        traw_path = _export_traw(ctx, dataset_prefix, snp_list_path, out_prefix)
    return _traw_to_matrix(traw_path)


# -----------------------------
# LD computation
# -----------------------------


def _standardize_matrix(matrix: pd.DataFrame) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    values = matrix.astype(float).to_numpy()
    snp_names = matrix.index.astype(str).tolist()

    means = np.nanmean(values, axis=1)
    stds = np.nanstd(values, axis=1, ddof=1)
    nonmissing = np.sum(~np.isnan(values), axis=1)

    stats = pd.DataFrame(
        {
            "snp": snp_names,
            "mean": means,
            "sd": stds,
            "n_nonmissing": nonmissing,
            "is_monomorphic_or_bad": (stds == 0) | np.isnan(stds) | (nonmissing < 2),
        }
    )

    z = values.copy()
    good = ~stats["is_monomorphic_or_bad"].to_numpy()
    z[good, :] = (z[good, :] - means[good, None]) / stds[good, None]
    z[~good, :] = np.nan
    return z, snp_names, stats


def _pairwise_r2_fast(matrix: pd.DataFrame, manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    z, snp_names, snp_stats = _standardize_matrix(matrix)
    index_map = {snp: i for i, snp in enumerate(snp_names)}

    rows: list[dict] = []
    missing_reasons: list[dict] = []

    for row in manifest.to_dict(orient="records"):
        snp1 = str(row["snp1"])
        snp2 = str(row["snp2"])

        if snp1 not in index_map or snp2 not in index_map:
            rows.append({"pair_id": row["pair_id"], "ld": np.nan})
            missing_reasons.append({"pair_id": row["pair_id"], "missing_reason": "snp_absent"})
            continue

        i = index_map[snp1]
        j = index_map[snp2]

        x = z[i]
        y = z[j]

        if np.isnan(x).all() or np.isnan(y).all():
            rows.append({"pair_id": row["pair_id"], "ld": np.nan})
            missing_reasons.append({"pair_id": row["pair_id"], "missing_reason": "monomorphic"})
            continue

        mask = np.isfinite(x) & np.isfinite(y)
        n = int(mask.sum())
        if n < 2:
            rows.append({"pair_id": row["pair_id"], "ld": np.nan})
            missing_reasons.append({"pair_id": row["pair_id"], "missing_reason": "too_few_nonmissing"})
            continue

        # Dot product of standardized vectors on common nonmissing samples.
        # Use n-1 denominator to match sample correlation.
        r = float(np.dot(x[mask], y[mask]) / (n - 1))
        ld = r * r
        rows.append({"pair_id": row["pair_id"], "ld": ld})
        missing_reasons.append({"pair_id": row["pair_id"], "missing_reason": None})

    return pd.DataFrame(rows), snp_stats


def _dataset_ld(
    ctx: PipelineContext,
    comparison_set: str,
    dataset_name: str,
    dataset_prefix: Path,
    manifest: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    matrix = _load_or_export_matrix(ctx, comparison_set, dataset_name, dataset_prefix, manifest)
    pair_ld, snp_stats = _pairwise_r2_fast(matrix, manifest)
    pair_ld = pair_ld.rename(columns={"ld": f"{dataset_name}_ld"})
    snp_stats["dataset"] = dataset_name
    snp_stats["comparison_set"] = comparison_set
    return pair_ld, snp_stats


# -----------------------------
# Summaries
# -----------------------------


def _safe_se(series: pd.Series) -> float:
    s = pd.to_numeric(series, errors="coerce")
    n = int(s.notna().sum())
    if n <= 1:
        return np.nan
    return float(s.std(ddof=1) / np.sqrt(n))


def _safe_sd(series: pd.Series) -> float:
    s = pd.to_numeric(series, errors="coerce")
    n = int(s.notna().sum())
    if n <= 1:
        return np.nan
    return float(s.std(ddof=1))


def _summarize_by_bin(merged: pd.DataFrame) -> pd.DataFrame:
    grouped = merged.groupby(["comparison_set", "bin_id", "bin_left_bp", "bin_right_bp"], as_index=False).agg(
        mean_distance_bp=("distance_bp", "mean"),
        median_distance_bp=("distance_bp", "median"),
        n_pairs_manifest=("pair_id", "count"),
        synth_mean_ld=("synth_ld", "mean"),
        synth_se_ld=("synth_ld", _safe_se),
        synth_sd_ld=("synth_ld", _safe_sd),
        n_pairs_synth=("synth_ld", lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())),
        ukb_mean_ld=("ukb_ld", "mean"),
        ukb_se_ld=("ukb_ld", _safe_se),
        ukb_sd_ld=("ukb_ld", _safe_sd),
        n_pairs_ukb=("ukb_ld", lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())),
        kg_mean_ld=("kg_ld", "mean"),
        kg_se_ld=("kg_ld", _safe_se),
        kg_sd_ld=("kg_ld", _safe_sd),
        n_pairs_kg=("kg_ld", lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())),
        n_chr=("chr", lambda s: int(pd.Series(s).nunique())),
    )
    grouped = grouped.sort_values(["comparison_set", "bin_id"]).reset_index(drop=True)
    return grouped


def _bin_diagnostics(merged: pd.DataFrame) -> pd.DataFrame:
    out = merged.groupby(["comparison_set", "bin_id", "bin_left_bp", "bin_right_bp"], as_index=False).agg(
        mean_distance_bp=("distance_bp", "mean"),
        median_distance_bp=("distance_bp", "median"),
        min_distance_bp=("distance_bp", "min"),
        max_distance_bp=("distance_bp", "max"),
        n_pairs_manifest=("pair_id", "count"),
        n_pairs_synth=("synth_ld", lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())),
        n_pairs_ukb=("ukb_ld", lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())),
        n_pairs_kg=("kg_ld", lambda s: int(pd.to_numeric(s, errors="coerce").notna().sum())),
        n_chr=("chr", lambda s: int(pd.Series(s).nunique())),
    )
    out["frac_missing_synth"] = 1.0 - out["n_pairs_synth"] / out["n_pairs_manifest"].clip(lower=1)
    out["frac_missing_ukb"] = 1.0 - out["n_pairs_ukb"] / out["n_pairs_manifest"].clip(lower=1)
    out["frac_missing_kg"] = 1.0 - out["n_pairs_kg"] / out["n_pairs_manifest"].clip(lower=1)
    return out.sort_values(["comparison_set", "bin_id"]).reset_index(drop=True)


# -----------------------------
# Main runner
# -----------------------------


def _comparison_datasets(config: BenchmarkConfig, comparison_set: str) -> dict[str, Path]:
    if comparison_set == "triple":
        return {
            "synth": config.harmonized_dir / "synth_ukb_1kg_overlap",
            "ukb": config.harmonized_dir / "ukb_synth_1kg_overlap",
            "kg": config.harmonized_dir / "1kg_synth_ukb_overlap",
        }
    if comparison_set == "synth_ukb":
        return {
            "synth": config.harmonized_dir / "synth_ukb_1kg_overlap",
            "ukb": config.harmonized_dir / "ukb_synth_1kg_overlap",
        }
    if comparison_set == "synth_1kg":
        return {
            "synth": config.harmonized_dir / "synth_ukb_1kg_overlap",
            "kg": config.harmonized_dir / "1kg_synth_ukb_overlap",
        }
    raise ValueError(f"Unknown comparison_set: {comparison_set}")


def _run_one_comparison(ctx: PipelineContext, comparison_set: str) -> None:
    manifest, _ = _load_or_create_pair_manifest(ctx.config, comparison_set)
    manifest, _ = _top_up_manifest_if_needed(ctx.config, comparison_set, manifest)

    datasets = _comparison_datasets(ctx.config, comparison_set)

    synth_ld = ukb_ld = kg_ld = None
    snp_stats_frames: list[pd.DataFrame] = []

    if "synth" in datasets:
        synth_ld, synth_stats = _dataset_ld(ctx, comparison_set, "synth", datasets["synth"], manifest)
        snp_stats_frames.append(synth_stats)
    if "ukb" in datasets:
        ukb_ld, ukb_stats = _dataset_ld(ctx, comparison_set, "ukb", datasets["ukb"], manifest)
        snp_stats_frames.append(ukb_stats)
    if "kg" in datasets:
        kg_ld, kg_stats = _dataset_ld(ctx, comparison_set, "kg", datasets["kg"], manifest)
        snp_stats_frames.append(kg_stats)

    merged = manifest.copy()
    if synth_ld is not None:
        merged = merged.merge(synth_ld, on="pair_id", how="left")
    else:
        merged["synth_ld"] = np.nan
    if ukb_ld is not None:
        merged = merged.merge(ukb_ld, on="pair_id", how="left")
    else:
        merged["ukb_ld"] = np.nan
    if kg_ld is not None:
        merged = merged.merge(kg_ld, on="pair_id", how="left")
    else:
        merged["kg_ld"] = np.nan

    # Pair-level output
    write_tsv(ctx.config.root_dir / "ld_decay" / f"{comparison_set}_pair_ld_values.tsv.gz", merged)

    # Summary + diagnostics
    summary = _summarize_by_bin(merged)
    diagnostics = _bin_diagnostics(merged)

    write_tsv(ctx.config.root_dir / "ld_decay" / f"{comparison_set}_ld_decay_summary.tsv", summary)
    write_tsv(ctx.config.root_dir / "ld_decay" / f"{comparison_set}_ld_decay_bin_diagnostics.tsv", diagnostics)

    if snp_stats_frames:
        snp_stats = pd.concat(snp_stats_frames, ignore_index=True)
        write_tsv(ctx.config.root_dir / "ld_decay" / f"{comparison_set}_snp_stats.tsv.gz", snp_stats)

    ctx.add_note(
        f"ld_decay[{comparison_set}] n_pairs={len(manifest)} "
        f"bins={summary['bin_id'].nunique() if not summary.empty else 0}"
    )


def run_ld_decay(config: BenchmarkConfig) -> None:
    ctx = PipelineContext(config)
    validate_required_tools(ctx)

    params = _ld_decay_params(config)
    comparison_sets: list[str] = []
    if params["strict_triple"]:
        comparison_sets.append("triple")
    if params["pairwise_vs_ukb"]:
        comparison_sets.append("synth_ukb")
    if params["pairwise_vs_1kg"]:
        comparison_sets.append("synth_1kg")

    if not comparison_sets:
        raise ValueError("No LD decay comparison sets enabled.")

    for comparison_set in comparison_sets:
        _run_one_comparison(ctx, comparison_set)