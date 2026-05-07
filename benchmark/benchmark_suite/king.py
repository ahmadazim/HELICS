from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import BenchmarkConfig, KingThresholdConfig
from .plink_io import read_fam, write_tsv
from .shell_tools import PipelineContext, run_command, validate_required_tools


def _prefix_path(prefix: Path, suffix: str) -> Path:
    return Path(f"{prefix}{suffix}")


def _king_output_path(prefix: Path) -> Path:
    for suffix in (".kin0", ".kin"):
        candidate = _prefix_path(prefix, suffix)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing KING output for prefix {prefix}")


def _merge_for_king(ctx: PipelineContext, left_prefix: Path, right_prefix: Path, out_prefix: Path) -> Path:
    run_command(
        ctx,
        [
            ctx.config.tool_paths.plink,
            "--bfile",
            str(left_prefix),
            "--bmerge",
            str(_prefix_path(right_prefix, ".bed")),
            str(_prefix_path(right_prefix, ".bim")),
            str(_prefix_path(right_prefix, ".fam")),
            "--make-bed",
            "--out",
            str(out_prefix),
        ],
    )
    return out_prefix


def _run_king(ctx: PipelineContext, bfile_prefix: Path, out_prefix: Path) -> pd.DataFrame:
    run_command(
        ctx,
        [
            ctx.config.tool_paths.king,
            "-b",
            str(_prefix_path(bfile_prefix, ".bed")),
            "--kinship",
            "--prefix",
            str(out_prefix),
        ],
    )
    path = _king_output_path(out_prefix)
    return pd.read_csv(path, sep=r"\s+", engine="python")


def _sample_fam(fam_df: pd.DataFrame, max_samples: int, seed: int) -> pd.DataFrame:
    if len(fam_df) <= max_samples:
        return fam_df.copy()
    return fam_df.sample(n=max_samples, random_state=seed).copy()


def _subset_for_king(
    ctx: PipelineContext,
    input_prefix: Path,
    fam_df: pd.DataFrame,
    *,
    dataset_label: str,
) -> tuple[Path, set[str]]:
    max_samples = ctx.config.sample_sizes.king_max_samples
    sampled_fam = _sample_fam(fam_df, max_samples, ctx.config.random_seed)
    sampled_ids = set(sampled_fam["iid"])
    if len(sampled_fam) == len(fam_df):
        ctx.add_note(f"KING used all {len(sampled_fam)} samples from {dataset_label}.")
        return input_prefix, sampled_ids

    keep_path = ctx.config.root_dir / "king" / "_work" / f"{dataset_label}.keep.tsv"
    subset_prefix = ctx.config.root_dir / "king" / "_work" / f"{dataset_label}.subset"
    sampled_fam[["fid", "iid"]].to_csv(keep_path, sep="\t", index=False, header=False)
    run_command(
        ctx,
        [
            ctx.config.tool_paths.plink2,
            "--bfile",
            str(input_prefix),
            "--keep",
            str(keep_path),
            "--make-bed",
            "--out",
            str(subset_prefix),
        ],
    )
    ctx.add_note(f"KING subsampled {dataset_label} from {len(fam_df)} to {len(sampled_fam)} samples.")
    return subset_prefix, sampled_ids


def _classify_degree(kinship: float, thresholds: KingThresholdConfig) -> str | None:
    if pd.isna(kinship):
        return None
    if kinship >= thresholds.first_degree:
        return "1st_degree"
    if kinship >= thresholds.second_degree:
        return "2nd_degree"
    if kinship >= thresholds.third_degree:
        return "3rd_degree"
    if kinship >= thresholds.fourth_degree:
        return "4th_degree"
    return None


def _normalize_king_pairs(df: pd.DataFrame, thresholds: KingThresholdConfig) -> pd.DataFrame:
    pair = df.copy()
    rename_map = {"ID1": "iid1", "ID2": "iid2", "FID1": "fid1", "FID2": "fid2", "Kinship": "kinship", "InfType": "relationship"}
    pair = pair.rename(columns=rename_map)
    if "relationship" not in pair.columns:
        pair["relationship"] = pair["kinship"].apply(lambda value: _classify_degree(float(value), thresholds))
    else:
        pair["relationship"] = pair["relationship"].fillna(pair["kinship"].apply(lambda value: _classify_degree(float(value), thresholds)))
    return pair


def _annotate_sources(df: pd.DataFrame, synth_ids: set[str], ref_ids: set[str], ref_label: str) -> pd.DataFrame:
    out = df.copy()
    out["sample1_source"] = out["iid1"].map(lambda iid: "SYNTH" if iid in synth_ids else ref_label if iid in ref_ids else "OTHER")
    out["sample2_source"] = out["iid2"].map(lambda iid: "SYNTH" if iid in synth_ids else ref_label if iid in ref_ids else "OTHER")
    return out


def _cross_summary(df: pd.DataFrame, synth_ids: set[str], ref_ids: set[str], ref_label: str) -> pd.DataFrame:
    cross = df[
        ((df["iid1"].isin(synth_ids)) & (df["iid2"].isin(ref_ids)))
        | ((df["iid1"].isin(ref_ids)) & (df["iid2"].isin(synth_ids)))
    ].copy()
    cross["synth_iid"] = np.where(cross["iid1"].isin(synth_ids), cross["iid1"], cross["iid2"])
    synth_stats = cross.groupby("synth_iid", as_index=False).agg(
        mean_kinship=("kinship", "mean"),
        nearest_neighbor_kinship=("kinship", "max"),
    )
    counts = cross["relationship"].value_counts().to_dict()
    summary = pd.DataFrame(
        [
            {"metric": "mean_kinship_to_reference", "value": synth_stats["mean_kinship"].mean(), "reference": ref_label},
            {"metric": "mean_nearest_neighbor_kinship", "value": synth_stats["nearest_neighbor_kinship"].mean(), "reference": ref_label},
            {"metric": "n_1st_degree", "value": counts.get("1st_degree", 0), "reference": ref_label},
            {"metric": "n_2nd_degree", "value": counts.get("2nd_degree", 0), "reference": ref_label},
            {"metric": "n_3rd_degree", "value": counts.get("3rd_degree", 0), "reference": ref_label},
            {"metric": "n_4th_degree", "value": counts.get("4th_degree", 0), "reference": ref_label},
            {"metric": "n_pairs", "value": len(cross), "reference": ref_label},
        ]
    )
    return cross, summary


def _within_summary(df: pd.DataFrame, synth_ids: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    within = df[(df["iid1"].isin(synth_ids)) & (df["iid2"].isin(synth_ids))].copy()
    counts = within["relationship"].value_counts().to_dict()
    sample_stats = pd.concat(
        [
            within[["iid1", "kinship"]].rename(columns={"iid1": "iid"}),
            within[["iid2", "kinship"]].rename(columns={"iid2": "iid"}),
        ],
        ignore_index=True,
    )
    nearest = sample_stats.groupby("iid", as_index=False).agg(nearest_neighbor_kinship=("kinship", "max"))
    summary = pd.DataFrame(
        [
            {"metric": "mean_pairwise_kinship", "value": within["kinship"].mean()},
            {"metric": "mean_nearest_neighbor_kinship", "value": nearest["nearest_neighbor_kinship"].mean()},
            {"metric": "n_1st_degree", "value": counts.get("1st_degree", 0)},
            {"metric": "n_2nd_degree", "value": counts.get("2nd_degree", 0)},
            {"metric": "n_3rd_degree", "value": counts.get("3rd_degree", 0)},
            {"metric": "n_4th_degree", "value": counts.get("4th_degree", 0)},
            {"metric": "n_pairs", "value": len(within)},
        ]
    )
    return within, summary


def run_king(config: BenchmarkConfig) -> None:
    ctx = PipelineContext(config)
    validate_required_tools(ctx)

    thresholds = config.king_degree_thresholds
    king_work = config.root_dir / "king" / "_work"
    king_work.mkdir(parents=True, exist_ok=True)

    synth_ukb_fam = read_fam(config.harmonized_dir / "synth_ukb_1kg_overlap")
    ukb_fam = read_fam(config.harmonized_dir / "ukb_synth_1kg_overlap")
    synth_kg_fam = read_fam(config.harmonized_dir / "synth_ukb_1kg_overlap")
    kg_fam = read_fam(config.harmonized_dir / "1kg_synth_ukb_overlap")
    synth_triple_fam = read_fam(config.harmonized_dir / "synth_ukb_1kg_overlap")

    synth_ukb_prefix, synth_ukb_ids = _subset_for_king(
        ctx, config.harmonized_dir / "synth_ukb_1kg_overlap", synth_ukb_fam, dataset_label="synth_ukb"
    )
    ukb_prefix, ukb_ids = _subset_for_king(
        ctx, config.harmonized_dir / "ukb_synth_1kg_overlap", ukb_fam, dataset_label="ukb_reference"
    )
    synth_kg_prefix, synth_kg_ids = _subset_for_king(
        ctx, config.harmonized_dir / "synth_ukb_1kg_overlap", synth_kg_fam, dataset_label="synth_1kg"
    )
    kg_prefix, kg_ids = _subset_for_king(
        ctx, config.harmonized_dir / "1kg_synth_ukb_overlap", kg_fam, dataset_label="kg_reference"
    )
    synth_triple_prefix, synth_triple_ids = _subset_for_king(
        ctx, config.harmonized_dir / "synth_ukb_1kg_overlap", synth_triple_fam, dataset_label="synth_triple_overlap"
    )

    ukb_merge = _merge_for_king(ctx, synth_ukb_prefix, ukb_prefix, king_work / "synth_ukb_merged")
    ukb_pairs = _normalize_king_pairs(_run_king(ctx, ukb_merge, config.root_dir / "king" / "synth_vs_ukb"), thresholds)
    ukb_pairs = _annotate_sources(ukb_pairs, synth_ukb_ids, ukb_ids, "UKB")
    ukb_cross, ukb_summary = _cross_summary(ukb_pairs, synth_ukb_ids, ukb_ids, "UKB")
    write_tsv(config.root_dir / "king" / "synth_vs_ukb_kinship_pairs.tsv.gz", ukb_cross)
    write_tsv(config.root_dir / "king" / "synth_vs_ukb_summary.tsv", ukb_summary)

    kg_merge = _merge_for_king(ctx, synth_kg_prefix, kg_prefix, king_work / "synth_1kg_merged")
    kg_pairs = _normalize_king_pairs(_run_king(ctx, kg_merge, config.root_dir / "king" / "synth_vs_1kg"), thresholds)
    kg_pairs = _annotate_sources(kg_pairs, synth_kg_ids, kg_ids, "1KG")
    kg_cross, kg_summary = _cross_summary(kg_pairs, synth_kg_ids, kg_ids, "1KG")
    write_tsv(config.root_dir / "king" / "synth_vs_1kg_kinship_pairs.tsv.gz", kg_cross)
    write_tsv(config.root_dir / "king" / "synth_vs_1kg_summary.tsv", kg_summary)

    synth_within = _normalize_king_pairs(_run_king(ctx, synth_triple_prefix, config.root_dir / "king" / "synth_within"), thresholds)
    synth_pairs, synth_summary = _within_summary(synth_within, synth_triple_ids)
    write_tsv(config.root_dir / "king" / "synth_within_kinship_pairs.tsv.gz", synth_pairs)
    write_tsv(config.root_dir / "king" / "synth_within_summary.tsv", synth_summary)
    ctx.add_note(
        f"KING within-synthetic run used triple-overlap marker set with a maximum of {config.sample_sizes.king_max_samples} samples."
    )
