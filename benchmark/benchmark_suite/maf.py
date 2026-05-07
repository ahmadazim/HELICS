from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import BenchmarkConfig
from .plink_io import write_tsv
from .shell_tools import PipelineContext, run_command, validate_required_tools


def _run_freq(ctx: PipelineContext, bfile_prefix: Path, out_prefix: Path) -> Path:
    run_command(
        ctx,
        [
            ctx.config.tool_paths.plink2,
            "--bfile",
            str(bfile_prefix),
            "--freq",
            "--out",
            str(out_prefix),
        ],
    )
    return out_prefix.with_suffix(".afreq")


def _read_afreq(path: Path, dataset_name: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+")
    allele_column = None
    for candidate in ("ALT", "ALT1"):
        if candidate in df.columns:
            allele_column = candidate
            break
    if allele_column is None:
        raise ValueError(f"Unsupported .afreq schema in {path}; expected ALT or ALT1 column, saw {list(df.columns)}")
    df = df.rename(columns={"ID": "variant_id", "ALT_FREQS": "maf", allele_column: "allele"})
    df["dataset"] = dataset_name
    return df[["variant_id", "allele", "maf", "dataset"]]


def _metric_rows(merged: pd.DataFrame, comparison_label: str, reference_maf_column: str) -> list[dict]:
    rows: list[dict] = []
    subsets = {
        "all": merged,
        "lt_0.2": merged[merged[reference_maf_column] < 0.2],
        "lt_0.05": merged[merged[reference_maf_column] < 0.05],
    }
    for subset_label, subset in subsets.items():
        n_variants = int(len(subset))
        if n_variants == 0:
            r2 = np.nan
            mae = np.nan
        else:
            corr = subset["maf_synth"].corr(subset["maf_ref"])
            r2 = float(corr**2) if corr == corr else np.nan
            mae = float((subset["maf_synth"] - subset["maf_ref"]).abs().mean())
        rows.append(
            {
                "comparison": comparison_label,
                "subset": subset_label,
                "metric": "r2",
                "value": r2,
                "n_variants": n_variants,
            }
        )
        rows.append(
            {
                "comparison": comparison_label,
                "subset": subset_label,
                "metric": "mae",
                "value": mae,
                "n_variants": n_variants,
            }
        )
    return rows


def _compute_pair_metrics(
    synth_afreq: Path,
    ref_afreq: Path,
    *,
    comparison_label: str,
    output_per_variant: Path,
) -> pd.DataFrame:
    synth = _read_afreq(synth_afreq, "synth").rename(columns={"maf": "maf_synth", "allele": "allele_synth"})
    ref = _read_afreq(ref_afreq, "ref").rename(columns={"maf": "maf_ref", "allele": "allele_ref"})
    merged = synth.merge(ref, on="variant_id", how="inner", validate="one_to_one")
    aligned = merged[merged["allele_synth"] == merged["allele_ref"]].copy()
    aligned.to_csv(output_per_variant, sep="\t", index=False, compression="gzip")
    return pd.DataFrame.from_records(_metric_rows(aligned, comparison_label, "maf_ref"))


def run_maf(config: BenchmarkConfig) -> None:
    ctx = PipelineContext(config)
    validate_required_tools(ctx)

    synth_ukb = _run_freq(ctx, config.harmonized_dir / "synth_ukb_1kg_overlap", config.root_dir / "maf" / "synth_vs_ukb")
    ukb = _run_freq(ctx, config.harmonized_dir / "ukb_synth_1kg_overlap", config.root_dir / "maf" / "ukb_vs_synth")
    synth_kg = _run_freq(ctx, config.harmonized_dir / "synth_ukb_1kg_overlap", config.root_dir / "maf" / "synth_vs_1kg")
    kg = _run_freq(ctx, config.harmonized_dir / "1kg_synth_ukb_overlap", config.root_dir / "maf" / "1kg_vs_synth")

    metrics = pd.concat(
        [
            _compute_pair_metrics(
                synth_ukb,
                ukb,
                comparison_label="vs_ukb",
                output_per_variant=config.root_dir / "maf" / "maf_per_variant_vs_ukb.tsv.gz",
            ),
            _compute_pair_metrics(
                synth_kg,
                kg,
                comparison_label="vs_1kg",
                output_per_variant=config.root_dir / "maf" / "maf_per_variant_vs_1kg.tsv.gz",
            ),
        ],
        ignore_index=True,
    )
    write_tsv(config.root_dir / "maf" / "maf_metrics.tsv", metrics)
