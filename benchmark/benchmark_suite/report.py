from __future__ import annotations

import json

import pandas as pd

from .config import BenchmarkConfig
from .plink_io import write_tsv
from .shell_tools import PipelineContext


def _maf_rows(config: BenchmarkConfig) -> list[dict]:
    metrics = pd.read_csv(config.root_dir / "maf" / "maf_metrics.tsv", sep="\t")
    rows = []
    for record in metrics.to_dict(orient="records"):
        comparison = record["comparison"].replace("vs_", "")
        row_name = f"maf_{record['metric']}_vs_{comparison}_{record['subset']}"
        rows.append({"row_name": row_name, "value": record["value"], "n_variants": record["n_variants"]})
    return rows


def _ld_rows(config: BenchmarkConfig) -> list[dict]:
    summary = pd.read_csv(config.root_dir / "reports" / "ld_block_summary.tsv", sep="\t")
    rows = []
    for record in summary.to_dict(orient="records"):
        rows.append(
            {
                "row_name": f"ld_fro_{record['size_class']}_vs_{record['reference']}",
                "value": record["mean_frobenius_norm"],
                "n_blocks": record["n_blocks"],
            }
        )
    return rows


def _king_rows(config: BenchmarkConfig) -> list[dict]:
    mapping = {
        "mean_kinship_to_reference": "king_mean_kinship",
        "mean_nearest_neighbor_kinship": "king_mean_nn_kinship",
        "n_1st_degree": "king_n_1st_deg",
        "n_2nd_degree": "king_n_2nd_deg",
        "n_3rd_degree": "king_n_3rd_deg",
        "n_4th_degree": "king_n_4th_deg",
        "mean_pairwise_kinship": "king_mean_pairwise_kinship",
    }
    rows = []
    for path, suffix in (
        (config.root_dir / "king" / "synth_vs_ukb_summary.tsv", "vs_ukb"),
        (config.root_dir / "king" / "synth_vs_1kg_summary.tsv", "vs_1kg"),
        (config.root_dir / "king" / "synth_within_summary.tsv", "within_synth"),
    ):
        summary = pd.read_csv(path, sep="\t")
        for record in summary.to_dict(orient="records"):
            base = mapping.get(record["metric"], f"king_{record['metric']}")
            rows.append({"row_name": f"{base}_{suffix}", "value": record["value"]})
    return rows


def _pca_rows(config: BenchmarkConfig) -> list[dict]:
    mapping = {
        "centroid_dist": "pc_centroid_dist",
        "centroid_dist_std": "pc_centroid_dist_std",
        "cov_fro": "pc_cov_fro",
        "cov_fro_std": "pc_cov_fro_std",
        "PC_alignment": "pc_alignment",
    }
    rows = []
    for path, suffix in (
        (config.root_dir / "pca" / "ukb_pc_alignment.tsv", "vs_ukb"),
        (config.root_dir / "pca" / "kg_pc_alignment.tsv", "vs_1kg"),
    ):
        summary = pd.read_csv(path, sep="\t")
        for record in summary.to_dict(orient="records"):
            if record["metric"] not in mapping:
                continue
            rows.append({"row_name": f"{mapping[record['metric']]}_{suffix}", "value": record["value"]})
    return rows


def run_report(config: BenchmarkConfig) -> None:
    PipelineContext(config)
    rows = _maf_rows(config) + _ld_rows(config) + _king_rows(config) + _pca_rows(config)
    summary = pd.DataFrame(rows).sort_values("row_name")
    write_tsv(config.root_dir / "reports" / "benchmark_summary.tsv", summary)
    with (config.root_dir / "reports" / "benchmark_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({row["row_name"]: row["value"] for row in rows}, handle, indent=2, sort_keys=True)
