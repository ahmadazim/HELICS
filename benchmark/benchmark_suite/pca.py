from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import BenchmarkConfig
from .plink_io import write_tsv
from .shell_tools import PipelineContext, run_command, validate_required_tools


N_PCS = 10


def _run_reference_pca(ctx: PipelineContext, reference_name: str, ref_prefix: Path) -> Path:
    out_dir = ctx.config.root_dir / "pca"
    prune_prefix = out_dir / f"{reference_name}_reference_prune"
    pca_prefix = out_dir / f"{reference_name}_reference_pca"
    run_command(
        ctx,
        [
            ctx.config.tool_paths.plink2,
            "--bfile",
            str(ref_prefix),
            "--indep-pairwise",
            "200kb",
            "1",
            "0.5",
            "--out",
            str(prune_prefix),
        ],
    )
    run_command(
        ctx,
        [
            ctx.config.tool_paths.plink2,
            "--bfile",
            str(ref_prefix),
            "--extract",
            str(prune_prefix.with_suffix(".prune.in")),
            "--freq",
            "counts",
            "--pca",
            str(N_PCS),
            "allele-wts",
            "vcols=chrom,ref,alt",
            "--out",
            str(pca_prefix),
        ],
    )
    return pca_prefix


def _project_scores(ctx: PipelineContext, dataset_prefix: Path, extract_path: Path, pca_prefix: Path, out_prefix: Path) -> Path:
    run_command(
        ctx,
        [
            ctx.config.tool_paths.plink2,
            "--bfile",
            str(dataset_prefix),
            "--extract",
            str(extract_path),
            "--read-freq",
            str(pca_prefix.with_suffix(".acount")),
            "--score",
            str(pca_prefix.with_suffix(".eigenvec.allele")),
            "2",
            "5",
            "header-read",
            "no-mean-imputation",
            "variance-standardize",
            "--score-col-nums",
            f"6-{5 + N_PCS}",
            "--out",
            str(out_prefix),
        ],
    )
    return out_prefix.with_suffix(".sscore")


def _read_sscore(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", engine="python")
    cols = ["#FID", "IID"] + [f"PC{i}_AVG" for i in range(1, N_PCS + 1)]
    df = df[cols].rename(columns={"#FID": "FID", **{f"PC{i}_AVG": f"PC{i}" for i in range(1, N_PCS + 1)}})
    return df


def _alignment_metrics(reference_df: pd.DataFrame, synth_df: pd.DataFrame) -> pd.DataFrame:
    ref_pc = reference_df[[f"PC{i}" for i in range(1, N_PCS + 1)]].to_numpy(dtype=float)
    synth_pc = synth_df[[f"PC{i}" for i in range(1, N_PCS + 1)]].to_numpy(dtype=float)

    mu_ref = ref_pc.mean(axis=0)
    mu_synth = synth_pc.mean(axis=0)
    ref_sd = ref_pc.std(axis=0, ddof=1)
    ref_sd_safe = np.where(ref_sd == 0, 1.0, ref_sd)

    centroid_dist = float(np.linalg.norm(mu_synth - mu_ref))
    centroid_dist_std = float(np.linalg.norm((mu_synth - mu_ref) / ref_sd_safe))

    cov_ref = np.cov(ref_pc, rowvar=False)
    cov_synth = np.cov(synth_pc, rowvar=False)
    cov_fro = float(np.linalg.norm(cov_synth - cov_ref, ord="fro"))
    cov_scale = float(np.linalg.norm(cov_ref, ord="fro")) or 1.0
    cov_fro_std = cov_fro / cov_scale

    return pd.DataFrame(
        [
            {"metric": "centroid_dist", "value": centroid_dist},
            {"metric": "centroid_dist_std", "value": centroid_dist_std},
            {"metric": "cov_fro", "value": cov_fro},
            {"metric": "cov_fro_std", "value": cov_fro_std},
            {"metric": "PC_alignment", "value": centroid_dist_std + cov_fro_std},
            {"metric": "n_reference_samples", "value": len(reference_df)},
            {"metric": "n_synth_samples", "value": len(synth_df)},
        ]
    )


def _count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle if _.strip())


def _run_single_reference(
    ctx: PipelineContext,
    *,
    reference_name: str,
    reference_prefix: Path,
    synth_prefix: Path,
) -> None:
    pca_prefix = _run_reference_pca(ctx, reference_name, reference_prefix)
    extract_path = ctx.config.root_dir / "pca" / f"{reference_name}_reference_prune.prune.in"
    ref_projected = _project_scores(ctx, reference_prefix, extract_path, pca_prefix, ctx.config.root_dir / "pca" / f"{reference_name}_reference_projected")
    synth_projected = _project_scores(ctx, synth_prefix, extract_path, pca_prefix, ctx.config.root_dir / "pca" / f"{reference_name}_projected_synth")

    ref_df = _read_sscore(ref_projected)
    synth_df = _read_sscore(synth_projected)
    synth_df.to_csv(ctx.config.root_dir / "pca" / f"{reference_name}_projected_synth_pcs.tsv", sep="\t", index=False)

    metrics = _alignment_metrics(ref_df, synth_df)
    metrics = pd.concat(
        [
            metrics,
            pd.DataFrame(
                [
                    {"metric": "n_pruned_snps", "value": _count_lines(extract_path)},
                    {"metric": "reference_name", "value": reference_name},
                ]
            ),
        ],
        ignore_index=True,
    )
    write_tsv(ctx.config.root_dir / "pca" / f"{reference_name}_pc_alignment.tsv", metrics)


def run_pca(config: BenchmarkConfig) -> None:
    ctx = PipelineContext(config)
    validate_required_tools(ctx)
    _run_single_reference(
        ctx,
        reference_name="ukb",
        reference_prefix=config.harmonized_dir / "ukb_synth_1kg_overlap",
        synth_prefix=config.harmonized_dir / "synth_ukb_1kg_overlap",
    )
    _run_single_reference(
        ctx,
        reference_name="kg",
        reference_prefix=config.harmonized_dir / "1kg_synth_ukb_overlap",
        synth_prefix=config.harmonized_dir / "synth_ukb_1kg_overlap",
    )
