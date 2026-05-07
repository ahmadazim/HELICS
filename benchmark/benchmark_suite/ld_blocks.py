from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import BenchmarkConfig
from .manifest import load_manifest, save_manifest
from .plink_io import write_snplist, write_tsv
from .shell_tools import PipelineContext, run_command, validate_required_tools


CLASS_THRESHOLDS = {
    "large": 100,
    "medium": 50,
    "small": 20,
}


def _parse_block_file(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, sep="\t")
        if {"CHR", "BP1", "BP2", "NSNPS", "SNPS"}.issubset(df.columns):
            use = df[["CHR", "BP1", "BP2", "NSNPS", "SNPS"]].copy()
        else:
            raise ValueError
    except Exception:
        df = pd.read_csv(path, sep=r"\s+", header=None, names=["CHR", "BP1", "BP2", "NSNPS", "SNPS"], engine="python")
        use = df[["CHR", "BP1", "BP2", "NSNPS", "SNPS"]].copy()
    use["block_id"] = path.stem
    use["snp_list"] = use["SNPS"].astype(str)
    return use.rename(columns={"CHR": "chr", "BP1": "bp1", "BP2": "bp2", "NSNPS": "nsnps_block_definition"})[
        ["chr", "block_id", "bp1", "bp2", "nsnps_block_definition", "snp_list"]
    ]


def _load_block_master(config: BenchmarkConfig) -> pd.DataFrame:
    block_files = sorted([path for path in config.ld_block_dir.iterdir() if path.is_file()])
    if not block_files:
        raise FileNotFoundError(f"No LD block files found in {config.ld_block_dir}")
    master = pd.concat([_parse_block_file(path) for path in block_files], ignore_index=True)
    write_tsv(config.metadata_dir / "ld_blocks_master.tsv.gz", master)
    return master


def _load_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing harmonization manifest: {path}")
    return pd.read_csv(path, sep="\t")


def _canonicalize_block_snps(block_master: pd.DataFrame, *manifests: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for manifest in manifests:
        for row in manifest.to_dict(orient="records"):
            mapping[str(row["canonical_id"])] = row["canonical_id"]
            variant_id_keys = [key for key in row if key.endswith("_variant_id") or key == "synth_variant_id"]
            for key in variant_id_keys:
                value = row.get(key)
                if pd.notna(value):
                    mapping[str(value)] = row["canonical_id"]
    rows: list[dict] = []
    for row in block_master.to_dict(orient="records"):
        raw_snps = [token for token in str(row["snp_list"]).split("|") if token]
        canonical = []
        for token in raw_snps:
            if token in mapping:
                canonical.append(mapping[token])
        rows.append(
            {
                **row,
                "overlap_block_snps": canonical,
            }
        )
    return pd.DataFrame(rows)


def _eligible_blocks(blocks: pd.DataFrame, overlap_manifest: pd.DataFrame) -> pd.DataFrame:
    canonical_set = set(overlap_manifest["canonical_id"])
    rows = []
    for row in blocks.to_dict(orient="records"):
        overlap = [snp for snp in row["overlap_block_snps"] if snp in canonical_set]
        rows.append(
            {
                **row,
                "overlap_snps_used": overlap,
                "n_overlap": len(overlap),
            }
        )
    return pd.DataFrame(rows)


def _sample_manifest(
    config: BenchmarkConfig,
    eligible: pd.DataFrame,
    *,
    reference_name: str,
    class_name: str,
) -> pd.DataFrame:
    manifest_path = config.root_dir / "ld_blocks" / "manifests" / f"{reference_name}_{class_name}_manifest.tsv"
    threshold = CLASS_THRESHOLDS[class_name]
    class_df = eligible[eligible["n_overlap"] > threshold].copy()

    if class_df.empty:
        out = class_df[["block_id", "chr", "bp1", "bp2"]].copy()
        out["overlap_snps_used"] = ""
        out["n_overlap"] = 0
        save_manifest(manifest_path, out)
        return out

    n_requested = getattr(config.sample_sizes, f"ld_blocks_{class_name}")
    n_take = min(n_requested, len(class_df))
    sampled = class_df.sample(n=n_take, random_state=config.random_seed).copy()
    sampled["overlap_snps_used"] = sampled["overlap_snps_used"].apply(lambda values: "|".join(values))
    sampled = sampled[["block_id", "chr", "bp1", "bp2", "overlap_snps_used", "n_overlap"]].sort_values(["chr", "bp1", "block_id"])
    save_manifest(manifest_path, sampled)
    return sampled


def _ld_matrix_path(base_prefix: Path) -> Path:
    prefix = str(base_prefix)
    candidates = [
        Path(prefix + ".unphased.vcor2"),
        Path(prefix + ".vcor2"),
        Path(prefix + ".unphased.vcor"),
        Path(prefix + ".unphased.vcor2.gz"),
        Path(prefix + ".vcor2.gz"),
        Path(prefix + ".unphased.vcor.gz"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Unable to find LD matrix output for {base_prefix}")


def _compute_ld_matrix(ctx: PipelineContext, dataset_prefix: Path, snp_list_path: Path, out_prefix: Path) -> np.ndarray:
    run_command(
        ctx,
        [
            ctx.config.tool_paths.plink2,
            "--bfile",
            str(dataset_prefix),
            "--extract",
            str(snp_list_path),
            "--r2-unphased",
            "square",
            "--out",
            str(out_prefix),
        ],
    )
    matrix_path = _ld_matrix_path(out_prefix)
    return np.loadtxt(matrix_path)


def _block_metrics(synth_matrix: np.ndarray, ref_matrix: np.ndarray) -> tuple[float, float]:
    fro = float(np.linalg.norm(synth_matrix - ref_matrix, ord="fro"))
    n_snps = max(synth_matrix.shape[0], 1)
    return fro, fro / n_snps


def _run_reference_class(
    ctx: PipelineContext,
    *,
    reference_name: str,
    class_name: str,
    manifest: pd.DataFrame,
    synth_prefix: Path,
    ref_prefix: Path,
) -> pd.DataFrame:
    rows: list[dict] = []
    work_dir = ctx.config.root_dir / "ld_blocks" / class_name
    for row in manifest.to_dict(orient="records"):
        snps = [token for token in str(row["overlap_snps_used"]).split("|") if token]
        if not snps:
            continue
        snp_list_path = work_dir / f"{reference_name}_{row['block_id']}.snplist"
        write_snplist(snp_list_path, snps)
        synth_matrix = _compute_ld_matrix(ctx, synth_prefix, snp_list_path, work_dir / f"{reference_name}_{row['block_id']}_synth")
        ref_matrix = _compute_ld_matrix(ctx, ref_prefix, snp_list_path, work_dir / f"{reference_name}_{row['block_id']}_ref")
        fro, fro_norm = _block_metrics(synth_matrix, ref_matrix)
        rows.append(
            {
                "reference": reference_name,
                "size_class": class_name,
                "block_id": row["block_id"],
                "chr": row["chr"],
                "bp1": row["bp1"],
                "bp2": row["bp2"],
                "n_overlap": len(snps),
                "frobenius": fro,
                "frobenius_norm": fro_norm,
            }
        )
    metrics = pd.DataFrame(rows)
    write_tsv(ctx.config.root_dir / "ld_blocks" / class_name / f"{reference_name}_block_metrics.tsv.gz", metrics)
    return metrics


def run_ld_blocks(config: BenchmarkConfig) -> None:
    ctx = PipelineContext(config)
    validate_required_tools(ctx)

    block_master = _load_block_master(config)
    triple_manifest = _load_manifest(config.overlap_sets_dir / "triple_overlap_manifest.tsv")

    block_master = _canonicalize_block_snps(block_master, triple_manifest)
    triple_eligible = _eligible_blocks(block_master, triple_manifest)

    all_metrics = []
    for reference_name, eligible, synth_prefix, ref_prefix in (
        (
            "ukb",
            triple_eligible,
            config.harmonized_dir / "synth_ukb_1kg_overlap",
            config.harmonized_dir / "ukb_synth_1kg_overlap",
        ),
        (
            "1kg",
            triple_eligible,
            config.harmonized_dir / "synth_ukb_1kg_overlap",
            config.harmonized_dir / "1kg_synth_ukb_overlap",
        ),
    ):
        for class_name in ("large", "medium", "small"):
            manifest = _sample_manifest(config, eligible, reference_name=reference_name, class_name=class_name)
            metrics = _run_reference_class(
                ctx,
                reference_name=reference_name,
                class_name=class_name,
                manifest=manifest,
                synth_prefix=synth_prefix,
                ref_prefix=ref_prefix,
            )
            all_metrics.append(metrics)

    combined = pd.concat(all_metrics, ignore_index=True) if all_metrics else pd.DataFrame()
    summary_index = pd.MultiIndex.from_product(
        [["ukb", "1kg"], ["large", "medium", "small"]],
        names=["reference", "size_class"],
    ).to_frame(index=False)
    if combined.empty:
        summary = summary_index.copy()
        summary["mean_frobenius"] = np.nan
        summary["mean_frobenius_norm"] = np.nan
        summary["n_blocks"] = 0
    else:
        summary = (
            combined.groupby(["reference", "size_class"], as_index=False)
            .agg(
                mean_frobenius=("frobenius", "mean"),
                mean_frobenius_norm=("frobenius_norm", "mean"),
                n_blocks=("block_id", "count"),
            )
        )
        summary = summary_index.merge(summary, on=["reference", "size_class"], how="left")
        summary["n_blocks"] = summary["n_blocks"].fillna(0).astype(int)
        summary = summary.sort_values(["reference", "size_class"])
    write_tsv(config.root_dir / "reports" / "ld_block_summary.tsv", summary)
