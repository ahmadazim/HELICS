from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .config import BenchmarkConfig
from .plink_io import (
    canonical_allele,
    canonical_chr,
    complement_allele_key,
    complement_base,
    is_ambiguous_snp,
    is_biallelic_snp,
    read_bim,
    unordered_allele_key,
    write_snplist,
    write_tsv,
)
from .shell_tools import PipelineContext, run_command, validate_required_tools
from .simple_yaml import safe_load


MATCH_PRIORITY = {
    "matched_direct": 0,
    "matched_swap": 1,
    "matched_strand": 2,
    "matched_strand_swap": 3,
}


def _normalize_variant_table(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized["chr"] = normalized["chr"].map(canonical_chr)
    normalized["a1"] = normalized["a1"].map(canonical_allele)
    normalized["a2"] = normalized["a2"].map(canonical_allele)
    a1 = normalized["a1"].to_numpy()
    a2 = normalized["a2"].to_numpy()

    is_biallelic = [is_biallelic_snp(x, y) for x, y in zip(a1, a2)]
    normalized["is_biallelic"] = is_biallelic
    normalized["allele_key"] = [unordered_allele_key(x, y) for x, y in zip(a1, a2)]
    normalized["complement_allele_key"] = [
        complement_allele_key(x, y) if ok else None
        for x, y, ok in zip(a1, a2, is_biallelic)
    ]
    normalized["is_ambiguous"] = [
        is_ambiguous_snp(x, y) if ok else False
        for x, y, ok in zip(a1, a2, is_biallelic)
    ]

    normalized["bp_target"] = normalized["bp"]
    normalized["chr_target"] = normalized["chr"]
    normalized["build_failed"] = False
    return normalized


def _find_sidecar_build(prefix: Path) -> str | None:
    candidates = [
        prefix.parent / f"{prefix.name}.build.txt",
        prefix.parent / f"{prefix.name}.metadata.yaml",
        prefix.parent / f"{prefix.name}.metadata.yml",
        prefix.parent / f"{prefix.name}.metadata.json",
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        if candidate.suffix == ".txt":
            value = candidate.read_text(encoding="utf-8").strip()
            return value.lower() if value else None
        if candidate.suffix in {".yaml", ".yml"}:
            data = safe_load(candidate.read_text(encoding="utf-8")) or {}
            if "build" in data:
                return str(data["build"]).lower()
        if candidate.suffix == ".json":
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if "build" in data:
                return str(data["build"]).lower()
    return None


def _resolve_build(prefix: Path, explicit_build: str | None) -> str:
    build = explicit_build or _find_sidecar_build(prefix)
    if not build:
        raise ValueError(f"Unknown genome build for {prefix}. Set it in config or add a sidecar metadata file.")
    return build.lower()


def _liftover_chain(config: BenchmarkConfig, source_build: str, target_build: str) -> Path | None:
    if source_build == target_build:
        raise ValueError("No liftover chain needed when source and target builds are identical.")
    if source_build == "hg19" and target_build == "hg38":
        chain = config.liftover.hg19_to_hg38_chain
    elif source_build == "hg38" and target_build == "hg19":
        chain = config.liftover.hg38_to_hg19_chain
    else:
        raise ValueError(f"Unsupported build conversion: {source_build} -> {target_build}")
    if chain is None or not chain.exists():
        return None
    return chain


def _normalize_liftover_chrom(chrom: str) -> tuple[str, str]:
    text = canonical_chr(chrom)
    return text, f"chr{text}"


def _extract_liftover_hit(result: Any) -> tuple[str, int] | None:
    if result is None:
        return None
    if isinstance(result, dict):
        if "chromosome" in result and "position" in result:
            return canonical_chr(str(result["chromosome"])), int(result["position"])
        if "chrom" in result and "pos" in result:
            return canonical_chr(str(result["chrom"])), int(result["pos"])
        values = list(result.values())
        return _extract_liftover_hit(values[0] if values else None)
    if isinstance(result, (list, tuple)):
        if not result:
            return None
        first = result[0]
        if isinstance(first, (list, tuple)) and len(first) >= 2:
            return canonical_chr(str(first[0])), int(first[1])
        if len(result) >= 2 and isinstance(result[0], str):
            return canonical_chr(str(result[0])), int(result[1])
        return _extract_liftover_hit(first)
    return None


def _convert_with_liftover_package(df: pd.DataFrame, source_build: str, target_build: str, chain: Path | None) -> pd.DataFrame:
    liftover_module = importlib.import_module("liftover")
    if chain is not None:
        converter = liftover_module.ChainFile(str(chain), one_based=True)
    else:
        converter = liftover_module.get_lifter(source_build, target_build, one_based=True)

    mapped_rows: list[dict[str, object]] = []
    for row in df[["variant_id", "chr", "bp"]].itertuples(index=False):
        chrom_plain, chrom_prefixed = _normalize_liftover_chrom(str(row.chr))
        result = None
        for chrom in (chrom_plain, chrom_prefixed):
            try:
                result = converter.convert_coordinate(chrom, int(row.bp))
            except AttributeError:
                try:
                    result = converter.query(chrom, int(row.bp))
                except AttributeError:
                    try:
                        result = converter[chrom][int(row.bp)]
                    except Exception:
                        result = None
            except Exception:
                result = None
            hit = _extract_liftover_hit(result)
            if hit is not None:
                mapped_rows.append(
                    {
                        "variant_id": row.variant_id,
                        "chr_target": hit[0],
                        "bp_target": hit[1],
                    }
                )
                break
        else:
            mapped_rows.append(
                {
                    "variant_id": row.variant_id,
                    "chr_target": None,
                    "bp_target": None,
                }
            )
    return pd.DataFrame(mapped_rows)


def _convert_with_crossmap_module(
    ctx: PipelineContext,
    df: pd.DataFrame,
    *,
    dataset_name: str,
    source_build: str,
    target_build: str,
    chain: Path,
) -> pd.DataFrame:
    work_dir = ctx.config.metadata_dir / "liftover"
    work_dir.mkdir(parents=True, exist_ok=True)
    bed_path = work_dir / f"{dataset_name}.{source_build}_to_{target_build}.bed"
    out_path = work_dir / f"{dataset_name}.{source_build}_to_{target_build}.crossmap.bed"

    bed_df = pd.DataFrame(
        {
            "chrom": "chr" + df["chr"].astype(str),
            "start": df["bp"].astype(int) - 1,
            "end": df["bp"].astype(int),
            "name": df["variant_id"],
        }
    )
    bed_df.to_csv(bed_path, sep="\t", header=False, index=False)
    run_command(
        ctx,
        [
            ctx.config.tool_paths.crossmap,
            "bed",
            str(chain),
            str(bed_path),
            str(out_path),
        ],
    )
    mapped = pd.read_csv(out_path, sep="\t", header=None, names=["chrom", "start", "end", "variant_id"])
    mapped["chr_target"] = mapped["chrom"].str.replace("^chr", "", regex=True)
    mapped["bp_target"] = mapped["end"].astype(int)
    return mapped[["variant_id", "chr_target", "bp_target"]]


def _convert_to_target_build(
    ctx: PipelineContext,
    df: pd.DataFrame,
    *,
    dataset_name: str,
    source_build: str,
) -> pd.DataFrame:
    converted = df.copy()
    converted["source_build"] = source_build
    converted["target_build"] = ctx.config.target_build
    if source_build == ctx.config.target_build:
        return converted

    chain = _liftover_chain(ctx.config, source_build, ctx.config.target_build)

    try:
        mapped = _convert_with_liftover_package(converted, source_build, ctx.config.target_build, chain)
        ctx.add_note(
            f"{dataset_name} build conversion used liftover Python package ({source_build}->{ctx.config.target_build})."
        )
    except Exception as exc:
        if chain is None:
            raise RuntimeError(
                "Python liftover conversion failed and no chain file is configured for CrossMap fallback. "
                f"Original error: {exc}"
            ) from exc
        mapped = _convert_with_crossmap_module(
            ctx,
            converted,
            dataset_name=dataset_name,
            source_build=source_build,
            target_build=ctx.config.target_build,
            chain=chain,
        )
        ctx.add_note(
            f"{dataset_name} build conversion fell back to CrossMap Python module ({source_build}->{ctx.config.target_build})."
        )

    # merged = converted.merge(mapped[["variant_id", "chr_target", "bp_target"]], on="variant_id", how="left", suffixes=("", "_mapped"))
    # merged["build_failed"] = merged["bp_target"].isna()
    # merged["chr_target"] = merged["chr_target"].fillna(merged["chr"])
    # merged["bp_target"] = merged["bp_target"].fillna(-1).astype(int)
    # return merged
    merged = converted.merge(
        mapped[["variant_id", "chr_target", "bp_target"]].rename(
            columns={
                "chr_target": "chr_target_mapped",
                "bp_target": "bp_target_mapped",
            }
        ),
        on="variant_id",
        how="left",
    )
    merged["build_failed"] = merged["bp_target_mapped"].isna()
    merged["chr_target"] = merged["chr_target_mapped"]
    merged["bp_target"] = merged["bp_target_mapped"]
    merged = merged.drop(columns=["chr_target_mapped", "bp_target_mapped"])
    merged["bp_target"] = merged["bp_target"].fillna(-1).astype(int)
    return merged


def _build_reference_union(ctx: PipelineContext, ukb_df: pd.DataFrame, kg_df: pd.DataFrame) -> pd.DataFrame:
    build_map = pd.concat([ukb_df, kg_df], ignore_index=True)
    build_map.to_parquet(ctx.config.metadata_dir / "reference_union_build_map.parquet", index=False)

    valid = build_map[(~build_map["build_failed"]) & (build_map["is_biallelic"])].copy()
    valid["union_key"] = (
        valid["chr_target"].astype(str)
        + ":"
        + valid["bp_target"].astype(str)
        + ":"
        + valid["allele_key"].str.replace("|", ":", regex=False)
    )
    union_map = (
        valid.groupby(["chr_target", "bp_target", "allele_key", "complement_allele_key", "union_key"], as_index=False)
        .agg(
            sources=("source", lambda values: ",".join(sorted(set(values)))),
            variant_ids=("variant_id", lambda values: ",".join(sorted(set(map(str, values))))),
        )
    )
    union_map.to_parquet(ctx.config.metadata_dir / "reference_union_map.parquet", index=False)
    return union_map


def _orientation_reason(source_a1: str, source_a2: str, target_a1: str, target_a2: str) -> str | None:
    source_a1 = canonical_allele(source_a1)
    source_a2 = canonical_allele(source_a2)
    target_a1 = canonical_allele(target_a1)
    target_a2 = canonical_allele(target_a2)
    if source_a1 == target_a1 and source_a2 == target_a2:
        return "matched_direct"
    if source_a1 == target_a2 and source_a2 == target_a1:
        return "matched_swap"
    if complement_base(source_a1) == target_a1 and complement_base(source_a2) == target_a2:
        return "matched_strand"
    if complement_base(source_a1) == target_a2 and complement_base(source_a2) == target_a1:
        return "matched_strand_swap"
    return None


def _make_lookup(df: pd.DataFrame) -> dict[tuple[str, int], list[dict]]:
    lookup: dict[tuple[str, int], list[dict]] = {}
    cols = [
        "variant_id",
        "chr_target",
        "bp_target",
        "a1",
        "a2",
        "allele_key",
        "complement_allele_key",
    ]
    for row in df[cols].itertuples(index=False):
        record = {
            "variant_id": row.variant_id,
            "chr_target": row.chr_target,
            "bp_target": row.bp_target,
            "a1": row.a1,
            "a2": row.a2,
            "allele_key": row.allele_key,
            "complement_allele_key": row.complement_allele_key,
        }
        lookup.setdefault((str(row.chr_target), int(row.bp_target)), []).append(record)
    return lookup


def _match_against_reference(
    synth_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    *,
    reference_name: str,
) -> pd.DataFrame:
    lookup = _make_lookup(ref_df[(~ref_df["build_failed"]) & (ref_df["is_biallelic"])])
    records: list[dict] = []
    cols = [
        "variant_id",
        "chr",
        "bp",
        "chr_target",
        "bp_target",
        "a1",
        "a2",
        "build_failed",
        "is_biallelic",
        "is_ambiguous",
        "allele_key",
        "complement_allele_key",
    ]
    for row in synth_df[cols].itertuples(index=False):
        base_record = {
            "reference": reference_name,
            "synth_variant_id": row.variant_id,
            "synth_chr": row.chr,
            "synth_bp": row.bp,
            "chr_target": row.chr_target,
            "bp_target": row.bp_target,
            "synth_a1": row.a1,
            "synth_a2": row.a2,
            "reason_code": None,
            "reference_variant_id": None,
            "reference_a1": None,
            "reference_a2": None,
            "canonical_id": None,
            "match_priority": 999,
        }
        if row.build_failed:
            base_record["reason_code"] = "build_failed"
            records.append(base_record)
            continue
        if not row.is_biallelic:
            base_record["reason_code"] = "allele_mismatch"
            records.append(base_record)
            continue
        candidates = lookup.get((str(row.chr_target), int(row.bp_target)), [])
        if not candidates:
            base_record["reason_code"] = "absent_from_reference"
            records.append(base_record)
            continue
        compatible: list[dict] = []
        for candidate in candidates:
            same_alleles = candidate["allele_key"] == row.allele_key
            complement_alleles = candidate["allele_key"] == row.complement_allele_key
            if not same_alleles and not complement_alleles:
                continue
            reason = _orientation_reason(row.a1, row.a2, candidate["a1"], candidate["a2"])
            if reason is None:
                continue
            compatible.append(
                {
                    **candidate,
                    "reason_code": reason,
                    "match_priority": MATCH_PRIORITY[reason],
                }
            )
        if row.is_ambiguous and len(compatible) != 1:
            base_record["reason_code"] = "ambiguous_dropped"
            records.append(base_record)
            continue
        if not compatible:
            base_record["reason_code"] = "allele_mismatch"
            records.append(base_record)
            continue
        compatible.sort(key=lambda item: (item["match_priority"], item["variant_id"]))
        chosen = compatible[0]
        base_record.update(
            {
                "reason_code": chosen["reason_code"],
                "reference_variant_id": chosen["variant_id"],
                "reference_a1": chosen["a1"],
                "reference_a2": chosen["a2"],
                "canonical_id": (
                    f"{chosen['chr_target']}:"
                    f"{chosen['bp_target']}:"
                    f"{chosen['allele_key'].replace('|', ':')}"
                ),
                "match_priority": chosen["match_priority"],
            }
        )
        records.append(base_record)
    return pd.DataFrame.from_records(records)


def _write_audit(
    ctx: PipelineContext,
    synth_df: pd.DataFrame,
    ukb_matches: pd.DataFrame,
    kg_matches: pd.DataFrame,
) -> None:
    audit = synth_df[["variant_id", "chr", "bp", "chr_target", "bp_target", "a1", "a2", "build_failed"]].copy()
    audit = audit.rename(columns={"variant_id": "synth_variant_id"})
    audit = audit.merge(
        ukb_matches[["synth_variant_id", "reason_code", "canonical_id", "reference_variant_id"]].rename(
            columns={
                "reason_code": "ukb_reason_code",
                "canonical_id": "ukb_canonical_id",
                "reference_variant_id": "ukb_variant_id",
            }
        ),
        on="synth_variant_id",
        how="left",
    )
    audit = audit.merge(
        kg_matches[["synth_variant_id", "reason_code", "canonical_id", "reference_variant_id"]].rename(
            columns={
                "reason_code": "kg_reason_code",
                "canonical_id": "kg_canonical_id",
                "reference_variant_id": "kg_variant_id",
            }
        ),
        on="synth_variant_id",
        how="left",
    )
    union_reason = []
    for row in audit[["ukb_reason_code", "kg_reason_code", "build_failed"]].itertuples(index=False):
        ukb_reason = row.ukb_reason_code
        kg_reason = row.kg_reason_code

        if pd.notna(ukb_reason) and str(ukb_reason).startswith("matched"):
            union_reason.append(ukb_reason)
        elif pd.notna(kg_reason) and str(kg_reason).startswith("matched"):
            union_reason.append(kg_reason)
        elif row.build_failed:
            union_reason.append("build_failed")
        elif pd.notna(ukb_reason) and ukb_reason == "ambiguous_dropped":
            union_reason.append("ambiguous_dropped")
        elif pd.notna(kg_reason) and kg_reason == "ambiguous_dropped":
            union_reason.append("ambiguous_dropped")
        elif pd.notna(ukb_reason) and ukb_reason == "allele_mismatch":
            union_reason.append("allele_mismatch")
        elif pd.notna(kg_reason) and kg_reason == "allele_mismatch":
            union_reason.append("allele_mismatch")
        else:
            union_reason.append("absent_from_reference")

    audit["union_reason_code"] = union_reason
    write_tsv(ctx.config.harmonized_dir / "variant_harmonization_audit.tsv.gz", audit)


def _prepare_alignment_manifest(match_df: pd.DataFrame) -> pd.DataFrame:
    aligned = match_df[match_df["reason_code"].str.startswith("matched")].copy()
    aligned = aligned.sort_values(["chr_target", "bp_target", "canonical_id", "synth_variant_id"]).drop_duplicates(
        subset=["canonical_id"]
    )
    aligned["target_a1"] = aligned["reference_a1"]
    aligned["target_a2"] = aligned["reference_a2"]
    return aligned


def _write_alignment_files(base_dir: Path, manifest: pd.DataFrame, dataset_label: str, variant_column: str) -> dict[str, Path]:
    files = {
        "extract": base_dir / f"{dataset_label}.extract.txt",
        "rename": base_dir / f"{dataset_label}.rename.tsv",
        "a1": base_dir / f"{dataset_label}.a1.tsv",
        "flip": base_dir / f"{dataset_label}.flip.txt",
    }
    write_snplist(files["extract"], manifest[variant_column].to_list())
    rename_df = manifest[[variant_column, "canonical_id"]]
    rename_df.to_csv(files["rename"], sep="\t", index=False, header=False)
    a1_df = manifest[["canonical_id", "target_a1"]]
    a1_df.to_csv(files["a1"], sep="\t", index=False, header=False)
    strand_mask = manifest["reason_code"].isin(["matched_strand", "matched_strand_swap"])
    write_snplist(files["flip"], manifest.loc[strand_mask, variant_column].to_list())
    return files


def _build_aligned_dataset(
    ctx: PipelineContext,
    *,
    input_prefix: Path,
    output_prefix: Path,
    manifest: pd.DataFrame,
    dataset_label: str,
    variant_column: str,
) -> None:
    work_dir = ctx.config.harmonized_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    files = _write_alignment_files(work_dir, manifest, dataset_label, variant_column)

    extracted_prefix = work_dir / f"{dataset_label}.raw"
    current_prefix = extracted_prefix
    run_command(
        ctx,
        [
            ctx.config.tool_paths.plink2,
            "--bfile",
            str(input_prefix),
            "--extract",
            str(files["extract"]),
            "--make-bed",
            "--out",
            str(extracted_prefix),
        ],
    )

    if files["flip"].exists() and files["flip"].stat().st_size > 0:
        flipped_prefix = work_dir / f"{dataset_label}.flipped"
        run_command(
            ctx,
            [
                ctx.config.tool_paths.plink,
                "--bfile",
                str(current_prefix),
                "--flip",
                str(files["flip"]),
                "--make-bed",
                "--out",
                str(flipped_prefix),
            ],
        )
        current_prefix = flipped_prefix

    renamed_prefix = work_dir / f"{dataset_label}.renamed"
    run_command(
        ctx,
        [
            ctx.config.tool_paths.plink2,
            "--bfile",
            str(current_prefix),
            "--update-name",
            str(files["rename"]),
            "2",
            "1",
            "--make-bed",
            "--out",
            str(renamed_prefix),
        ],
    )

    oriented_prefix = work_dir / f"{dataset_label}.oriented"
    run_command(
        ctx,
        [
            ctx.config.tool_paths.plink,
            "--bfile",
            str(renamed_prefix),
            "--a1-allele",
            str(files["a1"]),
            "2",
            "1",
            "--make-bed",
            "--out",
            str(oriented_prefix),
        ],
    )

    sorted_pgen_prefix = work_dir / f"{dataset_label}.sorted"
    run_command(
        ctx,
        [
            ctx.config.tool_paths.plink2,
            "--bfile",
            str(oriented_prefix),
            "--sort-vars",
            "--make-pgen",
            "--out",
            str(sorted_pgen_prefix),
        ],
    )

    run_command(
        ctx,
        [
            ctx.config.tool_paths.plink2,
            "--pfile",
            str(sorted_pgen_prefix),
            "--make-bed",
            "--out",
            str(output_prefix),
        ],
    )


def _orientation_manifest_between(manifest: pd.DataFrame, source_prefix: str, target_prefix: str) -> pd.DataFrame:
    out = manifest.copy()
    source_a1 = out[f"{source_prefix}_a1"].to_numpy()
    source_a2 = out[f"{source_prefix}_a2"].to_numpy()
    target_a1 = out[f"{target_prefix}_a1"].to_numpy()
    target_a2 = out[f"{target_prefix}_a2"].to_numpy()
    out["reason_code"] = [
        _orientation_reason(sa1, sa2, ta1, ta2)
        for sa1, sa2, ta1, ta2 in zip(source_a1, source_a2, target_a1, target_a2)
    ]
    return out


def _build_pair_datasets(
    ctx: PipelineContext,
    pair_manifest: pd.DataFrame,
    *,
    synth_prefix: Path,
    ref_prefix: Path,
    synth_output_name: str,
    ref_output_name: str,
    ref_name: str,
) -> None:
    pair_manifest = pair_manifest.copy()
    pair_manifest["target_a1"] = pair_manifest["reference_a1"]
    pair_manifest["target_a2"] = pair_manifest["reference_a2"]
    pair_manifest.to_csv(ctx.config.overlap_sets_dir / f"{ref_name}_pair_manifest.tsv", sep="\t", index=False)
    _build_aligned_dataset(
        ctx,
        input_prefix=synth_prefix,
        output_prefix=ctx.config.harmonized_dir / synth_output_name,
        manifest=pair_manifest,
        dataset_label=f"{ref_name}_synth",
        variant_column="synth_variant_id",
    )
    _build_aligned_dataset(
        ctx,
        input_prefix=ref_prefix,
        output_prefix=ctx.config.harmonized_dir / ref_output_name,
        manifest=pair_manifest.rename(columns={"reference_variant_id": "dataset_variant_id"}).assign(
            target_a1=pair_manifest["reference_a1"],
            target_a2=pair_manifest["reference_a2"],
            reason_code="matched_direct",
        ),
        dataset_label=f"{ref_name}_ref",
        variant_column="dataset_variant_id",
    )


def run_harmonize(config: BenchmarkConfig) -> None:
    ctx = PipelineContext(config)
    validate_required_tools(ctx)

    ukb_build = _resolve_build(config.ukb_prefix, config.ukb_build)
    kg_build = _resolve_build(config.kg_prefix, config.kg_build)
    synth_build = _resolve_build(config.synthetic_prefix, config.synthetic_build)

    ukb_df = _convert_to_target_build(
        ctx,
        _normalize_variant_table(read_bim(config.ukb_prefix, source="ukb", build=ukb_build)),
        dataset_name="ukb",
        source_build=ukb_build,
    )
    kg_df = _convert_to_target_build(
        ctx,
        _normalize_variant_table(read_bim(config.kg_prefix, source="1kg", build=kg_build)),
        dataset_name="1kg",
        source_build=kg_build,
    )
    synth_df = _convert_to_target_build(
        ctx,
        _normalize_variant_table(read_bim(config.synthetic_prefix, source="synthetic", build=synth_build)),
        dataset_name="synthetic",
        source_build=synth_build,
    )

    union_map = _build_reference_union(ctx, ukb_df, kg_df)
    union_lookup_df = union_map.rename(columns={"chr_target": "chr_target", "bp_target": "bp_target"})
    ukb_matches = _match_against_reference(synth_df, ukb_df, reference_name="ukb")
    kg_matches = _match_against_reference(synth_df, kg_df, reference_name="1kg")
    _write_audit(ctx, synth_df, ukb_matches, kg_matches)

    ukb_pair = _prepare_alignment_manifest(ukb_matches)
    kg_pair = _prepare_alignment_manifest(kg_matches)
    union_overlap = sorted(set(ukb_pair["canonical_id"]).union(set(kg_pair["canonical_id"])))

    write_snplist(ctx.config.overlap_sets_dir / "synth_vs_ukb_overlap.snplist", ukb_pair["canonical_id"].tolist())
    write_snplist(ctx.config.overlap_sets_dir / "synth_vs_1kg_overlap.snplist", kg_pair["canonical_id"].tolist())
    write_snplist(ctx.config.overlap_sets_dir / "synth_vs_union_overlap.snplist", union_overlap)

    ctx.set_overlap_count("synth_vs_ukb", len(ukb_pair))
    ctx.set_overlap_count("synth_vs_1kg", len(kg_pair))
    ctx.set_overlap_count("synth_vs_union", len(union_overlap))

    _build_pair_datasets(
        ctx,
        ukb_pair,
        synth_prefix=config.synthetic_prefix,
        ref_prefix=config.ukb_prefix,
        synth_output_name="synth_ukb_overlap",
        ref_output_name="ukb_synth_overlap",
        ref_name="ukb",
    )
    _build_pair_datasets(
        ctx,
        kg_pair,
        synth_prefix=config.synthetic_prefix,
        ref_prefix=config.kg_prefix,
        synth_output_name="synth_1kg_overlap",
        ref_output_name="1kg_synth_overlap",
        ref_name="1kg",
    )

    triple = (
        ukb_pair[
            [
                "canonical_id",
                "synth_variant_id",
                "reference_variant_id",
                "reference_a1",
                "reference_a2",
                "chr_target",
                "bp_target",
            ]
        ]
        .rename(
            columns={
                "reference_variant_id": "ukb_variant_id",
                "reference_a1": "ukb_a1",
                "reference_a2": "ukb_a2",
            }
        )
        .merge(
            kg_pair[["canonical_id", "reference_variant_id", "reference_a1", "reference_a2"]].rename(
                columns={
                    "reference_variant_id": "kg_variant_id",
                    "reference_a1": "kg_a1",
                    "reference_a2": "kg_a2",
                }
            ),
            on="canonical_id",
            how="inner",
        )
    )
    triple["target_a1"] = triple["ukb_a1"]
    triple["target_a2"] = triple["ukb_a2"]
    triple["reason_code"] = "matched_direct"
    triple.to_csv(ctx.config.overlap_sets_dir / "triple_overlap_manifest.tsv", sep="\t", index=False)
    ctx.set_overlap_count("synth_ukb_1kg_triple", len(triple))

    _build_aligned_dataset(
        ctx,
        input_prefix=config.synthetic_prefix,
        output_prefix=ctx.config.harmonized_dir / "synth_ukb_1kg_overlap",
        manifest=triple.assign(reason_code="matched_direct"),
        dataset_label="triple_synth",
        variant_column="synth_variant_id",
    )
    _build_aligned_dataset(
        ctx,
        input_prefix=config.ukb_prefix,
        output_prefix=ctx.config.harmonized_dir / "ukb_synth_1kg_overlap",
        manifest=triple.rename(columns={"ukb_variant_id": "dataset_variant_id"}).assign(
            target_a1=triple["ukb_a1"],
            target_a2=triple["ukb_a2"],
            reason_code="matched_direct",
        ),
        dataset_label="triple_ukb",
        variant_column="dataset_variant_id",
    )

    kg_triple = triple.rename(columns={"kg_variant_id": "dataset_variant_id"}).assign(
        synth_a1=triple["kg_a1"],
        synth_a2=triple["kg_a2"],
        reference_a1=triple["ukb_a1"],
        reference_a2=triple["ukb_a2"],
    )
    kg_triple["reason_code"] = [
        _orientation_reason(sa1, sa2, ra1, ra2)
        for sa1, sa2, ra1, ra2 in zip(
            kg_triple["synth_a1"].to_numpy(),
            kg_triple["synth_a2"].to_numpy(),
            kg_triple["reference_a1"].to_numpy(),
            kg_triple["reference_a2"].to_numpy(),
        )
    ]
    kg_triple["target_a1"] = kg_triple["reference_a1"]
    kg_triple["target_a2"] = kg_triple["reference_a2"]
    _build_aligned_dataset(
        ctx,
        input_prefix=config.kg_prefix,
        output_prefix=ctx.config.harmonized_dir / "1kg_synth_ukb_overlap",
        manifest=kg_triple,
        dataset_label="triple_1kg",
        variant_column="dataset_variant_id",
    )

    ctx.add_note(f"reference_union_variants={len(union_lookup_df)}")
