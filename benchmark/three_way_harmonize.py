#!/usr/bin/env python3
"""
harmonize_three_plink.py

Strictly harmonize three PLINK BED/BIM/FAM datasets to a shared build and
shared biallelic SNP set.

What it does:
  1. Takes three PLINK prefixes and their genome builds.
  2. Uses CrossMap to lift coordinates to a target build when needed.
  3. Intersects variants by target CHR:BP and allele pair.
  4. Allows A1/A2 swaps and strand complements.
  5. Uses the first dataset as canonical allele coding.
  6. Writes three harmonized PLINK datasets with identical BIM files.
  7. Computes pairwise A1-frequency / MAF correspondence checks.

Requirements:
  - plink2
  - CrossMap
  - pandas, numpy, bed_reader

Example:
  python harmonize_three_plink.py \
    --prefixes /path/synth /path/train /path/val \
    --names synth train val \
    --builds hg19 hg38 hg38 \
    --target-build hg38 \
    --chain hg19:hg38:/path/hg19ToHg38.over.chain.gz \
    --outdir /path/harmonized_out \
    --threads 16
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    from bed_reader import open_bed
except ImportError as e:
    raise ImportError("Install bed_reader first: pip install bed-reader") from e


VALID_ALLELES = {"A", "C", "G", "T"}
COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


def run(cmd: List[str]) -> None:
    sys.stderr.write("[run] " + " ".join(map(str, cmd)) + "\n")
    sys.stderr.flush()
    p = subprocess.run(cmd)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {p.returncode}: {' '.join(map(str, cmd))}")


def plink_file(prefix: Path, ext: str) -> Path:
    return Path(str(prefix) + ext)


def hardlink_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def norm_chr(x: str) -> str:
    x = str(x)
    if x.lower().startswith("chr"):
        x = x[3:]
    return x


def chr_sort_value(x: str) -> int:
    x = norm_chr(x)
    if x.isdigit():
        return int(x)
    return {"X": 23, "Y": 24, "XY": 25, "MT": 26, "M": 26}.get(x.upper(), 10_000)


def allele_key(a1: str, a2: str) -> str:
    return ":".join(sorted([a1, a2]))


def comp_allele(a: str) -> str:
    return COMP[a]


def comp_key(a1: str, a2: str) -> str:
    return allele_key(comp_allele(a1), comp_allele(a2))


def read_bim(prefix: Path) -> pd.DataFrame:
    path = plink_file(prefix, ".bim")
    x = pd.read_csv(path, sep=r"\s+", header=None, dtype=str)
    if x.shape[1] != 6:
        raise ValueError(f"{path} does not have 6 BIM columns")
    x.columns = ["CHR", "SNP", "CM", "BP", "A1", "A2"]
    x["row"] = np.arange(len(x), dtype=np.int64)
    x["CHR"] = x["CHR"].map(norm_chr)
    x["BP"] = x["BP"].astype(int)
    x["A1"] = x["A1"].str.upper()
    x["A2"] = x["A2"].str.upper()
    return x


def validate_plink_prefix(prefix: Path) -> None:
    for ext in [".bed", ".bim", ".fam"]:
        if not plink_file(prefix, ext).exists():
            raise FileNotFoundError(plink_file(prefix, ext))


def parse_chains(items: List[str]) -> Dict[Tuple[str, str], Path]:
    chains = {}
    for item in items:
        parts = item.split(":", 2)
        if len(parts) != 3:
            raise ValueError(f"Bad --chain entry: {item}. Expected from_build:to_build:/path/chain.gz")
        src, dst, path = parts
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        chains[(src, dst)] = path
    return chains


def liftover_bim(
    bim: pd.DataFrame,
    *,
    build: str,
    target_build: str,
    chain_map: Dict[Tuple[str, str], Path],
    outdir: Path,
    name: str,
    crossmap: str,
) -> pd.DataFrame:
    x = bim.copy()
    x["CHR_TARGET"] = x["CHR"]
    x["BP_TARGET"] = x["BP"]
    x["LIFTOVER_STATUS"] = "same_build"

    if build == target_build:
        return x

    key = (build, target_build)
    if key not in chain_map:
        raise ValueError(f"No chain provided for {build}->{target_build}. Add --chain {build}:{target_build}:/path/file.chain.gz")

    bed_in = outdir / f"{name}.for_liftover.bed"
    bed_out = outdir / f"{name}.lifted.bed"

    bed = pd.DataFrame({
        "chr": "chr" + x["CHR"].astype(str).str.replace("^chr", "", regex=True),
        "start0": x["BP"].astype(int) - 1,
        "end1": x["BP"].astype(int),
        "row": x["row"].astype(str),
    })
    bed.to_csv(bed_in, sep="\t", header=False, index=False)

    run([crossmap, "bed", str(chain_map[key]), str(bed_in), str(bed_out)])

    if not bed_out.exists() or bed_out.stat().st_size == 0:
        raise RuntimeError(f"CrossMap produced no lifted records for {name}")

    lifted = pd.read_csv(bed_out, sep=r"\s+", header=None, dtype=str)
    if lifted.shape[1] < 4:
        raise RuntimeError(f"Unexpected CrossMap BED output format: {bed_out}")

    lifted = lifted.iloc[:, :4].copy()
    lifted.columns = ["CHR_TARGET", "start0", "end1", "row"]
    lifted["row"] = lifted["row"].astype(int)
    lifted["CHR_TARGET"] = lifted["CHR_TARGET"].map(norm_chr)
    lifted["BP_TARGET"] = lifted["end1"].astype(int)

    duplicated_rows = lifted["row"].duplicated(keep=False)
    if duplicated_rows.any():
        dup_path = outdir / f"{name}.duplicated_liftover_rows.tsv"
        lifted.loc[duplicated_rows].to_csv(dup_path, sep="\t", index=False)
        raise ValueError(f"{name}: CrossMap produced multiple mappings for some rows. See {dup_path}")

    x = x.drop(columns=["CHR_TARGET", "BP_TARGET", "LIFTOVER_STATUS"])
    x = x.merge(
        lifted[["row", "CHR_TARGET", "BP_TARGET"]],
        on="row",
        how="left",
    )
    x["LIFTOVER_STATUS"] = np.where(x["BP_TARGET"].notna(), "lifted", "unmapped")
    x["CHR_TARGET"] = x["CHR_TARGET"].fillna(x["CHR"])
    x["BP_TARGET"] = x["BP_TARGET"].fillna(x["BP"]).astype(int)
    return x


def prepare_variant_table(x: pd.DataFrame, name: str, outdir: Path) -> pd.DataFrame:
    y = x.copy()

    valid = (
        y["A1"].isin(VALID_ALLELES)
        & y["A2"].isin(VALID_ALLELES)
        & (y["A1"] != y["A2"])
        & (y["LIFTOVER_STATUS"] != "unmapped")
    )
    dropped = y.loc[~valid].copy()
    if len(dropped):
        dropped.to_csv(outdir / f"{name}.dropped_invalid_or_unmapped.tsv", sep="\t", index=False)

    y = y.loc[valid].copy()

    y["DIRECT_KEY"] = (
        y["CHR_TARGET"].astype(str)
        + ":"
        + y["BP_TARGET"].astype(str)
        + ":"
        + y.apply(lambda r: allele_key(r["A1"], r["A2"]), axis=1)
    )

    y["COMP_KEY"] = (
        y["CHR_TARGET"].astype(str)
        + ":"
        + y["BP_TARGET"].astype(str)
        + ":"
        + y.apply(lambda r: comp_key(r["A1"], r["A2"]), axis=1)
    )

    return y


def build_canonical(canon: pd.DataFrame, name: str, outdir: Path) -> pd.DataFrame:
    c = canon.copy()

    c["CANON_KEY"] = c["DIRECT_KEY"]
    c["CANON_CHR"] = c["CHR_TARGET"].astype(str)
    c["CANON_BP"] = c["BP_TARGET"].astype(int)
    c["CANON_A1"] = c["A1"].astype(str)
    c["CANON_A2"] = c["A2"].astype(str)
    c["CANON_SNP"] = (
        c["CANON_CHR"].astype(str)
        + ":"
        + c["CANON_BP"].astype(str)
        + ":"
        + c["CANON_A1"].astype(str)
        + ":"
        + c["CANON_A2"].astype(str)
    )

    dup_key = c["CANON_KEY"].duplicated(keep=False)
    dup_pos = (c["CANON_CHR"].astype(str) + ":" + c["CANON_BP"].astype(str)).duplicated(keep=False)

    if dup_key.any():
        c.loc[dup_key].to_csv(outdir / f"{name}.canonical_duplicate_keys.tsv", sep="\t", index=False)
        c = c.loc[~dup_key].copy()

    if dup_pos.any():
        c.loc[dup_pos].to_csv(outdir / f"{name}.canonical_duplicate_positions.tsv", sep="\t", index=False)
        c = c.loc[~dup_pos].copy()

    c = c.sort_values(
        by=["CANON_CHR", "CANON_BP"],
        key=lambda s: s.map(chr_sort_value) if s.name == "CANON_CHR" else s,
    ).reset_index(drop=True)

    return c[[
        "CANON_KEY", "CANON_CHR", "CANON_BP", "CANON_A1", "CANON_A2", "CANON_SNP",
        "row", "SNP", "A1", "A2", "CHR", "BP", "CHR_TARGET", "BP_TARGET"
    ]].copy()


def build_match_table(ds: pd.DataFrame, canonical_keys: set, name: str, outdir: Path) -> pd.DataFrame:
    direct = ds.loc[ds["DIRECT_KEY"].isin(canonical_keys)].copy()
    direct["CANON_KEY"] = direct["DIRECT_KEY"]
    direct["NEEDS_FLIP"] = False
    direct["MATCH_ORIENTATION"] = "direct_or_swap"

    comp = ds.loc[(~ds["DIRECT_KEY"].isin(canonical_keys)) & ds["COMP_KEY"].isin(canonical_keys)].copy()
    comp["CANON_KEY"] = comp["COMP_KEY"]
    comp["NEEDS_FLIP"] = True
    comp["MATCH_ORIENTATION"] = "strand_or_strand_swap"

    m = pd.concat([direct, comp], ignore_index=True)

    dup = m["CANON_KEY"].duplicated(keep=False)
    if dup.any():
        m.loc[dup].to_csv(outdir / f"{name}.duplicate_matches_to_canonical.tsv", sep="\t", index=False)
        m = m.loc[~dup].copy()

    return m[[
        "CANON_KEY", "row", "SNP", "A1", "A2", "CHR", "BP",
        "CHR_TARGET", "BP_TARGET", "NEEDS_FLIP", "MATCH_ORIENTATION"
    ]].copy()


def create_row_renamed_prefix(prefix: Path, prepared_full: pd.DataFrame, name: str, outdir: Path) -> Path:
    tmp = outdir / f".tmp_{name}.rowids"
    hardlink_or_copy(plink_file(prefix, ".bed"), plink_file(tmp, ".bed"))
    hardlink_or_copy(plink_file(prefix, ".fam"), plink_file(tmp, ".fam"))

    b = prepared_full.sort_values("row").copy()
    if len(b) != len(read_bim(prefix)):
        raise RuntimeError(f"{name}: internal row count mismatch")

    tmp_bim = pd.DataFrame({
        0: b["CHR_TARGET"].astype(str).map(norm_chr),
        1: "ROW_" + b["row"].astype(str),
        2: b["CM"].astype(str),
        3: b["BP_TARGET"].astype(int),
        4: b["A1"].astype(str),
        5: b["A2"].astype(str),
    })
    tmp_bim.to_csv(plink_file(tmp, ".bim"), sep="\t", header=False, index=False)
    return tmp


def sort_bfile_by_position(prefix: Path, out_prefix: Path, plink2: str, threads: int) -> Path:
    """
    Sort a PLINK BED prefix by chromosome/position.

    PLINK2 does not support --sort-vars together with fixed-width --make-bed
    output, so write sorted PGEN first, then convert back to BED.
    """
    sorted_pgen = Path(str(out_prefix) + ".pgen_tmp")
    run([
        plink2,
        "--bfile", str(prefix),
        "--sort-vars", "natural",
        "--make-pgen",
        "--threads", str(threads),
        "--out", str(sorted_pgen),
    ])
    run([
        plink2,
        "--pfile", str(sorted_pgen),
        "--make-bed",
        "--threads", str(threads),
        "--out", str(out_prefix),
    ])
    return out_prefix


def write_harmonized_dataset(
    *,
    original_prefix: Path,
    rowid_prefix: Path,
    name: str,
    out_prefix: Path,
    matched: pd.DataFrame,
    canonical_sorted: pd.DataFrame,
    plink2: str,
    threads: int,
    outdir: Path,
) -> None:
    matched = matched.merge(
        canonical_sorted[["CANON_KEY", "CANON_A1", "CANON_A2", "CANON_CHR", "CANON_BP", "CANON_SNP"]],
        on="CANON_KEY",
        how="inner",
        validate="one_to_one",
    ).copy()

    matched["TMP_ID"] = "ROW_" + matched["row"].astype(str)

    extract = outdir / f"{name}.extract.tmpids"
    flip = outdir / f"{name}.flip.tmpids"
    a1 = outdir / f"{name}.canonical_a1.tsv"

    matched["TMP_ID"].to_csv(extract, header=False, index=False)

    flip_ids = matched.loc[matched["NEEDS_FLIP"], "TMP_ID"]
    flip_ids.to_csv(flip, header=False, index=False)

    pd.DataFrame({
        "TMP_ID": matched["TMP_ID"],
        "A1": matched["CANON_A1"],
    }).to_csv(a1, sep="\t", header=False, index=False)

    step1 = outdir / f".tmp_{name}.extract"
    run([
        plink2,
        "--bfile", str(rowid_prefix),
        "--extract", str(extract),
        "--make-bed",
        "--threads", str(threads),
        "--out", str(step1),
    ])

    if len(flip_ids):
        step2 = outdir / f".tmp_{name}.flip"
        run([
            plink2,
            "--bfile", str(step1),
            "--flip", str(flip),
            "--make-bed",
            "--threads", str(threads),
            "--out", str(step2),
        ])
    else:
        step2 = step1

    step3_pgen = outdir / f".tmp_{name}.a1_sorted_pgen"
    run([
        plink2,
        "--bfile", str(step2),
        "--alt1-allele", str(a1), "2", "1",
        "--sort-vars", "natural",
        "--make-pgen",
        "--threads", str(threads),
        "--out", str(step3_pgen),
    ])

    step3 = outdir / f".tmp_{name}.a1_sorted"
    run([
        plink2,
        "--pfile", str(step3_pgen),
        "--make-bed",
        "--threads", str(threads),
        "--out", str(step3),
    ])

    produced_bim = pd.read_csv(plink_file(step3, ".bim"), sep=r"\s+", header=None, dtype=str)
    produced_bim.columns = ["CHR", "SNP", "CM", "BP", "A1", "A2"]
    produced_bim["CHR"] = produced_bim["CHR"].map(norm_chr)
    produced_bim["BP"] = produced_bim["BP"].astype(int)

    canon_by_row = matched[[
        "row", "CANON_CHR", "CANON_BP", "CANON_A1", "CANON_A2", "CANON_SNP"
    ]].copy()

    produced_bim["row"] = produced_bim["SNP"].str.replace("^ROW_", "", regex=True).astype(int)

    canon_bim = produced_bim[["row"]].merge(
        canon_by_row,
        on="row",
        how="left",
        validate="one_to_one",
    )

    if canon_bim[["CANON_CHR", "CANON_BP", "CANON_A1", "CANON_A2", "CANON_SNP"]].isna().any().any():
        raise ValueError(f"{name}: failed to map sorted ROW_* BIM IDs back to canonical BIM.")

    check = produced_bim[["CHR", "BP", "A1", "A2"]].copy()
    check["CHR"] = check["CHR"].astype(str).map(norm_chr)
    check["BP"] = check["BP"].astype(int).astype(str)
    check = check.astype(str).reset_index(drop=True)

    target = pd.DataFrame({
        "CHR": canon_bim["CANON_CHR"].astype(str).map(norm_chr),
        "BP": canon_bim["CANON_BP"].astype(int).astype(str),
        "A1": canon_bim["CANON_A1"].astype(str),
        "A2": canon_bim["CANON_A2"].astype(str),
    }).reset_index(drop=True)

    if len(check) != len(target) or not check.equals(target):
        bad = pd.concat(
            [check.add_prefix("produced_"), target.add_prefix("canonical_")],
            axis=1,
        )
        bad = bad.loc[
            (bad["produced_CHR"] != bad["canonical_CHR"])
            | (bad["produced_BP"] != bad["canonical_BP"])
            | (bad["produced_A1"] != bad["canonical_A1"])
            | (bad["produced_A2"] != bad["canonical_A2"])
        ]
        bad.to_csv(outdir / f"{name}.final_bim_mismatch.tsv", sep="\t", index=False)
        raise ValueError(f"{name}: final sorted PLINK output is not aligned to canonical BIM.")

    final_bim = pd.DataFrame({
        "CHR": canon_bim["CANON_CHR"].astype(str).map(norm_chr),
        "SNP": canon_bim["CANON_SNP"].astype(str),
        "CM": "0",
        "BP": canon_bim["CANON_BP"].astype(int),
        "A1": canon_bim["CANON_A1"].astype(str),
        "A2": canon_bim["CANON_A2"].astype(str),
    })

    hardlink_or_copy(plink_file(step3, ".bed"), plink_file(out_prefix, ".bed"))
    hardlink_or_copy(plink_file(step3, ".fam"), plink_file(out_prefix, ".fam"))
    final_bim.to_csv(plink_file(out_prefix, ".bim"), sep="\t", header=False, index=False)


def compute_af(prefix: Path, chunk_variants: int = 4096) -> pd.DataFrame:
    bim = pd.read_csv(plink_file(prefix, ".bim"), sep=r"\s+", header=None, dtype=str)
    bim.columns = ["CHR", "SNP", "CM", "BP", "A1", "A2"]

    bed = open_bed(str(plink_file(prefix, ".bed")), count_A1=True)
    nvar = bed.sid_count

    af = np.empty(nvar, dtype=np.float64)
    miss = np.empty(nvar, dtype=np.float64)

    for j0 in range(0, nvar, chunk_variants):
        j1 = min(j0 + chunk_variants, nvar)
        X = bed.read(np.s_[:, j0:j1]).astype(np.float32)
        nonmiss = np.sum(~np.isnan(X), axis=0)
        af[j0:j1] = np.nanmean(X, axis=0) / 2.0
        miss[j0:j1] = 1.0 - (nonmiss / X.shape[0])

    out = bim[["CHR", "SNP", "BP", "A1", "A2"]].copy()
    out["A1_FREQ"] = af
    out["MAF"] = np.minimum(af, 1.0 - af)
    out["MISSING_RATE"] = miss
    return out


def pairwise_af_stats(afs: Dict[str, pd.DataFrame], outdir: Path) -> pd.DataFrame:
    names = list(afs.keys())
    rows = []

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            x = afs[a]
            y = afs[b]

            if not x[["CHR", "SNP", "BP", "A1", "A2"]].astype(str).equals(
                y[["CHR", "SNP", "BP", "A1", "A2"]].astype(str)
            ):
                raise ValueError(f"Final BIM mismatch between {a} and {b}")

            af_x = x["A1_FREQ"].to_numpy(dtype=float)
            af_y = y["A1_FREQ"].to_numpy(dtype=float)
            maf_x = x["MAF"].to_numpy(dtype=float)
            maf_y = y["MAF"].to_numpy(dtype=float)

            rows.append({
                "dataset_1": a,
                "dataset_2": b,
                "n_variants": len(x),
                "a1_freq_r": float(np.corrcoef(af_x, af_y)[0, 1]),
                "a1_freq_mae": float(np.mean(np.abs(af_x - af_y))),
                "a1_freq_max_abs_diff": float(np.max(np.abs(af_x - af_y))),
                "maf_r": float(np.corrcoef(maf_x, maf_y)[0, 1]),
                "maf_mae": float(np.mean(np.abs(maf_x - maf_y))),
                "maf_max_abs_diff": float(np.max(np.abs(maf_x - maf_y))),
                "missing_rate_1_mean": float(x["MISSING_RATE"].mean()),
                "missing_rate_2_mean": float(y["MISSING_RATE"].mean()),
            })

    stats = pd.DataFrame(rows)
    stats.to_csv(outdir / "pairwise_af_maf_stats.tsv", sep="\t", index=False)
    return stats


def run_plink_extract(prefix: Path, extract_file: Path, out_prefix: Path, plink2: str, threads: int) -> None:
    run([
        plink2,
        "--bfile", str(prefix),
        "--extract", str(extract_file),
        "--make-bed",
        "--threads", str(threads),
        "--out", str(out_prefix),
    ])


def empirical_af_orientation_filter(
    *,
    names: List[str],
    outdir: Path,
    plink2: str,
    threads: int,
    reference_name: str,
    flip_margin: float,
    max_direct_af_diff: float,
) -> Dict[str, Path]:
    """
    Final safety filter after nominal harmonization.

    The harmonized BIMs can be identical while a small number of genotype
    columns still behave as if the opposite allele is counted, especially at
    strand-ambiguous sites. This filter uses A1-frequency concordance against
    a designated real reference dataset and drops variants where another
    dataset matches the reference better after allele flip, or has extreme
    direct A1-frequency discordance.

    This does not rescue variants; it conservatively removes suspect sites.
    """
    if reference_name not in names:
        raise ValueError(f"--af-reference-name {reference_name} is not in --names {names}")

    harmonized = {name: outdir / f"{name}_harmonized" for name in names}

    afs = {}
    for name, pfx in harmonized.items():
        af = compute_af(pfx)
        af.to_csv(outdir / f"{name}.af_maf.prefilter.tsv", sep="\t", index=False)
        afs[name] = af

    ref = afs[reference_name][["SNP", "A1_FREQ"]].rename(
        columns={"A1_FREQ": f"{reference_name}_A1_FREQ"}
    )

    x = ref.copy()
    for name in names:
        if name == reference_name:
            continue
        y = afs[name][["SNP", "A1_FREQ"]].rename(columns={"A1_FREQ": f"{name}_A1_FREQ"})
        x = x.merge(y, on="SNP", how="inner", validate="one_to_one")

    if len(x) != len(ref):
        raise ValueError("Internal AF table mismatch during empirical orientation filter.")

    bad = np.zeros(len(x), dtype=bool)
    audit_cols = ["SNP", f"{reference_name}_A1_FREQ"]

    for name in names:
        if name == reference_name:
            continue

        ref_af = x[f"{reference_name}_A1_FREQ"].to_numpy(dtype=float)
        af = x[f"{name}_A1_FREQ"].to_numpy(dtype=float)

        direct_diff = np.abs(ref_af - af)
        flip_diff = np.abs(ref_af - (1.0 - af))

        x[f"{name}_direct_diff"] = direct_diff
        x[f"{name}_flip_diff"] = flip_diff
        x[f"{name}_flip_better"] = (flip_diff + flip_margin) < direct_diff
        x[f"{name}_extreme_direct_diff"] = direct_diff > max_direct_af_diff

        bad |= x[f"{name}_flip_better"].to_numpy()
        bad |= x[f"{name}_extreme_direct_diff"].to_numpy()

        audit_cols.extend([
            f"{name}_A1_FREQ",
            f"{name}_direct_diff",
            f"{name}_flip_diff",
            f"{name}_flip_better",
            f"{name}_extreme_direct_diff",
        ])

    x["drop_empirical_af_orientation"] = bad
    x[audit_cols + ["drop_empirical_af_orientation"]].to_csv(
        outdir / "empirical_af_orientation_filter.tsv",
        sep="\t",
        index=False,
    )

    keep = x.loc[~bad, "SNP"]
    drop = x.loc[bad, "SNP"]

    keep_path = outdir / "keep_empirical_af_orientation_clean.snps"
    drop_path = outdir / "drop_empirical_af_orientation_discordant.snps"
    keep.to_csv(keep_path, index=False, header=False)
    drop.to_csv(drop_path, index=False, header=False)

    sys.stderr.write(
        f"[af-orientation-filter] reference={reference_name}; "
        f"kept={len(keep)}; dropped={len(drop)}; "
        f"flip_margin={flip_margin}; max_direct_af_diff={max_direct_af_diff}\n"
    )

    cleaned = {}
    for name, pfx in harmonized.items():
        out_pfx = outdir / f"{name}_harmonized_clean"
        run_plink_extract(pfx, keep_path, out_pfx, plink2, threads)
        cleaned[name] = out_pfx

    # Require cleaned BIMs to be exactly identical.
    bims = []
    for name in names:
        b = pd.read_csv(
            plink_file(cleaned[name], ".bim"),
            sep=r"\s+",
            header=None,
            dtype=str,
        ).astype(str).reset_index(drop=True)
        bims.append(b)

    for i in range(1, len(bims)):
        if not bims[0].equals(bims[i]):
            raise ValueError(f"Cleaned BIM files differ: {names[0]} vs {names[i]}")

    return cleaned


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefixes", nargs=3, required=True, help="Three PLINK prefixes")
    ap.add_argument("--names", nargs=3, required=True, help="Output names for the three datasets")
    ap.add_argument("--builds", nargs=3, required=True, help="Genome builds for the three inputs")
    ap.add_argument("--target-build", required=True)
    ap.add_argument("--chain", action="append", default=[], help="from_build:to_build:/path/chain.gz. Repeat as needed.")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--plink2", default="plink2")
    ap.add_argument("--crossmap", default="CrossMap")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument(
        "--af-reference-name",
        default=None,
        help="Dataset name used as A1-frequency reference for final empirical orientation filter. "
             "Default: second --names entry.",
    )
    ap.add_argument(
        "--disable-empirical-af-filter",
        action="store_true",
        help="Disable final AF-orientation outlier filter.",
    )
    ap.add_argument(
        "--af-flip-margin",
        type=float,
        default=0.02,
        help="Drop site when flipped A1 frequency matches reference better by at least this margin.",
    )
    ap.add_argument(
        "--af-max-direct-diff",
        type=float,
        default=0.25,
        help="Drop site when direct A1 frequency differs from reference by more than this value.",
    )
    args = ap.parse_args()

    prefixes = [Path(x) for x in args.prefixes]
    names = args.names
    builds = args.builds
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for p in prefixes:
        validate_plink_prefix(p)

    chain_map = parse_chains(args.chain)

    raw = {}
    lifted = {}
    prepared = {}

    for name, prefix, build in zip(names, prefixes, builds):
        b = read_bim(prefix)
        raw[name] = b
        lifted[name] = liftover_bim(
            b,
            build=build,
            target_build=args.target_build,
            chain_map=chain_map,
            outdir=outdir,
            name=name,
            crossmap=args.crossmap,
        )
        prepared[name] = prepare_variant_table(lifted[name], name, outdir)
        prepared[name].to_csv(outdir / f"{name}.prepared_target_build.tsv", sep="\t", index=False)

    canonical_name = names[0]
    canonical = build_canonical(prepared[canonical_name], canonical_name, outdir)
    canonical_keys = set(canonical["CANON_KEY"])

    matches = {}
    for name in names:
        matches[name] = build_match_table(prepared[name], canonical_keys, name, outdir)

    final = canonical[[
        "CANON_KEY",
        "CANON_CHR",
        "CANON_BP",
        "CANON_A1",
        "CANON_A2",
        "CANON_SNP",
    ]].copy()

    for name in names:
        m = matches[name].copy()
        m = m.rename(columns={
            "row": f"{name}_row",
            "SNP": f"{name}_SNP",
            "A1": f"{name}_A1_orig",
            "A2": f"{name}_A2_orig",
            "CHR": f"{name}_CHR_orig",
            "BP": f"{name}_BP_orig",
            "CHR_TARGET": f"{name}_CHR_target",
            "BP_TARGET": f"{name}_BP_target",
            "NEEDS_FLIP": f"{name}_needs_flip",
            "MATCH_ORIENTATION": f"{name}_orientation",
        })
        keep_cols = ["CANON_KEY"] + [c for c in m.columns if c != "CANON_KEY"]
        final = final.merge(m[keep_cols], on="CANON_KEY", how="inner", validate="one_to_one")

    final = final.sort_values(
        by=["CANON_CHR", "CANON_BP"],
        key=lambda s: s.map(chr_sort_value) if s.name == "CANON_CHR" else s,
    ).reset_index(drop=True)

    pos_dups = (final["CANON_CHR"].astype(str) + ":" + final["CANON_BP"].astype(str)).duplicated(keep=False)
    if pos_dups.any():
        final.loc[pos_dups].to_csv(outdir / "final_duplicate_positions.tsv", sep="\t", index=False)
        raise ValueError("Final intersection contains duplicate target positions. See final_duplicate_positions.tsv")

    if len(final) == 0:
        raise ValueError("No variants remain after strict position+allele intersection.")

    final.to_csv(outdir / "harmonization_audit.tsv", sep="\t", index=False)

    canonical_sorted = final[[
        "CANON_KEY", "CANON_CHR", "CANON_BP", "CANON_A1", "CANON_A2", "CANON_SNP"
    ]].copy()

    rowid_prefixes = {}
    for name, prefix in zip(names, prefixes):
        unsorted_rowid = create_row_renamed_prefix(prefix, lifted[name], name, outdir)
        rowid_prefixes[name] = sort_bfile_by_position(
            unsorted_rowid,
            outdir / f".tmp_{name}.rowids.sorted",
            args.plink2,
            args.threads,
        )

    for name, prefix in zip(names, prefixes):
        m = final[[
            "CANON_KEY",
            f"{name}_row",
            f"{name}_SNP",
            f"{name}_A1_orig",
            f"{name}_A2_orig",
            f"{name}_needs_flip",
            f"{name}_orientation",
        ]].copy()
        m = m.rename(columns={
            f"{name}_row": "row",
            f"{name}_SNP": "SNP",
            f"{name}_A1_orig": "A1",
            f"{name}_A2_orig": "A2",
            f"{name}_needs_flip": "NEEDS_FLIP",
            f"{name}_orientation": "MATCH_ORIENTATION",
        })

        out_prefix = outdir / f"{name}_harmonized"
        write_harmonized_dataset(
            original_prefix=prefix,
            rowid_prefix=rowid_prefixes[name],
            name=name,
            out_prefix=out_prefix,
            matched=m,
            canonical_sorted=canonical_sorted,
            plink2=args.plink2,
            threads=args.threads,
            outdir=outdir,
        )

    # Strict final BIM equality check.
    bims = []
    for name in names:
        b = pd.read_csv(plink_file(outdir / f"{name}_harmonized", ".bim"), sep=r"\s+", header=None, dtype=str)
        bims.append(b)
    for i in range(1, len(bims)):
        if not bims[0].equals(bims[i]):
            raise ValueError(f"Final BIM files differ: {names[0]} vs {names[i]}")

    # Final empirical orientation safety filter.
    #
    # This must happen after the nominal harmonized BED/BIM/FAM files are
    # written and verified to have identical BIMs, because it removes the same
    # suspect SNPs from all datasets. It catches the remaining rare cases where
    # the final BIM labels match but the observed A1-frequency pattern indicates
    # a reversed counted allele.
    if args.disable_empirical_af_filter:
        final_prefixes = {name: outdir / f"{name}_harmonized" for name in names}
    else:
        af_reference_name = args.af_reference_name or names[1]
        final_prefixes = empirical_af_orientation_filter(
            names=names,
            outdir=outdir,
            plink2=args.plink2,
            threads=args.threads,
            reference_name=af_reference_name,
            flip_margin=args.af_flip_margin,
            max_direct_af_diff=args.af_max_direct_diff,
        )

    afs = {}
    for name in names:
        af = compute_af(final_prefixes[name])
        af.to_csv(outdir / f"{name}.af_maf.tsv", sep="\t", index=False)
        afs[name] = af

    stats = pairwise_af_stats(afs, outdir)

    print("\nHarmonization complete.")
    print(f"Output directory: {outdir}")
    print(f"Nominal overlapping SNPs before empirical AF filter: {len(final)}")
    print(f"Final SNPs after empirical AF filter: {len(next(iter(afs.values())))}")
    print("\nHarmonized prefixes:")
    for name in names:
        print(f"  {name}: {final_prefixes[name]}")
    print("\nPairwise AF/MAF checks:")
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()