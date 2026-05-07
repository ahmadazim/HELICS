from __future__ import annotations

import gzip
from pathlib import Path
from typing import Iterable

import pandas as pd


PLINK_BIM_COLUMNS = ["chr", "variant_id", "cm", "bp", "a1", "a2"]


def ensure_prefix_exists(prefix: Path) -> None:
    missing = [str(Path(str(prefix) + ext)) for ext in (".bed", ".bim", ".fam") if not Path(str(prefix) + ext).exists()]
    if missing:
        raise FileNotFoundError(f"Missing PLINK binary files for prefix {prefix}: {missing}")


def read_bim(prefix: Path, *, source: str, build: str | None) -> pd.DataFrame:
    ensure_prefix_exists(prefix)
    df = pd.read_csv(
        prefix.with_suffix(".bim"),
        sep=r"\s+",
        header=None,
        names=PLINK_BIM_COLUMNS,
        dtype={"chr": str, "variant_id": str, "cm": float, "bp": int, "a1": str, "a2": str},
    )
    df["source"] = source
    df["build"] = build
    df["prefix"] = str(prefix)
    return df


def read_fam(prefix: Path) -> pd.DataFrame:
    ensure_prefix_exists(prefix)
    return pd.read_csv(
        prefix.with_suffix(".fam"),
        sep=r"\s+",
        header=None,
        names=["fid", "iid", "father", "mother", "sex", "phenotype"],
        dtype=str,
    )


def write_snplist(path: Path, variants: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for variant in variants:
            handle.write(f"{variant}\n")


def write_tsv(path: Path, df: pd.DataFrame, *, compression: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compression == "gzip" or str(path).endswith(".gz"):
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            df.to_csv(handle, sep="\t", index=False)
    else:
        df.to_csv(path, sep="\t", index=False)


def canonical_chr(value: str) -> str:
    text = str(value).replace("chr", "").replace("CHR", "")
    return text


def canonical_allele(value: str) -> str:
    return str(value).upper()


def unordered_allele_key(a1: str, a2: str) -> str:
    first, second = sorted((canonical_allele(a1), canonical_allele(a2)))
    return f"{first}|{second}"


def complement_base(base: str) -> str:
    mapping = {"A": "T", "T": "A", "C": "G", "G": "C"}
    base = canonical_allele(base)
    if base not in mapping:
        raise ValueError(f"Unsupported allele for complement: {base}")
    return mapping[base]


def complement_allele_key(a1: str, a2: str) -> str:
    return unordered_allele_key(complement_base(a1), complement_base(a2))


def is_ambiguous_snp(a1: str, a2: str) -> bool:
    pair = unordered_allele_key(a1, a2)
    return pair in {"A|T", "C|G"}


def is_biallelic_snp(a1: str, a2: str) -> bool:
    allowed = {"A", "C", "G", "T"}
    return canonical_allele(a1) in allowed and canonical_allele(a2) in allowed and canonical_allele(a1) != canonical_allele(a2)
