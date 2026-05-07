from __future__ import annotations

from pathlib import Path

import pandas as pd

from .plink_io import write_tsv


def load_manifest(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    compression = "gzip" if str(path).endswith(".gz") else None
    return pd.read_csv(path, sep="\t", compression=compression, dtype=str)


def save_manifest(path: Path, df: pd.DataFrame) -> None:
    write_tsv(path, df)


def load_or_create_manifest(path: Path, factory) -> pd.DataFrame:
    existing = load_manifest(path)
    if existing is not None:
        return existing
    created = factory()
    save_manifest(path, created)
    return created
