#!/usr/bin/env python3
"""
compute_privacy_diversity_metrics.py
====================================

This script estimates privacy and diversity metrics for synthetic genotype data
relative to a reference (training) dataset. It performs three primary tasks:

1. **Kinship-based privacy and diversity metrics** using KING/kinship estimates.
2. **Nearest-neighbour distance** between synthetic (or validation) samples and
   the training set, based on standardized allele count distance.
3. **Principal component-based approximations** when the training set is large.

Given harmonized PLINK files (``.bed``, ``.bim``, ``.fam``) for a
training set, a synthetic set, and optionally a validation set, the script
computes summary statistics of kinship and nearest neighbour distance as
privacy proxies. For large training cohorts (``--max-full`` threshold), it
subsamples the training set for average statistics and restricts extreme
statistics (max kinship) to the nearest ``--neighbour-k`` training
individuals per synthetic sample in principal component (PC) space. PCs are
computed using plink2.

Outputs:

* ``summary_metrics.tsv`` — high-level summary of privacy/diversity metrics.
* ``synthetic_to_train_kinship.tsv`` — per-synthetic maximum kinship value
  (exact or approximated) and sampled kinship distribution when ``--max-full``
  threshold is exceeded.
* ``synthetic_within_kinship.tsv`` — kinship distribution within the
  synthetic set (pairwise or sampled, depending on ``--max-within``).
* ``synthetic_to_train_nn.tsv`` — nearest neighbour distances (or sampled
  approximation) for synthetic samples relative to the training set.
* ``validation_to_train_nn.tsv`` — nearest neighbour distances for the
  validation set relative to the training set, if a validation set is supplied.

The script requires ``plink`` and ``plink2`` to be installed and available in
``$PATH``. It also depends on ``numpy``, ``pandas``, ``scipy`` (for PCA when
plink2 is not used), and ``bed_reader``. Install missing Python packages via
``pip install numpy pandas scipy bed-reader``.

Example usage::

    python compute_privacy_diversity_metrics.py \
        --train /path/to/train_prefix \
        --synthetic /path/to/synth_prefix \
        --validation /path/to/valid_prefix \
        --out-dir /path/to/output_dir \
        --threads 16

Note
----
* The script rewrites sample identifiers in the supplied datasets to avoid
  collisions when merging. It prefixes all training IDs with ``TRAIN_``,
  synthetic IDs with ``SYNTH_``, and validation IDs with ``VAL_``.
* Large kinship tables can be memory-intensive. This script uses streaming
  parsers and batches to control memory usage when dealing with large
  training cohorts.

"""

import argparse
import csv
import errno
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

# Try to import bed_reader for nearest neighbour computation
try:
    from bed_reader import open_bed  # type: ignore
except ImportError:
    open_bed = None  # type: ignore


def run_command(cmd: Sequence[str], *, verbose: bool = True) -> None:
    """Run a shell command, raising on failure."""
    if verbose:
        sys.stderr.write(f"[run] {' '.join(cmd)}\n")
        sys.stderr.flush()
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {result.returncode}: {' '.join(cmd)}"
        )


def ensure_dir(path: Path) -> None:
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)

def plink_file(prefix: Path, ext: str) -> Path:
    return Path(str(prefix) + ext)

def read_fam_count(fam_path: Path) -> int:
    with fam_path.open("rt") as f:
        return sum(1 for _ in f)


def read_fam_ids(bfile_prefix: Path) -> pd.DataFrame:
    return pd.read_csv(
        plink_file(bfile_prefix, ".fam"),
        sep=r"\s+",
        header=None,
        usecols=[0, 1],
        names=["FID", "IID"],
        dtype=str,
    )


def write_keep(ids: pd.DataFrame, out_path: Path) -> None:
    ids[["FID", "IID"]].to_csv(out_path, sep="\t", header=False, index=False)


def sample_bfile(
    bfile_prefix: Path,
    out_prefix: Path,
    n: int,
    seed: int,
    plink2: str,
    threads: int,
) -> Path:
    fam = read_fam_ids(bfile_prefix)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(fam)) if n >= len(fam) else rng.choice(len(fam), size=n, replace=False)
    keep = plink_file(out_prefix, ".keep")
    write_keep(fam.iloc[np.sort(idx)], keep)
    run_command(
        [
            plink2,
            "--bfile",
            str(bfile_prefix),
            "--keep",
            str(keep),
            "--make-bed",
            "--threads",
            str(threads),
            "--out",
            str(out_prefix),
        ]
    )
    return out_prefix


def first_n_bfile(
    bfile_prefix: Path,
    out_prefix: Path,
    n: int,
    plink2: str,
    threads: int,
) -> Path:
    fam = read_fam_ids(bfile_prefix)
    keep = plink_file(out_prefix, ".keep")
    write_keep(fam.iloc[:min(n, len(fam))], keep)

    run_command([
        plink2,
        "--bfile",
        str(bfile_prefix),
        "--keep",
        str(keep),
        "--make-bed",
        "--threads",
        str(threads),
        "--out",
        str(out_prefix),
    ])
    return out_prefix


def read_bed_matrix(
    bfile_prefix: Path,
    sample_indices: Optional[Sequence[int]] = None,
    *,
    dtype=np.float32,
) -> np.ndarray:
    if open_bed is None:
        raise RuntimeError("bed_reader is required. Install via 'pip install bed-reader'.")
    bed = open_bed(str(plink_file(bfile_prefix, ".bed")), count_A1=True)
    if sample_indices is None:
        X = bed.read().astype(dtype)
    else:
        X = bed.read(np.s_[list(sample_indices), :]).astype(dtype)
    return X


def fit_pca_on_train_subset(
    train_pref: Path,
    out_dir: Path,
    *,
    n_fit: int,
    n_pc: int,
    seed: int,
) -> Tuple[PCA, np.ndarray, np.ndarray]:
    fam = read_fam_ids(train_pref)
    rng = np.random.default_rng(seed)
    fit_idx = np.arange(len(fam)) if n_fit >= len(fam) else rng.choice(len(fam), size=n_fit, replace=False)
    X = read_bed_matrix(train_pref, fit_idx)
    mean = np.nanmean(X, axis=0).astype(np.float32)
    p = mean / 2.0
    scale = np.sqrt(2.0 * p * (1.0 - p)).astype(np.float32)
    scale[scale == 0.0] = 1.0
    X = (np.where(np.isnan(X), mean, X) - mean) / scale
    pca = PCA(n_components=n_pc, svd_solver="randomized", random_state=seed)
    pca.fit(X)
    np.save(out_dir / "pca_train_mean.npy", mean)
    np.save(out_dir / "pca_train_scale.npy", scale)
    return pca, mean, scale


def project_bfile_to_pcs(
    bfile_prefix: Path,
    pca: PCA,
    mean: np.ndarray,
    scale: np.ndarray,
    out_path: Path,
    *,
    chunk: int = 2048,
) -> pd.DataFrame:
    if open_bed is None:
        raise RuntimeError("bed_reader is required. Install via 'pip install bed-reader'.")
    fam = read_fam_ids(bfile_prefix)
    bed = open_bed(str(plink_file(bfile_prefix, ".bed")), count_A1=True)
    pcs = []
    for i0 in range(0, len(fam), chunk):
        i1 = min(i0 + chunk, len(fam))
        X = bed.read(np.s_[i0:i1, :]).astype(np.float32)
        X = (np.where(np.isnan(X), mean, X) - mean) / scale
        pcs.append(pca.transform(X).astype(np.float32))
    pcs = np.vstack(pcs)
    pc_df = fam.copy()
    for k in range(pcs.shape[1]):
        pc_df[f"PC{k+1}"] = pcs[:, k]
    pc_df.to_csv(out_path, sep="\t", index=False)
    return pc_df


def build_pc_neighbors(
    train_pc: pd.DataFrame,
    query_pc: pd.DataFrame,
    *,
    n_neighbors: int,
    n_pc: int,
) -> np.ndarray:
    pc_cols = [f"PC{i+1}" for i in range(n_pc)]
    k = min(n_neighbors, len(train_pc))
    nn = NearestNeighbors(n_neighbors=k, algorithm="auto")
    nn.fit(train_pc[pc_cols].to_numpy(dtype=np.float32))
    return nn.kneighbors(query_pc[pc_cols].to_numpy(dtype=np.float32), return_distance=False)


def compute_pc_neighbor_max_king(
    *,
    merged_pref: Path,
    train_pc: pd.DataFrame,
    query_pc: pd.DataFrame,
    neighbor_idx: np.ndarray,
    query_name: str,
    out_dir: Path,
    plink2: str,
    threads: int,
    batch_size: int,
) -> Path:
    out_path = out_dir / f"{query_name}_to_train_max_kinship.tsv"
    records = []

    train_ids_all = set(train_pc[["FID", "IID"]].itertuples(index=False, name=None))

    for q0 in range(0, len(query_pc), batch_size):
        q1 = min(q0 + batch_size, len(query_pc))
        q_batch = query_pc.iloc[q0:q1][["FID", "IID"]].copy()

        train_rows = np.unique(neighbor_idx[q0:q1].ravel())
        t_batch = train_pc.iloc[train_rows][["FID", "IID"]].copy()

        candidate_pairs = set()
        for qi in range(q0, q1):
            q_id = tuple(query_pc.iloc[qi][["FID", "IID"]])
            for tr_pc_row in neighbor_idx[qi]:
                t_id = tuple(train_pc.iloc[tr_pc_row][["FID", "IID"]])
                candidate_pairs.add((q_id, t_id))

        q_keep = out_dir / f"{query_name}.pcnn_batch{q0}.query.keep"
        t_keep = out_dir / f"{query_name}.pcnn_batch{q0}.train.keep"
        keep = out_dir / f"{query_name}.pcnn_batch{q0}.keep"

        q_batch.to_csv(q_keep, sep="\t", header=False, index=False)
        t_batch.to_csv(t_keep, sep="\t", header=False, index=False)
        pd.concat([q_batch, t_batch], ignore_index=True).to_csv(
            keep, sep="\t", header=False, index=False
        )

        subset = out_dir / f"{query_name}.pcnn_batch{q0}"
        run_command(
            [
                plink2,
                "--bfile",
                str(merged_pref),
                "--keep",
                str(keep),
                "--make-bed",
                "--threads",
                str(threads),
                "--out",
                str(subset),
            ]
        )

        kin0 = compute_kinship_table(
            subset,
            out_dir / f"{query_name}.pcnn_batch{q0}.king",
            plink2,
            threads,
            require_xor=q_keep,
        )

        q_ids = set(q_batch.itertuples(index=False, name=None))
        max_hit: Dict[Tuple[str, str], Tuple[str, str, float]] = {}

        with kin0.open("rt") as f:
            header = f.readline().strip().split()
            col = {c: i for i, c in enumerate(header)}
            for line in f:
                p = line.split()
                a = (p[col["#FID1"]], p[col["IID1"]])
                b = (p[col["FID2"]], p[col["IID2"]])
                kin = float(p[col["KINSHIP"]])
                if a in q_ids and b in train_ids_all:
                    q, t = a, b
                elif b in q_ids and a in train_ids_all:
                    q, t = b, a
                else:
                    continue
                if (q, t) not in candidate_pairs:
                    continue
                old = max_hit.get(q)
                if old is None or kin > old[2]:
                    max_hit[q] = (t[0], t[1], kin)

        for q in q_batch.itertuples(index=False, name=None):
            if q in max_hit:
                records.append([q[0], q[1], max_hit[q][0], max_hit[q][1], max_hit[q][2]])
            else:
                records.append([q[0], q[1], "", "", np.nan])

    pd.DataFrame(
        records,
        columns=["QUERY_FID", "QUERY_IID", "TRAIN_FID", "TRAIN_IID", "max_train_kinship"],
    ).to_csv(out_path, sep="\t", index=False)
    return out_path


def compute_global_ibs_nn_candidates(
    reference_bfile: Path,
    query_bfile: Path,
    ref_pc: pd.DataFrame,
    query_pc: pd.DataFrame,
    neighbor_idx: np.ndarray,
    out_path: Path,
    *,
    query_chunk: int = 128,
    variant_chunk: int = 4096,
) -> None:
    if open_bed is None:
        raise RuntimeError("bed_reader is required. Install via 'pip install bed-reader'.")

    ref_fam = read_fam_ids(reference_bfile)
    query_fam = read_fam_ids(query_bfile)
    ref_bed = open_bed(str(plink_file(reference_bfile, ".bed")), count_A1=True)
    query_bed = open_bed(str(plink_file(query_bfile, ".bed")), count_A1=True)
    m = ref_bed.sid_count

    ref_id_to_row = {
        x: i for i, x in enumerate(ref_fam[["FID", "IID"]].itertuples(index=False, name=None))
    }
    query_id_to_row = {
        x: i for i, x in enumerate(query_fam[["FID", "IID"]].itertuples(index=False, name=None))
    }

    ref_rows_by_pc = np.array([
        ref_id_to_row[x] for x in ref_pc[["FID", "IID"]].itertuples(index=False, name=None)
    ])
    query_rows_by_pc = np.array([
        query_id_to_row[x] for x in query_pc[["FID", "IID"]].itertuples(index=False, name=None)
    ])

    records = []
    for q0 in range(0, len(query_pc), query_chunk):
        q1 = min(q0 + query_chunk, len(query_pc))
        q_rows = query_rows_by_pc[q0:q1]
        cand_pc_rows = np.unique(neighbor_idx[q0:q1].ravel())
        r_rows = ref_rows_by_pc[cand_pc_rows]
        cand_pos = {pc_row: j for j, pc_row in enumerate(cand_pc_rows)}

        abs_sum = np.zeros((len(q_rows), len(r_rows)), dtype=np.float32)
        denom = np.zeros((len(q_rows), len(r_rows)), dtype=np.float32)

        for s0 in range(0, m, variant_chunk):
            s1 = min(s0 + variant_chunk, m)
            Q = query_bed.read(np.s_[q_rows, s0:s1]).astype(np.float32)
            R = ref_bed.read(np.s_[r_rows, s0:s1]).astype(np.float32)

            ok_q = ~np.isnan(Q)
            ok_r = ~np.isnan(R)
            denom += ok_q.astype(np.float32) @ ok_r.astype(np.float32).T

            for a in (0.0, 1.0, 2.0):
                Qa = ((Q == a) & ok_q).astype(np.float32)
                for b in (0.0, 1.0, 2.0):
                    d = abs(a - b)
                    if d == 0.0:
                        continue
                    Rb = ((R == b) & ok_r).astype(np.float32)
                    abs_sum += d * (Qa @ Rb.T)

        sim = 1.0 - np.divide(
            abs_sum,
            2.0 * denom,
            out=np.full(abs_sum.shape, np.nan, dtype=np.float32),
            where=denom > 0,
        )

        allowed = np.zeros(sim.shape, dtype=bool)
        for local_i, global_qi in enumerate(range(q0, q1)):
            for pc_row in neighbor_idx[global_qi]:
                j = cand_pos.get(pc_row)
                if j is not None:
                    allowed[local_i, j] = True
        sim[~allowed] = -np.inf

        sim = np.where(np.isfinite(sim), sim, -np.inf)
        best_j = np.argmax(sim, axis=1)

        for local_i, global_q_row in enumerate(q_rows):
            global_r_row = r_rows[best_j[local_i]]
            records.append([
                query_fam.iloc[global_q_row]["FID"],
                query_fam.iloc[global_q_row]["IID"],
                ref_fam.iloc[global_r_row]["FID"],
                ref_fam.iloc[global_r_row]["IID"],
                float(sim[local_i, best_j[local_i]]),
                int(denom[local_i, best_j[local_i]]),
                m,
            ])

    pd.DataFrame(
        records,
        columns=[
            "FID",
            "IID",
            "nn_ref_fid",
            "nn_ref_iid",
            "global_ibs_similarity",
            "n_nonmissing_pair",
            "n_variants",
        ],
    ).to_csv(out_path, sep="\t", index=False)


def prefix_sample_ids(
    bfile_prefix: Path, tag: str, out_prefix: Path, plink2: str, threads: int
) -> Path:
    """Prefix sample IDs to avoid collisions."""
    update_path = out_prefix.with_suffix(".update_ids.tsv")
    fam_path = Path(f"{bfile_prefix}.fam")
    with fam_path.open("rt") as fin, update_path.open("wt") as fout:
        for line in fin:
            fields = line.split()
            old_fid, old_iid = fields[0], fields[1]
            fout.write(f"{old_fid}\t{old_iid}\t{tag}_{old_fid}\t{tag}_{old_iid}\n")
    run_command(
        [
            plink2,
            "--bfile",
            str(bfile_prefix),
            "--update-ids",
            str(update_path),
            "--no-pheno",
            "--make-bed",
            "--threads",
            str(threads),
            "--out",
            str(out_prefix),
        ]
    )
    return out_prefix


def merge_bfiles(
    base_bfile: Path, merge_list: List[Path], out_prefix: Path, plink: str, threads: int
) -> Path:
    """Merge a base PLINK dataset with others using plink1.9."""
    merge_file = plink_file(out_prefix, ".merge_list.txt")
    with merge_file.open("wt") as f:
        for b in merge_list:
            f.write(str(b) + "\n")
    run_command(
        [
            plink,
            "--bfile",
            str(base_bfile),
            "--merge-list",
            str(merge_file),
            "--make-bed",
            "--allow-no-sex",
            "--threads",
            str(threads),
            "--out",
            str(out_prefix),
        ]
    )
    return out_prefix


def compute_pca(
    bfile_prefix: Path, out_prefix: Path, plink2: str, num_pc: int, threads: int
) -> Path:
    run_command(
        [
            plink2,
            "--bfile",
            str(bfile_prefix),
            "--pca",
            str(num_pc),
            "--threads",
            str(threads),
            "--out",
            str(out_prefix),
        ]
    )
    return out_prefix.with_suffix(".eigenvec")


def parse_eigenvec(eigenvec_path: Path) -> pd.DataFrame:
    with eigenvec_path.open("rt") as f:
        first = f.readline().split()
        n_pc = len(first) - 2
    cols = ["FID", "IID"] + [f"PC{i+1}" for i in range(n_pc)]
    return pd.read_csv(eigenvec_path, sep=r"\s+", names=cols, header=None)


def compute_kinship_table(
    bfile_prefix: Path,
    out_prefix: Path,
    plink2: str,
    threads: int,
    king_filter: Optional[float] = None,
    require_xor: Optional[Path] = None,
) -> Path:
    cmd = [
        plink2,
        "--bfile",
        str(bfile_prefix),
        "--make-king-table",
        "cols=+kinship",
        "--threads",
        str(threads),
        "--out",
        str(out_prefix),
    ]
    if king_filter is not None:
        cmd.insert(3, "--king-table-filter")
        cmd.insert(4, str(king_filter))
    if require_xor is not None:
        cmd.extend([
            "--king-table-require-xor",
            str(require_xor),
        ])
    run_command(cmd)
    return plink_file(out_prefix, ".kin0")


def stream_filter_king_cross_pairs(
    kin0_path: Path,
    train_ids: set,
    synth_ids: set,
    out_pairs_path: Path,
    out_max_path: Path,
) -> None:
    max_hits: Dict[Tuple[str, str], Tuple[str, str, float]] = {}
    with kin0_path.open("rt") as fin, out_pairs_path.open("wt", newline="") as fout:
        header = fin.readline().strip().split()
        col = {name: i for i, name in enumerate(header)}
        required = ["#FID1", "IID1", "FID2", "IID2", "KINSHIP"]
        for r in required:
            if r not in col:
                raise RuntimeError(f"Missing {r} in KING file header")
        writer = csv.writer(fout, delimiter="\t")
        writer.writerow(["QUERY_FID", "QUERY_IID", "TRAIN_FID", "TRAIN_IID", "KINSHIP"])
        for line in fin:
            parts = line.strip().split()
            fid1, iid1 = parts[col["#FID1"]], parts[col["IID1"]]
            fid2, iid2 = parts[col["FID2"]], parts[col["IID2"]]
            kin = float(parts[col["KINSHIP"]])
            a = (fid1, iid1)
            b = (fid2, iid2)
            if a in synth_ids and b in train_ids:
                q, t = a, b
            elif b in synth_ids and a in train_ids:
                q, t = b, a
            else:
                continue
            writer.writerow([q[0], q[1], t[0], t[1], kin])
            old = max_hits.get(q)
            if old is None or kin > old[2]:
                max_hits[q] = (t[0], t[1], kin)
    # Write per synthetic max kinship
    with out_max_path.open("wt", newline="") as fout:
        writer = csv.writer(fout, delimiter="\t")
        writer.writerow(
            ["QUERY_FID", "QUERY_IID", "TRAIN_FID", "TRAIN_IID", "max_train_kinship"]
        )
        for q in sorted(synth_ids):
            if q in max_hits:
                t_fid, t_iid, kin = max_hits[q]
                writer.writerow([q[0], q[1], t_fid, t_iid, kin])
            else:
                writer.writerow([q[0], q[1], "", "", "NaN"])


def compute_global_ibs_nn(
    reference_bfile: Path,
    query_bfile: Path,
    out_path: Path,
    *,
    max_reference: Optional[int] = None,
    exclude_self: bool = False,
    seed: int = 12345,
    query_chunk: int = 128,
    reference_chunk: int = 2048,
    variant_chunk: int = 4096,
) -> None:
    """
    Compute global IBS nearest-neighbor similarity.

    For unphased dosages G in {0,1,2}, pairwise IBS similarity is

        S(x,y) = 1 - sum_m |G_xm - G_ym| / (2 * M_xy),

    where M_xy is the number of variants nonmissing in both samples.

    Larger values mean more similar. For privacy, compare synthetic-to-train
    against validation-to-train. For diversity, compute within-synthetic
    nearest-neighbor IBS with exclude_self=True.
    """
    if open_bed is None:
        raise RuntimeError(
            "bed_reader is required for IBS computation. Install via 'pip install bed-reader'."
        )

    ref_fam = pd.read_csv(
        plink_file(reference_bfile, ".fam"),
        sep=r"\s+",
        header=None,
        usecols=[0, 1],
        names=["FID", "IID"],
    )
    query_fam = pd.read_csv(
        plink_file(query_bfile, ".fam"),
        sep=r"\s+",
        header=None,
        usecols=[0, 1],
        names=["FID", "IID"],
    )

    if max_reference is not None and len(ref_fam) > max_reference:
        rng = np.random.default_rng(seed)
        ref_indices = sorted(rng.choice(len(ref_fam), size=max_reference, replace=False))
    else:
        ref_indices = list(range(len(ref_fam)))

    ref_bed = open_bed(str(plink_file(reference_bfile, ".bed")), count_A1=True)
    query_bed = open_bed(str(plink_file(query_bfile, ".bed")), count_A1=True)

    if ref_bed.sid_count != query_bed.sid_count:
        raise ValueError(
            f"Reference/query variant counts differ: {ref_bed.sid_count} vs {query_bed.sid_count}"
        )

    n_query = len(query_fam)
    n_variants = ref_bed.sid_count
    same_dataset = str(reference_bfile) == str(query_bfile)

    best_sim = np.full(n_query, -np.inf, dtype=np.float64)
    best_ref_idx = np.full(n_query, -1, dtype=np.int64)
    best_n_nonmissing = np.zeros(n_query, dtype=np.int64)

    for q0 in range(0, n_query, query_chunk):
        q1 = min(q0 + query_chunk, n_query)

        for r0 in range(0, len(ref_indices), reference_chunk):
            r1 = min(r0 + reference_chunk, len(ref_indices))
            r_idx = ref_indices[r0:r1]

            abs_sum = np.zeros((q1 - q0, r1 - r0), dtype=np.float32)
            denom = np.zeros((q1 - q0, r1 - r0), dtype=np.float32)

            for s0 in range(0, n_variants, variant_chunk):
                s1 = min(s0 + variant_chunk, n_variants)

                Q = query_bed.read(np.s_[q0:q1, s0:s1]).astype(np.float32)
                R = ref_bed.read(np.s_[r_idx, s0:s1]).astype(np.float32)

                ok_q = ~np.isnan(Q)
                ok_r = ~np.isnan(R)
                denom += ok_q.astype(np.float32) @ ok_r.astype(np.float32).T

                # Efficient sum_m |G_qm - G_rm| using genotype indicators.
                for a in (0.0, 1.0, 2.0):
                    Qa = ((Q == a) & ok_q).astype(np.float32)
                    for b in (0.0, 1.0, 2.0):
                        d = abs(a - b)
                        if d == 0.0:
                            continue
                        Rb = ((R == b) & ok_r).astype(np.float32)
                        abs_sum += d * (Qa @ Rb.T)

            sim = np.divide(
                abs_sum,
                2.0 * denom,
                out=np.full(abs_sum.shape, np.nan, dtype=np.float32),
                where=denom > 0,
            )
            sim = 1.0 - sim

            if exclude_self and same_dataset:
                ref_pos = {idx: j for j, idx in enumerate(r_idx)}
                for qi, global_qi in enumerate(range(q0, q1)):
                    j = ref_pos.get(global_qi)
                    if j is not None:
                        sim[qi, j] = -np.inf

            sim_filled = np.where(np.isfinite(sim), sim, -np.inf)
            local_best_j = np.argmax(sim_filled, axis=1)
            local_best_sim = sim_filled[np.arange(q1 - q0), local_best_j]
            local_best_denom = denom[np.arange(q1 - q0), local_best_j]

            improved = local_best_sim > best_sim[q0:q1]
            if improved.any():
                global_q = np.arange(q0, q1)[improved]
                best_sim[global_q] = local_best_sim[improved]
                best_ref_idx[global_q] = [r_idx[j] for j in local_best_j[improved]]
                best_n_nonmissing[global_q] = local_best_denom[improved].astype(np.int64)

    with out_path.open("wt", newline="") as fout:
        writer = csv.writer(fout, delimiter="\t")
        writer.writerow(
            [
                "FID",
                "IID",
                "nn_ref_fid",
                "nn_ref_iid",
                "global_ibs_similarity",
                "n_nonmissing_pair",
                "n_variants",
            ]
        )
        for i in range(n_query):
            q_fid, q_iid = query_fam.iloc[i]["FID"], query_fam.iloc[i]["IID"]
            r_idx = best_ref_idx[i]
            r_fid, r_iid = ref_fam.iloc[r_idx]["FID"], ref_fam.iloc[r_idx]["IID"]
            writer.writerow(
                [
                    q_fid,
                    q_iid,
                    r_fid,
                    r_iid,
                    float(best_sim[i]),
                    int(best_n_nonmissing[i]),
                    n_variants,
                ]
            )


def summarize_values(values: pd.Series, quantiles: Sequence[float]) -> Dict[str, float]:
    stats = {"mean": float(values.mean()), "median": float(values.median())}
    for q in quantiles:
        stats[f"q{int(q*100):02d}"] = float(values.quantile(q))
    stats["max"] = float(values.max())
    stats["min"] = float(values.min())
    return stats


def read_id_set(bfile_prefix: Path) -> set:
    x = pd.read_csv(
        plink_file(bfile_prefix, ".fam"),
        sep=r"\s+",
        header=None,
        usecols=[0, 1],
        names=["FID", "IID"],
    )
    return set(x.itertuples(index=False, name=None))


def compute_exact_cross_kinship_metrics(
    *,
    train_pref: Path,
    query_pref: Path,
    query_name: str,
    out_dir: Path,
    plink: str,
    plink2: str,
    threads: int,
) -> Tuple[Dict[str, float], Dict[str, float], Path, Path]:
    merged = merge_bfiles(
        train_pref,
        [query_pref],
        out_dir / f"train_{query_name}",
        plink,
        threads,
    )
    kin0 = compute_kinship_table(
        merged,
        out_dir / f"train_{query_name}_king",
        plink2,
        threads,
    )
    train_ids = read_id_set(train_pref)
    query_ids = read_id_set(query_pref)
    pair_path = out_dir / f"{query_name}_to_train_kinship.tsv"
    max_path = out_dir / f"{query_name}_to_train_max_kinship.tsv"
    stream_filter_king_cross_pairs(
        kin0,
        train_ids,
        query_ids,
        pair_path,
        max_path,
    )
    pair_df = pd.read_csv(pair_path, sep="\t")
    max_df = pd.read_csv(max_path, sep="\t")
    pair_stats = summarize_values(
        pair_df["KINSHIP"],
        quantiles=[0.25, 0.75, 0.9, 0.95, 0.99],
    )
    max_stats = summarize_values(
        max_df["max_train_kinship"],
        quantiles=[0.25, 0.75, 0.9, 0.95, 0.99],
    )
    return pair_stats, max_stats, pair_path, max_path


def compute_sampled_cross_kinship_metrics(
    *,
    train_pref: Path,
    query_pref: Path,
    query_name: str,
    out_dir: Path,
    sample_train: int,
    sample_query: int,
    plink: str,
    plink2: str,
    threads: int,
    seed: int,
) -> Tuple[Dict[str, float], Dict[str, float], Path, Path]:
    train_sample = first_n_bfile(
        train_pref,
        out_dir / f"{query_name}.train_sampled",
        sample_train,
        plink2,
        threads,
    )
    query_sample = first_n_bfile(
        query_pref,
        out_dir / f"{query_name}.query_sampled",
        sample_query,
        plink2,
        threads,
    )
    merged = merge_bfiles(
        train_sample,
        [query_sample],
        out_dir / f"{query_name}.train_query_sampled",
        plink,
        threads,
    )
    kin0 = compute_kinship_table(
        merged,
        out_dir / f"{query_name}.train_query_sampled_king",
        plink2,
        threads,
    )
    train_ids = read_id_set(train_sample)
    query_ids = read_id_set(query_sample)
    pair_path = out_dir / f"{query_name}_to_train_kinship.sampled.tsv"
    max_path = out_dir / f"{query_name}_to_train_max_kinship.sampled.tsv"
    stream_filter_king_cross_pairs(kin0, train_ids, query_ids, pair_path, max_path)
    pair_df = pd.read_csv(pair_path, sep="\t")
    max_df = pd.read_csv(max_path, sep="\t")
    pair_stats = summarize_values(
        pair_df["KINSHIP"],
        quantiles=[0.25, 0.75, 0.9, 0.95, 0.99],
    )
    sampled_max_stats = summarize_values(
        max_df["max_train_kinship"],
        quantiles=[0.25, 0.75, 0.9, 0.95, 0.99],
    )
    return pair_stats, sampled_max_stats, pair_path, max_path


def main():
    parser = argparse.ArgumentParser(
        description="Compute privacy and diversity metrics between synthetic and training genotype datasets."
    )
    parser.add_argument("--train", required=True, help="Training PLINK prefix")
    parser.add_argument("--synthetic", required=True, help="Synthetic PLINK prefix")
    parser.add_argument("--validation", help="Validation PLINK prefix")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--threads", type=int, default=4, help="Number of threads for PLINK")
    parser.add_argument(
        "--max-full",
        type=int,
        default=5000,
        help="Maximum training sample size for full kinship calculation",
    )
    parser.add_argument(
        "--sample-train",
        type=int,
        default=5000,
        help="Training sample size for approximate kinship when training > max-full",
    )
    parser.add_argument(
        "--sample-query",
        type=int,
        default=5000,
        help="Query sample size for estimating pairwise kinship/IBS distribution summaries",
    )
    parser.add_argument(
        "--pca-fit-n",
        type=int,
        default=5000,
        help="Number of training samples used to fit the PCA basis",
    )
    parser.add_argument(
        "--pc-neighbor-batch",
        type=int,
        default=64,
        help="Number of query samples per batch for PC-neighbor KING max estimation",
    )
    parser.add_argument(
        "--neighbour-k",
        type=int,
        default=1000,
        help="Number of nearest neighbours in PC space for max kinship approximation",
    )
    parser.add_argument(
        "--max-within",
        type=int,
        default=1000,
        help="Maximum synthetic samples for full within-synthetic kinship",
    )
    parser.add_argument(
        "--num-pc", type=int, default=20, help="Number of PCs to compute for neighbour search"
    )
    parser.add_argument(
        "--ibs-query-chunk",
        type=int,
        default=128,
        help="Query chunk size for global IBS nearest-neighbor computation",
    )
    parser.add_argument(
        "--ibs-reference-chunk",
        type=int,
        default=2048,
        help="Reference chunk size for global IBS nearest-neighbor computation",
    )
    parser.add_argument("--plink", default="plink", help="Path to plink binary")
    parser.add_argument("--plink2", default="plink2", help="Path to plink2 binary")
    args = parser.parse_args()

    train_prefix = Path(args.train)
    synth_prefix = Path(args.synthetic)
    val_prefix = Path(args.validation) if args.validation else None
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    # Validate input files
    for prefix in [train_prefix, synth_prefix] + ([] if val_prefix is None else [val_prefix]):
        for ext in [".bed", ".bim", ".fam"]:
            if not plink_file(prefix, ext).exists():
                raise FileNotFoundError(plink_file(prefix, ext))

    # Prefix sample IDs to avoid collisions
    train_pref = prefix_sample_ids(
        train_prefix, "TRAIN", out_dir / "train.prefixed", args.plink2, args.threads
    )
    synth_pref = prefix_sample_ids(
        synth_prefix, "SYNTH", out_dir / "synth.prefixed", args.plink2, args.threads
    )
    val_pref = None
    if val_prefix:
        val_pref = prefix_sample_ids(
            val_prefix, "VAL", out_dir / "val.prefixed", args.plink2, args.threads
        )

    n_train = read_fam_count(plink_file(train_pref, ".fam"))
    n_synth = read_fam_count(plink_file(synth_pref, ".fam"))

    summary_path = out_dir / "summary_metrics.tsv"
    within_path = out_dir / "synthetic_within_kinship.tsv"

    # ------------------------------------------------------------------
    # Fast privacy workflow.
    #
    # 1. Pairwise distribution summaries:
    #      random train subset x random query subset.
    # 2. Per-query max privacy metrics:
    #      project all samples into PCA space learned from a small train subset,
    #      find train neighbors, then compute KING/IBS only on those candidates.
    # ------------------------------------------------------------------
    if n_train <= args.max_full:
        kin_stats, _, kin_pair_path, _ = compute_exact_cross_kinship_metrics(
            train_pref=train_pref,
            query_pref=synth_pref,
            query_name="synthetic",
            out_dir=out_dir,
            plink=args.plink,
            plink2=args.plink2,
            threads=args.threads,
        )
    else:
        kin_stats, _, kin_pair_path, _ = compute_sampled_cross_kinship_metrics(
            train_pref=train_pref,
            query_pref=synth_pref,
            query_name="synthetic",
            out_dir=out_dir,
            sample_train=args.sample_train,
            sample_query=args.sample_query,
            plink=args.plink,
            plink2=args.plink2,
            threads=args.threads,
            seed=12345,
        )
    val_kin_stats = {}
    if val_pref:
        if n_train <= args.max_full:
            val_kin_stats, _, _, _ = compute_exact_cross_kinship_metrics(
                train_pref=train_pref,
                query_pref=val_pref,
                query_name="validation",
                out_dir=out_dir,
                plink=args.plink,
                plink2=args.plink2,
                threads=args.threads,
            )
        else:
            val_kin_stats, _, _, _ = compute_sampled_cross_kinship_metrics(
                train_pref=train_pref,
                query_pref=val_pref,
                query_name="validation",
                out_dir=out_dir,
                sample_train=args.sample_train,
                sample_query=args.sample_query,
                plink=args.plink,
                plink2=args.plink2,
                threads=args.threads,
                seed=67890,
            )
    val_kin_pair_path: Optional[Path] = None
    if val_pref:
        val_kin_pair_path = (
            out_dir / "validation_to_train_kinship.tsv"
            if n_train <= args.max_full
            else out_dir / "validation_to_train_kinship.sampled.tsv"
        )

    if n_train > args.max_full:
        pca, pca_mean, pca_scale = fit_pca_on_train_subset(
            train_pref,
            out_dir,
            n_fit=args.pca_fit_n,
            n_pc=args.num_pc,
            seed=24680,
        )
        train_pc = project_bfile_to_pcs(
            train_pref,
            pca,
            pca_mean,
            pca_scale,
            out_dir / "train.projected_pcs.tsv",
        )
        synth_pc = project_bfile_to_pcs(
            synth_pref,
            pca,
            pca_mean,
            pca_scale,
            out_dir / "synthetic.projected_pcs.tsv",
        )
        val_pc = None
        if val_pref:
            val_pc = project_bfile_to_pcs(
                val_pref,
                pca,
                pca_mean,
                pca_scale,
                out_dir / "validation.projected_pcs.tsv",
            )
        train_synth_merged = merge_bfiles(
            train_pref,
            [synth_pref],
            out_dir / "train_synthetic_for_pcnn",
            args.plink,
            args.threads,
        )
        synth_neighbor_idx = build_pc_neighbors(
            train_pc,
            synth_pc,
            n_neighbors=args.neighbour_k,
            n_pc=args.num_pc,
        )
        synth_max_path = compute_pc_neighbor_max_king(
            merged_pref=train_synth_merged,
            train_pc=train_pc,
            query_pc=synth_pc,
            neighbor_idx=synth_neighbor_idx,
            query_name="synthetic",
            out_dir=out_dir,
            plink2=args.plink2,
            threads=args.threads,
            batch_size=args.pc_neighbor_batch,
        )
        max_df = pd.read_csv(synth_max_path, sep="\t")
        max_stats = summarize_values(
            max_df["max_train_kinship"],
            quantiles=[0.25, 0.75, 0.9, 0.95, 0.99],
        )
        val_max_stats = {}
        if val_pref:
            train_val_merged = merge_bfiles(
                train_pref,
                [val_pref],
                out_dir / "train_validation_for_pcnn",
                args.plink,
                args.threads,
            )
            val_neighbor_idx = build_pc_neighbors(
                train_pc,
                val_pc,
                n_neighbors=args.neighbour_k,
                n_pc=args.num_pc,
            )
            val_max_path = compute_pc_neighbor_max_king(
                merged_pref=train_val_merged,
                train_pc=train_pc,
                query_pc=val_pc,
                neighbor_idx=val_neighbor_idx,
                query_name="validation",
                out_dir=out_dir,
                plink2=args.plink2,
                threads=args.threads,
                batch_size=args.pc_neighbor_batch,
            )
            val_max_df = pd.read_csv(val_max_path, sep="\t")
            val_max_stats = summarize_values(
                val_max_df["max_train_kinship"],
                quantiles=[0.25, 0.75, 0.9, 0.95, 0.99],
            )
    else:
        # Exact cross-KING already computed above by compute_exact_cross_kinship_metrics().
        max_df = pd.read_csv(out_dir / "synthetic_to_train_max_kinship.tsv", sep="\t")
        max_stats = summarize_values(
            max_df["max_train_kinship"],
            quantiles=[0.25, 0.75, 0.9, 0.95, 0.99],
        )
        val_max_stats = {}
        if val_pref:
            val_max_df = pd.read_csv(out_dir / "validation_to_train_max_kinship.tsv", sep="\t")
            val_max_stats = summarize_values(
                val_max_df["max_train_kinship"],
                quantiles=[0.25, 0.75, 0.9, 0.95, 0.99],
            )
        pca, pca_mean, pca_scale = fit_pca_on_train_subset(
            train_pref,
            out_dir,
            n_fit=args.pca_fit_n,
            n_pc=args.num_pc,
            seed=24680,
        )
        train_pc = project_bfile_to_pcs(
            train_pref,
            pca,
            pca_mean,
            pca_scale,
            out_dir / "train.projected_pcs.tsv",
        )
        synth_pc = project_bfile_to_pcs(
            synth_pref,
            pca,
            pca_mean,
            pca_scale,
            out_dir / "synthetic.projected_pcs.tsv",
        )
        synth_neighbor_idx = build_pc_neighbors(
            train_pc,
            synth_pc,
            n_neighbors=min(args.neighbour_k, len(train_pc)),
            n_pc=args.num_pc,
        )
        val_pc = None
        val_neighbor_idx = None
        if val_pref:
            val_pc = project_bfile_to_pcs(
                val_pref,
                pca,
                pca_mean,
                pca_scale,
                out_dir / "validation.projected_pcs.tsv",
            )
            val_neighbor_idx = build_pc_neighbors(
                train_pc,
                val_pc,
                n_neighbors=min(args.neighbour_k, len(train_pc)),
                n_pc=args.num_pc,
            )

    # Within synthetic kinship
    if n_synth <= args.max_within:
        kin0_syn = compute_kinship_table(
            synth_pref, out_dir / "synth_within_king", args.plink2, args.threads
        )
        pairs = []
        with kin0_syn.open("rt") as fin:
            head = fin.readline().strip().split()
            col = {name: idx for idx, name in enumerate(head)}
            for line in fin:
                parts = line.strip().split()
                fid1, iid1 = parts[col["#FID1"]], parts[col["IID1"]]
                fid2, iid2 = parts[col["FID2"]], parts[col["IID2"]]
                kin = float(parts[col["KINSHIP"]])
                pairs.append((fid1, iid1, fid2, iid2, kin))
        within_df = pd.DataFrame(
            pairs, columns=["#FID1", "IID1", "FID2", "IID2", "KINSHIP"]
        )
        within_stats = summarize_values(
            within_df["KINSHIP"], quantiles=[0.25, 0.75, 0.9, 0.95, 0.99]
        )
        within_df.to_csv(within_path, sep="\t", index=False)
    else:
        # Sample synthetic
        syn_df = pd.read_csv(
            plink_file(synth_pref, ".fam"), sep=r"\s+", header=None, usecols=[0, 1], names=["FID", "IID"]
        )
        rng = np.random.default_rng(54321)
        if args.max_within >= len(syn_df):
            sample_idx = np.arange(len(syn_df))
        else:
            sample_idx = rng.choice(len(syn_df), size=args.max_within, replace=False)
        keep = out_dir / "synth_sample.keep"
        with keep.open("wt") as f:
            for i in sample_idx:
                f.write(f"{syn_df.iloc[i]['FID']}\t{syn_df.iloc[i]['IID']}\n")
        subs_prefix = out_dir / "synth_sampled"
        run_command(
            [
                args.plink2,
                "--bfile",
                str(synth_pref),
                "--keep",
                str(keep),
                "--make-bed",
                "--threads",
                str(args.threads),
                "--out",
                str(subs_prefix),
            ]
        )
        kin0_syn = compute_kinship_table(
            subs_prefix, out_dir / "synth_sampled_within_king", args.plink2, args.threads
        )
        pairs = []
        with kin0_syn.open("rt") as fin:
            head = fin.readline().strip().split()
            col = {name: idx for idx, name in enumerate(head)}
            for line in fin:
                parts = line.strip().split()
                fid1, iid1 = parts[col["#FID1"]], parts[col["IID1"]]
                fid2, iid2 = parts[col["FID2"]], parts[col["IID2"]]
                kin = float(parts[col["KINSHIP"]])
                pairs.append((fid1, iid1, fid2, iid2, kin))
        within_df = pd.DataFrame(
            pairs, columns=["#FID1", "IID1", "FID2", "IID2", "KINSHIP"]
        )
        within_stats = summarize_values(
            within_df["KINSHIP"], quantiles=[0.25, 0.75, 0.9, 0.95, 0.99]
        )
        within_df.to_csv(within_path, sep="\t", index=False)

    global_ibs_synth_path = out_dir / "synthetic_to_train_global_ibs.tsv"
    global_ibs_val_path = out_dir / "validation_to_train_global_ibs.tsv" if val_pref else None
    global_ibs_within_path = out_dir / "synthetic_within_global_ibs.tsv"
    compute_global_ibs_nn_candidates(
        train_pref,
        synth_pref,
        train_pc,
        synth_pc,
        synth_neighbor_idx,
        global_ibs_synth_path,
        query_chunk=args.ibs_query_chunk,
    )
    global_ibs_synth_df = pd.read_csv(global_ibs_synth_path, sep="\t")
    global_ibs_synth_stats = summarize_values(
        global_ibs_synth_df["global_ibs_similarity"],
        quantiles=[0.25, 0.75, 0.9, 0.95, 0.99],
    )
    global_ibs_val_stats = {}
    if val_pref:
        compute_global_ibs_nn_candidates(
            train_pref,
            val_pref,
            train_pc,
            val_pc,
            val_neighbor_idx,
            global_ibs_val_path,
            query_chunk=args.ibs_query_chunk,
        )
        global_ibs_val_df = pd.read_csv(global_ibs_val_path, sep="\t")
        global_ibs_val_stats = summarize_values(
            global_ibs_val_df["global_ibs_similarity"],
            quantiles=[0.25, 0.75, 0.9, 0.95, 0.99],
        )
    # Within-synthetic diversity: sample at most max_within and compute exact global IBS NN.
    if n_synth <= args.max_within:
        ibs_within_pref = synth_pref
    else:
        ibs_within_pref = sample_bfile(
            synth_pref,
            out_dir / "synthetic.global_ibs_within_sample",
            args.max_within,
            54321,
            args.plink2,
            args.threads,
        )
    compute_global_ibs_nn(
        ibs_within_pref,
        ibs_within_pref,
        global_ibs_within_path,
        exclude_self=True,
        query_chunk=args.ibs_query_chunk,
        reference_chunk=args.ibs_reference_chunk,
    )
    global_ibs_within_df = pd.read_csv(global_ibs_within_path, sep="\t")
    global_ibs_within_stats = summarize_values(
        global_ibs_within_df["global_ibs_similarity"],
        quantiles=[0.25, 0.75, 0.9, 0.95, 0.99],
    )
    ibs_calibrated_rows = []
    if val_pref:
        synth_ibs = global_ibs_synth_df["global_ibs_similarity"].astype(float)
        val_ibs = global_ibs_val_df["global_ibs_similarity"].astype(float)
        val_p99 = val_ibs.quantile(0.99)
        val_p999 = val_ibs.quantile(0.999)
        ibs_calibrated_rows.extend([
            {
                "metric": "frac_synthetic_above_validation_p99_global_ibs",
                "value": float((synth_ibs > val_p99).mean()),
                "validation_threshold": float(val_p99),
            },
            {
                "metric": "frac_synthetic_above_validation_p999_global_ibs",
                "value": float((synth_ibs > val_p999).mean()),
                "validation_threshold": float(val_p999),
            },
            {
                "metric": "ratio_synthetic_to_validation_p99_global_ibs",
                "value": float(synth_ibs.quantile(0.99) / val_p99),
                "validation_threshold": float(val_p99),
            },
            {
                "metric": "ratio_synthetic_to_validation_median_global_ibs",
                "value": float(synth_ibs.median() / val_ibs.median()),
                "validation_threshold": float(val_ibs.median()),
            },
        ])
        pd.DataFrame(ibs_calibrated_rows).to_csv(
            out_dir / "validation_calibrated_global_ibs_metrics.tsv",
            sep="\t",
            index=False,
        )

    summary_rows: List[Dict[str, object]] = []
    row = {"metric": "kinship_train_synthetic_distribution"}
    row.update(kin_stats)
    summary_rows.append(row)
    row = {"metric": "max_kinship_per_synthetic"}
    row.update(max_stats)
    summary_rows.append(row)
    if val_pref:
        row = {"metric": "kinship_train_validation_distribution"}
        row.update(val_kin_stats)
        summary_rows.append(row)
        row = {"metric": "max_kinship_per_validation"}
        row.update(val_max_stats)
        summary_rows.append(row)
    row = {"metric": "kinship_within_synthetic"}
    row.update(within_stats)
    summary_rows.append(row)
    row = {"metric": "global_ibs_synth_train"}
    row.update(global_ibs_synth_stats)
    summary_rows.append(row)
    if val_pref:
        row = {"metric": "global_ibs_val_train"}
        row.update(global_ibs_val_stats)
        summary_rows.append(row)
    row = {"metric": "global_ibs_within_synthetic"}
    row.update(global_ibs_within_stats)
    summary_rows.append(row)
    if val_pref:
        for r in ibs_calibrated_rows:
            summary_rows.append({
                "metric": r["metric"],
                "mean": r["value"],
                "median": r["value"],
                "q25": np.nan,
                "q75": np.nan,
                "q90": np.nan,
                "q95": np.nan,
                "q99": np.nan,
                "max": np.nan,
                "min": np.nan,
            })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(summary_path, sep="\t", index=False)

    sys.stderr.write(f"Summary written to {summary_path}\n")
    sys.stderr.write(f"Kinship pairs: {kin_pair_path}\n")
    if val_pref:
        sys.stderr.write(f"Validation-to-train kinship pairs: {val_kin_pair_path}\n")
        sys.stderr.write(f"Validation-to-train max kinship: {out_dir / 'validation_to_train_max_kinship.tsv'}\n")
    sys.stderr.write(f"Within-synthetic kinship: {within_path}\n")
    sys.stderr.write(f"Global IBS synth-to-train: {global_ibs_synth_path}\n")
    sys.stderr.write(f"Global IBS within-synthetic: {global_ibs_within_path}\n")
    if val_pref:
        sys.stderr.write(f"Global IBS validation-to-train: {global_ibs_val_path}\n")
        sys.stderr.write(
            f"Validation-calibrated global IBS metrics: "
            f"{out_dir / 'validation_calibrated_global_ibs_metrics.tsv'}\n"
        )


if __name__ == "__main__":
    main()

