#!/usr/bin/env python
import argparse
import numpy as np
import pandas as pd
from bed_reader import open_bed

p = argparse.ArgumentParser()
p.add_argument("--train", required=True, help="PLINK prefix for training BED/BIM/FAM")
p.add_argument("--query", required=True, help="PLINK prefix for generated or validation BED/BIM/FAM")
p.add_argument("--out", required=True)
p.add_argument("--train-chunk", type=int, default=4096)
p.add_argument("--query-chunk", type=int, default=256)
p.add_argument("--eps", type=float, default=1e-8)
args = p.parse_args()

train = open_bed(args.train + ".bed", count_A1=True)
query = open_bed(args.query + ".bed", count_A1=True)

if train.sid_count != query.sid_count:
    raise ValueError(f"Variant count mismatch: train={train.sid_count}, query={query.sid_count}")

train_fam = pd.read_csv(args.train + ".fam", sep=r"\s+", header=None)
query_fam = pd.read_csv(args.query + ".fam", sep=r"\s+", header=None)

n_train = train.iid_count
n_query = query.iid_count
m = train.sid_count

# Estimate train allele frequencies in variant chunks.
p_hat = np.empty(m, dtype=np.float32)

for s0 in range(0, m, args.train_chunk):
    s1 = min(s0 + args.train_chunk, m)
    X = train.read(np.s_[:, s0:s1]).astype(np.float32)
    p_hat[s0:s1] = np.nanmean(X, axis=0) / 2.0

scale = np.sqrt(2.0 * p_hat * (1.0 - p_hat)).astype(np.float32)
scale = np.maximum(scale, args.eps)

best_dist2 = np.full(n_query, np.inf, dtype=np.float64)
best_train_idx = np.full(n_query, -1, dtype=np.int64)

for q0 in range(0, n_query, args.query_chunk):
    q1 = min(q0 + args.query_chunk, n_query)
    best_q = np.full(q1 - q0, np.inf, dtype=np.float64)
    best_j = np.full(q1 - q0, -1, dtype=np.int64)

    for t0 in range(0, n_train, args.train_chunk):
        t1 = min(t0 + args.train_chunk, n_train)
        D = np.zeros((q1 - q0, t1 - t0), dtype=np.float32)

        for s0 in range(0, m, args.train_chunk):
            s1 = min(s0 + args.train_chunk, m)

            T = train.read(np.s_[t0:t1, s0:s1]).astype(np.float32)
            Q = query.read(np.s_[q0:q1, s0:s1]).astype(np.float32)

            mean = 2.0 * p_hat[s0:s1]
            sc = scale[s0:s1]

            T = (T - mean) / sc
            Q = (Q - mean) / sc

            T[np.isnan(T)] = 0.0
            Q[np.isnan(Q)] = 0.0

            D += (
                np.sum(Q * Q, axis=1, keepdims=True)
                + np.sum(T * T, axis=1)[None, :]
                - 2.0 * (Q @ T.T)
            )

        local = np.argmin(D, axis=1)
        local_dist = D[np.arange(q1 - q0), local]

        improved = local_dist < best_q
        best_q[improved] = local_dist[improved]
        best_j[improved] = t0 + local[improved]

    best_dist2[q0:q1] = best_q
    best_train_idx[q0:q1] = best_j

out = pd.DataFrame({
    "query_fid": query_fam.iloc[:, 0].astype(str).to_numpy(),
    "query_iid": query_fam.iloc[:, 1].astype(str).to_numpy(),
    "nn_train_fid": train_fam.iloc[best_train_idx, 0].astype(str).to_numpy(),
    "nn_train_iid": train_fam.iloc[best_train_idx, 1].astype(str).to_numpy(),
    "nn_dist2": best_dist2,
    "nn_dist": np.sqrt(best_dist2),
    "n_variants": m,
})

out.to_csv(args.out, sep="\t", index=False)