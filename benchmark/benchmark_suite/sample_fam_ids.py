#!/usr/bin/env python
import argparse
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--fam", required=True)
p.add_argument("--n", type=int, required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--out", required=True)
args = p.parse_args()

fam = pd.read_csv(args.fam, sep=r"\s+", header=None)
ids = fam[[0, 1]].copy()

rng = np.random.default_rng(args.seed)
if len(ids) > args.n:
    idx = rng.choice(len(ids), size=args.n, replace=False)
    ids = ids.iloc[np.sort(idx)]

ids.to_csv(args.out, sep="\t", header=False, index=False)