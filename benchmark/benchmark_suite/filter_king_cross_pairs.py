#!/usr/bin/env python
import argparse
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--kin0", required=True)
p.add_argument("--train-ids", required=True)
p.add_argument("--query-ids", required=True)
p.add_argument("--out-pairs", required=True)
p.add_argument("--out-max", required=True)
args = p.parse_args()

def load_ids(path):
    x = pd.read_csv(path, sep=r"\s+", header=None, dtype=str)
    return set(zip(x.iloc[:, 0], x.iloc[:, 1]))

train = load_ids(args.train_ids)
query = load_ids(args.query_ids)

k = pd.read_csv(args.kin0, sep=r"\s+", dtype=str)
k.rename(columns={"#FID1": "FID1"}, inplace=True)

id1 = list(zip(k["FID1"], k["IID1"]))
id2 = list(zip(k["FID2"], k["IID2"]))

mask = [
    ((a in query and b in train) or (a in train and b in query))
    for a, b in zip(id1, id2)
]

k = k.loc[mask].copy()
k["KINSHIP"] = k["KINSHIP"].astype(float)

k["QUERY_FID"] = [
    f1 if (f1, i1) in query else f2
    for f1, i1, f2, i2 in zip(k["FID1"], k["IID1"], k["FID2"], k["IID2"])
]
k["QUERY_IID"] = [
    i1 if (f1, i1) in query else i2
    for f1, i1, f2, i2 in zip(k["FID1"], k["IID1"], k["FID2"], k["IID2"])
]
k["TRAIN_FID"] = [
    f2 if (f1, i1) in query else f1
    for f1, i1, f2, i2 in zip(k["FID1"], k["IID1"], k["FID2"], k["IID2"])
]
k["TRAIN_IID"] = [
    i2 if (f1, i1) in query else i1
    for f1, i1, f2, i2 in zip(k["FID1"], k["IID1"], k["FID2"], k["IID2"])
]

pairs = k[["QUERY_FID", "QUERY_IID", "TRAIN_FID", "TRAIN_IID", "KINSHIP"]].copy()
pairs.to_csv(args.out_pairs, sep="\t", index=False)

max_k = (
    pairs.sort_values("KINSHIP", ascending=False)
    .drop_duplicates(["QUERY_FID", "QUERY_IID"])
    .rename(columns={"KINSHIP": "max_train_kinship"})
)

max_k.to_csv(args.out_max, sep="\t", index=False)