#!/usr/bin/env python
import argparse
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--kin0", required=True)
p.add_argument("--left-prefix", required=True)
p.add_argument("--right-prefix", required=True)
p.add_argument("--all-left-ids", required=True)
p.add_argument("--threshold", type=float, required=True)
p.add_argument("--out", required=True)
args = p.parse_args()

kin = pd.read_csv(args.kin0, sep=r"\s+")

id1 = kin["ID1"].astype(str)
id2 = kin["ID2"].astype(str)

left_is_1 = id1.str.startswith(args.left_prefix) & id2.str.startswith(args.right_prefix)
left_is_2 = id2.str.startswith(args.left_prefix) & id1.str.startswith(args.right_prefix)

cross = kin.loc[left_is_1 | left_is_2].copy()
cross["query_fid"] = cross["FID1"].where(left_is_1, cross["FID2"])
cross["query_iid"] = cross["ID1"].where(left_is_1, cross["ID2"])
cross["train_fid"] = cross["FID2"].where(left_is_1, cross["FID1"])
cross["train_iid"] = cross["ID2"].where(left_is_1, cross["ID1"])

val_col = "KINSHIP" if "KINSHIP" in cross.columns else "Kinship"
cross = cross[["query_fid", "query_iid", "train_fid", "train_iid", val_col]]
cross = cross.rename(columns={val_col: "kinship"})

maxobs = (
    cross.sort_values("kinship", ascending=False)
    .drop_duplicates(["query_fid", "query_iid"])
    [["query_fid", "query_iid", "train_fid", "train_iid", "kinship"]]
)

all_left = pd.read_csv(args.all_left_ids, sep=r"\s+", header=None, names=["query_fid", "query_iid"])
out = all_left.merge(maxobs, on=["query_fid", "query_iid"], how="left")
out["emitted_above_threshold"] = out["kinship"].notna()
out["threshold"] = args.threshold

out.to_csv(args.out, sep="\t", index=False)