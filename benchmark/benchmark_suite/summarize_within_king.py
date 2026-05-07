#!/usr/bin/env python
import argparse
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--kin0", required=True)
p.add_argument("--out-prefix", required=True)
args = p.parse_args()

kin = pd.read_csv(args.kin0, sep=r"\s+")
val_col = "KINSHIP" if "KINSHIP" in kin.columns else "Kinship"
kin = kin.rename(columns={val_col: "kinship"})

kin.to_csv(f"{args.out_prefix}.all_pairwise_kinship.tsv", sep="\t", index=False)
kin.rename(columns={"#FID1": "FID1"}, inplace=True)

per_sample = []
for fid_col, id_col in [("FID1", "IID1"), ("FID2", "IID2")]:
    tmp = kin[[fid_col, id_col, "kinship"]].rename(columns={fid_col: "fid", id_col: "iid"})
    per_sample.append(tmp)

per_sample = pd.concat(per_sample, axis=0)
max_per_sample = (
    per_sample.groupby(["fid", "iid"], as_index=False)["kinship"]
    .max()
    .rename(columns={"kinship": "max_within_generated_kinship"})
)

max_per_sample.to_csv(f"{args.out_prefix}.max_per_sample_kinship.tsv", sep="\t", index=False)

summary = pd.DataFrame({
    "metric": ["mean", "median", "p98", "p99", "max"],
    "value": [
        kin["kinship"].mean(),
        kin["kinship"].median(),
        kin["kinship"].quantile(0.98),
        kin["kinship"].quantile(0.99),
        kin["kinship"].max(),
    ],
    "n_pairs": [len(kin)] * 5,
})

summary.to_csv(f"{args.out_prefix}.summary.tsv", sep="\t", index=False)