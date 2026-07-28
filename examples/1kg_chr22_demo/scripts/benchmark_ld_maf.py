#!/usr/bin/env python
"""Self-contained LD + MAF fidelity benchmark for the 1KG chr22 demo.

Compares synthetic genotype calls against the real (training) panel using the
same two metric families as the HELICS benchmark suite, but with no
harmonization/manifests required (both matrices share the same variant order):

  * MAF: r2 = Pearson(freq_synth, freq_real)**2 and MAE = mean|freq_synth-freq_real|,
    over subsets {all, real-MAF<0.2, real-MAF<0.05}.
  * LD : per-block Frobenius of the genotype-dosage correlation-matrix difference,
    normalized by block size p. Blocks are consecutive windows of --window-snps
    variants by default (robust and self-contained); optionally, real LD blocks
    can be supplied via --blocks-det.

Inputs
  --real-h5      H5 cache with dataset X = [samples, variants] (int {0,1,2})
  --synth-calls  .npy of shape [n_synth, variants], values {0,1,2}
  --bim          PLINK .bim giving the variant order (IDs must match .blocks.det)
  --window-snps  LD block size in variants (default 50) when --blocks-det is absent
  --blocks-det   optional PLINK `--blocks` .blocks.det (CHR BP1 BP2 KB NSNPS SNPS)

Outputs (into --out-dir): maf_metrics.tsv, ld_block_metrics.tsv,
fidelity_summary.tsv, and fidelity_figure.png.
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np


# --------------------------- LD helpers (numpy only) -------------------------
def corr_matrix(X: np.ndarray) -> np.ndarray:
    """Pairwise Pearson correlation across columns of X (NaN-safe, ddof=1)."""
    mu = np.nanmean(X, axis=0)
    Xc = X - mu
    sd = np.nanstd(Xc, axis=0, ddof=1)
    valid = np.isfinite(sd) & (sd > 0)
    Z = np.full_like(Xc, np.nan, dtype=np.float64)
    Z[:, valid] = Xc[:, valid] / sd[valid]
    Z0 = np.where(np.isfinite(Z), Z, 0.0)
    M = np.isfinite(Z).astype(np.float64)
    n_ij = M.T @ M
    with np.errstate(invalid="ignore", divide="ignore"):
        R = (Z0.T @ Z0) / (n_ij - 1.0)
    R[n_ij < 2] = np.nan
    return R


def masked_frobenius(A: np.ndarray, B: np.ndarray) -> float:
    mask = np.isfinite(A) & np.isfinite(B)
    if not np.any(mask):
        return float("nan")
    return float(np.sqrt(np.sum((A - B)[mask] ** 2)))


def parse_blocks_det(path: str, min_snps: int) -> list[list[str]]:
    blocks: list[list[str]] = []
    with open(path) as fh:
        fh.readline()  # header
        for line in fh:
            parts = line.split()
            if len(parts) < 6:
                continue
            try:
                nsnps = int(parts[4])
            except ValueError:
                continue
            snps = parts[5].split("|")
            if nsnps >= min_snps and len(snps) == nsnps:
                blocks.append(snps)
    return blocks


# --------------------------------- main --------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="LD + MAF fidelity benchmark (synthetic vs real).")
    p.add_argument("--real-h5", required=True)
    p.add_argument("--synth-calls", required=True)
    p.add_argument("--bim", required=True)
    p.add_argument("--window-snps", type=int, default=50,
                   help="LD block size (consecutive variants) when --blocks-det is not given")
    p.add_argument("--blocks-det", default=None,
                   help="Optional PLINK --blocks .blocks.det to use real LD blocks instead of windows")
    p.add_argument("--block-min-snps", type=int, default=20)
    p.add_argument("--min-snps-per-block", type=int, default=5)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--method-label", default="HELICS-uncond-1KG")
    args = p.parse_args()

    import h5py

    os.makedirs(args.out_dir, exist_ok=True)
    with h5py.File(args.real_h5, "r") as h:
        Xr = h["X"][:].astype(np.float64)
    Xs = np.load(args.synth_calls).astype(np.float64)
    if Xr.shape[1] != Xs.shape[1]:
        raise ValueError(f"variant count mismatch: real {Xr.shape} vs synth {Xs.shape}")
    ids = [ln.split()[1] for ln in open(args.bim)]
    id_to_col = {v: i for i, v in enumerate(ids)}
    P = Xr.shape[1]

    # ---- MAF ----
    fr, fs = Xr.mean(0) / 2.0, Xs.mean(0) / 2.0
    def maf_row(mask, label):
        n = int(mask.sum())
        if n == 0:
            return dict(method=args.method_label, subset=label, n_variants=0, r2=float("nan"), mae=float("nan"))
        r = np.corrcoef(fr[mask], fs[mask])[0, 1]
        return dict(method=args.method_label, subset=label, n_variants=n,
                    r2=float(r ** 2), mae=float(np.abs(fr[mask] - fs[mask]).mean()))
    maf_rows = [maf_row(np.ones(P, bool), "all"),
                maf_row(fr < 0.2, "MAF_lt_0.2"),
                maf_row(fr < 0.05, "MAF_lt_0.05")]
    with open(os.path.join(args.out_dir, "maf_metrics.tsv"), "w") as f:
        f.write("method\tsubset\tn_variants\tr2\tmae\n")
        for r in maf_rows:
            f.write(f"{r['method']}\t{r['subset']}\t{r['n_variants']}\t{r['r2']:.6f}\t{r['mae']:.6f}\n")

    # ---- LD ----
    # Build blocks as column-index arrays: real .blocks.det if given, else windows.
    if args.blocks_det and os.path.exists(args.blocks_det):
        block_cols = []
        for snps in parse_blocks_det(args.blocks_det, args.block_min_snps):
            cols = [id_to_col[s] for s in snps if s in id_to_col]
            block_cols.append(cols)
        ld_source = f"blocks.det ({os.path.basename(args.blocks_det)})"
    else:
        w = max(2, args.window_snps)
        block_cols = [list(range(s, min(s + w, P))) for s in range(0, P, w)]
        ld_source = f"windows of {w} SNPs"

    ld = []
    for b_idx, cols in enumerate(block_cols):
        if len(cols) < args.min_snps_per_block:
            continue
        cols = np.array(cols, int)
        frob = masked_frobenius(corr_matrix(Xr[:, cols]), corr_matrix(Xs[:, cols]))
        if not np.isfinite(frob):
            continue
        p_ = len(cols)
        ld.append((b_idx, p_, frob / math.sqrt(p_ * p_)))
    with open(os.path.join(args.out_dir, "ld_block_metrics.tsv"), "w") as f:
        f.write("method\tchrom\tblock_idx\tn_snps\tfrobenius\n")
        for b_idx, p_, fro in ld:
            f.write(f"{args.method_label}\t{ids[0].split(':')[0]}\t{b_idx}\t{p_}\t{fro:.6f}\n")

    frobs = np.array([x[2] for x in ld], dtype=float)
    nsnps = np.array([x[1] for x in ld], dtype=float)
    def g(label, key):
        return next(r[key] for r in maf_rows if r["subset"] == label)
    with open(os.path.join(args.out_dir, "fidelity_summary.tsv"), "w") as f:
        cols = ["method", "maf_r2_all", "maf_r2_MAF_lt_0.2", "maf_r2_MAF_lt_0.05",
                "maf_mae_all", "n_variants",
                "ld_frobenius_mean", "ld_frobenius_median", "ld_frobenius_sd",
                "n_valid_blocks", "mean_block_snps"]
        f.write("\t".join(cols) + "\n")
        vals = [args.method_label, g("all", "r2"), g("MAF_lt_0.2", "r2"), g("MAF_lt_0.05", "r2"),
                g("all", "mae"), g("all", "n_variants"),
                float(frobs.mean()) if len(frobs) else float("nan"),
                float(np.median(frobs)) if len(frobs) else float("nan"),
                float(frobs.std()) if len(frobs) else float("nan"),
                len(frobs), float(nsnps.mean()) if len(nsnps) else float("nan")]
        f.write("\t".join(str(v) for v in vals) + "\n")

    # ---- figure ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        INK, BLUE, ORANGE = "#1a1a1a", "#3b6fb0", "#e08214"
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        ax[0].hexbin(fr, fs, gridsize=55, bins="log", cmap="Blues", mincnt=1)
        ax[0].plot([0, 1], [0, 1], color=ORANGE, lw=2, label="y = x")
        ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1); ax[0].set_aspect("equal")
        ax[0].set_xlabel("real allele frequency"); ax[0].set_ylabel("synthetic allele frequency")
        ax[0].set_title(f"MAF  r²(all)={g('all','r2'):.3f}", color=INK)
        ax[0].legend(loc="lower right", frameon=False)
        if len(frobs):
            ax[1].hist(frobs, bins=20, color=BLUE, edgecolor="white")
            ax[1].axvline(frobs.mean(), color=ORANGE, lw=2, label=f"mean={frobs.mean():.3f}")
            ax[1].legend(loc="upper right", frameon=False)
        ax[1].set_xlabel(r"per-block LD Frobenius (‖R_real−R_synth‖$_F$ / p)")
        ax[1].set_ylabel("number of LD blocks")
        ax[1].set_title(f"LD  {len(frobs)} blocks · median {np.median(frobs):.3f}" if len(frobs) else "LD (no blocks)", color=INK)
        for a in ax:
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "fidelity_figure.png"), dpi=150, bbox_inches="tight")
    except Exception as exc:  # figure is optional
        print(f"[benchmark] figure skipped: {exc}")

    print(f"real {Xr.shape}  synth {Xs.shape}")
    print("MAF r2:  all=%.3f  <0.2=%.3f  <0.05=%.3f" % (g("all", "r2"), g("MAF_lt_0.2", "r2"), g("MAF_lt_0.05", "r2")))
    if len(frobs):
        print("LD  Frobenius (%s): n_blocks=%d  mean=%.4f  median=%.4f"
              % (ld_source, len(frobs), frobs.mean(), np.median(frobs)))
    print("wrote metrics + figure to", args.out_dir)


if __name__ == "__main__":
    main()
