"""Step 4 (Nov 22): PCA baseline + metric sanity checks.

    python run_pca_baseline.py data/processed/s11_VIS_50ms.npz

Chooses the PCA dimension by 5-fold CV over train trials, then reports test bits/spike for:
    PCA (best d), PSTH reference, and a shuffled-latent control (should be <= ~0).
B and C score their models the same way:  from hopscotch.metric import evaluate, cv_select
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hopscotch.data import describe, load_dataset
from hopscotch.metric import cv_select, evaluate
from hopscotch.models import PCAModel, PSTHModel

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--dims", default="1,2,3,4,6,8,12,16")
ap.add_argument("--alpha", type=float, default=1e-3)
ap.add_argument("--out-dir", default="results")
args = ap.parse_args()

ds = load_dataset(args.dataset)
describe(ds)
dims = [int(x) for x in args.dims.split(",") if int(x) <= ds["heldin"].sum()]

print("PCA: choosing d by CV over train trials")
best_d, cv = cv_select(lambda d: PCAModel(d), dims, ds, alpha=args.alpha)
print(f"best d = {best_d}")

res = {
    "pca": evaluate(PCAModel(best_d), ds, alpha=args.alpha),
    "psth": evaluate(PSTHModel(), ds, alpha=args.alpha),
    "pca_shuffled": evaluate(PCAModel(best_d), ds, alpha=args.alpha, shuffle_control=True),
}
print("\nTEST bits/spike on held-out neurons:")
for k, r in res.items():
    print(f"  {k:14s} {r['bps']:+.4f}")
if res["pca_shuffled"]["bps"] > 0.02:
    print("WARNING: shuffled control scores > 0 - check for leakage")

name = ds["meta"]["name"]
os.makedirs(args.out_dir, exist_ok=True)
summary = dict(dataset=name, best_d=best_d, alpha=args.alpha,
               cv={int(d): [float(s) for s in v] for d, v in cv.items()},
               test={k: float(r["bps"]) for k, r in res.items()})
with open(os.path.join(args.out_dir, f"pca_{name}.json"), "w") as f:
    json.dump(summary, f, indent=2)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
m = [np.mean(cv[d]) for d in dims]
se = [np.std(cv[d]) / np.sqrt(len(cv[d])) for d in dims]
ax[0].errorbar(dims, m, se, marker="o")
ax[0].axhline(res["psth"]["bps"], ls="--", c="gray", label="PSTH (test)")
ax[0].set(xlabel="PCA dimension d", ylabel="CV bits/spike", title=f"{name}: PCA dimension")
ax[0].legend(frameon=False)
ax[1].hist(res["pca"]["bps_per_neuron"], bins=20)
ax[1].set(xlabel="bits/spike per held-out neuron", ylabel="neurons", title=f"PCA d={best_d}, test")
fig.tight_layout()
fig.savefig(os.path.join(args.out_dir, f"pca_{name}.png"), dpi=150)
print(f"saved {args.out_dir}/pca_{name}.json and .png")
