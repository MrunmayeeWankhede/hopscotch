"""RQ1: compare models on held-out-neuron prediction (test trials).

    python run_comparison.py data/processed/s09_VIS_50ms.npz --models pca
    python run_comparison.py data/processed/s09_VIS_50ms.npz --models pca,hmm,rrvar --fixed pca=8

Each model's K / d / rank is chosen by CV on train trials (values listed in hopscotch/registry.py),
unless given with --fixed name=value. --fixed can be repeated; a fixed entry is added as an extra
row (e.g. PCA at the RR-VAR rank, for a matched-dimension comparison).
Models are compared per held-out neuron with a Wilcoxon signed-rank test.
"""
import argparse
import json
import os
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from hopscotch import registry
from hopscotch.data import describe, load_dataset
from hopscotch.metric import cv_select, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--models", default="pca")
ap.add_argument("--fixed", action="append", default=[], help="name=value, e.g. pca=8")
ap.add_argument("--alpha", type=float, default=1e-3)
ap.add_argument("--out-dir", default="results")
args = ap.parse_args()

ds = load_dataset(args.dataset)
describe(ds)
runs = [(m, None) for m in args.models.split(",")]
runs += [(f.split("=")[0], int(f.split("=")[1])) for f in args.fixed]

rows, cv_curves = [], {}
for name, fixed in runs:
    cls, grid = registry.get(name)
    if fixed is None:
        grid = [g for g in grid if g <= ds["heldin"].sum()]
        print(f"\n{name}: choosing parameter by CV over train trials")
        best, cv = cv_select(lambda p: cls(p), grid, ds, alpha=args.alpha)
        cv_curves[name] = {int(p): float(np.mean(v)) for p, v in cv.items()}
        label = f"{name} ({best})"
    else:
        best, label = fixed, f"{name} ({fixed}, fixed)"
    r = evaluate(cls(best), ds, alpha=args.alpha)
    rows.append(dict(label=label, model=name, param=int(best), bps=float(r["bps"]),
                     per_neuron=r["bps_per_neuron"]))
    print(f"{label}: test bits/spike = {r['bps']:+.4f}")

print("\nTEST bits/spike on held-out neurons")
for r in rows:
    print(f"  {r['label']:22s} {r['bps']:+.4f}")
pairs = []
if len(rows) > 1:
    print("\nPaired comparison over held-out neurons (Wilcoxon signed-rank)")
    for a, b in combinations(rows, 2):
        diff = a["per_neuron"] - b["per_neuron"]
        p = wilcoxon(a["per_neuron"], b["per_neuron"]).pvalue
        better = (diff > 0).sum()
        pairs.append(dict(a=a["label"], b=b["label"], mean_diff=float(diff.mean()), p=float(p),
                          n_a_better=int(better), n=len(diff)))
        print(f"  {a['label']} - {b['label']}: mean diff {diff.mean():+.4f}, "
              f"{a['label']} better on {better}/{len(diff)} neurons, p = {p:.3g}")

name = ds["meta"]["name"]
os.makedirs(args.out_dir, exist_ok=True)
with open(os.path.join(args.out_dir, f"comparison_{name}.json"), "w") as f:
    json.dump(dict(dataset=name, alpha=args.alpha, cv_curves=cv_curves, pairs=pairs,
                   test=[{k: v for k, v in r.items() if k != "per_neuron"} for r in rows],
                   per_neuron={r["label"]: r["per_neuron"].tolist() for r in rows}), f, indent=2)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
x = np.arange(len(rows))
ax[0].bar(x, [r["bps"] for r in rows], color="#9db4d0")
for i, r in enumerate(rows):
    ax[0].scatter(np.full(len(r["per_neuron"]), i) + np.random.default_rng(i).uniform(
        -0.15, 0.15, len(r["per_neuron"])), r["per_neuron"], s=8, c="k", alpha=0.5)
ax[0].axhline(0, c="gray", lw=0.8)
ax[0].set_xticks(x, [r["label"] for r in rows], rotation=20)
ax[0].set(ylabel="test bits/spike", title=f"{name}: held-out neurons")
for m, curve in cv_curves.items():
    ax[1].plot(list(curve), list(curve.values()), marker="o", label=m)
ax[1].set(xlabel="K / d / rank", ylabel="CV bits/spike", title="model selection (train trials)")
ax[1].legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(args.out_dir, f"comparison_{name}.png"), dpi=150)
print(f"\nsaved {args.out_dir}/comparison_{name}.json and .png")
