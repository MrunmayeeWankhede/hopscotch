"""RQ3a: do the latents predict the upcoming choice before movement starts?

    python run_choice_decoding.py data/processed/s09_VIS_50ms.npz --model pca --param 8

Uses go trials (response -1 or +1) whose movement starts >= 0.1 s after the stimulus.
  1. Pre-movement decoding: each trial's latents averaged from stimulus onset to its own
     movement onset -> 5-fold CV logistic regression, balanced accuracy, permutation p-value.
  2. Time course: the same per 50 ms bin, using only trials not yet moving by the end of the bin.
Reference: the same decoding from all neurons' sqrt counts (how much the latents keep).
The model is fit on train trials; latents are inferred on all trials from all neurons.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hopscotch import registry
from hopscotch.analysis import (choice_labels, decode, go_trials, latents_all_trials,
                                pre_movement_mean, time_resolved)
from hopscotch.data import describe, load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--model", default="pca")
ap.add_argument("--param", type=int, required=True, help="K / d / rank (use the CV choice)")
ap.add_argument("--min-onset", type=float, default=0.1)
ap.add_argument("--n-perm", type=int, default=200)
ap.add_argument("--out-dir", default="results")
args = ap.parse_args()

ds = load_dataset(args.dataset)
describe(ds)
beh, t = ds["behavior"], ds["t"]
bin_s = ds["meta"]["bin_ms"] / 1000
cls, _ = registry.get(args.model)
Z = latents_all_trials(cls(args.param), ds)
S = np.sqrt(ds["counts"].astype(float))                       # all-neuron reference

trials = go_trials(beh, args.min_onset)
y = choice_labels(beh, trials)
print(f"\n{len(trials)} go trials with movement onset >= {args.min_onset} s "
      f"({y.sum()} response=+1, {len(y) - y.sum()} response=-1); chance = 0.50")
res = {}
for lab, F in [(f"{args.model} ({args.param})", Z), ("all neurons", S)]:
    r = decode(pre_movement_mean(F, beh, t, bin_s, trials), y, n_perm=args.n_perm)
    res[lab] = r
    print(f"  {lab:18s} pre-movement balanced accuracy {r['acc']:.3f}  "
          f"(permutation p = {r['p']:.3f})")

print("\ntime course ...")
tc = {lab: time_resolved(F, beh, t, bin_s, trials) for lab, F in
      [(f"{args.model} ({args.param})", Z), ("all neurons", S)]}

name = ds["meta"]["name"]
os.makedirs(args.out_dir, exist_ok=True)
tag = f"{args.model}{args.param}_{name}"
with open(os.path.join(args.out_dir, f"choice_{tag}.json"), "w") as f:
    json.dump(dict(dataset=name, model=args.model, param=args.param, min_onset=args.min_onset,
                   n_trials=len(trials),
                   pre_movement={k: {kk: float(vv) for kk, vv in v.items()} for k, v in res.items()},
                   time_course={k: v.tolist() for k, v in tc.items()}), f, indent=2)

fig, ax = plt.subplots(figsize=(6, 3.8))
for lab, arr in tc.items():
    ax.plot(arr[:, 0], arr[:, 1], marker="o", ms=3, label=lab)
ax.axhline(0.5, c="gray", ls="--", lw=0.8)
ax.axvline(0, c="k", lw=0.8)
ax.axvline(np.median(beh["move_onset"].to_numpy()[trials]), c="r", ls=":", lw=1,
           label="median movement onset")
ax2 = ax.twinx()
first = next(iter(tc.values()))
ax2.plot(first[:, 0], first[:, 2], c="0.7", lw=1)
ax2.set_ylabel("trials not yet moving", color="0.5")
ax.set(xlabel="s from stimulus onset", ylabel="balanced accuracy (choice)",
       title=f"{name}: choice decoding before movement")
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(args.out_dir, f"choice_{tag}.png"), dpi=150)
print(f"saved {args.out_dir}/choice_{tag}.json and .png")
