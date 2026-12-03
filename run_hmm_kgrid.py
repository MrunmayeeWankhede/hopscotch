"""Extend the HMM's K grid with the same CV folds as run_hmm.py, and merge with its cv.json.

    python run_hmm_kgrid.py data/processed/s09_VIS_50ms.npz --states 32 40 48 64

For each new K: 5-fold CV over TRAIN trials (KFold seed 0, same folds as run_hmm.py), one fit per
fold, scored by held-out log-likelihood per bin (all neurons, the fold's validation trials) and by
co-smoothing bits/spike. Results are merged into results_hmm/<name>/cv.json (keys 'bps',
'll_per_bin'), and cv_full.png shows both curves over the whole grid.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import KFold

from hopscotch.data import load_dataset
from hopscotch.hmm import PoissonHMM
from hopscotch.metric import cosmooth

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--states", type=int, nargs="+", required=True)
ap.add_argument("--restarts", type=int, default=3)
ap.add_argument("--out-dir", default="results_hmm")
args = ap.parse_args()

ds = load_dataset(args.dataset)
name = ds["meta"]["name"]
path = os.path.join(args.out_dir, name, "cv.json")
cv = json.load(open(path))
train, counts, heldin = ds["train_trials"], ds["counts"], ds["heldin"]
kf = KFold(5, shuffle=True, random_state=0)

for K in args.states:
    bps, ll = [], []
    for i_fit, i_val in kf.split(train):
        m = PoissonHMM(K, n_restarts=args.restarts).fit(counts[train[i_fit]])
        bps.append(cosmooth(m, counts, train[i_fit], train[i_val], heldin, refit=False)["bps"])
        val = counts[train[i_val]]
        ll.append(m.log_likelihood(val) / val[..., 0].size)
    cv["bps"][str(K)] = bps
    cv["ll_per_bin"][str(K)] = ll
    print(f"{name} K={K:>3}: held-out LL/bin {np.mean(ll):.3f} +/- {np.std(ll) / np.sqrt(5):.3f}   "
          f"CV bits/spike {np.mean(bps):.4f} +/- {np.std(bps) / np.sqrt(5):.4f}", flush=True)
    json.dump(cv, open(path, "w"), indent=2)          # save after every K

ks = sorted(int(k) for k in cv["ll_per_bin"])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, key, lab in [(ax[0], "ll_per_bin", "held-out log-likelihood per bin"),
                    (ax[1], "bps", "CV co-smoothing bits/spike")]:
    mu = [np.mean(cv[key][str(k)]) for k in ks]
    se = [np.std(cv[key][str(k)]) / np.sqrt(5) for k in ks]
    a.errorbar(ks, mu, se, marker="o", capsize=3)
    a.set(xlabel="K (number of states)", ylabel=lab)
fig.suptitle(f"{name}: choosing K on train trials")
fig.tight_layout()
fig.savefig(os.path.join(args.out_dir, name, "cv_full.png"), dpi=150)
print(f"saved {path} and cv_full.png")
