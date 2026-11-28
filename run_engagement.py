"""RQ3: does HMM state occupancy differ between engaged and disengaged trials?

    python run_engagement.py data/processed/s09_VIS_50ms.npz --model hmm --param 6
    python run_engagement.py data/processed/s09_VIS_50ms.npz --model pca --param 8 --stand-in-K 4

For the HMM, occupancy = average posterior state probability over each trial's bins.
For a model without discrete states (PCA, RR-VAR), states are a STAND-IN: k-means with
--stand-in-K clusters on the latents (fit on train trials). Use this only as a pipeline check.
Tested on (a) all trials and (b) NoGo trials only, because disengaged trials are mostly NoGo
(no movement): (b) checks that a difference isn't just "moving vs not moving".
Disengaged trials come in runs, so trials aren't independent: treat p-values as exploratory.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans

from hopscotch import registry
from hopscotch.analysis import engagement_test, latents_all_trials, occupancy
from hopscotch.data import describe, load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--model", default="hmm")
ap.add_argument("--param", type=int, required=True)
ap.add_argument("--stand-in-K", type=int, default=4)
ap.add_argument("--n-perm", type=int, default=200)
ap.add_argument("--out-dir", default="results")
args = ap.parse_args()

ds = load_dataset(args.dataset)
describe(ds)
beh = ds["behavior"]
cls, _ = registry.get(args.model)
Z = latents_all_trials(cls(args.param), ds)

is_prob = (Z.min() >= -1e-6) and np.allclose(Z.sum(-1), 1, atol=1e-3)
if is_prob:
    P, kind = Z, "posterior state probabilities"
else:
    K = args.stand_in_K
    km = KMeans(K, n_init=10, random_state=0).fit(Z[ds["train_trials"]].reshape(-1, Z.shape[-1]))
    P = np.eye(K)[km.predict(Z.reshape(-1, Z.shape[-1]))].reshape(*Z.shape[:2], K)
    kind = f"STAND-IN: k-means (K={K}) on {args.model} latents - not an HMM"
print(f"states: {kind}")

occ = occupancy(P)
engaged = beh["engaged"].to_numpy().astype(bool)
nogo = beh["response"].to_numpy() == 0
out = {}
for subset, m in [("all trials", np.ones(len(beh), bool)), ("NoGo trials only", nogo)]:
    rows, dec = engagement_test(occ[m], engaged[m], n_perm=args.n_perm)
    out[subset] = dict(n_engaged=int(engaged[m].sum()), n_disengaged=int((~engaged[m]).sum()),
                       states=rows, decoding=dec)
    print(f"\n{subset}: {engaged[m].sum()} engaged, {(~engaged[m]).sum()} disengaged")
    for r in rows:
        print(f"  state {r['state']}: occupancy engaged {r['engaged_mean']:.3f} vs disengaged "
              f"{r['disengaged_mean']:.3f}   p = {r['p']:.3g} (Bonferroni {r['p_bonf']:.3g})")
    if dec:
        print(f"  decode engaged/disengaged from occupancy: balanced accuracy {dec['acc']:.3f} "
              f"(permutation p = {dec['p']:.3f})")

name = ds["meta"]["name"]
tag = f"{args.model}{args.param}_{name}"
os.makedirs(args.out_dir, exist_ok=True)
with open(os.path.join(args.out_dir, f"engagement_{tag}.json"), "w") as f:
    json.dump(dict(dataset=name, model=args.model, param=args.param, states=kind, results=out),
              f, indent=2, default=float)

K = occ.shape[1]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1, 2]))
w = 0.38
ax[0].bar(np.arange(K) - w / 2, occ[engaged].mean(0), w, label="engaged")
ax[0].bar(np.arange(K) + w / 2, occ[~engaged].mean(0), w, label="disengaged")
ax[0].set(xlabel="state", ylabel="mean occupancy", title="all trials")
ax[0].set_xticks(range(K))
ax[0].legend(frameon=False)
ax[1].stackplot(np.arange(len(beh)), occ.T, alpha=0.8, labels=[f"state {k}" for k in range(K)])
for i in np.flatnonzero(~engaged):
    ax[1].axvspan(i - 0.5, i + 0.5, color="k", alpha=0.25, lw=0)
ax[1].set(xlabel="trial (shaded = disengaged)", ylabel="occupancy", xlim=(0, len(beh) - 1),
          ylim=(0, 1), title=kind)
ax[1].legend(frameon=False, fontsize=7, loc="upper right", ncol=K)
fig.tight_layout()
fig.savefig(os.path.join(args.out_dir, f"engagement_{tag}.png"), dpi=150)
print(f"\nsaved {args.out_dir}/engagement_{tag}.json and .png")
