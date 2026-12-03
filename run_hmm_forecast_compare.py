"""Next-bin forecasting: HMM vs RR-VAR vs PCA persistence, per neuron, with Wilcoxon tests.

    python run_hmm_forecast_compare.py data/processed/s09_VIS_50ms.npz --hmm 48 --rrvar rrvar_p2
    python run_hmm_forecast_compare.py data/processed/s09_MB_50ms_n126.npz --hmm 64 --rrvar rrvar_p1

Compares the models at their main sizes (HMM K from held-out likelihood, RR-VAR rank 64, PCA d = 64)
and at size 8, using the shared evaluator (hopscotch/temporal.py, start = 3, all 126 neurons,
test trials). Writes results_hmm/team/forecast_<name>.json.
"""
import argparse
import itertools
import json
import os

import numpy as np
from scipy.stats import wilcoxon

from hopscotch import registry
from hopscotch.data import load_dataset
from hopscotch.hmm import PoissonHMM
from hopscotch.models import PCAModel
from hopscotch.temporal import PCAPersistence, evaluate_forecast

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--hmm", type=int, required=True)
ap.add_argument("--rrvar", required=True)
ap.add_argument("--out-dir", default="results_hmm/team")
args = ap.parse_args()

ds = load_dataset(args.dataset)
name = ds["meta"]["name"]
rr_cls, _ = registry.get(args.rrvar)
out = {}
for label, models in [("main", {f"hmm ({args.hmm})": PoissonHMM(args.hmm),
                                f"{args.rrvar} (64)": rr_cls(64),
                                "pca persistence (64)": PCAPersistence(PCAModel(64))}),
                      ("size 8", {"hmm (8)": PoissonHMM(8), f"{args.rrvar} (8)": rr_cls(8),
                                  "pca persistence (8)": PCAPersistence(PCAModel(8))})]:
    res = {k: evaluate_forecast(m, ds, start=3) for k, m in models.items()}
    print(f"\n{name}, {label}:")
    for k, r in res.items():
        print(f"  {k:24s} forecast bits/spike {r['bps']:+.4f}")
    pairs = []
    for a, b in itertools.combinations(res, 2):
        d = res[a]["bps_per_neuron"] - res[b]["bps_per_neuron"]
        p = float(wilcoxon(res[a]["bps_per_neuron"], res[b]["bps_per_neuron"]).pvalue)
        pairs.append(dict(a=a, b=b, mean_diff=float(d.mean()), a_better=int((d > 0).sum()), p=p))
        print(f"  {a} - {b}: mean diff {d.mean():+.4f}, {a} better on {(d > 0).sum()}/{len(d)} "
              f"neurons, p = {p:.3g}")
    out[label] = dict(bps={k: float(r["bps"]) for k, r in res.items()}, pairs=pairs)

os.makedirs(args.out_dir, exist_ok=True)
json.dump(out, open(os.path.join(args.out_dir, f"forecast_{name}.json"), "w"), indent=2)
print(f"saved {args.out_dir}/forecast_{name}.json")
