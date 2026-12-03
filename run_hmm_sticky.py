"""Stickiness sensitivity: does forcing states to last longer cost accuracy, and does it cost one
region more than the other?

    python run_hmm_sticky.py data/processed/s09_VIS_50ms.npz --K 48
    python run_hmm_sticky.py data/processed/s09_MB_50ms_n126.npz --K 64

K is fixed (the best-fitting K from run_hmm_kgrid.py); only the stickiness s changes:
A <- (A + s I) / (1 + s), i.e. states forced to last (1 + s) times longer. For each s the HMM is
fit on train trials and scored on test trials by:
  heldout_ll_per_bin   log-likelihood of the test trials (all neurons), per bin
  cosmoothing_bps      held-out-neuron prediction (primary team metric)
  forecast_bps         one-step-ahead prediction (shared evaluator, start = 3)
  median_dwell_ms      typical state duration implied by the fitted transition matrix
  switches_per_s       how often the most likely state actually changes on test trials
This is a sensitivity analysis: nothing is chosen from these test-trial scores.
s = 0 is the final model at the chosen K. Writes results_hmm/<name>/sticky.json.
"""
import argparse
import json
import os

import numpy as np

from hopscotch.data import load_dataset
from hopscotch.hmm import PoissonHMM
from hopscotch.metric import cosmooth
from hopscotch.temporal import evaluate_forecast

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--K", type=int, required=True)
ap.add_argument("--s", type=float, nargs="+", default=[0, 1, 3, 9])
ap.add_argument("--out-dir", default="results_hmm")
args = ap.parse_args()

ds = load_dataset(args.dataset)
name, dt = ds["meta"]["name"], ds["meta"]["bin_ms"] / 1000
c, tr, te, heldin = ds["counts"], ds["train_trials"], ds["test_trials"], ds["heldin"]
out = os.path.join(args.out_dir, name)
os.makedirs(out, exist_ok=True)

rows = []
for s in args.s:
    m = PoissonHMM(args.K, stickiness=s).fit(c[tr])
    z = m.infer(c[te], np.ones(c.shape[-1], bool)).argmax(-1)
    row = dict(s=s, K=args.K,
               heldout_ll_per_bin=m.log_likelihood(c[te]) / c[te][..., 0].size,
               cosmoothing_bps=cosmooth(m, c, tr, te, heldin, refit=False)["bps"],
               forecast_bps=evaluate_forecast(m, ds, start=3, refit=False)["bps"],
               median_dwell_ms=float(np.median(m.dwell_times(dt)) * 1000),
               switches_per_s=float((np.diff(z, axis=1) != 0).mean() / dt),
               A=m.A_.tolist(), rates_hz=(m.rates_ / dt).tolist(), pi=m.pi_.tolist())
    rows.append(row)
    print(f"{name} K={args.K} s={s:g}: held-out LL/bin {row['heldout_ll_per_bin']:.3f}  "
          f"co-smoothing {row['cosmoothing_bps']:+.4f}  forecast {row['forecast_bps']:+.4f}  "
          f"median dwell {row['median_dwell_ms']:.0f} ms  switches {row['switches_per_s']:.2f}/s",
          flush=True)
    json.dump(rows, open(os.path.join(out, "sticky.json"), "w"), indent=1, default=float)
print(f"saved {out}/sticky.json")
