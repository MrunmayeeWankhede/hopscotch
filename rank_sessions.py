"""Step 2: rank the 39 sessions by how many usable neurons (>= min rate) they have in each region.

    python rank_sessions.py                 # table sorted by min(VIS, MO, MB)
    python rank_sessions.py --show-keys     # also print the fields in a session dict
"""
import argparse
import os

import numpy as np
import pandas as pd

from hopscotch.steinmetz import REGION_GROUPS, firing_rates_hz, load_sessions, region_mask, vec

ap = argparse.ArgumentParser()
ap.add_argument("--raw-dir", default="data/raw")
ap.add_argument("--min-rate", type=float, default=1.0, help="Hz")
ap.add_argument("--show-keys", action="store_true")
ap.add_argument("--out", default="results/session_ranking.csv")
args = ap.parse_args()

sessions = load_sessions(args.raw_dir)
if args.show_keys:
    d = sessions[0]
    for k in sorted(d.keys()):
        v = d[k]
        print(f"  {k:20s} {type(v).__name__:10s} {getattr(v, 'shape', '')}")

rows = []
for i, dat in enumerate(sessions):
    ok = firing_rates_hz(dat) >= args.min_rate
    resp = vec(dat["response"])
    row = dict(session=i, mouse=str(dat.get("mouse_name", "")), date=str(dat.get("date_exp", "")),
               n_trials=dat["spks"].shape[1], n_neurons=dat["spks"].shape[0],
               n_ok=int(ok.sum()), frac_nogo=float(np.mean(resp == 0)))
    for g in REGION_GROUPS:
        row[g] = int((region_mask(dat, g) & ok).sum())
    rows.append(row)

df = pd.DataFrame(rows)
df["min_VIS_MO_MB"] = df[["VIS", "MO", "MB"]].min(axis=1)
df = df.sort_values(["min_VIS_MO_MB", "VIS"], ascending=False)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
df.to_csv(args.out, index=False)
pd.set_option("display.width", 200)
print(df.to_string(index=False))
print(f"\nsaved {args.out}")
print("Best single-region (VIS) sessions:", df.sort_values("VIS", ascending=False)
      .head(5)[["session", "VIS", "n_trials"]].to_dict("records"))
