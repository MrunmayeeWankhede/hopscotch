"""Build the dataset file for one session and one region.

    python build_dataset.py --session 9 --region VIS --bin-ms 50 --wheel-thresh 10

Writes data/processed/s<session>_<region>_<bin>ms.npz (+ a behavior CSV for eyeballing).
Trials are aligned to stimulus onset (the raw trials already start 0.5 s before it), and
the whole 2.5 s window is kept.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from hopscotch.data import describe, load_dataset, save_dataset
from hopscotch.steinmetz import (bin_size, firing_rates_hz, load_sessions, region_mask,
                                 stim_onset, vec)

ap = argparse.ArgumentParser()
ap.add_argument("--session", type=int, required=True)
ap.add_argument("--region", required=True, help="VIS, MO, MB, ... or areas joined by '+'")
ap.add_argument("--bin-ms", type=int, default=50, help="multiple of 10")
ap.add_argument("--min-rate", type=float, default=1.0, help="Hz, over the whole session")
ap.add_argument("--max-neurons", type=int, default=0,
                help="randomly keep at most this many neurons (to match regions); 0 = keep all")
ap.add_argument("--test-frac", type=float, default=0.2)
ap.add_argument("--heldout-frac", type=float, default=0.25)
ap.add_argument("--engage-window", type=int, default=11, help="trials, for the rolling miss rate")
ap.add_argument("--wheel-thresh", type=float, default=10.0,
                help="|net wheel displacement| since stim onset that counts as movement onset "
                     "(choose with check_wheel.py)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--raw-dir", default="data/raw")
ap.add_argument("--out-dir", default="data/processed")
args = ap.parse_args()

dat = load_sessions(args.raw_dir)[args.session]
dt = bin_size(dat)
t_stim = stim_onset(dat)

# ---- neurons: region + firing-rate filter ----
keep = region_mask(dat, args.region) & (firing_rates_hz(dat) >= args.min_rate)
print(f"session {args.session}, region {args.region}: {region_mask(dat, args.region).sum()} neurons, "
      f"{keep.sum()} pass >= {args.min_rate} Hz")
if keep.sum() < 20:
    raise SystemExit("Fewer than 20 usable neurons - pick another session/region.")
if args.max_neurons and keep.sum() > args.max_neurons:
    sub = np.random.default_rng(args.seed + 1).choice(np.flatnonzero(keep), args.max_neurons,
                                                      replace=False)
    keep = np.zeros_like(keep)
    keep[sub] = True
    print(f"  randomly subsampled to {args.max_neurons} neurons")
spks = dat["spks"][keep]                          # neurons x trials x 250

# ---- rebin ----
k = int(round(args.bin_ms / (dt * 1000)))
assert abs(k * dt * 1000 - args.bin_ms) < 1e-6, "bin-ms must be a multiple of the raw bin (10 ms)"
n_new = spks.shape[2] // k
counts = spks[:, :, : n_new * k].reshape(spks.shape[0], spks.shape[1], n_new, k).sum(-1)
counts = counts.transpose(1, 2, 0).astype(np.int32)   # trials x bins x neurons
bin_s = k * dt
t = (np.arange(n_new) + 0.5) * bin_s - t_stim         # bin centres, s from stimulus onset

# ---- behavior table ----
cl, cr = vec(dat["contrast_left"]), vec(dat["contrast_right"])
resp = vec(dat["response"]).astype(int)
n_trials = len(resp)
stim_present = (cl > 0) | (cr > 0)
miss = np.where(stim_present, (resp == 0).astype(float), np.nan)
local_miss = (pd.Series(miss).rolling(args.engage_window, center=True, min_periods=3).mean()
              .ffill().bfill().to_numpy())

wheel = np.asarray(dat["wheel"]).reshape(-1, n_trials, dat["wheel"].shape[-1])[0]
i0 = int(round(t_stim / dt))
disp = np.cumsum(wheel[:, i0:], axis=1)          # signed net displacement since stim onset
moved = np.abs(disp) >= args.wheel_thresh
move_onset = np.where(moved.any(1), moved.argmax(1) * dt, np.nan)   # s from stim onset

behavior = pd.DataFrame(dict(
    trial=np.arange(n_trials),
    contrast_left=cl, contrast_right=cr,
    contrast_diff=cl - cr,
    stim_present=stim_present,
    response=resp,                                  # raw code: -1, 0, +1 (0 = NoGo)
    feedback_type=vec(dat["feedback_type"]).astype(int),   # +1 rewarded, -1 not
    gocue=vec(dat["gocue"]),
    response_time=vec(dat["response_time"]),
    move_onset=move_onset,
    is_miss=stim_present & (resp == 0),
    local_miss_rate=local_miss,
    engaged=local_miss < 0.5,
))

# ---- splits (fixed seed; stratified by response so test has all response types) ----
idx = np.arange(n_trials)
try:
    tr, te = train_test_split(idx, test_size=args.test_frac, stratify=resp, random_state=args.seed)
except ValueError:
    tr, te = train_test_split(idx, test_size=args.test_frac, random_state=args.seed)
rng = np.random.default_rng(args.seed)
n_neu = counts.shape[2]
heldin = np.ones(n_neu, bool)
heldin[rng.permutation(n_neu)[: int(round(args.heldout_frac * n_neu))]] = False

name = f"s{args.session:02d}_{args.region.replace('+', '-')}_{args.bin_ms}ms"
if args.max_neurons:
    name += f"_n{args.max_neurons}"
meta = dict(name=name, session=args.session, region=args.region, bin_ms=args.bin_ms,
            min_rate_hz=args.min_rate, seed=args.seed, test_frac=args.test_frac,
            heldout_frac=args.heldout_frac, max_neurons=args.max_neurons, mouse=str(dat.get("mouse_name", "")),
            date=str(dat.get("date_exp", "")),
            engaged_rule=f"rolling ({args.engage_window}-trial, centred) miss rate on "
                         f"stimulus-present trials < 0.5",
            move_onset_rule=f"first time |net wheel displacement| since stim onset >= "
                            f"{args.wheel_thresh}")
os.makedirs(args.out_dir, exist_ok=True)
path = os.path.join(args.out_dir, name + ".npz")
save_dataset(path, counts, t, np.asarray(dat["brain_area"]).astype(str)[keep], behavior,
             tr, te, heldin, meta, extra=dict(neuron_index_in_session=np.flatnonzero(keep)))
behavior.to_csv(os.path.join(args.out_dir, name + "_behavior.csv"), index=False)

# ---- summary: read the file back to prove it loads ----
ds = load_dataset(path)
describe(ds)
b = ds["behavior"]
print(f"  areas: {pd.Series(ds['neuron_area']).value_counts().to_dict()}")
print(f"  mean rate: {counts.mean() / bin_s:.1f} Hz/neuron")
print(f"  responses: {b['response'].value_counts().sort_index().to_dict()}  "
      f"rewarded: {np.mean(b['feedback_type'] == 1):.2f}")
print(f"  engaged trials: {b['engaged'].sum()}/{len(b)}  "
      f"(disengaged trials are usually at the end of the session)")
for c in ["gocue", "response_time", "move_onset"]:
    print(f"  {c:14s} median {np.nanmedian(b[c]):.3f} s  "
          f"[10%, 90%] = [{np.nanpercentile(b[c], 10):.3f}, {np.nanpercentile(b[c], 90):.3f}]")
print(f"saved {path}")
