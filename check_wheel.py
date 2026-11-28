"""Choose the wheel threshold for movement onset.

    python check_wheel.py --session 9

Movement onset = first time the NET wheel displacement since stimulus onset reaches the threshold
(back-and-forth jiggles cancel). A good threshold:
  - is crossed on almost all go trials (response != 0), before response_time
  - is crossed on few NoGo trials (response == 0)
  - gives few go-trial onsets < 0.1 s (too fast to be a response to the stimulus)
Also saves results/wheel_s<session>.png with displacement traces to eyeball.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hopscotch.steinmetz import bin_size, load_sessions, stim_onset, vec

ap = argparse.ArgumentParser()
ap.add_argument("--session", type=int, required=True)
ap.add_argument("--raw-dir", default="data/raw")
ap.add_argument("--thresholds", default="1,2,3,4,6,8,10,15,20,30")
args = ap.parse_args()

dat = load_sessions(args.raw_dir)[args.session]
dt, ts = bin_size(dat), stim_onset(dat)
resp = vec(dat["response"]).astype(int)
rt = vec(dat["response_time"])
n = len(resp)
wheel = np.asarray(dat["wheel"]).reshape(-1, n, dat["wheel"].shape[-1])[0]
i0 = int(round(ts / dt))
pre = np.abs(np.cumsum(wheel[:, :i0][:, ::-1], axis=1)).max(1)    # movement in the 0.5 s before stim
disp = np.cumsum(wheel[:, i0:], axis=1)
go, nogo = resp != 0, resp == 0

print(f"session {args.session}: {go.sum()} go, {nogo.sum()} NoGo trials")
print(f"per-bin |wheel| on go trials: median {np.median(np.abs(wheel[go])):.2f}, "
      f"99th pct {np.percentile(np.abs(wheel[go]), 99):.2f}")
print(f"max |net displacement| after stim: go median {np.median(np.abs(disp[go]).max(1)):.1f}, "
      f"NoGo median {np.median(np.abs(disp[nogo]).max(1)):.1f}")
print(f"trials already moving in the 0.5 s before stim (|disp| >= 2): {(pre >= 2).sum()}\n")
print(f"{'thresh':>6} {'go crossed':>11} {'NoGo crossed':>13} {'go onset<0.1s':>14} "
      f"{'go onset<=RT':>13} {'go median onset':>16}")
for th in [float(x) for x in args.thresholds.split(",")]:
    moved = np.abs(disp) >= th
    onset = np.where(moved.any(1), moved.argmax(1) * dt, np.nan)
    og = onset[go]
    print(f"{th:>6g} {np.mean(~np.isnan(og)):>11.2f} {np.mean(~np.isnan(onset[nogo])):>13.2f} "
          f"{np.nanmean(og < 0.1):>14.2f} {np.nanmean(og <= rt[go] + 1e-9):>13.2f} "
          f"{np.nanmedian(og):>15.3f}s")

t = np.arange(disp.shape[1]) * dt
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
for a, (lab, m) in zip(ax, [("response = -1", resp == -1), ("response = +1", resp == 1),
                            ("NoGo (0)", nogo)]):
    for i in np.flatnonzero(m)[:40]:
        a.plot(t, disp[i], lw=0.6, alpha=0.6)
    a.set(title=lab, xlabel="s from stimulus onset")
ax[0].set_ylabel("net wheel displacement")
fig.tight_layout()
os.makedirs("results", exist_ok=True)
fig.savefig(f"results/wheel_s{args.session:02d}.png", dpi=130)
print(f"\nsaved results/wheel_s{args.session:02d}.png")
