"""Simulated datasets in the same file format as the real one, with the true parameters saved.
Used to test model fitting (parameter recovery) and to check that the co-smoothing metric
identifies the model that generated the data:
  sim_hmm.npz  Poisson HMM (discrete states)
  sim_lds.npz  linear dynamical system with Poisson observations (continuous dynamics)

    python make_sim_dataset.py            # writes data/sim/sim_hmm.npz and data/sim/sim_lds.npz

Ground truth is stored under ds["extra"] (e.g. true_A, true_rates, true_z / true_x).
"""
import argparse
import os

import numpy as np
import pandas as pd

from hopscotch.data import save_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--n-trials", type=int, default=300)
ap.add_argument("--n-bins", type=int, default=50)
ap.add_argument("--n-neurons", type=int, default=60)
ap.add_argument("--bin-ms", type=int, default=50)
ap.add_argument("--K", type=int, default=4, help="HMM states")
ap.add_argument("--d", type=int, default=3, help="LDS latent dimension")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out-dir", default="data/sim")
args = ap.parse_args()

rng = np.random.default_rng(args.seed)
R, T, N, dt = args.n_trials, args.n_bins, args.n_neurons, args.bin_ms / 1000
t = (np.arange(T) + 0.5) * dt - 0.5


def splits():
    perm = rng.permutation(R)
    te = np.sort(perm[: R // 5])
    tr = np.sort(perm[R // 5:])
    heldin = np.ones(N, bool)
    heldin[rng.permutation(N)[: N // 4]] = False
    return tr, te, heldin


def fake_behavior():
    resp = rng.choice([-1, 0, 1], R)
    return pd.DataFrame(dict(trial=np.arange(R), response=resp, engaged=np.ones(R, bool)))


os.makedirs(args.out_dir, exist_ok=True)

# ---- Poisson HMM: sticky transitions, state-specific rates in Hz ----
K = args.K
A = np.full((K, K), 0.05 / (K - 1))
np.fill_diagonal(A, 0.95)
pi = np.full(K, 1 / K)
rates_hz = rng.lognormal(np.log(5), 0.8, size=(K, N))          # K x N
z = np.zeros((R, T), int)
for r in range(R):
    z[r, 0] = rng.choice(K, p=pi)
    for i in range(1, T):
        z[r, i] = rng.choice(K, p=A[z[r, i - 1]])
counts = rng.poisson(rates_hz[z] * dt).astype(np.int32)        # R x T x N
tr, te, heldin = splits()
save_dataset(os.path.join(args.out_dir, "sim_hmm.npz"), counts, t, np.array(["SIM"] * N),
             fake_behavior(), tr, te, heldin,
             dict(name="sim_hmm", bin_ms=args.bin_ms, seed=args.seed, generator="poisson_hmm"),
             extra=dict(true_A=A, true_pi=pi, true_rates_hz=rates_hz, true_z=z))

# ---- LDS: slowly rotating, decaying latent; Poisson counts from exp(C x + b) ----
d = args.d
theta = 2 * np.pi * dt / 0.5                                     # ~0.5 s rotation period
Adyn = 0.97 * np.eye(d)
Adyn[:2, :2] = 0.97 * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
Q = 0.05 * np.eye(d)
C = rng.normal(0, 0.5, size=(N, d))
b = np.log(rng.lognormal(np.log(5), 0.5, size=N) * dt)
x = np.zeros((R, T, d))
x0_cov = Q / (1 - 0.97 ** 2)
for r in range(R):
    x[r, 0] = rng.multivariate_normal(np.zeros(d), x0_cov)
    for i in range(1, T):
        x[r, i] = Adyn @ x[r, i - 1] + rng.multivariate_normal(np.zeros(d), Q)
counts = rng.poisson(np.exp(x @ C.T + b)).astype(np.int32)
tr, te, heldin = splits()
save_dataset(os.path.join(args.out_dir, "sim_lds.npz"), counts, t, np.array(["SIM"] * N),
             fake_behavior(), tr, te, heldin,
             dict(name="sim_lds", bin_ms=args.bin_ms, seed=args.seed, generator="poisson_lds"),
             extra=dict(true_A=Adyn, true_Q=Q, true_C=C, true_b=b, true_x=x))

print(f"wrote {args.out_dir}/sim_hmm.npz (K={K}) and {args.out_dir}/sim_lds.npz (d={d}): "
      f"{R} trials x {T} bins x {N} neurons")
