"""Person B: Poisson HMM - simulation check, K selection, test scores and state interpretation.

    python run_hmm.py                                   # sim check + both main datasets
    python run_hmm.py data/processed/s09_VIS_50ms.npz   # one dataset
    python run_hmm.py --stickiness 1 --out-dir results_hmm_sticky   # states forced 2x longer

For each dataset (written to <out-dir>/<dataset name>/):
  cv.json / cv.png      5-fold CV over TRAIN trials for every K in registry.HMM_STATES:
                        co-smoothing bits/spike (the team's selection criterion, 1-SE rule) and
                        held-out log-likelihood per bin (the proposal's criterion), side by side.
  metrics.json          test co-smoothing bits/spike at the chosen K, PCA at matched d = K,
                        temporal-forecast bits/spike (shared evaluator, start = 3) for the HMM and
                        the PCA persistence baseline, dwell times, transition matrix.
  states.png            what each state is: rates per neuron (Hz) and when it occurs within the
                        trial, relative to stimulus and movement onset.
  example_trials.png    posterior state probabilities on test trials.
Test trials are never used to choose K.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import KFold

from hopscotch.data import describe, load_dataset
from hopscotch.hmm import PoissonHMM
from hopscotch.metric import cosmooth, evaluate
from hopscotch.models import PCAModel
from hopscotch.registry import HMM_STATES
from hopscotch.temporal import PCAPersistence, evaluate_forecast

DEFAULT = ["data/processed/s09_VIS_50ms.npz", "data/processed/s09_MB_50ms_n126.npz"]

ap = argparse.ArgumentParser()
ap.add_argument("datasets", nargs="*", default=DEFAULT)
ap.add_argument("--states", type=int, nargs="+", default=HMM_STATES)
ap.add_argument("--stickiness", type=float, default=0.0)
ap.add_argument("--restarts", type=int, default=3)
ap.add_argument("--skip-sim", action="store_true")
ap.add_argument("--out-dir", default="results_hmm")
args = ap.parse_args()


def make(K):
    return PoissonHMM(K, n_restarts=args.restarts, stickiness=args.stickiness)


# ---------------------------------------------------------------- 1. simulation check
def sim_check():
    ds = load_dataset("data/sim/sim_hmm.npz")
    ex, dt = ds["extra"], ds["meta"]["bin_ms"] / 1000
    tr, te = ds["train_trials"], ds["test_trials"]
    Ktrue = len(ex["true_A"])
    m = make(Ktrue).fit(ds["counts"][tr])
    cost = ((ex["true_rates_hz"][:, None] - m.rates_[None] / dt) ** 2).sum(-1)
    p = linear_sum_assignment(cost)[1]
    A_hat, rates_hat = m.A_[np.ix_(p, p)], m.rates_[p] / dt
    z_hat = np.argsort(p)[m.infer(ds["counts"][te], np.ones(len(ds["heldin"]), bool)).argmax(-1)]
    acc = float((z_hat == ex["true_z"][te]).mean())
    held_ll = {K: make(K).fit(ds["counts"][tr]).log_likelihood(ds["counts"][te]) / ds["counts"][te][..., 0].size
               for K in (2, 3, 4, 5, 6, 8)}
    out = dict(true_K=Ktrue, state_accuracy_test=acc, max_abs_A_error=float(np.abs(A_hat - ex["true_A"]).max()),
               rate_correlation=float(np.corrcoef(ex["true_rates_hz"].ravel(), rates_hat.ravel())[0, 1]),
               heldout_ll_per_bin=held_ll, ll_monotone=bool(np.all(np.diff(m.ll_history_) >= -1e-6 * abs(m.ll_history_[0]))))
    print(f"sim: state accuracy {acc:.3f}, max |A error| {out['max_abs_A_error']:.4f}, "
          f"rate r = {out['rate_correlation']:.4f}")

    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    ax[0].scatter(ex["true_rates_hz"].ravel(), rates_hat.ravel(), s=6)
    lim = [0, ex["true_rates_hz"].max() * 1.05]
    ax[0].plot(lim, lim, c="gray", lw=0.8)
    ax[0].set(xlabel="true rate (Hz)", ylabel="estimated rate (Hz)", title="rates (matched states)")
    for a, M, title in [(ax[1], ex["true_A"], "true A"), (ax[2], A_hat, "estimated A")]:
        im = a.imshow(M, vmin=0, vmax=1, cmap="Greys")
        a.set(title=title, xlabel="to state", ylabel="from state")
        for i in range(Ktrue):
            for j in range(Ktrue):
                a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                       color="w" if M[i, j] > 0.5 else "k")
    ax[3].plot(list(held_ll), list(held_ll.values()), marker="o")
    ax[3].axvline(Ktrue, c="gray", ls="--", lw=0.8)
    ax[3].set(xlabel="K", ylabel="held-out LL per bin", title="choosing K (true K dashed)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "sim_recovery.png"), dpi=150)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- 2. choose K
def cv_curves(ds, n_folds=5, seed=0):
    """One fit per (K, fold) gives both criteria: co-smoothing bits/spike on the fold's
    held-out neurons, and held-out log-likelihood per bin of the fold's trials (all neurons)."""
    train, counts, heldin = ds["train_trials"], ds["counts"], ds["heldin"]
    kf = KFold(n_folds, shuffle=True, random_state=seed)
    bps, ll = {}, {}
    for K in args.states:
        bps[K], ll[K] = [], []
        for i_fit, i_val in kf.split(train):
            m = make(K).fit(counts[train[i_fit]])
            bps[K].append(cosmooth(m, counts, train[i_fit], train[i_val], heldin, refit=False)["bps"])
            val = counts[train[i_val]]
            ll[K].append(m.log_likelihood(val) / val[..., 0].size)
        print(f"  K={K:>3}: CV bits/spike {np.mean(bps[K]):.4f} +/- {np.std(bps[K]) / np.sqrt(n_folds):.4f}"
              f"   held-out LL/bin {np.mean(ll[K]):.3f}", flush=True)
    return bps, ll


def one_se(scores):
    """Smallest K whose mean is within one standard error of the best (same rule as cv_select)."""
    top = max(scores, key=lambda k: np.mean(scores[k]))
    se = np.std(scores[top]) / np.sqrt(len(scores[top]))
    return next(k for k in sorted(scores) if np.mean(scores[k]) >= np.mean(scores[top]) - se)


# ---------------------------------------------------------------- 3. interpret the states
def plot_states(m, ds, path):
    c, t, beh = ds["counts"], ds["t"], ds["behavior"]
    dt = ds["meta"]["bin_ms"] / 1000
    K = m.K
    G = m.infer(c, np.ones(c.shape[-1], bool))                  # all trials, all neurons
    go = beh["response"].to_numpy() != 0
    onset = beh["move_onset"].to_numpy()
    # occupancy aligned to movement onset (go trials with a movement time)
    rel = np.arange(-0.5, 0.5 + 1e-9, dt)
    mv = np.full((len(c), len(rel), K), np.nan)
    for i in np.flatnonzero(go & np.isfinite(onset)):
        idx = np.searchsorted(t, onset[i] + rel)
        ok = (idx > 0) & (idx < len(t))
        mv[i, ok] = G[i, idx[ok]]

    fig = plt.figure(figsize=(14, 7.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1, 1])
    a = fig.add_subplot(gs[:, 0])
    rates_hz = m.rates_ / dt
    order = np.lexsort((-rates_hz.max(0), rates_hz.argmax(0)))  # group neurons by preferred state
    im = a.imshow(np.log10(rates_hz[:, order].T + 0.1), aspect="auto", cmap="magma")
    a.set(xlabel="state", ylabel="neuron (grouped by preferred state)", title="state firing rates")
    a.set_xticks(range(K))
    fig.colorbar(im, ax=a, label="log10 rate (Hz)")
    colors = plt.cm.tab20(np.arange(K) % 20)
    for col, (mask, title) in enumerate([(go, "go trials"), (~go, "NoGo trials")]):
        a = fig.add_subplot(gs[0, col + 1])
        a.stackplot(t, G[mask].mean(0).T, colors=colors, labels=[f"{k}" for k in range(K)])
        a.axvline(0, c="k", lw=0.8)
        if col == 0:
            a.axvline(np.nanmedian(onset[go]), c="k", ls="--", lw=0.8)
        a.set(xlim=(t[0], t[-1]), ylim=(0, 1), xlabel="time from stimulus (s)",
              ylabel="mean P(state)", title=f"{title} (n={mask.sum()})")
    a.legend(frameon=False, fontsize=6, ncol=2, loc="upper right", title="state")
    a = fig.add_subplot(gs[1, 1])
    a.stackplot(rel, np.nanmean(mv, 0).T, colors=colors)
    a.axvline(0, c="k", lw=0.8)
    a.set(xlim=(rel[0], rel[-1]), ylim=(0, 1), xlabel="time from movement onset (s)",
          ylabel="mean P(state)", title="go trials, aligned to movement")
    a = fig.add_subplot(gs[1, 2])
    a.bar(range(K), m.dwell_times(dt) * 1000, color=colors)
    a.set(xlabel="state", ylabel="expected dwell time (ms)", title="how long each state lasts")
    a.set_xticks(range(K))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_examples(m, ds, path, n=6):
    c, t, beh = ds["counts"], ds["t"], ds["behavior"]
    te = ds["test_trials"][:n]
    G = m.infer(c[te], np.ones(c.shape[-1], bool))
    colors = plt.cm.tab20(np.arange(m.K) % 20)
    fig, ax = plt.subplots(n, 1, figsize=(9, 1.3 * n), sharex=True)
    for a, g, i in zip(ax, G, te):
        a.stackplot(t, g.T, colors=colors)
        a.axvline(0, c="k", lw=0.8)
        if np.isfinite(beh["move_onset"][i]):
            a.axvline(beh["move_onset"][i], c="k", ls="--", lw=0.8)
        a.set(ylim=(0, 1), yticks=[])
        a.set_ylabel(f"trial {i}\nresp {beh['response'][i]:+d}", fontsize=7)
    ax[-1].set_xlabel("time from stimulus (s); solid = stimulus, dashed = movement onset")
    fig.suptitle("posterior state probabilities on test trials")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
os.makedirs(args.out_dir, exist_ok=True)
summary = {}
if not args.skip_sim:
    summary["sim"] = sim_check()

for path in args.datasets:
    ds = load_dataset(path)
    describe(ds)
    name = ds["meta"]["name"]
    out = os.path.join(args.out_dir, name)
    os.makedirs(out, exist_ok=True)
    dt = ds["meta"]["bin_ms"] / 1000

    bps, ll = cv_curves(ds)
    K = one_se(bps)
    K_ll = max(ll, key=lambda k: np.mean(ll[k]))
    print(f"  chosen K: {K} (co-smoothing, 1-SE rule); best held-out likelihood at K={K_ll}")
    with open(os.path.join(out, "cv.json"), "w") as f:
        json.dump(dict(bps={k: v for k, v in bps.items()}, ll_per_bin=ll, K=K, K_ll=K_ll),
                  f, indent=2, default=float)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for a, d, lab in [(ax[0], bps, "CV co-smoothing bits/spike"), (ax[1], ll, "CV held-out LL per bin")]:
        ks = list(d)
        mu = np.array([np.mean(d[k]) for k in ks])
        se = np.array([np.std(d[k]) / np.sqrt(len(d[k])) for k in ks])
        a.errorbar(ks, mu, se, marker="o", capsize=3)
        a.set(xlabel="K (number of states)", ylabel=lab)
    ax[0].axvline(K, c="gray", ls="--", lw=0.8)
    ax[1].axvline(K_ll, c="gray", ls="--", lw=0.8)
    fig.suptitle(f"{name}: choosing K on train trials")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cv.png"), dpi=150)
    plt.close(fig)

    m = make(K)
    r = evaluate(m, ds)                                  # fits on train trials
    pca = evaluate(PCAModel(K), ds)
    fc = evaluate_forecast(m, ds, start=3, refit=False)
    fc_pca = evaluate_forecast(PCAPersistence(PCAModel(K)), ds, start=3)
    res = dict(dataset=name, K=K, K_best_heldout_ll=K_ll, stickiness=args.stickiness,
               cosmoothing_bps=r["bps"], cosmoothing_bps_per_neuron=r["bps_per_neuron"].tolist(),
               pca_matched_cosmoothing_bps=pca["bps"], forecast_bps=fc["bps"],
               pca_persistence_forecast_bps=fc_pca["bps"],
               dwell_ms=(m.dwell_times(dt) * 1000).tolist(), A=m.A_.tolist(), pi=m.pi_.tolist(),
               mean_rate_hz_per_state=(m.rates_.mean(1) / dt).tolist(),
               train_ll=m.train_ll_, em_iterations=len(m.ll_history_))
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    print(f"  TEST co-smoothing bits/spike: HMM(K={K}) {r['bps']:+.4f}   PCA(d={K}) {pca['bps']:+.4f}")
    print(f"  TEST forecast bits/spike:     HMM {fc['bps']:+.4f}   PCA persistence {fc_pca['bps']:+.4f}")
    print(f"  median dwell time {np.median(res['dwell_ms']):.0f} ms")
    plot_states(m, ds, os.path.join(out, "states.png"))
    plot_examples(m, ds, os.path.join(out, "example_trials.png"))
    summary[name] = {k: v for k, v in res.items() if k not in ("cosmoothing_bps_per_neuron", "A")}

with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)
print(f"\nsaved {args.out_dir}/")
