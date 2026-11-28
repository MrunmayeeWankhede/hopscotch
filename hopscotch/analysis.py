"""Behavior analyses on model latents: choice decoding and engagement.

Latents for these analyses come from a model fit on TRAIN trials and inferred on ALL trials from
ALL neurons (no masking): the behavior analyses ask what the latents encode, not how well they
predict held-out neurons. Decoding is then cross-validated across trials.
"""
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EPS = 1e-9


def latents_all_trials(model, ds):
    """Fit on train trials, infer on all trials from all neurons."""
    model.fit(ds["counts"][ds["train_trials"]])
    return model.infer(ds["counts"], np.ones(ds["counts"].shape[-1], bool))


def _decoder(C=1.0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=2000))


def decode(X, y, n_perm=200, seed=0):
    """5-fold CV balanced accuracy + permutation p-value (chance = 0.5)."""
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    score, perm, p = permutation_test_score(_decoder(), X, y, cv=cv, n_permutations=n_perm,
                                            scoring="balanced_accuracy", random_state=seed)
    return dict(acc=score, p=p, perm_mean=perm.mean(), n=len(y), n_pos=int(y.sum()))


def go_trials(beh, min_onset=0.1):
    """Left/right choice trials whose movement starts at least min_onset s after the stimulus."""
    return np.flatnonzero((beh["response"].to_numpy() != 0)
                          & (beh["move_onset"].to_numpy() >= min_onset))


def pre_movement_mean(Z, beh, t, bin_s, trials):
    """Per trial: latents averaged over bins that start at/after stimulus onset and end before
    that trial's movement onset."""
    onset = beh["move_onset"].to_numpy()
    start, end = t - bin_s / 2, t + bin_s / 2
    X = []
    for i in trials:
        bins = (start >= -EPS) & (end <= onset[i] + EPS)
        X.append(Z[i, bins].mean(0))
    return np.array(X)


def choice_labels(beh, trials):
    return (beh["response"].to_numpy()[trials] > 0).astype(int)   # 1 = response +1


def time_resolved(Z, beh, t, bin_s, trials, t_range=(-0.2, 0.6), min_per_class=15,
                  n_perm=0, seed=0):
    """Decode choice from the latents in each bin, using only trials that have not started
    moving by the end of that bin."""
    onset = beh["move_onset"].to_numpy()
    y_all = choice_labels(beh, trials)
    out = []
    for b in np.flatnonzero((t >= t_range[0]) & (t <= t_range[1])):
        keep = onset[trials] >= t[b] + bin_s / 2 - EPS
        y = y_all[keep]
        if min(y.sum(), (1 - y).sum()) < min_per_class:
            out.append((t[b], np.nan, int(keep.sum())))
            continue
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        acc = cross_val_score(_decoder(), Z[trials[keep], b], y, cv=cv,
                              scoring="balanced_accuracy").mean()
        out.append((t[b], acc, int(keep.sum())))
    return np.array(out)   # columns: time, accuracy, n trials


def occupancy(P):
    """P: trials x bins x K state probabilities -> trials x K fraction of time in each state."""
    return P.mean(1)


def engagement_test(occ, engaged, n_perm=200, seed=0):
    """Per-state Mann-Whitney test (engaged vs disengaged), Bonferroni over states, and
    CV decoding of engagement from occupancy."""
    K = occ.shape[1]
    rows = []
    for k in range(K):
        a, b = occ[engaged, k], occ[~engaged, k]
        p = mannwhitneyu(a, b).pvalue if len(b) > 0 else np.nan
        rows.append(dict(state=k, engaged_mean=a.mean(), disengaged_mean=b.mean(),
                         p=p, p_bonf=min(1.0, p * K)))
    dec = decode(occ, (~engaged).astype(int), n_perm=n_perm, seed=seed) \
        if min(engaged.sum(), (~engaged).sum()) >= 5 else None
    return rows, dec
