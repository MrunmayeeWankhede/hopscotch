"""Co-smoothing metric (held-out neuron prediction), used for every model (PCA, HMM, RR-VAR).

Protocol (same for every model):
  1. model.fit(counts[train_trials])                  - model sees ALL neurons, train trials only
  2. Z = model.infer(counts[trials], heldin)          - latents from held-in neurons only
  3. Poisson regression Z -> held-out neurons, fit on train trials
  4. Score held-out neurons on test trials in bits/spike vs a constant-rate baseline
     (each held-out neuron's mean rate on train trials).

The held-out neurons on test trials are never seen by the model or the readout.
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import KFold


def _flat(a):
    return a.reshape(-1, a.shape[-1]).astype(float)


class PoissonReadout:
    """Multi-output Poisson GLM: rate = exp(Z W + b). L2 penalty on W, same objective as
    sklearn's PoissonRegressor (mean deviance / 2 + alpha/2 ||W||^2), fit jointly with L-BFGS."""

    def __init__(self, alpha=1e-3):
        self.alpha = alpha

    def fit(self, Z, Y):
        Z, Y = _flat(Z), _flat(Y)
        self.mu = Z.mean(0)
        self.sd = Z.std(0) + 1e-8
        X = (Z - self.mu) / self.sd
        n, d = X.shape
        m = Y.shape[1]
        Xb = np.hstack([X, np.ones((n, 1))])
        b0 = np.log(Y.mean(0) + 1e-6)
        w0 = np.vstack([np.zeros((d, m)), b0[None]])
        a = self.alpha

        def obj(w):
            W = w.reshape(d + 1, m)
            eta = np.clip(Xb @ W, -30, 30)
            lam = np.exp(eta)
            f = (lam - Y * eta).sum() / n + 0.5 * a * (W[:-1] ** 2).sum()
            g = Xb.T @ (lam - Y) / n
            g[:-1] += a * W[:-1]
            return f, g.ravel()

        res = minimize(obj, w0.ravel(), jac=True, method="L-BFGS-B", options=dict(maxiter=2000))
        self.W = res.x.reshape(d + 1, m)
        return self

    def predict(self, Z):
        shape = Z.shape[:-1]
        X = (_flat(Z) - self.mu) / self.sd
        eta = np.clip(X @ self.W[:-1] + self.W[-1], -30, 30)
        return np.exp(eta).reshape(*shape, -1)


def poisson_ll(rates, Y):
    """Poisson log-likelihood summed over everything, without the log(y!) term (it cancels)."""
    rates = np.maximum(rates, 1e-9)
    return float((Y * np.log(rates) - rates).sum())


def bits_per_spike(rates, Y, null_rates):
    """(LL_model - LL_null) / (n_spikes * ln 2). null_rates: one rate per neuron (per bin)."""
    Y = np.asarray(Y, dtype=float)
    null = np.broadcast_to(np.maximum(null_rates, 1e-9), Y.shape)
    return (poisson_ll(rates, Y) - poisson_ll(null, Y)) / (Y.sum() * np.log(2))


def score_latents(Z_fit, Y_fit, Z_eval, Y_eval, alpha=1e-3):
    """Fit readout on (Z_fit, Y_fit), score on (Z_eval, Y_eval). Y are held-out neurons only."""
    readout = PoissonReadout(alpha).fit(Z_fit, Y_fit)
    rates = readout.predict(Z_eval)
    null = Y_fit.reshape(-1, Y_fit.shape[-1]).mean(0)
    per_neuron = np.array([bits_per_spike(rates[..., j], Y_eval[..., j], null[j])
                           for j in range(Y_eval.shape[-1])])
    return dict(bps=bits_per_spike(rates, Y_eval, null), bps_per_neuron=per_neuron,
                rates=rates)


def cosmooth(model, counts, fit_trials, eval_trials, heldin, alpha=1e-3, refit=True,
             shuffle_control=False, seed=0):
    """Full co-smoothing score for one model. If refit, calls model.fit(counts[fit_trials])."""
    heldout = ~heldin
    if refit:
        model.fit(counts[fit_trials])
    Z_fit = model.infer(counts[fit_trials], heldin)
    Z_eval = model.infer(counts[eval_trials], heldin)
    if shuffle_control:  # break the latent-to-trial pairing; should score <= ~0
        Z_eval = Z_eval[np.random.default_rng(seed).permutation(len(Z_eval))]
    return score_latents(Z_fit, counts[fit_trials][..., heldout],
                         Z_eval, counts[eval_trials][..., heldout], alpha)


def evaluate(model, ds, alpha=1e-3, **kw):
    """Final test-set score: fit on train trials, score on test trials."""
    return cosmooth(model, ds["counts"], ds["train_trials"], ds["test_trials"], ds["heldin"],
                    alpha=alpha, **kw)


def cv_select(make_model, param_values, ds, n_folds=5, alpha=1e-3, seed=0, verbose=True):
    """Pick a hyperparameter (K for the HMM, d for PCA, rank for RR-VAR) by k-fold CV over TRAIN trials.
    make_model(p) must return a fresh, unfitted model. Returns (best_p, {p: [fold scores]}),
    where best_p is the simplest value within one standard error of the best CV score."""
    train = ds["train_trials"]
    kf = KFold(n_folds, shuffle=True, random_state=seed)
    scores = {}
    for p in param_values:
        fold_scores = []
        for i_fit, i_val in kf.split(train):
            r = cosmooth(make_model(p), ds["counts"], train[i_fit], train[i_val], ds["heldin"],
                         alpha=alpha)
            fold_scores.append(r["bps"])
        scores[p] = fold_scores
        if verbose:
            print(f"  param={p:>4}: CV bits/spike = {np.mean(fold_scores):.4f} "
                  f"+/- {np.std(fold_scores) / np.sqrt(n_folds):.4f}")
    # one-standard-error rule: smallest param whose mean is within 1 SE of the best mean
    # (assumes param_values are ordered simplest first)
    top = max(scores, key=lambda p: np.mean(scores[p]))
    se = np.std(scores[top]) / np.sqrt(n_folds)
    best = next(p for p in param_values if np.mean(scores[p]) >= np.mean(scores[top]) - se)
    return best, scores
