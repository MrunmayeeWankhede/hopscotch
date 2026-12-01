"""Secondary metric using the shared Poisson readout, all neurons, causal features.

Exclude the first `start` bins for ALL models. Use a common start at least as
large as the largest compared VAR order, so all model scores use identical bins.
"""
import numpy as np
from hopscotch.metric import score_latents


def evaluate_forecast(model, ds, start=3, alpha=1e-3, refit=True):
    counts = ds['counts']
    tr, te = ds['train_trials'], ds['test_trials']
    if refit:
        model.fit(counts[tr])
    ztr, zte = model.forecast(counts[tr]), model.forecast(counts[te])
    return score_latents(ztr[:, start:], counts[tr, start:], zte[:, start:], counts[te, start:], alpha)


class PCAPersistence:
    def __init__(self, model):
        self.model = model

    def fit(self, counts):
        self.model.fit(counts)
        return self

    def forecast(self, counts):
        z = self.model.infer(counts, np.ones(counts.shape[-1], bool))
        out = np.zeros_like(z)
        out[:, 1:] = z[:, :-1]
        return out
