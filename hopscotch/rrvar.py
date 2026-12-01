"""Shared-count interface to the original reduced-rank VAR solver.

infer(t): predictive-subspace projection of visible bins t,t-1,...,t-p+1.
forecast(t): projection of bins t-1,...,t-p. Missing history and hidden
neurons are imputed with training predictor means (zero after centering).
Both retain the full trial/time shape, and neither crosses trial boundaries.
"""
import numpy as np
from hopscotch.rrvar_core import RRVAR as CoreRRVAR


class RRVAR:
    def __init__(self, rank, lag=1, ridge=0.):
        self.rank = int(rank)
        self.lag = int(lag)
        self.ridge = float(ridge)

    def fit(self, counts):
        self.core = CoreRRVAR(self.rank, self.lag, self.ridge).fit(np.sqrt(counts.astype(float)))
        return self

    def _represent(self, counts, neuron_mask, offset):
        m = self.core
        mask = np.asarray(neuron_mask, dtype=bool)
        # Read only the visible inputs, not even sqrt-transform hidden values.
        x = np.sqrt(counts[..., mask].astype(float))
        z = np.zeros((*counts.shape[:2], self.rank), dtype=float)
        n = m.n_features_
        for j in range(self.lag):
            shift = j + offset
            means = m.xmean_[j*n:(j+1)*n][mask]
            weights = m.input_weights_[j*n:(j+1)*n][mask, :self.rank]
            z[:, shift:] += (x[:, :counts.shape[1]-shift] - means) @ weights
        return z

    def infer(self, counts, neuron_mask):
        return self._represent(counts, neuron_mask, offset=0)

    def forecast(self, counts):
        return self._represent(counts, np.ones(counts.shape[-1], dtype=bool), offset=1)

    def spectral_radius(self):
        return self.core.spectral_radius()
