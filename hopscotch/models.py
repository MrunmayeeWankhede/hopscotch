"""Baseline models (PCA, PSTH reference).

Every model in the project, including the HMM and RR-VAR, follows the same interface:

    model.fit(train_counts)            train_counts: int array, trials x bins x neurons
    Z = model.infer(counts, neuron_mask)
        counts: trials x bins x ALL neurons; neuron_mask: bool over neurons (True = usable).
        Must use ONLY counts[..., neuron_mask]. Returns trials x bins x latent_dim.
        (HMM: posterior state probabilities, latent_dim = K. RR-VAR: rank-r latents, latent_dim = r.)
"""
import numpy as np


class PCAModel:
    """PCA on sqrt counts. infer() solves least squares for the latents using only the
    loadings of the unmasked neurons, so it never reads masked neurons."""

    def __init__(self, n_components):
        self.d = n_components

    def fit(self, counts):
        X = np.sqrt(counts.reshape(-1, counts.shape[-1]).astype(float))
        self.mean_ = X.mean(0)
        _, s, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        self.C_ = vt[: self.d].T                       # neurons x d
        self.explained_var_ratio_ = (s[: self.d] ** 2) / (s ** 2).sum()
        return self

    def infer(self, counts, neuron_mask):
        m = np.asarray(neuron_mask, dtype=bool)
        X = np.sqrt(counts[..., m].astype(float)) - self.mean_[m]
        P = np.linalg.pinv(self.C_[m])                  # d x n_masked
        return X @ P.T


class PSTHModel:
    """Reference, not a latent model: latents are a one-hot code for the time bin, so the readout
    learns each held-out neuron's trial-averaged PSTH. A latent model that can't beat this
    captures nothing beyond the average stimulus-locked response."""

    def fit(self, counts):
        self.n_bins_ = counts.shape[1]
        return self

    def infer(self, counts, neuron_mask):
        n_tr, n_t = counts.shape[:2]
        return np.broadcast_to(np.eye(n_t), (n_tr, n_t, n_t)).copy()
