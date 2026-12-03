"""

Poisson hidden Markov model (discrete states), registered as "hmm".

    model = PoissonHMM(K, stickiness=0).fit(train_counts)   # raw counts, trials x bins x neurons
    G = model.infer(counts, neuron_mask)   # trials x bins x K, P(state | trial), mask neurons only
    F = model.forecast(counts)             # trials x bins x K, P(state at t | bins before t)

Each trial is a Markov chain over K hidden states; given the state, every neuron fires as an
independent Poisson count. fit() runs EM: k-means start, scaled forward-backward (E-step),
closed-form rate / transition updates (M-step), best of several restarts. stickiness s > 0 makes
states last (1 + s) times longer. Details and results: README_HMM.md.

"""
import numpy as np
from scipy.special import gammaln
from sklearn.cluster import KMeans

MIN_RATE = 1e-4      # floor on expected counts per bin, avoids log(0) for silent neurons


class PoissonHMM:
    def __init__(self, n_states, n_restarts=3, max_iter=300, tol=1e-6, stickiness=0.0, seed=0,
                 verbose=False):
        """n_states: K. stickiness: s >= 0; every M-step sets A <- (A + s I) / (1 + s), forcing
        states to last (1 + s) times longer than plain EM would (s = 1: 2x, s = 3: 4x). 0 = plain EM.
        With s > 0 the training log-likelihood is no longer guaranteed to rise every iteration.
        tol: stop when the relative improvement of the training log-likelihood falls below it."""
        self.K = int(n_states)
        self.n_restarts = int(n_restarts)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.stickiness = float(stickiness)
        self.seed = int(seed)
        self.verbose = verbose

    # ------------------------------------------------------------------ emissions
    def _log_emission(self, Y, rates):
        """log P(y_t | z_t = k) for every trial, bin and state, without the log(y!) term (it is
        the same for every state, so it cancels in all posteriors). Y: R x T x N, rates: K x N.
        Returns R x T x K."""
        Y = Y.astype(float)
        return Y @ np.log(rates).T - rates.sum(1)

    # ------------------------------------------------------------------ forward-backward
    def _forward(self, logB):
        """Scaled forward pass, vectorised over trials.
        alpha[r, t] = P(z_t | y_0..y_t) (normalised to sum to 1 at every bin: that is the scaling
        that prevents underflow). logc[r, t] = log P(y_t | y_0..y_{t-1}), so the log-likelihood of
        a trial is logc[r].sum(). Also returns bt = exp(logB - per-bin max) and the scale c."""
        R, T, K = logB.shape
        m = logB.max(-1, keepdims=True)
        bt = np.exp(logB - m)                        # rescaled emission probabilities
        alpha = np.empty((R, T, K))
        c = np.empty((R, T))
        a = self.pi_[None] * bt[:, 0]
        for t in range(T):
            if t > 0:
                a = (alpha[:, t - 1] @ self.A_) * bt[:, t]
            c[:, t] = a.sum(1)
            alpha[:, t] = a / c[:, t, None]
        logc = np.log(c) + m[..., 0]
        return alpha, logc, bt, c

    def _backward(self, bt, c):
        """Scaled backward pass, using the same scale factors as the forward pass so that
        gamma = alpha * beta is already normalised."""
        R, T, K = bt.shape
        beta = np.empty((R, T, K))
        beta[:, -1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[:, t] = ((bt[:, t + 1] * beta[:, t + 1]) @ self.A_.T) / c[:, t + 1, None]
        return beta

    def _e_step(self, Y):
        logB = self._log_emission(Y, self.rates_)
        alpha, logc, bt, c = self._forward(logB)
        beta = self._backward(bt, c)
        gamma = alpha * beta
        gamma /= gamma.sum(-1, keepdims=True)        # guards against rounding only
        # expected transition counts, summed over trials and bins:
        # xi_t(i, j) = alpha_{t-1}(i) A_ij bt_t(j) beta_t(j) / c_t
        xi = np.zeros((self.K, self.K))
        for t in range(1, Y.shape[1]):
            w = bt[:, t] * beta[:, t] / c[:, t, None]
            xi += alpha[:, t - 1].T @ w
        xi *= self.A_
        return gamma, xi, logc.sum()

    def _m_step(self, Y, gamma, xi):
        occ = gamma.sum((0, 1))                                   # expected bins in each state
        weighted = np.einsum("rtk,rtn->kn", gamma, Y.astype(float))
        self.rates_ = np.maximum(weighted / np.maximum(occ, 1e-12)[:, None], MIN_RATE)
        A = xi / np.maximum(xi.sum(1, keepdims=True), 1e-300)
        s = self.stickiness
        self.A_ = (A + s * np.eye(self.K)) / (1 + s)
        self.pi_ = gamma[:, 0].mean(0)
        self.pi_ = np.maximum(self.pi_, 1e-8)
        self.pi_ /= self.pi_.sum()

    # ------------------------------------------------------------------ initialisation
    def _init_params(self, Y, restart):
        """k-means on square-root counts of a sample of bins; each cluster's mean count becomes a
        state's rates. Later restarts use a different k-means seed plus multiplicative noise."""
        rng = np.random.default_rng(self.seed + 1000 * restart)
        X = Y.reshape(-1, Y.shape[-1]).astype(float)
        idx = rng.choice(len(X), size=min(len(X), 20000), replace=False)
        km = KMeans(self.K, n_init=1, random_state=self.seed + restart).fit(np.sqrt(X[idx]))
        rates = np.vstack([X[idx][km.labels_ == k].mean(0) if np.any(km.labels_ == k)
                           else X[idx].mean(0) for k in range(self.K)])
        if restart > 0:
            rates = rates * rng.lognormal(0, 0.2, size=rates.shape)
        self.rates_ = np.maximum(rates, MIN_RATE)
        stay = 0.8 if self.K > 1 else 1.0
        self.A_ = np.full((self.K, self.K), (1 - stay) / max(self.K - 1, 1))
        np.fill_diagonal(self.A_, stay)
        self.pi_ = np.full(self.K, 1.0 / self.K)

    # ------------------------------------------------------------------ public API
    def fit(self, counts):
        Y = np.asarray(counts)
        best = None
        for restart in range(self.n_restarts):
            self._init_params(Y, restart)
            history = []
            for it in range(self.max_iter):
                gamma, xi, ll = self._e_step(Y)       # ll under the CURRENT parameters
                history.append(ll)
                if it > 0 and abs(history[-1] - history[-2]) < self.tol * abs(history[-2]):
                    break
                self._m_step(Y, gamma, xi)
            if self.verbose:
                print(f"    restart {restart}: {it + 1} iterations, train LL {history[-1]:.1f}")
            if best is None or history[-1] > best[0]:
                best = (history[-1], self.rates_.copy(), self.A_.copy(), self.pi_.copy(), history)
        _, self.rates_, self.A_, self.pi_, self.ll_history_ = best
        self.train_ll_ = best[0]
        self._reorder_states()
        return self

    def _reorder_states(self):
        """States come out of EM in arbitrary order. Sort by total firing rate (low to high) so
        that 'state 0' means the same kind of thing across fits and plots."""
        order = np.argsort(self.rates_.sum(1))
        self.rates_ = self.rates_[order]
        self.A_ = self.A_[np.ix_(order, order)]
        self.pi_ = self.pi_[order]

    def infer(self, counts, neuron_mask):
        """Posterior state probabilities gamma (trials x bins x K) from the unmasked neurons only.
        Because neurons are independent given the state, leaving masked neurons out of the
        emission term is the exact posterior given the visible neurons."""
        m = np.asarray(neuron_mask, dtype=bool)
        Y = np.asarray(counts)[..., m]
        logB = self._log_emission(Y, self.rates_[:, m])
        alpha, _, bt, c = self._forward(logB)
        gamma = alpha * self._backward(bt, c)
        return gamma / gamma.sum(-1, keepdims=True)

    def filter(self, counts, neuron_mask=None):
        """Filtered state probabilities P(z_t | bins 0..t) (forward pass only)."""
        m = np.ones(counts.shape[-1], bool) if neuron_mask is None else np.asarray(neuron_mask, bool)
        logB = self._log_emission(np.asarray(counts)[..., m], self.rates_[:, m])
        return self._forward(logB)[0]

    def forecast(self, counts):
        """One-step-ahead prediction: row t is P(z_t | bins 0..t-1) = filter[t-1] @ A, and row 0 is
        pi. Bin t is never used to make the prediction for bin t."""
        alpha = self.filter(counts)
        out = np.empty_like(alpha)
        out[:, 0] = self.pi_
        out[:, 1:] = alpha[:, :-1] @ self.A_
        return out

    def log_likelihood(self, counts, neuron_mask=None, per_trial=False):
        """Exact log P(counts) under the model, including the log(y!) term."""
        m = np.ones(counts.shape[-1], bool) if neuron_mask is None else np.asarray(neuron_mask, bool)
        Y = np.asarray(counts)[..., m]
        _, logc, _, _ = self._forward(self._log_emission(Y, self.rates_[:, m]))
        ll = logc.sum(1) - gammaln(Y + 1.0).sum((1, 2))
        return ll if per_trial else float(ll.sum())

    def most_likely_states(self, counts, neuron_mask=None):
        """Argmax of the posterior at every bin (a simple stand-in for Viterbi)."""
        m = np.ones(counts.shape[-1], bool) if neuron_mask is None else neuron_mask
        return self.infer(counts, m).argmax(-1)

    def dwell_times(self, bin_s):
        """Expected time spent in each state before leaving it: bin_s / (1 - A_kk)."""
        return bin_s / np.maximum(1 - np.diag(self.A_), 1e-12)
