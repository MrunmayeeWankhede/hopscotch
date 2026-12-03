"""Tests for the Poisson HMM (hopscotch/hmm.py).

    python -m unittest -v test_hmm
"""
import itertools
import unittest

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import poisson

from hopscotch.data import load_dataset
from hopscotch.hmm import PoissonHMM
from hopscotch.metric import evaluate
from hopscotch.temporal import evaluate_forecast


def match_states(est_rates, true_rates):
    """Learned states come out in arbitrary order: pair each true state with the learned state
    whose rate vector is closest (Hungarian algorithm). Returns perm with est[perm[k]] ~ true[k]."""
    cost = ((true_rates[:, None, :] - est_rates[None, :, :]) ** 2).sum(-1)
    _, perm = linear_sum_assignment(cost)
    return perm


class TestForwardBackward(unittest.TestCase):
    """The scaled recursions must agree with brute force on a tiny problem."""

    def setUp(self):
        rng = np.random.default_rng(1)
        self.m = PoissonHMM(2)
        self.m.pi_ = np.array([0.6, 0.4])
        self.m.A_ = np.array([[0.9, 0.1], [0.2, 0.8]])
        self.m.rates_ = np.array([[0.5, 2.0, 1.0], [3.0, 0.2, 1.5]])
        self.Y = rng.poisson(1.0, size=(2, 4, 3))           # 2 trials, 4 bins, 3 neurons

    def brute_force(self, y):
        """Sum over all K^T state paths explicitly."""
        T, K = len(y), 2
        joint = {}
        for path in itertools.product(range(K), repeat=T):
            p = self.m.pi_[path[0]]
            for t in range(1, T):
                p *= self.m.A_[path[t - 1], path[t]]
            for t in range(T):
                p *= poisson.pmf(y[t], self.m.rates_[path[t]]).prod()
            joint[path] = p
        total = sum(joint.values())
        gamma = np.zeros((T, K))
        for path, p in joint.items():
            for t in range(T):
                gamma[t, path[t]] += p / total
        return np.log(total), gamma

    def test_likelihood_and_posterior(self):
        ll = self.m.log_likelihood(self.Y, per_trial=True)
        gamma = self.m.infer(self.Y, np.ones(3, bool))
        for r in range(2):
            ll_bf, gamma_bf = self.brute_force(self.Y[r])
            self.assertAlmostEqual(ll[r], ll_bf, places=10)
            np.testing.assert_allclose(gamma[r], gamma_bf, atol=1e-12)

    def test_no_underflow_on_long_sequences(self):
        Y = np.random.default_rng(2).poisson(5.0, size=(1, 5000, 3))
        self.assertTrue(np.isfinite(self.m.log_likelihood(Y)))


class TestOnSimulatedHMM(unittest.TestCase):
    """Parameter recovery on data/sim/sim_hmm.npz (K = 4, 60 neurons, known truth)."""

    @classmethod
    def setUpClass(cls):
        cls.ds = load_dataset("data/sim/sim_hmm.npz")
        tr = cls.ds["train_trials"]
        cls.m = PoissonHMM(4, seed=0).fit(cls.ds["counts"][tr])
        cls.dt = cls.ds["meta"]["bin_ms"] / 1000
        cls.perm = match_states(cls.m.rates_ / cls.dt, cls.ds["extra"]["true_rates_hz"])

    def test_ll_never_decreases(self):
        d = np.diff(self.m.ll_history_)
        self.assertTrue(np.all(d >= -1e-6 * abs(self.m.ll_history_[0])), d.min())

    def test_recovers_parameters(self):
        p = self.perm
        true_rates = self.ds["extra"]["true_rates_hz"]
        est_rates = self.m.rates_[p] / self.dt
        r = np.corrcoef(true_rates.ravel(), est_rates.ravel())[0, 1]
        self.assertGreater(r, 0.98)
        A_est = self.m.A_[np.ix_(p, p)]
        self.assertLess(np.abs(A_est - self.ds["extra"]["true_A"]).max(), 0.02)

    def test_recovers_states_on_test_trials(self):
        te = self.ds["test_trials"]
        z_hat = self.m.infer(self.ds["counts"][te], np.ones(60, bool)).argmax(-1)
        inv = np.argsort(self.perm)                    # learned index -> true index
        acc = (inv[z_hat] == self.ds["extra"]["true_z"][te]).mean()
        self.assertGreater(acc, 0.95)

    def test_stickiness_lengthens_states(self):
        """s = 1 should make every state's leaving probability (about) half of plain EM's."""
        Y = self.ds["counts"][self.ds["train_trials"]]
        plain = PoissonHMM(6, n_restarts=1).fit(Y)
        sticky = PoissonHMM(6, n_restarts=1, stickiness=1.0).fit(Y)
        self.assertGreater(np.median(sticky.dwell_times(self.dt)), 1.5 * np.median(plain.dwell_times(self.dt)))
        np.testing.assert_allclose(sticky.A_.sum(1), 1)

    def test_heldout_likelihood_picks_true_K(self):
        tr, te = self.ds["train_trials"], self.ds["test_trials"]
        Y = self.ds["counts"]
        ll = {K: PoissonHMM(K, n_restarts=2).fit(Y[tr]).log_likelihood(Y[te]) for K in (2, 4, 6)}
        self.assertGreater(ll[4], ll[2])
        self.assertLess(ll[6] - ll[4], 0.001 * abs(ll[4]))   # extra states add ~nothing


class TestInterface(unittest.TestCase):
    def setUp(self):
        self.counts = np.random.default_rng(712).poisson(0.7, (30, 12, 7))
        self.mask = np.array([True, False, True, True, False, True, False])
        self.m = PoissonHMM(3, n_restarts=1).fit(self.counts[:20])

    def test_shapes_and_probabilities(self):
        z = self.m.infer(self.counts[20:], self.mask)
        self.assertEqual(z.shape, (10, 12, 3))
        np.testing.assert_allclose(z.sum(-1), 1, atol=1e-9)
        self.assertGreaterEqual(z.min(), 0)
        np.testing.assert_allclose(self.m.forecast(self.counts).sum(-1), 1, atol=1e-9)

    def test_mask_never_reads_hidden_neurons(self):
        x = self.counts[20:].astype(float)
        z = self.m.infer(x, self.mask)
        x[..., ~self.mask] = np.nan
        np.testing.assert_array_equal(z, self.m.infer(x, self.mask))

    def test_forecast_is_causal_and_trials_independent(self):
        x = self.counts.copy()
        f = self.m.forecast(x)
        x[:, 6:] += 50                                   # change the future from bin 6 on
        np.testing.assert_array_equal(f[:, :7], self.m.forecast(x)[:, :7])
        np.testing.assert_allclose(f[:, 0], np.broadcast_to(self.m.pi_, f[:, 0].shape))
        x = self.counts.copy()
        x[0] += 50                                       # change one trial only
        np.testing.assert_array_equal(f[1:], self.m.forecast(x)[1:])

    def test_evaluators(self):
        ds = dict(counts=self.counts, train_trials=np.arange(20), test_trials=np.arange(20, 30),
                  heldin=self.mask)
        self.assertTrue(np.isfinite(evaluate(PoissonHMM(3, n_restarts=1), ds)["bps"]))
        self.assertTrue(np.isfinite(evaluate_forecast(self.m, ds, refit=False)["bps"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
