import unittest
import numpy as np
from hopscotch.rrvar import RRVAR
from hopscotch.temporal import evaluate_forecast
from hopscotch.metric import evaluate


class TestInterface(unittest.TestCase):
    def setUp(self):
        self.counts = np.random.default_rng(712).poisson(0.7, (30, 12, 7))
        self.train = self.counts[:20]
        self.test = self.counts[20:]
        self.mask = np.array([True, False, True, True, False, True, False])

    def test_core_agreement(self):
        for p in (1, 2, 3):
            m = RRVAR(3, p).fit(self.train)
            z = m.infer(self.test, self.mask)
            self.assertEqual(z.shape, (10, 12, 3))
            np.testing.assert_allclose(z[:, p-1:], m.core.same_time_features(np.sqrt(self.test), self.mask), atol=1e-12)
            np.testing.assert_allclose(m.forecast(self.test)[:, p:], m.core.forecast_features(np.sqrt(self.test)), atol=1e-12)

    def test_mask(self):
        m = RRVAR(3, 3).fit(self.train)
        x = self.test.astype(float)
        z = m.infer(x, self.mask)
        x[..., ~self.mask] = np.nan
        np.testing.assert_array_equal(z, m.infer(x, self.mask))

    def test_causality_and_boundary(self):
        m = RRVAR(3, 3).fit(self.train)
        z = m.forecast(self.test)
        x = self.test.copy(); x[:, 5:] += 100
        np.testing.assert_array_equal(z[:, :6], m.forecast(x)[:, :6])
        np.testing.assert_array_equal(z[:, 0], 0.)
        x = self.test.copy(); x[0] += 100
        np.testing.assert_array_equal(z[1:], m.forecast(x)[1:])
        x = self.test.copy(); x[:, 6:] += 100
        np.testing.assert_array_equal(m.infer(x, self.mask)[:, :6], m.infer(self.test, self.mask)[:, :6])

    def test_evaluators(self):
        ds = dict(counts=self.counts, train_trials=np.arange(20), test_trials=np.arange(20,30), heldin=self.mask)
        m = RRVAR(3, 2)
        self.assertTrue(np.isfinite(evaluate(m, ds)['bps']))
        self.assertTrue(np.isfinite(evaluate_forecast(m, ds, refit=False)['bps']))

if __name__ == '__main__': unittest.main(verbosity=2)
