import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy import linalg
from rrvar import RRVAR, lagged, select_model, split_trials, bits_per_spike, fit_poisson, poisson_predict
from data import preprocess, choose_session


class TestRRVAR(unittest.TestCase):
    def test_lags_respect_trial_boundary(self):
        a=np.arange(2*5*2,dtype=float).reshape(2,5,2)
        x,y=lagged(a,2)
        np.testing.assert_array_equal(x[1,0],np.r_[a[1,1],a[1,0]])
        np.testing.assert_array_equal(y[1,0],a[1,2])
        self.assertEqual(x.shape,(2,3,4))

    def test_exact_rrr_with_and_without_ridge(self):
        a=np.random.default_rng(47).normal(size=(20,12,6))
        x,y=lagged(a,2); x=x.reshape(-1,12);y=y.reshape(-1,6)
        xc=x-x.mean(0);yc=y-y.mean(0)
        for ridge in (0.,.05):
            m=RRVAR(2,2,ridge).fit(a)
            augx,augy=xc,yc
            if ridge:
                penalty=ridge*np.trace(xc.T@xc)/xc.shape[1]
                augx=np.vstack([xc,np.sqrt(penalty)*np.eye(xc.shape[1])]);augy=np.vstack([yc,np.zeros((xc.shape[1],yc.shape[1]))])
            b0=linalg.lstsq(augx,augy)[0]
            _,_,vt=linalg.svd(augx@b0,full_matrices=False)
            expected=b0@vt[:2].T@vt[:2]
            np.testing.assert_allclose(m.coef_,expected,atol=1e-10)
            self.assertLessEqual(np.linalg.matrix_rank(m.coef_),2)

    def test_masked_and_causal(self):
        a=np.random.default_rng(1).normal(size=(30,15,5))
        m=RRVAR(2,3).fit(a[:20]);test=a[20:];visible=np.array([1,0,1,0,1],bool)
        altered=test.copy();altered[...,~visible]=1e6
        np.testing.assert_allclose(m.same_time_features(test,visible),m.same_time_features(altered,visible))
        np.testing.assert_allclose(m.forecast_features(test,visible=visible),m.forecast_features(altered,visible=visible))
        altered=test.copy();altered[:,3:]=1e6
        np.testing.assert_allclose(m.predict(test)[:,0],m.predict(altered)[:,0])
        np.testing.assert_allclose(m.predict(test),lagged(test,3)[0]@m.coef_+m.intercept_)

    def test_companion_radius(self):
        a=np.random.default_rng(3).normal(size=(20,20,7))
        for p in (1,2,3):
            m=RRVAR(3,p).fit(a)
            self.assertAlmostEqual(m.spectral_radius(),np.max(np.abs(linalg.eigvals(m.companion()))),places=8)

    def test_decoder_and_bits(self):
        rng=np.random.default_rng(8);f=rng.normal(size=(20,12,2));y=rng.poisson(np.exp(.3*f@np.ones((2,3))))
        d=fit_poisson(f[:15],y[:15]);pred=poisson_predict(d,f[15:]);base=y[:15].mean((0,1))
        self.assertEqual(pred.shape,y[15:].shape);self.assertTrue((pred>0).all());self.assertTrue(np.isfinite(bits_per_spike(y[15:],pred,base)))
        self.assertAlmostEqual(bits_per_spike(y[15:],np.broadcast_to(base,y[15:].shape),base),0.)

    def test_split_and_cv(self):
        a=np.random.default_rng(11).normal(size=(30,12,4))
        tr,te=split_trials(len(a));self.assertEqual(len(set(tr)&set(te)),0)
        best,rows=select_model(a[tr],ranks=(1,2),lags=(1,2),folds=3)
        self.assertEqual(len(rows),4);self.assertEqual(best['cv_mse'],min(x['cv_mse'] for x in rows))

    def test_nma_data_layout(self):
        # Mock the documented NMA layout; this is not actual Steinmetz data.
        d={'spks':np.ones((4,20,120),dtype=np.int8),'brain_area':np.array(['VISp','MOs','VISl','CA1']),
           'mouse_name':'mock','date_exp':'2000-01-01','response':np.arange(20)%3-1}
        counts,meta=preprocess(d,'visual',50,-500,500)
        self.assertEqual(counts.shape,(20,20,2));np.testing.assert_array_equal(counts,5)
        np.testing.assert_array_equal(meta['unit_index'],[0,2]);self.assertEqual(len(meta['time_ms']),20)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'mock.npz';np.savez_compressed(path,dat=np.array([d],dtype=object))
            _,i,_,key=choose_session([path],'visual');self.assertEqual(i,0);self.assertEqual(key,'mock_2000-01-01')


if __name__=='__main__': unittest.main(verbosity=2)
