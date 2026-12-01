"""Trial-aware reduced-rank VAR, using row-vector regression convention."""
import numpy as np
from scipy import linalg
from scipy.special import xlogy
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import KFold


def as_trials(a):
    return np.asarray(a, dtype=float)


def lagged(a, p, start=None):
    """XY: lag row = [y[t-1], ..., y[t-p]], target = y[t]."""
    a = as_trials(a)
    start = p if start is None else start
    x = np.concatenate([a[:, start-j:a.shape[1]-j, :] for j in range(1, p+1)], axis=-1)
    return x, a[:, start:, :]


class RRVAR:
    """Minimize ||Y-XB||^2 (optionally + ridge*||B||^2), rank(B)<=r.

    Fits an intercept separately; B has shape (p*N, N). No trial boundaries crossed.
    """
    def __init__(self, rank, lag=1, ridge=0.0):
        self.rank, self.lag, self.ridge = int(rank), int(lag), float(ridge)

    def fit(self, trials, start=None):
        x, y = lagged(trials, self.lag, start)
        n = y.shape[-1]
        self.n_features_ = n
        x, y = x.reshape(-1, x.shape[-1]), y.reshape(-1,n)
        self.xmean_, self.ymean_ = x.mean(0), y.mean(0)
        xc, yc = x-self.xmean_, y-self.ymean_
        if self.ridge:
            gram = xc.T @ xc
            # ridge is a relative, dimensionless penalty
            penalty = self.ridge * max(np.trace(gram)/len(gram), 1e-12)
            b0 = linalg.solve(gram+penalty*np.eye(len(gram)), xc.T @ yc, assume_a='pos')
            # Augmented least squares: projected ridge fit gives exact rank-constrained solution.
            explained = (xc.T @ yc).T @ b0
        else:
            b0 = linalg.lstsq(xc, yc, lapack_driver='gelsd')[0]
            fitted = xc @ b0
            explained = fitted.T @ fitted
        _, vectors = linalg.eigh((explained+explained.T)/2, subset_by_index=[n-self.rank,n-1])
        self.output_basis_ = vectors[:, ::-1]
        self.input_weights_ = b0 @ self.output_basis_
        self.coef_ = self.input_weights_ @ self.output_basis_.T
        self.intercept_ = self.ymean_ - self.xmean_ @ self.coef_
        return self

    def _features(self, x, visible=None):
        xc = x-self.xmean_
        if visible is not None:
            visible = np.asarray(visible, dtype=bool)
            # Zero centered hidden predictors = training-mean imputation.
            xc = np.where(np.tile(visible, self.lag), xc, 0.)
        return xc @ self.input_weights_

    def forecast_features(self, trials, start=None, visible=None):
        """Features aligned to target times start..T-1, using strictly earlier bins."""
        x, _ = lagged(trials, self.lag, start)
        return self._features(x, visible)

    def predict(self, trials, start=None, visible=None):
        return self.forecast_features(trials, start, visible) @ self.output_basis_.T + self.ymean_

    def same_time_features(self, trials, visible):
        """For target time t, use visible activity through t (including t).

        Reuses the predictive subspace trained for forecasting, with hidden inputs
        imputed by training means. Fit a separate same-time decoder on training data.
        Output aligns with trials[:, lag-1:, :]. No hidden or future test values used.
        """
        a = as_trials(trials)
        x = np.concatenate([a[:, self.lag-1-j:a.shape[1]-j, :] for j in range(self.lag)], axis=-1)
        return self._features(x, visible)

    def companion(self):
        n,p = self.n_features_,self.lag
        c = np.zeros((n*p,n*p))
        c[:n,:] = self.coef_.T
        if p>1:
            c[n:,:-n] = np.eye(n*(p-1))
        return c

    def eigenvalues(self):
        # Nonzero eigenvalues can be computed on a p*r companion because every lag
        # maps into the common output subspace. Remaining eigenvalues are zero.
        q = self.output_basis_; n,p,r = self.n_features_,self.lag,self.rank
        c = np.zeros((p*r,p*r))
        c[:r,:] = np.concatenate([q.T @ self.coef_[j*n:(j+1)*n].T @ q for j in range(p)],axis=1)
        if p>1: c[r:,:-r] = np.eye((p-1)*r)
        return np.r_[linalg.eigvals(c),np.zeros(p*(n-r))]

    def spectral_radius(self):
        return float(np.max(np.abs(self.eigenvalues())))

    def save(self,path):
        np.savez_compressed(path, rank=self.rank, lag=self.lag, ridge=self.ridge,
                            xmean=self.xmean_, ymean=self.ymean_, input_weights=self.input_weights_,
                            output_basis=self.output_basis_, coefficient=self.coef_, intercept=self.intercept_)


def split_trials(n, seed=712, test_fraction=.2):
    ids=np.random.default_rng(seed).permutation(n)
    ntest=round(n*test_fraction)
    return np.sort(ids[ntest:]),np.sort(ids[:ntest])


def select_model(train, ranks=(1,2,3,5,8), lags=(1,2,3), folds=3, seed=712, ridge=0.,
                 counts=None, min_rate=None, bin_seconds=None):
    """CV on independent trials; common target times for all lag candidates.

    Optionally reapply firing-rate filtering within each CV training fold.
    Validation scores are MSE on square-root counts (or supplied continuous data).
    Test trials must not be passed here.
    """
    train=as_trials(train)
    lags=sorted(set(lags)); ranks=sorted(set(ranks)); start=max(lags)
    folds_index=list(KFold(folds,shuffle=True,random_state=seed).split(train))
    masks=[]
    for tr,va in folds_index:
        if counts is None or min_rate is None: mask=np.ones(train.shape[-1],bool)
        else: mask=np.asarray(counts)[tr].mean(axis=(0,1))/bin_seconds>=min_rate
        masks.append(mask)
    ranks=[r for r in ranks if 1<=r<=min(m.sum() for m in masks)]
    rows=[]
    for p in lags:
        scores={r:[] for r in ranks}
        for (tr,va),mask in zip(folds_index,masks):
            a,b=train[tr][:,:,mask],train[va][:,:,mask]
            # Same unrestricted fit/output eigenspace for all ranks; compute once.
            model=RRVAR(max(ranks),p,ridge).fit(a,start=start)
            f=model.forecast_features(b,start=start)
            truth=b[:,start:,:]
            for r in ranks:
                pred=f[...,:r] @ model.output_basis_[:,:r].T + model.ymean_
                scores[r].append(float(np.mean((truth-pred)**2)))
        for r in ranks:
            rows.append(dict(rank=int(r),lag=int(p),cv_mse=float(np.mean(scores[r])),
                             cv_sd=float(np.std(scores[r],ddof=1))))
    rows.sort(key=lambda row:(row['cv_mse'],row['rank'],row['lag']))
    return rows[0],rows


def fit_poisson(features, counts, alpha=.01):
    """Independent Poisson log-link readouts, trained only on training trials."""
    f=np.asarray(features); c=np.asarray(counts)
    x=f.reshape(-1,f.shape[-1]); y=c.reshape(-1,c.shape[-1]); mean=x.mean(0); scale=x.std(0)
    scale=np.where(scale>1e-10,scale,1.); x=(x-mean)/scale
    coef=np.zeros((x.shape[-1],y.shape[-1])); intercept=np.empty(y.shape[-1])
    for j in range(y.shape[-1]):
        m=PoissonRegressor(alpha=alpha,max_iter=500,tol=1e-7).fit(x,y[:,j])
        coef[:,j]=m.coef_; intercept[j]=m.intercept_
    return dict(mean=mean,scale=scale,coef=coef,intercept=intercept)


def poisson_predict(decoder,features):
    lograte=(features-decoder['mean'])/decoder['scale'] @ decoder['coef'] + decoder['intercept']
    return np.exp(np.clip(lograte,-30,20))


def bits_per_spike(counts, prediction, baseline):
    """Poisson log likelihood relative to training constant mean count per bin."""
    y=np.asarray(counts,float); rate=np.maximum(prediction,1e-12); base=np.maximum(baseline,1e-12)
    return float(np.sum(xlogy(y, rate)-rate-xlogy(y,base)+base)/(y.sum()*np.log(2)))
