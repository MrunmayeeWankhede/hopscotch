"""Person C: shared co-smoothing CV, forecasting, choice and dynamics."""
import argparse, copy, hashlib, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score
from hopscotch.analysis import choice_labels, decode, go_trials, pre_movement_mean, time_resolved, _decoder
from hopscotch.data import load_dataset
from hopscotch.metric import cv_select, evaluate
from hopscotch.models import PCAModel
from hopscotch.rrvar import RRVAR
from hopscotch.rrvar_core import RRVAR as CoreRRVAR
from hopscotch.temporal import evaluate_forecast, PCAPersistence

RANKS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
LAGS = (1, 2, 3)


def select(ds, ranks=RANKS):
    ranks = tuple(ranks)
    # Reuse a maximal-rank fit for each training fold and lag. Lower-rank
    # solutions are exact truncations of its nested output eigenspace.
    scores = {}
    for lag in LAGS:
        cache = {}
        class Cached(RRVAR):
            def fit(self, counts):
                key = hashlib.blake2b(counts.tobytes(), digest_size=16).digest()
                if key not in cache:
                    cache[key] = CoreRRVAR(max(ranks), lag).fit(np.sqrt(counts.astype(float)))
                c = copy.copy(cache[key]); c.rank = self.rank
                c.input_weights_ = c.input_weights_[:, :self.rank]
                c.output_basis_ = c.output_basis_[:, :self.rank]
                c.coef_ = c.input_weights_ @ c.output_basis_.T
                c.intercept_ = c.ymean_ - c.xmean_ @ c.coef_
                self.core = c
                return self
        print(f'CV lag={lag}', flush=True)
        _, curve = cv_select(lambda r: Cached(r, lag), ranks, ds)
        scores.update({(r, lag): np.array(v) for r,v in curve.items()})
    top = max(scores, key=lambda k: scores[k].mean())
    threshold = scores[top].mean() - scores[top].std()/np.sqrt(len(scores[top]))
    selected = next(k for k in sorted(scores) if scores[k].mean() >= threshold)
    return selected, top, threshold, scores


def behavior(m, ds, out, n_perm):
    c,t,b = ds['counts'],ds['t'],ds['behavior']; dt=ds['meta']['bin_ms']/1000
    tr,te=ds['train_trials'],ds['test_trials']
    z=m.infer(c,np.ones(c.shape[-1],bool)); f=m.forecast(c)
    trials=go_trials(b,.1); y=choice_labels(b,trials)
    train=np.isin(trials,tr); test=np.isin(trials,te)
    x=pre_movement_mean(z,b,t,dt,trials)
    yhat=_decoder().fit(x[train],y[train]).predict(x[test])
    acc=balanced_accuracy_score(y[test],yhat)
    cv=decode(x[train],y[train],n_perm=n_perm)
    tc=time_resolved(z,b,t,dt,trials[train])
    obs=np.sqrt(c.astype(float)); rx=pre_movement_mean(obs,b,t,dt,trials)
    ref=balanced_accuracy_score(y[test],_decoder().fit(rx[train],y[train]).predict(rx[test]))
    np.savez_compressed(out/'choice_arrays.npz',time_course=tc,trials=trials,y=y,test_trials=trials[test],test_prediction=yhat)
    fig,ax=plt.subplots(figsize=(6.5,4)); ax.plot(tc[:,0],tc[:,1],marker='o',label='RR-VAR (training-trial CV)');ax.axhline(.5,color='0.5',ls='--');ax.axvline(0,color='0.4',lw=.8)
    ax.set(xlabel='Time from stimulus (s)',ylabel='Balanced accuracy',ylim=(0,1),title='Pre-movement choice decoding');ax2=ax.twinx();ax2.plot(tc[:,0],tc[:,2],color='0.75');ax2.set_ylabel('Eligible training trials');ax.legend(loc='lower left',fontsize=8);fig.tight_layout();fig.savefig(out/'choice.png',dpi=180);plt.close(fig)
    response=b['response'].to_numpy(); onset=b['move_onset'].to_numpy()
    groups=[(trials[test & (response[trials]==k)],f'Response {k:+d}',color) for k,color in [(-1,'#386cb0'),(1,'#e6550d')]]
    ncomp=min(2,m.rank)
    fig,axes=plt.subplots(ncomp,2,figsize=(10,6.3),sharex=True,squeeze=False)
    for col,(title,F) in enumerate([('Current-bin representation',z),('One-step predictive representation',f)]):
        for row in range(ncomp):
            ax=axes[row,col]
            for idx,label,color in groups:
                mean=F[idx,:,row].mean(0);se=F[idx,:,row].std(0,ddof=1)/np.sqrt(len(idx))
                if col==1:mean[:m.lag]=np.nan;se[:m.lag]=np.nan
                ax.plot(t,mean,color=color,label=f'{label} (n={len(idx)})');ax.fill_between(t,mean-se,mean+se,color=color,alpha=.17)
            ax.axvline(0,color='0.5',lw=.8);ax.axvline(np.median(onset[trials[test]]),color='0.4',ls=':',lw=.8);ax.set_ylabel(f'Component {row+1}');ax.set_xlim(t[0],1.)
            if row==0:ax.set_title(title);ax.legend(fontsize=8)
            else:ax.set_xlabel('Time from stimulus (s)')
    fig.tight_layout();fig.savefig(out/'choice_trajectories.png',dpi=180);plt.close(fig)
    pred=f @ m.core.output_basis_.T + m.core.ymean_; neuron=int(np.argmax(obs[tr].mean(0).var(0)))
    fig,ax=plt.subplots(figsize=(7,4))
    for idx,label,color in groups:
        ax.plot(t,obs[idx,:,neuron].mean(0),color=color,label=f'{label}, observed');ax.plot(t[m.lag:],pred[idx,m.lag:,neuron].mean(0),color=color,ls='--',label=f'{label}, predicted')
    ax.axvline(0,color='0.5',lw=.8);ax.set(xlabel='Time from stimulus (s)',ylabel='Mean square-root count',title=f'One-step forecast, neuron {neuron} (test trials)');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'choice_forecast.png',dpi=180);plt.close(fig)
    return dict(n_go=int(len(trials)),train_n=int(train.sum()),test_n=int(test.sum()),test_response_plus=int(y[test].sum()),train_cv={k:float(v) for k,v in cv.items()},heldout_balanced_accuracy=float(acc),all_neuron_heldout_balanced_accuracy=float(ref),example_neuron=neuron)


def dynamics(m,ds,out):
    ev=m.core.eigenvalues();dt=ds['meta']['bin_ms']/1000;modes=[]
    for e in sorted(ev,key=lambda e:-abs(e)):
        rho=abs(e);angle=abs(np.angle(e))
        if rho<1e-10:continue
        modes.append(dict(real=float(e.real),imag=float(e.imag),modulus=float(rho),decay_s=float(-dt/np.log(rho)) if rho<1 else None,frequency_hz=float(angle/(2*np.pi*dt)),period_s=float(2*np.pi*dt/angle) if angle>1e-8 else None))
    fig,ax=plt.subplots(figsize=(5,5));theta=np.linspace(0,2*np.pi,400);ax.plot(np.cos(theta),np.sin(theta),ls='--',color='0.5');ax.scatter(ev.real,ev.imag,s=22,alpha=.7);ax.axhline(0,color='0.8');ax.axvline(0,color='0.8');ax.set(xlabel='Real part',ylabel='Imaginary part',title='RR-VAR companion eigenvalues',aspect='equal',xlim=(-1.1,1.1),ylim=(-1.1,1.1));fig.tight_layout();fig.savefig(out/'eigenvalues.png',dpi=180);plt.close(fig)
    return dict(spectral_radius=m.spectral_radius(),stable=bool(np.max(abs(ev))<1),modes=modes)


def pack(s):
    return dict(bps=float(s['bps']),per_neuron=s['bps_per_neuron'].tolist())


def run(path,root,n_perm,ranks=RANKS):
    ds=load_dataset(path);name=ds['meta']['name'];out=root/name;out.mkdir(parents=True,exist_ok=True)
    print(f'DATASET {name}: {ds["counts"].shape}',flush=True)
    selected,top,threshold,scores=select(ds,ranks);r,p=selected;print(f'SELECTED {r}, {p}, best mean {top}',flush=True)
    cv=[dict(rank=a,lag=b,fold_scores=v.tolist(),mean=float(v.mean()),se=float(v.std()/np.sqrt(len(v)))) for (a,b),v in sorted(scores.items())]
    (out/'cv.json').write_text(json.dumps(dict(selected=list(selected),best_mean=list(top),threshold=float(threshold),scores=cv),indent=2))
    fig,ax=plt.subplots(figsize=(6,4))
    for lag in LAGS:
        vals=[s for s in cv if s['lag']==lag];ax.errorbar([s['rank'] for s in vals],[s['mean'] for s in vals],yerr=[s['se'] for s in vals],marker='o',label=f'Lag {lag}')
    ax.axhline(threshold,color='0.5',ls='--',label='One-SE threshold');ax.scatter([r],[scores[selected].mean()],marker='*',s=150,color='k',zorder=5);ax.set(xlabel='Rank',ylabel='CV bits/spike',title='Co-smoothing model selection');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'cv.png',dpi=180);plt.close(fig)
    m=RRVAR(r,p);primary=evaluate(m,ds);shuffled=evaluate(m,ds,refit=False,shuffle_control=True);temporal=evaluate_forecast(m,ds,refit=False)
    pca=PCAModel(r);pca_primary=evaluate(pca,ds);pca_temporal=evaluate_forecast(PCAPersistence(pca),ds,refit=False)
    m.core.save(out/'model.npz')
    print(f'SCORES {name}: primary={primary["bps"]:.5f}, temporal={temporal["bps"]:.5f}, matched PCA={pca_primary["bps"]:.5f}/{pca_temporal["bps"]:.5f}',flush=True)
    res=dict(dataset=name,metadata=ds['meta'],shape=list(ds['counts'].shape),train_trials=len(ds['train_trials']),test_trials=len(ds['test_trials']),heldout=int(ds['heldout'].sum()),rank=r,lag=p,primary=pack(primary),shuffled_primary=pack(shuffled),temporal=pack(temporal),temporal_start_bin=3,pca_matched_primary=pack(pca_primary),pca_matched_temporal=pack(pca_temporal),dynamics=dynamics(m,ds,out))
    res['choice']=behavior(m,ds,out,n_perm)
    (out/'metrics.json').write_text(json.dumps(res,indent=2,allow_nan=False));return res

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('datasets',nargs='+');ap.add_argument('--out-dir',default='results_rrvar');ap.add_argument('--n-perm',type=int,default=200);ap.add_argument('--ranks',nargs='+',type=int,default=list(RANKS),help='Candidate ranks; defaults to the original shared grid');args=ap.parse_args();root=Path(args.out_dir);root.mkdir(parents=True,exist_ok=True)
    for path in args.datasets:run(path,root,args.n_perm,args.ranks)
