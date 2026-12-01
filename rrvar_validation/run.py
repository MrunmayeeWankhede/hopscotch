"""Run RR-VAR simulation, a synthetic count-pipeline smoke test, or real data."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy import linalg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rrvar import RRVAR, lagged, split_trials, select_model, fit_poisson, poisson_predict, bits_per_spike
from data import download_part, choose_session, preprocess


def write_json(path, obj):
    def convert(x):
        return x.tolist() if isinstance(x,np.ndarray) else x.item()
    Path(path).write_text(json.dumps(obj,indent=2,default=convert,allow_nan=False)+'\n')


def write_cv(out,rows):
    with (out/'cv.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['rank','lag','cv_mse','cv_sd']);w.writeheader();w.writerows(rows)


def simulate(seed=712,n_trials=160,T=100,n=20,r=3):
    rng=np.random.default_rng(seed)
    U=linalg.qr(rng.normal(size=(n,r)),mode='economic')[0]
    # Shared output subspace; additional input directions add genuine predictive
    # information outside the output subspace. This is a VAR(2), not a PCA model.
    Q=np.eye(n)-U@U.T
    A1=np.array([[.65,-.16,0],[.16,.65,0],[0,0,.40]])
    A2=np.array([[.13,0,0],[0,.13,0],[0,0,-.22]])
    B1=U@A1.T@U.T+.10*Q@rng.normal(size=(n,r))@U.T
    B2=U@A2.T@U.T+.16*Q@rng.normal(size=(n,r))@U.T
    B=np.vstack((B1,B2)); comp=np.block([[B1.T,B2.T],[np.eye(n),np.zeros((n,n))]])
    radius=float(max(abs(linalg.eigvals(comp))))
    a=np.zeros((n_trials,T+80,n)); a[:,:2,:]=rng.normal(size=(n_trials,2,n))*.25
    for t in range(2,a.shape[1]):
        a[:,t,:]=a[:,t-1,:]@B1+a[:,t-2,:]@B2+rng.normal(scale=.25,size=(n_trials,n))
    return a[:,80:,:],B,U,radius


def simulate_counts(seed=712):
    # Separate synthetic pipeline check: Poisson counts driven by correlated latent dynamics.
    # It deliberately does not claim that sqrt(Poisson counts) exactly follow a VAR.
    rng=np.random.default_rng(seed+1)
    ntr,T,n,r=96,20,24,3
    z=np.zeros((ntr,T,r)); z[:,0]=rng.normal(size=(ntr,r))
    A=np.array([[.82,-.13,0],[.13,.82,0],[0,0,.73]])
    for t in range(1,T): z[:,t]=z[:,t-1]@A.T+rng.normal(scale=.44,size=(ntr,r))
    W=rng.normal(scale=.32,size=(r,n))
    rate=np.exp(np.clip(-.6+z@W,-4,2))
    return rng.poisson(rate), {'time_ms':np.arange(T)*50-475,'unit_index':np.arange(n)}


def plot_diagnostics(out,truth,pred,rows,eigenvalues,title):
    # Deliberately ordinary plots, not evidence of real data unless real mode is run.
    fig,ax=plt.subplots(figsize=(7,4))
    for p in sorted(set(x['lag'] for x in rows)):
        rr=sorted([x for x in rows if x['lag']==p],key=lambda x:x['rank'])
        ax.plot([x['rank'] for x in rr],[x['cv_mse'] for x in rr],marker='o',label=f'lag {p}')
    ax.set(xlabel='Rank',ylabel='Validation MSE',title=title+' | trial CV');ax.legend();fig.tight_layout();fig.savefig(out/'cv.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));t=np.arange(len(truth[0]))
    ax.plot(t,truth[0,:,0],label='Observed');ax.plot(t,pred[0,:,0],label='Forecast');ax.set(xlabel='Target time bin',ylabel='Activity',title=title+' | example test trial');ax.legend();fig.tight_layout();fig.savefig(out/'forecast.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,5));angle=np.linspace(0,2*np.pi,300);ax.plot(np.cos(angle),np.sin(angle),linestyle='--');ax.scatter(eigenvalues.real,eigenvalues.imag);ax.axhline(0,linewidth=.6);ax.axvline(0,linewidth=.6);ax.set(xlabel='Real',ylabel='Imaginary',title=title+' | companion eigenvalues',aspect='equal');fig.tight_layout();fig.savefig(out/'eigenvalues.png',dpi=150);plt.close(fig)


def run_simulation(out,seed):
    a,B,U,true_radius=simulate(seed)
    tr,te=split_trials(len(a),seed)
    best,rows=select_model(a[tr],ranks=(1,2,3,4,5,8),lags=(1,2,3),seed=seed)
    write_cv(out,rows);start=3
    model=RRVAR(best['rank'],best['lag']).fit(a[tr],start=start)
    truefit=RRVAR(3,2).fit(a[tr],start=start)
    target=a[te,start:];pred=model.predict(a[te],start=start)
    angles=linalg.subspace_angles(U,truefit.output_basis_)*180/np.pi
    input_angles=linalg.subspace_angles(B,truefit.coef_)*180/np.pi
    # Rank and lag recovery evaluated separately from parameter estimates at the known model size.
    mse=lambda p:float(np.mean((target-p)**2))
    eig=model.eigenvalues()
    report=dict(data='synthetic continuous VAR(2); not real neural recordings',seed=seed,
        trials=len(a),test_trials=len(te),neurons=a.shape[-1],true_rank=3,true_lag=2,
        selected_rank=best['rank'],selected_lag=best['lag'],true_spectral_radius=true_radius,
        selected_spectral_radius=model.spectral_radius(),known_order_fit_spectral_radius=truefit.spectral_radius(),
        output_subspace_angles_deg=angles,input_subspace_angles_deg=input_angles,
        known_order_relative_coefficient_error=float(linalg.norm(truefit.coef_-B)/linalg.norm(B)),
        test_mse=mse(pred),persistence_mse=mse(a[te,start-1:-1]),mean_mse=mse(a[tr].mean(axis=(0,1))),
        oracle_mse=mse(lagged(a[te],2,start)[0]@B),
        selected_stable=bool(model.spectral_radius()<1))
    write_json(out/'metrics.json',report);model.save(out/'model.npz')
    np.savez_compressed(out/'simulation_results.npz',truth=target,prediction=pred,train_ids=tr,test_ids=te,true_coefficient=B,known_order_coefficient=truefit.coef_,eigenvalues=eig)
    plot_diagnostics(out,target,pred,rows,eig,'Synthetic VAR')
    print(json.dumps(report,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()))


def run_counts(counts,meta,out,args,source):
    counts=np.asarray(counts)
    ntr,T,N=counts.shape
    # Calculate all filtering using training trials, not held-out trials.
    tr,te=split_trials(ntr,args.seed)
    if 'train_ids' in meta and 'test_ids' in meta:
        tr,te=np.asarray(meta['train_ids'],int),np.asarray(meta['test_ids'],int)
    seconds=args.bin_ms/1000
    mask=counts[tr].mean(axis=(0,1))/seconds>=args.min_rate
    sqrt_full=np.sqrt(counts)
    # Inner-fold filtering is recomputed from each CV training subset; no validation activity used.
    ranks=tuple(r for r in args.ranks if r<=mask.sum())
    best,rows=select_model(sqrt_full[tr],ranks,args.lags,args.folds,args.seed,args.ridge,
                           counts=counts[tr],min_rate=args.min_rate,bin_seconds=seconds)
    write_cv(out,rows)
    filtered=counts[:,:,mask];a=np.sqrt(filtered);p,r=best['lag'],best['rank'];start=max(args.lags)
    model=RRVAR(r,p,args.ridge).fit(a[tr],start=start)
    # Forecast evaluation: all neurons observed in past, all neurons scored at target.
    f=model.forecast_features(a,start=start); raw=model.predict(a,start=start); y=filtered[:,start:]
    decoder=fit_poisson(f[tr],y[tr],alpha=args.poisson_alpha); rates=poisson_predict(decoder,f[te]);base=y[tr].mean(axis=(0,1))
    bps=bits_per_spike(y[te],rates,base)
    # Same target times for a raw persistence benchmark; not the group's PCA baseline.
    pers=a[te,start-1:-1]; mse=float(np.mean((a[te,start:]-raw[te])**2)); pers_mse=float(np.mean((a[te,start:]-pers)**2))
    # Same-time representation task: use visible current+past inputs only.
    if 'visible_mask' in meta:
        visible0=np.asarray(meta['visible_mask'],bool)
        visible=visible0[mask]
    else:
        visible=np.ones(mask.sum(),dtype=bool)
        n_hidden=round(mask.sum()*args.hidden_fraction)
        visible[np.random.default_rng(args.seed+1).choice(mask.sum(),n_hidden,replace=False)]=False
    # Common time range begins at max candidate lag, matching temporal scores.
    g=model.same_time_features(a,visible)[:,start-(p-1):]
    hidden=y[...,~visible]; hidden_decoder=fit_poisson(g[tr],hidden[tr],alpha=args.poisson_alpha)
    hidden_rates=poisson_predict(hidden_decoder,g[te]);hidden_base=hidden[tr].mean(axis=(0,1));hbps=bits_per_spike(hidden[te],hidden_rates,hidden_base)
    eig=model.eigenvalues()
    report=dict(data=source,seed=args.seed,n_trials=ntr,n_train=len(tr),n_test=len(te),n_time_bins=T,
                bin_ms=args.bin_ms,original_region_units=N,retained_units=int(mask.sum()),held_out_units=int((~visible).sum()),
                min_rate_hz=args.min_rate,ridge_relative=args.ridge,poisson_alpha=args.poisson_alpha,
                selected_rank=r,selected_lag=p,cv_mse=best['cv_mse'],forecast_target_start_bin=start,
                spectral_radius=model.spectral_radius(),stable=bool(model.spectral_radius()<1),
                test_sqrt_mse=mse,raw_persistence_sqrt_mse=pers_mse,
                forecast_bits_per_spike=bps,
                same_time_masked_bits_per_spike=hbps,
                forecast_test_spikes=int(y[te].sum()),masked_test_spikes=int(hidden[te].sum()))
    write_json(out/'metrics.json',report); model.save(out/'model.npz')
    np.savez_compressed(out/'poisson_decoders.npz',**{f'forecast_{k}':v for k,v in decoder.items()},**{f'masked_{k}':v for k,v in hidden_decoder.items()})
    # Shared arrays / original indices so that A can use these as a same-data comparison.
    prepared={k:v for k,v in meta.items() if k not in ('train_ids','test_ids','visible_mask','counts','bin_ms')}
    all_visible=np.zeros(N,bool);all_visible[np.flatnonzero(mask)]=visible
    np.savez_compressed(out/'prepared.npz',counts=counts,bin_ms=args.bin_ms,train_ids=tr,test_ids=te,visible_mask=all_visible,**prepared)
    np.savez_compressed(out/'evaluation_arrays.npz',counts=filtered,unit_keep_mask=mask,visible_mask=visible,
        train_ids=tr,test_ids=te,target_bin_indices=np.arange(start,T),forecast_features=f,same_time_features=g,
        forecast_test_counts=y[te],forecast_test_rates=rates,forecast_training_baseline=base,
        masked_test_counts=hidden[te],masked_test_rates=hidden_rates,masked_training_baseline=hidden_base,
        sqrt_forecast_test=raw[te],eigenvalues=eig)
    plot_diagnostics(out,a[te,start:],raw[te],rows,eig,'Synthetic count smoke test' if source.startswith('synthetic') else ('Steinmetz' if source.startswith('Steinmetz') else 'Shared input'))
    print(json.dumps(report,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['simulation','smoke','real'])
    parser.add_argument('--out',type=Path,default=None)
    parser.add_argument('--seed',type=int,default=712)
    parser.add_argument('--data',nargs='+',type=Path,help='Local official steinmetz_part*.npz files')
    parser.add_argument('--shared',type=Path,help='Prepared NPZ, counts shaped (trials,time,neurons), optional split/mask')
    parser.add_argument('--part',nargs='+',type=int,default=[0],choices=[0,1,2])
    parser.add_argument('--region',default='visual')
    parser.add_argument('--session',help='Exact mouse_name_date_exp; default chooses most anatomically eligible neurons')
    parser.add_argument('--bin-ms',type=int,default=50)
    parser.add_argument('--start-ms',type=int,default=-500)
    parser.add_argument('--end-ms',type=int,default=500)
    parser.add_argument('--min-rate',type=float,default=1.)
    parser.add_argument('--ranks',nargs='+',type=int,default=[1,2,3,5,8,12])
    parser.add_argument('--lags',nargs='+',type=int,default=[1,2,3])
    parser.add_argument('--folds',type=int,default=3)
    parser.add_argument('--ridge',type=float,default=.01,help='Relative ridge penalty; 0 = exact ordinary RRR')
    parser.add_argument('--poisson-alpha',type=float,default=.01)
    parser.add_argument('--hidden-fraction',type=float,default=.2)
    args=parser.parse_args();out=args.out or Path('results')/args.mode;out.mkdir(parents=True,exist_ok=True)
    if args.mode=='simulation': run_simulation(out,args.seed);return
    if args.mode=='smoke':
        counts,meta=simulate_counts(args.seed);run_counts(counts,meta,out,args,'synthetic Poisson count smoke test; not Steinmetz');return
    if args.shared:
        with np.load(args.shared,allow_pickle=False) as z:
            counts=z['counts'];meta={k:z[k] for k in z.files if k!='counts'}
        if 'bin_ms' in meta: args.bin_ms=int(meta['bin_ms'])
        source=f'Shared input (provenance supplied by user): {args.shared}'
    else:
        paths=args.data or [download_part(p) for p in args.part]
        path,i,d,key=choose_session(paths,args.region,args.session)
        counts,meta=preprocess(d,args.region,args.bin_ms,args.start_ms,args.end_ms)
        meta.update(session_key=np.asarray(key),source_part=np.asarray(str(path)),source_session_index=np.asarray(i),region=np.asarray(args.region))
        source=f'Steinmetz 2019 / Neuromatch, {key}, {args.region}, source {path}, index {i}'
    run_counts(counts,meta,out,args,source)

if __name__=='__main__': main()
