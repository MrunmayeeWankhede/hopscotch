"""Load Neuromatch's binned Steinmetz 2019 release (10 ms bins)."""
from pathlib import Path
import urllib.request
import numpy as np

URLS=('https://osf.io/agvxh/download','https://osf.io/uv3mw/download','https://osf.io/ehmw2/download')

def download_part(part, folder='data'):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'steinmetz_part{part}.npz'
    urllib.request.urlretrieve(URLS[part], path)
    return path


def load_sessions(paths):
    # Only use allow_pickle for trusted official Neuromatch archives.
    for path in paths:
        with np.load(path,allow_pickle=True) as z:
            for i,session in enumerate(z['dat']):
                yield str(path),i,session


def area_mask(areas, region):
    areas=np.asarray(areas).astype(str).reshape(-1)
    if region=='visual': return np.char.startswith(areas,'VIS')
    if region=='motor': return np.isin(areas,['MOp','MOs'])
    if region=='midbrain': return np.isin(areas,['SCs','SCm','SCig','SCiw','SCdg','SCdw','MRN','APN','PAG','IC','SNr','SNc','VTA','PPN','RN','MB'])
    return areas==region


def choose_session(paths,region='visual',session=None):
    # Automatic selection based solely on number of anatomically eligible units.
    candidates=[]
    for path,i,d in load_sessions(paths):
        key=f'{d["mouse_name"]}_{d["date_exp"]}'
        if session is not None and session!=key: continue
        n=int(area_mask(d['brain_area'],region).sum())
        if n: candidates.append((n,path,i,d,key))
    return max(candidates,key=lambda x:x[0])[1:]


def preprocess(d, region='visual', bin_ms=50, start_ms=-500,end_ms=500):
    """Return integer counts (trial,time,neuron) and metadata; filtering done after split."""
    raw=np.asarray(d['spks']); area=np.asarray(d['brain_area']).astype(str).reshape(-1)
    left=(start_ms+500)//10; right=(end_ms+500)//10
    mask=area_mask(area,region); n=int(mask.sum())
    x=raw[mask,:,left:right].transpose(1,2,0)
    counts=x.reshape(x.shape[0],-1,bin_ms//10,n).sum(axis=2,dtype=np.int64)
    meta={'unit_index':np.flatnonzero(mask),'brain_area':area[mask],
          'time_ms':np.arange(start_ms,end_ms,bin_ms)+bin_ms/2}
    for k in ('response','response_time','gocue','contrast_left','contrast_right','feedback_time'):
        if k in d:
            meta[k]=np.asarray(d[k]).squeeze()
    return counts,meta
