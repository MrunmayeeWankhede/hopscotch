"""The shared dataset file. Everyone on the team reads data through load_dataset().

A dataset file (.npz) holds:
    counts        int array, trials x time bins x neurons
    t             bin centres in seconds relative to stimulus onset
    neuron_area   brain area of each neuron
    train_trials  indices of training trials
    test_trials   indices of test trials
    heldin        bool mask over neurons: True = held-in (models may use these on test trials)
    heldout       bool mask over neurons: ~heldin (hidden on test trials, used for scoring)
    behavior      pandas DataFrame, one row per trial (stored as beh__<column> arrays)
    meta          dict (session, region, bin size, seed, ...)
"""
import json

import numpy as np
import pandas as pd


def save_dataset(path, counts, t, neuron_area, behavior, train_trials, test_trials, heldin,
                 meta, extra=None):
    arrays = dict(
        counts=np.asarray(counts),
        t=np.asarray(t, dtype=float),
        neuron_area=np.asarray(neuron_area).astype(str),
        train_trials=np.sort(np.asarray(train_trials, dtype=int)),
        test_trials=np.sort(np.asarray(test_trials, dtype=int)),
        heldin=np.asarray(heldin, dtype=bool),
        meta=np.array(json.dumps(meta)),
    )
    for col in behavior.columns:
        arrays[f"beh__{col}"] = behavior[col].to_numpy()
    for k, v in (extra or {}).items():
        arrays[f"extra__{k}"] = np.asarray(v)
    np.savez_compressed(path, **arrays)


def load_dataset(path):
    f = np.load(path, allow_pickle=False)
    ds = {k: f[k] for k in ["counts", "t", "neuron_area", "train_trials", "test_trials", "heldin"]}
    ds["heldout"] = ~ds["heldin"]
    ds["meta"] = json.loads(str(f["meta"]))
    ds["behavior"] = pd.DataFrame({k[len("beh__"):]: f[k] for k in f.files if k.startswith("beh__")})
    ds["extra"] = {k[len("extra__"):]: f[k] for k in f.files if k.startswith("extra__")}
    return ds


def describe(ds):
    n_tr, n_t, n_n = ds["counts"].shape
    m = ds["meta"]
    print(f"{m.get('name', '')}: {n_tr} trials x {n_t} bins ({m['bin_ms']} ms) x {n_n} neurons")
    print(f"  train/test trials: {len(ds['train_trials'])}/{len(ds['test_trials'])}   "
          f"held-in/held-out neurons: {ds['heldin'].sum()}/{ds['heldout'].sum()}")
