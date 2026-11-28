"""Loading the raw Steinmetz et al. (2019) data in the Neuromatch Academy (NMA) .npz format.

Each of the three files holds an array of dicts, one per session (39 in total).
Fields used here (check them yourself after download with `python rank_sessions.py --show-keys`):
    spks            neurons x trials x 250 bins of 10 ms (spike counts)
    brain_area      area label per neuron, e.g. 'VISp', 'MOs', 'SCm'
    contrast_left, contrast_right   0, 0.25, 0.5 or 1 per trial
    response        -1, 0, +1 per trial (0 = no wheel turn / NoGo)
    response_time, gocue, feedback_time, feedback_type
    wheel           1 x trials x 250
    bin_size        0.01 s
    stim_onset      0.5 s (every trial starts 0.5 s before the stimulus)
"""
import os
import urllib.request

import numpy as np

URLS = {
    "steinmetz_part0.npz": "https://osf.io/agvxh/download",
    "steinmetz_part1.npz": "https://osf.io/uv3mw/download",
    "steinmetz_part2.npz": "https://osf.io/ehmw2/download",
}

# Region groups (same grouping as the NMA tutorial, with MOs/MOp pulled out as "motor").
REGION_GROUPS = {
    "VIS": ["VISa", "VISam", "VISl", "VISp", "VISpm", "VISrl"],
    "MO": ["MOp", "MOs"],
    "MB": ["APN", "IC", "MB", "MRN", "NB", "PAG", "RN", "SCs", "SCm", "SCig", "SCsg", "ZI"],
    "TH": ["CL", "LD", "LGd", "LH", "LP", "MD", "MG", "PO", "POL", "PT", "RT", "SPF", "TH",
           "VAL", "VPL", "VPM"],
    "HPF": ["CA", "CA1", "CA2", "CA3", "DG", "SUB", "POST"],
    "BG": ["ACB", "CP", "GPe", "LS", "LSc", "LSr", "MS", "OT", "SI", "SNr"],
}


def download(raw_dir="data/raw"):
    os.makedirs(raw_dir, exist_ok=True)
    for fname, url in URLS.items():
        path = os.path.join(raw_dir, fname)
        if os.path.exists(path) and os.path.getsize(path) > 1e6:
            print(f"already have {path}")
            continue
        print(f"downloading {fname} ...")
        urllib.request.urlretrieve(url, path)
        print(f"  saved {path} ({os.path.getsize(path) / 1e6:.0f} MB)")


def load_sessions(raw_dir="data/raw"):
    """Return a list of 39 session dicts."""
    sessions = []
    for fname in sorted(URLS):
        path = os.path.join(raw_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing - run `python download_data.py` first")
        sessions.extend(np.load(path, allow_pickle=True)["dat"])
    return sessions


def vec(x):
    """Some per-trial fields are stored as (n_trials, 1); flatten them."""
    return np.asarray(x).ravel()


def bin_size(dat):
    return float(np.asarray(dat.get("bin_size", 0.01)).ravel()[0])


def stim_onset(dat):
    return float(np.asarray(dat.get("stim_onset", 0.5)).ravel()[0])


def firing_rates_hz(dat):
    spks = dat["spks"]
    n_trials, n_bins = spks.shape[1], spks.shape[2]
    return spks.sum(axis=(1, 2)) / (n_trials * n_bins * bin_size(dat))


def region_mask(dat, region):
    """region is a group name ('VIS', 'MO', 'MB', ...) or areas joined by '+', e.g. 'VISp+VISl'."""
    areas = np.asarray(dat["brain_area"]).astype(str)
    names = REGION_GROUPS.get(region, region.split("+"))
    return np.isin(areas, names)
