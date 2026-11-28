# Hopscotch — Person A (data and evaluation)

## Setup
```
pip install -r requirements.txt
```
Run every command from this folder.

## Nov 16–18: dataset file
```
python download_data.py                 # 3 files, ~250 MB, into data/raw/
python rank_sessions.py --show-keys     # check field names; table saved to results/session_ranking.csv
python build_dataset.py --session <N> --region VIS --bin-ms 50
python make_sim_dataset.py              # data/sim/sim_hmm.npz, data/sim/sim_lds.npz
```
If `download_data.py` fails, download `steinmetz_part0/1/2.npz` by hand from the Neuromatch
Academy Steinmetz dataset page and put them in `data/raw/`.

Pick `<N>` with B and C from `results/session_ranking.csv`: high `VIS` count (core result) and
ideally high `MO` and `MB` too (for the region bonus). Then also build the bonus regions from the
**same session** so the comparison is within-animal:
```
python build_dataset.py --session <N> --region MO --bin-ms 50
python build_dataset.py --session <N> --region MB --bin-ms 50
```
Read the summary that `build_dataset.py` prints. Check that `move_onset` falls before
`response_time` for most trials. If it doesn't, change `--wheel-thresh`.

Send B and C: `data/processed/<name>.npz`, `data/sim/*.npz`, and the `hopscotch/` folder.

## Nov 19–22: PCA baseline + metric
```
python run_pca_baseline.py data/processed/<name>.npz
python run_pca_baseline.py data/sim/sim_lds.npz
python run_pca_baseline.py data/sim/sim_hmm.npz
```
Pass criteria: shuffled control <= ~0, PCA > 0, CV curve rises then plateaus.

## Final analyses (test on PCA now, add HMM / RR-VAR when they arrive)
```
python run_comparison.py data/processed/s09_VIS_50ms.npz --models pca --fixed pca=8
python run_choice_decoding.py data/processed/s09_VIS_50ms.npz --model pca --param 8
python run_engagement.py data/processed/s09_VIS_50ms.npz --model pca --param 8 --stand-in-K 4
```
To add B's and C's models: put their .py files in `hopscotch/` and uncomment their lines in
`hopscotch/registry.py`. Then e.g. `--models pca,hmm,rrvar --fixed pca=<RR-VAR rank>`,
`--model rrvar --param <rank>` for choice decoding, `--model hmm --param <K>` for engagement.

Region bonus with equal neuron counts:
```
python build_dataset.py --session 9 --region MB --bin-ms 50 --wheel-thresh 10 --max-neurons 126
python run_comparison.py data/processed/s09_MB_50ms_n126.npz --models pca
```

## Interface for everyone (agreed Nov 16)
```python
from hopscotch.data import load_dataset
from hopscotch.metric import evaluate, cv_select

ds = load_dataset("data/processed/s11_VIS_50ms.npz")
ds["counts"]        # int, trials x bins x neurons
ds["train_trials"], ds["test_trials"]      # trial indices
ds["heldin"], ds["heldout"]                # bool masks over neurons
ds["behavior"]      # pandas DataFrame, one row per trial
ds["t"]             # bin centres, s from stimulus onset

class MyModel:
    def fit(self, train_counts):           # trials x bins x ALL neurons, train trials only
        ...
        return self
    def infer(self, counts, neuron_mask):  # use ONLY counts[..., neuron_mask]
        ...
        return Z                           # trials x bins x latent_dim
        # HMM: posterior state probabilities (K). LDS: smoothed means (d).

best, cv = cv_select(lambda k: MyModel(k), [2, 3, 4, 6, 8], ds)   # K or d by CV on train trials
result = evaluate(MyModel(best), ds)       # result["bps"] = test bits/spike on held-out neurons
```
Rules: never touch `ds["test_trials"]` while choosing K, d or anything else; never fit on test
trials; `infer` must not read masked neurons.

## How the metric works
1. `model.fit(counts[train])`. The model sees all neurons, but on train trials only.
2. Latents from held-in neurons only, for train and test trials.
3. Poisson regression (L2, alpha=1e-3) from latents to held-out neurons, fit on train trials.
4. Test-trial Poisson log-likelihood of the held-out neurons minus a constant-rate baseline
   (each neuron's train-trial mean), divided by (spikes × ln 2), giving bits/spike.

`PSTHModel` is an extra reference: it predicts each neuron's trial-averaged response. It is not
in the proposal, but it shows how much of the score comes from the stimulus-locked mean.

## Definitions (put these in the report)
- Neuron filter: mean rate >= 1 Hz over the whole session.
- Trial window: 2.5 s, from 0.5 s before stimulus onset to 2.0 s after.
- `engaged`: centred 11-trial rolling miss rate (NoGo on stimulus-present trials) < 0.5.
- `move_onset`: first time after stimulus onset when cumulative |wheel| >= 2 (raw wheel units).
- `response`: raw code -1/0/+1 (0 = NoGo). Check the left/right convention against
  `contrast_left/right` and `feedback_type` before labelling plots.
- Splits: 80/20 trials stratified by response; 25% of neurons held out; seed 0.

`tools/make_fake_steinmetz.py` makes fake raw files for testing only. Ignore it once you have the
real data.
