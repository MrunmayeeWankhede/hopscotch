# Hopscotch: Discrete States or Continuous Dynamics in Mouse Neural Populations?

Final project for CMU 02-512/02-712.

We test whether neural population activity in the mouse brain is better described as switching
between discrete hidden states (Poisson hidden Markov model) or as continuous low-dimensional
dynamics (reduced-rank vector autoregression, RR-VAR), with PCA as a baseline. The data are
Neuropixels recordings from mice doing a visual decision task (Steinmetz et al., 2019). All
models are compared on the same held-out neurons, and their latents are related to the animal's
choice and task engagement.

## Repository layout

```
hopscotch/                 Python package shared by all scripts and models
  steinmetz.py             loading the raw Steinmetz data, brain-region groups
  data.py                  dataset file format: save_dataset(), load_dataset()
  models.py                model interface + PCA baseline and PSTH reference
  metric.py                co-smoothing metric (held-out-neuron prediction, bits/spike)
  analysis.py              choice decoding and engagement analysis functions
  registry.py              list of models the analysis scripts can run  <- register new models here
  hmm.py                   Poisson HMM (to be added)
  rrvar.py                 RR-VAR (to be added)

download_data.py           1. download the raw data
rank_sessions.py           2. rank sessions by neurons per region
check_wheel.py             3. choose the wheel threshold for movement onset
build_dataset.py           4. build a dataset file for one session and region
make_sim_dataset.py        5. build simulated HMM and LDS datasets
run_pca_baseline.py        6. PCA baseline and metric sanity checks
run_comparison.py          7. RQ1/RQ2: model comparison on held-out neurons
run_choice_decoding.py     8. RQ3: choice decoding before movement onset
run_engagement.py          9. RQ3: state occupancy vs. engagement

data/processed/            dataset files used in the project (session 9)
data/sim/                  simulated datasets with known parameters
data/raw/                  raw Steinmetz files (not in the repo; see step 1)
results/                   figures (.png) and numbers (.json) written by the scripts
```

## Setup

```
pip install -r requirements.txt
```
Python 3.9 or later. Run all commands from the repository root.

## Reproducing the results

The processed and simulated datasets are already in `data/`, so steps 1–5 are only needed to
rebuild them from the raw data.

```
python download_data.py                       # ~250 MB into data/raw/
python rank_sessions.py                       # results/session_ranking.csv
python check_wheel.py --session 9             # threshold diagnostics; we use 10
python build_dataset.py --session 9 --region VIS
python build_dataset.py --session 9 --region MB
python build_dataset.py --session 9 --region MB --max-neurons 126
python make_sim_dataset.py

python run_pca_baseline.py data/processed/s09_VIS_50ms.npz
python run_comparison.py data/processed/s09_VIS_50ms.npz --models pca --fixed pca=8
python run_comparison.py data/processed/s09_MB_50ms_n126.npz --models pca --fixed pca=8
python run_choice_decoding.py data/processed/s09_VIS_50ms.npz --model pca --param 8
python run_choice_decoding.py data/processed/s09_MB_50ms_n126.npz --model pca --param 8
python run_engagement.py data/processed/s09_VIS_50ms.npz --model pca --param 8 --stand-in-K 4
```
Once the HMM and RR-VAR are registered, the same scripts take `--models pca,hmm,rrvar`,
`--model rrvar --param <rank>` and `--model hmm --param <K>`.

## Data

Steinmetz et al. (2019), CC0 license, in the Neuromatch Academy `.npz` format (39 sessions).
We use **session 9** (mouse Hench, 2017-06-17, 447 trials): it has the most trials of any session
with good visual-cortex coverage, plus simultaneously recorded midbrain neurons.

| Dataset file | Region | Neurons | Held-in / held-out |
|---|---|---|---|
| `s09_VIS_50ms.npz` | visual cortex (VISp, VISl, VISrl) | 126 | 94 / 32 |
| `s09_MB_50ms.npz` | midbrain (MB, MRN, SCm, SCsg) | 180 | 135 / 45 |
| `s09_MB_50ms_n126.npz` | midbrain, randomly subsampled | 126 | 94 / 32 |

Preprocessing:
- Neurons with a mean firing rate below 1 Hz over the session are removed.
- Spikes are counted in 50 ms bins over a 2.5 s window, from 0.5 s before stimulus onset to
  2.0 s after.
- Trials are split 80/20 into 357 train and 90 test trials, stratified by response; 25% of
  neurons are held out. All splits are fixed (seed 0) and stored in the dataset file.
- The midbrain file with 126 neurons matches the visual-cortex neuron count, so region
  comparisons aren't biased by the number of neurons available to the model.

Behavior table (`ds["behavior"]`, one row per trial):
- `contrast_left`, `contrast_right`, `response` (-1 / 0 / +1, where 0 = NoGo), `feedback_type`,
  `gocue`, `response_time` (all times in s from stimulus onset).
- `move_onset`: first time the net wheel displacement since stimulus onset reaches 10 units.
  Every go trial crosses it before the response is registered; median 0.31 s on go trials.
- `engaged`: the miss rate (NoGo on stimulus-present trials) in a centred 11-trial window is
  below 0.5. 28 of 447 trials are disengaged, mostly one block at the end of the session.

## Model interface

Every model is a class with a size parameter (K, d or rank) as its first constructor argument
and two methods:

```python
class MyModel:
    def __init__(self, size): ...
    def fit(self, train_counts):          # trials x bins x ALL neurons, train trials only
        return self
    def infer(self, counts, neuron_mask):  # use ONLY counts[..., neuron_mask]
        return Z                           # trials x bins x latent_dim
```
- HMM: `infer` returns posterior state probabilities (latent_dim = K).
- RR-VAR: `infer` returns the rank-r latents (latent_dim = r).

To add a model, put it in `hopscotch/` and register it in `hopscotch/registry.py`.

Loading data and scoring a model directly:
```python
from hopscotch.data import load_dataset
from hopscotch.metric import cv_select, evaluate

ds = load_dataset("data/processed/s09_VIS_50ms.npz")
best, cv = cv_select(lambda k: MyModel(k), [2, 4, 8, 16], ds)   # CV on train trials only
result = evaluate(MyModel(best), ds)                           # result["bps"]: test bits/spike
```
Never use `ds["test_trials"]` to choose K, d, rank or any other setting.

## Evaluation

**Held-out-neuron prediction (co-smoothing), the primary metric for RQ1.** For every model:
1. Fit on train trials, using all neurons.
2. Infer latents from the held-in neurons only, on train and test trials.
3. Fit a Poisson regression (L2, alpha = 1e-3) from the latents to the held-out neurons on
   train trials.
4. Score the held-out neurons on test trials: Poisson log-likelihood minus that of a
   constant-rate baseline (each neuron's train-trial mean), divided by (spikes × ln 2), giving
   bits/spike.

Because every model is scored through the same Poisson readout, discrete and continuous models
are on the same scale. Model size is chosen by 5-fold CV over train trials, taking the smallest
value within one standard error of the best. Models are compared per held-out neuron with a
Wilcoxon signed-rank test. A trial-averaged PSTH reference and a shuffled-latent control (should
score ≤ 0) are included as sanity checks.

**Choice decoding (RQ3).** On go trials whose movement starts at least 0.1 s after the stimulus,
each trial's latents are averaged from stimulus onset to its own movement onset and decoded with
5-fold cross-validated logistic regression (balanced accuracy, permutation test). The same
decoding from all neurons' square-root counts is a reference. A time course per 50 ms bin is
also plotted.

**Engagement (RQ3).** HMM state occupancy is compared between engaged and disengaged trials, on
all trials and on NoGo trials only (to separate engagement from movement). Results are
exploratory: there are few disengaged trials and they cluster at the end of the session.

## Results so far (PCA baseline)

Held-out neurons, test trials (bits/spike):

| | Visual cortex | Midbrain (126 neurons) |
|---|---|---|
| PCA, d chosen by CV (48) | 0.477 | 0.508 |
| PCA, d = 8 | 0.417 | 0.392 |
| PSTH reference | 0.053 | – |
| Shuffled-latent control | −0.369 | – |

Choice decoding before movement (balanced accuracy, chance = 0.5):

| | Visual cortex | Midbrain (126 neurons) |
|---|---|---|
| PCA, d = 8 | 0.555 (p = 0.085) | 0.669 (p < 0.005) |
| All neurons | 0.576 (p = 0.025) | 0.723 (p < 0.005) |

`results/engagement_pca8_s09_VIS_50ms.*` uses k-means stand-in states on PCA latents and only
checks the pipeline; it is not an HMM result.

## References

- Steinmetz, N.A., Zatka-Haas, P., Carandini, M. & Harris, K.D. (2019). Distributed coding of
  choice, action and engagement across the mouse brain. *Nature* 576, 266–273.
- Pei, F. et al. (2021). Neural Latents Benchmark '21. *NeurIPS Datasets and Benchmarks*.
- Rabiner, L.R. (1989). A tutorial on hidden Markov models. *Proceedings of the IEEE*.
- Jones, L.M. et al. (2007). Natural stimuli evoke dynamic sequences of states in sensory cortical
  ensembles. *PNAS*.
