# Hopscotch: Discrete States or Continuous Dynamics in Mouse Neural Populations?

Final project for CMU 02-712.

We test whether neural population activity in the mouse brain is better described as switching
between discrete hidden states (Poisson hidden Markov model) or as continuous low-dimensional
dynamics (reduced-rank vector autoregression, RR-VAR), with PCA as a baseline. The data are
Neuropixels recordings from mice doing a visual decision task (Steinmetz et al., 2019). All
models are compared on the same held-out neurons and the same next-bin forecasting task, and
their latents are related to the animal's choice and task engagement.

## Repository layout

```
hopscotch/                 Python package shared by all scripts and models
  steinmetz.py             loading the raw Steinmetz data, brain-region groups
  data.py                  dataset file format: save_dataset(), load_dataset()
  models.py                model interface + PCA baseline and PSTH reference
  metric.py                held-out-neuron prediction (co-smoothing, bits/spike)
  temporal.py              next-bin forecasting metric + PCA persistence baseline
  analysis.py              choice decoding and engagement analysis functions
  registry.py              list of models the analysis scripts can run  <- register new models here
  rrvar.py                 RR-VAR model (shared interface)
  rrvar_core.py            RR-VAR solver
  hmm.py                   Poisson HMM (to be added)

download_data.py           1. download the raw data
rank_sessions.py           2. rank sessions by neurons per region
check_wheel.py             3. choose the wheel threshold for movement onset
build_dataset.py           4. build a dataset file for one session and region
make_sim_dataset.py        5. build simulated HMM and LDS datasets
run_pca_baseline.py        6. PCA baseline and metric sanity checks
run_comparison.py          7. RQ1/RQ2: model comparison on held-out neurons
run_choice_decoding.py     8. RQ3: choice decoding before movement onset
run_engagement.py          9. RQ3: state occupancy vs. engagement

run_rrvar.py               RR-VAR: joint rank/lag selection, evaluation, choice, dynamics
summarize_rrvar.py         RR-VAR: summary table and figure across datasets
test_rrvar_interface.py    RR-VAR: unit tests for the shared interface
README_RRVAR.md            RR-VAR: implementation details and protocol
rrvar_validation/          RR-VAR: parameter recovery on simulated data

data/processed/            dataset files used in the project (session 9)
data/sim/                  simulated datasets with known parameters
data/raw/                  raw Steinmetz files (not in the repo; see step 1)
results/                   PCA, comparison, choice and engagement outputs (.png, .json)
results_rrvar/             RR-VAR outputs on the shared rank grid (max rank 64)
results_rrvar_extended/    RR-VAR sensitivity analysis (ranks up to 88)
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
```

PCA baseline and model comparison (RR-VAR uses lag 2 in visual cortex and lag 1 in midbrain,
as chosen by cross-validation):
```
python run_pca_baseline.py data/processed/s09_VIS_50ms.npz
python run_comparison.py data/processed/s09_VIS_50ms.npz --models pca \
    --fixed rrvar_p2=64 --fixed pca=64 --fixed rrvar_p2=8 --fixed pca=8
python run_comparison.py data/processed/s09_MB_50ms_n126.npz --models pca \
    --fixed rrvar_p1=64 --fixed pca=64 --fixed rrvar_p1=8 --fixed pca=8
```

Behavior:
```
python run_choice_decoding.py data/processed/s09_VIS_50ms.npz --model pca --param 8
python run_choice_decoding.py data/processed/s09_VIS_50ms.npz --model rrvar_p2 --param 64
python run_choice_decoding.py data/processed/s09_MB_50ms_n126.npz --model pca --param 8
python run_choice_decoding.py data/processed/s09_MB_50ms_n126.npz --model rrvar_p1 --param 64
python run_engagement.py data/processed/s09_VIS_50ms.npz --model hmm --param <K>
```

Next-bin forecasting:
```python
from hopscotch.data import load_dataset
from hopscotch.models import PCAModel
from hopscotch.rrvar import RRVAR
from hopscotch.temporal import PCAPersistence, evaluate_forecast

ds = load_dataset("data/processed/s09_VIS_50ms.npz")
evaluate_forecast(RRVAR(64, lag=2), ds)["bps"]
evaluate_forecast(PCAPersistence(PCAModel(64)), ds)["bps"]
```

RR-VAR's own pipeline (joint rank and lag selection, dynamics, choice trajectories):
```
python -m unittest -v test_rrvar_interface
python run_rrvar.py data/processed/s09_VIS_50ms.npz data/processed/s09_MB_50ms_n126.npz data/processed/s09_MB_50ms.npz
python summarize_rrvar.py
```

## Data

Steinmetz et al. (2019), CC0 license, in the Neuromatch Academy `.npz` format (39 sessions).
We use **session 9** (mouse Hench, 2017-06-17, 447 trials): it has the most trials of any session
with good visual-cortex coverage, plus simultaneously recorded midbrain neurons.

| Dataset file | Region | Neurons | Held-in / held-out |
|---|---|---|---|
| `s09_VIS_50ms.npz` | visual cortex (VISp, VISl, VISrl) | 126 | 94 / 32 |
| `s09_MB_50ms_n126.npz` | midbrain, randomly subsampled | 126 | 94 / 32 |
| `s09_MB_50ms.npz` | midbrain (MB, MRN, SCm, SCsg), all neurons | 180 | 135 / 45 |

The two 126-neuron files are used for the region comparison, so neither region is favored by
having more neurons. The 180-neuron midbrain file is used only as a sensitivity check.

Preprocessing:
- Neurons with a mean firing rate below 1 Hz over the session are removed.
- Spikes are counted in 50 ms bins over a 2.5 s window, from 0.5 s before stimulus onset to
  2.0 s after.
- Trials are split 80/20 into 357 train and 90 test trials, stratified by response; 25% of
  neurons are held out. All splits are fixed (seed 0) and stored in the dataset file.

Behavior table (`ds["behavior"]`, one row per trial):
- `contrast_left`, `contrast_right`, `response` (-1 / 0 / +1, where 0 = NoGo), `feedback_type`,
  `gocue`, `response_time` (all times in s from stimulus onset).
- `move_onset`: first time the net wheel displacement since stimulus onset reaches 10 units.
  Every go trial crosses it before the response is registered; median 0.31 s on go trials.
- `engaged`: the miss rate (NoGo on stimulus-present trials) in a centred 11-trial window is
  below 0.5. 28 of 447 trials are disengaged, mostly one block at the end of the session.

## Model interface

Every model is a class with a size parameter (K, d or rank) as its first constructor argument
and these methods:

```python
class MyModel:
    def __init__(self, size): ...
    def fit(self, train_counts):          # trials x bins x ALL neurons, train trials only
        return self
    def infer(self, counts, neuron_mask):  # use ONLY counts[..., neuron_mask]
        return Z                           # trials x bins x latent_dim
    def forecast(self, counts):            # optional, for the forecasting metric:
        return F                           # bin t may use only bins before t
```
- HMM: `infer` returns posterior state probabilities (latent_dim = K); `forecast` returns the
  predicted state probabilities from previous bins.
- RR-VAR: `infer` projects the current bin and the previous p−1 bins (held-in neurons only)
  onto the learned rank-r subspace; `forecast` projects bins t−1 to t−p.

To add a model, put it in `hopscotch/` and register it in `hopscotch/registry.py`. RR-VAR is
registered as `rrvar_p1`, `rrvar_p2` and `rrvar_p3` (lag 1–3), each with rank as its parameter.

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
value within one standard error of the best (for RR-VAR, jointly over rank and lag). Models are
compared per held-out neuron with a Wilcoxon signed-rank test, at the CV-chosen size and at
matched size. A trial-averaged PSTH reference and a shuffled-latent control (should score ≤ 0)
are sanity checks.

**Next-bin forecasting, a secondary metric.** Each model's `forecast` features for bin t use only
earlier bins. The same Poisson readout maps them to all neurons' counts at bin t (fit on train
trials, scored on test trials, bits/spike). The first three bins are excluded for every model,
so all lag orders are scored on the same bins. PCA's baseline forecast is the previous bin's
latents (no dynamics).

**Choice decoding (RQ3).** On go trials whose movement starts at least 0.1 s after the stimulus,
each trial's latents are averaged from stimulus onset to its own movement onset and decoded with
5-fold cross-validated logistic regression (balanced accuracy, permutation test). The same
decoding from all neurons' square-root counts is a reference.

**Engagement (RQ3).** HMM state occupancy is compared between engaged and disengaged trials, on
all trials and on NoGo trials only (to separate engagement from movement). Results are
exploratory: there are few disengaged trials and they cluster at the end of the session.

## Results so far

The HMM results are still to be added.

**Held-out-neuron prediction** (test bits/spike, 32 held-out neurons per region):

| Model | Size | Visual cortex | Midbrain (126) |
|---|---|---|---|
| PCA, chosen by CV | d = 48 | 0.477 | 0.508 |
| PCA | d = 64 | 0.480 | 0.520 |
| RR-VAR, chosen by CV | rank 64 | 0.480 | 0.511 |
| PCA | d = 8 | 0.417 | 0.392 |
| RR-VAR | rank 8 | 0.403 | 0.371 |
| Poisson HMM | K = [ ] | [ ] | [ ] |

At matched rank, RR-VAR and PCA don't differ in either region (rank 64: p = 0.72 visual,
p = 0.12 midbrain; rank 8: p = 0.63 and 0.24). Shuffled-latent controls score below 0
(PCA −0.37, RR-VAR −0.38 in visual cortex).

**Next-bin forecasting** (test bits/spike, all 126 neurons):

| | Visual cortex | Midbrain (126) |
|---|---|---|
| RR-VAR vs. PCA, rank 64 | 0.287 vs. 0.265 | 0.380 vs. 0.369 |
| RR-VAR vs. PCA, rank 8 | 0.272 vs. 0.225 | 0.335 vs. 0.311 |

RR-VAR forecasts better on 79–113 of 126 neurons in each case (all p < 1e-4). The dynamics help
predict the next bin, but not neurons held out at the same time.

**Choice decoding before movement** (balanced accuracy, chance = 0.5):

| Latents | Visual cortex | Midbrain (126) |
|---|---|---|
| PCA, d = 8 | 0.555 | 0.669 |
| PCA, d = 64 | 0.608 | 0.736 |
| RR-VAR, rank 64 | 0.614 | 0.774 |
| All 126 neurons | 0.576 | 0.723 |

Midbrain carries much more choice information than visual cortex with every representation
(all midbrain p < 0.005).

**Dimensionality.** In visual cortex, PCA's score levels off after 8–16 dimensions; in midbrain
it keeps rising up to 64 (`results/comparison_*.png`). Rank 64 is at the edge of the shared grid
for RR-VAR too; `results_rrvar_extended/` tests ranks up to 88.

`results/engagement_pca8_s09_VIS_50ms.*` uses k-means stand-in states on PCA latents and only
checks the pipeline; it is not an HMM result.

## Limitations

- One session from one mouse.
- Rank 64 is selected at the edge of the shared grid and is not a strong reduction from 94
  held-in neurons, so matched results at rank 8 are reported too.
- The forecasting baseline for PCA has no dynamics; the informative forecasting comparison is
  HMM vs. RR-VAR.
- Choice decoding may partly reflect the stimulus (choice goes with the higher-contrast side) and
  small wheel movements before the detected onset.

## References

- Steinmetz, N.A., Zatka-Haas, P., Carandini, M. & Harris, K.D. (2019). Distributed coding of
  choice, action and engagement across the mouse brain. *Nature* 576, 266–273.
- Pei, F. et al. (2021). Neural Latents Benchmark '21. *NeurIPS Datasets and Benchmarks*.
- Rabiner, L.R. (1989). A tutorial on hidden Markov models. *Proceedings of the IEEE*.
- Jones, L.M. et al. (2007). Natural stimuli evoke dynamic sequences of states in sensory cortical
  ensembles. *PNAS*.
