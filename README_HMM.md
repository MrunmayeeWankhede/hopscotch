# Poisson HMM (Person B)

## Files

- `hopscotch/hmm.py`: `PoissonHMM(K, stickiness=0)` with `fit(counts)`, `infer(counts, neuron_mask)`,
  `forecast(counts)`, `log_likelihood(counts)`. Raw integer counts (no square root).
- `hopscotch/registry.py`: one change, registers `hmm` with `HMM_STATES = [2, 3, 4, 6, 8, 10, 12, 16, 20, 24]`.
  Nothing else in the registry is touched.
- `test_hmm.py`: 11 unit tests (`python -m unittest -v test_hmm`).
- `run_hmm.py`: simulation recovery check, first-pass CV over K <= 24, test scores, state plots.
- `run_hmm_kgrid.py`: extends the K grid (32, 40, 48, 64) on the same CV folds; final K choice.
- `run_hmm_sticky.py`: final test scores at the chosen K (s = 0) and the stickiness sensitivity check.
- `run_hmm_forecast_compare.py`: next-bin forecasting, HMM vs RR-VAR vs PCA persistence, per-neuron Wilcoxon.
- `run_sim_identification.py`: can the metrics tell discrete from continuous simulated data?
- `results_hmm/`: outputs of all of the above; `results_hmm/team/`: the shared scripts run with the HMM.

No shared file other than the one registry line is changed, and nothing in `results/` is overwritten.

## Model

Hidden state z_t in {0..K-1}, Markov chain within each trial (`P(z_t=j | z_{t-1}=i) = A_ij`, initial
`pi`); given the state, each neuron is Poisson with a state-specific expected count per bin. Fit by EM
(Baum-Welch) with a scaled forward-backward pass, k-means initialisation and 3 restarts (best training
likelihood kept). States are sorted by total firing rate after fitting.

- `infer(counts, mask)`: posterior state probabilities (trials x bins x K) using held-in neurons only;
  masked neurons are dropped from the emission term, which is the exact posterior given the visible neurons.
- `forecast(counts)`: row t is `P(z_t | bins < t)` = filtered probabilities at t-1 times A; row 0 is `pi`.
- `stickiness` s: every M-step sets `A <- (A + s I) / (1 + s)`, so states last (1 + s) times longer than
  plain EM would make them. Relative, so the same s means the same thing for any K or region.

Validation: forward-backward matches brute-force enumeration exactly; training log-likelihood never
decreases; on `sim_hmm.npz` (4 states) the HMM recovers 99.8% of test-trial states, rates (r = 0.999)
and the transition matrix (max error 0.006), and held-out likelihood peaks at the true K = 4.

## Choosing K

K is chosen by **held-out log-likelihood** (5-fold CV over train trials, best mean), as in the plan.
Co-smoothing CV is computed on the same fits and peaks at the same K in visual cortex.

| | K | Note |
|---|---|---|
| Visual cortex | **48** | likelihood peaks at 48, slightly lower at 64 |
| Midbrain (126) | **64** | still rising at 64; capped at 64 to match RR-VAR's maximum rank |

Neither region levels off at a small K. On simulated data, held-out likelihood stops at the true K for
discrete data but keeps rising for continuous data; the real data look like the continuous case.

## Reproduce

```
python -m unittest -v test_hmm
python run_hmm.py                     # sim check + first-pass CV (K <= 24) + plots
python run_hmm_kgrid.py data/processed/s09_VIS_50ms.npz --states 32 40 48 64
python run_hmm_kgrid.py data/processed/s09_MB_50ms_n126.npz --states 32 40 48 64
python run_hmm_sticky.py data/processed/s09_VIS_50ms.npz --K 48
python run_hmm_sticky.py data/processed/s09_MB_50ms_n126.npz --K 64
python run_hmm_forecast_compare.py data/processed/s09_VIS_50ms.npz --hmm 48 --rrvar rrvar_p2
python run_hmm_forecast_compare.py data/processed/s09_MB_50ms_n126.npz --hmm 64 --rrvar rrvar_p1
python run_sim_identification.py
```

Shared scripts (outputs in `results_hmm/team/`; repeat with `s09_MB_50ms_n126.npz`, `hmm=64`, `rrvar_p1`, `--param 64`):

```
python run_comparison.py data/processed/s09_VIS_50ms.npz --models pca --fixed hmm=48 --fixed rrvar_p2=64 \
    --fixed pca=64 --fixed hmm=8 --fixed rrvar_p2=8 --fixed pca=8 --out-dir results_hmm/team
python run_choice_decoding.py data/processed/s09_VIS_50ms.npz --model hmm --param 48 --out-dir results_hmm/team
python run_engagement.py data/processed/s09_VIS_50ms.npz --model hmm --param 8 --out-dir results_hmm/team
```

## Which outputs are final

- **Final**: `results_hmm/<dataset>/cv.json` and `cv_full.png` (all K), `sticky.json` (row s = 0 is the
  final model), `results_hmm/team/*`, `sim_identification.*`, `sim_recovery.png`.
- **First pass, K chosen by co-smoothing over K <= 24 (24 visual / 20 midbrain)**: `metrics.json`,
  `states.png`, `example_trials.png`, `cv.png` in each dataset folder. Kept for the state plots, which are
  unreadable at K = 48/64.

## Results (test trials)

Held-out-neuron prediction (bits/spike, 32 held-out neurons):

| Model | Visual cortex | Midbrain (126) |
|---|---|---|
| Poisson HMM, K = 48 / 64 | 0.578 | 0.479 |
| Poisson HMM, K = 8 | 0.462 | 0.362 |

Visual cortex: HMM-48 beats RR-VAR-64 (21/32 neurons, p = 0.008) and PCA-64 (p = 0.002). Midbrain: no
significant difference from RR-VAR-64 or PCA-64 (p > 0.9). At size 8, no differences in either region.
Caution: on continuous simulated data (`sim_lds`), a CV-chosen 20-state HMM also wins this metric, so a
win here does not show discreteness.

Next-bin forecasting (bits/spike, all 126 neurons):

| | Visual cortex | Midbrain (126) |
|---|---|---|
| HMM vs RR-VAR, main sizes | 0.284 vs 0.287 (p = 0.38) | 0.370 vs 0.380 (p = 0.72) |
| HMM vs RR-VAR, size 8 | 0.201 vs 0.272 (p < 1e-15) | 0.285 vs 0.335 (p < 1e-9) |

Stickiness (K fixed; change from s = 0 when states are forced to last ~4x longer, s = 3): visual cortex
co-smoothing -0.049, midbrain -0.001 (median state duration 548 ms and 855 ms). Per spike, held-out
likelihood loss at s = 9 is 0.040 in visual cortex vs 0.011 in midbrain. Midbrain tolerates long states;
visual cortex does not.

Choice before movement (balanced accuracy): HMM-48 0.563 (p = 0.045) visual, HMM-64 0.612 (p = 0.01)
midbrain; lower than RR-VAR-64 (0.614 / 0.774).

Engagement, decoded from state occupancy (balanced accuracy, all trials / NoGo only): midbrain K = 8
0.88 / 0.91 (p = 0.005; one state fills 50% of disengaged vs 2% of engaged trials), visual cortex K = 8
0.64 / 0.58. 21 of 28 disengaged trials are the final block of the session, so this may partly reflect
time in session; a control is pending.

## Limitations

- One session; one test split; one fit per stickiness level (no error bars there).
- Midbrain K is capped at the edge of the grid.
- Large-K HMMs can imitate continuous dynamics (see `run_sim_identification.py`).
