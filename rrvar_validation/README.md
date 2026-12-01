# Person C: reduced-rank vector autoregression (RR-VAR)

This is the Nov 22 milestone for the RR-VAR version of the Hopscotch project, with an independent data loader. The synthetic experiments and unit tests have been executed. **No real-data results are included**: the execution environment could not download the public OSF archives. The real-data path is implemented, and the documented archive layout has been tested with mock data, but it still needs to be run with an actual archive. All files under `results/simulation` and `results/smoke` are explicitly synthetic.

## Run

Python 3.10+ with the following dependencies. Tested here with Python 3.13, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, and matplotlib 3.10.8. No GPU or specialized state-space library is required.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_rrvar
python run.py simulation
python run.py smoke
python run.py real
```

The last command downloads **one** official Neuromatch Steinmetz archive into `data/`, chooses a session containing the most visual-cortex units in that archive (based on anatomical labels only), and fits RR-VAR to real spike counts. It does not pool different sessions or units. Internet access is needed only to download the archive. Explicit download commands always download the named archive; use --data with local files to run offline. The default analysis settings are provisional until A specifies the shared conventions: 50 ms bins, stimulus-aligned window −500 to +500 ms, visual cortex (`VIS*`), mean training firing rate at least 1 Hz, fixed seed 712, 80/20 trial split, 3-fold CV on training trials, rank grid 1/2/3/5/8/12, lag grid 1/2/3 and 20% held-out neurons. The relative ridge penalty defaults to 0.01; `--ridge 0` uses unpenalized reduced-rank least squares. Decoder regularization is 0.01; agree on it with A before comparing models.

You can also download the official archive manually and run offline:

- [steinmetz_part0.npz](https://osf.io/agvxh/download)
- [steinmetz_part1.npz](https://osf.io/uv3mw/download)
- [steinmetz_part2.npz](https://osf.io/ehmw2/download)

```bash
python run.py real --data path/to/steinmetz_part0.npz --out results/real
# To select across all 39 sessions (downloads three archives):
python run.py real --part 0 1 2
# To align with A, supply their session and agreed bins/window:
python run.py real --data path/to/steinmetz_part0.npz --session MOUSE_DATE --region VISp --bin-ms 20 --start-ms -500 --end-ms 500
# Or use A's preprocessed count array and split:
python run.py real --shared path/to/prepared.npz
```

Use `python run.py real --help` for other options. The `MOUSE_DATE` example is a placeholder for the exact `mouse_name_date_exp` identifier. `--region visual` selects all VIS-prefixed labels, `motor` selects MOp/MOs, `midbrain` selects a predefined set of midbrain labels, and other region names select exact labels. Confirm the region grouping with A. Only load trusted NMA archives (`dat` is stored using pickle).

## Model and evaluation

For N neurons, lag p, and rank r, the response is the next square-root count vector. Each design row concatenates the p preceding vectors in reverse chronological order. Using the row-vector convention:

    Y = X B + c + E,   B shape = (p*N,N),   rank(B) <= r.

Fit the unrestricted centered (optionally ridge-regularized) regression, then project its coefficient matrix onto the top r right singular directions of the fitted response (using the augmented least-squares formulation for ridge). This is the reduced-rank regression solution, not a naive SVD truncation of the unrestricted coefficient matrix. Factor `B = W V.T`, with predictive features `(X - mean_X) W` and response offset `mean_Y`. All lag construction is within trials. Model selection uses validation MSE in square-root-count space on the same target time bins for every candidate. After selection, fit on all training trials and evaluate only on held-out trials.

- **Temporal prediction:** each feature row for target bin t uses activity strictly before t. An independent Poisson log-link decoder, fitted on training features and raw target counts, produces expected counts for each neuron. Report bits per spike against the training mean-count baseline. The forecast also has an auxiliary square-root-scale MSE score and raw persistence reference; the latter is not A's PCA persistence baseline.
- **Masked-neuron prediction:** mask the same units in training and test inputs. Construct the predictive representation from current and past held-in activity, replacing hidden inputs with their training means (zero in centered coordinates). Fit a separate Poisson decoder from this representation to the same-time held-out counts on training trials. It is a readout of the learned predictive subspace, not an intrinsic RR-VAR observation model. Hidden test values never enter features.
- **Stability:** report spectral radius of the VAR companion matrix. A radius below one is stable; the model does not silently rescale unstable coefficients. Nonzero eigenvalues can be obtained using the common output subspace. Plot them relative to the unit circle.
- Unit filtering, fitting, normalization, and decoder baselines all use training trials only. During inner model selection, firing-rate filtering is recomputed within each training fold.

## Results actually obtained

`results/simulation/metrics.json` records the known stable rank-3 VAR(2) experiment (160 trials, 100 bins, 20 variables). The trial-based CV selected rank 3 and lag 2. True and fitted spectral radii were 0.81785 and 0.82265. Maximum output-subspace principal angle was 2.35 degrees; maximum input-subspace angle was 4.00 degrees. Test MSE was 0.06221, versus 0.12557 for raw persistence and 0.06217 for the oracle generating model. This validates the fitting and forecast pipeline under the assumed model. It does not establish a result about mouse data or HMM superiority.

`results/smoke/metrics.json` is a separate synthetic Poisson-count smoke test that exercises the same fitting, trial CV, temporal scoring, same-time masking and Poisson readouts used in real mode. Both scores are finite, and causal/hidden-input invariance checks passed. These numbers are software-validation results, not experimental results.

## Files for A / group integration

When real mode runs, the output directory contains:

- `metrics.json`, `cv.csv`, `cv.png`, `forecast.png`, `eigenvalues.png`: numerical and visual results.
- `model.npz`: fitted coefficient, intercept, basis, feature weights, lag and rank.
- `poisson_decoders.npz`: separate decoder parameters for forecasting and masked prediction.
- `prepared.npz`: regional raw counts (trials × bins × units), original unit indices and behavior metadata if present, bin width, trial indices and visible mask in the original regional neuron dimension. This is a portable common-data input for A and B. Reuse exactly the same retained units and target times for cross-model scoring.
- `evaluation_arrays.npz`: filtered counts, original-region keep mask, visible mask in the retained neuron dimension, trial split, target bin indices, forecast and same-time feature arrays for all trials, test targets/rates, training baselines and square-root forecasts. A can fit their own separate per-model Poisson readouts with `forecast_features[train_ids]` / `same_time_features[train_ids]`, or score the supplied rates. The features align with `counts[:, target_bin_indices]`; same-time hidden targets use the complement of `visible_mask`. Test targets are for evaluation only.

By agreement, share the actual session ID, region labels, bin width, time window, retained units, train/test trials, neuron mask, target bins, and decoder/scoring settings. `--shared` expects `counts` with shape `(trials, time, neurons)` and optionally `bin_ms`, `train_ids`, `test_ids`, `visible_mask`; mask length must match the input neuron dimension. If A already filtered neurons, match their setting via `--min-rate 0`. No A or B model code is required to run this folder independently.

## Next milestone

Run `real` with a trusted downloaded archive or A's shared data. Then the Nov 23–25 work can add left/right trajectory plots, choice decoding with a pre-movement cutoff, detailed timescales/oscillatory analyses, and the comparison with HMM. Do not infer movement onset from registered response time alone; the original data have separate movement timing. Region-wide and HMM-vs-RR-VAR comparisons are group work, not generated by this milestone.

## Sources

- Steinmetz, N. A., Zatka-Haas, P., Carandini, M. & Harris, K. D. (2019). Distributed coding of choice, action and engagement across the mouse brain. *Nature*, 576, 266–273. https://doi.org/10.1038/s41586-019-1787-x
- Neuromatch Academy, *Loading of Steinmetz data* (documented fields, 10 ms binning, and official archive URLs): https://colab.research.google.com/github/NeuromatchAcademy/course-content/blob/main/projects/neurons/load_steinmetz_decisions.ipynb
- Reduced-rank regression formulation and closed-form solution: https://pmc.ncbi.nlm.nih.gov/articles/PMC6101205/
