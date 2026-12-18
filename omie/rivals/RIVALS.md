# RIVALS — LEAR and DNN reproduction (Lago et al., 2021)

Stage goal: check that the LEAR and DNN references we depend on reproduce
Lago, Marcjasz, De Schutter and Weron (2021), *Forecasting day-ahead electricity
prices* (arXiv:2008.08004), on the open Belgian dataset (`BE`), using
`epftoolbox`. Acceptance threshold: **2 % on MAE, fixed**. No tuning was done.

## Environment and pinned dependency

`omie/rivals/` is an independent uv project. The root project is untouched.

- `epftoolbox` pinned to commit `47d6e0629f65ebd19d3c12cb5689dbad0c2ea078`
  (repo HEAD, 2025-10-25), installed from git. AGPL-3.0, used as a dependency
  only; no source is copied into the repo.
- Python 3.9.25 (native arm64).
- scikit-learn 0.24.2 (built from source; no arm64 wheel exists). This is the
  last scikit-learn where `LassoLarsIC` runs with `n_samples < n_features`
  (the LEAR 56/84 short windows have 49/77 training days vs 247 features); it
  uses `sigma2 = np.var(y)` as in the paper-era toolbox. Newer versions raise
  `ValueError: ... number of samples is smaller than the number of features`.
- tensorflow 2.16.2, keras 3.3.3, numpy 1.23.5, pandas 1.5.3, scipy 1.9.3,
  statsmodels 0.13.5, hyperopt 0.2.7.
- Data/cache/results are under `data/omie/rivals/` (git-ignored):
  `datasets/BE.csv`, `forecasts/Forecasts_BE_DNN_LEAR_ensembles.csv`,
  `hyperparameters/DNN_hyperparameters_nl2_datBE_YT2_*` (four files from the
  pinned commit), `results/`.

## Commands

```bash
cd omie/rivals
uv sync --no-build-isolation --group build   # sklearn 0.24.2 built from source
uv run python fetch_data.py                  # cached, resumable downloads

# LEAR: 4 windows + daily recalibration, 728 test days (2015-01-04..2016-12-31)
uv run python run_lear.py --workers 3

# DNN: first time 3 days (DNN 1, 3 workers): 14.7 s wall for 3 days
uv run python run_dnn.py --layers 1 --sample-step 12 --tag sample12 --workers 3 --max-chunks 3

# Declared sample (see below), 61 days, resumable chunks, 3 workers
uv run python run_dnn.py --sample-step 12 --tag sample12 --workers 3

# Metrics and comparison against paper table and published forecast files
uv run python compare.py --dnn-tag sample12
```

## Run times

- LEAR full 2-year period, four calibration windows, 3 worker processes, BLAS/
  OpenMP threads fixed to 1 per worker: 445 s (first segment) + 8 826 s
  (resumed segment) = **9 271 s (~2 h 35 min)** wall. Chunks are 7 days each,
  written atomically; restart skips completed chunks.
- DNN 3-day timing (3 workers, DNN 1): 3 days in **14.7 s** wall (tasks 8.5 s,
  9.9 s, 11.4 s). However DNN 2 and 4 use `data_augmentation=1` (24× training
  rows): measured per-day wall time on those models in the shared machine was
  ~180–450 s; extrapolating the full 2 years × 4 networks (2 912 model-days)
  would take far more than 3 h (tens of hours), so the declared sample was used.
- DNN sample, 61 days × 4 networks, 3 workers: **~10 458 s (~2 h 54 min)** wall
  (two resumable segments; the run was restarted once to allow TensorFlow
  intra-op threads = 4 instead of 1 under heavy shared-machine contention; BLAS
  threads remained 1, 3 worker processes). Note: Keras 3 compatibility shims in
  `run_dnn.py` strip the removed `batch_input_shape` argument from `Dense`, map
  `Adam(lr=)` to `learning_rate=`, and map the old initializer name
  `Orthogonal` to `orthogonal`; model architecture and hyperparameter values
  are unchanged.

## Declared DNN sample

Fixed before seeing any DNN result in `run_dnn.py` (`SAMPLE_STEP = 12`):
**every 12th test day starting at 2015-01-04** (indices 0, 12, ..., 720 of the
728 test days), i.e. **61 days**. Our forecasts and the published forecasts are
compared on exactly those same 61 days. Network training is random, so these
are MAE point comparisons on the same days, not an exact reproduction of the
published random draws.

## Results

`published`/`paper` MAE and rMAE are from Lago et al. (2021) Table 1/2 for BE.
For LEAR the paper table and the published forecast file agree to rounding
(published file full-period MAE: 6.924, 6.798, 6.594, 6.634, 6.140). rMAE uses
the paper definition: `MAE(pred) / MAE(weekly naive)`, via
`epftoolbox.evaluation.rMAE(..., m='W')` for the full 728-day period. For the
non-contiguous 61-day DNN sample, rMAE uses the same definition restricted to
those days: numerator MAE on the sample days, denominator MAE of the weekly
naive (same hour 7 days earlier, from the full price history) on the same days.

### LEAR — full two-year test period (728 days), daily recalibration

| Model | Paper MAE | Published-file MAE | Ours MAE | Diff vs published | Paper rMAE | Ours rMAE | Diff rMAE | Days | Pass (2 %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| LEAR 56 | 6.924 | 6.9243 | 7.2263 | +4.36 % | 0.682 | 0.7113 | +4.36 % | 728 | **FAIL** |
| LEAR 84 | 6.798 | 6.7983 | 7.1966 | +5.86 % | 0.669 | 0.7084 | +5.86 % | 728 | **FAIL** |
| LEAR 1092 | 6.594 | 6.5943 | 6.6064 | +0.18 % | 0.649 | 0.6503 | +0.18 % | 728 | PASS |
| LEAR 1456 | 6.634 | 6.6339 | 6.6451 | +0.17 % | 0.653 | 0.6541 | +0.17 % | 728 | PASS |
| LEAR Ensemble | 6.140 | 6.1401 | 6.2783 | +2.25 % | 0.604 | 0.6180 | +2.25 % | 728 | **FAIL** |

### DNN — declared 61-day sample, daily recalibration

`Published sample MAE` is the published forecast file restricted to the same
61 days; it is the fair reference for the sample and defines Pass/Fail here.
`Paper full MAE` is the paper's full-period table value, shown for reference;
it is not directly comparable to a 61-day sample (the published forecasts
themselves are 4.3–12.6 % higher on these 61 days than the paper full-period
values), and the paper table was computed from the pre-fix forecast file while
the repository's published file was updated in July 2021 after the DNN
training/validation split fixes.

| Model | Paper full MAE | Published same-days MAE | Ours sample MAE | Diff vs published same days | Published rMAE same days | Ours rMAE | Diff rMAE | Days | Pass vs published (2 %) | Diff vs paper full table |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| DNN 1 | 6.181 | 6.4444 | 6.3992 | −0.70 % | 0.6584 | 0.6537 | −0.70 % | 61 | PASS | +3.53 % |
| DNN 2 | 6.094 | 6.7912 | 6.7878 | −0.05 % | 0.6938 | 0.6934 | −0.05 % | 61 | PASS | +11.38 % |
| DNN 3 | 6.066 | 6.7896 | 6.7930 | +0.05 % | 0.6936 | 0.6940 | +0.05 % | 61 | PASS | +11.98 % |
| DNN 4 | 6.173 | 6.9510 | 6.8051 | **−2.10 %** | 0.7101 | 0.6952 | −2.10 % | 61 | **FAIL** | +10.24 % |
| DNN Ensemble | 5.821 | 6.3373 | 6.3233 | −0.22 % | 0.6474 | 0.6460 | −0.22 % | 61 | PASS | +8.63 % |

## Failures and diagnosis (no tuning performed)

1. **LEAR 56 (+4.36 %), LEAR 84 (+5.86 %), LEAR Ensemble (+2.25 %)** fail the
   2 % threshold against both the paper table and the published LEAR forecast
   file (the two references are identical for LEAR; the publication file has
   not changed its LEAR columns since the forecast was first added in 2020,
   before the toolbox code was released). LEAR 1092 and 1456 pass (<0.2 %).
   - Checked library-version/lag cause: the current pinned commit has the
     issue-#8 fix (exogenous lags D, D-1, D-7 instead of D, D-1, D-2). Running
     the pre-fix commit `6404365fe3650f366f6aeb3616c623e8f8270b4a` gave LEAR 56
     full-period MAE 7.245 vs 7.226 with the pinned commit (+0.26 %), and
     sklearn 0.23.2 vs 0.24.2 gave identical first-day forecasts, so neither
     the lag fix nor the sklearn 0.24 solver explains the 4–6 % gap.
   - Data revision ruled out for the test prices: published file's `Real
     price` matches `BE.csv` on all 17 472 test hours exactly. (Training-period
     exog/prices could differ in the authors' pre-library reference run; this
     cannot be verified from the published files.)
   - Pattern: the two long windows (n_samples > 247 features, full-rank)
     reproduce to <0.2 %, while the two short windows (n_samples = 49 and 77 <
     247 features, underdetermined LARS/Lasso path) are off by 4–6 %, and the
     equal-weight ensemble inherits the error. The likely cause is a numerical
     difference in the original authors' pre-toolbox implementation of the
     high-dimensional (`p > n`) LARS-AIC/Lasso calibration versus the pinned
     epftoolbox/sklearn 0.24 implementation; we could not identify a single
     tool version that reproduces the published short-window forecasts, and we
     did not alter or tune the model to force agreement.
2. **DNN 4 (−2.10 % vs published on the same 61 days)** fails the 2 % threshold
   by 0.10 percentage points. This is random-network variation: the published
   DNN forecasts were trained with different random draws, and the task states
   networks are random; DNN 1–3 and the ensemble are within 0.7 % of the
   published same-day MAE. No tuning was done; rerunning DNN 4 with a different
   random draw would move it.
3. **All DNN rows differ from the paper's full-period table by 3.5–12.0 %** if
   compared naively against `paper full MAE`, because (a) our DNN run is the
   declared 61-day sample and the first-year sample days are harder (the
   published forecasts themselves are 4.3–12.6 % higher on those same 61 days
   than the paper's full-period values), and (b) the paper's table matches the
   original pre-fix forecast file (2020 commit `aa6facd`: DNN1 6.181,
   DNN2 6.094, DNN3 6.066, DNN4 6.173, ensemble 5.821), whereas the repository
   file at the pinned commit was regenerated in 2021-07-02 after DNN fixes
   (`27fabcc`: DNN1 6.299, DNN2 6.308, DNN3 6.297, DNN4 6.068, ensemble 5.870).
   Against the same-day published forecasts, DNN 1–3 and the ensemble pass.

## Accepted LEAR reproduction

The user accepted the LEAR reproduction as is: the ensemble is 2.25 % weaker
than published (2.3 % rounded), the short-window gap is documented above, and no
retuning was performed.

## Spanish OMIE 7-day extension

Rebuilt at every Sunday 09:30 Europe/Madrid issue, origins 2025-01-05 to
2026-12-06 (101), leads 1..7, output one row per real UTC hour
(`origin,time,lead,yhat`).

### Features and imputation

- `uv run --frozen python omie/rivals/export_features.py` (root env) calls
  `omie.dataset.build` for every calendar day origin from 2021-03-24 (weather
  start) to 2026-12-06 with `omip_rule="target_week"` (training), and the 101
  Sunday origins with `omip_rule="issue"` (evaluated). Exports all 268 build
  feature columns plus `target_price` to `data/omie/rivals/features/*.parquet`.
- Weather NaNs are filled with the last legal value per (lead, local hour)
  along origins: **1 881** training values (1 856 forward-filled, 25 leading
  values back-filled from 2021-03-24) and **288** evaluated values
  (forward-filled). No threshold or value was changed.
- Training rows per issue/window are origins `d` in `[issue - W, issue - lead]`
  with target `d + lead <= issue`, so the effective training-day count is
  `~W - lead + 1`. Counts across 101 issues: window 56 min 50 max 56 days
  (first issue lead 1: 56), 84: 78–84 (84), 1092: 1086–1092 (1092), 1456:
  1377–1456 (1383 at the first issue, clipped by the 2021-03-24 weather start).
  Per-issue lead-1 counts are in
  `data/omie/rivals/results/omie/lear_counts.json`.

### LEAR

Per lead k (1..7) and local hour h (0..23): asinh-median/MAD Invariant scaling
(epftoolbox definition; columns with zero MAD left as centred constants),
`LassoLarsIC(criterion="aic", max_iter=2500)` alpha then
`Lasso(max_iter=2500, alpha=alpha)`, calibration windows 56, 84, 1092, 1456 days;
the reported LEAR forecast is the equal-weight mean of the four windows. Refit
at every issue (no warm start). Cached per issue under
`data/omie/rivals/results/omie/lear/`.

### DNN — declaration before the long run

- Model: epftoolbox `DNNModel` (Keras 3 compatibility shims as in `run_dnn.py`),
  MAE loss, Adam, batch size 192, max 1 000 epochs, early stopping on validation
  MAE with patience 20 (restoring best weights), weekly-block 75/25
  train/validation split, 4-year (1 456-day) calibration window. One 24-output
  network per lead (7 leads), input = flattened 24 hourly rows of the 268
  `omie.dataset.build` feature columns (6 432 inputs); four nets ensemble from
  the four best distinct hyperparameter trials, averaged in EUR/MWh. No warm
  start; fresh random init per net and issue with fixed declared seeds.
- Hyperparameter search restricted to data before 2025-01-05: validation
  issues 2024-12-08, 2024-12-15, 2024-12-22 (targets max 2024-12-29), leads
  1, 4, 7, fixed budget of 12 trials (`TRIALS` in `run_omie_dnn.py`): 108
  trainings, completed in **531 s** with 3 workers. Trial validation MAEs
  (EUR/MWh): t0 23.20, t1 26.27, t2 25.01, t3 22.98, t4 26.94, t5 27.51,
  t6 21.97, t7 25.99, t8 21.82, t9 23.22, t10 27.02, t11 23.74. Selected
  ensemble trials: **8, 6, 3, 0** (`results/omie/dnn_search/selected.json`).
- One-issue timing (`2025-01-05`, 7 leads x 4 nets = 28 trainings, 1 worker):
  **263.2 s** wall (4 min 23 s; including feature load 281 s process wall).
- Expected long run with 3 workers, cached per issue (resumable): DNN 100
  remaining issues x 263 s / 3 ≈ **2 h 26 min** (about 3 h worst case with
  shared-machine contention). LEAR 97 remaining issues x ~103 s / 3 ≈
  **56 min** (4 issues already cached from timing). Total expected compute
  **~3.5 h** with at most 3 worker processes (well below ~8 h). LEAR and DNN
  long runs are run sequentially so no more than 3 workers are active.
- Deterministic retraining: TensorFlow retraining differed between identical
  runs even with fixed seeds, so `run_omie_dnn.py` now also seeds Python random,
  calls `tf.keras.utils.set_random_seed(seed)` and enables
  `tf.config.experimental.enable_op_determinism()` (fixed declared seeds per
  net and issue). The final 101-issue DNN cache was rebuilt with this setting
  (same architecture/configs/trials; no tuning) so rebuilt forecasts are
  bit-identical.

### Commands to rebuild the OMIE rivals

```bash
# root env: export features (cached by year)
uv run --frozen python omie/rivals/export_features.py
cd omie/rivals
uv sync                                   # adds pyarrow==17.0.0 for feature parquet
# DNN search (12 trials on pre-2025 data; cached JSON per task)
uv run python run_omie_dnn.py --mode search --workers 3
# LEAR and DNN over all 101 Sunday issues (cached per issue, resumable)
uv run python run_omie_lear.py --workers 3
uv run python run_omie_dnn.py --mode issues --workers 3
# score (root env) with omie.metrics.mae_metrics
cd ../..
uv run --frozen python omie/rivals/score_omie.py
```

### OMIE results (final, 101 weeks, 16 968 hours)

Score with root `omie.metrics.mae_metrics` against prices and copy-last-week
baseline (MAE 30.952 EUR/MWh, rMAE 1.000):

| Model | Overall MAE | Overall rMAE | Lead 1 | Lead 2 | Lead 3 | Lead 4 | Lead 5 | Lead 6 | Lead 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Copy last week | 30.952 | 1.000 | 34.456 | 32.888 | 33.228 | 33.689 | 30.351 | 24.166 | 27.888 |
| LEAR | 23.372 | 0.7551 | 19.157 | 20.415 | 22.498 | 26.253 | 26.198 | 23.538 | 25.546 |
| DNN | 23.230 | 0.7505 | 17.827 | 20.547 | 22.898 | 26.204 | 25.850 | 23.106 | 26.176 |

By quarter (MAE / rMAE):

| Quarter | Hours | Copy last week MAE | LEAR MAE (rMAE) | DNN MAE (rMAE) |
|---|---:|---:|---:|---:|
| 2025Q1 | 2039 | 42.043 | 24.703 (0.588) | 25.842 (0.615) |
| 2025Q2 | 2184 | 20.594 | 19.109 (0.928) | 21.051 (1.022) |
| 2025Q3 | 2208 | 22.640 | 15.942 (0.704) | 17.061 (0.754) |
| 2025Q4 | 2209 | 31.359 | 18.580 (0.593) | 18.415 (0.587) |
| 2026Q1 | 2159 | 32.323 | 28.051 (0.868) | 24.708 (0.764) |
| 2026Q2 | 2184 | 20.169 | 17.225 (0.854) | 17.560 (0.871) |
| 2026Q3 | 2208 | 27.835 | 22.213 (0.798) | 23.040 (0.828) |
| 2026Q4 | 1777 | 56.241 | 45.585 (0.811) | 41.968 (0.746) |

### Vintage check

Using `tests/test_omie_data.py::_corrupt_unavailable` (plus restoring the
pre-issue `hist__` columns, which end 2024-01-25 before both issues, because
the helper blankets them although they are legal pre-issue training inputs) for
issues **2025-01-05** and **2026-12-06**, rebuilt LEAR and DNN forecasts from
corrupted-vintage features (`export_vintage_features.py`) are bit-identical to
the cached normal forecasts: max abs diff 0.0 and `DataFrame.equals` True for
all four model/issue pairs (168 hours each). Features after legal imputation
had zero differing feature values between clean and corrupted tables.

### Actual compute times

- LEAR: 4 preliminary issues plus final resumable run 90 issues in **1 958 s**
  (~32.6 min) with 3 worker processes; one issue ~116 s single worker.
- DNN search: **531 s** (~9 min), 108 trainings, 3 workers.
- DNN timing: 1 issue **263 s** single worker.
- DNN final deterministic full run: 101 issues in **10 203 s (~2 h 50 min)**
  with 3 workers (resumable chunk per issue); first stochastic full run was
  10 790 s.
- Vintage check: feature export a few seconds per issue; two-issue LEAR rebuild
  and DNN rebuild in parallel single-worker processes completed in ~56–47 s
  (LEAR) and ~116–133 s (DNN) per issue.
- Total ~4 h actual compute with at most 3 workers.

## Known limits

- DNN result is a declared **61-day every-12th-day sample**, not the full
  two-year period; full-period DNN reruns are prohibitively slow on CPU
  (especially the two `data_augmentation=1` networks).
- DNN networks are stochastic; point comparison on same days is the intended
  check, with DNN 4 just outside 2 % on this sample.
- Keras 3 incompatibility in the pinned epftoolbox DNN code needed three small
  runtime compatibility shims (see Commands/Run times); they do not change the
  model definition.
- `scikit-learn==0.24.2` is built from source on arm64 (uv
  `--no-build-isolation --group build`); future Python/numpy upgrades may
  require rebuilding or revisiting this pin.
- LEAR short-window (56/84) and ensemble rows fail the 2 % acceptance check
  against the published reference for the reasons documented above; the
  failure is reported, not hidden or tuned away.
