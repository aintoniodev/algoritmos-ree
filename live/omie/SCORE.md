# OMIE live score — no concluyente (1 semanas < 12)

Generated: 2027-01-02 14:00 CET

Scored weeks: **1**; origins: 2026-12-20. Threshold for a conclusive heading: 12 weeks.

## Hourly MAE and rMAE (vs copying 7 days before)

| model | MAE EUR/MWh | rMAE |
|---|---|---|
| combo | 32.70 | 0.538 |
| lear | 37.85 | 0.622 |
| dnn | 39.11 | 0.643 |
| ours | 31.43 | 0.517 |
| naive (copy 7d) | 60.80 | 1.000 |

### MAE by lead

| lead | combo | lear | dnn | ours | hours |
|---|---|---|---|---|---|
| 1 | 56.25 | 51.59 | 65.82 | 52.16 | 24 |
| 2 | 24.54 | 17.72 | 36.00 | 22.63 | 24 |
| 3 | 20.01 | 22.90 | 19.07 | 21.10 | 24 |
| 4 | 16.15 | 22.19 | 15.65 | 17.99 | 24 |
| 5 | 31.39 | 50.90 | 36.12 | 29.00 | 24 |
| 6 | 18.85 | 21.69 | 32.87 | 18.21 | 24 |
| 7 | 61.74 | 77.93 | 68.23 | 58.90 | 24 |

## Weekly Diebold-Mariano

Pending: fewer than 2 scored weeks.

## Weekly mean against OMIP futures (raw and corrected)

| version | model | weeks | MAE | OMIP MAE | diff | p |
|---|---|---|---|---|---|---|
| raw | combo | 1 | 4.78 | 14.20 | -9.42 | nan |
| raw | lear | 1 | 14.54 | 14.20 | 0.34 | nan |
| raw | dnn | 1 | 5.84 | 14.20 | -8.36 | nan |
| raw | ours | 1 | 4.78 | 14.20 | -9.42 | nan |
| corrected | combo | 1 | 4.78 | 13.72 | -8.95 | nan |
| corrected | lear | 1 | 14.54 | 13.72 | 0.81 | nan |
| corrected | dnn | 1 | 5.84 | 13.72 | -7.89 | nan |
| corrected | ours | 1 | 4.78 | 13.72 | -8.95 | nan |
| corrected_rolling26 | combo | 1 | 4.78 | 11.42 | -6.64 | nan |
| corrected_rolling26 | lear | 1 | 14.54 | 11.42 | 3.12 | nan |
| corrected_rolling26 | dnn | 1 | 5.84 | 11.42 | -5.58 | nan |
| corrected_rolling26 | ours | 1 | 4.78 | 11.42 | -6.64 | nan |

## Monday-Friday capture

| measure | capture/diff | CI lo | CI hi | weeks |
|---|---|---|---|---|
| combo capture | -0.642 | -0.642 | -0.642 | 1 |
| combo vs copy_last_week (diff) | -1.642 | -1.642 | -1.642 | 1 |
| baseline copy_last_week capture | 1.000 | 1.000 | 1.000 | 1 |

## 80 % band coverage (combo)

| lead | coverage | mean width | hours |
|---|---|---|---|
| overall | 0.690 | 83.75 | 168 |
| 1 | 0.125 | 57.81 | 24 |
| 2 | 0.958 | 87.19 | 24 |
| 3 | 1.000 | 96.13 | 24 |
| 4 | 0.958 | 93.52 | 24 |
| 5 | 0.750 | 87.94 | 24 |
| 6 | 0.958 | 71.99 | 24 |
| 7 | 0.083 | 91.70 | 24 |

## Relative economic value (día barato, Mon-Fri)

| weeks | days | Brier | C/L where V>0 |
|---|---|---|---|
| 1 | 5 | 0.4829 | None |

## Meta (PREREG-precio.md)

| condition | value | threshold | pass |
|---|---|---|---|
| mae_vs_better_of_lear_dnn | 32.70 | 34.06082012868512 | no |
| weekly_mean_beats_omip_raw_and_corrected | raw_diff -9.42, corrected_diff -8.95 | negative in both raw and corrected | yes |
| capture_mon_fri | -0.64 | 0.4 | no |

Meta: **no concluyente**.


## Retador v2 (PREREG-precio-v2.md)

Semanas puntuadas con v2: 1; sin v2: 0

| condition | value | threshold | pass |
|---|---|---|---|
| mae_vs_better_of_lear_dnn | 34.87 | 34.06082012868512 | no |
| weekly_mean_beats_omip_raw_and_corrected | raw_diff -9.42, corrected_diff -8.95 | negative in both raw and corrected | yes |
| capture_mon_fri | 0.79 | 0.4 | yes |

Meta v2: **no concluyente**.


Pending (prices not complete yet): 2026-12-27.
