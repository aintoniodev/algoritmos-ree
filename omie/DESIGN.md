# omie: shared contract

Goal: hourly price of the Spanish day-ahead market (OMIE), 7 days ahead, against LEAR, DNN and OMIP futures.

## Time
- Issue: Sunday 09:30 Europe/Madrid, before that day's auction, for the next Monday to Sunday.
- Origin `o` is the issue day. Prices known at issue: every hour up to the end of local day `o` (auctioned on `o`-1).
- Lead `k` = 1..7, target day `o`+k. Evaluated origins are Sundays. Training may use every calendar day as an origin.
- Storage is UTC, hour-beginning, tz-aware. Days are local days, so 23 and 25 hour days exist.
- The price of an hour is the mean of its four quarter hours from delivery day 2025-10-01 on.
- Evaluation weeks: Mondays 2025-01-06 to 2026-12-07 (last target day 2026-12-13).

## Vintage (an input may be used only as it existed at issue)
- Weather: archived forecasts only, Open-Meteo Previous Runs. For lead k use `_previous_day{k+1}`: with n = k the
  late hours of the day would come from a run started after the issue. For k = 7 that needs n = 8, which does not
  exist: use the values of lead 6 (same hours, previous day) and set the flag `wx_persisted` to 1.
- Before the Previous Runs archive starts, TRAINING rows may use the Historical Forecast API (short-lead forecasts,
  flag `wx_short_lead` = 1). Never for a row whose target is an evaluated week. Never reanalysis or observations.
- OMIP: last settlement published on a session strictly before the issue day.
- ESIOS 460 has no vintages: not in the backtest.

## Files (data/ is git-ignored)
- `data/omie/prices.parquet`: UTC index `time`, column `price` (EUR/MWh, Spain).
- `data/omie/weather.parquet`: long or wide by lead, owned by omie/data.py.
- `data/omie/omip.parquet`: index Monday (date), columns `settle`, `session`, `volume`.
- `data/omie/curves/YYYY-MM.parquet`: reduced curves, owned by omie/curves.py.
- `data/omie/forecasts/<model>.parquet`: columns `origin` (date), `time` (UTC), `lead` (int), `yhat`; optional `lo`,
  `hi` (80 % band). One row per real hour. Every model writes exactly this.

## Ownership
| Files | Owner |
|---|---|
| omie/data.py, omie/dataset.py, tests/test_omie_data.py | data |
| omie/rivals/ (own uv project, epftoolbox), RIVALS.md inside it | rivals |
| omie/curves.py, tests/test_omie_curves.py | curves |
| omie/metrics.py, omie/bands.py, tests/test_omie_metrics.py | measurement |

## Rules
- Do not touch gridfc/, gridfc_intraday/, live/, PREREG*.md, pyproject.toml, uv.lock or tools/. They are frozen.
- Do not commit, push or stash. Do not edit files you do not own. No new dependency in the root project.
- Root environment: `uv run --frozen python -m omie.<module>`. Lint: `uvx ruff@0.17.7 check omie tests` and `format`.
- Tests run without network and without data/. Mark others `data` or `network` (see pyproject.toml).
- The machine has 10 cores and 16 GB, shared by four agents: at most 3 worker processes and 4 connections each.
- Downloads are resumable, cached, retried with pauses. Generic User-Agent, no personal details, no secrets in logs.
- Long jobs: cached in chunks, run in the background, checked with a small sample first.
- Report real numbers only. A check that fails is reported as failed, with its output. Never loosen a threshold.
