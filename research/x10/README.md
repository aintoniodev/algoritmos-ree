# x10: is there a 10x in the MAE?

Run on 2026-12-14 from commit `d471da1`. Nothing under `gridfc/` or `tests/` is changed: these scripts only read
the cached walk-forward forecasts and the data cache. Every number below is on the hours of the committed
nested backtest (`data/nested/frame.parquet`, 49,388 common hours, 2021-04..2026-11) unless a line says otherwise.

**Answer: no.** Before 396.5 MW, after 396.5 MW. A 10x would be about 40 MW; REE's own same-day forecast scores
207 MW and its D+1 forecast 407 to 422 MW on these hours. Nothing tested moves the number by more than 1 MW at
the 09:50 issue time.

## What was tested

| # | Question | Result | Script |
|---|---|---|---|
| 1 | Is there anything left in the blend? | No. Weights per day-part, per 4-hour block or per hour: 397.6, 398.3, 399.0. Extra members: 395.4 to 397.8, none significant (best: `+ ridge_v2`, −1.1 [−2.7; +0.5], p = 0.17) | `01_blend.py` |
| 2 | Would daily refits help? | No. Error does not grow inside the month (`ridge_v2`: 437 / 416 / 438 MW on days 1-10 / 11-20 / 21-31) | `02_horizon_leak.py` |
| 3 | Is it the horizon? | Mostly not. LEAK diagnostic: with all of D-1 measured, the ridge goes from 394.3 to 372.6 MW (2024-07..2025-06) | `02_horizon_leak.py` |
| 4 | Is it the 2025-12-11 change of definition? | Partly. Ceiling since the change: a ridge on the old definition plus the ORACLE self-consumption of D scores 456.0 MW against 482.2 for `ridge_v2` (8,509 h). A real self-consumption forecast gets less | `03_self_consumption.py` |
| 5 | Is it a noisy target? | No. The two measured series of REE disagree by 73.6 MW in the daily mean; correlation with gridfc's daily error 0.22 | `04_target_series.py` |
| 6 | Is it price-responsive demand? | No. Correlation of the daily error with price, wind and solar of the same day: −0.07, 0.03, −0.01 (1,786 days) | `05_price_wind.py` |
| 7 | What does REE's D+1 forecast add? | 407.0 → 391.8 MW on 2022-04..2026-11 (−15.2 [−20.3; −10.5], p = 2e-10); 439 → 408 MW in 2026. **Not valid at 09:50** | `06_ree_d1_member.py` |
| 8 | When does REE publish? | 1775 for D first appears between the 10:52 and 11:07 snapshots of D-1 and did not move afterwards (one day observed). 460 is revised about hourly, also for the running day | `07_snap_revisions.py` |

## Two things found on the way

- **The target is not peninsular demand.** apidatos `demanda-tiempo-real` returns the same series for
  `geo_limit=peninsular`, `canarias`, `baleares`, `ceuta`, `melilla` and none. It runs 6.7 % above ESIOS 1293
  and above the legacy peninsular feed, which is the size of the non-peninsular systems. Scores are unaffected
  (model and target use the same series), but the title, `PREREG.md` and the ESIOS comparison call it peninsular.
- **REE publishes its self-consumption estimate.** apidatos "Programada total" minus "Programada" (cached since
  2025-12-11, dropped by `load_demand_hourly`) matches `solFot + solTer − sol` of the legacy feed. Mean
  1,585 MW, up to 5,958 MW.

## The only lever that measured as real

REE's D+1 forecast as a pool member (row 7). It needs an issue time after about 11:10, or ESIOS 460 as it
stands at 09:50, which has no archived vintages: `gridfc.live` has stored it in `live/esios/D.csv` since
2026-12-14, so it can be tested once enough days exist. Either one is a new prospective test under `PREREG.md`.

## Reproduce

```
cd grid-forecast
cp -a <cache>/data ./data                                   # the 124 MB cache; never written outside ./data
uv run python -m gridfc.eval --protocol nested --from 2021-04 --to 2026-11 --no-monthly    # before: 396.5 MW
uv run python research/x10/01_blend.py                      # first line is the reproduction: 396.5 MW
uv run python research/x10/02_horizon_leak.py
uv run python research/x10/03_self_consumption.py
uv run python research/x10/04_target_series.py --online     # --online: 6 small requests to apidatos
uv run python research/x10/05_price_wind.py                 # downloads ESIOS 600, 551, 1295 (needs the token)
uv run python research/x10/06_ree_d1_member.py
uv run python research/x10/07_snap_revisions.py [snapshot dir]
uv run pytest
```
