"""LEAK DIAGNOSTICS, not models.  (a) Do errors grow inside the month (would daily refits help)?  (b) What would
the per-hour ridge score if the whole of D-1 were measured, i.e. issuing at D 00:00 instead of D-1 09:50?
    uv run python research/x10/02_horizon_leak.py"""

import datetime as dt

import pandas as pd

from gridfc import dataset as dsm
from gridfc import features as F
from gridfc.dataset import days_in, load_dataset
from gridfc.models import REGISTRY
from lab import TZ, cached

ds = load_dataset()
allm = pd.period_range("2021-04", "2026-11", freq="M")
for n in ("ridge_v2", "adapt_v2"):
    p = cached(n, allm)
    e = (p - ds.y_raw.where(ds.valid).reindex(p.index)).abs()
    dom = p.index.tz_convert(TZ).day
    print(
        n,
        "MAE by day of month:",
        {
            k: round(e[(dom >= a) & (dom <= b)].mean(), 1)
            for k, (a, b) in {"1-10": (1, 10), "11-20": (11, 20), "21-31": (21, 31)}.items()
        },
    )
months = pd.period_range("2024-07", "2025-06", freq="M")
honest = cached("ridge_v2", months)
F.MORNING_LAST_HOUR, dsm.DEMAND_MARGIN_H = 23, -13  # THE LEAK: every hour of D-1 becomes usable
out = []
for m in months:
    first, last = m.start_time.date(), m.end_time.date()
    out.append(REGISTRY["ridge_v2"]().fit(ds, first - dt.timedelta(days=2)).predict(ds, days_in(ds, first, last)))
p = pd.concat(out)
y = ds.y_raw.where(ds.valid).reindex(p.index)
day = pd.to_datetime(p.index.tz_convert(TZ).date)
for n, q in (("ridge_v2 as issued (D-1 09:50)", honest.reindex(p.index)), ("ridge_v2 with all of D-1 known (LEAK)", p)):
    print(f"{n:40s} MAE {(q - y).abs().mean():.1f}  daily-mean error {(q - y).groupby(day).mean().abs().mean():.1f}")
