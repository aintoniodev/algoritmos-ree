"""Ceiling of "forecast the old-definition demand, then add the self-consumption back" since 2025-12-11.
Self-consumption = apidatos "Programada total" - "Programada" (REE's estimate, see the legacy feed's
solFot + solTer - sol).  The self-consumption of D is given to the model (ORACLE): this is an upper bound.
    uv run python research/x10/03_self_consumption.py"""

import datetime as dt

import pandas as pd

import gridfc.data as gd
from gridfc.dataset import days_in, load_dataset
from gridfc.models import REGISTRY
from lab import cached, frame

CH = pd.Timestamp("2025-12-10 23:00", tz="UTC")
ds, orig = load_dataset(), gd.load_ree_5min


def old_definition(end=None):
    d = orig(end).copy()
    d["Real"] -= (d["Programada total"] - d["Programada"]).where(d.index >= CH).fillna(0.0).clip(lower=0)
    return d


gd.load_ree_5min = old_definition
ds_old = load_dataset.__wrapped__()
gd.load_ree_5min = orig
months = pd.period_range("2025-12", "2026-11", freq="M")
out = []
for m in months:
    first, last = m.start_time.date(), m.end_time.date()
    out.append(
        REGISTRY["ridge_h16"]().fit(ds_old, first - dt.timedelta(days=2)).predict(ds_old, days_in(ds_old, first, last))
    )
p = pd.concat(out)
ok = (ds.valid & ds_old.valid).reindex(p.index).values & (p.index >= CH)
print(
    f"self-consumption since the change: mean {(ds.y_raw - ds_old.y_raw)[ds.index >= CH].mean():.0f} MW, max {(ds.y_raw - ds_old.y_raw).max():.0f} MW"
)
print(
    f"{'ridge on old definition + ORACLE self-consumption':50s} {(p - ds_old.y_raw.reindex(p.index)).abs()[ok].mean():.1f} MW ({ok.sum()} h)"
)
for n in ("ridge_h16", "ridge_reg", "ridge_v2", "adapt_v2", "day_mlp", "gbm_reg"):
    print(
        f"{n + ' (honest, cached)':50s} {(cached(n, months).reindex(p.index) - ds.y_raw.reindex(p.index)).abs()[ok].mean():.1f} MW"
    )
print(
    f"{'gridfc blend (honest)':50s} {(frame().gridfc.reindex(p.index) - ds.y_raw.reindex(p.index)).abs()[ok].mean():.1f} MW"
)
