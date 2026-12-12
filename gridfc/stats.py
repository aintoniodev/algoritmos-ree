"""Evidence of improvement: Diebold-Mariano test, weekly block bootstrap CIs, error breakdowns.

All functions take hourly absolute-error series aligned on the same UTC hours (the caller intersects the
models on the hours every one of them forecast)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .calendar import holiday_table
from .data import TZ


def _local_days(idx) -> pd.DatetimeIndex:
    return pd.to_datetime(idx.tz_convert(TZ).date)


def diebold_mariano(ae_a: pd.Series, ae_b: pd.Series, lag: int = 7) -> dict:
    """DM test on the DAILY mean absolute-error differential d_t = MAE_a(day) - MAE_b(day).

    One forecast vector is issued per day, so the day is the forecast origin; within-day hours are not
    independent observations.  Long-run variance: Newey-West (Bartlett) with `lag` days, plus the
    Harvey-Leybourne-Newbold small-sample correction.  Two-sided p-value from Student t (n-1).
    Negative statistic = model a has the lower error."""
    from scipy import stats as st
    d = (ae_a - ae_b).groupby(_local_days(ae_a.index)).mean().dropna().values
    n = len(d)
    dm = d - d.mean()
    lrv = (dm @ dm) / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (dm[k:] @ dm[:-k]) / n
    stat = d.mean() / math.sqrt(max(lrv, 1e-12) / n)
    stat *= math.sqrt((n + 1 - 2 * (lag + 1) + (lag + 1) * lag / n) / n)
    return dict(dm=float(stat), p=float(2 * st.t.sf(abs(stat), n - 1)), n_days=n, mean_diff=float(d.mean()))


def weekly_block_bootstrap(ae: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """95 % CI of each column's MAE and of every pairwise MAE difference against the first column.

    Blocks are ISO weeks (resampled with replacement, all models on the same resampled weeks), which keeps
    the weekly cycle and most of the day-to-day error autocorrelation inside a block."""
    days = _local_days(ae.index)
    wk = (days - pd.Timedelta(days=1) * days.dayofweek).values     # Monday of each row's week
    g = ae.groupby(wk)
    S, N = g.sum().values, g.count().values[:, :1].astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(S), size=(n_boot, len(S)))
    mae = S[pick].sum(axis=1) / N[pick].sum(axis=1)                # (n_boot, n_models)
    out = {}
    for j, c in enumerate(ae.columns):
        lo, hi = np.percentile(mae[:, j], [2.5, 97.5])
        out[c] = dict(mae=float(ae[c].mean()), lo=float(lo), hi=float(hi))
        if j:
            dlo, dhi = np.percentile(mae[:, 0] - mae[:, j], [2.5, 97.5])
            out[c].update(diff_vs_first=float(ae.iloc[:, 0].mean() - ae[c].mean()), diff_lo=float(dlo), diff_hi=float(dhi))
    return out


def breakdowns(ae: pd.DataFrame) -> dict:
    """MAE by month, by local hour of day, and on holidays / bridges / ordinary days."""
    loc = ae.index.tz_convert(TZ)
    days = _local_days(ae.index)
    ht = holiday_table(str(days.min().date()), str(days.max().date()))
    hf, br = ht["hol_frac"].reindex(days).values, ht["bridge"].reindex(days).values
    kind = np.where(hf > 0.97, "festivo nacional", np.where(hf > 0.1, "festivo autonómico",
                    np.where(br > 0, "puente", np.where(loc.dayofweek >= 5, "fin de semana", "laborable"))))
    by_kind = ae.groupby(kind).mean()
    by_kind["horas"] = pd.Series(kind).value_counts().reindex(by_kind.index).values
    return dict(month=ae.groupby(loc.strftime("%Y-%m")).mean(), hour=ae.groupby(loc.hour).mean(), daytype=by_kind)
