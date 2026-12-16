"""REE's 2025-12-11 change of definition, seen from the history: self-consumed solar is inside "Real" from then on.

Older demand is moved to the new definition ("rebase") so that every lag, reference and target of an old row is in
new-definition units:  y_old' = y_old + term(t), with

  * F1 term       term = C * cap(t) * sw(t)                         (sw = the row's 48 h-lead radiation forecast)
  * trend term    term = C * cap(t) * (1 + g (t - 2020)) * cs(t) * kt(D)
                  (cs = clear-sky radiation, kt = the day's forecast clearness index sw_mean / cs_mean)

cap(t) is the self-consumption capacity share (1.0 at the change), C = 4.5 MW per W/m2.  The term is zero from
2025-12-11 on: rows in the new definition are never touched, so live forecasts need no mapping back.  Old-regime
forecasts (backtest only) are mapped back by subtracting the same term, computed from D's own issue-time forecast.

`obsfilled(ds)`: before 2024-01-01 the 48 h-lead sw/cc archive is mostly missing; the stitched latest-run (obs-like)
sw/cc fills it.  Those rows are only ever TRAINING history (every forecast that uses the filled frame is for a day
>= 2024-01-01 and trains on rows <= its refit day - 2), see `splice`.
"""
from __future__ import annotations

import copy
import weakref

import numpy as np
import pandas as pd

from .data import TZ

SINCE = pd.Timestamp("2025-12-11", tz=TZ)          # first local day in the new definition
CUT = pd.Timestamp("2024-01-01", tz=TZ)            # obs-like sw/cc only for valid times before this
CAP = {2017: 0.03, 2018: 0.05, 2019: 0.12, 2020: 0.22, 2021: 0.38, 2022: 0.65, 2023: 0.80, 2024: 0.90, 2025: 0.97,
       2026: 1.0}
C_MW = 4.5                                          # MW per W/m2 at full capacity
SLOPE_ANCHOR = 2020.0
NIGHT = (0, 1, 2, 3, 4, 5, 21, 22, 23)              # solar-free local hours of the night reference


def _years(idx: pd.DatetimeIndex) -> np.ndarray:
    return idx.year.values + (idx.dayofyear.values - 1) / 365.0


def capacity(idx: pd.DatetimeIndex, cap=CAP) -> np.ndarray:
    yrs = np.array(sorted(cap))
    return np.interp(_years(idx), yrs + 0.5, np.array([cap[y] for y in yrs]))


def clear_sky(idx: pd.DatetimeIndex, lat=40.0, lon=-3.7) -> pd.Series:
    """Haurwitz clear-sky GHI (W/m2) at a central-Spain point, hour-start UTC index (+30 min)."""
    t = idx + pd.Timedelta(minutes=30)
    doy = t.dayofyear.values
    hr = t.hour.values + t.minute.values / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    ha = np.radians((hr * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    cz = np.clip(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha), 0, None)
    return pd.Series(np.where(cz > 0, 1098 * cz * np.exp(-0.057 / np.maximum(cz, 1e-3)), 0.0), index=idx)


def clear_sky_sw(X: pd.DataFrame) -> np.ndarray:
    """Clear-sky profile scaled by the day's forecast clearness index (a smooth version of the sw forecast)."""
    cs = clear_sky(X.index)
    sw = pd.Series(X["sw"].values, index=X.index).fillna(0.0)
    D = pd.to_datetime(X["date"].values)
    csd = cs.groupby(D).transform("mean").values
    swd = sw.groupby(D).transform("mean").values
    with np.errstate(invalid="ignore", divide="ignore"):
        kt = np.clip(swd / np.where(csd > 1e-6, csd, np.nan), 0.0, 1.2)
    return cs.values * np.where(np.isfinite(kt), kt, 0.0)


def sc_term(X: pd.DataFrame, c=C_MW, slope=None) -> pd.Series:
    """Rebase term (MW) per row of the feature frame X (needs columns sw, date).  slope=None: F1 term; a number:
    trend term with that yearly slope.  Zero on and after 2025-12-11."""
    idx = X.index
    if slope is None:
        term = c * capacity(idx) * pd.Series(X["sw"].values, index=idx).fillna(0.0).values
    else:
        mult = np.clip(1.0 + slope * (_years(idx) - SLOPE_ANCHOR), 0.2, None)
        term = c * capacity(idx) * mult * clear_sky_sw(X)
    return pd.Series(np.where(np.asarray(idx < SINCE), term, 0.0), index=idx)


def rebased(ds, term: pd.Series):
    """Shallow copy of ds whose demand (y, y_raw, m9) carries the rebase term.  ds is not modified."""
    d2 = copy.copy(ds)
    d2.y = ds.y + term.reindex(ds.y.index).fillna(0).values
    d2.y_raw = ds.y_raw + term.reindex(ds.y_raw.index).fillna(0).values
    if ds.m9 is not None:
        loc = term.index.tz_convert(TZ)
        t9 = term[loc.hour == 9]
        t9.index = pd.to_datetime(loc[loc.hour == 9].date)
        t9 = t9.groupby(level=0).mean()
        m9 = ds.m9.copy()
        m9.index = pd.to_datetime(m9.index)
        d2.m9 = (m9 + t9.reindex(m9.index).fillna(0)).set_axis(ds.m9.index)
    return d2


def obsfilled(ds):
    """Shallow copy of ds whose wx sw/cc columns (blend and GFS) are backfilled with the obs-like series where the
    48 h-lead forecast is missing and the valid time is before 2024-01-01.  ds is not modified."""
    d2 = copy.copy(ds)
    w, o = ds.wx.copy(), ds.obs
    old = w.index < CUT
    for v in ("sw", "cc"):
        for b in ("_blend", "_gfs"):
            fill = old & w[v + b].isna()
            w.loc[fill, v + b] = o.loc[fill, v]
    d2.wx = w
    return d2


_FILLED: dict = {}


def filled_for(ds):
    """obsfilled(ds), once per dataset object (so its feature frames are cached once too)."""
    for k in [k for k, v in _FILLED.items() if v[0]() is None]:
        del _FILLED[k]
    hit = _FILLED.get(id(ds))
    if hit is None or hit[0]() is not ds:
        hit = _FILLED[id(ds)] = (weakref.ref(ds), obsfilled(ds))
    return hit[1]


def splice(pre: pd.Series, post: pd.Series) -> pd.Series:
    """Forecasts of days < 2024-01-01 from the unfilled pipeline, later days from the obs-filled one: obs-like
    weather is training history only, never an input of a forecast day."""
    return pd.concat([pre[pre.index < CUT], post[post.index >= CUT]]).sort_index()
