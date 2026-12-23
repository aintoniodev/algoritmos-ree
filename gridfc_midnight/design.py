"""Design of K2's Kalman ridge at the 23:50 cut.

The columns are those of gridfc.regridge.design plus the seven of gridfc.k2, computed with the last known demand hour
moved from 08:00 to 22:00 of D-1 (`at_midnight`), plus: the level of the last three known hours of D-1 and its ratio to a
week earlier, D-1 at 12, 14, 16, 18, 20 and 22 h, and the estimate of hour 23 of D-1 (`night_cols`).  Nothing in gridfc is
edited: its two cut constants and the one-day lag are replaced only inside the context manager.

The night reference is rescaled by one constant (`Scale`) which gridfc takes from the whole sample.  Here it is taken once,
from the rows up to 2026-11-30, and kept, so that a row does not depend on when, or from how long a slice, it is built."""

from __future__ import annotations

import contextlib
import copy

import numpy as np
import pandas as pd

from gridfc import features as gf
from gridfc import models as _models  # noqa: F401  (must be imported before gridfc.regridge)
from gridfc import regime
from gridfc import regridge as rr
from gridfc.data import TZ
from gridfc.dataset import Dataset
from gridfc.features import build_features
from gridfc.k2 import columns as k2_columns
from gridfc.linear import design as linear_design

from . import cut

SLOPE = 0.08
SCALE_END = pd.Timestamp("2026-12-01", tz=TZ)
SLICE_DAYS = 520  # a row reads demand up to 371 days back; the rest is margin for the smoothed weather
PROFILE_HOURS = (12, 14, 16, 18, 20, 22)


@contextlib.contextmanager
def at_midnight(n23: pd.Series):
    """gridfc.features with its cut at 22:00 of D-1, and lag_24 of target hour 23 = the estimate of hour 23 of D-1."""
    saved = gf.MORNING_LAST_HOUR, gf.DEMAND_MARGIN_H, gf._LocalClock.lag

    def lag(self, y, days):
        v = saved[2](self, y, days)
        if days == 1:
            k = np.asarray(self.loc.hour == 23)
            v = v.copy()
            v[k] = n23.reindex(self.loc[k].normalize() - pd.Timedelta(days=1)).values
        return v

    try:
        gf.MORNING_LAST_HOUR, gf.DEMAND_MARGIN_H = cut.LAST_HOUR, gf.EMISSION_HOUR_LOCAL - cut.LAST_HOUR
        gf._LocalClock.lag = lag
        yield
    finally:
        gf.MORNING_LAST_HOUR, gf.DEMAND_MARGIN_H, gf._LocalClock.lag = saved


def night_cols(ds: Dataset, X: pd.DataFrame, n23: pd.Series, n23l: pd.Series) -> pd.DataFrame:
    """Columns of the eve of each row's day that the 09:50 design does not have; ds carries the rebase term."""
    D, hour, ref = pd.to_datetime(X["date"].values), X.index.tz_convert(TZ).hour.values, X["ref"].values
    y, one, week = ds.y.reindex(X.index), D - pd.Timedelta(days=1), D - pd.Timedelta(days=8)
    out = {}
    sel = (hour >= cut.LAST_HOUR - 2) & (hour <= cut.LAST_HOUR)
    last3 = y[sel].groupby(D[sel]).mean()
    a = last3.reindex(one).values
    out["cut_last3"], out["cut_last3_wow"] = a / ref, a / last3.reindex(week).values
    for h in PROFILE_HOURS:
        out[f"cut_h{h}"] = y[hour == h].groupby(D[hour == h]).mean().reindex(one).values / ref
    n = n23.reindex(one).values
    out["n23"], out["n23_wow"] = n / ref, n / n23.reindex(week).values
    out["n23l"] = n23l.reindex(one).values / ref
    return pd.DataFrame(out, index=X.index)


def slice_days(ds: Dataset, start, end) -> Dataset:
    """Rows of ds with start <= time < end (UTC instants)."""
    k = (ds.index >= start) & (ds.index < end)
    out = copy.copy(ds)
    for f in ("demand", "y", "y_raw", "valid", "weather", "wx", "obs", "date"):
        setattr(out, f, getattr(ds, f)[k])
    return out


def packed(ds: Dataset, n23: pd.Series, n23l: pd.Series, filled: bool, scale: float | None = None):
    """(packed design, rebase term, scale of the night reference).  filled: the obs-filled variant, used for days from
    2024 on; it only changes rows before 2024, so a slice without them skips it.  scale None: computed here."""
    ds = copy.copy(ds)  # gridfc caches frames per dataset object: never share one between two cuts
    filled = filled and bool(ds.index[0] < regime.CUT)
    cfg = rr._cfg()
    with at_midnight(n23):
        term = regime.sc_term(build_features(regime.obsfilled(ds) if filled else ds, cfg), slope=SLOPE)
        d2 = regime.rebased(ds, term)
        X = build_features(d2, cfg)
        rn = rr.night_ref(d2)
        if scale is None:
            k = np.asarray(X.index < SCALE_END)
            scale = float(np.nanmean(X["ref"].values[k]) / np.nanmean(rn[k]))
        X = rr.with_ref(d2, X, rn * scale)
        Z = rr.weather_cols(d2, X, rr.calendar_cols(X, linear_design(X, 2)))
        if filled:
            Xf = build_features(regime.obsfilled(d2), cfg)
            X, Z = rr._solar_from(X, Z, Xf, linear_design(Xf, 2))
    P = rr.pack(X, Z, "float32")
    P = rr.appended(P, night_cols(d2, X, n23, n23l).astype("float32"))
    return rr.appended(P, k2_columns(P["index"])), term, scale
