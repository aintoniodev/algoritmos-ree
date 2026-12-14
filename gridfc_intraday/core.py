"""Features, fit and forecast.

Issue time tau = HH:50 local (= HH:50 UTC: Spain's offsets are whole hours).  At tau we use only the 5-minute
demand samples stamped <= tau - 15 min (a sample stamped s covers [s, s+5min); apidatos publishes it about 10 min
after it ends), so at HH:50 the last sample is HH:35.  Targets: the hourly mean demand of the hours starting at
HH+1:00 .. HH+6:00 (h = 1..6).  The model forecasts the error of the gridfc day-ahead forecast `base` for each
target hour and adds it back:

    forecast(H+h) = base(H+h) + c[H_local, h] . [1, last15, partial, e1, e2, e3, e24]

    last15   mean error of the samples HH:25, HH:30, HH:35
    partial  mean error of the samples HH:00 .. HH:35
    e1..e3   error of the complete hours H-1, H-2, H-3
    e24      mean error of the 24 complete hours H-24 .. H-1

where error = measured demand - base of the hour the sample belongs to.  One ridge per (local issue hour, h).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TZ = "Europe/Madrid"
LAG = pd.Timedelta(minutes=15)        # samples stamped <= tau - LAG are known at tau
ISSUE_MIN = 50
HORIZONS = range(1, 7)
FEATURES = ["last15", "partial", "e1", "e2", "e3", "e24"]
ALPHA = 1.0                            # ridge penalty, on features in units of 100 MW


def features(real5: pd.Series, base: pd.Series) -> pd.DataFrame:
    """One row per hour H (UTC hour-beginning index): the features known at tau = H + 50 min.
    `real5`: 5-minute demand (UTC index).  `base`: hourly day-ahead forecast (UTC hour-beginning index)."""
    real5 = real5.sort_index()
    hour = real5.index.floor("1h")
    e5 = pd.Series(real5.values - base.reindex(hour).values, index=real5.index)
    minute = real5.index.minute
    cut = ISSUE_MIN - LAG.seconds // 60          # 35: last minute stamp known within hour H
    g = lambda m: e5[m].groupby(hour[m]).mean()
    full = e5.groupby(hour).agg(["mean", "count"])
    eh = full["mean"].where(full["count"] == 12)
    idx = pd.date_range(eh.index.min(), eh.index.max(), freq="1h", tz="UTC")
    eh = eh.reindex(idx)
    cnt_part = e5[minute <= cut].groupby(hour[minute <= cut]).count().reindex(idx)
    f = pd.DataFrame(index=idx)
    f["last15"] = g((minute >= cut - 10) & (minute <= cut)).reindex(idx)
    f["partial"] = g(minute <= cut).reindex(idx).where(cnt_part == cut // 5 + 1)
    for k in (1, 2, 3):
        f[f"e{k}"] = eh.shift(k)
    f["e24"] = eh.shift(1).rolling(24, min_periods=24).mean()
    return f


def targets(y: pd.Series, base: pd.Series, idx) -> pd.DataFrame:
    """err(H+h) = y - base for each issue hour H and horizon h."""
    e = (y - base).reindex(pd.date_range(idx.min(), idx.max() + pd.Timedelta(hours=6), freq="1h", tz="UTC"))
    return pd.DataFrame({h: e.shift(-h).reindex(idx) for h in HORIZONS})


def local_hour(idx) -> np.ndarray:
    return idx.tz_convert(TZ).hour.values


def fit(F: pd.DataFrame, T: pd.DataFrame) -> dict:
    """coef[(local hour, h)] = vector over [1, *FEATURES], ridge on 100-MW units, intercept not penalised."""
    lh = local_hour(F.index)
    out = {}
    for H in range(24):
        for h in HORIZONS:
            m = (lh == H) & F.notna().all(1).values & T[h].notna().values
            if m.sum() < 30:
                continue
            X = np.c_[np.ones(m.sum()), F.values[m] / 100]
            P = np.eye(X.shape[1]) * ALPHA
            P[0, 0] = 0
            out[(H, h)] = np.linalg.solve(X.T @ X + P, X.T @ (T[h].values[m] / 100)) * 100
    return out


def predict(F: pd.DataFrame, coef: dict) -> pd.DataFrame:
    """Forecast error for each row of F and each horizon (NaN where a feature or a coefficient is missing)."""
    lh = local_hour(F.index)
    X = np.c_[np.ones(len(F)), F.values / 100]
    out = pd.DataFrame(np.nan, index=F.index, columns=list(HORIZONS))
    for (H, h), c in coef.items():
        m = lh == H
        out.loc[m, h] = X[m] @ c
    return out
