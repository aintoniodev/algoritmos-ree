"""What sits on top of the members: the correction for the errors of D-1, the blend and the first six hours of r3.

  correction   per forecast (K2, its MLP, its LightGBM, ESIOS 1775) and hour of D, a ridge on that forecast's relative
               errors known at D-1 23:50; refitted each month on days <= month start - 2, weeks with ISO number % 4 == 0
               left out of the fit, as when it was chosen.
  blend        the nested monthly weights of gridfc.nested, apart for hours 0-6 and 7-23 of D.
  r3 mix       forecast + w_h (r3 - forecast) on the first six hours of D, one weight per horizon, refitted each month
               on the previous 12 months of r3's 23:50 issues.

SIMPLE = corrected K2.  MID = r3 mix of the blend of the Kalman ridge, corrected K2, MLP and LightGBM.  MIDREE = the same
with corrected 1775 as a fifth member (the Kalman ridge stands in where 1775 is missing)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from gridfc.calendar import holiday_table
from gridfc.data import TZ
from gridfc.nested import blend_frame

HOURS = range(24)
LAM, HALF_LIFE = 100.0, 730.0
CORRECTED = ("k2", "mlp", "gbm", "ree")  # forecasts that get a correction
POOLS = {"mid": ("kf", "k2", "mlp", "gbm"), "midree": ("kf", "k2", "mlp", "gbm", "ree")}
BLOCKS = {"0-6": (0, 6), "7-23": (7, 23)}
CORRECT_FROM, BLEND_FROM, MIX_FROM = "2020-04", "2021-04", "2024-05"
WARM_UP_DAYS, SKIP_DAYS = 150, 15  # days of a forecast's history before its first correction / left out of the fits
MIX_MONTHS, MIX_MIN_DAYS, MIX_GRID = 12, 80, np.linspace(0, 1, 21)


def left_out(idx) -> np.ndarray:
    """Weeks no layer is fitted on (ISO week of the UTC time, multiple of 4)."""
    return pd.DatetimeIndex(idx).isocalendar().week.values % 4 == 0


def fit_end(month) -> pd.Timestamp:
    """Last day a fit for `month` reads: complete at the issue for its first day."""
    return pd.Period(month, "M").start_time - pd.Timedelta(days=2)


# ------------------------------------------------------------------ local day x hour
def matrix(s: pd.Series) -> pd.DataFrame:
    """Hourly UTC series -> local day x hour (the repeated autumn hour averaged, consecutive days)."""
    loc = s.index.tz_convert(TZ)
    t = pd.DataFrame({"d": pd.to_datetime(loc.date), "h": loc.hour, "v": s.values})
    m = t.pivot_table(index="d", columns="h", values="v", aggfunc="mean")
    return m.reindex(pd.date_range(loc[0].date(), loc[-1].date(), freq="D")).reindex(columns=HOURS)


def hourly(m: np.ndarray, days: pd.DatetimeIndex, idx: pd.DatetimeIndex) -> pd.Series:
    loc = idx.tz_convert(TZ)
    r = days.get_indexer(pd.to_datetime(loc.date))
    return pd.Series(np.where(r >= 0, m[np.maximum(r, 0), loc.hour], np.nan), index=idx)


# ------------------------------------------------------------------ correction
def _special(days: pd.DatetimeIndex) -> np.ndarray:
    ht = holiday_table(str(days.min().date()), str(days.max().date())).reindex(days)
    md = days.month * 100 + days.day
    return ((ht.hol_frac > 0.1) | (ht.bridge > 0) | (md >= 1222) | (md <= 107)).values


def error_features(P: pd.DataFrame, y: pd.Series, n23: pd.Series, n23l: pd.Series):
    """(day x hour x feature, relative errors day x hour, feature names) of the forecast matrix P.  The row of D reads
    errors of hours 0-22 of D-1, the estimates of hour 23 of D-1, and whole days from D-2 back."""
    days = P.index
    Y = matrix(y).reindex(days)
    R = (Y / P - 1).clip(-0.15, 0.15)

    def wide(s):
        return np.repeat(np.asarray(s, float)[:, None], 24, 1)

    def night_error(n):
        return (n.reindex(days) / P[23] - 1).clip(-0.15, 0.15).shift(1)

    r1 = R.shift(1).copy()
    r1[23] = night_error(n23)  # the measured hour 23 of D-1 is never read
    r2, r7 = R.shift(2), R.shift(7)
    X = {}
    blocks = {"all": (0, 23), "nig": (0, 6), "mor": (6, 10), "mid": (10, 16), "aft": (16, 20), "eve": (20, 23)}
    for name, (a, b) in blocks.items():
        X["d1_" + name] = wide(r1[list(range(a, b))].mean(axis=1))
    X["d1_22"], X["d1_23"], X["d1_23l"] = wide(r1[22]), wide(r1[23]), wide(night_error(n23l))
    a = X["d1_h"] = r1.to_numpy()
    near = np.full((5, *a.shape), np.nan)  # the same hour of D-1 and the two on each side
    for i, k in enumerate((-2, -1, 0, 1, 2)):
        lo, hi = max(0, -k), min(24, 24 - k)
        near[i][:, lo + k : hi + k] = a[:, lo:hi]
    cnt = np.isfinite(near).sum(0)
    X["d1_near"] = np.where(cnt > 0, np.nansum(near, 0) / np.maximum(cnt, 1), np.nan)
    X["d2_h"], X["d2_all"] = r2.to_numpy(), wide(r2.mean(axis=1))
    X["d2_eve"] = wide(r2[[20, 21, 22, 23]].mean(axis=1))
    X["d7_h"], X["d7_all"] = r7.to_numpy(), wide(r7.mean(axis=1))
    decay = {k: 0.5 ** (k / 5) for k in range(2, 15)}
    X["ew_h"] = sum(R.shift(k).fillna(0).to_numpy() * w for k, w in decay.items()) / sum(decay.values())
    sp = _special(days)
    near_special = (np.r_[False, sp[:-1]] | sp)[:, None]
    for k in ("d1_all", "d1_eve", "d1_h"):
        X[k + "_sp"] = np.where(near_special, X[k], 0.0)
    changes = np.isin(days.dayofweek.values, (0, 5, 6))[:, None]  # Monday, Saturday, Sunday
    for k in ("d1_all", "d1_h"):
        X[k + "_chg"] = np.where(changes, X[k], 0.0)
    return np.nan_to_num(np.stack(list(X.values()), -1)), R.to_numpy(), list(X)


@dataclass
class Correction:
    """Coefficients of one month: per hour of D (rows) and feature."""

    beta: np.ndarray
    sd: np.ndarray
    mu: np.ndarray
    icpt: np.ndarray


def fit_correction(A: np.ndarray, R: np.ndarray, days: pd.DatetimeIndex, month) -> Correction | None:
    """The correction of `month`, or None while the forecast has too little history."""
    first = max(pd.Period(CORRECT_FROM, "M"), pd.Period(days[0] + pd.Timedelta(days=WARM_UP_DAYS), "M"))
    if pd.Period(month, "M") < first:
        return None
    end = fit_end(month)
    noon = days.tz_localize(TZ) + pd.Timedelta(hours=12)
    train = (days >= days[0] + pd.Timedelta(days=SKIP_DAYS)) & (days <= end) & ~left_out(noon)
    w0 = 0.5 ** ((end - days).days.values / HALF_LIFE)
    n = A.shape[2]
    out = Correction(np.zeros((24, n)), np.ones((24, n)), np.zeros((24, n)), np.zeros(24))
    for h in HOURS:
        k = train & np.isfinite(R[:, h])
        X, w, t = A[k, h], w0[k] / w0[k].mean(), np.clip(R[k, h], -0.1, 0.1)
        sd = np.sqrt((w[:, None] * X**2).mean(0)) + 1e-6
        Z = X / sd
        mu, tm = (w[:, None] * Z).mean(0), (w * t).mean()
        Z = Z - mu
        W = (Z * w[:, None]).T
        out.beta[h] = np.linalg.solve(W @ Z + LAM * np.eye(n), W @ (t - tm))
        out.sd[h], out.mu[h], out.icpt[h] = sd, mu, tm
    return out


def relative_correction(c: Correction | None, A: np.ndarray, rows) -> np.ndarray:
    if c is None:
        return np.zeros(A[rows].shape[:2])
    return ((A[rows] / c.sd - c.mu) * c.beta).sum(-1) + c.icpt


def apply_correction(p: pd.Series, C: np.ndarray, days: pd.DatetimeIndex) -> pd.Series:
    return p * (1 + hourly(C, days, p.index).fillna(0).clip(-0.12, 0.12))


def corrected(p: pd.Series, y, n23, n23l, months, coefs: dict | None = None):
    """(corrected forecast, {month: Correction}) with each month's own fit; coefs: fits already made."""
    p = p.dropna()
    P = matrix(p)
    A, R, _ = error_features(P, y, n23, n23l)
    days, C, out = P.index, np.zeros(R.shape), {}
    for m in months:
        out[str(m)] = (coefs or {}).get(str(m)) or fit_correction(A, R, days, m)
        k = np.asarray((days >= m.start_time) & (days <= m.end_time))
        C[k] = relative_correction(out[str(m)], A, k)
    return apply_correction(p, C, days), out


# ------------------------------------------------------------------ 1775 in the scale of the target
def scaled_1775(e1775: pd.Series, y: pd.Series, esios_real: pd.Series) -> pd.Series:
    """ESIOS measures about 6 % less demand than apidatos: 1775 times the median over D-8..D-2 of (y / ESIOS measured)
    at the same UTC hour.  A past day ESIOS never measured is skipped (the 7 days reach further back) and gets no
    scale itself."""
    idx = e1775.index
    r = (y.reindex(idx) / esios_real.reindex(idx)).to_numpy()
    t = pd.DataFrame({"r": r, "h": idx.hour, "d": idx.normalize()})
    days = pd.date_range(t.d.min(), t.d.max(), freq="D")
    m = t.pivot_table(index="d", columns="h", values="r", dropna=False).reindex(days).reindex(columns=HOURS)
    measured = m.notna().any(axis=1).to_numpy()
    m = m[measured | (days > days[measured].max())]
    m = m.shift(2).rolling(7, min_periods=3).median().reindex(days).to_numpy()
    return e1775 * m[days.get_indexer(t.d), t.h]


# ------------------------------------------------------------------ blend
def pool_frame(members: pd.DataFrame, pool: str) -> pd.DataFrame:
    C = members[list(POOLS[pool])].copy()
    if "ree" in C:
        C["ree"] = C["ree"].fillna(C["kf"])
    return C


def blend(members: pd.DataFrame, pool: str, y: pd.Series, end) -> tuple[pd.Series, dict[str, pd.DataFrame]]:
    """(blend 2021-04..end, {block of hours: monthly weights}).  The weights of a month read days <= `fit_end`."""
    C = pool_frame(members, pool)
    loc = C.index.tz_convert(TZ)
    date, parts, W = pd.to_datetime(loc.date), [], {}
    for name, (a, b) in BLOCKS.items():
        k = np.asarray((loc.hour >= a) & (loc.hour <= b))
        p, W[name], _ = blend_frame(C[k], y.reindex(C.index)[k], date[k], BLEND_FROM, str(end))
        parts.append(p)
    return pd.concat(parts).sort_index(), W


def weigh(members: pd.DataFrame, pool: str, weights: dict[str, dict[str, float]]) -> pd.Series:
    """Blend of the hours of one month with that month's weights."""
    C = pool_frame(members, pool)
    hour = C.index.tz_convert(TZ).hour
    out = pd.Series(np.nan, index=C.index)
    for name, (a, b) in BLOCKS.items():
        k = np.asarray((hour >= a) & (hour <= b))
        out[k] = C[k].to_numpy() @ np.array([weights[name][c] for c in POOLS[pool]])
    return out


# ------------------------------------------------------------------ first six hours: r3's own 23:50 issue
def fit_mix(p: pd.Series, r3: pd.DataFrame, y: pd.Series, month) -> dict[int, float]:
    """Weight of r3 per horizon for `month`; r3: columns r3 (MW) and h (1..6), indexed by target hour.  All 0 with
    fewer than 80 days of history."""
    zero = dict.fromkeys(range(1, 7), 0.0)
    a = pd.Period(month, "M").start_time
    if pd.Period(month, "M") < pd.Period(MIX_FROM, "M"):
        return zero
    d = r3.assign(p=p.reindex(r3.index), y=y.reindex(r3.index)).dropna()
    day = pd.to_datetime(d.index.tz_convert(TZ).date)
    d = d[(day <= fit_end(month)) & (day >= a - pd.DateOffset(months=MIX_MONTHS)) & ~left_out(d.index)]
    if len(set(d.index.tz_convert(TZ).date)) < MIX_MIN_DAYS:
        return zero
    out = {}
    for h, x in d.groupby("h"):
        e = [np.abs(x.p + w * (x.r3 - x.p) - x.y).mean() for w in MIX_GRID]
        out[int(h)] = float(MIX_GRID[int(np.argmin(e))])
    return zero | out


def mix(p: pd.Series, r3: pd.DataFrame, weights: dict[int, float]) -> pd.Series:
    """p with r3's share on the hours r3 covers."""
    d = r3[r3.index.isin(p.dropna().index)].dropna()
    out = p.copy()
    out[d.index] = p[d.index] + d.h.map(weights) * (d.r3 - p[d.index])
    return out
