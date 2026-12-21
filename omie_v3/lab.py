"""Research engine for v3: one long table (origin, lead, hour) and walk-forward fits.

Development looks ONLY at the 2024 issues (`DEV`). The 2025-26 issues (`TEST`) are opened once, at the end.

What v1/v2 miss: they see the last price but not the weather that produced it. After a windy weekend the price is
near zero, and without the weekend's wind the model carries that collapse into the calm week that follows. Here
every price lag comes with the wind, sun and temperature of its own day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from omie import dataset as ds
from omie import model
from omie.data import AGGS_BY_VAR, ARCHIVE_START, WEATHER_VARS, hist_col, prev_col

DEV = [d for d in pd.date_range("2024-01-07", "2024-12-29", freq="W-SUN")]
TEST = [d for d in pd.date_range("2025-01-05", "2026-12-06", freq="W-SUN")]
LAGS = (0, 1, 2, 6, 7, 13, 20)


def weather_days(weather: pd.DataFrame) -> tuple[pd.DatetimeIndex, dict]:
    """(dates, {(var, agg, lead): days x 24}); lead 0 = the freshest forecast of a past day (lead 1 archive).

    Before the Previous Runs archive starts, the Historical Forecast API value fills in: a short-lead forecast made
    on or before its own day, so for a past day it was always known at the issue.
    """
    dates, cols, arr = ds._days_panel(weather)
    pos = {c: i for i, c in enumerate(cols)}
    out = {}
    for v in WEATHER_VARS:
        for a in AGGS_BY_VAR[v]:
            h = arr[:, pos[hist_col(v, a)], :] if hist_col(v, a) in pos else np.full((len(dates), 24), np.nan)
            for k in range(1, 7):
                c = prev_col(v, a, k)
                m = arr[:, pos[c], :] if c in pos else np.full((len(dates), 24), np.nan)
                before = np.asarray(dates < pd.Timestamp(ARCHIVE_START[v]))[
                    :, None
                ]  # never fill later gaps: that would leak
                out[(v, a, k)] = np.where(np.isfinite(m) | ~before, m, h)
            out[(v, a, 0)] = out[(v, a, 1)]
    return dates, out


def build(prices: pd.Series, weather: pd.DataFrame, omip: pd.DataFrame, origins: pd.DatetimeIndex) -> pd.DataFrame:
    """Long feature table. Training rows use the target week's settlement, evaluated Sundays the issue-time one."""
    origins = pd.DatetimeIndex(origins)
    n, L, H = len(origins), 7, 24
    shape = (n, L, H)
    P = ds.to_days(prices)
    pd_, pm = P.index, P.to_numpy()
    wd, W = weather_days(weather)

    def day(dates, mat, when):
        pos = dates.get_indexer(when)
        r = np.full((len(when), 24), np.nan)
        r[pos >= 0] = mat[pos[pos >= 0]]
        return r

    f: dict[str, np.ndarray] = {}
    lead = np.broadcast_to(np.arange(1, 8)[None, :, None], shape)
    hour = np.broadcast_to(np.arange(24)[None, None, :], shape)
    f["origin"] = np.broadcast_to(origins.to_numpy()[:, None, None], shape)
    f["lead"], f["hour"] = lead, hour
    bro = lambda a: np.broadcast_to(a[:, None, :], shape)  # noqa: E731
    dm = lambda a: np.broadcast_to(np.nanmean(a, axis=1)[:, None, None], shape)  # noqa: E731
    with np.errstate(all="ignore"):
        hist = {j: day(pd_, pm, origins - pd.Timedelta(days=j)) for j in range(28)}
        for j in LAGS:
            f[f"p{j}"], f[f"pm{j}"] = bro(hist[j]), dm(hist[j])
        for w in (7, 14, 28):
            s = np.stack([hist[j] for j in range(w)])
            f[f"p_mean{w}"] = bro(np.nanmean(s, axis=0))
            f[f"pm_mean{w}"] = dm(np.nanmean(s, axis=0))
        f["pm_med14"] = dm(np.nanmedian(np.stack([hist[j] for j in range(14)]), axis=0))
        f["pm_max7"] = np.broadcast_to(
            np.nanmax(np.stack([np.nanmean(hist[j], axis=1) for j in range(7)]), axis=0)[:, None, None], shape
        )
        f["y"] = np.stack([day(pd_, pm, origins + pd.Timedelta(days=k)) for k in range(1, 8)], axis=1)
        f["p_wd"] = np.stack([day(pd_, pm, origins + pd.Timedelta(days=k - 7)) for k in range(1, 8)], axis=1)
        for v, a in sorted({(v, a) for v, a, _ in W}):  # fixed order: the trees depend on it
            tgt = np.stack(
                [day(wd, W[(v, a, min(k, 6))], origins + pd.Timedelta(days=min(k, 6))) for k in range(1, 8)], axis=1
            )
            nm = f"{v.split('_')[0]}_{a}"
            f[f"w_{nm}"] = tgt
            f[f"wd_{nm}"] = np.broadcast_to(np.nanmean(tgt, axis=2)[:, :, None], shape)
            past = {j: day(wd, W[(v, a, 0)], origins - pd.Timedelta(days=j)) for j in range(28)}
            m7 = np.nanmean(np.stack([past[j] for j in range(7)]), axis=0)
            m28 = np.nanmean(np.stack([past[j] for j in range(28)]), axis=0)
            f[f"w7_{nm}"], f[f"w28_{nm}"] = bro(m7), bro(m28)
            if a == "es":
                for j in LAGS:
                    f[f"wl{j}_{nm}"] = bro(past[j])
                    f[f"wlm{j}_{nm}"] = dm(past[j])
    # calendar
    t = (origins.to_numpy()[:, None] + np.arange(1, 8)[None, :] * np.timedelta64(1, "D")).reshape(-1)
    t = pd.DatetimeIndex(t)
    hol = ds._holiday_dates(t.min().year - 1, t.max().year + 1)
    b2 = lambda x: np.broadcast_to(np.asarray(x, float).reshape(n, L)[:, :, None], shape)  # noqa: E731
    f["dow"] = b2(t.day_of_week)
    f["is_hol"] = b2([d.date() in hol for d in t])
    f["pre_hol"] = b2([(d + pd.Timedelta(days=1)).date() in hol for d in t])
    f["post_hol"] = b2([(d - pd.Timedelta(days=1)).date() in hol for d in t])
    f["sat"], f["sun"], f["mon"] = b2(t.day_of_week == 5), b2(t.day_of_week == 6), b2(t.day_of_week == 0)
    f["xmas"] = b2([(d.month == 12 and d.day >= 23) or (d.month == 1 and d.day <= 6) for d in t])
    f["doy_s"], f["doy_c"] = (
        b2(np.sin(2 * np.pi * t.day_of_year / 365.25)),
        b2(np.cos(2 * np.pi * t.day_of_year / 365.25)),
    )
    # OMIP
    om = omip.copy()
    om.index = pd.DatetimeIndex(om.index).normalize()
    mondays = t - pd.to_timedelta(t.day_of_week, unit="D")
    settle = om["settle"].reindex(mondays).to_numpy(dtype=float)
    sess = pd.DatetimeIndex(om["session"].reindex(mondays))
    orep = np.repeat(origins.to_numpy(), L)
    is_sun = np.repeat(origins.day_of_week == 6, L)
    legal = ~is_sun | (sess.to_numpy() < orep)
    f["omip"] = b2(np.where(legal, settle, np.nan))
    df = pd.DataFrame({k: np.asarray(v).reshape(-1) for k, v in f.items()})
    df["target"] = df["origin"] + pd.to_timedelta(df["lead"], unit="D")
    return df


def load_table(end: str = "2026-12-06") -> pd.DataFrame:
    return build(ds.load_prices(), ds.load_weather(), ds.load_omip(), pd.date_range(model.TRAIN_START, end, freq="D"))


def mae(frame: pd.DataFrame, col: str = "yhat") -> float:
    return float((frame[col] - frame["y"]).abs().mean())
