"""The issue cut of the midnight forecast: what may be read at D-1 23:50 Europe/Madrid, and the audit that enforces it.

  demand    5-minute samples stamped <= 23:35 of D-1 (the 15-minute rule of gridfc_intraday).  The last complete hour
            is therefore 22:00-22:59; hour 23 of D-1 is never read, `night23` estimates it from its first samples, and
            the Kalman filter assimilates its measured value one day later (gridfc_midnight.kalman).
  weather   24 h-lead forecasts (Open-Meteo previous_day1) except for 18-22 UTC of D, whose run (18Z of D-1) is not
            out yet: those hours keep the 48 h-lead forecast (`late`).
  K2, its MLP and LightGBM members, ESIOS 1775   as issued on the morning of D-1; nothing about days after D.

`audit` raises LeakError if the dataset handed to the model holds anything newer.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from gridfc.data import TZ
from gridfc.dataset import OBS_MARGIN_H, Dataset, LeakError

LAST_SAMPLE = "23:35"  # newest 5-minute sample read, local time of D-1
LAST_HOUR = 22  # last complete local hour of D-1
MIN_NIGHT_SAMPLES = 2


def at(day, hm: str) -> pd.Timestamp:
    """Local wall-clock time `hm` of `day`, as UTC (23:xx and 00:00 never fall in a clock change in Madrid)."""
    return pd.Timestamp(f"{pd.Timestamp(day).date()} {hm}").tz_localize(TZ).tz_convert("UTC")


def eve(target) -> dt.date:
    return (pd.Timestamp(target) - pd.Timedelta(days=1)).date()


def issue_time(target) -> pd.Timestamp:
    return at(eve(target), "23:50")


def deadline(target) -> pd.Timestamp:
    """An issue counts as on time if its commit is strictly earlier than this (00:00 of D)."""
    return at(target, "00:00")


def sample_cut(target) -> pd.Timestamp:
    return at(eve(target), LAST_SAMPLE)


def day_end(target) -> pd.Timestamp:
    return at(pd.Timestamp(target) + pd.Timedelta(days=1), "00:00")


# ------------------------------------------------------------------ hour 23 of D-1
def _minutes(hm: str) -> int:
    return int(hm[:2]) * 60 + int(hm[3:])


def night23(real5: pd.Series, first="23:00", last=LAST_SAMPLE) -> pd.Series:
    """By local date d: estimated mean demand of hour 23 of d = mean of its samples first..last times the median over
    d-1..d-14 of (the whole hour / the same mean).  NaN with fewer than 2 samples or in a blackout."""
    s = real5[real5 > 5000]
    loc = s.index.tz_convert(TZ)
    hm = loc.hour * 60 + loc.minute
    a = np.asarray((hm >= _minutes(first)) & (hm <= _minutes(last)))
    b = np.asarray(hm >= 23 * 60)
    g = s[a].groupby(pd.to_datetime(loc[a].date))
    part = g.mean().where(g.count() >= MIN_NIGHT_SAMPLES)
    g = s[b].groupby(pd.to_datetime(loc[b].date))
    whole = g.mean().where(g.count() >= 6)
    days = pd.date_range(part.index.min(), part.index.max(), freq="D")
    part, whole = part.reindex(days), whole.reindex(days)
    return (part * (whole / part).shift(1).rolling(14, min_periods=5).median()).rename("n23")


def night_pair(real5: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(estimate from 23:00-23:35, estimate from 23:25-23:35 only)."""
    return night23(real5), night23(real5, first="23:25")


# ------------------------------------------------------------------ weather
def late(idx: pd.DatetimeIndex) -> np.ndarray:
    """Hours of every local day D whose 24 h-lead value comes from the 18Z run of D-1: 18-22 UTC of D."""
    local_day = np.asarray(idx.tz_convert(TZ).tz_localize(None).normalize())
    return np.asarray(idx.hour >= 18) & (np.asarray(idx.tz_localize(None).normalize()) == local_day)


# ------------------------------------------------------------------ audit
def audit(ds: Dataset, target, real5: pd.Series, weather48: pd.DataFrame, series: dict[str, pd.Series]) -> None:
    """Raise LeakError if the inputs of the forecast of `target` hold anything the 23:50 issue cannot know.

    real5: the 5-minute demand handed to the model; weather48: the 48 h-lead city frame before the 24 h-lead values
    were put in; series: forecasts issued by others (K2, its members, 1775), which may not reach past D."""
    cut, end, h23 = sample_cut(target), day_end(target), at(eve(target), "23:00")
    bad = []
    if (real5.index > cut).any():
        bad.append(f"5-minute demand stamped after {LAST_SAMPLE}")
    if ds.y_raw[ds.index >= h23].notna().any():
        bad.append("hourly demand from hour 23 of the eve on")
    if len(ds.m9) and pd.Timestamp(ds.m9.index.max()) > pd.Timestamp(eve(target)):
        bad.append("morning demand of the target day")
    if ds.obs[ds.index > cut - pd.Timedelta(hours=OBS_MARGIN_H)].notna().any().any():
        bad.append(f"latest-run weather newer than the cut - {OBS_MARGIN_H} h")
    if (ds.index >= end).any():
        bad.append("rows after the target day")
    k = late(ds.index)
    if not ds.weather[k].equals(weather48.reindex(ds.index)[k]):
        bad.append("24 h-lead weather of a run not published at the cut")
    bad += [f"{name} beyond the target day" for name, s in series.items() if (s.dropna().index >= end).any()]
    if bad:
        raise LeakError(f"data newer than the 23:50 issue of {target}: " + "; ".join(bad))
