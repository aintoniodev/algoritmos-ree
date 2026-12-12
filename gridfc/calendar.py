"""Calendar features: national + regional holidays (population-weighted), bridges, Easter."""
from __future__ import annotations

import datetime as dt
from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

# peninsular autonomous communities and population (millions)
REGIONS = {"AN": 8.5, "AR": 1.35, "AS": 1.0, "CB": 0.59, "CL": 2.38, "CM": 2.1, "CT": 7.9,
           "EX": 1.05, "GA": 2.7, "MC": 1.55, "MD": 6.9, "NC": 0.67, "PV": 2.2, "RI": 0.32, "VC": 5.3}
TOTAL = sum(REGIONS.values())


@lru_cache(maxsize=None)
def _region_cal(sub: str, years: tuple[int, ...]):
    return holidays.country_holidays("ES", subdiv=sub, years=list(years), language="es")


def holiday_table(start: str, end: str) -> pd.DataFrame:
    """Per local date: pop-weighted holiday fraction, national flag, etc. Depends only on the date."""
    days = pd.date_range(start, end, freq="D")
    years = tuple(range(days[0].year - 1, days[-1].year + 2))
    frac = np.zeros(len(days))
    for sub, pop in REGIONS.items():
        cal = _region_cal(sub, years)
        frac += pop * np.array([d.date() in cal for d in days])
    frac /= TOTAL
    df = pd.DataFrame({"hol_frac": frac}, index=days)
    df["hol_nat"] = (df.hol_frac > 0.97).astype(float)
    # Substantial regional (but not national) holidays
    df["hol_reg"] = np.where(df.hol_nat > 0, 0.0, df.hol_frac)
    dow = df.index.dayofweek
    work = (dow < 5)
    df["workday_frac"] = np.where(work, 1 - df.hol_frac, 0.0)  # share of population working
    # signed distance (days) to nearest national holiday, clipped
    nat_dates = df.index[df.hol_nat > 0].values
    arr = df.index.values
    dist = np.full(len(arr), 99.0)
    for i, d in enumerate(arr):
        if len(nat_dates):
            diffs = (nat_dates - d) / np.timedelta64(1, "D")
            j = np.argmin(np.abs(diffs))
            dist[i] = diffs[j]
    df["dist_nat_hol"] = np.clip(dist, -7, 7)
    # bridges: weekday working day squeezed next to a holiday
    h = df.hol_frac.values
    prev_h = np.r_[0, h[:-1]]
    next_h = np.r_[h[1:], 0]
    df["bridge"] = (((dow == 0) & (next_h > 0.5)) | ((dow == 4) & (prev_h > 0.5))).astype(float) * (1 - h)
    df["hol_prev"] = prev_h
    df["hol_next"] = next_h
    # Easter (Semana Santa): Holy Thursday = -3 days from Easter Sunday
    easter = {y: pd.Timestamp(holidays.utils.easter(y)) for y in years} if hasattr(holidays, "utils") and hasattr(holidays.utils, "easter") else {}
    if not easter:
        from dateutil.easter import easter as _e
        easter = {y: pd.Timestamp(_e(y)) for y in years}
    off = np.array([(d - easter[d.year]).days for d in days])
    df["easter_off"] = np.where(np.abs(off) <= 10, off, 99).astype(float)
    # Christmas/New-Year/August period markers
    m, d_ = df.index.month, df.index.day
    df["xmas"] = (((m == 12) & (d_ >= 22)) | ((m == 1) & (d_ <= 7))).astype(float)
    df["august"] = (m == 8).astype(float)
    # position inside the Christmas season: days since Dec 20 (0..19 for Dec 20..Jan 8), -1 elsewhere
    xd = np.where(m == 12, d_ - 20, np.where(m == 1, d_ + 11, -1))
    df["xmas_day"] = np.where((xd >= 0) & (xd <= 19), xd, -1).astype(float)
    # the largest regions separately (their load share differs from their population share)
    for sub in ("MD", "CT", "AN", "VC", "PV"):
        cal = _region_cal(sub, years)
        df[f"hol_{sub}"] = np.array([d.date() in cal for d in days], dtype=float)
    return df
