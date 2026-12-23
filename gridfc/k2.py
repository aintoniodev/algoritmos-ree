"""The seven calendar columns of PREREG-6, appended to the design of the Kalman ridge and of the ridge bag
(gridfc.regridge.packed(k2=True); members k2_kalman and k2_ridge of gridfc.stack).

  ret_xmas, ret_easter, ret_sep   the same weekday one week earlier (the reference the ridges read) was inside a leave
                                  period and D is not: 8-14 January; the week after Easter Monday; 1-7 September
  ret_hol7   share of people for whom D-7 was a holiday and D is not (weekdays)
  twilight   share of people in civil twilight during the hour (sun between -0.833 and -6 degrees)
  dark_sun   share of people with the sun below the horizon during the hour
  munhol     share of people whose municipality has a local holiday, on a weekday that is not already a regional
             holiday, from the official lists of seven regions (30.5 of the 44.5 M peninsular inhabitants), over 0.02

Every column is a function of the target date and hour and of lists published before the year starts: nothing measured
is read.  The lists are in gridfc/municipal_holidays.csv (built by tools/municipal_holidays.py, with the official
source of every region-year in its header).

Years without a list.  Years before the first list of a region (training rows only: every scored year has its list)
take the dates of the first list moved to the same day and month, as in the research build.  A later year without a
list has share 0 for that region: nothing is guessed, and gridfc.live warns (`missing_lists`).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .calendar import _region_cal, holiday_table
from .data import TZ

HERE = Path(__file__).resolve().parent
LISTS, PROVINCES = HERE / "municipal_holidays.csv", HERE / "provinces.csv"
REGIONS = ("CT", "PV", "AS", "AN", "MD", "GA", "AR")     # summation order of the research build
PENINSULA_M = 44.5                                       # million inhabitants
MUN_SCALE = 0.02
COLUMNS = ("ret_xmas", "ret_easter", "ret_sep", "ret_hol7", "twilight", "dark_sun", "munhol")
PAD = pd.Timedelta(days=40)


# ------------------------------------------------------------------ municipal holidays
@lru_cache(maxsize=None)
def _lists() -> pd.DataFrame:
    return pd.read_csv(LISTS, comment="#", parse_dates=["date"], index_col="date")


def listed_years(lists: pd.DataFrame, region: str) -> list[int]:
    s = lists[region]
    return sorted(set(s.index.year[s.values > 0]))


def missing_lists(year: int, lists: pd.DataFrame | None = None) -> list[str]:
    """Regions whose municipal holidays of `year` are not in the file (share 0 that year)."""
    lists = _lists() if lists is None else lists
    return [r for r in REGIONS if year not in listed_years(lists, r)]


def municipal_share(days: pd.DatetimeIndex, lists: pd.DataFrame | None = None) -> np.ndarray:
    """Peninsular share of people with a local holiday on a weekday that is not a regional holiday."""
    lists = _lists() if lists is None else lists
    years = tuple(range(days[0].year, days[-1].year + 1))
    weekday = days.dayofweek.values < 5
    total = 0
    for r in REGIONS:
        s = lists[r]
        have = listed_years(lists, r)
        cal = _region_cal(r, years)
        regional = np.array([d.date() in cal for d in days])
        pop = s.reindex(days).fillna(0.0).values.astype(float)
        early = days.year < have[0] if have else np.zeros(len(days), bool)
        if early.any():                                  # training rows older than the region's first list
            first = s[s.index.year == have[0]]
            first = first.groupby(first.index.strftime("%m-%d")).sum()
            pop[early] = first.reindex(days[early].strftime("%m-%d")).fillna(0.0).values
        total = total + pop * (weekday & ~regional) / 1e6
    return total / PENINSULA_M


# ------------------------------------------------------------------ return from leave
def _week_earlier(v: np.ndarray) -> np.ndarray:
    return np.r_[np.zeros(7, v.dtype), v[:-7]]


def daily(days: pd.DatetimeIndex) -> pd.DataFrame:
    """The daily columns on a run of consecutive dates (the first 7 lack their D-7)."""
    ht = holiday_table(str(days[0].date()), str(days[-1].date()))
    hol, easter = ht.hol_frac.values, ht.easter_off.values
    xmas = ht.xmas.values > 0                            # 22 December .. 7 January
    holy = (easter >= -6) & (easter <= 1)                # Monday of Holy Week .. Easter Monday
    august = days.month.values == 8
    return pd.DataFrame({"ret_xmas": (_week_earlier(xmas) & ~xmas).astype(float),
                         "ret_easter": (_week_earlier(holy) & ~holy).astype(float),
                         "ret_sep": (_week_earlier(august) & ~august).astype(float),
                         "ret_hol7": _week_earlier(hol) * (1 - hol) * (days.dayofweek.values < 5),
                         "munhol": municipal_share(days) / MUN_SCALE}, index=days)


# ------------------------------------------------------------------ daylight
def _elevation(t: pd.DatetimeIndex, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Solar elevation (degrees) at UTC times x places (NOAA low-accuracy formulas)."""
    hr = t.hour.values + t.minute.values / 60.0
    g = 2 * np.pi / 365.0 * (t.dayofyear.values - 1 + (hr - 12) / 24.0)
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    solar = hr[:, None] * 60 + eot[:, None] + 4 * lon[None, :]                    # true solar time, minutes
    ha = np.deg2rad(solar / 4.0 - 180.0)
    la = np.deg2rad(lat)[None, :]
    cosz = np.sin(la) * np.sin(dec)[:, None] + np.cos(la) * np.cos(dec)[:, None] * np.cos(ha)
    return 90.0 - np.rad2deg(np.arccos(np.clip(cosz, -1, 1)))


def daylight(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Population-weighted share of each hour after sunset, and in civil twilight (4 instants per hour)."""
    p = pd.read_csv(PROVINCES, comment="#", dtype={"code": str})
    w = (p.population / p.population.sum()).values
    dark, civil = np.zeros(len(idx)), np.zeros(len(idx))
    for minute in (7, 22, 37, 52):
        el = _elevation(idx + pd.Timedelta(minutes=minute), p.lat.values, p.lon.values)
        dark += (el < -0.833) @ w / 4
        civil += (el < -6.0) @ w / 4
    return pd.DataFrame({"twilight": dark - civil, "dark_sun": dark}, index=idx)


# ------------------------------------------------------------------ design columns
def columns(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """The seven columns on an hourly UTC index, as the ridges read them."""
    date = idx.tz_convert(TZ).tz_localize(None).normalize()
    d = daily(pd.date_range(date.min() - PAD, date.max() + PAD, freq="D")).reindex(date)
    d.index = idx
    return pd.concat([d, daylight(idx)], axis=1)[list(COLUMNS)].astype("float32")
