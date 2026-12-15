"""Merged hourly dataset (UTC index) used by every model, plus the issue-time rules."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .data import (CITIES, EXTRA_MODELS, TZ, _flush_bundles, load_demand_hourly, load_weather, load_weather_extra,
                   load_real_5min, load_weather_gfs_day0, load_weather_jma)

BLACKOUT_DAYS = [pd.Timestamp("2025-04-28").date(), pd.Timestamp("2025-04-29").date()]
TRAIN_END = pd.Timestamp("2024-12-31").date()
VAL_START, VAL_END = pd.Timestamp("2025-01-01").date(), pd.Timestamp("2025-06-30").date()
TEST_START, TEST_END = pd.Timestamp("2025-07-01").date(), pd.Timestamp("2026-11-30").date()
EMISSION_HOUR_LOCAL = 10   # forecast for day D is issued at D-1 10:00 Europe/Madrid
DEMAND_MARGIN_H = 2        # newest usable demand hour STARTS at issue time - 2 h (08:00-08:59 local,
                           # complete at 09:00, one hour of publication slack before 10:00)
LAST_5MIN_LOCAL = "09:35"  # newest 5-minute sample used from the morning of D-1. REE publishes a sample ~7-17 min
                           # after its timestamp (measured on the live API, see RESULTS.md), so 09:35 is online by 10:00
OBS_MARGIN_H = 8           # stitched latest-run weather ("obs-like", lead 0..~6 h) only for valid times
                           # <= issue time - 8 h, so the run that produced it was published before issue time
CITY_NAMES = [c[0] for c in CITIES]
CITY_W = np.array([c[3] for c in CITIES], dtype=float) / sum(c[3] for c in CITIES)


def local_date(idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(idx.tz_convert(TZ).date, index=idx)


def emission_time(d) -> pd.Timestamp:
    """UTC issue time (D-1 10:00 Madrid) of the forecast for local target date d."""
    prev = pd.Timestamp(d) - pd.Timedelta(days=1)
    return (prev + pd.Timedelta(hours=EMISSION_HOUR_LOCAL)).tz_localize(TZ).tz_convert("UTC")


def demand_cutoff(d) -> pd.Timestamp:
    """Newest demand hour-start (UTC) that may be used to forecast local date d."""
    return emission_time(d) - pd.Timedelta(hours=DEMAND_MARGIN_H)


def obs_cutoff(d) -> pd.Timestamp:
    """Newest valid time (UTC) of stitched latest-run weather usable to forecast local date d."""
    return emission_time(d) - pd.Timedelta(hours=OBS_MARGIN_H)


@dataclass
class Dataset:
    demand: pd.DataFrame   # real, prevista, programada (raw hourly-mean MW, UTC)
    y: pd.Series           # demand for FEATURES: blackout/gaps replaced causally (older values only)
    y_raw: pd.Series       # measured demand (NaN where missing)
    valid: pd.Series       # usable as target / for scoring (measured and not a blackout day)
    weather: pd.DataFrame  # GFS 48h-lead forecast, MultiIndex (city, var)
    wx: pd.DataFrame       # population-weighted national series of 48h-lead forecasts (see build_wx)
    obs: pd.DataFrame      # population-weighted stitched latest-run forecasts (lead 0..~6 h); past days only
    date: pd.Series        # local date of each hour
    m9: pd.Series = None   # by local date: mean demand of the 5-min samples 09:00..09:35 local of that date

    @property
    def index(self):
        return self.demand.index


def morning9(real5: pd.Series) -> pd.Series:
    """Mean of the 5-minute samples stamped 09:00..LAST_5MIN_LOCAL (local time), by local date."""
    loc = real5.index.tz_convert(TZ)
    hm = loc.hour * 60 + loc.minute                       # same test as comparing "%H:%M" strings
    h1, m1 = map(int, LAST_5MIN_LOCAL.split(":"))
    m = np.asarray((hm >= 9 * 60) & (hm <= h1 * 60 + m1))
    g = real5[m].groupby(pd.to_datetime(loc[m].date))
    out = g.mean().where(g.count() >= 6)
    return out[~out.index.isin(pd.to_datetime(BLACKOUT_DAYS))]


def _causal_fill(s: pd.Series) -> pd.Series:
    """Fill NaN with the value one/two weeks earlier, then days earlier: past information only."""
    s = s.copy()
    for lag in (168, 336, 24, 48):
        s = s.fillna(s.shift(lag))
    return s.ffill()


def popw(m: pd.DataFrame) -> pd.Series:
    """Population-weighted mean over city columns (NaN unless every city is present)."""
    a = m[CITY_NAMES].values
    return pd.Series(np.where(np.isnan(a).any(axis=1), np.nan, np.nan_to_num(a) @ CITY_W), index=m.index)


def build_obs(jma: pd.DataFrame, g0: pd.DataFrame, idx) -> pd.DataFrame:
    """Stitched latest-run forecasts (GFS, JMA before 2021-04). Archived forecasts, not reanalysis."""
    jma, g0 = jma.reindex(idx), g0.reindex(idx)
    t = g0.xs("temperature_2m", axis=1, level=1)[CITY_NAMES].fillna(jma.xs("temperature_2m", axis=1, level=1)[CITY_NAMES])
    out = pd.DataFrame(index=idx)
    out["t"] = popw(t)
    out["hdd"], out["cdd"] = popw((15.5 - t).clip(lower=0)), popw((t - 21.0).clip(lower=0))
    out["sw"] = popw(g0.xs("shortwave_radiation", axis=1, level=1)[CITY_NAMES])
    out["cc"] = popw(g0.xs("cloud_cover", axis=1, level=1)[CITY_NAMES])
    return out


def build_wx(w: pd.DataFrame, jma: pd.DataFrame, extra: pd.DataFrame, idx) -> pd.DataFrame:
    """National weather series. Every input is a 48h-lead archived forecast (never reanalysis).
    GFS temperature is filled with JMA where the GFS archive has none (before 2021-04, 2023-12-30..2024-01-20)."""
    w, jma, extra = w.reindex(idx), jma.reindex(idx), extra.reindex(idx)
    tj = jma.xs("temperature_2m_previous_day2", axis=1, level=1)[CITY_NAMES]
    tg = w.xs("temperature_2m", axis=1, level=1)[CITY_NAMES].fillna(tj)
    out = pd.DataFrame(index=idx)
    out["t_gfs"] = popw(tg)
    temps = {"gfs": tg}
    for mdl in EXTRA_MODELS:
        temps[mdl.split("_")[0]] = extra[mdl].xs("temperature_2m", axis=1, level=1)[CITY_NAMES]
        out[f"t_{mdl.split('_')[0]}"] = popw(temps[mdl.split("_")[0]])
    stack = np.stack([t.values for t in temps.values()])
    allnan = np.isnan(stack).all(0)
    tb = pd.DataFrame(np.nanmean(np.where(allnan, 0, stack), axis=0), index=idx, columns=CITY_NAMES).where(~allnan)
    out["t_blend"] = popw(tb)
    out["t_spread"] = pd.Series(np.nanstd(stack, axis=0) @ CITY_W, index=idx).where(out["t_ecmwf"].notna())
    out["hdd"] = popw((15.5 - tb).clip(lower=0))
    out["cdd"] = popw((tb - 21.0).clip(lower=0))
    out["hdd_gfs"] = popw((15.5 - tg).clip(lower=0))
    out["cdd_gfs"] = popw((tg - 21.0).clip(lower=0))
    for c in CITY_NAMES:
        out[f"tc_{c}"] = tb[c]
        out[f"tcg_{c}"] = tg[c]
    for v, short in (("shortwave_radiation", "sw"), ("cloud_cover", "cc")):
        g = w.xs(v, axis=1, level=1)[CITY_NAMES]
        out[f"{short}_gfs"] = popw(g)
        st = np.stack([g.values] + [extra[m].xs(v, axis=1, level=1)[CITY_NAMES].values for m in EXTRA_MODELS])
        allnan = np.isnan(st).all(0)
        out[f"{short}_blend"] = popw(pd.DataFrame(np.nanmean(np.where(allnan, 0, st), axis=0), index=idx,
                                                  columns=CITY_NAMES).where(~allnan))
    for v, short in (("relative_humidity_2m", "rh"), ("wind_speed_10m", "wind"), ("precipitation", "precip"),
                     ("surface_pressure", "pres")):
        out[short] = popw(w.xs(v, axis=1, level=1)[CITY_NAMES])
    return out


class LeakError(AssertionError):
    """Data stamped after the issue time reached the dataset of a live forecast."""


@lru_cache(maxsize=2)
def load_dataset(end=None, asof=None) -> Dataset:
    """Backtest: `load_dataset()` (everything up to DATA_END).
    Live: `load_dataset(end=D, asof=t)` builds the frame through local day D from what is published at t:
    5-minute demand samples stamped after t are dropped, REE's own forecast and schedule are blanked, and
    stitched latest-run weather newer than t - OBS_MARGIN_H is blanked (those hours are still being replaced
    by newer runs)."""
    from concurrent.futures import ThreadPoolExecutor
    from .data import load_ree_5min
    with ThreadPoolExecutor(5) as ex:     # independent sources: their downloads / file reads overlap
        jobs = [ex.submit(f, *a) for f, a in ((load_ree_5min, (end,)), (load_weather, (end,)), (load_weather_jma, ()),
                                              (load_weather_extra, (end,)), (load_weather_gfs_day0, (end,)))]
        ree5, w_all, jma, extra, g0 = (j.result() for j in jobs)
    if asof is not None:
        ree5 = ree5[ree5.index <= asof].copy()
        ree5[[c for c in ree5.columns if c != "Real"]] = np.nan
    dem = load_demand_hourly(end, ree5).asfreq("1h")
    if end is not None:   # extend the hourly index to the last hour of local day `end`
        stop = (pd.Timestamp(end) + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC") - pd.Timedelta(hours=1)
        dem = dem.reindex(pd.date_range(dem.index[0], stop, freq="1h"))
    w = w_all.reindex(dem.index)
    wx = build_wx(w, jma, extra, dem.index)
    obs = build_obs(jma, g0, dem.index)
    if asof is not None:
        obs.loc[obs.index > asof - pd.Timedelta(hours=OBS_MARGIN_H), :] = np.nan
    date = local_date(dem.index)
    y_raw = dem["real"].copy()
    valid = y_raw.notna() & ~date.isin(BLACKOUT_DAYS)
    y = y_raw.copy()
    y[date.isin(BLACKOUT_DAYS).values] = np.nan
    y = _causal_fill(y)
    m9 = morning9(load_real_5min(end, ree5))
    _flush_bundles()
    ds = Dataset(dem, y, y_raw, valid, w, wx, obs, date, m9)
    if asof is not None:
        audit_asof(ds, asof)
    return ds


def audit_asof(ds: Dataset, asof) -> None:
    """Raise LeakError if `ds` holds anything stamped after `asof` (run on every live dataset)."""
    bad = []
    if ds.y_raw[ds.index > asof - pd.Timedelta(hours=1)].notna().any():
        bad.append("hourly demand of an hour that ends after the issue time")
    if len(ds.m9) and pd.Timestamp(ds.m9.index.max()) > pd.Timestamp(asof.tz_convert(TZ).date()):
        bad.append("5-minute demand of a later day")
    if ds.demand[[c for c in ds.demand.columns if c != "real"]].notna().any().any():
        bad.append("REE Prevista / Programada")
    if ds.obs[ds.index > asof - pd.Timedelta(hours=OBS_MARGIN_H)].notna().any().any():
        bad.append("latest-run weather newer than issue time - 8 h")
    if bad:
        raise LeakError("data newer than the issue time %s: %s" % (asof, "; ".join(bad)))


def days_in(ds: Dataset, start, end) -> list:
    return sorted({x for x in ds.date.unique() if start <= x <= end})
