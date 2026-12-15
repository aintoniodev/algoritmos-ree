"""Leakage-safe feature builder for the day-ahead problem.

Row = one target hour T (UTC) of local (Europe/Madrid) date D.  Issue time E(D) = (D-1) 10:00 Madrid.
  * demand   : hourly values only for hours whose START is <= E - 2 h (D-1 08:00 local; complete at 09:00).
               Enforced in `lag()` / `lag_local()` (hourly lags), `_day_map(k >= 2)` (whole past days) and the
               D-1 morning block (local hours 0..8 only).  Plus `ds.m9`: 5-minute samples of D-1 stamped
               09:00..09:35 local (published by REE ~7-17 min after their timestamp, i.e. before 10:00).
  * obs-like weather (stitched latest NWP runs) only for valid times <= E - 8 h.
  * weather  : archived 48 h-lead forecasts with valid time <= end of day D.  A value valid at T was issued
               at or before T - 48 h, i.e. before D-1 00:00 local for every hour of D.
  * calendar : deterministic functions of the date.
tests/test_leakage.py perturbs everything these rules forbid and asserts features/predictions do not move.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .calendar import holiday_table
from .data import TZ
from .dataset import CITY_NAMES, DEMAND_MARGIN_H, EMISSION_HOUR_LOCAL, OBS_MARGIN_H, Dataset

META = ("y", "valid", "date", "ref")
# From this local date REE's real-time "Real" demand includes its estimate of behind-the-meter solar
# self-consumption (the series jumps by up to 5 GW at midday against "Programada"; see RESULTS.md).  The flag
# is a fact about the definition of the target, known in operation from the day REE made the change.
SELF_CONSUMPTION_SINCE = pd.Timestamp("2025-12-11")
MORNING_LAST_HOUR = 8


@dataclass(frozen=True)
class FeatureConfig:
    holidays: str = "full"          # "none" | "national" | "full" (regional pop-weighted, bridges, Easter, Xmas)
    temp: str = "blend"             # "none" | "madrid" (GFS, one point) | "gfs" (pop-weighted) | "blend" (multi-model)
    temp_dyn: bool = True           # thermal inertia + deltas against the days the lags come from
    degree_days: bool = True
    city_temps: bool = True
    wx_extra: bool = True           # radiation, cloud, humidity, wind, precipitation
    morning: bool = True            # D-1 00:00-08:59 profile (newest information at issue time)
    day_levels: bool = True
    relative: bool = True           # demand features and target divided by `ref` (mean of days D-8..D-2)
    lags: tuple = (48, 72, 96, 120, 144, 168, 192, 336, 504, 672)   # hours
    local_lags: bool = True         # lags by local wall-clock days (aligned across DST changes) instead of UTC hours
    similar_day: bool = False       # same hour on the most recent Sunday / Saturday (<= D-2)
    yearly: bool = False            # profile shape of the same weekday one year earlier
    obs_wx: bool = False            # deltas of the forecast for D against obs-like weather of the lag days
    m9: bool = False                # D-1 09:00-09:35 from the 5-minute series (newest measurement at issue time)
    blocks: bool = False            # night / morning / midday / evening levels of D-2, D-3, D-7
    trend: bool = False             # calendar time in years (lets trees separate eras; BTM solar drift)
    nwp_members: bool = False       # ECMWF/ICON/ARPEGE as differences against GFS (they only exist from 2024-02)
    regime: bool = False            # 1 from SELF_CONSUMPTION_SINCE on (REE's "Real" then includes self-consumed solar)

    def but(self, **kw):
        return replace(self, **kw)


def _row_cutoffs(ds: Dataset, margin_h: int) -> pd.Series:
    """Per row: issue time of the row's target day minus `margin_h` hours (naive UTC).  Same values as
    dataset.demand_cutoff / obs_cutoff called date by date, computed once per distinct date: 10:00 Madrid is
    never inside a DST gap or overlap, so the whole array localizes at once."""
    u = pd.unique(ds.date.values)
    loc = pd.DatetimeIndex(pd.to_datetime(u)) - pd.Timedelta(days=1) + pd.Timedelta(hours=EMISSION_HOUR_LOCAL)
    cut = loc.tz_localize(TZ).tz_convert("UTC").tz_localize(None) - pd.Timedelta(hours=margin_h)
    return pd.Series(cut.values[pd.Index(u).get_indexer(ds.date.values)], index=ds.index)


def cutoff_times(ds: Dataset) -> pd.Series:
    """Per row: newest demand hour-start usable for that row's target day (naive UTC)."""
    return _row_cutoffs(ds, DEMAND_MARGIN_H)


def lag(y: pd.Series, hours: int, cut: pd.Series) -> pd.Series:
    """y(T - hours); NaN when that hour starts after the cut-off of row T."""
    src = (y.index - pd.Timedelta(hours=hours)).tz_localize(None)
    return y.shift(hours).where(src.values <= cut.values)


class _LocalClock:
    """What every local-day lag of one dataset shares: the local wall-clock index (first pass of the repeated
    autumn hour kept), the D-1 08:00 limit of each row and the UTC cut-offs.  Built once per feature frame."""

    def __init__(self, ds: Dataset, cut: pd.Series = None, D: pd.DatetimeIndex = None):
        self.index = ds.index
        self.loc = ds.index.tz_convert(TZ).tz_localize(None)
        first = ~self.loc.duplicated(keep="first")
        self.uniq, self.pos = self.loc[first], np.flatnonzero(first)
        D = pd.to_datetime(ds.date.values) if D is None else D
        self.limit = (D - pd.Timedelta(days=1) + pd.Timedelta(hours=MORNING_LAST_HOUR)).values
        self.cut = cutoff_times(ds) if cut is None else cut

    def lag(self, y: pd.Series, days: int) -> pd.Series:
        assert y.index is self.index or y.index.equals(self.index)
        src = self.loc - pd.Timedelta(days=days)
        k = self.uniq.get_indexer(src)
        yv = y.values
        v = pd.Series(np.where(k >= 0, yv[self.pos[np.maximum(k, 0)]], np.nan), index=y.index)
        v = v.where(src.values <= self.limit)
        return v.fillna(lag(y, 24 * days, self.cut))


def lag_local(y: pd.Series, days: int, ds: Dataset, clock: _LocalClock = None) -> pd.Series:
    """y at the same local wall-clock hour `days` days earlier; NaN if that hour starts after D-1 08:00 local.
    Falls back to the UTC-hour lag where the local hour does not exist (spring DST change)."""
    return (clock or _LocalClock(ds)).lag(y, days)


def _day_map(daily, dates, k: int):
    """daily[D - k days] broadcast to rows (daily is indexed by naive local date)."""
    assert k >= 2, "whole-day aggregates are only complete at issue time for D-2 and older"
    D = dates if isinstance(dates, pd.DatetimeIndex) else pd.to_datetime(dates.values)
    return daily.reindex(D - pd.Timedelta(days=k)).values


def build_features(ds: Dataset, cfg: FeatureConfig = FeatureConfig()) -> pd.DataFrame:
    idx, y = ds.index, ds.y
    cut = cutoff_times(ds)
    tl = idx.tz_convert(TZ)
    D = pd.to_datetime(ds.date.values)
    clock = _LocalClock(ds, cut, D)
    memo: dict[int, pd.Series] = {}

    def lag_d(days):          # local-day lag of y, computed once per distance
        if days not in memo:
            memo[days] = clock.lag(y, days)
        return memo[days]
    F: dict[str, np.ndarray] = {}
    mw: list[str] = []   # columns expressed in MW (divided by ref when cfg.relative)

    # ---------------- calendar ----------------
    F["hour"] = tl.hour.values
    F["dow"] = tl.dayofweek.values
    doy = tl.dayofyear.values
    F["doy_sin"], F["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    F["doy"] = doy
    if cfg.holidays != "none":
        ht = holiday_table(str((D.min() - pd.Timedelta(days=40)).date()), str((D.max() + pd.Timedelta(days=40)).date()))
        cols = ["hol_nat"] if cfg.holidays == "national" else list(ht.columns)
        for c in cols:
            F[c] = ht[c].reindex(D).values
        base = "hol_nat" if cfg.holidays == "national" else "hol_frac"
        for k in (1, 2, 7, 8, 14):   # day type of the days the demand lags come from
            F[f"{base}_m{k}"] = ht[base].reindex(D - pd.Timedelta(days=k)).values
        F[f"{base}_p1"] = ht[base].reindex(D + pd.Timedelta(days=1)).values

    # ---------------- demand ----------------
    yd = y.groupby(D).mean()
    ref = pd.concat([pd.Series(_day_map(yd, D, k)) for k in range(2, 9)], axis=1).mean(axis=1, skipna=False).values
    for L in cfg.lags:
        F[f"lag_{L}"] = (lag_d(L // 24) if cfg.local_lags else lag(y, L, cut)).values; mw.append(f"lag_{L}")
    l24 = lag_d(1) if cfg.local_lags else lag(y, 24, cut)
    F["lag_24"] = l24.values; mw.append("lag_24")
    wk = np.column_stack([F[f"lag_{l}"] for l in (168, 336, 504, 672) if f"lag_{l}" in F])
    F["lag_wk_mean"], F["lag_wk_min"], F["lag_wk_max"] = wk.mean(1), wk.min(1), wk.max(1)
    mw += ["lag_wk_mean", "lag_wk_min", "lag_wk_max"]
    if cfg.day_levels:
        ydmin, ydmax = y.groupby(D).min(), y.groupby(D).max()
        for k in (2, 3, 7, 8, 14):
            F[f"dmean_m{k}"] = _day_map(yd, D, k); mw.append(f"dmean_m{k}")
        F["dmin_m2"], F["dmax_m2"] = _day_map(ydmin, D, 2), _day_map(ydmax, D, 2)
        F["dmin_m7"], F["dmax_m7"] = _day_map(ydmin, D, 7), _day_map(ydmax, D, 7)
        mw += ["dmin_m2", "dmax_m2", "dmin_m7", "dmax_m7"]
        ref_prev = pd.concat([pd.Series(_day_map(yd, D, k)) for k in range(9, 16)], axis=1).mean(axis=1).values
        F["ref_trend"] = ref / ref_prev
        F["ref_yoy"] = ref / pd.concat([pd.Series(_day_map(yd, D, k)) for k in range(362, 369)], axis=1).mean(axis=1).values
    if cfg.similar_day:
        Lk = np.column_stack([lag_d(k).values for k in range(2, 9)])     # columns: 2..8 days back
        dow = tl.dayofweek.values
        for nm, k in (("lag_sun", (dow + 1) % 7), ("lag_sat", (dow + 2) % 7)):
            k = np.where(k < 2, k + 7, k)
            F[nm] = Lk[np.arange(len(idx)), k - 2]; mw.append(nm)
    if cfg.yearly:
        ly = np.nanmean(np.column_stack([lag_d(k).values for k in (357, 364, 371)]), axis=1)
        ref_y = pd.concat([pd.Series(_day_map(yd, D, k)) for k in range(361, 368)], axis=1).mean(axis=1).values
        F["lag_y1_rel"] = ly / ref_y
    if cfg.morning:
        # D-1 local hours 0..8 (hour-start <= 08:00 local = issue time - 2 h)
        lh = tl.hour.values
        mm = lh <= MORNING_LAST_HOUR
        piv = pd.DataFrame({"d": D[mm], "h": lh[mm], "v": y.values[mm]}).pivot_table(index="d", columns="h", values="v", aggfunc="mean")
        key1, key8, key2 = D - pd.Timedelta(days=1), D - pd.Timedelta(days=8), D - pd.Timedelta(days=2)
        for h in (0, 3, 5, 6, 7, 8):
            F[f"mor_h{h}"] = piv[h].reindex(key1).values; mw.append(f"mor_h{h}")
        m1, m8, m2 = (piv.mean(axis=1).reindex(k).values for k in (key1, key8, key2))
        F["mor_mean"] = m1; mw.append("mor_mean")
        F["mor_wow"] = m1 / m8                       # week-over-week momentum seen on the morning of D-1
        F["mor_dod"] = m1 / m2
        F["mor_ramp"] = piv[8].reindex(key1).values / piv[4].reindex(key1).values
        F["mor_ramp_m8"] = piv[8].reindex(key8).values / piv[4].reindex(key8).values
        # same weekday last week, scaled by the momentum: a strong naive forecast
        if "lag_168" in F:
            F["lag_168_mom"] = F["lag_168"] * F["mor_wow"]; mw.append("lag_168_mom")

    if cfg.m9:
        m9 = ds.m9
        a1, a2, a8 = (m9.reindex(D - pd.Timedelta(days=k)).values for k in (1, 2, 8))
        F["m9"] = a1; mw.append("m9")
        F["m9_wow"], F["m9_dod"] = a1 / a8, a1 / a2
        if cfg.morning:
            F["m9_ramp"] = a1 / piv[8].reindex(key1).values
            F["m9_ramp_m8"] = a8 / piv[8].reindex(key8).values
            F["m9_ramp_chg"] = F["m9_ramp"] / F["m9_ramp_m8"]
        if "lag_168" in F:
            F["lag_168_m9"] = F["lag_168"] * F["m9_wow"]; mw.append("lag_168_m9")
    if cfg.blocks:
        lh = tl.hour.values
        for nm, (h0, h1) in (("night", (1, 5)), ("mpeak", (8, 10)), ("midday", (12, 16)), ("eve", (19, 22))):
            sel = (lh >= h0) & (lh <= h1)
            b = y[sel].groupby(D[sel]).mean()
            for k in (2, 3, 7):
                F[f"blk_{nm}_m{k}"] = _day_map(b, D, k); mw.append(f"blk_{nm}_m{k}")
        for k in (2, 3, 7):
            F[f"dip_m{k}"] = F[f"blk_midday_m{k}"] / F[f"blk_mpeak_m{k}"]
            F[f"evr_m{k}"] = F[f"blk_eve_m{k}"] / F[f"blk_mpeak_m{k}"]
    if cfg.regime:
        F["regime"] = (D >= SELF_CONSUMPTION_SINCE).astype(float)
    if cfg.trend:
        F["t_years"] = ((D - pd.Timestamp("2019-01-01")).days / 365.25).values

    # ---------------- weather: 48 h-lead archived forecasts valid <= end of D ----------------
    wx = ds.wx
    if cfg.temp != "none":
        t = {"blend": wx["t_blend"], "gfs": wx["t_gfs"], "madrid": wx["tcg_madrid"]}[cfg.temp]
        F["temp"] = t.values
        td = t.groupby(D).agg(["mean", "min", "max"])
        for k in ("mean", "min", "max"):
            F[f"temp_d{k}"] = td[k].reindex(D).values
        if cfg.temp_dyn:
            F["temp_m24"] = t.shift(24).values
            F["temp_ma72"] = t.rolling(72, min_periods=48).mean().values     # valid times <= T
            F["temp_ma168"] = t.rolling(168, min_periods=120).mean().values
            for k in (1, 2, 7):
                F[f"temp_dmean_m{k}"] = td["mean"].reindex(D - pd.Timedelta(days=k)).values
                F[f"temp_dlt_m{k}"] = F["temp"] - t.shift(24 * k).values
            F["temp_dlt_ref"] = F["temp_dmean"] - pd.concat(
                [pd.Series(td["mean"].reindex(D - pd.Timedelta(days=k)).values) for k in range(2, 9)], axis=1).mean(axis=1).values
        if cfg.degree_days and cfg.temp != "madrid":
            sfx = "" if cfg.temp == "blend" else "_gfs"
            for v in ("hdd", "cdd"):
                s = wx[v + sfx]
                F[v] = s.values
                dm = s.groupby(D).mean()
                F[f"{v}_d"] = dm.reindex(D).values
                F[f"{v}_d_dlt7"] = F[f"{v}_d"] - dm.reindex(D - pd.Timedelta(days=7)).values
                F[f"{v}_d_dlt2"] = F[f"{v}_d"] - dm.reindex(D - pd.Timedelta(days=2)).values
        if cfg.city_temps and cfg.temp != "madrid":
            pre = "tc_" if cfg.temp == "blend" else "tcg_"
            for c in CITY_NAMES[:8]:
                F[f"t_{c}"] = wx[pre + c].values
    if cfg.wx_extra and cfg.temp != "none":
        b = "_blend" if cfg.temp == "blend" else "_gfs"
        F["sw"], F["cc"] = wx["sw" + b].values, wx["cc" + b].values
        F["sw_d"] = wx["sw" + b].groupby(D).transform("mean").values
        F["cc_d"] = wx["cc" + b].groupby(D).transform("mean").values
        F["sw_dlt7"] = F["sw"] - wx["sw" + b].shift(168).values
        for v in ("rh", "wind", "precip"):
            F[v] = wx[v].values
        if cfg.temp == "blend":
            F["t_spread"] = wx["t_spread"].values

    if cfg.nwp_members and cfg.temp != "none":
        for m in ("ecmwf", "icon", "meteofrance"):
            dlt = wx[f"t_{m}"] - wx["t_gfs"]
            F[f"dt_{m}"] = dlt.values
            F[f"dt_{m}_d"] = dlt.groupby(D).transform("mean").values
        F["dt_blend"] = (wx["t_blend"] - wx["t_gfs"]).values
        F["dsw_blend"] = (wx["sw_blend"] - wx["sw_gfs"]).values
        F["dcc_blend"] = (wx["cc_blend"] - wx["cc_gfs"]).values
    if cfg.obs_wx and cfg.temp != "none":
        # obs-like weather (stitched latest runs) of past days, valid time <= issue time - 8 h
        oc = _row_cutoffs(ds, OBS_MARGIN_H)
        ob = ds.obs
        od = ob.groupby(D).mean()                                   # daily means by local date (only D-2.. used)
        refw = lambda col: pd.concat([pd.Series(_day_map(od[col], D, k)) for k in range(2, 9)], axis=1).mean(axis=1).values
        F["dT_obs_m2"] = F["temp"] - lag(ob["t"], 48, oc).values
        F["dT_obs_m7"] = F["temp"] - lag(ob["t"], 168, oc).values
        F["dTd_obs_m2"] = F["temp_dmean"] - _day_map(od["t"], D, 2)
        F["dTd_obs_m7"] = F["temp_dmean"] - _day_map(od["t"], D, 7)
        F["dTd_obs_ref"] = F["temp_dmean"] - refw("t")
        F["tobs_ref"] = refw("t")
        F["fc_bias_m2"] = _day_map(od["t"], D, 2) - td["mean"].reindex(D - pd.Timedelta(days=2)).values
        if "hdd_d" in F:
            F["hdd_obs_ref"], F["cdd_obs_ref"] = F["hdd_d"] - refw("hdd"), F["cdd_d"] - refw("cdd")
        if "sw" in F:
            F["dsw_obs_m7"] = F["sw"] - lag(ob["sw"], 168, oc).values
            F["dsw_obs_m2"] = F["sw"] - lag(ob["sw"], 48, oc).values
            F["dswd_obs_ref"] = F["sw_d"] - refw("sw")
            F["dccd_obs_ref"] = F["cc_d"] - refw("cc")

    X = pd.DataFrame(F, index=idx)
    if cfg.relative:
        X[mw] = X[mw].div(ref, axis=0)
        X["ref_level"] = ref
    X["ref"] = ref if cfg.relative else 1.0
    X["y"] = ds.y_raw.values
    X["valid"] = ds.valid.values
    X["date"] = ds.date.values
    return X


def feature_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in META]
