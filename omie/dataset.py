"""Feature builder for the omie day-ahead price model.

`build(origins, leads)` returns one row per (origin, lead, local hour 0..23), vectorised over origins/leads.
`features(origin, lead)` is the single-origin/single-lead convenience wrapper.

Local days are 24-slot clock-hour rows (columns 0..23). `to_days` converts a real hourly UTC series to local
days (averaging the repeated hour on 25-hour days, interpolating the missing 2 a.m. hour on 23-hour days) and
`to_hours` converts a 24-column local-day matrix back to real UTC hours.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from omie.data import (
    AGGS_BY_VAR,
    ARCHIVE_START,
    DATA,
    WEATHER_VARS,
    hist_col,
    prev_col,
)

TZ = "Europe/Madrid"
EVAL_FIRST_MONDAY = pd.Timestamp("2025-01-06")
EVAL_LAST_MONDAY = pd.Timestamp("2026-12-07")
PRICE_LAGS = {
    "d0": 0,
    "d1": 1,
    "d2": 2,
    "d6": 6,
    "d7": 7,
    "d13": 13,
    "d20": 20,
}


@lru_cache(maxsize=8)
def _spring_dates(y0: int, y1: int) -> frozenset:
    """Europe/Madrid 23-hour days: last Sunday of March."""
    out = set()
    for y in range(y0, y1 + 1):
        d = pd.Timestamp(year=y, month=3, day=31)
        while d.day_of_week != 6:
            d -= pd.Timedelta(days=1)
        out.add(d)
    return frozenset(out)


def _days_panel(df: pd.DataFrame, tz: str = TZ) -> tuple[pd.DatetimeIndex, list, np.ndarray]:
    """DataFrame indexed by tz-aware hourly timestamps -> (local dates, columns, array days x cols x 24)."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("expected a DatetimeIndex")
    if df.index.tz is None:
        raise ValueError("expected a tz-aware index")
    cols = list(df.columns)
    if len(df) == 0:
        empty = np.empty((0, len(cols), 24), dtype="float64")
        return pd.DatetimeIndex([], dtype="datetime64[ns]"), cols, empty
    s = df.sort_index()
    loc = s.index.tz_convert(tz)
    days = loc.normalize().tz_localize(None)
    hours = loc.hour
    g = s.groupby([days, hours], sort=True).mean()
    p = g.unstack(level=1)
    full_dates = pd.date_range(days.min(), days.max(), freq="D")
    mi = pd.MultiIndex.from_product([cols, range(24)])
    p = p.reindex(index=full_dates, columns=mi)
    arr = p.to_numpy(dtype="float64", copy=True).reshape(len(full_dates), len(cols), 24)
    spring = full_dates.isin(_spring_dates(int(full_dates[0].year), int(full_dates[-1].year)))
    if spring.any():
        idx = np.where(spring)[0]
        h1, h2, h3 = arr[idx, :, 1], arr[idx, :, 2], arr[idx, :, 3]
        fill = (h1 + h3) / 2.0
        mask = np.isnan(h2) & ~np.isnan(fill)
        h2[mask] = fill[mask]
        arr[idx, :, 2] = h2
    return full_dates, cols, arr


def to_days(series: pd.Series) -> pd.DataFrame:
    """Real hourly UTC/tz-aware Series -> DataFrame of 24-column local days (index local dates 0..23 columns)."""
    if not isinstance(series, pd.Series):
        raise TypeError("to_days expects a pandas Series")
    df = series.to_frame(name="value")
    dates, _, arr = _days_panel(df)
    out = pd.DataFrame(arr[:, 0, :], index=dates, columns=range(24))
    out.index.name = "date"
    return out


def to_hours(day_matrix: pd.DataFrame, tz: str = TZ) -> pd.Series:
    """24-column local-day DataFrame -> real hourly UTC Series (hour-beginning)."""
    if not isinstance(day_matrix, pd.DataFrame):
        raise TypeError("to_hours expects a DataFrame of local days x 24 hours")
    cols = [int(c) for c in day_matrix.columns]
    if set(cols) != set(range(24)):
        raise ValueError("to_hours expects columns 0..23")
    mat = day_matrix.copy()
    mat.columns = cols
    mat = mat.reindex(columns=range(24)).sort_index()
    idx = pd.DatetimeIndex(mat.index).normalize()
    if len(idx) == 0:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC", name="time"), name="value")
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    mat.index = idx
    start = idx.min().tz_localize(tz).tz_convert("UTC")
    end = (idx.max() + pd.Timedelta(days=1)).tz_localize(tz).tz_convert("UTC")
    full = pd.date_range(start, end, freq="1h", inclusive="left")
    loc = full.tz_convert(tz)
    local_days = loc.normalize().tz_localize(None)
    local_hours = loc.hour.to_numpy()
    pos = mat.index.get_indexer(local_days)
    arr = mat.to_numpy(dtype="float64")
    vals = np.full(len(full), np.nan, dtype="float64")
    ok = pos >= 0
    vals[ok] = arr[pos[ok], local_hours[ok]]
    return pd.Series(vals, index=full, name="value")


def load_prices(path: Path | None = None) -> pd.Series:
    f = Path(path) if path is not None else DATA / "prices.parquet"
    df = pd.read_parquet(f)
    s = df["price"]
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    else:
        s.index = s.index.tz_convert("UTC")
    s.index.name = "time"
    return s.sort_index()


def load_weather(path: Path | None = None) -> pd.DataFrame:
    f = Path(path) if path is not None else DATA / "weather.parquet"
    df = pd.read_parquet(f)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df.index.name = "time"
    return df.sort_index()


def load_omip(path: Path | None = None) -> pd.DataFrame:
    f = Path(path) if path is not None else DATA / "omip.parquet"
    return pd.read_parquet(f).sort_index()


@lru_cache(maxsize=8)
def _holiday_dates(y0: int, y1: int) -> frozenset:
    hol = holidays.country_holidays("ES", years=range(y0, y1 + 1))
    return frozenset(hol.keys())


def _align_days(dates: pd.DatetimeIndex, arr: np.ndarray, cal: pd.DatetimeIndex) -> np.ndarray:
    out = np.full((len(cal), 24), np.nan, dtype="float64")
    if len(dates) == 0:
        return out
    pos = dates.get_indexer(cal)
    ok = pos >= 0
    out[ok] = arr[pos[ok]]
    return out


def _lookup_days(cal: pd.DatetimeIndex, values: np.ndarray, when: pd.DatetimeIndex) -> np.ndarray:
    out = np.full((len(when), 24), np.nan, dtype="float64")
    pos = cal.get_indexer(when)
    ok = pos >= 0
    out[ok] = values[pos[ok]]
    return out


def build(
    origins,
    leads=range(1, 8),
    prices: pd.Series | pd.DataFrame | None = None,
    weather: pd.DataFrame | None = None,
    omip: pd.DataFrame | None = None,
    omip_rule: str = "issue",
) -> pd.DataFrame:
    """Vectorised feature build: one row per (origin, lead, local hour 0..23).

    Vintage rules (DESIGN.md): prices only through the end of country day `origin` (lags never use target-day
    prices); weather at legal archived lead (`previous_day{k+1}` for k<=6, lead-6 previous day persisted for
    k=7) or Historical Forecast API short-lead for training days before the archive starts; OMIP settlement
    only from sessions strictly before `origin`.

    `omip_rule="target_week"` is for TRAINING rows only: it uses the settlement of the target's week from its
    stored session (the last one before that week's Monday) even when the session is after `origin`.  That
    keeps the settlement-to-target distance of a Sunday issue for every weekday, and it is legal because a
    training target precedes the evaluated issue, so its session does too.  Never use it for evaluated rows.
    """
    if omip_rule not in ("issue", "target_week"):
        raise ValueError("omip_rule must be 'issue' or 'target_week'")
    if prices is None:
        prices = load_prices()
    if isinstance(prices, pd.DataFrame):
        prices = prices["price"]
    if prices.index.tz is None:
        prices = prices.copy()
        prices.index = prices.index.tz_localize("UTC")
    else:
        prices = prices.copy()
        prices.index = prices.index.tz_convert("UTC")
    if weather is None:
        weather = load_weather()
    if weather.index.tz is None:
        weather = weather.copy()
        weather.index = weather.index.tz_localize("UTC")
    else:
        weather = weather.copy()
        weather.index = weather.index.tz_convert("UTC")
    if omip is None:
        omip = load_omip()

    origins_arr = pd.DatetimeIndex(pd.to_datetime(list(origins))).normalize().unique().sort_values()
    leads_arr = np.array([int(x) for x in leads], dtype="int64")
    if len(origins_arr) == 0 or len(leads_arr) == 0:
        return pd.DataFrame(columns=["origin", "lead", "hour", "target"])
    n_o, n_l = len(origins_arr), len(leads_arr)
    o = pd.DatetimeIndex(np.repeat(origins_arr.values, n_l))
    lead_pairs = np.tile(leads_arr, n_o)
    target = o + pd.to_timedelta(lead_pairs, unit="D")
    n_p = n_o * n_l
    pair_idx = np.repeat(np.arange(n_p), 24)
    hours = np.tile(np.arange(24), n_p)

    out: dict[str, np.ndarray] = {}
    origin_col = o.to_numpy()[pair_idx]
    out["origin"] = origin_col
    out["lead"] = lead_pairs[pair_idx]
    out["hour"] = hours
    out["target"] = target.to_numpy()[pair_idx]

    # ---- prices: lagged local-day vectors (all strictly known by end of origin day) ----
    price_series = prices.sort_index().rename("price")
    p_dates, _, p_arr = _days_panel(price_series.to_frame())
    p_mat = p_arr[:, 0, :]

    def price_day(day_dates: pd.DatetimeIndex) -> np.ndarray:
        return _lookup_days(p_dates, p_mat, day_dates)

    lag_days = {tag: o - pd.to_timedelta(off, unit="D") for tag, off in PRICE_LAGS.items()}
    lag_days["weekday"] = target - pd.Timedelta(days=7)
    for tag, day_dates in lag_days.items():
        vals = price_day(day_dates)  # pairs x 24
        out[f"price_lag_{tag}"] = vals[pair_idx, hours]
        cnt = np.sum(~np.isnan(vals), axis=1)
        mean = np.divide(np.nansum(vals, axis=1), cnt, out=np.full(len(vals), np.nan), where=cnt > 0)
        out[f"price_mean_{tag}"] = np.repeat(mean, 24)
        for h in range(24):
            out[f"price_vec_{tag}_h{h:02d}"] = np.repeat(vals[:, h], 24)

    # ---- weather: target local hour at legal lead + anomaly vs previous 7 days mean at same lead ----
    prev_cols_in = set(weather.columns)
    target_min = target.min()
    target_max = target.max()
    cal_start = min(target_min - pd.Timedelta(days=7), target_min)
    cal_end = target_max
    cal = pd.date_range(cal_start, cal_end, freq="D")
    arch = {v: pd.Timestamp(ARCHIVE_START[v]) for v in WEATHER_VARS}
    eff_leads = sorted({int(min(k, 6)) for k in leads_arr})
    wx_persisted_pair = (lead_pairs == 7).astype("float64")
    wx_short_pair = np.zeros(n_p, dtype="float64")
    # first-day short-lead flag is based on the weather date actually used per (pair, variable)
    wx_date_pair = target - pd.to_timedelta((lead_pairs == 7).astype(int), unit="D")
    for v in WEATHER_VARS:
        wx_short_pair = np.maximum(wx_short_pair, np.asarray(wx_date_pair < arch[v], dtype="float64"))
    out["wx_persisted"] = wx_persisted_pair[pair_idx]

    wx_dates, wx_cols, wx_arr = _days_panel(weather)
    wx_col_pos = {c: i for i, c in enumerate(wx_cols)}
    for var in WEATHER_VARS:
        for agg in AGGS_BY_VAR[var]:
            pcol_names = [prev_col(var, agg, k) for k in range(1, 7)]
            hcol = hist_col(var, agg)
            prev_available = any(c in prev_cols_in for c in pcol_names)
            if not prev_available and hcol not in prev_cols_in:
                continue
            # historical daily panel (if present)
            if hcol in wx_col_pos:
                h_mat = _align_days(wx_dates, wx_arr[:, wx_col_pos[hcol], :], cal)
            else:
                h_mat = np.full((len(cal), 24), np.nan, dtype="float64")
            vals_full = np.full((n_p, 24), np.nan, dtype="float64")
            anom_full = np.full((n_p, 24), np.nan, dtype="float64")
            for k in eff_leads:
                pcol = prev_col(var, agg, k)
                if pcol in wx_col_pos:
                    p_mat = _align_days(wx_dates, wx_arr[:, wx_col_pos[pcol], :], cal)
                else:
                    p_mat = np.full((len(cal), 24), np.nan, dtype="float64")
                # before the archive starts (or a gap inside a training-only target day): historical short-lead
                use_hist = np.asarray(cal < arch[var])[:, None] | (
                    np.asarray(cal < EVAL_FIRST_MONDAY)[:, None] & np.isnan(p_mat)
                )
                values = np.where(use_hist, h_mat, p_mat)
                used = use_hist & ~np.isnan(h_mat)
                if used.any():
                    used_dates = cal[used.any(axis=1)]
                    wx_short_pair[np.isin(wx_date_pair, used_dates)] = 1.0
                # anomaly vs mean of previous 7 calendar days at the same lead
                acc = np.zeros_like(values)
                cnt = np.zeros_like(values)
                for lag in range(1, 8):
                    vprev = values[:-lag]
                    acc[lag:] += np.nan_to_num(vprev, nan=0.0)
                    cnt[lag:] += (~np.isnan(vprev)).astype("float64")
                roll = np.divide(acc, cnt, out=np.full_like(acc, np.nan), where=cnt > 0)
                mask = np.minimum(lead_pairs, 6) == k
                if not mask.any():
                    continue
                when = pd.DatetimeIndex(wx_date_pair[mask])
                vals_full[mask] = _lookup_days(cal, values, when)
                anom_full[mask] = _lookup_days(cal, values - roll, when)
            name = f"wx_{var}_{agg}"
            out[name] = vals_full[pair_idx, hours]
            out[f"{name}_anom"] = anom_full[pair_idx, hours]
    out["wx_short_lead"] = wx_short_pair[pair_idx]

    # ---- calendar ----
    wk = target.day_of_week.to_numpy()
    years = (int(target.min().year), int(target.max().year))
    hol = _holiday_dates(years[0] - 1, years[1] + 1)
    t_dates = [d.date() for d in target]
    is_hol = np.array([d in hol for d in t_dates], dtype="float64")
    before_hol = np.array([(d + dt.timedelta(days=1)) in hol for d in t_dates], dtype="float64")
    after_hol = np.array([(d - dt.timedelta(days=1)) in hol for d in t_dates], dtype="float64")
    doy = target.day_of_year.to_numpy(dtype="float64")
    angle = 2.0 * np.pi * doy / 365.25
    out["weekday"] = wk[pair_idx].astype("float64")
    out["is_holiday"] = is_hol[pair_idx]
    out["day_before_holiday"] = before_hol[pair_idx]
    out["day_after_holiday"] = after_hol[pair_idx]
    out["doy_sin"] = np.sin(angle)[pair_idx]
    out["doy_cos"] = np.cos(angle)[pair_idx]

    # ---- OMIP: last settlement for the target week if its session was strictly before origin ----
    omip_settle = np.full(n_p, np.nan, dtype="float64")
    if omip is not None and len(omip):
        om = omip.copy()
        om.index = pd.DatetimeIndex(om.index).normalize()
        week_monday = target - pd.to_timedelta(target.day_of_week, unit="D")
        pos = om.index.get_indexer(week_monday)
        ok = pos >= 0
        for i in np.where(ok)[0]:
            row = om.iloc[pos[i]]
            sess = row.get("session", pd.NaT)
            if pd.notna(sess):
                sess_ts = pd.Timestamp(sess).normalize()
                settle = row.get("settle", np.nan)
                if (omip_rule == "target_week" or sess_ts < o[i]) and pd.notna(settle):
                    omip_settle[i] = float(settle)
    out["omip_settle"] = omip_settle[pair_idx]

    frame = pd.DataFrame(out)
    frame["lead"] = frame["lead"].astype("int64")
    frame["hour"] = frame["hour"].astype("int64")
    return frame


def features(origin, lead: int, **kwargs) -> pd.DataFrame:
    """Features for one origin and one lead (24 rows, local hours 0..23)."""
    return build([origin], [lead], **kwargs)
