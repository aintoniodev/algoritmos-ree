"""Per-hour, per-lead regularised linear forecasts for OMIE 7-day-ahead prices.

The model is a direct multi-horizon linear model: one ridge regression per (lead, local hour) on
daily training rows built by `omie.dataset.build` with `omip_rule="target_week"`.  Features are the
price lags and daily curves, calendar effects, OMIP weekly settlement and all archived weather
variables (base and anomaly).  The target is shifted by the OMIP settlement for the target week
(an intercept-like weekly anchor), and optional 80 % ACI bands are added by `omie.backtest`.

Every quantity used to forecast an issue `o` comes from daily origins whose target day is on or
before `o`.  An optional `extra_features` frame is a clean hook for a curve-based price feature:
it must have keys `origin`, `lead`, `hour` and one or more numeric columns; those columns are
appended to the design matrix.  Nothing is read from it unless explicitly passed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from omie import dataset as ds
from omie.data import AGGS_BY_VAR, WEATHER_VARS

TZ = ds.TZ
TRAIN_START = "2021-04-01"

# Calibration windows in calendar days (8 weeks, 12 weeks, 3 years, 4 years).
WINDOWS = {
    "8w": 56,
    "12w": 84,
    "3y": 1095,
    "4y": 1460,
}
ALPHAS = (10.0, 100.0, 300.0)
TRANSFORMS = ("raw", "asinh")
PRICE_TAGS = ("0", "1", "2", "6", "7", "13", "20")


def _ensure_prices(prices) -> pd.Series:
    if isinstance(prices, (str, Path)):
        prices = pd.read_parquet(prices)
    if isinstance(prices, pd.DataFrame):
        prices = prices["price"] if "price" in prices else prices.iloc[:, 0]
    s = pd.Series(prices, dtype="float64").copy()
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    s.index = idx
    return s.sort_index().rename("price")


def _weather_feature_names(frame: pd.DataFrame) -> list[str]:
    """All weather base forecast columns and their anomalies that `build` produced."""
    out = []
    for var in WEATHER_VARS:
        for agg in AGGS_BY_VAR.get(var, []):
            base = f"wx_{var}_{agg}"
            if base not in frame.columns:
                continue
            out.append(base)
            anom = f"{base}_anom"
            if anom in frame.columns:
                out.append(anom)
    return out


def _merge_extra(frame: pd.DataFrame, extra_features: pd.DataFrame | None) -> tuple[pd.DataFrame, list[str]]:
    """Hook for one more exogenous feature (e.g. a curve-based price from omie.curves)."""
    if extra_features is None or len(extra_features) == 0:
        return frame, []
    extra = pd.DataFrame(extra_features).copy()
    missing = {"origin", "lead", "hour"} - set(extra.columns)
    if missing:
        raise ValueError(f"extra_features needs keys {sorted(missing)}")
    extra["origin"] = pd.to_datetime(extra["origin"]).dt.normalize()
    extra["lead"] = extra["lead"].astype(int)
    extra["hour"] = extra["hour"].astype(int)
    value_cols = [c for c in extra.columns if c not in {"origin", "lead", "hour"}]
    if not value_cols:
        raise ValueError("extra_features needs at least one value column")
    if extra.duplicated(["origin", "lead", "hour"]).any():
        raise ValueError("extra_features has duplicate (origin, lead, hour) rows")
    frame = frame.merge(extra[["origin", "lead", "hour", *value_cols]], on=["origin", "lead", "hour"], how="left")
    return frame, value_cols


def build_panel(
    prices,
    weather: pd.DataFrame,
    omip: pd.DataFrame,
    start: str | pd.Timestamp = TRAIN_START,
    end: str | pd.Timestamp | None = None,
    extra_features: pd.DataFrame | None = None,
) -> dict:
    """Build compact per-(lead, hour) design matrices for daily training origins.

    Returns a panel dictionary consumed by `forecast_candidates`.  Rows are daily origins from
    `start` to `end`; targets after the last available price day are simply unused.
    """
    prices = _ensure_prices(prices)
    start_ts = pd.Timestamp(start).normalize()
    if end is None:
        local_days = pd.DatetimeIndex(prices.index.tz_convert(TZ).date)
        end_ts = pd.Timestamp(local_days.max()).normalize()
    else:
        end_ts = pd.Timestamp(end).normalize()
    # Do not start before there is any price history at all.
    first_price_day = pd.Timestamp(pd.DatetimeIndex(prices.index.tz_convert(TZ).date).min()).normalize()
    start_ts = max(start_ts, first_price_day + pd.Timedelta(days=1))
    origins = pd.date_range(start_ts, end_ts, freq="D")
    if len(origins) == 0:
        raise ValueError("empty training panel origin range")

    # Historical Forecast API columns (`hist__*`) are not vintaged: before the Previous Runs
    # archive starts they would be used for training rows, so drop them and let the fit impute
    # missing weather columns from its own calibration window (historical values are unavailable
    # to the vintage corruption check, which overwrites them).
    weather_use = weather.drop(columns=[c for c in weather.columns if str(c).startswith("hist__")], errors="ignore")
    frame = ds.build(
        origins,
        range(1, 8),
        prices=prices,
        weather=weather_use,
        omip=omip,
        omip_rule="target_week",
    )
    frame, extra_cols = _merge_extra(frame, extra_features)
    wx_cols = _weather_feature_names(frame)

    actual_days = ds.to_days(prices)
    actual_mat = actual_days.to_numpy(dtype="float64")
    day_idx = {d: i for i, d in enumerate(actual_days.index)}
    target_pos = frame["target"].map(day_idx)

    panel: dict = {
        "dates": origins,
        "actual_days": actual_days.index,
        "actual_mat": actual_mat,
        "day_idx": day_idx,
        "omip_idx": None,
        "feature_names": [],
        "extra_cols": extra_cols,
    }
    data: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    feature_names: list[str] | None = None
    for k in range(1, 8):
        fk = frame[frame["lead"] == k]
        for hh in range(24):
            fh = fk[fk["hour"] == hh].sort_values("origin")
            if len(fh) != len(origins):
                # Missing origin rows would break positional alignment; fill through reindex.
                raise ValueError("dataset.build returned an incomplete origin grid")
            cols = [f"price_vec_d{t}_h{hh:02d}" for t in PRICE_TAGS]
            cols.append(f"price_vec_weekday_h{hh:02d}")
            cols += [f"price_mean_d{t}" for t in PRICE_TAGS]
            cols += [
                "price_mean_weekday",
                "omip_settle",
                "weekday",
                "is_holiday",
                "day_before_holiday",
                "day_after_holiday",
                "doy_sin",
                "doy_cos",
            ]
            cols += wx_cols
            cols += [f"price_vec_d0_h{x:02d}" for x in range(24) if x != hh]
            cols += [f"price_vec_weekday_h{x:02d}" for x in range(24) if x != hh]
            cols += extra_cols
            if feature_names is None:
                feature_names = cols
                panel["omip_idx"] = cols.index("omip_settle")
            X = fh[cols].to_numpy(dtype="float64")
            y = actual_mat[target_pos.loc[fh.index].to_numpy(dtype=int), hh]
            data[(k, hh)] = (X, y)
    panel["data"] = data
    panel["feature_names"] = feature_names or []

    # For Sunday issues the evaluated row must use omip_rule="issue" (strictly before the origin),
    # while training rows use the target-week settlement.  Only omip_settle differs between rules.
    sundays = [d for d in origins if pd.Timestamp(d).day_of_week == 6]
    omip_issue: dict[tuple[pd.Timestamp, int], float] = {}
    if sundays:
        issue_frame = ds.build(
            sundays,
            range(1, 8),
            prices=prices,
            weather=weather_use,
            omip=omip,
            omip_rule="issue",
        )
        pairs = issue_frame[["origin", "lead", "omip_settle"]].drop_duplicates(["origin", "lead"])
        for row in pairs.itertuples(index=False):
            omip_issue[(pd.Timestamp(row.origin).normalize(), int(row.lead))] = float(row.omip_settle)
    panel["omip_issue"] = omip_issue
    return panel


def _suffix_date(ts: pd.Timestamp, days: int) -> pd.Timestamp:
    return pd.Timestamp(ts).normalize() - pd.Timedelta(days=days)


def forecast_candidates(
    panel: dict,
    origin,
    windows: dict[str, int] | tuple[int, ...] = WINDOWS,
    alphas: tuple[float, ...] = ALPHAS,
    transforms: tuple[str, ...] = TRANSFORMS,
    min_samples: int = 30,
    offset_weight: float = 1.0,
    raw_offset_weight: float | None = None,
    asinh_anchor: bool = False,
) -> dict[tuple, np.ndarray]:
    """Fit one issue and return candidate forecasts keyed by (window, alpha, transform).

    Each value is a (7, 24) array of local clock-hour forecasts for target days origin+1..origin+7.
    Only daily origins whose target is on or before `origin` are used for fitting.

    The raw target is shifted by ``raw_offset_weight`` (default ``offset_weight``) times the target week's OMIP
    settlement.  With ``asinh_anchor`` the asinh transform is applied to the price minus ``offset_weight`` times
    OMIP, which is then added back; without it asinh works on the bare price (the PREREG-precio forecaster).
    """
    raw_w = offset_weight if raw_offset_weight is None else float(raw_offset_weight)
    o = pd.Timestamp(origin).normalize()
    if isinstance(windows, dict):
        win_items = [(name, int(days)) for name, days in windows.items()]
    else:
        win_items = [(str(int(w)), int(w)) for w in windows]
    dates = pd.DatetimeIndex(panel["dates"])
    dates_ns = dates.to_numpy()
    o64 = np.datetime64(o)
    xpos = int(np.searchsorted(dates_ns, o64, side="right")) - 1
    if xpos < 0:
        raise ValueError(f"origin {o.date()} precedes the training panel")
    end_pos = {
        k: int(np.searchsorted(dates_ns, np.datetime64(o - pd.Timedelta(days=k)), side="right")) for k in range(1, 8)
    }
    start_pos = {
        name: int(np.searchsorted(dates_ns, np.datetime64(o - pd.Timedelta(days=days)), side="right"))
        for name, days in win_items
    }

    out: dict[tuple, np.ndarray] = {}
    for name, _days in win_items:
        for a in alphas:
            for t in transforms:
                out[(name, float(a), t)] = np.full((7, 24), np.nan, dtype="float64")
    omip_idx = int(panel["omip_idx"])
    data = panel["data"]
    omip_issue = panel.get("omip_issue", {})

    for k in range(1, 8):
        end = end_pos[k]
        for hh in range(24):
            X, yy = data[(k, hh)]
            xrow = X[xpos].copy()
            # Evaluated Sunday row: settlement published strictly before the issue.
            issue_val = omip_issue.get((o, k))
            if issue_val is not None and np.isfinite(issue_val):
                xrow[omip_idx] = issue_val
            for name, _days in win_items:
                start = max(0, min(start_pos[name], end))
                if end - start < min_samples:
                    continue
                Xtr = X[start:end].copy()
                ytr_raw = yy[start:end].copy()
                ok = np.isfinite(ytr_raw)
                if ok.sum() < min_samples:
                    continue
                Xtr = Xtr[ok]
                ytr_raw = ytr_raw[ok]
                x = xrow.copy()
                # Missing weather before the archive starts is imputed by the calibration
                # window's own column mean (zero after standardisation), chosen on past rows.
                miss = ~np.isfinite(Xtr)
                if miss.any() or (~np.isfinite(x)).any():
                    for j in range(Xtr.shape[1]):
                        if miss[:, j].any() or not np.isfinite(x[j]):
                            col = Xtr[:, j]
                            fin = np.isfinite(col)
                            fill = float(col[fin].mean()) if fin.any() else 0.0
                            if miss[:, j].any():
                                col[miss[:, j]] = fill
                            if not np.isfinite(x[j]):
                                x[j] = fill
                mu = Xtr.mean(axis=0)
                sd = Xtr.std(axis=0)
                sd[sd < 1e-8] = 1.0
                Z = (Xtr - mu) / sd
                z = (x - mu) / sd
                A0 = Z.T @ Z
                eye = np.eye(A0.shape[0])

                # Raw target shifted by the target week's OMIP settlement (ridge offset).
                if "raw" in transforms:
                    off_tr = Xtr[:, omip_idx] * raw_w
                    off_x = x[omip_idx] * raw_w
                    ytr = ytr_raw - off_tr
                    ym = float(ytr.mean())
                    rhs = Z.T @ (ytr - ym)
                    for a in alphas:
                        coef = np.linalg.solve(A0 + float(a) * eye, rhs)
                        out[(name, float(a), "raw")][k - 1, hh] = ym + float(z @ coef) + off_x

                # Asinh variance-stabilising transform around the window median / MAD.
                if "asinh" in transforms:
                    if asinh_anchor:
                        a_tr = Xtr[:, omip_idx] * offset_weight
                        a_x = x[omip_idx] * offset_weight
                    else:
                        a_tr, a_x = 0.0, 0.0
                    yres = ytr_raw - a_tr
                    med = float(np.median(yres))
                    mad = float(np.median(np.abs(yres - med))) * 1.4826
                    if not np.isfinite(mad) or mad < 1e-6:
                        mad = 1.0
                    yt = np.arcsinh((yres - med) / mad)
                    ym = float(yt.mean())
                    rhs = Z.T @ (yt - ym)
                    for a in alphas:
                        coef = np.linalg.solve(A0 + float(a) * eye, rhs)
                        pred_t = ym + float(z @ coef)
                        out[(name, float(a), "asinh")][k - 1, hh] = med + mad * float(np.sinh(pred_t)) + a_x
    return out


def forecast_issue(
    origin,
    prices,
    weather: pd.DataFrame,
    omip: pd.DataFrame,
    start: str | pd.Timestamp = TRAIN_START,
    extra_features: pd.DataFrame | None = None,
    **kwargs,
) -> dict[tuple, np.ndarray]:
    """Rebuild one issue from raw input tables (used by the vintage proof and hermetic test).

    Only origins on or before `origin` are built; no future data value enters the fit.
    """
    o = pd.Timestamp(origin).normalize()
    panel = build_panel(prices, weather, omip, start=start, end=o, extra_features=extra_features)
    return forecast_candidates(panel, o, **kwargs)


def arrays_to_forecast(origin, arrays: dict[int, np.ndarray]) -> pd.DataFrame:
    """Convert per-lead (24 local hours) arrays to the DESIGN forecast frame (real UTC rows)."""
    o = pd.Timestamp(origin).normalize()
    rows = []
    for k in sorted(arrays):
        arr = np.asarray(arrays[k], dtype="float64")
        target_day = o + pd.Timedelta(days=int(k))
        day_frame = pd.DataFrame(arr[None, :], index=[target_day], columns=range(24))
        hours = ds.to_hours(day_frame)
        rows.append(
            pd.DataFrame(
                {
                    "origin": [o.date()] * len(hours),
                    "time": hours.index,
                    "lead": int(k),
                    "yhat": hours.to_numpy(dtype="float64"),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)
