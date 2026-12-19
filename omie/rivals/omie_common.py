"""Shared feature loading, imputation and output helpers for the OMIE rivals."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from common import DATA

FEATURES = Path(os.environ.get("OMIE_FEATURES_DIR", str(DATA / "features")))
OMIE_RESULTS = Path(os.environ.get("OMIE_RESULTS_DIR", str(DATA / "results" / "omie")))
FORECAST_OUT = Path(os.environ.get("OMIE_FORECAST_OUT", str(DATA.parent / "forecasts")))
EVAL_ORIGINS = pd.date_range("2025-01-05", "2026-12-06", freq="7D")
LEADS = list(range(1, 8))
KEY_COLS = ["origin", "lead", "hour", "target", "target_price"]
WEATHER_COLS_START = "wx_"


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in KEY_COLS]


def _impute_weather(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Fill weather NaNs with the last legal value along origins within (lead, hour)."""
    df = df.sort_values(["lead", "hour", "origin"]).reset_index(drop=True)
    wx = [c for c in df.columns if c.startswith(WEATHER_COLS_START) and c not in ("wx_persisted", "wx_short_lead")]
    na = df[wx].isna()
    count = int(na.to_numpy().sum())
    if count:
        df[wx] = df.groupby(["lead", "hour"], sort=False)[wx].ffill()
        # Leading NaNs cannot have a last legal value; backfill count reported separately.
        remain = int(df[wx].isna().to_numpy().sum())
        if remain:
            df[wx] = df.groupby(["lead", "hour"], sort=False)[wx].bfill()
            print(f"weather NaNs: filled {count - remain} by ffill, {remain} leading by bfill", flush=True)
        else:
            print(f"weather NaNs filled by last legal value: {count}", flush=True)
    else:
        print("weather NaNs: 0", flush=True)
    return df, count


def load_features() -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    train_files = sorted(FEATURES.glob("train_*.parquet"))
    if not train_files or not (FEATURES / "eval.parquet").exists():
        raise FileNotFoundError("features not exported; run export_features.py with the root env first")
    train = pd.concat([pd.read_parquet(p) for p in train_files], ignore_index=True)
    ev = pd.read_parquet(FEATURES / "eval.parquet")
    train["origin"] = pd.to_datetime(train["origin"]).dt.normalize()
    train["target"] = pd.to_datetime(train["target"]).dt.normalize()
    ev["origin"] = pd.to_datetime(ev["origin"]).dt.normalize()
    ev["target"] = pd.to_datetime(ev["target"]).dt.normalize()
    train, n_tr = _impute_weather(train)
    ev, n_ev = _impute_weather(ev)
    return train, ev, n_tr, n_ev


def _to_hours(day_matrix: pd.DataFrame, tz: str = "Europe/Madrid") -> pd.Series:
    """24-column local-day DataFrame -> real hourly UTC Series (hour-beginning), as omie.dataset.to_hours."""
    cols = [int(c) for c in day_matrix.columns]
    if set(cols) != set(range(24)):
        raise ValueError("to_hours expects columns 0..23")
    mat = day_matrix.copy()
    mat.columns = cols
    mat = mat.reindex(columns=range(24)).sort_index()
    idx = pd.DatetimeIndex(mat.index).normalize()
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


def forecast_rows(origin: pd.Timestamp, matrix_7x24: np.ndarray) -> pd.DataFrame:
    """24-col local-day matrix for target days origin+1..+7 -> real UTC rows."""
    origin = pd.Timestamp(origin).normalize()
    days = pd.DatetimeIndex([origin + pd.Timedelta(days=k) for k in range(1, 8)])
    if isinstance(matrix_7x24, pd.DataFrame):
        mat = matrix_7x24
    else:
        mat = pd.DataFrame(np.asarray(matrix_7x24, dtype="float64").reshape(7, 24), index=days, columns=range(24))
    mat.index = days
    s = _to_hours(mat)
    local = s.index.tz_convert("Europe/Madrid")
    local_date = pd.DatetimeIndex(local.date)
    lead = (pd.DatetimeIndex(local_date) - origin).days
    out = pd.DataFrame(
        {
            "origin": origin.date(),
            "time": s.index.tz_convert("UTC"),
            "lead": lead.astype(int),
            "yhat": s.to_numpy(dtype="float64"),
        }
    )
    assert (out["lead"] >= 1).all() and (out["lead"] <= 7).all()
    return out


def write_forecast_parquet(frames: list[pd.DataFrame], path: Path) -> None:
    out = pd.concat(frames, ignore_index=True)
    out["origin"] = pd.to_datetime(out["origin"]).dt.date
    out["time"] = pd.to_datetime(out["time"], utc=True)
    out = out[["origin", "time", "lead", "yhat"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(path)
    print(f"wrote {path}: {len(out)} rows, {out['origin'].nunique()} origins", flush=True)
