"""24 h-lead weather (Open-Meteo Previous Runs, `<var>_previous_day1`) for the 13 cities, put in the place of the
48 h-lead values wherever the run was out at D-1 23:50 (gridfc_midnight.cut.late).

previous_day1 at valid hour T is the newest run started at or before T - 24 h.  GFS exists from 2021-04, the other three
models from 2024-02.  Any value missing in this archive keeps its 48 h-lead value, so a failed download degrades the
forecast to 48 h weather instead of stopping it."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from gridfc import data as gd
from gridfc.data import CITIES, EXTRA_MODELS, WEATHER_MODEL
from gridfc.dataset import Dataset, build_wx

from . import cut

VARS = ("temperature_2m", "shortwave_radiation", "cloud_cover")
GROUPS = {"gfs": ("2021-04-01", [WEATHER_MODEL]), "extra": ("2024-02-01", list(EXTRA_MODELS))}


def _folder():
    return gd.CACHE / "weather24"


def fetch_month(tag: str, first, last, fresh=False) -> pd.DataFrame:
    """One month file; `fresh` downloads it even if the file on disk looks final."""
    f = _folder() / f"{tag}_{first:%Y-%m}.parquet"
    if not fresh and gd._cached(f, last):
        return pd.read_parquet(f)
    models = GROUPS[tag][1]
    params = {
        "latitude": ",".join(str(c[1]) for c in CITIES),
        "longitude": ",".join(str(c[2]) for c in CITIES),
        "start_date": str(first),
        "end_date": str(last),
        "models": ",".join(models),
        "hourly": ",".join(f"{v}_previous_day1" for v in VARS),
        "timezone": "GMT",
    }
    out = {}
    for city, j in zip(CITIES, gd._get(gd.OM_URL, params, tries=3, pause=1.0), strict=True):
        hourly = j["hourly"]
        idx = pd.DatetimeIndex(pd.to_datetime(hourly["time"])).tz_localize("UTC")
        for m in models:
            for v in VARS:
                key = f"{v}_previous_day1" + (f"_{m}" if len(models) > 1 else "")
                out[f"{m}|{city[0]}|{v}"] = pd.Series(hourly[key], index=idx, dtype="float32")
    d = pd.DataFrame(out)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    d.to_parquet(tmp)
    tmp.replace(f)
    return d


def load(end, start=None) -> tuple[pd.DataFrame, list[str]]:
    """(24 h-lead values of every model through local day `end`, the months that could not be read)."""
    parts, failed = {}, []
    for tag, (since, _) in GROUPS.items():
        got = []
        for a, b in gd._months(max(since, str(start or since)), end):
            try:
                got.append(fetch_month(tag, a, b))
            except (RuntimeError, OSError, KeyError, ValueError) as e:
                failed.append(f"{tag} {a:%Y-%m}: {type(e).__name__}")
        parts[tag] = pd.concat(got).sort_index() if got else pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))
    return pd.concat(parts.values(), axis=1), failed


def apply(ds: Dataset, w24: pd.DataFrame, extra48: pd.DataFrame) -> Dataset:
    """Copy of ds with 24 h-lead values in weather and wx, except the hours of `cut.late`."""
    idx = ds.index
    w24, ok = w24.reindex(idx), ~cut.late(idx)
    w, ex = ds.weather.copy(), extra48.reindex(idx).copy()

    def newest(key: str, old: pd.Series) -> pd.Series:
        return w24[key].where(ok).astype("float64").fillna(old) if key in w24 else old

    for city in [c[0] for c in CITIES]:
        for v in VARS:
            w[(city, v)] = newest(f"{WEATHER_MODEL}|{city}|{v}", w[(city, v)])
            for m in EXTRA_MODELS:
                ex[(m, city, v)] = newest(f"{m}|{city}|{v}", ex[(m, city, v)])
    out = copy.copy(ds)
    out.weather, out.wx = w, build_wx(w, gd.load_weather_jma(), ex, idx)
    return out


def coverage(w24: pd.DataFrame, target) -> dict[str, float]:
    """Per model: share of the usable hours of `target` (those outside `cut.late`) with a 24 h-lead temperature."""
    idx = pd.date_range(cut.at(target, "00:00"), cut.day_end(target), freq="1h", inclusive="left")
    idx = idx[~cut.late(idx)]
    out = {}
    for m in [WEATHER_MODEL, *EXTRA_MODELS]:
        cols = [f"{m}|{c[0]}|temperature_2m" for c in CITIES]
        have = [c for c in cols if c in w24]
        out[m] = float(np.mean(w24[have].reindex(idx).notna().values)) if len(have) == len(cols) else 0.0
    return out
