"""Archived forecasts of several weather models at the wind and solar sites, always as they stood before the issue.

Previous Runs API: ``previous_day{k+1}`` for lead k (1..6), the rule of `omie.data` (made at least a day before the
issue for every hour of the target day). Site values are kept: the generation model combines them.
"""

from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from omie import data as od

DATA = Path("data/omie_v4/nwp")
END = "2026-12-18"
VARS = ("wind_speed_10m", "shortwave_radiation")
MODELS = {"ecmwf_ifs025": VARS, "icon_seamless": VARS, "gem_seamless": VARS}
HUB = {
    "ecmwf_ifs025": "wind_speed_100m",
    "icon_seamless": "wind_speed_120m",
    "gem_seamless": "wind_speed_120m",
    "gfs_seamless": "wind_speed_100m",
}  # wind at turbine height; kept apart so the first cache stays as it was
SITES = [s[0] for s in od.ENERGY_SITES]
LAT = ",".join(str(s[2]) for s in od.ENERGY_SITES)
LON = ",".join(str(s[3]) for s in od.ENERGY_SITES)


def download(model: str, first: dt.date, last: dt.date, hub: bool = False) -> pd.DataFrame:
    """Columns ``var|lead|site``, UTC hours."""
    variables = (HUB[model],) if hub else MODELS[model]
    names = [f"{v}_previous_day{k + 1}" for k in range(1, 7) for v in variables]
    j = od._json_get(od.OM_URL, {"latitude": LAT, "longitude": LON, "start_date": str(first), "end_date": str(last),
                                 "hourly": ",".join(names), "models": model, "timezone": "UTC"})  # fmt: skip
    out = {}
    for s, loc in zip(SITES, j, strict=True):
        h = loc["hourly"]
        for k in range(1, 7):
            for v in variables:
                out[f"{v}|{k}|{s}"] = np.array(h.get(f"{v}_previous_day{k + 1}") or [None] * len(h["time"]), float)
    return pd.DataFrame(out, index=pd.to_datetime(j[0]["hourly"]["time"], utc=True)).astype("float32")


def month(model: str, first: dt.date, last: dt.date, hub: bool = False) -> pd.DataFrame:
    f = DATA / (model + "_hub" * hub) / f"{first:%Y-%m}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    d = download(model, first, last, hub)
    f.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(f)
    time.sleep(1)
    return d


def load(model: str, start: str = "2024-01-26", end: str = END, hub: bool = False) -> pd.DataFrame:
    a, b = dt.date.fromisoformat(start), dt.date.fromisoformat(END)  # whole months, so the cache never holds a part
    return pd.concat([month(model, x, y, hub) for x, y in od._month_chunks(a, b) if str(x) <= end]).sort_index()


if __name__ == "__main__":
    for m in sys.argv[1:] or MODELS:
        d = load(m.removesuffix("_hub"), hub=m.endswith("_hub"))
        print(m, d.shape, "huecos", d.isna().mean().groupby(lambda c: c.split("|")[1]).mean().round(3).to_dict())
