"""Full ECMWF IFS runs (Single Runs API): the 12 UTC run of the day before the issue, which reaches day 7.

The Saturday 12 UTC run is public on Saturday evening, hours before the Sunday 09:30 issue. File name = issue day.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from omie_v4.nwp import LAT, LON, SITES

URL = "https://single-runs-api.open-meteo.com/v1/forecast"
DATA = Path("data/omie_v4/runs")
VARS = ("wind_speed_10m", "wind_speed_100m", "shortwave_radiation", "temperature_2m")
FIRST = pd.Timestamp("2024-03-15")


def fetch(origin: pd.Timestamp) -> pd.DataFrame | None:
    """Columns ``var|site``, UTC hours, for the issue day ``origin`` (run: the day before, 12 UTC)."""
    f = DATA / f"{origin:%Y-%m-%d}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    p = {"latitude": LAT, "longitude": LON, "run": f"{origin - pd.Timedelta(days=1):%Y-%m-%d}T12:00",
         "hourly": ",".join(VARS), "models": "ecmwf_ifs", "forecast_days": 10, "timezone": "UTC"}  # fmt: skip
    for _ in range(6):
        try:
            r = requests.get(URL, params=p, timeout=170, headers={"User-Agent": "Mozilla/5.0"})
        except requests.RequestException:
            time.sleep(20)
            continue
        if r.status_code == 429:
            if "daily" in r.text.lower():
                raise SystemExit("daily limit: " + r.text[:200])
            time.sleep(120 if "minut" in r.text.lower() else 900)
            continue
        if r.status_code == 400:
            return None  # run not archived
        break
    else:
        return None
    j = r.json()
    d = pd.DataFrame({f"{v}|{s}": np.array(x["hourly"][v], float) for s, x in zip(SITES, j, strict=True) for v in VARS},
                     index=pd.to_datetime(j[0]["hourly"]["time"], utc=True)).astype("float32")  # fmt: skip
    DATA.mkdir(parents=True, exist_ok=True)
    d.to_parquet(f)
    time.sleep(1.2)
    return d


if __name__ == "__main__":
    days = pd.date_range(FIRST, "2026-12-13", freq="D")
    order = [d for y in ((2024,), (2025, 2026)) for w in (6, 2, 4, 0, 5, 1, 3) for d in days
             if d.day_of_week == w and d.year in y]  # fmt: skip
    part, parts = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    order = order[part::parts]
    miss = []
    for n, o in enumerate(order):
        if fetch(o) is None:
            miss.append(str(o.date()))
        if n % 50 == 0:
            print(n, o.date(), "faltan", len(miss), flush=True)
    print("fin", len(order), "faltan", miss)
    sys.exit(0)
