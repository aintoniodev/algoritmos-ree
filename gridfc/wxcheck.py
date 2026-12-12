"""`uv run python -m gridfc.wxcheck [model ...]`  Which model run is behind `<var>_previous_dayN`?

Open-Meteo's Single Runs API serves each recent run as it was issued.  For three cities and the last days,
this compares the Previous Runs API value at valid time T with the run initialised at floor_6h(T - 24 h * N),
and for valid times still in the future with the newest run that existed when the script ran.
Result on 2026-12-12 (RESULTS.md): GFS matches on every hour for N = 0..3, so `previous_day2` of valid time T
is the run started at floor_6h(T - 48 h): for every hour of local day D that run started on D-2 at 18Z or
earlier and is online long before D-1 10:00 Madrid."""
from __future__ import annotations

import sys
import time

import pandas as pd
import requests

PR = "https://previous-runs-api.open-meteo.com/v1/forecast"
SR = "https://single-runs-api.open-meteo.com/v1/forecast"
POINTS = [(40.42, -3.70), (41.39, 2.17), (37.39, -5.98)]
VAR = "temperature_2m"


def _get(url, **p):
    for k in range(5):
        try:
            r = requests.get(url, params=dict(timezone="UTC", **p), timeout=60, headers={"User-Agent": "gridfc-research/0.1"})
        except requests.RequestException:
            time.sleep(10)
            continue
        if r.status_code == 429:
            time.sleep(30)
            continue
        return r.json()
    return {}


def check(model: str, days: int = 5, step: int = 6) -> pd.DataFrame:
    now = pd.Timestamp.now("UTC").tz_localize(None)
    first = (now - pd.Timedelta(days=days)).floor("D")
    rows = []
    for lat, lon in POINTS:
        cols = [VAR] + [f"{VAR}_previous_day{n}" for n in (1, 2, 3)]
        h = _get(PR, latitude=lat, longitude=lon, models=model, hourly=",".join(cols), past_days=days, forecast_days=3)["hourly"]
        pr = pd.DataFrame({c: h[c] for c in cols}, index=pd.to_datetime(h["time"]), dtype=float)
        runs = {}
        for r in pd.date_range(first - pd.Timedelta(days=4), now, freq=f"{step}h"):
            j = _get(SR, latitude=lat, longitude=lon, models=model, hourly=VAR, run=r.strftime("%Y-%m-%dT%H:%M"))
            if j.get("hourly"):
                s = pd.Series(j["hourly"][VAR], index=pd.to_datetime(j["hourly"]["time"]), dtype=float)
                if s.notna().any():
                    runs[r] = s
            time.sleep(0.25)
        R = pd.DataFrame(runs)
        for n, c in enumerate(cols):
            for t in pr.index[pr.index >= first]:
                v, run = pr.at[t, c], (t - pd.Timedelta(hours=24 * n)).floor(f"{step}h")
                future = t > now
                if future:                                   # the nominal run does not exist yet
                    older = [x for x in R.columns if x <= run]
                    run = max(older) if older else None
                if pd.isna(v) or run not in R.columns or t not in R.index or pd.isna(R.at[t, run]):
                    continue
                rows.append(dict(N=n, future=future, native_3h=t.hour % 3 == 0, hit=abs(R.at[t, run] - v) < 1e-6))
    d = pd.DataFrame(rows)
    return d.groupby(["N", "future", "native_3h"]).hit.agg(["sum", "count"]).rename(columns={"sum": "match", "count": "compared"})


if __name__ == "__main__":
    for m in sys.argv[1:] or ["gfs_seamless"]:
        print(f"\n{m}: previous_dayN(T) against the run started at floor_6h(T - 24h*N)\n{check(m).to_string()}")
