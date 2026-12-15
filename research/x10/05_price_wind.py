"""Is the unexplained day-level error price-responsive demand?  Correlates gridfc's daily error with the day-ahead
price, wind and solar output of the same day (all unknown at issue time: a diagnostic of what is missing).
Downloads ESIOS 600 / 551 / 1295 once into data/esios/ (hourly means, 2022-01..2026-11).
    uv run python research/x10/05_price_wind.py"""

import time

import pandas as pd
import requests

from gridfc import esios as E
from lab import DATA, TZ, frame


def hist(ind, start="2022-01", end="2026-11", geo=None) -> pd.Series:
    parts = []
    for p in pd.period_range(start, end, freq="M"):
        f = DATA / "esios" / str(ind) / f"{p}.parquet"
        if not f.exists():
            q = {
                "start_date": f"{p.start_time:%Y-%m-%d}T00:00",
                "end_date": f"{p.end_time:%Y-%m-%d}T23:59",
                "time_trunc": "hour",
                "time_agg": "average",
            }
            if geo:
                q["geo_ids[]"] = geo
            r = requests.get(
                E.API.format(ind),
                params=q,
                timeout=90,
                headers={
                    "Accept": "application/json; application/vnd.esios-api-v1+json",
                    "x-api-key": E.token(),
                    "User-Agent": "research-client/0.1",
                },
            )
            if r.status_code != 200:
                raise RuntimeError(f"ESIOS {ind}: HTTP {r.status_code}")  # body not echoed
            v = r.json()["indicator"]["values"]
            s = pd.Series(
                [x["value"] for x in v], index=pd.to_datetime([x["datetime_utc"] for x in v], utc=True), dtype=float
            )
            f.parent.mkdir(parents=True, exist_ok=True)
            s[~s.index.duplicated()].sort_index().rename(f"esios_{ind}").to_frame().to_parquet(f)
            time.sleep(0.3)
        parts.append(pd.read_parquet(f).iloc[:, 0])
    s = pd.concat(parts).sort_index()
    return s[~s.index.duplicated()]


df = frame()
df = df[df.index >= pd.Timestamp("2022-01-01", tz=TZ)]
day = pd.to_datetime(df.index.tz_convert(TZ).date)
D = pd.DataFrame({"rel_err": ((df.gridfc - df.y) / df.y).groupby(day).mean()})
for n, (ind, geo) in {"price": (600, 3), "wind": (551, None), "solar_pv": (1295, None)}.items():
    D[n] = hist(ind, geo=geo).reindex(df.index).groupby(day).mean()
    D[n + "_vs_week"] = D[n] - D[n].rolling(7).mean().shift(1)
D = D.dropna()
print(f"{len(D)} days; correlation of gridfc's daily relative error with:")
print(D.corr()["rel_err"].drop("rel_err").round(3).to_string())
print(
    "by year:",
    {
        c: D.groupby(D.index.year)[["rel_err", c]].corr().unstack().iloc[:, 1].round(2).to_dict()
        for c in ("price_vs_week", "wind_vs_week")
    },
)
