"""The extra inputs of a live v4 issue: recent forecasts of the other weather models, full ECMWF runs and generation.

    uv run --frozen python -m omie_v4.inputs [AAAA-MM-DD]

The frozen history (``data/omie_v4/nwp`` and ``gen_hourly.parquet``) never changes; each issue adds the weeks after it
and keeps its own copy in ``data/omie_v4/live/<issue day>/``. A complete copy is never downloaded again.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from omie import data as od
from omie import dataset as ds
from omie.live import LiveError
from omie_v4 import gen, nwp, runs, v4

LIVE = Path("data/omie_v4/live")
CHARTS = "https://api.energy-charts.info/public_power"
FIRST_LIVE_DAY = pd.Timestamp(nwp.END) + pd.Timedelta(days=1)


def generation(first: dt.date, last: dt.date) -> pd.DataFrame:
    """Hourly Spanish wind, sun and demand (MW, UTC) from energy-charts, as in the frozen history."""
    r = requests.get(
        CHARTS,
        params={"country": "es", "start": str(first), "end": str(last)},
        timeout=60,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    if r.status_code != 200:
        raise LiveError(f"energy-charts: {r.status_code} {r.text[:100]}")
    j = r.json()
    raw = pd.DataFrame(
        {p["name"]: pd.to_numeric(pd.Series(p["data"], dtype="object"), errors="coerce") for p in j["production_types"]}
    )
    raw.index = pd.to_datetime(j["unix_seconds"], unit="s", utc=True)
    wind = [c for c in ("Wind onshore", "Wind offshore") if c in raw and raw[c].notna().any()]
    out = pd.DataFrame(
        {"wind": raw[wind].sum(axis=1, min_count=len(wind)), "solar": raw["Solar"], "load": raw["Load"]},
        dtype="float64",
    )
    out = out[~out.index.duplicated(keep="last")].sort_index().resample("1h").mean()
    out.index.name = "time"
    return out


def fetch(origin: pd.Timestamp) -> Path:
    """Download what is missing for the issue of ``origin``; raises LiveError when a source does not answer."""
    d = LIVE / f"{origin:%Y-%m-%d}"
    d.mkdir(parents=True, exist_ok=True)
    try:
        for m in nwp.MODELS:
            for hub in (False, True) if m in v4.HUB else (False,):
                f = d / f"{m}{'_hub' * hub}.parquet"
                if not f.exists():
                    last = (origin + pd.Timedelta(days=8)).date()
                    nwp.download(m, FIRST_LIVE_DAY.date(), last, hub).to_parquet(f)
        for o in pd.date_range(FIRST_LIVE_DAY - pd.Timedelta(days=5), origin):
            if runs.fetch(o) is None and o == origin:
                raise LiveError("the ECMWF run of the day before is not published yet")
        f = d / "generation.parquet"
        if not f.exists():
            g = generation((FIRST_LIVE_DAY - pd.Timedelta(days=10)).date(), origin.date())
            g = g[g.index < origin.tz_localize(ds.TZ)]
            yesterday = g[g.index >= (origin - pd.Timedelta(days=1)).tz_localize(ds.TZ)]
            if len(yesterday) < 23 or yesterday.isna().to_numpy().any():
                raise LiveError("generation of the day before is not complete yet")
            g.to_parquet(f)
    except (RuntimeError, SystemExit, requests.RequestException, KeyError, ValueError) as exc:
        raise exc if isinstance(exc, LiveError) else LiveError(f"v4 inputs: {type(exc).__name__}: {exc}") from exc
    return d


def load(origin: pd.Timestamp) -> dict:
    """Arguments for ``v4.table``: the frozen history followed by the copy kept for the issue of ``origin``."""
    d = LIVE / f"{origin:%Y-%m-%d}"
    hist = pd.read_parquet(gen.HISTORY)[["wind", "solar", "load"]]
    new = pd.read_parquet(d / "generation.parquet")
    g = pd.concat([hist[hist.index < new.index[0]], new])

    def forecasts(model, end=nwp.END, hub=False):
        h = nwp.load(model, hub=hub)
        x = pd.read_parquet(d / f"{model}{'_hub' * hub}.parquet")
        return pd.concat([h, x[x.index > h.index[-1]]])[h.columns]

    return {"generation": g, "load": forecasts}


def hashes(origin: pd.Timestamp) -> dict[str, str]:
    files = [*sorted((LIVE / f"{origin:%Y-%m-%d}").glob("*.parquet")), runs.DATA / f"{origin:%Y-%m-%d}.parquet"]
    return {f.name if f.parent != runs.DATA else "ecmwf_run": hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def check(t, new: list[str], origin: pd.Timestamp) -> None:
    """A gap in a new feature would enter as zero GW, so the issue stops instead."""
    i = t.pos(origin)
    bad = [c for c in new if not np.isfinite(t[c][i]).all()]
    if bad:
        raise LiveError(f"missing v4 inputs: {', '.join(bad[:6])}")


if __name__ == "__main__":
    day = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.now(tz=od.TZ).tz_localize(None).normalize()
    print(fetch(day), hashes(day))
