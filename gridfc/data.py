"""Download and cache REE demand (peninsular) and Open-Meteo archived forecasts.

REE:    apidatos.ree.es widget demanda-tiempo-real, geo_limit=peninsular, time_trunc=hour.
        Max range per request is 31 days (limit "744 hours"); we request calendar months.
        Series: Real, Prevista (REE's own forecast), Programada. 5-minute resolution, MW.
Weather: Open-Meteo *Previous Runs* API, `<var>_previous_day2` = forecast issued 2 days
        (48 h) before the valid time. This is an archived forecast (never reanalysis).
        See RESULTS.md for why this API and not the stitched Historical Forecast API.
All timestamps are stored in UTC.
"""
from __future__ import annotations

import json
import os
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data"
REE_URL = "https://apidatos.ree.es/es/datos/demanda/demanda-tiempo-real"
OM_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
TZ = "Europe/Madrid"

DATA_START = "2021-04-01"  # first month with archived GFS temperature (previous_day2)
DEMAND_START = "2019-01-01"  # REE real-time widget answers 502 for 2018 and earlier; JMA 48h-lead temperature covers 2019+
DATA_END = "2026-11-30"

# (name, lat, lon, population weight in millions of inhabitants of the area it represents)
CITIES = [
    ("madrid", 40.42, -3.70, 6.9),
    ("barcelona", 41.39, 2.17, 8.0),
    ("valencia", 39.47, -0.38, 5.2),
    ("sevilla", 37.39, -5.98, 4.2),
    ("malaga", 36.72, -4.42, 3.3),
    ("bilbao", 43.26, -2.93, 3.0),
    ("zaragoza", 41.65, -0.89, 2.3),
    ("valladolid", 41.65, -4.72, 2.4),
    ("acoruna", 43.37, -8.40, 2.7),
    ("murcia", 37.98, -1.13, 1.5),
    ("oviedo", 43.36, -5.85, 1.0),
    ("albacete", 38.99, -1.86, 2.1),
    ("badajoz", 38.88, -6.97, 1.1),
]
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "shortwave_radiation",
    "cloud_cover",
    "wind_speed_10m",
    "surface_pressure",
    "precipitation",
]
WEATHER_MODEL = "gfs_seamless"
LEAD_SUFFIX = "_previous_day2"  # 48h lead; issued <= D-2 23:59 for any valid hour of day D


def _months(start: str, end=None):
    """(first, last) per calendar month; the last month is cut at `end` (default: end of the backtest data)."""
    end = pd.Timestamp(end or DATA_END).date()
    for p in pd.period_range(start, end, freq="M"):
        yield p.start_time.date(), min(p.end_time.date(), end)


FINAL_AFTER_DAYS = 3


def _cached(f: Path, last) -> bool:
    """A month file is reused only if it was written >= 3 days after the last day it covers AND that day is the
    end of its month: by then REE has published the whole month and every 48 h-lead forecast in it is archived.
    Younger files (the running month in live operation) are downloaded again."""
    if not f.exists():
        return False
    last = pd.Timestamp(last)
    done = (pd.Timestamp(f.stat().st_mtime, unit="s") >= last + pd.Timedelta(days=1 + FINAL_AFTER_DAYS)) and last.is_month_end
    return bool(done or os.environ.get("GRIDFC_OFFLINE"))


_BUNDLE_LOCK = threading.Lock()
_BUNDLES: dict = {}   # bundle path -> {"files": {name: (size, mtime_ns, frame)}, "dirty": bool}


def _bundle_path(f: Path) -> Path:
    """One bundle per source: data/<dir>/<prefix>_bundle.pkl next to its month files."""
    stem = f.stem
    prefix = stem[: -len("YYYY-MM")].rstrip("_") or "months"
    return f.parent / f"{prefix}_bundle.pkl"


def _read_month(f: Path) -> pd.DataFrame:
    """pd.read_parquet(f) of a month file on disk, served from a per-source bundle (one pickle holding every month
    file already read, each checked against the size and mtime of its file).  Reading hundreds of small parquet
    files is most of the time of load_dataset; the frames are the ones read_parquet returned (pickle round-trips
    them exactly).  A changed or new file is read again and the bundle rewritten (atomically)."""
    import pickle
    st = f.stat()
    key = (st.st_size, st.st_mtime_ns)
    b = _bundle_path(f)
    with _BUNDLE_LOCK:
        if b not in _BUNDLES:
            files = {}
            try:
                files = pickle.loads(b.read_bytes())
            except Exception:
                pass
            _BUNDLES[b] = {"files": files, "dirty": False}
        ent = _BUNDLES[b]["files"].get(f.name)
    if ent is not None and ent[:2] == key:
        return ent[2]
    df = pd.read_parquet(f)
    with _BUNDLE_LOCK:
        _BUNDLES[b]["files"][f.name] = (*key, df)
        _BUNDLES[b]["dirty"] = True
    return df


def _flush_bundles() -> None:
    import pickle
    with _BUNDLE_LOCK:
        dirty = [(b, dict(v["files"])) for b, v in _BUNDLES.items() if v["dirty"]]
        for b, _ in dirty:
            _BUNDLES[b]["dirty"] = False
    for b, files in dirty:
        files = {k: v for k, v in files.items() if (b.parent / k).exists()}
        tmp = b.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_bytes(pickle.dumps(files, protocol=pickle.HIGHEST_PROTOCOL))
            os.replace(tmp, b)
        except OSError:
            tmp.unlink(missing_ok=True)


_PACE_LOCK = threading.Lock()
_NEXT_OK: dict = {}   # url -> earliest time.monotonic() for the next request to it


def _get(url, params, tries=6, pause=0.0):
    """GET with retries.  `pause`: seconds to leave before the NEXT request to the same url (politeness between
    consecutive requests of a bulk download; nothing is waited after the last one)."""
    with _PACE_LOCK:
        wait = _NEXT_OK.get(url, 0.0) - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    try:
        return _get_retry(url, params, tries)
    finally:
        with _PACE_LOCK:
            _NEXT_OK[url] = max(_NEXT_OK.get(url, 0.0), time.monotonic() + pause)


def _get_retry(url, params, tries):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=90, headers={"User-Agent": "gridfc-research/0.1"})
        except requests.RequestException:
            time.sleep(10 * (k + 1))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(5 * (k + 1) * (6 if r.status_code == 429 else 1))
            continue
        raise RuntimeError(f"{r.status_code} {r.text[:200]}")
    raise RuntimeError("too many retries")


def fetch_ree_month(first, last) -> pd.DataFrame:
    f = CACHE / "ree" / f"{first:%Y-%m}.parquet"
    if _cached(f, last):
        return _read_month(f)
    j = _get(REE_URL, dict(start_date=f"{first}T00:00", end_date=f"{last}T23:59",
                           time_trunc="hour", geo_limit="peninsular"), pause=1.0)
    cols = {}
    for s in j["included"]:
        name = s["attributes"]["title"] if "title" in s["attributes"] else s["type"]
        v = s["attributes"]["values"]
        cols[name] = pd.Series([x["value"] for x in v],
                               index=pd.to_datetime([x["datetime"] for x in v], utc=True))
    df = pd.DataFrame(cols)
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f)
    return df


def load_ree_5min(end=None) -> pd.DataFrame:
    parts = [fetch_ree_month(a, b) for a, b in _months(DEMAND_START, end)]
    df = pd.concat(parts).sort_index()
    return df[~df.index.duplicated()]


# ---- extra TRAINING history only (never scored): REE's legacy public feed behind demanda.ree.es --------------
LEGACY_URL = "https://demanda.ree.es/WSvisionaMovilesPeninsulaRest/resources/demandaGeneracionPeninsula"
LEGACY_START, LEGACY_END = "2016-01-01", "2019-03-31"   # 2019-01..03 overlaps apidatos: used to calibrate


def _legacy_day(day) -> pd.Series:
    r = None
    for k in range(5):
        try:
            r = requests.get(LEGACY_URL, params=dict(callback="cb", curva="DEMANDAAU", fecha=str(day)), timeout=60,
                             headers={"User-Agent": "gridfc-research/0.1"})
            if r.status_code == 200 and "valoresHorariosGeneracion" in r.text:
                break
        except requests.RequestException:
            pass
        time.sleep(5 * (k + 1))
    else:
        return pd.Series(dtype="float64")
    v = json.loads(r.text[r.text.index("(") + 1:r.text.rindex(")")])["valoresHorariosGeneracion"]
    ts = [x["ts"] for x in v]
    amb = [not t[11:13].endswith("B") for t in ts]              # "2A:00" = first (summer-time) pass, "2B:00" = second
    loc = pd.to_datetime([t.replace("2A:", "02:").replace("2B:", "02:") for t in ts])
    idx = pd.DatetimeIndex(loc).tz_localize(TZ, ambiguous=np.array(amb), nonexistent="NaT")
    s = pd.Series([float(x["dem"]) for x in v], index=idx)
    s = s[s.index.notna()]
    s.index = s.index.tz_convert("UTC")
    return s


def load_legacy_5min() -> pd.Series:
    """5/10-minute peninsular demand 2016-01..2019-03 from the legacy feed (cached per month)."""
    parts = []
    for a, b in _months(LEGACY_START, LEGACY_END):
        f = CACHE / "ree_legacy" / f"{a:%Y-%m}.parquet"
        if not f.exists():
            days = [_legacy_day(d.date()) for d in pd.date_range(a, b, freq="D") if not time.sleep(0.25)]
            s = pd.concat(days).sort_index()
            s = s[~s.index.duplicated()]
            f.parent.mkdir(parents=True, exist_ok=True)
            s.rename("dem").to_frame().to_parquet(f)
        parts.append(_read_month(f)["dem"])
    s = pd.concat(parts).sort_index()
    return s[~s.index.duplicated()]


@lru_cache(maxsize=1)
def legacy_calibrated_5min() -> pd.Series:
    """Legacy demand before 2019 rescaled to the apidatos "Real" series.

    The legacy feed runs ~5.4 % below apidatos (stable: hour-of-day ratio 1.048..1.061, std 0.4 %). The ratio per
    local hour is estimated on the overlap 2019-01..03 and applied to 2016-2018. Training history only."""
    leg, api = load_legacy_5min(), load_ree_5min("2019-03-31")["Real"]
    ov = pd.concat([leg, api], axis=1, keys=["leg", "api"]).dropna()
    ratio = (ov["api"] / ov["leg"]).groupby(ov.index.tz_convert(TZ).hour).mean()
    old = leg[leg.index < api.index.min()]
    return old * ratio.reindex(old.index.tz_convert(TZ).hour).values


def load_real_5min(end=None, ree5=None) -> pd.Series:
    """5-minute demand: calibrated legacy feed (2016-2018, training only) + apidatos "Real" (2019+)."""
    ree5 = load_ree_5min(end) if ree5 is None else ree5
    return pd.concat([legacy_calibrated_5min(), ree5["Real"]]).sort_index()


def load_demand_hourly(end=None, ree5=None) -> pd.DataFrame:
    """Hourly mean MW (hour-beginning UTC index). Columns: real, prevista, programada."""
    df = load_ree_5min(end) if ree5 is None else ree5
    df = df.rename(columns={c: c.lower() for c in df.columns})
    keep = [c for c in ("real", "prevista", "programada") if c in df.columns]
    hourly = df[keep].resample("1h").mean()
    cnt = df["real"].resample("1h").count()
    hourly.loc[cnt < 12, :] = float("nan")  # incomplete hours
    old = legacy_calibrated_5min()
    oh = old.resample("1h").mean().where(old.resample("1h").count() >= 12)
    return pd.concat([oh.rename("real").to_frame(), hourly]).sort_index()


def fetch_weather_month(first, last) -> pd.DataFrame:
    f = CACHE / "weather" / f"{WEATHER_MODEL}_{first:%Y-%m}.parquet"
    if _cached(f, last):
        return _read_month(f)
    params = dict(
        latitude=",".join(str(c[1]) for c in CITIES),
        longitude=",".join(str(c[2]) for c in CITIES),
        start_date=str(first), end_date=str(last),
        hourly=",".join(v + LEAD_SUFFIX for v in WEATHER_VARS),
        models=WEATHER_MODEL, timezone="UTC",
    )
    j = _get(OM_URL, params, pause=2.0)
    j = j if isinstance(j, list) else [j]
    frames = []
    for (name, *_), loc in zip(CITIES, j):
        h = loc["hourly"]
        idx = pd.to_datetime(h["time"], utc=True)
        d = pd.DataFrame({v: h[v + LEAD_SUFFIX] for v in WEATHER_VARS}, index=idx, dtype="float64")
        d.columns = pd.MultiIndex.from_product([[name], d.columns])
        frames.append(d)
    df = pd.concat(frames, axis=1)
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f)
    return df


def load_weather(end=None) -> pd.DataFrame:
    """Hourly archived 48h-lead GFS forecasts. Columns: MultiIndex (city, variable); UTC index."""
    parts = [fetch_weather_month(a, b) for a, b in _months(DATA_START, end)]
    return pd.concat(parts).sort_index()


# Extra NWP models. Their 48h-lead archive only starts in early 2024 (see RESULTS.md).
EXTRA_MODELS = ["ecmwf_ifs025", "icon_seamless", "meteofrance_seamless"]
EXTRA_VARS = ["temperature_2m", "shortwave_radiation", "cloud_cover"]
EXTRA_START = "2024-02-01"

def _fetch_multi(first, last, models, variables, tag) -> pd.DataFrame:
    f = CACHE / "weather" / f"{tag}_{first:%Y-%m}.parquet"
    if _cached(f, last):
        return _read_month(f)
    params = dict(
        latitude=",".join(str(c[1]) for c in CITIES),
        longitude=",".join(str(c[2]) for c in CITIES),
        start_date=str(first), end_date=str(last),
        hourly=",".join(v + LEAD_SUFFIX for v in variables),
        models=",".join(models), timezone="UTC",
    )
    j = _get(OM_URL, params, pause=6.0)
    j = j if isinstance(j, list) else [j]
    cols = {}
    for (name, *_), loc in zip(CITIES, j):
        h = loc["hourly"]
        idx = pd.to_datetime(h["time"], utc=True)
        for mdl in models:
            for v in variables:
                key = v + LEAD_SUFFIX + (f"_{mdl}" if len(models) > 1 else "")
                cols[(mdl, name, v)] = pd.Series(h.get(key, [None] * len(idx)), index=idx, dtype="float64")
    df = pd.DataFrame(cols)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f)
    return df


def load_weather_extra(end=None) -> pd.DataFrame:
    """Columns: MultiIndex (model, city, variable). 48h-lead archived forecasts, UTC index."""
    parts = [_fetch_multi(a, b, EXTRA_MODELS, EXTRA_VARS, "extra") for a, b in _months(EXTRA_START, end)]
    return pd.concat(parts).sort_index()


def _fetch_raw(first, last, model, hourly, tag) -> pd.DataFrame:
    """One model, explicit hourly variable names. Columns: MultiIndex (city, hourly name)."""
    f = CACHE / "weather" / f"{tag}_{first:%Y-%m}.parquet"
    if _cached(f, last):
        return _read_month(f)
    if os.environ.get("GRIDFC_OFFLINE"):   # development only: treat not-yet-downloaded months as missing
        return pd.DataFrame(columns=pd.MultiIndex.from_product([[c[0] for c in CITIES], hourly]), dtype="float64",
                            index=pd.DatetimeIndex([], tz="UTC"))
    params = dict(latitude=",".join(str(c[1]) for c in CITIES), longitude=",".join(str(c[2]) for c in CITIES),
                  start_date=str(first), end_date=str(last), hourly=",".join(hourly), models=model, timezone="UTC")
    j = _get(OM_URL, params, pause=3.0)
    j = j if isinstance(j, list) else [j]
    cols = {}
    for (name, *_), loc in zip(CITIES, j):
        h = loc["hourly"]
        idx = pd.to_datetime(h["time"], utc=True)
        for v in hourly:
            cols[(name, v)] = pd.Series(h[v], index=idx, dtype="float64")
    df = pd.DataFrame(cols)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f)
    return df


def load_weather_jma() -> pd.DataFrame:
    """JMA: 48h-lead temperature (`*_previous_day2`) and the stitched latest-run series (`temperature_2m`,
    lead 0..~6 h), for the months where the GFS archive has no 48h-lead temperature: before 2021-04 and the
    hole 2023-12-30..2024-01-20. The stitched series is only used for valid times <= issue time - 8 h."""
    months = list(_months(LEGACY_START, "2021-03-31")) + list(_months("2023-12-01", "2024-01-31"))
    parts = [_fetch_raw(a, b, "jma_seamless", ["temperature_2m_previous_day2", "temperature_2m"], "jma")
             for a, b in months]
    return pd.concat(parts).sort_index()


def load_weather_gfs_day0(end=None) -> pd.DataFrame:
    """GFS stitched latest-run series (lead 0..~6 h). Only ever used for valid times <= end of D-2."""
    parts = [_fetch_raw(a, b, "gfs_seamless", ["temperature_2m", "shortwave_radiation", "cloud_cover"], "gfs0")
             for a, b in _months(DATA_START, end)]
    return pd.concat(parts).sort_index()


if __name__ == "__main__":
    d = load_demand_hourly(); print("demand", d.index.min(), d.notna().mean().round(3).to_dict())
    j = load_weather_jma(); print("jma", j.shape, j.notna().mean().mean())
    z = load_weather_gfs_day0(); print("gfs0", z.shape, z.notna().mean().mean())
    w = load_weather()
    x = load_weather_extra(); print("extra", x.shape)
    print(x.notna().T.groupby(level=[0, 2]).mean().T.mean().round(3))
    print(d.describe())
    print(w.notna().groupby(w.index.to_period("M")).mean().iloc[:, :7].round(2).to_string())
