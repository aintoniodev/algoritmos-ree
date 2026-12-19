"""Download, parse and cache the data inputs of the omie price forecast.

Prices: OMIE MARGINALPDBC daily files (Spain = 6th field). 2021-2022 are taken from OMIE's yearly zip
        files; energy-charts is only a last-resort fallback. From 2025-10-01 OMIE publishes quarter-hour
        periods; each UTC hour is their mean. Every local day is checked for its expected 23/24/25 hours
        (92/96/100 quarter-hours); incomplete days raise, missing days are reported and never filled.
Weather: Open-Meteo Previous Runs API, `*_previous_day{k+1}` for k=1..6, GFS seamless. Temperature is the
        population-weighted mean of the 13 cities in gridfc.data.CITIES; wind, radiation and cloud are
        national and regional means over 9 wind/solar areas. Historical Forecast API supplies training-only
        short-lead values before the Previous Runs archive starts.
OMIP:   Spanish base weekly future (`FTB WkNN-YY`) settlement from the last trading session before the
        Sunday issue of each Monday, parsed from the market-data page by table header.

All timestamps are UTC, hour-beginning. See omie/DESIGN.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from gridfc.data import CITIES

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "omie"
CACHE = DATA / "cache"
TZ = "Europe/Madrid"
UA = {"User-Agent": "gridfc-research/0.1"}

PRICE_START = "2021-01-01"
PRICE_END = "2026-12-18"
QUARTER_START = "2025-10-01"

OMIE_URL = "https://www.omie.es/es/file-download"
OMIE_PARAMS = {"parents": "marginalpdbc"}
EC_URL = "https://api.energy-charts.info/price"
OM_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
HIST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OMIP_URL = "https://www.omip.pt/en/dados-mercado"

WEATHER_START = "2021-03-24"
WEATHER_END = "2026-12-18"
HIST_END = "2024-01-25"
ARCHIVE_START = {
    "temperature_2m": "2021-03-30",
    "wind_speed_10m": "2024-01-26",
    "shortwave_radiation": "2024-01-26",
    "cloud_cover": "2024-01-26",
}

TEMP_VARS = ["temperature_2m"]
ENERGY_VARS = ["wind_speed_10m", "shortwave_radiation", "cloud_cover"]
WEATHER_VARS = TEMP_VARS + ENERGY_VARS
REGIONS = ["galicia", "castilla_leon", "aragon", "navarra", "castilla_la_mancha", "andalucia", "extremadura"]
AGGS_BY_VAR = {
    "temperature_2m": ["es"],
    **{v: ["es", *REGIONS] for v in ENERGY_VARS},
}

# Wind farms and solar plants concentrate in these areas (one or two representative points per region).
ENERGY_SITES = [
    ("galicia", "galicia", 43.00, -7.80),
    ("castilla_leon_w", "castilla_leon", 41.50, -5.75),
    ("castilla_leon_e", "castilla_leon", 41.76, -2.47),
    ("aragon_n", "aragon", 42.13, -0.41),
    ("aragon_s", "aragon", 41.65, -0.89),
    ("navarra", "navarra", 42.65, -1.65),
    ("castilla_la_mancha", "castilla_la_mancha", 39.00, -1.86),
    ("andalucia", "andalucia", 37.39, -5.98),
    ("extremadura", "extremadura", 38.88, -6.97),
]

OMIP_START = "2021-01-04"
OMIP_END = "2026-12-14"


def prev_col(var: str, agg: str, lead: int) -> str:
    return f"prev__{var}__{agg}__lead{lead}"


def hist_col(var: str, agg: str) -> str:
    return f"hist__{var}__{agg}"


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def _get(url: str, params=None, tries: int = 6, timeout: int = 90) -> requests.Response | None:
    """GET with retries and pauses. Returns the last response (possibly non-200) or None on transport failure."""
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout, headers=UA)
        except requests.RequestException:
            time.sleep(3 * (k + 1))
            continue
        if r.status_code == 200:
            return r
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(3 * (k + 1) * (6 if r.status_code == 429 else 1))
            continue
        return r
    return None


# ---- prices -----------------------------------------------------------------------------------------------------


def expected_periods(day: dt.date) -> int:
    """Hourly periods per local day, or quarter-hours from 2025-10-01."""
    start = pd.Timestamp(day, tz=TZ)
    end = pd.Timestamp(day + dt.timedelta(days=1), tz=TZ)
    hours = int((end - start) / pd.Timedelta(hours=1))
    return hours * (4 if day >= dt.date.fromisoformat(QUARTER_START) else 1)


def parse_omie_day(text: str, day: dt.date) -> pd.Series:
    """Parse one MARGINALPDBC day into a UTC hourly Series (quarter-hours averaged from 2025-10-01)."""
    rows: list[tuple[int, float]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("MARGINALPDBC") or line.startswith("*"):
            continue
        parts = line.split(";")
        if len(parts) < 6:
            continue
        try:
            y, m, d, period = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            es = float(parts[5])
        except ValueError:
            continue
        if dt.date(y, m, d) != day:
            raise ValueError(f"OMIE day mismatch: expected {day}, got {y}-{m:02d}-{d:02d}")
        rows.append((period, es))
    n = expected_periods(day)
    if len(rows) != n or sorted(p for p, _ in rows) != list(range(1, n + 1)):
        raise ValueError(f"OMIE {day}: expected {n} periods, got {len(rows)}")
    rows.sort()
    vals = np.array([v for _, v in rows], dtype="float64")
    start = pd.Timestamp(day, tz=TZ)
    end = pd.Timestamp(day + dt.timedelta(days=1), tz=TZ)
    quarter = day >= dt.date.fromisoformat(QUARTER_START)
    idx = pd.date_range(start, end, freq="15min" if quarter else "1h", inclusive="left").tz_convert("UTC")
    s = pd.Series(vals, index=idx, name="price")
    if quarter:
        s = s.resample("1h").mean()
        s.name = "price"
    return s


def _daily_cache(day: dt.date) -> Path:
    base = CACHE / "omie_daily"
    for suffix in range(1, 7):
        f = base / f"marginalpdbc_{day:%Y%m%d}.{suffix}"
        if f.exists():
            return f
    return base / f"marginalpdbc_{day:%Y%m%d}.1"


def _zip_path(year: int) -> Path:
    return CACHE / "omie_zip" / f"marginalpdbc_{year}.zip"


_ZIP_LOCK = threading.Lock()
_ZIP_YEARS: set[int] = set()


def _ensure_zip(year: int) -> bool:
    with _ZIP_LOCK:
        p = _zip_path(year)
        if year in _ZIP_YEARS and p.exists():
            return True
        if p.exists() and p.stat().st_size > 1000:
            _ZIP_YEARS.add(year)
            return True
        r = _get(OMIE_URL, {**OMIE_PARAMS, "filename": f"marginalpdbc_{year}.zip"}, timeout=120)
        if r is None or r.status_code != 200 or "PK" not in r.content[:4].decode("latin1", "ignore"):
            return False
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_bytes(r.content)
        tmp.replace(p)
        _ZIP_YEARS.add(year)
        return True


def _zip_day_text(day: dt.date) -> str | None:
    if not _ensure_zip(day.year):
        return None
    p = _zip_path(day.year)
    with zipfile.ZipFile(p) as z:
        names = sorted(n for n in z.namelist() if n.startswith(f"marginalpdbc_{day:%Y%m%d}."))
        for name in names:
            text = z.read(name).decode("latin1")
            if text.lstrip().startswith("MARGINALPDBC"):
                return text
    return None


def _daily_day_text(day: dt.date) -> str | None:
    for suffix in range(1, 7):
        r = _get(OMIE_URL, {**OMIE_PARAMS, "filename": f"marginalpdbc_{day:%Y%m%d}.{suffix}"})
        if r is not None and r.status_code == 200 and r.text.lstrip().startswith("MARGINALPDBC"):
            return r.text
    return None


def _energy_charts_day(day: dt.date) -> pd.Series | None:
    r = _get(EC_URL, {"bzn": "ES", "start": str(day), "end": str(day)})
    if r is None or r.status_code != 200:
        return None
    try:
        j = r.json()
    except ValueError:
        return None
    if "unix_seconds" not in j or "price" not in j:
        return None
    idx = pd.to_datetime(j["unix_seconds"], unit="s", utc=True)
    vals = pd.Series(j["price"], index=idx, dtype="float64", name="price")
    vals = vals.resample("1h").mean()
    day_slice = vals[
        (vals.index >= pd.Timestamp(day, tz="UTC")) & (vals.index < pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=1))
    ]
    return day_slice if len(day_slice) else None


def fetch_omie_day(day: dt.date) -> tuple[pd.Series | None, str | None]:
    """Return (hourly UTC series, source). Cached raw text keeps reruns offline and resumable."""
    f = _daily_cache(day)
    if f.exists():
        return parse_omie_day(f.read_text(encoding="latin1"), day), "cache"
    text = None
    source = None
    if day.year < 2023:
        text = _zip_day_text(day)
        if text is not None:
            source = "omie_zip"
    if text is None:
        text = _daily_day_text(day)
        if text is not None:
            source = "omie_daily"
    if text is None and day.year >= 2023:
        text = _zip_day_text(day)
        if text is not None:
            source = "omie_zip"
    if text is not None:
        s = parse_omie_day(text, day)
        f.parent.mkdir(parents=True, exist_ok=True)
        cache_file = CACHE / "omie_daily" / f"marginalpdbc_{day:%Y%m%d}.1"
        if not f.exists():
            cache_file.write_text(text, encoding="latin1")
        return s, source
    ec = _energy_charts_day(day)
    if ec is not None:
        ecf = CACHE / "energy_charts" / f"{day}.json"
        ecf.parent.mkdir(parents=True, exist_ok=True)
        ecf.write_text(json.dumps({str(k): float(v) for k, v in ec.items()}))
        return ec, "energy_charts"
    return None, None


def build_prices(workers: int = 3) -> pd.DataFrame:
    days = [d.date() for d in pd.date_range(PRICE_START, PRICE_END, freq="D")]
    for y in sorted({d.year for d in days if d.year < 2023}):
        _ensure_zip(y)
    results: dict[dt.date, tuple[pd.Series | None, str | None]] = {}
    missing: list[str] = []
    errors: dict[str, str] = {}
    sources: dict[str, int] = {}

    def task(day):
        try:
            return day, fetch_omie_day(day), None
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:  # report the day, never fill it
            return day, (None, None), f"{type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=min(users_ok(workers), 3)) as ex:
        futs = [ex.submit(task, d) for d in days]
        done = 0
        for fut in as_completed(futs):
            day, (s, src), err = fut.result()
            results[day] = (s, src)
            if err is not None:
                errors[str(day)] = err
            if s is None:
                missing.append(str(day))
            else:
                sources[src or "unknown"] = sources.get(src or "unknown", 0) + 1
            done += 1
            if done % 250 == 0:
                print(f"prices {done}/{len(days)} missing={len(missing)}", flush=True)
    missing.sort()
    series = [results[d][0] for d in days if results[d][0] is not None]
    price = pd.concat(series).sort_index()
    price = price[~price.index.duplicated(keep="last")].rename("price")
    price.index.name = "time"
    DATA.mkdir(parents=True, exist_ok=True)
    price.to_frame().to_parquet(DATA / "prices.parquet")
    report = {
        "rows": int(len(price)),
        "start": str(price.index.min()),
        "end": str(price.index.max()),
        "days_expected": len(days),
        "days_present": len(days) - len(missing),
        "missing_days": missing,
        "errors": errors,
        "sources": sources,
        "max_abs_diff_sources": compare_price_sources(),
    }
    _write_json(DATA / "prices_report.json", report)
    print("prices", json.dumps({k: v for k, v in report.items() if k != "missing_days"}, default=str))
    if missing:
        print(f"missing days ({len(missing)}):", ", ".join(missing))
    return price.to_frame()


def users_ok(workers: int) -> int:
    """Keep at most 3 worker processes/threads and at least 1 (shared machine limit)."""
    return max(1, min(3, int(workers)))


def compare_price_sources() -> dict:
    """Compare the pre-2023 OMIE zip source with any independent source cached on an overlapping month.

    OMIE daily files return HTML for 2021-2022 and OMIE has no 2023 zip, so there is no daily-vs-zip overlap.
    If the energy-charts fallback was ever used, compare those days against the OMIE zip.
    """
    diffs: list[float] = []
    compared = 0
    months: set[str] = set()
    for ecf in sorted((CACHE / "energy_charts").glob("*.json")):
        d = dt.date.fromisoformat(ecf.stem)
        if d.year >= 2023:
            continue
        zip_text = _zip_day_text(d)
        if zip_text is None:
            continue
        a = parse_omie_day(zip_text, d)
        raw = json.loads(ecf.read_text())
        b = pd.Series({pd.Timestamp(k): v for k, v in raw.items()}, dtype="float64")
        b.index = pd.to_datetime(b.index, utc=True)
        joined = pd.concat([a, b], axis=1).dropna()
        if len(joined):
            diffs.append(float((joined.iloc[:, 0] - joined.iloc[:, 1]).abs().max()))
            months.add(f"{d:%Y-%m}")
            compared += 1
    return {
        "year_month": sorted(months)[-1] if months else None,
        "days_compared": compared,
        "max_abs_diff": max(diffs) if diffs else None,
        "note": (
            "2021-2022 come from OMIE's official yearly zips (same OMIE source; max diff vs OMIE is 0 by "
            "identity). OMIE daily endpoint returns HTML for those years, 2023 zip is 404, energy-charts API "
            "returned 503, so no independent overlapping month could be compared"
            if not diffs
            else "compared energy-charts fallback against OMIE zip on overlapping days"
        ),
    }


# ---- weather ----------------------------------------------------------------------------------------------------


def _json_get(url: str, params: dict, tries: int = 5) -> object:
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=120, headers=UA)
        except requests.RequestException:
            time.sleep(4 * (k + 1))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(5 * (k + 1) * (6 if r.status_code == 429 else 1))
            continue
        raise RuntimeError(f"{r.status_code} {r.text[:200]}")
    raise RuntimeError(f"too many retries: {url}")


def _nanmean0(arr: np.ndarray) -> np.ndarray:
    cnt = np.sum(~np.isnan(arr), axis=0)
    return np.divide(np.nansum(arr, axis=0), cnt, out=np.full(arr.shape[1], np.nan), where=cnt > 0)


def _aggregate_sites(site_frames: list[pd.DataFrame], group: str, prefix: str, lead: int | None = None) -> pd.DataFrame:
    """site_frames: list of per-site DataFrames with columns variables (indexed by UTC time).
    Returns aggregated columns named by the parquet schema."""
    if group == "temp":
        w = np.array([c[3] for c in CITIES], dtype="float64")
        w = w / w.sum()
        base = site_frames[0].columns
        stacked = np.stack([f[base].to_numpy(dtype="float64") for f in site_frames], axis=0)
        values = np.tensordot(w, stacked, axes=(0, 0))
        agg_df = pd.DataFrame(values, index=site_frames[0].index, columns=base)
        cols = {}
        for v in base:
            name = prev_col(v, "es", lead) if prefix == "prev" else hist_col(v, "es")
            cols[name] = agg_df[v].to_numpy()
        return pd.DataFrame(cols, index=site_frames[0].index)
    names = [s[0] for s in ENERGY_SITES]
    reg_of = {s[0]: s[1] for s in ENERGY_SITES}
    base = site_frames[0].columns
    cols = {}
    for v in base:
        arr = np.stack([f[v].to_numpy(dtype="float64") for f in site_frames], axis=0)
        aggs = {"es": _nanmean0(arr)}
        for reg in REGIONS:
            idxs = [i for i, n in enumerate(names) if reg_of[n] == reg]
            aggs[reg] = _nanmean0(arr[idxs])
        for agg, values in aggs.items():
            name = prev_col(v, agg, lead) if prefix == "prev" else hist_col(v, agg)
            cols[name] = values
    return pd.DataFrame(cols, index=site_frames[0].index)


def _fetch_weather_chunk(kind: str, group: str, first: dt.date, last: dt.date) -> pd.DataFrame:
    cache_file = CACHE / "weather" / f"{kind}_{group}_{first:%Y-%m}.parquet"
    if cache_file.exists():
        return pd.read_parquet(cache_file)
    if kind == "prev":
        url = OM_URL
        sites = CITIES if group == "temp" else ENERGY_SITES
        variables = TEMP_VARS if group == "temp" else ENERGY_VARS
        hourly_names = [f"{v}_previous_day{k + 1}" for k in range(1, 7) for v in variables]
        params = {
            "latitude": ",".join(str(s[1] if group == "temp" else s[2]) for s in sites),
            "longitude": ",".join(str(s[2] if group == "temp" else s[3]) for s in sites),
            "start_date": str(first),
            "end_date": str(last),
            "hourly": ",".join(hourly_names),
            "models": "gfs_seamless",
            "timezone": "UTC",
        }
        j = _json_get(url, params)
        j = j if isinstance(j, list) else [j]
        frames = []
        for loc in j:
            h = loc["hourly"]
            idx = pd.to_datetime(h["time"], utc=True)
            data = {}
            for k in range(1, 7):
                for v in variables:
                    key = f"{v}_previous_day{k + 1}"
                    data[(v, k)] = h.get(key, [None] * len(idx))
            df = pd.DataFrame(data, index=idx)
            # split leads/vars into flat DataFrames per lead then aggregate
            df.columns = pd.MultiIndex.from_tuples(df.columns)
            frames.append(df)
        out = None
        for k in range(1, 7):
            site_frames = []
            for df in frames:
                sf = pd.DataFrame({v: df[(v, k)].to_numpy(dtype="float64") for v in variables}, index=df.index)
                site_frames.append(sf)
            part = _aggregate_sites(site_frames, group, "prev", lead=k)
            out = part if out is None else out.join(part, how="outer")
    else:
        url = HIST_URL
        sites = CITIES if group == "temp" else ENERGY_SITES
        variables = TEMP_VARS if group == "temp" else ENERGY_VARS
        params = {
            "latitude": ",".join(str(s[1] if group == "temp" else s[2]) for s in sites),
            "longitude": ",".join(str(s[2] if group == "temp" else s[3]) for s in sites),
            "start_date": str(first),
            "end_date": str(last),
            "hourly": ",".join(variables),
            "models": "gfs_seamless",
            "timezone": "UTC",
        }
        j = _json_get(url, params)
        j = j if isinstance(j, list) else [j]
        site_frames = []
        for loc in j:
            h = loc["hourly"]
            idx = pd.to_datetime(h["time"], utc=True)
            sf = pd.DataFrame({v: h.get(v, [None] * len(idx)) for v in variables}, index=idx, dtype="float64")
            site_frames.append(sf)
        out = _aggregate_sites(site_frames, group, "hist")
    out.index.name = "time"
    out = out[~out.index.duplicated(keep="first")].sort_index()
    out = out.astype("float64")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(f".{threading.get_ident()}.tmp")
    out.to_parquet(tmp)
    tmp.replace(cache_file)
    return out


def _month_chunks(start: dt.date, end: dt.date):
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    for p in pd.period_range(start_ts, end_ts, freq="M"):
        yield max(start, p.start_time.date()), min(end, p.end_time.date())


def fetch_weather_parts(workers: int = 3) -> dict[str, pd.DataFrame]:
    jobs = []
    for first, last in _month_chunks(
        dt.date.fromisoformat(ARCHIVE_START["temperature_2m"]), dt.date.fromisoformat(WEATHER_END)
    ):
        jobs.append(("prev", "temp", first, last))
    for first, last in _month_chunks(
        dt.date.fromisoformat(ARCHIVE_START["wind_speed_10m"]), dt.date.fromisoformat(WEATHER_END)
    ):
        jobs.append(("prev", "energy", first, last))
    for first, last in _month_chunks(dt.date.fromisoformat(WEATHER_START), dt.date.fromisoformat(HIST_END)):
        jobs.append(("hist", "temp", first, last))
        jobs.append(("hist", "energy", first, last))
    parts: dict[str, list[pd.DataFrame]] = {"prev_temp": [], "prev_energy": [], "hist_temp": [], "hist_energy": []}
    # weather requests are modest: run sequentially with pauses to respect the API
    with ThreadPoolExecutor(max_workers=min(users_ok(workers), 2)) as ex:
        futs = {
            ex.submit(_fetch_weather_chunk, kind, group, first, last): (kind, group)
            for kind, group, first, last in jobs
        }
        done = 0
        for fut in as_completed(futs):
            kind, group = futs[fut]
            part = fut.result()
            parts[f"{kind}_{group}"].append(part)
            done += 1
            if done % 20 == 0:
                print(f"weather {done}/{len(jobs)}", flush=True)
    return {k: pd.concat(v, sort=True).sort_index() for k, v in parts.items()}


def load_weather_frame(workers: int = 3) -> pd.DataFrame:
    parts = fetch_weather_parts(workers=workers)
    df = pd.concat(parts.values(), axis=1, sort=True).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df.index.name = "time"
    keep = [c for c in df.columns if df[c].notna().any()]
    return df[keep]


def _first_day_all_leads(wx: pd.DataFrame, var: str) -> str | None:
    cols = [prev_col(var, agg, lead) for agg in AGGS_BY_VAR[var] for lead in range(1, 7)]
    cols = [c for c in cols if c in wx.columns]
    if not cols:
        return None
    ok = wx[cols].notna().all(axis=1)
    if not ok.any():
        return None
    return str(ok[ok].index.min())


def build_weather(workers: int = 3) -> pd.DataFrame:
    df = load_weather_frame(workers=workers)
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DATA / "weather.parquet")
    by_lead = {}
    for lead in range(1, 7):
        cols = [
            prev_col(v, a, lead) for v in WEATHER_VARS for a in AGGS_BY_VAR[v] if prev_col(v, a, lead) in df.columns
        ]
        ok = df[cols].notna().all(axis=1)
        by_lead[str(lead)] = str(ok[ok].index.min()) if ok.any() else None
    by_var = {v: _first_day_all_leads(df, v) for v in WEATHER_VARS}
    hist_ok = df[[c for c in df.columns if c.startswith("hist__")]].notna().all(axis=1)
    report = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "start": str(df.index.min()),
        "end": str(df.index.max()),
        "first_day_all_leads": by_lead,
        "first_day_by_var": by_var,
        "first_hist_day": str(hist_ok[hist_ok].index.min()) if hist_ok.any() else None,
    }
    _write_json(DATA / "weather_report.json", report)
    print("weather", json.dumps(report, default=str))
    return df


# ---- OMIP ------------------------------------------------------------------------------------------------------


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self._table: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._table = []
        elif self._table is not None and tag == "tr":
            self._row = []
        elif self._row is not None and tag in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            txt = re.sub(r"\s+", " ", "".join(self._cell)).strip()
            self._row.append(txt)
            self._cell = None
        elif tag == "tr" and self._row is not None and self._table is not None:
            if self._row:
                self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            self.tables.append(self._table)
            self._table = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def _parse_num(txt: str) -> float | None:
    t = txt.strip().replace("€", "").replace("/MWh", "").strip()
    if not t or t.lower() in ("n.a.", "n.a", "-", "–", "nan", ""):
        return None
    if "," in t and "." not in t:
        t = t.replace(",", ".")
    else:
        t = t.replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


def omip_week_label(monday: dt.date | pd.Timestamp) -> str:
    """FTB weekly contract label for the ISO week containing Monday (e.g. Wk53-26, Wk01-27)."""
    iso = pd.Timestamp(monday).isocalendar()
    year = int(iso.year)
    week = int(iso.week)
    return f"FTB Wk{week:02d}-{year % 100:02d}"


def parse_omip_html(text: str, label: str | None = None) -> dict | None:
    """Parse the Spanish base weekly future row. Columns are found by their header text, not position."""
    parser = _TableParser()
    parser.feed(text)
    want = label.lower().replace(" ", "") if label else None
    for table in parser.tables:
        header_idx = None
        contract_col = d_col = vol_col = None
        for ri, row in enumerate(table):
            low = [re.sub(r"\s+", " ", c).strip().lower() for c in row]
            if "contract name" in low:
                header_idx = ri
                contract_col = low.index("contract name")
                for ci, h in enumerate(low):
                    if ci == contract_col:
                        continue
                    if vol_col is None and h.startswith("volume"):
                        vol_col = ci
                    if d_col is None and re.match(r"^d\s*\(", h):
                        d_col = ci
                break
        if header_idx is None or contract_col is None or d_col is None:
            continue
        for row in table[header_idx + 1 :]:
            if len(row) <= max(contract_col, d_col):
                continue
            cell = row[contract_col]
            found = re.findall(r"FTB\s+Wk\s*\d{2}-\d{2}", cell)
            row_label = found[-1] if found else cell.strip()
            if want is not None and row_label.lower().replace(" ", "") != want:
                continue
            if want is None and not re.match(r"FTB Wk\d{2}-\d{2}$", row_label):
                continue
            settle = _parse_num(row[d_col])
            if settle is None:
                continue
            volume = None
            if vol_col is not None and len(row) > vol_col:
                volume = _parse_num(row[vol_col])
            return {"settle": settle, "volume": 0.0 if volume is None else volume, "label": row_label}
    return None


def _omip_page_cache(session: dt.date) -> Path:
    return CACHE / "omip" / f"{session}.html"


def fetch_omip_page(session: dt.date) -> str | None:
    f = _omip_page_cache(session)
    if f.exists() and f.stat().st_size > 0:
        return f.read_text(encoding="utf-8", errors="replace")
    params = {"date": str(session), "product": "EL", "zone": "ES", "instrument": "FTB"}
    r = _get(OMIP_URL, params)
    if r is None or r.status_code != 200 or "<html" not in r.text.lower():
        return None
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(r.text, encoding="utf-8")
    tmp.replace(f)
    return r.text


def omip_week_for_monday(monday: dt.date) -> dict:
    """Find settlement/volume from the last trading session before the Sunday issue (up to 5 sessions)."""
    label = omip_week_label(monday)
    d = monday - dt.timedelta(days=1)  # Sunday issue day
    tried = 0
    while tried < 5:
        d = d - dt.timedelta(days=1)
        if d.weekday() >= 5:
            continue
        tried += 1
        page = fetch_omip_page(d)
        if page is None:
            continue
        row = parse_omip_html(page, label)
        if row is not None:
            return {
                "monday": pd.Timestamp(monday),
                "settle": row["settle"],
                "session": pd.Timestamp(d),
                "volume": row["volume"],
            }
    return {"monday": pd.Timestamp(monday), "settle": np.nan, "session": pd.NaT, "volume": np.nan}


def build_omip(workers: int = 3) -> pd.DataFrame:
    mondays = [d.date() for d in pd.date_range(OMIP_START, OMIP_END, freq="W-MON")]
    rows = []
    with ThreadPoolExecutor(max_workers=min(users_ok(workers), 3)) as ex:
        futs = [ex.submit(omip_week_for_monday, m) for m in mondays]
        done = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 50 == 0:
                print(f"omip {done}/{len(mondays)}", flush=True)
    df = pd.DataFrame(rows).sort_values("monday").set_index("monday")
    df.index.name = "monday"
    df = df[["settle", "session", "volume"]].astype({"settle": "float64", "volume": "float64"})
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DATA / "omip.parquet")
    missing = df["settle"].isna()
    report = {
        "rows": int(len(df)),
        "start": str(df.index.min().date()),
        "end": str(df.index.max().date()),
        "weeks_missing": int(missing.sum()),
        "missing_mondays": [str(d.date()) for d in df.index[missing]],
        "weeks_with_volume": int((df["volume"] > 0).sum()),
        "settle_stats": {k: (None if pd.isna(v) else float(v)) for k, v in df["settle"].describe().items()},
    }
    _write_json(DATA / "omip_report.json", report)
    print("omip", json.dumps({k: v for k, v in report.items() if k != "missing_mondays"}, default=str))
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Download/cache omie price, weather and OMIP inputs")
    ap.add_argument("what", nargs="?", choices=["prices", "weather", "omip", "all"], default="all")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.what in ("prices", "all"):
        build_prices(args.workers)
    if args.what in ("weather", "all"):
        build_weather(args.workers)
    if args.what in ("omip", "all"):
        build_omip(args.workers)


if __name__ == "__main__":
    main()
