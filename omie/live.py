"""Live, prospective OMIE 7-day price issue and weekly scoring.

Issue command
-------------
``uv run --frozen python -m omie.live issue [--origin YYYY-MM-DD] [--dry-run] [--push] [--prepare]``

Default origin is today when today is Sunday (Europe/Madrid).  Every Sunday 09:30 the issue
refreshes the three live inputs, replays the exact backtested nested walk-forward pipeline with
the new origin appended to its history, runs LEAR and DNN with the frozen backtest configs and
selected DNN trials, writes ``live/omie/<origin>.csv`` and ``live/omie/<origin>.inputs.json``
(refusing to overwrite either) and commits both to branch ``live/omie`` through git plumbing
without checking the branch out.  ``--push`` pushes the branch.  ``--dry-run`` writes only into a
temporary directory (no git, nothing under ``live/``).  ``--prepare`` only warms input caches.

The issue aborts when the clock is past Sunday 11:59 Europe/Madrid, before the 12:00 auction.

Live weather mapping (for the preregistration)
----------------------------------------------
The backtest (``omie.dataset.build``) uses Open-Meteo Previous Runs columns
``<var>_previous_day{k+1}`` stored in ``data/omie/weather.parquet`` as
``prev__<var>__<agg>__lead{k}``.  For lead k = 1..6 the model reads that column on the target
local day ``origin+k`` (same clock hours); for lead 7 it reads the lead-6 column on day
``origin+6`` (the persisted lead-7 rule, flag ``wx_persisted=1``), because an archived run with
n=8 does not exist.

Live issue requests the same Previous Runs columns from Open-Meteo for the whole target week, so
lead k on day ``origin+k`` is ``previous_day{k+1}``: a run from ``origin-1``, already published at
the issue, and the same vintage the backtest trained on.  A current ``/v1/forecast`` request (GFS
seamless, same sites, weights, variables and aggregation code) is fetched and archived too, and
fills only the cells the Previous Runs answer leaves empty; the manifest counts those cells
(``updated_values``).  Lead 7 reads the lead-6 value on day ``origin+6`` (persisted rule).
For a past-origin dry run the live request is the latest forecast now, not a vintage snapshot.

`omie.dataset.build` forms each weather anomaly as the target-day value minus the mean of the
same lead column over the previous seven calendar days, so the live issue also needs the
archived Previous Runs columns for any calendar days after the stored `weather.parquet` ends
(for example the future look-back days of leads 5-7 at a Sunday issue).  Those missing cells are
filled from the same Open-Meteo Previous Runs API with the same sites/variables/aggregations;
their runs started before the issue, as required by the vintage rule.  This archive supplement
is archived as `raw/weather_prev_*.json` and does not change training rows.  The backtest itself
used the already-built full archive; the live-only refresh of this look-back window is the
other input difference to record in the preregistration.

Each raw input snapshot is archived under ``data/omie/live/<origin>/`` with ``manifest.json``
(SHA-256 and fetch timestamps), and the manifest hashes are written to
``live/omie/<origin>.inputs.json``.

Score command
-------------
``uv run --frozen python -m omie.live score [--push]``

Scores every issued week whose seven local days of prices are known: hourly MAE and rMAE for
ours, LEAR and DNN; weekly DM from two weeks; weekly mean against OMIP raw and corrected when
enough history exists; Monday-Friday capture against copying last week and the best fixed day;
80 % band coverage; and relative economic value.  Writes ``live/omie/SCORE.md`` (heading marked
``no concluyente`` while fewer than 12 weeks have been scored) and commits only that file to
branch ``live/omie`` through plumbing.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from gridfc.data import CITIES
from omie import backtest as bt
from omie import data as od
from omie import dataset as ds
from omie import metrics as mt
from omie import model
from omie.bands import aci_bands
from omie.data import DATA, TZ

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "live" / "omie"
LIVE_RAW = DATA / "live"
RIVALS_ROOT = ROOT / "omie" / "rivals"
RIVALS_FEATURES = DATA / "rivals" / "features"
RIVALS_RESULTS = DATA / "rivals" / "results" / "omie"
BRANCH = "live/omie"
# Scored models; "combo" is the preregistered forecaster (PREREG-precio.md), "ours" a reference.
SCORE_MODELS = ("combo", "lear", "dnn", "ours")
UA = {"User-Agent": "gridfc-research/0.1"}
LIVE_WX_CACHE = DATA / "cache" / "live_weather"

DEADLINE_HOUR = 11
DEADLINE_MINUTE = 59
MIN_SCORED_WEEKS = 12
WEEKDAYS = tuple(range(5))


class LiveError(RuntimeError):
    """Raised for refused or incomplete live issues."""


class DeadlineError(LiveError):
    """Raised after the Sunday 11:59 Europe/Madrid issue cutoff."""


# --------------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------------
def _now_local(now=None) -> pd.Timestamp:
    if now is None:
        return pd.Timestamp(dt.datetime.now(dt.timezone.utc)).tz_convert(TZ)
    ts = pd.Timestamp(now)
    if ts.tzinfo is None:
        return ts.tz_localize(TZ)
    return ts.tz_convert(TZ)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def resolve_origin(origin_arg: str | None, now=None) -> pd.Timestamp:
    now_local = _now_local(now)
    if origin_arg is None:
        today = now_local.normalize().tz_localize(None)
        if today.day_of_week != 6:
            raise LiveError(f"today {today.date()} is not Sunday; pass --origin explicitly")
        return today
    origin = pd.Timestamp(origin_arg).normalize()
    if origin.day_of_week != 6:
        raise LiveError(f"origin {origin.date()} is not Sunday")
    return origin


def check_deadline(origin: pd.Timestamp, now=None) -> None:
    """Abort loudly when the clock is past Sunday 11:59 Europe/Madrid."""
    now_local = _now_local(now)
    o = pd.Timestamp(origin).normalize()
    cutoff = pd.Timestamp(o.date(), tz=TZ) + pd.Timedelta(hours=DEADLINE_HOUR, minutes=DEADLINE_MINUTE)
    if now_local > cutoff:
        raise DeadlineError(
            f"issue {o.date()} is past the Sunday {DEADLINE_HOUR:02d}:{DEADLINE_MINUTE:02d} "
            f"Europe/Madrid cutoff (now {now_local.isoformat()}); auction closes at 12:00"
        )


# --------------------------------------------------------------------------------------------------
# Input refresh
# --------------------------------------------------------------------------------------------------
def _local_day_index(idx) -> pd.DatetimeIndex:
    di = pd.DatetimeIndex(idx)
    if di.tz is None:
        di = di.tz_localize("UTC")
    return di.tz_convert(TZ).normalize().tz_localize(None)


def _local_day_counts(series: pd.Series) -> pd.Series:
    local_days = _local_day_index(series.index)
    return pd.Series(1, index=local_days).groupby(level=0).sum()


def expected_day_hours(day: dt.date) -> int:
    start = pd.Timestamp(day, tz=TZ)
    end = pd.Timestamp(day + dt.timedelta(days=1), tz=TZ)
    return int((end - start) / pd.Timedelta(hours=1))


def refresh_prices(origin: pd.Timestamp, now=None) -> tuple[pd.Series, dict]:
    """Load prices through local day origin, fetching missing recent OMIE days now."""
    path = DATA / "prices.parquet"
    if not path.exists():
        raise LiveError(f"missing base prices file {path}")
    base = pd.read_parquet(path)
    s = base["price"] if "price" in base else base.iloc[:, 0]
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    else:
        s.index = s.index.tz_convert("UTC")
    s = s.sort_index()
    counts = _local_day_counts(s)
    last_day = pd.Timestamp(max(counts.index)).normalize()
    origin_date = origin.date()
    fetched_days: list[str] = []
    raw_files: list[tuple[str, bytes]] = []
    missing: list[str] = []
    if origin.normalize() > last_day:
        for d in pd.date_range(last_day + pd.Timedelta(days=1), origin.normalize(), freq="D"):
            day = d.date()
            try:
                part, src = od.fetch_omie_day(day)
            except (ValueError, KeyError, OSError) as exc:
                missing.append(f"{day}: {exc}")
                continue
            if part is None:
                missing.append(str(day))
                continue
            fetched_days.append(str(day))
            s = pd.concat([s, part])
            cache_file = od._daily_cache(day)
            if cache_file.exists():
                raw_files.append((f"omie_daily/{cache_file.name}", cache_file.read_bytes()))
    # Keep only prices known at issue: every local hour up to the end of origin day.
    local_days = _local_day_index(s.index)
    s = s[local_days <= origin]
    s = s[~s.index.duplicated(keep="last")].sort_index().rename("price")
    s.index.name = "time"
    counts = _local_day_counts(s)
    required_missing = []
    for d in pd.date_range(origin - pd.Timedelta(days=7), origin, freq="D"):
        day = d.date()
        n = int(counts.get(d.normalize(), 0))
        if n != expected_day_hours(day):
            required_missing.append(f"{day} ({n}/{expected_day_hours(day)} hours)")
    required_dates = {m.split(" (")[0] for m in required_missing}
    extra_missing = [m for m in missing if m.split(":")[0] not in required_dates]
    meta = {
        "last_local_date": str(max(counts.index).date()) if len(counts) else None,
        "rows": int(len(s)),
        "fetched_days": fetched_days,
        "missing_days": required_missing + extra_missing,
        "origin_rows": int(counts.get(origin.normalize(), 0)),
        "expected_origin_hours": expected_day_hours(origin_date),
        "fetched_at": _now_local(now).tz_convert("UTC").isoformat(),
        "_raw_files": raw_files,
    }
    return s, meta


def _get_json_raw(url: str, params: dict, tries: int = 5) -> tuple[str, dict]:
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=120, headers=UA)
        except requests.RequestException as exc:
            last = str(exc)
            time.sleep(3 * (k + 1))
            continue
        if r.status_code == 200:
            return r.text, r.json()
        last = f"{r.status_code} {r.text[:200]}"
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(5 * (k + 1))
            continue
        break
    raise LiveError(f"Open-Meteo request failed: {last}")


def _aggregate_live_weather(raw_by_group: dict[str, str], origin: pd.Timestamp) -> pd.DataFrame:
    """Aggregate current Open-Meteo site forecasts into the archive base-column schema."""
    cols: dict[str, np.ndarray] = {}
    index = None
    for group, raw in raw_by_group.items():
        j = json.loads(raw)
        locs = j if isinstance(j, list) else [j]
        variables = od.TEMP_VARS if group == "temp" else od.ENERGY_VARS
        sites = CITIES if group == "temp" else od.ENERGY_SITES
        if len(locs) != len(sites):
            raise LiveError(f"Open-Meteo {group}: expected {len(sites)} sites, got {len(locs)}")
        frames = []
        for loc in locs:
            h = loc["hourly"]
            idx = pd.to_datetime(h["time"], utc=True)
            frames.append(pd.DataFrame({v: h.get(v, [None] * len(idx)) for v in variables}, index=idx, dtype="float64"))
        index = frames[0].index
        for f in frames[1:]:
            if not f.index.equals(index):
                raise LiveError(f"Open-Meteo {group}: site time grids differ")
        if group == "temp":
            w = np.array([c[3] for c in CITIES], dtype="float64")
            w = w / w.sum()
            for v in variables:
                arr = np.stack([f[v].to_numpy(dtype="float64") for f in frames], axis=0)
                cols[od.prev_col(v, "es", 1).split("__lead")[0]] = np.tensordot(w, arr, axes=(0, 0))
        else:
            names = [s[0] for s in od.ENERGY_SITES]
            reg_of = {s[0]: s[1] for s in od.ENERGY_SITES}
            for v in variables:
                arr = np.stack([f[v].to_numpy(dtype="float64") for f in frames], axis=0)
                aggs = {"es": od._nanmean0(arr)}
                for reg in od.REGIONS:
                    idxs = [i for i, n in enumerate(names) if reg_of[n] == reg]
                    aggs[reg] = od._nanmean0(arr[idxs])
                for agg, values in aggs.items():
                    cols[od.prev_col(v, agg, 1).split("__lead")[0]] = values
    base = pd.DataFrame(cols, index=index)
    base.index.name = "time"
    return base.sort_index()


def fetch_live_weather(origin: pd.Timestamp, now=None, reuse_cache: bool = True) -> tuple[pd.DataFrame, dict]:
    """Fetch current Open-Meteo forecast and map it to the model's lead feature columns."""
    origin = pd.Timestamp(origin).normalize()
    LIVE_WX_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = LIVE_WX_CACHE / f"{origin:%Y-%m-%d}.json"
    now_local = _now_local(now)
    raw_by_group: dict[str, str] | None = None
    fetched_at = now_local.tz_convert("UTC")
    if reuse_cache and cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text())
            ts = pd.Timestamp(cached["fetched_at"])
            if ts.tz is None:
                ts = ts.tz_localize("UTC")
            age = pd.Timestamp.now(tz="UTC") - ts
            if pd.Timedelta(0) <= age <= pd.Timedelta(hours=3):
                raw_by_group = {k: v for k, v in cached["raw"].items()}
                fetched_at = ts
        except (ValueError, KeyError, OSError):
            raw_by_group = None
    if raw_by_group is None:
        start = origin.date()
        end = (origin + pd.Timedelta(days=8)).date()
        raw_by_group = {}
        for group, sites, variables in (
            ("temp", CITIES, od.TEMP_VARS),
            ("energy", od.ENERGY_SITES, od.ENERGY_VARS),
        ):
            if group == "temp":
                lat = [str(s[1]) for s in sites]
                lon = [str(s[2]) for s in sites]
            else:
                lat = [str(s[2]) for s in sites]
                lon = [str(s[3]) for s in sites]
            params = {
                "latitude": ",".join(lat),
                "longitude": ",".join(lon),
                "start_date": str(start),
                "end_date": str(end),
                "hourly": ",".join(variables),
                "models": "gfs_seamless",
                "timezone": "UTC",
            }
            text, _ = _get_json_raw("https://api.open-meteo.com/v1/forecast", params)
            raw_by_group[group] = text
        fetched_at = _now_local(now).tz_convert("UTC")
        cache_file.write_text(
            json.dumps({"origin": str(origin.date()), "fetched_at": fetched_at.isoformat(), "raw": raw_by_group})
        )
    base = _aggregate_live_weather(raw_by_group, origin)
    # Map onto prev__<var>__<agg>__lead{k}: lead k=1..6 gets current forecast for local day origin+k.
    local_days = _local_day_index(base.index)
    mapped_cols: dict[str, np.ndarray] = {}
    for k in range(1, 7):
        day = (origin + pd.Timedelta(days=k)).normalize()
        mask = local_days == day
        for base_col in base.columns:
            var, agg = base_col.split("__")[1], base_col.split("__")[2]
            col = od.prev_col(var, agg, k)
            vals = np.full(len(base), np.nan, dtype="float64")
            vals[mask] = base.loc[mask, base_col].to_numpy(dtype="float64")
            mapped_cols[col] = vals
    mapped = pd.DataFrame(mapped_cols, index=base.index)
    mapped.index.name = "time"
    meta = {
        "source": "Open-Meteo current forecast API /v1/forecast (gfs_seamless, UTC)",
        "origin": str(origin.date()),
        "fetched_at": fetched_at.isoformat(),
        "raw": raw_by_group,
        "days_mapped": {
            "lead_1_6_local_days": [str((origin + pd.Timedelta(days=k)).date()) for k in range(1, 7)],
            "lead_7_persisted_local_day": str((origin + pd.Timedelta(days=6)).date()),
        },
        "base": base,
        "mapped": mapped,
        "index": base.index,
    }
    return mapped, meta


def fetch_previous_runs_supplement(origin: pd.Timestamp, now=None) -> tuple[pd.DataFrame, dict]:
    """Fetch archived Previous Runs values for calendar days after the local archive ends.

    The anomalies in ``omie.dataset.build`` average the same lead column over the seven calendar
    days before the target date.  At a live issue the archive stored in ``weather.parquet`` may
    end before those days (or before the future look-back days for higher leads).  This requests
    the same Open-Meteo Previous Runs columns for the missing calendar window; the runs behind
    those cells started before the issue (DESIGN.md vintage rule).
    """
    origin = pd.Timestamp(origin).normalize()
    hist = ds.load_weather()
    hist_max = hist.index.max()
    start = (hist_max + pd.Timedelta(hours=1)).tz_convert(TZ).date()
    # Through the whole target week (origin+7, plus a day for UTC spill): lead k on day origin+k is
    # previous_day{k+1}, a run from origin-1, so the issue uses the same vintage the backtest trained on.
    end = (origin + pd.Timedelta(days=8)).date()
    meta = {
        "needed": False,
        "start_date": str(start),
        "end_date": str(end),
        "fetched_at": _now_local(now).tz_convert("UTC").isoformat(),
        "raw": {},
    }
    if end < start:
        return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC")), meta
    meta["needed"] = True
    frames = []
    for group, sites, variables in (
        ("temp", CITIES, od.TEMP_VARS),
        ("energy", od.ENERGY_SITES, od.ENERGY_VARS),
    ):
        if group == "temp":
            lat = [str(s[1]) for s in sites]
            lon = [str(s[2]) for s in sites]
        else:
            lat = [str(s[2]) for s in sites]
            lon = [str(s[3]) for s in sites]
        hourly_names = [f"{v}_previous_day{k + 1}" for k in range(1, 7) for v in variables]
        params = {
            "latitude": ",".join(lat),
            "longitude": ",".join(lon),
            "start_date": str(start),
            "end_date": str(end),
            "hourly": ",".join(hourly_names),
            "models": "gfs_seamless",
            "timezone": "UTC",
        }
        text, _ = _get_json_raw(od.OM_URL, params)
        meta["raw"][group] = text
        j = json.loads(text)
        locs = j if isinstance(j, list) else [j]
        if len(locs) != len(sites):
            raise LiveError(f"Previous Runs {group}: expected {len(sites)} sites, got {len(locs)}")
        cols: dict[str, np.ndarray] = {}
        index = None
        for k in range(1, 7):
            site_frames = []
            for loc in locs:
                h = loc["hourly"]
                idx = pd.to_datetime(h["time"], utc=True)
                if index is None:
                    index = idx
                site_frames.append(
                    pd.DataFrame(
                        {v: h.get(f"{v}_previous_day{k + 1}", [None] * len(idx)) for v in variables},
                        index=idx,
                        dtype="float64",
                    )
                )
            part = od._aggregate_sites(site_frames, group, "prev", lead=k)
            for c in part.columns:
                cols[c] = part[c].to_numpy(dtype="float64")
        frames.append(pd.DataFrame(cols, index=index))
    supp = pd.concat(frames, axis=1)
    supp = supp[supp.index > hist_max]
    supp.index.name = "time"
    supp = supp.sort_index()
    meta["rows"] = int(len(supp))
    meta["first"] = str(supp.index.min()) if len(supp) else None
    meta["last"] = str(supp.index.max()) if len(supp) else None
    return supp, meta


def combine_weather(
    origin: pd.Timestamp, live_wx: pd.DataFrame, archive_supplement: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, dict]:
    """Overlay live mapped lead columns on the archived training weather table."""
    hist = ds.load_weather()
    if archive_supplement is not None and len(archive_supplement):
        supp = archive_supplement.reindex(columns=[c for c in archive_supplement.columns if c in hist.columns])
        hist = hist.reindex(hist.index.union(supp.index))
        for col in supp.columns:
            vals = supp[col].to_numpy(dtype="float64")
            ok = np.isfinite(vals)
            if ok.any():
                hist.loc[supp.index[ok], col] = vals[ok]
    comb = hist.reindex(hist.index.union(live_wx.index))
    updated: dict[str, int] = {}
    for col in live_wx.columns:
        vals = live_wx[col].to_numpy(dtype="float64")
        ok = np.isfinite(vals)
        if not ok.any():
            continue
        if col not in comb.columns:
            comb[col] = np.nan
        # The live forecast only fills cells the Previous Runs archive (backtest vintage) left empty.
        cur = comb[col].reindex(live_wx.index).to_numpy(dtype="float64")
        ok &= ~np.isfinite(cur)
        if ok.any():
            comb.loc[live_wx.index[ok], col] = vals[ok]
            updated[col] = int(ok.sum())
    comb.index.name = "time"
    comb = comb.sort_index()
    missing = []
    for col in live_wx.columns:
        vals = live_wx[col].to_numpy(dtype="float64")
        if not np.isfinite(vals).any():
            missing.append(col)
    if missing:
        raise LiveError(f"live weather missing mapped columns: {', '.join(missing[:8])}")
    return comb, {"updated_columns": len(updated), "updated_values": int(sum(updated.values())), "missing": missing}


def _with_issued_omip(base: pd.DataFrame, origin: pd.Timestamp, archive_root: Path | None = None) -> pd.DataFrame:
    """Add the weeks after the base file from the OMIP table archived by each earlier issue; base rows win."""
    base = base.copy()
    base.index = pd.DatetimeIndex(base.index).normalize()
    for path in sorted((archive_root or LIVE_RAW).glob("????-??-??/omip.parquet")):
        issued = pd.Timestamp(path.parent.name)
        monday = issued + pd.Timedelta(days=1)
        if issued >= origin or monday in base.index:
            continue
        old = pd.read_parquet(path)
        old.index = pd.DatetimeIndex(old.index).normalize()
        if monday in old.index:
            old["session"] = pd.to_datetime(old["session"])
            base = pd.concat([base, old.loc[[monday], ["settle", "session", "volume"]]])
    base.index.name = "monday"
    return base.sort_index()


def fetch_live_omip(origin: pd.Timestamp, now=None) -> tuple[pd.DataFrame, dict]:
    """Fetch OMIP settlement for origin+1 from last session strictly before origin day."""
    origin = pd.Timestamp(origin).normalize()
    monday = origin + pd.Timedelta(days=1)
    label = od.omip_week_label(monday)
    day = origin.date() - dt.timedelta(days=1)  # strictly before issue day
    tried: list[str] = []
    sessions = 0
    found = None
    while sessions < 5:
        if day.weekday() >= 5:
            day -= dt.timedelta(days=1)
            continue
        sessions += 1
        tried.append(str(day))
        params = {"date": str(day), "product": "EL", "zone": "ES", "instrument": "FTB"}
        r = od._get(od.OMIP_URL, params)
        if r is None or r.status_code != 200 or "<html" not in r.text.lower():
            day -= dt.timedelta(days=1)
            continue
        row = od.parse_omip_html(r.text, label)
        if row is not None:
            found = {
                "monday": monday,
                "settle": float(row["settle"]),
                "session": pd.Timestamp(day),
                "volume": float(row["volume"]),
                "label": row["label"],
                "html": r.text,
                "session_url": str(r.url),
            }
            break
        day -= dt.timedelta(days=1)
    if found is None:
        return pd.DataFrame(), {"target_monday": str(monday.date()), "label": label, "tried": tried, "found": False}
    ex = _with_issued_omip(ds.load_omip(), origin)
    row_df = pd.DataFrame(
        {"settle": [found["settle"]], "session": [found["session"]], "volume": [found["volume"]]},
        index=pd.DatetimeIndex([monday], name="monday"),
    )
    if monday in ex.index:
        ex = ex.drop(index=monday)
    om = pd.concat([ex, row_df]).sort_index()
    meta = {
        "target_monday": str(monday.date()),
        "label": label,
        "found": True,
        "settle": found["settle"],
        "session": str(found["session"].date()),
        "volume": found["volume"],
        "tried": tried,
        "fetched_at": _now_local(now).tz_convert("UTC").isoformat(),
        "html": found["html"],
    }
    return om, meta


def _write_archive(
    archive_dir: Path,
    origin: pd.Timestamp,
    prices: pd.Series,
    wx_mapped: pd.DataFrame,
    wx_meta: dict,
    wx_hist_meta: dict,
    price_meta: dict,
    omip: pd.DataFrame,
    omip_meta: dict,
    now=None,
) -> dict:
    """Write raw input snapshots and manifest.json with SHA-256 and timestamps."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = archive_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    fetched_at = _now_local(now).tz_convert("UTC").isoformat()
    files: list[dict] = []

    def add(path: Path, stamp: str, label: str | None = None) -> None:
        files.append(
            {
                "path": str(path.relative_to(archive_dir)),
                "sha256": _sha256(path),
                "fetched_at": stamp,
                "label": label or path.name,
            }
        )

    prices.to_frame("price").to_parquet(archive_dir / "prices.parquet")
    add(archive_dir / "prices.parquet", price_meta["fetched_at"], "OMIE prices through issue Sunday")
    for rel, content in price_meta.get("_raw_files", []):
        p = raw_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
        add(p, price_meta["fetched_at"], "OMIE daily raw")

    for group, text in wx_meta["raw"].items():
        p = raw_dir / f"weather_{group}.json"
        p.write_text(text)
        add(p, wx_meta["fetched_at"], f"Open-Meteo current forecast raw ({group})")
    supp_meta = wx_meta.get("archive_supplement", {})
    for group, text in supp_meta.get("raw", {}).items():
        p = raw_dir / f"weather_prev_{group}.json"
        p.write_text(text)
        add(p, supp_meta.get("fetched_at", wx_meta["fetched_at"]), f"Open-Meteo Previous Runs supplement ({group})")
    tmp_parquet = archive_dir / "weather_live.parquet"
    wx_mapped.to_parquet(tmp_parquet)
    add(tmp_parquet, wx_meta["fetched_at"], "live weather mapped to training lead columns")
    archive_dir / "weather_used.parquet"
    add(archive_dir / "weather_used.parquet", fetched_at, "historical archive plus live overlay") if False else None

    omip_small = omip.copy()
    omip_small["session"] = pd.to_datetime(omip_small["session"]).dt.strftime("%Y-%m-%d")
    omip_small.to_parquet(archive_dir / "omip.parquet")
    add(archive_dir / "omip.parquet", omip_meta.get("fetched_at", fetched_at), "OMIP table used")
    if omip_meta.get("found"):
        p = raw_dir / "omip.html"
        p.write_text(omip_meta["html"])
        add(p, omip_meta["fetched_at"], "OMIP raw page")
        pj = raw_dir / "omip.json"
        pj.write_text(
            json.dumps(
                {k: v for k, v in omip_meta.items() if k != "html"},
                indent=2,
            )
        )
        add(pj, omip_meta["fetched_at"], "OMIP selected settlement")
    manifest = {
        "origin": str(origin.date()),
        "created_at": fetched_at,
        "files": files,
        "inputs": {
            "prices": {k: v for k, v in price_meta.items() if not k.startswith("_")},
            "weather": {
                "source": wx_meta["source"],
                "fetched_at": wx_meta["fetched_at"],
                "days_mapped": wx_meta["days_mapped"],
                "archive_supplement": {k: v for k, v in wx_meta.get("archive_supplement", {}).items() if k != "raw"},
                "overlay": wx_hist_meta,
                "raw_files": [f["path"] for f in files if f["path"].startswith("raw/weather_")],
                "mapped_file": "weather_live.parquet",
            },
            "omip": {k: v for k, v in omip_meta.items() if k != "html"},
        },
    }
    manifest_path = archive_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    manifest["manifest_path"] = str(manifest_path)
    manifest["archive_dir"] = str(archive_dir)
    return manifest


def refresh_inputs(origin: pd.Timestamp, now=None, reuse_weather_cache: bool = True) -> dict:
    prices, price_meta = refresh_prices(origin, now=now)
    wx_mapped, wx_meta = fetch_live_weather(origin, now=now, reuse_cache=reuse_weather_cache)
    supp, supp_meta = fetch_previous_runs_supplement(origin, now=now)
    wx_meta["archive_supplement"] = supp_meta
    weather_comb, wx_hist_meta = combine_weather(origin, wx_mapped, supp)
    omip, omip_meta = fetch_live_omip(origin, now=now)
    missing = []
    if price_meta["missing_days"]:
        missing.append(f"prices: {', '.join(price_meta['missing_days'])}")
    if not omip_meta.get("found"):
        missing.append(f"OMIP weekly settlement not found (tried {omip_meta.get('tried', [])})")
    return {
        "prices": prices,
        "price_meta": price_meta,
        "wx_mapped": wx_mapped,
        "wx_meta": wx_meta,
        "weather": weather_comb,
        "wx_hist_meta": wx_hist_meta,
        "omip": omip,
        "omip_meta": omip_meta,
        "missing": missing,
    }


# --------------------------------------------------------------------------------------------------
# Our model replay / live issue
# --------------------------------------------------------------------------------------------------
def _history_origins(origin: pd.Timestamp, live_dir: Path, include_current: bool = True) -> list[pd.Timestamp]:
    """Backtest origins (CAND_START..EVAL_LAST) plus issued live origins before current + current."""
    origin = pd.Timestamp(origin).normalize()
    back = list(pd.date_range(pd.Timestamp(bt.CAND_START), pd.Timestamp(bt.EVAL_LAST), freq="7D"))
    # ensure Sundays
    back = [pd.Timestamp(d) for d in back if pd.Timestamp(d).day_of_week == 6]
    if origin <= pd.Timestamp(bt.EVAL_LAST):
        out = [o for o in back if o <= origin]
    else:
        out = list(back)
        if live_dir.exists():
            for p in sorted(live_dir.glob("*.csv")):
                try:
                    lo = pd.Timestamp(p.stem).normalize()
                except ValueError:
                    continue
                if pd.Timestamp(bt.EVAL_LAST) < lo < origin:
                    out.append(lo)
        if include_current and origin not in out:
            out.append(origin)
    return sorted(set(out))


def _load_or_compute_candidates(
    panel: dict,
    origins: list[pd.Timestamp],
    cache_read: Path,
    cache_write: Path,
    workers: int = 1,
    cand_kwargs: dict | None = None,
) -> dict[pd.Timestamp, dict[tuple, np.ndarray]]:
    cache_write.mkdir(parents=True, exist_ok=True)
    out: dict[pd.Timestamp, dict[tuple, np.ndarray]] = {}
    for o in origins:
        p_read = bt._cache_file(cache_read, o)
        p_write = bt._cache_file(cache_write, o)
        if p_read.exists():
            out[o] = bt._load_candidates(cache_read, o)
        elif p_write.exists() and p_write != p_read:
            z = np.load(p_write)
            out[o] = {bt._str_to_key(k): z[k].copy() for k in z.files}
        else:
            cand = model.forecast_candidates(
                panel, o, windows=bt.WINDOWS, alphas=bt.ALPHAS, transforms=bt.TRANSFORMS, **(cand_kwargs or {})
            )
            tmp = p_write.with_name(p_write.stem + ".tmp.npz")
            np.savez(tmp, **{bt._key_to_str(k): v for k, v in cand.items()})
            os.replace(tmp, p_write)
            out[o] = cand
    return out


def compute_ours(
    origin: pd.Timestamp,
    prices: pd.Series,
    weather: pd.DataFrame,
    omip: pd.DataFrame,
    live_dir: Path | None = None,
    cache_read: Path = bt.CACHE,
    cache_write: Path | None = None,
    now=None,
    cand_kwargs: dict | None = None,
) -> dict:
    """Replay the frozen nested backtest pipeline and return the issue forecast and bands.

    ``cand_kwargs`` select a model variant (``omie.v2.CAND_KW``); its caches must be its own.
    """
    t0 = time.time()
    o = pd.Timestamp(origin).normalize()
    origins = _history_origins(o, live_dir or OUT_DIR)
    panel = model.build_panel(
        prices,
        weather,
        omip,
        start=model.TRAIN_START,
        end=o,
    )
    cache_write = cache_write or bt.CACHE
    cand = _load_or_compute_candidates(panel, origins, cache_read, cache_write, cand_kwargs=cand_kwargs)
    weekly_table = bt.build_weekly_table(prices, omip)
    selection = bt.walk_forward_select(
        origins,
        cand,
        panel,
        eval_from=pd.Timestamp(bt.WARM_START),
        weekly_table=weekly_table,
    )
    all_out = [x for x in origins if x >= pd.Timestamp(bt.WARM_START)]
    final_df = bt.build_forecast_frames(all_out, selection["final_arrays"])
    bands = aci_bands(
        final_df,
        prices,
        alpha=bt.BAND_ALPHA,
        gamma=bt.BAND_GAMMA,
        span=bt.BAND_SPAN,
        min_scale=bt.BAND_MIN_SCALE,
    )
    bands["origin"] = pd.to_datetime(bands["origin"]).dt.normalize()
    bands["time"] = pd.to_datetime(bands["time"], utc=True)
    cur = bands[bands["origin"] == o].copy()
    if len(cur) == 0:
        raise LiveError(f"no forecast produced for origin {o.date()}")
    cur["origin"] = cur["origin"].dt.date
    cur = cur[["origin", "time", "lead", "yhat", "lo", "hi"]].sort_values(["lead", "time"]).reset_index(drop=True)
    if not np.isfinite(cur[["yhat", "lo", "hi"]].to_numpy(dtype="float64")).all():
        raise LiveError(f"non-finite our forecast values for {o.date()}")
    return {
        "frame": cur,
        "meta": selection["meta"].get(o, {}),
        "origins": origins,
        "seconds": time.time() - t0,
    }


# --------------------------------------------------------------------------------------------------
# Rival live issue through the frozen rivals project
# --------------------------------------------------------------------------------------------------
def _rival_rows(origins, omip_rule: str, prices, weather, omip, px_days) -> pd.DataFrame:
    parts = []
    origins = list(pd.DatetimeIndex(origins))
    for i in range(0, len(origins), 30):
        chunk = origins[i : i + 30]
        parts.append(ds.build(chunk, list(range(1, 8)), prices=prices, weather=weather, omip=omip, omip_rule=omip_rule))
    out = pd.concat(parts, ignore_index=True)
    dates = pd.DatetimeIndex(out["target"])
    pos = px_days.index.get_indexer(dates)
    arr = px_days.to_numpy(dtype="float64")
    vals = np.full(len(out), np.nan)
    ok = pos >= 0
    vals[ok] = arr[pos[ok], out["hour"].to_numpy()[ok]]
    out = out.copy()
    out["target_price"] = vals
    return out


def build_rival_features(
    origin: pd.Timestamp, prices: pd.Series, weather: pd.DataFrame, omip: pd.DataFrame, workdir: Path
) -> dict:
    features = workdir / "features"
    results = workdir / "results"
    features.mkdir(parents=True, exist_ok=True)
    (results / "dnn_search").mkdir(parents=True, exist_ok=True)
    if not RIVALS_FEATURES.exists():
        raise LiveError(f"missing rival feature cache {RIVALS_FEATURES}")
    for p in sorted(RIVALS_FEATURES.glob("train_*.parquet")):
        dst = features / p.name
        if p.name == "train_2026.parquet":
            continue
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(p.resolve(), dst)
    train2026 = pd.read_parquet(RIVALS_FEATURES / "train_2026.parquet")
    train2026["origin"] = pd.to_datetime(train2026["origin"]).dt.normalize()
    train2026["target"] = pd.to_datetime(train2026["target"]).dt.normalize()
    new_days = pd.date_range("2026-12-07", origin, freq="D")
    px_days = ds.to_days(prices)
    px_days.index = pd.DatetimeIndex(px_days.index).normalize()
    if len(new_days):
        new = _rival_rows(new_days, "target_week", prices, weather, omip, px_days)
        new["origin"] = pd.to_datetime(new["origin"]).dt.normalize()
        new["target"] = pd.to_datetime(new["target"]).dt.normalize()
        new = new[train2026.columns]
        train2026 = pd.concat([train2026, new], ignore_index=True)
    train2026 = train2026.sort_values(["origin", "lead", "hour"]).reset_index(drop=True)
    train2026.to_parquet(features / "train_2026.parquet", index=False)
    ev = _rival_rows([origin], "issue", prices, weather, omip, px_days)
    ev["origin"] = pd.to_datetime(ev["origin"]).dt.normalize()
    ev["target"] = pd.to_datetime(ev["target"]).dt.normalize()
    ev = ev[train2026.columns]
    ev.to_parquet(features / "eval.parquet", index=False)
    selected = RIVALS_RESULTS / "dnn_search" / "selected.json"
    if not selected.exists():
        raise LiveError(f"missing selected DNN trials {selected}")
    shutil.copy2(selected, results / "dnn_search" / "selected.json")
    return {"features": features, "results": results}


def _run_rival(kind: str, origin: pd.Timestamp, env: dict, timeout: int = 3600) -> tuple[pd.DataFrame, float]:
    if kind == "lear":
        code = (
            "import sys; sys.path.insert(0, '.'); "
            "import run_omie_lear as m; m._init_worker(); "
            f"print('RESULT', m._forecast_issue('{origin.date()}'))"
        )
        out_file = Path(env["OMIE_RESULTS_DIR"]) / "lear" / f"issue_{origin.date()}.parquet"
    elif kind == "dnn":
        code = (
            "import sys; sys.path.insert(0, '.'); "
            "import run_omie_dnn as m; m._init_worker(); "
            f"print('RESULT', m._issue_task('{origin.date()}'))"
        )
        out_file = Path(env["OMIE_RESULTS_DIR"]) / "dnn" / f"issue_{origin.date()}.parquet"
    else:
        raise ValueError(kind)
    t0 = time.time()
    proc = subprocess.run(
        ["uv", "run", "--project", str(RIVALS_ROOT), "--frozen", "python", "-c", code],
        check=False,
        cwd=str(RIVALS_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    secs = time.time() - t0
    if proc.returncode != 0:
        tail = (proc.stdout + "\n" + proc.stderr)[-3000:]
        raise LiveError(f"{kind.upper()} subprocess failed ({proc.returncode}):\n{tail}")
    if not out_file.exists():
        raise LiveError(f"{kind.upper()} did not write {out_file}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    frame = pd.read_parquet(out_file)
    frame["origin"] = pd.to_datetime(frame["origin"]).dt.date
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    frame["lead"] = frame["lead"].astype(int)
    if frame["yhat"].isna().any():
        raise LiveError(f"{kind.upper()} produced NaN forecasts for {origin.date()}")
    return frame[["origin", "time", "lead", "yhat"]], secs


def run_rivals(origin: pd.Timestamp, prices, weather, omip, workdir: Path) -> dict:
    t0 = time.time()
    dirs = build_rival_features(origin, prices, weather, omip, workdir)
    base_env = dict(os.environ)
    base_env["OMIE_FEATURES_DIR"] = str(dirs["features"])
    base_env["OMIE_RESULTS_DIR"] = str(dirs["results"])
    env_lear = dict(base_env)
    env_dnn = dict(base_env)
    code_lear = (
        "import sys; sys.path.insert(0, '.'); "
        "import run_omie_lear as m; m._init_worker(); "
        f"print('RESULT', m._forecast_issue('{origin.date()}'))"
    )
    code_dnn = (
        "import sys; sys.path.insert(0, '.'); "
        "import run_omie_dnn as m; m._init_worker(); "
        f"print('RESULT', m._issue_task('{origin.date()}'))"
    )

    def launch(kind, code, env):
        t1 = time.time()
        proc = subprocess.run(
            ["uv", "run", "--project", str(RIVALS_ROOT), "--frozen", "python", "-c", code],
            check=False,
            cwd=str(RIVALS_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=3600,
        )
        return kind, proc, time.time() - t1

    import concurrent.futures as cf

    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [
            ex.submit(launch, "lear", code_lear, env_lear),
            ex.submit(launch, "dnn", code_dnn, env_dnn),
        ]
        results = [f.result() for f in futs]
    frames = {}
    timings = {}
    for kind, proc, secs in results:
        if proc.returncode != 0:
            tail = (proc.stdout + "\n" + proc.stderr)[-3000:]
            raise LiveError(f"{kind.upper()} subprocess failed ({proc.returncode}):\n{tail}")
        if kind == "lear":
            out_file = dirs["results"] / "lear" / f"issue_{origin.date()}.parquet"
        else:
            out_file = dirs["results"] / "dnn" / f"issue_{origin.date()}.parquet"
        if not out_file.exists():
            raise LiveError(f"{kind.upper()} did not write {out_file}:\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
        frame = pd.read_parquet(out_file)
        frame["origin"] = pd.to_datetime(frame["origin"]).dt.date
        frame["time"] = pd.to_datetime(frame["time"], utc=True)
        frame["lead"] = frame["lead"].astype(int)
        if frame["yhat"].isna().any() or not np.isfinite(frame["yhat"]).all():
            raise LiveError(f"{kind.upper()} produced NaN forecasts for {origin.date()}")
        frames[kind] = frame[["origin", "time", "lead", "yhat"]].sort_values(["lead", "time"]).reset_index(drop=True)
        timings[kind] = secs
    return {
        "lear": frames["lear"],
        "dnn": frames["dnn"],
        "dirs": dirs,
        "timings": timings,
        "seconds": time.time() - t0,
    }


# --------------------------------------------------------------------------------------------------
# Day-level cheap probabilities and pick
# --------------------------------------------------------------------------------------------------
def _load_model_history(
    origin: pd.Timestamp, live_dir: Path, ours_col: str = "ours", base: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Hourly ours, lear and dnn forecasts of every issue before ``origin`` (backtest, then live files).

    ``ours_col`` names the live CSV column used as ``ours`` (``ours_v2`` for the challenger, whose backtest
    ``base`` is `omie.v2.backtest_base`); live issues where it is missing or empty are left out.
    """
    from omie import combo

    b = combo.backtest_base() if base is None else base
    frames = [b[b["origin"] < origin]]
    if live_dir.exists():
        for p in sorted(live_dir.glob("*.csv")):
            try:
                lo = pd.Timestamp(p.stem).normalize()
            except ValueError:
                continue
            if lo >= origin or lo in set(b["origin"]):
                continue
            f = pd.read_csv(p)
            if not {"time_utc", ours_col, "lear", "dnn"} <= set(f.columns):
                continue
            if not np.isfinite(f[ours_col].to_numpy(dtype=float)).all():
                continue
            frames.append(
                pd.DataFrame(
                    {
                        "origin": lo,
                        "time": pd.to_datetime(f["time_utc"], utc=True),
                        "lead": f["lead"].astype(int),
                        "ours": f[ours_col].astype(float),
                        "lear": f["lear"].astype(float),
                        "dnn": f["dnn"].astype(float),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def cheap_probabilities(cur: pd.DataFrame, history: pd.DataFrame, prices: pd.Series, origin: pd.Timestamp) -> pd.Series:
    """Our probability of a cheap weekday for each target date using earlier-week error scenarios."""
    cur_local = _local_day_index(pd.to_datetime(cur["time"], utc=True))
    cur_dates = pd.DatetimeIndex(sorted(cur_local.unique()))
    if len(cur_dates) != 7:
        # DST week still has 7 local calendar dates
        raise LiveError(f"expected 7 target dates, got {len(cur_dates)}")
    cur_daily = cur.assign(_date=cur_local).groupby("_date")["yhat"].mean().reindex(cur_dates).to_numpy(dtype="float64")
    scenarios: list[np.ndarray] = []
    if len(history):
        h = history.copy()
        px = prices.copy()
        px.index = pd.to_datetime(px.index, utc=True)
        h["actual"] = px.reindex(h["time"].to_numpy()).to_numpy(dtype="float64")
        h = h.dropna(subset=["actual"])
        h["date"] = _local_day_index(pd.to_datetime(h["time"], utc=True))
        for _, g in h.groupby("origin"):
            if len(g) == 0:
                continue
            daily = g.groupby("date").agg(yhat=("yhat", "mean"), actual=("actual", "mean"))
            dts = pd.DatetimeIndex(daily.index)
            if len(daily) != 7 or sorted(dts.day_of_week.tolist()) != list(range(7)):
                continue
            daily = daily.loc[dts[np.argsort(dts.day_of_week)]]
            scenarios.append((daily["actual"] - daily["yhat"]).to_numpy(dtype="float64"))
    out = pd.Series(np.nan, index=pd.DatetimeIndex(cur_dates).tz_localize(None), dtype="float64")
    if not scenarios:
        return out
    weekdays = np.array([pd.Timestamp(d).day_of_week for d in cur_dates])
    wf = weekdays < 5
    if not wf.any():
        return out
    for j, d in enumerate(cur_dates):
        if weekdays[j] >= 5:
            continue
        ev = 0.0
        for sc in scenarios:
            sim = cur_daily + sc
            wm = float(np.mean(sim[wf]))
            ev += float(sim[j] <= wm - 0.15 * abs(wm))
        out[pd.Timestamp(d).normalize()] = ev / len(scenarios)
    return out


def pick_cheapest_weekday(cur: pd.DataFrame, origin: pd.Timestamp) -> str:
    local_days = _local_day_index(pd.to_datetime(cur["time"], utc=True))
    days = pd.DatetimeIndex(sorted(local_days.unique()))
    wf = [d for d in days if pd.Timestamp(d).day_of_week < 5]
    if len(wf) != 5:
        raise LiveError(f"expected five Monday-Friday dates for {origin.date()}, got {len(wf)}")
    daily = cur.assign(_date=local_days).groupby("_date")["yhat"].mean()
    vals = {d: float(daily.loc[d]) for d in wf}
    best = min(vals, key=lambda d: (vals[d], d))
    return str(pd.Timestamp(best).date())


# --------------------------------------------------------------------------------------------------
# Git plumbing
# --------------------------------------------------------------------------------------------------
V2_COLUMNS = ["combo_v2", "combo_v2_lo80", "combo_v2_hi80", "ours_v2", "pick_v2"]


def _add_v2(
    merged: pd.DataFrame, origin: pd.Timestamp, inputs: dict, out_dir: Path, cache_write: Path | None, now=None
) -> pd.DataFrame:
    """Add the PREREG-precio-v2 columns: ours_v2, its combination with LEAR and DNN, band and Mon-Fri pick."""
    from omie import v2

    res = compute_ours(
        origin,
        inputs["prices"],
        inputs["weather"],
        inputs["omip"],
        live_dir=out_dir,
        cache_read=v2.CACHE,
        cache_write=cache_write or v2.CACHE,
        now=now,
        cand_kwargs=v2.CAND_KW,
    )
    o2 = res["frame"][["time", "lead", "yhat"]].rename(columns={"yhat": "ours_v2"})
    o2["time"] = pd.to_datetime(o2["time"], utc=True)
    m = merged.merge(o2, on=["time", "lead"], how="left")
    if len(m) != len(merged) or not np.isfinite(m["ours_v2"].to_numpy(dtype=float)).all():
        raise LiveError("ours_v2 does not cover every issue hour")
    cur = m[["time", "lead", "ours_v2", "lear", "dnn"]].rename(columns={"ours_v2": "ours"})
    cur["origin"] = origin
    hist = _load_model_history(origin, out_dir, ours_col="ours_v2", base=v2.backtest_base())
    cf = v2.combo_v2_frame(pd.concat([hist, cur], ignore_index=True), inputs["prices"])
    c = cf[cf["origin"] == origin][["time", "yhat", "lo", "hi"]]
    m = m.merge(c.rename(columns={"yhat": "combo_v2", "lo": "combo_v2_lo80", "hi": "combo_v2_hi80"}), on="time")
    if len(m) != len(merged) or not np.isfinite(m[["combo_v2", "combo_v2_lo80", "combo_v2_hi80"]].to_numpy()).all():
        raise LiveError("combo_v2 does not cover every issue hour")
    m["pick_v2"] = pick_cheapest_weekday(m[["time", "lead", "combo_v2"]].rename(columns={"combo_v2": "yhat"}), origin)
    return m


def _git(repo: Path, args: list[str], env: dict | None = None, input_bytes: bytes | None = None) -> str:
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    proc = subprocess.run(
        ["git", "-C", str(repo)] + args,
        check=False,
        env=full_env,
        input=input_bytes,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise LiveError(f"git {' '.join(args)} failed: {proc.stderr.decode(errors='replace')}")
    return proc.stdout.decode().strip()


def commit_live_files(
    repo: Path,
    files: dict[str, bytes],
    branch: str = BRANCH,
    message: str = "live: OMIE update",
    push: bool = False,
    replace_only: str | None = None,
) -> str:
    """Commit files to refs/heads/<branch> with plumbing, without touching HEAD or the worktree."""
    repo = Path(repo)
    branch_ref = f"refs/heads/{branch}"
    probe = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", branch_ref], check=False, capture_output=True
    )
    parent = probe.stdout.decode().strip() if probe.returncode == 0 else None
    author_name = _git(repo, ["config", "user.name"]) if _git_config_exists(repo, "user.name") else "omie-live"
    author_email = (
        _git(repo, ["config", "user.email"]) if _git_config_exists(repo, "user.email") else "omie-live@localhost"
    )
    commit_env = {
        "GIT_AUTHOR_NAME": author_name,
        "GIT_AUTHOR_EMAIL": author_email,
        "GIT_COMMITTER_NAME": author_name,
        "GIT_COMMITTER_EMAIL": author_email,
    }
    with tempfile.TemporaryDirectory(prefix="omie-live-git-") as td:
        index = Path(td) / "index"
        env = {**commit_env, "GIT_INDEX_FILE": str(index)}
        blob_shas: dict[str, str] = {}
        for rel, content in files.items():
            blob = subprocess.run(
                ["git", "-C", str(repo), "hash-object", "-w", "--stdin"],
                check=False,
                input=content,
                capture_output=True,
                env=env,
            )
            if blob.returncode != 0:
                raise LiveError(f"git hash-object failed: {blob.stderr.decode(errors='replace')}")
            blob_shas[rel] = blob.stdout.decode().strip()
        if parent:
            _git(repo, ["read-tree", parent], env=env)
        else:
            _git(repo, ["read-tree", "--empty"], env=env)
        for rel, sha in blob_shas.items():
            _git(repo, ["update-index", "--add", "--cacheinfo", f"100644,{sha},{rel}"], env=env)
        tree = _git(repo, ["write-tree"], env=env)
        commit_args = ["commit-tree", tree]
        if parent:
            commit_args += ["-p", parent]
        commit_args += ["-m", message]
        commit = _git(repo, commit_args, env=commit_env)
        old = parent or ("0" * 40)
        _git(repo, ["update-ref", branch_ref, commit, old], env=env)
    if push:
        _git(repo, ["push", "origin", f"{branch_ref}:{branch_ref}"])
    return commit


def _git_config_exists(repo: Path, key: str) -> bool:
    r = subprocess.run(["git", "-C", str(repo), "config", "--get", key], check=False, capture_output=True)
    return r.returncode == 0 and bool(r.stdout.strip())


# --------------------------------------------------------------------------------------------------
# Issue orchestration
# --------------------------------------------------------------------------------------------------
def _write_issue_outputs(
    out_dir: Path, origin: pd.Timestamp, csv_bytes: bytes, inputs_bytes: bytes
) -> tuple[Path, Path]:
    csv_path = out_dir / f"{origin.date()}.csv"
    inp_path = out_dir / f"{origin.date()}.inputs.json"
    if csv_path.exists() or inp_path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing live issue output(s): "
            f"{[str(p) for p in (csv_path, inp_path) if p.exists()]}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp1 = csv_path.with_suffix(".csv.tmp")
    tmp2 = inp_path.with_suffix(".json.tmp")
    tmp1.write_bytes(csv_bytes)
    tmp2.write_bytes(inputs_bytes)
    os.replace(tmp1, csv_path)
    os.replace(tmp2, inp_path)
    return csv_path, inp_path


def prepare_inputs(origin_arg: str | None, now=None) -> dict:
    origin = resolve_origin(origin_arg, now)
    res = refresh_inputs(origin, now=now, reuse_weather_cache=False)
    if res["missing"]:
        raise LiveError("prepare incomplete: " + "; ".join(res["missing"]))
    return {
        "origin": str(origin.date()),
        "prices_last": res["price_meta"]["last_local_date"],
        "omip_session": res["omip_meta"].get("session"),
        "weather_fetched_at": res["wx_meta"]["fetched_at"],
    }


def issue_live(
    origin_arg: str | None = None,
    dry_run: bool = False,
    push: bool = False,
    now=None,
    repo: Path = ROOT,
    out_dir: Path | None = None,
    archive_root: Path | None = None,
    cache_read: Path = bt.CACHE,
    cache_write: Path | None = None,
) -> dict:
    t0 = time.time()
    origin = resolve_origin(origin_arg, now)
    now_local = _now_local(now)
    if not dry_run:
        check_deadline(origin, now_local)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="omie-live-dry-") if dry_run else None
    tmp_dir = Path(tmp_ctx.name) if tmp_ctx else None
    out_dir = out_dir or (tmp_dir / "live/omie" if dry_run else OUT_DIR)
    archive_dir = (archive_root or LIVE_RAW) / f"{origin.date()}"
    if dry_run:
        archive_dir = tmp_dir / "archive" / f"{origin.date()}"
    work_dir = (tmp_dir / "work") if dry_run else Path(tempfile.mkdtemp(prefix=f"omie-live-work-{origin.date()}-"))
    timings: dict[str, float] = {}
    try:
        t1 = time.time()
        inputs = refresh_inputs(origin, now=now, reuse_weather_cache=True)
        if inputs["missing"]:
            detail = "; ".join(inputs["missing"])
            extra = (
                f" (weather OK fetched {inputs['wx_meta']['fetched_at']}; "
                f"OMIP {'OK session ' + str(inputs['omip_meta'].get('session')) if inputs['omip_meta'].get('found') else 'missing'})"
            )
            raise LiveError(f"incomplete live inputs for origin {origin.date()}: {detail}{extra}")
        timings["inputs"] = time.time() - t1
        manifest = _write_archive(
            archive_dir,
            origin,
            inputs["prices"],
            inputs["wx_mapped"],
            inputs["wx_meta"],
            inputs["wx_hist_meta"],
            inputs["price_meta"],
            inputs["omip"],
            inputs["omip_meta"],
            now=now,
        )
        t1 = time.time()
        ours_res = compute_ours(
            origin,
            inputs["prices"],
            inputs["weather"],
            inputs["omip"],
            live_dir=out_dir,
            cache_read=cache_read,
            cache_write=(tmp_dir / "cache_ours" if dry_run else (cache_write or bt.CACHE)),
            now=now,
        )
        timings["ours"] = time.time() - t1
        t1 = time.time()
        rivals = run_rivals(origin, inputs["prices"], inputs["weather"], inputs["omip"], work_dir)
        timings["rivals"] = time.time() - t1
        timings.update({f"rival_{k}": v for k, v in rivals["timings"].items()})
        t1 = time.time()
        ours = ours_res["frame"]
        lear = rivals["lear"].rename(columns={"yhat": "lear"})[["time", "lead", "lear"]]
        dnn = rivals["dnn"].rename(columns={"yhat": "dnn"})[["time", "lead", "dnn"]]
        merged = ours.rename(columns={"yhat": "ours", "lo": "ours_lo80", "hi": "ours_hi80"})
        merged = merged.merge(lear, on=["time", "lead"], how="inner").merge(dnn, on=["time", "lead"], how="inner")
        if len(merged) != len(ours):
            raise LiveError(
                f"model row mismatch: ours {len(ours)}, merged {len(merged)}, lear {len(lear)}, dnn {len(dnn)}"
            )
        merged["time"] = pd.to_datetime(merged["time"], utc=True)
        local = merged["time"].dt.tz_convert(TZ)
        merged["time_utc"] = merged["time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        merged["local_time"] = local.dt.strftime("%Y-%m-%dT%H:%M:%S%z")
        merged["local_time"] = merged["local_time"].str[:-2] + ":" + merged["local_time"].str[-2:]
        merged["local_date"] = local.dt.strftime("%Y-%m-%d")
        merged["lead"] = merged["lead"].astype(int)
        # Preregistered forecaster (PREREG-precio.md): walk-forward combination of ours, LEAR and DNN.
        from omie import combo

        cur_base = merged[["time", "lead", "ours", "lear", "dnn"]].copy()
        cur_base["origin"] = origin
        base = pd.concat([_load_model_history(origin, out_dir), cur_base], ignore_index=True)
        cf = combo.combo_frame(base, inputs["prices"])
        cur_c = cf[cf["origin"] == origin][["time", "yhat", "lo", "hi", "w_ours", "w_lear", "w_dnn"]]
        if len(cur_c) != len(merged):
            raise LiveError(f"combination row mismatch: {len(cur_c)} vs {len(merged)}")
        merged = merged.merge(
            cur_c.rename(columns={"yhat": "combo", "lo": "combo_lo80", "hi": "combo_hi80"}), on="time", how="left"
        )
        combo_cur = merged[["time", "lead", "combo"]].rename(columns={"combo": "yhat"})
        combo_hist = cf[cf["origin"] < origin][["origin", "time", "lead", "yhat"]]
        settle = inputs["omip_meta"].get("settle")
        if settle is None or not np.isfinite(settle):
            raise LiveError(f"OMIP settlement missing for {origin.date()}")
        merged["omip_weekly"] = float(settle)
        # Day-level cheap probabilities and chosen cheapest Mon-Fri day.
        probs = cheap_probabilities(combo_cur, combo_hist, inputs["prices"], origin)
        dates = pd.DatetimeIndex(pd.to_datetime(merged["local_date"]))
        merged["p_cheap"] = [
            float(probs.loc[pd.Timestamp(d)]) if pd.Timestamp(d) in probs.index else np.nan for d in dates
        ]
        weekend = dates.day_of_week >= 5
        merged.loc[weekend, "p_cheap"] = np.nan
        pick = pick_cheapest_weekday(combo_cur, origin)
        merged["pick"] = pick
        # Challenger v2 (PREREG-precio-v2.md), computed after the preregistered combination: a failure leaves
        # every v1 column as it is and the v2 columns empty.
        t1 = time.time()
        try:
            merged = _add_v2(
                merged,
                origin,
                inputs,
                out_dir,
                cache_write=(tmp_dir / "cache_ours_v2" if dry_run else None),
                now=now,
            )
            v2_status = {"ok": True}
        except Exception as exc:  # noqa: BLE001 - the challenger must never block the preregistered issue
            for c in V2_COLUMNS:
                merged[c] = "" if c == "pick_v2" else np.nan
            v2_status = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        timings["v2"] = time.time() - t1
        cols = [
            "time_utc",
            "local_time",
            "local_date",
            "lead",
            "combo",
            "combo_lo80",
            "combo_hi80",
            "ours",
            "ours_lo80",
            "ours_hi80",
            "lear",
            "dnn",
            "omip_weekly",
            "p_cheap",
            "pick",
            "w_ours",
            "w_lear",
            "w_dnn",
            *V2_COLUMNS,
        ]
        out = merged[cols].sort_values(["lead", "time_utc"]).reset_index(drop=True)
        csv_bytes = out.to_csv(index=False, na_rep="").encode()
        inputs_obj = dict(manifest)
        inputs_obj["v2"] = v2_status
        inputs_obj["wall_seconds"] = round(time.time() - t0, 3)
        inputs_obj["timings"] = {k: round(v, 3) for k, v in timings.items()}
        inputs_bytes = (json.dumps(inputs_obj, indent=2, sort_keys=True) + "\n").encode()
        csv_path, inp_path = _write_issue_outputs(out_dir, origin, csv_bytes, inputs_bytes)
        timings["total_before_commit"] = time.time() - t0
        commit = None
        if not dry_run:
            check_deadline(origin, _now_local(None))
            commit = commit_live_files(
                repo,
                {
                    f"live/omie/{csv_path.name}": csv_bytes,
                    f"live/omie/{inp_path.name}": inputs_bytes,
                },
                branch=BRANCH,
                message=f"live: OMIE issue for {origin.date()}",
                push=push,
            )
        result = {
            "origin": str(origin.date()),
            "dry_run": dry_run,
            "csv_path": str(csv_path),
            "inputs_path": str(inp_path),
            "archive_dir": str(archive_dir),
            "rows": int(len(out)),
            "pick": pick,
            "omip_settle": float(settle),
            "commit": commit,
            "parquet_frames": {
                "lear": rivals["lear"],
                "dnn": rivals["dnn"],
            },
            "rival_dirs": rivals["dirs"],
            "timings": timings,
            "wall_seconds": time.time() - t0,
            "first_rows": out.head(5),
        }
        return result
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        else:
            shutil.rmtree(work_dir, ignore_errors=True)


# --------------------------------------------------------------------------------------------------
# Weekly scoring
# --------------------------------------------------------------------------------------------------
def _price_days_complete(prices: pd.Series) -> set[pd.Timestamp]:
    local = _local_day_index(prices.index)
    counts = pd.Series(1, index=local).groupby(level=0).sum()
    out = set()
    for d, n in counts.items():
        dd = pd.Timestamp(d).normalize()
        if int(n) == expected_day_hours(dd.date()):
            out.add(dd)
    return out


def _live_csv_frames(path: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict]:
    f = pd.read_csv(path)
    origin = pd.Timestamp(path.stem).normalize()
    f["time"] = pd.to_datetime(f["time_utc"], utc=True)
    f["lead"] = f["lead"].astype(int)
    models = {}
    for name in SCORE_MODELS:
        models[name] = pd.DataFrame(
            {
                "origin": origin.date(),
                "time": f["time"],
                "lead": f["lead"],
                "yhat": f[name].astype(float),
            }
        )
    if "combo_v2" in f.columns:
        models["combo_v2"] = pd.DataFrame(
            {"origin": origin.date(), "time": f["time"], "lead": f["lead"], "yhat": f["combo_v2"].astype(float)}
        )
    band = f[["time", "lead", "combo_lo80", "combo_hi80"]].copy()
    prob_map = {}
    if "p_cheap" in f.columns:
        for d, g in f.groupby("local_date"):
            vals = g["p_cheap"].dropna()
            if len(vals):
                prob_map[pd.Timestamp(d).normalize()] = float(vals.iloc[0])
    info = {
        "origin": origin,
        "band": band,
        "probs": prob_map,
        "pick": f["pick"].iloc[0] if "pick" in f and len(f) else None,
    }
    return f, models, info


def _refresh_prices_for_score(live_dir: Path, now=None) -> tuple[pd.Series, list[str]]:
    """Load prices and fetch recent missing days up to today/min needed, returning missing list."""
    path = DATA / "prices.parquet"
    if not path.exists():
        raise LiveError(f"missing prices {path}")
    base = pd.read_parquet(path)
    s = base["price"] if "price" in base else base.iloc[:, 0]
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    else:
        s.index = s.index.tz_convert("UTC")
    s = s.sort_index().rename("price")
    counts = _local_day_counts(s)
    last_day = pd.Timestamp(max(counts.index)).date()
    origin_dates = []
    if live_dir.exists():
        for p in sorted(live_dir.glob("*.csv")):
            try:
                origin_dates.append(pd.Timestamp(p.stem).normalize())
            except ValueError:
                continue
    today = _now_local(now).date()
    needed = max((o + pd.Timedelta(days=7) for o in origin_dates), default=pd.Timestamp(last_day))
    target = min(pd.Timestamp(needed).date(), today)
    missing = []
    if target > last_day:
        for d in pd.date_range(pd.Timestamp(last_day) + pd.Timedelta(days=1), target, freq="D"):
            day = d.date()
            try:
                part, _ = od.fetch_omie_day(day)
            except (ValueError, KeyError, OSError) as exc:
                missing.append(f"{day}: {exc}")
                continue
            if part is None:
                missing.append(str(day))
                continue
            s = pd.concat([s, part])
    s = s[~s.index.duplicated(keep="last")].sort_index().rename("price")
    s.index.name = "time"
    return s, missing


def _score_markdown(
    scored: list[pd.DataFrame],
    models_frames: dict[str, pd.DataFrame],
    prices: pd.Series,
    omip: pd.DataFrame | None,
    band_df: pd.DataFrame,
    prob_map: dict[pd.Timestamp, float],
    n_boot: int = 200,
    now=None,
) -> str:
    n_weeks = len(scored)
    origin_list = [str(pd.Timestamp(o).date()) for o in sorted({f["origin"].iloc[0] for f in scored})]
    heading = (
        f"# OMIE live score — no concluyente ({n_weeks} semanas < {MIN_SCORED_WEEKS})"
        if n_weeks < MIN_SCORED_WEEKS
        else f"# OMIE live score ({n_weeks} semanas)"
    )
    md = [heading, ""]
    md += [
        f"Generated: {_now_local(now).strftime('%Y-%m-%d %H:%M %Z')}",
        "",
        f"Scored weeks: **{n_weeks}**; origins: {', '.join(origin_list) if origin_list else 'none'}. "
        f"Threshold for a conclusive heading: {MIN_SCORED_WEEKS} weeks.",
        "",
    ]
    if n_weeks == 0:
        md += ["No issued week has seven complete price days yet.", ""]
        return "\n".join(md) + "\n"
    mae = mt.mae_metrics(models_frames, prices)
    md += ["## Hourly MAE and rMAE (vs copying 7 days before)", ""]
    rows = []
    for name in SCORE_MODELS:
        m = mae["overall"]["models"][name]
        rows.append([name, mt._fmt(m["mae"]), mt._fmt(m["rmae"], 3)])
    rows.append(["naive (copy 7d)", mt._fmt(mae["overall"]["naive_mae"]), "1.000"])
    md += [mt._md_table(["model", "MAE EUR/MWh", "rMAE"], rows), ""]
    md += ["### MAE by lead", ""]
    rows = []
    for k in sorted(mae["by_lead"]):
        blk = mae["by_lead"][k]
        rows.append([k] + [mt._fmt(blk["models"][n]["mae"]) for n in SCORE_MODELS] + [blk["n_hours"]])
    md += [mt._md_table(["lead", *SCORE_MODELS, "hours"], rows), ""]

    md += ["## Weekly Diebold-Mariano", ""]
    if n_weeks >= 2:
        dm = mt.weekly_dm_metrics(models_frames, prices, reference="combo", n_boot=min(n_boot, 500), seed=0)
        rows = []
        for pair, v in dm["pairs"].items():
            rows.append([pair, mt._fmt(v["mae_diff"]), mt._fmt(v["dm"], 3), mt._fmt(v["p"], 4), v["n_weeks"]])
        md += [mt._md_table(["pair", "MAE diff", "DM", "p", "weeks"], rows), ""]
    else:
        md += ["Pending: fewer than 2 scored weeks.", ""]

    md += ["## Weekly mean against OMIP futures (raw and corrected)", ""]
    if omip is not None and len(omip):
        try:
            om = mt.omip_metrics(models_frames, prices, omip, n_boot=min(n_boot, 500), seed=0)
            rows = []
            for version in ("raw", "corrected", "corrected_rolling26"):
                for name in SCORE_MODELS:
                    m = om[version][name]
                    rows.append(
                        [
                            version,
                            name,
                            m["n_weeks"],
                            mt._fmt(m["mae"]),
                            mt._fmt(m["omip_mae"]),
                            mt._fmt(m["diff"]),
                            mt._fmt(m["p"], 4),
                        ]
                    )
            md += [
                mt._md_table(["version", "model", "weeks", "MAE", "OMIP MAE", "diff", "p"], rows),
                "",
            ]
        except (ValueError, KeyError, ZeroDivisionError, IndexError) as exc:
            md += [f"OMIP weekly mean pending/unavailable: {type(exc).__name__}: {exc}", ""]
    else:
        md += ["No OMIP settlements available for scored weeks.", ""]

    md += ["## Monday-Friday capture", ""]
    try:
        cap = mt.capture_metrics({"combo": models_frames["combo"]}, prices, n_boot=min(n_boot, 500), seed=0)
        c = cap["mon_fri"].get("combo")
        if c is None:
            md += ["Pending: capture unavailable.", ""]
        else:
            rows = [["combo capture", mt._fmt(c["capture"], 3), mt._fmt(c["lo"], 3), mt._fmt(c["hi"], 3), c["n_weeks"]]]
            for bname, b in c["baselines"].items():
                rows.append(
                    [
                        f"combo vs {bname} (diff)",
                        mt._fmt(b["diff"], 3),
                        mt._fmt(b["diff_lo"], 3),
                        mt._fmt(b["diff_hi"], 3),
                        b["n_weeks"],
                    ]
                )
                rows.append(
                    [
                        f"baseline {bname} capture",
                        mt._fmt(b["capture"], 3),
                        mt._fmt(b["lo"], 3),
                        mt._fmt(b["hi"], 3),
                        b["n_weeks"],
                    ]
                )
            md += [mt._md_table(["measure", "capture/diff", "CI lo", "CI hi", "weeks"], rows), ""]
    except (ValueError, KeyError, ZeroDivisionError, IndexError) as exc:
        md += [f"Capture unavailable: {type(exc).__name__}: {exc}", ""]

    md += ["## 80 % band coverage (combo)", ""]
    b = band_df.copy()
    b["actual"] = prices.reindex(pd.to_datetime(b["time"], utc=True).to_numpy()).to_numpy()
    b = b.dropna(subset=["actual", "combo_lo80", "combo_hi80"])
    if len(b):
        cov = float(((b["actual"] >= b["combo_lo80"]) & (b["actual"] <= b["combo_hi80"])).mean())
        width = float((b["combo_hi80"] - b["combo_lo80"]).mean())
        rows = [["overall", mt._fmt(cov, 3), mt._fmt(width, 2), len(b)]]
        for k, g in b.groupby("lead"):
            ck = float(((g["actual"] >= g["combo_lo80"]) & (g["actual"] <= g["combo_hi80"])).mean())
            rows.append([int(k), mt._fmt(ck, 3), mt._fmt(float((g["combo_hi80"] - g["combo_lo80"]).mean()), 2), len(g)])
        md += [mt._md_table(["lead", "coverage", "mean width", "hours"], rows), ""]
    else:
        md += ["No priced hours for band coverage yet.", ""]

    md += ["## Relative economic value (día barato, Mon-Fri)", ""]
    if prob_map:
        probs = pd.Series(prob_map).sort_index()
        if len(probs):
            try:
                rev = mt.relative_economic_value(probs, prices, n_boot=min(n_boot, 200), seed=0)
                md += [
                    mt._md_table(
                        ["weeks", "days", "Brier", "C/L where V>0"],
                        [
                            [
                                rev["n_weeks"],
                                rev["n_days"],
                                mt._fmt(rev["brier"], 4),
                                str(rev["positive_range"]),
                            ]
                        ],
                    ),
                    "",
                ]
            except (ValueError, KeyError, ZeroDivisionError, IndexError) as exc:
                md += [f"REV unavailable: {type(exc).__name__}: {exc}", ""]
        else:
            md += ["No day-level probabilities yet.", ""]
    else:
        md += ["No day-level probabilities yet.", ""]

    md += ["## Meta (PREREG-precio.md)", ""]
    try:
        g = mt.goal({n: models_frames[n] for n in ("combo", "lear", "dnn")}, prices, omip, candidate="combo")
        rows = []
        for name, c in g["conditions"].items():
            val = c.get("value")
            val = ", ".join(f"{k} {mt._fmt(v)}" for k, v in val.items()) if isinstance(val, dict) else mt._fmt(val)
            rows.append([name, val, str(c.get("threshold")), "yes" if c.get("pass") else "no"])
        md += [mt._md_table(["condition", "value", "threshold", "pass"], rows), ""]
        label = "no concluyente" if n_weeks < MIN_SCORED_WEEKS else ("alcanzada" if g["pass"] else "no alcanzada")
        md += [f"Meta: **{label}**.", ""]
    except (ValueError, KeyError, ZeroDivisionError, IndexError, TypeError) as exc:
        md += [f"Goal check unavailable: {type(exc).__name__}: {exc}", ""]
    return "\n".join(md) + "\n"


def _v2_section(parts: dict[str, list[pd.DataFrame]], missing: list[str], prices: pd.Series, omip) -> str:
    """Challenger goal (PREREG-precio-v2.md) on the weeks where combo_v2 was issued."""
    n = len(parts["combo_v2"])
    md = ["", "## Retador v2 (PREREG-precio-v2.md)", ""]
    md += [f"Semanas puntuadas con v2: {n}; sin v2: {len(missing)}" + (f" ({', '.join(missing)})" if missing else "")]
    md += [""]
    if n == 0:
        return "\n".join(md + ["Todavía no hay semanas de v2 puntuadas.", ""]) + "\n"
    try:
        frames = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
        g = mt.goal(frames, prices, omip, candidate="combo_v2")
        rows = []
        for name, c in g["conditions"].items():
            val = c.get("value")
            val = ", ".join(f"{k} {mt._fmt(v)}" for k, v in val.items()) if isinstance(val, dict) else mt._fmt(val)
            rows.append([name, val, str(c.get("threshold")), "yes" if c.get("pass") else "no"])
        md += [mt._md_table(["condition", "value", "threshold", "pass"], rows), ""]
        label = "no concluyente" if n < MIN_SCORED_WEEKS else ("alcanzada" if g["pass"] else "no alcanzada")
        md += [f"Meta v2: **{label}**.", ""]
    except (ValueError, KeyError, ZeroDivisionError, IndexError, TypeError) as exc:
        md += [f"Goal check unavailable: {type(exc).__name__}: {exc}", ""]
    return "\n".join(md) + "\n"


def build_live_omip_table(live_dir: Path, base_omip: pd.DataFrame | None = None) -> pd.DataFrame | None:
    paths = sorted(live_dir.glob("*.csv")) if live_dir.exists() else []
    if not paths:
        return base_omip
    frames = []
    if base_omip is not None and len(base_omip):
        b = base_omip.copy()
        b.index = pd.DatetimeIndex(b.index).normalize()
        frames.append(b)
    for p in paths:
        origin = pd.Timestamp(p.stem).normalize()
        f = pd.read_csv(p)
        if "omip_weekly" not in f or not len(f):
            continue
        settle = float(f["omip_weekly"].iloc[0])
        session = origin - pd.Timedelta(days=2)
        inp = live_dir / f"{p.stem}.inputs.json"
        if inp.exists():
            try:
                meta = json.loads(inp.read_text())
                s = meta.get("inputs", {}).get("omip", {}).get("session")
                if s:
                    session = pd.Timestamp(s)
            except (ValueError, OSError):
                pass
        monday = origin + pd.Timedelta(days=1)
        frames.append(
            pd.DataFrame(
                {"settle": [settle], "session": [session], "volume": [0.0]},
                index=pd.DatetimeIndex([monday], name="monday"),
            )
        )
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="last")]


def score_live(
    live_dir: Path | None = None,
    prices: pd.Series | None = None,
    omip: pd.DataFrame | None = None,
    now=None,
    n_boot: int = 200,
    write: bool = True,
    commit: bool = True,
    push: bool = False,
    repo: Path = ROOT,
    refresh: bool = True,
) -> dict:
    live_dir = live_dir or OUT_DIR
    t0 = time.time()
    missing_prices: list[str] = []
    if prices is None:
        if refresh:
            prices, missing_prices = _refresh_prices_for_score(live_dir, now=now)
        else:
            prices = ds.load_prices()
    prices = prices.dropna()
    known_days = _price_days_complete(prices)
    if omip is None:
        om_path = DATA / "omip.parquet"
        omip = pd.read_parquet(om_path) if om_path.exists() else None
        omip = build_live_omip_table(live_dir, omip)
    csv_files = sorted(live_dir.glob("*.csv")) if live_dir.exists() else []
    scored: list[pd.DataFrame] = []
    models_by_name: dict[str, list[pd.DataFrame]] = {n: [] for n in SCORE_MODELS}
    v2_parts: dict[str, list[pd.DataFrame]] = {n: [] for n in ("combo_v2", "lear", "dnn")}
    v2_missing: list[str] = []
    band_parts = []
    prob_map: dict[pd.Timestamp, float] = {}
    pending: list[str] = []
    for p in csv_files:
        try:
            origin = pd.Timestamp(p.stem).normalize()
        except ValueError:
            continue
        if origin.day_of_week != 6:
            continue
        target_days = [(origin + pd.Timedelta(days=k)).normalize() for k in range(1, 8)]
        if not all(d in known_days for d in target_days):
            pending.append(str(origin.date()))
            continue
        f, models, info = _live_csv_frames(p)
        # Restrict to the issue's seven target local days (guards against stray rows).
        target_set = set(target_days)
        f["_date"] = _local_day_index(pd.to_datetime(f["time"], utc=True))
        f = f[f["_date"].isin(target_set)]
        base_origin = origin.date()
        for name in SCORE_MODELS:
            m = models[name]
            m = m[_local_day_index(m["time"]).isin(target_set)]
            models_by_name[name].append(m)
        v2m = models.get("combo_v2")
        if v2m is not None:
            v2m = v2m[_local_day_index(v2m["time"]).isin(target_set)]
        if v2m is not None and len(v2m) and np.isfinite(v2m["yhat"].to_numpy(dtype=float)).all():
            v2_parts["combo_v2"].append(v2m)
            for name in ("lear", "dnn"):
                v2_parts[name].append(models_by_name[name][-1])
        else:
            v2_missing.append(str(origin.date()))
        band = info["band"].copy()
        band["time"] = pd.to_datetime(band["time"], utc=True)
        band_parts.append(band)
        for d, v in info["probs"].items():
            if pd.Timestamp(d).normalize() in target_set:
                prob_map[pd.Timestamp(d).normalize()] = v
        scored.append(f.assign(origin=base_origin))
    models_frames = {
        name: (
            pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["origin", "time", "lead", "yhat"])
        )
        for name, parts in models_by_name.items()
    }
    band_df = (
        pd.concat(band_parts, ignore_index=True)
        if band_parts
        else pd.DataFrame(columns=["time", "lead", "combo_lo80", "combo_hi80"])
    )
    md = _score_markdown(scored, models_frames, prices, omip, band_df, prob_map, n_boot=n_boot, now=now)
    md += _v2_section(v2_parts, v2_missing, prices, omip)
    if pending:
        md += f"\nPending (prices not complete yet): {', '.join(pending)}.\n"
    if missing_prices:
        md += f"\nMissing price fetches: {', '.join(missing_prices)}.\n"
    score_path = live_dir / "SCORE.md"
    commit_sha = None
    if write:
        live_dir.mkdir(parents=True, exist_ok=True)
        tmp = score_path.with_suffix(".md.tmp")
        tmp.write_text(md)
        os.replace(tmp, score_path)
        if commit and live_dir == OUT_DIR:
            commit_sha = commit_live_files(
                repo,
                {"live/omie/SCORE.md": md.encode()},
                branch=BRANCH,
                message=f"live: OMIE score ({len(scored)} weeks)",
                push=push,
            )
    return {
        "markdown": md,
        "scored_origins": [str(pd.Timestamp(f["origin"].iloc[0]).date()) for f in scored],
        "n_weeks": len(scored),
        "pending": pending,
        "score_path": str(score_path),
        "commit": commit_sha,
        "wall_seconds": time.time() - t0,
    }


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------
def _first_rows_text(frame: pd.DataFrame) -> str:
    return frame.to_string(index=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m omie.live", description="OMIE live issue and weekly score")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ip = sub.add_parser("issue", help="issue OMIE 7-day forecast for a Sunday origin")
    ip.add_argument("--origin", default=None)
    ip.add_argument("--dry-run", action="store_true")
    ip.add_argument("--push", action="store_true")
    ip.add_argument("--prepare", action="store_true")
    sc = sub.add_parser("score", help="score issued weeks and write SCORE.md")
    sc.add_argument("--push", action="store_true")
    sc.add_argument("--no-commit", action="store_true")
    sc.add_argument("--n-boot", type=int, default=200)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "issue":
            if args.prepare:
                res = prepare_inputs(args.origin)
                print(json.dumps(res, indent=2))
                return 0
            res = issue_live(args.origin, dry_run=args.dry_run, push=args.push)
            print(
                json.dumps(
                    {
                        "origin": res["origin"],
                        "dry_run": res["dry_run"],
                        "csv": res["csv_path"],
                        "inputs": res["inputs_path"],
                        "archive": res["archive_dir"],
                        "rows": res["rows"],
                        "pick": res["pick"],
                        "omip_settle": res["omip_settle"],
                        "commit": res["commit"],
                        "wall_seconds": round(res["wall_seconds"], 2),
                        "timings": {k: round(v, 2) for k, v in res["timings"].items()},
                    },
                    indent=2,
                )
            )
            print("\nFirst rows:")
            print(_first_rows_text(res["first_rows"]))
            return 0
        if args.cmd == "score":
            res = score_live(push=args.push, n_boot=args.n_boot, commit=not args.no_commit)
            print(res["markdown"])
            print(
                json.dumps(
                    {
                        "score_path": res["score_path"],
                        "n_weeks": res["n_weeks"],
                        "pending": res["pending"],
                        "commit": res["commit"],
                        "wall_seconds": round(res["wall_seconds"], 2),
                    },
                    indent=2,
                )
            )
            return 0
    except (LiveError, FileExistsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
