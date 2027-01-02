"""Data of the public page (aintonio.dev/demanda): today's demand, the forecasts and their scores, in one JSON.

    uv run python -m tools.web_data                 write datos.json in the live/web worktree, commit and push
    uv run python -m tools.web_data --stdout        print it and change nothing

Runs every hour on this computer (install-report.sh).  The page reads the file from the branch live/web, so neither a
deploy nor an assistant is involved.  It holds only forecasts already issued, REE's public data and the scores that
tools.daily_report left in summary.json; nothing about the computer."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from gridfc import esios
from gridfc import live as day_ahead
from gridfc.data import TZ
from gridfc_intraday import live as intraday
from tools import daily_report, demand_band
from tools import score_intraday as si
from tools import score_midnight as sm

OUT = Path(os.environ.get("GRIDFC_WEB_OUT", Path.home() / ".local/share/gridfc/web-live"))
BRANCH = "live/web"


def _num(v) -> float | None:
    return None if v is None or pd.isna(v) else round(float(v))


def _column(f: Path, name: str) -> pd.Series:
    if not f.exists():
        return pd.Series(dtype=float)
    d = pd.read_csv(f, comment="#", index_col="time_utc")
    return d[name].set_axis(pd.to_datetime(d.index, utc=True))


def official(today: pd.Timestamp, real: pd.Series, before=day_ahead.ree_d1_before, fetch=esios.fetch) -> pd.Series:
    """REE's own forecast of the day before (ESIOS 1775) for yesterday, today and tomorrow, on the scale of `real`.

    ESIOS measures about 6 % less demand than apidatos.  Measured hours use the ratio of that very hour, which is how
    tools.daily_report scores REE; the others, the mean ratio of their local hour over the week `real` covers."""
    parts = []
    for k in (-1, 0, 1):
        try:
            parts.append(before([(today + pd.DateOffset(days=k)).date()])[0])
        except RuntimeError as e:  # one day less in the chart, not a page without data
            print(f"REE's forecast, day {k:+d}: {e}", file=sys.stderr)
    parts = [p for p in parts if len(p)]
    if not parts or real.dropna().empty:
        return pd.Series(dtype=float)
    d1 = esios.hourly(pd.concat(parts).sort_index())
    try:
        measured = esios.hourly(fetch(1293, real.index[0].tz_convert(TZ).date(), today.date()))
    except RuntimeError as e:
        print(f"ESIOS demand: {e}", file=sys.stderr)
        return pd.Series(dtype=float)
    ratio = (real / measured.reindex(real.index)).dropna()
    by_hour = ratio.groupby(ratio.index.tz_convert(TZ).hour).mean()
    usual = pd.Series(d1.index.tz_convert(TZ).hour, index=d1.index).map(by_hour)
    return d1 * ratio.reindex(d1.index).fillna(usual)


def hour_before(folder: Path = intraday.RICH_OUT) -> pd.Series:
    """What each hour's forecast said one hour ahead."""
    d = si.on_time(intraday.read_issues(folder))
    if d.empty:
        return pd.Series(dtype=float)
    d = d[d["h"] == 1]
    return pd.Series(d["intradia_mw"].to_numpy(dtype=float), index=pd.DatetimeIndex(d["target_utc"]))


def day_rows(day: pd.Timestamp, real: pd.Series, ree: pd.Series, hour: pd.Series, trial: pd.Series) -> dict:
    """Every hour of the local day `day`; a value that does not exist yet is null."""
    start, end = day.normalize(), (day.normalize() + pd.DateOffset(days=1))
    hours = pd.date_range(start, end, freq="1h", inclusive="left").tz_convert("UTC")
    name = f"{day:%Y-%m-%d}"
    cols = {
        "real": real,
        "morning": _column(day_ahead.LIVE / f"{name}.csv", "gridfc_mw"),
        "midnight": _column(sm.live.OUT / f"{name}.csv", "mid_mw"),
        "hour_before": hour,
        "hour_before_r3": trial,
        "ree": ree,
    }
    table = demand_band.load()
    if name >= table["from"] and len(cols["morning"]):  # never on a day that had passed when the band was fixed
        cols |= {k: v for k, v in demand_band.band(cols["morning"], table).items()}
    cols = {k: s[~s.index.duplicated()].reindex(hours) for k, s in cols.items()}
    rows = [{"hour": f"{t.tz_convert(TZ):%H:%M}", **{k: _num(s[t]) for k, s in cols.items()}} for t in hours]
    return {"day": name, "hours": rows}


def issued(day: str) -> dict:
    """When each forecast of the local day `day` was published: the time of its commit."""
    files = {
        "morning": (day_ahead.LIVE / f"{day}.csv", day_ahead._commit_time),
        "midnight": (sm.live.OUT / f"{day}.csv", sm.committed_at),
    }
    at = {k: when(f) if f.exists() else None for k, (f, when) in files.items()}
    return {k: t.tz_convert(TZ).isoformat() if t is not None else None for k, t in at.items()}


def next_hours(now: pd.Timestamp) -> dict | None:
    """The last hourly issue, if it is recent enough to still be about the future."""
    d = si.on_time(intraday.read_issues(intraday.RICH_OUT))
    if d.empty:
        return None
    last = d[d["tau"] == d["tau"].max()].sort_values("h")
    if now - last["tau"].iloc[0] > pd.Timedelta(hours=3):
        return None
    hours = [
        {"hour": f"{t.tz_convert(TZ):%H:%M}", "mw": _num(v)}
        for t, v in zip(last["target_utc"], last["intradia_mw"], strict=True)
    ]
    return {"issued": last["tau"].iloc[0].tz_convert(TZ).isoformat(), "hours": hours}


def build(now: pd.Timestamp) -> dict:
    today = now.normalize()
    r5 = si.fetch((today - pd.DateOffset(days=7)).date(), today.date())
    real = si.hourly_real(r5)
    ree, hour, trial = official(today, real), hour_before(), hour_before(si.live_r3.R3_OUT)
    days = [day_rows(today + pd.DateOffset(days=k), real, ree, hour, trial) for k in (-1, 0, 1)]
    raw = r5["Real"].dropna()
    f = daily_report.OUT / "summary.json"
    return {
        "updated": now.isoformat(timespec="seconds"),
        "now": {"at": raw.index[-1].tz_convert(TZ).isoformat(), "mw": _num(raw.iloc[-1])} if len(raw) else None,
        "days": [d | {"issued": issued(d["day"])} for d in days],
        "next": next_hours(now),
        "scores": json.loads(f.read_text()) if f.exists() else None,
    }


def _git(*args: str) -> str:
    r = subprocess.run(["git", "-C", str(OUT), *args], capture_output=True, text=True, timeout=120, check=False)
    if r.returncode:
        raise RuntimeError(f"git {args[0]}: {r.stderr.strip()[-300:]}")
    return r.stdout.strip()


def publish(text: str, now: pd.Timestamp) -> None:
    if _git("branch", "--show-current") != BRANCH:
        raise RuntimeError(f"{OUT} is not on {BRANCH}")
    daily_report.write(OUT / "datos.json", text)
    _git("add", "datos.json")
    if _git("status", "--porcelain", "--", "datos.json"):
        _git("commit", "-q", "-m", f"web: {now:%Y-%m-%d %H:%M}")
    _git("push", "-q", "origin", BRANCH)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stdout", action="store_true", help="print, change nothing")
    a = ap.parse_args(argv)
    now = pd.Timestamp.now(TZ)
    text = json.dumps(build(now), ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    if a.stdout:
        print(text)
        return
    publish(text, now)
    print(f"[{now:%Y-%m-%d %H:%M}] published {len(text)} bytes")


if __name__ == "__main__":
    main()
