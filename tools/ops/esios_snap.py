"""15-minute ESIOS snapshot job: `gridfc.esios.snap` unchanged, plus the vintages of REE series that have no history.

    uv run python -m tools.ops.esios_snap            what gridfc-esios-snap.timer runs (:07 :22 :37 :52 and 09:45)
    uv run python -m tools.ops.esios_snap --extra    take the extra series now, whatever the minute

ESIOS keeps one value per stamp and no issue time, so a rolling forecast (460 and its family) can only be tested on
values stored as they stood before our 09:50 cut.  Three outputs, all under data/ (git-ignored, append-only):
  data/esios/snaps/<now>.csv            460/1775/1776, written by gridfc.esios.snap exactly as before (production reads it)
  data/esios/snaps_ext/<now>.csv.gz     the EXTRA series, on runs at minute >= 45 (09:45 and every :52)
  data/esios/vintage_0945/<D>.csv       every value about target day D held at D-1 09:45..09:49, 460 included, one
                                        file per target day, never overwritten: the input of the 90-day test
Each extra row keeps `values_updated_at`, the only publication stamp ESIOS gives.

Only the base snapshot can fail the unit: an extra series that fails is reported in the log and skipped.  This module
is outside the frozen code (tools/frozen.py) and is never imported by gridfc.live.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import requests

from gridfc import esios
from gridfc.data import TZ

ROOT = esios.SNAPS.parent
EXT, V0945 = ROOT / "snaps_ext", ROOT / "vintage_0945"
# indicator -> days ahead to ask for
EXTRA = {
    460: 7,  # demand, rolling, D..D+7 (again here so that one file holds one instant)
    603: 14,  # weekly demand forecast (documented: Fridays for S+1, updated on Sundays)
    2563: 7,  # demand forecast "in the market" (without self-consumption since 2026)
    10249: 9,  # residual demand = demand - wind - solar
    541: 9,  # wind forecast, rolling
    542: 2,  # PV forecast, rolling (hourly update, D and D+1)
    543: 2,  # solar thermal forecast, rolling
    1775: 2,
    1777: 2,
    1779: 2,  # official D+1 of demand, wind, PV: when they appear
    1742: 2,  # non-peninsular demand forecast
}
TIMEOUT_S = 20  # one try each: the 09:45 run must be over before the 09:50 issue


def fetch_stamped(ind: int, start, end) -> pd.DataFrame:
    """One request: columns time_utc, geo, value, updated.  Errors never carry the request (it holds the key)."""
    h = {
        "Accept": "application/json; application/vnd.esios-api-v1+json",
        "x-api-key": esios.token() or "",
        "User-Agent": "gridfc-research/0.1",
    }
    p = {"start_date": f"{pd.Timestamp(start):%Y-%m-%d}T00:00", "end_date": f"{pd.Timestamp(end):%Y-%m-%d}T23:59"}
    try:
        r = requests.get(esios.API.format(ind), params=p, headers=h, timeout=TIMEOUT_S)
    except requests.RequestException as e:
        raise RuntimeError(type(e).__name__) from None
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}")
    d = r.json()["indicator"]
    v = d.get("values", [])
    return pd.DataFrame(
        {
            "time_utc": [x["datetime_utc"] for x in v],
            "geo": [x.get("geo_name") for x in v],
            "value": [x["value"] for x in v],
            "updated": d.get("values_updated_at"),
        }
    )


def extra(now: pd.Timestamp, ext: Path = EXT, v0945: Path = V0945, fetch=fetch_stamped) -> list[str]:
    """Store the EXTRA series as they stand at `now`; returns the problems (empty = all stored)."""
    parts, bad = [], []
    for ind, days in EXTRA.items():
        t = pd.Timestamp.now(TZ)
        try:
            d = fetch(ind, now.date(), (now + pd.Timedelta(days=days)).date())
        except Exception as e:  # noqa: BLE001 - one series must not cost the others
            bad.append(f"{ind}: {e}")
            continue
        parts.append(d.assign(indicator=ind, fetched_at=t.isoformat(timespec="seconds")))
    if not parts:
        return bad
    d = pd.concat(parts, ignore_index=True)[["indicator", "time_utc", "geo", "value", "updated", "fetched_at"]]
    ext.mkdir(parents=True, exist_ok=True)
    d.to_csv(ext / f"{now:%Y-%m-%dT%H%M}.csv.gz", index=False)
    if (now.hour, now.minute // 5) == (9, 9):  # 09:45..09:49: the vintage of the 09:50 cut
        D = (now + pd.Timedelta(days=1)).date()
        day = d[pd.to_datetime(d.time_utc, utc=True).dt.tz_convert(TZ).dt.date == D]
        f = v0945 / f"{D}.csv"
        if len(day) and not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(f"# ESIOS values about {D} as held at {now.isoformat()}\n" + day.to_csv(index=False))
    return bad


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    now = pd.Timestamp.now(TZ)
    if "--extra" in argv or now.minute >= 45:
        try:
            bad = extra(now)
        except Exception as e:  # noqa: BLE001 - disk or parsing trouble must not cost the base snapshot
            bad = [f"extra series: {type(e).__name__}"]
        if bad:
            print(f"[{now:%Y-%m-%d %H:%M}] extra series not stored: {'; '.join(bad)}", file=sys.stderr)
    f, d = esios.snap()
    last = d.reset_index().groupby("indicator").time_utc.max().to_dict()
    print(f"[{pd.Timestamp.now(TZ):%Y-%m-%d %H:%M}] {f.name}: last value per indicator {last}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
