"""Prospective test of the round-3 intraday model (PREREG-4), next to core and rich (gridfc_intraday.live).

    uv run python -m gridfc_intraday.live_r3            issue now (run at HH:50), commit and push to live/intraday-r3
    uv run python -m gridfc_intraday.live_r3 --dry-run  same, written to data/intraday-dry-run/r3/, no git
    uv run python -m gridfc_intraday.live_r3 --score    score r3 against rich and REE on the same on-time issues

Each run writes one file `<OUT>/YYYY-MM-DD/HHMM.csv` (local issue time) with the forecasts for the next 6 hours,
the day-ahead base they correct and REE's Prevista as apidatos shows it at that moment, in the format of
gridfc_intraday.live (so its scoring helpers read it).  The commit time of the file on origin/live/intraday-r3 is
the proof of issue time.  The model (gridfc_intraday.r3) reads the day-ahead series as issued (live/D.csv,
live/series/D.csv, live/weather/D.csv, via gridfc_intraday.r3_run.dayahead) and never recomputes a day-ahead
model; it predicts from its model store, whose month is fitted by `r3_run prepare` (its own timer at 00:25 of
day 1, or this job when the month is still missing).

The core model of PREREG-intraday.md is retired by PREREG-4 (its timer is removed; its past issues are still
scored by `gridfc_intraday.live --score`); rich keeps issuing unchanged and is the rival here.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import live
from .core import HORIZONS, LAG, TZ

R3_OUT = Path(os.environ.get("GRIDFC_INTRADAY_R3_OUT", Path.home() / ".local/share/gridfc/intraday-r3-live"))
R3_BRANCH = "live/intraday-r3"
# PREREG-4.md: first issue hour whose 14-day lags all come from issued day-ahead series (first one: 2026-12-18)
R3_START = pd.Timestamp("2027-01-01 00:00", tz=TZ)
MIN_DAYS = live.MIN_DAYS


def issue(tau: pd.Timestamp, r5: pd.DataFrame, da: pd.DataFrame | None = None, store=None) -> pd.DataFrame:
    """The issue at tau (an HH:50 instant) from 5-minute data `r5` (Real, Prevista) and the issued day-ahead
    series `da` (gridfc_intraday.r3_run.dayahead; default: read from live/ now).  Fits the month's models first if
    the store lacks them."""
    from . import r3, r3_run
    H = tau.tz_convert("UTC").floor("1h")
    store = store or r3.Store(r3_run.STORE)
    real = r5["Real"].dropna()
    real = real[real.index <= tau - LAG]
    r3_run.prepare_live(pd.Period(tau.tz_convert(TZ).strftime("%Y-%m"), "M"), real, store)
    da = r3_run.dayahead(H + pd.Timedelta(hours=max(HORIZONS))) if da is None else da
    d = r3_run.forecast(tau, real, da, store)
    prev5 = r5["Prevista"].dropna()
    g = prev5.groupby(prev5.index.floor("1h"))
    prev = g.mean().where(g.count() == 12)
    d["ree_prevista_at_issue_mw"] = [prev.get(pd.Timestamp(t), np.nan) for t in d["target_utc"]]
    last = d.attrs["last_sample"]
    d = d[["target_utc", "base_mw", "intradia_mw", "ree_prevista_at_issue_mw"]].round(1)
    d.attrs.update(issued_at=pd.Timestamp.now(TZ).isoformat(), tau=tau.isoformat(), last_sample=last,
                   model="gridfc_intraday.r3", code=live._git("rev-parse", "HEAD", check=False, out=live.ROOT))
    return d


def commit(f: Path, tau) -> str:
    rel = str(f.relative_to(R3_OUT))
    for k in range(5):                                         # the other jobs may hold the shared object store
        try:
            live._git("add", "--", rel, out=R3_OUT)
            live._git("commit", "-q", "-m", f"intraday r3: issue {tau.tz_convert(TZ):%Y-%m-%d %H:%M}", "--", rel, out=R3_OUT)
            live._git("push", "-q", "origin", f"HEAD:{R3_BRANCH}", out=R3_OUT)
            return live._git("rev-parse", "--short", "HEAD", out=R3_OUT)
        except RuntimeError as e:
            if k == 4:
                raise
            print(f"retry {k + 1}: {e}", file=sys.stderr)
            time.sleep(5)


def score():
    """PREREG-4: r3 vs rich on the same on-time issues (paired), and vs REE Prevista at issue time."""
    from gridfc.stats import diebold_mariano
    r, c = live.read_issues(R3_OUT), live.read_issues(live.RICH_OUT)
    if r.empty or c.empty:
        print("no paired issues yet")
        return
    t0 = R3_START.tz_convert("UTC")
    keep = lambda x: x[(pd.to_datetime(x["tau"], utc=True) >= t0) & x["on_time"]].copy()  # noqa: E731
    r, c = keep(r), keep(c)
    for x in (r, c):
        x["tau"] = pd.to_datetime(x["tau"], utc=True)
    d = r.merge(c[["tau", "h", "intradia_mw"]], on=["tau", "h"], suffixes=("_r3", "_rich"))
    if d.empty:
        print("no paired issues yet")
        return
    first, last = d["target_utc"].min().tz_convert(TZ).date(), d["target_utc"].max().tz_convert(TZ).date()
    r5 = live.fetch_5min(first, last)
    g = r5["Real"].groupby(r5.index.floor("1h"))
    d["y"] = d["target_utc"].map(g.mean().where(g.count() == 12))
    d = d.dropna(subset=["y", "intradia_mw_r3", "intradia_mw_rich", "ree_prevista_at_issue_mw"])
    days = d["tau"].dt.tz_convert(TZ).dt.date.nunique()
    lines = [f"# gridfc intradía r3: puntuación a {pd.Timestamp.now(TZ):%Y-%m-%d %H:%M}", "",
             f"Emisiones emparejadas (r3 y rich a tiempo, con dato real): {d.tau.nunique()} en {days} días "
             f"(mínimo {MIN_DAYS} días, PREREG-4).", "",
             "| h | horas | r3 | rich | REE Prevista a la hora de emisión | gridfc día antes | DM r3 vs rich (p) | "
             "DM r3 vs REE (p) |", "|---|---|---|---|---|---|---|---|"]
    for h, x in d.groupby("h"):
        idx = x["target_utc"]
        ae = lambda col: (x[col] - x["y"]).abs().set_axis(idx)  # noqa: E731
        a, b, e = ae("intradia_mw_r3"), ae("intradia_mw_rich"), ae("ree_prevista_at_issue_mw")
        dm = (lambda u, v: f"{(z := diebold_mariano(u, v))['dm']:+.2f} ({z['p']:.3g})") if days >= 14 else (lambda u, v: "")
        lines.append(f"| {h} | {len(x)} | {a.mean():.1f} | {b.mean():.1f} | {e.mean():.1f} | {ae('base_mw').mean():.1f} | "
                     f"{dm(a, b)} | {dm(a, e)} |")
    if days < MIN_DAYS:
        lines += ["", f"**Sin veredicto**: faltan {MIN_DAYS - days} días."]
    txt = "\n".join(lines)
    (R3_OUT / "SCORE.md").write_text(txt + "\n")
    print(txt)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.score:
        return score()
    from .r3_run import r5_frame
    t0 = time.time()
    tau = live.current_tau()
    d = issue(tau, r5_frame(tau))
    d.attrs["seconds"] = f"{time.time() - t0:.1f}"
    f = live.write(d, tau, live.ROOT / "data" / "intraday-dry-run" / "r3" if a.dry_run else R3_OUT)
    print(f"[{pd.Timestamp.now(TZ):%Y-%m-%d %H:%M:%S}] r3 issue {tau.tz_convert(TZ):%H:%M} in {d.attrs['seconds']} s, "
          f"last sample {d.attrs['last_sample']}: "
          + ", ".join(f"h{h} {r.intradia_mw:.0f} (REE {r.ree_prevista_at_issue_mw:.0f})" for h, r in d.iterrows()))
    if not a.dry_run:
        print("committed", commit(f, tau))


if __name__ == "__main__":
    main()
