"""Prospective intraday test (PREREG-intraday.md).

    uv run python -m gridfc_intraday.live            issue now (run at HH:50), commit and push to live/intraday
    uv run python -m gridfc_intraday.live --dry-run  same, written to data/intraday-dry-run/, no git
    uv run python -m gridfc_intraday.live --score    score every issue against measured demand
    ... --model rich [--dry-run|--score]             the same for the rich model (PREREG-intraday-rich.md):
                                                     live/intraday-rich, scored paired against the core issues

Each run writes one file `<OUT>/YYYY-MM-DD/HHMM.csv` (local issue time) with the forecasts for the next 6 hours and
REE's Prevista for the same hours *as apidatos shows it at that moment*.  The git commit time of the file, pushed to
origin/live/intraday, is the proof of issue time.  The base is the gridfc day-ahead forecast as issued
(grid-forecast/live/D.csv); coefficients are frozen in intraday_coef.json.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gridfc.data import REE_URL, _get

from .core import HORIZONS, ISSUE_MIN, LAG, TZ, features, predict

ROOT = Path(__file__).resolve().parent.parent
LIVE_DA = ROOT / "live"
COEF = ROOT / "intraday_coef.json"
RICH = ROOT / "intraday_rich.json"                  # the rich model: research, not part of the preregistered test
OUT = Path(os.environ.get("GRIDFC_INTRADAY_OUT", Path.home() / ".local/share/gridfc/intraday-live"))
BRANCH = "live/intraday"
START = pd.Timestamp("2026-12-15 00:00", tz=TZ)     # PREREG-intraday.md: first issue that counts
MIN_DAYS = 30
RICH_OUT = Path(os.environ.get("GRIDFC_INTRADAY_RICH_OUT", Path.home() / ".local/share/gridfc/intraday-rich-live"))
RICH_BRANCH = "live/intraday-rich"
RICH_START = pd.Timestamp("2026-12-22 00:00", tz=TZ)  # PREREG-intraday-rich.md: first issue whose week-long lags
                                                     # all come from live/D.csv files issued before the day


def load_rich() -> dict:
    from .rich import from_json
    return from_json(json.loads(RICH.read_text()))


def load_coef() -> dict:
    j = json.loads(COEF.read_text())
    return {tuple(int(x) for x in k.split(",")): np.array(v) for k, v in j["coef"].items()}


def base_issued(days) -> pd.Series:
    """gridfc day-ahead forecast as issued (live/D.csv, never the dry runs)."""
    parts = []
    for d in days:
        f = LIVE_DA / f"{d}.csv"
        if f.exists():
            x = pd.read_csv(f, comment="#", index_col="time_utc")
            parts.append(pd.Series(x["gridfc_mw"].values, index=pd.to_datetime(x.index, utc=True)))
    return pd.concat(parts).sort_index() if parts else pd.Series(dtype=float)


def fetch_5min(first, last) -> pd.DataFrame:
    j = _get(REE_URL, dict(start_date=f"{first}T00:00", end_date=f"{last}T23:59", time_trunc="hour", geo_limit="peninsular"))
    cols = {}
    for s in j["included"]:
        v = [x for x in s["attributes"]["values"] if x.get("value") is not None]
        cols[s["attributes"]["title"]] = pd.Series([x["value"] for x in v], index=pd.to_datetime([x["datetime"] for x in v], utc=True))
    return pd.DataFrame(cols).sort_index()


def issue(tau: pd.Timestamp, r5: pd.DataFrame, base: pd.Series, coef: dict, model: str = "core") -> pd.DataFrame:
    """Forecasts issued at tau (an HH:50 instant) from 5-minute data `r5` (Real, Prevista) and the issued base.
    `model` "core" (the preregistered one, `coef` from intraday_coef.json) or "rich" (`coef` from
    intraday_rich.json, research only)."""
    H = tau.tz_convert("UTC").floor("1h")
    real = r5["Real"].dropna()
    real = real[real.index <= tau - LAG]                       # the same cut as the backtest, whatever is fresher
    if model == "rich":
        from . import rich
        F = rich.features(real, base[base.index <= H + pd.Timedelta(hours=max(HORIZONS))])
    else:
        F = features(real, base)
    if H not in F.index:
        raise RuntimeError(f"no feature row for {H}: data ends at {real.index.max()}")
    row = F.loc[[H]]
    P = rich.predict(row, coef) if model == "rich" else predict(row, coef)
    if model == "rich":
        row = row[sorted({c for cols, *_ in coef["coef"].values() for c in cols}, key=list(row.columns).index)]
    prev5 = r5["Prevista"].dropna()
    g = prev5.groupby(prev5.index.floor("1h"))
    prev = g.mean().where(g.count() == 12)
    out = []
    for h in HORIZONS:
        t = H + pd.Timedelta(hours=h)
        b = base.get(t, np.nan)
        out.append(dict(h=h, target_utc=t.strftime("%Y-%m-%dT%H:%MZ"), base_mw=b, intradia_mw=b + P.iloc[0][h],
                        ree_prevista_at_issue_mw=prev.get(t, np.nan)))
    d = pd.DataFrame(out).set_index("h")
    d.attrs.update(issued_at=pd.Timestamp.now(TZ).isoformat(), tau=tau.isoformat(), last_sample=str(real.index.max()),
                   features=";".join(f"{k}={v:.1f}" for k, v in row.iloc[0].items()))
    return d.round(1)


def write(d: pd.DataFrame, tau: pd.Timestamp, root: Path) -> Path:
    loc = tau.tz_convert(TZ)
    f = root / f"{loc:%Y-%m-%d}" / f"{loc:%H%M}.csv"
    if f.exists():
        raise FileExistsError(f"{f} exists: an issue is never overwritten")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("".join(f"# {k}: {v}\n" for k, v in d.attrs.items()) + d.to_csv())
    return f


def _git(*a, check=True, out=None):
    r = subprocess.run(["git", "-C", str(out or OUT), *a], capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(a)}: {r.stderr.strip()}")
    return r.stdout.strip()


def commit(f: Path, tau):
    for k in range(5):                                         # the day-ahead job may hold the shared object store
        try:
            _git("add", "--", str(f.relative_to(OUT)))
            _git("commit", "-q", "-m", f"intraday: issue {tau.tz_convert(TZ):%Y-%m-%d %H:%M}", "--", str(f.relative_to(OUT)))
            _git("push", "-q", "origin", f"HEAD:{BRANCH}")
            return _git("rev-parse", "--short", "HEAD")
        except RuntimeError as e:
            if k == 4:
                raise
            print(f"retry {k + 1}: {e}", file=sys.stderr)
            time.sleep(5)


def current_tau(now=None) -> pd.Timestamp:
    now = (now or pd.Timestamp.now(TZ)).tz_convert(TZ)
    tau = now.floor("1h") + pd.Timedelta(minutes=ISSUE_MIN)
    return tau if tau <= now else tau - pd.Timedelta(hours=1)


# ------------------------------------------------------------------ scoring
def read_issues(out=None) -> pd.DataFrame:
    out = out or OUT
    log = _git("log", "--diff-filter=A", "--name-only", "--format=%x00%cI", check=False, out=out)
    when = {}
    for block in log.split("\x00")[1:]:
        lines = [x for x in block.splitlines() if x]
        for name in lines[1:]:
            when[name] = pd.Timestamp(lines[0])
    rows = []
    for f in sorted(out.glob("20??-??-??/*.csv")):
        meta = dict(l[2:].split(": ", 1) for l in f.read_text().splitlines() if l.startswith("# "))
        d = pd.read_csv(f, comment="#")
        d["tau"] = pd.Timestamp(meta["tau"])
        d["committed"] = when.get(str(f.relative_to(out)), pd.NaT)
        rows.append(d)
    if not rows:
        return pd.DataFrame()
    d = pd.concat(rows, ignore_index=True)
    d["target_utc"] = pd.to_datetime(d["target_utc"], utc=True)
    first_target = d["tau"] + pd.Timedelta(minutes=60 - ISSUE_MIN)
    d["on_time"] = d["committed"].notna() & (pd.to_datetime(d["committed"], utc=True) < pd.to_datetime(first_target, utc=True))
    return d


def score():
    from gridfc.stats import diebold_mariano
    d = read_issues()
    if d.empty:
        print("no intraday issues yet"); return
    d = d[(pd.to_datetime(d["tau"], utc=True) >= START.tz_convert("UTC")) & d["on_time"]]
    first, last = d["target_utc"].min().tz_convert(TZ).date(), d["target_utc"].max().tz_convert(TZ).date()
    r5 = fetch_5min(first, last)
    g = r5["Real"].groupby(r5.index.floor("1h"))
    y = g.mean().where(g.count() == 12)
    prev_final = r5["Prevista"].groupby(r5.index.floor("1h")).mean()
    d["y"] = d["target_utc"].map(y)
    d["ree_prevista_final_mw"] = d["target_utc"].map(prev_final)
    d = d.dropna(subset=["y", "intradia_mw", "ree_prevista_at_issue_mw"])
    days = pd.to_datetime(d["tau"], utc=True).dt.tz_convert(TZ).dt.date.nunique()
    lines = [f"# gridfc intradía: puntuación a {pd.Timestamp.now(TZ):%Y-%m-%d %H:%M}", "",
             f"Emisiones a tiempo y con dato real: {d.tau.nunique()} en {days} días (mínimo {MIN_DAYS} días, PREREG-intraday.md).", "",
             "| h | horas | gridfc intradía | REE Prevista a la hora de emisión | gridfc día antes | REE Prevista final | DM (p) |", "|---|---|---|---|---|---|---|"]
    for h, x in d.groupby("h"):
        ae = lambda c: (x[c] - x["y"]).abs()
        idx = x["target_utc"]
        a, b = ae("intradia_mw").set_axis(idx), ae("ree_prevista_at_issue_mw").set_axis(idx)
        dm = diebold_mariano(a, b) if days >= 14 else None
        lines.append(f"| {h} | {len(x)} | {a.mean():.1f} | {b.mean():.1f} | {ae('base_mw').mean():.1f} | {ae('ree_prevista_final_mw').mean():.1f} | "
                     + (f"{dm['dm']:+.2f} ({dm['p']:.3g})" if dm else "") + " |")
    if days < MIN_DAYS:
        lines += ["", f"**Sin veredicto**: faltan {MIN_DAYS - days} días."]
    txt = "\n".join(lines)
    (OUT / "SCORE.md").write_text(txt + "\n")
    print(txt)


def score_rich():
    """PREREG-intraday-rich.md: rich vs core on the same on-time issues (paired), and vs REE at issue time."""
    from gridfc.stats import diebold_mariano
    r, c = read_issues(RICH_OUT), read_issues(Path(os.environ.get("GRIDFC_INTRADAY_OUT", Path.home() / ".local/share/gridfc/intraday-live")))
    if r.empty or c.empty:
        print("no paired issues yet"); return
    t0 = RICH_START.tz_convert("UTC")
    keep = lambda x: x[(pd.to_datetime(x["tau"], utc=True) >= t0) & x["on_time"]]
    r, c = keep(r), keep(c)
    for x in (r, c):
        x["tau"] = pd.to_datetime(x["tau"], utc=True)
    d = r.merge(c[["tau", "h", "intradia_mw"]], on=["tau", "h"], suffixes=("_rich", "_core"))
    if d.empty:
        print("no paired issues yet"); return
    first, last = d["target_utc"].min().tz_convert(TZ).date(), d["target_utc"].max().tz_convert(TZ).date()
    r5 = fetch_5min(first, last)
    g = r5["Real"].groupby(r5.index.floor("1h"))
    d["y"] = d["target_utc"].map(g.mean().where(g.count() == 12))
    d = d.dropna(subset=["y", "intradia_mw_rich", "intradia_mw_core", "ree_prevista_at_issue_mw"])
    days = d["tau"].dt.tz_convert(TZ).dt.date.nunique()
    lines = [f"# gridfc intradía rich: puntuación a {pd.Timestamp.now(TZ):%Y-%m-%d %H:%M}", "",
             f"Emisiones emparejadas (rich y core a tiempo, con dato real): {d.tau.nunique()} en {days} días "
             f"(mínimo {MIN_DAYS} días, PREREG-intraday-rich.md).", "",
             "| h | horas | rich | core | REE Prevista a la hora de emisión | DM rich vs core (p) | DM rich vs REE (p) |",
             "|---|---|---|---|---|---|---|"]
    for h, x in d.groupby("h"):
        idx = x["target_utc"]
        ae = lambda col: (x[col] - x["y"]).abs().set_axis(idx)
        a, b, e = ae("intradia_mw_rich"), ae("intradia_mw_core"), ae("ree_prevista_at_issue_mw")
        dm = (lambda u, v: f"{(z := diebold_mariano(u, v))['dm']:+.2f} ({z['p']:.3g})") if days >= 14 else (lambda u, v: "")
        lines.append(f"| {h} | {len(x)} | {a.mean():.1f} | {b.mean():.1f} | {e.mean():.1f} | {dm(a, b)} | {dm(a, e)} |")
    if days < MIN_DAYS:
        lines += ["", f"**Sin veredicto**: faltan {MIN_DAYS - days} días."]
    txt = "\n".join(lines)
    (RICH_OUT / "SCORE.md").write_text(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", choices=["core", "rich"], default="core",
                    help="rich: its own live test (PREREG-intraday-rich.md), pushed to live/intraday-rich")
    a = ap.parse_args()
    if a.model == "rich":
        global OUT, BRANCH
        OUT, BRANCH = RICH_OUT, RICH_BRANCH
    if a.score:
        return score_rich() if a.model == "rich" else score()
    tau = current_tau()
    loc = tau.tz_convert(TZ)
    if a.model == "rich":                                      # lags reach one week back
        days = [(loc - pd.Timedelta(days=k)).date() for k in range(9, -2, -1)]
        r5 = fetch_5min(days[0], days[-1])
        d = issue(tau, r5, base_issued(days), load_rich(), "rich")
    else:
        days = [(loc - pd.Timedelta(days=k)).date() for k in (2, 1, 0, -1)]
        r5 = fetch_5min(days[1], days[3])
        d = issue(tau, r5, base_issued(days), load_coef())
    root = ROOT / "data" / "intraday-dry-run" if a.dry_run else OUT
    if a.model == "rich" and a.dry_run:
        root = root / "rich"
    f = write(d, tau, root)
    print(f"[{pd.Timestamp.now(TZ):%Y-%m-%d %H:%M:%S}] issue {loc:%H:%M}, last sample {d.attrs['last_sample']}: "
          + ", ".join(f"h{h} {r.intradia_mw:.0f} (REE {r.ree_prevista_at_issue_mw:.0f})" for h, r in d.iterrows()))
    if not a.dry_run:
        print("committed", commit(f, tau))


if __name__ == "__main__":
    main()
