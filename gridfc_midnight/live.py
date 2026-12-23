"""Prospective test of the midnight forecast (PREREG-medianoche.md).

    uv run python -m gridfc_midnight.live --prepare            about 23:20: everything that does not need the last data
    uv run python -m gridfc_midnight.live                      at 23:50: issue tomorrow's forecast, commit and push
    ... [--dry-run DIR] [--target D]                           same, files under DIR, no git

Each issue writes D.csv, weather/D.csv and, the first time in a month, weights/M.csv in the worktree of the orphan branch
live/midnight.  D.csv holds the published number (mid_mw), the other candidates (midree_mw, simple_mw, k2_0950_mw) and
every member.  Issued files are never rewritten.  An issue is on time if its commit is earlier than 00:00 of D; a later
one is still written and committed, with `late: True`.

What can be missing, and what happens (all of it goes to the header):
  r3's 23:50 issue by 23:54      first six hours without r3
  24 h-lead weather              48 h-lead weather
  ESIOS 1775                     the Kalman ridge takes its weight in MIDREE
  the Kalman ridge               mid_mw is SIMPLE (`published: SIMPLE`)
  the 09:50 forecast of D        nothing is issued, exit status 1 (the unit alerts)
  the 23:20 preparation          the issue prepares itself first (about a minute; up to 6 if the Kalman
                                 state is lost too, so perhaps late)"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gridfc.data import TZ
from gridfc_intraday.live import fetch_5min

from . import cut, run, store

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("GRIDFC_MIDNIGHT_OUT", Path.home() / ".local/share/gridfc/midnight-live"))
MIDNIGHT_BRANCH = "live/midnight"
MIDNIGHT_START = "2027-01-01"  # PREREG-medianoche.md: first counted target day
MIN_DAYS = 30
WAIT_SAMPLES_UNTIL, WAIT_R3_UNTIL = "23:52", "23:54"
COLUMNS = {
    "mid": "mid_mw",
    "midree": "midree_mw",
    "simple": "simple_mw",
    "k2_raw": "k2_0950_mw",
    "kf": "kalman_mw",
    "mlp": "mlp_corrected_mw",
    "gbm": "gbm_corrected_mw",
    "ree": "ree_1775_corrected_mw",
    "r3": "r3_2350_mw",
}


def _git(*args: str, cwd: Path) -> str:
    r = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False)
    if r.returncode:
        raise RuntimeError(f"git {args[0]}: {r.stderr.strip()}")
    return r.stdout.strip()


def now_utc() -> pd.Timestamp:
    return pd.Timestamp.now("UTC")


# ------------------------------------------------------------------ inputs of the last minutes
def read_demand(target, wait=True) -> pd.Series:
    """5-minute demand of D-1 as apidatos shows it; asks again every 10 s, until 23:52, for the 23:35 sample."""
    eve, want, stop = cut.eve(target), cut.sample_cut(target), cut.at(cut.eve(target), WAIT_SAMPLES_UNTIL)
    while True:
        try:
            s = fetch_5min(eve, eve)["Real"].dropna()
        except (RuntimeError, KeyError) as e:
            print(f"demand: {type(e).__name__}", file=sys.stderr)
            s = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        if not wait or (len(s) and s.index.max() >= want) or now_utc() >= stop:
            return s
        time.sleep(10)


def wait_r3(target, wait=True) -> pd.DataFrame | None:
    stop = cut.at(cut.eve(target), WAIT_R3_UNTIL)
    while True:
        d = store.r3_issue(cut.eve(target))
        if d is not None or not wait or now_utc() >= stop:
            return d
        time.sleep(1)


# ------------------------------------------------------------------ files
def _table(d: pd.DataFrame, decimals: int) -> str:
    d = d.round(decimals)
    d.insert(0, "time_local", d.index.tz_convert(TZ).strftime("%Y-%m-%d %H:%M%z"))
    d.index = d.index.strftime("%Y-%m-%dT%H:%MZ")
    d.index.name = "time_utc"
    return d.to_csv()


def weights_table(month: dict) -> str:
    rows = [(p, b, c, w) for p, blocks in month["weights"].items() for b, ws in blocks.items() for c, w in ws.items()]
    rows += [(p, f"h{h}", "r3", w) for p, ws in month["mix"].items() for h, w in ws.items()]
    return pd.DataFrame(rows, columns=["forecast", "hours", "member", "weight"]).to_csv(index=False)


def write(out: pd.DataFrame, meta: dict, pack: dict, root: Path, issued_at: pd.Timestamp) -> list[Path]:
    target = meta["target_day"]
    f, g, h = root / f"{target}.csv", root / "weather" / f"{target}.csv", root / "weights" / f"{target[:7]}.csv"
    if f.exists():
        raise FileExistsError(f"{f} already exists: an issued forecast is never overwritten")
    for d in (f, g, h):
        d.parent.mkdir(parents=True, exist_ok=True)
    head = {
        "issued_at": issued_at.tz_convert(TZ).isoformat(),
        "code": _git("rev-parse", "HEAD", cwd=ROOT),
        **{k: v for k, v in meta.items() if k != "notes"},
        "late": bool(issued_at >= cut.deadline(target)),
        "notes": "; ".join(meta["notes"]).replace("\n", " ") or "none",
    }
    lines = ["# gridfc midnight forecast of Spanish peninsular demand (MW, hourly means); published: mid_mw"]
    lines += [f"# {k}: {v}" for k, v in head.items()]
    ds = pack["ds"]
    wx = ds.wx[ds.index >= cut.at(target, "00:00")].copy()
    wx.insert(0, "lead_h", np.where(cut.late(wx.index), 48, 24))
    share = "; ".join(f"{k}={v:.2f}" for k, v in pack["coverage24"].items())
    g.write_text(f"# weather read by the forecast; 24 h-lead values present: {share}\n" + _table(wx, 4))
    new = [f, g]
    if not h.exists():
        h.write_text(weights_table(pack["month"]))
        new.append(h)
    f.write_text("\n".join(lines) + "\n" + _table(out[list(COLUMNS)].rename(columns=COLUMNS), 1))
    return new


def commit(files: list[Path], target: str) -> str:
    """Commit first (its time is the proof), then push: a push that fails is retried by the next issue as well."""
    rel = [str(f.relative_to(OUT)) for f in files]
    for k in range(5):  # the intraday jobs share the object store
        try:
            _git("add", "--", *rel, cwd=OUT)
            _git("commit", "-q", "-m", f"midnight: forecast for {target}", "--", *rel, cwd=OUT)
            break
        except RuntimeError as e:
            if k == 4:
                raise
            print(f"commit, try {k + 1}: {e}", file=sys.stderr)
            time.sleep(2)
    for k in range(5):
        try:
            _git("push", "-q", "origin", f"HEAD:{MIDNIGHT_BRANCH}", cwd=OUT)
            break
        except RuntimeError as e:
            if k == 4:
                raise
            print(f"push, try {k + 1}: {e}", file=sys.stderr)
            time.sleep(5)
    return _git("log", "-1", "--format=%h %cI", cwd=OUT)


# ------------------------------------------------------------------ steps
def prepare(target, now: pd.Timestamp) -> dict:
    pack = run.prepare(target, now)
    try:
        store.save_pack(pack["target"], pack)
    except OSError as e:
        pack["notes"].append(f"preparation not saved: {e}")
    for n in pack["notes"]:
        run.say("note:", n)
    return pack


def issue(target, wait=True) -> tuple[pd.DataFrame, dict, dict]:
    t0 = time.time()
    if not store.issued_day(target)["k2"].notna().any():
        raise RuntimeError(f"no 09:50 forecast for {target} in {store.LIVE_DA}: nothing issued")
    pack = store.load_pack(target)
    if pack is None:
        run.say(f"no preparation for {target}: doing it now")
        pack = prepare(target, now_utc())
    real5 = read_demand(target, wait)
    t1 = time.time()
    out, meta = run.issue(pack, real5, store.base(target))
    t2 = time.time()
    r3 = wait_r3(target, wait)
    out, meta = run.add_r3(out, r3, pack, meta)
    meta["seconds"] = f"read {t1 - t0:.1f}, compute {t2 - t1:.1f}, wait for r3 {time.time() - t2:.1f}"
    return out, meta, pack


def default_target(now: pd.Timestamp) -> dt.date:
    """Tomorrow; a run that starts just after midnight (a late timer) still means the day that has begun."""
    loc = now.tz_convert(TZ)
    return loc.date() if loc.hour < 6 else (loc + pd.Timedelta(days=1)).date()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--dry-run", type=Path, metavar="DIR", help="write under DIR, no git")
    ap.add_argument("--target", type=dt.date.fromisoformat, help="target day, only with --prepare or --dry-run")
    a = ap.parse_args(argv)
    if a.target and not (a.prepare or a.dry_run):
        ap.error("--target needs --prepare or --dry-run: a past day is never issued")
    target = a.target or default_target(now_utc())
    if a.prepare:
        prepare(target, now_utc())
        return
    if not a.dry_run and (OUT / f"{target}.csv").exists():
        raise FileExistsError(f"{target} is already issued")
    out, meta, pack = issue(target)
    files = write(out, meta, pack, a.dry_run or OUT, now_utc())
    run.say(
        f"forecast for {target}: {meta['published']}, mean {out['mid'].mean():.0f} MW, peak {out['mid'].max():.0f} MW; "
        f"{meta['seconds']}; notes: {'; '.join(meta['notes']) or 'none'}"
    )
    print("written (dry run)" if a.dry_run else f"committed {commit(files, str(target))}")


if __name__ == "__main__":
    main()
