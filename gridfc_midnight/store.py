"""Where the midnight job keeps its files and how it reads what the other jobs issued.

Everything it writes goes under GRIDFC_MIDNIGHT_DATA (default data/midnight):
  cache/      its own copy of the download caches (ree, ree_legacy, weather, esios) plus weather24: while `own_cache` is
              active gridfc.data reads and writes there, so this job never touches the files the 09:50 issue reads
  base.parquet        K2 and its MLP and LightGBM members, 2020-04 (2019-04 the members) .. BASE_END, from gridfc.stack
  r3_nights.parquet   r3's 23:50 issues 2024-01..2026-11, from its backtest
  kf.parquet          the Kalman ridge's forecasts, one per past day
  state/D.npz         the Kalman state labelled D (the last few)
  months/M.json       corrections, blend weights and r3 weights of month M
  pack/D.pkl          what `prepare` leaves for the issue of D

Days after BASE_END read the issued files: live/D.csv, live/series/D.csv and r3's own D-1/2350.csv.  Earlier issued files
came from other models (PREREG-3 to PREREG-5), which is why the base comes from the backtest up to then."""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from gridfc import data as gd
from gridfc import esios
from gridfc.data import TZ

from . import cut
from .kalman import State
from .layers import Correction

ROOT = Path(__file__).resolve().parent.parent
PROD = ROOT / "data"
DATA = Path(os.environ.get("GRIDFC_MIDNIGHT_DATA", PROD / "midnight"))
LIVE_DA = ROOT / "live"
R3_LIVE = Path(os.environ.get("GRIDFC_INTRADAY_R3_OUT", Path.home() / ".local/share/gridfc/intraday-r3-live"))
BASE_END = "2026-12-22"  # K2 is what live/D.csv holds from the next day on (PREREG-6)
KEEP_STATES, KEEP_PACKS = 4, 3
SOURCES = ("ree", "ree_legacy", "weather")


@contextlib.contextmanager
def own_cache():
    saved = gd.CACHE, esios.CACHE
    gd.CACHE = esios.CACHE = DATA / "cache"
    try:
        yield
    finally:
        gd.CACHE, esios.CACHE = saved


@contextlib.contextmanager
def from_disk():
    """No second download of the running month: gridfc.data serves any month file that exists."""
    saved = os.environ.get("GRIDFC_OFFLINE")
    os.environ["GRIDFC_OFFLINE"] = "1"
    try:
        yield
    finally:
        if saved is None:
            del os.environ["GRIDFC_OFFLINE"]
        else:
            os.environ["GRIDFC_OFFLINE"] = saved


def copy_caches() -> None:
    """First run: the month files the 09:50 job already downloaded (times kept: gridfc.data decides by them)."""
    for name in SOURCES:
        to = DATA / "cache" / name
        to.mkdir(parents=True, exist_ok=True)
        for f in sorted((PROD / name).glob("*.parquet")):
            if not (to / f.name).exists():
                shutil.copy2(f, to / f.name)


def write_parquet(d: pd.DataFrame, f: Path) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    d.to_parquet(tmp)
    tmp.replace(f)


# ------------------------------------------------------------------ issued by the other jobs
def _csv(f: Path) -> pd.DataFrame:
    d = pd.read_csv(f, comment="#", index_col="time_utc")
    d.index = pd.to_datetime(d.index, utc=True)
    return d


def issued_day(day, live: Path | None = None) -> pd.DataFrame:
    """k2, mlp, gbm of one issued day; a column is NaN if its file is missing, the frame is empty without live/D.csv."""
    live = live or LIVE_DA
    f, g = live / f"{day}.csv", live / "series" / f"{day}.csv"
    if not f.exists():
        return pd.DataFrame(columns=["k2", "mlp", "gbm"], dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    out = _csv(f)[["gridfc_mw"]].set_axis(["k2"], axis=1)
    s = _csv(g).reindex(out.index) if g.exists() else pd.DataFrame(index=out.index)
    for k, c in (("mlp", "f1_mlp_mw"), ("gbm", "f1_gbm_reg_mw")):
        out[k] = s[c] if c in s else np.nan
    return out.astype(float)


def base(until, live: Path | None = None) -> pd.DataFrame:
    """Hourly k2, mlp, gbm up to local day `until`; a day that was not issued stays NaN."""
    B = pd.read_parquet(DATA / "base.parquet")
    first = pd.Timestamp(BASE_END) + pd.Timedelta(days=1)
    parts = [B[B.index < min(cut.day_end(until), cut.at(first, "00:00"))]]
    parts += [issued_day(d.date(), live) for d in pd.date_range(first, pd.Timestamp(until), freq="D")]
    out = pd.concat([p for p in parts if len(p)]).sort_index()
    return out.reindex(pd.date_range(out.index[0], cut.day_end(until), freq="1h", inclusive="left"))


def r3_issue(eve, root: Path | None = None) -> pd.DataFrame | None:
    """r3's 23:50 issue of `eve` as columns r3, h by target hour; None if it is missing or incomplete."""
    f = (root or R3_LIVE) / str(eve) / "2350.csv"
    try:
        d = pd.read_csv(f, comment="#")
        out = pd.DataFrame({"r3": d["intradia_mw"].astype(float).values, "h": d["h"].astype(int).values})
        out.index = pd.to_datetime(d["target_utc"], utc=True).values
        out.index = pd.DatetimeIndex(out.index).tz_localize("UTC") if out.index.tz is None else out.index
    except (OSError, ValueError, KeyError):
        return None
    return out if len(out) == 6 and np.isfinite(out.r3).all() else None


def r3_nights(until, root: Path | None = None) -> pd.DataFrame:
    """r3's 23:50 issues made on or before the eve `until`."""
    H = pd.read_parquet(DATA / "r3_nights.parquet")
    last = H.index.max().tz_convert(TZ).date()
    live = [r3_issue(d.date(), root) for d in pd.date_range(last, pd.Timestamp(until), freq="D")]
    out = pd.concat([H, *(x for x in live if x is not None)])
    return out[out.index < cut.at(pd.Timestamp(until) + pd.Timedelta(days=1), "06:00")]


def backtest_nights(f: Path) -> pd.DataFrame:
    """r3's backtest file (issue hour x horizon) -> its 23:50 issues in the shape of `r3_issue`."""
    b = pd.read_parquet(f)
    b = b[b.index.tz_convert(TZ).hour == 23]
    parts = [pd.DataFrame({"r3": b[str(h)].values, "h": h}, index=b.index + pd.Timedelta(hours=h)) for h in range(1, 7)]
    return pd.concat(parts).sort_index().dropna()


def esios_hourly(end) -> tuple[pd.Series, pd.Series]:
    """(1775 through `end`, measured demand in ESIOS units), hourly."""
    return esios.load_hist(1775, "2021-04", end), esios.load_hist(1293, "2021-04", end)


# ------------------------------------------------------------------ own state
def states() -> list[Path]:
    return sorted((DATA / "state").glob("20??-??-??.npz"))


def save_state(S: State) -> None:
    S.save(DATA / "state" / f"{S.day}.npz")
    for f in states()[:-KEEP_STATES]:
        f.unlink()


def kf_end() -> dt.date:
    """Last day with a stored Kalman forecast.  A state newer than this would leave days without one."""
    try:
        return pd.read_parquet(DATA / "kf.parquet").index.max().tz_convert(TZ).date()
    except (OSError, ValueError):
        return dt.date.min


def newest_state(until, oldest) -> State | None:
    """The newest readable state labelled between `oldest` and `until`."""
    for f in reversed(states()):
        if str(oldest) <= f.stem <= str(until):
            try:
                return State.load(f)
            except (OSError, ValueError, KeyError):
                continue
    return None


def save_month(month, m: dict) -> Path:
    f = DATA / "months" / f"{month}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    j = dict(m, corrections={k: {a: v.tolist() for a, v in vars(c).items()} for k, c in m["corrections"].items()})
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(j))
    tmp.replace(f)
    return f


def load_month(month) -> dict | None:
    f = DATA / "months" / f"{month}.json"
    if not f.exists():
        return None
    m = json.loads(f.read_text())
    m["corrections"] = {k: Correction(**{a: np.array(v) for a, v in c.items()}) for k, c in m["corrections"].items()}
    m["mix"] = {pool: {int(h): w for h, w in x.items()} for pool, x in m["mix"].items()}
    return m


def save_pack(target, pack: dict) -> None:
    d = DATA / "pack"
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{target}.tmp"
    tmp.write_bytes(pickle.dumps(pack, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(d / f"{target}.pkl")
    for f in sorted(d.glob("20??-??-??.pkl"))[:-KEEP_PACKS]:
        f.unlink()


def load_pack(target) -> dict | None:
    try:
        return pickle.loads((DATA / "pack" / f"{target}.pkl").read_bytes())
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError):
        return None
