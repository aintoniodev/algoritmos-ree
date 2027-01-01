"""Replay past forecasts and recompute backtest months with the CURRENT code, offline, and compare.

    uv run python -m tools.replay bootstrap [--from PATH] [--refresh]   private copy of the data/ cache
    uv run python -m tools.replay issue DATE [DATE ...] | --all          re-issue committed live/DATE.csv offline
    uv run python -m tools.replay backtest [--models ...] [--months ...] real recompute vs tools/baselines/backtest.tsv
    uv run python -m tools.replay baseline                               regenerate tools/baselines/backtest.tsv
    uv run python -m tools.replay map                                    entry points: reads, writes, net, git, danger

Everything runs with GRIDFC_OFFLINE=1 and with HTTP and TCP connections refused in-process: a replay never
downloads, never touches git and never writes under live/.  gridfc.eval.PRED points at a temporary copy of
data/preds while a replay runs, so the forecast cache is only read.  The one thing still written under data/ is
gridfc's bundle cache (data/<source>/*_bundle.pkl, rebuilt from the month files it sits next to).  data/ must be
a real directory, not a symlink: `bootstrap` makes one.
Exit codes: 0 match, 1 differs (the code changed a forecast), 2 could not run (no data/, no committed file,
inputs missing from the cache, no baseline row).

Numerics: forecasts depend on the BLAS / OpenMP thread count at ~1e-13 and LightGBM can amplify that in some months
(PREREG-3.md, "Límite conocido").  `issue` runs with the threads the live run had (none pinned); `backtest` pins
2 threads per process, as gridfc.nested.ensure_preds did when it wrote the cache.  Bit-exactness is not promised.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import importlib
import inspect
import io
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from gridfc.dataset import Dataset

ROOT = Path(__file__).resolve().parent.parent
TZ = "Europe/Madrid"
OK, DIFFERS, CANNOT = 0, 1, 2
BOOTSTRAP_DIRS = ("ree", "ree_legacy", "weather", "preds")  # what load_dataset and the forecast cache read
FORECAST_COLUMNS = ("gridfc_mw", "openstef_mw")
CSV_DECIMALS = 1
CSV_TOL_MW = 0.5 * 10**-CSV_DECIMALS + 1e-6  # |replay - committed CSV value| allowed: half a CSV unit
TOLERANCE_TEXT = (
    "|replay - committed| <= 0.05 MW on every hour, where the committed value is rounded to 0.1 MW: a true gap "
    "under about 0.1 MW with the live run's unrounded forecast can still print MATCH"
)
META_KEYS = "target_day nominal_issue data_asof late window_months weights last_demand_sample m9_present".split()
ASOF_KEYS = ("data_asof", "late")  # follow from the as-of time alone: not compared when --asof overrides it
WX_RTOL = 1e-5  # live/weather/D.csv is written with %.6g
BASELINE_FILE = ROOT / "tools" / "baselines" / "backtest.tsv"
BASELINE_COLUMNS = ("model", "month", "rows", "n_scored", "mae_mw", "mean_mw", "note")
BACKTEST_TOL_MW = 1e-3  # on monthly MAE and mean forecast; measured run-to-run variation is <= 1e-9 MW
BACKTEST_THREADS = 2  # gridfc.nested.THREADS_PER_WORKER: the cache was written with this many threads per fit
DEFAULT_MONTHS = ("2026-10",)  # newest complete month with a DST change (25 h day on 2026-10-25)
NESTED = "nested"  # pseudo model name of the nested blend of gridfc.zoo.POOL in the baseline
NESTED_HISTORY = 12  # nested_blend(start = M - 12, end = M) gives month M exactly as the full-range run
BASELINE_MODELS_EXTRA = ("openstef_xgboost_2016",)  # the live rival, recorded for reference


class CannotRun(Exception):
    """The replay could not run (exit 2).  `kind` says why, `hint` what to do."""

    def __init__(self, kind: str, detail: str, hint: str = "") -> None:
        super().__init__(f"{kind}: {detail}")
        self.kind, self.detail, self.hint = kind, detail, hint

    def report(self, prefix: str = "") -> str:
        return f"{prefix}COULD NOT RUN ({self.kind}): {self.detail}" + (f"\n  -> {self.hint}" if self.hint else "")


class NetworkBlocked(RuntimeError):
    """A replay tried to open a network connection (gridfc tried to download something missing from data/)."""


BOOTSTRAP_HINT = "run `uv run python -m tools.replay bootstrap`"
REFRESH_HINT = "run `uv run python -m tools.replay bootstrap --refresh`"


def _offline() -> None:
    """Set before gridfc reads it (gridfc.data, gridfc.eval read the variable at call time)."""
    os.environ["GRIDFC_OFFLINE"] = "1"


@contextlib.contextmanager
def no_network() -> Iterator[None]:
    """Refuse HTTP requests and non-local socket connections in this process for the duration."""
    import requests

    orig_request, orig_connect = requests.sessions.Session.request, socket.socket.connect

    def request(self: requests.Session, method: str, url: str, *args: Any, **kwargs: Any) -> requests.Response:
        raise NetworkBlocked(f"{method} {url}")

    def connect(self: socket.socket, address: Any) -> None:
        if self.family == socket.AF_UNIX:
            return orig_connect(self, address)
        raise NetworkBlocked(f"connect {address}")

    requests.sessions.Session.request = request
    socket.socket.connect = connect
    try:
        yield
    finally:
        requests.sessions.Session.request = orig_request
        socket.socket.connect = orig_connect


def _git_head(root: Path = ROOT) -> str:
    r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return r.stdout.strip() or "unknown"


def check_data(root: Path) -> None:
    """Refuse a data/ that a replay must not write through: absent, a symlink (it may point at the production
    cache), or with a symlinked or missing source directory (gridfc writes bundle caches into them)."""
    d = root / "data"
    if d.is_symlink():
        raise CannotRun("refused", f"{d} is a symlink (to {d.resolve()}); replays write caches there", BOOTSTRAP_HINT)
    if not d.is_dir():
        raise CannotRun("no data", f"{d} does not exist", BOOTSTRAP_HINT)
    links = [s for s in BOOTSTRAP_DIRS if (d / s).is_symlink()]
    if links:
        raise CannotRun("refused", f"symlinked {', '.join(links)} in {d}; replays write caches there", REFRESH_HINT)
    absent = [s for s in BOOTSTRAP_DIRS if not (d / s).is_dir()]
    if absent:
        raise CannotRun("no data", f"{d} lacks {', '.join(absent)}", REFRESH_HINT)


# ------------------------------------------------------------------ bootstrap
def default_source(root: Path = ROOT) -> Path:
    """data/ of the main checkout: the first entry of `git worktree list --porcelain`."""
    git = ["git", "-C", str(root), "worktree", "list", "--porcelain"]
    for line in subprocess.run(git, capture_output=True, text=True, check=False).stdout.splitlines():
        if line.startswith("worktree "):
            return Path(line[len("worktree ") :]) / "data"
    raise CannotRun("no source", f"`git worktree list` found no main checkout from {root}", "pass --from PATH")


def _copy_tree(src: Path, dst: Path) -> None:
    """Copy a directory keeping mtimes (gridfc's bundle cache is keyed on size and mtime).  Reflink when the
    filesystem can (btrfs, xfs): the copy shares blocks until one side is written."""
    r = subprocess.run(["cp", "-a", "--reflink=auto", str(src), str(dst)], capture_output=True, text=True, check=False)
    if r.returncode:
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst, symlinks=True, copy_function=shutil.copy2)


def bootstrap(root: Path, source: Path, refresh: bool = False, say: Callable[[str], None] = print) -> int:
    """Give `root` a private data/ copied from `source` (never a symlink: replays write caches)."""
    dest = root / "data"
    if not source.is_dir():
        raise CannotRun("no source", f"{source} is not a directory", "pass --from PATH")
    if dest.is_symlink():
        raise CannotRun("refused", f"{dest} is a symlink; replays write caches there", f"remove it: rm {dest}")
    if source.resolve() == dest.resolve() or (dest.exists() and os.path.samefile(source, dest)):
        hint = "run bootstrap from a worktree, or pass --from with another checkout's data/"
        raise CannotRun("refused", f"source and destination are the same directory ({source.resolve()})", hint)
    if dest.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(dest.resolve()):
        raise CannotRun("refused", f"{source} and {dest} are nested in each other")
    missing = [d for d in BOOTSTRAP_DIRS if not (source / d).is_dir()]
    if missing:
        raise CannotRun("no source", f"{source} lacks {', '.join(missing)}: not a gridfc cache", "pass --from PATH")
    if dest.exists() and not refresh:
        say(f"{dest} already exists; nothing copied. Use --refresh to copy {', '.join(BOOTSTRAP_DIRS)} again.")
        return OK
    t0 = time.time()
    tmp = root / f".data.bootstrap-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        for d in BOOTSTRAP_DIRS:
            _copy_tree(source / d, tmp / d)
            say(f"  {d + '/':12s} {sum(1 for f in (tmp / d).rglob('*') if f.is_file()):5d} files")
        dest.mkdir(exist_ok=True)
        for d in BOOTSTRAP_DIRS:  # swap only the copied directories: anything else in data/ is left alone
            if (dest / d).exists() or (dest / d).is_symlink():
                (dest / d).rename(tmp / f"{d}.old")
            (tmp / d).rename(dest / d)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    skipped = sorted(p.name for p in source.iterdir() if p.name not in BOOTSTRAP_DIRS)
    say(f"copied {source} -> {dest} in {time.time() - t0:.1f} s" + (" (refreshed)" if refresh else ""))
    say(f"not copied (replays do not read them): {', '.join(skipped) or 'nothing'}")
    return OK


@contextlib.contextmanager
def temp_preds(drop: Collection[tuple[str, str]] = ()) -> Iterator[Path]:
    """Point gridfc.eval.PRED at a temporary copy of data/preds for the duration, minus the (model, month) files
    in `drop` (so that they are recomputed).  gridfc.eval.month_preds writes every non-live month it computes: with
    this, those writes land in the copy and data/preds is only read."""
    from gridfc import eval as ev

    tmp = Path(tempfile.mkdtemp(prefix="gridfc-replay-"))
    try:
        copy = tmp / "preds"
        _copy_tree(Path(ev.PRED), copy)
        for n, m in drop:
            (copy / n / f"{m}.parquet").unlink(missing_ok=True)
        orig, ev.PRED = ev.PRED, copy
        try:
            yield copy
        finally:
            ev.PRED = orig
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ committed forecasts
def parse_header(text: str) -> dict[str, str]:
    """`# key: value` lines, as gridfc.live.read_issued parses them."""
    return dict(line[2:].split(": ", 1) for line in text.splitlines() if line.startswith("# ") and ": " in line)


def read_committed(path: Path) -> tuple[dict[str, str], pd.DataFrame]:
    """(header, frame) of a forecast CSV written by gridfc.live.write_forecast; frame index is UTC."""
    text = path.read_text()
    frame = pd.read_csv(io.StringIO(text), comment="#", index_col="time_utc")
    frame.index = pd.to_datetime(frame.index, utc=True)
    return parse_header(text), frame


def default_asof(header: dict[str, str]) -> pd.Timestamp:
    """The as-of time the live run passed to gridfc.live.issue.  `data_asof` records it (clipped to the nominal
    issue time); `issued_at` is stamped later, when the file was written, and is the fallback for old files."""
    return pd.Timestamp(header.get("data_asof") or header["issued_at"])


def format_forecast_csv(frame: pd.DataFrame, header: dict[str, str]) -> str:
    """Same layout as gridfc.live.write_forecast (rounded to the CSV precision, local time column)."""
    df = frame.round(CSV_DECIMALS)
    df.insert(0, "time_local", df.index.tz_convert(TZ).strftime("%Y-%m-%d %H:%M%z"))
    df.index = df.index.strftime("%Y-%m-%dT%H:%MZ")
    df.index.name = "time_utc"
    return "".join(f"# {k}: {v}\n" for k, v in header.items()) + df.to_csv()


@dataclass
class ColumnDiff:
    column: str
    hours: int  # hours in the committed file
    max_abs_mw: float  # max |replay - committed| (replay unrounded, committed as in the CSV)
    at_local: str  # local time of that largest difference
    missing_hours: int  # committed hours the replay does not have (or has NaN), plus extra replay hours
    ok: bool


def compare_forecast(replay: pd.DataFrame, committed: pd.DataFrame) -> list[ColumnDiff]:
    """Per column: a match means the same hours and |replay - committed| <= CSV_TOL_MW on every hour."""
    out = []
    for c in [c for c in FORECAST_COLUMNS if c in committed.columns]:
        ref = committed[c].astype(float)
        rep = replay[c].astype(float).reindex(ref.index) if c in replay.columns else pd.Series(np.nan, ref.index)
        extra = 0 if c not in replay.columns else int((~replay.index.isin(ref.index)).sum())
        both = rep.notna() & ref.notna()
        missing = int((~both).sum()) + extra
        d = (rep - ref).abs()[both]
        at = d.idxmax().tz_convert(TZ).strftime("%Y-%m-%d %H:%M%z") if len(d) else "-"
        ok = missing == 0 and bool((d <= CSV_TOL_MW).all())
        out.append(ColumnDiff(c, len(ref), float(d.max()) if len(d) else float("nan"), at, missing, ok))
    return out


@dataclass
class MetaCheck:
    key: str
    replay: str
    committed: str

    @property
    def ok(self) -> bool:
        return self.replay == self.committed


def compare_meta(replay: dict[str, Any], committed: dict[str, str], exclude: Sequence[str] = ()) -> list[MetaCheck]:
    keys = [k for k in META_KEYS if k not in exclude]
    return [MetaCheck(k, str(replay.get(k, "<absent>")), committed.get(k, "<absent>")) for k in keys]


@dataclass
class InputCheck:
    missing: list[str] = field(default_factory=list)  # the cache lacks what the live run saw
    differs: list[str] = field(default_factory=list)  # the cache holds other values than the live run saw
    notes: list[str] = field(default_factory=list)


def check_inputs(
    header: dict[str, str],
    asof: pd.Timestamp,
    cache_written: pd.Timestamp | None,
    last_demand: str,
    m9_value: float,
    wx: pd.DataFrame,
    committed_wx: pd.DataFrame | None,
) -> InputCheck:
    """Compare what the cache gives at the as-of time with what the live run recorded: when the REE month file
    holding the as-of time was last written, newest demand hour and the weather snapshot live/weather/D.csv.  The
    live run records no m9 value (D-1 09:00-09:35 mean), only m9_present, compared with the metadata."""
    r = InputCheck()
    m9 = "NaN (fewer than 6 of the 8 samples)" if np.isnan(m9_value) else f"{m9_value:.0f} MW"
    if cache_written is None:
        r.missing.append(f"data/ree has no month file for the as-of time {asof.isoformat()}")
    elif cache_written < asof:
        r.missing.append(
            f"data/ree/{asof.strftime('%Y-%m')}.parquet was written at {cache_written.isoformat(timespec='seconds')}, "
            f"before the as-of time {asof.isoformat(timespec='seconds')}: the live run saw 5-minute samples the "
            f"cache lacks (m9 here: {m9})"
        )
    else:
        r.notes.append(f"m9 {m9}")
    want = header.get("last_demand_sample")
    if want is not None:
        if pd.Timestamp(last_demand) < pd.Timestamp(want):
            r.missing.append(f"demand: cache ends at {last_demand}, the live run had {want}")
        elif last_demand != want:
            r.differs.append(f"demand: newest hour {last_demand}, the live run had {want}")
        else:
            r.notes.append(f"demand through {last_demand}")
    if committed_wx is not None:
        rep = wx.reindex(index=committed_wx.index, columns=committed_wx.columns).astype(float)
        ref = committed_wx.astype(float)
        lost = ref.notna() & rep.isna()
        both = ref.notna() & rep.notna()
        changed = both.values & ~np.isclose(rep.values, ref.values, rtol=WX_RTOL, atol=1e-9)
        added = int((ref.isna() & rep.notna()).sum().sum())
        if lost.values.any():
            cols = ", ".join(sorted(c for c in lost.columns if lost[c].any())[:4])
            r.missing.append(f"weather: {int(lost.values.sum())} values of live/weather/D.csv absent ({cols})")
        if changed.any() or added:
            r.differs.append(f"weather: {int(changed.sum())} differ beyond rtol {WX_RTOL}, {added} only in cache")
        if not lost.values.any() and not changed.any() and not added:
            r.notes.append(f"weather {int(both.values.sum())} values = live/weather/D.csv")
    return r


@dataclass
class IssueResult:
    day: dt.date
    asof: pd.Timestamp
    columns: list[ColumnDiff]
    meta: list[MetaCheck]
    inputs: InputCheck
    seconds: float
    forecast: pd.DataFrame
    replay_meta: dict[str, Any]
    excluded: tuple[str, ...] = ()  # metadata keys not compared (--asof)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.columns) and all(m.ok for m in self.meta)

    @property
    def inputs_ok(self) -> bool:
        return not self.inputs.missing and not self.inputs.differs

    def probable_reason(self) -> str:
        """Why a differing forecast may not be the code: m9 presence the live run recorded is not the cache's."""
        m9 = next((m for m in self.meta if m.key == "m9_present"), None)
        if all(c.ok for c in self.columns) or m9 is None or m9.ok:
            return ""
        return (
            f"probable reason: input revised since issue: m9 (D-1 09:00-09:35 demand) present={m9.replay} in the "
            f"cache, present={m9.committed} in the live run"
        )


def _committed_wx(root: Path, day: dt.date) -> pd.DataFrame | None:
    f = root / "live" / "weather" / f"{day}.csv"
    if not f.exists():
        return None
    w = pd.read_csv(f, index_col="time_utc")
    w.index = pd.to_datetime(w.index, utc=True)
    return w


def preflight(day: dt.date, root: Path = ROOT) -> tuple[dict[str, str], pd.DataFrame]:
    """Exit-2 conditions that need no gridfc: unusable data/, no committed forecast."""
    check_data(root)
    f = root / "live" / f"{day}.csv"
    if not f.exists():
        raise CannotRun("no committed file", f"{f.relative_to(root)} does not exist (nothing was issued for {day})")
    return read_committed(f)


def replay_issue(day: dt.date, asof: pd.Timestamp | None = None, force: bool = False, root: Path = ROOT) -> IssueResult:
    """Re-issue the forecast of local day `day` offline with the current code and compare it with live/DAY.csv.
    Raises CannotRun when it cannot (also when the cache lacks the inputs the live run had, unless `force`)."""
    header, committed = preflight(day, root)
    if root.resolve() != ROOT:
        raise CannotRun("refused", f"gridfc always reads {ROOT / 'data'}; replays run on this checkout only")
    excluded = ASOF_KEYS if asof is not None else ()
    asof = default_asof(header) if asof is None else asof
    _offline()
    t0 = time.time()
    with no_network():
        from gridfc import live
        from gridfc.dataset import emission_time, load_dataset

        cut = min(asof, emission_time(day))
        try:
            ds = load_dataset(end=day, asof=cut)  # lru_cache: live.issue reuses it
        except NetworkBlocked as e:
            raise CannotRun("inputs missing", f"a source file for {day} is not in data/ ({e})", REFRESH_HINT) from e
        f = root / "data" / "ree" / f"{cut.tz_convert(TZ).strftime('%Y-%m')}.parquet"
        written = pd.Timestamp(f.stat().st_mtime, unit="s", tz=TZ) if f.exists() else None
        newest = str(ds.y_raw.dropna().index.max().tz_convert(TZ))
        m9 = float(ds.m9.get(pd.Timestamp(day) - pd.Timedelta(days=1), np.nan))
        wx = live.weather_snapshot(ds, day)
        inputs = check_inputs(header, cut, written, newest, m9, wx, _committed_wx(root, day))
        if inputs.missing and not force:
            raise CannotRun("inputs missing", "; ".join(inputs.missing), REFRESH_HINT)
        if inputs.differs and not force:
            why = "; ".join(inputs.differs) + " (the cache holds revised data: the replay would not test the code)"
            raise CannotRun("inputs differ", why, "rerun with --force to see the forecast anyway")
        with temp_preds() as preds:
            out, _, meta = live.issue(day, asof, with_baseline="openstef_mw" in committed.columns)
            canon = root / "data" / "preds"
            new = sorted(
                p.relative_to(preds) for p in preds.rglob("*.parquet") if not (canon / p.relative_to(preds)).exists()
            )
        if new:
            inputs.notes.append(f"recomputed with the current code, absent from data/preds: {', '.join(map(str, new))}")
    columns, checks = compare_forecast(out, committed), compare_meta(meta, header, excluded)
    return IssueResult(day, asof, columns, checks, inputs, time.time() - t0, out, meta, excluded)


def format_issue(r: IssueResult) -> str:
    lines = [f"issue {r.day}  as-of {r.asof.isoformat()}  ({r.seconds:.0f} s)"]
    if r.inputs.notes:
        lines.append(f"  inputs    {'; '.join(r.inputs.notes)}")
    lines += [f"  inputs    PROBLEM {p}" for p in r.inputs.missing + r.inputs.differs]
    for c in r.columns:
        lines.append(
            f"  {c.column:12s} max |replay - committed| {c.max_abs_mw:.3f} MW at {c.at_local}, {c.hours} h"
            + (f", {c.missing_hours} hours missing or extra" if c.missing_hours else "")
            + f"  {'ok' if c.ok else 'DIFFERS'}"
        )
    bad = [m for m in r.meta if not m.ok]
    lines.append(
        f"  metadata  {len(r.meta) - len(bad)}/{len(r.meta)} match"
        + (f" (not compared, --asof given: {', '.join(r.excluded)})" if r.excluded else "")
    )
    lines += [f"    {m.key}: replay {m.replay!r} != committed {m.committed!r}" for m in bad]
    if not r.inputs_ok:
        verdict = "UNCHECKED (inputs differ, --force)"
    elif r.ok:
        verdict = "MATCH"
    else:
        reason = r.probable_reason()
        verdict = f"DIFFERS ({reason})" if reason else "DIFFERS"
    lines.append(f"  verdict   {verdict}\n  tolerance {TOLERANCE_TEXT}")
    return "\n".join(lines)


def committed_days(root: Path = ROOT) -> list[dt.date]:
    return sorted(dt.date.fromisoformat(f.stem) for f in (root / "live").glob("20??-??-??.csv"))


def _write_replay_csv(r: IssueResult, path: Path, root: Path) -> None:
    if path.resolve().is_relative_to((root / "live").resolve()):
        raise CannotRun("refused", f"{path} is under live/: replays never write there")
    header = {
        "gridfc replay of": f"live/{r.day}.csv (tools.replay, offline, NOT an issued forecast)",
        "replayed_at": pd.Timestamp.now(TZ).isoformat(),
        "code": _git_head(root),
        **{k: str(v) for k, v in r.replay_meta.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_forecast_csv(r.forecast, header))


def cmd_issue(a: argparse.Namespace, root: Path) -> int:
    days = committed_days(root) if a.all else a.dates
    if not days:
        print("no dates given and no committed forecast in live/ (use DATE ... or --all)")
        return CANNOT
    asof = pd.Timestamp(a.asof) if a.asof else None
    if asof is not None and asof.tz is None:
        asof = asof.tz_localize(TZ)
    codes = []
    for day in days:
        try:
            r = replay_issue(day, asof, a.force, root)
        except CannotRun as e:
            print(e.report(f"issue {day}  "))
            codes.append(CANNOT)
            continue
        print(format_issue(r), flush=True)
        if a.out:
            p = Path(a.out) / f"{day}.csv" if len(days) > 1 else Path(a.out)
            _write_replay_csv(r, p, root)
            print(f"  wrote     {p}")
        codes.append(OK if r.ok and r.inputs_ok else (DIFFERS if r.inputs_ok else CANNOT))
    if len(days) > 1:
        n = len(days)
        print(f"{n} issues: {codes.count(OK)} match, {codes.count(DIFFERS)} differ, {codes.count(CANNOT)} not run")
    return DIFFERS if DIFFERS in codes else (CANNOT if CANNOT in codes else OK)


# ------------------------------------------------------------------ backtest
@dataclass(frozen=True)
class Score:
    model: str
    month: str
    rows: int  # hours forecast
    n_scored: int  # hours with valid measured demand (gridfc.eval.score)
    mae_mw: float
    mean_mw: float  # mean forecast over all rows: catches a level change that leaves the MAE nearly alone
    note: str = "-"  # nested: window length and weights of the month


def score_month(ds: Dataset, model: str, month: pd.Period, p: pd.Series, note: str = "-") -> Score:
    from gridfc import eval as ev

    s = ev.score(ds, p, month.start_time.date(), month.end_time.date())
    return Score(model, str(month), len(p), s["n"], round(s["mae"], 4), round(float(p.mean()), 4), note)


def format_baseline(scores: Sequence[Score], header: Sequence[str]) -> str:
    lines = [f"# {h}" for h in header] + ["\t".join(BASELINE_COLUMNS)]
    for s in sorted(scores, key=lambda s: (s.model, s.month)):
        lines.append(f"{s.model}\t{s.month}\t{s.rows}\t{s.n_scored}\t{s.mae_mw:.4f}\t{s.mean_mw:.4f}\t{s.note}")
    return "\n".join(lines) + "\n"


def parse_baseline(text: str) -> dict[tuple[str, str], Score]:
    rows = [line.split("\t") for line in text.splitlines() if line and not line.startswith("#")]
    if not rows or tuple(rows[0]) != BASELINE_COLUMNS:
        raise ValueError(f"baseline header must be {BASELINE_COLUMNS}")
    out = {}
    for m, mo, r, n, mae, mean, note in rows[1:]:
        out[(m, mo)] = Score(m, mo, int(r), int(n), float(mae), float(mean), note)
    return out


@dataclass
class ScoreCheck:
    fresh: Score
    base: Score | None

    @property
    def ok(self) -> bool:
        b, f = self.base, self.fresh
        return (
            b is not None
            and (b.rows, b.n_scored, b.note) == (f.rows, f.n_scored, f.note)
            and abs(b.mae_mw - f.mae_mw) <= BACKTEST_TOL_MW
            and abs(b.mean_mw - f.mean_mw) <= BACKTEST_TOL_MW
        )


def compare_scores(fresh: Sequence[Score], base: dict[tuple[str, str], Score]) -> list[ScoreCheck]:
    return [ScoreCheck(s, base.get((s.model, s.month))) for s in fresh]


def format_checks(checks: Sequence[ScoreCheck]) -> str:
    lines = [f"{'model':12s} {'month':7s} {'rows':>4s} {'MAE now':>10s} {'baseline':>10s} {'dMAE':>9s} {'dmean':>9s}"]
    for c in checks:
        f, b = c.fresh, c.base
        if b is None:
            lines.append(f"{f.model:12s} {f.month:7s} {f.rows:4d} {f.mae_mw:10.4f} {'-':>10s}  NO BASELINE ROW")
            continue
        lines.append(
            f"{f.model:12s} {f.month:7s} {f.rows:4d} {f.mae_mw:10.4f} {b.mae_mw:10.4f} {f.mae_mw - b.mae_mw:+9.4f}"
            f" {f.mean_mw - b.mean_mw:+9.4f}  {'ok' if c.ok else 'DIFFERS'}"
            + ("" if f.note == b.note else f" (note {f.note!r} != {b.note!r})")
            + ("" if (f.rows, f.n_scored) == (b.rows, b.n_scored) else f" (rows {f.rows}/{f.n_scored} differ)")
        )
    return "\n".join(lines)


def _pool() -> list[str]:
    from gridfc.zoo import POOL

    return list(POOL)


_WORKER_LIMITS: Any = None


def _worker_init(pred_dir: str, threads: int, patch: Callable[[], None] | None) -> None:
    """Same setup as gridfc.nested._work, which wrote the cache: N_JOBS and BLAS threads, then the dataset."""
    global _WORKER_LIMITS
    _offline()
    from threadpoolctl import threadpool_limits

    from gridfc import eval as ev
    from gridfc import models

    ev.PRED = Path(pred_dir)
    models.N_JOBS = threads
    _WORKER_LIMITS = threadpool_limits(threads)
    if patch is not None:
        patch()


def _worker_task(task: tuple[str, str]) -> tuple[str, str, pd.Series, float]:
    from gridfc import eval as ev
    from gridfc.dataset import load_dataset

    name, month = task
    t = time.time()
    with no_network():
        p = ev.month_preds(name, pd.Period(month, "M"), load_dataset(), allow_test=True, use_cache=False)
    return name, month, p, time.time() - t


@dataclass
class BacktestRun:
    scores: list[Score]
    fresh: dict[tuple[str, str], pd.Series]
    seconds: float


def nested_month(ds: Dataset, month: pd.Period) -> tuple[pd.Series, str]:
    """Nested blend of POOL for one month from the forecasts under gridfc.eval.PRED.  Starting the call 12 months
    earlier gives the window choice its full 12-month track record: month M then equals the full-range run."""
    from gridfc.nested import nested_blend

    p, w, L = nested_blend(_pool(), str(month - NESTED_HISTORY), str(month), ds, workers=1, verbose=False)
    rows = (ds.date.reindex(p.index) >= month.start_time.date()) & (ds.date.reindex(p.index) <= month.end_time.date())
    weights = ";".join(f"{k}={v:.3f}" for k, v in w.loc[str(month)].items() if v > 0)
    return p[rows.values], f"L={int(L[str(month)])} {weights}"


def recompute(
    models: Sequence[str],
    months: Sequence[str],
    workers: int | None = None,
    threads: int = BACKTEST_THREADS,
    patch: Callable[[], None] | None = None,
    say: Callable[[str], None] = print,
) -> BacktestRun:
    """Forecast `months` of `models` from scratch (fits included) in a temporary copy of data/preds (temp_preds;
    earlier months come from the copy).  Base models are fitted in spawned processes, `threads` each; `patch` (a
    picklable function) runs in each of them first, so a test can inject a change that reaches the fits.
    Combiners and the nested blend (computed when every POOL member is selected) run in this process: apply the
    same change here yourself."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    _offline()
    from gridfc import eval as ev
    from gridfc.dataset import load_dataset
    from gridfc.models import REGISTRY
    from gridfc.nested import _base_models

    t0 = time.time()
    periods = [pd.Period(m, "M") for m in months]
    selected = list(dict.fromkeys(models))
    bases = _base_models(selected)
    combiners = [n for n in selected if hasattr(REGISTRY[n](), "predict_month")]
    pool = _pool()
    with_nested = set(pool) <= set(selected)
    redo = {(n, str(m)) for n in bases + combiners for m in periods}
    with temp_preds(redo) as tmp, no_network():
        absent = [
            f"{n}/{m}"
            for n in (pool if with_nested else [])
            for m in pd.period_range(min(periods) - 2 * NESTED_HISTORY, max(periods), freq="M")
            if (n, str(m)) not in redo and not (tmp / n / f"{m}.parquet").exists()
        ]
        if absent:
            raise CannotRun("inputs missing", f"data/preds lacks {', '.join(absent[:6])}", REFRESH_HINT)
        tasks = sorted({(b, str(m)) for b in bases for m in periods}, key=lambda t: (t[1], t[0]), reverse=True)
        workers = workers or min(len(tasks), max(1, (os.cpu_count() or 2) // threads))
        say(f"recomputing {len(tasks)} model-months in {workers} processes x {threads} threads")
        fresh: dict[tuple[str, str], pd.Series] = {}
        init = {"initializer": _worker_init, "initargs": (str(tmp), threads, patch)}
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), **init) as ex:
            for name, month, p, secs in ex.map(_worker_task, tasks):
                fresh[(name, month)] = p
                say(f"  {name} {month}: {secs:.0f} s")
        ds = load_dataset()
        scores = [score_month(ds, n, pd.Period(m, "M"), fresh[(n, m)]) for n, m in sorted(fresh)]
        for n in combiners:
            for m in periods:
                fresh[(n, str(m))] = p = ev.month_preds(n, m, ds, allow_test=True, use_cache=False)
                scores.append(score_month(ds, n, m, p))
        if with_nested:
            for m in periods:
                p, note = nested_month(ds, m)
                fresh[(NESTED, str(m))] = p
                scores.append(score_month(ds, NESTED, m, p, note))
    return BacktestRun(scores, fresh, time.time() - t0)


def cmd_backtest(a: argparse.Namespace, root: Path) -> int:
    check_data(root)
    if not BASELINE_FILE.exists():
        raise CannotRun("no baseline", f"{BASELINE_FILE} is missing", "run `uv run python -m tools.replay baseline`")
    base = parse_baseline(BASELINE_FILE.read_text())
    models = a.models.split(",") if a.models else _pool()
    if a.full:
        months = sorted({m for (n, m) in base if n in models})
    else:
        months = a.months.split(",") if a.months else list(DEFAULT_MONTHS)
    run = recompute(models, months, a.workers, a.threads)
    checks = compare_scores(run.scores, base)
    print(format_checks(checks))
    bad = [c for c in checks if c.base is not None and not c.ok]
    nobase = [c for c in checks if c.base is None]
    verdict = "DIFFERS" if bad else ("NO BASELINE ROW" if nobase else "MATCH")
    print(
        f"verdict {verdict}: {len(checks) - len(bad) - len(nobase)}/{len(checks)} within {BACKTEST_TOL_MW} MW of "
        f"{BASELINE_FILE.relative_to(ROOT)} (MAE and mean forecast; rows exact); wall {run.seconds:.0f} s"
    )
    return DIFFERS if bad else (CANNOT if nobase else OK)


def baseline_scores(models: Sequence[str]) -> tuple[list[Score], str]:
    """Scores of every cached month of `models` and of the nested blend, read from data/preds (computes nothing;
    anything gridfc would write goes to a temporary copy)."""
    _offline()
    from gridfc.dataset import load_dataset

    ds = load_dataset()
    with temp_preds() as pred:
        scores = [
            score_month(ds, n, pd.Period(f.stem, "M"), pd.read_parquet(f)["p"])
            for n in models
            for f in sorted((pred / n).glob("????-??.parquet"))
        ]
        have = [{f.stem for f in (pred / n).glob("????-??.parquet")} for n in _pool()]
        common = sorted(set.intersection(*have)) if have else []
        if common:
            for m in pd.period_range(pd.Period(common[0], "M") + 2 * NESTED_HISTORY, common[-1], freq="M"):
                p, note = nested_month(ds, m)
                scores.append(score_month(ds, NESTED, m, p, note))
    return scores, f"{len(common)} cached months of the pool"


def cmd_baseline(a: argparse.Namespace, root: Path) -> int:
    from gridfc.nested import _base_models

    check_data(root)
    t0 = time.time()
    models = list(dict.fromkeys(_pool() + _base_models(_pool()) + list(BASELINE_MODELS_EXTRA)))
    with no_network():
        scores, what = baseline_scores(models)
    header = [
        "gridfc backtest baseline: per model and month, read from the cached walk-forward forecasts",
        "data/preds/<model>/<month>.parquet (nothing recomputed), scored by gridfc.eval.score on the hours with valid",
        "measured demand (blackout days out). `nested`: gridfc.nested.nested_blend of gridfc.zoo.POOL for the month,",
        f"weights from the cached forecasts of earlier months (call started {NESTED_HISTORY} months earlier = full run).",
        f"produced by: uv run python -m tools.replay baseline (offline)   code: {_git_head(root)}   {what}",
        f"models: {','.join(models)}   checked by: tools.replay backtest (tolerance {BACKTEST_TOL_MW} MW)",
    ]
    BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_FILE.write_text(format_baseline(scores, header))
    print(f"wrote {BASELINE_FILE.relative_to(ROOT)}: {len(scores)} rows in {time.time() - t0:.0f} s")
    return OK


# ------------------------------------------------------------------ map
Where = tuple[str, str | None]  # (path pattern, anchor `module:ATTRIBUTE` holding a Path the pattern starts with)


@dataclass(frozen=True)
class Entry:
    """One runnable entry point.  `target`: `module:function`, or a repo file whose text must hold every flag.
    A path without anchor must match a repo file unless it starts with data/, <, ~, $ or -."""

    command: str
    purpose: str
    target: str
    reads: tuple[Where, ...]
    writes: tuple[Where, ...]
    net: bool
    git: bool
    danger: str = ""  # non-empty: DANGEROUS, and why
    flags: tuple[str, ...] = ()


# One entry per line: command | purpose | target | reads | writes | net/git | danger | flags.  Paths are separated by
# "; ", each `pattern @module:ATTRIBUTE` (the attribute holds a Path the pattern starts with) or a bare pattern.
MAP_TABLE = """
python -m gridfc.live | issue tomorrow's real forecast (production runs it via tools.ops.live_run) | gridfc.live:main | data/{ree,ree_legacy,weather} @gridfc.data:CACHE; data/preds @gridfc.eval:PRED | live/<D>.csv, live/weather/, live/esios/ @gridfc.live:LIVE; data/{ree,weather,preds,live_models} @gridfc.data:CACHE | net git | DANGEROUS: commits and pushes to main, uses the ESIOS token | --no-push --no-baseline
python -m gridfc.live --dry-run | the same forecast into live/dry-run/, nothing committed | gridfc.live:main | data/ @gridfc.data:CACHE | live/dry-run/ @gridfc.live:LIVE; data/{ree,weather,preds} @gridfc.data:CACHE | net | | --dry-run
python -m gridfc.live --prepare | warm the caches and fit the models before the issue | gridfc.live:main | data/ @gridfc.data:CACHE | data/{ree,weather,preds,live_models} @gridfc.data:CACHE | net | | --prepare
python -m gridfc.live --score | score the issued forecasts (git log gives each commit time) | gridfc.live:score | live/ @gridfc.live:LIVE; data/esios/snaps @gridfc.esios:SNAPS; esios_scale.csv @gridfc.esios:SCALE | live/SCORE.md, live/weather_check.csv @gridfc.live:LIVE; prospective.png @gridfc.live:ROOT | net git | | --score
python -m gridfc.esios snap | store REE's own D+1 forecasts (cron, every 15 min) | gridfc.esios:snap | | data/esios/snaps/<T>.csv @gridfc.esios:SNAPS | net | | snap
python -m gridfc.esios backtest | refit the ESIOS scale | gridfc.esios:backtest | data/nested/frame.parquet @gridfc.nested:OUT; data/esios/ @gridfc.data:CACHE | esios_scale.csv @gridfc.esios:SCALE | net | DANGEROUS: rewrites esios_scale.csv, frozen by PREREG-2.md | backtest
python -m gridfc_intraday.live [--model rich] [--dry-run|--score] | hourly intraday issue (production timer HH:50; core retired by PREREG-4, its timer removed) | gridfc_intraday.live:main | live/<D>.csv @gridfc_intraday.live:LIVE_DA; intraday_coef.json @gridfc_intraday.live:COEF; intraday_rich.json @gridfc_intraday.live:RICH | $GRIDFC_INTRADAY_OUT/<D>/<HHMM>.csv; data/intraday-dry-run/ @gridfc_intraday.live:ROOT | net git | DANGEROUS without --dry-run: commits and pushes in the intraday worktree | --model --dry-run --score
python -m gridfc_intraday.live_r3 [--dry-run|--score] | hourly round-3 intraday issue (production timer HH:50) | gridfc_intraday.live_r3:main | live/<D>.csv, live/series/ @gridfc_intraday.r3_run:LIVE_DA; data/intraday_r3/ @gridfc_intraday.r3_run:DATA | $GRIDFC_INTRADAY_R3_OUT/<D>/<HHMM>.csv; data/intraday_r3/models @gridfc_intraday.r3_run:STORE | net git | DANGEROUS without --dry-run: commits and pushes in the intraday-r3 worktree | --dry-run --score
python -m gridfc_intraday.r3_run history|backtest|prepare|replay | round-3 intraday: day-ahead history, backtest, monthly refit, offline re-issue | gridfc_intraday.r3_run:main | data/ @gridfc.data:CACHE; live/<D>.csv, live/series/ @gridfc_intraday.r3_run:LIVE_DA | data/intraday_r3/ @gridfc_intraday.r3_run:DATA; data/preds @gridfc.eval:PRED | net | prepare writes the live model store (files are never rewritten) | --to --variant --research --month
python -m gridfc_midnight.live [--prepare|--dry-run DIR] | midnight day-ahead issue (production timers 23:20 and 23:50) | gridfc_midnight.live:main | live/<D>.csv, live/series/ @gridfc_midnight.store:LIVE_DA; $GRIDFC_INTRADAY_R3_OUT/<D-1>/2350.csv; data/midnight/ @gridfc_midnight.store:DATA | $GRIDFC_MIDNIGHT_OUT/<D>.csv, weather/, weights/; data/midnight/ @gridfc_midnight.store:DATA | net git | DANGEROUS without --dry-run or --prepare: commits and pushes in the midnight worktree | --prepare --dry-run --target
python -m gridfc_midnight.run migrate|backtest|replay | midnight forecast: first fill of data/midnight, backtest, offline re-issue | gridfc_midnight.run:main | data/ @gridfc_midnight.store:PROD; live/<D>.csv, live/series/ @gridfc_midnight.store:LIVE_DA | data/midnight/ @gridfc_midnight.store:DATA | net | | --to
python -m tools.score_midnight [--rehearsal | --dir DIR] | score the midnight forecast against the 09:50 one and REE; prints only | tools.score_midnight:main | $GRIDFC_MIDNIGHT_OUT/; data/esios/snaps, data/esios/snaps_ext @gridfc.data:CACHE; esios_scale.csv @gridfc.esios:SCALE | | net git | | --rehearsal --dir
python -m tools.daily_report [--preflight] [--every N] | score every live forecast without an assistant and write the local page and the 7-day reviews; --preflight only checks the computer | tools.daily_report:main | live/ @gridfc.live:LIVE; $GRIDFC_MIDNIGHT_OUT/; data/esios/snaps @gridfc.esios:SNAPS; esios_scale.csv @gridfc.esios:SCALE; live/alerts.log @tools.ops.alert:ALERTS | $GRIDFC_REPORT_OUT/ | net git | | --every --preflight
python -m tools.web_data [--stdout] | data of aintonio.dev/demanda: today, tomorrow and the scores; commits datos.json to live/web | tools.web_data:main | live/ @gridfc.live:LIVE; $GRIDFC_MIDNIGHT_OUT/; $GRIDFC_REPORT_OUT/ | $GRIDFC_WEB_OUT/ | net git | | --stdout
python -m tools.cloud seed [PART]|run JOB|compare | the forecasts on a GitHub Actions runner (shadow: published only on live/cloud); also the ESIOS snapshots, the report and the web data; seed uploads the first state from the computer; compare: runner against computer | tools.cloud:main | data/ @tools.cloud:DATA; live/ @gridfc.live:LIVE | data/ @tools.cloud:DATA; $GRIDFC_CLOUD_WORK/ | net git | | --now
python -m gridfc.eval --model A,B | --protocol nested --from M --to M | walk-forward evaluation; TRAP: reuses data/preds/<model>/<month> whatever the code (use tools.replay) | gridfc.eval:main | data/ @gridfc.data:CACHE | data/preds @gridfc.eval:PRED; data/nested/ @gridfc.nested:OUT; data/test_runs.log @gridfc.eval:ROOT | net | | --protocol --from --to --pool --workers --model --test --fresh
python -m gridfc_intraday.backtest | refit the intraday coefficients | gridfc_intraday.backtest:main | data/nested/frame.parquet @gridfc.nested:OUT | intraday_coef.json @gridfc_intraday.backtest:COEF | net | DANGEROUS: rewrites intraday_coef.json, frozen by PREREG-intraday.md |
python research/intraday_rich_exp.py | rich intraday experiment | research/intraday_rich_exp.py | data/nested/frame.parquet @gridfc.nested:OUT | intraday_rich.json; data/rich_exp/ | net | DANGEROUS: rewrites intraday_rich.json, frozen by PREREG-intraday-rich.md |
python -m gridfc.report | redraw the committed backtest figures | gridfc.report:backtest | data/nested/ @gridfc.report:NESTED | results.png, ablation.png @gridfc.report:ROOT | | |
python -m gridfc.ablate [FROM TO] | feature ablations (hours when not cached) | gridfc.ablate:main | data/ @gridfc.data:CACHE | data/preds @gridfc.eval:PRED; data/nested/ablation.csv @gridfc.nested:OUT | net | |
python -m gridfc.wxcheck [model ...] | print which weather model run lags | gridfc.wxcheck:_get | | | net | |
python -m tools.ops.job MODULE [ARGS] | run gridfc.live or gridfc_midnight.live, also for the first of a month (REE has no data of a month that has not begun) | tools.ops.job:main | | | net git | DANGEROUS without --dry-run: it is the module it runs |
python -m tools.ops.live_run [--prepare] | production wrapper of gridfc.live: frozen and branch pre-flight, push recovery | tools.ops.live_run:main | tools/frozen.lock; data/ @gridfc.data:CACHE | live/ @gridfc.live:LIVE; data/ @gridfc.data:CACHE | net git | DANGEROUS: production; commits and pushes to main | --prepare
python -m tools.ops.reserve [--prepare] | the computer as a reserve: issue the 09:50 forecast only if GitHub has not | tools.ops.reserve:main | data/ @gridfc.data:CACHE | live/ @gridfc.live:LIVE; data/ @gridfc.data:CACHE | net git | DANGEROUS: production; commits and pushes to main | --prepare
python3 tools/ops/watch.py | fail if the published forecasts have stopped (GitHub runs it every two hours) | tools.ops.watch:main | | | net git | |
python3 -I tools/ops/alert.py UNIT [LOG] | failure alert: log line, notify-send, ~/.config/gridfc/on-failure hook | tools.ops.alert:main | | live/alerts.log @tools.ops.alert:ALERTS | | |
python -m tools.ops.esios_snap [--extra] | 15-minute ESIOS snapshot, plus the 09:45 vintage of series without history | tools.ops.esios_snap:main | | data/esios/snaps/ @gridfc.esios:SNAPS; data/esios/snaps_ext/ @tools.ops.esios_snap:EXT; data/esios/vintage_0945/ @tools.ops.esios_snap:V0945 | net | | --extra
python -m tools.ops.migrate_checkout --from OLD --to NEW | print the commands that move production to another checkout | tools.ops.migrate_checkout:main | | | | | --from --to
./install-cron.sh [--render DIR | --remove] | install the 09:25/09:50 issue and the ESIOS snaps; --render DIR only writes units | install-cron.sh | | ~/.config/systemd/user or crontab (DIR with --render) | | DANGEROUS without --render: replaces or removes production timers | --render --remove
./install-intraday.sh [--render DIR | --remove] | the retired core intraday timer: install refuses, --remove uninstalls; --render DIR only writes units | install-intraday.sh | | ~/.config/systemd/user (DIR with --render) | | DANGEROUS without --render: replaces or removes production timers | --render --remove
./install-intraday-rich.sh [--render DIR | --remove] | install the rich intraday timer; --render DIR only writes units | install-intraday-rich.sh | | ~/.config/systemd/user (DIR with --render) | | DANGEROUS without --render: replaces or removes production timers | --render --remove
./install-intraday-r3.sh [--render DIR | --remove] | install the round-3 intraday timers (issue, monthly refit); --render DIR only writes units | install-intraday-r3.sh | | ~/.config/systemd/user (DIR with --render) | | DANGEROUS without --render: replaces or removes production timers | --render --remove
./install-midnight.sh [--branch | --render DIR | --remove] | install the midnight timers (preparation, issue); --branch only creates live/midnight; --render DIR only writes units | install-midnight.sh | | ~/.config/systemd/user (DIR with --render) | | DANGEROUS without --render: replaces or removes production timers, creates and pushes live/midnight | --branch --render --remove
./install-report.sh [--render DIR | --remove] | install the report, the check of the computer and the hourly data of the public page; --render DIR only writes units | install-report.sh | | ~/.config/systemd/user (DIR with --render) | | DANGEROUS without --render: replaces or removes production timers, creates and pushes live/web | --render --remove
./install-reserve.sh [--render DIR | --remove] | GitHub issues the forecasts: stop the timers that publish and keep the computer as the reserve of the 09:50 one; --remove is the way back; --render DIR only writes units | install-reserve.sh | | ~/.config/systemd/user (DIR with --render) | | DANGEROUS without --render: replaces or removes production timers | --render --remove
make check | frozen gate, ruff and the hermetic tests (~7 s) | Makefile | tools/frozen.lock | | git | | check:
make check-full | check, then the tests that read data/ (minutes) | Makefile | tools/frozen.lock; data/ @gridfc.data:CACHE | data/ bundle caches @gridfc.data:CACHE | git | | check-full:
python -m tools.frozen [verify|all|update --prereg F|init] | check frozen files and the PREREG rules (default verify) | tools.frozen:main | tools/frozen.lock | tools/frozen.lock (update, init) | git | DANGEROUS with update or init: rewrites the freeze record | verify all update --prereg init
python -m tools.replay bootstrap [--from PATH] [--refresh] | private copy of the data/ cache | tools.replay:bootstrap | <main checkout>/data/ | data/{ree,ree_legacy,weather,preds} @gridfc.data:CACHE | git | | --from --refresh
python -m tools.replay issue DATE... | --all [--asof T] [--out F] [--force] | re-issue committed forecasts offline and compare | tools.replay:replay_issue | live/<D>.csv, live/weather/<D>.csv; data/ @gridfc.data:CACHE | --out F only (never live/); data/<source>/*_bundle.pkl @gridfc.data:CACHE | | | --all --asof --out --force
python -m tools.replay backtest [--models M,..] [--months YYYY-MM,..] [--full] | recompute months with the current code, compare with the baseline | tools.replay:recompute | data/ @gridfc.data:CACHE; tools/baselines/backtest.tsv | $TMPDIR copy of data/preds | | | --models --months --full --workers --threads
python -m tools.replay baseline | regenerate the backtest baseline from data/preds | tools.replay:baseline_scores | data/ @gridfc.data:CACHE | tools/baselines/backtest.tsv | git | |
"""


def _where(field: str) -> tuple[Where, ...]:
    items = (x.partition(" @") for x in field.split("; ") if x.strip())
    return tuple((pattern.strip(), anchor.strip() or None) for pattern, _, anchor in items)


def parse_map(table: str) -> tuple[Entry, ...]:
    entries = []
    for line in table.strip().splitlines():
        command, purpose, target, reads, writes, netgit, danger, flags = (f.strip() for f in line.rsplit("|", 7))
        ng, rw = netgit.split(), (_where(reads), _where(writes))
        entries.append(Entry(command, purpose, target, *rw, "net" in ng, "git" in ng, danger, tuple(flags.split())))
    return tuple(entries)


MAP = parse_map(MAP_TABLE)


def _resolve(target: str) -> Any:
    mod, _, attr = target.partition(":")
    obj: Any = importlib.import_module(mod)
    return getattr(obj, attr) if attr else obj


def validate_map(entries: Sequence[Entry] = MAP, root: Path = ROOT) -> list[str]:
    """Problems with the map: every target, flag and path pattern must still exist in the code / repo."""
    problems = []
    for e in entries:
        if ":" in e.target:
            try:
                src = inspect.getsource(sys.modules[_resolve(e.target).__module__])
            except (ImportError, AttributeError) as x:
                problems.append(f"{e.command}: {e.target} does not resolve ({x})")
                continue
        elif (root / e.target).is_file():
            src = (root / e.target).read_text()
        else:
            problems.append(f"{e.command}: {e.target} does not exist")
            continue
        problems += [f"{e.command}: flag {fl} not in {e.target}" for fl in e.flags if fl not in src]
        for pattern, anchor in e.reads + e.writes:
            first = pattern.split()[0].split(",")[0]
            if anchor is None:
                exempt = first.startswith(("data/", "<", "~", "$", "-"))
                if not exempt and not any(root.glob(first.replace("<D>", "*"))):
                    problems.append(f"{e.command}: {first} matches nothing in the repo")
                continue
            try:
                p = Path(_resolve(anchor))
            except (ImportError, AttributeError) as x:
                problems.append(f"{e.command}: anchor {anchor} does not resolve ({x})")
                continue
            rel = p.relative_to(root).as_posix() if p.is_relative_to(root) else None
            if rel is None or (rel != "." and not first.startswith(rel)):
                problems.append(f"{e.command}: {pattern!r} does not start with {anchor} = {p}")
    return problems


def format_map(entries: Sequence[Entry] = MAP) -> str:
    out = ["Entry points (prefix `uv run` for python -m).  Paths are relative to this checkout.", ""]
    for e in entries:
        out.append(f"{e.command}   [net {'yes' if e.net else 'no'}, git {'yes' if e.git else 'no'}]")
        if e.danger:
            out.append(f"    !! {e.danger}")
        rd, wr = ("; ".join(p for p, _ in w) or "-" for w in (e.reads, e.writes))
        out += [f"    {e.purpose}", f"    reads {rd}   writes {wr}"]
    out.append("\nSafe checks of a code change: `make check`, `tools.replay issue --all`, `tools.replay backtest`.")
    return "\n".join(out)


# ------------------------------------------------------------------ CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m tools.replay", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser(
        "bootstrap",
        help="copy the data/ cache from the main checkout (reflink, never a symlink)",
        description=f"Copy {', '.join(BOOTSTRAP_DIRS)} of a gridfc data/ into this checkout's data/ (cp "
        "--reflink=auto, mtimes kept). Default source: data/ of the first `git worktree list` entry; only read.",
    )
    b.add_argument("--from", dest="source", type=Path, help="source data/ directory")
    b.add_argument("--refresh", action="store_true", help="copy them again (the rest of data/ is kept)")
    i = sub.add_parser(
        "issue",
        help="re-issue committed forecasts offline and compare",
        description="Re-issue live/DATE.csv offline with the current code and compare gridfc_mw / openstef_mw "
        f"and the metadata. Tolerance: {TOLERANCE_TEXT}. The cache is first checked against what the live run "
        "saw (newest demand hour, REE month file time, live/weather/DATE.csv); if it lacks them: exit 2, never "
        "'differs'. Exit 0 match, 1 differs, 2 could not run. About 2 minutes per date (every model refitted).",
    )
    i.add_argument("dates", nargs="*", type=dt.date.fromisoformat, metavar="DATE")
    i.add_argument("--all", action="store_true", help="every committed live/YYYY-MM-DD.csv")
    asof_help = f"as-of time (ISO, local if no offset; default: data_asof); {', '.join(ASOF_KEYS)} not compared then"
    i.add_argument("--asof", help=asof_help)
    i.add_argument("--out", help="write the replayed CSV here (a directory with several dates; never live/)")
    i.add_argument("--force", action="store_true", help="forecast even if the inputs check fails (exit stays 2)")
    t = sub.add_parser(
        "backtest",
        help="recompute backtest months with the current code and compare with the baseline",
        description="Fit and forecast the months from scratch in a temporary copy of data/preds, then compare "
        f"monthly MAE, mean forecast and row counts with {BASELINE_FILE.relative_to(ROOT)} (tolerance "
        f"{BACKTEST_TOL_MW} MW). Selecting every POOL member also recomputes their nested blend. Default: POOL "
        f"on {','.join(DEFAULT_MONTHS)}, about 100 s on 12 cores; each month adds 3 fits. --full: ~240 fits, "
        "1-2 hours; only on an idle machine.",
    )
    t.add_argument("--models", help="comma separated registry names (default gridfc.zoo.POOL)")
    t.add_argument("--months", help=f"comma separated YYYY-MM (default {','.join(DEFAULT_MONTHS)})")
    t.add_argument("--full", action="store_true", help="every baseline month of these models (hours)")
    t.add_argument("--workers", type=int, help="processes (default: one per model-month, up to cores / threads)")
    t.add_argument("--threads", type=int, default=BACKTEST_THREADS, help="BLAS / LightGBM threads per process")
    sub.add_parser(
        "baseline",
        help=f"regenerate {BASELINE_FILE.relative_to(ROOT)} from data/preds",
        description="Score every cached month of POOL, its base models, the OpenSTEF rival and the nested blend "
        "(nothing refitted). Only when a change of forecasts is intended; commit the diff with it.",
    )
    sub.add_parser("map", help="entry points: purpose, reads, writes, network, git, DANGEROUS")
    return ap


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "map":
        print(format_map())
        return OK
    try:
        if a.cmd == "bootstrap":
            return bootstrap(root, a.source or default_source(root), a.refresh)
        return {"issue": cmd_issue, "backtest": cmd_backtest, "baseline": cmd_baseline}[a.cmd](a, root)
    except CannotRun as e:
        print(e.report(f"{a.cmd} "))
        return CANNOT


if __name__ == "__main__":
    sys.exit(main())
