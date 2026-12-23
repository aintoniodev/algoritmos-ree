"""Score the midnight forecast (PREREG-medianoche.md).  Prints, writes nothing.

    uv run python -m tools.score_midnight                 the counted days, and the verdict once there are 30
    uv run python -m tools.score_midnight --rehearsal     every issue so far, without verdict
    uv run python -m tools.score_midnight --dir DIR       issues of a dry run (always a rehearsal)

Primary: MID against the 09:50 forecast on the same days, one-sided paired t test on the daily MAE.  Everything else is
secondary.  A day counts if its file was committed before 00:00 and all its hours are measured; the first 30 decide.

REE just before midnight: 460 and 2563 from our own ESIOS snapshot of D-1 23:52 (data/esios/).  They are scored as
gridfc.live scores 1775 at 09:50: relative error against ESIOS's own measured demand (1293), put back in MW on the
apidatos scale, times the factor of esios_scale.csv for that local hour, which was fixed before the count."""

from __future__ import annotations

import argparse
import datetime as dt
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from gridfc import esios
from gridfc.data import TZ
from gridfc_midnight import cut, layers, live
from tools.score_intraday import fetch, hourly_real

ALPHA = 0.05
FORECASTS = {"MID": "mid_mw", "MIDREE": "midree_mw", "SIMPLE": "simple_mw", "K2 de las 09:50": "k2_0950_mw"}
PAIRS = (("MID", "K2 de las 09:50"), ("MIDREE", "MID"), ("MID", "SIMPLE"))  # the first one is the rule
REE = {460: "REE 460 (23:52)", 2563: "REE 2563 (23:52)"}
RESERVED_UNTIL = pd.Timestamp("2026-12-23", tz=TZ)  # before this day, ISO weeks with number % 4 == 0 are not scored
SNAP_FROM = "23:30"


# ------------------------------------------------------------------ issues
def read_issue(f: Path) -> tuple[pd.DataFrame, dict]:
    head = dict(x[2:].split(": ", 1) for x in f.read_text().splitlines() if x.startswith("# ") and ": " in x)
    d = pd.read_csv(f, comment="#", index_col="time_utc")
    d.index = pd.to_datetime(d.index, utc=True)
    return d, head


def committed_at(f: Path) -> pd.Timestamp | None:
    """Time of the commit that added the file."""
    r = subprocess.run(
        ["git", "-C", str(f.parent), "log", "--diff-filter=A", "--format=%cI", "--", f.name],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = r.stdout.split()
    return pd.Timestamp(lines[-1]).tz_convert("UTC") if lines else None


def load(folder: Path, dry=False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(hourly forecasts, one row per day: when it was issued, on time or not, what was published, notes)."""
    parts, days = [], []
    for f in sorted(folder.glob("20??-??-??.csv")):
        d, head = read_issue(f)
        at = pd.Timestamp(head["issued_at"]).tz_convert("UTC") if dry else committed_at(f)
        on_time = at is not None and at < cut.deadline(f.stem)
        days.append(
            {"day": f.stem, "at": at, "on_time": on_time, "published": head["published"], "notes": head["notes"]}
        )
        parts.append(d.assign(day=f.stem))
    if not parts:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(parts), pd.DataFrame(days).set_index("day")


# ------------------------------------------------------------------ REE before midnight
def snapshot(ind: int, target, root: Path | None = None) -> pd.Series | None:
    """`ind` for the hours of `target` in the last snapshot taken between 23:30 and 00:00 of the eve; None without one."""
    root = root or esios.SNAPS.parent
    folder, end = (root / "snaps", ".csv") if ind in esios.SNAP_INDS else (root / "snaps_ext", ".csv.gz")
    first = f"{cut.eve(target)}T{SNAP_FROM.replace(':', '')}"
    files = [f for f in folder.glob(f"{cut.eve(target)}T*{end}") if f.name[: len(first)] >= first]
    if not files:
        return None
    d = pd.read_csv(max(files), comment="#")
    d = d[d["indicator"].astype(str) == str(ind)]
    if "geo" in d and d["geo"].nunique() > 1:
        d = d[d["geo"] == "Península"]
    s = pd.Series(d["mw" if "mw" in d else "value"].astype(float).values, index=pd.to_datetime(d["time_utc"], utc=True))
    s = s.groupby(s.index.floor("1h")).mean()
    s = s[(s.index >= cut.at(target, "00:00")) & (s.index < cut.day_end(target))]
    return s if len(s) else None


def ree_errors(days, y: pd.Series, real_esios: pd.Series, root: Path | None = None) -> pd.DataFrame:
    """Absolute errors in MW of the apidatos scale, hourly; a column is missing if no day has a snapshot."""
    k = pd.read_csv(esios.SCALE, index_col="local_hour")["factor"]
    out = {}
    for ind, name in REE.items():
        parts = [s for d in days if (s := snapshot(ind, d, root)) is not None]
        if not parts:
            continue
        p = pd.concat(parts)
        r = real_esios.reindex(p.index)
        hour = pd.Series(p.index.tz_convert(TZ).hour, index=p.index)
        out[name] = ((p - r).abs() / r * y.reindex(p.index) * hour.map(k)).dropna()
    return pd.DataFrame(out)


# ------------------------------------------------------------------ report
def daily(ae: pd.DataFrame) -> pd.DataFrame:
    """Daily MAE of the days with every hour, per column."""
    days = pd.Index(ae.index.tz_convert(TZ).strftime("%Y-%m-%d"), name="day")
    n = pd.Series({d: (cut.day_end(d) - cut.at(d, "00:00")) // pd.Timedelta(hours=1) for d in days.unique()})
    g = ae.groupby(days)
    return g.mean().where(g.count().eq(n, axis=0))


def reserved(day: str) -> bool:
    t = pd.Timestamp(day, tz=TZ) + pd.Timedelta(hours=12)
    return t < RESERVED_UNTIL and bool(layers.left_out(pd.DatetimeIndex([t]))[0])


def compare(a: pd.Series, b: pd.Series) -> dict:
    """b - a per day (positive = a is better): mean, 95 % interval, one-sided p of the paired t test."""
    x = (b - a).dropna().to_numpy()
    n = len(x)
    if n < 2:
        return {"n": n, "gain": float(x.mean()) if n else np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan}
    se = x.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(0.975, n - 1) * se
    p = float(stats.t.sf(x.mean() / se, n - 1)) if se > 0 else float(x.mean() <= 0)
    return {"n": n, "gain": float(x.mean()), "lo": x.mean() - half, "hi": x.mean() + half, "p": p}


def verdict(c: dict) -> str:
    if c["gain"] <= 0:
        return "pierde"
    return "gana" if c["p"] < ALPHA else "no concluyente"


def report(D: pd.DataFrame, days: pd.DataFrame, rehearsal: bool, now: pd.Timestamp) -> str:
    """D: daily MAE per forecast; days: `load`'s second frame."""
    full = [d for d in days.index[days["on_time"]] if d in D.index and pd.notna(D.loc[d, "MID"])]
    kept = full if rehearsal else full[: live.MIN_DAYS]
    final = len(kept) >= live.MIN_DAYS and not rehearsal
    out = [f"# gridfc medianoche: puntuación a {now:%Y-%m-%d %H:%M}" + (" (ENSAYO)" if rehearsal else ""), ""]
    late = [d for d in days.index if not days.loc[d, "on_time"]]
    out.append(f"Días a tiempo y medidos: {len(kept)}. Tarde: {', '.join(late) or 'ninguno'}.")
    if not rehearsal and len(days):
        span = pd.date_range(live.MIDNIGHT_START, days.index.max()).strftime("%Y-%m-%d")
        out.append(
            f"Sin emisión desde {live.MIDNIGHT_START}: {', '.join(sorted(set(span) - set(days.index))) or 'ninguno'}."
        )
    hidden = [d for d in days.index if reserved(d)]
    if hidden:
        out.append(f"Sin puntuar por caer en semanas reservadas: {', '.join(hidden)}.")
    cols = [c for c in [*FORECASTS, *REE.values()] if c in D]
    row = lambda name, s: f"| {name} | " + " | ".join("—" if pd.isna(v) else f"{v:.1f}" for v in s) + " |"  # noqa: E731
    out += ["", "MAE diario, MW", "", f"| día | {' | '.join(cols)} |", "|---" * (len(cols) + 1) + "|"]
    out += [row(d, D.loc[d, cols]) for d in kept]
    if kept:
        out.append(row("**media**", D.loc[kept, cols].mean()))
    out += [row(f"{d} (tarde)", D.loc[d, cols]) for d in late if d in D.index]
    out += ["", "| comparación | días | mejora (MW) | IC 95 % | p (una cola) | regla |", "|---|---|---|---|---|---|"]
    for i, (a, b) in enumerate([*PAIRS, *(("MID", c) for c in REE.values() if c in D)]):
        c = compare(D.loc[kept, a], D.loc[kept, b])
        rule = "secundaria" if i else (f"**{verdict(c)}**" if final else "pendiente")
        out.append(
            f"| {a} frente a {b} | {c['n']} | {c['gain']:+.1f} | [{c['lo']:+.1f}, {c['hi']:+.1f}] | {c['p']:.3f} | {rule} |"
        )
    simple = [d for d in kept if days.loc[d, "published"] != "MID"]
    out += ["", f"Días en que mid_mw fue SIMPLE por falta de un miembro: {', '.join(simple) or 'ninguno'}."]
    if rehearsal:
        out += ["", "**Ensayo**: no cuenta para la prueba."]
    elif not final:
        out += ["", f"**Sin veredicto**: faltan {live.MIN_DAYS - len(kept)} días de {live.MIN_DAYS}."]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rehearsal", action="store_true", help="every issue so far, counted or not")
    ap.add_argument("--dir", type=Path, help="folder of a dry run")
    a = ap.parse_args(argv)
    rehearsal, now = a.rehearsal or a.dir is not None, pd.Timestamp.now(TZ)
    F, days = load(a.dir or live.OUT, dry=a.dir is not None)
    if len(days) and not rehearsal:
        days = days[days.index >= live.MIDNIGHT_START]
    if not len(days):
        print(f"no midnight issues to score yet (the count starts on {live.MIDNIGHT_START})")
        return
    scored = [d for d in days.index if not reserved(d) and cut.at(d, "00:00") < now]
    D = pd.DataFrame(columns=list(FORECASTS), dtype=float)
    if scored:
        first, last = (dt.date.fromisoformat(d) for d in (scored[0], scored[-1]))
        y = hourly_real(fetch(first, min(last, now.date())))
        F = F[F["day"].isin(scored)]
        y = y.reindex(F.index)
        ae = pd.DataFrame({name: (F[c] - y).abs() for name, c in FORECASTS.items()})
        try:
            real = esios.hourly(esios.fetch(1293, first, last))
            ae = ae.join(ree_errors(scored, y, real))
        except RuntimeError as e:
            print(f"REE's forecasts not scored: {e}")
        D = daily(ae)
    print(report(D, days, rehearsal, now))


if __name__ == "__main__":
    main()
