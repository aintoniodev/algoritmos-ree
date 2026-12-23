"""Score the intraday tests that PREREG-4.md leaves open.  Prints, writes nothing.

    uv run python -m tools.score_intraday rich               rich vs REE's Prevista at issue time
    uv run python -m tools.score_intraday r3                 round 3 vs rich, and vs REE
    uv run python -m tools.score_intraday r3 --rehearsal     every on-time issue so far, without verdict

The scorers in gridfc_intraday/ are frozen (editing them restarts the rich and r3 counts) and cannot do this:
- `live --model rich --score` pairs rich with core, which PREREG-4 retired before the first counted issue.  PREREG-4
  declares rich vs core "sin datos" and keeps the comparison with REE.
- both download the whole period in one request, and apidatos rejects the 31 days that 30 days of issues need.

Metric, on-time test, period and rule are the preregistered ones (PREREG-intraday-rich.md, PREREG-4.md): lower MAE and
Diebold-Mariano p < 0.05, on the horizons listed in each `Rival`.  The other horizons are informative.
"""

from __future__ import annotations

import argparse
import datetime as dt
from dataclasses import dataclass

import pandas as pd

from gridfc.stats import diebold_mariano
from gridfc_intraday import live, live_r3

MIN_DM_DAYS = 14  # as in gridfc_intraday.live
CHUNK_DAYS = 14  # apidatos rejects requests of 744 hours or more
KEY = ["tau", "h"]


@dataclass(frozen=True)
class Rival:
    name: str
    column: str
    rule_h: tuple[int, ...]


@dataclass(frozen=True)
class Test:
    title: str
    start: pd.Timestamp
    rivals: tuple[Rival, ...]
    note: str = ""

    @property
    def end(self) -> pd.Timestamp:
        """First instant after the 30 preregistered days."""
        return self.start + pd.DateOffset(days=live.MIN_DAYS)


REE = Rival("REE Prevista al emitir", "ree_prevista_at_issue_mw", (1, 2))
TESTS = {
    "rich": Test("rich", live.RICH_START, (REE,), "Rich frente a core: sin datos (PREREG-4.md)."),
    "r3": Test("r3", live_r3.R3_START, (Rival("rich", "rich_mw", (1, 2, 3, 4, 5, 6)), REE)),
}


def on_time(issues: pd.DataFrame) -> pd.DataFrame:
    if issues.empty:
        return issues
    return issues[issues["on_time"]].assign(tau=lambda d: pd.to_datetime(d["tau"], utc=True))


def load(model: str) -> pd.DataFrame:
    """On-time issues of `model`; those of r3 only where rich also issued on time."""
    rich = on_time(live.read_issues(live.RICH_OUT))
    if model == "rich" or rich.empty:
        return rich
    r3 = on_time(live.read_issues(live_r3.R3_OUT))
    return r3 if r3.empty else r3.merge(rich[[*KEY, "intradia_mw"]].rename(columns={"intradia_mw": "rich_mw"}), on=KEY)


def in_period(d: pd.DataFrame, test: Test) -> pd.DataFrame:
    return d if d.empty else d[(d["tau"] >= test.start) & (d["tau"] < test.end)]


def fetch(first: dt.date, last: dt.date) -> pd.DataFrame:
    """live.fetch_5min for any span, in chunks the API accepts."""
    starts = range(0, (last - first).days + 1, CHUNK_DAYS)
    spans = [(a := first + dt.timedelta(days=k), min(a + dt.timedelta(days=CHUNK_DAYS - 1), last)) for k in starts]
    return pd.concat([live.fetch_5min(a, b) for a, b in spans])


def hourly_real(r5: pd.DataFrame) -> pd.Series:
    """Hourly mean of the 5-minute Real, only for hours with their 12 samples."""
    g = r5["Real"].groupby(r5.index.floor("1h"))
    return g.mean().where(g.count() == 12)


def verdict(model: float, rival: float, p: float) -> str:
    if model >= rival:
        return "pierde"
    return "gana" if p < 0.05 else "no concluyente"


def report(test: Test, d: pd.DataFrame, real: pd.Series, now: pd.Timestamp, rehearsal: bool = False) -> str:
    """Markdown report of the issues `d` against the hourly demand `real`."""
    d = d.assign(y=d["target_utc"].map(real)).dropna(subset=["y", "intradia_mw", *(r.column for r in test.rivals)])
    head = f"# gridfc intradía {test.title}: puntuación a {now:%Y-%m-%d %H:%M}" + (" (ENSAYO)" if rehearsal else "")
    if d.empty:
        return f"{head}\n\nNinguna emisión tiene dato real todavía."
    days = d["tau"].dt.tz_convert(live.TZ).dt.date.nunique()
    final = days >= live.MIN_DAYS and not rehearsal
    cols = [r.name for r in test.rivals] + [f"frente a {r.name}: DM (p), regla" for r in test.rivals]
    lines = [head, "", f"Emisiones a tiempo y con dato real: {d['tau'].nunique()} en {days} días."]
    lines += [test.note] if test.note else []
    lines += ["", f"| h | horas | {test.title} | {' | '.join(cols)} |", "|---" * (3 + len(cols)) + "|"]
    for h, x in d.groupby("h"):
        ae = {
            c: (x[c] - x["y"]).abs().set_axis(x["target_utc"])
            for c in ["intradia_mw", *(r.column for r in test.rivals)]
        }
        model = ae["intradia_mw"]
        cells = []
        for r in test.rivals:
            dm = diebold_mariano(model, ae[r.column]) if days >= MIN_DM_DAYS else None
            rule = "informativo"
            if h in r.rule_h:
                rule = verdict(model.mean(), ae[r.column].mean(), dm["p"]) if dm and final else "pendiente"
            cells.append((f"{dm['dm']:+.2f} ({dm['p']:.3g}), " if dm else "") + rule)
        maes = [f"{ae[r.column].mean():.1f}" for r in test.rivals]
        lines.append(f"| {h} | {len(x)} | {model.mean():.1f} | {' | '.join(maes + cells)} |")
    if rehearsal:
        lines += ["", "**Ensayo**: no cuenta para la prueba."]
    elif not final:
        lines += ["", f"**Sin veredicto**: faltan {live.MIN_DAYS - days} días de {live.MIN_DAYS}."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=TESTS)
    ap.add_argument("--rehearsal", action="store_true", help="every on-time issue, inside the period or not")
    a = ap.parse_args(argv)
    test = TESTS[a.model]
    d = load(a.model)
    if not a.rehearsal:
        d = in_period(d, test)
    if d.empty:
        print(f"no counted {a.model} issues yet (the count starts on {test.start:%Y-%m-%d})")
        return
    first, last = (t.tz_convert(live.TZ).date() for t in (d["target_utc"].min(), d["target_utc"].max()))
    print(report(test, d, hourly_real(fetch(first, last)), pd.Timestamp.now(live.TZ), a.rehearsal))


if __name__ == "__main__":
    main()
