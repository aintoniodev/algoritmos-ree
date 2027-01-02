"""Daily report of the live forecasts, written by this computer alone: no assistant, no account, no commit.

    uv run python -m tools.daily_report                 score everything and write the page
    uv run python -m tools.daily_report --every 7       days between reviews (default 7)
    uv run python -m tools.daily_report --preflight     only check that the next issue can run; notifies if it may not

Writes under $GRIDFC_REPORT_OUT (default ~/.local/share/gridfc/report), never under live/ or data/:
  latest.html, AAAA-MM-DD.html   the page
  summary.json                   the scores, for the public page (tools.web_data)
  review-<product>-<N>.html      a copy of the page the first time a product reaches N = 7, 14, 21... days

A review is not the preregistered verdict, which stays at 30 days (PREREG.md, PREREG-medianoche.md).  It asks something
that few days can answer: whether the live system behaves as its backtest did.  For the same number of days, with the
limits below fixed on 2026-12-27:
  mal       more than one issue in ten late or missing, or an error only 1 window in 20 of the backtest exceeded
  vigilar   it does not beat its rival so far
  bien      otherwise
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd

from gridfc import esios
from gridfc import live as day_ahead
from gridfc.data import TZ
from gridfc_intraday import live as intraday
from tools import demand_band, lead_time, versus
from tools import score_intraday as si
from tools import score_midnight as sm
from tools.ops import alert

OUT = Path(os.environ.get("GRIDFC_REPORT_OUT", Path.home() / ".local/share/gridfc/report"))
EVERY = 7
MIN_ON_TIME = 0.9
MIN_FREE_GB = 10.0
MIN_RAM_GB = 3.0
MAX_LOAD = 4.0  # load average per core
# The 24 December forecast was issued 84 s late; the owner decided before knowing the result to count it apart.
APART = "2026-12-24"
APART_LATE_S = 84
# Backtest, 2021-04 to 2026-11, visible weeks: 95th percentile of the MAE over 7, 14 and 21 consecutive days.
LIMITS = {
    "vispera": {7: 517.0, 14: 472.0, 21: 452.0},
    "medianoche": {7: 417.0, 14: 383.0, 21: 374.0},
}
# How often the product beat its rival over that many days in the same backtest.
WINS = {"vispera": {7: 0.79, 14: 0.86, 21: 0.85}, "medianoche": {7: 0.87, 14: 0.94, 21: 0.93}}

# What each forecast is to the reader.  A trial only becomes the official one by the rule of its own PREREG file.
OFFICIAL, TRIAL = "oficial", "a prueba"
ROLES = {"vispera": OFFICIAL, "rich": OFFICIAL, "medianoche": TRIAL, "r3": TRIAL}
RULE_DAYS = 30  # no PREREG gives a verdict with fewer


@dataclass
class Product:
    key: str
    title: str
    rival: str
    days: pd.DataFrame  # daily MAE per forecast: "gridfc", the rival and others; index AAAA-MM-DD
    issued: int = 0
    on_time: int = 0
    notes: list[str] = field(default_factory=list)
    late: pd.DataFrame = field(default_factory=pd.DataFrame)  # days issued late: listed, never in a mean or a count
    pairs: dict[str, pd.DataFrame] = field(default_factory=dict)  # rival: daily MAE of both on the hours both have
    counted: int = 0  # days of the preregistered count
    hours: dict[int, int] = field(default_factory=dict)  # hours compared at each horizon
    peak: list[dict] = field(default_factory=list)
    band: dict | None = None
    apart: dict | None = None  # the day scored apart: when, how late, and the note that explains it


# ------------------------------------------------------------------ the review
def limit(key: str, n: int) -> float | None:
    """The largest error still normal over `n` days; None below a week or without a backtest limit."""
    steps = [k for k in LIMITS.get(key, {}) if k <= n]
    return LIMITS[key][max(steps)] if steps else None


def state(p: Product, every: int = EVERY) -> tuple[str, str]:
    """(bien | vigilar | mal | pronto, why)."""
    d = p.days.dropna(subset=["gridfc"]) if len(p.days) else p.days
    share = p.on_time / p.issued if p.issued else 0.0
    if len(d) < every:
        return "pronto", f"{len(d)} de {every} días para la primera revisión"
    if share < MIN_ON_TIME:
        return "mal", f"solo {p.on_time} de {p.issued} previsiones a tiempo"
    mae, top = d["gridfc"].mean(), limit(p.key, len(d))
    if top is not None and mae > top:
        return "mal", f"error de {mae:.0f} MW; lo normal en {len(d)} días es menos de {top:.0f}"
    both = d.dropna(subset=[p.rival]) if p.rival in d else d.iloc[:0]
    if both.empty:
        return "vigilar", f"sin datos de {p.rival} para comparar"
    gain = (both[p.rival] - both["gridfc"]).mean()
    if gain <= 0:
        return "vigilar", f"va {-gain:.0f} MW peor que {p.rival}"
    return "bien", f"{gain:.0f} MW mejor que {p.rival} y dentro de lo normal"


def due(n: int, every: int) -> int | None:
    """The review that `n` measured days have reached."""
    return n // every * every or None


# ------------------------------------------------------------------ scores
MONTHS = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()


def spanish(day) -> str:
    t = pd.Timestamp(day)
    return f"{t.day} de {MONTHS[t.month - 1]}"


def whole_days(ae: pd.DataFrame) -> pd.DataFrame:
    return sm.daily(ae).dropna(how="all")


def peaks(real: pd.Series, ours: pd.Series, ree: pd.Series, days) -> list[dict]:
    """Size and local hour of the highest hour of each day: measured, ours and REE's.  Only days with all the hours."""
    d = pd.DataFrame({"real": real, "ours": ours, "ree": ree})
    out = []
    for day, x in d.groupby(d.index.tz_convert(TZ).strftime("%Y-%m-%d")):
        if day not in days or x.isna().any(axis=None):
            continue
        row = {"day": day}
        for k in x:
            row |= {k: round(float(x[k].max())), f"{k}_hour": f"{x[k].idxmax().tz_convert(TZ):%H:%M}"}
        out.append(row)
    return out


def band_score(real: pd.Series, forecast: pd.Series, days, table: dict) -> dict:
    """The 80% band on the counted days since it was fixed: share of hours inside and mean width."""
    day = pd.Series(forecast.index.tz_convert(TZ).strftime("%Y-%m-%d"), index=forecast.index)
    keep = day.isin([d for d in days if d >= table["from"]]) & real.notna()
    b, y = demand_band.band(forecast[keep], table), real[keep]
    n = len(y)
    return {
        **{k: table[k] for k in ("promised", "from", "tests")},
        "days": int(day[keep].nunique()),
        "hours": n,
        "hit": round(float(((y >= b["lo"]) & (y <= b["hi"])).mean()), 3) if n else None,
        "width": round(float((b["hi"] - b["lo"]).mean())) if n else None,
    }


def ree_day_ahead(y: pd.Series) -> pd.Series:
    """REE's forecast of the day before (ESIOS 1775) for the hours of `y`, its error moved to the scale of `y`."""
    days = [dt.date.fromisoformat(d) for d in y.index.tz_convert(TZ).strftime("%Y-%m-%d").unique()]
    d1, _ = day_ahead.ree_d1_before(days)
    real = esios.hourly(esios.fetch(1293, min(days), max(days))).reindex(y.index)
    k = pd.read_csv(esios.SCALE, index_col="local_hour")["factor"]
    hour = pd.Series(y.index.tz_convert(TZ).hour, index=y.index)
    return y + (d1.reindex(y.index) - real) / real * y * hour.map(k)


def score_day_ahead(now: pd.Timestamp) -> Product:
    fc = day_ahead.read_issued()
    fc["day"] = fc.index.tz_convert(TZ).strftime("%Y-%m-%d")
    fc = fc[(fc["day"] >= day_ahead.COUNT_FROM) & (fc["day"] <= f"{now:%Y-%m-%d}")]
    p = Product("vispera", "Previsión de las 09:50", "REE D+1", pd.DataFrame())
    if fc.empty:
        return p
    ok = ~(fc["late"] | fc["commit_late"])
    g = ok.groupby(fc["day"]).all()
    expected = pd.date_range(day_ahead.COUNT_FROM, f"{now:%Y-%m-%d}").strftime("%Y-%m-%d")
    p.issued, p.on_time = len(expected), int(g.sum())
    first, last = (dt.date.fromisoformat(d) for d in (fc["day"].min(), fc["day"].max()))
    y = si.hourly_real(si.fetch(first, last)).reindex(fc.index)
    ae = pd.DataFrame({"gridfc": (fc["gridfc_mw"] - y).abs(), "OpenSTEF": (fc["openstef_mw"] - y).abs()})
    old = []
    for d in fc["day"].unique():
        f = day_ahead.LIVE / "series" / f"{d}.csv"
        if f.exists():
            s = pd.read_csv(f, comment="#", index_col="time_utc")
            old.append(s.set_axis(pd.to_datetime(s.index, utc=True)).get("prereg5_mw"))
    if any(s is not None for s in old):
        ae["modelo anterior"] = (pd.concat([s for s in old if s is not None]).reindex(fc.index) - y).abs()
    ree = pd.Series(float("nan"), index=fc.index)
    try:
        ree = ree_day_ahead(y)
        ae["REE D+1"] = (ree - y).abs()
    except RuntimeError as e:
        p.notes.append(f"REE no se pudo comparar hoy: {e}")
    D = whole_days(ae)
    apart = [d for d in D.index if d in g.index and not g[d]]
    kept = [d for d in D.index if d not in apart or d == APART]
    p.days = D.loc[kept]
    whole = p.days.dropna(subset=["gridfc"]).index
    p.counted = len(whole.drop(APART, errors="ignore"))
    p.peak = peaks(y, fc["gridfc_mw"], ree, whole)
    p.band = band_score(y, fc["gridfc_mw"], whole, demand_band.load())
    if APART in p.days.index:
        rest = p.days.drop(index=APART)["gridfc"]
        text = f"{rest.mean():.0f} MW ({len(rest)} días)" if len(rest) > 1 else "aún muy pocos días"
        note = (
            f"Incluye el {spanish(APART)}, emitido {APART_LATE_S} s tarde. Sin él, que es la cuenta publicada: {text}."
        )
        p.notes.append(note)
        p.apart = {"day": APART, "late_s": APART_LATE_S, "note": note}
    late = [d for d in apart if d != APART]
    if late:
        p.late = D.loc[late]
        p.notes.append(f"Fuera de la cuenta por emitirse tarde: {', '.join(map(spanish, late))}.")
    return p


def score_midnight(now: pd.Timestamp) -> Product:
    p = Product("medianoche", "Previsión de medianoche", "la de las 09:50", pd.DataFrame())
    F, days = sm.load(sm.live.OUT)
    if not len(days):
        return p
    today = f"{now:%Y-%m-%d}"
    days = days[days.index <= today]
    expected = pd.date_range(days.index.min(), today) if len(days) else []
    p.issued, p.on_time = len(expected), int(days["on_time"].sum())
    F = F[F["day"].isin(days.index[days["on_time"]])]
    if F.empty:
        return p
    first, last = (dt.date.fromisoformat(d) for d in (F["day"].min(), F["day"].max()))
    y = si.hourly_real(si.fetch(first, last)).reindex(F.index)
    p.days = whole_days(
        pd.DataFrame({"gridfc": (F["mid_mw"] - y).abs(), "la de las 09:50": (F["k2_0950_mw"] - y).abs()})
    )
    start = str(sm.live.MIDNIGHT_START)[:10]
    p.counted = int((p.days.index >= start).sum())
    if (p.days.index < start).any():
        p.notes.append(f"Incluye días de ensayo: la cuenta publicada empieza el {spanish(start)}.")
    return p


def score_intraday(model: str) -> tuple[Product, pd.DataFrame]:
    """The product by day at 1 hour ahead, and its error at each horizon."""
    rival = si.TESTS[model].rivals[0]
    title = {"rich": "Intradía rich, a 1 hora", "r3": "Intradía r3, a 1 hora"}[model]
    p = Product(model, title, {"rich": "REE", "r3": "rich"}[model], pd.DataFrame())
    d = si.load(model)
    if model == "rich":
        d = si.in_period(d, si.TESTS[model])
    if d.empty:
        return p, pd.DataFrame()
    first, last = (t.tz_convert(TZ).date() for t in (d["target_utc"].min(), d["target_utc"].max()))
    d = d.assign(y=d["target_utc"].map(si.hourly_real(si.fetch(first, last))))
    d = d.dropna(subset=["y", "intradia_mw"])  # REE stopped publishing its Prevista on 2026-12-25: ours still counts
    ae = pd.DataFrame(
        {
            "h": d["h"],
            "day": d["tau"].dt.tz_convert(TZ).dt.strftime("%Y-%m-%d"),
            "gridfc": (d["intradia_mw"] - d["y"]).abs(),
            p.rival: (d[rival.column] - d["y"]).abs(),
        }
    )
    p.days = ae[ae["h"] == 1].groupby("day")[["gridfc", p.rival]].mean()
    raw = intraday.read_issues(si.live_r3.R3_OUT if model == "r3" else si.live.RICH_OUT)
    if model == "rich":
        raw = raw[pd.to_datetime(raw["tau"], utc=True) >= si.TESTS[model].start]
    p.issued, p.on_time = raw["tau"].nunique(), raw[raw["on_time"]]["tau"].nunique()
    if model == "r3":
        p.notes.append(f"Incluye días de ensayo: la cuenta publicada empieza el {spanish(si.live_r3.R3_START)}.")
    closed = p.days.index[p.days.index < f"{pd.Timestamp.now(TZ):%Y-%m-%d}"]
    p.counted = int((closed >= str(si.TESTS[model].start)[:10]).sum())
    both = ae.dropna(subset=[p.rival])
    p.pairs = {p.rival: both[both["h"] == 1].groupby("day")[["gridfc", p.rival]].mean()}
    p.hours = {int(h): int(n) for h, n in both.groupby("h").size().items()}
    lost = p.days[p.rival].isna().sum()
    if lost:
        p.notes.append(f"{p.rival} no ha publicado su previsión en {lost} de estos días: esos no se comparan.")
    return p, both.groupby("h")[["gridfc", p.rival]].mean()


# ------------------------------------------------------------------ the computer
def machine(root: Path = day_ahead.ROOT) -> list[str]:
    """What could stop the next issue."""
    out = []
    for d in {root, Path.home()}:
        free = shutil.disk_usage(d).free / 1e9
        if free < MIN_FREE_GB:
            out.append(f"Quedan {free:.0f} GB libres en el disco de {d}.")
    ram = {k: int(v.split()[0]) for k, v in (x.split(":", 1) for x in Path("/proc/meminfo").read_text().splitlines())}
    if ram["MemAvailable"] / 1e6 < MIN_RAM_GB:
        out.append(f"Quedan {ram['MemAvailable'] / 1e6:.1f} GB de memoria libre.")
    load = os.getloadavg()[1] / (os.cpu_count() or 1)
    if load > MAX_LOAD:
        out.append(f"El ordenador está saturado ({load:.0f} procesos esperando por cada núcleo): puede emitir tarde.")
    return out


def todays_issues(now: pd.Timestamp) -> list[str]:
    """Problems with the issues that should already be there."""
    out = []
    if now.hour >= 10:
        target = f"{now + pd.Timedelta(days=1):%Y-%m-%d}"
        f = day_ahead.LIVE / f"{target}.csv"
        at = day_ahead._commit_time(f) if f.exists() else None
        if at is None:
            out.append(f"Falta la previsión de las 09:50 para el {target}.")
        elif at.tz_convert(TZ) >= now.normalize() + pd.Timedelta(hours=10):
            out.append(f"La previsión de las 09:50 salió tarde, a las {at.tz_convert(TZ):%H:%M}.")
    f = sm.live.OUT / f"{now:%Y-%m-%d}.csv"
    at = sm.committed_at(f) if f.exists() else None
    if at is None:
        out.append("Falta la previsión de medianoche de hoy.")
    elif at >= sm.cut.deadline(f.stem):
        out.append(f"La previsión de medianoche de hoy salió tarde, a las {at.tz_convert(TZ):%H:%M}.")
    return out


def recent_alerts(now: pd.Timestamp, hours: int = 24) -> list[str]:
    if not alert.ALERTS.exists():
        return []
    out = []
    for line in alert.ALERTS.read_text(errors="replace").splitlines():
        stamp, _, rest = line.partition(" ")
        try:
            at = pd.Timestamp(stamp).tz_convert(TZ)
        except (ValueError, TypeError):
            continue
        if now - at < pd.Timedelta(hours=hours):
            out.append(f"{at:%d/%m %H:%M} falló {rest.split(' failed')[0]}")
    return out


# ------------------------------------------------------------------ the page
CSS = """:root{color-scheme:light dark;--bg:#fff;--fg:#1c1c1a;--mut:#6b6a65;--line:#e4e2dc;--a:#2a78d6;--b:#a9a7a0;
--bien:#0a7a3b;--vigilar:#9a6200;--mal:#c02929;--pronto:#6b6a65}
@media(prefers-color-scheme:dark){:root{--bg:#1a1a19;--fg:#eceae4;--mut:#a3a199;--line:#383733;--a:#3987e5;--b:#77756e;
--bien:#4cc27c;--vigilar:#e0a840;--mal:#f07171;--pronto:#a3a199}}
body{margin:0 auto;max-width:900px;padding:28px 20px 60px;background:var(--bg);color:var(--fg);
font:16px/1.5 system-ui,sans-serif}h1{font-size:26px;margin:0}h2{font-size:19px;margin:36px 0 4px}p{margin:6px 0}
.m{color:var(--mut)}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:10px 0}
th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--mut)}.t{overflow-x:auto}b.s{text-transform:capitalize}.bien{color:var(--bien)}
.vigilar{color:var(--vigilar)}.mal{color:var(--mal)}.pronto{color:var(--pronto)}ul{padding-left:20px}"""
WORD = {"bien": "✓ va bien", "vigilar": "! vigilar", "mal": "✕ mal", "pronto": "… pronto para decirlo"}


def table(d: pd.DataFrame, first: str) -> str:
    cell = lambda v: "–" if pd.isna(v) else f"{v:,.0f}".replace(",", ".")  # noqa: E731
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in [first, *d.columns])
    rows = "".join(
        f"<tr><td>{html.escape(str(i))}</td>" + "".join(f"<td>{cell(v)}</td>" for v in r) + "</tr>"
        for i, r in zip(d.index, d.to_numpy(), strict=True)
    )
    return f'<div class="t"><table><tr>{head}</tr>{rows}</table></div>'


def page(products: list[Product], horizons: dict[str, pd.DataFrame], problems: list[str], now, every: int) -> str:
    e = html.escape
    out = ["<!doctype html><html lang=es><meta charset=utf-8><meta name=viewport content='width=device-width'>"]
    out += [f"<title>gridfc, {now:%d/%m/%Y}</title><style>{CSS}</style><h1>Parte de gridfc</h1>"]
    out += [f"<p class=m>{now:%d/%m/%Y, %H:%M}. Error medio en MW: cuanto más bajo, mejor.</p>"]
    out += ["<h2>Avisos</h2>"]
    out += ["<ul>" + "".join(f"<li>{e(x)}</li>" for x in problems) + "</ul>" if problems else "<p>Ninguno.</p>"]
    out += [
        "<h2>Resumen</h2><div class=t><table><tr><th>Previsión<th>Días<th>Error<th>Rival<th>Su error<th>Estado</tr>"
    ]
    for p in products:
        s, _ = state(p, every)
        d = p.days.dropna(subset=["gridfc", p.rival]) if p.rival in p.days else p.days
        num = (lambda c, d=d: f"{d[c].mean():.0f}") if len(d) and p.rival in d else (lambda c: "–")
        out.append(
            f"<tr><td>{e(p.title)}<td>{len(d)}<td>{num('gridfc')}<td>{e(p.rival)}<td>{num(p.rival)}"
            f"<td class={s}>{WORD[s]}</tr>"
        )
    out.append("</table></div>")
    for p in products:
        s, why = state(p, every)
        n = len(p.days)
        out += [f"<h2>{e(p.title)}</h2><p><b class={s}>{WORD[s]}</b>: {e(why)}.</p>"]
        wins = [k for k in WINS.get(p.key, {}) if k <= n]
        if wins:
            out.append(
                f"<p class=m>En las pruebas con años anteriores ganaba a {e(p.rival)} en el {WINS[p.key][max(wins)]:.0%} "
                f"de los periodos de {max(wins)} días, así que ir por detrás unos días no es raro.</p>"
            )
        out.append(
            f"<p class=m>A tiempo: {p.on_time} de {p.issued}. Próxima revisión: {(n // every + 1) * every} días.</p>"
        )
        out += [f"<p class=m>{e(x)}</p>" for x in p.notes]
        if n:
            out.append(table(p.days.tail(14).iloc[::-1], "Día"))
        if len(horizons.get(p.key, ())):
            out.append(table(horizons[p.key].rename(index=lambda h: f"{h} h"), "Antelación"))
    out += [
        f"<h2>Cómo leerlo</h2><p>Cada {every} días se revisa si en vivo se comporta como en las pruebas. <b>Mal</b>: "
        "más de una de cada diez previsiones tarde, o un error que en las pruebas solo superaba 1 de cada 20 periodos. "
        "<b>Vigilar</b>: no gana a su rival. <b>Va bien</b>: lo demás. No sustituye al veredicto publicado, que "
        "necesita 30 días.</p></html>"
    ]
    return "\n".join(out)


def comparisons(p: Product, now: pd.Timestamp) -> list[dict]:
    """The product against each rival on the closed days that both have; late days never enter."""
    pairs = p.pairs or {c: p.days[["gridfc", c]] for c in p.days if c != "gridfc"}
    out = []
    for rival, d in pairs.items():
        d = d[d.index < f"{now:%Y-%m-%d}"]
        out.append({"rival": rival, **versus.versus(d["gridfc"], d[rival])})
    return sorted(out, key=lambda x: x["rival"] != p.rival)


def rule_count(p: Product, now: pd.Timestamp) -> dict:
    """The same comparisons on the days of the published count only: without the day scored apart."""
    day = p.apart["day"] if p.apart else None
    drop = lambda d: d[d.index != day]  # noqa: E731
    kept = replace(p, days=drop(p.days), pairs={k: drop(d) for k, d in p.pairs.items()})
    return {
        "versus": comparisons(kept, now),
        "apart": {k: p.apart[k] for k in ("day", "late_s")} if p.apart else None,
        "notes": [n for n in p.notes if not p.apart or n != p.apart["note"]],
    }


def summary(products: list[Product], horizons: dict[str, pd.DataFrame], now, every: int, by_lead=None) -> dict:
    """The scores without anything about this computer: it is published."""
    num = lambda v: None if pd.isna(v) else round(float(v), 1)  # noqa: E731
    out = []
    for p in products:
        s, why = state(p, every)
        both = p.days.dropna(subset=["gridfc", p.rival]) if p.rival in p.days else p.days.iloc[:0]
        out.append(
            {
                "key": p.key,
                "title": p.title,
                "role": ROLES.get(p.key),
                "counted": p.counted,
                "rule_days": RULE_DAYS,
                "versus": comparisons(p, now),
                "rule": rule_count(p, now),
                "peak": p.peak[-60:],
                "band": p.band,
                "rival": p.rival,
                "days": len(both),
                "error": num(both["gridfc"].mean()) if len(both) else None,
                "rival_error": num(both[p.rival].mean()) if len(both) else None,
                "state": s,
                "why": why,
                "on_time": p.on_time,
                "issued": p.issued,
                "next_review": (len(p.days) // every + 1) * every,
                "notes": p.notes,
                "by_day": [
                    {"day": d, **{c: num(v) for c, v in r.items()}, "late": d in p.late.index}
                    for d, r in pd.concat([p.days, p.late]).sort_index().tail(60).iterrows()
                ],
                "by_horizon": [
                    {"h": int(h), "gridfc": num(r["gridfc"]), "rival": num(r[p.rival]), "hours": p.hours.get(int(h))}
                    for h, r in horizons.get(p.key, pd.DataFrame()).iterrows()
                ],
            }
        )
    return {"scored_at": now.isoformat(timespec="seconds"), "every": every, "products": out, "by_lead": by_lead}


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        f.write(text)
    Path(f.name).chmod(0o644)
    Path(f.name).replace(path)


def notify(title: str, body: str, urgent: bool) -> None:
    env = dict(os.environ)
    env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path=/run/user/{os.getuid()}/bus")
    cmd = ["notify-send", "-a", "gridfc", "-u", "critical" if urgent else "normal", title, body[:500]]
    try:
        subprocess.run(cmd, env=env, capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"no desktop notification: {e}", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=int, default=EVERY, help="days between reviews")
    ap.add_argument("--preflight", action="store_true", help="only check the computer")
    a = ap.parse_args(argv)
    if a.every < 1:
        ap.error("--every must be 1 or more")
    now = pd.Timestamp.now(TZ)
    problems = machine()
    if a.preflight:
        print(f"[{now:%Y-%m-%d %H:%M}] " + (" ".join(problems) or "ok"))
        if problems:
            notify("gridfc: la próxima previsión corre peligro", " ".join(problems), urgent=True)
        return
    problems += todays_issues(now) + recent_alerts(now)
    products, horizons, broken = [], {}, []
    jobs = {
        "la de las 09:50": lambda: score_day_ahead(now),
        "la de medianoche": lambda: score_midnight(now),
        "rich": lambda: score_intraday("rich"),
        "r3": lambda: score_intraday("r3"),
    }
    for name, job in jobs.items():  # one source down must not hide the rest
        try:
            r = job()
        except (RuntimeError, OSError, KeyError, ValueError) as e:
            broken.append(name)
            problems.append(f"No se pudo puntuar {name}: {type(e).__name__}: {str(e)[:150]}")
            continue
        p, h = r if isinstance(r, tuple) else (r, None)
        products.append(p)
        if h is not None:
            horizons[p.key] = h
    by_lead = None
    try:
        by_lead = lead_time.score(now, ree_day_ahead)
    except (RuntimeError, OSError, KeyError, ValueError) as e:
        problems.append(f"No se pudo puntuar según la antelación: {type(e).__name__}: {str(e)[:150]}")
    text = page(products, horizons, problems, now, a.every)
    write(OUT / "latest.html", text)
    write(OUT / f"{now:%Y-%m-%d}.html", text)
    if products:
        scores = summary(products, horizons, now, a.every, by_lead)
        write(OUT / "summary.json", json.dumps(scores, ensure_ascii=False, indent=1))
    reviews = []
    for p in products:
        n = due(len(p.days), a.every)
        f = OUT / f"review-{p.key}-{n}.html"
        if n and not f.exists():
            write(f, text)
            s, why = state(p, a.every)
            reviews.append(f"{p.title}, {n} días: {WORD[s]} ({why}).")
    for p in products:
        s, why = state(p, a.every)
        print(f"[{now:%Y-%m-%d %H:%M}] {p.title}: {WORD[s]} ({why})")
    print("\n".join(problems) or "sin avisos")
    if reviews:
        notify("gridfc: toca revisar", " ".join(reviews), urgent=True)
    elif problems:
        notify("gridfc: hay avisos en el parte", " ".join(problems), urgent=False)
    if len(broken) == len(jobs):
        raise SystemExit("nothing could be scored")


if __name__ == "__main__":
    main()
