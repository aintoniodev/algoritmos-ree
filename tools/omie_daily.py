"""Daily follow-up of the latest OMIE live issue: published prices so far vs the issued forecasts.

Read-only: it reads the issue from the `live/omie` branch, fetches the days OMIE has published, and prints a
Markdown table. It changes no issue and no forecast (PREREG-precio.md, PREREG-precio-v2.md).

    uv run --frozen python -m tools.omie_daily [--origin AAAA-MM-DD]
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import subprocess

import numpy as np
import pandas as pd

from omie import data as od

TZ = "Europe/Madrid"
BRANCH = "origin/live/omie"
V3 = "origin/live/omie-v3"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def latest_origin() -> str:
    names = _git("ls-tree", "--name-only", BRANCH, "live/omie/").split()
    days = sorted(n.split("/")[-1][:10] for n in names if n.endswith(".csv"))
    if not days:
        raise SystemExit("no issue on live/omie yet")
    return days[-1]


def report(origin: str, today: dt.date) -> str:
    issue = pd.read_csv(io.StringIO(_git("show", f"{BRANCH}:live/omie/{origin}.csv")))
    issue["time"] = pd.to_datetime(issue["time_utc"], utc=True)
    try:  # the v3 challenger starts on 2026-12-27 and may be missing
        v3 = pd.read_csv(io.StringIO(_git("show", f"{V3}:live/omie_v3/{origin}.csv")))
        issue = issue.merge(v3[["time_utc", "combo_v3", "pick_v3"]], on="time_utc", how="left")
    except subprocess.CalledProcessError:
        pass
    has_v3 = "combo_v3" in issue
    rows, hours = [], []
    for day, g in issue.groupby("local_date", sort=True):
        d = dt.date.fromisoformat(day)
        actual = None
        if d <= today + dt.timedelta(days=1):
            s, _ = od.fetch_omie_day(d)
            if s is not None and s.reindex(g["time"]).notna().all():
                actual = s
        wd = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"][d.weekday()]
        r = {"día": f"{wd} {d:%d/%m}", "v1": g["combo"].mean(), "v2": g["combo_v2"].mean(), "real": np.nan}
        if has_v3:
            r["v3"] = g["combo_v3"].mean()
        if actual is not None:
            y = actual.reindex(g["time"]).to_numpy()
            r["real"] = float(np.mean(y))
            r["MAE v1"] = float(np.mean(np.abs(g["combo"].to_numpy() - y)))
            r["MAE v2"] = float(np.mean(np.abs(g["combo_v2"].to_numpy() - y)))
            if has_v3:
                r["MAE v3"] = float(np.mean(np.abs(g["combo_v3"].to_numpy() - y)))
            r["MAE LEAR"] = float(np.mean(np.abs(g["lear"].to_numpy() - y)))
            r["MAE DNN"] = float(np.mean(np.abs(g["dnn"].to_numpy() - y)))
            r["en banda v1"] = float(np.mean((y >= g["combo_lo80"]) & (y <= g["combo_hi80"])))
            hours.append(g.assign(y=y))
        rows.append(r)
    t = pd.DataFrame(rows)
    out = [f"# Seguimiento de la emisión {origin} (a {today:%d/%m})", ""]
    cols = list(t.columns)
    out += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        cells = [
            v if isinstance(v, str) else ("—" if pd.isna(v) else (f"{v:.0%}" if c == "en banda v1" else f"{v:.1f}"))
            for c, v in r.items()
        ]
        out.append("| " + " | ".join(cells) + " |")
    out.append("")
    omip = float(issue["omip_weekly"].iloc[0])
    out.append(
        f"Media semanal prevista: v1 {issue['combo'].mean():.1f}, v2 {issue['combo_v2'].mean():.1f}, "
        f"OMIP {omip:.1f} €/MWh."
    )
    if hours:
        h = pd.concat(hours)
        acc = {c: float(np.mean(np.abs(h[c] - h["y"]))) for c in ("combo", "combo_v2", "lear", "dnn")}
        out.append(
            f"MAE acumulado ({len(h)} h): v1 {acc['combo']:.1f}, v2 {acc['combo_v2']:.1f}, "
            + (f"v3 {float(np.mean(np.abs(h['combo_v3'] - h['y']))):.1f}, " if has_v3 else "")
            + f"LEAR {acc['lear']:.1f}, DNN {acc['dnn']:.1f}; media real hasta ahora {h['y'].mean():.1f}."
        )
    out.append(
        f"Elegido como día barato: v1 {issue['pick'].iloc[0]}, v2 {issue['pick_v2'].iloc[0]}"
        + (f", v3 {issue['pick_v3'].iloc[0]}." if has_v3 else ".")
    )
    out.append("Una semana sola no dice nada; la meta se juzga con 12 semanas.")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--origin")
    args = ap.parse_args(argv)
    _git("fetch", "-q", "origin")
    print(report(args.origin or latest_origin(), pd.Timestamp.now(tz=TZ).date()))


if __name__ == "__main__":
    main()
