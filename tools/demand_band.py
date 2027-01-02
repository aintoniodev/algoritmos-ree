"""The 80% band around the 09:50 forecast, on trial: a fixed margin per local hour, outside the frozen code.

    uv run python -m tools.demand_band --base BASE --frame FRAME     fit it from the backtest and write demand_band.json

The margins are the 10th and 90th percentiles of (real - forecast) at each local hour, over the weeks of the backtest
that the preregistrations allow to look at (ISO week % 4 != 0).  BASE is data/midnight/base.parquet (column k2: the model
of the 09:50 forecast) and FRAME is data/nested/frame.parquet (column y: the demand).

The same rule, fitted only on the years before each one (2022 to 2026), says how often the band is right on years it has
not seen: that is `tests` in the file.  The file is fixed in git before the first day it is scored (`from`).  Fitting it
again changes the band, so that needs a new `from`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

TZ = "Europe/Madrid"
FILE = Path(__file__).with_name("demand_band.json")
PROMISED = 0.8
FROM = "2027-01-03"


def load(path: Path = FILE) -> dict:
    return json.loads(path.read_text())


def band(forecast: pd.Series, table: dict) -> pd.DataFrame:
    """lo and hi for each hour of `forecast` (MW, index in UTC)."""
    hour = forecast.index.tz_convert(TZ).hour
    return pd.DataFrame({k: forecast + [table[k][h] for h in hour] for k in ("lo", "hi")}, index=forecast.index)


def margins(error: pd.Series) -> pd.DataFrame:
    """Percentiles of real - forecast per local hour."""
    hour = error.index.tz_convert(TZ).hour
    tail = (1 - PROMISED) / 2
    return error.groupby(hour).quantile([tail, 1 - tail]).unstack().set_axis(["lo", "hi"], axis=1)


def walk_forward(error: pd.Series) -> dict:
    """Share of hours inside and mean width on each year, with margins from the years before it only."""
    local = error.index.tz_convert(TZ)
    inside, width = [], []
    for year in sorted(set(local.year))[1:]:
        m, now = margins(error[local.year < year]), error[local.year == year]
        hour = now.index.tz_convert(TZ).hour
        lo, hi = (m[k].reindex(hour).to_numpy() for k in ("lo", "hi"))
        inside.append((now >= lo) & (now <= hi))
        width.append(pd.Series(hi - lo))
    inside, width = pd.concat(inside), pd.concat(width)
    return {"hit": round(float(inside.mean()), 3), "width": round(float(width.mean())), "hours": len(inside)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--frame", type=Path, required=True)
    a = ap.parse_args(argv)
    error = (pd.read_parquet(a.frame)["y"] - pd.read_parquet(a.base)["k2"]).dropna()
    error = error[(error.index.tz_convert(TZ).isocalendar().week % 4 != 0).to_numpy()]
    m = margins(error).round().astype(int)
    out = {"promised": PROMISED, "from": FROM, "tests": walk_forward(error), **{k: m[k].tolist() for k in m}}
    FILE.write_text(json.dumps(out) + "\n")
    print(FILE.read_text())


if __name__ == "__main__":
    main()
