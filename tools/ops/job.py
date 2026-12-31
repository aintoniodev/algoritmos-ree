"""Run a forecast as `python -m MODULE` would, on a day whose forecast is for the first of a month as well.

    uv run python -m tools.ops.job gridfc.live [--prepare | --dry-run]
    uv run python -m tools.ops.job gridfc_midnight.live [--prepare | --dry-run DIR]

The forecast of day D asks REE for the demand of every month up to that of D.  When D is the first of a month, that
month has not begun: apidatos answers 502 and the frozen code stops ("too many retries"; first seen on 2026-12-31).
Here such a month is answered without asking: no samples, which is what exists.  Every other request goes through
untouched, so on any other day the forecast is the one the bare module makes.  See PREREG-7.md.
"""

from __future__ import annotations

import datetime as dt
import runpy
import sys
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Europe/Madrid")
COLUMNS = ("Real", "Prevista", "Programada")  # what apidatos returns for a month that has begun


def today() -> dt.date:
    return dt.datetime.now(TZ).date()


def skip_months_not_begun() -> None:
    import pandas as pd

    from gridfc import data

    fetch = data.fetch_ree_month
    if getattr(fetch, "skips_months_not_begun", False):
        return

    def fetch_ree_month(first: dt.date, last: dt.date) -> pd.DataFrame:
        if first <= today():
            return fetch(first, last)
        print(f"{first:%Y-%m} has not begun: no demand to ask REE for", file=sys.stderr, flush=True)
        return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"), columns=list(COLUMNS), dtype=float)

    fetch_ree_month.skips_months_not_begun = True
    data.fetch_ree_month = fetch_ree_month


def main(argv: list[str] | None = None) -> None:
    module, *args = sys.argv[1:] if argv is None else argv
    skip_months_not_begun()
    sys.argv = [module, *args]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
