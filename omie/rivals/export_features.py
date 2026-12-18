"""Export OMIE feature matrices for the rivals (run with the ROOT environment).

    uv run --frozen python omie/rivals/export_features.py

Writes data/omie/rivals/features/train_<year>.parquet (every calendar day as origin,
omip_rule="target_week") and eval.parquet (evaluated Sunday issues, omip_rule="issue").
Training origins start at the weather start 2021-03-24.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omie.dataset import build, load_omip, load_prices, load_weather, to_days  # noqa: E402

FEATURES = ROOT / "data" / "omie" / "rivals" / "features"
FIRST_ORIGIN = pd.Timestamp("2021-03-24")
LAST_ORIGIN = pd.Timestamp("2026-12-06")
EVAL_ORIGINS = pd.date_range("2025-01-05", "2026-12-06", freq="7D")
LEADS = list(range(1, 8))


def _target_prices(prices: pd.Series) -> pd.DataFrame:
    d = to_days(prices)
    d.index = pd.DatetimeIndex(d.index).normalize()
    return d


def _attach_target_price(frame: pd.DataFrame, px_days: pd.DataFrame) -> pd.DataFrame:
    dates = pd.DatetimeIndex(frame["target"])
    pos = px_days.index.get_indexer(dates)
    arr = px_days.to_numpy(dtype="float64")
    vals = np.full(len(frame), np.nan)
    ok = pos >= 0
    vals[ok] = arr[pos[ok], frame["hour"].to_numpy()[ok]]
    frame = frame.copy()
    frame["target_price"] = vals
    return frame


def _build(origins, omip_rule, prices, weather, omip, px_days) -> pd.DataFrame:
    parts = []
    origins = list(pd.DatetimeIndex(origins))
    for i in range(0, len(origins), 30):
        chunk = origins[i : i + 30]
        f = build(chunk, LEADS, prices=prices, weather=weather, omip=omip, omip_rule=omip_rule)
        parts.append(f)
    out = pd.concat(parts, ignore_index=True)
    return _attach_target_price(out, px_days)


def main() -> None:
    FEATURES.mkdir(parents=True, exist_ok=True)
    prices = load_prices()
    weather = load_weather()
    omip = load_omip()
    px_days = _target_prices(prices)

    # Evaluated issues (Sunday 09:30 issue rule).
    ev = _build(EVAL_ORIGINS, "issue", prices, weather, omip, px_days)
    ev.to_parquet(FEATURES / "eval.parquet", index=False)
    print(f"eval rows {len(ev)} origins {len(EVAL_ORIGINS)}", flush=True)

    # Training: every calendar day as origin, target_week OMIP rule.
    all_days = pd.date_range(FIRST_ORIGIN, LAST_ORIGIN, freq="D")
    by_year = {}
    for d in all_days:
        by_year.setdefault(d.year, []).append(d)
    for year, origins in sorted(by_year.items()):
        path = FEATURES / f"train_{year}.parquet"
        if path.exists():
            print(f"cached {path.name}", flush=True)
            continue
        f = _build(origins, "target_week", prices, weather, omip, px_days)
        tmp = path.with_suffix(".tmp")
        f.to_parquet(tmp, index=False)
        tmp.replace(path)
        print(f"wrote {path.name}: rows {len(f)} origins {len(origins)}", flush=True)


if __name__ == "__main__":
    main()
