"""Build corrupted-vintage feature tables for the vintage check (ROOT env).

    uv run --frozen python omie/rivals/export_vintage_features.py --issue 2025-01-05

Uses tests/test_omie_data.py::_corrupt_unavailable to corrupt every data value
after the issue and writes the rebuilt features under
data/omie/rivals/vintage/<issue>/features/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omie.dataset import build, load_omip, load_prices, load_weather, to_days  # noqa: E402
from tests.test_omie_data import _corrupt_unavailable  # noqa: E402

VINTAGE = ROOT / "data" / "omie" / "rivals" / "vintage"
FIRST_ORIGIN = pd.Timestamp("2021-03-24")
LEADS = list(range(1, 8))


def _attach_target_price(frame, px_days):
    import numpy as np

    dates = pd.DatetimeIndex(frame["target"])
    pos = px_days.index.get_indexer(dates)
    arr = px_days.to_numpy(dtype="float64")
    vals = np.full(len(frame), np.nan)
    ok = pos >= 0
    vals[ok] = arr[pos[ok], frame["hour"].to_numpy()[ok]]
    frame = frame.copy()
    frame["target_price"] = vals
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--issue", required=True)
    args = parser.parse_args()
    origin = pd.Timestamp(args.issue)
    out = VINTAGE / args.issue / "features"
    out.mkdir(parents=True, exist_ok=True)

    prices = load_prices()
    weather = load_weather()
    omip = load_omip()
    px_days = to_days(prices)
    px_days.index = pd.DatetimeIndex(px_days.index).normalize()
    cp, cw, co = _corrupt_unavailable(prices, weather, omip, origin, LEADS)
    # _corrupt_unavailable also blankets all hist__ columns with 77777. The
    # Historical Forecast API ends 2024-01-25, before these issues, so those
    # training values are pre-issue legal inputs (DESIGN.md); restore them so
    # only values after the issue are corrupted.
    for col in [c for c in cw.columns if c.startswith("hist__")]:
        cw[col] = weather[col].to_numpy()
    # target prices come from original prices only up to the issue day (target <= issue day);
    # corrupt all post-issue prices instead of passing clean prices to keep the check strict
    cp_days = to_days(cp)
    cp_days.index = pd.DatetimeIndex(cp_days.index).normalize()

    origins = pd.date_range(FIRST_ORIGIN, origin, freq="D")
    parts = []
    for i in range(0, len(origins), 30):
        chunk = list(origins[i : i + 30])
        parts.append(build(chunk, LEADS, prices=cp, weather=cw, omip=co, omip_rule="target_week"))
    train = _attach_target_price(pd.concat(parts, ignore_index=True), cp_days)
    train.to_parquet(out / "train_all.parquet", index=False)

    ev = build([origin], LEADS, prices=cp, weather=cw, omip=co, omip_rule="issue")
    ev = _attach_target_price(ev, cp_days)
    ev.to_parquet(out / "eval.parquet", index=False)
    print(f"wrote corrupted-vintage features for {args.issue}: train {len(train)} eval {len(ev)}")


if __name__ == "__main__":
    main()
