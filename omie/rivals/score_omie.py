"""Score OMIE rivals with the root omie.metrics.mae_metrics (ROOT env).

uv run --frozen python omie/rivals/score_omie.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from omie import metrics
from omie.dataset import load_prices

ROOT = Path(__file__).resolve().parents[2]
FORECASTS = ROOT / "data" / "omie" / "forecasts"


def _baseline(px: pd.Series) -> pd.DataFrame:
    parts = []
    loc = px.index.tz_convert("Europe/Madrid")
    for o in pd.date_range("2025-01-05", "2026-12-06", freq="7D"):
        for k in range(1, 8):
            day = o + pd.Timedelta(days=k)
            t = px.index[loc.normalize().tz_localize(None) == day]
            if len(t) == 0:
                continue
            naive = metrics._naive_prices(px, t)
            parts.append(pd.DataFrame({"origin": o.date(), "time": t, "lead": k, "yhat": naive.to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    px = load_prices()
    models = {
        "LEAR": pd.read_parquet(FORECASTS / "lear.parquet"),
        "DNN": pd.read_parquet(FORECASTS / "dnn.parquet"),
        "copy_last_week": _baseline(px),
    }
    res = metrics.mae_metrics(models, px)
    print("coverage", res["coverage"])
    print("\nOVERALL")
    for n in models:
        m = res["overall"]["models"][n]
        print(f"{n:15s} MAE {m['mae']:.3f} rMAE {m['rmae']:.4f}")
    print("\nBY LEAD")
    for k in sorted(res["by_lead"], key=int):
        b = res["by_lead"][k]
        print(
            k,
            "naive",
            f"{b['naive_mae']:.3f}",
            {n: (round(b["models"][n]["mae"], 3), round(b["models"][n]["rmae"], 4)) for n in models},
        )
    print("\nBY QUARTER")
    for q in sorted(res["by_quarter"]):
        b = res["by_quarter"][q]
        print(
            q,
            "naive",
            f"{b['naive_mae']:.3f}",
            {n: (round(b["models"][n]["mae"], 3), round(b["models"][n]["rmae"], 4)) for n in models},
        )


if __name__ == "__main__":
    main()
