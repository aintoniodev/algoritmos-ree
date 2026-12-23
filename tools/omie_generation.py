"""Rebuild data/omie_v3/gen_hourly.parquet: hourly Spanish wind, sun and demand since 2021 (energy-charts), for v4.

uv run --frozen python -m tools.omie_generation
"""

import time
from pathlib import Path

import pandas as pd

from omie.live import LiveError
from omie_v4 import gen, inputs

OUT = Path(gen.HISTORY)
PARTS = OUT.parent / "generation_months"
LAST = pd.Timestamp("2026-12-21")


def main() -> None:
    PARTS.mkdir(parents=True, exist_ok=True)
    frames = []
    for m in pd.date_range("2021-01-01", LAST, freq="MS"):
        f = PARTS / f"{m:%Y-%m}.parquet"
        for k in range(8):
            if f.exists():
                break
            try:
                inputs.generation(m.date(), min(m + pd.offsets.MonthEnd(0), LAST).date()).to_parquet(f)
                time.sleep(0.5)
            except (LiveError, OSError, ValueError, KeyError) as exc:
                print(m.date(), type(exc).__name__, exc, flush=True)
                time.sleep(20 * (k + 1))
        frames.append(pd.read_parquet(f))
    g = pd.concat(frames)
    g = g[~g.index.duplicated(keep="last")].sort_index().dropna(how="all")
    g.to_parquet(OUT)
    print(g.shape, g.index[0], g.index[-1], g.isna().sum().to_dict())


if __name__ == "__main__":
    main()
