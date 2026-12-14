"""Walk-forward backtest of the intraday correction, 2022-04 .. 2026-11.

    uv run python -m gridfc_intraday.backtest            report + intraday_coef.json (fitted through 2026-11-30)

Base = the gridfc day-ahead forecast of the nested backtest (data/nested/frame.parquet: out of sample, issued D-1).
Each month M is forecast with coefficients fitted on the 365 days before M, using only rows whose six target
hours end before M starts.  Rival: REE Prevista as published now (apidatos keeps only its last value, so this is an
upper bound on how good it was at our issue time).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridfc.data import load_ree_5min
from gridfc.stats import diebold_mariano, weekly_block_bootstrap

from .core import HORIZONS, TZ, features, fit, predict, targets

ROOT = Path(__file__).resolve().parent.parent
COEF = ROOT / "intraday_coef.json"
TRAIN_DAYS = 365


def load():
    fr = pd.read_parquet(ROOT / "data" / "nested" / "frame.parquet")
    r5 = load_ree_5min(fr.index.max().tz_convert(TZ).date())
    base = fr["gridfc"]
    F = features(r5["Real"], base)
    T = targets(fr["y"], base, F.index)
    prev = fr["ree_prevista"]
    return fr, F, T, prev


def walk(F, T, start="2022-04", end="2026-11"):
    preds = []
    for M in pd.period_range(start, end, freq="M"):
        a = pd.Timestamp(M.start_time).tz_localize(TZ).tz_convert("UTC")
        b = pd.Timestamp((M + 1).start_time).tz_localize(TZ).tz_convert("UTC")
        tr = (F.index >= a - pd.Timedelta(days=TRAIN_DAYS)) & (F.index + pd.Timedelta(hours=max(HORIZONS)) < a)
        coef = fit(F[tr], T[tr])
        te = (F.index >= a) & (F.index < b)
        preds.append(predict(F[te], coef))
    return pd.concat(preds)


def report(fr, F, T, P, prev) -> str:
    out = []
    rows = []
    for h in HORIZONS:
        tgt_idx = P.index + pd.Timedelta(hours=h)
        y = fr["y"].reindex(tgt_idx).values
        base = fr["gridfc"].reindex(tgt_idx).values
        d = pd.DataFrame({"intradia": np.abs(base + P[h].values - y), "dia_antes": np.abs(base - y),
                          "ultimo_error": np.abs(base + F["e1"].reindex(P.index).values - y),
                          "ree_prevista": np.abs(prev.reindex(tgt_idx).values - y)}, index=tgt_idx).dropna()
        bs = weekly_block_bootstrap(d[["intradia", "ree_prevista"]])
        dm = diebold_mariano(d["intradia"], d["ree_prevista"])
        rows.append(dict(h=h, horas=len(d), dia_antes=d.dia_antes.mean(), ultimo_error=d.ultimo_error.mean(),
                         intradia=d.intradia.mean(), ci=f"[{bs['intradia']['lo']:.0f}, {bs['intradia']['hi']:.0f}]",
                         ree_prevista=d.ree_prevista.mean(),
                         dif=f"{bs['ree_prevista']['diff_vs_first']:+.0f} [{bs['ree_prevista']['diff_lo']:+.0f}, {bs['ree_prevista']['diff_hi']:+.0f}]",
                         dm=f"{dm['dm']:+.1f}, p={dm['p']:.2g}"))
    t = pd.DataFrame(rows).set_index("h")
    out.append("MAE (MW) by horizon h (target hour starts h hours - 50 min after the issue), 2022-04..2026-11 walk-forward")
    out.append("dif = intradia - ree_prevista [95 % CI], negative = intradia better (the sign of dm)")
    out.append(t.round(1).to_string())
    h1 = (P.index + pd.Timedelta(hours=1))
    d = pd.DataFrame({"intradia": (fr["gridfc"].reindex(h1).values + P[1].values - fr["y"].reindex(h1).values),
                      "ree": prev.reindex(h1).values - fr["y"].reindex(h1).values}, index=h1).abs().dropna()
    l = d.index.tz_convert(TZ)
    out.append("\nh=1 by year\n" + d.groupby(l.year).mean().round(0).to_string())
    out.append("\nh=1 by local hour\n" + d.groupby(l.hour).mean().round(0).T.to_string())
    return "\n".join(out)


def main():
    fr, F, T, prev = load()
    P = walk(F, T)
    txt = report(fr, F, T, P, prev)
    print(txt)
    (ROOT / "data" / "intraday_backtest.txt").write_text(txt + "\n")
    a = pd.Timestamp("2026-12-01").tz_localize(TZ).tz_convert("UTC")
    tr = (F.index >= a - pd.Timedelta(days=TRAIN_DAYS)) & (F.index + pd.Timedelta(hours=max(HORIZONS)) < a)
    coef = fit(F[tr], T[tr])
    COEF.write_text(json.dumps({"fitted_on": f"{F.index[tr].min()} .. {F.index[tr].max()} (issue hours, UTC)",
                                "features": ["1", *F.columns], "coef": {f"{H},{h}": [round(float(x), 6) for x in c]
                                                                       for (H, h), c in sorted(coef.items())}}, indent=1))
    print(f"\nwrote {COEF.name}: {len(coef)} models")


if __name__ == "__main__":
    main()
