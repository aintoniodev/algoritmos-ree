"""Shared helpers for the x10 investigation.  Read-only on gridfc/: nothing here changes the forecast path.

`nested_blend` is gridfc.nested.nested_blend (same windows, same meta-selection, same cut-offs) reading the
candidates' cached walk-forward forecasts, with two additions: optional per-group weights and in-memory
candidates.  With the default arguments it reproduces data/nested/frame.parquet exactly (396.5 MW)."""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gridfc.dataset import load_dataset  # noqa: E402
from gridfc.nested import BURN_IN, DEFAULT_WINDOW, META_MONTHS, REFIT_LAG_DAYS, WINDOWS, greedy_weights  # noqa: E402

TZ = "Europe/Madrid"
POOL = ["adapt_v2", "day_mlp", "gbm_reg"]
NEW_REGIME = pd.Timestamp("2025-12-11", tz=TZ)
DATA = ROOT / "data"


def cached(name, months) -> pd.Series:
    return pd.concat([pd.read_parquet(DATA / "preds" / name / f"{m}.parquet")["p"] for m in months])


def esios(ind) -> pd.Series:
    s = pd.concat([pd.read_parquet(f).iloc[:, 0] for f in sorted(glob.glob(str(DATA / "esios" / str(ind) / "*.parquet")))])
    return s[~s.index.duplicated()].sort_index()


def frame() -> pd.DataFrame:
    """The committed protocol's scored frame (common hours of gridfc, OpenSTEF, old gridfc and REE Prevista)."""
    return pd.read_parquet(DATA / "nested" / "frame.parquet").dropna()


def nested_blend(pool, ds, start="2021-04", end="2026-11", groups=None, extra=None, windows=WINDOWS) -> pd.Series:
    scored = pd.period_range(start, end, freq="M")
    months = pd.period_range(scored[0] - BURN_IN, scored[-1], freq="M")
    C = pd.DataFrame({n: cached(n, months) for n in pool})
    for n, s in (extra or {}).items():
        C[n] = s.reindex(C.index)
    y = ds.y_raw.where(ds.valid).reindex(C.index)
    date = pd.to_datetime(ds.date.reindex(C.index).values)
    g = np.zeros(len(C), int) if groups is None else groups(C.index.tz_convert(TZ).hour.values)
    ok = (y.notna() & C.notna().all(axis=1)).values
    Pv, yv = C.values, np.nan_to_num(y.values)
    blends = {L: pd.Series(np.nan, index=C.index) for L in windows}
    final = []
    for M in months[1:]:
        first = pd.Timestamp(M.start_time.date())
        known = first - pd.Timedelta(days=REFIT_LAG_DAYS)
        rows = (date >= first) & (date <= pd.Timestamp(M.end_time.date()))
        pm = {}
        for L in windows:
            tr = ok & (date >= first - pd.DateOffset(months=L)) & (date <= known)
            out = np.full(rows.sum(), np.nan)
            for k in np.unique(g):
                trk = tr & (g == k)
                w = greedy_weights(Pv[trk], yv[trk]) if tr.sum() >= 24 * 20 else np.ones(C.shape[1]) / C.shape[1]
                out[g[rows] == k] = Pv[rows][g[rows] == k] @ w
            pm[L] = out
            blends[L][rows] = out
        meta = ok & (date >= first - pd.DateOffset(months=META_MONTHS)) & (date <= known)
        usable = {L: np.nanmean(np.abs(blends[L].values[meta] - yv[meta])) for L in windows
                  if np.isfinite(blends[L].values[meta]).sum() >= 24 * 60}
        best = min(usable, key=usable.get) if len(usable) == len(windows) else DEFAULT_WINDOW
        if M in scored:
            final.append(pd.Series(pm[best], index=C.index[rows]))
    return pd.concat(final)


def report(label, p, ref) -> str:
    """MAE on the protocol's common hours, on the hours since REE's change of definition, and the paired
    difference against the committed gridfc (weekly block bootstrap + Diebold-Mariano, as in RESULTS.md)."""
    from gridfc.stats import diebold_mariano, weekly_block_bootstrap
    d = pd.DataFrame({"gridfc": ref.gridfc, "new": p, "y": ref.y}).dropna()
    ae = d[["gridfc", "new"]].sub(d.y, axis=0).abs()
    b, dm = weekly_block_bootstrap(ae)["new"], diebold_mariano(ae.new, ae.gridfc)
    nr = ae[ae.index >= NEW_REGIME]
    return (f"{label:44s} {ae.new.mean():6.1f} MW  (gridfc {ae.gridfc.mean():.1f}, {len(d)} h)  diff {-b['diff_vs_first']:+5.1f} "
            f"[{-b['diff_hi']:+.1f}, {-b['diff_lo']:+.1f}] p={dm['p']:.2g}  | since 2025-12-11: {nr.new.mean():.1f} vs {nr.gridfc.mean():.1f}")
