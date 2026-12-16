"""Nested walk-forward protocol.

For every scored month M the whole pipeline is chosen by code from data that existed before M:

  1. every candidate in the pool (a feature set + model class + hyper-parameters) is fitted on dates
     <= M-01 minus 2 days and forecasts M (gridfc.eval.month_preds; one cached file per candidate and month);
  2. the blend weights for M are fitted on the candidates' own walk-forward forecasts of the trailing
     L months (dates <= M-01 minus 2 days): greedy forward selection minimising MAE.  A candidate with
     weight 0 is dropped, so this step also picks features, model class and hyper-parameters;
  3. L itself is picked per month among WINDOWS by the track record of each L over the months before M.

Nothing fitted or chosen for month M sees a target of M.  The pool is the only manual input; a pool with a
single candidate reproduces that candidate's plain walk-forward score exactly.
"""
from __future__ import annotations

import datetime as dt
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "nested"
BURN_IN = 12              # months of candidate forecasts before the first scored month (weights need a past)
WINDOWS = (2, 4, 8, 12)   # candidate lengths (months) of the weight-fitting window
META_MONTHS = 12          # track record used to pick the window length
DEFAULT_WINDOW = 8
REFIT_LAG_DAYS = 2
THREADS_PER_WORKER = 2


def _work(args):
    name, months = args
    from threadpoolctl import threadpool_limits
    from . import models
    from .dataset import load_dataset
    from .eval import month_preds
    models.N_JOBS = THREADS_PER_WORKER          # workers x threads stays below the machine's 12 cores
    threadpool_limits(THREADS_PER_WORKER)
    ds = load_dataset()
    for m in months:
        month_preds(name, pd.Period(m, "M"), ds, allow_test=True)
    return name, len(months)


def _base_models(names) -> list:
    """Registry names that are fitted (not combiners), members of combiners first."""
    from .models import REGISTRY
    out = []
    def walk(n):
        m = REGISTRY[n]()
        if hasattr(m, "predict_month"):
            for k in getattr(m, "members", None) or [m.base]:
                walk(k)
        elif n not in out:
            out.append(n)
    for n in names:
        walk(n)
    return out


def base_tasks(names, months) -> list:
    """(fitted model, month) pairs behind the forecasts of `names` for `months`, in name order within a month.
    A combiner names its inputs by `members` (or `base`), or month by month by `base_for(month)`."""
    from .models import REGISTRY
    out, seen = [], set()

    def walk(n, m):
        mdl = REGISTRY[n]()
        if hasattr(mdl, "predict_month"):
            for k in (mdl.base_for(m) if hasattr(mdl, "base_for") else getattr(mdl, "members", None) or [mdl.base]):
                walk(k, m)
        elif (n, str(m)) not in seen:
            seen.add((n, str(m)))
            out.append((n, m))
    for m in months:
        for n in names:
            walk(n, m)
    return out


def ensure_preds(names, months, workers=4, verbose=True, also=()):
    """Compute the missing (candidate, month) forecast files, base models in parallel processes.  `also`: more
    (names, months) groups computed in the same pool.  One task per candidate-month, latest months first (they
    train on the most data): the slowest tasks start first and no process is left with a long tail.  A process
    keeps its dataset and feature frames between tasks (lru_cache / features_for)."""
    from .eval import PRED
    tasks = []
    for ns, ms in [(names, months), *also]:
        tasks += [(n, str(m)) for n, m in base_tasks(ns, ms) if not (PRED / n / f"{m}.parquet").exists() and (n, str(m)) not in tasks]
    if not tasks:
        return
    tasks.sort(key=lambda t: t[1], reverse=True)
    if verbose:
        print(f"[nested] fitting {len(tasks)} candidate-months in {workers} processes", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for i, (n, k) in enumerate(ex.map(_work, [(n, [m]) for n, m in tasks]), 1):
            if verbose and (i % 20 == 0 or i == len(tasks)):
                print(f"  {i}/{len(tasks)} done", flush=True)


def candidate_frame(names, months, ds) -> pd.DataFrame:
    from .eval import month_preds
    return pd.DataFrame({n: pd.concat([month_preds(n, m, ds, allow_test=True) for m in months]) for n in names})


def greedy_weights(P: np.ndarray, y: np.ndarray, steps: int = 40) -> np.ndarray:
    """Forward ensemble selection with replacement (Caruana): weights on the simplex minimising MAE."""
    k = P.shape[1]
    if k == 1:
        return np.ones(1)
    cnt, cur = np.zeros(k), np.zeros(len(y))
    for i in range(steps):
        maes = np.abs((cur[:, None] + P) / (i + 1) - y[:, None]).mean(axis=0)
        j = int(np.argmin(maes))
        cnt[j] += 1
        cur += P[:, j]
    return cnt / steps


def nested_blend(pool, start, end, ds, windows=WINDOWS, workers=4, verbose=True):
    """Returns (forecast, weights per month, window per month) for months start..end (strings 'YYYY-MM')."""
    scored = pd.period_range(start, end, freq="M")
    months = pd.period_range(scored[0] - BURN_IN, scored[-1], freq="M")
    from . import eval as ev
    if ev.LIVE_MONTH is None:      # live: missing months are computed in-process on the live dataset
        ensure_preds(pool, months, workers, verbose)
    C = candidate_frame(pool, months, ds)
    y = ds.y_raw.where(ds.valid).reindex(C.index)
    date = pd.to_datetime(ds.date.reindex(C.index).values)
    return blend_frame(C, y, date, start, end, windows)


def blend_frame(C: pd.DataFrame, y: pd.Series, date, start, end, windows=WINDOWS):
    """The nested weighting of `nested_blend` on a frame of candidate forecasts C (hourly, one column per
    candidate), measured demand y (NaN where not measured) and local date per row.  Rows outside the burn-in and
    scored months are ignored."""
    scored = pd.period_range(start, end, freq="M")
    months = pd.period_range(scored[0] - BURN_IN, scored[-1], freq="M")
    date = pd.to_datetime(np.asarray(date))
    keep = np.asarray((date >= months[0].start_time) & (date <= months[-1].end_time.normalize()))
    C, y, date = C[keep], y[keep], date[keep]
    pool = list(C.columns)
    ok = (y.notna() & C.notna().all(axis=1)).values
    Pv, yv = C.values, np.nan_to_num(y.values)      # yv is only read through `ok` (measured hours)
    blends = {L: pd.Series(np.nan, index=C.index) for L in windows}   # walk-forward blend of every window length
    final, W, chosen = [], {}, {}
    for M in months[1:]:
        first = pd.Timestamp(M.start_time.date())
        known = first - pd.Timedelta(days=REFIT_LAG_DAYS)            # newest fully measured date at issue of M-01
        rows = (date >= first) & (date <= pd.Timestamp(M.end_time.date()))
        wL = {}
        for L in windows:
            tr = ok & (date >= first - pd.DateOffset(months=L)) & (date <= known)
            wL[L] = greedy_weights(Pv[tr], yv[tr]) if tr.sum() >= 24 * 20 else np.ones(len(pool)) / len(pool)
            blends[L][rows] = Pv[rows] @ wL[L]
        meta = ok & (date >= first - pd.DateOffset(months=META_MONTHS)) & (date <= known)
        track = {L: np.abs(blends[L].values[meta] - yv[meta]) for L in windows}
        usable = {L: np.nanmean(e) for L, e in track.items() if np.isfinite(e).sum() >= 24 * 60}
        best = min(usable, key=usable.get) if len(usable) == len(windows) else DEFAULT_WINDOW
        if M in scored:
            final.append(pd.Series(Pv[rows] @ wL[best], index=C.index[rows]))
            W[str(M)], chosen[str(M)] = wL[best], best
    return pd.concat(final), pd.DataFrame(W, index=pool).T, pd.Series(chosen)
