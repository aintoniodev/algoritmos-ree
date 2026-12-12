"""`uv run python -m gridfc.eval --model <name>[,<name>...] [--test]`

Walk-forward evaluation of the day-ahead forecast (issued D-1 10:00 Europe/Madrid, 24 hourly values of D).
  * validation 2025-01-01..2025-06-30 : first model fitted on data up to 2024-12-30 (the last day fully
    measured when the forecast for 2025-01-01 is issued), then refitted at the start of every month on
    everything measured so far.  Used to choose features / hyper-parameters.
  * test 2025-07-01..2026-11-30       : same walk-forward, configuration frozen.  Refused unless --test is
    given; every test evaluation is logged to data/test_runs.log.
Blackout days 2025-04-28/29 are excluded from every score.  REE's own forecast ("Prevista") is always printed
as a reference; its issue horizon is unknown, so it is not a fair comparison.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import TEST_END, TEST_START, VAL_END, VAL_START, days_in, load_dataset
from .models import REGISTRY

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "data" / "preds"
SPLITS = {"warm": (dt.date(2024, 7, 1), dt.date(2024, 12, 31)), "val": (VAL_START, VAL_END), "test": (TEST_START, TEST_END)}
REFIT_LAG_DAYS = 2   # model used from day M-01 is fitted on dates <= M-01 minus 2 days (fully measured at issue time)


def month_preds(name: str, month: pd.Period, ds, allow_test=False, use_cache=True, model=None) -> pd.Series:
    """Walk-forward predictions of `name` for one calendar month (cached)."""
    first, last = month.start_time.date(), month.end_time.date()
    if last >= TEST_START and not allow_test:
        raise PermissionError("test months are only evaluated with --test (final run)")
    f = PRED / name / f"{month}.parquet"
    if use_cache and f.exists():
        return pd.read_parquet(f)["p"]
    mdl = model or REGISTRY[name]()
    if hasattr(mdl, "predict_month"):          # combiners built on other models' cached forecasts
        p = mdl.predict_month(ds, month, allow_test)
    else:
        mdl.fit(ds, first - dt.timedelta(days=REFIT_LAG_DAYS))
        p = mdl.predict(ds, days_in(ds, first, min(last, TEST_END)))
    p = p.rename("p")
    f.parent.mkdir(parents=True, exist_ok=True)
    p.to_frame().to_parquet(f)
    return p


def split_preds(name, split, ds, allow_test=False, use_cache=True, verbose=False) -> pd.Series:
    a, b = SPLITS[split]
    out = []
    for m in pd.period_range(a, b, freq="M"):
        t = time.time()
        out.append(month_preds(name, m, ds, allow_test, use_cache))
        if verbose and time.time() - t > 5:
            print(f"  [{name} {m}] {time.time() - t:.0f}s", flush=True)
    return pd.concat(out)


def score(ds, pred: pd.Series, start, end) -> dict:
    m = ((ds.date >= start) & (ds.date <= end) & ds.valid).values
    y = ds.y_raw[m]
    p = pred.reindex(y.index)
    ok = p.notna()
    e = (p[ok] - y[ok]).abs()
    return dict(mae=float(e.mean()), mape=float((e / y[ok]).mean() * 100), bias=float((p[ok] - y[ok]).mean()),
                n=int(ok.sum()), n_expected=int(len(y)))


def monthly(ds, pred, start, end) -> pd.DataFrame:
    m = ((ds.date >= start) & (ds.date <= end) & ds.valid).values
    y = ds.y_raw[m]
    e = (pred.reindex(y.index) - y).abs()
    g = pd.DataFrame({"mae": e, "mape": e / y * 100}).groupby(y.index.tz_convert("Europe/Madrid").strftime("%Y-%m"))
    return g.mean()


def evaluate(names, split="val", allow_test=False, fresh=False, verbose=True):
    ds = load_dataset()
    a, b = SPLITS[split]
    rows, months = [], {}
    for n in dict.fromkeys(["ree_prevista", *names]):
        p = split_preds(n, split, ds, allow_test, use_cache=not fresh, verbose=verbose)
        sc = score(ds, p, a, b)
        rows.append(dict(split=split, model=n, **sc))
        months[n] = monthly(ds, p, a, b)["mae"]
        if split == "test":
            with open(ROOT / "data" / "test_runs.log", "a") as fh:
                fh.write(json.dumps(dict(ts=dt.datetime.now().isoformat(), model=n, **sc)) + "\n")
    df = pd.DataFrame(rows)
    df["note"] = np.where(df.model == "ree_prevista", "reference only (issue horizon unknown)", "")
    return df, pd.DataFrame(months)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="comma separated registry names")
    ap.add_argument("--test", action="store_true", help="ALSO score the test split (final run only)")
    ap.add_argument("--fresh", action="store_true", help="ignore cached predictions")
    ap.add_argument("--no-monthly", action="store_true")
    a = ap.parse_args()
    names = a.model.split(",")
    for split in ["val"] + (["test"] if a.test else []):
        df, mon = evaluate(names, split, allow_test=a.test, fresh=a.fresh)
        print(f"\n=== {split}: {SPLITS[split][0]} .. {SPLITS[split][1]} (walk-forward, blackout days excluded) ===")
        print(df.round({"mae": 1, "mape": 3, "bias": 1}).to_string(index=False))
        if not a.no_monthly:
            print("\nMAE (MW) by month"); print(mon.round(0).to_string())


if __name__ == "__main__":
    main()
