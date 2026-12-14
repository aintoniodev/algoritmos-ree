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


LIVE_MONTH = None    # set by gridfc.live: the running month is never read from / written to the forecast cache


def month_preds(name: str, month: pd.Period, ds, allow_test=False, use_cache=True, model=None) -> pd.Series:
    """Walk-forward predictions of `name` for one calendar month (cached)."""
    live = LIVE_MONTH is not None and month >= LIVE_MONTH
    use_cache = use_cache and not live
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
        mdl = _fit(name, month, mdl, ds, first - dt.timedelta(days=REFIT_LAG_DAYS), reuse=live)
        p = mdl.predict(ds, days_in(ds, first, last if LIVE_MONTH is not None else min(last, TEST_END)))
    p = p.rename("p")
    if not live:
        f.parent.mkdir(parents=True, exist_ok=True)
        p.to_frame().to_parquet(f)
    return p


def _fit(name, month, mdl, ds, train_end, reuse):
    """Fit; in live operation the fitted model of the running month is kept on disk.  The fit only reads dates
    <= first day of the month minus 2 days, so it is the same on every day of the month: `--prepare` pays for
    it once and the 09:50 run only predicts.  Never reused in tests (GRIDFC_OFFLINE)."""
    import os
    import pickle
    f = ROOT / "data" / "live_models" / f"{name}_{month}.pkl"
    if reuse and not os.environ.get("GRIDFC_OFFLINE"):
        if f.exists():
            try:
                return pickle.loads(f.read_bytes())
            except Exception:
                pass
        mdl.fit(ds, train_end)
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(pickle.dumps(mdl))
        except Exception:
            f.unlink(missing_ok=True)
        return mdl
    return mdl.fit(ds, train_end)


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


BASELINE, OLD_BEST, REE = "openstef_xgboost_2016", "best", "ree_prevista"
OLD_TEST = ("2025-07", "2026-11")     # the window of the earlier single-shot test (854.7 / 480.5 / 256.8 MW)


def nested_frame(start, end, pool=None, workers=4, verbose=True) -> pd.DataFrame:
    """Hourly frame y / openstef / gridfc_old / gridfc / ree_prevista for the scored months (cached pieces)."""
    from . import nested
    from .zoo import POOL
    ds = load_dataset()
    pool = list(pool or POOL)
    scored = pd.period_range(start, end, freq="M")
    nested.ensure_preds([BASELINE, OLD_BEST, REE], scored, workers, verbose)
    refs = nested.candidate_frame([BASELINE, OLD_BEST, REE], scored, ds)
    p, W, L = nested.nested_blend(pool, start, end, ds, workers=workers, verbose=verbose)
    df = pd.DataFrame({"y": ds.y_raw.where(ds.valid), "openstef": refs[BASELINE], "gridfc_old": refs[OLD_BEST],
                       "gridfc": p, "ree_prevista": refs[REE]}).reindex(p.index)
    nested.OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(nested.OUT / "frame.parquet")
    W.assign(window_months=L).to_csv(nested.OUT / "weights.csv")
    return df


def nested_report(df: pd.DataFrame, label: str, cols=("gridfc", "openstef", "gridfc_old", "ree_prevista")) -> str:
    from .stats import diebold_mariano, weekly_block_bootstrap
    d = df.dropna()
    ae = d.drop(columns="y").sub(d["y"], axis=0).abs()[list(cols)]
    bs = weekly_block_bootstrap(ae)
    out = [f"\n=== nested backtest {label}: {len(d)} common hours (of {len(df)}), blackout days excluded ===",
           f"{'model':14s} {'MAE':>7s} {'95% CI (weekly block bootstrap)':>32s} {'MAPE':>6s}  gridfc minus model: diff [95% CI], DM stat, p"]
    for c in ae.columns:
        b = bs[c]
        line = f"{c:14s} {b['mae']:7.1f} {'[%.1f, %.1f]' % (b['lo'], b['hi']):>32s} {(ae[c] / d['y']).mean() * 100:5.2f}%"
        if c != "gridfc":
            dm = diebold_mariano(ae["gridfc"], ae[c])
            line += f"  {-b['diff_vs_first']:+7.1f} [{-b['diff_hi']:+.1f}, {-b['diff_lo']:+.1f}]  DM {dm['dm']:+.2f}  p={dm['p']:.2g}"
        out.append(line)
    return "\n".join(out)


def main_nested(a):
    df = nested_frame(a.__dict__["from"], a.to, a.pool.split(",") if a.pool else None, a.workers)
    print(nested_report(df, f"{a.__dict__['from']}..{a.to}"))
    old = df[(df.index >= pd.Timestamp(OLD_TEST[0], tz="Europe/Madrid")) & (df.index < (pd.Period(OLD_TEST[1]) + 1).start_time.tz_localize("Europe/Madrid"))]
    if len(old) and len(old) < len(df):
        print(nested_report(old, f"{OLD_TEST[0]}..{OLD_TEST[1]} (window of the earlier single-shot test)"))
    if not a.no_monthly:
        from .stats import breakdowns
        d = df.dropna()
        b = breakdowns(d.drop(columns="y").sub(d["y"], axis=0).abs())
        for k, t in (("month", "MAE (MW) by month"), ("hour", "MAE (MW) by local hour"), ("daytype", "MAE (MW) by day type")):
            print(f"\n{t}\n{b[k].round(0).to_string()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", choices=["walk", "nested"], default="walk")
    ap.add_argument("--from", default="2021-04", help="first scored month (nested)")
    ap.add_argument("--to", default="2026-11", help="last scored month (nested)")
    ap.add_argument("--pool", help="nested: comma separated candidates (default gridfc.zoo.POOL)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", help="comma separated registry names")
    ap.add_argument("--test", action="store_true", help="ALSO score the test split (final run only)")
    ap.add_argument("--fresh", action="store_true", help="ignore cached predictions")
    ap.add_argument("--no-monthly", action="store_true")
    a = ap.parse_args()
    if a.protocol == "nested":
        return main_nested(a)
    names = a.model.split(",")
    for split in ["val"] + (["test"] if a.test else []):
        df, mon = evaluate(names, split, allow_test=a.test, fresh=a.fresh)
        print(f"\n=== {split}: {SPLITS[split][0]} .. {SPLITS[split][1]} (walk-forward, blackout days excluded) ===")
        print(df.round({"mae": 1, "mape": 3, "bias": 1}).to_string(index=False))
        if not a.no_monthly:
            print("\nMAE (MW) by month"); print(mon.round(0).to_string())


if __name__ == "__main__":
    main()
