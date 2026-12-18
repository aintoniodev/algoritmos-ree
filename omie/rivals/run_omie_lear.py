"""7-day Spanish OMIE LEAR rivals rebuilt at every Sunday issue.

Per lead (1..7) and local hour (0..23): asinh-median/MAD (Invariant as in
epftoolbox), LassoLarsIC(AIC) alpha then Lasso, calibration windows
56/84/1092/1456 days; the reported LEAR is the equal-weight ensemble mean of
the four windows. Resumable: one cached parquet per issue under
data/omie/rivals/results/omie/lear/.
"""

from __future__ import annotations

import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

WINDOWS = [56, 84, 1092, 1456]
MAX_WORKERS = 3

_G = {}


def _invariant_fit(X: np.ndarray):
    med = np.median(X, axis=0)
    mad = 1.4826 * np.median(np.abs(X - med), axis=0)
    den = np.where(mad > 1e-9, mad, 1.0)
    return med, den


def _invariant_apply(X: np.ndarray, med: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.arcsinh((X - med) / den)


def _init_worker():
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)
    from omie_common import feature_columns, load_features

    train, ev, n_tr, n_ev = load_features()
    fcols = feature_columns(train)
    # per (lead, hour) training arrays sorted by origin
    tr = {}
    ev_map = {}
    train = train.sort_values("origin")
    ev = ev.sort_values("origin")
    for lead in range(1, 8):
        for h in range(24):
            t = train[(train["lead"] == lead) & (train["hour"] == h)]
            ok = t["target_price"].notna().to_numpy()
            tr[(lead, h)] = {
                "origins": t["origin"].to_numpy()[ok],
                "targets": t["target"].to_numpy()[ok],
                "y": t["target_price"].to_numpy(dtype="float64")[ok],
                "X": t[fcols].to_numpy(dtype="float64")[ok],
            }
            e = ev[(ev["lead"] == lead) & (ev["hour"] == h)].sort_values("origin")
            ev_map[(lead, h)] = {
                "origins": e["origin"].to_numpy(),
                "X": e[fcols].to_numpy(dtype="float64"),
            }
    _G["tr"] = tr
    _G["ev"] = ev_map
    print(f"worker loaded features; weather NaNs filled train={n_tr} eval={n_ev}", flush=True)


def _forecast_issue(origin_str: str) -> tuple[str, float, str]:

    import warnings

    import numpy as np
    import pandas as pd
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import Lasso, LassoLarsIC

    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    from omie_common import OMIE_RESULTS, forecast_rows

    origin = pd.Timestamp(origin_str)
    out_dir = OMIE_RESULTS / "lear"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"issue_{origin.date()}.parquet"
    if out_path.exists():
        return origin_str, 0.0, "cached"
    t0 = time.time()
    tr = _G["tr"]
    ev_map = _G["ev"]
    mat = np.zeros((7, 24))
    for lead in range(1, 8):
        # issue row
        eo = ev_map[(lead, 0)]["origins"]
        pos = int(np.where(eo == np.datetime64(origin))[0][0])
        for h in range(24):
            d = tr[(lead, h)]
            origins = d["origins"]
            targets = d["targets"]
            y_all = d["y"]
            X_all = d["X"]
            Xtest = ev_map[(lead, h)]["X"][pos : pos + 1]
            preds = []
            for W in WINDOWS:
                # origins in [origin - W, origin - lead], targets <= origin
                lo = np.searchsorted(origins, np.datetime64(origin - pd.Timedelta(days=W)), side="left")
                hi = np.searchsorted(origins, np.datetime64(origin - pd.Timedelta(days=lead)), side="right")
                # enforce target <= issue day and finite target
                idx = np.arange(lo, hi)
                idx = idx[(targets[idx] <= np.datetime64(origin)) & np.isfinite(y_all[idx])]
                X = X_all[idx]
                y = y_all[idx]
                mx, dx = _invariant_fit(X)
                Xs = _invariant_apply(X, mx, dx)
                my = np.median(y)
                dy = 1.4826 * np.median(np.abs(y - my))
                if dy <= 1e-9:
                    dy = 1.0
                ys = np.arcsinh((y - my) / dy)
                lars = LassoLarsIC(criterion="aic", max_iter=2500)
                lars.fit(Xs, ys)
                alpha = lars.alpha_
                lasso = Lasso(max_iter=2500, alpha=alpha)
                lasso.fit(Xs, ys)
                Xt = _invariant_apply(Xtest, mx, dx)
                yp_s = float(lasso.predict(Xt)[0])
                yp = np.sinh(yp_s) * dy + my
                preds.append(yp)
            mat[lead - 1, h] = float(np.mean(preds))
    frame = forecast_rows(origin, mat)
    tmp = out_path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(out_path)
    return origin_str, time.time() - t0, "done"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--issues", default=None, help="comma list or start:end dates; default all 101 Sundays")
    parser.add_argument("--max-issues", type=int, default=None)
    args = parser.parse_args()

    import pandas as pd
    from omie_common import EVAL_ORIGINS, FORECAST_OUT, OMIE_RESULTS, write_forecast_parquet

    origins = list(EVAL_ORIGINS)
    if args.issues:
        if ":" in args.issues:
            a, b = args.issues.split(":")
            origins = [o for o in origins if pd.Timestamp(a) <= o <= pd.Timestamp(b)]
        else:
            wanted = {pd.Timestamp(x) for x in args.issues.split(",")}
            origins = [o for o in origins if o in wanted]
    if args.max_issues is not None:
        origins = origins[: args.max_issues]

    out_dir = OMIE_RESULTS / "lear"
    tasks = [str(o.date()) for o in origins if not (out_dir / f"issue_{o.date()}.parquet").exists()]
    print(f"LEAR OMIE tasks remaining: {len(tasks)} of {len(origins)}", flush=True)
    if tasks:
        done = 0
        t_start = time.time()
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
            futures = [ex.submit(_forecast_issue, t) for t in tasks]
            for fut in as_completed(futures):
                d, secs, status = fut.result()
                done += 1
                print(
                    f"[{done}/{len(tasks)}] {d} {status} {secs:.1f}s elapsed {time.time() - t_start:.1f}s", flush=True
                )
    frames = []
    for o in EVAL_ORIGINS:
        p = out_dir / f"issue_{o.date()}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
        else:
            print(f"missing issue {o.date()}; not writing final parquet", flush=True)
            return
    write_forecast_parquet(frames, FORECAST_OUT / "lear.parquet")


if __name__ == "__main__":
    main()
