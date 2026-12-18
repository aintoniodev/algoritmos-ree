"""Daily-recalibrated LEAR on the Belgian day-ahead market (Lago et al. 2021).

Resumable: each chunk of days is written atomically to
data/omie/rivals/results/lear/<window>/chunk_<idx>.csv and skipped on restart.
At most 3 worker processes; each runs with BLAS/OpenMP threads fixed to 1.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LEAR_WINDOWS, RESULTS, load_split  # noqa: E402

CHUNK_DAYS = 7
MAX_WORKERS = 3

_DF = None


def _init_worker():
    global _DF
    for _v in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[_v] = "1"
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)
    import pandas as _pd

    _train, _test = load_split()
    _DF = _pd.concat([_train, _test], axis=0)


def _run_chunk(args):
    window, chunk_idx, dates = args
    import numpy as np
    import pandas as pd
    from epftoolbox.models import LEAR

    out_dir = RESULTS / "lear" / f"cw{window}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"chunk_{chunk_idx:04d}.csv"
    if out_path.exists():
        return window, chunk_idx, 0.0, "cached"

    t0 = time.time()
    model = LEAR(calibration_window=window)
    rows = []
    for date in dates:
        date = pd.Timestamp(date)
        end = date + pd.Timedelta(hours=23)
        data_available = _DF.loc[:end, :].copy()
        data_available.loc[date:end, "Price"] = np.nan
        yp = model.recalibrate_and_forecast_next_day(df=data_available, next_day_date=date, calibration_window=window)
        rows.append([date] + list(np.asarray(yp).reshape(-1)))
    cols = ["date"] + [f"h{k}" for k in range(24)]
    frame = pd.DataFrame(rows, columns=cols)
    tmp = out_path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(out_path)
    return window, chunk_idx, time.time() - t0, "done"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", default=",".join(map(str, LEAR_WINDOWS)))
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument(
        "--max-chunks", type=int, default=None, help="stop after this many newly computed chunks (testing)"
    )
    args = parser.parse_args()
    windows = [int(w) for w in args.windows.split(",")]

    _, df_test = load_split()
    dates = list(df_test.index[::24])
    assert len(dates) == 728, len(dates)

    tasks = []
    for w in windows:
        for idx in range(0, len(dates), CHUNK_DAYS):
            chunk = [str(d) for d in dates[idx : idx + CHUNK_DAYS]]
            cidx = idx // CHUNK_DAYS
            out_path = RESULTS / "lear" / f"cw{w}" / f"chunk_{cidx:04d}.csv"
            if not out_path.exists():
                tasks.append((w, cidx, chunk))
    print(f"LEAR tasks remaining: {len(tasks)} chunks of {CHUNK_DAYS} days", flush=True)
    if not tasks:
        return

    done = 0
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futures = [ex.submit(_run_chunk, t) for t in tasks]
        for fut in as_completed(futures):
            w, cidx, secs, status = fut.result()
            done += 1
            print(
                f"[{done}/{len(tasks)}] cw{w} chunk {cidx} {status} {secs:.1f}s elapsed {time.time() - t_start:.1f}s",
                flush=True,
            )
            if args.max_chunks is not None and done >= args.max_chunks:
                for f in futures:
                    f.cancel()
                break


if __name__ == "__main__":
    main()
