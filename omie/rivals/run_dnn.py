"""Daily-recalibrated DNN on the Belgian day-ahead market (Lago et al. 2021).

Uses the published hyperparameter trials files from the pinned epftoolbox
commit. Resumable chunked output under data/omie/rivals/results/dnn/nl<k>/.
At most 3 worker processes with TensorFlow/BLAS threads fixed to 1.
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
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DNN_LAYERS, HYPERPARAMS, RESULTS, load_split  # noqa: E402

CHUNK_DAYS = 1
MAX_WORKERS = 3
SAMPLE_STEP = 12  # fixed a priori: every 12th test day starting 2015-01-04
# DNN 1..4 in the paper correspond to the four published hyperparameter files.
DNN_CONFIGS = {
    1: {"nlayers": 2, "shuffle_train": 1, "data_augmentation": 0},
    2: {"nlayers": 2, "shuffle_train": 1, "data_augmentation": 1},
    3: {"nlayers": 2, "shuffle_train": 2, "data_augmentation": 0},
    4: {"nlayers": 2, "shuffle_train": 2, "data_augmentation": 1},
}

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", default=",".join(map(str, DNN_LAYERS)))
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument(
        "--sample-step", type=int, default=None, help="use every Nth test day (declared sample); omit for full 2 years"
    )
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--tag", default=None, help="output subdirectory suffix (e.g. sample12) to keep runs separate")
    args = parser.parse_args()
    layers = [int(x) for x in args.layers.split(",")]

    _, df_test = load_split()
    dates = list(df_test.index[::24])
    assert len(dates) == 728, len(dates)
    selected = dates[:: args.sample_step] if args.sample_step else dates
    selected = [str(d) for d in selected]

    tag = args.tag or (f"sample{args.sample_step}" if args.sample_step else "full")
    tasks = []
    for nl in layers:
        for cidx, d in enumerate(selected):
            out_path = RESULTS / "dnn" / f"nl{nl}" / tag / f"chunk_{cidx:04d}.csv"
            if not out_path.exists():
                tasks.append((nl, cidx, [d]))
    print(f"DNN tasks remaining: {len(tasks)} days, tag={tag}, dates={len(selected)}", flush=True)
    if not tasks:
        return

    done = 0
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futures = [ex.submit(_run_chunk_with_tag, t, tag) for t in tasks]
        for fut in as_completed(futures):
            nl, cidx, secs, status = fut.result()
            done += 1
            print(
                f"[{done}/{len(tasks)}] nl{nl} day {cidx} {status} {secs:.1f}s elapsed {time.time() - t_start:.1f}s",
                flush=True,
            )
            if args.max_chunks is not None and done >= args.max_chunks:
                for f in futures:
                    f.cancel()
                break


def _patch_keras3():
    """Compatibility shims for Keras 3 used by epftoolbox's DNN code.

    epftoolbox passes the Keras-2 keyword ``batch_input_shape`` to Dense and
    ``lr`` to Adam; Keras 3 removed/renamed them. The model architecture and
    values are unchanged.
    """
    import epftoolbox.models._dnn as dnn_mod
    import tensorflow.keras as kr

    orig_dense = kr.layers.Dense

    def dense_compat(*args, **kwargs):
        kwargs.pop("batch_input_shape", None)
        return orig_dense(*args, **kwargs)

    dnn_mod.Dense = dense_compat
    orig_format = dnn_mod.format_best_trial

    def format_compat(trial):
        hp = orig_format(trial)
        if isinstance(hp.get("init"), str) and hp["init"] == "Orthogonal":
            hp["init"] = "orthogonal"
        return hp

    dnn_mod.format_best_trial = format_compat
    orig_adam = kr.optimizers.Adam

    def adam_compat(*args, **kwargs):
        if "lr" in kwargs and "learning_rate" not in kwargs:
            kwargs["learning_rate"] = kwargs.pop("lr")
        return orig_adam(*args, **kwargs)

    kr.optimizers.Adam = adam_compat


def _run_chunk_with_tag(args, tag):
    nlayers, chunk_idx, dates = args
    import numpy as np
    import pandas as pd
    from epftoolbox.models import DNN

    _patch_keras3()

    out_dir = RESULTS / "dnn" / f"nl{nlayers}" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"chunk_{chunk_idx:04d}.csv"
    t0 = time.time()
    cfg = DNN_CONFIGS[nlayers]
    model = DNN(
        experiment_id=1,
        path_hyperparameter_folder=str(HYPERPARAMS),
        nlayers=cfg["nlayers"],
        dataset="BE",
        years_test=2,
        shuffle_train=cfg["shuffle_train"],
        data_augmentation=cfg["data_augmentation"],
        calibration_window=4,
    )
    rows = []
    for date in dates:
        date = pd.Timestamp(date)
        end = date + pd.Timedelta(hours=23)
        data_available = _DF.loc[:end, :].copy()
        data_available.loc[date:end, "Price"] = np.nan
        yp = np.asarray(model.recalibrate_and_forecast_next_day(df=data_available, next_day_date=date)).reshape(-1)
        rows.append([date] + list(yp))
    cols = ["date"] + [f"h{k}" for k in range(24)]
    frame = pd.DataFrame(rows, columns=cols)
    tmp = out_path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(out_path)
    return nlayers, chunk_idx, time.time() - t0, "done"


if __name__ == "__main__":
    main()
