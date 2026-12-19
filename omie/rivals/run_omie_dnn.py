"""7-day Spanish OMIE DNN rivals rebuilt at every Sunday issue (epftoolbox DNN).

Per lead k (1..7) one 24-output network predicts the 24 local hours of the
target day from the flattened 24 hourly rows of omie.dataset.build features.
Four nets ensemble as in Lago et al. (2021). Hyperparameters are selected only
on validation issues before 2025-01-05 with a fixed trial budget. Resumable:
one cached parquet per issue under data/omie/rivals/results/omie/dnn/.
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
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MAX_WORKERS = 3
CW_DAYS = 1456  # 4 * 364 days, as epftoolbox DNN calibration_window=4
VAL_ISSUES = ["2024-12-08", "2024-12-15", "2024-12-22"]
VAL_LEADS = [1, 4, 7]
TRIALS = [
    {
        "neurons": [100, 100],
        "dropout": 0.0,
        "bn": False,
        "lr": 1e-3,
        "act": "relu",
        "sx": "Invariant",
        "sy": "Invariant",
    },
    {
        "neurons": [100, 100],
        "dropout": 0.2,
        "bn": False,
        "lr": 1e-3,
        "act": "relu",
        "sx": "Invariant",
        "sy": "Invariant",
    },
    {"neurons": [100, 50], "dropout": 0.0, "bn": True, "lr": 1e-3, "act": "relu", "sx": "Std", "sy": "Std"},
    {
        "neurons": [100, 100],
        "dropout": 0.1,
        "bn": False,
        "lr": 1e-3,
        "act": "LeakyReLU",
        "sx": "Median",
        "sy": "Median",
    },
    {"neurons": [50, 50], "dropout": 0.0, "bn": False, "lr": 1e-3, "act": "relu", "sx": "Invariant", "sy": "Invariant"},
    {
        "neurons": [100, 100],
        "dropout": 0.3,
        "bn": False,
        "lr": 1e-3,
        "act": "relu",
        "sx": "Invariant",
        "sy": "Invariant",
    },
    {"neurons": [100, 100], "dropout": 0.1, "bn": True, "lr": 1e-3, "act": "relu", "sx": "Std", "sy": "Std"},
    {
        "neurons": [50, 50],
        "dropout": 0.2,
        "bn": False,
        "lr": 3e-4,
        "act": "LeakyReLU",
        "sx": "Invariant",
        "sy": "Invariant",
    },
    {"neurons": [100, 50], "dropout": 0.1, "bn": False, "lr": 1e-3, "act": "tanh", "sx": "Median", "sy": "Median"},
    {"neurons": [128, 64], "dropout": 0.1, "bn": True, "lr": 1e-3, "act": "relu", "sx": "Invariant", "sy": "Invariant"},
    {"neurons": [100, 100], "dropout": 0.0, "bn": True, "lr": 3e-4, "act": "relu", "sx": "Invariant", "sy": "Median"},
    {"neurons": [50, 50], "dropout": 0.0, "bn": False, "lr": 1e-3, "act": "relu", "sx": "Std", "sy": "Std"},
]

_G = {}


def _patch_keras3():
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


def _fit_scaler(X, kind):
    if kind == "No":
        return None
    if kind == "Std":
        mu = np.mean(X, axis=0)
        sd = np.std(X, axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        return (mu, sd)
    if kind in ("Median", "Invariant"):
        med = np.median(X, axis=0)
        mad = 1.4826 * np.median(np.abs(X - med), axis=0)
        mad = np.where(mad > 1e-9, mad, 1.0)
        return (med, mad)
    if kind == "Norm":
        lo = np.min(X, axis=0)
        hi = np.max(X, axis=0)
        rng = np.where(hi - lo > 1e-12, hi - lo, 1.0)
        return (lo, rng)
    if kind == "Norm1":
        lo = np.min(X, axis=0)
        hi = np.max(X, axis=0)
        rng = np.where(hi - lo > 1e-12, hi - lo, 1.0)
        return (lo, rng)
    raise ValueError(kind)


def _apply_scaler(X, kind, sc):
    if kind == "No":
        return X
    a, b = sc
    if kind == "Std":
        return (X - a) / b
    if kind == "Median":
        return (X - a) / b
    if kind == "Invariant":
        return np.arcsinh((X - a) / b)
    if kind == "Norm":
        return (X - a) / b
    if kind == "Norm1":
        return 2.0 * (X - a) / b - 1.0
    raise ValueError(kind)


def _inverse_scaler(Y, kind, sc):
    if kind == "No":
        return Y
    a, b = sc
    if kind == "Std":
        return Y * b + a
    if kind == "Median":
        return Y * b + a
    if kind == "Invariant":
        return np.sinh(Y) * b + a
    if kind == "Norm":
        return Y * b + a
    if kind == "Norm1":
        return (Y + 1.0) / 2.0 * b + a
    raise ValueError(kind)


def _init_worker():
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)
    import pandas as pd
    from omie_common import feature_columns, load_features

    train, ev, n_tr, n_ev = load_features()
    fcols = feature_columns(train)
    ncols = len(fcols)
    origins = np.sort(pd.DatetimeIndex(train["origin"].unique()))
    ev_origins = np.sort(pd.DatetimeIndex(ev["origin"].unique()))
    X_tr, y_tr, X_ev = {}, {}, {}
    for lead in range(1, 8):
        sub = train[train["lead"] == lead].sort_values(["origin", "hour"])
        assert len(sub) == len(origins) * 24, (lead, len(sub), len(origins))
        X_tr[lead] = sub[fcols].to_numpy(dtype=np.float32).reshape(len(origins), 24 * ncols)
        y_tr[lead] = sub["target_price"].to_numpy(dtype=np.float32).reshape(len(origins), 24)
        se = ev[ev["lead"] == lead].sort_values(["origin", "hour"])
        assert len(se) == len(ev_origins) * 24, (lead, len(se), len(ev_origins))
        X_ev[lead] = se[fcols].to_numpy(dtype=np.float32).reshape(len(ev_origins), 24 * ncols)
    # actual local-day price matrix for validation targets
    pr = train[["target", "hour", "target_price"]].drop_duplicates(["target", "hour"])
    price_mat = pr.pivot(index="target", columns="hour", values="target_price")
    _G.update(
        {
            "origins": origins,
            "ev_origins": ev_origins,
            "X_tr": X_tr,
            "y_tr": y_tr,
            "X_ev": X_ev,
            "price_mat": price_mat,
            "origins_np": pd.DatetimeIndex(origins).values.astype("datetime64[D]"),
            "ev_origins_np": pd.DatetimeIndex(ev_origins).values.astype("datetime64[D]"),
        }
    )
    print(f"worker loaded features; weather NaNs filled train={n_tr} eval={n_ev}", flush=True)


def _train_inputs(origin, lead):
    origins = _G["origins_np"]
    o = np.datetime64(origin)
    lo = np.searchsorted(origins, o - np.timedelta64(CW_DAYS, "D"), side="left")
    hi = np.searchsorted(origins, o, side="right") - lead  # target = origin + lead <= issue day
    X = _G["X_tr"][lead][lo:hi]
    y = _G["y_tr"][lead][lo:hi]
    ok = np.isfinite(y).all(axis=1)
    return X[ok], y[ok]


def _shuffle_split(X, y, seed, val_frac=0.25):
    n = X.shape[0]
    n_val = int(val_frac * n)
    rng = np.random.RandomState(seed)
    idx = np.arange(n)
    weeks = idx[::7].copy()
    rng.shuffle(weeks)
    order = [i + j for i in weeks for j in range(7) if i + j < n]
    order = np.asarray(order, dtype=int)
    assert len(order) == n
    X, y = X[order], y[order]
    n_tr = n - n_val
    return X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:]


def _train_predict(trial_idx, origin, lead, Xtest_rows, seed=None):
    from epftoolbox.models._dnn import DNNModel

    _patch_keras3()
    cfg = TRIALS[trial_idx]
    X, y = _train_inputs(origin, lead)
    seed = (1000 + trial_idx * 17) if seed is None else seed
    Xtr, Ytr, Xva, Yva = _shuffle_split(X, y, seed)
    Xtr = Xtr.astype("float64")
    Xva = Xva.astype("float64")
    Ytr = Ytr.astype("float64")
    Yva = Yva.astype("float64")
    Xte = np.asarray(Xtest_rows, dtype="float64")[None, :]
    sX = _fit_scaler(Xtr, cfg["sx"])
    Xtr_s = _apply_scaler(Xtr, cfg["sx"], sX)
    Xva_s = _apply_scaler(Xva, cfg["sx"], sX)
    Xte_s = _apply_scaler(Xte, cfg["sx"], sX)
    sY = _fit_scaler(Ytr, cfg["sy"])
    Ytr_s = _apply_scaler(Ytr, cfg["sy"], sY).astype("float32")
    Yva_s = _apply_scaler(Yva, cfg["sy"], sY).astype("float32")
    import random

    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf

    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    model = DNNModel(
        neurons=cfg["neurons"],
        n_features=X.shape[1],
        outputShape=24,
        dropout=cfg["dropout"],
        batch_normalization=cfg["bn"],
        lr=cfg["lr"],
        verbose=False,
        optimizer="adam",
        activation=cfg["act"],
        epochs_early_stopping=20,
        scaler=None,
        loss="mae",
        regularization=None,
        lambda_reg=0,
        initializer="glorot_uniform",
    )
    from tensorflow.keras.callbacks import EarlyStopping

    es = EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True, mode="min")
    model.model.fit(
        Xtr_s.astype("float32"),
        Ytr_s,
        validation_data=(Xva_s.astype("float32"), Yva_s),
        epochs=1000,
        batch_size=192,
        verbose=0,
        shuffle=True,
        callbacks=[es],
    )
    yp = np.asarray(model.predict(Xte_s.astype("float32"))).reshape(1, 24)[0]
    yp = _inverse_scaler(yp.reshape(1, -1), cfg["sy"], sY)[0]
    try:
        model.clear_session()
    except Exception:  # noqa: BLE001, S110
        pass
    return yp


def _search_task(task):
    trial_idx, issue, lead = task
    import pandas as pd

    t0 = time.time()
    # validation issues are not in EVAL_ORIGINS: locate their day input from training table
    # origins are all calendar days, so index validation origin in the training origin array
    o = np.datetime64(issue)
    pos = int(np.where(_G["origins_np"] == o)[0][0])
    Xtest = _G["X_tr"][lead][pos]
    yp = _train_predict(trial_idx, issue, lead, Xtest)
    target_dates = pd.date_range(pd.Timestamp(issue) + pd.Timedelta(days=lead), periods=1)[0]
    actual = _G["price_mat"].loc[target_dates].to_numpy(dtype="float64").reshape(24)
    mae = float(np.mean(np.abs(yp - actual)))
    return trial_idx, issue, lead, mae, time.time() - t0


def _issue_task(origin_str):
    import pandas as pd
    from omie_common import OMIE_RESULTS, forecast_rows

    origin = origin_str
    out_dir = OMIE_RESULTS / "dnn"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"issue_{origin}.parquet"
    if out_path.exists():
        return origin, 0.0, "cached"
    t0 = time.time()
    selected = json.loads((OMIE_RESULTS / "dnn_search" / "selected.json").read_text())
    trials = selected["ensemble_trials"]
    ev_origins_np = _G["ev_origins_np"]
    pos = int(np.where(ev_origins_np == np.datetime64(origin))[0][0])
    mat = np.zeros((7, 24))
    for lead in range(1, 8):
        Xtest = _G["X_ev"][lead][pos]
        preds = []
        for j, trial_idx in enumerate(trials):
            seed = 5000 + j * 31
            preds.append(_train_predict(trial_idx, origin, lead, Xtest, seed=seed))
        mat[lead - 1, :] = np.mean(preds, axis=0)
    frame = forecast_rows(pd.Timestamp(origin), mat)
    tmp = out_path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(out_path)
    return origin, time.time() - t0, "done"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["search", "issues"], required=True)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--issues", default=None)
    parser.add_argument("--max-issues", type=int, default=None)
    args = parser.parse_args()

    import pandas as pd
    from omie_common import EVAL_ORIGINS, FORECAST_OUT, OMIE_RESULTS, write_forecast_parquet

    if args.mode == "search":
        sdir = OMIE_RESULTS / "dnn_search"
        sdir.mkdir(parents=True, exist_ok=True)
        tasks = []
        for ti in range(len(TRIALS)):
            for issue in VAL_ISSUES:
                for lead in VAL_LEADS:
                    p = sdir / f"trial_{ti:02d}_{issue}_l{lead}.json"
                    if not p.exists():
                        tasks.append((ti, issue, lead))
        print(f"DNN search tasks remaining: {len(tasks)}", flush=True)
        if tasks:
            done = 0
            t0 = time.time()
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
                futs = [ex.submit(_search_task, t) for t in tasks]
                for fut in as_completed(futs):
                    ti, issue, lead, mae, secs = fut.result()
                    p = sdir / f"trial_{ti:02d}_{issue}_l{lead}.json"
                    p.write_text(json.dumps({"trial": ti, "issue": issue, "lead": lead, "mae": mae, "secs": secs}))
                    done += 1
                    print(
                        f"[{done}/{len(tasks)}] trial {ti} {issue} l{lead} MAE {mae:.2f} {secs:.1f}s elapsed {time.time() - t0:.0f}s",
                        flush=True,
                    )
        scores = {}
        for ti in range(len(TRIALS)):
            vals = []
            for issue in VAL_ISSUES:
                for lead in VAL_LEADS:
                    p = sdir / f"trial_{ti:02d}_{issue}_l{lead}.json"
                    vals.append(json.loads(p.read_text())["mae"])
            scores[ti] = float(np.mean(vals))
        order = sorted(scores, key=lambda k: scores[k])
        selected = {
            "validation_issues": VAL_ISSUES,
            "validation_leads": VAL_LEADS,
            "trial_scores": {str(k): v for k, v in scores.items()},
            "ranked_trials": order,
            "ensemble_trials": order[:4],
            "trials": TRIALS,
        }
        (sdir / "selected.json").write_text(json.dumps(selected, indent=2))
        print("search scores:", scores, "ensemble:", order[:4], flush=True)
        return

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
    out_dir = OMIE_RESULTS / "dnn"
    tasks = [str(o.date()) for o in origins if not (out_dir / f"issue_{o.date()}.parquet").exists()]
    print(f"DNN OMIE tasks remaining: {len(tasks)} of {len(origins)}", flush=True)
    if tasks:
        done = 0
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
            futs = [ex.submit(_issue_task, t) for t in tasks]
            for fut in as_completed(futs):
                d, secs, status = fut.result()
                done += 1
                print(f"[{done}/{len(tasks)}] {d} {status} {secs:.1f}s elapsed {time.time() - t0:.0f}s", flush=True)
    frames = []
    for o in EVAL_ORIGINS:
        p = out_dir / f"issue_{o.date()}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
        else:
            print(f"missing issue {o.date()}; not writing final parquet", flush=True)
            return
    write_forecast_parquet(frames, FORECAST_OUT / "dnn.parquet")


if __name__ == "__main__":
    main()
