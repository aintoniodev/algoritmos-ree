"""Nested walk-forward backtest, bands, vintage proof and report for omie.model.

Candidate forecasts for every Sunday issue are produced walk-forward from data before that issue and
cached per issue in data/omie/cache/ours/.  Every choice at an issue (ridge alpha per window,
asinh on/off, window weights / best single window, OMIP weekly-level adjustment) is made only from
earlier issues.  Outputs live in data/omie/forecasts/ours*.parquet and ours_report.md.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from omie import dataset as ds
from omie import model, xmodel
from omie.bands import aci_bands, band_report
from omie.data import DATA
from omie.metrics import (
    _fmt,
    _md_table,
    align,
    goal,
    mae_metrics,
    report,
)

TZ = ds.TZ
FORECASTS = DATA / "forecasts"
CACHE = DATA / "cache" / "ours"
CACHE_X = DATA / "cache" / "ours_x"
CAND_START = "2023-01-01"
WARM_START = "2024-01-07"
EVAL_FIRST = "2025-01-05"
EVAL_LAST = "2026-12-06"
WINDOWS = model.WINDOWS
ALPHAS = model.ALPHAS
TRANSFORMS = model.TRANSFORMS
BAND_ALPHA = 0.2
BAND_GAMMA = 0.05
BAND_SPAN = 4.0
BAND_MIN_SCALE = 1.0

_PANEL: dict | None = None


def sundays(start: str | pd.Timestamp, end: str | pd.Timestamp) -> list[pd.Timestamp]:
    s = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="7D")
    # ensure Sundays
    return [pd.Timestamp(d) for d in s if pd.Timestamp(d).day_of_week == 6]


def _cache_file(cache_dir: Path, origin: pd.Timestamp) -> Path:
    return cache_dir / f"{pd.Timestamp(origin).strftime('%Y-%m-%d')}.npz"


def _key_to_str(key: tuple) -> str:
    name, alpha, tr = key
    return f"{name}|{alpha:g}|{tr}"


def _str_to_key(s: str) -> tuple:
    name, alpha, tr = s.split("|")
    return (name, float(alpha), tr)


def _fit_and_save(origin: pd.Timestamp) -> pd.Timestamp:
    assert _PANEL is not None
    cache_dir = Path(_WORKER_CACHE[0])  # type: ignore[name-defined]
    cand = model.forecast_candidates(_PANEL, origin, windows=WINDOWS, alphas=ALPHAS, transforms=TRANSFORMS, **_CAND_KW)
    path = _cache_file(cache_dir, origin)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **{_key_to_str(k): v for k, v in cand.items()})
    os.replace(tmp, path)
    return origin


_WORKER_CACHE: list[str] = [""]
_CAND_KW: dict = {}


def _load_candidates(cache_dir: Path, origin: pd.Timestamp) -> dict[tuple, np.ndarray]:
    z = np.load(_cache_file(cache_dir, origin))
    return {_str_to_key(k): z[k].copy() for k in z.files}


def ensure_candidates(
    panel: dict,
    origins: list[pd.Timestamp],
    cache_dir: Path = CACHE,
    workers: int = 1,
    cand_kwargs: dict | None = None,
) -> dict[pd.Timestamp, dict[tuple, np.ndarray]]:
    """Compute missing issue candidates in parallel workers, cached per issue (resumable).

    ``cand_kwargs`` go to `model.forecast_candidates` (empty for the PREREG-precio model); each variant needs
    its own ``cache_dir``.
    """
    global _PANEL
    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [o for o in origins if not _cache_file(cache_dir, o).exists()]
    if missing:
        _PANEL = panel
        _CAND_KW.clear()
        _CAND_KW.update(cand_kwargs or {})
        _WORKER_CACHE[0] = str(cache_dir)
        if workers <= 1:
            for i, o in enumerate(missing, 1):
                _fit_and_save(o)
                if i % 10 == 0 or i == len(missing):
                    print(f"[candidates] {i}/{len(missing)} {o.date()}", flush=True)
        else:
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=min(3, workers)) as pool:
                for i, o in enumerate(pool.imap_unordered(_fit_and_save, missing), 1):
                    if i % 10 == 0 or i == len(missing):
                        print(f"[candidates] {i}/{len(missing)} {o.date()}", flush=True)
    return {o: _load_candidates(cache_dir, o) for o in origins}


def actual_grid(actual_mat: np.ndarray, day_idx: dict, origin: pd.Timestamp) -> np.ndarray:
    out = np.full((7, 24), np.nan, dtype="float64")
    for k in range(1, 8):
        idx = day_idx.get(origin + pd.Timedelta(days=k))
        if idx is not None:
            out[k - 1] = actual_mat[idx]
    return out


def _optimise_weights(Y: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Simplex weights minimising MAE on past issues only."""
    n_w = Y.shape[1]
    if len(A) == 0:
        return np.ones(n_w) / n_w

    def obj(w):
        r = Y @ w - A
        return float(np.mean(np.abs(r)))

    def jac(w):
        r = Y @ w - A
        return (Y.T @ np.sign(r)) / len(r)

    x0 = np.ones(n_w) / n_w
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n_w)}
    res = minimize(
        obj,
        x0,
        jac=jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_w,
        constraints=cons,
        options={"maxiter": 80, "ftol": 1e-7},
    )
    w = np.clip(res.x, 0.0, 1.0) if res.success else x0
    s = w.sum()
    if not np.isfinite(s) or s <= 0:
        return x0
    return w / s


def _select_alpha_key(cum_err: dict, trans: str, window: str, alphas: tuple[float, ...]) -> float:
    best_a = alphas[0]
    best_v = float("inf")
    for a in alphas:
        v = cum_err.get((window, float(a), trans), float("inf"))
        if v < best_v:
            best_v = v
            best_a = a
    return float(best_a)


WEEKLY_FEATURES = ["O", "A1", "A2", "A4m", "O1"]


def build_weekly_table(prices, omip: pd.DataFrame) -> pd.DataFrame:
    """Weekly actual price mean and stored OMIP settlement, indexed by week Monday."""
    p = pd.Series(prices).dropna().astype(float)
    p.index = pd.to_datetime(p.index, utc=True)
    local = pd.DatetimeIndex(p.index.tz_convert(TZ).date)
    wk = local - pd.to_timedelta(local.day_of_week, unit="D")
    wa = p.groupby(wk).mean()
    om = omip.copy()
    om.index = pd.to_datetime(om.index).normalize()
    omap = om.groupby(level=0)["settle"].last()
    a_map = {pd.Timestamp(k).normalize(): float(v) for k, v in wa.items()}
    o_map = {pd.Timestamp(k).normalize(): float(v) for k, v in omap.items()}
    keys = sorted(set(a_map) | set(o_map))
    tab = pd.DataFrame(
        {"A": [a_map.get(k, np.nan) for k in keys], "O": [o_map.get(k, np.nan) for k in keys]},
        index=pd.DatetimeIndex(keys),
    )
    if len(tab):
        tab = tab.reindex(pd.date_range(tab.index.min(), tab.index.max(), freq="W-MON"))
        tab["A1"] = tab["A"].shift(1)
        tab["A2"] = tab["A"].shift(2)
        tab["A4m"] = tab["A"].rolling(4).mean().shift(1)
        tab["O1"] = tab["O"].shift(1)
    return tab


def weekly_forecast(origin: pd.Timestamp, panel: dict, weekly_table: pd.DataFrame) -> float:
    """Ridge weekly-mean forecast fitted only on weeks strictly before the target week."""
    o = pd.Timestamp(origin).normalize()
    w = o + pd.Timedelta(days=1)
    if weekly_table is None or len(weekly_table) == 0:
        return float("nan")
    o_target = panel.get("omip_issue", {}).get((o, 1), np.nan)
    if not np.isfinite(o_target) and w in weekly_table.index:
        o_target = float(weekly_table.at[w, "O"])
    hist = weekly_table[weekly_table.index < w].dropna(subset=[*WEEKLY_FEATURES, "A"])
    row = {
        "O": o_target,
        "A1": weekly_table.at[w - pd.Timedelta(days=7), "A"]
        if (w - pd.Timedelta(days=7)) in weekly_table.index
        else np.nan,
        "A2": weekly_table.at[w - pd.Timedelta(days=14), "A"]
        if (w - pd.Timedelta(days=14)) in weekly_table.index
        else np.nan,
        "A4m": np.nanmean(
            [
                weekly_table.at[w - pd.Timedelta(days=7 * j), "A"]
                for j in range(1, 5)
                if (w - pd.Timedelta(days=7 * j)) in weekly_table.index
            ]
        ),
        "O1": weekly_table.at[w - pd.Timedelta(days=7), "O"]
        if (w - pd.Timedelta(days=7)) in weekly_table.index
        else np.nan,
    }
    target = np.array([row[c] for c in WEEKLY_FEATURES], dtype="float64")
    if len(hist) < 20 or not np.isfinite(target).all() or not np.isfinite(o_target):
        return float(o_target)
    X = hist[WEEKLY_FEATURES].to_numpy(dtype="float64")
    y = hist["A"].to_numpy(dtype="float64")
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Z = (X - mu) / sd
    z = (target - mu) / sd
    ym = float(y.mean())
    coef = np.linalg.solve(Z.T @ Z + np.eye(Z.shape[1]), Z.T @ (y - ym))
    return ym + float(z @ coef)


def _real_week_mean(origin: pd.Timestamp, arr: np.ndarray) -> float:
    frame = model.arrays_to_forecast(origin, {k: arr[k - 1] for k in range(1, 8)})
    return float(frame["yhat"].mean())


def walk_forward_select(
    origins: list[pd.Timestamp],
    cand: dict[pd.Timestamp, dict[tuple, np.ndarray]],
    panel: dict,
    eval_from: pd.Timestamp | None = None,
    weekly_table: pd.DataFrame | None = None,
) -> dict:
    """Nested selection over cached candidate forecasts.

    Processes every origin in chronological order and updates histories afterwards, so choices at
    an origin see only earlier issues.  Returns final hourly arrays, per-strategy arrays for the
    report, and selection metadata.
    """
    if eval_from is None:
        eval_from = pd.Timestamp(WARM_START)
    actual_mat = panel["actual_mat"]
    day_idx = panel["day_idx"]
    omip_issue = panel["omip_issue"]
    act = {o: actual_grid(actual_mat, day_idx, o) for o in origins}
    cum_cand_err: dict[tuple, float] = {}
    cum_opt_err: dict[str, float] = {t: 0.0 for t in TRANSFORMS}
    final_arrays: dict[pd.Timestamp, np.ndarray] = {}
    meta: dict[pd.Timestamp, dict] = {}
    strategies: dict[tuple[str, str], dict[pd.Timestamp, np.ndarray]] = {}
    singles: dict[tuple[str, str], dict[pd.Timestamp, np.ndarray]] = {}
    chosen_transform_log: list[tuple[pd.Timestamp, str]] = []
    weights_log: list[tuple[pd.Timestamp, str, list[float]]] = []
    hist_origins: list[pd.Timestamp] = []

    for o in origins:
        cur = cand[o]
        # ---------------- choose per-window alpha and window combinations per transform ----------
        per_t: dict[str, dict] = {}
        for t in TRANSFORMS:
            alphas_w = {w: _select_alpha_key(cum_cand_err, t, w, ALPHAS) for w in WINDOWS}
            cur_w = {w: cur[(w, alphas_w[w], t)] for w in WINDOWS}
            win_names = list(WINDOWS)
            if hist_origins:
                hist_actual = np.concatenate([act[h].reshape(-1) for h in hist_origins])
                Y_cols = [
                    np.concatenate([cand[h][(w, alphas_w[w], t)].reshape(-1) for h in hist_origins]) for w in win_names
                ]
                Y = np.column_stack(Y_cols)
                prior_mae = [float(np.mean(np.abs(Y_cols[i] - hist_actual))) for i in range(len(win_names))]
                w_eq = np.ones(len(win_names)) / len(win_names)
                w_best = np.zeros(len(win_names))
                w_best[int(np.argmin(prior_mae))] = 1.0
                w_opt = _optimise_weights(Y, hist_actual)
            else:
                w_eq = np.ones(len(win_names)) / len(win_names)
                w_best = w_eq.copy()
                w_opt = w_eq.copy()
                prior_mae = [0.0] * len(win_names)
            cur_stack = np.stack([cur_w[w].reshape(-1) for w in win_names], axis=1).reshape(7, 24, len(win_names))
            per_t[t] = {
                "alphas": alphas_w,
                "weights": {"equal": w_eq, "best": w_best, "opt": w_opt},
                "forecasts": {
                    s: np.tensordot(cur_stack, per_t_w, axes=([2], [0]))
                    for s, per_t_w in {"equal": w_eq, "best": w_best, "opt": w_opt}.items()
                },
                "prior_mae": prior_mae,
                "cur_w": cur_w,
            }

        # ---------------- choose transform on prior opt-strategy errors -------------------------
        if hist_origins:
            chosen_t = "raw" if cum_opt_err["raw"] <= cum_opt_err["asinh"] else "asinh"
        else:
            chosen_t = "raw"
        chosen_transform_log.append((o, chosen_t))

        base_arr = per_t[chosen_t]["forecasts"]["opt"].copy()
        # ---------------- weekly-mean anchoring to OMIP/lags, fitted on earlier weeks -----------
        omip_val = omip_issue.get((o, 1), np.nan)
        if not np.isfinite(omip_val):
            vals = [omip_issue.get((o, k), np.nan) for k in range(1, 8)]
            fin = [v for v in vals if np.isfinite(v)]
            omip_val = fin[0] if fin else np.nan
        w_pred = weekly_forecast(o, panel, weekly_table) if weekly_table is not None else omip_val
        real_mean = _real_week_mean(o, base_arr)
        delta = float(w_pred - real_mean) if np.isfinite(w_pred) and np.isfinite(real_mean) else 0.0
        final_arr = base_arr + delta
        final_arrays[o] = final_arr
        meta[o] = {
            "transform": chosen_t,
            "alphas": {t: dict(per_t[t]["alphas"]) for t in TRANSFORMS},
            "weights": {t: {s: per_t[t]["weights"][s].tolist() for s in ("equal", "best", "opt")} for t in TRANSFORMS},
            "delta": delta,
            "weekly_pred": float(w_pred) if np.isfinite(w_pred) else float("nan"),
            "omip": float(omip_val) if np.isfinite(omip_val) else float("nan"),
        }
        weights_log.append((o, chosen_t, per_t[chosen_t]["weights"]["opt"].tolist()))

        # store outputs for report origins
        if o >= eval_from:
            for t in TRANSFORMS:
                for s in ("equal", "best", "opt"):
                    strategies.setdefault((t, s), {})[o] = per_t[t]["forecasts"][s].copy()
                for w in WINDOWS:
                    singles.setdefault((t, w), {})[o] = per_t[t]["cur_w"][w].copy()

        # ---------------- update histories after the issue ---------------------------------------
        for t in TRANSFORMS:
            # out-of-sample opt-strategy error for transform choice
            err_opt = float(np.mean(np.abs(per_t[t]["forecasts"]["opt"] - act[o])))
            cum_opt_err[t] += err_opt
            for w in WINDOWS:
                for a in ALPHAS:
                    key = (w, float(a), t)
                    cum_cand_err[key] = cum_cand_err.get(key, 0.0) + float(np.mean(np.abs(cur[key] - act[o])))
        hist_origins.append(o)

    return {
        "final_arrays": final_arrays,
        "meta": meta,
        "strategies": strategies,
        "singles": singles,
        "chosen_transform": chosen_transform_log,
        "weights": weights_log,
    }


def _arrays_frame(panel: dict, origin: pd.Timestamp, arr: np.ndarray) -> pd.DataFrame:
    return model.arrays_to_forecast(origin, {k: arr[k - 1] for k in range(1, 8)})


def build_forecast_frames(origins: list[pd.Timestamp], arrays: dict[pd.Timestamp, np.ndarray]) -> pd.DataFrame:
    frames = [_arrays_frame(None, o, arrays[o]) for o in origins if o in arrays]
    out = pd.concat(frames, ignore_index=True)
    out["origin"] = pd.to_datetime(out["origin"]).dt.normalize()
    out["time"] = pd.to_datetime(out["time"], utc=True)
    out["lead"] = out["lead"].astype(int)
    return out.sort_values(["origin", "lead", "time"]).reset_index(drop=True)


def build_strategy_frame(origins: list[pd.Timestamp], arr_by_origin: dict[pd.Timestamp, np.ndarray]) -> pd.DataFrame:
    return build_forecast_frames([o for o in origins if o in arr_by_origin], arr_by_origin)


def apply_selection(cands: dict[tuple, np.ndarray], info: dict) -> np.ndarray:
    """Apply stored selection weights/alphas/transform and weekly delta to candidate arrays."""
    t = info["transform"]
    names = list(WINDOWS)
    weights = np.asarray(info["weights"][t]["opt"], dtype="float64")
    stack = []
    for w in names:
        a = float(info["alphas"][t][w])
        stack.append(cands[(w, a, t)].reshape(-1))
    base = np.tensordot(np.stack(stack, axis=1), weights, axes=([1], [0])).reshape(7, 24)
    return base + float(info.get("delta", 0.0))


def vintage_check(
    origins: list[pd.Timestamp],
    prices: pd.Series,
    weather: pd.DataFrame,
    omip: pd.DataFrame,
    cand: dict[pd.Timestamp, dict[tuple, np.ndarray]],
    selection: dict,
    start: str | pd.Timestamp = model.TRAIN_START,
) -> list[dict]:
    """Rebuild chosen issues with all post-issue input values corrupted; forecasts must match."""
    tests_dir = Path(__file__).resolve().parents[1] / "tests"
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))
    from test_omie_data import _corrupt_unavailable  # type: ignore

    out = []
    for o in origins:
        o = pd.Timestamp(o).normalize()
        cp, cw, co = _corrupt_unavailable(prices, weather, omip, o, list(range(1, 8)))
        fresh = model.forecast_issue(o, cp, cw, co, start=start)
        base = cand[o]
        max_cand = 0.0
        exact_cand = set(fresh) == set(base)
        for k in base:
            if k not in fresh or fresh[k].shape != base[k].shape:
                exact_cand = False
                max_cand = float("inf")
                continue
            diff = np.nanmax(np.abs(fresh[k] - base[k])) if np.isfinite(fresh[k]).any() else 0.0
            max_cand = max(max_cand, float(diff))
            if not np.array_equal(fresh[k], base[k], equal_nan=True):
                exact_cand = False
        rebuilt = apply_selection(fresh, selection["meta"][o])
        ref = selection["final_arrays"][o]
        exact_final = bool(np.array_equal(rebuilt, ref, equal_nan=True))
        max_final = float(np.nanmax(np.abs(rebuilt - ref)))
        out.append(
            {
                "origin": o.date().isoformat(),
                "candidates_exact": bool(exact_cand),
                "candidates_max_abs_diff": max_cand,
                "final_exact": exact_final,
                "final_max_abs_diff": max_final,
            }
        )
    return out


def _metrics_for_arrays(
    panel: dict, prices: pd.Series, origins: list[pd.Timestamp], arr_by_origin: dict[pd.Timestamp, np.ndarray]
) -> dict:
    fc = build_strategy_frame(origins, arr_by_origin)
    return mae_metrics({"m": fc}, prices)


def _monthly_mae(
    panel: dict, prices: pd.Series, origins: list[pd.Timestamp], arr_by_origin: dict[pd.Timestamp, np.ndarray]
) -> pd.Series:
    fc = build_strategy_frame(origins, arr_by_origin)
    df = align({"m": fc}, prices)
    month = pd.to_datetime(df["time"], utc=True).dt.tz_convert(TZ).dt.strftime("%Y-%m")
    return (df["m"] - df["actual"]).abs().groupby(month).mean()


def run_backtest(workers: int = 1, start: str = CAND_START, refresh: bool = False) -> dict:
    t0 = time.time()
    prices = ds.load_prices()
    weather = ds.load_weather()
    omip = ds.load_omip()
    panel = model.build_panel(prices, weather, omip, start=model.TRAIN_START, end=EVAL_LAST)
    extra_all = xmodel.load_features()
    extra_cols = [c for c in xmodel.EXTRA_COLUMNS if c in extra_all.columns]
    extra = extra_all[["origin", "lead", "hour", *extra_cols]].copy()
    panel_x = model.build_panel(prices, weather, omip, start=model.TRAIN_START, end=EVAL_LAST, extra_features=extra)
    t_panel = time.time() - t0
    origins = sundays(start, EVAL_LAST)
    if refresh:
        for cache_dir in (CACHE, CACHE_X):
            for o in origins:
                p = _cache_file(cache_dir, o)
                if p.exists():
                    p.unlink()
    t1 = time.time()
    cand = ensure_candidates(panel, origins, cache_dir=CACHE, workers=workers)
    cand_x = ensure_candidates(panel_x, origins, cache_dir=CACHE_X, workers=workers)
    t_cand = time.time() - t1
    t2 = time.time()
    weekly_table = build_weekly_table(prices, omip)
    selection = walk_forward_select(origins, cand, panel, eval_from=pd.Timestamp(WARM_START), weekly_table=weekly_table)
    selection_x = walk_forward_select(
        origins, cand_x, panel_x, eval_from=pd.Timestamp(WARM_START), weekly_table=weekly_table
    )
    # Nested choice of keeping the X-model feature: decided only from earlier issues.
    actual_mat = panel["actual_mat"]
    day_idx = panel["day_idx"]
    cum_base = 0.0
    cum_x = 0.0
    n_prev = 0
    chosen_arrays: dict[pd.Timestamp, np.ndarray] = {}
    chosen_feature: list[tuple[pd.Timestamp, bool]] = []
    for o in origins:
        use_x = n_prev > 0 and cum_x < cum_base
        chosen_feature.append((o, bool(use_x)))
        chosen_arrays[o] = selection_x["final_arrays"][o] if use_x else selection["final_arrays"][o]
        act = actual_grid(actual_mat, day_idx, o)
        if np.isfinite(act).any():
            err_base = float(np.nanmean(np.abs(selection["final_arrays"][o] - act)))
            err_x = float(np.nanmean(np.abs(selection_x["final_arrays"][o] - act)))
            if np.isfinite(err_base) and np.isfinite(err_x):
                cum_base += err_base
                cum_x += err_x
                n_prev += 1
    t_select = time.time() - t2
    eval_origins = sundays(EVAL_FIRST, EVAL_LAST)
    warm_origins = [o for o in origins if pd.Timestamp(WARM_START) <= o < pd.Timestamp(EVAL_FIRST)]
    all_out = [o for o in origins if o >= pd.Timestamp(WARM_START)]

    # Build evaluation final frame and add ACI bands with 2024 warm-up.
    final_df = build_forecast_frames(all_out, chosen_arrays)
    bands_full = aci_bands(
        final_df, prices, alpha=BAND_ALPHA, gamma=BAND_GAMMA, span=BAND_SPAN, min_scale=BAND_MIN_SCALE
    )
    bands_full["origin"] = pd.to_datetime(bands_full["origin"]).dt.normalize()
    bands_full["time"] = pd.to_datetime(bands_full["time"], utc=True)
    eval_mask = bands_full["origin"] >= pd.Timestamp(EVAL_FIRST)
    warm_mask = bands_full["origin"] < pd.Timestamp(EVAL_FIRST)
    cols_out = ["origin", "time", "lead", "yhat", "lo", "hi"]
    FORECASTS.mkdir(parents=True, exist_ok=True)
    eval_fc = bands_full.loc[eval_mask, cols_out].copy()
    warm_fc = bands_full.loc[warm_mask, cols_out].copy()
    eval_fc.to_parquet(FORECASTS / "ours.parquet", index=False)
    warm_fc.to_parquet(FORECASTS / "ours_warmup.parquet", index=False)
    band_res = band_report(
        final_df,
        prices,
        alpha=BAND_ALPHA,
        gamma=BAND_GAMMA,
        span=BAND_SPAN,
        min_scale=BAND_MIN_SCALE,
        eval_from=EVAL_FIRST,
    )
    # Version without the curve feature (same nested selection, windows, bands).
    final_df_nocurve = build_forecast_frames(all_out, selection["final_arrays"])
    bands_nocurve = aci_bands(
        final_df_nocurve, prices, alpha=BAND_ALPHA, gamma=BAND_GAMMA, span=BAND_SPAN, min_scale=BAND_MIN_SCALE
    )
    bands_nocurve["origin"] = pd.to_datetime(bands_nocurve["origin"]).dt.normalize()
    bands_nocurve["time"] = pd.to_datetime(bands_nocurve["time"], utc=True)
    eval_nocurve = bands_nocurve.loc[bands_nocurve["origin"] >= pd.Timestamp(EVAL_FIRST), cols_out].copy()
    eval_nocurve.to_parquet(FORECASTS / "ours_nocurve.parquet", index=False)
    band_res_nocurve = band_report(
        final_df_nocurve,
        prices,
        alpha=BAND_ALPHA,
        gamma=BAND_GAMMA,
        span=BAND_SPAN,
        min_scale=BAND_MIN_SCALE,
        eval_from=EVAL_FIRST,
    )
    # X-model alone on evaluation origins.
    xm_arrays: dict[pd.Timestamp, np.ndarray] = {}
    for o in eval_origins:
        arr = np.stack([xmodel.features_to_arrays(extra_all, o, "xmodel_price")[k] for k in range(1, 8)], axis=0)
        if np.isfinite(arr).all():
            xm_arrays[o] = arr
    xm_eval = build_forecast_frames(eval_origins, xm_arrays)
    xmodel.save_xmodel_forecast(extra_all, eval_origins)
    report_res = report({"ours": eval_fc}, prices, omip)
    report_res_cmp = report({"ours": eval_fc, "ours_nocurve": eval_nocurve, "xmodel": xm_eval}, prices, omip)
    goal_res = goal({"ours": eval_fc}, prices, omip)

    # Optional rival comparison if rival forecast files are present.
    rival_models: dict[str, pd.DataFrame] = {}
    for name in ("lear", "dnn"):
        f = FORECASTS / f"{name}.parquet"
        if not f.exists():
            continue
        try:
            rival_models[name] = pd.read_parquet(f)
        except (OSError, ValueError, KeyError):
            continue
    rival_goal = None
    if rival_models:
        all_models = {"ours": eval_fc, **rival_models}
        rival_goal = goal(all_models, prices, omip, candidate="ours")
        report_res_rivals = report(all_models, prices, omip)

    # Strategy / sensitivity tables on evaluation origins (exact real-hour metrics).
    strat_metrics = {}
    for (t, s), arrs in selection["strategies"].items():
        sub = {o: arrs[o] for o in eval_origins if o in arrs}
        strat_metrics[(t, s)] = _metrics_for_arrays(panel, prices, eval_origins, sub)
    single_metrics = {}
    for (t, w), arrs in selection["singles"].items():
        sub = {o: arrs[o] for o in eval_origins if o in arrs}
        single_metrics[(t, w)] = _metrics_for_arrays(panel, prices, eval_origins, sub)
    monthly_raw = _monthly_mae(panel, prices, eval_origins, selection["strategies"][("raw", "opt")])
    monthly_asinh = _monthly_mae(panel, prices, eval_origins, selection["strategies"][("asinh", "opt")])
    chosen_eval = [(o, t) for o, t in selection["chosen_transform"] if o in set(eval_origins)]
    n_raw = sum(1 for _, t in chosen_eval if t == "raw")
    n_asinh = sum(1 for _, t in chosen_eval if t == "asinh")

    # Vintage proof on 3 evaluated issues.
    vintage_origins = [pd.Timestamp("2025-01-05"), pd.Timestamp("2025-07-06"), pd.Timestamp("2026-12-06")]
    t3 = time.time()
    vintage = vintage_check(vintage_origins, prices, weather, omip, cand, selection, start=model.TRAIN_START)
    t_vintage = time.time() - t3

    # ---------------- markdown report -------------------------------------------------------
    md = ["# OMIE ours report", ""]
    md += [f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}", ""]
    md += [
        f"Model: direct per-(lead, hour) ridge linear model on dataset.build features "
        f"(price lags/curves, calendar, OMIP target-week settlement, all available weather base+anomaly), "
        f"target shifted by OMIP settlement. Windows {WINDOWS} days; alphas {ALPHAS}; transforms on/off. "
        f"All choices nested on earlier issues only.",
        "",
        f"Evaluation origins: {len(eval_origins)} Sundays {eval_origins[0].date()}..{eval_origins[-1].date()}; "
        f"warm-up origins for bands: {len(warm_origins)} Sundays (2024).",
        "",
        "## Timing",
        "",
        _md_table(
            ["stage", "seconds"],
            [
                ["panel build", f"{t_panel:.1f}"],
                ["candidate walk-forward (cached per issue)", f"{t_cand:.1f}"],
                ["nested selection/adjustment", f"{t_select:.1f}"],
                ["vintage rebuild (3 issues)", f"{t_vintage:.1f}"],
                ["total", f"{time.time() - t0:.1f}"],
            ],
        ),
        "",
        "## Final forecast metrics (ours)",
        "",
        report_res["markdown"],
        "",
        "## X-model feature comparison (ours with vs without curve feature, X-model alone)",
        "",
        f"Feature columns: {', '.join(extra_cols)}. Nested issue-by-issue choice of the feature block based only on "
        f"earlier issues: kept on **{sum(1 for _, flag in chosen_feature if flag)}** of {len(chosen_feature)} origins "
        f"(**{sum(1 for o, flag in chosen_feature if flag and o in set(eval_origins))}** of {len(eval_origins)} "
        "evaluated Sundays).",
        "",
        report_res_cmp["markdown"],
        "",
        "### 80 % ACI band coverage: with vs without feature",
        "",
        _md_table(
            ["model", "overall coverage", "mean width", "pass 75-85 %"],
            [
                [
                    "ours",
                    _fmt(band_res["coverage"], 3),
                    _fmt(band_res["mean_width"], 2),
                    band_res["pass_75_85"],
                ],
                [
                    "ours_nocurve",
                    _fmt(band_res_nocurve["coverage"], 3),
                    _fmt(band_res_nocurve["mean_width"], 2),
                    band_res_nocurve["pass_75_85"],
                ],
            ],
        ),
        "",
        _md_table(
            ["lead", "ours coverage", "ours width", "nocurve coverage", "nocurve width"],
            [
                [
                    k,
                    _fmt(band_res["by_lead"][k]["coverage"], 3),
                    _fmt(band_res["by_lead"][k]["mean_width"], 2),
                    _fmt(band_res_nocurve["by_lead"][k]["coverage"], 3),
                    _fmt(band_res_nocurve["by_lead"][k]["mean_width"], 2),
                ]
                for k in band_res["by_lead"]
            ],
        ),
        "",
        "## Goal check",
        "",
        "```json",
        json.dumps(goal_res, indent=2),
        "```",
        "",
    ]
    if rival_goal is not None:
        md += [
            "## Goal check with available rivals",
            "",
            "```json",
            json.dumps(rival_goal, indent=2),
            "```",
            "",
            report_res_rivals["markdown"],
            "",
        ]
    else:
        md += [
            "Rival LEAR/DNN parquet files were not present in data/omie/forecasts at report time; "
            "goal MAE-vs-LEAR/DNN condition is reported unfilled.",
            "",
        ]

    # Bands table
    md += ["## 80 % ACI bands (warm-up 2024, scored from 2025-01-05)", ""]
    md += [
        f"Overall coverage: **{_fmt(band_res['coverage'], 3)}**; mean width: "
        f"**{_fmt(band_res['mean_width'], 2)} EUR/MWh**; pass 75-85 %: **{band_res['pass_75_85']}**",
        "",
    ]
    rows = []
    for k, v in band_res["by_lead"].items():
        rows.append([k, _fmt(v["coverage"], 3), _fmt(v["mean_width"], 2), v["n_hours"], band_res["pass_by_lead"][k]])
    md += ["### By lead", "", _md_table(["lead", "coverage", "mean width", "hours", "pass"], rows), ""]
    rows = []
    for q, v in band_res["by_quarter"].items():
        rows.append([q, _fmt(v["coverage"], 3), _fmt(v["mean_width"], 2), v["n_hours"], band_res["pass_by_quarter"][q]])
    md += ["### By year-quarter", "", _md_table(["quarter", "coverage", "mean width", "hours", "pass"], rows), ""]

    # Window averaging / selection
    md += ["## Calibration window comparison (evaluation origins)", ""]
    lines = []
    for w in WINDOWS:
        m = single_metrics[("raw", w)]["overall"]["models"]["m"]
        lines.append([f"single {w} ({WINDOWS[w]}d)", _fmt(m["mae"]), _fmt(m["rmae"], 3)])
    for s, label in (
        ("equal", "equal weights (4 windows)"),
        ("best", "best single window selected on past"),
        ("opt", "optimised combination weights on past"),
    ):
        m = strat_metrics[("raw", s)]["overall"]["models"]["m"]
        lines.append([label, _fmt(m["mae"]), _fmt(m["rmae"], 3)])
    md += [_md_table(["strategy (raw transform)", "MAE EUR/MWh", "rMAE"], lines), ""]
    rows = []
    for label, key in (
        ("single 8w", ("raw", "8w")),
        ("single 12w", ("raw", "12w")),
        ("single 3y", ("raw", "3y")),
        ("single 4y", ("raw", "4y")),
        ("equal weights", ("raw", "equal")),
        ("best single past", ("raw", "best")),
        ("optimised weights", ("raw", "opt")),
    ):
        if key in single_metrics:
            m = single_metrics[key]["by_lead"]
        else:
            m = strat_metrics[key]["by_lead"]
        rows.append([label] + [_fmt(m[k]["models"]["m"]["mae"]) for k in sorted(m)])
    md += ["### MAE by lead", "", _md_table(["strategy", *[str(k) for k in range(1, 8)]], rows), ""]
    rows = []
    for label, key in (
        ("single 3y", ("raw", "3y")),
        ("single 4y", ("raw", "4y")),
        ("equal weights", ("raw", "equal")),
        ("best single past", ("raw", "best")),
        ("optimised weights", ("raw", "opt")),
    ):
        m = single_metrics[key]["by_quarter"] if key in single_metrics else strat_metrics[key]["by_quarter"]
        rows.append([label] + [_fmt(m[q]["models"]["m"]["mae"]) for q in sorted(m)])
    md += [
        "### MAE by quarter",
        "",
        _md_table(["strategy", *sorted(strat_metrics[("raw", "opt")]["by_quarter"])], rows),
        "",
    ]

    # Asinh transform sensitivity
    md += ["## Asinh transform sensitivity", ""]
    rows = []
    for month in sorted(set(monthly_raw.index) | set(monthly_asinh.index)):
        r = float(monthly_raw.get(month, np.nan))
        a = float(monthly_asinh.get(month, np.nan))
        rows.append([month, _fmt(r), _fmt(a), _fmt(a - r, 2)])
    md += [_md_table(["month", "MAE raw", "MAE asinh", "asinh - raw"], rows), ""]
    raw_opt = strat_metrics[("raw", "opt")]["overall"]["models"]["m"]
    asinh_opt = strat_metrics[("asinh", "opt")]["overall"]["models"]["m"]
    md += [
        f"Overall raw MAE **{_fmt(raw_opt['mae'])}**, asinh MAE **{_fmt(asinh_opt['mae'])}**; "
        f"nested transform choices on evaluated issues: raw **{n_raw}**, asinh **{n_asinh}**.",
        "",
        "### Window strategies with asinh",
        "",
    ]
    rows = []
    for s in ("equal", "best", "opt"):
        m = strat_metrics[("asinh", s)]["overall"]["models"]["m"]
        rows.append([s, _fmt(m["mae"]), _fmt(m["rmae"], 3)])
    md += [_md_table(["asinh strategy", "MAE", "rMAE"], rows), ""]

    # Weekly adjustment summary
    md += ["## Weekly-level anchoring", ""]
    md += [
        "Each hourly forecast is shifted by a constant so its real-hour weekly mean equals a ridge "
        "weekly-mean forecast fitted only on settled weeks strictly before the target week "
        "(features: OMIP settlement, 1/2-week and 4-week-mean actuals, previous settlement; alpha=1). "
        "All inputs are known at the Sunday issue.",
        "",
    ]

    # Vintage proof
    md += ["## Vintage proof (all post-issue values corrupted)", ""]
    rows = []
    for v in vintage:
        rows.append(
            [
                v["origin"],
                v["candidates_exact"],
                f"{v['candidates_max_abs_diff']:.3g}",
                v["final_exact"],
                f"{v['final_max_abs_diff']:.3g}",
            ]
        )
    md += [
        _md_table(["issue origin", "candidates identical", "max diff", "final forecast identical", "max diff"], rows),
        "",
    ]
    md += [f"All three issues identical: **{all(v['candidates_exact'] and v['final_exact'] for v in vintage)}**", ""]

    report_path = FORECASTS / "ours_report.md"
    report_path.write_text("\n".join(md) + "\n")

    out = {
        "report_path": str(report_path),
        "eval_fc": eval_fc,
        "band_report": {k: v for k, v in band_res.items() if k != "frame"},
        "goal": goal_res,
        "rival_goal": rival_goal,
        "vintage": vintage,
        "timing": {
            "panel": t_panel,
            "candidates": t_cand,
            "selection": t_select,
            "vintage": t_vintage,
            "total": time.time() - t0,
        },
        "strategies": strat_metrics,
        "singles": single_metrics,
        "monthly_raw": monthly_raw,
        "monthly_asinh": monthly_asinh,
        "selection": selection,
    }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--start", default=CAND_START)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args(argv)
    res = run_backtest(workers=min(3, max(1, args.workers)), start=args.start, refresh=args.refresh)
    print(res["report_path"])
    print(json.dumps(res["timing"], indent=2))
    print(json.dumps(res["vintage"], indent=2))
    print("bands pass:", res["band_report"]["pass_75_85"], "coverage:", res["band_report"]["coverage"])
    print(json.dumps(res["goal"], indent=2))


if __name__ == "__main__":
    main()
