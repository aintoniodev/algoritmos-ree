"""OMIE X-model: walk-forward forecast of buy/sell curves and the France exchange.

For each Sunday issue the model fits, only on delivery days whose auction happened on or
before the issue day, a per-(lead, local hour) ridge regression from calendar, vintage-legal
weather and recent curve levels to every price-class volume of the Spanish/Iberian sale and
purchase curves and to the France exchange (imports/exports).  The forecast curves are
crossed with the forecast exchange placed at the clearing bounds (-500 EUR/MWh supply for
imports, 1500 EUR/MWh demand for exports), giving an X-model price used as an extra feature
by ``omie.model``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from omie import dataset as ds
from omie import xdata
from omie.data import AGGS_BY_VAR, DATA, WEATHER_VARS

TZ = ds.TZ
EDGES = np.asarray(xdata.EDGES, dtype=float)
N_CLASSES = len(EDGES)
IMPORT_PRICE = -500.0
EXPORT_PRICE = 1500.0
IDX_IMPORT = int(np.where(np.isclose(EDGES, IMPORT_PRICE))[0][0])
IDX_EXPORT = int(np.where(np.isclose(EDGES, EXPORT_PRICE))[0][0])
RIDGE_ALPHA = 30.0
TRAIN_DAYS = 730
MIN_TRAIN = 90

FEATURE_DIR = DATA / "cache" / "xmodel"
FEATURES_PATH = FEATURE_DIR / "features.parquet"
XMODEL_PATH = DATA / "forecasts" / "xmodel.parquet"

EXTRA_COLUMNS = [
    "xmodel_price",
    "xmodel_sale_total",
    "xmodel_purchase_total",
    "xmodel_imp",
    "xmodel_exp",
]


def _as_day_index(values) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(pd.Series(values)).dt.normalize())


def curves_arrays(
    curves: pd.DataFrame,
    edges: np.ndarray = EDGES,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]:
    """Pivot long class volumes to (day, hour, class) arrays for sale and purchase."""
    if len(curves) == 0:
        empty_days = pd.DatetimeIndex([])
        return empty_days, np.zeros((0, 24, len(edges))), np.zeros((0, 24, len(edges))), np.zeros(0, dtype=bool)
    frame = curves.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    days = pd.date_range(frame["date"].min(), frame["date"].max(), freq="D")
    day_pos = {d: i for i, d in enumerate(days)}
    edge_pos = {float(e): i for i, e in enumerate(edges)}
    di = frame["date"].map(day_pos).to_numpy(dtype=int)
    hi = frame["hour"].to_numpy(dtype=int)
    pi = (
        frame["price"]
        .astype(float)
        .map(lambda p: edge_pos.get(float(p), int(np.argmin(np.abs(edges - p)))))
        .to_numpy(dtype=int)
    )
    sale = np.zeros((len(days), 24, len(edges)), dtype="float64")
    purchase = np.zeros_like(sale)
    q = frame["quantity"].to_numpy(dtype="float64")
    is_sale = (frame["side"] == "sale").to_numpy()
    np.add.at(sale, (di[is_sale], hi[is_sale], pi[is_sale]), q[is_sale])
    np.add.at(purchase, (di[~is_sale], hi[~is_sale], pi[~is_sale]), q[~is_sale])
    observed = np.zeros(len(days), dtype=bool)
    observed[di] = True
    return days, sale, purchase, observed


def exchange_arrays(exchange: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return import/export France arrays indexed by lookup from the curve day grid."""
    out: dict = {}
    if len(exchange) == 0:
        return out, out, out
    frame = exchange.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    days = pd.DatetimeIndex(sorted(frame["date"].unique()))
    imp = frame.pivot_table(index="date", columns="hour", values="imp_fr", aggfunc="sum").reindex(days, fill_value=0.0)
    exp = frame.pivot_table(index="date", columns="hour", values="exp_fr", aggfunc="sum").reindex(days, fill_value=0.0)
    imp_arr = imp.reindex(columns=range(24), fill_value=0.0).to_numpy(dtype="float64")
    exp_arr = exp.reindex(columns=range(24), fill_value=0.0).to_numpy(dtype="float64")
    return imp_arr, exp_arr, {"days": days}


def cross_curves(
    sale: np.ndarray,
    purchase: np.ndarray,
    imp: np.ndarray,
    exp: np.ndarray,
    edges: np.ndarray = EDGES,
) -> np.ndarray:
    """Vectorised curve crossing with exchange at the clearing bounds.

    ``sale``/``purchase`` have shape (..., n_classes); ``imp``/``exp`` broadcast to (...).
    Returns the crossing edge (nan when no positive volume matches).
    """
    sale = np.maximum(np.asarray(sale, dtype="float64"), 0.0)
    purchase = np.maximum(np.asarray(purchase, dtype="float64"), 0.0)
    imp = np.maximum(np.asarray(imp, dtype="float64"), 0.0)
    exp = np.maximum(np.asarray(exp, dtype="float64"), 0.0)
    supply = np.cumsum(sale, axis=-1)
    idx_imp = int(np.where(np.isclose(edges, IMPORT_PRICE))[0][0])
    supply[..., idx_imp:] += imp[..., None]
    demand = np.cumsum(purchase[..., ::-1], axis=-1)[..., ::-1]
    idx_exp = int(np.where(np.isclose(edges, EXPORT_PRICE))[0][0])
    demand[..., : idx_exp + 1] += exp[..., None]
    matched = np.minimum(supply, demand)
    best = matched.max(axis=-1)
    pos = np.argmax(matched, axis=-1)
    scale = np.maximum(1.0, np.maximum(supply.max(axis=-1), demand.max(axis=-1)))
    tol = 1e-9 * scale
    price = edges[pos]
    return np.where(best > tol, price, np.nan)


def _weather_columns(frame: pd.DataFrame) -> list[str]:
    cols = []
    for var in WEATHER_VARS:
        if "es" not in AGGS_BY_VAR[var]:
            continue
        for agg in ["es"]:
            base = f"wx_{var}_{agg}"
            if base in frame.columns:
                cols.append(base)
                anom = f"{base}_anom"
                if anom in frame.columns:
                    cols.append(anom)
    return cols


def build_design(
    prices: pd.Series,
    weather: pd.DataFrame,
    origins: pd.DatetimeIndex,
    leads: list[int] | range = range(1, 8),
) -> tuple[np.ndarray, list[str]]:
    """Calendar + vintage-legal weather design tensor (n_days, 7, 24, p)."""
    frame = ds.build(origins, leads, prices=prices, weather=weather, omip=pd.DataFrame(), omip_rule="issue")
    cal_cols = [
        "weekday",
        "is_holiday",
        "day_before_holiday",
        "day_after_holiday",
        "doy_sin",
        "doy_cos",
    ]
    wx_cols = _weather_columns(frame)
    feature_names = cal_cols + wx_cols
    n_days = len(origins)
    out = np.full((n_days, 7, 24, len(feature_names)), np.nan, dtype="float64")
    origin_pos = {d: i for i, d in enumerate(origins)}
    frame_origin = pd.DatetimeIndex(pd.to_datetime(frame["origin"]).dt.normalize())
    di = frame_origin.map(origin_pos).to_numpy(dtype=int)
    li = frame["lead"].to_numpy(dtype=int) - 1
    hi = frame["hour"].to_numpy(dtype=int)
    out[di, li, hi, :] = frame[feature_names].to_numpy(dtype="float64")
    return out, feature_names


def _lag_features(
    days: pd.DatetimeIndex,
    observed: np.ndarray,
    sale: np.ndarray,
    purchase: np.ndarray,
    imp: np.ndarray,
    exp: np.ndarray,
) -> np.ndarray:
    """Recent curve level features at each origin day/hour: shape (D, 24, 8)."""
    n = len(days)
    sale_total = sale.sum(axis=-1)
    purchase_total = purchase.sum(axis=-1)
    net = imp - exp
    out = np.full((n, 24, 8), np.nan, dtype="float64")
    for i in range(n):
        if not observed[i]:
            continue
        out[i, :, 0] = sale_total[i]
        out[i, :, 3] = purchase_total[i]
        out[i, :, 6] = net[i]
        if i - 7 >= 0 and observed[i - 7]:
            out[i, :, 1] = sale_total[i - 7]
            out[i, :, 4] = purchase_total[i - 7]
            out[i, :, 7] = net[i - 7]
        lo = max(0, i - 7)
        if i > lo:
            mask = observed[lo:i]
            if mask.any():
                out[i, :, 2] = sale_total[lo:i][mask].mean(axis=0)
                out[i, :, 5] = purchase_total[lo:i][mask].mean(axis=0)
    return out


def build_features(
    prices: pd.Series,
    weather: pd.DataFrame,
    curves: pd.DataFrame,
    exchange: pd.DataFrame,
    origins: pd.DatetimeIndex | None = None,
    *,
    alpha: float = RIDGE_ALPHA,
    train_days: int = TRAIN_DAYS,
    min_train: int = MIN_TRAIN,
) -> pd.DataFrame:
    """Walk-forward X-model features for daily origins (origin, lead, hour, columns)."""
    days, sale, purchase, observed = curves_arrays(curves)
    if len(days) == 0:
        return pd.DataFrame(columns=["origin", "lead", "hour", *EXTRA_COLUMNS])
    imp_arr, exp_arr, ex_info = exchange_arrays(exchange)
    ex_days = ex_info.get("days", pd.DatetimeIndex([]))
    imp_full = np.zeros((len(days), 24), dtype="float64")
    exp_full = np.zeros((len(days), 24), dtype="float64")
    if len(ex_days):
        pos = days.get_indexer(ex_days)
        ok = pos >= 0
        imp_full[pos[ok]] = imp_arr[ok]
        exp_full[pos[ok]] = exp_arr[ok]
        ex_set = set(ex_days)
        ex_observed = np.array([d in ex_set for d in days], dtype=bool)
    else:
        ex_observed = np.zeros(len(days), dtype=bool)
    observed = observed & ex_observed
    if origins is None:
        origins = pd.date_range(days.min(), days.max(), freq="D")
    else:
        origins = pd.DatetimeIndex(pd.to_datetime(pd.Series(origins)).dt.normalize())
    origins = origins[(origins >= days.min())].sort_values().unique()
    n_days = len(origins)
    if n_days == 0:
        return pd.DataFrame(columns=["origin", "lead", "hour", *EXTRA_COLUMNS])

    design, base_names = build_design(prices, weather, origins)
    lags = _lag_features(days, observed, sale, purchase, imp_full, exp_full)
    day_pos = {d: i for i, d in enumerate(days)}
    origin_day_pos = np.array([day_pos.get(d, -1) for d in origins], dtype=int)
    lag_design = np.full((n_days, 24, 8), np.nan, dtype="float64")
    ok = origin_day_pos >= 0
    lag_design[ok] = lags[origin_day_pos[ok]]
    # Broadcast lag features over leads: known at the origin, same for all leads.
    lag_lead = np.repeat(lag_design[:, None, :, :], 7, axis=1)
    X_all = np.concatenate([design, lag_lead], axis=-1)
    n_classes = N_CLASSES if sale.shape[-1] == N_CLASSES else sale.shape[-1]
    # Curves (sale + purchase classes) and net France exchange (imports - exports).
    n_tot = 2 * n_classes + 1
    y_day = np.full((len(days), 24, n_tot), np.nan, dtype="float64")
    y_day[:, :, :n_classes] = sale
    y_day[:, :, n_classes : 2 * n_classes] = purchase
    y_day[:, :, 2 * n_classes] = imp_full - exp_full
    # Only days where everything is observed are legal targets.
    y_day[~observed] = np.nan

    blocks: list[dict[str, np.ndarray]] = []

    sunday_of = origins - pd.to_timedelta((origins.day_of_week - 6) % 7, unit="D")
    unique_sundays = pd.DatetimeIndex(pd.Index(sunday_of).unique()).sort_values()
    day_pos_map = {d: i for i, d in enumerate(days)}
    first_origin = origins[0]

    for s in unique_sundays:
        s_day = day_pos_map.get(s)
        if s_day is None:
            # The curve grid may extend past origins; the Sunday itself is in origins.
            s_day = int((s - days[0]).days)
        t_hi = min(s_day, len(days) - 1)
        # The same-weekday previous-week curve value is the seasonal analogue;
        # the ridge fits only its residual from calendar, weather and recent levels.
        t_lo = max(7, t_hi - train_days + 1)
        if t_hi - t_lo + 1 < min_train:
            continue
        t_idx_all = np.arange(t_lo, t_hi + 1)
        pred_origins = origins[sunday_of == s]
        if len(pred_origins) == 0:
            continue
        pred_pos = np.array([int(np.where(origins == d)[0][0]) for d in pred_origins], dtype=int)
        pred_day_pos = np.array([day_pos_map.get(d, -1) for d in pred_origins], dtype=int)
        yhat_pred = np.full((len(pred_origins), 7, 24, n_tot), np.nan, dtype="float64")
        any_fit = False
        for k in range(1, 8):
            r_idx_all = t_idx_all - k
            valid_r = r_idx_all >= 0
            t_use = t_idx_all[valid_r]
            r_use = r_idx_all[valid_r]
            if len(t_use) < min_train:
                continue
            # Origins r must exist in the design grid; with origins == day grid this is r.
            if origins[0] > days[0]:
                origin_day_idx = np.array([int((days[r] - first_origin).days) for r in r_use])
            else:
                origin_day_idx = r_use
            in_grid = (origin_day_idx >= 0) & (origin_day_idx < n_days)
            if in_grid.sum() < min_train:
                continue
            t_use = t_use[in_grid]
            origin_day_idx = origin_day_idx[in_grid]
            obs_ok = observed[t_use]
            if obs_ok.sum() < min_train:
                continue
            t_use = t_use[obs_ok]
            origin_day_idx = origin_day_idx[obs_ok]
            target_idx_pred = pred_day_pos + k
            has_analogue = (target_idx_pred >= 7) & (target_idx_pred < len(days))
            analogue_idx = np.where(has_analogue, target_idx_pred - 7, 0)
            for h in range(24):
                Xtr = X_all[origin_day_idx, k - 1, h, :]
                finite = np.isfinite(Xtr).all(axis=1)
                if finite.sum() < min_train:
                    continue
                Xtr = Xtr[finite]
                t_fit = t_use[finite]
                analogues = y_day[t_fit - 7, h, :]
                Ytr = y_day[t_fit, h, :] - analogues
                good_y = np.isfinite(Ytr).all(axis=1)
                if good_y.sum() < min_train:
                    continue
                Xtr = Xtr[good_y]
                Ytr = Ytr[good_y]
                mu = Xtr.mean(axis=0)
                sd = Xtr.std(axis=0)
                sd[sd < 1e-8] = 1.0
                Z = (Xtr - mu) / sd
                A = Z.T @ Z + float(alpha) * np.eye(Z.shape[1])
                ym = Ytr.mean(axis=0)
                coef = np.linalg.solve(A, Z.T @ (Ytr - ym))
                base_pred = y_day[analogue_idx, h, :]
                has_base = has_analogue & np.isfinite(base_pred).all(axis=1)
                rows_ok = np.where(has_base)[0]
                if len(rows_ok) == 0:
                    continue
                Xok = X_all[pred_pos[rows_ok], k - 1, h, :]
                # Missing forecast weather at the target day is imputed by the
                # training mean (standardised zero), as in the main model.
                Xok = np.where(np.isfinite(Xok), Xok, mu)
                resid = ym + ((Xok - mu) / sd) @ coef
                yhat_pred[rows_ok, k - 1, h, :] = base_pred[rows_ok] + resid
                any_fit = True
        if not any_fit:
            continue
        sale_pred = yhat_pred[:, :, :, :n_classes]
        purchase_pred = yhat_pred[:, :, :, n_classes : 2 * n_classes]
        net_pred = yhat_pred[:, :, :, 2 * n_classes]
        imp_pred = np.maximum(net_pred, 0.0)
        exp_pred = np.maximum(-net_pred, 0.0)
        price = cross_curves(sale_pred, purchase_pred, imp_pred, exp_pred, EDGES[:n_classes])
        sale_tot = np.maximum(sale_pred, 0.0).sum(axis=-1)
        purch_tot = np.maximum(purchase_pred, 0.0).sum(axis=-1)
        imp_tot = np.maximum(imp_pred, 0.0)
        exp_tot = np.maximum(exp_pred, 0.0)
        nd = len(pred_origins)
        blocks.append(
            {
                "origin": np.repeat(pred_origins.to_numpy(), 7 * 24),
                "lead": np.tile(np.repeat(np.arange(1, 8), 24), nd),
                "hour": np.tile(np.arange(24), nd * 7),
                "xmodel_price": price.reshape(-1),
                "xmodel_sale_total": sale_tot.reshape(-1),
                "xmodel_purchase_total": purch_tot.reshape(-1),
                "xmodel_imp": imp_tot.reshape(-1),
                "xmodel_exp": exp_tot.reshape(-1),
            }
        )
    if not blocks:
        return pd.DataFrame(columns=["origin", "lead", "hour", *EXTRA_COLUMNS])
    out = pd.DataFrame({key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]})
    out["origin"] = pd.to_datetime(out["origin"]).dt.normalize()
    out["lead"] = out["lead"].astype(int)
    out["hour"] = out["hour"].astype(int)
    return out.sort_values(["origin", "lead", "hour"]).reset_index(drop=True)


def features_to_arrays(features: pd.DataFrame, origin, value_col: str = "xmodel_price") -> dict[int, np.ndarray]:
    """Return per-lead (24 local hours) arrays for one origin."""
    o = pd.Timestamp(origin).normalize()
    sub = features[pd.to_datetime(features["origin"]).dt.normalize() == o]
    arrays: dict[int, np.ndarray] = {}
    for k in range(1, 8):
        fk = sub[sub["lead"] == k].sort_values("hour")
        if len(fk) == 24:
            arrays[k] = fk[value_col].to_numpy(dtype="float64")
        else:
            arrays[k] = np.full(24, np.nan, dtype="float64")
    return arrays


def save_xmodel_forecast(
    features: pd.DataFrame,
    origins: list[pd.Timestamp],
    path: Path = XMODEL_PATH,
) -> pd.DataFrame:
    from omie import model as main_model

    frames = []
    for o in origins:
        o = pd.Timestamp(o).normalize()
        arrays = features_to_arrays(features, o, "xmodel_price")
        if not np.isfinite(arrays[1]).any():
            continue
        frames.append(main_model.arrays_to_forecast(o, arrays))
    if not frames:
        out = pd.DataFrame(columns=["origin", "time", "lead", "yhat"])
    else:
        out = pd.concat(frames, ignore_index=True)
        out["origin"] = pd.to_datetime(out["origin"]).dt.normalize()
        out["time"] = pd.to_datetime(out["time"], utc=True)
        out["lead"] = out["lead"].astype(int)
        out = out.sort_values(["origin", "lead", "time"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out


def build_all(
    start: str | None = None,
    end: str = "2026-12-06",
    eval_first: str = "2025-01-05",
    eval_last: str = "2026-12-06",
    workers: int = 1,
) -> pd.DataFrame:
    """Build walk-forward X-model features from the local data tables and save forecasts."""
    prices = ds.load_prices()
    weather = ds.load_weather()
    curves = xdata.load_curves()
    exchange = xdata.load_exchange()
    if len(curves) == 0:
        raise FileNotFoundError("data/omie/curves_classes.parquet is empty or missing")
    first = pd.Timestamp(curves["date"].min()) if start is None else pd.Timestamp(start)
    last = pd.Timestamp(end)
    origins = pd.date_range(first, last, freq="D")
    t0 = time.time()
    print(f"[xmodel] origins {origins[0].date()}..{origins[-1].date()} ({len(origins)})", flush=True)
    features = build_features(prices, weather, curves, exchange, origins)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = FEATURES_PATH.with_name(FEATURES_PATH.stem + ".tmp.parquet")
    features.to_parquet(tmp, index=False)
    tmp.replace(FEATURES_PATH)
    eval_origins = [
        pd.Timestamp(d) for d in pd.date_range(eval_first, eval_last, freq="7D") if pd.Timestamp(d).day_of_week == 6
    ]
    xm = save_xmodel_forecast(features, eval_origins)
    print(f"[xmodel] features {len(features)} rows, xmodel {len(xm)} rows in {time.time() - t0:.1f}s", flush=True)
    return features


def load_features() -> pd.DataFrame:
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"missing {FEATURES_PATH}; run python -m omie.xmodel --build")
    return pd.read_parquet(FEATURES_PATH)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build OMIE X-model walk-forward features and forecast")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default="2026-12-06")
    args = ap.parse_args(argv)
    if args.build:
        build_all(start=args.start, end=args.end)


if __name__ == "__main__":
    main()
