"""Preregistered live forecaster: a combination of ours, LEAR and DNN (PREREG-precio.md).

At each Sunday issue ``o``:

1. Hourly weights ``w`` on the simplex for (ours, lear, dnn) minimise the hourly MAE over every earlier issue
   (``origin < o``; their target days end on Sunday ``o`` at the latest, whose price is known at the issue).
   With fewer than ``MIN_PAST`` earlier issues the weights are equal.
2. ``combo = w · (ours, lear, dnn)`` is shifted so its weekly mean equals the weekly mean of ``ours`` (which
   carries the weekly anchoring to OMIP and past weekly means).
3. The 80 % band is ACI (``omie.bands.aci_bands``) on the combination's own past errors.

    uv run --frozen python -m omie.combo     # backtest: data/omie/forecasts/combo.parquet and a summary
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from omie import bands
from omie.dataset import load_prices

MODELS = ("ours", "lear", "dnn")
MIN_PAST = 8
FORECASTS = "data/omie/forecasts"


def simplex_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Deterministic simplex weights minimising mean |X w - y| (softmax parametrisation, Nelder-Mead)."""
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    k = X.shape[1]
    if len(y) == 0:
        return np.full(k, 1.0 / k)

    def loss(z: np.ndarray) -> float:
        w = np.exp(z - z.max())
        return float(np.abs(X @ (w / w.sum()) - y).mean())

    res = minimize(loss, np.zeros(k), method="Nelder-Mead")
    w = np.exp(res.x - res.x.max())
    return w / w.sum()


def combine_issue(history: pd.DataFrame, current: pd.DataFrame, origin) -> tuple[np.ndarray, np.ndarray]:
    """Point combination for one issue.

    ``history`` has columns origin, ours, lear, dnn, actual (hourly rows of earlier issues); ``current`` has
    ours, lear, dnn for the issue's hours.  Returns (combo values aligned with ``current``, weights).
    """
    o = pd.Timestamp(origin)
    past = history[pd.to_datetime(history["origin"]) < o]
    if past["origin"].nunique() >= MIN_PAST:
        w = simplex_weights(past[list(MODELS)].to_numpy(dtype=float), past["actual"].to_numpy(dtype=float))
    else:
        w = np.full(len(MODELS), 1.0 / len(MODELS))
    X = current[list(MODELS)].to_numpy(dtype=float)
    raw = X @ w
    ours = current["ours"].to_numpy(dtype=float)
    return raw - raw.mean() + ours.mean(), w


def _load(name: str) -> pd.DataFrame:
    f = pd.read_parquet(f"{FORECASTS}/{name}.parquet")
    f["origin"] = pd.to_datetime(f["origin"]).dt.tz_localize(None).dt.normalize()
    f["time"] = pd.to_datetime(f["time"], utc=True)
    return f


def combo_frame(base: pd.DataFrame, prices: pd.Series) -> pd.DataFrame:
    """Walk-forward combination with ACI bands.

    ``base`` has hourly rows origin, time, lead, ours, lear, dnn for every issue so far (the last one may have
    no outcome yet).  Every issue is recomputed from earlier issues only, so the result is deterministic.
    """
    df = base.copy()
    df["origin"] = pd.to_datetime(df["origin"]).dt.tz_localize(None).dt.normalize()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    p = prices.copy()
    p.index = pd.to_datetime(p.index, utc=True)
    df["actual"] = p.reindex(df["time"]).to_numpy()
    df = df.sort_values(["origin", "time"]).reset_index(drop=True)
    out = []
    for o, cur in df.groupby("origin", sort=True):
        yhat, w = combine_issue(df, cur, o)
        part = cur[["origin", "time", "lead"]].copy()
        part["yhat"] = yhat
        part[[f"w_{m}" for m in MODELS]] = w
        out.append(part)
    res = pd.concat(out, ignore_index=True)
    banded = bands.aci_bands(res[["origin", "time", "lead", "yhat"]], prices)
    banded["origin"] = pd.to_datetime(banded["origin"]).dt.tz_localize(None).dt.normalize()
    banded["time"] = pd.to_datetime(banded["time"], utc=True)
    return res.merge(banded[["origin", "time", "lo", "hi"]], on=["origin", "time"], how="left")


def backtest_base() -> pd.DataFrame:
    """Hourly ours, lear and dnn forecasts of the backtest issues."""
    frames = [_load(n)[["origin", "time", "lead", "yhat"]].rename(columns={"yhat": n}) for n in MODELS]
    df = frames[0]
    for f in frames[1:]:
        df = df.merge(f, on=["origin", "time", "lead"], how="inner")
    return df


def backtest_frame(prices: pd.Series | None = None) -> pd.DataFrame:
    """Walk-forward combination over the backtest issues, with ACI bands."""
    prices = load_prices() if prices is None else prices
    return combo_frame(backtest_base(), prices)


def main() -> None:
    from omie import metrics as M

    prices = load_prices()
    res = backtest_frame(prices)
    res.to_parquet(f"{FORECASTS}/combo.parquet", index=False)
    F = {"combo": res[["origin", "time", "lead", "yhat", "lo", "hi"]]}
    F.update({n: _load(n) for n in MODELS})
    mae = M.mae_metrics(F, prices)["overall"]["models"]
    print({k: round(v["mae"], 3) for k, v in mae.items()})
    p = prices.copy()
    p.index = pd.to_datetime(p.index, utc=True)
    y = p.reindex(res["time"]).to_numpy()
    print("coverage", round(float(((y >= res["lo"]) & (y <= res["hi"])).mean()), 4))
    print("width", round(float((res["hi"] - res["lo"]).mean()), 2))
    print("last weights", res.iloc[-1][[f"w_{m}" for m in MODELS]].round(3).to_dict())


if __name__ == "__main__":
    main()
