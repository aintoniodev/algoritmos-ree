"""Weather -> generation (model output statistics): Spanish wind, sun and demand for the seven days of an issue.

One ridge per weather model and lead, trained on forecasts archived at that same lead, with exponential memory and
only days up to the day before yesterday. Members are averaged by their own recent accuracy at that lead.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from omie import dataset as ds
from omie_v3 import lab
from omie_v4 import nwp, runs

warnings.filterwarnings("ignore")
HL = {"wind": 365.0, "solar": 90.0, "load": 365.0}
ALPHA = {"wind": 3.0, "solar": 1.0, "load": 3.0}
HISTORY = "data/omie_v3/gen_hourly.parquet"
LAST_KNOWN = 2  # generation is used up to two days before the issue


def panel(s: pd.DataFrame, dates) -> dict[str, np.ndarray]:
    """{column: days x 24 local hours} on ``dates``."""
    d, cols, arr = ds._days_panel(s)
    pos = pd.DatetimeIndex(d).get_indexer(dates)
    out = {}
    for i, c in enumerate(cols):
        m = np.full((len(dates), 24), np.nan)
        m[pos >= 0] = arr[pos[pos >= 0], i]
        out[c] = m
    return out


def members(weather: pd.DataFrame, dates: pd.DatetimeIndex, models=("ecmwf_ifs025", "icon_seamless", "gem_seamless"),
            full_runs=True, hub=(), load=nwp.load) -> dict[str, dict]:  # fmt: skip
    """{member: {(var, lead): array (origins, 24, places)}} aligned on issue days ``dates``.

    ``load(model, end=, hub=)`` returns the archived forecasts; the live issue passes one that adds the last weeks."""
    n = len(dates)
    out = {}
    wd, W = lab.weather_days(weather)
    pos = lambda k: wd.get_indexer(dates + pd.Timedelta(days=k))  # noqa: E731

    def at(m, p):
        r = np.full((n, 24), np.nan)
        r[p >= 0] = m[p[p >= 0]]
        return r

    reg = [a for a in lab.AGGS_BY_VAR["wind_speed_10m"] if a != "es"]
    out["gfs"] = {(v, k): np.stack([at(W[(v, a, k)], pos(k)) for a in reg], -1)
                  for v in nwp.VARS for k in range(1, 7)}  # fmt: skip
    for m in models:
        last = dates[-1] + pd.Timedelta(days=8)
        P = panel(load(m, end=str(last.date())), pd.date_range(dates[0], dates[-1] + pd.Timedelta(days=7)))
        out[m] = {(v, k): np.stack([P[f"{v}|{k}|{s}"][k : k + n] for s in nwp.SITES], -1)
                  for v in nwp.VARS for k in range(1, 7)}  # fmt: skip
        if m in hub:
            P = panel(
                load(m, end=str(last.date()), hub=True), pd.date_range(dates[0], dates[-1] + pd.Timedelta(days=7))
            )
            out[m] |= {("wind_speed_100m", k): np.stack([P[f"{nwp.HUB[m]}|{k}|{s}"][k : k + n] for s in nwp.SITES], -1)
                       for k in range(1, 7)}  # fmt: skip
    if full_runs:
        R = {
            (v, k): np.full((n, 24, len(nwp.SITES)), np.nan)
            for v in (*nwp.VARS, "wind_speed_100m")
            for k in range(1, 8)
        }
        for i, o in enumerate(dates):
            f = runs.DATA / f"{o:%Y-%m-%d}.parquet"
            if f.exists():
                P = panel(pd.read_parquet(f), pd.date_range(o + pd.Timedelta(days=1), periods=7))
                for v, k in R:
                    R[(v, k)][i] = np.stack([P[f"{v}|{s}"][k - 1] for s in nwp.SITES], -1)
        out["ifs_run"] = R
    return out


def design(m: dict, what: str, k: int) -> np.ndarray:
    """(origins, 24, features) for a member at lead k."""
    h = np.arange(24)
    har = np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)], -1)
    if what == "wind":
        v = [m[(x, k)] for x in ("wind_speed_10m", "wind_speed_100m") if (x, k) in m]
        v = np.concatenate([x if i == 0 else x / 1.4 for i, x in enumerate(v)], -1) / 20
        g = v.mean(-1, keepdims=True)
        X = [v, np.minimum(v, 2) ** 2, g**3 / (1 + g**3), g * har[None]]
    else:
        r = m[("shortwave_radiation", k)] / 500
        g = r.mean(-1, keepdims=True)
        X = [r, g**2, g * har[None], g * np.stack([np.sin(4 * np.pi * h / 24), np.cos(4 * np.pi * h / 24)], -1)[None]]
    return np.concatenate([np.broadcast_to(x, (*x.shape[:2], x.shape[-1])) for x in X], -1)


def walk(X: np.ndarray, y: np.ndarray, k: int, hl: float, alpha: float, every: int = 1) -> np.ndarray:
    """Walk-forward ridge. X (origins, 24, F) at lead k; y (origins + 8, 24) by DAY; row i's target is day i + k.

    The forecast of issue i uses rows j with j + k <= i - LAST_KNOWN.
    """
    n, H, F = X.shape
    Xc = np.concatenate([np.ones((n, H, 1)), X], -1)
    Y = y[np.arange(n) + k]
    ok = np.isfinite(Xc).all(-1) & np.isfinite(Y)
    A, b, cnt = np.zeros((F + 1, F + 1)), np.zeros(F + 1), 0
    out, d = np.full((n, H), np.nan), 0.5 ** (1 / hl)
    beta = None
    for i in range(n):
        A *= d
        b *= d
        j = i - LAST_KNOWN - k
        if j >= 0 and ok[j].any():
            R = Xc[j][ok[j]]
            A += R.T @ R
            b += R.T @ Y[j][ok[j]]
            cnt += 1
        if cnt >= 40:
            if beta is None or i % every == 0:
                m = A[0, 1:] / A[0, 0]
                G = A[1:, 1:] / A[0, 0] - np.outer(m, m)
                s = np.sqrt(np.maximum(np.diag(G), 1e-10))
                c = (b[1:] / A[0, 0] - m * b[0] / A[0, 0]) / s
                w = np.linalg.solve(G / np.outer(s, s) + alpha / A[0, 0] * np.eye(F), c) / s
                beta = np.r_[b[0] / A[0, 0] - m @ w, w]
            out[i] = Xc[i] @ beta
    return np.maximum(out, 0)


def blend_mse(P: dict[str, np.ndarray], Y: np.ndarray, k: int, hl: float = 60.0) -> np.ndarray:
    """The weights of the 15.72 version: 1 / each member's recent mean squared error at lead k."""
    n = len(Y) - 8
    S = np.stack(list(P.values()))
    E = np.nanmean((S - Y[np.arange(n) + k][None]) ** 2, 2)
    W, num, den = np.zeros((len(S), n)), np.zeros(len(S)), np.zeros(len(S))
    for i in range(n):
        num, den = num * 0.5 ** (1 / hl), den * 0.5 ** (1 / hl)
        j = i - LAST_KNOWN - k
        if j >= 0:
            f = np.isfinite(E[:, j])
            num, den = num + np.where(f, E[:, j], 0), den + f
        W[:, i] = np.where(den > 10, den / np.maximum(num, 1e-9), 0)
    w = W[:, :, None] * np.isfinite(S)
    t = w.sum(0)
    return np.where(t > 0, (np.nan_to_num(S) * w).sum(0) / np.where(t > 0, t, 1), np.nan)


def blend(P: dict[str, np.ndarray], Y: np.ndarray, k: int, hl: float = 90.0, shrink: float = 0.1) -> np.ndarray:
    """Minimum-variance average of the members available for each issue (Bates and Granger): weights from the recent
    covariance of their hourly errors at lead k, shrunk towards its diagonal, never negative."""
    n = len(Y) - 8
    S = np.stack(list(P.values()))
    e = S - Y[np.arange(n) + k][None]
    M = len(S)
    G, c, d = np.zeros((M, M)), np.zeros((M, M)), 0.5 ** (1 / hl)
    out = np.full((n, 24), np.nan)
    for i in range(n):
        G *= d
        c *= d
        j = i - LAST_KNOWN - k
        if j >= 0:
            f = np.isfinite(e[:, j])
            x = np.where(f, e[:, j], 0)
            G += x @ x.T
            c += f.astype(float) @ f.T
        q = np.flatnonzero(np.isfinite(S[:, i]).all(1) & (np.diag(c) > 240))
        if not len(q):
            continue
        V = G[np.ix_(q, q)] / np.maximum(c[np.ix_(q, q)], 1)
        V = (1 - shrink) * V + shrink * np.diag(np.diag(V))
        while True:
            w = np.linalg.solve(V, np.ones(len(q)))
            if len(q) == 1 or (w >= 0).all():
                break
            V, q = V[np.ix_(w > 0, w > 0)], q[w > 0]
        out[i] = (w / w.sum()) @ S[q, i]
    return out


def actual(dates: pd.DatetimeIndex, frame: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
    """{wind, solar, load}: GW by day (issue days plus eight) and local hour."""
    g = (pd.read_parquet(HISTORY) if frame is None else frame)[["wind", "solar", "load"]] / 1000
    return panel(g, pd.date_range(dates[0], dates[-1] + pd.Timedelta(days=8)))


def forecast(mem: dict, act: dict, only=None, weights=None) -> dict[str, np.ndarray]:
    """{wind, solar}: (issues, 7, 24) GW. Where no member reaches day 7, day 6 stands in, as in v1-v3."""
    weights = weights or blend
    out = {}
    for what in ("wind", "solar"):
        r = []
        for k in range(1, 8):
            P = {m: walk(design(d, what, k), act[what], k, HL[what], ALPHA[what])
                 for m, d in mem.items() if ("wind_speed_10m", k) in d and (only is None or m in only)}  # fmt: skip
            r.append(weights(P, act[what], k) if P else np.full_like(r[-1], np.nan))
        r = np.stack(r, 1)
        r[:, 6] = np.where(np.isfinite(r[:, 6]), r[:, 6], r[:, 5])
        out[what] = r
    return out
