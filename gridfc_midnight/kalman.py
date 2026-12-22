"""K2's Kalman ridge (gridfc.kalman, same parameters) with the forecast of D reading demand up to hour 22 of D-1.

Hour 23 of a day is not complete at that day's 23:50, so its measured value is assimilated one day later.  Each hour of
the day has its own filter.  The state is an object: `prior` starts it, `step` assimilates one more eve, `forecast` reads
it.  The full walk of the backtest and the nightly advance of the live job are the same three calls.

State labelled d = everything the issue at d 23:50 may assimilate: hours 0-22 of every day <= d and hour 23 of every day
<= d-1.  The forecast of D reads the state labelled D-1."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from gridfc.kalman import COVID, DROP_TRANSITION, PARAMS, SINCE, SYM_EVERY, _basis

DAY = np.timedelta64(1, "D")
PRE_START, POST_START = "2019-11", "2024-01"  # segments: unfilled design, then obs-filled (gridfc.kalman)


def _day(d) -> np.datetime64:
    return np.datetime64(pd.Timestamp(d).date(), "D")


@dataclass
class State:
    theta: np.ndarray  # hour x coefficient
    cov: np.ndarray  # hour x coefficient x coefficient
    last: np.ndarray  # per hour, label of its last update
    day: np.datetime64  # label
    init: np.datetime64  # last day of the starting fit
    mu: np.ndarray
    sd: np.ndarray
    cols: list[str]
    scale: float  # constant of the night reference (gridfc_midnight.design)

    def copy(self) -> State:
        return replace(self, theta=self.theta.copy(), cov=self.cov.copy(), last=self.last.copy())

    def save(self, f: Path) -> None:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            np.savez(fh, **{k: np.asarray(v) for k, v in vars(self).items()})
        tmp.replace(f)

    @classmethod
    def load(cls, f: Path) -> State:
        with np.load(f) as z:
            v = {k: z[k] for k in z.files}
        v.update(day=v["day"][()], init=v["init"][()], cols=v["cols"].tolist(), scale=float(v["scale"]))
        return cls(**v)


def _usable(P: dict) -> np.ndarray:
    """Rows a filter may learn from (kept in P: the walk asks for them every day)."""
    if "usable" in P:
        return P["usable"]
    d = P["dvals"].astype("datetime64[D]")
    ok = P["base_ok"] & ~((d >= SINCE) & (d < SINCE + np.timedelta64(DROP_TRANSITION, "D")))
    P["usable"] = ok & ~((d >= COVID[0]) & (d <= COVID[1]))
    return P["usable"]


def prior(P: dict, start: str, scale: float) -> State:
    """Starting fit of a segment whose first forecast day is the first of `start`: per-hour ridge on the rows up to
    the eve, without hour 23 of the eve."""
    init = _day(pd.Period(start, "M").start_time) - DAY
    d, hour, ok = P["dvals"].astype("datetime64[D]"), P["hour"], _usable(P)
    m0 = P["base_ok"] & (d <= init) & ~((d >= COVID[0]) & (d <= COVID[1]))
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(P["M"][m0].astype(np.float64), axis=0)
        sd = np.nanstd(P["M"][m0].astype(np.float64), axis=0, ddof=1)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    rows = np.flatnonzero(ok & (d <= init) & ~((hour == 23) & (d == init)))
    Z, _ = _basis(P, rows, mu, sd)
    y = (P["y"] / P["ref"]).astype(np.float64)[rows]
    w = 0.5 ** ((init - d[rows]).astype(np.float64) / PARAMS["hl_prior"])
    p = Z.shape[1]
    pen = np.full(p, PARAMS["alpha"])
    pen[0] = 1e-4
    theta, cov = np.zeros((24, p)), np.empty((24, p, p))
    for h in range(24):
        k = hour[rows] == h
        if k.sum() < 10:
            cov[h] = np.eye(p) * 1e-3
            continue
        Xw = Z[k] * w[k][:, None]
        G = Xw.T @ Z[k]
        G[np.diag_indices_from(G)] += pen
        inv = np.linalg.inv(G)
        theta[h], cov[h] = inv @ (Xw.T @ y[k]), inv * PARAMS["r_obs"]
    return State(theta, cov, np.repeat(init, 24), init, init, mu, sd, list(P["cols"]), scale)


def _rows(P: dict, day: np.datetime64) -> np.ndarray:
    """Positions of one local day; the rows of P are in time order."""
    d, day = P["dvals"], day.astype("datetime64[ns]")
    return np.arange(np.searchsorted(d, day, "left"), np.searchsorted(d, day, "right"))


def step(S: State, P: dict) -> None:
    """Advance S by one day, in place: hours 0-22 of the new label and hour 23 of the day before it."""
    if S.cols != list(P["cols"]):
        raise ValueError("the Kalman state belongs to another design")
    day = S.day + DAY
    rows = _rows(P, day)
    if not len(rows):
        raise ValueError(f"no design rows for {day}")
    rows = rows[P["hour"][rows] != 23]
    if day > S.init + DAY:  # the first label of a segment has no earlier day to complete
        prev = _rows(P, day - DAY)
        rows = np.concatenate([rows, prev[P["hour"][prev] == 23]])
    rows = rows[_usable(P)[rows] & np.isfinite(P["y"][rows])]
    if len(rows):
        Z, is_sol = _basis(P, rows, S.mu, S.sd)
        q = np.where(is_sol, PARAMS["q_sol"], PARAMS["q_other"])
        q[0] = PARAMS["q_int"]
        r_obs, huber, diag = PARAMS["r_obs"], PARAMS["huber_c"], np.diag_indices(Z.shape[1])
        y = P["y"][rows] / P["ref"][rows]
        symmetrise = int((day - S.init) / DAY) % SYM_EVERY == 0
        for z, h, yr in zip(Z, P["hour"][rows], y, strict=True):
            C, theta = S.cov[h], S.theta[h]
            C[diag] += q * max(1.0, min(float((day - S.last[h]) / DAY), 14.0))
            S.last[h] = day
            Cz = C @ z
            var, e = float(z @ Cz) + r_obs, yr - float(z @ theta)
            a = abs(e) / np.sqrt(var)
            if a > huber:
                var = float(z @ Cz) + r_obs / max(huber / a, 1e-4)
            K = Cz / var
            theta += K * e
            C -= np.outer(K, Cz)
            if symmetrise:
                S.cov[h] = 0.5 * (C + C.T)
    S.day = day


def forecast(S: State, P: dict, term: pd.Series) -> pd.Series:
    """Forecast (MW) of the day after the label of S."""
    if S.cols != list(P["cols"]):
        raise ValueError("the Kalman state belongs to another design")
    rows = _rows(P, S.day + DAY)
    Z, _ = _basis(P, rows, S.mu, S.sd)
    p = np.array([z @ S.theta[h] for z, h in zip(Z, P["hour"][rows], strict=True)])
    out = pd.Series(p * P["ref"][rows].astype(np.float64), index=P["index"][rows], name="kf")
    return out - term.reindex(out.index).fillna(0.0)


def advance(S: State, P: dict, term: pd.Series, until) -> pd.Series:
    """Bring S to the label `until`; returns the forecasts of the days after the old label up to `until`, each made
    with the state its own issue had."""
    out = []
    while S.day < _day(until):
        out.append(forecast(S, P, term))
        step(S, P)
    return pd.concat(out) if out else pd.Series(dtype=float, name="kf")
