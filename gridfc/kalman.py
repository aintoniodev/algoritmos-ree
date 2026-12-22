"""Kalman-filtered ridge: the fourth member of the day-ahead stack since PREREG-5 (gridfc.stack).  `r3_kalman` is the
PREREG-5 member; `k2_kalman` (PREREG-6) is the same filter with the seven calendar columns of gridfc.k2 in the design.

The per-hour ridge of gridfc.regridge (trend rebase term of slope 0.08, the same packed design as the r3_ridge bag:
unfilled for days < 2024-01-01, obs-filled from then on) with its coefficients as the state of a Kalman filter that
is updated every day instead of refitted every month:

  prior    at init = segment start - 2 days: columns standardised on the rows dated <= init (2020-03-10..06-30
           and the 10 days after 2025-12-11 dropped, as everywhere below), radiation block split by regime
           (gridfc.regridge._split without the zeroed m2/m7 columns), an intercept; per hour, the ridge posterior
           with half-life `hl_prior` days and penalty `alpha` (intercept 1e-4): theta = G^-1 b, P = r_obs * G^-1;
  walk     for each day D of the segment, every valid row dated <= D - lag_days is assimilated once, in date order:
           P += dt * diag(q) (q_int on the intercept, q_sol on radiation columns, q_other elsewhere; dt = days since
           the hour's previous update, clipped to 1..14), then the scalar Kalman update on y / ref with observation
           variance r_obs, inflated as a Huber weight when the standardised innovation exceeds `huber_c`;
  forecast theta_h . z for every row of D, times ref, minus the rebase term.

With lag_days = 2 the forecast of D reads targets of days <= D-2 only: at the D-1 09:50 issue the walk is
recomputed from the segment start on the live dataset (a few seconds), nothing is persisted.
Segments: 2019-11..2023-12 on the unfilled design, 2024-01.. on the obs-filled one (gridfc.regime.splice).
"""

from __future__ import annotations

import weakref

import numpy as np
import pandas as pd

from .models import Model, register
from . import regime

SLOPE = 0.08
PARAMS = dict(
    alpha=3.0, q_other=4e-10, q_int=5e-9, q_sol=5e-8, r_obs=4e-4, hl_prior=1460.0, huber_c=3.0, nocovid=True, lag_days=2
)
PRE_START, POST_START = "2019-11", "2024-01"
CUT_MONTH = pd.Period(POST_START, "M")
OLDSCALE, NEWSCALE, DROP_TRANSITION = 0.2, 0.3, 10
COVID = (np.datetime64("2020-03-10"), np.datetime64("2020-06-30"))
SINCE = np.datetime64(regime.SINCE.date())
SYM_EVERY = 16  # P is symmetrised after each update made while forecasting every 16th day of the walk


def _basis(P, rows, mu, sd):
    """Standardised, clipped columns of `rows`, radiation split by regime, intercept first; and the radiation mask."""
    A = np.clip(np.nan_to_num((P["M"][rows].astype(np.float64) - mu) / sd, nan=0.0, posinf=8.0, neginf=-8.0), -8, 8)
    reg = P["reg"][rows] > 0
    sol, new = P["solar"], P["new"]
    old = A.copy()
    old[np.ix_(reg, sol)] = 0.0
    old[:, sol] *= OLDSCALE
    Z = np.empty((len(A), 1 + A.shape[1] + len(new)))
    Z[:, 0] = 1.0
    Z[:, 1 : 1 + A.shape[1]] = old
    Z[:, 1 + A.shape[1] :] = np.where(reg[:, None], A[:, new], 0.0) * NEWSCALE
    is_sol = np.zeros(Z.shape[1], dtype=bool)
    is_sol[1 + np.asarray(sol, int)] = True
    is_sol[1 + A.shape[1] :] = True
    return Z, is_sol


def walk(P, term, start, end=None, alpha=3.0, q_other=4e-10, q_int=5e-9, q_sol=5e-8, r_obs=4e-4, hl_prior=1460.0,
         huber_c=3.0, nocovid=True, lag_days=2) -> pd.Series:
    """Forecasts of every row dated start-01..end (default: the last row of P) of a packed design
    (gridfc.regridge.pack), in MW of the dataset's definition (rebase `term` removed)."""
    assert lag_days >= 2, "the D-1 09:50 issue knows targets up to D-2"
    start_d = np.datetime64(pd.Period(start, "M").start_time.date(), "D")
    dv_all = P["dvals"].astype("datetime64[D]")
    end_d = dv_all.max() if end is None else np.datetime64(pd.Timestamp(end).date(), "D")
    init = start_d - np.timedelta64(lag_days, "D")

    covid = (dv_all >= COVID[0]) & (dv_all <= COVID[1])
    m0 = P["base_ok"] & (dv_all <= init) & (~covid if nocovid else True)
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(P["M"][m0].astype(np.float64), axis=0)
        sd = np.nanstd(P["M"][m0].astype(np.float64), axis=0, ddof=1)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)

    rows = np.flatnonzero(dv_all <= end_d)
    d, hr = dv_all[rows], P["hour"][rows]
    y = (P["y"] / P["ref"]).astype(np.float64)[rows]
    ok = P["base_ok"][rows] & ~((d >= SINCE) & (d < SINCE + np.timedelta64(DROP_TRANSITION, "D")))
    if nocovid:
        ok &= ~((d >= COVID[0]) & (d <= COVID[1]))
    Z, is_sol = _basis(P, rows, mu, sd)
    p = Z.shape[1]
    q = np.where(is_sol, q_sol, q_other)
    q[0] = q_int

    # prior: per-hour weighted ridge on the rows dated <= init
    prior = ok & (d <= init)
    w = np.where(prior, 0.5 ** (np.maximum((init - d).astype(np.float64), 0.0) / hl_prior), 0.0)
    pen = np.full(p, alpha)
    pen[0] = 1e-4
    theta, cov = np.zeros((24, p)), np.empty((24, p, p))
    for h in range(24):
        k = prior & (hr == h)
        if k.sum() < 10:
            cov[h] = np.eye(p) * 1e-3
            continue
        Xw = Z[k] * w[k][:, None]
        G = Xw.T @ Z[k]
        G[np.diag_indices_from(G)] += pen
        Gi = np.linalg.inv(G)
        theta[h], cov[h] = Gi @ (Xw.T @ y[k]), Gi * r_obs

    # walk: days after init, rows in date order (stable: within a day, in index order)
    run = np.flatnonzero(d > init)
    order = run[np.argsort(d[run], kind="mergesort")]
    days, first = np.unique(d[order], return_index=True)
    bounds = np.append(first, len(order))
    pred = np.full(len(rows), np.nan)
    last = np.repeat(init, 24)
    diag = np.diag_indices(p)
    lag, nxt = np.timedelta64(lag_days, "D"), 0
    for di, day in enumerate(days):
        while nxt < len(days) and days[nxt] <= day - lag:
            da = days[nxt]
            for r in order[bounds[nxt] : bounds[nxt + 1]]:
                if not ok[r] or not np.isfinite(y[r]):
                    continue
                h, z = int(hr[r]), Z[r]
                dt = max(1.0, min(float((da - last[h]) / np.timedelta64(1, "D")), 14.0))
                last[h] = da
                Ph = cov[h]
                Ph[diag] += q * dt
                Pz = Ph @ z
                s = float(z @ Pz) + r_obs
                e = y[r] - float(z @ theta[h])
                if huber_c is not None and s > 0.0:
                    a = abs(e) / np.sqrt(s)
                    if a > huber_c:
                        s = float(z @ Pz) + r_obs / max(huber_c / a, 1e-4)
                K = Pz / s
                theta[h] += K * e
                Ph -= np.outer(K, Pz)
                if di % SYM_EVERY == 0:
                    cov[h] = 0.5 * (Ph + Ph.T)
            nxt += 1
        if day >= start_d:
            for r in order[bounds[di] : bounds[di + 1]]:
                pred[r] = float(Z[r] @ theta[int(hr[r])])

    keep = (d >= start_d) & np.isfinite(pred)
    out = pd.Series(pred[keep] * P["ref"][rows[keep]].astype(np.float64), index=P["index"][rows[keep]], name="p")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out - term.reindex(out.index).fillna(0.0)


# ------------------------------------------------------------------ member
_WALKS: dict = {}


def walked(ds, post: bool, k2: bool = False) -> pd.Series:
    """The walk of one segment on the whole dataset, once per dataset object.  A day's forecast reads nothing after
    D-2 (targets) and its own inputs, so every month of it equals the walk stopped at that month."""
    from .regridge import packed

    for k in [k for k, v in _WALKS.items() if v[0]() is None]:
        del _WALKS[k]
    key = (id(ds), post, k2)
    hit = _WALKS.get(key)
    if hit is None or hit[0]() is not ds:
        P, term = packed(ds, SLOPE, post, "float32", k2)
        s = walk(P, term, POST_START, **PARAMS) if post else walk(P, term, PRE_START, end="2023-12-31", **PARAMS)
        hit = _WALKS[key] = (weakref.ref(ds), s)
    return hit[1]


class KalmanRidge(Model):
    """gridfc.eval month forecasts of the spliced walk (no fitted base model: nothing for prefit_live)."""

    start = pd.Period(PRE_START, "M")

    def __init__(self, k2=False):
        self.k2 = k2

    def base_for(self, month):
        return []

    def predict_month(self, ds, month, allow_test):
        if month < self.start:
            return pd.Series(dtype=float)
        s = walked(ds, month >= CUT_MONTH, self.k2)
        loc = s.index.tz_convert(regime.TZ)
        return s[(loc.year == month.year) & (loc.month == month.month)]


register("r3_kalman", KalmanRidge)
register("k2_kalman", lambda: KalmanRidge(k2=True))
