"""Regime ridge: the per-hour ridge of `ridge_v2` on rebased data (gridfc.regime), with a solar-free reference,
calendar and weather columns, fitted monthly by normal equations.

Design (one per dataset, slope and fill; built once and shared by every month and variant):
  1. rebase the pre-2025-12-11 demand (gridfc.regime.sc_term; F1 term or trend term of slope g);
  2. the relative reference `ref` (mean demand of D-2..D-8) is recomputed from the night hours only (0-5, 21-23
     local) and rescaled to the same mean; every MW feature is re-divided by it;
  3. linear.design(X, rich=2) + calendar columns (Christmas weekday/weekend, day before/after a holiday per
     weekday, municipal holidays of the big cities, DST week, summer school holidays) + weather columns
     (5 small-city HDD/CDD and temperatures, multi-day heat/cold memory);
  4. filled=True (forecast days >= 2024-01-01): the rebase term of the history and the solar/cloud columns of the
     rows before 2024-01-01 come from the obs-filled frame (training history only).
  5. k2=True (PREREG-6): the seven calendar columns of gridfc.k2 appended last to the packed design.
Fit (train end = first day of the month - 2): standardised columns clipped to +-8, the radiation block split by
regime (old-regime copies x 0.2, new-regime copies x 0.3), the 10 days after the change dropped, recency
half-life `hl` days, ridge `alpha`; nocovid drops 2020-03-10..06-30.  Target y / ref; forecast * ref - term.
"""
from __future__ import annotations

import weakref

import numpy as np
import pandas as pd

from .models import Model, features_for  # first: gridfc.models registers the zoo, which imports gridfc.linear
from .calendar import holiday_table
from .data import TZ
from .features import _day_map, build_features
from .linear import design as linear_design
from . import regime

TRAIN_START = pd.Timestamp("2016-02-01", tz="UTC")
OLDSCALE, NEWSCALE, DROP_TRANSITION = 0.2, 0.3, 10
COVID = (np.datetime64("2020-03-10"), np.datetime64("2020-06-30"))
SOLAR_PREFIX = ("sw", "cc", "dsw", "dcc")
SMALL5 = ("acoruna", "murcia", "oviedo", "albacete", "badajoz")
CITY_HOL = {(5, 15): 0.045, (11, 9): 0.045, (9, 24): 0.035, (1, 22): 0.015, (1, 29): 0.012, (7, 31): 0.008}


def _cfg():
    from .zoo import R2
    return R2


# ------------------------------------------------------------------ extra design columns
def calendar_cols(X: pd.DataFrame, Z: pd.DataFrame) -> pd.DataFrame:
    D = pd.to_datetime(X["date"].values)
    ht = holiday_table(str((D.min() - pd.Timedelta(days=40)).date()), str((D.max() + pd.Timedelta(days=40)).date())).reindex(D)
    dow = X["dow"].values
    wd = (dow < 5).astype(float)
    new = {}
    xd = X["xmas_day"].values
    for d in range(20):                                      # Christmas period day, weekday only
        new[f"xmas_{d}_wd"] = (xd == d) * wd
    for d in range(7):                                       # day before / after a holiday, per weekday
        dd = (dow == d).astype(float)
        new[f"holprev_dow{d}"] = dd * ht.hol_prev.values
        new[f"holnext_dow{d}"] = dd * ht.hol_next.values
    new["hol_city"] = np.array([CITY_HOL.get((m, d), 0.0) for m, d in zip(D.month, D.day)]) * (dow < 5)
    off = pd.Series([t.utcoffset().total_seconds() for t in X.index.tz_convert(TZ)], index=X.index)
    od = off.groupby(D).first()
    chd = set(od.index[od.diff().fillna(0) != 0])
    wk = {x + pd.Timedelta(days=k) for x in chd for k in range(7)}
    new["dst_day"] = np.array([x in chd for x in D], float)
    new["dst_week"] = np.array([x in wk for x in D], float)
    m, d_ = D.month, D.day
    md = m * 100 + d_
    summer = {"school_summer": (md >= 623) & (md <= 907), "aug_h1": (m == 8) & (d_ <= 15), "aug_h2": (m == 8) & (d_ > 15),
              "aug15_wk": (m == 8) & (d_ >= 10) & (d_ <= 20), "jul_h2": (m == 7) & (d_ > 15), "sep_w1": (m == 9) & (d_ <= 7)}
    for c, v in summer.items():
        new[c] = np.asarray(v, float)
    for c in summer:
        new[c + "_x_wd"] = new[c] * wd
    return pd.concat([Z, pd.DataFrame(new, index=Z.index)], axis=1)


def weather_cols(ds, X: pd.DataFrame, Z: pd.DataFrame) -> pd.DataFrame:
    """From the 48 h-lead forecast already in ds.wx: daily HDD/CDD and hourly temperature of the 5 cities the base
    frame ignores, and national daily HDD/CDD smoothed over days (half-life 1 and 3)."""
    D = pd.to_datetime(ds.date.values)
    new = {}
    for c in SMALL5:
        t = ds.wx["tc_" + c]
        new[f"hddc_{c}"] = (15.5 - t).clip(lower=0).groupby(D).transform("mean").values
        new[f"cddc_{c}"] = (t - 21.0).clip(lower=0).groupby(D).transform("mean").values
        new[f"t5_{c}"] = t.values
    for v in ("hdd", "cdd"):
        dm = ds.wx[v].groupby(D).mean()
        for hl in (1, 3):
            new[f"{v}_dsm{hl}"] = dm.ewm(halflife=hl).mean().reindex(D).values
        new[f"{v}_dx_sm3"] = X[f"{v}_d"].values * new[f"{v}_dsm3"]
    return pd.concat([Z, pd.DataFrame({k: np.asarray(v, float) for k, v in new.items()}, index=Z.index)], axis=1)


# ------------------------------------------------------------------ night reference
def night_ref(ds) -> np.ndarray:
    """Mean over D-2..D-8 of the daily mean demand of the night hours (local 0-5, 21-23)."""
    loc = ds.index.tz_convert(TZ).hour
    D = pd.to_datetime(ds.date.values)
    yd = ds.y.where(np.isin(loc, list(regime.NIGHT))).groupby(D).mean()
    return pd.concat([pd.Series(_day_map(yd, D, k)) for k in range(2, 9)], axis=1).mean(axis=1, skipna=False).values


def with_ref(ds, X: pd.DataFrame, new_ref) -> pd.DataFrame:
    """X with `ref` replaced by new_ref (where finite) and every demand column divided by it instead."""
    cfg = _cfg()
    Xr = build_features(ds, cfg.but(relative=False))
    cols = [c for c in X.columns if c in Xr.columns and c not in ("y", "ref", "valid", "date", "hour")
            and X[c].dtype.kind == "f" and not np.allclose(X[c].fillna(0).values, Xr[c].fillna(0).values)]
    ref = X["ref"].values
    nr = np.asarray(new_ref, float)
    ref2 = np.where(np.isfinite(nr), nr, ref)
    X2 = X.copy()
    X2[cols] = Xr[cols].div(ref2, axis=0).values
    X2["ref"] = ref2
    if "ref_level" in X2:
        X2["ref_level"] = ref2
    return X2


def _solar_from(X: pd.DataFrame, Z: pd.DataFrame, Xf: pd.DataFrame, Zf: pd.DataFrame):
    """Solar/cloud columns of the rows before 2024-01-01 taken from the obs-filled frames."""
    old = np.asarray(X.index < regime.CUT)
    X, Z = X.copy(), Z.copy()
    for D_, F_ in ((X, Xf), (Z, Zf)):
        for c in [c for c in D_.columns if (c.split("_")[0] in SOLAR_PREFIX or c == "has_sw") and c in F_.columns]:
            D_.loc[old, c] = F_.loc[D_.index[old], c].values
    return X, Z


def design(ds, slope=None, filled=False):
    """(X2, Z2, term) for the regime ridge; see the module docstring."""
    cfg = _cfg()
    term = regime.sc_term(features_for(regime.filled_for(ds) if filled else ds, cfg), slope=slope)
    d2 = regime.rebased(ds, term)
    X2 = build_features(d2, cfg)
    rn = night_ref(d2)
    rn = rn * np.nanmean(X2["ref"].values) / np.nanmean(rn)
    X2 = with_ref(d2, X2, rn)
    Z2 = linear_design(X2, 2)
    Z2 = calendar_cols(X2, Z2)
    Z2 = weather_cols(d2, X2, Z2)
    if filled:
        Xf = build_features(regime.obsfilled(d2), cfg)
        X2, Z2 = _solar_from(X2, Z2, Xf, linear_design(Xf, 2))
    return X2, Z2, term


def pack(X: pd.DataFrame, Z: pd.DataFrame, dtype="float64") -> dict:
    cols = list(Z.columns)
    solar = [i for i, c in enumerate(cols) if c.split("_")[0] in ("sw", "cc", "dsw") or c == "has_sw"]
    return dict(M=np.ascontiguousarray(Z.to_numpy(float), dtype=dtype), cols=cols,
                dvals=pd.to_datetime(X["date"].values).values.astype("datetime64[ns]"),
                ref=X["ref"].to_numpy(float), y=X["y"].to_numpy(float), hour=X["hour"].to_numpy(int),
                base_ok=(X["valid"].to_numpy(bool) & np.asarray(X.index >= TRAIN_START) & np.isfinite(X["ref"].to_numpy(float))
                         & np.isfinite(X["lag_48"].to_numpy(float))),
                reg=X["regime"].to_numpy(float), solar=solar,
                new=[i for i in solar if not cols[i].endswith(("_x_s1", "_x_c1"))],
                old_zero=[i for i in solar if cols[i] in ("dsw_obs_m2", "dsw_obs_m7")], index=X.index)


def appended(P: dict, E: pd.DataFrame) -> dict:
    """The packed design P with the columns of E (same index) after its own; nothing else changes."""
    clash = set(P["cols"]) & set(E.columns)
    assert not clash and E.index.equals(P["index"]), f"columns {clash} already in the design, or another index"
    M = np.empty((len(E), P["M"].shape[1] + E.shape[1]), dtype=P["M"].dtype)
    M[:, :P["M"].shape[1]] = P["M"]
    M[:, P["M"].shape[1]:] = E.to_numpy()
    return {**P, "M": M, "cols": [*P["cols"], *E.columns]}


_DESIGNS: dict = {}


def packed(ds, slope=None, filled=False, dtype="float64", k2=False):
    """(packed design, term) of ds, built once per live dataset object."""
    for k in [k for k, v in _DESIGNS.items() if v[0]() is None]:
        del _DESIGNS[k]
    k = (id(ds), slope, filled, dtype, k2)
    hit = _DESIGNS.get(k)
    if hit is None or hit[0]() is not ds:
        if k2:
            from .k2 import columns
            P, term = packed(ds, slope, filled, dtype)
            P = appended(P, columns(P["index"]))
        else:
            X2, Z2, term = design(ds, slope, filled)
            P = pack(X2, Z2, dtype)
        hit = _DESIGNS[k] = (weakref.ref(ds), P, term)
    return hit[1], hit[2]


# ------------------------------------------------------------------ fit / predict
def _split(A, P, m):
    """Radiation block split by regime: new-regime rows carry their solar columns in separate copies."""
    r = P["reg"][m] > 0
    p0, new = A.shape[1], P["new"]
    out = np.empty((A.shape[0], p0 + len(new)), dtype=A.dtype)
    out[:, :p0] = A
    out[:, P["old_zero"]] = 0.0
    out[:, p0:] = 0.0
    if r.any():
        out[np.ix_(r, P["solar"])] = 0.0
        out[np.ix_(r, list(range(p0, p0 + len(new))))] = A[np.ix_(r, new)]
    out[:, P["solar"]] *= OLDSCALE
    out[:, p0:] *= NEWSCALE
    return out


def _scaled(P, m, mu, sd):
    dt = P["M"].dtype
    A = np.nan_to_num((P["M"][m] - mu) / sd, nan=0.0, posinf=8.0, neginf=-8.0).astype(dt)
    np.clip(A, -8.0, 8.0, out=A)
    return _split(A, P, m)


def fit_ridge(P, train_end, alpha=3.0, hl=730.0, nocovid=False) -> dict:
    """24 per-hour ridges on rows dated <= train_end (normal equations, in the design's dtype, solved in float64)."""
    dt = P["M"].dtype
    te = np.datetime64(pd.Timestamp(train_end))
    dv = P["dvals"]
    since = np.datetime64(regime.SINCE.date())
    m = P["base_ok"] & (dv <= te)
    m &= ~((dv >= since) & (dv < since + np.timedelta64(DROP_TRANSITION, "D")))
    if nocovid:
        m &= ~((dv >= COVID[0]) & (dv <= COVID[1]))
    tr = P["M"][m]
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(tr, axis=0).astype(dt)
        sd = np.nanstd(tr, axis=0, ddof=1).astype(dt)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype(dt)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0).astype(dt)
    A = _scaled(P, m, mu, sd)
    y = ((P["y"] / P["ref"])[m]).astype(dt)
    hr = P["hour"][m]
    w = (0.5 ** ((te - dv[m]).astype("timedelta64[D]").astype(dt) / dt.type(hl))).astype(dt)
    models = {}
    for h in range(24):
        k = hr == h
        Xk, yk, wk = A[k], y[k], w[k]
        sw = wk.sum()
        xm = (Xk * wk[:, None]).sum(0) / sw
        ym = (yk * wk).sum() / sw
        Xc = Xk - xm
        Xw = Xc * wk[:, None]
        G = (Xc.T @ Xw).astype(np.float64)
        G[np.diag_indices_from(G)] += alpha
        beta = np.linalg.solve(G, (Xw.T @ (yk - ym)).astype(np.float64)).astype(dt)
        models[h] = (beta, dt.type(ym) - xm @ beta)
    return dict(models=models, mu=mu, sd=sd)


def predict_ridge(coef, P, days) -> pd.Series:
    m = np.isin(P["dvals"], np.array([np.datetime64(pd.Timestamp(d)) for d in days]))
    A = _scaled(P, m, coef["mu"], coef["sd"])
    hr = P["hour"][m]
    p = np.empty(len(A), dtype=A.dtype)
    for h in range(24):
        k = hr == h
        beta, icpt = coef["models"][h]
        p[k] = A[k] @ beta + icpt
    return pd.Series((p * P["ref"][m]).astype(np.float64), index=P["index"][m])


class RegimeRidge(Model):
    """slope: None = F1 rebase term, else trend term with that slope.  filled: obs-filled design (for forecast days
    >= 2024-01-01).  dtype float32 = the fast clone used for the trend-term bag.  k2: with the columns of gridfc.k2."""

    def __init__(self, slope=None, filled=False, alpha=3.0, hl=730.0, nocovid=False, dtype="float64", k2=False):
        self.slope, self.filled, self.alpha, self.hl, self.nocovid, self.dtype = slope, filled, alpha, hl, nocovid, dtype
        self.k2 = k2

    def fit(self, ds, train_end):
        P, _ = packed(ds, self.slope, self.filled, self.dtype, self.k2)
        self.coef = fit_ridge(P, train_end, self.alpha, self.hl, self.nocovid)
        return self

    def predict(self, ds, days):
        P, term = packed(ds, self.slope, self.filled, self.dtype, self.k2)
        p = predict_ridge(self.coef, P, days)
        return p - term.reindex(p.index).fillna(0.0)
