"""The `rich` intraday model: more features from the same data, one standardised ridge per (local hour, h).

Same issue time, same data cut and same targets as `core` (issue at HH:50, 5-minute "Real" samples stamped
<= HH:35, hourly error of the gridfc day-ahead forecast `base` at H+1 .. H+6).  `core` is untouched: it is the
model of the preregistered live test (PREREG-intraday.md).

What changes against `core`:

* the 5-minute error is taken against a smooth 5-minute version of `base` (an area-preserving quadratic
  through base(H-1), base(H), base(H+1)), so the error of HH:35 no longer carries the gap between the flat
  hourly mean and the ramp inside the hour;
* the individual samples HH:00 .. HH:35 and HH-1:45 .. HH-1:55, their slopes, the base's own ramps
  base(H+h) - base(H), more hourly error lags (up to one week) and the error at the target hour one day and
  one week before; calendar terms;
* a missing 5-minute sample no longer kills the issue: the error series is carried forward from the last
  known sample (HH-1:45 onwards), and a feature still missing is set to its training mean;
* blackout samples (< 12 GW, only 2025-04-28) are dropped from every feature, and hours whose measured demand
  is under 12 GW are dropped as training targets;
* every training row before the month (no 365-day cap), weighted 0.5 ** (age / halflife).

Everything a row of issue hour H reads is a 5-minute sample stamped <= H:35, a complete hour <= H-1, a base value
<= H+6 (the day-ahead forecast of D+1 is issued at 10:00 of D, before any issue hour whose H+6 falls in D+1),
or the calendar.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .core import HORIZONS, ISSUE_MIN, LAG, TZ

CUT = ISSUE_MIN - LAG.seconds // 60             # 35: last minute stamp of hour H known at H:50
BLACKOUT_MW = 12000.0                           # peninsular demand never goes below this outside a blackout
MIN_ROWS = 40

OWN = [f"es_{m:02d}" for m in range(0, CUT + 1, 5)]
PREV = ["es_m1_45", "es_m1_50", "es_m1_55"]
SMOOTH = OWN + ["es_last15", "es_part", "es_slope15", "es_slope35", "b_ramp_m1", "b_ramp_p1", "e1", "e2", "e3",
                "e24_mean"]
RICH = OWN + PREV + ["es_last15", "es_part", "es_slope15", "es_slope35", "es_slope60", "es_accel",
                     "r_slope15", "r_slope35", "b_ramp_m1", "b_ramp_p1", "b_ramp_p2",
                     "e1", "e2", "e3", "e4", "e6", "e24", "e168", "e6_mean", "e24_mean", "es35_d24", "es35_d168",
                     "is_wknd", "doy_sin", "doy_cos", "hol_frac", "hol_frac_p1"]
FEATURE_SETS = {"smooth": (SMOOTH, ["b_diff_h{h}"]),
                "rich": (RICH, ["b_diff_h{h}", "e_tgt_m24_h{h}", "e_tgt_m168_h{h}"])}


def columns(fset: str, h: int) -> list[str]:
    common, per_h = FEATURE_SETS[fset]
    return common + [c.format(h=h) for c in per_h]


def _base5(base: pd.Series, idx) -> pd.DataFrame:
    """Smooth 5-minute base for each hour of idx: the quadratic through the hourly means of H-1, H, H+1 whose
    mean over hour H is base(H)."""
    b = base.reindex(idx)
    bm1, bp1 = b.shift(1), b.shift(-1)
    c2 = 0.5 * (bp1 - 2 * b + bm1)
    c1 = 0.5 * (bp1 - bm1)
    c0 = b - c2 / 12.0
    out = {}
    for m in range(0, 60, 5):
        u = (m + 2.5) / 60.0 - 0.5                  # centre of the 5-minute interval, hour centred on 0
        out[m] = c0 + c1 * u + c2 * u * u
    return pd.DataFrame(out, index=idx)


def features(real5: pd.Series, base: pd.Series, calendar: bool = True) -> pd.DataFrame:
    """One row per hour H (UTC hour-beginning index): the rich features known at tau = H + 50 min.
    `real5`: 5-minute demand (UTC index), `base`: hourly day-ahead forecast (UTC hour-beginning index)."""
    real5 = real5.sort_index()
    real5 = real5[real5 > BLACKOUT_MW]
    hour = real5.index.floor("1h")
    idx = pd.date_range(hour.min(), hour.max(), freq="1h", tz="UTC")
    piv = pd.DataFrame({"v": real5.values, "h": hour, "m": real5.index.minute}).pivot_table(
        index="h", columns="m", values="v", aggfunc="mean").reindex(index=idx, columns=range(0, 60, 5))
    # base on hours H-1 .. H+6 around every row (live, idx ends at the issue hour but base runs to H+6)
    ix = pd.date_range(idx.min() - pd.Timedelta(hours=2), idx.max() + pd.Timedelta(hours=max(HORIZONS) + 1),
                       freq="1h", tz="UTC")
    bx = base.reindex(ix)
    b = bx.reindex(idx)
    sh = lambda k: bx.shift(-k).reindex(idx)       # base(H + k)
    e5 = piv - _base5(bx, ix).reindex(idx)
    eh = piv.mean(axis=1).where(piv.notna().sum(axis=1) == 12) - b

    # the known error path at H:50: HH-1:45 .. HH:35, carried forward over missing samples
    path = pd.concat([e5[[45, 50, 55]].shift(1).set_axis(["m1_45", "m1_50", "m1_55"], axis=1),
                      e5[list(range(0, CUT + 1, 5))]], axis=1).ffill(axis=1)
    F = pd.DataFrame(index=idx)
    for m in range(0, CUT + 1, 5):
        F[f"es_{m:02d}"] = path[m]
    for m in (45, 50, 55):
        F[f"es_m1_{m}"] = path[f"m1_{m}"]
    es35 = F["es_35"]
    F["es_last15"] = path[[25, 30, 35]].mean(axis=1)
    F["es_part"] = path[list(range(0, CUT + 1, 5))].mean(axis=1)
    F["es_slope15"] = es35 - path[20]
    F["es_slope35"] = es35 - path[0]
    F["es_slope60"] = es35 - es35.shift(1)
    F["es_accel"] = (es35 - path[20]) - (path[20] - path[5])
    rp = piv[list(range(0, CUT + 1, 5))].ffill(axis=1)
    F["r_slope15"] = rp[35] - rp[20]
    F["r_slope35"] = rp[35] - rp[0]
    F["b_ramp_m1"] = b - sh(-1)
    F["b_ramp_p1"] = sh(1) - b
    F["b_ramp_p2"] = sh(2) - sh(1)
    for h in HORIZONS:
        F[f"b_diff_h{h}"] = sh(h) - b
        F[f"e_tgt_m24_h{h}"] = eh.shift(24 - h)
        F[f"e_tgt_m168_h{h}"] = eh.shift(168 - h)
    for k in (1, 2, 3, 4, 6, 12, 24, 168):
        F[f"e{k}"] = eh.shift(k)
    F["e6_mean"] = eh.shift(1).rolling(6, min_periods=4).mean()
    F["e24_mean"] = eh.shift(1).rolling(24, min_periods=18).mean()
    F["es35_d24"] = es35 - es35.shift(24)
    F["es35_d168"] = es35 - es35.shift(168)
    if calendar:
        from gridfc.calendar import holiday_table
        loc = idx.tz_convert(TZ)
        F["is_wknd"] = (loc.dayofweek >= 5).astype(float)
        doy = loc.dayofyear.values
        F["doy_sin"], F["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        D = pd.to_datetime(loc.date)
        ht = holiday_table(str((D.min() - pd.Timedelta(days=3)).date()), str((D.max() + pd.Timedelta(days=3)).date()))
        F["hol_frac"] = ht["hol_frac"].reindex(D).values
        F["hol_frac_p1"] = ht["hol_frac"].reindex(D + pd.Timedelta(days=1)).values
    return F


def targets(y: pd.Series, base: pd.Series, idx) -> pd.DataFrame:
    """err(H+h) = y - base, NaN where y is a blackout value (training only; scoring uses core.targets)."""
    from .core import targets as core_targets
    return core_targets(y.where(y > BLACKOUT_MW), base, idx)


def local_hour(idx) -> np.ndarray:
    return idx.tz_convert(TZ).hour.values


def _gram(F, T, w, fset, h, lh, valid):
    """Per local hour: standardisation and the weighted normal equations of the ridge on [1, X]."""
    cols = columns(fset, h)
    Xall = F[cols].to_numpy(float)
    y = T[h].to_numpy(float)
    ok = valid & np.isfinite(y)
    out = {}
    for H in range(24):
        m = ok & (lh == H)
        if m.sum() < MIN_ROWS:
            continue
        X = Xall[m]
        mu = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        A = np.c_[np.ones(len(X)), np.clip(np.nan_to_num((X - mu) / sd), -8, 8)]
        Aw = A * w[m, None]
        out[H] = (mu, sd, Aw.T @ A, Aw.T @ y[m])
    return cols, out


def _solve(G, g, alpha):
    P = np.eye(G.shape[0]) * alpha
    P[0, 0] = 0.0
    return np.linalg.solve(G + P, g)


def fit(F: pd.DataFrame, T: pd.DataFrame, now: pd.Timestamp, fset="rich", alpha=50.0, halflife=500.0,
        alphas=None) -> dict:
    """Coefficients for each (local hour, h), from the rows of F/T (the caller passes training rows only).
    `now`: the instant the weights age from.  With `alphas`, returns {alpha: model} from one pass."""
    age = (now - F.index).total_seconds().values / 86400.0
    w = 0.5 ** (age / halflife) if halflife and np.isfinite(halflife) else np.ones(len(F))
    lh = local_hour(F.index)
    valid = F["es_35"].notna().values & F["e1"].notna().values
    grid = list(alphas) if alphas is not None else [alpha]
    res = {a: dict(fset=fset, alpha=a, halflife=halflife, coef={}) for a in grid}
    for h in HORIZONS:
        cols, G = _gram(F, T, w, fset, h, lh, valid)
        for a in grid:
            res[a]["coef"].update({(H, h): (cols, mu, sd, _solve(GG, gg, a)) for H, (mu, sd, GG, gg) in G.items()})
    return res if alphas is not None else res[grid[0]]


def predict(F: pd.DataFrame, model: dict) -> pd.DataFrame:
    """Forecast error for each row of F and each horizon (NaN where there is no coefficient)."""
    lh = local_hour(F.index)
    pos = {c: i for i, c in enumerate(F.columns)}
    Xall = F.to_numpy(float)
    rows = {H: np.flatnonzero(lh == H) for H in np.unique(lh)}
    out = np.full((len(F), len(HORIZONS)), np.nan)
    for (H, h), (cols, mu, sd, c) in model["coef"].items():
        r = rows.get(H)
        if r is None:
            continue
        X = Xall[np.ix_(r, [pos[k] for k in cols])]
        out[r, h - 1] = np.c_[np.ones(len(r)), np.clip(np.nan_to_num((X - mu) / sd), -8, 8)] @ c
    return pd.DataFrame(out, index=F.index, columns=list(HORIZONS))


def walk(F: pd.DataFrame, T: pd.DataFrame, start: str, end: str, fset="rich", halflife=500.0, alphas=(50.0,)) -> dict:
    """Walk-forward by calendar month: month M is fitted on the issue hours H with H + 6 h < M-01 00:00 Madrid
    (the cut of backtest.walk) and every earlier row, and forecasts the issue hours of M.  {alpha: forecasts}."""
    out = {a: [] for a in alphas}
    for M in pd.period_range(start, end, freq="M"):
        a = pd.Timestamp(M.start_time).tz_localize(TZ).tz_convert("UTC")
        b = pd.Timestamp((M + 1).start_time).tz_localize(TZ).tz_convert("UTC")
        tr = F.index + pd.Timedelta(hours=max(HORIZONS)) < a
        te = (F.index >= a) & (F.index < b)
        models = fit(F[tr], T[tr], now=a, fset=fset, halflife=halflife, alphas=alphas)
        for al in alphas:
            out[al].append(predict(F[te], models[al]))
    return {al: pd.concat(v) for al, v in out.items()}


def merge(models: dict) -> dict:
    """One model from {h: model fitted with that horizon's configuration}."""
    return dict(config={h: dict(fset=m["fset"], alpha=m["alpha"], halflife=m["halflife"]) for h, m in models.items()},
                coef={k: v for h, m in models.items() for k, v in m["coef"].items() if k[1] == h})


def to_json(model: dict) -> dict:
    j = {k: v for k, v in model.items() if k != "coef"}
    j = json.loads(json.dumps(j, default=str).replace("Infinity", '"inf"'))
    j["coef"] = {f"{H},{h}": dict(cols=cols, mu=[float(x) for x in mu], sd=[float(x) for x in sd], c=[float(x) for x in c])
                 for (H, h), (cols, mu, sd, c) in sorted(model["coef"].items())}
    return j


def from_json(j: dict) -> dict:
    coef = {}
    for k, v in j["coef"].items():
        H, h = (int(x) for x in k.split(","))
        coef[(H, h)] = (v["cols"], np.array(v["mu"]), np.array(v["sd"]), np.array(v["c"]))
    return {**{k: v for k, v in j.items() if k != "coef"}, "coef": coef}
