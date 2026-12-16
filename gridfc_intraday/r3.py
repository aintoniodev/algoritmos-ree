"""The round-3 intraday model (PREREG-4): a correction of the round-3 day-ahead forecast for the next 6 hours.

Same issue rules as `core` and `rich`: issue at HH:50, 5-minute "Real" samples stamped <= HH:35, complete hours
<= H-1, the issued day-ahead series up to H+6 (they are issued at 09:50 of the day before), the calendar.  The
target is err(H+h) = y(H+h) - base(H+h), h = 1..6, where `base` is the extended round-3 day-ahead forecast (see
gridfc_intraday.r3_inputs: the issued gridfc_mw from 2021-04, the F1 members' mean 2020-04..2021-03, ridge_v2
before).  Port of the research branch r3_intraday4 (its `best.py::predict_intraday`):

1. ridge: mean of 6 standardised ridges per (local issue hour, h) on the rich features plus the analog ramps
   (half-lives 365 / 730 / inf days x alpha 0.5 / 2 times the rich alpha of h), Huber-weighted by the residuals of
   a first walk-forward ridge; refitted monthly from 2020-01 on the issue hours H with H + 6 h < month start;
2. LightGBM on the ridge residual, refitted quarterly from 2024Q1 on the issue hours H with H + 7 h < quarter
   start: a horizon-shared model (4 seeds), an h = 1 model with raw 5-minute nowcast features (3 seeds) and one
   model per h = 2..6; combined with the per-h shrink below;
3. bias: half of a per-(local issue hour, h) EWMA (half-life 14 days) of the residuals since 2025-12-11.

Deviations from the research code (all measured in `python -m gridfc_intraday.r3 backtest`): the ridge weights
age from a fixed date instead of the end of the data (same solution up to rounding), LightGBM is told to build
column-wise histograms (`force_col_wise`), and the dates follow the data instead of ending in 2026-11.

Fitted models live in a store (`Store`): one file of ridge coefficients per month and the LightGBM boosters of
every quarter, each written once and never rewritten.  The backtest and the live issue predict from the same
files, so the value issued at H:50 is the backtest value of that issue hour.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import rich
from .core import HORIZONS, TZ

H6 = max(HORIZONS)
RIDGE_START = "2020-01"        # first month of the ridge walks; their scale rows are the issue hours before it
GBM_START = "2024-01"          # first month with the LightGBM layer (and so with a forecast)
SCALE_END = "2024-01"          # the Huber scale is taken on the residuals of the issue hours before this month
NEW = pd.Timestamp("2025-12-11", tz=TZ)   # the bias reads residuals of issue hours from here on
RICH_CFG = {1: (730.0, 10.0), 2: (730.0, 30.0), 3: (365.0, 30.0), 4: (365.0, 30.0), 5: (365.0, 30.0), 6: (730.0, 100.0)}
MEMBERS = [(hl, m) for hl in (365.0, 730.0, np.inf) for m in (0.5, 2.0)]
HUBER_K = 2.0
SHRINK = {1: 0.5, 2: 0.75, 3: 0.75, 4: 0.8, 5: 0.8, 6: 0.8}
W_H1, W_PERH = 0.5, 0.25
N_SHARED, N_H1 = 4, 3
ROUNDS = 500
BIAS_HL, BIAS_W, BIAS_MIN = 14.0, 0.5, 5
GBM_PARAMS = dict(objective="l1", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, num_threads=2, verbose=-1, seed=0, max_bin=63,
                  force_col_wise=True)
H1_PARAMS = dict(GBM_PARAMS, min_data_in_leaf=300)
MEMBER_COLS = ("f1_ridge", "f1_mlp", "f1_gbm_reg")      # the F1 members (research: adapt_v2, day_mlp, gbm_reg)

# ------------------------------------------------------------------ feature lists
GBM_COMMON = ["es_35", "es_last15", "es_slope15", "es_slope35", "e1", "e2", "e24_mean", "e168", "is_wknd", "hol_frac",
              "hol_frac_p1", "doy_sin", "doy_cos", "lh", "dow", "b_ramp_p1"]
PROF = ([f"{p}_{n}_h{k}" for p, ns in (("ramp", ("d1", "d7", "d14", "d2")), ("hramp", ("d1", "d7"))) for n in ns
         for k in HORIZONS] + [f"b_diff_h{k}" for k in HORIZONS])
H1_NEW = ["r_sl30", "r_cv30", "r_sl60", "r_cv60", "r_d24_mean", "r_d24_end", "r_d168_mean", "r_d168_end",
          "r_d24_sl30", "r_d168_sl30", "r_d24_cv30", "r_gap_base"]


def ridge_cols(h: int) -> list[str]:
    return list(dict.fromkeys(rich.columns("rich", h) + PROF))


def gbm_cols(h: int) -> list[str]:
    """The research list, duplicates included (ramp_d1 / ramp_d7 twice): they change LightGBM's column sampling."""
    return (GBM_COMMON + [f"b_diff_h{h}", f"ramp_d1_h{h}", f"ramp_d7_h{h}", f"e_tgt_m24_h{h}"]
            + [f"ramp_{n}_h{h}" for n in ("d1", "d7", "d14", "d2")] + [f"hramp_{n}_h{h}" for n in ("d1", "d7")]
            + [f"cs_h{h}", f"cs_d_h{h}", "e_d1_eve", "g4_d0", f"g4_d{h}", "pd_d0", f"pd_d{h}", f"sw_h{h}", f"cc_h{h}",
               f"swcs_h{h}", f"sw_d_h{h}"] + [f"mem_{m}_d{h}" for m in MEMBER_COLS] + [f"mem_spread_d{h}", "f2_d0", f"f2_d{h}"])


def h1_cols() -> list[str]:
    return gbm_cols(1) + H1_NEW


# ------------------------------------------------------------------ features
def solar_cs(idx) -> np.ndarray:
    """Clear-sky proxy: max(0, sin(solar elevation)) at Madrid in the middle of each UTC hour."""
    t = idx + pd.Timedelta(minutes=30)
    doy = t.dayofyear.values
    hr = t.hour.values + t.minute.values / 60
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    ha = np.deg2rad(15 * (hr + -3.7 / 15 - 12))
    la = np.deg2rad(40.0)
    return np.maximum(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha), 0.0)


def _fit_poly(u, vals, deg):
    X = np.vstack([u ** p for p in range(deg + 1)]).T
    B = np.linalg.pinv(X)
    ok = np.isfinite(vals).all(1)
    out = np.full((len(vals), deg + 1), np.nan)
    if ok.any():
        out[ok] = vals[ok] @ B.T
    return out


SLOTS = list(range(-55, 40, 5))      # minutes from H:00 of the samples read, all stamped <= H:35
S30, S60 = list(range(0, 40, 5)), list(range(-25, 40, 5))


def h1_raw(F: pd.DataFrame, r5: pd.Series, base: pd.Series) -> pd.DataFrame:
    """Raw 5-minute nowcast features of the h = 1 model: slope / curvature over the last 30 and 60 minutes and
    deviations from the same slots one day and one week before.  A row with a missing slot is left NaN."""
    r = r5[r5 > rich.BLACKOUT_MW].sort_index()
    idx = F.index
    V = pd.DataFrame({s: r.reindex(idx + pd.Timedelta(minutes=s)).to_numpy(float) for s in SLOTS}, index=idx)
    V = V.ffill(axis=1)
    V = V.where(V.notna().all(axis=1)).interpolate(axis=1, limit_direction="both")
    new = {}
    c30 = _fit_poly(np.array(S30) / 60.0, V[S30].to_numpy(float), 2)
    c60 = _fit_poly(np.array(S60) / 60.0, V[S60].to_numpy(float), 2)
    new["r_sl30"], new["r_cv30"], new["r_sl60"], new["r_cv60"] = c30[:, 1], c30[:, 2], c60[:, 1], c60[:, 2]
    d24, d168 = V[S30] - V[S30].shift(24), V[S30] - V[S30].shift(168)
    new["r_d24_mean"], new["r_d24_end"] = d24.mean(axis=1).values, d24[35].values
    new["r_d168_mean"], new["r_d168_end"] = d168.mean(axis=1).values, d168[35].values
    N = pd.DataFrame(new, index=idx)
    N["r_d24_sl30"] = N["r_sl30"] - N["r_sl30"].shift(24)
    N["r_d168_sl30"] = N["r_sl30"] - N["r_sl30"].shift(168)
    N["r_d24_cv30"] = N["r_cv30"] - N["r_cv30"].shift(24)
    N["r_gap_base"] = V[35].values - base.reindex(idx).values
    return pd.concat([F, N], axis=1)


def features(A: pd.DataFrame, r5: pd.Series) -> pd.DataFrame:
    """One row per issue hour H (UTC hour start) of the 5-minute data: everything the model reads at H:50.
    A: hourly inputs (gridfc_intraday.r3_inputs.frame): y, base, base_f1, old, the F1 members, g4, sw, cc."""
    base, y = A["base"], A["y"]
    F = rich.features(r5, base)
    idx = F.index
    at = lambda s, k: s.reindex(idx + pd.Timedelta(hours=k)).to_numpy(float)  # noqa: E731
    new = {}
    r = r5[r5 > rich.BLACKOUT_MW]
    s35 = r[r.index.minute == 35]
    s35.index = s35.index.floor("1h")
    s35 = s35.reindex(idx)
    for h in HORIZONS:                                  # analog ramps (research feats.ramps / ramps2)
        bd = F[f"b_diff_h{h}"].to_numpy(float)
        for lag, nm in ((24, "d1"), (168, "d7"), (48, "d2"), (336, "d14")):
            new[f"ramp_{nm}_h{h}"] = at(y, h - lag) - s35.shift(lag).to_numpy(float) - bd
        db = at(base, h) - at(base, -1)
        for lag, nm in ((24, "d1"), (168, "d7")):
            new[f"hramp_{nm}_h{h}"] = (at(y, h - lag) - at(y, -1 - lag)) - db
    c0 = solar_cs(idx)
    for h in HORIZONS:
        ch = solar_cs(idx + pd.Timedelta(hours=h))
        new[f"cs_h{h}"], new[f"cs_d_h{h}"] = ch, ch - c0
    dd = A["g4"] - base
    for k in range(H6 + 1):
        new[f"g4_d{k}"] = at(dd, k)
    eh = F["e1"].shift(-1)
    loc = idx.tz_convert(TZ)
    day = pd.Series(loc.normalize().tz_localize(None), index=idx)
    m = (loc.hour >= 19) & (loc.hour <= 22)
    ev = eh[m].groupby(day[m].values).mean()
    new["e_d1_eve"] = ev.reindex((day - pd.Timedelta(days=1)).values).to_numpy(float)
    pdd, f2 = A["old"] - base, base - A["base_f1"]
    new["pd_d0"], new["f2_d0"] = at(pdd, 0), at(f2, 0)
    sw0 = at(A["sw"], 0)
    for h in HORIZONS:
        new[f"pd_d{h}"], new[f"f2_d{h}"] = at(pdd, h), at(f2, h)
        swh = at(A["sw"], h)
        new[f"sw_h{h}"], new[f"cc_h{h}"] = swh, at(A["cc"], h)
        new[f"swcs_h{h}"], new[f"sw_d_h{h}"] = swh * new[f"cs_h{h}"], swh - sw0
        bt = at(base, h)
        mem = np.vstack([at(A[c], h) for c in MEMBER_COLS])
        for c, v in zip(MEMBER_COLS, mem):
            new[f"mem_{c}_d{h}"] = v - bt
        with np.errstate(all="ignore"):
            ok = np.isfinite(mem).any(0)
            new[f"mem_spread_d{h}"] = np.where(ok, np.nanmax(np.where(ok, mem, 0), 0) - np.nanmin(np.where(ok, mem, 0), 0), np.nan)
    new["lh"], new["dow"] = loc.hour, loc.dayofweek
    F = pd.concat([F, pd.DataFrame(new, index=idx)], axis=1)
    return h1_raw(F, r5, base)


def targets(A: pd.DataFrame, idx) -> pd.DataFrame:
    return rich.targets(A["y"], A["base"], idx)


# ------------------------------------------------------------------ calendar helpers
def month_start(M) -> pd.Timestamp:
    return pd.Timestamp(pd.Period(M, "M").start_time).tz_localize(TZ).tz_convert("UTC")


def quarter_of(M) -> str:
    M = pd.Period(M, "M")
    return f"{M.year}Q{(M.month - 1) // 3 + 1}"


def quarter_months(q: str) -> pd.PeriodIndex:
    p = pd.Period(q, "Q")
    return pd.period_range(p.asfreq("M", "s"), p.asfreq("M", "e"), freq="M")


def row_months(idx) -> pd.PeriodIndex:
    return pd.PeriodIndex(idx.tz_convert(TZ).tz_localize(None), freq="M")


# ------------------------------------------------------------------ ridge walk
def ridge_walk(F, T, cols_fn, cfg, start, end, sample_weight=None, keep=()):
    """Monthly walk-forward ridge per (local issue hour, h) (research intraday/fridge.walk): month M is fitted on
    the issue hours H with H + 6 h < M-01 00:00 Madrid, weights 0.5 ** (age at the month start / half-life);
    features standardised with the issue hours before the first month.  Returns (forecasts 1..6, {month: {(H, h):
    (mu, sd, coef)}} for the months in `keep`)."""
    months = pd.period_range(start, end, freq="M")
    bounds = [(month_start(M), month_start(M + 1)) for M in months]
    a0 = bounds[0][0]
    idx = F.index
    lh = idx.tz_convert(TZ).hour.values
    tnum = (idx - a0).total_seconds().values / 86400.0
    starts = np.array([b[0].to_datetime64() for b in bounds])
    blk = np.searchsorted(starts, (idx + pd.Timedelta(hours=H6)).values, side="right")
    valid = F["es_35"].notna().values & F["e1"].notna().values
    keep = {str(M) for M in keep}
    coefs = {str(M): {} for M in months if str(M) in keep}
    res = {}
    for h in HORIZONS:
        hl, alpha = cfg[h]
        Xall = F[cols_fn(h)].to_numpy(float)
        y = T[h].to_numpy(float)
        w = 0.5 ** (-tnum / hl) if np.isfinite(hl) else np.ones(len(tnum))
        if sample_weight is not None:
            w = w * sample_weight[h]
        out = np.full(len(F), np.nan)
        for H in np.unique(lh):
            rowsH = lh == H
            tr0 = rowsH & valid & np.isfinite(y) & (blk == 0)
            if tr0.sum() < 40:
                continue
            mu, sd = np.nanmean(Xall[tr0], 0), np.nanstd(Xall[tr0], 0)
            mu = np.where(np.isfinite(mu), mu, 0.0)
            sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
            Am = _design(Xall[rowsH], mu, sd)
            yy, ww, bb = y[rowsH], w[rowsH], blk[rowsH]
            ok = valid[rowsH] & np.isfinite(yy)
            p = Am.shape[1]
            G, g = np.zeros((len(months) + 1, p, p)), np.zeros((len(months) + 1, p))
            for k in range(len(months) + 1):
                m = ok & (bb == k)
                if m.any():
                    Aw = Am[m] * ww[m, None]
                    G[k], g[k] = Aw.T @ Am[m], Aw.T @ yy[m]
            Gc, gc = np.cumsum(G, 0), np.cumsum(g, 0)
            ii = np.flatnonzero(rowsH)
            for k, (a, b) in enumerate(bounds):
                te = (idx[rowsH] >= a) & (idx[rowsH] < b)
                M = str(months[k])
                if not te.any() and M not in coefs:
                    continue
                ta = (a - a0).total_seconds() / 86400.0
                s = 0.5 ** (-ta / hl) if np.isfinite(hl) else 1.0
                P = np.eye(p) * alpha * s
                P[0, 0] = 0
                c = np.linalg.solve(Gc[k] + P, gc[k])
                out[ii[te]] = Am[te] @ c
                if M in coefs:
                    coefs[M][(int(H), h)] = (mu, sd, c)
        res[h] = out
    return pd.DataFrame(res, index=F.index), coefs


def _design(X, mu, sd):
    return np.c_[np.ones(len(X)), np.clip(np.nan_to_num((X - mu) / sd), -8, 8)]


def ridge_predict(F, coefs: dict, cols_fn) -> pd.DataFrame:
    """Forecasts of one ridge from the coefficients of the month each row belongs to ({month: {(H, h): ...}})."""
    lh = F.index.tz_convert(TZ).hour.values
    mon = row_months(F.index).astype(str)
    out = np.full((len(F), len(HORIZONS)), np.nan)
    for h in HORIZONS:
        X = F[cols_fn(h)].to_numpy(float)
        for M in np.unique(mon):
            C = coefs[M]
            for H in np.unique(lh[mon == M]):
                r = np.flatnonzero((mon == M) & (lh == H))
                if (int(H), h) in C:
                    mu, sd, c = C[(int(H), h)]
                    out[r, h - 1] = _design(X[r], mu, sd) @ c
    return pd.DataFrame(out, index=F.index, columns=list(HORIZONS))


def huber_weights(F, T, end):
    """Weights min(1, 2 s / |r|) on the residuals r of a first walk-forward ridge; s from the hours before 2024-01."""
    P0, _ = ridge_walk(F, T, ridge_cols, RICH_CFG, RIDGE_START, end)
    pre = F.index < month_start(SCALE_END)
    W = {}
    for h in HORIZONS:
        r = (T[h] - P0[h]).values
        s = np.nanmedian(np.abs(r[pre])) * 1.4826
        with np.errstate(all="ignore"):
            w = np.minimum(1.0, HUBER_K * s / np.maximum(np.abs(r), 1e-6))
        W[h] = np.where(np.isfinite(w), w, 1.0)
    return W


def member_cfg(hl, m):
    return {h: (hl, al * m) for h, (_, al) in RICH_CFG.items()}


# ------------------------------------------------------------------ LightGBM layer
def _gbm_X(F, R, rows, h, cols, shared):
    X = F.loc[rows, cols].to_numpy(float)
    parts = [X, np.full(len(X), h)] if shared else [X]
    return np.column_stack(parts + [R.loc[rows, h].to_numpy(float)])


def gbm_fit(F, T, R, q: str) -> dict:
    """The LightGBM boosters of quarter q, fitted on the issue hours H with H + 7 h < quarter start (and a ridge
    forecast): {name: booster}."""
    import lightgbm as lgb
    a = month_start(quarter_months(q)[0])
    tr = (F.index + pd.Timedelta(hours=H6 + 1) < a) & R[1].notna().values
    out = {}
    X = np.vstack([_gbm_X(F, R, tr, h, gbm_cols(h), True) for h in HORIZONS])
    y = np.concatenate([(T[h] - R[h])[tr].to_numpy(float) for h in HORIZONS])
    ok = np.isfinite(y)
    for s in range(N_SHARED):
        out[f"shared_s{s}"] = lgb.train(dict(GBM_PARAMS, seed=s), lgb.Dataset(X[ok], y[ok]), ROUNDS)
    del X, y
    X = _gbm_X(F, R, tr, 1, h1_cols(), False)
    y = (T[1] - R[1])[tr].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(X).any(1)
    for s in range(N_H1):
        out[f"h1_s{s}"] = lgb.train(dict(H1_PARAMS, seed=s), lgb.Dataset(X[ok], y[ok]), ROUNDS)
    for h in range(2, H6 + 1):
        X = _gbm_X(F, R, tr, h, gbm_cols(h), False)
        y = (T[h] - R[h])[tr].to_numpy(float)
        ok = np.isfinite(y)
        out[f"ded_h{h}"] = lgb.train(dict(GBM_PARAMS, seed=0), lgb.Dataset(X[ok], y[ok]), ROUNDS)
    return out


def gbm_predict(F, R, boosters: dict, rows) -> dict:
    """{"G": shared mean (DataFrame 1..6), "g1": h = 1 model mean, "D": {h: per-h model}} on `rows`."""
    G = pd.DataFrame({h: sum(boosters[f"shared_s{s}"].predict(_gbm_X(F, R, rows, h, gbm_cols(h), True))
                             for s in range(N_SHARED)) / N_SHARED for h in HORIZONS}, index=F.index[rows])
    X1 = _gbm_X(F, R, rows, 1, h1_cols(), False)
    g1 = pd.Series(sum(boosters[f"h1_s{s}"].predict(X1) for s in range(N_H1)) / N_H1, index=F.index[rows])
    D = {h: pd.Series(boosters[f"ded_h{h}"].predict(_gbm_X(F, R, rows, h, gbm_cols(h), False)), index=F.index[rows])
         for h in range(2, H6 + 1)}
    return dict(G=G, g1=g1, D=D)


# ------------------------------------------------------------------ combination
def combine(R, G, g1, D) -> pd.DataFrame:
    """h1: ridge + .5 h1 model + .25 shared; h2-6: ridge + shrink x (.75 shared + .25 per-h model)."""
    P0 = pd.DataFrame({h: R[h] + SHRINK[h] * G[h] for h in HORIZONS})
    P0[1] = R[1] + W_H1 * g1 + (1 - W_H1) * SHRINK[1] * G[1]
    for h in range(2, H6 + 1):
        P0[h] = R[h] + SHRINK[h] * ((1 - W_PERH) * G[h] + W_PERH * D[h])
    return P0


def ewma_bias(P0, T, since=NEW) -> pd.DataFrame:
    """Per (local issue hour, h): EWMA (half-life 14 issues of that hour) of the past residuals T - P0 of the
    issue hours >= since; the issue itself and later ones never enter (shift by one)."""
    out = pd.DataFrame(0.0, index=P0.index, columns=P0.columns)
    key = np.asarray(P0.index.tz_convert(TZ).hour)
    for h in P0.columns:
        r = (T[h].reindex(P0.index) - P0[h]).where(P0.index >= since)
        df = pd.DataFrame({"r": r.values, "k": key}, index=P0.index)
        b = df.groupby("k")["r"].transform(
            lambda s: s.shift(1).ewm(halflife=BIAS_HL, ignore_na=True, min_periods=BIAS_MIN).mean())
        out[h] = b.fillna(0.0).values
    return out


# ------------------------------------------------------------------ the model store
class Store:
    """Fitted models, each file written once: ridge/<YYYY-MM>.pkl ({member: {(H, h): (mu, sd, coef)}}) and
    gbm/<YYYYQn>/<name>.txt (LightGBM text models)."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def ridge_file(self, M) -> Path:
        return self.root / "ridge" / f"{pd.Period(M, 'M')}.pkl"

    def gbm_dir(self, q: str) -> Path:
        return self.root / "gbm" / q

    def has_ridge(self, M) -> bool:
        return self.ridge_file(M).exists()

    def has_gbm(self, q) -> bool:
        return (self.gbm_dir(q) / "done").exists()

    def put_ridge(self, M, coefs: dict):
        f = self.ridge_file(M)
        if f.exists():
            return
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(coefs, protocol=4))
        tmp.rename(f)

    def put_gbm(self, q, boosters: dict):
        d = self.gbm_dir(q)
        if self.has_gbm(q):
            return
        d.mkdir(parents=True, exist_ok=True)
        for k, b in boosters.items():
            (d / f"{k}.txt").write_text(b.model_to_string())
        (d / "done").write_text("")

    def ridge(self, M) -> dict:
        return pickle.loads(self.ridge_file(M).read_bytes())

    def gbm(self, q) -> dict:
        import lightgbm as lgb
        if not self.has_gbm(q):
            raise FileNotFoundError(f"no LightGBM models for {q} in {self.root}: run prepare")
        return {f.stem: lgb.Booster(model_str=f.read_text()) for f in sorted(self.gbm_dir(q).glob("*.txt"))}


def say(*a):
    print(*a, flush=True)


def prepare(F, T, end, store: Store, log=None) -> None:
    """Fit and store every missing model of the months GBM_START..end (ridge coefficients of each month, boosters
    of each quarter), from the issue hours before each month / quarter only."""
    log = log or say
    months = pd.period_range(GBM_START, end, freq="M")
    quarters = sorted({quarter_of(M) for M in months})
    need_r = [M for M in months if not store.has_ridge(M)]
    need_g = [q for q in quarters if not store.has_gbm(q)]
    if not need_r and not need_g:
        return
    import time
    t = time.time()
    W = huber_weights(F, T, end)
    Rs, keep = [], {}
    for i, (hl, m) in enumerate(MEMBERS):
        R_i, c_i = ridge_walk(F, T, ridge_cols, member_cfg(hl, m), RIDGE_START, end, sample_weight=W, keep=need_r)
        Rs.append(R_i)
        for M, c in c_i.items():
            keep.setdefault(M, {})[i] = c
    for M in need_r:
        store.put_ridge(M, keep[str(M)])
    log(f"  ridges {RIDGE_START}..{end} ({len(need_r)} months stored) in {time.time() - t:.0f}s")
    R = sum(Rs) / len(Rs)
    for q in need_g:
        t = time.time()
        store.put_gbm(q, gbm_fit(F, T, R, q))
        log(f"  LightGBM {q} in {time.time() - t:.0f}s")


def predict(F, T, store: Store, rows) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(P, P0): error forecasts err(H+h) for the issue hours `rows` (boolean mask on F, months >= GBM_START) with
    and without the bias term, from the stored models of each row's month and quarter.  The bias of a row reads
    the residuals of the earlier rows in `rows` from NEW on, so `rows` must start before NEW (or at GBM_START)."""
    rows = np.asarray(rows)
    idx = F.index[rows]
    mon = row_months(idx)
    coefs = {i: {} for i in range(len(MEMBERS))}
    for M in sorted(set(mon.astype(str))):
        c = store.ridge(M)
        for i in coefs:
            coefs[i][M] = c[i]
    Fr = F[rows]
    R = sum(ridge_predict(Fr, coefs[i], ridge_cols) for i in coefs) / len(coefs)
    parts = []
    qs = np.array([quarter_of(M) for M in mon])
    for q in sorted(set(qs)):
        sel = qs == q
        g = gbm_predict(Fr, R, store.gbm(q), sel)
        parts.append(combine(R[sel], g["G"], g["g1"], g["D"]))
    P0 = pd.concat(parts).sort_index()
    P = P0 + BIAS_W * ewma_bias(P0, T.reindex(P0.index))
    return P, P0
