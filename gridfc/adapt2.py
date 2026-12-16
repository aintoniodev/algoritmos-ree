"""Two adaptive layers on top of a member's own walk-forward forecast history (`a2post`).

  layer 2, regression adapter: for each target day D and local hour h, a weighted ridge over the days D-2..D-56
     (half-life 21 d, slopes shrunk with lam 0.02, 25 % shrink to the pooled mean, holidays / bridges / Christmas
     left out) of the member's relative error y/p - 1 on that day's own 48 h-lead forecast of radiation, HDD,
     CDD, cloud, wind and precipitation, predicted with D's forecast.  For forecast days >= 2024-01-01 the history
     rows before 2024-01-01 see obs-filled radiation / cloud (gridfc.regime.obsfilled).
  layer 3, stage 2: 24 per-hour ridges refitted monthly on target days <= month start - 2 (recency half-life 730 d)
     predicting y/p2 - 1 from the member's errors of D-1 local hours 0..8, D-2 (hour, mean, midday, evening), D-3,
     D-7, D-14, a same-weekday EWMA, an adapter-style EWMA, layer 2's own correction, Monday / Friday / weekend
     intercepts and the D-1 09:00-09:35 five-minute error.  No correction on holidays, bridges or Christmas.

Everything a day's correction reads is known at D-1 09:50: errors of days <= D-2, the morning of D-1 (hours
0..8 and the 09:00-09:35 samples) and D's own forecast weather.  The output of a day never depends on later days,
so running it on a longer history gives the same values for the earlier days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar import holiday_table
from . import regime

REGS = ("sw", "hdd", "cdd", "cc", "wind", "precip")
STAGE2 = dict(special_zero=True, lam=0.1, rec_hl=730, p0level=True)


# ------------------------------------------------------------------ date x hour matrices
def to_mat(s: pd.Series, meta: pd.DataFrame) -> pd.DataFrame:
    """Hourly Series -> DataFrame (local date x local hour 0..23); the repeated autumn hour is averaged."""
    m = meta.reindex(s.index)
    df = pd.DataFrame({"d": pd.to_datetime(m["date"].values), "h": m["hour"].values, "v": s.values})
    return df.pivot_table(index="d", columns="h", values="v", aggfunc="mean").reindex(columns=range(24))


def from_mat(M: pd.DataFrame, meta: pd.DataFrame, index) -> pd.Series:
    m = meta.reindex(index)
    d = pd.to_datetime(m["date"].values)
    h = m["hour"].values
    ri = M.index.get_indexer(d)
    vals = np.full(len(index), np.nan)
    ok = ri >= 0
    vals[ok] = M.to_numpy()[ri[ok], h[ok]]
    return pd.Series(vals, index=index)


def base_R(base: pd.Series, meta: pd.DataFrame) -> pd.DataFrame:
    """Relative error y/p - 1 (clipped to +-0.3) on a full daily index through the last forecast day (which, live,
    has no measured hour yet: its row is all NaN but present, so that day gets its correction)."""
    R = to_mat((meta["y"].reindex(base.index) / base - 1).clip(-0.3, 0.3), meta)
    last = pd.to_datetime(meta["date"].reindex(base.index)).max()
    return R.reindex(pd.date_range(R.index.min(), max(R.index.max(), last), freq="D"))


def special_days(days: pd.DatetimeIndex) -> np.ndarray:
    """Holidays (>10 % of the population), bridges and Dec 22..Jan 7.  The table is padded: a day's flag never
    depends on where the history ends."""
    ht = holiday_table(str((days.min() - pd.Timedelta(days=10)).date()),
                       str((days.max() + pd.Timedelta(days=10)).date())).reindex(days)
    md = days.month * 100 + days.day
    xmas = (md >= 1222) | (md <= 107)
    return ((ht.hol_frac > 0.1) | (ht.bridge > 0) | xmas).values


# ------------------------------------------------------------------ layer 2
def reg_adapter(base, meta, ds, start, stop=None, W=56, hl=21, lam=0.02, rclip=0.1, regs=REGS, shrink=0.25) -> pd.Series:
    """Corrected base on the days start <= D (< stop); other days are left as they are."""
    R = base_R(base, meta).clip(-rclip, rclip)
    full = R.index
    wx = ds.wx
    src = {"sw": wx["sw_blend"] / 300.0, "hdd": wx["hdd"] / 5.0, "cdd": wx["cdd"] / 5.0, "cc": wx["cc_blend"] / 50.0,
           "wind": wx["wind"] / 10.0, "precip": wx["precip"]}
    Xs = np.stack([to_mat(src[k].reindex(meta.index), meta).reindex(full).to_numpy() for k in regs], -1)
    Rv = R.to_numpy().copy()
    Rv[special_days(full)] = np.nan
    k = Xs.shape[-1]
    C = np.full(Rv.shape, np.nan)
    ages = np.arange(2, W + 1)
    w = 0.5 ** (ages / hl)
    todo = full >= pd.Timestamp(start)
    if stop is not None:
        todo &= full < pd.Timestamp(stop)
    for i in np.where(todo)[0]:
        rows = i - ages
        y, X = Rv[rows], Xs[rows]
        ok = np.isfinite(y)                       # missing regressors enter as 0
        ww = w[:, None] * ok
        X0, y0 = np.nan_to_num(X), np.nan_to_num(y)
        sw_ = ww.sum(0)
        xm = (ww[..., None] * X0).sum(0) / np.maximum(sw_, 1e-9)[:, None]
        ym = (ww * y0).sum(0) / np.maximum(sw_, 1e-9)
        Xc = (X0 - xm[None]) * ok[..., None]
        G = np.einsum("wh,whi,whj->hij", ww, Xc, Xc) + lam * np.eye(k)[None] * sw_[:, None, None] + 1e-9 * np.eye(k)[None]
        b = np.einsum("wh,whi,wh->hi", ww, Xc, y0 - ym[None])
        beta = np.linalg.solve(G, b[..., None])[..., 0]
        pred = ym + ((np.nan_to_num(Xs[i]) - xm) * beta).sum(-1)
        if shrink:
            pred = (1 - shrink) * pred + shrink * np.nansum(ww * y0) / max(ww.sum(), 1e-9)
        C[i] = np.where(ok.sum(0) >= 7, pred, np.nan)
    Cdf = pd.DataFrame(C, index=full, columns=range(24)).clip(-0.2, 0.2)
    return base * (1 + from_mat(Cdf, meta, base.index).fillna(0))


# ------------------------------------------------------------------ layer 3
def ewma_known(R, halflife, window, min_n=7):
    num = den = cnt = 0
    for k in range(2, window + 1):
        s = R.shift(k)
        w = 0.5 ** (k / halflife)
        ok = s.notna()
        num = num + s.fillna(0) * w
        den = den + ok * w
        cnt = cnt + ok
    return (num / den).where(cnt >= min_n)


def build_feats(R, Rs, cfg) -> dict:
    """Rs: R with special days blanked.  name -> DataFrame (date x hour); only errors known at D-1 09:50."""
    H = list(range(24))
    F = {}
    bc = lambda s: pd.DataFrame(np.repeat(s.values[:, None], 24, 1), index=R.index, columns=H)  # noqa: E731
    sh = Rs.shift
    mor = sh(1)[list(range(9))]
    F["ewma"] = ewma_known(Rs, cfg.get("hl", 14), cfg.get("win", 42))
    F["mor_mean"] = bc(mor.mean(1))
    F["mor_h8"] = bc(mor[8])
    F["mor_h7"] = bc(mor[7])
    F["mor_h5"] = bc(mor[[3, 4, 5]].mean(1))
    F["d1_samehour"] = sh(1).where(np.broadcast_to(np.array(H)[None, :] <= 8, R.shape))
    F["d2h"] = sh(2)
    F["d2mean"] = bc(sh(2).mean(1))
    F["d2eve"] = bc(sh(2)[list(range(18, 24))].mean(1))
    F["d2mid"] = bc(sh(2)[list(range(11, 17))].mean(1))
    F["d7h"] = sh(7)
    F["d14h"] = sh(14)
    F["d7mean"] = bc(sh(7).mean(1))
    F["dow_ewma"] = (sh(7).fillna(0) * 1 + sh(14).fillna(0) * 0.6 + sh(21).fillna(0) * 0.36) / 1.96
    F["d3h"] = sh(3)
    F["d3mean"] = bc(sh(3).mean(1))
    return F


def fit_predict(R, F, special, cfg, start, end) -> pd.DataFrame:
    """Monthly refit (months start..end) of 24 per-hour ridges on target days <= month start - 2."""
    names = list(F)
    A = np.nan_to_num(np.stack([F[n].to_numpy() for n in names], -1), nan=0.0)
    np.clip(A, -0.1, 0.1, out=A)
    T = R.to_numpy()
    days = R.index
    age_ok = days >= pd.Timestamp("2019-03-01")
    C = pd.DataFrame(np.nan, index=days, columns=list(range(24)))
    hl, lam = cfg.get("rec_hl", 365), cfg.get("lam", 0.01)
    for p in pd.period_range(start, end, freq="M"):
        a, b = p.start_time, p.end_time
        te = a - pd.Timedelta(days=2)
        trm = age_ok & (days <= te) & ~special
        pm = (days >= a) & (days <= b)
        w = 0.5 ** ((te - days[trm]).days.values / hl)
        for h in range(24):
            Xh, yh = A[trm, h, :], T[trm, h]
            ok = np.isfinite(yh)
            Xh, yh, wh = Xh[ok], np.clip(yh[ok], -0.1, 0.1), w[ok]
            sw = wh.sum()
            xm = (Xh * wh[:, None]).sum(0) / sw
            ym = (yh * wh).sum() / sw
            Xc = Xh - xm
            Xw = Xc * wh[:, None]
            G = Xc.T @ Xw
            G = G + lam * np.trace(G) / len(names) * np.eye(len(names))
            beta = np.linalg.solve(G, Xw.T @ (yh - ym))
            C.loc[pm, h] = A[pm, h, :] @ beta + (ym - xm @ beta)
    return C


def stage2(base, p0, meta, ds, start, end, cfg=STAGE2) -> pd.Series:
    R, T = base_R(base, meta), base_R(p0, meta)
    full = R.index
    special = special_days(full)
    Rs = R.copy()
    Rs[special] = np.nan
    F = build_feats(R, Rs, cfg)
    F["p0corr"] = to_mat(p0 / base - 1, meta).reindex(full)
    bc = lambda v: pd.DataFrame(np.repeat(np.asarray(v, float)[:, None], 24, 1), index=full, columns=list(range(24)))  # noqa: E731
    dw = full.dayofweek.values
    for k, d in (("mon", 0), ("fri", 4), ("sat", 5), ("sun", 6)):
        F[f"dw_{k}"] = bc((dw == d) * 0.1)
    # D-1 09:00-09:35 five-minute demand against the base's D-1 hour-9 forecast
    P = to_mat(base, meta).reindex(full)
    Y = to_mat(meta["y"].reindex(base.index), meta).reindex(full)
    m9 = ds.m9.copy()
    m9.index = pd.to_datetime(m9.index)
    m9 = m9.reindex(full)
    q = m9 / Y[9]                                            # 09:00-09:35 mean / hourly 09 mean, same day
    qbar = q.shift(1).rolling(14, min_periods=5).median()    # day d: days d-1..d-14
    e9 = (m9 / (P[9] * qbar) - 1).shift(1)                   # target day D reads day D-1
    F["e9"] = bc(e9.values)
    F["e9_m_mor"] = bc((e9 - Rs.shift(1)[8]).values)
    C = fit_predict(T, F, special, cfg, start, end)
    C[special] = 0.0
    C = C.clip(-0.2, 0.2)
    return p0 * (1 + from_mat(C, meta, p0.index).fillna(0))


def a2post(pred: pd.Series, ds, meta: pd.DataFrame) -> pd.Series:
    """Layers 2 and 3 on a member's walk-forward history `pred` (hourly UTC).  meta: hour, dow, date of the
    dataset rows (gridfc.features frame); the measured target is taken from ds.  Stage 2 starts 3 months after
    the first forecast and runs to the last month of `pred`."""
    pred = pred.sort_index()
    meta = meta[["hour", "dow", "date"]].assign(y=ds.y_raw.where(ds.valid).reindex(meta.index))
    start = str(pred.index.min().date() + pd.Timedelta(days=60))
    cut = str(regime.CUT.date())     # days before it: unfilled weather; from it: obs-filled history (only half is run)
    g = regime.splice(reg_adapter(pred, meta, ds, start, stop=cut),
                      reg_adapter(pred, meta, regime.filled_for(ds), max(start, cut)))
    loc = pred.index.tz_convert(regime.TZ)
    first, last = pd.Period(loc.min().strftime("%Y-%m"), "M"), pd.Period(loc.max().strftime("%Y-%m"), "M")
    return stage2(pred, g, meta, ds, str(first + 3), str(last))
