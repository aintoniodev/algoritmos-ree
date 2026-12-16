"""Corrections applied to the nested blend after it is formed: an anchor toward the members' robust mean, then
special-day posts.  Both read the blend's and the members' own causal history.

  anchor:  p' = 0.9 p + 0.1 m, m = mean of the members after clipping each to median * (1 +- 1 %) (same hour).
  special: for each special-day class (May 1, Aug 15 weekday / weekend, Dec 24 weekday / weekend, Holy Thursday
           + 3, Easter + 4/5, Jan 7-8, a working day between two national holidays) and target day D:
           1. member shift: the member with the lowest MAE on the past days of the class (<= D-2, at least two),
              and a step a in {0, .25, .5, .75, 1} toward it with the lowest past MAE, both chosen on those days;
           2. level: per class and 3-hour local block, the relative error y/p - 1 of the shifted forecast averaged
              over the past days of the class (<= D-2), shrunk by one day (sum / (n + 1)), capped at +-8 %.
Every number a day's correction reads is a target of a day <= D-2 or a forecast issued for D or earlier.

`train` (optional boolean array on the hours of p): which measured hours may be used as history.  Production uses
every measured hour; the research build excluded its hidden holdout weeks (ISO week % 4 == 0).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .calendar import holiday_table
from .data import TZ

ANCHOR_LAM, ANCHOR_K = 0.10, 0.01
STEPS = (0.0, 0.25, 0.5, 0.75, 1.0)
BLOCKS, LEVEL_K, LEVEL_CAP = 8, 1.0, 0.08
# priority order: the first class that matches names the day
CLASSES = (("sandwich", "sandwich", None), ("may1", "md", "05-01"), ("aug15", "md_wdwe", "08-15"),
           ("dec24", "md_wdwe", "12-24"), ("east_p3", "easter", (3,)), ("east_p45", "easter", (4, 5)),
           ("jan7_8", "xmas", (18, 19)))


def _local(index: pd.DatetimeIndex):
    loc = pd.DatetimeIndex(index).tz_convert(TZ)
    return pd.to_datetime(loc.date), loc.hour


def day_keys(days) -> pd.Series:
    """Special-day class (or None) per naive local date."""
    days = pd.DatetimeIndex(pd.to_datetime(days)).unique().sort_values()
    out = pd.Series([None] * len(days), index=days, dtype=object)
    if not len(days):
        return out
    ht = holiday_table(str((days.min() - pd.Timedelta(days=40)).date()),
                       str((days.max() + pd.Timedelta(days=40)).date())).reindex(days)
    md = days.strftime("%m-%d")
    we = days.dayofweek >= 5
    for name, kind, param in CLASSES[::-1]:            # reverse: the higher priority class is written last
        if kind == "sandwich":
            m = (ht.hol_prev.values >= 0.9) & (ht.hol_next.values >= 0.9) & (ht.hol_frac.values < 0.3)
        elif kind in ("md", "md_wdwe"):
            m = np.asarray(md == param)
        elif kind == "easter":
            m = np.isin(ht.easter_off.values, param)
        else:
            m = np.isin(ht.xmas_day.values, param)
        if kind == "md_wdwe":
            out[m & we] = name + "_we"
            out[m & ~we] = name + "_wd"
        else:
            out[m] = name
    return out


def _member_mean(C: pd.DataFrame, index) -> pd.Series:
    """Per (local date, local hour): mean of the members clipped to median * (1 +- k), on `index`."""
    mats = []
    for c in C.columns:
        s = C[c].dropna()
        d, h = _local(s.index)
        mats.append(pd.DataFrame({"d": d, "h": h, "v": s.values}).pivot_table(index="d", columns="h", values="v", aggfunc="mean"))
    idx = mats[0].index
    for m in mats[1:]:
        idx = idx.intersection(m.index)
    S = np.stack([m.reindex(index=idx, columns=range(24)).to_numpy() for m in mats], -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN slices (hours a member lacks)
        med = np.nanmedian(S, 2)
        W = np.nanmean(np.clip(S, (med * (1 - ANCHOR_K))[:, :, None], (med * (1 + ANCHOR_K))[:, :, None]), 2)
    W = pd.DataFrame(W, index=idx, columns=range(24))
    d, h = _local(index)
    return pd.Series(W.stack().reindex(pd.MultiIndex.from_arrays([d, h])).to_numpy(), index=index)


def anchor_post(p: pd.Series, C: pd.DataFrame) -> pd.Series:
    a = _member_mean(C, p.index)
    return (1 - ANCHOR_LAM) * p + ANCHOR_LAM * a.fillna(p)


def _hist(p, y, train):
    yv = y.reindex(p.index).values
    ok = np.isfinite(yv) if train is None else (np.isfinite(yv) & np.asarray(train, bool))
    return yv, ok


def shift_post(p: pd.Series, C: pd.DataFrame, y: pd.Series, train=None) -> pd.Series:
    p = p.sort_index()
    yv, ok = _hist(p, y, train)
    dts = _local(p.index)[0].values
    keys = day_keys(dts)
    key_arr = keys.reindex(dts).values
    mem = {c: C[c].reindex(p.index).values for c in C.columns}
    pv = p.values
    out = pv.astype(float).copy()
    for kk in [k for k in pd.unique(key_arr) if k is not None]:
        rows_key = key_arr == kk
        for d in pd.unique(dts[rows_key]):
            past = rows_key & ok & (dts <= d - np.timedelta64(2, "D"))
            if pd.unique(dts[past]).size < 2:
                continue
            best_c, best_e = None, np.inf
            for c in C.columns:
                e = np.nanmean(np.abs(mem[c][past] - yv[past]))
                if np.isfinite(e) and e < best_e:
                    best_c, best_e = c, e
            if best_c is None:
                continue
            m = mem[best_c]
            best_a, best_ae = 0.0, np.inf
            for a in STEPS:
                ae = np.nanmean(np.abs(pv[past] + a * (m[past] - pv[past]) - yv[past]))
                if np.isfinite(ae) and ae < best_ae:
                    best_ae, best_a = ae, a
            rows = dts == d
            out[rows] = pv[rows] + best_a * (m[rows] - pv[rows])
    return pd.Series(out, index=p.index)


def level_post(p: pd.Series, y: pd.Series, train=None) -> pd.Series:
    p = p.sort_index()
    yv, ok = _hist(p, y, train)
    dts, hours = _local(p.index)
    blk = np.asarray(hours) // (24 // BLOCKS)
    rr = np.clip(yv / p.values - 1.0, -0.3, 0.3)
    keys = day_keys(dts)
    H = pd.DataFrame({"rr": rr, "d": dts, "b": blk, "k": keys.reindex(dts).values})
    Ht = H[ok & np.isfinite(rr) & H.k.notna().values]
    dm = Ht.groupby(["k", "d", "b"]).rr.mean().reset_index()
    store = {}
    for kk, g in dm.groupby("k"):
        days_sorted = np.sort(g.d.unique())
        Mv = g.pivot_table(index="d", columns="b", values="rr", aggfunc="mean").reindex(index=days_sorted, columns=range(BLOCKS)).values
        store[kk] = (np.array(days_sorted, dtype="datetime64[ns]"), np.cumsum(np.nan_to_num(Mv), 0),
                     np.cumsum(np.isfinite(Mv).astype(float), 0))
    corr = {}
    for d, kk in keys.items():
        if kk is None or kk not in store:
            continue
        sd, csum, ccnt = store[kk]
        i = np.searchsorted(sd, np.datetime64(d - pd.Timedelta(days=2)), side="right") - 1
        if i < 0:
            continue
        for b in range(BLOCKS):
            if ccnt[i, b] > 0:
                corr[(d, b)] = float(np.clip(csum[i, b] / (ccnt[i, b] + LEVEL_K), -LEVEL_CAP, LEVEL_CAP))
    adj = np.array([corr.get((pd.Timestamp(d), b), 0.0) for d, b in zip(dts, blk)])
    return pd.Series(p.values * (1.0 + adj), index=p.index)


def special_post(p: pd.Series, C: pd.DataFrame, y: pd.Series, train=None) -> pd.Series:
    return level_post(shift_post(p, C, y, train), y, train)


def final_posts(p: pd.Series, C: pd.DataFrame, y: pd.Series, train=None) -> pd.Series:
    """Anchor then special posts.  p: blend history (hourly UTC); C: the blend's members on (at least) p's hours;
    y: measured demand (NaN where not measured or not valid)."""
    return special_post(anchor_post(p, C), C.reindex(p.index), y, train)
