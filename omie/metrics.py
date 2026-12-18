"""Evaluation metrics for the OMIE 7-day-ahead price forecasts.

All comparisons intersect models on the (origin, time) rows every compared model has and on hours present
in the price series.  The horizon is the target day, so every week is identified by its Sunday origin.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from gridfc.stats import weekly_block_bootstrap

TZ = "Europe/Madrid"
LAGS = tuple(range(1, 8))
EVAL_START = "2025-01-06"
EVAL_END = "2026-12-13"


# --------------------------------------------------------------------------------------------------
# Input normalisation and calendar helpers
# --------------------------------------------------------------------------------------------------
def _as_prices(prices) -> pd.Series:
    if isinstance(prices, (str, Path)):
        prices = pd.read_parquet(prices)
    if isinstance(prices, pd.DataFrame):
        col = "price" if "price" in prices else prices.columns[0]
        prices = prices[col]
    s = pd.Series(prices).astype(float)
    s.index = pd.to_datetime(s.index, utc=True)
    if s.index.has_duplicates:
        raise ValueError("prices index has duplicate timestamps")
    return s.sort_index()


def _norm_forecast(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    f["origin"] = pd.to_datetime(f["origin"]).dt.normalize()
    f["time"] = pd.to_datetime(f["time"], utc=True)
    f["lead"] = f["lead"].astype(int)
    f["yhat"] = f["yhat"].astype(float)
    f = f.dropna(subset=["origin", "time", "lead", "yhat"])
    if f.duplicated(["origin", "time"]).any():
        raise ValueError("forecast has duplicate (origin, time) rows")
    return f[["origin", "time", "lead", "yhat"]].reset_index(drop=True)


def _week_monday(days: pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    d = pd.DatetimeIndex(days).normalize()
    return d - pd.to_timedelta(d.day_of_week, unit="D")


def _local_dates(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    local = pd.to_datetime(idx, utc=True).tz_convert(TZ)
    return pd.DatetimeIndex(local.date)


def _year_quarter(times: pd.Series) -> pd.Series:
    """Local calendar quarter with its year, e.g. 2026Q1, so that two winters are never pooled."""
    local = pd.to_datetime(times, utc=True).dt.tz_convert(TZ)
    return local.dt.year.astype(str) + "Q" + local.dt.quarter.astype(str)


def _naive_prices(prices: pd.Series, times: pd.DatetimeIndex) -> pd.Series:
    """Price of the same local clock hour 7 calendar days before each target time."""
    loc = pd.DatetimeIndex(times).tz_convert(TZ)
    wall_prior = loc.tz_localize(None) - pd.Timedelta(days=7)
    local_wall = pd.DatetimeIndex(prices.index).tz_convert(TZ).tz_localize(None)
    lookup = pd.Series(prices.to_numpy(), index=local_wall)
    lookup = lookup[~lookup.index.duplicated(keep="first")]
    vals = lookup.reindex(wall_prior).to_numpy(copy=True)
    missing = pd.isna(vals)
    if missing.any():
        # A spring DST day skips 02:00 local; take the first local hour that exists (03:00).
        alt = wall_prior[missing].tz_localize(TZ, nonexistent="shift_forward", ambiguous=True).tz_convert("UTC")
        vals[missing] = prices.reindex(alt.to_numpy()).to_numpy()
    return pd.Series(vals, index=times)


def _naive_local_dates(times: pd.DatetimeIndex) -> pd.DatetimeIndex:
    loc = pd.DatetimeIndex(times).tz_convert(TZ)
    wall_prior = loc.tz_localize(None) - pd.Timedelta(days=7)
    return pd.DatetimeIndex(wall_prior.date)


def align(models: dict[str, pd.DataFrame], prices: pd.Series) -> pd.DataFrame:
    """Inner-join models on (origin, time), attach actual and naive prices, and count coverage.

    Returns a tidy frame with columns origin, time, lead, actual, naive and one column per model.
    """
    prices = _as_prices(prices)
    if not models:
        raise ValueError("no models supplied")
    merged = None
    for name, frame in models.items():
        f = _norm_forecast(frame).rename(columns={"yhat": name})
        merged = f if merged is None else merged.merge(f, on=["origin", "time", "lead"], how="inner")
    assert merged is not None
    merged["actual"] = prices.reindex(merged["time"].to_numpy()).to_numpy()
    merged = merged.dropna(subset=["actual"]).reset_index(drop=True)
    # Every evaluated origin is a Sunday issue.
    assert (merged["origin"].dt.day_of_week == 6).all(), "forecast origins must be Sundays"
    naive = _naive_prices(prices, pd.DatetimeIndex(merged["time"]))
    # Price 7 days before a target hour belongs to the previous week and is known at the Sunday issue.
    naive_local = _naive_local_dates(pd.DatetimeIndex(merged["time"]))
    assert (naive_local <= pd.DatetimeIndex(merged["origin"])).all(), "naive price not known at issue"
    merged["naive"] = naive.to_numpy()
    # OMIE serves no file for a few days; without the 7-day-old price an hour cannot enter rMAE.
    merged = merged.dropna(subset=["naive"])
    return merged.sort_values(["origin", "time"]).reset_index(drop=True)


def _coverage(df: pd.DataFrame) -> dict:
    return {"n_weeks": int(df["origin"].nunique()), "n_hours": int(len(df))}


# --------------------------------------------------------------------------------------------------
# 1. MAE and rMAE
# --------------------------------------------------------------------------------------------------
def _mae_block(df: pd.DataFrame, names: list[str]) -> dict:
    err = {n: (df[n] - df["actual"]).abs().mean() for n in names}
    naive = (df["naive"] - df["actual"]).abs().mean()
    out = {
        "n_weeks": int(df["origin"].nunique()),
        "n_hours": int(len(df)),
        "naive_mae": float(naive),
        "models": {},
    }
    for n in names:
        mae = float(err[n])
        out["models"][n] = {"mae": mae, "rmae": float(mae / naive) if naive > 0 else float("nan")}
    return out


def mae_metrics(models: dict[str, pd.DataFrame], prices: pd.Series) -> dict:
    """MAE (EUR/MWh) and rMAE vs copying the price 7 days earlier, overall, by lead and by quarter."""
    df = align(models, prices)
    names = list(models)
    quarter = _year_quarter(df["time"])
    res = {
        "coverage": _coverage(df),
        "overall": _mae_block(df, names),
        "by_lead": {k: _mae_block(df[df["lead"] == k], names) for k in LAGS if (df["lead"] == k).any()},
        "by_quarter": {q: _mae_block(df[quarter == q], names) for q in sorted(quarter.unique())},
    }
    return res


# --------------------------------------------------------------------------------------------------
# 2. Weekly Diebold-Mariano and weekly bootstrap interval
# --------------------------------------------------------------------------------------------------
def weekly_dm(ae_a: pd.Series, ae_b: pd.Series, lag: int = 4) -> dict:
    """DM test on one loss per week (mean absolute error of the week).

    Newey-West (Bartlett) long-run variance with `lag` weeks, Harvey-Leybourne-Newbold small-sample
    correction, two-sided Student t(n-1).  Negative statistic means model a has lower error.
    """
    from scipy import stats as st

    a, b = ae_a.align(ae_b, join="inner")
    d = (a - b).dropna().to_numpy(dtype=float)
    n = len(d)
    if n < 2:
        return {
            "dm": float("nan"),
            "p": float("nan"),
            "n_weeks": n,
            "mean_diff": float(d.mean()) if n else float("nan"),
        }
    dm = d - d.mean()
    lrv = float(dm @ dm) / n
    for k in range(1, min(lag, n - 1) + 1):
        lrv += 2 * (1 - k / (lag + 1)) * float(dm[k:] @ dm[:-k]) / n
    se = math.sqrt(max(lrv, 1e-12) / n)
    stat = float(d.mean()) / se
    hln = (n + 1 - 2 * (lag + 1) + (lag + 1) * lag / n) / n
    if hln > 0:
        stat *= math.sqrt(hln)
    return {
        "dm": stat,
        "p": float(2 * st.t.sf(abs(stat), n - 1)),
        "n_weeks": int(n),
        "mean_diff": float(d.mean()),
    }


def _week_boot_diff(ea: pd.DataFrame, eb: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Bootstrap 95 % CI of MAE differences over blocks of weeks (weeks resampled with replacement)."""
    rng = np.random.default_rng(seed)
    out = {}
    weeks = ea.index
    for col in ea.columns:
        a = ea[col]
        Sa, Na = a.groupby(weeks).sum(), a.groupby(weeks).count()
        idx = np.arange(len(Sa))
        pick = rng.integers(0, len(idx), size=(n_boot, len(idx)))
        ma = Sa.to_numpy()[pick].sum(axis=1) / Na.to_numpy()[pick].sum(axis=1)
        if col in eb.columns:
            b = eb[col]
            Sb, Nb = b.groupby(weeks).sum(), b.groupby(weeks).count()
            mb = Sb.to_numpy()[pick].sum(axis=1) / Nb.to_numpy()[pick].sum(axis=1)
            point = float(a.mean() - b.mean())
            lo, hi = np.percentile(ma - mb, [2.5, 97.5])
            out[col] = {"diff": point, "lo": float(lo), "hi": float(hi)}
    return out


def weekly_dm_metrics(
    models: dict[str, pd.DataFrame],
    prices: pd.Series,
    reference: str | None = None,
    lag: int = 4,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Pairwise weekly DM tests and week-block bootstrap intervals of MAE differences."""
    df = align(models, prices)
    names = list(models)
    ae = pd.DataFrame({n: (df[n] - df["actual"]).abs().to_numpy() for n in names}, index=pd.DatetimeIndex(df["time"]))
    weekly = ae.groupby(df["origin"].to_numpy()).mean()
    pairs = {}
    ref = reference or names[0]
    for a in names:
        for b in names:
            if a == b:
                continue
            if reference is not None and a != ref:
                continue
            if reference is None and names.index(a) > names.index(b):
                continue
            dmres = weekly_dm(weekly[a], weekly[b], lag=lag)
            # Bootstrap over week blocks using gridfc's helper on the aligned hourly errors.
            boot = weekly_block_bootstrap(ae[[a, b]], n_boot=n_boot, seed=seed)[b]
            pairs[f"{a} vs {b}"] = {
                **dmres,
                "mae_diff": float(weekly[a].mean() - weekly[b].mean()),
                "lo": float(boot["diff_lo"]),
                "hi": float(boot["diff_hi"]),
            }
    return {"coverage": _coverage(df), "reference": ref, "pairs": pairs, "weekly_mae": weekly}


# --------------------------------------------------------------------------------------------------
# 3. Perfect-foresight capture
# --------------------------------------------------------------------------------------------------
def _capture_table(df: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Daily means per origin, local date and model, with actual, naive and hours."""
    local = pd.to_datetime(df["time"], utc=True).dt.tz_convert(TZ)
    days = pd.DatetimeIndex(local.dt.date)
    tmp = df.assign(date=days)
    g = tmp.groupby(["origin", "date"])
    out = g["actual"].mean().rename("actual").to_frame()
    out["hours"] = g["actual"].count()
    for n in names:
        out[n] = g[n].mean()
    out["naive"] = g["naive"].mean()
    out = out.reset_index()
    out["weekday"] = out["date"].dt.day_of_week
    return out


def _day_savings(week: pd.DataFrame, cols: list[str], weekdays: tuple[int, ...]) -> pd.DataFrame:
    """Convert a week of daily means into realized saving per candidate day and source."""
    sub = week[week["weekday"].isin(weekdays)].sort_values("weekday")
    if len(sub) != len(weekdays):
        return pd.DataFrame()
    w = sub["hours"].to_numpy(dtype=float)
    H = w.sum()
    row = {"origin": sub["origin"].iloc[0], "H": H}
    row["week_mean"] = float((sub["actual"].to_numpy() * w).sum() / H)
    for c in cols:
        # Day picked = minimum forecast daily mean; its realized saving is week_mean - actual mean of that day.
        j = int(np.argmin(sub[c].to_numpy()))
        row[f"saving_{c}"] = float(H * (row["week_mean"] - sub["actual"].to_numpy()[j]))
        # Selector of that day (weekday index) and realized day means for fixed-day baselines.
        row[f"pick_{c}"] = int(sub["weekday"].iloc[j])
    true_j = int(np.argmin(sub["actual"].to_numpy()))
    row["saving_true"] = float(H * (row["week_mean"] - sub["actual"].to_numpy()[true_j]))
    return pd.DataFrame([row])


def _bootstrap_capture(pred: np.ndarray, true: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    n = len(pred)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(pred.sum() / true.sum()) if true.sum() != 0 else float("nan")
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n, size=(n_boot, n))
    ps = pred[pick].sum(axis=1)
    ts = true[pick].sum(axis=1)
    ratio = np.where(ts != 0, ps / ts, np.nan)
    lo, hi = np.nanpercentile(ratio, [2.5, 97.5])
    return point, float(lo), float(hi)


def _capture_one(weeks: pd.DataFrame, col: str, weekdays: tuple[int, ...], n_boot: int, seed: int) -> dict | None:
    rows = []
    for _, wk in weeks.groupby("origin"):
        s = _day_savings(wk, [col, "naive", "actual"], weekdays)
        if not s.empty:
            rows.append(s)
    if not rows:
        return None
    # rows are single-row frames
    tab = pd.concat(rows, ignore_index=True)
    pred = tab[f"saving_{col}"].to_numpy(dtype=float)
    true = tab["saving_true"].to_numpy(dtype=float)
    point, lo, hi = _bootstrap_capture(pred, true, n_boot, seed)
    # Copy-last-week baseline: naive day selector.
    nja = _day_savings_from_pick(tab, "naive", weekdays, weeks)
    out = {
        "capture": point,
        "lo": lo,
        "hi": hi,
        "n_weeks": int(len(tab)),
        "weekly": tab[["origin", "saving_true", f"saving_{col}"]].rename(columns={f"saving_{col}": "saving"}),
        "baselines": {
            "copy_last_week": _paired_baseline(pred, true, nja, n_boot, seed),
        },
    }
    # Best fixed weekday using earlier complete weeks only (at least 12, then expanding).
    fixed = _fixed_weekday_baseline(weeks, weekdays)
    if fixed is not None:
        out["baselines"]["best_fixed_weekday"] = _paired_baseline_from_series(tab, fixed, n_boot, seed)
    # Always Sunday for the full week.
    if weekdays == tuple(range(7)):
        sunday = _always_day_baseline(weeks, 6)
        if sunday is not None:
            out["baselines"]["always_sunday"] = _paired_baseline_from_series(tab, sunday, n_boot, seed)
    return out


def _day_savings_from_pick(tab: pd.DataFrame, col: str, weekdays: tuple[int, ...], weeks: pd.DataFrame) -> pd.DataFrame:
    """Naive pick is the cheap day of its copied week; evaluate its realized saving on common rows."""
    rows = {}
    for _, wk in weeks.groupby("origin"):
        s = _day_savings(wk, [col, "actual"], weekdays)
        if not s.empty:
            rows[s["origin"].iloc[0]] = (float(s[f"saving_{col}"].iloc[0]), float(s["saving_true"].iloc[0]))
    origins = tab["origin"]
    pred = np.array([rows.get(o, (np.nan, np.nan))[0] for o in origins], dtype=float)
    true = np.array([rows.get(o, (np.nan, np.nan))[1] for o in origins], dtype=float)
    return pd.DataFrame({"pred": pred, "true": true}, index=origins)


def _paired_baseline(pred: np.ndarray, true: np.ndarray, base: pd.DataFrame, n_boot: int, seed: int) -> dict:
    bpred = base["pred"].to_numpy(dtype=float)
    m = np.isfinite(bpred)
    point, lo, hi = _bootstrap_capture(bpred[m], true[m], n_boot, seed)
    model_point = float(pred[m].sum() / true[m].sum()) if true[m].sum() != 0 else float("nan")
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, int(m.sum()), size=(n_boot, int(m.sum()))) if m.any() else None
    if pick is not None:
        tp = true[m]
        mp = pred[m]
        bp = bpred[m]
        diff = mp[pick].sum(axis=1) / tp[pick].sum(axis=1) - bp[pick].sum(axis=1) / tp[pick].sum(axis=1)
        dlo, dhi = np.nanpercentile(diff, [2.5, 97.5])
        diff_point = model_point - point
    else:
        dlo = dhi = diff_point = float("nan")
    return {
        "capture": point,
        "lo": lo,
        "hi": hi,
        "n_weeks": int(m.sum()),
        "diff": float(diff_point),
        "diff_lo": float(dlo),
        "diff_hi": float(dhi),
    }


def _fixed_weekday_baseline(weeks: pd.DataFrame, weekdays: tuple[int, ...]) -> pd.DataFrame | None:
    """At each origin choose the fixed weekday with best pooled saving on >=12 earlier complete weeks."""
    block = []
    for origin, wk in weeks.groupby("origin"):
        s = _day_savings(wk, ["actual"], weekdays)
        if not s.empty:
            sub = wk[wk["weekday"].isin(weekdays)].sort_values("weekday")
            wm = float((sub["actual"] * sub["hours"]).sum() / sub["hours"].sum())
            H = float(sub["hours"].sum())
            savings = {int(r.weekday): float(H * (wm - r.actual)) for r in sub.itertuples()}
            block.append((origin, savings))
    if len(block) < 13:
        return None
    rows = []
    for i, (origin, savings) in enumerate(block):
        if i < 12:
            continue
        earlier = block[:i]
        score = {wd: sum(s[wd] for _, s in earlier) for wd in weekdays}
        best = max(weekdays, key=lambda wd: score[wd])
        rows.append({"origin": origin, "pred": savings[best], "true": max(savings.values())})
    if not rows:
        return None
    return pd.DataFrame(rows).set_index("origin")


def _always_day_baseline(weeks: pd.DataFrame, weekday: int) -> pd.DataFrame | None:
    rows = {}
    for origin, wk in weeks.groupby("origin"):
        sub = wk[wk["weekday"] == weekday]
        if sub.empty:
            continue
        w = wk["hours"].to_numpy(dtype=float)
        wm = float((wk["actual"].to_numpy() * w).sum() / w.sum())
        H = float(w.sum())
        pred = float(H * (wm - sub["actual"].iloc[0]))
        true = float(H * (wm - wk["actual"].min()))
        rows[origin] = (pred, true)
    if not rows:
        return None
    return pd.DataFrame([{"origin": o, "pred": p, "true": t} for o, (p, t) in rows.items()]).set_index("origin")


def _paired_baseline_from_series(tab: pd.DataFrame, base: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Baseline defined only after a warm-up; compare on the weeks where the baseline exists."""
    origins = pd.DatetimeIndex(tab["origin"])
    b = base.reindex(origins)
    m = np.isfinite(b["pred"].to_numpy(dtype=float))
    model_col = [c for c in tab.columns if c.startswith("saving_") and c != "saving_true"][0]
    mp = tab[model_col].to_numpy(dtype=float)[m]
    tp = tab["saving_true"].to_numpy(dtype=float)[m]
    bp = b["pred"].to_numpy(dtype=float)[m]
    point, lo, hi = _bootstrap_capture(bp, tp, n_boot, seed)
    model_point = float(mp.sum() / tp.sum()) if tp.sum() != 0 else float("nan")
    rng = np.random.default_rng(seed)
    if m.any():
        pick = rng.integers(0, int(m.sum()), size=(n_boot, int(m.sum())))
        diff = mp[pick].sum(axis=1) / tp[pick].sum(axis=1) - bp[pick].sum(axis=1) / tp[pick].sum(axis=1)
        dlo, dhi = np.nanpercentile(diff, [2.5, 97.5])
    else:
        dlo = dhi = float("nan")
    return {
        "capture": point,
        "lo": lo,
        "hi": hi,
        "n_weeks": int(m.sum()),
        "diff": float(model_point - point),
        "diff_lo": float(dlo),
        "diff_hi": float(dhi),
    }


def capture_metrics(models: dict[str, pd.DataFrame], prices: pd.Series, n_boot: int = 2000, seed: int = 0) -> dict:
    """Perfect-foresight capture (Mon-Fri and Mon-Sun) with baselines and bootstrap intervals."""
    df = align(models, prices)
    names = list(models)
    days = _capture_table(df, names)
    res = {"coverage": _coverage(df), "mon_fri": {}, "mon_sun": {}}
    for label, weekdays in (("mon_fri", tuple(range(5))), ("mon_sun", tuple(range(7)))):
        for n in names:
            val = _capture_one(days, n, weekdays, n_boot, seed)
            if val is not None:
                res[label][n] = val
    return res


# --------------------------------------------------------------------------------------------------
# 4. OMIP weekly futures
# --------------------------------------------------------------------------------------------------
def _as_omip(omip) -> pd.DataFrame:
    if isinstance(omip, (str, Path)):
        omip = pd.read_parquet(omip)
    o = omip.copy()
    o.index = pd.to_datetime(o.index).normalize()
    o = o.reset_index().rename(columns={o.index.name or "index": "week"})
    o["week"] = pd.to_datetime(o["week"]).dt.normalize()
    if "settle" not in o:
        raise ValueError("omip frame needs settle")
    if "session" not in o:
        o["session"] = o["week"] - pd.Timedelta(days=3)
    o["session"] = pd.to_datetime(o["session"]).dt.normalize()
    if "volume" not in o:
        o["volume"] = np.nan
    return o[["week", "settle", "session", "volume"]].sort_values(["week", "session"])


def _weekly_actual(prices: pd.Series) -> pd.Series:
    p = prices.dropna()
    local_days = _local_dates(pd.DatetimeIndex(p.index))
    wk = _week_monday(local_days)
    return p.groupby(wk).mean()


def _weekly_boot_diff(err_model: pd.Series, err_bench: pd.Series, n_boot: int, seed: int) -> tuple[float, float]:
    n = len(err_model)
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n, size=(n_boot, n))
    dm = err_model.to_numpy(dtype=float)[pick].mean(axis=1) - err_bench.to_numpy(dtype=float)[pick].mean(axis=1)
    lo, hi = np.percentile(dm, [2.5, 97.5])
    return float(lo), float(hi)


def _omip_block(y: pd.Series, fmodel: pd.Series, fomip: pd.Series, n_boot: int, seed: int, lag: int = 4) -> dict:
    idx = y.index.intersection(fmodel.index).intersection(fomip.index)
    if len(idx) == 0:
        return {"n_weeks": 0, "mae": float("nan"), "omip_mae": float("nan"), "dm": float("nan"), "p": float("nan")}
    y, fm, fo = y.reindex(idx), fmodel.reindex(idx), fomip.reindex(idx)
    em = (y - fm).abs()
    eo = (y - fo).abs()
    dmr = weekly_dm(em, eo, lag=lag)
    lo, hi = _weekly_boot_diff(em, eo, n_boot, seed)
    return {
        "n_weeks": int(len(idx)),
        "mae": float(em.mean()),
        "omip_mae": float(eo.mean()),
        "diff": float(em.mean() - eo.mean()),
        "lo": lo,
        "hi": hi,
        "dm": dmr["dm"],
        "p": dmr["p"],
        "weekly": pd.DataFrame({"actual": y, "forecast": fm, "omip": fo}),
    }


def omip_metrics(
    models: dict[str, pd.DataFrame],
    prices: pd.Series,
    omip: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 0,
    lag: int = 4,
) -> dict:
    """Weekly forecast mean vs OMIP raw settlement and de-premiumed settlement (expanding and rolling 26)."""
    prices = _as_prices(prices)
    df = align(models, prices)
    names = list(models)
    om = _as_omip(omip)
    # Forecast/actual weekly means aligned on the common hours.
    y = df.groupby(df["origin"])["actual"].mean()
    target_week = _week_monday(_local_dates(pd.DatetimeIndex(df["time"])))
    df = df.assign(week=target_week)
    week_for_origin = df.groupby("origin")["week"].first()
    fmodels = {n: df.groupby("origin")[n].mean() for n in names}

    # Full weekly actual means from prices, for ex-post premiums on all OMIP history.
    wa = _weekly_actual(prices)
    om = om.copy()
    om["ex_post"] = om["settle"] - om["week"].map(wa)
    om["delivery_end"] = om["week"] + pd.Timedelta(days=6)

    origins = pd.DatetimeIndex(sorted(y.index))
    corr: dict[str, pd.Series] = {}
    roll: dict[str, pd.Series] = {}
    raw_rows = []
    for o in origins:
        tw = week_for_origin.loc[o]
        row = om[(om["week"] == tw) & (om["session"] < o)]
        assert len(row) > 0, f"no OMIP settlement published before issue {o.date()} for week {tw.date()}"
        r = row.iloc[-1]
        assert r["session"] < o
        raw_rows.append({"origin": o, "week": tw, "settle": float(r["settle"]), "volume": float(r["volume"])})
        # Ex-post premiums of weeks whose last day is priced at the issue (Sunday was auctioned on Saturday).
        past = om[(om["delivery_end"] <= o) & om["ex_post"].notna()].sort_values("week")
        if len(past) >= 12:
            prem = float(past["ex_post"].mean())
            prem_roll = float(past["ex_post"].tail(26).mean())
            for n in names:
                corr.setdefault(n, {})[o] = float(r["settle"]) - prem
                roll.setdefault(n, {})[o] = float(r["settle"]) - prem_roll
    omip_tab = pd.DataFrame(raw_rows).set_index("origin")
    settle = omip_tab["settle"]

    def _run(fm: pd.Series, bench: pd.Series, subset: pd.Index | None = None) -> dict:
        idx = y.index.intersection(fm.index).intersection(bench.index)
        if subset is not None:
            idx = idx.intersection(subset)
        return _omip_block(y.reindex(idx), fm.reindex(idx), bench.reindex(idx), n_boot, seed, lag)

    positives = omip_tab.index[omip_tab["volume"] > 0]
    out = {
        "coverage": _coverage(df),
        "n_weeks_raw": int(len(origins)),
        "n_weeks_volume_pos": int(len(positives)),
        "raw": {},
        "corrected": {},
        "corrected_rolling26": {},
        "raw_volume_pos": {},
        "corrected_volume_pos": {},
    }
    for n in names:
        out["raw"][n] = _run(fmodels[n], settle)
        c = pd.Series(corr.get(n, {}), dtype=float)
        r26 = pd.Series(roll.get(n, {}), dtype=float)
        out["corrected"][n] = _run(fmodels[n], c)
        out["corrected_rolling26"][n] = _run(fmodels[n], r26)
        out["raw_volume_pos"][n] = _run(fmodels[n], settle, positives)
        out["corrected_volume_pos"][n] = _run(fmodels[n], c, positives)
        out["raw"][n]["beats_raw"] = bool(out["raw"][n]["mae"] < out["raw"][n]["omip_mae"])
        out["corrected"][n]["beats_corrected"] = bool(out["corrected"][n]["mae"] < out["corrected"][n]["omip_mae"])
        out["corrected"][n]["beats_both"] = bool(out["raw"][n]["beats_raw"] and out["corrected"][n]["beats_corrected"])
        out["corrected"][n]["omip_premium_corrected"] = c
    return out


# --------------------------------------------------------------------------------------------------
# 5. Relative economic value (Richardson 2000, cost-loss)
# --------------------------------------------------------------------------------------------------
def _day_events(prices: pd.Series) -> pd.DataFrame:
    p = prices.dropna()
    days = _local_dates(pd.DatetimeIndex(p.index))
    d = p.groupby(days).mean()
    tab = d.rename("mean").to_frame()
    tab.index.name = "date"
    tab = tab.reset_index()
    tab["week"] = _week_monday(tab["date"])
    # Monday-Friday mean of each target week (hourly mean of Mon-Fri days).
    wf = tab[tab["date"].dt.day_of_week < 5].groupby("week")["mean"].mean()
    tab["week_mean"] = tab["week"].map(wf)
    tab["event"] = tab["mean"] <= tab["week_mean"] - 0.15 * tab["week_mean"].abs()
    return tab


def _reliability(probs: np.ndarray, events: np.ndarray, edges: np.ndarray | None = None) -> pd.DataFrame:
    if edges is None:
        edges = np.linspace(0, 1, 11)
    bins = np.clip(np.digitize(probs, edges[1:-1]), 0, len(edges) - 2)
    rows = []
    for i in range(len(edges) - 1):
        m = bins == i
        rows.append(
            {
                "bin": f"[{edges[i]:.1f},{edges[i + 1]:.1f})",
                "n": int(m.sum()),
                "mean_p": float(probs[m].mean()) if m.any() else float("nan"),
                "obs_freq": float(events[m].mean()) if m.any() else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def relative_economic_value(
    probs: pd.Series,
    prices: pd.Series,
    n_boot: int = 2000,
    seed: int = 0,
    cl: np.ndarray | None = None,
) -> dict:
    """Richardson relative economic value and Brier score for the cheap-weekday event.

    The event is day_mean <= week_mean - 0.15 * abs(week_mean) over Monday-Friday.  `probs` is indexed
    by local target date (Timestamp or date).  The climate event rate uses earlier weeks only.
    """
    prices = _as_prices(prices)
    ev = _day_events(prices)
    ev = ev[ev["date"].dt.day_of_week < 5].reset_index(drop=True)
    p = pd.Series(probs, dtype=float)
    if isinstance(p.index, pd.DatetimeIndex):
        p.index = pd.DatetimeIndex(p.index.date)
    else:
        p.index = pd.to_datetime(p.index).normalize()
    ev_idx = pd.DatetimeIndex(ev["date"])
    ev = ev.assign(p=pd.Series(p.reindex(ev_idx).to_numpy(), index=range(len(ev))))
    # Climate rate from all earlier complete target weeks (strictly earlier Monday).
    ev = ev.sort_values("date").reset_index(drop=True)
    weeks = sorted(ev["week"].unique())
    q_map = {}
    prior_events, prior_days = 0, 0
    for w in weeks:
        q_map[pd.Timestamp(w)] = float(prior_events / prior_days) if prior_days > 0 else float("nan")
        mask = ev["week"] == w
        prior_events += int(ev.loc[mask, "event"].sum())
        prior_days += int(mask.sum())
    ev["q"] = ev["week"].map(q_map)
    valid = ev["p"].notna() & ev["q"].notna()
    ev_v = ev[valid].copy().reset_index(drop=True)

    if cl is None:
        cl = np.round(np.arange(0.02, 0.99, 0.02), 2)
    cl = np.asarray(cl, dtype=float)
    R = cl[:, None]
    pv = ev_v["p"].to_numpy(dtype=float)[None, :]
    qv = ev_v["q"].to_numpy(dtype=float)[None, :]
    evv = ev_v["event"].to_numpy(dtype=bool)[None, :]

    e_climate = np.where(qv >= R, R, evv.astype(float)) * np.ones_like(pv)
    e_forecast = np.where(pv >= R, R, evv.astype(float)) * np.ones_like(qv)
    e_perfect = R * evv.astype(float) * np.ones_like(qv)

    def _v(ec: np.ndarray, ef: np.ndarray, ep: np.ndarray) -> np.ndarray:
        den = ec - ep
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.abs(den) > 1e-12, (ec - ef) / den, np.nan)

    V = _v(e_climate.mean(axis=1), e_forecast.mean(axis=1), e_perfect.mean(axis=1))

    # Bootstrap over target weeks.
    weeks_eval = ev_v["week"].unique()
    wk_codes = ev_v["week"].map({w: i for i, w in enumerate(weeks_eval)}).to_numpy()
    week_counts = np.bincount(wk_codes)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(weeks_eval), size=(n_boot, len(weeks_eval)))
    # Weight each sampled week by its number of days.
    W = week_counts[pick].astype(float)  # (n_boot, n_weeks)
    W = W / W.sum(axis=1, keepdims=True)
    # Day weights for resampled weeks: sum over sampled occurrence weights.
    day_w = W[:, wk_codes]  # (n_boot, n_days)
    ec_b = day_w @ e_climate.T  # (n_boot, n_R)
    ef_b = day_w @ e_forecast.T
    ep_b = day_w @ e_perfect.T
    den_b = ec_b - ep_b
    with np.errstate(divide="ignore", invalid="ignore"):
        V_b = np.where(np.abs(den_b) > 1e-12, (ec_b - ef_b) / den_b, np.nan)
    lo, hi = np.nanpercentile(V_b, [2.5, 97.5], axis=0)

    pos = cl[np.isfinite(V) & (V > 0)]
    positive_range = (float(pos.min()), float(pos.max())) if len(pos) else None
    ev_p = ev[ev["p"].notna()]
    pv1 = ev_p["p"].to_numpy(dtype=float)
    ev1 = ev_p["event"].to_numpy(dtype=float)
    brier = float(np.mean((pv1 - ev1) ** 2)) if len(ev1) else float("nan")
    rel = _reliability(pv1, ev1)
    return {
        "cl": cl,
        "V": V,
        "lo": lo,
        "hi": hi,
        "positive_range": positive_range,
        "brier": brier,
        "reliability": rel,
        "n_weeks": int(len(weeks_eval)),
        "n_days": int(len(ev_v)),
        "daily": ev_v,
    }


def probs_from_paths(paths: pd.DataFrame) -> pd.Series:
    """Event probabilities from simulated hourly price paths for whole weeks.

    `paths` has a UTC hourly DatetimeIndex and one column per simulated path; values are prices.  Returns a
    Series of event probabilities indexed by local target date.
    """
    p = paths.copy()
    p.index = pd.to_datetime(p.index, utc=True)
    local_days = _local_dates(pd.DatetimeIndex(p.index))
    daily = p.groupby(local_days).mean()  # date x sim
    days = pd.DatetimeIndex(daily.index)
    weeks = _week_monday(days)
    out = {}
    for w in weeks.unique():
        in_wk = daily[weeks == w]
        dates = pd.DatetimeIndex(in_wk.index)
        wf_days = dates.day_of_week < 5
        if not wf_days.any():
            continue
        wmean = in_wk[wf_days].mean(axis=0)  # per sim Mon-Fri mean
        for d in dates:
            row = in_wk.loc[d]
            event = row <= wmean - 0.15 * wmean.abs()
            out[pd.Timestamp(d)] = float(event.mean())
    return pd.Series(out).sort_index()


def probs_from_error_weeks(forecast: pd.Series, errors: pd.DataFrame, target_week=None) -> pd.Series:
    """Event probabilities for a target week by adding whole earlier weeks of daily errors to the point forecast.

    `forecast` is an hourly Series/DataFrame indexed by UTC time for the target week.  `errors` has a UTC
    hourly DatetimeIndex and one column per historical error series (actual - forecast) covering several
    whole weeks; only weeks whose Monday is strictly earlier than the target week are used.
    """
    fc = forecast["yhat"] if isinstance(forecast, pd.DataFrame) else forecast
    fc = pd.Series(fc).astype(float)
    fc.index = pd.to_datetime(fc.index, utc=True)
    fdays = _local_dates(pd.DatetimeIndex(fc.index))
    fmean = fc.groupby(fdays).mean()
    fdates = pd.DatetimeIndex(fmean.index)
    wk_monday = _week_monday(fdates)
    target_wk = pd.Timestamp(target_week).normalize() if target_week is not None else _week_monday(fdates).min()

    er = errors.copy()
    er.index = pd.to_datetime(er.index, utc=True)
    edays = _local_dates(pd.DatetimeIndex(er.index))
    daily_err = er.groupby(edays).mean()
    edates = pd.DatetimeIndex(daily_err.index)
    eweeks = _week_monday(edates)
    scenarios = []
    for col in daily_err.columns:
        for w in eweeks.unique():
            if pd.Timestamp(w) >= target_wk:
                continue
            sub_dates = edates[eweeks == w]
            sub = daily_err.loc[sub_dates, col].copy()
            sub.index = pd.DatetimeIndex(sub.index).day_of_week
            sub = sub.sort_index()
            if len(sub) != 7 or sorted(sub.index.tolist()) != list(range(7)):
                continue
            scenarios.append(sub.reindex(range(7)).to_numpy(dtype=float))
    out = {}
    for w in wk_monday.unique():
        dates = fdates[wk_monday == w]
        if len(dates) != 7:
            continue
        f_dates = pd.DatetimeIndex(fmean.index)[wk_monday == w]
        order = np.argsort(f_dates.day_of_week)
        weekdays = f_dates.day_of_week.to_numpy()[order]
        if sorted(weekdays.tolist()) != list(range(7)):
            continue
        fc_vec = fmean.to_numpy()[wk_monday == w][order]
        wf_mask = weekdays < 5
        for j, d in enumerate(f_dates[order]):
            if not scenarios:
                out[pd.Timestamp(d)] = float("nan")
                continue
            ev = 0.0
            for sc in scenarios:
                sim = fc_vec + sc
                wmean = sim[wf_mask].mean()
                ev += float(sim[j] <= wmean - 0.15 * abs(wmean))
            out[pd.Timestamp(d)] = ev / len(scenarios)
    return pd.Series(out).sort_index()


def probs_from_forecast_history(forecast: pd.DataFrame, prices: pd.Series) -> pd.Series:
    """Event probabilities using the model's own earlier whole-week daily errors, per target week."""
    f = _norm_forecast(forecast)
    prices = _as_prices(prices)
    f["actual"] = prices.reindex(f["time"].to_numpy()).to_numpy()
    f = f.dropna(subset=["actual"])
    f["error"] = f["actual"] - f["yhat"]
    f["date"] = _local_dates(pd.DatetimeIndex(f["time"]))
    # Per origin, daily residual means (actual - forecast) per local day.
    daily = f.groupby(["origin", "date"]).agg(err=("error", "mean"), yhat=("yhat", "mean")).reset_index()
    daily["weekday"] = daily["date"].dt.day_of_week
    # Daily forecast/actual means for target week per origin.
    origins = sorted(f["origin"].unique())
    probs = {}
    for i, o in enumerate(origins):
        cur = daily[daily["origin"] == o]
        if len(cur) != 7:
            continue
        cur = cur.sort_values("weekday")
        fc_vec = cur["yhat"].to_numpy(dtype=float)
        wf_mask = cur["weekday"].to_numpy() < 5
        scenarios = []
        for prev_o in origins[:i]:
            pv = daily[daily["origin"] == prev_o].sort_values("weekday")
            if len(pv) == 7:
                scenarios.append(pv["err"].to_numpy(dtype=float))
        if not scenarios:
            continue
        dates = cur["date"].to_numpy()
        for j, d in enumerate(dates):
            ev = 0.0
            for sc in scenarios:
                sim = fc_vec + sc
                wm = sim[wf_mask].mean()
                ev += float(sim[j] <= wm - 0.15 * abs(wm))
            probs[pd.Timestamp(d)] = ev / len(scenarios)
    return pd.Series(probs).sort_index()


# --------------------------------------------------------------------------------------------------
# 6. Report and goal
# --------------------------------------------------------------------------------------------------
def _md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(str(h) for h in headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def _fmt(x, nd: int = 2) -> str:
    if isinstance(x, (float, np.floating)):
        return "nan" if not np.isfinite(x) else f"{x:.{nd}f}"
    return str(x)


def report(models: dict[str, pd.DataFrame], prices, omip) -> dict:
    """Run every metric and build one result dict plus a markdown report in `result['markdown']`."""
    prices = _as_prices(prices)
    names = list(models)
    mae = mae_metrics(models, prices)
    ref = names[0]
    dm = weekly_dm_metrics(models, prices, reference=ref, n_boot=500, seed=0)
    cap = capture_metrics(models, prices, n_boot=500, seed=0)
    omip_res = omip_metrics(models, prices, omip, n_boot=500, seed=0) if omip is not None else None
    rev = {}
    for n in names:
        try:
            probs = probs_from_forecast_history(models[n], prices)
            if len(probs) >= 14:
                rev[n] = relative_economic_value(probs, prices, n_boot=500, seed=0)
        except (KeyError, ValueError, AssertionError):  # a report should still render for short models
            continue

    md = [
        "# OMIE evaluation report",
        "",
        f"Coverage: **{mae['coverage']['n_weeks']} weeks**, **{mae['coverage']['n_hours']} hours**.",
        "",
        "## MAE and rMAE",
        "",
    ]
    rows = []
    for n in names:
        m = mae["overall"]["models"][n]
        rows.append([n, _fmt(m["mae"]), _fmt(m["rmae"], 3)])
    rows.append(["naive (copy 7d)", _fmt(mae["overall"]["naive_mae"]), "1.000"])
    md.append(_md_table(["model", "MAE EUR/MWh", "rMAE"], rows))
    md += ["", "### By lead", ""]
    rows = []
    for k, blk in mae["by_lead"].items():
        for n in names:
            rows.append([k, n, _fmt(blk["models"][n]["mae"]), _fmt(blk["models"][n]["rmae"], 3), blk["n_hours"]])
    md.append(_md_table(["lead", "model", "MAE", "rMAE", "hours"], rows))
    md += ["", "### By quarter", ""]
    rows = []
    for q, blk in mae["by_quarter"].items():
        for n in names:
            rows.append([q, n, _fmt(blk["models"][n]["mae"]), _fmt(blk["models"][n]["rmae"], 3), blk["n_hours"]])
    md.append(_md_table(["quarter", "model", "MAE", "rMAE", "hours"], rows))
    md += ["", "## Weekly Diebold-Mariano (vs " + str(ref) + ")", ""]
    rows = []
    for k, v in dm["pairs"].items():
        rows.append(
            [k, _fmt(v["mae_diff"]), _fmt(v["lo"]), _fmt(v["hi"]), _fmt(v["dm"], 3), _fmt(v["p"], 4), v["n_weeks"]]
        )
    md.append(_md_table(["pair", "MAE diff", "CI lo", "CI hi", "DM", "p", "weeks"], rows))
    md += ["", "## Perfect-foresight capture", ""]
    for label, title in (("mon_fri", "Monday-Friday"), ("mon_sun", "Monday-Sunday")):
        rows = []
        for n in names:
            c = cap[label].get(n)
            if not c:
                continue
            rows.append([n, _fmt(c["capture"], 3), _fmt(c["lo"], 3), _fmt(c["hi"], 3), c["n_weeks"]])
            for bname, b in c["baselines"].items():
                rows.append(
                    [
                        f"  {n} vs {bname} (diff)",
                        _fmt(b["diff"], 3),
                        _fmt(b["diff_lo"], 3),
                        _fmt(b["diff_hi"], 3),
                        b["n_weeks"],
                    ]
                )
                rows.append(
                    [f"  baseline {bname}", _fmt(b["capture"], 3), _fmt(b["lo"], 3), _fmt(b["hi"], 3), b["n_weeks"]]
                )
        md += ["", f"### {title}", ""]
        md.append(_md_table(["model / baseline", "capture", "CI lo", "CI hi", "weeks"], rows))
    if omip_res is not None:
        md += ["", "## OMIP weekly futures", ""]
        rows = []
        for version in ("raw", "corrected", "corrected_rolling26", "raw_volume_pos", "corrected_volume_pos"):
            for n in names:
                m = omip_res[version][n]
                rows.append(
                    [
                        version,
                        n,
                        m["n_weeks"],
                        _fmt(m["mae"]),
                        _fmt(m["omip_mae"]),
                        _fmt(m["diff"]),
                        _fmt(m["lo"]),
                        _fmt(m["hi"]),
                        _fmt(m["dm"], 3),
                        _fmt(m["p"], 4),
                    ]
                )
        md.append(
            _md_table(["version", "model", "weeks", "MAE", "OMIP MAE", "diff", "CI lo", "CI hi", "DM", "p"], rows)
        )
    if rev:
        md += ["", "## Relative economic value", ""]
        rows = []
        for n, r in rev.items():
            rows.append([n, r["n_weeks"], r["n_days"], _fmt(r["brier"], 4), str(r["positive_range"])])
        md.append(_md_table(["model", "weeks", "days", "Brier", "C/L where V>0"], rows))
    result = {
        "coverage": mae["coverage"],
        "mae": mae,
        "weekly_dm": dm,
        "capture": cap,
        "omip": omip_res,
        "rev": rev,
        "markdown": "\n".join(md),
    }
    return result


def goal(
    models: dict[str, pd.DataFrame], prices, omip, candidate: str | None = None, model_name: str | None = None
) -> dict:
    """Evaluate the fixed goal thresholds.  Each condition reports value, threshold and pass/fail."""
    prices = _as_prices(prices)
    names = list(models)
    cand = candidate or model_name
    if cand is None:
        others = [n for n in names if n.lower() not in {"lear", "dnn"}]
        cand = others[0] if others else names[0]
    mae = mae_metrics(models, prices)
    cap = capture_metrics(models, prices, n_boot=200, seed=0)
    omip_res = omip_metrics(models, prices, omip, n_boot=200, seed=0) if omip is not None else None

    def _find(*keys: str) -> str | None:
        for k in keys:
            for n in names:
                if n.lower() == k.lower():
                    return n
        return None

    lear, dnn = _find("lear"), _find("dnn")
    conditions = {}
    if lear and dnn and cand in names:
        better = min(mae["overall"]["models"][lear]["mae"], mae["overall"]["models"][dnn]["mae"])
        target = 0.9 * better
        val = mae["overall"]["models"][cand]["mae"]
        dmv = weekly_dm_metrics(models, prices, reference=None, n_boot=200, seed=0)
        pvals = []
        for b in (lear, dnn):
            key = f"{cand} vs {b}" if f"{cand} vs {b}" in dmv["pairs"] else f"{b} vs {cand}"
            pvals.append(dmv["pairs"][key]["p"])
        p_ok = all(p < 0.05 for p in pvals)
        conditions["mae_vs_better_of_lear_dnn"] = {
            "value": float(val),
            "threshold": float(target),
            "pass": bool(val <= target and p_ok),
            "better_of_lear_dnn": float(better),
            "dm_p": pvals,
            "dm_p_pass": bool(p_ok),
        }
    else:
        conditions["mae_vs_better_of_lear_dnn"] = {"value": None, "threshold": None, "pass": False}
    if omip_res is not None and cand in names:
        raw = omip_res["raw"][cand]
        corr = omip_res["corrected"][cand]
        ok = bool(raw["mae"] < raw["omip_mae"] and corr["mae"] < corr["omip_mae"])
        conditions["weekly_mean_beats_omip_raw_and_corrected"] = {
            "value": {"raw_diff": raw["diff"], "corrected_diff": corr["diff"]},
            "threshold": "negative in both raw and corrected",
            "pass": ok,
            "raw_p": raw["p"],
            "corrected_p": corr["p"],
        }
    else:
        conditions["weekly_mean_beats_omip_raw_and_corrected"] = {
            "value": None,
            "threshold": "negative in both",
            "pass": False,
        }
    if cand in names and "mon_fri" in cap and cand in cap["mon_fri"]:
        cv = cap["mon_fri"][cand]["capture"]
        conditions["capture_mon_fri"] = {"value": float(cv), "threshold": 0.40, "pass": bool(cv >= 0.40)}
    else:
        conditions["capture_mon_fri"] = {"value": None, "threshold": 0.40, "pass": False}
    return {"candidate": cand, "pass": all(c["pass"] for c in conditions.values()), "conditions": conditions}


if __name__ == "__main__":
    # Real-data smoke run: copy-last-week forecast if the price file exists.
    prices_path = Path("data/omie/prices.parquet")
    if not prices_path.exists():
        print("data/omie/prices.parquet not found; real-data report not run")
    else:
        px = pd.read_parquet(prices_path)["price"]
        px.index = pd.to_datetime(px.index, utc=True)
        # Build a copy-last-week forecast only on complete local weeks with known prices.
        local_days = pd.DatetimeIndex(px.index.tz_convert(TZ).date)
        date_map = {pd.Timestamp(k).date(): v for k, v in px.reset_index(drop=True).groupby(local_days).groups.items()}
        origins = pd.date_range("2025-01-05", "2026-12-06", freq="7D")
        rows = []
        for o in origins:
            times_parts, leads_parts, vals_parts = [], [], []
            for k in range(1, 8):
                d = (o + pd.Timedelta(days=k)).date()
                part = date_map.get(d)
                if part is None:
                    times_parts = []
                    break
                t_part = px.index[part]
                prior_part = _naive_prices(px, t_part)
                if prior_part.isna().any():
                    times_parts = []
                    break
                times_parts.append(t_part)
                leads_parts.append(np.full(len(t_part), k))
                vals_parts.append(prior_part.to_numpy())
            if not times_parts:
                continue
            t = times_parts[0].append(times_parts[1:])
            rows.append(
                pd.DataFrame(
                    {
                        "origin": o.date(),
                        "time": t,
                        "lead": np.concatenate(leads_parts),
                        "yhat": np.concatenate(vals_parts),
                    }
                )
            )
        if rows:
            fc = pd.concat(rows, ignore_index=True)
            omip_path = Path("data/omie/omip.parquet")
            om = pd.read_parquet(omip_path) if omip_path.exists() else None
            out = report({"copy_last_week": fc}, px, om)
            print(out["markdown"])
        else:
            print("no complete weeks available for copy-last-week report")
