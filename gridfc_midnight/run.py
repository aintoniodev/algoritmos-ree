"""Runs of the midnight forecast that need the whole history, and the two nightly steps.

    uv run python -m gridfc_midnight.run migrate              once, before the timers: caches, history, Kalman state
    uv run python -m gridfc_midnight.run backtest [--to M]    every day 2021-04..M at the 23:50 cut -> backtest.parquet
    uv run python -m gridfc_midnight.run replay D [D ...]     prepare + issue of past target days, cut at their 23:50,
                                                              in a copy of data/midnight (GRIDFC_MIDNIGHT_DATA)

`prepare(target, now)` does what does not depend on the last half hour: downloads, the month's fits, the Kalman state up
to D-2.  `issue(pack, real5)` reads the demand of D-1, advances the state one day and combines (gridfc_midnight.live
wraps both).  A replay and the live job run the same two functions."""

from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np
import pandas as pd

from gridfc import data as gd
from gridfc.data import TZ
from gridfc.dataset import BLACKOUT_DAYS, Dataset, _causal_fill, load_dataset

from . import cut, design, kalman, layers, store, weather

TAIL_DAYS = 60  # days of past forecasts the corrections of one night can read (they need 15)
MAX_ADVANCE = 120  # a Kalman state older than this is rebuilt: the design slice would not cover the gap


def say(*a) -> None:
    print(f"[{pd.Timestamp.now(TZ):%H:%M:%S}]", *a, flush=True)


# ------------------------------------------------------------------ once
def build_base() -> pd.DataFrame:
    """K2 with its posts, its MLP and its LightGBM member up to BASE_END, with the production stack: cached months to
    2026-11, then December 2026 as the 09:50 job would have issued it (models fitted on days <= 2026-11-29)."""
    from gridfc import eval as ev
    from gridfc import stack
    from gridfc.dataset import emission_time

    end = pd.Timestamp(store.BASE_END)
    M = pd.Period(end, "M")
    ds = load_dataset(end=end.date(), asof=emission_time(end.date()))
    ev.LIVE_MONTH = M
    try:
        p, _, _ = stack.history_blend(stack.POOL, str(M), ds)
        C = stack.members_frame(stack.POOL, str(M), ds)
        k2 = stack.issued(p, C, ds)
    finally:
        ev.LIVE_MONTH = None
        ev._LIVE_PREDS.clear()
    out = pd.DataFrame({"k2": k2, "mlp": C["f1_mlp"], "gbm": C["gbm_reg"]}).sort_index()
    return out[out.index < cut.day_end(end)]


def full_dataset(end) -> tuple[Dataset, pd.Series, pd.Series]:
    """(dataset with 24 h-lead weather through `end`, the two estimates of hour 23), from the files on disk."""
    with store.from_disk():
        ds = load_dataset(end=end)
        w24, failed = weather.load(end)
        ds = weather.apply(ds, w24, gd.load_weather_extra(end))
        n = cut.night_pair(gd.load_real_5min(end))
    if failed:
        say("24 h weather missing:", "; ".join(failed))
    return ds, *n


def walk(ds: Dataset, n23, n23l, until) -> tuple[pd.Series, kalman.State]:
    """The Kalman ridge over both segments: (forecasts 2019-11..until, state labelled `until`)."""
    P, term, scale = design.packed(ds, n23, n23l, filled=False)
    S = kalman.prior(P, kalman.PRE_START, scale)
    old = kalman.advance(S, P, term, "2023-12-31")
    P, term, scale = design.packed(ds, n23, n23l, filled=True)
    S = kalman.prior(P, kalman.POST_START, scale)
    new = kalman.advance(S, P, term, until)
    return pd.concat([old, new]).sort_index(), S


def migrate(today: pd.Timestamp | None = None) -> None:
    today = today or pd.Timestamp.now(TZ)
    until = (today - pd.Timedelta(days=2)).date()
    store.copy_caches()
    if not (store.DATA / "r3_nights.parquet").exists():
        f = store.PROD / "intraday_r3" / "backtest-production.parquet"
        store.write_parquet(store.backtest_nights(f), store.DATA / "r3_nights.parquet")
    with store.own_cache():
        if not (store.DATA / "base.parquet").exists():
            t = time.time()
            store.write_parquet(build_base(), store.DATA / "base.parquet")
            say(f"base.parquet: K2 and members to {store.BASE_END} ({time.time() - t:.0f}s)")
        t = time.time()
        load_dataset(end=today.date())  # refreshes the running month
        load_dataset.cache_clear()
        weather.load(today.date())
        try:
            store.esios_hourly(today.date())
        except RuntimeError as e:
            say(f"no ESIOS history ({e}): MIDREE would equal the blend without 1775")
        say(f"downloads ({time.time() - t:.0f}s)")
        t = time.time()
        kf, S = walk(*full_dataset(today.date()), until)
    store.write_parquet(kf.to_frame("kf"), store.DATA / "kf.parquet")
    store.save_state(S)
    say(f"Kalman walk to {S.day} ({time.time() - t:.0f}s)")


# ------------------------------------------------------------------ month
def ree_series(end, y: pd.Series) -> pd.Series:
    e1775, real = store.esios_hourly(end)
    return layers.scaled_1775(e1775, y, real)


def members_history(base: pd.DataFrame, kf: pd.Series, ree: pd.Series | None, y, n23, n23l, end):
    """(kf and the corrected forecasts, {forecast: {month: Correction}}) up to month `end`."""
    months = pd.period_range(layers.CORRECT_FROM, end, freq="M")
    raw = {**{k: base[k] for k in ("k2", "mlp", "gbm")}, "ree": ree}
    out, coefs = {"kf": kf}, {}
    for k in layers.CORRECTED:
        if raw[k] is None:
            out[k] = pd.Series(np.nan, index=base.index)
            continue
        out[k], coefs[k] = layers.corrected(raw[k], y, n23, n23l, months)
    return pd.DataFrame({k: v.reindex(base.index) for k, v in out.items()}), coefs


def fit_month(month, base, kf, ree, r3, y, n23, n23l) -> dict:
    """Everything refitted on the first of a month, from days <= month start - 2."""
    C, coefs = members_history(base, kf, ree, y, n23, n23l, month)
    M = pd.Period(month, "M")
    out = {
        "month": str(M),
        "corrections": {k: c[str(M)] for k, c in coefs.items() if c[str(M)] is not None},
        "weights": {},
        "mix": {},
        "ree": ree is not None,
    }
    for pool in layers.POOLS:
        p, W = layers.blend(C, pool, y, M)
        out["weights"][pool] = {b: {c: float(v) for c, v in w.loc[str(M)].items()} for b, w in W.items()}
        out["mix"][pool] = layers.fit_mix(p, r3, y, M)
    return out


def month_model(month, target, ds: Dataset) -> dict:
    """months/M.json, fitted now if it is missing (or was fitted without 1775 and 1775 is back)."""
    m = store.load_month(month)
    if m is not None and m["ree"]:
        return m
    t = time.time()
    y = ds.y_raw.where(ds.valid)
    with store.from_disk():
        n23, n23l = cut.night_pair(gd.load_real_5min(target))
    try:
        ree = ree_series(target, y)
    except RuntimeError as e:
        say(f"1775 not available ({e})")
        ree = None
    if m is not None and ree is None:
        return m
    kf = pd.read_parquet(store.DATA / "kf.parquet")["kf"]
    eve2 = pd.Timestamp(target) - pd.Timedelta(days=2)
    m = fit_month(month, store.base(target), kf, ree, store.r3_nights(eve2), y, n23, n23l)
    store.save_month(month, m)
    say(f"fits of {month} ({time.time() - t:.0f}s)")
    return m


# ------------------------------------------------------------------ nightly, before the cut
def prepare(target, now: pd.Timestamp) -> dict:
    """All the work of the issue of `target` that the data at `now` allow; returned, and kept as pack/D.pkl."""
    t0 = time.time()
    eve = pd.Timestamp(cut.eve(target))
    asof = min(now.tz_convert("UTC"), cut.sample_cut(target))
    notes = []
    with store.own_cache():
        load_dataset.cache_clear()
        full = load_dataset(end=pd.Timestamp(target).date(), asof=asof)
        start = cut.at(eve - pd.Timedelta(days=design.SLICE_DAYS), "00:00")
        with store.from_disk():
            extra48 = gd.load_weather_extra(target)
            real5 = gd.load_real_5min(target)
        real5 = real5[(real5.index >= start) & (real5.index <= asof)].dropna()
        w24, failed = weather.load(target, start=start.date())
        notes += [f"24h-weather missing {x}" for x in failed]
        ds48 = design.slice_days(full, start, cut.day_end(target))
        ds = weather.apply(ds48, w24, extra48)
        cover = weather.coverage(w24, target)

        # Kalman state labelled D-2
        until = (eve - pd.Timedelta(days=1)).date()
        S = store.newest_state(min(until, store.kf_end()), (eve - pd.Timedelta(days=MAX_ADVANCE)).date())
        kf = None
        try:
            if S is None:
                say("no usable Kalman state: walking the whole history")
                kf, S = walk(*full_dataset(pd.Timestamp(target).date()), until)
            elif S.day < np.datetime64(until):
                n = cut.night_pair(real5)
                P, term, _ = design.packed(ds, *n, filled=True, scale=S.scale)
                new = kalman.advance(S, P, term, until)
                old = pd.read_parquet(store.DATA / "kf.parquet")["kf"]
                kf = pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
        except Exception as e:  # noqa: BLE001 - without the Kalman ridge the issue falls back to SIMPLE
            S = None
            notes.append(f"kalman: {type(e).__name__}: {e}")
        if S is not None and kf is not None:
            try:  # history first: a state newer than kf.parquet would leave a hole in it
                store.write_parquet(kf.to_frame("kf"), store.DATA / "kf.parquet")
                store.save_state(S)
            except OSError as e:  # a full disk must not cost tonight's forecast; tomorrow starts from the older state
                notes.append(f"kalman state not saved: {e}")
        month = month_model(pd.Period(eve + pd.Timedelta(days=1), "M"), target, full)
        ree = None
        try:
            y = full.y_raw.where(full.valid)
            ree = ree_series(target, y)
            if ree[ree.index >= cut.at(target, "00:00")].notna().sum() < 20:
                ree = None
        except RuntimeError as e:
            notes.append(f"1775: {e}")
    tail = cut.at(eve - pd.Timedelta(days=TAIL_DAYS), "00:00")
    pack = {
        "target": str(pd.Timestamp(target).date()),
        "prepared_at": now.tz_convert(TZ).isoformat(),
        "ds": ds,
        "weather48": ds48.weather,
        "real5": real5,
        "state": S,
        "month": month,
        "ree": None if ree is None else ree[ree.index >= tail],
        "coverage24": cover,
        "notes": notes,
    }
    say(f"prepared {pack['target']} with data to {asof.tz_convert(TZ):%Y-%m-%d %H:%M} ({time.time() - t0:.0f}s)")
    return pack


# ------------------------------------------------------------------ nightly, at the cut
def with_demand(ds: Dataset, real5: pd.Series, target) -> Dataset:
    """Copy of ds with the demand of D-1 as the 5-minute samples up to the cut give it (complete hours only)."""
    day = cut.at(cut.eve(target), "00:00")
    s = real5[real5.index >= day]
    g = s.groupby(s.index.floor("1h"))
    hourly = g.mean().where(g.count() == 12)
    out, k = copy.copy(ds), ds.index >= day
    out.y_raw = ds.y_raw.copy()
    out.y_raw[k] = hourly.reindex(ds.index[k]).values
    out.demand = ds.demand.assign(real=out.y_raw)
    blackout = ds.date.isin(BLACKOUT_DAYS)
    out.valid = out.y_raw.notna() & ~blackout
    out.y = _causal_fill(out.y_raw.mask(blackout))
    return out


def issue(pack: dict, real5: pd.Series, base: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The forecast of the pack's day from the 5-minute demand `real5` of D-1 (later samples are dropped here) and the
    morning's forecasts `base`.  Returns (frame before the r3 mix, metadata)."""
    target, month, notes = pack["target"], pack["month"], list(pack["notes"])
    eve0, end = cut.at(cut.eve(target), "00:00"), cut.day_end(target)
    old = pack["real5"]
    real5 = pd.concat([old[old.index < eve0], real5[(real5.index >= eve0) & (real5.index <= cut.sample_cut(target))]])
    real5 = real5[~real5.index.duplicated(keep="last")].sort_index().dropna()
    ds = with_demand(pack["ds"], real5, target)
    base = base[(base.index >= pack["ds"].index[-1] - pd.Timedelta(days=TAIL_DAYS)) & (base.index < end)]
    raw = {**{k: base[k] for k in ("k2", "mlp", "gbm")}, "ree": pack["ree"]}
    cut.audit(ds, target, real5, pack["weather48"], {k: v for k, v in raw.items() if v is not None})
    hours = ds.index[ds.index >= cut.at(target, "00:00")]
    if raw["k2"].reindex(hours).isna().any():
        raise RuntimeError(f"no 09:50 forecast for {target}: nothing to correct, nothing issued")

    y, n = ds.y_raw.where(ds.valid), cut.night_pair(real5)
    known = ds.y_raw[(ds.index >= eve0) & (ds.index < cut.at(cut.eve(target), "23:00"))]
    if known.isna().any():
        notes.append(f"demand of D-1: {int(known.isna().sum())} hours missing")
    out = pd.DataFrame(index=hours)
    M = pd.Period(target, "M")
    for k in layers.CORRECTED:
        s = raw[k]
        if s is None or s.reindex(hours).isna().any() or k not in month["corrections"]:
            out[k] = np.nan
            continue
        c, _ = layers.corrected(s, y, *n, [M], {str(M): month["corrections"][k]})
        out[k] = c.reindex(hours)
    try:
        if pack["state"] is None:
            raise RuntimeError("no Kalman state")
        S = pack["state"].copy()
        P, term, _ = design.packed(ds, *n, filled=True, scale=S.scale)
        kalman.advance(S, P, term, cut.eve(target))
        out["kf"] = kalman.forecast(S, P, term).reindex(hours)
        if out["kf"].isna().any():
            raise RuntimeError("the Kalman ridge left hours without forecast")
    except Exception as e:  # noqa: BLE001 - SIMPLE is still a forecast
        out["kf"] = np.nan
        notes.append(f"kalman: {type(e).__name__}: {e}")
    out["k2_raw"] = raw["k2"].reindex(hours)
    out["simple"] = out["k2"]
    for pool in layers.POOLS:
        out[pool] = layers.weigh(out, pool, month["weights"][pool])
    published = "MID"
    if out["mid"].isna().any():
        published = "SIMPLE"
        out["mid"] = out["simple"]
    if out["midree"].isna().any():
        out["midree"] = out["mid"]
    if out["ree"].isna().any():
        notes.append("1775 missing: the Kalman ridge takes its weight in MIDREE")
    c = pack["coverage24"]
    if min(c.values()) < 1:
        notes.append("24h-weather incomplete, 48h in its place: " + ", ".join(f"{k} {v:.0%}" for k, v in c.items()))
    meta = {
        "target_day": target,
        "published": published,
        "last_sample": str(real5.index.max().tz_convert(TZ)),
        "prepared_at": pack["prepared_at"],
        "notes": notes,
    }
    return out, meta


def add_r3(out: pd.DataFrame, r3: pd.DataFrame | None, pack: dict, meta: dict) -> tuple[pd.DataFrame, dict]:
    """The last step: r3's share on the first six hours; without r3 the blend stays as it is, with a note."""
    out, meta = out.copy(), dict(meta, notes=list(meta["notes"]))
    out["r3"] = np.nan
    if r3 is None:
        meta["notes"].append("no 23:50 issue of r3: first six hours without it")
        return out, dict(meta, r3="missing")
    out["r3"] = r3["r3"].reindex(out.index)
    if meta["published"] == "MID":
        for pool in layers.POOLS:
            out[pool] = layers.mix(out[pool], r3, pack["month"]["mix"][pool])
    return out, dict(meta, r3="used")


def replay(target) -> tuple[pd.DataFrame, dict]:
    """The issue of a past day with its own cut, from today's archives (demand, weather and 1775 as they are now)."""
    now = cut.at(cut.eve(target), "23:20")
    pack = prepare(target, now)
    with store.own_cache(), store.from_disk():
        real5 = gd.load_ree_5min(target)["Real"].dropna()
    t = time.time()
    out, meta = issue(pack, real5, store.base(target))
    say(f"issued {target} ({time.time() - t:.1f}s)")
    return add_r3(out, store.r3_nights(cut.eve(target)).pipe(_night, target), pack, meta)


def _night(r3: pd.DataFrame, target) -> pd.DataFrame | None:
    d = r3[(r3.index >= cut.at(target, "00:00")) & (r3.index < cut.day_end(target))]
    return d if len(d) == 6 else None


# ------------------------------------------------------------------ backtest
def combine(C: pd.DataFrame, y: pd.Series, r3: pd.DataFrame, end) -> pd.DataFrame:
    """simple, mid, midree for 2021-04..end from the corrected members C, every month with its own fits."""
    out = {"simple": C["k2"]}
    for pool in layers.POOLS:
        p, _ = layers.blend(C, pool, y, end)
        q = p.copy()
        month = pd.PeriodIndex(p.index.tz_convert(TZ).strftime("%Y-%m"), freq="M")
        for M in pd.period_range(layers.MIX_FROM, end, freq="M"):
            k = np.asarray(month == M)
            q[k] = layers.mix(p[k], r3, layers.fit_mix(p, r3, y, M))
        out[pool] = q
    d = pd.DataFrame(out)
    return d[d.index >= cut.at("2021-04-01", "00:00")]


def backtest(end="2026-11") -> pd.DataFrame:
    """Every day 2021-04..end at the 23:50 cut, on the production histories; hourly frame with the members."""
    t = time.time()
    last = pd.Period(end, "M").end_time.date()
    with store.own_cache():
        ds, n23, n23l = full_dataset(last)
        kf, _ = walk(ds, n23, n23l, last)
        say(f"Kalman ridge ({time.time() - t:.0f}s)")
        y = ds.y_raw.where(ds.valid)
        base = store.base(last)
        C, _ = members_history(base, kf, ree_series(last, y), y, n23, n23l, end)
    say(f"corrections ({time.time() - t:.0f}s)")
    out = combine(C, y, pd.read_parquet(store.DATA / "r3_nights.parquet"), end)
    out = out.join(C.add_prefix("m_")).assign(k2_0950=base["k2"], y=y)
    store.write_parquet(out, store.DATA / "backtest.parquet")
    say(f"wrote backtest.parquet ({time.time() - t:.0f}s)")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["migrate", "backtest", "replay"])
    ap.add_argument("days", nargs="*", help="replay: target days")
    ap.add_argument("--to", default="2026-11", help="backtest: last month")
    a = ap.parse_args(argv)
    if a.cmd == "migrate":
        migrate()
    elif a.cmd == "backtest":
        backtest(a.to)
    else:
        if "GRIDFC_MIDNIGHT_DATA" not in os.environ:
            ap.error("a replay rewrites the Kalman history: set GRIDFC_MIDNIGHT_DATA to a copy of data/midnight")
        for d in a.days:
            out, meta = replay(d)
            print(meta)
            print(out.round(1).to_string())


if __name__ == "__main__":
    main()
