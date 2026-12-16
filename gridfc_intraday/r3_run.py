"""Inputs and runs of the round-3 intraday model (gridfc_intraday.r3).

    uv run python -m gridfc_intraday.r3_run history [--to M]           day-ahead history from the gridfc.stack backtest
    uv run python -m gridfc_intraday.r3_run backtest [--to M] [--variant V] [--research DIR]
    uv run python -m gridfc_intraday.r3_run prepare [--month M]          fit the missing live models (live store)
    uv run python -m gridfc_intraday.r3_run replay TAU [TAU ...]        re-issue past H:50 issues offline, diff them

The day-ahead series the model reads, hour by hour (`DA_COLS`), come from two places and nothing else:
  * days up to the end of the history file (data/intraday_r3/dayahead.parquet, written by `history` from the
    gridfc.stack backtest: the issued forecast with its posts, the F1 blend and members, the PREREG-3 blend, g4);
  * later days from what the day-ahead job issued: live/D.csv (gridfc_mw), live/series/D.csv (the other series)
    and live/weather/D.csv (48 h-lead radiation and cloud cover).  A day without live/series/D.csv (issued before
    PREREG-4) has no round-3 forecast and stays missing.
Nothing of the day-ahead is recomputed here.  Measured demand is the hourly mean of complete 5-minute hours.

The backtest and the live issue share the model store data/intraday_r3/models (variant "production"): `backtest`
fills it for 2024-01..M, `prepare` adds each new month (and quarter), the issue only predicts.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import r3, rich
from .core import HORIZONS, ISSUE_MIN, LAG, TZ

ROOT = Path(__file__).resolve().parent.parent
LIVE_DA = ROOT / "live"
DATA = ROOT / "data" / "intraday_r3"
HISTORY = DATA / "dayahead.parquet"
STORE = DATA / "models"
SPLICE = pd.Timestamp("2021-04-01", tz=TZ)          # from here the base is the round-3 day-ahead forecast
EXT_START = pd.Timestamp("2020-04-01", tz="UTC")    # F1 members' mean from here to SPLICE, ridge_v2 before
DA_COLS = ["final", "f1_blend", "f1_ridge", "f1_mlp", "f1_gbm_reg", "old_blend", "g4", "ridge_v2", "sw", "cc"]
LIVE_COLS = {"final": ("", "gridfc_mw"), "f1_blend": ("series", "f1_blend_mw"), "f1_ridge": ("series", "f1_ridge_mw"),
             "f1_mlp": ("series", "f1_mlp_mw"), "f1_gbm_reg": ("series", "f1_gbm_reg_mw"),
             "old_blend": ("series", "old_blend_mw"), "g4": ("series", "g4_mw"),
             "sw": ("weather", "fc48_sw_blend"), "cc": ("weather", "fc48_cc_blend")}
WINDOW = pd.Timedelta(days=20)        # feature look-back of a live issue (longest lag: 14 days + 6 h)
VARIANTS = ("production", "research-rule", "research", "research-g4")


# ------------------------------------------------------------------ day-ahead series
def build_history(end: str, path: Path = HISTORY) -> pd.DataFrame:
    """The day-ahead series of every hour 2019-01..end from the gridfc.stack backtest (fills its caches), plus
    final_rs (posts trained on visible weeks only, the research rule) and y_valid (gridfc's measured target)."""
    from gridfc import eval as ev
    from gridfc import regime, stack
    from gridfc.dataset import load_dataset
    from gridfc.nested import nested_blend
    from gridfc.zoo import POOL as OLD_POOL
    t0 = time.time()
    ds = load_dataset()
    stack.ensure_base(end, ds)
    for n in ["f1_ridge", *(f"r3_ridge_{v}" for v in stack.BAG), "f1_mlp"]:
        stack.fill_cache(n, end, ds)
    mem = stack.members_frame(sorted(set(stack.POOL + stack.F1_POOL)), end, ds)
    p_r3, _, _ = stack.history_blend(stack.POOL, end, ds)
    final = stack.issued(p_r3, mem[stack.POOL], ds)
    final_rs = stack.issued(p_r3, mem[stack.POOL], ds, train=stack.visible(p_r3.index))
    p_f1, _, _ = stack.history_blend(stack.F1_POOL, end, ds)
    p_old, _, _ = nested_blend(OLD_POOL, stack.SCORE_START, end, ds, verbose=False)
    rv = pd.concat([ev.month_preds("ridge_v2", m, ds, allow_test=True) for m in pd.period_range("2019-01", end, freq="M")])
    rv = rv[~rv.index.duplicated()].sort_index()
    g4 = stack.g4(rv[rv.index >= pd.Timestamp("2019-01-01", tz="UTC")], ds)
    wx = regime.obsfilled(ds).wx
    idx = pd.date_range(rv.index.min(), rv.index.max(), freq="1h", tz="UTC")
    H = pd.DataFrame({"final": final, "final_rs": final_rs, "f1_blend": p_f1, "f1_ridge": mem["f1_ridge"],
                      "f1_mlp": mem["f1_mlp"], "f1_gbm_reg": mem["gbm_reg"], "old_blend": p_old, "g4": g4,
                      "ridge_v2": rv, "sw": wx["sw_blend"], "cc": wx["cc_blend"],
                      "y_valid": ds.y_raw.where(ds.valid)}).reindex(idx).astype(float)
    path.parent.mkdir(parents=True, exist_ok=True)
    H.to_parquet(path)
    print(f"wrote {path} {H.index.min()} .. {H.index.max()} ({time.time() - t0:.0f}s)", flush=True)
    return H


def research_history(sw: Path, base: pd.DataFrame, g4_from_base=False) -> pd.DataFrame:
    """The research inputs (read-only, never copied) on the index of the production history `base`: final2,
    the F1 blend and members, the PREREG-3 frame, g4_long and base_long_M; weather and y_valid stay production."""
    rd = lambda p: pd.read_parquet(p)["p"].astype(float)  # noqa: E731
    M = pd.read_parquet(sw / "mac_merge" / "cache" / "final_members.parquet")
    fr = pd.read_parquet(ROOT / "data" / "nested" / "frame.parquet")
    out = base.copy()
    out["final"] = out["final_rs"] = rd(sw / "r3_merge2" / "cache" / "final2_blend.parquet").reindex(out.index)
    out["f1_blend"] = rd(sw / "f1" / "cache" / "f1_blend.parquet").reindex(out.index)
    for a, b in (("f1_ridge", "adapt_v2"), ("f1_mlp", "day_mlp"), ("f1_gbm_reg", "gbm_reg")):
        out[a] = M[b].reindex(out.index).astype(float)
    out["old_blend"] = fr["gridfc"].reindex(out.index)
    if not g4_from_base:
        out["g4"] = rd(sw / "adaptive" / "g4_long.parquet").reindex(out.index)
    out["ridge_v2"] = rd(sw / "adaptive" / "base_long_M.parquet").reindex(out.index)
    return out


def read_live_day(day, live: Path = LIVE_DA) -> pd.DataFrame | None:
    """The series of one issued day-ahead (PREREG-4 or later), or None if live/series/D.csv does not exist."""
    files = {k: live / k / f"{day}.csv" if k else live / f"{day}.csv" for k in ("", "series", "weather")}
    if not files["series"].exists() or not files[""].exists():
        return None
    tabs = {}
    for k, f in files.items():
        if f.exists():
            x = pd.read_csv(f, comment="#", index_col="time_utc")
            x.index = pd.to_datetime(x.index, utc=True)
            tabs[k] = x
    out = pd.DataFrame(index=tabs[""].index)
    for c, (k, col) in LIVE_COLS.items():
        out[c] = tabs[k][col].reindex(out.index) if k in tabs and col in tabs[k] else np.nan
    return out.astype(float)


def dayahead(until: pd.Timestamp, history: pd.DataFrame | None = None, live: Path = LIVE_DA) -> pd.DataFrame:
    """DA_COLS on every hour up to `until`: the history file, then each issued day after its end (in order, a
    missing day stays NaN)."""
    H = (pd.read_parquet(HISTORY) if history is None else history)[DA_COLS]
    last = H.index.max().tz_convert(TZ).date()
    parts = [H[H.index <= until]]
    for d in pd.date_range(last + pd.Timedelta(days=1), until.tz_convert(TZ).date(), freq="D"):
        x = read_live_day(d.date(), live)
        if x is not None:
            parts.append(x)
    out = pd.concat(parts)
    out = out[~out.index.duplicated(keep="first")].sort_index()
    idx = pd.date_range(out.index.min(), until.tz_convert("UTC").floor("1h"), freq="1h", tz="UTC")
    return out.reindex(idx)


def hourly_y(r5: pd.Series) -> pd.Series:
    r = r5[r5 > rich.BLACKOUT_MW]
    g = r.groupby(r.index.floor("1h"))
    return g.mean().where(g.count() == 12)


def frame(da: pd.DataFrame, r5: pd.Series) -> pd.DataFrame:
    """Model inputs per hour: y, the extended round-3 base (`base`), the extended F1 base (`base_f1`), the
    PREREG-3 blend (`old`), the F1 members, g4, weather (research r4lib4.extended_final2_frame)."""
    idx = da.index
    mem = da[list(r3.MEMBER_COLS)].mean(axis=1)
    base_f1 = da["ridge_v2"].copy()
    m = (idx >= EXT_START) & (idx < SPLICE) & mem.notna()
    base_f1[m] = mem[m]
    m = (idx >= SPLICE) & da["f1_blend"].notna()
    base_f1[m] = da["f1_blend"][m]
    base = base_f1.copy()
    m = (idx >= SPLICE) & da["final"].notna()
    base[m] = da["final"][m]
    A = pd.DataFrame({"y": hourly_y(r5).reindex(idx), "base": base, "base_f1": base_f1, "old": da["old_blend"]})
    for c in (*r3.MEMBER_COLS, "g4", "sw", "cc"):
        A[c] = da[c]
    return A


def load_r5(end) -> pd.Series:
    from gridfc.data import load_ree_5min
    r5 = load_ree_5min(end)["Real"].dropna()
    return r5[~r5.index.duplicated()].sort_index()


def r5_frame(now: pd.Timestamp) -> pd.DataFrame:
    """5-minute Real and Prevista through the local day after `now`: the months REE has finished publishing (3
    days after their end, gridfc.data's rule) from data/ree, later ones fresh from apidatos (never cached here)."""
    from gridfc.data import DEMAND_START, FINAL_AFTER_DAYS, fetch_ree_month
    from .live import fetch_5min
    today = pd.Timestamp(now.tz_convert(TZ).date())
    parts = []
    for M in pd.period_range(DEMAND_START, today, freq="M"):
        first, last = M.start_time.date(), M.end_time.date()
        if pd.Timestamp(last) + pd.Timedelta(days=1 + FINAL_AFTER_DAYS) <= today:
            parts.append(fetch_ree_month(first, last)[["Real", "Prevista"]])
        else:
            parts.append(fetch_5min(first, min(last, (today + pd.Timedelta(days=1)).date()))[["Real", "Prevista"]])
    out = pd.concat(parts).sort_index()
    return out[~out.index.duplicated(keep="last")]


def last_complete_month() -> str:
    """The last month whose 5-minute data are all in data/ree."""
    from gridfc.data import CACHE
    files = sorted((CACHE / "ree").glob("????-??.parquet"))
    for f in files[::-1]:
        M = pd.Period(f.stem, "M")
        if pd.read_parquet(f).index.max() >= month_start(M + 1) - pd.Timedelta(minutes=10):
            return str(M)
    raise RuntimeError("no complete month in data/ree")


def month_start(M) -> pd.Timestamp:
    return r3.month_start(M)


def variant_history(variant: str, research: Path | None) -> pd.DataFrame:
    H = pd.read_parquet(HISTORY)
    if variant == "production":
        return H
    if variant == "research-rule":
        return H.assign(final=H["final_rs"])
    if research is None:
        raise SystemExit(f"--variant {variant} needs --research DIR")
    return research_history(research, H, g4_from_base=variant == "research-g4")


# ------------------------------------------------------------------ backtest
def visible(idx) -> np.ndarray:
    return pd.DatetimeIndex(idx).isocalendar().week.values % 4 != 0


def demand(P: pd.DataFrame, A: pd.DataFrame) -> pd.DataFrame:
    """Forecast demand of each issue hour and horizon: base(H+h) + err(H+h)."""
    return pd.DataFrame({h: A["base"].reindex(P.index + pd.Timedelta(hours=h)).values + P[h].values for h in HORIZONS},
                        index=P.index)


def abs_errors(D: pd.DataFrame, y: pd.Series, hidden_out=True) -> pd.DataFrame:
    """|D - y| per issue hour and h; NaN where y is missing or a blackout, or (hidden_out) the issue or the target
    hour lies in a hidden research week (ISO week % 4 == 0)."""
    out = {}
    for h in HORIZONS:
        ti = D.index + pd.Timedelta(hours=h)
        yy = y.reindex(ti).values
        e = np.abs(D[h].values - yy)
        bad = ~(yy > rich.BLACKOUT_MW)
        if hidden_out:
            bad |= ~visible(D.index) | ~visible(ti)
        e[bad] = np.nan
        out[h] = e
    return pd.DataFrame(out, index=D.index)


def backtest(end: str, variant="production", research: Path | None = None, store: Path | None = None, log=None):
    """Walk-forward 2024-01..end of the model on the inputs of `variant`; returns (P, demand, A)."""
    log = log or r3.say
    t0 = time.time()
    H = variant_history(variant, research)
    stop = month_start(pd.Period(end, "M") + 1) - pd.Timedelta(hours=1)
    r5 = load_r5(pd.Period(end, "M").end_time.date())
    r5 = r5[r5.index <= stop + pd.Timedelta(minutes=55)]
    A = frame(dayahead(stop, H), r5)
    F = r3.features(A, r5)
    T = r3.targets(A, F.index)
    log(f"[{variant}] features {F.shape} in {time.time() - t0:.0f}s")
    st = r3.Store(store or (STORE if variant == "production" else DATA / f"models-{variant}"))
    r3.prepare(F, T, end, st, log=log)
    rows = (F.index >= month_start(r3.GBM_START)) & (F.index <= stop)
    P, _ = r3.predict(F, T, st, rows)
    D = demand(P, A)
    out = DATA / f"backtest-{variant}.parquet"
    D.rename(columns=str).to_parquet(out)
    log(f"[{variant}] wrote {out} ({time.time() - t0:.0f}s)")
    return P, D, A


def report(D: dict, y: pd.Series, research_D: pd.DataFrame | None, end: str):
    print(f"\nMAE (MW), issue hours 2024-01..{end} (Madrid months), visible weeks (issue and target hour), "
          "measured hours (gridfc y_valid > 12 GW)")
    print(f"{'series':40s} " + " ".join(f"{'h' + str(h):>7s}" for h in HORIZONS) + "      n(h1)")
    rows = dict(D)
    if research_D is not None:
        rows["research intraday4_demand.parquet"] = research_D
    for k, d in rows.items():
        E = abs_errors(d, y)
        print(f"{k:40s} " + " ".join(f"{E[h].mean():7.1f}" for h in HORIZONS) + f" {int(E[1].notna().sum()):10d}")
    if research_D is not None:
        print("\n|difference| (MW) vs research intraday4_demand.parquet, every issue hour incl. hidden weeks: mean / max")
        for k, d in D.items():
            x = (d.reindex(research_D.index) - research_D).abs()
            print(f"  {k:38s} " + " ".join(f"h{h} {x[h].mean():.3f}/{x[h].max():.1f}" for h in HORIZONS))


# ------------------------------------------------------------------ live issue
def issue_rows(F_index, H) -> np.ndarray:
    """The issue hours a live issue at H predicts: from the day before NEW (the bias needs them) to H."""
    return (F_index >= max(r3.NEW - pd.Timedelta(days=1), month_start(r3.GBM_START))) & (F_index <= H)


def forecast(tau: pd.Timestamp, r5: pd.Series, da: pd.DataFrame, store: r3.Store) -> pd.DataFrame:
    """Error forecast and demand for the issue at tau (an H:50 instant): reads 5-minute samples stamped
    <= tau - 15 min and day-ahead series up to H+6 only.  Rows h = 1..6 with base_mw, err_mw, intradia_mw."""
    H = tau.tz_convert("UTC").floor("1h")
    w0 = r3.NEW - pd.Timedelta(days=1) - WINDOW
    r5 = r5[(r5.index <= tau - LAG) & (r5.index >= w0)]
    da = da[(da.index >= w0) & (da.index <= H + pd.Timedelta(hours=r3.H6))]
    A = frame(da, r5)
    F = r3.features(A, r5)
    if H not in F.index:
        raise RuntimeError(f"no feature row for {H}: 5-minute data end at {r5.index.max()}")
    T = r3.targets(A, F.index)
    P, _ = r3.predict(F, T, store, issue_rows(F.index, H))
    out = []
    for h in HORIZONS:
        t = H + pd.Timedelta(hours=h)
        b = A["base"].get(t, np.nan)
        out.append(dict(h=h, target_utc=t.strftime("%Y-%m-%dT%H:%MZ"), base_mw=b, err_mw=P.loc[H, h],
                        intradia_mw=b + P.loc[H, h]))
    d = pd.DataFrame(out).set_index("h")
    if d["intradia_mw"].isna().any():
        raise RuntimeError(f"issue {tau}: missing forecast for h = {d.index[d['intradia_mw'].isna()].tolist()} "
                           "(day-ahead series or 5-minute data missing)")
    d.attrs.update(last_sample=str(r5.index.max()))
    return d


def training_complete(r5: pd.Series, M) -> bool:
    """Whether every hour before month M has its 12 samples or is known missing (older than 2 days)."""
    y = hourly_y(r5)
    a = month_start(M)
    return bool(pd.notna(y.get(a - pd.Timedelta(hours=1), np.nan)))


def prepare_live(M, r5: pd.Series, store: r3.Store = None, log=None) -> None:
    """Fit the missing models of month M (and its quarter) for the live store, from every issue hour before M."""
    log = log or r3.say
    store = store or r3.Store(STORE)
    M = pd.Period(M, "M")
    if store.has_ridge(M) and store.has_gbm(r3.quarter_of(M)):
        return
    if not training_complete(r5, M):
        raise RuntimeError(f"cannot fit {M} yet: demand of the hour before {month_start(M)} not published")
    a = month_start(M)
    r5 = r5[r5.index < a]
    A = frame(dayahead(a - pd.Timedelta(hours=1)), r5)
    F = r3.features(A, r5)
    r3.prepare(F, r3.targets(A, F.index), str(M), store, log=log)


def replay(taus, variant="production", log=None) -> pd.DataFrame:
    """Re-issue past H:50 issues offline through `forecast` (data cut at the issue) and diff them against the
    backtest file of the same variant."""
    log = log or r3.say
    bt = pd.read_parquet(DATA / f"backtest-{variant}.parquet")
    bt.columns = bt.columns.astype(int)
    H = variant_history(variant, None)
    store = r3.Store(STORE if variant == "production" else DATA / f"models-{variant}")
    rows = []
    for tau in taus:
        tau = pd.Timestamp(tau)
        tau = tau.tz_localize(TZ) if tau.tzinfo is None else tau
        Hh = tau.tz_convert("UTC").floor("1h")
        t = time.time()
        r5 = load_r5((tau + pd.Timedelta(days=1)).date())
        d = forecast(tau, r5, dayahead(Hh + pd.Timedelta(hours=r3.H6), H), store)
        sec = time.time() - t
        for h in HORIZONS:
            rows.append(dict(tau=tau, h=h, replay=d.loc[h, "intradia_mw"], backtest=bt.loc[Hh, h], seconds=sec))
    out = pd.DataFrame(rows)
    out["diff"] = out["replay"] - out["backtest"]
    log(out.to_string(index=False))
    log(f"max |replay - backtest| {out['diff'].abs().max():.2e} MW over {len(taus)} issues")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["history", "backtest", "prepare", "replay"])
    ap.add_argument("taus", nargs="*", help="replay: issue instants, local time (e.g. '2026-11-20 12:50')")
    ap.add_argument("--to", help="last month (default: the last complete month of data/ree)")
    ap.add_argument("--variant", choices=VARIANTS, default="production",
                    help="production: issued day-ahead; research-rule: its posts trained on visible weeks only; "
                         "research: the research day-ahead series; research-g4: those with production g4")
    ap.add_argument("--research", type=Path, help="research swarm directory (read-only)")
    ap.add_argument("--month", help="prepare: month to fit (default: the current one)")
    a = ap.parse_args()
    end = a.to or last_complete_month()
    if a.cmd == "history":
        build_history(end)
    elif a.cmd == "backtest":
        P, D, A = backtest(end, a.variant, a.research)
        y = pd.read_parquet(HISTORY)["y_valid"]
        rd = None
        if a.research is not None:
            f = a.research / "r3_intraday4" / "cache" / "intraday4_demand.parquet"
            if f.exists():
                rd = pd.read_parquet(f)
                rd.columns = rd.columns.astype(int)
        report({f"r3 intraday ({a.variant})": D}, y, rd, end)
    elif a.cmd == "prepare":
        M = pd.Period(a.month or pd.Timestamp.now(TZ).strftime("%Y-%m"), "M")
        prepare_live(M, r5_frame(pd.Timestamp.now(TZ))["Real"].dropna())
    else:
        replay(a.taus, a.variant)


if __name__ == "__main__":
    main()
