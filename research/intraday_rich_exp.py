"""Nested evaluation of gridfc_intraday.rich against the current ridge (core) and REE's final Prevista.

    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run python research/intraday_rich_exp.py

1. Walk-forward forecasts 2021-10..2026-11 for every candidate (feature set x halflife x alpha); month M is fitted
   on the issue hours H with H + 6 h < M-01 00:00 Madrid (the same cut as gridfc_intraday/backtest.py).
2. Nested choice A: for every month M and horizon h the candidate with the lowest MAE over the 12 months before
   M (only targets that end before M).  Scored 2022-04..2026-11.
3. Nested choice B: one candidate per h chosen on 2022-04..2023-12, scored on 2024-01..2026-11 untouched.
4. The oracle's configuration (rich + regime flag + pool members, alpha 50, halflife 500), for reference, and the
   delta of each of its hand-picked parts.
Every score is on the hours where the core forecast, REE's Prevista, the base and the measurement all exist.
"""

from __future__ import annotations

import itertools
import json
import os
import time
from pathlib import Path

os.environ.setdefault("GRIDFC_OFFLINE", "1")  # before gridfc is imported
import numpy as np
import pandas as pd

from gridfc.data import load_ree_5min
from gridfc.stats import diebold_mariano, weekly_block_bootstrap
from gridfc_intraday import backtest, rich
from gridfc_intraday.core import HORIZONS, TZ

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "rich_exp"
ALPHAS = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
HALFLIVES = (180.0, 365.0, 730.0, np.inf)
FSETS = ("smooth", "rich")
FIRST, START, END = "2021-10", "2022-04", "2026-11"
TRACK = 12


def month_bounds(M):
    a = pd.Timestamp(M.start_time).tz_localize(TZ).tz_convert("UTC")
    b = pd.Timestamp((M + 1).start_time).tz_localize(TZ).tz_convert("UTC")
    return a, b


def diff_ci(b):
    """A bootstrap entry's difference against the first column with its 95 % interval."""
    return f"{b['diff_vs_first']:+.1f} [{b['diff_lo']:+.1f}, {b['diff_hi']:+.1f}]"


def walk(F, T, fset, halflife, alphas, first=FIRST, end=END):
    return rich.walk(F, T, first, end, fset=fset, halflife=halflife, alphas=alphas)


def abs_errors(P, fr, mask_idx=None):
    """|forecast - y| per horizon, indexed by target hour, NaN where something is missing."""
    out = {}
    for h in HORIZONS:
        ti = P.index + pd.Timedelta(hours=h)
        e = np.abs(fr["gridfc"].reindex(ti).values + P[h].values - fr["y"].reindex(ti).values)
        out[h] = pd.Series(e, index=P.index)
    return pd.DataFrame(out)


def candidates(F, T, P0, fr, ok):
    AE = {}
    for fset, hl in itertools.product(FSETS, HALFLIVES):
        t = time.time()
        for al, P in walk(F, T, fset, hl, ALPHAS).items():
            AE[(fset, hl, al)] = abs_errors(P.reindex(P0.index), fr).where(ok)
        print(f"  {fset} hl={hl} {time.time() - t:.0f}s", flush=True)
    t = time.time()
    extra = {}
    for fset in ("oracle", "rich_regime", "rich_pool", "rich"):
        P = walk(F, T, fset, 500.0, (50.0,), START, END)[50.0]
        extra[fset] = abs_errors(P.reindex(P0.index), fr).where(ok)
    print(f"  oracle variants {time.time() - t:.0f}s", flush=True)
    return AE, extra


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    fr, F0, T0, prev = backtest.load()
    base = fr["gridfc"]
    P0 = backtest.walk(F0, T0, FIRST, END)
    r5 = load_ree_5min(fr.index.max().tz_convert(TZ).date())
    F = rich.features(r5["Real"], base)
    T = rich.targets(fr["y"], base, F.index)
    print(f"features {F.shape} in {time.time() - t0:.0f}s", flush=True)

    # the oracle's extra hand-picked parts: regime flag (2025-12-11) and the three day-ahead pool members
    from gridfc.eval import PRED

    D = pd.to_datetime(F.index.tz_convert(TZ).date)
    F["regime"] = (D >= pd.Timestamp("2025-12-11")).astype(float)
    eh = F["e1"].shift(-1)  # complete-hour error against base, at hour H
    yh = base.reindex(F.index) + eh
    pool_common = []
    for n in ("adapt_v2", "day_mlp", "gbm_reg"):
        s = pd.concat([pd.read_parquet(f)["p"] for f in sorted((PRED / n).glob("*.parquet"))]).sort_index()
        s = s[~s.index.duplicated()]
        sx = s.reindex(pd.date_range(F.index.min(), F.index.max() + pd.Timedelta(hours=7), freq="1h", tz="UTC"))
        bx = base.reindex(sx.index)
        F[f"spread_{n}_h0"] = (sx - bx).reindex(F.index)
        for h in (1, 2, 3, 6):
            F[f"spread_{n}_h{h}"] = (sx - bx).shift(-h).reindex(F.index)
        F[f"e1_{n}"] = (yh - s.reindex(F.index)).shift(1)
        pool_common += [f"spread_{n}_h0", f"e1_{n}"]
    per_h = rich.FEATURE_SETS["rich"][1]
    rich.FEATURE_SETS["rich_regime"] = (rich.RICH + ["regime"], per_h)
    rich.FEATURE_SETS["rich_pool"] = (rich.RICH + pool_common, per_h)
    rich.FEATURE_SETS["oracle"] = (rich.RICH + ["regime"] + pool_common, per_h)
    _cols = rich.columns

    def columns(fset, h):
        c = _cols(fset, h)
        if fset in ("rich_pool", "oracle") and h in (1, 2, 3, 6):
            c += [f"spread_{n}_h{h}" for n in ("adapt_v2", "day_mlp", "gbm_reg")]
        return c

    rich.columns = columns

    # scoring mask: same hours as the core backtest and REE
    ok = {}
    for h in HORIZONS:
        ti = P0.index + pd.Timedelta(hours=h)
        ok[h] = (
            np.isfinite(P0[h].values)
            & np.isfinite(prev.reindex(ti).values)
            & np.isfinite(fr["y"].reindex(ti).values)
            & np.isfinite(base.reindex(ti).values)
        )
    ok = pd.DataFrame(ok, index=P0.index)
    AE0 = abs_errors(P0, fr).where(ok)
    REE = pd.DataFrame(
        {
            h: np.abs(
                prev.reindex(P0.index + pd.Timedelta(hours=h)).values
                - fr["y"].reindex(P0.index + pd.Timedelta(hours=h)).values
            )
            for h in HORIZONS
        },
        index=P0.index,
    ).where(ok)

    # 1. candidates (cached: data/rich_exp/candidates.pkl; delete it after changing rich.py)
    import pickle

    cache = OUT / "candidates.pkl"
    if cache.exists():
        AE, extra = pickle.loads(cache.read_bytes())
    else:
        AE, extra = candidates(F, T, P0, fr, ok)
        cache.write_bytes(pickle.dumps((AE, extra)))

    # 2. nested choice A: per month and h, the best trailing-12-month candidate
    keys = list(AE)
    tgt_end = {h: P0.index + pd.Timedelta(hours=h + 1) for h in HORIZONS}
    nested = pd.DataFrame(np.nan, index=P0.index, columns=list(HORIZONS))
    picks = []
    for M in pd.period_range(START, END, freq="M"):
        a, b = month_bounds(M)
        lo = pd.Timestamp((M - TRACK).start_time).tz_localize(TZ).tz_convert("UTC")
        rows = (P0.index >= a) & (P0.index < b)
        for h in HORIZONS:
            y_t = fr["y"].reindex(P0.index + pd.Timedelta(hours=h)).values
            track = (P0.index >= lo) & (tgt_end[h] <= a) & (y_t > rich.BLACKOUT_MW)
            sc = {k: np.nanmean(AE[k][h].values[track]) for k in keys}
            best = min(sc, key=sc.get)
            nested.loc[rows, h] = AE[best][h].values[rows]
            picks.append(dict(month=str(M), h=h, fset=best[0], halflife=best[1], alpha=best[2]))
    # the same rule at 2026-12-01 freezes the deliverable (intraday_rich.json)
    a = month_bounds(pd.Period("2026-12", "M"))[0]
    lo = month_bounds(pd.Period("2025-12", "M"))[0]
    tr = F.index + pd.Timedelta(hours=max(HORIZONS)) < a
    frozen = {}
    for h in HORIZONS:
        y_t = fr["y"].reindex(P0.index + pd.Timedelta(hours=h)).values
        track = (P0.index >= lo) & (tgt_end[h] <= a) & (y_t > rich.BLACKOUT_MW)
        sc = {k: np.nanmean(AE[k][h].values[track]) for k in keys}
        fs, hl, al = min(sc, key=sc.get)
        frozen[h] = rich.fit(F[tr], T[tr], now=a, fset=fs, halflife=hl, alpha=al)
    model = rich.merge(frozen)
    model["fitted_on"] = f"issue hours {F.index[tr].min()} .. {F.index[tr].max()} (UTC), weights aged from {a}"
    (ROOT / "intraday_rich.json").write_text(json.dumps(rich.to_json(model), indent=0))
    print("frozen intraday_rich.json:", model["config"], flush=True)
    picks = pd.DataFrame(picks)
    picks.to_csv(OUT / "nested_picks.csv", index=False)

    # 3. nested choice B: fixed on 2022-04..2023-12, scored 2024-01..2026-11
    sel = (P0.index >= month_bounds(pd.Period("2022-04", "M"))[0]) & (
        P0.index < month_bounds(pd.Period("2024-01", "M"))[0]
    )
    hold = (P0.index >= month_bounds(pd.Period("2024-01", "M"))[0]) & (
        P0.index < month_bounds(pd.Period("2026-12", "M"))[0]
    )
    fixed = {}
    for h in HORIZONS:
        y_t = fr["y"].reindex(P0.index + pd.Timedelta(hours=h)).values
        m = sel & (tgt_end[h] <= month_bounds(pd.Period("2024-01", "M"))[0]) & (y_t > rich.BLACKOUT_MW)
        sc = {k: np.nanmean(AE[k][h].values[m]) for k in keys}
        fixed[h] = min(sc, key=sc.get)

    # report
    scored = (P0.index >= month_bounds(pd.Period(START, "M"))[0]) & (
        P0.index < month_bounds(pd.Period("2026-12", "M"))[0]
    )
    L = []

    def row(name, E, mask):
        return (
            f"| {name} | "
            + " | ".join(f"{np.nanmean(E[h].values[mask]):.1f}" for h in HORIZONS)
            + f" | {np.nanmean([np.nanmean(E[h].values[mask]) for h in HORIZONS]):.1f} |"
        )

    hdr = "| model | h1 | h2 | h3 | h4 | h5 | h6 | avg |\n|---|---|---|---|---|---|---|---|"
    L += [
        f"## 2022-04..2026-11 ({int(ok[1].values[scored].sum())} issue hours at h1)",
        "",
        hdr,
        row("core ridge6 (current)", AE0, scored),
        row("REE Prevista final", REE, scored),
        row("**rich, nested A (per month, trailing 12 m)**", nested, scored),
    ]
    for k, E in extra.items():
        L.append(row(f"{k}, alpha 50, halflife 500 (picked on these months)", E, scored))
    L += [
        "",
        "## 2024-01..2026-11 untouched; configuration chosen on 2022-04..2023-12",
        "",
        hdr,
        row("core ridge6 (current)", AE0, hold),
        row("REE Prevista final", REE, hold),
        row("rich, nested A", nested, hold),
        row("**rich, nested B (fixed per h)**", pd.DataFrame({h: AE[fixed[h]][h] for h in HORIZONS}), hold),
        "",
        "nested B picks: " + "; ".join(f"h{h}={k[0]}/hl {k[1]:g}/alpha {k[2]:g}" for h, k in fixed.items()),
    ]
    L += [
        "",
        "nested A picks (months per choice): "
        + "; ".join(
            f"h{h}: "
            + ", ".join(
                f"{a}/{b:g}/{c:g}x{n}"
                for (a, b, c), n in g.groupby(["fset", "halflife", "alpha"])
                .size()
                .sort_values(ascending=False)
                .head(3)
                .items()
            )
            for h, g in picks.groupby("h")
        ),
    ]

    # DM and bootstrap: nested A over 2022-04..2026-11, nested B over the untouched 2024-01..2026-11
    fixedE = pd.DataFrame({h: AE[fixed[h]][h] for h in HORIZONS})
    for title, E, mask in (
        ("nested A, 2022-04..2026-11", nested, scored),
        ("nested B, 2024-01..2026-11 untouched", fixedE, hold),
    ):
        L += [
            "",
            f"## {title}: against core and REE (diff = rich - rival [95 % CI], negative = rich better)",
            "",
            "| h | rich | core | diff vs core | DM vs core (p) | REE | diff vs REE | DM vs REE (p) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for h in HORIZONS:
            ti = P0.index[mask] + pd.Timedelta(hours=h)
            d = pd.DataFrame(
                {"rich": E[h].values[mask], "core": AE0[h].values[mask], "ree": REE[h].values[mask]}, index=ti
            ).dropna()
            bs = weekly_block_bootstrap(d[["rich", "core", "ree"]])
            dc, dr = diebold_mariano(d["rich"], d["core"]), diebold_mariano(d["rich"], d["ree"])
            L.append(
                f"| {h} | {d.rich.mean():.1f} | {d.core.mean():.1f} | {diff_ci(bs['core'])} | {dc['dm']:+.1f} ({dc['p']:.2g}) | "
                f"{d.ree.mean():.1f} | {diff_ci(bs['ree'])} | {dr['dm']:+.1f} ({dr['p']:.2g}) |"
            )
    # by year at h1
    loc = P0.index.tz_convert(TZ)
    by = (
        pd.DataFrame({"rich": nested[1], "core": AE0[1], "ree": REE[1]})[scored]
        .groupby(loc[scored].year)
        .mean()
        .round(1)
    )
    L += ["", "h1 by year", "", by.to_string()]
    txt = "\n".join(L)
    print(txt)
    (OUT / "report.md").write_text(txt + "\n")
    json.dump(
        {
            str(h): list(map(lambda x: x if not isinstance(x, float) or np.isfinite(x) else "inf", k))
            for h, k in fixed.items()
        },
        open(OUT / "fixed_picks.json", "w"),
    )
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
